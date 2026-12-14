"""rb 端常驻服务：持有 robot_utils 的 Robot 连接，经 unix socket 接收 JSON 指令（每个连接一行请求、一行应答）。

启动后只连接并使能机械臂，不移动。运动指令默认只做规划（robot_utils Arm.plan_p：逆解 + 限位 / 桌面 / 避障检查），
带 execute=true 才以 move_p 下发。本服务不自行求逆解。
安全检查：TCP 高度、工作空间、单次位移、速度上限，见 Limits。
任务：do（执行模型输出的任务计划，见 task_plan.py）/ clear（多件物体放进同一个容器），执行器为 pickplace.run；
闭环抓放：servo（闭环接近）/ take（抓取并放进容器），实现在 approach.py 与 pickplace.py；
分割与跟踪由 SAM 3.1 分割服务提供（需先启动 start_segment.sh）。运动过程记录到 <out>/runs/，见 viz.py 与 README。
供 SAIL 调度器（sail/）使用：home（空载回 home）、rec_note（调度事件写入同一次实验的任务记录）、vla_stop（只结束正在运行的 VLA）、
vla_run（VLA 先行：不经 plan 执行登记表中的 VLA 任务）、vla_verify（VLA 先行之后核对物体是否在目标格内）；
do 的 trial_id / execution_id / vla_observe 见 cmd_do。

    PYTHONPATH=~/yp_ws/src/robot_utils/src ~/nero_calib/.venv/bin/python rb_server.py --help
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import socketserver
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

import grasp_geom as gg
import segment as sg
import viewtools as vt

SOCK = "/tmp/llm_grasp.sock"
HERE = Path(__file__).resolve().parent
log = logging.getLogger("rb_server")


@dataclass
class Limits:
    min_tcp_height: float = -0.001    # m，TCP（指尖）相对桌面的最低高度：允许降到桌面（留 1 mm 的数值与标定余量）
    max_tcp_height: float = 0.50
    x_range: tuple = (-0.80, -0.15)   # m，各臂基座系；基座系 x 向后，桌面工作区在 x < 0
    # y 范围是“桌面上没有未建模障碍物的区域”，不是可达范围（可达性由逆解判断）；两臂对称，外侧 0.50、内侧 0.60。
    # 2026-11-16 前两臂外侧都是 0.25：左臂基座外侧 31~36 cm 处的物体（拖动示教可抓到）在求逆解之前就被判为不可达。
    # 右臂外侧 y ≈ +0.28、x < −0.45 处原有显示器底座（未进入碰撞模型），2026-11-16 15 时许已由用户移走
    y_range_left: tuple = (-0.50, 0.60)
    y_range_right: tuple = (-0.60, 0.50)
    max_step: float = 0.65            # m，单次运动 TCP 位移上限（初始位置到杯口上方约 0.5 m）
    max_speed: float = 0.2
    default_speed: float = 0.1


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return np.round(x.astype(float), 6).tolist()
    if isinstance(x, (np.floating, float)):
        return round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


IK_LIMIT_MARGIN = np.radians(1.5)  # 逆解的关节限位边距 rad（robot_utils plan_p 的 limit_margin，见 Service.plan；数值同 poses.LIMIT_PAD）。所用的 robot_utils
#                                  支持该参数时（V1.17 起）传入：规划中的每个逆解在限位以内该距离处求得，并沿自运动（7 自由度的冗余）把距限位不足
#                                  ik.limit_comfort（8°）的关节推离限位；不支持的版本照原样求解（plan_opts 给出实际生效的项），贴限位的解仍由
#                                  poses.near_limit 剔除。None：不传入。
#                                  依据（2026-11-21 离线基准：tray7 的 7 个格 × 两条臂 × 7 类物体 × 抓取位置，放置位求解 352 例）：不传入 287；
#                                  只收窄限位 304；另加零空间调整 321（右臂 131 → 162）。此前（11-20）试过只收窄限位，回放的放入件数 8 → 8 / 11，
#                                  但碰撞事件增多：各位姿的解改变后抬起路径不同，被夹持物体只按悬挂段检查、桌面只按 TCP 相对两端的下沉检查，
#                                  没有拦住。现在路径检查按被夹持物体的完整外形与夹爪 / 物体的最低点判定（motion.body_pens / FLOOR_TOL）
STATIC_MARGIN_CALIB = 0.04       # 已标定模式（统一标定文件）下整臂与固定物（head_pillar、head_camera、另一臂底座）的安全距离 m：robot_utils 配置
#                                  collision.obstacle_margin 的覆盖值（取配置值与本值中较小者）。配置值 0.06 m = 名义运动学误差 1~3 cm + per_joint 轨迹
#                                  模型残差约 3 cm；配置标定后运动学误差为毫米级（robot_utils README「避障模型」），保留轨迹残差 3 cm + 1 cm
LINE_MARGIN_CALIB = 0.03         # 同上，直线运动（plan_l / move_path 连续执行）的安全距离 m：robot_utils 配置 collision.line_obstacle_margin（支持该键的
#                                  版本才传入）。直线运动逐点下发、按执行路径本身检查，没有轨迹模型残差；3 cm 覆盖固定物位姿的测量误差（外壳尺寸
#                                  为现场手工实测）与标定残差。2026-11-18 ~ 20 实机：plan_l 目标构型距 head_camera 27~36 mm、head_pillar 25 mm 按 60 mm 被拒绝


def collision_overrides(collision, calibrated: bool, line_key: bool) -> dict:
    """robot_utils 配置的 collision 段在本服务中的覆盖项（只返回需要改动的键）。calibrated：是否为已标定模式（统一标定文件）；line_key：
    所用的 robot_utils 是否支持 collision.line_obstacle_margin。未标定模式、或配置没有 collision 段时不改动。只会调低，不会调高。"""
    if not calibrated or not isinstance(collision, dict):
        return {}
    out = {}
    cur = float(collision.get("obstacle_margin", 0.03))
    if cur > STATIC_MARGIN_CALIB:
        out["obstacle_margin"] = STATIC_MARGIN_CALIB
    if line_key and float(collision.get("line_obstacle_margin", min(cur, STATIC_MARGIN_CALIB))) > LINE_MARGIN_CALIB:
        out["line_obstacle_margin"] = LINE_MARGIN_CALIB
    return out


TABLE_MARGIN = -0.003            # 逆解（robot_utils pinocchio_clik）的桌面间距 m：负值表示允许夹爪网格略低于标定桌面
IK_PREFILTER = True              # robot_utils pinocchio_clik 的不可达预筛选（ik.prefilter，V1.18 起；所用版本不支持时不传入）：以当前关节角为起点
#                                  不收敛时，先用名义 S-R-S 闭式解判断限位内是否有解，确定无解则不做 20 次随机重启（rb 上约 0.5 s）。有解目标的结果不变。
#                                  依据（2026-11-22 离线）：放置基准中无解的逆解调用占规划耗时约 60%；rb 标定文件下 12278 个目标，标定后无解的 6640 个
#                                  4522 个（68%）由预筛选判定，有解的 5638 个仍全部有解。False：不启用
IK_ANALYTIC_SEEDS = True         # robot_utils pinocchio_clik 的解析初值（ik.analytic_seeds，所用版本不支持时不传入）：以当前关节角为起点求不出可行解时，
#                                  以名义 S-R-S 闭式解中离起点近、彼此分散的至多 10 个为起点求解（取可行解中离起点最近者），代替 20 个随机起点；都不可行即判为无解
#                                  （ik.analytic_fallback = 0，不再随机重启）。依据（2026-11-26 离线：回放中长耗时规划的逆解调用逐次对照，名义与 rb 标定
#                                  运动学下有解 / 无解与原求解器完全一致，CPU 时间 1/2.9）：随机重启无论有无解都跑满 20 个起点、每个起点之间等待 1 ms，是长耗时规划中
#                                  逆解耗时的主体。False：不启用
IK_TRACK_LIMIT_AVOID = True      # robot_utils pinocchio_clik 的直线跟踪限位回避（ik.track_limit_avoid，所用版本不支持时不传入）：plan_l / move_l 逐点跟踪时
#                                  沿自运动（位姿不变）使距限位不足 limit_comfort 的关节远离限位。不启用时跟踪途中走到限位的关节停在限位上，直线终点
#                                  常正好贴限位，被 poses.LIMIT_PAD 拒绝。依据（2026-12-01 20:45 new_4090 实机，右臂眼镜盒立起放进 3 号格）：原有释放姿态族
#                                  的下放直线终点 j2 距限位 0.0°，规划超出 15 s 预算，没有抓取；离线复现启用后 0.5 s 得到 3 号格的序列。False：不启用

IK_ANALYTIC_DIRECT = False       # robot_utils pinocchio_clik 的闭式解快速路径（ik.analytic_direct，所用版本不支持时不传入）：允许重启的逆解先在限位内的
#                                  闭式解中取离起点最近的可行解，不通过时照常 CLIK。暂不启用（2026-12-03 离线复现）：逆解耗时降低（12-01 16:28 眼镜盒
#                                  4.07 s → 1.35 s），但取到的关节分支与 CLIK 不同，搬运序列变差（12-01 18:02 电视遥控器关节变化合计 209° → 468°），
#                                  只取连续解的调用也走快速路径时 16:28 的规划失败。True：启用


def analytic_direct_supported() -> bool:
    """所用的 robot_utils 的 pinocchio_clik 是否支持 ik.analytic_direct。"""
    try:
        import inspect
        from robot_utils.ik.pinocchio_clik import PinocchioCLIK
        return "analytic_direct" in inspect.signature(PinocchioCLIK.__init__).parameters
    except Exception:  # noqa: BLE001
        return False


def track_limit_avoid_supported() -> bool:
    """所用的 robot_utils 的 pinocchio_clik 是否支持 ik.track_limit_avoid。"""
    try:
        import inspect
        from robot_utils.ik.pinocchio_clik import PinocchioCLIK
        return "track_limit_avoid" in inspect.signature(PinocchioCLIK.__init__).parameters
    except Exception:  # noqa: BLE001
        return False


def analytic_seeds_supported() -> bool:
    """所用的 robot_utils 的 pinocchio_clik 是否支持 ik.analytic_seeds。"""
    try:
        import inspect
        from robot_utils.ik.pinocchio_clik import PinocchioCLIK
        return "analytic_seeds" in inspect.signature(PinocchioCLIK.__init__).parameters
    except Exception:  # noqa: BLE001
        return False


def prefilter_supported() -> bool:
    """所用的 robot_utils 的 pinocchio_clik 是否支持 ik.prefilter。"""
    try:
        import inspect
        from robot_utils.ik.pinocchio_clik import PinocchioCLIK
        return "prefilter" in inspect.signature(PinocchioCLIK.__init__).parameters
    except Exception:  # noqa: BLE001
        return False


def table_normal_supported() -> bool:
    """所用的 robot_utils 的 pinocchio_clik 是否支持 ik.table_normal（按标定的桌面平面检查桌面距离）。"""
    try:
        import inspect
        from robot_utils.ik.pinocchio_clik import PinocchioCLIK
        return "table_normal" in inspect.signature(PinocchioCLIK.__init__).parameters
    except Exception:  # noqa: BLE001
        return False


class Service:
    def __init__(self, robot, calib: gg.Calib, out: Path, limits: Limits, replay_root: Path | None = None,
                 gripper_mask_dir: Path | None = None):
        """replay_root：任务记录（回放）目录。main() 传入 <代码目录>/replays（由代码位置决定，不受 --out 影响）；
        缺省为 <out>/replays（测试与离线脚本）。gripper_mask_dir：本机的夹爪掩码目录（--gripper-masks），缺省 rb/gripper_masks。"""
        self.robot, self.calib, self.out, self.lim = robot, calib, out, limits
        import viz

        # 任务记录（网页查看，见 viz.py）；旧版记录在 <out 的上一级>/<会话>/runs/ 下，只读列出
        self.rec = viz.Recorder(Path(replay_root) if replay_root else Path(out) / "replays", legacy=Path(out).parent,
                                source={"code_root": str(HERE.parent), "host": socket.gethostname(), "out": str(Path(out).resolve())})
        self.lock = threading.Lock()          # 除 estop / ping / rec_note / vla_stop 外的指令串行执行
        self.vla_runner = None                # 正在运行的 VLA 执行（vla_exec.VlaRunner，运行期间由 vla_exec.run 设置）：vla_stop 结束它
        self.snaps: dict = {}                 # snap_id → {"images": {cam: rgb}, "files": ..., "poses": {arm: pose6}}
        self.snap_seq = 0
        self.snap_lock = threading.Lock()     # snap_seq 的递增：pickplace 在松开后从后台线程拍摄腕部图像（snap_after_release）
        self.cmd_pose: dict = {}              # arm → 最近一次下发的法兰位姿
        self.ru_collision = None              # robot_utils 的 collision 配置（已含安全距离覆盖；main 设置）：ru_info 提供给条件 a（全程直控）的 Agent
        self.last_motion_end = 0.0
        self.state_dir = None                 # 跨进程沿用的状态（容器估计的缓存，pickplace.BOX_FILE）所在目录；None 时不保存
        self.stop_event = threading.Event()
        self.recovery = None                  # do 执行期间的内部恢复开关（signals.RecoveryPolicy）；None 为缺省（全部开启）
        self._plan_check_path_kw = None       # robot_utils 的 plan_p 是否支持 check_path（plan() 首次调用时确定）
        self._plan_kw = None                  # robot_utils 的 plan_p 支持的可选参数名（limit_margin / salt；plan() 首次调用时确定）
        # 本机的夹爪掩码目录：分档掩码 <arm>_<间距 mm>.png（target.gripper_ignore）；目录中有 gripper_mask_<arm>.png 时也取代下面两张
        self.gripper_mask_dir = Path(gripper_mask_dir) if gripper_mask_dir else HERE / "gripper_masks"
        # arm → 腕部图像中夹爪遮挡区域（H×W bool），由 make_gripper_mask.py 生成。gripper_masks：夹爪完全张开；
        # gripper_masks_closed：夹爪闭合（home 位姿）。使用者：approach.py（任务记录中的夹爪轮廓）、
        # target.gripper_ignore（没有分档掩码时取两者之并）。先在 gripper_mask_dir 中找，没有时用 rb/ 下的文件
        self.gripper_masks: dict = {}
        self.gripper_masks_closed: dict = {}
        for side in gg.ARMS:
            for store, name in ((self.gripper_masks, f"gripper_mask_{side}.png"),
                                (self.gripper_masks_closed, f"gripper_mask_{side}_closed.png")):
                f = next((d / name for d in (self.gripper_mask_dir, HERE) if (d / name).exists()), None)
                m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) if f is not None else None
                if m is not None:
                    store[side] = m > 0
        (out / "snaps").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    def arm(self, side: str):
        if side not in gg.ARMS:
            raise ValueError(f"arm 需为 left / right，收到 {side!r}")
        return self.robot.left_arm if side == "left" else self.robot.right_arm

    def check_target(self, side: str, pose6, speed) -> dict:
        lim = self.lim
        if speed is not None and not (0 < speed <= lim.max_speed):
            raise ValueError(f"speed 需在 (0, {lim.max_speed}]，收到 {speed}")
        p = self.calib.tcp_of(side, pose6)
        h = self.calib.height_of(side, p)
        if not lim.min_tcp_height <= h <= lim.max_tcp_height:
            raise ValueError(f"TCP 高度 {h:.4f} m 超出 [{lim.min_tcp_height}, {lim.max_tcp_height}]")
        yr = lim.y_range_left if side == "left" else lim.y_range_right
        if not (lim.x_range[0] <= p[0] <= lim.x_range[1] and yr[0] <= p[1] <= yr[1]):
            raise ValueError(f"TCP {np.round(p, 4)} 超出工作空间 x∈{lim.x_range} y∈{yr}")
        p_now = self.calib.tcp_of(side, self.arm(side).get_pose())
        step = float(np.linalg.norm(p - p_now))
        if step > lim.max_step:
            raise ValueError(f"TCP 单次位移 {step:.3f} m 超过上限 {lim.max_step} m")
        return {"tcp": p, "tcp_height": h, "step": step}

    def plan(self, side: str, pose6, seed=None, restarts=None, salt=None, path: bool = False) -> dict:
        """robot_utils Arm.plan_p：逆解与目标构型的检查（限位、桌面、避障），不运动，只返回目标关节角。

        不检查起点到目标的直接路径（plan_p(check_path=False)）：直接路径与立柱 / 相机外壳 / 另一臂的距离由执行时的
        motion.checked_move 检查，不满足时由它规划绕行路径。此前直接路径被挡住时改调 plan_joint_path 取最后一个路点，
        每次附带一次 1~2 s 的随机路径规划且结果被丢弃（2026-11-17 离线复现：从篓子上方规划下一件时占规划耗时的 64~86%）。
        robot_utils 不支持 check_path 参数时退回旧做法。目标构型本身不满足安全距离时抛出异常。
        seed：(7,) 关节角，代替当前关节角作为逆解的起点（规划位姿序列时取上一个位姿的解，各段保持在同一条关节分支上）。
        restarts：本次逆解的随机起点重启次数上限（缺省取 robot_utils 的配置，20）。0 表示只接受与起点连续的解，无解的
        位姿一次迭代即返回；在数十个候选姿态中筛选时使用（2026-11-14 离线计时：缺省重启下无解位姿每次 70~100 ms，
        每件物体的姿态规划约 5 s，其中约 2/3 花在无解的候选上）。
        状态反馈短暂超时（StateTimeoutError，连续逆解占用 CPU 时出现，与位姿无关）时等待 0.1 s 后重试，最多 3 次。
        IK_LIMIT_MARGIN 不为 None 且 robot_utils 的 plan_p 支持 limit_margin 时传入（解的各关节距限位至少留出该距离，并沿自运动远离限位）；支持 salt 时把本方法的
        salt（随机起点序列的编号，缺省不传）转给它。两者都按“有则用”处理：不支持的版本照原样求解（plan_opts 给出实际生效的项）。
        path=True：同时检查起点（seed 或当前关节角）到目标构型的直接路径与立柱 / 相机外壳 / 另一臂的安全距离（plan_p(check_path=True)），
        不满足时抛出 CollisionError，不规划绕行路径（逆解与 path=False 相同）。"""
        a = self.arm(side)
        kw = {}
        if self._plan_kw is None:
            import inspect
            self._plan_kw = {k for k in ("limit_margin", "salt") if k in inspect.signature(a.plan_p).parameters}
        if IK_LIMIT_MARGIN is not None and "limit_margin" in self._plan_kw:
            kw["limit_margin"] = float(IK_LIMIT_MARGIN)
        if salt is not None and "salt" in self._plan_kw:
            kw["salt"] = int(salt)
        if seed is not None:
            kw["seed"] = np.asarray(seed, float)[:7]
        if restarts is not None:
            kw["restarts"] = int(restarts)
        if self._plan_check_path_kw is None:                # robot_utils 是否支持 plan_p(check_path=)，首次调用时确定
            import inspect
            self._plan_check_path_kw = "check_path" in inspect.signature(a.plan_p).parameters
        if self._plan_check_path_kw:
            kw["check_path"] = bool(path)
        for attempt in range(3):
            try:
                q_from = a.get_joints()[:7] if seed is None else kw["seed"]
                try:
                    q_to = a.plan_p(pose6, **kw)
                except Exception as e:  # noqa: BLE001
                    if path or self._plan_check_path_kw or type(e).__name__ != "CollisionError" or not hasattr(a, "plan_joint_path"):
                        raise
                    q_to = np.asarray(a.plan_joint_path(pose=pose6), float)[-1]
                break
            except Exception as e:  # noqa: BLE001
                if type(e).__name__ != "StateTimeoutError" or attempt == 2:
                    raise
                log.warning("[%s] 规划时状态反馈超时，第 %d 次重试：%s", side, attempt + 1, e)
                time.sleep(0.1)
        dq = np.abs(q_to - q_from)
        return {"q_from": q_from, "q_to": q_to, "dq_max": float(dq.max()), "dq_wrist": float(dq[4:].max())}

    def plan_opts(self, side: str) -> set:
        """所用的 robot_utils 的 plan_p 支持的可选参数（"limit_margin" / "salt" 的子集）。"""
        if self._plan_kw is None:
            import inspect
            self._plan_kw = {k for k in ("limit_margin", "salt") if k in inspect.signature(self.arm(side).plan_p).parameters}
        return set(self._plan_kw)

    def choose(self, side: str, candidates, seed=None) -> tuple:
        """candidates 为 [(meta, pose6), ...]；逐个 check_target + plan_p，选手腕（j5~j7）变化最小者，其次总变化最小者。
        seed：(7,) 关节角，代替当前关节角作为起点（预先规划下一件时为释放位的关节角）。"""
        results, best = [], None
        for meta, pose in candidates:
            r = {**meta, "pose": pose}
            for attempt in range(3):
                try:
                    r.update(self.check_target(side, pose, None))
                    r.update(self.plan(side, pose, seed=seed))
                    r["ok"] = True
                    if best is None or (r["dq_wrist"], r["dq_max"]) < (best["dq_wrist"], best["dq_max"]):
                        best = r
                except Exception as e:  # noqa: BLE001
                    r["ok"], r["error"] = False, f"{type(e).__name__}: {e}"
                    # 连续逆解占用 CPU 期间，状态反馈可能短暂超时；这类异常与位姿无关，等待后重试
                    if type(e).__name__ == "StateTimeoutError" and attempt < 2:
                        log.warning("[%s] 规划时状态反馈超时，第 %d 次重试：%s", side, attempt + 1, e)
                        time.sleep(0.1)
                        continue
                break
            results.append(r)
        if best is None:
            kinds = sorted({r["error"].split(":")[0] for r in results})
            raise RuntimeError(f"{len(results)} 个候选姿态均不可行（{kinds}）；首个原因：{results[0].get('error') if results else '无候选'}")
        return best, results

    @staticmethod
    def candidate_summary(best: dict, results: list, top: int = 5) -> dict:
        ok = sorted((r for r in results if r["ok"]), key=lambda r: (r["dq_wrist"], r["dq_max"]))
        errors: dict = {}
        for r in results:
            if not r["ok"]:
                k = r["error"].split(":")[0]
                errors[k] = errors.get(k, 0) + 1
        keys = [k for k in ("tilt_deg", "psi_deg", "theta_deg", "phi_deg", "az_deg", "roll_deg") if k in best]
        return {"n_total": len(results), "n_ok": len(ok), "errors": errors,
                "top": [{**{k: r[k] for k in keys}, "dq_wrist": r["dq_wrist"], "dq_max": r["dq_max"]} for r in ok[:top]]}

    def approach_candidates(self, side: str, p_tcp, tilts_deg, psi_step_deg) -> list:
        out = []
        for tilt in tilts_deg:
            for psi in np.arange(0.0, 360.0, psi_step_deg):
                R = self.calib.approach_R(side, p_tcp, np.radians(psi), np.radians(tilt))
                if R is not None:
                    out.append(({"tilt_deg": float(tilt), "psi_deg": float(psi), "R": R},
                                self.calib.flange_for_R(side, p_tcp, R)))
        return out

    def execute_pose(self, side: str, pose6, gripper, speed) -> None:
        self.arm(side).move_p(pose6, gripper=gripper, speed=speed or self.lim.default_speed)
        self.cmd_pose[side] = np.asarray(pose6, float)
        self.last_motion_end = time.time()

    def snap_image(self, snap_id: str, cam: str) -> np.ndarray:
        if snap_id not in self.snaps:
            raise KeyError(f"未知 snap_id {snap_id!r}（服务重启后旧编号失效）")
        return self.snaps[snap_id]["images"][cam]

    # ------------------------------------------------------------------ #
    # 指令
    # ------------------------------------------------------------------ #
    def cmd_ping(self):
        import signals
        return {"calib": self.calib.path, "calib_version": self.calib.version, "out": str(self.out), "recovery_modes": signals.MODES,
                "tcp_link7": self.calib.tcp, "tcp_source": self.calib.tcp_source, "limits": asdict(self.lim)}

    def gripper_health(self, side: str) -> dict:
        """读取夹爪反馈帧（0x2A8）的驱动状态位。ok = 已使能且无过温 / 过流 / 欠压 / 驱动错误。"""
        eff = getattr(self.arm(side).backend, "effector", None)
        gs = eff.get_gripper_status() if eff is not None else None
        if gs is None:
            return {"available": False, "ok": False}
        foc = gs.msg.foc_status
        flags = {k: bool(getattr(foc, k)) for k in (
            "voltage_too_low", "motor_overheating", "driver_overcurrent", "driver_overheating",
            "sensor_status", "driver_error_status", "driver_enable_status", "homing_status")}
        bad = [k for k in ("voltage_too_low", "motor_overheating", "driver_overcurrent", "driver_overheating",
                           "driver_error_status") if flags[k]]
        if not flags["driver_enable_status"]:
            bad.append("driver_disabled")
        return {"available": True, "ok": not bad, "faults": bad, "status_code": int(gs.msg.status_code),
                "force_n": float(gs.msg.force), "width_m": float(gs.msg.value),
                "age_s": time.time() - float(gs.timestamp), **flags}

    def require_gripper_ok(self, side: str, holding: bool) -> dict:
        h = self.gripper_health(side)
        if holding and not h["ok"]:
            raise RuntimeError(f"[{side}] 夹爪异常 {h.get('faults')}，夹持状态下拒绝运动")
        return h

    def cmd_gripper_status(self, arm=None):
        return {side: self.gripper_health(side) for side in ([arm] if arm else gg.ARMS)}

    def cmd_gripper_reset(self, arm, open=0.1, execute=False, allow_overheat=False):
        """清除夹爪驱动错误（SDK reset_gripper），再下发开合指令重新使能。

        过温位置位时默认拒绝；该位可能为锁存标志（冷却后仍需复位才清除），确认已冷却后用 allow_overheat=true。
        """
        h = self.gripper_health(arm)
        if not allow_overheat and (h.get("motor_overheating") or h.get("driver_overheating")):
            raise RuntimeError(f"[{arm}] 夹爪仍处于过温状态，等待冷却后再复位：{h}")
        if not execute:
            return {"before": h, "note": "带 execute=true 执行复位并开合到 open"}
        eff = self.arm(arm).backend.effector
        eff.reset_gripper()
        time.sleep(0.5)
        self.arm(arm).set_gripper(float(open))
        self.last_motion_end = time.time()
        time.sleep(0.2)
        return {"before": h, "after": self.gripper_health(arm)}

    def cmd_state(self):
        out = {}
        for side in gg.ARMS:
            a = self.arm(side)
            pose = a.get_pose()
            j = a.get_joints()
            tcp = self.calib.tcp_of(side, pose)
            out[side] = {"joints": j[:7], "gripper_open": j[7],
                         "gripper_width_m": j[7] * a.backend.gripper_max_width_m,
                         "gripper": self.gripper_health(side),
                         "pose": pose, "tcp": tcp, "tcp_height": self.calib.height_of(side, tcp),
                         "estop": a.is_emergency_stopped}
        return out

    def cmd_snap(self, cams=None, full=False):
        """拍摄（等待运动结束后的新帧）。full=True 时头部图像另给一张不缩小的网格图（files.head.view_full，模型取 point 用；
        mac/look.sh 传入）。程序内部的拍摄（回 home 后的核对、结束时的拍摄）不需要它，缺省不写。"""
        from robot_utils import CameraName

        names = cams or ["head", "left_wrist", "right_wrist"]
        sel = [CameraName(c) for c in names]
        t_req = time.time()
        min_ts = max(self.last_motion_end + 0.25, t_req)
        while True:
            frames = self.robot.get_images(sel)
            if all(f.timestamp >= min_ts for f in frames.values()):
                break
            if time.time() - t_req > 3.0:
                raise TimeoutError("3 s 内未取得运动结束后的新图像")
            time.sleep(0.02)
        state = self.robot.get_state()
        poses = {side: getattr(state, side).pose for side in gg.ARMS}
        grippers = {side: self._width(side) for side in gg.ARMS}             # 拍摄时的夹爪开度 m（选择遮挡掩码用）
        with self.snap_lock:
            self.snap_seq += 1
            snap_id = f"s{self.snap_seq:03d}"
        files = {}
        images = {}
        for cname, f in frames.items():
            cam = cname.value
            img = f.image
            images[cam] = img
            raw = self.out / "snaps" / f"{snap_id}_{cam}.png"
            view = self.out / "snaps" / f"{snap_id}_{cam}_view.jpg"
            cv2.imwrite(str(raw), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(view), vt.full_view(img), [cv2.IMWRITE_JPEG_QUALITY, 90])
            files[cam] = {"raw": str(raw), "view": str(view), "size": [img.shape[1], img.shape[0]],
                          "timestamp": f.timestamp}
            if cam == "head" and full:
                # 头部图像另给一张不缩小的网格图（模型在它上面取 point）：缩小一半的视图中 5 cm 的物体只有约 30 px 宽，取点要靠 crop
                # 逐块放大（2026-11-24 三次任务放大 19 次，拍摄 → 开始执行 3~5 min）。腕部图像只用来辨认，仍只给缩小的视图
                full_path = self.out / "snaps" / f"{snap_id}_{cam}_view_full.jpg"
                cv2.imwrite(str(full_path), vt.full_view(img, scale=1.0), [cv2.IMWRITE_JPEG_QUALITY, 88])
                files[cam]["view_full"] = str(full_path)
        self.snaps[snap_id] = {"images": images, "files": files, "poses": poses, "grippers": grippers}
        (self.out / "snaps" / f"{snap_id}.json").write_text(json.dumps(jsonable({"files": files, "poses": poses,
                                                                                 "grippers": grippers})))
        return {"snap_id": snap_id, "files": files, "poses": poses}

    def cmd_crop(self, snap_id, cam, x, y, w, h, zoom=2.0, step=20, marks=None):
        img = self.snap_image(snap_id, cam)
        view = vt.crop_view(img, x, y, w, h, zoom, step, marks)
        path = self.out / "snaps" / f"{snap_id}_{cam}_crop_{int(x)}_{int(y)}_{int(w)}x{int(h)}.jpg"
        cv2.imwrite(str(path), view, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return {"view": str(path)}

    def cmd_mark(self, snap_id, cam, marks, crop=None, zoom=2.0, step=None, tag="mark"):
        """在 snap 图像上绘制标记点 marks=[[u, v, label], ...]；crop=[x, y, w, h] 时输出裁剪放大视图。"""
        img = self.snap_image(snap_id, cam)
        if crop:
            view = vt.crop_view(img, *crop, zoom=zoom, step=step or 20, marks=marks)
        else:
            view = vt.full_view(img, step=step or 100, marks=marks)
        path = self.out / "snaps" / f"{snap_id}_{cam}_{tag}.jpg"
        cv2.imwrite(str(path), view, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return {"view": str(path)}

    def cmd_project_tcp(self, snap_id, along=(0.0, 0.03, 0.06)):
        """把两臂 TCP（以及沿接近轴向后 along 处的点）投影到头部图像与各自腕部图像，并输出标记视图。"""
        snap = self.snaps[snap_id]
        out = {"head": {}, "wrist": {}}
        head_marks = []
        for side in gg.ARMS:
            pose = snap["poses"][side]
            T = gg.pose_to_T(pose)
            pts = [self.calib.tcp_of(side, pose) - s * T[:3, 0] for s in along]
            uv_h = self.calib.project_head(side, pts)
            uv_w = self.calib.project_wrist(side, pose, pts)
            out["head"][side] = uv_h
            out["wrist"][side] = uv_w
            head_marks += [[u, v, f"{side[0]}{int(s * 100)}"] for (u, v), s in zip(uv_h, along)]
            if f"{side}_wrist" in snap["images"]:
                wm = [[u, v, f"{int(s * 100)}cm"] for (u, v), s in zip(uv_w, along)]
                out[f"{side}_wrist_view"] = self.cmd_mark(snap_id, f"{side}_wrist", wm, tag="tcp")["view"]
        if "head" in snap["images"]:
            out["head_view"] = self.cmd_mark(snap_id, "head", head_marks, tag="tcp")["view"]
        return out

    def cmd_head_point(self, arm, uv, h=0.0):
        p = self.calib.head_point(arm, uv, h)
        return {"point": p, "height": self.calib.height_of(arm, p)}

    def cmd_plan_tcp(self, arm, p, tilts=(0, 15, 30), psi_step=15):
        """TCP 目标 p 的候选姿态（倾角 tilts°、开合方向每 psi_step°）逐个 plan_p，返回手腕变化最小者与统计。不运动。"""
        best, results = self.choose(arm, self.approach_candidates(arm, np.asarray(p, float), tilts, psi_step))
        return {"best": {k: v for k, v in best.items() if k != "R"}, "candidates": self.candidate_summary(best, results)}

    def _after_motion(self, arm, res, holding):
        res["executed"] = True
        res["tcp_after"] = self.calib.tcp_of(arm, self.arm(arm).get_pose())
        res["gripper_after"] = self.gripper_health(arm)
        res["gripper_width_after_m"] = self.arm(arm).get_joints()[7] * self.arm(arm).backend.gripper_max_width_m
        if holding and not res["gripper_after"]["ok"]:
            res["gripper_fault"] = True
        return res

    def cmd_move_tcp(self, arm, p, psi, tilt=0.0, gripper=None, speed=None, execute=False, holding=False):
        """TCP 移到 p，姿态由开合方向角 psi 与接近倾角 tilt（rad）确定。"""
        self.require_gripper_ok(arm, holding)
        pose = self.calib.flange_for_tcp(arm, p, psi, tilt)
        res = {"pose": pose, **self.check_target(arm, pose, speed), **self.plan(arm, pose)}
        if execute:
            self.execute_pose(arm, pose, gripper, speed)
            self._after_motion(arm, res, holding)
        return res

    def cmd_move_rel(self, arm, d, speed=None, execute=False, holding=False):
        """保持姿态，TCP 平移 d（基座系，m）。基准为最近一次下发的位姿（与当前位姿相差 5 mm 以内时），否则为当前位姿。"""
        now = self.arm(arm).get_pose()
        base = self.cmd_pose.get(arm)
        if base is None or np.linalg.norm(base[:3] - now[:3]) > 0.005:
            base = now
        self.require_gripper_ok(arm, holding)
        pose = self.calib.flange_shift(base, d)
        res = {"pose": pose, **self.check_target(arm, pose, speed), **self.plan(arm, pose)}
        if execute:
            self.execute_pose(arm, pose, None, speed)
            self._after_motion(arm, res, holding)
        return res

    def cmd_joint_limits(self, arm):
        return {"limits": self.arm(arm).backend.joint_limits}

    def _motion(self, side, pose, gripper=None, speed=None, holding=False) -> float:
        self.require_gripper_ok(side, holding)
        self.check_target(side, pose, speed)
        t = time.time()
        self.execute_pose(side, pose, gripper, speed)
        return time.time() - t

    def _width(self, side) -> float:
        a = self.arm(side)
        return float(a.get_joints()[7] * a.backend.gripper_max_width_m)

    # ------------------------------------------------------------------ #
    # 分割与跟踪：SAM 3.1 分割服务（segment.py）
    # ------------------------------------------------------------------ #
    def segment(self, snap_id: str, cam: str, text=None, point=None, neg=None) -> list:
        """调用分割服务，返回带 mask（H×W bool）的实例列表。测试中可替换本方法。

        neg：与 point 同时给出的负点 [[u, v], ...]（不属于该物体的位置；见 target._head_mask_src 对格的处理）。"""
        raw = self.snaps[snap_id]["files"][cam]["raw"]
        data = sg.request(raw, text=text, points=[point] if point is not None else None, neg_points=neg,
                          out_dir=str(self.out / "snaps"))
        return sg.load_masks(data)

    def segment_each(self, snap_id: str, cam: str, points: list, text=None) -> list:
        """points 中每个点作为单独的物体做一次分割（一次图像编码），按点的顺序返回实例（没有掩码的点面积为 0）。

        text：同一请求中另做一次文本提示，其实例（prompt="text"）排在点实例之前；不给时只返回点实例。"""
        raw = self.snaps[snap_id]["files"][cam]["raw"]
        return sg.load_masks(sg.request(raw, text=text or None, points=[[float(u), float(v)] for u, v in points],
                                        out_dir=str(self.out / "snaps"), each=True))

    # ---- 逐帧跟踪（分割服务的跟踪会话）。测试中可替换这四个方法 ----
    def track_start(self, image_path: str, points: list, out_dir: str, n_frames: int = 150) -> dict:
        return sg.track_start(image_path, points, n_frames=n_frames, out_dir=out_dir)

    def track_step(self, sid: str, image_path: str) -> dict:
        return sg.track_step(sid, image_path)

    def track_stop(self, sid: str) -> dict:
        return sg.track_stop(sid)

    @staticmethod
    def load_mask(path: str) -> np.ndarray:
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 0

    def cmd_deliver(self, arm, box, slot=0, speed=None):
        """夹爪已夹住物体时：从当前位姿竖直抬起，移到容器 box 上方释放（见 pickplace.deliver）。用于 take 在抬起阶段失败后继续。
        box：容器的估计（servo pregrasp=false 返回的 estimate）；slot：容器内的第几次落点。"""
        import dest
        import pickplace

        pose = np.asarray(self.arm(arm).get_pose(), float)
        tcp = self.calib.tcp_of(arm, pose)
        return pickplace.deliver(self, arm, tcp, gg.pose_to_T(pose)[:3, :3], float(self.calib.height_of(arm, tcp)),
                                 dest.container("box", box), int(slot), speed)

    def cmd_take(self, arm, snap_id, point, box, height_cm=None, slot=0, speed=None, text=None):
        """闭环接近并抓取 point（头部图像 snap_id 上的像素）处的物体，放进容器 box（servo pregrasp=false 返回的 estimate）。
        slot：容器内的第几次落点。text：分割用的英文短语（字符串或列表），文本优先、退回点提示（见 target.make_target）。"""
        import dest
        import pickplace
        import target

        self.require_gripper_ok(arm, False)
        t = target.make_target(self, arm, snap_id, point, height_cm, text=text)
        self.rec.start_run("take", f"take {arm}", request={"arm": arm, "snap_id": snap_id, "point": point, "height_cm": height_cm, "box": box})
        import viz

        self.rec.scene(self.snap_image(snap_id, "head"), [{"name": "target", "role": "object", "contour": viz.contour(t["head_mask"], eps=1.5)}])
        self.rec.obj_start("target", arm, "take", {"box": box})
        try:
            r = pickplace.take(self, arm, t, dest.container("box", box), int(slot), (), speed)
        except Exception as e:
            self.rec.obj_end({"error": f"{type(e).__name__}: {e}"[:300]}, status="failed")
            self.rec.end_run(error=f"{type(e).__name__}: {e}"[:300])
            raise
        self.rec.obj_end(r, "done" if r.get("released") else "failed")
        self.rec.end_run({"seconds": r.get("seconds")})
        return r

    def cmd_servo(self, arm, snap_id, point, height_cm=None, speed=None, execute=False, pregrasp=True, container=False, mode="auto",
                  text=None):
        """闭环接近（见 approach.py）：朝目标运动的同时逐帧跟踪并定位，持续修正运动目标，估计稳定后转到预抓取位并停住。

        point：目标在头部图像 snap_id 上的像素 [u, v]；height_cm：[下限, 上限]，模型给出的尺寸参考。从机械臂当前位姿开始。
        pregrasp=false：只观察（容器）。container=true：头部掩码取 point 周围面积最大的一个。不带 execute=true 时只规划观察位。
        text：分割用的英文短语（字符串或列表），文本优先、退回点提示（见 target.make_target）。
        """
        import approach
        import target

        if execute:
            self.require_gripper_ok(arm, False)
        t = target.make_target(self, arm, snap_id, point, height_cm, largest=bool(container), text=text)
        if not execute:
            return approach.run(self, arm, t, speed=speed, execute=False, pregrasp=bool(pregrasp), mode=mode)
        self.rec.start_run("servo", f"servo {arm}{'' if pregrasp else '（只观察）'}",
                           request={"arm": arm, "snap_id": snap_id, "point": point, "height_cm": height_cm})
        import viz

        self.rec.scene(self.snap_image(snap_id, "head"), [{"name": "target", "role": "object", "contour": viz.contour(t["head_mask"], eps=1.5)}])
        self.rec.obj_start("target", arm, "approach" if pregrasp else "observe", {})
        try:
            r = approach.run(self, arm, t, speed=speed, execute=True, pregrasp=bool(pregrasp), mode=mode)
        except Exception as e:
            self.rec.obj_end({"error": f"{type(e).__name__}: {e}"[:300]}, status="failed")
            self.rec.end_run(error=f"{type(e).__name__}: {e}"[:300])
            raise
        self.rec.obj_end({k: v for k, v in r.items() if k not in ("R", "observe_pose")})
        self.rec.end_run({"seconds": r["seconds"]})
        return r

    def cmd_motion_test(self, arm, point, height=0.20, width=0.065, mode="auto", execute=False, avoid=None):
        """空桌面上的运动试验（见 pickplace.motion_test）：point 为头部图像上一处空桌面的像素；avoid 为需要避开的物体
        [{"name", "point", "height_cm", "container"}]。不夹取，结束后归位。"""
        import pickplace

        return pickplace.motion_test(self, arm, point, float(height), float(width), mode, bool(execute), avoid or ())

    def cmd_grasp_test(self, arm, point, height_cm=None, mode="side", avoid=None, execute=False, lift=0.05, text=None):
        """实物抓取试验（见 pickplace.grasp_test）：抓起、抬高 lift、放回原处、松开、后退、归位。不搬运。"""
        import pickplace

        if execute:
            self.require_gripper_ok(arm, False)
        return pickplace.grasp_test(self, arm, point, height_cm, mode, avoid or (), bool(execute), float(lift), text=text)

    def cmd_clear(self, objects, container, before=None, speed=None, execute=False, instruction=None):
        """把 objects 放进 container（见 pickplace.clear）。两条臂须在 home。不带 execute=true 时只返回选臂与顺序。
        instruction：这次任务的自然语言指令原文（可缺省），只写入任务记录供网页显示。"""
        import pickplace

        if execute:
            for a in gg.ARMS:
                self.require_gripper_ok(a, False)
        return pickplace.clear(self, objects, container, before or (), speed, bool(execute), instruction=instruction)

    def cmd_rec_note(self, trial_id, kind, data=None):
        """只写任务记录：SAIL 调度事件（Code 执行与返回、Agent 决策与耗时、恢复结果、直控每一步、LLM 规划耗时）写入同一次实验
        （trial_id）的任务记录（viz.Recorder.note），供 7091 页面显示。不运动；handle 中不等待正在执行的指令（Recorder 自带锁）。"""
        self.rec.note(str(trial_id), str(kind), data if isinstance(data, dict) else {})
        return {"noted": True}

    def cmd_do(self, plan, speed=None, execute=False, vla_dry_run=False, recovery_mode="internal", vla_observe=False,
               trial_id=None, execution_id=None):
        """执行模型输出的任务序列 plan（见 _do）。recovery_mode：执行器内部恢复（固定规则）的开关，见 signals.RecoveryPolicy——
        "internal"（缺省）全部开启；"immediate" 全部关闭：当前这一件第一次可恢复的失败即作为终止失败返回，不再处理其余物体；
        "single" 每件只实际尝试一次（不重试、不换臂），失败不中止其余物体；
        "once" 第一次失败后当场按固定规则恢复一次（原臂重试或换臂），再失败或没有可用的恢复即作为终止失败返回，不再处理其余物体
        配对实验 abc_first 首次失败返回，abc_once 最多就地恢复一次。返回值带 "recovery_mode"。
        vla_observe=true：VLA 运行期间按周期把最新三路图像、16 维状态与运行事件发布到 <out>/vla/<时分秒>_<任务>_<第几次>_obs/latest.json
        （vla/observation.py，vla_exec.ObservationLoop），供调度器的 VLA 监测读取；缺省不发布。
        trial_id / execution_id：SAIL 调度器的实验编号与本次执行编号。给出 trial_id 时，同一次实验的各次 do 与调度事件（rec_note）
        续写到同一条任务记录（viz.Recorder.start_run），execution_id 作为各次执行的分隔标记。"""
        import signals

        self.recovery = signals.RecoveryPolicy.of(recovery_mode)       # 不合法的取值在此抛出 ValueError
        rec = getattr(self, "rec", None)                                # 测试中的服务替身可能没有任务记录
        if rec is not None:
            rec.group, rec.exec_label = (str(trial_id) if trial_id else None), (str(execution_id) if execution_id else None)
        try:
            return dict(self._do(plan, speed, execute, vla_dry_run, vla_observe=bool(vla_observe)), recovery_mode=recovery_mode)
        finally:
            self.recovery = None
            if rec is not None:
                rec.group, rec.exec_label = None, None

    def cmd_vla_run(self, vla, speed=None, vla_dry_run=False, vla_observe=False, trial_id=None, execution_id=None):
        """VLA 先行：不经 plan，按顺序执行登记表中的 VLA 任务 vla（任务 id 或 id 列表；rb/vla.run_direct）。2026-12-04 起
        sail/run_task.sh --vla 的第一阶段：VLA 结束、操作员确认后再写 plan 规划其余物体。两臂须在 home、夹爪未夹持物体（同 do 中的 VLA 段，不另检查）。
        vla_dry_run、vla_observe、trial_id、execution_id 同 cmd_do。返回值格式同 cmd_do 中含 VLA 任务时（vla.do）。"""
        import vla as vla_mod

        ids = [vla] if isinstance(vla, str) else list(vla or [])
        rec = getattr(self, "rec", None)
        if rec is not None:
            rec.group, rec.exec_label = (str(trial_id) if trial_id else None), (str(execution_id) if execution_id else None)
        t_req = self._t_recv if getattr(self, "_t_recv", None) is not None else time.time()
        try:
            return vla_mod.run_direct(self, ids, speed, t_request=t_req, dry_run=bool(vla_dry_run), observe=bool(vla_observe))
        finally:
            if rec is not None:
                rec.group, rec.exec_label = None, None

    def cmd_vla_verify(self, vla, snap_id=None):
        """VLA 先行之后核对 VLA 任务 vla（任务 id 或 id 列表）的物体是否在登记表的目标格内（rb/vla.verify_in_slot，不运动）。
        snap_id 不给时先拍摄（两臂应在 home）。sail/run_task.sh --vla -y 自动登记前使用：核对不通过或无法核对的任务不登记。
        返回 {"snap_id", "results": {任务 id: {"in_slot": True / False / None, "overlap", "why"}}}。"""
        import vla as vla_mod

        ids = [vla] if isinstance(vla, str) else list(vla or [])
        sid = snap_id or self.cmd_snap()["snap_id"]
        return {"snap_id": sid, "results": vla_mod.verify_in_slot(self, sid, ids)}

    def _do(self, plan, speed=None, execute=False, vla_dry_run=False, vla_observe=False):
        """执行模型输出的任务序列 plan（格式见 task_plan.py 与 docs/plan_prompt.md）。两条臂须在 home。
        plan 含 vla 任务时按段执行（vla.do：普通任务段由 pickplace.run 执行，VLA 任务由本服务内的 vla_exec 执行），返回值格式见 vla.do；
        vla_dry_run=true 时 VLA 只采集观测与推理，不下发动作（联调用）；vla_observe=true 时 VLA 运行期间发布观测（见 cmd_do）。

        依次：格式校验 → 能力检查（plan 合法但闭环流程尚未实现的部分）→ 登记物体、选臂、排序（不带 execute=true 时到此为止，
        机械臂不运动）→ 逐项执行 → 放入后的检查（pickplace.run）。
        execute="if_clean"：规划后没有须先处理的问题（返回值 "holds" 为空）时接着执行；否则不运动，返回只规划的结果并带 "held": true。
        任一阶段不通过时返回 {"accepted": False, "stage": "format" | "capability" | "resolve" | "precheck", "errors": [...],
        "failed": [...]}，不运动；failed 为带类型的终止失败（signals.rejected：类型 <stage>_rejected），与执行中的失败格式相同；
        通过时返回 pickplace.run 的结果并带 "accepted": True（"skipped" 列出两条臂都够不到的物体，其余照常执行）。
        返回值都带 "timing"：t_request 为收到请求的时刻（epoch 秒），其余阶段时间戳见 pickplace.run；format / capability / resolve 阶段
        不通过时只有 t_request 与 t_end（返回时刻）。"""
        import pickplace
        import signals
        import task_plan as tp

        t_req = self._t_recv if getattr(self, "_t_recv", None) is not None else time.time()   # 不经 handle 直接调用（测试）时取当前时刻

        def rejected(stage: str, errors: list, timing=None, **kw) -> dict:
            return dict(kw, accepted=False, stage=stage, errors=errors, failed=signals.rejected(plan, stage, errors),
                        timing=timing or {"t_request": round(t_req, 3), "t_end": round(time.time(), 3)})

        errs = tp.validate(plan)
        if errs:
            return rejected("format", errs)
        errs = tp.unsupported(plan)
        if errs:
            return rejected("capability", errs)
        if isinstance(execute, str) and execute != "if_clean":
            raise ValueError(f"execute 须为 true / false / \"if_clean\"，收到 {execute!r}")
        if execute:
            for a in gg.ARMS:
                self.require_gripper_ok(a, False)
        if tp.has_vla(plan):
            import vla

            return vla.do(self, plan, speed, execute, t_request=t_req, dry_run=bool(vla_dry_run), observe=bool(vla_observe))
        objects, tasks, before = tp.to_run(plan)
        try:
            out = pickplace.run(self, objects, tasks, before, speed, "if_clean" if execute == "if_clean" else bool(execute),
                                instruction=plan.get("instruction"), kind="do", t_request=t_req)
        except pickplace.RegisterError as e:
            return rejected("resolve", list(e.errors))
        if not out["order"]:                                # 没有一项可执行：run 不运动、不新建任务记录
            return rejected("precheck", [f"{s['name']}：{s['reason']}（{s.get('arms')}）" for s in out["skipped"]] or ["没有可执行的任务"],
                            out["timing"], skipped=out["skipped"])
        return dict(out, accepted=True, unable=plan.get("unable") or [])

    def cmd_dest_pose(self, snap_id, point, model, text=None):
        """诊断：估计带模型的放置目标（dest_model.py）在两条臂基座系中的位姿（dest_pose.estimate），并把模型的沿口边线与
        放置位编号画到头部图像与各臂的腕部图像上。只读图像，不运动。
        point / text：放置目标在头部图像 snap_id 上的像素与文本提示（同 plan 中容器的字段）；model：模型名称。"""
        import dest_model
        import dest_pose
        import target

        mdl = dest_model.load(model)
        mask, src = target._head_mask_src(self, snap_id, point, largest=True, text=text)
        snap = self.snaps[snap_id]
        out = {"model": mdl["name"], "head_prompt": src, "arms": {}}
        for arm in gg.ARMS:
            w = float(snap["grippers"][arm])
            t0 = time.time()
            est = dest_pose.estimate(self, arm, snap_id, mask, mdl, ignore=target.gripper_ignore(self, arm, w, w))
            views = {}
            for cam, pose in (("head", None), (f"{arm}_wrist", snap["poses"][arm])):
                if cam not in snap["images"]:
                    continue
                img = cv2.cvtColor(snap["images"][cam], cv2.COLOR_RGB2BGR)
                path = self.out / "snaps" / f"{snap_id}_dest_{arm}_{cam}.jpg"
                cv2.imwrite(str(path), dest_pose.overlay(self.calib, arm, img, mdl, est["origin"], est["yaw"], pose6=pose),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                views[cam] = str(path)
            out["arms"][arm] = {**{k: v for k, v in est.items() if k != "yaw"}, "yaw_deg": round(float(np.degrees(est["yaw"])), 2),
                                "seconds": round(time.time() - t0, 2), "views": views}
        # 两条臂各自的结果换算到同一坐标系后的水平距离：两臂之间的一致性（含两次腕部手眼误差与两臂基座之间的标定误差）
        left, right = (np.asarray(out["arms"][a]["origin"], float) for a in ("left", "right"))
        d = np.asarray(self.calib.to_arm("left", "right", [left])[0], float) - right
        n = self.calib.table_n["right"]
        out["cross_arm_mm"] = round(float(np.linalg.norm(d - (d @ n) * n)) * 1e3, 1)
        return out

    def nadir_candidates(self, side: str, cam_centre, phi_step_deg: float, min_tcp_height: float, phis=None) -> list:
        """腕部相机光心位于 cam_centre、光轴垂直向下的候选法兰位姿（绕光轴每 phi_step_deg° 一个，或取 phis 列出的角度）。
        指尖（TCP）相对桌面低于 min_tcp_height 的候选被剔除。"""
        out = []
        for phi in (np.arange(0.0, 360.0, phi_step_deg) if phis is None else phis):
            pose = self.calib.flange_for_camera_nadir(side, cam_centre, np.radians(phi))
            if self.calib.height_of(side, self.calib.tcp_of(side, pose)) >= min_tcp_height:
                out.append(({"phi_deg": float(phi)}, pose))
        return out

    # ------------------------------------------------------------------ #
    # 诊断与手动操作
    # ------------------------------------------------------------------ #
    def cmd_joint_torque(self, arm):
        """读取 7 个关节电机的力矩反馈（N·m，SDK get_motor_states）。只读诊断，用于评估能否据此检测接触。"""
        drv = self.arm(arm).backend.robot
        out = []
        for i in range(1, 8):
            ms = drv.get_motor_states(i)
            out.append(None if ms is None else float(ms.msg.torque))
        return {"torque_nm": out, "gripper": {k: self.gripper_health(arm).get(k) for k in ("width_m", "force_n")}}

    def cmd_probe_down(self, arm, distance=0.03, step=0.002, settle=0.3, speed=None, holding=False, min_height=None,
                       stop_torque=None, back=True, execute=False):
        """诊断：保持姿态，TCP 沿桌面法向每次下降 step、共 distance，每步静止 settle 秒后记录关节力矩与夹爪宽度 / 夹持力。

        用于采集“下降过程中是否接触”的信号。夹持物体时 holding=true。
        min_height：本次下降允许的 TCP 最低高度 m（相对桌面，可为负），缺省使用 Limits.min_tcp_height；
        stop_torque：任一关节力矩相对起始值的变化超过该值（N·m）时停止下降；back=true 时结束后回到起始高度。
        不带 execute=true 时只返回说明。
        """
        n_steps = int(round(distance / step))
        if not execute:
            return {"note": f"将分 {n_steps} 步下降 {distance * 1000:.0f} mm；带 execute=true 执行"}
        cal, n, a = self.calib, self.calib.table_n[arm], self.arm(arm)
        base = a.get_pose()
        floor = self.lim.min_tcp_height if min_height is None else float(min_height)
        rows, t0, stopped = [], None, None
        for k in range(n_steps + 1):
            if k:
                pose = cal.flange_shift(base, -k * step * n)
                if cal.height_of(arm, cal.tcp_of(arm, pose)) < floor:
                    stopped = f"到达最低高度 {floor * 1000:.0f} mm"
                    break
                self.require_gripper_ok(arm, holding)
                a.move_p(pose, speed=speed or self.lim.default_speed)       # 诊断指令：高度下限由 min_height 给出，不经 check_target
                self.cmd_pose[arm] = np.asarray(pose, float)
                self.last_motion_end = time.time()
            time.sleep(settle)
            t = self.cmd_joint_torque(arm)
            tq = np.array([np.nan if v is None else v for v in t["torque_nm"]])
            t0 = tq if t0 is None else t0
            dev = float(np.nanmax(np.abs(tq - t0)))
            rows.append({"down_mm": round(k * step * 1000, 1),
                         "tcp_height_mm": round(cal.height_of(arm, cal.tcp_of(arm, a.get_pose())) * 1000, 1),
                         "torque_nm": np.round(tq, 3).tolist(), "dev_nm": round(dev, 3),
                         "width_mm": round(t["gripper"]["width_m"] * 1000, 2), "force_n": round(t["gripper"]["force_n"], 3)})
            if stop_torque is not None and dev > float(stop_torque):
                stopped = f"力矩变化 {dev:.3f} N·m 超过 {stop_torque} N·m"
                break
        if back:
            a.move_p(base, speed=speed or self.lim.default_speed)
            self.cmd_pose[arm] = np.asarray(base, float)
            self.last_motion_end = time.time()
        return {"executed": True, "stopped": stopped, "rows": rows}

    def cmd_look(self, arm, target, frame=None, elev=30.0, dist=0.25, az_step=20, speed=None, gripper=None, execute=False):
        """让 arm 臂的腕部相机从侧面对准 target 并拍摄（诊断 / 侧视观察）。

        target = [x, y, z]，所在基座系由 frame 给出（left / right，缺省为 arm 自己的基座系）；跨臂换算见 Calib.to_arm。
        光心高于 target 的仰角 elev（°）、距离 dist（m）；方位角每 az_step° 一个、绕光轴 0 / 90 / 180 / 270° 共 4 个转角，
        经 plan_p（含双臂避障）选手腕变化最小者。不带 execute=true 时只规划。
        执行后返回腕部 snap，以及 target 在该腕部图像中的预测像素。
        """
        cal = self.calib
        tgt = np.asarray(target, float)
        if frame and frame != arm:
            tgt = cal.to_arm(frame, arm, [tgt])[0]
        cands = []
        for az in np.arange(0.0, 360.0, az_step):
            for roll in (0.0, 90.0, 180.0, 270.0):
                cands.append(({"az_deg": float(az), "roll_deg": roll},
                              cal.flange_for_camera_lookat(arm, tgt, np.radians(az), np.radians(elev), float(dist), np.radians(roll))))
        best, results = self.choose(arm, cands)
        res = {"arm": arm, "target_in_arm_frame": tgt,
               "chosen": {k: best[k] for k in ("az_deg", "roll_deg", "pose", "q_from", "q_to", "dq_wrist", "dq_max")},
               "n_ok": sum(1 for r in results if r["ok"]), "n_total": len(results), "executed": False}
        if not execute:
            return res
        res["motion_s"] = self._motion(arm, best["pose"], gripper=gripper, speed=speed)
        snap = self.cmd_snap([f"{arm}_wrist"])
        res.update({"executed": True, "snap_id": snap["snap_id"], "raw": snap["files"][f"{arm}_wrist"]["raw"],
                    "pose": snap["poses"][arm],
                    "target_uv": cal.project_wrist(arm, snap["poses"][arm], [tgt])[0]})
        return res

    def cmd_gripper(self, arm, open=None, width_m=None, execute=False):
        """夹爪开合：open 为开合度 0~1，或 width_m 为目标宽度（m）。夹持物体时目标宽度应略小于物体宽度，
        不要设为 0：目标远小于物体时电机持续堵转，会触发过温保护并失能。"""
        a = self.arm(arm)
        wmax = a.backend.gripper_max_width_m
        if (open is None) == (width_m is None):
            raise ValueError("open 与 width_m 需且只需给出一个")
        target = float(open) if open is not None else float(width_m) / wmax
        res = {"target_open": target, "target_width_m": target * wmax, "gripper_before": self.gripper_health(arm)}
        if execute:
            a.set_gripper(target)
            self.last_motion_end = time.time()
            j = a.get_joints()
            res.update({"executed": True, "open_after": j[7], "width_after_m": j[7] * wmax,
                        "gripper_after": self.gripper_health(arm)})
        return res

    def cmd_motion_diag(self, arm):
        """只读诊断：该臂的关节读数、控制器状态（ctrl_mode / arm_status / motion_status / err_code）、robot_utils 记录的速度百分比、
        距上一条运动指令结束的时间（motion.motion_diag）。回 home 失败时同样的快照写入事件 home_failed。"""
        from motion import motion_diag

        return motion_diag(self, arm)

    def cmd_reset(self, execute=False):
        if not execute:
            return {"note": "reset 会清除故障并让两臂回到初始位置；带 execute=true 执行"}
        self.robot.reset()
        self.cmd_pose.clear()
        self.last_motion_end = time.time()
        return {"executed": True}

    def cmd_home(self, arms=None, execute=False):
        """空载回 home（motion.go_home：先规划避开立柱 / 另一臂的路径，速度为 max_speed），按 arms 的顺序逐臂执行，缺省两臂
        （先左后右）。夹爪随 home_joints 的第 8 维收拢，调用方须确认两臂均未夹持物体。不带 execute=true 时只返回各臂当前关节与
        home 的最大关节差（rad），不运动。2026-11-30 起供 SAIL 调度器在 Agent 直控结束后让两臂回 home。"""
        from motion import go_home

        sides = [arms] if isinstance(arms, str) else list(arms or gg.ARMS)
        bad = [s for s in sides if s not in gg.ARMS]
        if bad:
            raise ValueError(f"arms 只能取 {list(gg.ARMS)}，收到 {bad}")

        def gap(side):
            a = self.arm(side)
            q = np.asarray(a.get_joints(), float)[:7]
            q_home = np.asarray(a.settings.home_joints, float)[:7]
            return round(float(np.max(np.abs(q - q_home))), 4)

        before = {s: gap(s) for s in sides}
        if not execute:
            return {"note": "空载回 home；带 execute=true 执行", "max_dq_rad": before}
        t0 = time.time()
        for s in sides:
            go_home(self, s, self.lim.max_speed)
        return {"executed": True, "max_dq_rad_before": before, "max_dq_rad_after": {s: gap(s) for s in sides},
                "seconds": round(time.time() - t0, 2)}

    # ------------------------------------------------------------------ #
    # robot_utils 直控（条件 a，sail.SailRunner._direct）：Agent 只看到 robot_utils 的接口（法兰位姿 [x, y, z, roll, pitch, yaw]、关节角），
    # 不经过桌面坐标换算（psi / tilt）、接近姿态选择、绕行规划等抓放逻辑。指令是 robot_utils 对应方法的直接调用；逆解、限位、桌面、
    # 与另一臂和立柱 / 相机外壳的避障由 robot_utils 完成。对 Agent 不可见的安全防线与 move_tcp 相同（check_target：速度上限、TCP 高度、
    # 工作空间、单次位移），目标位姿（move_j 为 fk_pose 算出的法兰位姿）先过这一关。
    # ------------------------------------------------------------------ #
    def ru_check(self, side: str, pose=None, joints=None, speed=None) -> dict:
        if (pose is None) == (joints is None):
            raise ValueError("pose 与 joints 需且只需给出一个")
        a = self.arm(side)
        if pose is None:
            q = np.asarray(joints, float).ravel()
            if q.size not in (7, 8):
                raise ValueError(f"joints 需为 7 个关节角（或再加夹爪开合度共 8 个），收到 {q.size} 个")
            pose = a.fk_pose(q[:7])
            if pose is None:
                raise RuntimeError("无法由关节角计算末端位姿，拒绝运动")
        pose = np.asarray(pose, float).ravel()
        if pose.size != 6 or not np.all(np.isfinite(pose)):
            raise ValueError(f"pose 需为 6 个有限数 [x, y, z, roll, pitch, yaw]，收到 {pose.tolist()}")
        return {"pose": pose, **self.check_target(side, pose, speed)}

    def cmd_ru_info(self):
        """robot_utils 的碰撞模型与基本参数（条件 a 的参考文件）：collision 配置（右臂基座位姿、立柱 / 相机外壳、安全距离、腕部相机支架、
        轨迹模型）、速度上限与缺省速度、夹爪最大开口。"""
        return {"collision": self.ru_collision, "max_speed": self.lim.max_speed, "default_speed": self.lim.default_speed,
                "gripper_max_width_m": {s: float(self.arm(s).backend.gripper_max_width_m) for s in gg.ARMS}}

    def cmd_ru_plan_p(self, arm, pose):
        """robot_utils plan_p：只求解不运动，返回 move_p(pose) 将下发的目标关节角。"""
        c = self.ru_check(arm, pose=pose)
        return {"joints": np.asarray(self.arm(arm).plan_p(c["pose"]), float)[:7]}

    def cmd_ru_plan_l(self, arm, pose):
        """robot_utils plan_l：只规划不运动，返回 move_l(pose) 的路径点数与终点关节角。"""
        c = self.ru_check(arm, pose=pose)
        path = np.asarray(self.arm(arm).plan_l(c["pose"]), float)
        return {"waypoints": int(len(path)), "end_joints": path[-1][:7]}

    def cmd_ru_move_p(self, arm, pose, gripper=None, speed=None, execute=False):
        c = self.ru_check(arm, pose=pose, speed=speed)
        if execute:
            self.execute_pose(arm, c["pose"], gripper, speed)
        return {"executed": bool(execute)}

    def cmd_ru_move_l(self, arm, pose, gripper=None, speed=None, execute=False):
        c = self.ru_check(arm, pose=pose, speed=speed)
        if execute:
            self.arm(arm).move_l(c["pose"], gripper=gripper, speed=speed or self.lim.default_speed)
            self.cmd_pose[arm] = c["pose"]
            self.last_motion_end = time.time()
        return {"executed": bool(execute)}

    def cmd_ru_move_j(self, arm, joints, speed=None, execute=False):
        """joints：7 个关节角，或 7 个关节角加夹爪开合度（8 个；7 个时夹爪不变）。"""
        self.ru_check(arm, joints=joints, speed=speed)
        q = np.asarray(joints, float).ravel()
        if execute:
            self.arm(arm).move_j(q if q.size == 8 else np.r_[q, np.nan], speed=speed or self.lim.default_speed)
            self.cmd_pose.pop(arm, None)
            self.last_motion_end = time.time()
        return {"executed": bool(execute)}

    def cmd_ru_set_gripper(self, arm, openness, execute=False):
        """robot_utils set_gripper：开合度 0（闭合）~1（张开）。"""
        return self.cmd_gripper(arm, open=openness, execute=execute)

    def cmd_estop(self):
        self.robot.emergency_stop()
        return {"executed": True}

    def cmd_vla_stop(self, run=None, action=None, reason=None):
        """调度器的 VLA 监测接管（sail/ 的 VlaAgentMonitor 判定 stop / done）：只结束正在运行的 VLA（vla_exec 停止下发，结果为 aborted；
        vla.execute_vla 随后放下夹持的工具或物体后回 home，见 vla.release_in_place），不是硬件急停；没有正在运行的 VLA 时不做任何操作，绝不改为急停。
        handle 中不等待正在执行的 do。2026-12-01 移植：new_4090 副本向独立的 VLA 进程发送 SIGINT，feat/vla 的 VLA 在本服务内运行，
        改为结束 vla_exec 的执行。
        run：Agent 判定所针对的观测目录名（<时分秒>_<任务>_<k>_obs）。给出且与正在运行的 VLA 不符时不停止：判定期间该次运行已经结束、
        下一次 VLA 已经开始，按旧观测作出的判定不能停止新的运行。action / reason：Agent 的判定与理由，记入 VLA 结果的 takeover。"""
        runner = getattr(self, "vla_runner", None)
        if runner is None:
            return {"executed": False, "vla_stopped": False, "note": "没有正在运行的 VLA，不执行硬件急停"}
        current = getattr(runner, "observation_run", None)
        if run is not None and current != run:
            return {"executed": False, "vla_stopped": False,
                    "note": f"正在运行的 VLA（观测目录 {current}）不是判定所针对的 {run}，不停止"}
        takeover = {"action": action, "reason": reason, "run": run, "wall_s": time.time()}
        if runner.request_stop(f"Agent 监测接管（vla_stop 指令{'，' + str(action) if action else ''}）", takeover=takeover):
            return {"executed": True, "vla_stopped": True}
        return {"executed": False, "vla_stopped": False, "note": "VLA 已经结束，不执行硬件急停"}

    def cmd_clear_estop(self):
        self.robot.clear_emergency_stop()
        return {"executed": True}

    def cmd_shutdown(self, execute=False):
        if not execute:
            return {"note": "shutdown 会让两臂回到初始位置后失能并退出服务；带 execute=true 执行"}
        self.robot.shutdown()
        self.stop_event.set()
        return {"executed": True}

    # ------------------------------------------------------------------ #
    def handle(self, req: dict) -> dict:
        cmd = req.pop("cmd", None)
        fn = getattr(self, f"cmd_{cmd}", None)
        if fn is None:
            return {"ok": False, "error": f"未知指令 {cmd!r}"}
        t0 = time.time()
        try:
            if cmd in ("estop", "ping", "rec_note", "vla_stop"):
                # rec_note 只写任务记录（Recorder 自带锁）、vla_stop 只结束正在运行的 VLA：都须在 do 执行期间生效，不等待 self.lock
                data = fn(**req)
            else:
                with self.lock:
                    self._t_recv = t0               # 收到本条请求的时刻（cmd_do 写入返回值的 timing）；持有锁时只有一条指令在执行
                    try:
                        data = fn(**req)
                    finally:
                        self._t_recv = None
            resp = {"ok": True, "data": jsonable(data)}
        except Exception as e:  # noqa: BLE001
            log.warning("%s 失败：%s", cmd, traceback.format_exc())
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        resp["seconds"] = round(time.time() - t0, 3)
        with open(self.out / "cmds.jsonl", "a") as f:
            f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "cmd": cmd, "args": jsonable(req),
                                "ok": resp["ok"], "error": resp.get("error"), "seconds": resp["seconds"]},
                               ensure_ascii=False) + "\n")
        return resp


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        line = self.rfile.readline()
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            resp = {"ok": False, "error": f"请求不是合法 JSON：{e}"}
        else:
            resp = self.server.service.handle(req)
        self.wfile.write((json.dumps(resp, ensure_ascii=False) + "\n").encode())


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main() -> None:
    ap = argparse.ArgumentParser(description="llm_grasp rb 端常驻服务：连接机械臂与相机，经 unix socket 接收指令。启动时不移动机械臂。")
    ap.add_argument("--config", default=str(Path.home() / "yp_ws/src/robot_utils/configs/nero_dual_4090_1.yaml"),
                    help="robot_utils 配置文件")
    ap.add_argument("--calib", default=gg.DEFAULT_CALIB,
                    help="标定文件：统一标定文件 .yaml（robot_calib 导出，同时交给 robot_utils，get_pose / move_p 使用其中的"
                         "标定后运动学）或 nero_calib 的 calibration.json（旧格式，名义运动学）")
    ap.add_argument("--tcp", default=None,
                    help="TCP 偏移覆盖文件（缺省 rb/tcp_override.json，只用于旧格式标定：它是名义运动学下的直尺修正；"
                         "统一标定文件使用其中的 TCP，显式给出本参数时才覆盖）")
    ap.add_argument("--out", default=None, help="日志与图像目录；缺省 ../logs/<时间戳>")
    ap.add_argument("--sock", default=SOCK, help="unix socket 路径")
    ap.add_argument("--max-speed", type=float, default=Limits.max_speed, help="运动速度上限（比例）")
    ap.add_argument("--gripper-masks", default=None,
                    help="本机的夹爪掩码目录（含 left_<间距 mm>.png、right_<间距 mm>.png 等分档掩码，见 gripper_masks/README.md）；"
                         "缺省 rb/gripper_masks（rb 上拍摄）。夹爪与腕部相机的相对位置因机器而异，其他机器须使用本机拍摄的掩码")
    ap.add_argument("--gripper-force", type=float, default=2.0,
                    help="夹爪力上限 N（覆盖配置中的 arms.<side>.gripper_force_n，robot_utils 缺省 5 N；2026-11-16 以 5 N 夹扁了瓶子，改为 2 N）")
    args = ap.parse_args()

    out = Path(args.out) if args.out else HERE.parent / "logs" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(out / "server.log"), logging.StreamHandler()])
    # 夹爪掩码目录在连接机械臂之前检查
    gm_dir = Path(args.gripper_masks).resolve() if args.gripper_masks else HERE / "gripper_masks"
    gm_missing = [side for side in gg.ARMS if not any(gm_dir.glob(f"{side}_*.png"))]
    if gm_missing:
        raise SystemExit(f"夹爪掩码目录 {gm_dir} 中没有 {'、'.join(gm_missing)} 的分档掩码（<arm>_<间距 mm>.png）")
    log.info("夹爪掩码目录 %s", gm_dir)
    unified = Path(args.calib).suffix.lower() in (".yaml", ".yml")
    tcp_path = Path(args.tcp) if args.tcp else (None if unified else HERE / "tcp_override.json")
    if unified and not args.tcp and (HERE / "tcp_override.json").exists():
        log.info("统一标定文件：不读取 tcp_override.json（名义运动学下的修正），使用标定文件中的 TCP")
    tcp_override = json.loads(tcp_path.read_text()) if tcp_path is not None and tcp_path.exists() else None
    calib = gg.Calib(args.calib, tcp_override)
    log.info("标定 %s（%s，version %s），TCP %s", calib.path, calib.mode, calib.version,
             {k: np.round(v, 4).tolist() for k, v in calib.tcp.items()})

    import yaml
    from robot_utils import create_robot_from_dict

    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    # 统一标定文件：robot_utils 使用同一文件中的标定后运动学（get_pose 由关节读数计算、move_p 按其求逆解），
    # 与本服务使用的手眼、头部外参配套；旧格式时 robot_utils 不得配置其他标定文件
    if calib.mode == "unified":
        raw["calibration"] = str(Path(calib.path).resolve())
    elif raw.get("calibration"):
        raise SystemExit(f"robot_utils 配置含 calibration（{raw['calibration']}），但 --calib 为旧格式 {calib.path}："
                         "两者运动学不配套，请改用统一标定文件")
    # 整臂与固定物的安全距离：已标定模式下调低（见 STATIC_MARGIN_CALIB / LINE_MARGIN_CALIB）；直线运动的一项只在 robot_utils 支持时传入
    try:
        from robot_utils import collision as _ru_collision
        line_key = "line_obstacle_margin" in getattr(_ru_collision, "_ROOT_KEYS", ())
    except Exception:  # noqa: BLE001
        line_key = False
    over = collision_overrides(raw.get("collision"), calib.mode == "unified", line_key)
    if over:
        raw["collision"].update(over)
        log.info("已标定模式：robot_utils collision 的安全距离覆盖为 %s（配置文件值 obstacle_margin 另见 %s）", over, args.config)
    for side, spec in (raw.get("arms") or {}).items():
        spec["gripper_force_n"] = args.gripper_force
        # pinocchio_clik 的桌面高度改用标定桌面（缺省 0 比 rb 实际桌面高约 1.7 cm，会拒绝贴近桌面的抓取位）
        ik = spec.get("ik")
        ik = {"type": ik} if isinstance(ik, str) else dict(ik or {})
        if ik.get("type") == "pinocchio_clik":
            tp_, tn_ = np.asarray(calib.table_p[side], float), np.asarray(calib.table_n[side], float)
            if table_normal_supported():
                # 逆解的桌面检查按标定的桌面平面（点 + 法向）计算。此前只传桌面点的 z、按水平面检查：2026-12-01 new_4090 右臂桌面法向
                # (-0.0024, 0.021, 1)，托盘右后方（距右臂基座 0.44 m）真实桌面比该水平面低 4.9 mm，按真实桌面留 2 mm 的抓取位被判为
                # 低于桌面 3 mm，细长遥控器两次“各接近姿态的抓取位都没有逆解”；左臂前方真实桌面比水平面高约 7 mm，检查偏松。
                # robot_utils 的平面过 (0, 0, table_z)：取标定平面在基座原点正下方的高度
                ik["table_z"] = round(float(tp_ @ tn_ / tn_[2]), 5)
                ik["table_normal"] = [round(float(v), 6) for v in tn_]
            else:
                ik["table_z"] = round(float(tp_[2]), 4)
            # 指尖允许降到桌面：逆解的桌面间距（碰撞网格最低点到桌面）相应放宽，留 3 mm 覆盖夹爪网格与实测 TCP 的差异
            ik["table_margin"] = TABLE_MARGIN
            if IK_PREFILTER and prefilter_supported():
                ik["prefilter"] = True
            if IK_ANALYTIC_SEEDS and analytic_seeds_supported():
                ik["analytic_seeds"], ik["analytic_fallback"] = True, 0
            if IK_TRACK_LIMIT_AVOID and track_limit_avoid_supported():
                ik["track_limit_avoid"] = True
            if IK_ANALYTIC_DIRECT and analytic_direct_supported():
                ik["analytic_direct"] = True
            spec["ik"] = ik
    log.info("robot_utils 逆解的不可达预筛选（ik.prefilter）、解析初值（ik.analytic_seeds）、直线跟踪限位回避（ik.track_limit_avoid）与闭式解直接求解"
             "（ik.analytic_direct）：%s",
             {side: {k: bool((spec.get("ik") or {}).get(k)) for k in ("prefilter", "analytic_seeds", "track_limit_avoid", "analytic_direct")}
              for side, spec in (raw.get("arms") or {}).items()
              if isinstance(spec.get("ik"), dict)})
    robot = create_robot_from_dict(raw)
    robot.connect()
    log.info("已连接并使能（未移动）；夹爪力上限 %.1f N；预览 %s", args.gripper_force, robot.preview_url)

    service = Service(robot, calib, out, Limits(max_speed=args.max_speed), replay_root=HERE.parent / "replays",
                      gripper_mask_dir=gm_dir)
    service.ru_collision = jsonable(raw.get("collision"))     # 条件 a 的参考信息（ru_info）：含已覆盖的安全距离
    service.grip_force_default = {side: float(args.gripper_force) for side in gg.ARMS}   # 每件物体可另行指定（clear 的 force_n）
    service.state_dir = HERE.parent / "state"           # 容器估计的缓存：服务重启后沿用（标定或 TCP 改变时不用）
    service.rec.preview_url = robot.preview_url
    # 头部录像：每次任务从开始到结束录制头部相机（见 viz.CameraVideo）；LLM_GRASP_HEAD_VIDEO=0 关闭
    if os.environ.get("LLM_GRASP_HEAD_VIDEO", "1") == "0" or "head" not in (raw.get("cameras") or {}):
        log.info("头部录像：不录制（%s）；回放目录 %s", "LLM_GRASP_HEAD_VIDEO=0" if os.environ.get("LLM_GRASP_HEAD_VIDEO") == "0"
                 else "配置中没有头部相机", service.rec.root)
    else:
        import viz
        from robot_utils import CameraName

        head = CameraName("head")
        service.rec.head_source = lambda: robot.get_image(head)
        enc = viz.ffmpeg_h264()
        log.info("头部录像：%s；回放目录 %s", f"H.264（{enc}）" if enc else "VP8（未找到支持 libx264 的 ffmpeg）", service.rec.root)
    # 腕部录像（2026-12-05 起）：配置中的左、右腕部相机各录一路，与头部录像同时开始、同时停止，原始分辨率；LLM_GRASP_WRIST_VIDEO=0 关闭
    import viz

    wrist_cams = [c for c in viz.WRIST_CAMS if c in (raw.get("cameras") or {})]
    if os.environ.get("LLM_GRASP_WRIST_VIDEO", "1") == "0" or not wrist_cams:
        log.info("腕部录像：不录制（%s）", "LLM_GRASP_WRIST_VIDEO=0" if os.environ.get("LLM_GRASP_WRIST_VIDEO") == "0"
                 else "配置中没有腕部相机")
    else:
        from robot_utils import CameraName

        service.rec.wrist_sources = {c: (lambda cam=CameraName(c): robot.get_image(cam)) for c in wrist_cams}
        log.info("腕部录像：%s", "、".join(wrist_cams))
    ap_port = 7091
    try:
        import motion
        import viz

        try:                                                # 网页三维视图的几何常数：计算失败只影响网页显示
            service.rec.geom = viz.geom_from_calib(calib, gripper={
                "finger_t": motion.FINGER_T, "finger_w": motion.FINGER_W, "finger_len": motion.FINGER_LEN, "body_back": motion.BODY_BACK,
                "body_half": motion.BODY_HALF, "body_depth": motion.BODY_DEPTH})
        except Exception:  # noqa: BLE001
            log.exception("网页三维视图的几何常数计算失败（不影响任务执行）")
        viz.VizServer(service.rec, port=ap_port)
        log.info("任务查看网页：http://%s:%d/", robot.preview_url.split("//")[-1].split(":")[0] if robot.preview_url else "<本机 IP>", ap_port)
    except OSError as e:
        log.warning("任务查看网页启动失败（端口 %d）：%s", ap_port, e)
    sock = Path(args.sock)
    if sock.exists():
        sock.unlink()
    server = Server(str(sock), Handler)
    server.service = service

    def stop(*_):
        service.stop_event.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    log.info("监听 %s，输出目录 %s", sock, out)
    try:
        while not service.stop_event.wait(0.5):
            pass
    finally:
        server.shutdown()
        server.server_close()
        sock.unlink(missing_ok=True)
        robot.close()            # 只断开连接，不移动、不失能
        log.info("服务已退出")


if __name__ == "__main__":
    main()
