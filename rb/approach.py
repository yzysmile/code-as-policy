"""闭环接近：机械臂朝目标运动的同时，用腕部相机逐帧跟踪并定位目标，持续修正运动目标；估计稳定后转到预抓取位。

    初始化（机械臂运动中）  头部掩码 → 占地估计 → 在腕部图像里选出目标并开始跟踪（_Init，后台线程）
    观察 / 接近阶段         每帧：跟踪 → 一致性检查 → 定位（estimate.py）→ 估计的中心偏离当前运动目标超过 RETARGET 时重新下发目标
    末段修正                到达预抓取位后用两指之间看到的目标修正 TCP 的水平位置与开合方向，对准后结束。不抓取。

途中不设停点。任何一步异常时取消运动（保持在当前位置）并结束跟踪会话。
相关模块：target.py（目标识别）、poses.py（姿态选择与路径规划）、motion.py（路径检查与下发）、pickplace.py（抓取、搬运、任务）。
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import hull as hl
from estimate import CuboidEstimator
from motion import FINGER_W, GRIP_CLOSED_W, OPEN_NEAR, PathError, TIMEOUT, _hz, checked_move, grip_hit, set_grip, wsched
from target import (
    HEAD_AXIS_TOL, InitError, ROUND_RATIO, SITE_LOCAL_R, SLENDER_RATIO, TWO_PLANE_RES, _frame_snap, _latest_frame, _mask_points, _visible, aim_foot,
    axis_gap_deg, coarse_estimate, grasp_site, grip_axis, grip_flags, grip_span, gripper_ignore, head_axis, init_point, shape_class, site_edges,
    two_plane_region,
)
from poses import OPEN_MARGIN, PlanError, SIDE_BACK2, any_dir, fits_gripper, open_width, pg_tcp, plan_approach, plan_pregrasp

OPEN_STEP = 0.005                  # 接近途中再次张大夹爪的最小增量 m（估计逐帧小幅变化时不反复下发）

# 诊断日志：闭环接近的异常与每次接近的摘要写入 server.log（logger "approach"）；逐帧细节仍在任务记录的 frames.json
log = logging.getLogger("approach")


LATENCY = 0.015                    # 腕部图像时间戳相对其内容对应的位姿时间戳的延迟 s（2026-11-12 实测 15 ± 25 ms）
RETARGET = 0.006                   # 估计的中心偏离当前运动目标超过该值时重新下发目标 m
PLAUS_K, PLAUS_ADD = 1.15, 0.01    # 估计的顶面高度超过 模型上限 × K + ADD 时判为不合理，改用模型范围中值
#                                    （2026-11-13 橙子：模型 6~8 cm，立方体模型拟合为 10.7 cm，两指在橙子顶面以上闭合）
STABLE_N, STABLE_TOL = 3, 0.003    # 俯视精修后，最近 N 次估计的中心两两相差不超过 TOL 即认为稳定
CAM_H_MIN = 0.36                   # 观察位光心相对桌面的最低高度 m

SETTLE = 0.4                       # 到位后继续观察的最长时间 s
FINAL_TOL = 0.004                  # 末段修正：当前帧给出的中心与 TCP 目标的水平偏差不超过该值即认为对准 m（两指每侧余量 1.5 cm；
#                                    3 mm 时橙子的偏差停在 3.0 mm 附近，反复判为未对准）
FINAL_MAX = 6                      # 末段修正的次数上限
TURN_MAX = 2                       # 接近途中转向长边（turn_to_long_axis）的尝试次数上限
TURN_GAP = 0.5                     # 两次转向尝试之间的最短间隔 s（估计逐帧更新）


class PoseSampler:
    """后台以约 100 Hz 记录法兰位姿与两指间距，供按图像时间戳查询。"""

    def __init__(self, arm, period: float = 0.008, keep: int = 600):
        self.arm, self.period = arm, period
        self.wmax = float(arm.backend.gripper_max_width_m)
        self.buf: deque = deque(maxlen=keep)
        self.wbuf: deque = deque(maxlen=keep)
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                t = time.time()
                self.buf.append((t, np.asarray(self.arm.get_pose(), float)))
                self.wbuf.append((t, float(self.arm.get_joints()[7]) * self.wmax))
            except Exception:  # noqa: BLE001  状态暂时过期：跳过这一次
                pass
            time.sleep(self.period)

    def width_range(self, t0: float, t1: float) -> tuple:
        """[t0, t1] 内两指间距的最小值与最大值 m（没有记录时取最近一次）。"""
        ws = [w for t, w in list(self.wbuf) if t0 <= t <= t1]
        if not ws:
            ws = [self.wbuf[-1][1]] if self.wbuf else [float(self.arm.get_joints()[7]) * self.wmax]
        return min(ws), max(ws)

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join(timeout=1.0)

    def at(self, t: float) -> np.ndarray:
        buf = list(self.buf)
        if not buf:
            return np.asarray(self.arm.get_pose(), float)
        return min(buf, key=lambda s: abs(s[0] - t))[1]

    def latest(self) -> np.ndarray:
        return self.buf[-1][1] if self.buf else np.asarray(self.arm.get_pose(), float)

    def still(self, window: float = 0.25, tol: float = 5e-4) -> bool:
        buf = [p for t, p in list(self.buf) if t >= time.time() - window]     # 先复制：记录线程同时在追加，直接遍历会抛出“deque mutated during iteration”
        return len(buf) >= 5 and float(np.linalg.norm(buf[-1][:3] - buf[0][:3])) < tol


class MotionRecorder:
    """后台记录运动过程（网页回放用）：每 period 秒取一帧腕部图像，连同关节角、TCP、两指间距写入当前物体的帧列表。
    run() 的跟踪循环在记录帧时（svc._loop_frame_t 在 0.3 s 以内）跳过。阶段名称取 svc._motion_phase（缺省为“运动”）。
    用法：with MotionRecorder(svc, arm): ...（记录在当前物体 rec.obj_start 之后开始）。"""

    def __init__(self, svc, arm: str, period: float = 0.2):
        self.svc, self.arm, self.period = svc, arm, period
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        svc, cal = self.svc, self.svc.calib
        a = svc.arm(self.arm)
        cam, last_ts = f"{self.arm}_wrist", 0.0
        wmax = float(a.backend.gripper_max_width_m)
        while not self._stop.wait(self.period):
            if time.time() - getattr(svc, "_loop_frame_t", 0.0) < 0.3:
                continue
            try:
                f = _latest_frame(svc, cam, last_ts)
                if f is None:
                    continue
                last_ts = f.timestamp
                q = np.asarray(a.get_joints(), float)
                pose = np.asarray(a.get_pose(), float)
                Tc = cal.wrist_cam_T(self.arm, pose)
                svc.rec.frame(f.image, {"t": svc.rec.t_obj(f.timestamp), "phase": getattr(svc, "_motion_phase", None) or "运动",
                                        "motion": True, "tracked": False, "contour": [], "tcp": cal.tcp_of(self.arm, pose),
                                        "goal_tcp": None if svc.cmd_pose.get(self.arm) is None else cal.tcp_of(self.arm, svc.cmd_pose[self.arm]),
                                        "cam": Tc[:3, 3], "cam_axis": Tc[:3, 2], "joints": q[:7], "width_mm": round(float(q[7]) * wmax * 1e3, 1)})
            except Exception:  # noqa: BLE001  记录失败不影响运动
                continue

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join(timeout=1.0)


def stamp(svc, key: str) -> None:
    """把 key 第一次出现的时刻（time.time()，epoch 秒）记入 svc._stamps；svc._stamps 为 None 或不存在时不记录。
    pickplace.run 在每件物体（及观察容器）开始时把 svc._stamps 置为 {}、结束后取出，写入返回值与任务记录的阶段时间戳（timing）；
    只记录，不影响运动。键：motion_phase 的阶段名称（“规划”“下探”“释放”等）与 approach.run 的 "motion" / "pregrasp"。"""
    st = getattr(svc, "_stamps", None)
    if st is not None:
        st.setdefault(key, time.time())


def motion_phase(svc, name: Optional[str]):
    """设置 MotionRecorder 记录的阶段名称，并记录该阶段第一次开始的时刻（stamp，键为阶段名称）。"""
    svc._motion_phase = name
    if name:
        stamp(svc, name)


SPREAD_MIN = 20.0                  # 视线方向两两之间的最大夹角不小于该值时，认为高度、深度、宽度可以同时确定 °（见 estimate.spread_deg）
INIT_TIMEOUT = 8.0                 # 机械臂到达目标上方后仍没有完成跟踪初始化的最长等待 s
DESCEND_XY = 0.03                  # 过渡点：TCP 距目标的水平距离小于该值时，转向预抓取位（竖直下降）m

INIT_AREA_PX = 1500                # 初始化所用掩码的最小面积 px：更小时（目标离相机远）等机械臂再靠近一些
TRACK_FRAMES = 80                  # 每个跟踪会话的帧数上限；用完后从当前帧的掩码重新开始（会话启动耗时：40 帧 0.7 s，100 帧 1.6 s）
FINAL_WAIT = 1.5                   # 到达预抓取位后等待末段修正的最长时间 s
ARRIVE_TOL = 0.003                 # 到位判据：法兰位置距当前运动目标不超过该值 m，且已静止（PoseSampler.still）
STALL_LOG_S = 1.0                  # 机械臂已静止、但距当前运动目标仍超过 ARRIVE_TOL 持续该时长 s 时记录一次 goal_not_reached（只记录，不改变行为）


class _Init(threading.Thread):
    """后台跟踪初始化：在最新一帧上选出目标并启动跟踪会话；目标不可见、太小或选不出时换下一帧重试。
    机械臂同时在运动；跟踪器对 1.4 s 以内的帧间间隔没有影响（2026-11-12 实测 IoU ≥ 0.97）。
    ign_at(ts)：图像时间戳 ts 时的夹爪遮挡区域（按两指间距选取，见 gripper_ignore）。"""

    def __init__(self, svc, arm, t, h0, ign_at, head_img, ps, coarse_pts, tdir):
        super().__init__(daemon=True)
        self.svc, self.arm, self.t, self.h0 = svc, arm, t, h0
        self.ign_at, self.head_img, self.ps, self.coarse_pts, self.tdir = ign_at, head_img, ps, coarse_pts, tdir
        self.result, self.error, self.tries, self.why = None, None, 0, "目标尚未进入视野"
        self.halt = threading.Event()

    def run(self):
        svc, arm, cal = self.svc, self.arm, self.svc.calib
        cam, rec = f"{arm}_wrist", self.svc.rec
        last_ts = 0.0
        try:
            while not self.halt.is_set():
                f = _latest_frame(svc, cam, last_ts)
                if f is None:
                    time.sleep(0.02)
                    continue
                last_ts = f.timestamp
                pose = self.ps.at(f.timestamp - LATENCY)
                ign = self.ign_at(f.timestamp)
                if not _visible(svc, arm, pose, self.t, ign):
                    self.why = "目标不在腕部图像内"
                    time.sleep(0.06)
                    continue
                uv = np.clip(cal.project_wrist(arm, pose, self.coarse_pts), [0, 0], [ign.shape[1] - 1, ign.shape[0] - 1])
                if cv2.contourArea(cv2.convexHull(np.rint(uv).astype(np.int32).reshape(-1, 1, 2))) < 0.6 * INIT_AREA_PX:
                    self.why = "目标在图像中太小"
                    time.sleep(0.06)
                    continue
                self.tries += 1
                sid = _frame_snap(svc, arm, f.image, pose, f.timestamp)
                try:
                    init = init_point(svc, arm, sid, self.t["fp"], self.h0, ign, self.t["head_mask"], self.head_img,
                                      h_up=self.t.get("h_up"), text=self.t.get("wrist_text"), convex=self.t.get("container", False))
                except InitError as e:
                    rec.init(f.image, dict(e.data, ok=False, msg=str(e)[:200]))
                    self.why = str(e)[:160]
                    time.sleep(0.1)
                    continue
                ok = init["area"] >= INIT_AREA_PX
                rec.init(f.image, dict(init, ok=ok, msg="" if ok else "目标太小"))
                if not ok:
                    self.why = f"选中的掩码只有 {init['area']} px"
                    continue
                t_tr = time.time()
                tr = svc.track_start(svc.snaps[sid]["files"][cam]["raw"], [init["points"]], out_dir=str(self.tdir), n_frames=TRACK_FRAMES)
                a0 = 0 if tr["masks"][0] is None else int(svc.load_mask(tr["masks"][0]).sum())
                if not 0.5 * init["area"] <= a0 <= 2.0 * init["area"]:
                    svc.track_stop(tr["sid"])
                    rec.event("track_start_rejected", area0=a0, area=init["area"])
                    self.why = f"跟踪器第 0 帧的掩码面积 {a0} px 与所选目标 {init['area']} px 不符"
                    continue
                rec.event("track_start", seconds=round(time.time() - t_tr, 3), area0=a0, tries=self.tries)
                self.result = {"sid": tr["sid"], "init": init, "pose": pose, "mask": svc.load_mask(tr["masks"][0]), "ts": f.timestamp}
                return
        except Exception as e:  # noqa: BLE001
            self.error = e


REJECT_RESEED = 3                  # 连续该数目的帧与当前估计不一致（见 CuboidEstimator.CONSIST_MIN）时，按当前估计重新选出目标并重启跟踪
FREEZE_VIEWS, FREEZE_WIN, FREEZE_TOL = 10, 1.0, 0.01


# 估计可信且至少 FREEZE_VIEWS 个视角后，最近 FREEZE_WIN 秒内的长、宽、顶面高度两两相差不超过 FREEZE_TOL 即冻结（之后只更新中心与朝向）。
# 相邻帧视角几乎相同，只看连续几帧会过早冻结（2026-11-13 橙子：开始跟踪 0.35 s 后冻结了错误的高度）


PRE_TOL = 0.03                     # 预先规划（pickplace.plan_next）的起点与当前关节角的最大偏差不超过该值（rad）时沿用其结果


SITE_N = 3                         # 抓取点偏移取最近该数目个可用帧的中位数
SITE_HYST = 0.005                  # 抓取点偏移变化超过该值（m）才更新运动目标，避免各帧的微小差异引起反复修正
SITE_WIN_PAD, SITE_WIN_MIN, SITE_WIN_MAX = 0.01, 0.02, 0.05   # 模型指定部位时，末段选点的搜索半径 = 部位半长 + SITE_WIN_PAD，限制在 [SITE_WIN_MIN, SITE_WIN_MAX] m


def aim_inputs(t: dict) -> tuple:
    """接近路径规划的瞄准点与粗定位估计：模型指定了抓取部位时瞄准部位的中点（target.aim_foot），否则为物体占地中心。"""
    foot = aim_foot(t)
    return foot, coarse_estimate(dict(t, foot=foot))


def plan_inputs(svc, t: dict, obstacles) -> tuple:
    """run() 规划接近路径的输入：(瞄准点的垂足, 粗定位估计, 需要避开的全部物体（另加 svc.path_extra 中不重名者，即容器）)。
    预先规划下一件（pickplace.plan_next）在搬运开始时调用 aim_inputs，两者的规划输入一致。"""
    names_ = {o["name"] for o in obstacles}
    obs = list(obstacles) + [o for o in (getattr(svc, "path_extra", None) or []) if o["name"] not in names_]
    return (*aim_inputs(t), obs)


def run(svc, arm: str, t: dict, speed=None, execute: bool = True, pregrasp: bool = True, obstacles=(), mode: str = "auto",
        pre: Optional[dict] = None) -> dict:
    """闭环接近目标 t（make_target 的返回值）。

    pregrasp=True（抓取）：立即朝目标上方运动；路径走廊内有较高的物体（包括容器）时先到其上方的过渡点，再竖直降到预抓取位。
        途中两指闭合到 GRIP_CLOSED_W，TCP 距预抓取位 OPEN_NEAR 以内时张开到下探宽度（目标在开合方向上的宽度 + 2 × OPEN_MARGIN）。
        运动开始的同时，后台在最新一帧上选出目标并启动跟踪（_Init）；之后每帧：跟踪 → 一致性检查 → 定位（立方体模型，任意视角）→
        估计的中心或高度上界变化时平移运动目标。到达预抓取位后用两指之间看到的目标修正水平位置与开合方向（末段修正）。
        视线方向的最大夹角达到 SPREAD_MIN 之前，高度上界取模型范围与估计中较大者；估计收敛后冻结尺寸与高度。
    pregrasp=False（容器）：夹爪完全张开，移到相机正对容器上方的位置，估计稳定或到位后停住，返回估计。
    obstacles：需要避开的已登记物体；另加 svc.path_extra（容器）中不重名者。
    pre：上一件搬运期间预先算好的接近规划（pickplace.plan_next 的返回值）。其起点 pre["q0"] 与当前关节角相差不超过 PRE_TOL
    时直接采用 pre["pg"]，不再规划（事件 plan_reused）；否则照常规划。
    """
    import concurrent.futures as cf

    import viz

    t_start = time.time()
    cal, n, a = svc.calib, svc.calib.table_n[arm], svc.arm(arm)
    cam = f"{arm}_wrist"
    rec = svc.rec                                           # 记录由调用者开始与结束（clear / cmd_servo / cmd_take）
    if execute:
        motion_phase(svc, "规划")                             # 到下发第一个运动目标（下方 motion_phase(svc, phase)）之前只做规划，机械臂不动
    horiz = lambda v: float(np.linalg.norm(v - (v @ n) * n))  # noqa: E731
    foot_of = lambda p: np.asarray(p, float) - cal.height_of(arm, np.asarray(p, float)) * n  # noqa: E731
    e1, e2 = hl._horizontal_basis(n)
    fp, h0, foot, h_up0 = t["fp"], float(t["h0"]), np.asarray(t["foot"], float), float(t["h_up"])
    t = dict(t, container=not pregrasp)                     # 观察容器：跟踪初始化按候选掩码的凸包比较（见 init_point convex）
    lim = svc.lim
    max_open = float(a.backend.gripper_max_width_m)
    foot, coarse_r, obstacles = plan_inputs(svc, t, obstacles)
    ignore = gripper_ignore(svc, arm, 0.0, max_open)       # 各开度之并（估计器的缺省值；逐帧另按开度给出）
    g_open = svc.gripper_masks.get(arm)
    spd = speed or lim.max_speed                           # 接近为空载段
    pg, hi, mode_why, grip_floor = None, None, {}, None
    if pregrasp:
        dq_pre = None if pre is None else float(np.max(np.abs(np.asarray(a.get_joints(), float)[:7] - np.asarray(pre["q0"], float)[:7])))
        if pre is not None and pre.get("pg") is not None and dq_pre <= PRE_TOL:
            pg, mode_why = dict(pre["pg"]), dict(pre.get("why") or {})
            rec.event("plan_reused", planned_s=pre.get("seconds"), start=pre.get("start"), dq_deg=round(float(np.degrees(dq_pre)), 2))
        else:
            if pre is not None:
                rec.event("plan_not_reused", reason="起点不符" if pre.get("pg") is not None else "预先规划失败",
                          dq_deg=None if dq_pre is None else round(float(np.degrees(dq_pre)), 2))
            pg, mode_why = plan_approach(svc, arm, foot, coarse_r, obstacles, mode)
        if pg is None:
            raise PlanError(f"[{arm}] 按粗定位求接近路径：{mode_why}")
        if mode == "side" and pg["mode"] != "side":
            # plan 指定侧抓、侧向各姿态都不通过而改用顶部下抓（poses._plan_approach）：此前不记录，2026-12-03 实机 28 次水瓶抓取中 19 次
            # 改为顶部下抓（夹在瓶口，4 次抬起后脱落），原因无从查起
            rec.event("side_not_used", mode=pg["mode"], reason=str(mode_why.get("side") or "")[:600])
        hi = pg["hi"]
        first_goal, phase = (hi["pose"], "transit") if hi else (pg["pose"], "approach")
        grip_floor = pg.get("grip_floor")
        if grip_floor is not None:
            # 相邻物体挡住而抬高的抓取位（poses.plan_approach）：之后的估计都带上该下限，抓取高度与碰撞检查保持一致
            coarse_r = dict(coarse_r, grip_floor=grip_floor)
            rec.event("grip_raised", floor_cm=round(float(grip_floor) * 100, 1))
    else:
        cam_h = max(CAM_H_MIN, 1.5 * h0 + 0.24)
        obs = svc.choose(arm, svc.nadir_candidates(arm, foot + cam_h * n, 45.0, h0 + 0.05))[0]
        phi = np.radians(obs["phi_deg"])
        first_goal, phase = np.asarray(obs["pose"], float), "observe"
    res = {"arm": arm, "first_goal": first_goal, "executed": False, "via": hi["over"] if hi else [], "mode": pg["mode"] if pg else "observe",
           "plan": None if pg is None else {"mode": pg["mode"], "tilt": pg["tilt"], "az": pg.get("az"), "pregrasp_tcp": pg["tcp"],
                                            "grasp_tcp": pg.get("grasp_tcp"), "transit_h": hi["h"] if hi else None, "cost": pg.get("cost"),
                                            "open_w": pg.get("open_w"), "clear": pg.get("clear"), "view_ok": pg.get("view_ok"),
                                            "segments": pg.get("segments"), "not_used": mode_why}}
    if not execute:
        return res
    head_img = svc.snap_image(t["head_snap"], "head")
    rec.obj_info(fp=fp, h0=h0, h_up=h_up0, foot=foot, obstacles=list(obstacles),
                 gripper_contour=viz.contour(np.asarray(g_open) > 0, eps=3.0) if g_open is not None else None)
    coarse_pts = viz.cuboid_corners(fp["centre"], fp["axis"], fp["length"], fp["width"], h0, n)
    est = CuboidEstimator(cal, arm, fp["centre"], fp["length"], fp["width"], fp["axis"], h0, ignore=ignore)
    tdir = Path(svc.out) / "snaps" / f"track_{int(t_start * 1000)}"
    tdir.mkdir(parents=True, exist_ok=True)
    pool = cf.ThreadPoolExecutor(max_workers=1)
    tracker, pending, last_ts, recent, timeline = None, None, 0.0, [], []
    retargets, replans, t_arrive, aligned, final_rect = 0, 0, None, False, None
    corrections, corrected_mm, t_track, fcount = 0, 0.0, None, 0
    rejects, reseeds, rejected, opened, q_last, conv, t_restart = 0, 0, 0, None, None, [], 0.0
    goal = np.asarray(first_goal, float)
    target_c, target_h = foot.copy(), (float(cal.height_of(arm, pg["tcp"])) if pg else 0.0)
    init_th = None
    # 诊断：最近一次下发的关节目标（与静止时的关节角比较，区分“指令没有被执行”与“执行了但目标又更新了”）、静止未到位的起始时刻与
    # 已记录过的目标、各帧的取舍统计（估计器的拒用原因）、到位后的帧统计（末段修正为什么没有可用帧）
    q_sent, q_sent_prev, stall_t0, stall_logged, resent, accepted = None, None, None, None, None, None
    fstat: Counter = Counter()
    fin = {"frames": 0, "untracked": 0, "rejected": Counter(), "trunc": []}
    # 抓取点：物体粗细不均（螺丝刀的柄与杆）时，整体占地中心不是好的夹点。各帧占地区域中的最厚处（grasp_site）给出抓取点的位置
    # （site_pt）与长边方向（site_ax）；运动目标 = 多视角估计中心的横向位置 + 抓取点的长边方向位置。模型指定了抓取部位（t["part"]）时，
    # 第一个可用帧之前取估计中心加该部位相对物体中点的偏移，各帧的选点限制在部位附近。到位后的末段修正不可用（柄被夹爪本体挡住等）时，
    # 沿用最近的抓取点
    part = t.get("part") if pregrasp else None
    grip_off = float(pg.get("grip_off") or 0.0) if (pregrasp and pg is not None and pg["mode"] == "top") else 0.0
    if abs(grip_off) > 1e-6:
        # 规划给出的抓取点偏离物体中心（poses.plan_approach：中心被相邻物体挡住，或立起插入时取靠上的一端）：按与模型指定部位相同的方式
        # 接近与修正——部位为以该点为中点、宽 FINGER_W 的一段，各帧与末段修正只在它附近选点，不会被拉回物体中心
        ax0 = np.asarray(part["axis0"], float) if part else _hz(fp["axis"], n)
        off0 = (float(part["off"]) if part else 0.0) + grip_off
        hw = 0.5 * FINGER_W
        part = {"off": off0, "half": hw, "axis0": ax0, "d_lo": 0.5 * float(fp["length"]) + off0 - hw,
                "d_hi": 0.5 * float(fp["length"]) - off0 - hw, "name": "offset", "why": pg.get("grip_why")}
        target_c = foot + grip_off * ax0
        rec.event("grip_offset", off_mm=round(grip_off * 1e3, 1), why=pg.get("grip_why"))
    part_vec = None if not part else float(part["off"]) * np.asarray(part["axis0"], float)
    site_win = None if not part else float(np.clip(float(part["half"]) + SITE_WIN_PAD, SITE_WIN_MIN, SITE_WIN_MAX))
    site_pt, site_ax, site_hist, site_src, site_off = None, None, [], ("part" if part else None), (0.0 if not part else abs(float(part["off"])))
    site_meas = None                                        # 抓取点处的局部宽度与局部长边（两侧边缘可见的最近一帧），见下方 frame_site
    rot_need, rot_info = False, {}                         # 末段检查判定必须旋转而尚未旋转（见下方 rot_need）
    rot_skip = False                                        # 非必须的末段旋转已失败一次：之后的末段检查不再尝试旋转，只做平移修正
    turns, t_turn = 0, 0.0                                  # 接近途中转向长边的尝试次数与时刻（见下方 turn_to_long_axis）
    turn_pending = False                                    # 转向长边已下发、尚未到位（到位前不张开夹爪）

    def hold(msg, exc=RuntimeError):
        a.move_j(np.asarray(a.get_joints(), float))
        svc.cmd_pose.pop(arm, None)
        rec.event("stop", msg=msg)
        log.warning("[%s] %s 闭环接近停止：%s；帧统计 %s", arm, rec.cur, msg, dict(fstat))
        raise exc(msg)

    def stall_diag(now) -> str:
        """30 s 超时时的状态说明（写进错误信息）：是否到位、距目标多远、是否静止，以及到位后的帧为什么不能用于末段修正。"""
        p_ = ps.latest()
        d_ = float(np.linalg.norm(p_[:3] - goal[:3]))
        if t_arrive is None:
            s_ = f"未到位：距当前运动目标 {d_ * 1e3:.1f} mm（判据 {ARRIVE_TOL * 1e3:.0f} mm）" + \
                (f"，已静止 {now - stall_t0:.1f} s" if stall_t0 is not None else "，仍在运动")
        else:
            s_ = f"已到位 {now - t_arrive:.1f} s，没有完成末段修正"
        rj = dict(fin["rejected"]) if t_arrive is not None else {k: v for k, v in fstat.items() if k != "used"}
        return f"{s_}；{'到位后' if t_arrive is not None else '全部'}帧的拒用原因 {rj}"

    def part_hint(region, lo, rc):
        """模型指定部位时，这一帧区域中选点范围的圆心（(e1, e2) 分量）。部位贴近物体的哪一端，就以区域在长边方向上的那一端为基准，
        加上头部图像中测得的部位距该端的距离（part_offset 的 d_lo / d_hi）；横向取区域外接矩形的中心线。粗细不均的物体在腕部掩码里
        细的一端（杆）常被分割丢失，区域的中点随之偏移（离线测试：区域长 66~115 mm，实物 125 mm），而部位所在的粗端不受影响。"""
        ys_, xs_ = np.nonzero(region)
        a0 = np.array([float(part["axis0"] @ e1), float(part["axis0"] @ e2)])
        proj = (np.asarray(lo, float) + np.column_stack([xs_, ys_]) * TWO_PLANE_RES) @ a0
        s_h = proj.min() + part["d_lo"] + part["half"] if part["d_lo"] <= part["d_hi"] else proj.max() - part["d_hi"] - part["half"]
        return np.asarray(rc, float) + (s_h - float(np.asarray(rc, float) @ a0)) * a0

    def frame_site(hv, q, c_est, aim=None):
        """这一帧占地区域中的抓取点（grasp_site）：返回 (抓取点的位置, 区域外接矩形的长边方向（水平单位向量）, 区域长度, 选点处宽度)。
        运动目标 = 多视角估计中心的横向位置 + 抓取点的长边方向位置。使用抓取点的绝对位置，而不是相对估计中心或区域外接矩形中心的偏移：
        粗细不均的物体上多视角的长方体拟合偏向粗的一端（柄粗杆细时约 2 cm），估计中心在接近过程中还会漂移，相对量会重复计入或过期
        （离线测试发现）。区域不是长条（紧凑物体，最厚处就在中心附近）时返回 None。模型指定了部位时只在 part_hint 为圆心、半径
        site_win 的范围内选点。"""
        h_top = float(q.get("height_top", q["height"]))
        p0_ = np.asarray(cal.table_p[arm], float)
        region, lo = two_plane_region(cal, arm, hv, h_top, e1, e2)
        site = grasp_site(region, lo)
        if not (site["length"] >= ROUND_RATIO * site["rect_width"] and site["length"] - site["rect_width"] >= 0.01):
            return None
        rc, rax = site["rect_centre"], site["rect_axis"]
        if aim is not None:
            # 整体被截断的帧（F2）：截断的区域重心不可靠，只在当前瞄准点附近（SITE_LOCAL_R）测抓取点处的宽度与局部长边
            a_ = np.asarray(aim, float) - p0_
            site = grasp_site(region, lo, hint=np.array([float(a_ @ e1), float(a_ @ e2)]), radius=max(site_win or 0.0, SITE_LOCAL_R))
        elif part:
            site = grasp_site(region, lo, hint=part_hint(region, lo, rc), radius=site_win)
        ax = rax[0] * e1 + rax[1] * e2
        c_site = foot_of(p0_ + site["centre"][0] * e1 + site["centre"][1] * e2)
        # 局部长边（抓取点周围区域的主方向）与抓取点两侧的边缘是否都被看到（target.site_edges）：供夹持宽度的退路（site_meas）与开合方向的决策
        return c_site, ax, site["length"], site["width"], site["axis"][0] * e1 + site["axis"][1] * e2, site_edges(cal, arm, hv, h_top, e1, e2, site)["ok"]

    def path_width(ph):
        """当前阶段下发运动时路径检查所用的两指间距（见 wsched）。"""
        w_now = svc._width(arm)
        if not pregrasp:
            return max_open                                 # 观察容器：夹爪完全张开
        if opened is not None:
            return max(opened, w_now)
        return wsched(GRIP_CLOSED_W, pg["open_w"] if (pg and ph == "approach") else None, w_now)

    def go(pose, why, soft=False):
        """下发新的运动目标。路径检查不通过时：soft（运动中的修正）保持原目标继续运动（原路径已检查）并返回 False；否则停住并抛出异常。"""
        nonlocal goal, q_sent, q_sent_prev, stall_t0
        pose = np.asarray(pose, float)
        try:
            pr = checked_move(svc, arm, pose, spd, wait=False, width=path_width(phase))
        except PathError as e:
            if soft:
                rec.event(why + "_rejected", msg=str(e)[:200])
                return False
            hold(str(e))
        goal = pose
        q_sent_prev, q_sent, stall_t0 = q_sent, (None if pr.get("q_to") is None else np.asarray(pr["q_to"], float)[:7]), None
        # q_to_deg：下发的关节目标；静止未到位时与当时的关节角比较（goal_not_reached 的 dq_sent_deg）
        rec.event(why, tcp=cal.tcp_of(arm, pose), path_dev_cm=round(pr["path_dev"] * 100, 1), dq_max_deg=round(np.degrees(pr["dq_max"]), 1),
                  q_to_deg=None if q_sent is None else np.round(np.degrees(q_sent), 2))
        return True

    def r_use(r):
        """可信之前（视线夹角不足）高度上界取模型范围与估计中较大者。估计的顶面高度超过 模型上限 × PLAUS_K + PLAUS_ADD 时判为不合理
        （上大下小的开口容器近似俯视、球形物体，“矮而宽”与“高而窄”难以区分），顶面高度改用模型范围中值，高度上界仍取较大者。"""
        trusted = r["refined"] or r["spread_deg"] >= SPREAD_MIN
        q = dict(r, **grip_flags(t))                        # 软物体 / 捏取的标记：开合方向与下探开度的规划（poses.top_poses / open_width）
        vlm = t.get("vlm")
        q["vlm"] = vlm                                      # 模型给的高度范围：grasp_height 据此确定指尖高度
        if grip_floor is not None:
            q["grip_floor"] = grip_floor
        if vlm is not None and float(r.get("height_top", r["height"])) < vlm[0] / PLAUS_K - PLAUS_ADD:
            if r["refined"]:
                # 俯视精修（光心在顶面正上方，按高度一维搜索）的顶面高度明显低于模型下限：以实测为准，不再使用模型范围（物体被碰倒、
                # 或模型对摆放姿态判断有误；2026-11-17 水瓶倒下后仍按直立的高度在其上方闭合）
                q.update({"vlm": None, "vlm_overridden": True})
                vlm = None
            else:
                # 估计的顶面高度明显低于模型下限（立方体模型拟合圆形物体、掩码被图像边界或夹爪截断时偏低）：顶面高度改用模型范围
                # 中值，高度上界取较大者。尺寸与位置仍用估计
                q.update({"height_top": h0, "height": max(float(r["height"]), h0), "height_upper": max(float(r["height_upper"]), h_up0),
                          "height_low": True})
        if vlm is not None and float(r.get("height_top", r["height"])) > PLAUS_K * vlm[1] + PLAUS_ADD:
            q.update({"height_top": h0, "height": h0, "height_upper": max(float(r["height_upper"]), h_up0), "implausible": True})
            trusted = False
            return q, trusted
        if not trusted:
            q["height_upper"] = max(float(r["height_upper"]), h_up0)
            q["height_top"] = max(float(r.get("height_top", r["height"])), h0)
        return q, trusted

    def restart_tracking(f, pose_f) -> bool:
        """跟踪会话的帧数用完，而最后一帧不能作为新会话的起点（掩码为空，或被估计器拒绝）：按当前估计在最新一帧上重新选出目标
        （init_point，与跟踪初始化相同的几何对应）并启动新的会话。此前这种情况下既不重启会话、也不再提交新帧，循环空转到
        FINAL_WAIT 超时，在没有末段修正的状态下结束（2026-11-14 由离线测试 test_approach.py 发现）。成功返回 True。"""
        nonlocal tracker, t_restart
        t_restart = time.time()
        q_ = est.result() if est.views else None
        fp_, h_ = (fp, h0) if q_ is None else (q_, float(q_.get("height_top", q_["height"])))
        sid2 = _frame_snap(svc, arm, f.image, pose_f, f.timestamp)
        try:
            ini = init_point(svc, arm, sid2, fp_, h_, ign_at(f.timestamp), t["head_mask"], head_img, h_up=t.get("h_up"),
                             text=t.get("wrist_text"), convex=t.get("container", False))
            tr = svc.track_start(svc.snaps[sid2]["files"][cam]["raw"], [ini["points"]], out_dir=str(tdir), n_frames=TRACK_FRAMES)
        except InitError as e:
            rec.event("track_restart_failed", msg=str(e)[:160])
            return False
        svc.track_stop(tracker["sid"])
        tracker = {"sid": tr["sid"], "idx": 0}
        rec.event("track_restart", area=ini["area"])
        return True

    try:
        with PoseSampler(a) as ps:
            def ign_at(ts):
                return gripper_ignore(svc, arm, *ps.width_range(ts - 0.15, ts + 0.05))

            t_move = time.time()
            motion_phase(svc, phase)
            # 夹爪：接近物体时途中闭合；观察容器时完全张开（观察位在高处；闭合的两指会挡住图像中下部，容器在图像中占比大）
            try:
                pr0 = checked_move(svc, arm, goal, spd, wait=False, gripper=(GRIP_CLOSED_W / max_open) if pregrasp else 1.0, width=path_width(phase))
                stamp(svc, "motion")                        # 第一个运动目标通过路径检查并下发的时刻（规划结束、机械臂开始运动）
                q_sent = None if pr0.get("q_to") is None else np.asarray(pr0["q_to"], float)[:7]
            except PathError as e:
                # 第一段运动的路径检查不通过：还没有下发任何运动，按规划失败（PathError）抛出，由任务层回 home 重新规划
                # （pickplace.plan_failed_away_from_home）。2026-11-18 眼镜盒：沿用的预先规划路径起步即被拒绝，当时抛出 RuntimeError，
                # 被当作“其他错误”，没有回 home 重新规划，之后也没有再尝试。运动途中的拒绝（下方 hold）照旧
                hold(str(e), PathError)
            init_th = _Init(svc, arm, t, h0, ign_at, head_img, ps, coarse_pts, tdir)
            init_th.start()
            while True:
                now = time.time()
                if now - t_move > TIMEOUT:
                    hold(f"[{arm}] {TIMEOUT:.0f} s 内未完成接近，已停在当前位置（{stall_diag(now)}）")
                p_now = ps.latest()
                d_goal, still_now = float(np.linalg.norm(p_now[:3] - goal[:3])), ps.still()
                arrived = d_goal < ARRIVE_TOL and still_now
                # 静止未到位（F1）：已静止但距当前运动目标仍超过 ARRIVE_TOL。2026-11-23 香蕉：第 2 次重新定目标（与第 1 次相隔 0.43 s）后
                # 机械臂停在第 1 次的目标上，距最新目标 7 mm，不满足到位判据，末段修正与 FINAL_WAIT 都不开始，等到 30 s 超时，当时没有任何记录。
                # 处理：持续 STALL_LOG_S 后记录（goal_not_reached）并重新下发一次当前目标；重发后再持续 STALL_LOG_S 仍未到位时，偏差不超过
                # RETARGET（重新定目标的阈值，末段修正会再对准）按到位处理（arrive_accepted），否则停止并写明原因，不再等到 TIMEOUT
                if still_now and not arrived:
                    stall_t0 = stall_t0 or now
                    if now - stall_t0 >= STALL_LOG_S:
                        if stall_logged is not goal:
                            stall_logged = goal
                            q_now = np.asarray(a.get_joints(), float)[:7]
                            dq_s = None if q_sent is None else np.degrees(q_now - q_sent)
                            dq_p = None if q_sent_prev is None else np.degrees(q_now - q_sent_prev)   # 停在上一次的目标上：最近一次指令没有被执行
                            rec.event("goal_not_reached", phase=phase, dist_mm=round(d_goal * 1e3, 1), still_s=round(now - stall_t0, 1),
                                      tcp=cal.tcp_of(arm, p_now), goal_tcp=cal.tcp_of(arm, goal),
                                      dq_sent_deg=None if dq_s is None else np.round(dq_s, 2),
                                      dq_sent_max_deg=None if dq_s is None else round(float(np.max(np.abs(dq_s))), 2),
                                      dq_prev_sent_max_deg=None if dq_p is None else round(float(np.max(np.abs(dq_p))), 2))
                            log.warning("[%s] %s 闭环接近：机械臂已静止 %.1f s，距当前运动目标 %.1f mm（到位判据 %.0f mm，阶段 %s）；"
                                        "关节角与最近一次 / 上一次下发的关节目标最多相差 %s° / %s°；重新下发当前目标", arm, rec.cur,
                                        now - stall_t0, d_goal * 1e3, ARRIVE_TOL * 1e3, phase,
                                        "—" if dq_s is None else f"{float(np.max(np.abs(dq_s))):.2f}",
                                        "—" if dq_p is None else f"{float(np.max(np.abs(dq_p))):.2f}")
                        if resent is not goal:
                            resent = goal
                            go(goal, "resend", soft=True)                  # 同一个目标：goal 不变（go 内 np.asarray 不复制），stall_t0 重新计时
                        elif d_goal <= RETARGET:
                            arrived = True
                            if accepted is not goal:
                                accepted = goal
                                rec.event("arrive_accepted", dist_mm=round(d_goal * 1e3, 1), phase=phase)
                                log.info("[%s] %s 闭环接近：重发后仍距目标 %.1f mm（≤ %.0f mm），按到位处理", arm, rec.cur, d_goal * 1e3, RETARGET * 1e3)
                        else:
                            hold(f"[{arm}] 机械臂已静止，重新下发后仍距运动目标 {d_goal * 1e3:.1f} mm（超过 {RETARGET * 1e3:.0f} mm），已停在当前位置"
                                 f"（{stall_diag(now)}）")
                else:
                    stall_t0 = None
                if arrived:
                    t_arrive = t_arrive or now
                    turn_pending = False
                    if phase == "approach":
                        stamp(svc, "pregrasp")              # 第一次到达预抓取位（静止且距运动目标在 ARRIVE_TOL 以内）的时刻
                else:
                    t_arrive = None
                # 接近预抓取位：张开到下探宽度（按最新估计；更宽时先确认两指不进入相邻物体，否则保持规划时的宽度）。
                # 张开之后估计变大、需要的宽度超过当前开口 OPEN_STEP 以上时再张大一次（同样先确认两指不进入相邻物体）：
                # 两指间距小于物体时，腕部图像中物体被手指挡住，各帧被判为截断，末段俯视测宽不执行，夹持宽度退回长方体估计在
                # 开合方向上的投影（圆形物体沿对角方向高估达 41%）。2026-11-16 杯子（外径 75 mm）：按早期估计张开 57 mm 后
                # 不再张大，24 个跟踪帧中 23 个被截断，宽度按对角推算为 89 mm，判为张不开
                # 转向长边（turn_to_long_axis）下发后到位之前不张开：腕部转动与张开同时进行时，张开的指尖扫过物体顶部（2026-12-01 21:11
                # 实机：水瓶瓶盖上方 2~3 cm 处转 70° 的同时张开到 7 cm，水瓶被扫倒）
                if pg is not None and phase == "approach" and not (turn_pending and t_arrive is None) and \
                        float(np.linalg.norm(cal.tcp_of(arm, p_now) - cal.tcp_of(arm, goal))) < OPEN_NEAR:
                    ow = float(pg["open_w"]) if opened is None else opened
                    if q_last is not None:
                        ow2 = open_width(svc, arm, q_last, pg["R"][:, 2])
                        if (opened is None and ow2 <= ow) or ((opened is None or ow2 > opened + OPEN_STEP) and
                                                               grip_hit(svc, arm, cal.flange_for_R(arm, pg["grasp_tcp"], pg["R"]), ow2, obstacles) is None):
                            ow = ow2
                    if opened is None or ow > opened + OPEN_STEP:
                        set_grip(svc, arm, ow, wait=False)
                        rec.event("open", width_cm=round(ow * 100, 1), widen=opened is not None)
                        opened = ow
                if tracker is None:                         # 等待后台初始化
                    if init_th.result is not None:
                        ir = init_th.result
                        tracker = {"sid": ir["sid"], "idx": 0}
                        t_track = now
                        est.add(ir["pose"], ir["mask"], ignore=ign_at(ir["ts"]))
                        rec.event("tracking", t_init=round(now - t_move, 3), tries=init_th.tries)
                    elif init_th.error is not None:
                        raise init_th.error
                    elif t_arrive is not None and now - t_arrive > INIT_TIMEOUT:
                        init_th.halt.set()
                        hold(f"[{arm}] 到位后 {INIT_TIMEOUT:.0f} s 内没有完成跟踪初始化：{init_th.why}")
                    else:
                        time.sleep(0.02)
                    continue
                # 过渡点 → 预抓取位
                if phase == "transit" and horiz(cal.tcp_of(arm, p_now) - cal.tcp_of(arm, goal)) < DESCEND_XY:
                    phase = "approach"
                    motion_phase(svc, phase)
                    if not go(pg["pose"], "descend_to_pregrasp", soft=True):
                        # 估计更新后下降路径不通过（夹爪会进入相邻物体）：按当前估计换姿态（开合方向 / 倾角）重新规划一次
                        npg = None
                        # 抓取点：估计的中心加部位 / 偏离中心的偏移（没有估计时为规划时的抓取点），与运动中的修正相同
                        c_aim = (foot_of(q_last["centre"]) + (part_vec if part_vec is not None else 0.0)) if q_last is not None \
                            else foot + grip_off * (part["axis0"] if part else 0.0)
                        if pg["mode"] == "top":
                            q_ = q_last if q_last is not None else coarse_r
                            npg = plan_pregrasp(svc, arm, c_aim, q_, obstacles=obstacles, skip=[(pg["tilt"], pg["psi"])])
                        if npg is None:
                            hold(f"[{arm}] 下降到预抓取位的路径不通过，换姿态后仍不可行，已停在过渡点")
                        old_pg, pg = pg, dict(npg, centre=c_aim)
                        if not go(pg["pose"], "descend_replanned", soft=True):
                            pg = old_pg
                            hold(f"[{arm}] 下降到预抓取位的路径不通过，换姿态（开合方向 {np.degrees(npg['psi']) % 360:.0f}°）后仍不通过，已停在过渡点")
                    target_h = float(cal.height_of(arm, pg["tcp"]))
                    continue
                if phase == "observe" and t_arrive is not None and now - t_arrive > SETTLE and est.views:
                    break                                   # 容器：到位后采用当前估计
                if phase == "approach" and t_arrive is not None and (aligned or now - t_arrive > FINAL_WAIT):
                    if not aligned:
                        # 诊断：到位后 FINAL_WAIT 内没有完成末段修正。记录到位后的帧数、各拒用原因与截断比例：没有末段测宽（final_rect）时，
                        # 夹持宽度退回长方体估计在开合方向上的投影（pickplace.grasp_params 的 grip_width 事件）
                        tr_ = fin["trunc"]
                        rec.event("final_wait_expired", frames=fin["frames"], untracked=fin["untracked"], rejected=dict(fin["rejected"]),
                                  trunc_min=None if not tr_ else round(min(tr_), 3), trunc_max=None if not tr_ else round(max(tr_), 3),
                                  final_checks=corrections, final_rect=final_rect is not None)
                        log.info("[%s] %s 闭环接近：到位后 %.1f s 内没有完成末段修正（到位后 %d 帧，拒用 %s，截断比例 %s；判据 ≤ %.2f）",
                                 arm, rec.cur, FINAL_WAIT, fin["frames"], dict(fin["rejected"]),
                                 "—" if not tr_ else f"{min(tr_):.2f}~{max(tr_):.2f}", CuboidEstimator.TRUNCATED_MAX)
                    break                                   # 对准；或到位后 FINAL_WAIT 内没有可用的俯视帧（掩码被截断等），采用当前估计
                # ---- 帧流水线：上一帧在跟踪时，处理再上一帧的结果 ----
                if pending is None or pending[0].done():
                    done = pending
                    f = _latest_frame(svc, cam, last_ts)
                    if f is not None:
                        last_ts = f.timestamp
                        pose_f = ps.at(f.timestamp - LATENCY)
                        still_f = ps.still(0.15, 1e-3)
                        fcount += 1
                        path = tdir / f"f{fcount:04d}.jpg"
                        cv2.imwrite(str(path), cv2.cvtColor(f.image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
                        if tracker["idx"] + 1 >= TRACK_FRAMES:       # 会话用完：从最近一帧的掩码重新开始
                            pending = None
                            if done is None and now - t_restart > 0.3 and restart_tracking(f, pose_f):
                                reseeds += 1                # 最后一帧没能作为新会话的起点（见 restart_tracking）
                        else:
                            tracker["idx"] += 1
                            pending = (pool.submit(svc.track_step, tracker["sid"], str(path)), f, pose_f, still_f, time.time())
                    elif done is not None:
                        pending = None
                    if done is None:
                        time.sleep(0.003)
                        continue
                else:
                    time.sleep(0.003)
                    continue
                fut, f0, pose_f0, still_f0, t1 = done
                st = fut.result()
                mask = None if st["masks"][0] is None else svc.load_mask(st["masks"][0])
                t2 = time.time()
                ign = ign_at(f0.timestamp)
                r = est.add(pose_f0, mask, ignore=ign) if mask is not None else (est.result() if est.views else None)
                used = mask is not None and est.last.get("used", False)
                if mask is not None and est.last.get("reseeded"):
                    rec.event("estimate_reseeded", **est.last.get("reseed", {}))
                if mask is not None and not used:
                    rejected += 1
                rejects = rejects + 1 if (mask is not None and est.last.get("why") == "inconsistent") else 0
                row = {"t": round(t1 - t_move, 3), "phase": phase, "tracked": mask is not None, "track_ms": round((t2 - t1) * 1e3),
                       "est_ms": round((time.time() - t2) * 1e3)}
                timeline.append(row)
                fd = dict(row, t=rec.t_obj(t1), used=used, reject=est.last.get("why"), consist=est.last.get("consist"),
                          width_mm=round(svc._width(arm) * 1e3, 1))
                # 诊断：这一帧的截断比例（掩码外轮廓贴着图像边界或夹爪的比例，> TRUNCATED_MAX 判为截断）、是否只更新了位置与朝向、
                # 拍摄时距当前运动目标的距离与是否已到位；各帧取舍的统计（接近结束时写入摘要）
                trunc_f = est.last.get("truncated") if mask is not None else None
                fd.update({"trunc": trunc_f, "pos_only": bool(mask is not None and est.last.get("pos_only")),
                           "goal_mm": round(float(np.linalg.norm(np.asarray(pose_f0, float)[:3] - goal[:3])) * 1e3, 1),
                           "arrived": t_arrive is not None})
                why_f = "untracked" if mask is None else ("used" if used else (est.last.get("why") or "unused"))
                fstat[why_f] += 1
                if t_arrive is not None and phase == "approach":
                    fin["frames"] += 1
                    if mask is None:
                        fin["untracked"] += 1
                    elif not used:
                        fin["rejected"][why_f] += 1
                    if trunc_f is not None:
                        fin["trunc"].append(float(trunc_f))
                fd.update({"contour": viz.contour(mask) if mask is not None else [], "tcp": cal.tcp_of(arm, pose_f0),
                           "goal_tcp": cal.tcp_of(arm, goal), "coarse_uv": cal.project_wrist(arm, pose_f0, coarse_pts)})
                Tc = cal.wrist_cam_T(arm, pose_f0)
                fd.update({"cam": Tc[:3, 3], "cam_axis": Tc[:3, 2]})
                if r is not None:
                    fd["est"] = {k: r[k] for k in ("centre", "axis", "length", "width", "height", "height_upper", "score", "refined", "n_views",
                                                   "spread_deg", "frozen", "length_open", "width_open")}
                    fd["cuboid_uv"] = cal.project_wrist(arm, pose_f0, viz.cuboid_corners(r["centre"], r["axis"], r["length"], r["width"], r["height"], n))
                if mask is not None and r is not None and rejects >= REJECT_RESEED:
                    # 跟踪器连续给出与估计不符的掩码（跟到相邻物体或背景）：按当前估计在这一帧上重新选出目标并重启跟踪
                    if pending is not None:
                        pending[0].result()
                        pending = None
                    sid2 = _frame_snap(svc, arm, f0.image, pose_f0, f0.timestamp)
                    try:
                        ini = init_point(svc, arm, sid2, r, float(r.get("height_top", r["height"])), ign, t["head_mask"], head_img,
                                         h_up=t.get("h_up"), text=t.get("wrist_text"), convex=t.get("container", False))
                        tr = svc.track_start(svc.snaps[sid2]["files"][cam]["raw"], [ini["points"]], out_dir=str(tdir), n_frames=TRACK_FRAMES)
                        svc.track_stop(tracker["sid"])
                        tracker = {"sid": tr["sid"], "idx": 0}
                        reseeds += 1
                        rec.event("track_reseed_inconsistent", area=ini["area"])
                    except InitError as e:
                        rec.event("track_reseed_failed", msg=str(e)[:160])
                    rejects = 0
                elif mask is not None and used and tracker["idx"] + 1 >= TRACK_FRAMES:
                    sid2 = _frame_snap(svc, arm, f0.image, pose_f0, f0.timestamp)
                    tr = svc.track_start(svc.snaps[sid2]["files"][cam]["raw"], [_mask_points(mask & ~ign)], out_dir=str(tdir), n_frames=TRACK_FRAMES)
                    svc.track_stop(tracker["sid"])
                    tracker = {"sid": tr["sid"], "idx": 0}
                    rec.event("track_reseed")
                if r is None:
                    rec.frame(f0.image, fd)
                    svc._loop_frame_t = time.time()
                    continue
                c = foot_of(r["centre"])
                q, trusted = r_use(r)
                q_last = q
                fd["trusted"] = trusted
                if not trusted:
                    conv = []
                elif used and not est.frozen:               # 收敛后冻结尺寸与高度
                    conv = [x for x in conv if x[0] >= t1 - FREEZE_WIN - 0.3] + \
                        [(t1, float(r["length"]), float(r["width"]), float(r.get("height_top", r["height"])))]
                    win = [x for x in conv if x[0] >= t1 - FREEZE_WIN]
                    if r["n_views"] >= FREEZE_VIEWS and conv[0][0] <= t1 - FREEZE_WIN and \
                            max(abs(x[k] - y[k]) for x in win for y in win for k in (1, 2, 3)) <= FREEZE_TOL:
                        est.freeze()
                        rec.event("freeze", length_cm=round(r["length"] * 100, 1), width_cm=round(r["width"] * 100, 1),
                                  height_top_cm=round(float(r.get("height_top", r["height"])) * 100, 1))
                if phase == "observe":                      # 容器：相机对准估计的中心；稳定后停住
                    if horiz(c - target_c) > RETARGET:
                        try:
                            if go(cal.flange_for_camera_nadir(arm, c + (max(CAM_H_MIN, 1.5 * h0 + 0.24)) * n, phi), "retarget", soft=True):
                                target_c, retargets = c, retargets + 1
                        except Exception as e:  # noqa: BLE001
                            fd["note"] = f"{type(e).__name__}: {e}"[:100]
                    recent = (recent + [c])[-STABLE_N:] if trusted else []
                    rec.frame(f0.image, fd)
                    svc._loop_frame_t = time.time()
                    if len(recent) == STABLE_N and max(horiz(x - y) for x in recent for y in recent) <= STABLE_TOL:
                        a.move_j(np.asarray(a.get_joints(), float))
                        goal = np.asarray(a.get_pose(), float)
                        break
                    continue
                if pg["mode"] == "side":                    # 侧向：到位且估计可信、稳定即可（前视已直接给出高度与横向位置）
                    recent = (recent + [c])[-STABLE_N:] if trusted else []
                    if phase == "approach" and t_arrive is not None:
                        if len(recent) == STABLE_N and max(horiz(x - y) for x in recent for y in recent) <= 2 * STABLE_TOL:
                            aligned = True
                c_est = c                                   # 多视角估计的中心（物体的整体中心）
                if pg["mode"] == "top" and pregrasp and phase in ("transit", "approach"):
                    if mask is not None and (used or est.last.get("pos_only")):
                        v_, whole_ = None, False
                        try:
                            hv_s = hl.View.wrist(cal, arm, pose_f0, mask & ~ign, ignore=ign)
                            if used and hv_s.occluded_fraction() <= CuboidEstimator.TRUNCATED_MAX:
                                v_, whole_ = frame_site(hv_s, q, c_est), True
                                if v_ is not None:
                                    site_hist = (site_hist + [v_])[-SITE_N:]
                            else:
                                # 整体被截断（F2）：只在当前瞄准点附近测抓取点处的宽度与局部长边，不更新抓取点的位置（site_hist）
                                aim_ = c_est + float((site_pt - c_est) @ site_ax) * site_ax if site_pt is not None else \
                                    (c_est + part_vec if part_vec is not None else c_est)
                                v_ = frame_site(hv_s, q, c_est, aim=aim_)
                            if v_ is not None and v_[5]:
                                # 抓取点处两侧边缘都可见的最近一次测量：没有末段测宽时夹持宽度的退路（F3，pickplace.grasp_params）
                                site_meas = {"width": float(v_[3]), "axis": np.asarray(v_[4], float), "src": "whole" if whole_ else "local"}
                                fd["site_w_mm"] = round(float(v_[3]) * 1e3, 1)
                        except Exception as e_:  # noqa: BLE001
                            fd["note"] = f"抓取点 {type(e_).__name__}: {e_}"[:100]
                    if site_hist:
                        pt_new = np.median(np.array([x[0] for x in site_hist]), axis=0)
                        if site_pt is None or float(np.linalg.norm(pt_new - site_pt)) > SITE_HYST:
                            site_pt, site_ax, site_src = pt_new, site_hist[-1][1], "part" if part else "profile"
                            rec.event("site", src=site_src, off_mm=round(float(np.linalg.norm(c_est + float((site_pt - c_est) @ site_ax) * site_ax - c_est)) * 1e3, 1),
                                      length_mm=round(site_hist[-1][2] * 1e3, 1), width_mm=round(site_hist[-1][3] * 1e3, 1))
                    if site_pt is not None:
                        c = c_est + float((site_pt - c_est) @ site_ax) * site_ax
                    elif part_vec is not None:
                        c = c_est + part_vec
                    site_off = float(np.linalg.norm(c - c_est))
                # 接近途中转向长边：估计可信且为长条（或在当前开合方向上的跨度放不进夹爪），而开合方向与长边的夹角明显小于 90° 时，
                # 在到达预抓取位之前按新的长边方向重新规划预抓取位（plan_pregrasp 的 psi0），经路径检查下发（go soft）；不通过时保持原目标，
                # 到末段检查再处理。2026-11-18 浅蓝眼镜盒被水瓶挡住一半，头部占地 6.9 × 6.2 cm（近似方形），开合方向随意选择；途中估计已是
                # 15.5 × 6.6 cm 的长条，但只有末段检查会旋转，而末段检查没有可用的俯视帧，到位后按 15.5 cm 的宽度判为张不开
                # 圆形物体（plan 的 round，pickplace.target_marks）不转：没有长边，斜视时的估计常呈长条。2026-12-01 21:11 new_4090 实机：
                # 水瓶（round）顶抓接近途中按 5.4 × 3.5 cm 的估计转向长边，手腕在瓶盖上方 2~3 cm 处转 70° 并张开到 7 cm，指尖扫倒水瓶
                if pg["mode"] == "top" and pregrasp and phase in ("transit", "approach") and t_arrive is None and trusted \
                        and not any_dir(t) and not t.get("round") and turns < TURN_MAX and now - t_turn > TURN_GAP:
                    cdir_ = pg["R"][:, 2] - (pg["R"][:, 2] @ n) * n
                    cdir_ /= np.linalg.norm(cdir_)
                    # 长边方向（F4）：抓取点处的局部长边与多视角估计相差 LOCAL_AXIS_DEG 以上时（弯曲物体）按局部长边与局部宽度判断，
                    # 否则按多视角估计（target.grip_axis）
                    axg_ = np.asarray(q["axis"], float) - (np.asarray(q["axis"], float) @ n) * n
                    axg_ /= np.linalg.norm(axg_)
                    axq = grip_axis(axg_, None if site_meas is None else site_meas["axis"], n)
                    q_t = q if abs(float(axq @ axg_)) > 1.0 - 1e-9 else dict(q, axis=axq, width=min(float(q["width"]), site_meas["width"]))
                    dang_ = float(np.degrees(np.arccos(min(1.0, abs(float(cdir_ @ axq))))))
                    span_ = grip_span(q_t, cdir_, n)           # 当前开合方向上的夹持宽度（指面条带内的截面宽度）
                    kind_ = shape_class(q, trusted)
                    # 紧凑物体（圆形、方形）不转：长边方向不确定；放不进夹爪按 fits_gripper 判定（不含两侧余量，同末段检查的 no_fit）
                    if kind_ != "compact" and dang_ < 75.0 and (not fits_gripper(span_, max_open) or (kind_ == "elongated" and dang_ < 45.0)):
                        turns, t_turn = turns + 1, time.time()
                        c0_ = np.cross(n, axq)
                        npg = plan_pregrasp(svc, arm, c, q_t, psi0=float(np.arctan2(c0_[1], c0_[0])), obstacles=obstacles)
                        ok_ = False
                        if npg is not None:
                            pose_t = npg["pose"] if (phase == "approach" or not hi) else \
                                np.asarray(cal.flange_for_R(arm, foot_of(npg["tcp"]) + max(hi["h"], float(cal.height_of(arm, npg["tcp"]))) * n, npg["R"]), float)
                            ok_ = go(pose_t, "turn_to_long_axis", soft=True)
                            if ok_:
                                turn_pending, t_arrive = True, None
                                pg = dict(pg, **{k_: npg[k_] for k_ in ("pose", "R", "tilt", "psi", "clear", "tcp", "grasp_tcp", "open_w", "view_ok")}, centre=c)
                                target_c, target_h = c, float(cal.height_of(arm, npg["tcp"]))
                        rec.event("turn_check", angle_deg=round(dang_, 1), span_cm=round(span_ * 100, 1), shape=kind_,
                                  planned=npg is not None, turned=bool(ok_), phase=phase, local_axis=q_t is not q)
                # 顶部下抓：末段修正（到位且停稳时，用两指之间看到的目标）
                if pg["mode"] == "top" and phase == "approach" and t_arrive is not None and still_f0 and mask is not None and \
                        (used or est.last.get("pos_only")):
                    hv = hl.View.wrist(cal, arm, pose_f0, mask & ~ign, ignore=ign)
                    occ_f = hv.occluded_fraction()
                    fd["final_trunc"] = round(occ_f, 3)             # 诊断：末段检查所用掩码（扣除夹爪）的截断比例
                    # 整体被截断（或估计器只用它更新了位置与朝向）时按局部判据（F2）：只在当前瞄准点附近找抓取点，抓取点两侧的边缘都可见
                    # 才采用；沿长边方向的位置沿用当前瞄准（截断的区域在长边方向上不完整），只修正横向位置
                    local_f = occ_f > CuboidEstimator.TRUNCATED_MAX or not used
                    h_top = float(q.get("height_top", q["height"]))
                    region_f, lo_f = two_plane_region(cal, arm, hv, h_top, e1, e2)
                    base_ = np.asarray(pg["centre"], float) if "centre" in pg else foot_of(pg["tcp"])
                    if local_f:
                        b_ = base_ - np.asarray(cal.table_p[arm], float)
                        site = grasp_site(region_f, lo_f, hint=np.array([float(b_ @ e1), float(b_ @ e2)]), radius=max(site_win or 0.0, SITE_LOCAL_R))
                        edges_f = site_edges(cal, arm, hv, h_top, e1, e2, site)
                        fd["final_edges"] = edges_f
                        if not edges_f["ok"]:
                            fin["rejected"]["final_truncated"] += 1
                            site = None
                    else:
                        hint_ = part_hint(region_f, lo_f, grasp_site(region_f, lo_f)["rect_centre"]) if part else None
                        site = grasp_site(region_f, lo_f, hint=hint_, radius=site_win)
                    ax_h = head_axis(q, t.get("fp"), trusted, n)
                    if site is not None and ax_h is not None:
                        # 闭环估计不可信或只看到物体的一部分、头部占地细长（target.head_axis）：这一帧区域的局部长边与头部占地长边相差超过
                        # HEAD_AXIS_TOL 时，区域不是物体的可靠截面（混入了相邻物体或背景），不按它平移、旋转夹爪，也不作为末段测宽。
                        # 2026-12-01 13:51 灰色眼镜盒：按这样一帧（局部长边与头部长边相差 56°）把夹爪转到开合方向与真实长边只差 34°，
                        # 测宽 9.8 cm，放不进夹爪；14:09 第 3 次按这样一帧要求旋转夹爪，旋转不通过，未下探
                        gap_h = axis_gap_deg(site["axis"][0] * e1 + site["axis"][1] * e2, ax_h, n)
                        if gap_h > HEAD_AXIS_TOL:
                            fd["final_head_gap_deg"] = round(gap_h, 1)
                            fin["rejected"]["final_head_axis"] += 1
                            site = None
                    if site is not None:
                        ra, rb = site["length"], site["width"]
                        ax_now = site["axis"][0] * e1 + site["axis"][1] * e2
                        c_now = foot_of(cal.table_p[arm] + site["centre"][0] * e1 + site["centre"][1] * e2)
                        if local_f:
                            ay_ = np.cross(n, ax_now)
                            ay_ /= np.linalg.norm(ay_)
                            c_now = base_ + float((c_now - base_) @ ay_) * ay_
                        final_rect = {"centre": c_now, "length": ra, "width": rb, "axis": ax_now, "rect_width": site["rect_width"], "local": bool(local_f)}
                        err = horiz(c_now - base_)
                        cdir = pg["R"][:, 2] - (pg["R"][:, 2] @ n) * n
                        cdir /= np.linalg.norm(cdir)
                        dang = float(np.degrees(np.arccos(min(1.0, abs(float(cdir @ ax_now))))))     # 开合方向与长边的夹角，应接近 90°
                        # 只有长条物体才按长边方向旋转：近似圆形 / 方形的物体长边方向不确定，旋转没有意义
                        # （2026-11-13 杯子：末段修正 6 次中 5 次旋转 70~80°，接近用了 26 s）。
                        # 物体的大类由多视角估计的长宽判定（shape_class），不用这一帧的区域：单帧区域在斜视且高度估计有偏差时
                        # 被拉成垂直于视线方向的透镜形，与物体形状无关。这一帧只提供位置与局部长边方向
                        kind = shape_class(q, trusted)
                        frame_elong = ra >= ROUND_RATIO * site["rect_width"] and ra - site["rect_width"] >= 0.01
                        # 只在需要时旋转：物体在当前开合方向上的跨度加两侧余量放不进夹爪；或多视角估计为长条且开合方向更接近
                        # 长边（夹角不足 45°）。原地旋转夹爪需要腕部关节大幅转动，常被路径检查拒绝（2026-11-13 橙子 4 次）；
                        # 跨度放得进夹爪时不旋转也能夹住
                        # 夹持宽度：指面条带内的截面宽度。宽取抓取点处的宽度 rb（F3）：整个区域外接矩形的短边对弯曲物体偏大（香蕉的弧被撑进短边）
                        ext_c = grip_span({"axis": ax_now, "length": ra, "width": rb}, cdir, n)
                        need = ext_c + 2 * OPEN_MARGIN > max_open
                        # 软物体 / 捏取（any_dir）不旋转：不必整件位于两指之间（2026-11-16 纸巾包：为放进夹爪请求原地旋转，关节变化 151°）
                        rotate = dang < 75.0 and (need or (kind == "elongated" and dang < 45.0)) and not any_dir(t)
                        # 必须旋转：不旋转必然夹不住——跨度超过夹爪量程，或细长物体（多视角估计与这一帧的长宽比都 ≥ SLENDER_RATIO）开合方向更接近长边。旋转没有执行成功时不下探
                        # （循环结束后抛出 PlanError）：2026-11-17 螺丝刀开合方向与长边只差 2°，旋转的绕行路径被拒绝 3 次后仍照原姿态下探，
                        # 两指沿长边夹在柄的两端
                        # 细长须两方面一致：多视角估计（跟踪帧数少时长宽比不稳定：2026-11-17 橘子只有 1 帧，估计 11.5 × 5.1 cm）与这一帧俯视区域
                        # “放不进”按 poses.fits_gripper 判定（与取抓取参数时 pickplace.grasp_params 的判据是同一个函数），不含两侧余量 OPEN_MARGIN：
                        # 余量不足时旋转只是更好，不旋转照样能夹（2026-11-17 橘子 8.4 cm，量程 10 cm，含余量的判据要求旋转，旋转被拒 6 次后
                        # 不下探；此前这种情况照原姿态下探，能夹住）
                        no_fit = not fits_gripper(ext_c, max_open)
                        # “开合方向更接近长边”即 dang < 45°。此前缺这一项：2026-12-04 18:30 浅蓝眼镜盒按偏斜 15° 抓取，夹角 73°、跨度
                        # 7.2 cm 加两侧余量超量程 2 mm，被判为必须旋转；垂直方向没有逆解，未下探（斜夹时两指闭合会把物体带正）
                        rot_need = rotate and (no_fit or (dang < 45.0 and trusted and float(q["length"]) >= SLENDER_RATIO * float(q["width"])
                                                          and ra >= SLENDER_RATIO * float(site["rect_width"])))
                        rot_info = {"angle_deg": round(dang, 1), "need": bool(no_fit), "extent_cm": round(ext_c * 100, 1)}
                        if rot_skip and not rot_need:
                            rotate = False
                        fd.update({"final_err_mm": round(err * 1e3, 1), "final_angle_deg": round(dang, 1), "shape": kind})
                        rec.event("final_check", err_mm=fd["final_err_mm"], angle_deg=fd["final_angle_deg"], shape=kind,
                                  frame_elongated=bool(frame_elong))
                        aligned = err <= FINAL_TOL and not rotate
                        if not aligned and corrections < FINAL_MAX:
                            npg = None
                            if rotate:
                                q2 = dict(q, axis=ax_now)
                                c0 = np.cross(n, ax_now)
                                npg = plan_pregrasp(svc, arm, c_now, q2, psi0=float(np.arctan2(c0[1], c0[0])), obstacles=obstacles)
                                if npg is None and not rot_need:
                                    # 旋转只是更好、并非必须（跨度放得进夹爪）而求不出姿态：不再重复求解（每次约 0.85 s），本帧改做平移修正。
                                    # 2026-12-04 18:30 浅蓝眼镜盒两次求解失败后等到 FINAL_WAIT 超时，横向偏差 7.6 mm 没有修正
                                    rot_skip, rotate = True, False
                                    rec.event("final_rotate_skipped", **rot_info)
                            if not rotate:
                                npg = dict(pg)
                                npg["tcp"], npg["grasp_tcp"] = pg_tcp(pg, c_now, q, n)
                                npg["pose"] = np.asarray(cal.flange_for_R(arm, npg["tcp"], pg["R"]), float)
                            if npg is not None:
                                try:
                                    if go(npg["pose"], "final_rotate" if rotate else "final_shift", soft=True):
                                        pg = dict(npg, centre=c_now)
                                        t_arrive = None
                                        corrected_mm += err * 1e3
                                        if rotate:
                                            rot_need = False            # 已转到垂直于长边；之后的末段检查重新判定
                                    elif rotate and not rot_need:
                                        rot_skip = True                 # 旋转的路径不通过：之后只做平移修正
                                        rec.event("final_rotate_skipped", **rot_info)
                                    corrections += 1
                                except Exception as e:  # noqa: BLE001
                                    fd["note"] = f"{type(e).__name__}: {e}"[:100]
                    rec.frame(f0.image, fd)
                    svc._loop_frame_t = time.time()
                    continue
                rec.frame(f0.image, fd)
                svc._loop_frame_t = time.time()
                if phase == "approach" and t_arrive is not None and aligned:
                    continue
                if not used and not est.last.get("pos_only"):
                    continue                                # 被拒绝的帧不用于修正运动目标；截断帧只更新了位置与朝向时除外（CuboidEstimator.add）
                # 运动中：估计变化时平移运动目标（姿态不变）；平移后不可达时保持原目标
                tcp_new, gtcp_new = pg_tcp(pg, c, q, n)
                h_pg = float(cal.height_of(arm, tcp_new))
                if horiz(c - target_c) > RETARGET or abs(h_pg - target_h) > 0.01:
                    def lift_to(tcp, R_):
                        if hi.get("back"):                  # 侧向：后退点在预抓取位后方、同一高度
                            return np.asarray(tcp, float) - SIDE_BACK2 * R_[:, 0]
                        return foot_of(tcp) + max(hi["h"], float(cal.height_of(arm, tcp))) * n
                    newpg = dict(pg, tcp=tcp_new, grasp_tcp=gtcp_new, centre=c)
                    newpg["pose"] = np.asarray(cal.flange_for_R(arm, tcp_new, pg["R"]), float)
                    try:                                    # 平移后的预抓取位与抓取位须有与当前关节角连续的解，否则保持原目标
                        svc.check_target(arm, newpg["pose"], spd)
                        svc.plan(arm, newpg["pose"], restarts=0)
                        svc.plan(arm, cal.flange_for_R(arm, gtcp_new, pg["R"]), restarts=0)
                    except Exception:  # noqa: BLE001
                        replans += 1                        # 记录次数（结果中的 replans）；估计再变化 RETARGET 以上时重试
                        continue
                    pose = newpg["pose"] if phase != "transit" else np.asarray(cal.flange_for_R(arm, lift_to(newpg["tcp"], newpg["R"]), newpg["R"]), float)
                    try:
                        if go(pose, "retarget", soft=True):
                            pg = newpg
                            retargets += 1
                        target_c, target_h = c, float(cal.height_of(arm, newpg["tcp"]))     # 被拒绝时也更新：估计再变化 RETARGET 以上才重试
                    except Exception as e:  # noqa: BLE001
                        fd["note"] = f"{type(e).__name__}: {e}"[:100]
            motion_s = time.time() - t_move
    finally:
        if init_th is not None:
            init_th.halt.set()
        pool.shutdown(wait=True)
        if tracker is not None:
            try:
                svc.track_stop(tracker["sid"])
            except Exception:  # noqa: BLE001
                pass
    if rot_need:
        svc.cmd_pose[arm] = goal
        rec.event("final_rotate_required", **rot_info)
        raise PlanError(f"[{arm}] 末段检查：开合方向与长边夹角 {rot_info['angle_deg']:.0f}°，"
                        f"{'物体在开合方向上的跨度 %.1f cm 超过夹爪量程' % rot_info['extent_cm'] if rot_info['need'] else '细长物体须垂直于长边夹持'}，需要旋转夹爪，但旋转后的姿态不可达或路径不通过；"
                        "未下探，机械臂停在预抓取位")
    svc.cmd_pose[arm] = goal
    svc.last_motion_end = time.time()
    tcp = cal.tcp_of(arm, np.asarray(a.get_pose(), float))
    r = est.result()
    q, trusted = r_use(r)
    centre_final = (pg.get("centre") if pg else None)
    centre_final = foot_of(r["centre"]) if centre_final is None else np.asarray(centre_final, float)
    res.update({
        "executed": True, "motion_s": round(motion_s, 3), "t_tracking": None if t_track is None else round(t_track - t_move, 3),
        "init_tries": init_th.tries, "retargets": retargets, "replans": replans, "head_prompt": t.get("head_prompt"),
        "init_prompt": ((init_th.result or {}).get("init") or {}).get("prompt"),
        "frames": len(timeline), "frames_tracked": sum(1 for x in timeline if x["tracked"]), "frames_rejected": rejected,
        "reseeds": reseeds, "open_w": opened,
        # length_open / width_open：该维有一端没有被任何视角约束，其值不是测得的尺寸（estimate.py「不可观测的方向」；pickplace.fit_size）
        "estimate": dict({k: q[k] for k in ("centre", "axis", "length", "width", "height", "height_top", "height_upper", "score", "n_views",
                                            "refined", "spread_deg", "length_open", "width_open", "size_tol")},
                         implausible=bool(q.get("implausible")), frozen=bool(est.frozen)),
        "trusted": trusted, "final_rect": final_rect,
        "site": None if site_src is None else {"off_mm": round(site_off * 1e3, 1), "src": site_src},
        "site_meas": site_meas,
        "grip_off": grip_off, "aim_off": float(part["off"]) if part else 0.0, "aim_axis": None if not part else np.asarray(part["axis0"], float),
        "grip_floor": grip_floor,
        "coarse_to_final_mm": round(horiz(centre_final - foot) * 1e3, 1), "centre_final": centre_final,
        "final_corrections": corrections, "final_corrected_mm": round(corrected_mm, 1), "aligned": bool(aligned),
        "tcp_after": tcp, "tcp_height": round(float(cal.height_of(arm, tcp)), 4), "R": pg["R"] if pg else None,
        "tilt": pg["tilt"] if pg else None, "psi": pg.get("psi") if pg else None, "grasp_tcp": pg.get("grasp_tcp") if pg else None,
        "seconds": round(time.time() - t_start, 3), "frame_stats": dict(fstat)})
    log.info("[%s] %s 闭环接近完成：%.1f s，帧 %s，重新定目标 %d 次，末段修正 %d 次%s，末段测宽 %s",
             arm, rec.cur, res["seconds"], dict(fstat), retargets, corrections, "（已对准）" if aligned else "（未对准）",
             "有" if final_rect is not None else "无（夹持宽度按长方体估计）")
    return res
