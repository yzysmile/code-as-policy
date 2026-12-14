"""plan 中带 "vla" 的任务交给 VLA 模型完成，其余任务仍由 pickplace.run 执行（rb_server 的 do 在 plan 含 vla 任务时调用 do）。

分段执行（task_plan.segments）：tasks 按带 vla 的任务分段，段与段之间按 tasks 的顺序执行（由模型决定 VLA 任务与其余任务的先后），
同一段内的普通任务仍由 pickplace.run 排序。

    普通任务段   pickplace.run（每段开始时重新拍摄头部图像并登记物体）。尚未执行的 VLA 任务的目标格以“已占用、不登记障碍物”的
                 方式预留（inside + inside_slot，height_cm [0, 0]）；此前各段放进带模型托盘的物体按 inside 登记（格号与顶端高度取自
                 run 结果的 occupancy），放进篓子等没有模型的容器的物体不再登记。
    VLA 任务     execute_vla：拍摄并分割目标物体 → 两臂依次移到 VLA home（vla/vla_config.yml，motion.go_joints，带避障规划）→
                 vla_exec.run（rb_server 内执行：经 robot_utils 采集观测、请求模型服务、原样下发动作，判定结束）→
                 按结果决定：done 时两臂回 home、重新拍摄，按目标物体原位置的掩码重合度判断是否被移走（RELOC_IOU_MOVED），
                 没有移走时按登记表的 retries 重试。
                 调度器的 VLA 监测接管（vla_stop，结果 aborted 且带 takeover）与开始下发后的异常结束（timeout / stalled / error /
                 没有 takeover 的 aborted）：放下夹持的工具或物体后回 home（release_in_place：从桌面取起的铲子或物体搬回取起处
                 上方、竖直缓慢下放后松开，取起位无逆解时在附近另取放回点；其余合拢的夹爪原处张开、竖直抬高），不按登记表重试，
                 后续各段照常执行，失败由调度器处理（实验二按登记表的 fallback 自动回退为程序抓取，见 sail.SailRunner._run_phased）。
                 登记表各任务的 retries 自 2026-12-03 起为 0（用户要求：VLA 失败后不再调用）。
                 2026-12-03 起异常结束也先放下（此前停止整个任务、机械臂停在原处，调度器无法回退）。
                 急停（estopped）或放下失败时机械臂状态不确定：不自动运动，停止整个任务，错误带 holding（调度器据此安全停止）。
                 调度器只在判定 stop 时发送 vla_stop（判定 done 时不停止 VLA，2026-12-03 用户选择）；收到 action 为 done 的
                 vla_stop 时按原位置掩码核对一次（不重试）。

VLA 运行期间机械臂与相机仍由 rb_server 的 robot_utils 持有：7090 网页的急停、状态与相机照常可用，estop 指令与网页急停相同
（robot_utils 急停），急停后执行器以 estopped 结束。

观测发布（do 的 observe，即 rb_server do 的 vla_observe=true；2026-12-01 移植自 new_4090 副本）：VLA 运行期间执行器按周期
（登记表的 observation_period_s，缺省 0.2 s）把最新三路图像、16 维状态与运行事件原子发布到
<rb_server 的 out>/vla/<时分秒>_<任务>_<第几次>_obs/latest.json（格式见 vla/observation.py），全部图像另存于同名的 _archive 目录；
调度器的 VLA 监测读取 <out>/vla/*_obs/latest.json，判定接管时发送 rb_server 的 vla_stop（执行器以 aborted 结束，机械臂停在原处，
放下夹持的工具或物体后回 home，见上）。

任务记录（7091 页面，2026-12-03 起）：每次尝试是记录中的一项（kind "vla"，arm "both"，从拍摄核对到回 home），VLA 的事件记在该项下；
VLA 运行期间按观测周期（不论是否发布观测）把头部图像与 16 维状态记为该项的帧（vla_state，布局同观测），任务进行中即可逐帧查看。
此前 VLA 不在记录的物体与时间线中，头部录像要到整个任务结束才能播放，运行期间的状态也没有逐帧保存。

VLA 先行（run_direct，rb_server 的 vla_run 指令；2026-12-04 起 run_task.sh --vla 的流程）：不经 plan，按登记表依次执行给出的
VLA 任务；没有物体的 point，执行前后不拍摄、不按掩码核对是否移走（verified 为 "unknown"），由操作员确认后再写 plan 规划其余物体。
执行前后的拍摄失败（例如 3 s 内取不到运动结束后的新帧）只记录事件 vla_snap_failed，不影响 VLA 的结果（verified 为 "unknown"）。

目标格核对（verify_in_slot，rb_server 的 vla_verify 指令；run_task.sh --vla -y 自动登记前使用）：头部图像中按登记表 dest_model 的
text 分割托盘，按头部掩码与腕部沿口对齐求托盘位姿（dest_pose.fit_head / refine_wrist），把目标格（底面至沿口以上
height_above_rim_cm 上限）投影到头部图像；按登记表的 text 分割物体，掩码落在该区域内的比例不低于 SLOT_VERIFY_MIN 时判为在目标格内。
托盘分割不到、两臂腕部对齐都未成功（朝向不确定）或登记表没有 text 时为“无法核对”。

登记表 rb/vla_tasks.json；执行器见 vla_exec.py；模型服务与配置见仓库 README「VLA」。
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

import grasp_geom as gg
import task_plan as tp
import vla_exec

HERE = Path(__file__).resolve().parent
REGISTRY = HERE / "vla_tasks.json"
SAFE_HOME = ("done", "not_at_home", "model_unreachable")    # 这些结果下机械臂没有夹持物体（done 时夹爪张开静止；后两者没有下发动作）
RELEASE_OPEN_W = 0.08          # 夹爪宽度不小于该值 m 视为张开、没有夹持（同 execute_vla 中“没有开始下发”的判定）
TAKEOVER_LIFT_M = 0.08         # 接管后松开夹爪再竖直抬高的距离 m（同 pickplace 中跳过一件时的抬高）
PUT_BACK_MAX_H = 0.10          # 合拢时 TCP 高出桌面不超过该值 m 视为从桌面取起，接管时放回取起处（铲子柄 2.6~3.5 cm，2026-12-03 实机）
PUT_BACK_GAP = 0.01            # 放回时 TCP 停在取起时高度之上该值 m 再张开：夹持中的工具或物体相对夹爪滑动时不压向桌面
PUT_BACK_LOWER_SPEED = 0.05    # 放回时最后一段竖直下放的速度比例（不高于本次任务的速度）
# 取起位（或其上方位）在 robot_utils 的关节限位内无逆解时，放回点在桌面内沿径向（远离 / 靠近该臂基座，先远离）平移的距离 m，
# 仍无解时再提高张开高度（取起时高度之上的距离 m，小于 TAKEOVER_LIFT_M）。VLA 原样下发关节角，合拢时的构型可能超出 robot_utils
# 的关节限位：2026-12-03 21:03 实机右臂取起铲子时 j4 为 125.8°（限位 123.0°），取起位及其上方 1~6 cm 均无逆解，此前改为原处张开，
# 铲子连同充电宝从收纳盒上方掉落；离线复现中沿径向外移 2 cm 即有解（j4 121.0°）
PUT_BACK_SHIFTS_M = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06)
PUT_BACK_RAISES_M = (0.03, 0.05)
SLOT_VERIFY_MIN = 0.6          # 目标格核对：物体掩码落在目标格投影区域内的比例不低于该值，且掩码中心在区域内，判为在目标格内
SLOT_VERIFY_YAW = np.radians(20.0)   # 头部掩码的托盘位姿假设与腕部对齐的朝向相差超过该值时不采用（同 dest_pose.YAW_AGREE）
CONTAINER_AREA = (0.003, 0.30)       # 托盘文本实例的面积占图像的比例范围（上限同 target._head_mask_src 对容器的限制）
OBJECT_AREA_MAX = 0.03               # 物体文本实例的面积上限（占图像的比例，同 target._head_mask_src 对普通物体的限制）
log = logging.getLogger("rb_server")


def registry(path: Path = REGISTRY) -> dict:
    """登记表：{"vla_dir", "config", "tasks": {...}}；路径展开为绝对路径（vla_dir 相对 rb/）。"""
    reg = json.loads(path.read_text(encoding="utf-8"))
    vdir = (path.parent / reg.get("vla_dir", "../vla")).resolve()
    reg["vla_dir"] = str(vdir)
    reg["config"] = str((vdir / reg.get("config", "vla_config.yml")).resolve())
    return reg


def vla_config(reg: dict) -> dict:
    import yaml

    return yaml.safe_load(Path(reg["config"]).read_text(encoding="utf-8")) or {}


def vla_home(cfg: dict) -> dict:
    """VLA 的 home：{arm: (7 个关节 rad, 夹爪宽度 m)}。"""
    return {"left": (np.asarray(cfg["left_home_joint_positions"], float), float(cfg["left_home_gripper_width"])),
            "right": (np.asarray(cfg["right_home_joint_positions"], float), float(cfg["right_home_gripper_width"]))}


def model_reachable(cfg: dict, timeout: float = 2.0) -> bool:
    return vla_exec.model_reachable(cfg.get("host", "localhost"), int(cfg.get("port", 8765)), timeout)


def preflight(svc, reg: dict, cfg: dict, ids) -> list:
    """执行 VLA 任务之前的检查（不运动）：robot_utils 支持原样下发、图像预处理与结束判定可加载、模型服务可连接、登记的任务都在。
    返回错误说明列表。"""
    errs = []
    if not vla_exec.supports_unchecked_servo(svc.robot):
        errs.append("robot_utils 的 move_js 不支持 check_limits / speed：先部署新版 robot_utils（VLA 动作原样下发所需）")
    try:
        import msgpack  # noqa: F401  （模型服务的消息格式）

        vla_exec.ExecParams.from_cfg(cfg)
        vla_exec.image_tools(cfg.get("openpi_root", ""))
        vla_exec.done_params(cfg, 1.0)
    except Exception as e:  # noqa: BLE001
        errs.append(f"VLA 配置或依赖不可用：{type(e).__name__}: {e}"[:300])
    if not model_reachable(cfg):
        errs.append(f"VLA 模型服务 ws://{cfg.get('host', 'localhost')}:{cfg.get('port')} 无法连接：先在机械臂上位机运行 vla/start_model.sh")
    for i in ids:
        if i not in reg["tasks"]:
            errs.append(f"VLA 任务 {i!r} 没有登记")
    return errs


# ---------------------------------------------------------------------------------------------------------------- #
# 各段之间的物体状态

def reservation(task: dict, spec: dict, by_name: dict) -> dict:
    """尚未执行的 VLA 任务的目标格：以“已在格里、不高出沿口”的物体登记，run 视为已占用、不登记障碍物。"""
    c = task["place_in"]
    return {"name": f"vla_reserved_{task['vla']}", "point": list(by_name[c]["point"]), "inside": c, "inside_slot": int(spec["slot"]),
            "height_cm": [0, 0]}


def inside_entry(name: str, container: dict, slot_id: int, above_rim_cm) -> dict:
    lo, hi = (float(above_rim_cm[0]), float(above_rim_cm[1]))
    return {"name": name, "point": list(container["point"]), "inside": container["name"], "inside_slot": int(slot_id),
            "height_cm": [max(0.0, lo), max(0.0, hi, lo)]}


def carried_over(run_out: dict, by_name: dict) -> dict:
    """run 的结果中已放进容器的物体在后续各段的登记：{name: inside 条目，或 None（放进没有模型的容器，后续不登记）}。"""
    out: dict = {}
    done = set(run_out.get("completed") or [])
    for cname, slots in (run_out.get("occupancy") or {}).items():
        for sid_, info in slots.items():
            if info.get("name") in done:
                out[info["name"]] = inside_entry(info["name"], by_name[cname], int(sid_), [0.0, info.get("above_rim_cm") or 0.0])
    for r in run_out.get("results") or []:
        n = r.get("name")
        if n in done and n not in out:
            out[n] = None
    return out


def segment_objects(plan_objects: list, moved: dict, pending: list, reg: dict) -> list:
    """一个普通任务段的 objects：plan 的物体，已放进容器的按 moved 替换（None 表示不再登记），另加尚未执行的 VLA 任务的预留格。"""
    by_name = {o["name"]: o for o in plan_objects}
    objs = []
    for o in plan_objects:
        if o["name"] in moved:
            if moved[o["name"]] is not None:
                objs.append(moved[o["name"]])
        else:
            objs.append(dict(o))
    for t in pending:
        objs.append(reservation(t, reg["tasks"][t["vla"]], by_name))
    return objs


# ---------------------------------------------------------------------------------------------------------------- #
# VLA 任务的执行

def _mask_at(svc, sid: str, o: dict):
    """物体 o 在头部图像 sid 上的掩码（按 point 与 text 分割）；分割失败或 o 没有 point（VLA 先行，见 run_direct）时为 None。"""
    if o.get("point") is None:
        return None
    from target import _head_mask_src

    try:
        return np.asarray(_head_mask_src(svc, sid, o["point"], text=o.get("text"))[0]) > 0
    except RuntimeError:
        return None


def _snap_or_none(svc, task: dict, when: str) -> Optional[str]:
    """核对用的头部拍摄（when："before" / "after"）。拍摄失败时记录事件 vla_snap_failed 并返回 None，由调用方按“无法核对”处理：
    拍摄只服务于核对，失败不能使 VLA 本身的结果丢失（此前异常向上抛出，vla_run / do 整体失败）。"""
    try:
        return svc.cmd_snap()["snap_id"]
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"[:300]
        log.warning("VLA %s 的%s拍摄失败，不核对：%s", task["vla"], "执行前" if when == "before" else "结束后", err)
        svc.rec.event("vla_snap_failed", vla=task["vla"], name=task["pick"], when=when, error=err)
        return None


def _iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    u = float(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b)) / u if u else 0.0


def _frame_recorder(rec):
    """vla_exec.run 的 on_frame：每次采集（观测周期）把头部图像与 16 维状态记为任务记录中当前一项（VLA）的帧。"""
    head = next(name for name, cam in vla_exec.CAMERAS if cam == "head")

    def on_frame(raw: dict, elapsed_s: float) -> None:
        state = np.asarray(raw["state"], float).reshape(-1)
        rec.frame(raw["images"][head], {"t": rec.t_obj(), "phase": "VLA", "motion": True, "elapsed_s": round(float(elapsed_s), 3),
                                        "vla_state": [round(float(x), 5) for x in state]})
    return on_frame


def _put_back_pose(svc, arm: str, grasp: Optional[dict]):
    """VLA 的夹持记录（vla_exec 的 grasps[arm]）对应的取起位：(法兰位姿, TCP 高度, 关节角)；没有记录、无法求正运动学或取起时 TCP
    高出桌面超过 PUT_BACK_MAX_H（在空中合拢：从另一臂或铲子上取物，或空夹）时返回 None。"""
    if not grasp or grasp.get("q") is None:
        return None
    q = np.asarray(grasp["q"], float)[:7]
    pose = svc.arm(arm).fk_pose(q)
    if pose is None:
        return None
    pose = np.asarray(pose, float)
    h = float(svc.calib.height_of(arm, svc.calib.tcp_of(arm, pose)))
    return (pose, h, q) if h <= PUT_BACK_MAX_H else None


def _put_back_target(svc, arm: str, pose_g, h_g: float, q_g, h_up: float) -> tuple:
    """放回的下放位与上方位：先取取起位本身（取起时高度之上 PUT_BACK_GAP）；它或它的上方位无逆解时，依次沿桌面内的径向平移
    PUT_BACK_SHIFTS_M（远离、靠近该臂基座交替，先远离），再在取起位提高张开高度 PUT_BACK_RAISES_M。下放位以取起时的关节角 q_g
    为初值（保持在同一条关节分支上），上方位以下放位的解为初值；姿态都与取起时相同。
    返回 (下放位, 上方位, 下放位关节角, 上方位关节角, 平移 m, 张开高度在取起时高度之上 m)；都无解时抛出 PathError（没有运动）。"""
    from motion import PathError

    n = np.asarray(svc.calib.table_n[arm], float)
    tcp = np.asarray(svc.calib.tcp_of(arm, pose_g), float)
    radial = tcp - float(tcp @ n) * n                      # 基座在桌面上的投影指向取起位的方向
    radial = radial / np.linalg.norm(radial) if np.linalg.norm(radial) > 1e-6 else np.zeros(3)
    cands = [(0.0, PUT_BACK_GAP)] + [(s, PUT_BACK_GAP) for d in PUT_BACK_SHIFTS_M for s in (d, -d)] + [(0.0, r) for r in PUT_BACK_RAISES_M]
    first = None
    for shift, gap in cands:
        low = np.concatenate([pose_g[:3] + gap * n + shift * radial, pose_g[3:]])
        above = np.concatenate([pose_g[:3] + (h_up - h_g) * n + shift * radial, pose_g[3:]])
        try:
            q_low = np.asarray(svc.plan(arm, low, seed=np.asarray(q_g, float))["q_to"], float)
            q_up = np.asarray(svc.plan(arm, above, seed=q_low)["q_to"], float)
        except Exception as e:  # noqa: BLE001 - 只求逆解，没有运动
            first = first or f"{type(e).__name__}: {e}"
            continue
        return low, above, q_low, q_up, shift, gap
    raise PathError(f"取起位上方或下放位无逆解（另试径向平移至多 {max(PUT_BACK_SHIFTS_M) * 100:.0f} cm、"
                    f"提高至多 {max(PUT_BACK_RAISES_M) * 100:.0f} cm 也无解）：{first}"[:300])


def _put_back(svc, arm: str, pose_g, h_g: float, q_g, speed=None) -> dict:
    """夹着从桌面取起的工具或物体时放回取起处：以取起时的姿态移到取起位上方（高度不低于当前、且至少高出取起时 TAKEOVER_LIFT_M），
    沿桌面法向直线缓慢下放到取起时高度之上 PUT_BACK_GAP，张开夹爪，沿原直线抬回上方后回 home。
    运动之前先求下放位与上方位的逆解（_put_back_target：取起位无解时在附近另取放回点）：都无解或移到上方的路径检查不通过时抛出
    PathError（没有运动），由调用方改为原处张开。下放直线不通过检查时改用关节运动下放到同一位置（checked_move，同样检查 TCP 路径），
    仍不通过时在上方张开；抬回的直线不通过时改用 pickplace.retreat 退出。
    返回 {"put_back": 说明, "placed": 是否下放到取起处（或其附近）后才张开, "opened", "lift"}。"""
    from motion import PathError, checked_move, go_home, move_line, set_grip
    from pickplace import retreat

    n = np.asarray(svc.calib.table_n[arm], float)
    a = svc.arm(arm)
    p6 = np.asarray(a.get_pose(), float)
    h_now = float(svc.calib.height_of(arm, svc.calib.tcp_of(arm, p6)))
    h_up = min(svc.lim.max_tcp_height, max(h_now, h_g + TAKEOVER_LIFT_M))
    low, above, q_low, q_up, shift, gap = _put_back_target(svc, arm, pose_g, h_g, q_g, h_up)
    spd = speed or svc.lim.default_speed
    slow = min(spd, PUT_BACK_LOWER_SPEED)
    checked_move(svc, arm, above, spd, wait=True, holding=True, q_goal=q_up)   # PathError：未下发，调用方改为原处张开
    where = "取起处"
    if shift:
        where = f"取起处附近（取起位无逆解，沿径向{'外' if shift > 0 else '内'}移 {abs(shift) * 100:.0f} cm）"
    elif gap > PUT_BACK_GAP:
        where = f"取起处（取起位无逆解，张开高度提高到取起时高度之上 {gap * 100:.0f} cm）"
    note, placed = f"放回{where}（竖直下放到取起时高度之上 {gap * 100:.0f} cm）", True
    try:
        move_line(svc, arm, low, slow, holding=True)
    except PathError as e:
        try:
            checked_move(svc, arm, low, slow, wait=True, holding=True, q_goal=q_low, detour=False)
            note = f"放回{where}（下放直线未通过检查，改用关节运动下放到取起时高度之上 {gap * 100:.0f} cm）"
        except PathError as e2:
            note, placed = f"在{where}上方 {(h_up - h_g) * 100:.0f} cm 松开（下放未通过检查：{e}；{e2}）"[:300], False
    set_grip(svc, arm, float(a.backend.gripper_max_width_m), wait=True)
    try:
        move_line(svc, arm, above, spd)
        lift = "沿下放直线抬回"
    except PathError:
        p_now = np.asarray(a.get_pose(), float)
        lift = retreat(svc, arm, svc.calib.tcp_of(arm, p_now) + TAKEOVER_LIFT_M * n, gg.pose_to_T(p_now)[:3, :3], speed)
    go_home(svc, arm, speed)
    return {"put_back": note, "placed": placed, "opened": True, "lift": lift}


def release_in_place(svc, speed=None, grasps: Optional[dict] = None) -> dict:
    """调度器的 VLA 监测接管后放下夹持的工具或物体，两臂回 home。
    夹爪合拢、且 VLA 的夹持记录 grasps（vla_exec 结果的 grasps）表明是从桌面取起的臂（取起时 TCP 高出桌面不超过 PUT_BACK_MAX_H），
    放回取起处后再张开（_put_back：搬到取起位上方 → 竖直缓慢下放 → 张开 → 抬起 → 回 home）。2026-12-03 用户要求：此前原地张开，
    铲子从桌面上方 16~24 cm 处掉落。其余合拢的臂在原处张开（不移动机械臂；宽度已不小于 RELEASE_OPEN_W 的不再下发），然后沿桌面法向
    竖直抬高至多 TAKEOVER_LIFT_M（不超过 TCP 高度上限；不可达时 pickplace.retreat 改为直接回 home）、回 home。
    顺序：先张开并移走其余各臂，再放回：放回时另一臂已离开，不会被拖动或碰到。两臂都要放回时（可能共同夹持同一物体，分别搬动会互相
    拖拽）都改为原处张开。放回位无逆解或第一段路径检查不通过（都没有运动）时该臂改为原处张开。
    返回各臂的 {"width_before", "opened", "lift", "put_back", "placed"}（put_back：放回的说明，原处张开时为 None 或不放回的原因；
    placed：已下放到取起处后才张开）。
    异常照原样抛出（调用方按“机械臂状态不确定”处理）。"""
    from motion import PathError, go_home, set_grip
    from pickplace import retreat

    grasps = grasps or {}
    out, back = {}, {}
    for arm in gg.ARMS:
        w = float(svc.arm(arm).backend.read_gripper_width()[0])
        out[arm] = {"width_before": round(w, 4), "opened": False, "put_back": None, "placed": False}
        if w < RELEASE_OPEN_W:
            pb = _put_back_pose(svc, arm, grasps.get(arm))
            if pb is not None:
                back[arm] = pb
    if len(back) > 1:
        for arm in back:
            out[arm]["put_back"] = "两臂都夹着从桌面取起的工具或物体（可能共同夹持），不分别放回，原处张开"
        back = {}

    def open_here(arm: str) -> None:                 # 原处张开（不移动机械臂）；已张开的不再下发
        if out[arm]["width_before"] < RELEASE_OPEN_W:
            set_grip(svc, arm, float(svc.arm(arm).backend.gripper_max_width_m), wait=True)
            out[arm]["opened"] = True

    def lift_home(arm: str) -> None:
        p6 = np.asarray(svc.arm(arm).get_pose(), float)
        tcp = svc.calib.tcp_of(arm, p6)
        up = min(TAKEOVER_LIFT_M, max(0.0, svc.lim.max_tcp_height - float(svc.calib.height_of(arm, tcp))))
        out[arm]["lift"] = retreat(svc, arm, tcp + up * svc.calib.table_n[arm], gg.pose_to_T(p6)[:3, :3], speed) if up > 0.005 else "不抬高"
        go_home(svc, arm, speed)

    rest = [arm for arm in gg.ARMS if arm not in back]
    for arm in rest:                                 # 先全部张开再移动：双臂共同持物（交接、铲子与物体）时不拖动另一臂手里的物体
        open_here(arm)
    for arm in rest:
        lift_home(arm)
    for arm, (pose_g, h_g, q_g) in back.items():
        try:
            out[arm].update(_put_back(svc, arm, pose_g, h_g, q_g, speed))
        except PathError as e:
            out[arm]["put_back"] = f"放回取起处不可行（{e}），原处张开"[:300]
            open_here(arm)
            lift_home(arm)
    return out


def _release_note(rel: dict) -> str:
    """release_in_place 结果的一句话说明（写入失败事件的 error）。"""
    back = [arm for arm, r in (rel or {}).items() if r.get("placed")]
    rest = [arm for arm, r in (rel or {}).items() if r.get("opened") and not r.get("placed")]
    names = {"left": "左臂", "right": "右臂"}
    if back:
        where = "取起处附近" if any("附近" in str(rel[a].get("put_back") or "") for a in back) else "取起处"
        return "、".join(names.get(a, a) for a in back) + f"夹持的工具或物体已放回{where}后松开" + ("，其余在原处松开夹爪" if rest else "")
    if rest:
        return "已在原处松开夹爪"
    # 两臂夹爪都已张开（宽度不小于 RELEASE_OPEN_W，没有下发张开）：2026-12-03 18:32 接管时两臂都空着，此前仍写“已在原处松开夹爪”
    return "两臂夹爪原本张开，没有夹持物体"


def execute_vla(svc, task: dict, plan_objects: list, reg: dict, cfg: dict, speed=None, dry_run: bool = False,
                observe: bool = False) -> dict:
    """执行一项 VLA 任务（两臂须在 home、夹爪为空）。返回 {"vla", "name", "ok", "verified", "attempts": [...], "error", "stop"}；
    stop 为 True 时机械臂状态不确定（可能夹着物体），调用方须停止后续任务。observe：VLA 运行期间发布观测（见模块说明），
    各次尝试的 observation_dir / observation_archive_dir 写入 attempts。每次尝试在任务记录中为一项（见模块说明）。"""
    item: dict = {"open": False}
    out = None
    try:
        out = _execute_vla(svc, task, plan_objects, reg, cfg, speed, dry_run, observe, item)
        return out
    finally:
        _record_end(svc.rec, item, out)


def _record_start(rec, item: dict, task: dict, spec: dict, attempt: int, out: dict) -> None:
    """任务记录中开始一项（一次尝试）；上一次尝试的一项尚未结束（重试）时先结束它。"""
    _record_end(rec, item, out)
    rec.obj_start(task["pick"], "both", "vla", {"vla": task["vla"], "prompt": spec["prompt"], "attempt": attempt,
                                                 "slot_id": int(spec["slot"]), "dest": task["place_in"]})
    item["open"] = True


def _record_end(rec, item: dict, out: Optional[dict]) -> None:
    """结束任务记录中进行中的一项：成功（物体已移走或无法核对）为 done，其余为 failed。out 为 None 时执行中抛出了异常。"""
    if not item.get("open"):
        return
    item["open"] = False
    att = (out or {}).get("attempts") or [{}]
    rec.obj_end({"vla": (out or {}).get("vla"), "ok": bool(out and out["ok"]), "verified": (out or {}).get("verified"),
                 "error": (out or {}).get("error") if out is not None else "执行中出现异常（见 rb_server 日志）",
                 **{k: att[-1].get(k) for k in ("result", "reason", "seconds", "iou_after")}},
                "done" if out and out["ok"] else "failed")


def _execute_vla(svc, task: dict, plan_objects: list, reg: dict, cfg: dict, speed, dry_run: bool, observe: bool, item: dict) -> dict:
    """execute_vla 的执行部分；item 为任务记录中进行中的一项（_record_start / _record_end）。"""
    from motion import go_home, go_joints

    spec = reg["tasks"][task["vla"]]
    by_name = {o["name"]: o for o in plan_objects}
    obj = by_name[task["pick"]]
    home = vla_home(cfg)
    rec = svc.rec
    out = {"vla": task["vla"], "name": task["pick"], "dest": task["place_in"], "slot_id": int(spec["slot"]), "ok": False, "verified": None,
           "attempts": [], "error": None, "stop": False}
    vdir = Path(svc.out) / "vla"
    vdir.mkdir(parents=True, exist_ok=True)
    for k in range(1 + int(spec.get("retries", 0))):
        att: dict = {"attempt": k + 1}
        out["attempts"].append(att)
        _record_start(rec, item, task, spec, k + 1, out)
        # 没有 point（VLA 先行）时不拍摄：无法按掩码核对，拍摄只增加耗时与失败的可能
        sid0 = None if obj.get("point") is None else _snap_or_none(svc, task, "before")
        m0 = None if sid0 is None else _mask_at(svc, sid0, obj)
        att["mask_before_px"] = None if m0 is None else int(m0.sum())
        rec.event("vla_start", vla=task["vla"], name=task["pick"], attempt=k + 1, prompt=spec["prompt"], found=m0 is not None)
        t_ = time.time()
        for arm in gg.ARMS:                          # 依次移到 VLA home（夹爪开度按各臂的量程归一化）
            q7, w = home[arm]
            wmax = float(svc.arm(arm).backend.gripper_max_width_m)
            go_joints(svc, arm, np.append(q7, min(1.0, w / wmax)), speed, what="VLA home")
        att["to_vla_home_s"] = round(time.time() - t_, 2)
        stamp = time.strftime("%H%M%S")
        res_path, log_path = vdir / f"{stamp}_{task['vla']}_{k + 1}.json", vdir / f"{stamp}_{task['vla']}_{k + 1}.jsonl"
        timeout = float(spec.get("timeout_s", cfg.get("llm_grasp_timeout_s", 180.0)))
        obs_kw = {}
        if observe:
            # 目录名以 _obs 结尾：调度器的 VLA 监测按 <out>/vla/*_obs/latest.json 查找。new_4090 副本用 res_path.with_suffix(".obs")
            # （<时分秒>_<任务>_<k>.obs），与监测的查找模式不一致，监测找不到观测（2026-12-01 移植时发现）
            base = f"{stamp}_{task['vla']}_{k + 1}"
            obs_kw = {"observation_dir": vdir / f"{base}_obs", "observation_archive_dir": vdir / f"{base}_archive",
                      "observation_period_s": float(spec.get("observation_period_s", vla_exec.OBSERVE_PERIOD_S))}
        r = vla_exec.run(svc, cfg, spec["prompt"], timeout, dry_run=dry_run, step_log_path=log_path, on_frame=_frame_recorder(rec),
                         **obs_kw)
        res_path.write_text(vla_exec.to_json(r), encoding="utf-8")
        att.update({"result": r.get("result"), "reason": r.get("reason"), "seconds": r.get("seconds"), "chunks": r.get("chunks"),
                    "started": r.get("started"), "timing": r.get("timing"), "log": str(log_path), "result_file": str(res_path)})
        if observe:
            att.update({"observation_dir": str(obs_kw["observation_dir"]), "observation_archive_dir": str(obs_kw["observation_archive_dir"])})
        rec.event("vla_end", vla=task["vla"], **{k_: att.get(k_) for k_ in ("result", "reason", "seconds", "chunks", "started")})
        if r.get("result") == "estopped":
            out.update(error=f"VLA 运行中触发急停：{r.get('reason')}。两臂处于急停状态、停在原处，可能夹着铲子或物体；"
                             "人工处理后用 7090 网页复位", stop=True)
            return out
        takeover = r.get("takeover") if r.get("result") == "aborted" and not dry_run else None
        g_end = r.get("grippers_end") or [0.0, 0.0]
        # dry-run 没有下发动作，机械臂仍在 VLA home
        safe = dry_run or r.get("result") in SAFE_HOME or (not r.get("started") and min(g_end) >= RELEASE_OPEN_W)
        if not takeover and not safe:
            # 开始下发后异常结束（超时、停滞、出错等）：与监测接管相同，放下夹持的工具或物体后回 home，不重试，后续各段照常执行
            t_ = time.time()
            try:
                att["release"] = release_in_place(svc, speed, r.get("grasps"))
            except Exception as e:  # noqa: BLE001
                out.update(error=f"VLA 未正常结束：{r.get('result')}（{r.get('reason')}），放下夹持的工具或物体或退回失败："
                                 f"{type(e).__name__}: {e}"[:400] + "；机械臂停在原处，可能夹着铲子或物体，需要人工处理", stop=True)
                return out
            att["to_home_s"] = round(time.time() - t_, 2)
            rec.event("vla_abnormal_release", vla=task["vla"], name=task["pick"], result=r.get("result"), reason=r.get("reason"),
                      release=att["release"])
            out["error"] = (f"VLA 未正常结束：{r.get('result')}（{r.get('reason')}）；{_release_note(att['release'])}、两臂回 home"
                            "（不按登记表重试）")
            return out
        if takeover:
            # 调度器的 VLA 监测接管：放下夹持的工具或物体（release_in_place：从桌面取起的放回取起处，其余原处张开）后回 home
            what = "判定完成" if takeover.get("action") == "done" else "判定偏离"
            out["takeover"] = takeover
            t_ = time.time()
            try:
                att["release"] = release_in_place(svc, speed, r.get("grasps"))
            except Exception as e:  # noqa: BLE001
                out.update(error=f"Agent 监测{what}并停止 VLA（{takeover.get('reason')}）后，放下夹持的工具或物体或退回失败："
                                 f"{type(e).__name__}: {e}"[:400] + "；机械臂停在原处，可能夹着铲子或物体，需要人工处理", stop=True)
                return out
            att["to_home_s"] = round(time.time() - t_, 2)
            rec.event("vla_takeover_release", vla=task["vla"], name=task["pick"], action=takeover.get("action"),
                      reason=takeover.get("reason"), release=att["release"])
            if takeover.get("action") != "done":
                out["error"] = (f"Agent 监测{what}并停止 VLA：{takeover.get('reason')}；{_release_note(att['release'])}、两臂回 home"
                                "（不按登记表重试，由调度器的 Agent 决定恢复）")
                return out
        else:
            t_ = time.time()
            for arm in gg.ARMS:
                go_home(svc, arm, speed)
            att["to_home_s"] = round(time.time() - t_, 2)
            if dry_run:
                out.update(verified="dry_run", error=f"dry-run（未下发动作）：VLA 结果 {r.get('result')}（{r.get('reason')}）")
                return out
            if r.get("result") != "done":
                out["error"] = f"VLA 没有执行：{r.get('result')}（{r.get('reason')}）"
                return out
        # 执行前没有掩码（没有 point、拍摄失败或没有分割到）时结束后不再拍摄；结束后拍摄失败同样按无法核对处理
        sid1 = None if m0 is None else _snap_or_none(svc, task, "after")
        att["iou_after"] = None
        if sid1 is None:
            out.update(ok=True, verified="unknown")      # 无法按原位置核对：VLA 正常结束（或 Agent 判定完成）即为 ok
        else:
            from target import RELOC_IOU_MOVED

            m1 = _mask_at(svc, sid1, obj)
            iou = _iou(m0, m1)
            att["iou_after"] = round(iou, 3)
            moved = iou < RELOC_IOU_MOVED
            out.update(ok=moved, verified="moved" if moved else "still_there")
        rec.event("vla_verify", vla=task["vla"], name=task["pick"], verified=out["verified"], iou=att["iou_after"])
        if out["ok"]:
            return out
        if takeover:                                 # Agent 判定完成：只核对一次、不重试（完成与否以调度器记录的 Agent 判定为准）
            out["error"] = f"Agent 监测判定完成并停止 VLA，但 {task['pick']} 仍在原位置（掩码重合度 {att.get('iou_after')}）"
            return out
    out["error"] = f"VLA 结束后 {task['pick']} 仍在原位置（掩码重合度 {out['attempts'][-1].get('iou_after')}），已重试 {len(out['attempts']) - 1} 次"
    return out


def plan_vla(svc, task: dict, reg: dict, cfg: dict) -> dict:
    """只规划：两臂到 VLA home 的路径能否规划（robot_utils plan_joint_path，不运动）。"""
    out = {"vla": task["vla"], "name": task["pick"], "dest": task["place_in"], "slot_id": int(reg["tasks"][task["vla"]]["slot"]),
           "planned": True, "errors": []}
    home = vla_home(cfg)
    for arm in gg.ARMS:
        a = svc.arm(arm)
        if not hasattr(a, "plan_joint_path"):
            continue
        try:
            a.plan_joint_path(joints7=home[arm][0])
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"[{arm}] 到 VLA home 的路径规划不通过：{type(e).__name__}: {e}"[:300])
    out["planned"] = not out["errors"]
    return out


# ---------------------------------------------------------------------------------------------------------------- #

def do(svc, plan: dict, speed=None, execute=False, t_request: Optional[float] = None, dry_run: bool = False,
       observe: bool = False) -> dict:
    """执行含 vla 任务的 plan（已通过 task_plan.validate 与 unsupported）。execute 同 cmd_do（False / True / "if_clean"）；
    dry_run：VLA 只采集观测与推理，不下发动作（用于联调：两臂仍会移到 VLA home 并回 home）；
    observe：VLA 运行期间发布观测（rb_server do 的 vla_observe，见模块说明）。

    返回 {"accepted", "segments": [{"kind": "run", "tasks", "result"} | {"kind": "vla", "task", "result"}], "completed", "failed",
    "holds", "held", "error", "stopped", "occupancy", "timing"}。completed / failed 汇总各段；某一段 if_clean 不通过（held）、登记失败或 VLA 未正常结束时
    停止，后续各段不执行（"stopped" 写明原因与剩余任务）。occupancy 汇总各普通任务段的托盘占用（格式同 pickplace.run，调度器据此在
    后续各次 do 中按格登记已放入的物体；VLA 放入的物体由调度器按登记表的目标格登记）。此前不返回，调度器把本次 do 放入的物体都当作
    已不在桌面、不再登记，后续 do 可能把物体放进已有物体的格。"""
    import pickplace

    t_req = time.time() if t_request is None else float(t_request)
    reg = registry()
    cfg = vla_config(reg)
    segs = tp.segments(plan)
    vla_ids = [s["task"]["vla"] for s in segs if s["kind"] == "vla"]
    errs = preflight(svc, reg, cfg, vla_ids)
    if errs:
        import signals

        return {"accepted": False, "stage": "precheck", "errors": errs, "failed": signals.rejected(plan, "precheck", errs),
                "timing": {"t_request": round(t_req, 3), "t_end": round(time.time(), 3)}}
    plan_objects = [dict(o) for o in plan["objects"]]
    moved: dict = {}                                     # 已离开原位置的物体 → 后续各段的登记（inside 条目，或 None）
    res = {"accepted": True, "segments": [], "completed": [], "failed": [], "holds": [], "held": False, "error": None, "stopped": None,
           "unable": plan.get("unable") or [], "occupancy": {}}
    mode = "if_clean" if execute == "if_clean" else bool(execute)
    for i, seg in enumerate(segs):
        pending = [s["task"] for s in segs[i:] if s["kind"] == "vla"]
        rest_names = [t["pick"] for s in segs[i:] for t in (s["tasks"] if s["kind"] == "run" else [s["task"]])]
        if seg["kind"] == "run":
            objects = segment_objects(plan_objects, moved, pending, reg)
            try:
                out = pickplace.run(svc, objects, seg["tasks"], seg["before"], speed, mode, instruction=plan.get("instruction"), kind="do",
                                    t_request=t_req if i == 0 else None)
            except pickplace.RegisterError as e:
                res["stopped"] = {"stage": "resolve", "errors": list(e.errors), "remaining": rest_names,
                                  "why": "该段登记物体失败（VLA 之后物体位置可能已变）：重新拍摄并只为剩余任务写 plan"}
                break
            res["segments"].append({"kind": "run", "tasks": seg["tasks"], "result": out})
            res["holds"].extend(out.get("holds") or [])
            if out.get("held") or not execute:
                res["held"] = res["held"] or bool(out.get("held"))
                if execute:
                    res["stopped"] = {"stage": "held", "remaining": rest_names, "why": "该段规划后有须先处理的问题（holds），没有运动"}
                    break
                continue                                  # 只规划：本段的物体在后续各段仍按原位置登记为障碍物（拍摄时它们还在桌面上）
            res["completed"].extend(out.get("completed") or [])
            res["failed"].extend(out.get("failed") or [])
            res.setdefault("skipped", []).extend(out.get("skipped") or [])
            moved.update(carried_over(out, {o["name"]: o for o in plan_objects}))
            for cname, slots in (out.get("occupancy") or {}).items():    # 调度器在后续各次 do 中按格登记本段放入的物体
                res["occupancy"].setdefault(cname, {}).update(slots)
            if out.get("error"):
                res["error"] = out["error"]
                res["stopped"] = {"stage": "run_error", "remaining": [n for n in rest_names if n not in seg_names(seg)],
                                  "why": "该段执行出错并停止"}
                break
            continue
        t = seg["task"]
        spec = reg["tasks"][t["vla"]]
        by_name = {o["name"]: o for o in plan_objects}
        if not execute:
            res["segments"].append({"kind": "vla", "task": t, "result": plan_vla(svc, t, reg, cfg)})
            moved[t["pick"]] = inside_entry(t["pick"], by_name[t["place_in"]], spec["slot"], spec["height_above_rim_cm"])
            continue
        svc.rec.start_run("vla", f"VLA {t['vla']}：{t['pick']} → {t['place_in']} {spec['slot']} 号格", request={"task": t, "dry_run": dry_run},
                          instruction=plan.get("instruction"))
        try:
            out = execute_vla(svc, t, plan_objects, reg, cfg, speed, dry_run=dry_run, observe=bool(observe))
        except Exception as e:  # noqa: BLE001
            svc.rec.end_run(None, f"{type(e).__name__}: {e}"[:300])
            raise
        svc.rec.end_run({k: out.get(k) for k in ("vla", "name", "ok", "verified")}, out.get("error"))
        res["segments"].append({"kind": "vla", "task": t, "result": out})
        if out["ok"]:
            res["completed"].append(t["pick"])
            moved[t["pick"]] = inside_entry(t["pick"], by_name[t["place_in"]], spec["slot"], spec["height_above_rim_cm"])
        else:
            res["failed"].append({"name": t["pick"], "kind": "vla", "error": out["error"],
                                  **({"takeover": out["takeover"]} if out.get("takeover") else {})})
        if out["stop"]:
            # holding：机械臂可能夹着铲子或物体（急停或放下失败），调度器据此安全停止、不再运动
            res["error"] = {"name": t["pick"], "error": out["error"], "vla": True, "holding": True}
            res["stopped"] = {"stage": "vla", "remaining": rest_names[1:], "why": out["error"]}
            break
    res["timing"] = {"t_request": round(t_req, 3), "t_end": round(time.time(), 3)}
    return res


def run_direct(svc, vla_ids, speed=None, t_request: Optional[float] = None, dry_run: bool = False, observe: bool = False) -> dict:
    """VLA 先行：不经 plan，按顺序执行登记表中的 VLA 任务 vla_ids（rb_server 的 vla_run 指令）。2026-12-04 用户要求：VLA 模式不先写
    plan，直接调用 VLA；VLA 结束、操作员确认后再写 plan 规划其余物体（sail/run_task.sh --vla）。
    每项的任务为 {"pick": 任务 id, "place_in": 登记表的 dest_model, "vla": 任务 id}；物体没有 point，执行前后不按掩码核对是否移走
    （VLA 正常结束时 ok 为 True、verified 为 "unknown"）。监测接管、异常结束后的放下与回 home 与 do 中的 VLA 段相同（execute_vla）。
    某一项 stop（急停或放下失败，机械臂可能夹着物体）时停止，其余不执行。返回值格式同 do（只有 VLA 段，没有 occupancy）。"""
    t_req = time.time() if t_request is None else float(t_request)
    reg = registry()
    cfg = vla_config(reg)
    ids = [str(i) for i in vla_ids]
    errs = preflight(svc, reg, cfg, ids) if ids else ["没有给出 VLA 任务"]
    if errs:
        return {"accepted": False, "stage": "precheck", "errors": errs,
                "failed": [{"name": i, "kind": "vla", "error": "；".join(errs)} for i in ids],
                "timing": {"t_request": round(t_req, 3), "t_end": round(time.time(), 3)}}
    res = {"accepted": True, "segments": [], "completed": [], "failed": [], "holds": [], "held": False, "error": None, "stopped": None,
           "unable": [], "occupancy": {}}
    for k, vid in enumerate(ids):
        spec = reg["tasks"][vid]
        t = {"pick": vid, "place_in": spec.get("dest_model") or "tray", "vla": vid}
        objs = [{"name": vid}, {"name": t["place_in"]}]
        svc.rec.start_run("vla", f"VLA {vid}（先行，不经 plan）：{t['place_in']} {spec['slot']} 号格",
                          request={"task": t, "dry_run": dry_run, "direct": True})
        try:
            out = execute_vla(svc, t, objs, reg, cfg, speed, dry_run=dry_run, observe=bool(observe))
        except Exception as e:  # noqa: BLE001
            svc.rec.end_run(None, f"{type(e).__name__}: {e}"[:300])
            raise
        svc.rec.end_run({k_: out.get(k_) for k_ in ("vla", "name", "ok", "verified")}, out.get("error"))
        res["segments"].append({"kind": "vla", "task": t, "result": out})
        if out["ok"]:
            res["completed"].append(vid)
        else:
            res["failed"].append({"name": vid, "kind": "vla", "error": out["error"],
                                  **({"takeover": out["takeover"]} if out.get("takeover") else {})})
        if out["stop"]:
            res["error"] = {"name": vid, "error": out["error"], "vla": True, "holding": True}
            res["stopped"] = {"stage": "vla", "remaining": ids[k + 1:], "why": out["error"]}
            break
    res["timing"] = {"t_request": round(t_req, 3), "t_end": round(time.time(), 3)}
    return res


# ---------------------------------------------------------------------------------------------------------------- #
# 目标格核对（VLA 先行之后，run_task.sh -y 自动登记前；见模块说明）

def _wrap(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _locate_container(svc, sid: str, model: dict) -> tuple:
    """头部图像 sid 中带模型托盘的位姿：(pose 或 None, 说明)。pose 为 {"arm", "origin", "yaw"}，与该臂的头部投影一致。
    托盘掩码取模型 text 各短语的文本实例中面积最大者（面积在 CONTAINER_AREA 范围内）；位置取头部掩码拟合的假设（dest_pose.fit_head），
    朝向由该臂腕部图像的沿口对齐（dest_pose.refine_wrist）在 4 个相差 90° 的假设中选定：外形接近正方形的托盘只凭头部掩码分不清朝向。
    依次尝试左臂、右臂；两臂的腕部对齐都未成功时返回 None（朝向不确定，不核对）。"""
    import dest_pose
    from target import _phrases, gripper_ignore

    cands = []
    for ph in _phrases(model.get("text")):
        for it in svc.segment(sid, "head", ph, None):
            m = np.asarray(it["mask"]) > 0
            if CONTAINER_AREA[0] * m.size < m.sum() < CONTAINER_AREA[1] * m.size:
                cands.append(m)
        if cands:
            break
    if not cands:
        return None, f"头部图像中没有分割到 {model['name']}（text {model.get('text')}）"
    cmask = max(cands, key=lambda m: int(m.sum()))
    snap = svc.snaps[sid]
    whys = []
    for arm in gg.ARMS:
        if f"{arm}_wrist" not in (snap.get("files") or {}):
            whys.append(f"{arm}：没有腕部图像")
            continue
        hyps = dest_pose.fit_head(svc.calib, arm, cmask, model)
        w = float(snap["grippers"][arm])
        r = dest_pose.refine_wrist(svc.calib, arm, snap["poses"][arm], svc.snap_image(sid, f"{arm}_wrist"), model, hyps,
                                   gripper_ignore(svc, arm, w, w))
        if not r["ok"]:
            whys.append(f"{arm}：{r.get('why')}")
            continue
        h = min(hyps, key=lambda h_: abs(_wrap(h_["yaw"] - r["yaw"])))
        if abs(_wrap(h["yaw"] - r["yaw"])) > SLOT_VERIFY_YAW:
            whys.append(f"{arm}：头部假设与腕部对齐的朝向相差 {np.degrees(abs(_wrap(h['yaw'] - r['yaw']))):.0f}°")
            continue
        return {"arm": arm, "origin": np.asarray(h["origin"], float), "yaw": float(h["yaw"])}, None
    return None, f"{model['name']} 的朝向不确定（腕部沿口对齐未成功：{'；'.join(whys)}）"


def slot_region(svc, arm: str, model: dict, slot_id: int, above_rim_m: float, origin, yaw: float, shape) -> np.ndarray:
    """目标格在头部图像中的区域（H×W bool）：该格开口边线在格底与“沿口以上 above_rim_m”两个高度处的投影之凸包。
    高出沿口的物体在斜视的头部图像中投影到开口以外，按登记表的高出量把区域向上延伸。"""
    import cv2
    import dest_pose

    k = next(i for i, s in enumerate(model["slots"]) if int(s["id"]) == int(slot_id))
    c = dest_pose.geometry(model)["slots"][k]
    floor = float(model["slots"][k].get("floor", 0.0)) / 1e3
    low = np.column_stack([c[:, :2], np.full(len(c), floor)])
    high = c + np.array([0.0, 0.0, max(0.0, float(above_rim_m))])
    P = dest_pose.to_arm(svc.calib, arm, np.vstack([low, c, high]), origin, yaw)
    h, w = shape
    uv = svc.calib.project_head(arm, P, img_size=(w, h))
    region = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(region, np.round(cv2.convexHull(uv.astype(np.float32))).astype(np.int32).reshape(-1, 2), 1)
    return region > 0


def verify_in_slot(svc, sid: str, ids, reg: Optional[dict] = None) -> dict:
    """VLA 先行之后核对各任务的物体是否在登记表的目标格内（头部图像 sid，两臂应在 home）。返回 {任务 id: {"in_slot": True / False /
    None（无法核对）, "overlap": 落在目标格区域内的最大比例, "why": 说明}}。同一托盘的位姿只求一次。"""
    import dest_model
    from target import _phrases

    reg = reg or registry()
    located: dict = {}

    def one(vid: str) -> dict:
        spec = reg["tasks"].get(vid)
        if spec is None:
            return {"in_slot": None, "overlap": None, "why": f"VLA 任务 {vid!r} 没有登记"}
        phrases = _phrases(spec.get("text"))
        if not phrases:
            return {"in_slot": None, "overlap": None, "why": "登记表没有该任务的 text，无法分割核对"}
        name = spec.get("dest_model") or "tray"
        if name not in located:
            model_ = dest_model.load(name)
            located[name] = (model_,) + _locate_container(svc, sid, model_)
        model, pose, why = located[name]
        if pose is None:
            return {"in_slot": None, "overlap": None, "why": why}
        insts = []
        for ph in phrases:
            insts += [m for m in (np.asarray(it["mask"]) > 0 for it in svc.segment(sid, "head", ph, None))
                      if 50 < m.sum() < OBJECT_AREA_MAX * m.size]
        if not insts:
            return {"in_slot": False, "overlap": 0.0, "why": f"头部图像中没有分割到 {phrases}"}
        above = float((spec.get("height_above_rim_cm") or [0.0, 0.0])[-1]) / 100.0
        region = slot_region(svc, pose["arm"], model, int(spec["slot"]), above, pose["origin"], pose["yaw"], insts[0].shape)
        best, inside = 0.0, False
        for m in insts:
            frac = float((m & region).sum()) / float(m.sum())
            v, u = np.argwhere(m).mean(axis=0)
            best = max(best, frac)
            inside = inside or (frac >= SLOT_VERIFY_MIN and bool(region[int(round(v)), int(round(u))]))
        return {"in_slot": inside, "overlap": round(best, 3),
                "why": (f"{spec['slot']} 号格内看到 {phrases}" if inside
                        else f"{spec['slot']} 号格内没有看到 {phrases}（落在格内的比例至多 {best:.2f}）")}

    out: dict = {}
    for vid in ids:
        try:
            out[vid] = one(vid)
        except Exception as e:  # noqa: BLE001 - 核对失败（分割服务不可用、模型缺失等）只影响是否自动登记
            out[vid] = {"in_slot": None, "overlap": None, "why": f"核对失败：{type(e).__name__}: {e}"[:300]}
    return out


def seg_names(seg: dict) -> list:
    return [t["pick"] for t in seg["tasks"]] if seg["kind"] == "run" else [seg["task"]["pick"]]
