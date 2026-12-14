"""姿态选择与位姿序列规划：除了抓取对开合方向的要求，夹爪的倾角与朝向由求解在候选中选择。

    top_poses / _top_options / plan_pregrasp    顶部下抓：姿态候选、按代价的最佳优先搜索、预抓取位
    plan_side                                   侧向抓取
    plan_approach                               接近路径（抓取方式、过渡点），整段路径经 check_chain 检查
    solve_options / free_cands                  姿态不受任务约束的位姿（抬起、释放、后退）的候选与求解
    carry_plan / carry_seq                      搬运高度、落点、抬起位 → 中间点 → 释放位的序列
    check_chain                                 位姿序列的逆解与关节插补路径检查（各阶段共用）
    grasp_reachable                             选臂预检（与规划使用同一份姿态候选）

逆解一律经 svc.plan（robot_utils Arm.plan_p）；候选筛选用 quick（只接受与起点连续的解），见 _plan_from。"""

from __future__ import annotations

from typing import Optional

import threading
import time

import cv2
import numpy as np

import grasp_geom as gg
from dest import carry_top, slot_of
import motion as mo
from motion import BODY_DEPTH, FINGER_LEN, FINGER_W, GRIP_CLOSED_W, NEAR_MARGIN, OBS_MARGIN, PATH_DIP, PathError, _hz, approach_slow, carry_slow, grip_hit, line_path, obs_dist, path_metrics, ru_direct_reason, sync_moves, wsched
from target import ROUND_RATIO, SLENDER_RATIO, coarse_estimate, grip_span, gripper_ignore


PREGRASP_CLEAR = 0.04              # 预抓取位 TCP 高出高度上界的距离 m

BRANCH_DQ = 1.0                    # 预抓取位 → 抓取位的关节变化超过该值（rad，约 57°）视为两者的逆解不在同一分支，该候选在规划阶段剔除
#                                    （plan_pregrasp、grasp_reachable）：下探约 9 cm 的短段不应需要整条臂重构


class PlanError(RuntimeError):
    """按当前估计求不出可行的位姿序列（接近、下探或搬运）；机械臂没有夹持物体。换一条臂或场景变化后可能可行。"""


SAFE_CLEAR = 0.04                  # 过渡点：TCP 高出路径走廊内物体高度上界的距离 m

VIEW_MARGIN_PX = 40                # 预抓取位的腕部图像中，目标（立方体投影）离图像边界的最小距离 px
PREGRASP_CLEARS = (PREGRASP_CLEAR, 0.06, 0.08, 0.10)      # 预抓取位的高度余量候选：目标在腕部图像中放不下时逐级抬高 m


GRIP_FIT_MARGIN = 0.004            # 夹持宽度（两指接触物体时的间距，target.grip_span）加该值超过夹爪量程时判为放不进夹爪 m（fits_gripper）。
#                                    依据：腕部闭环的宽度估计相对卷尺真值 −6% ~ +2%（10 cm 处偏小时至多 +2 mm 的补偿）与夹爪量程读数约 2 mm 的
#                                    差别；不含下探时的两侧余量（OPEN_MARGIN 只决定张开多少，余量不足时照样能夹：2026-11-17 橘子 8.4 cm）。
#                                    此前 pickplace.grasp_params 用无名的 1.2 cm（宽 8.9~9.6 cm 的杯子、芒果等 5 次被拒绝），approach 的
#                                    末段检查用 0，两处结论相反


def fits_gripper(span: float, max_open: float) -> bool:
    """夹持宽度 span 的物体能否放进量程 max_open 的夹爪（抓取参数与末段检查共用的唯一判据，见 GRIP_FIT_MARGIN）。"""
    return float(span) + GRIP_FIT_MARGIN <= float(max_open)


def open_width(svc, arm: str, r: dict, c_dir) -> float:
    """下探前的两指间距：目标在开合方向 c_dir 上的夹持宽度（指面条带内的截面宽度，target.grip_span）+ 2 × OPEN_MARGIN，不超过夹爪量程。
    捏取（r["pinch"]，模型指定）为捏取的张开宽度 r["pinch_w"]；软物体（r["soft"]）宽于夹爪量程时抓取时改为捏取，同样取 r["pinch_w"]。
    此前一律按物体宽度计（纸巾包按 10 cm 检查路径，实际只张开 5~6 cm，被判为手指进入相邻的芒果）。"""
    max_open = float(svc.arm(arm).backend.gripper_max_width_m)
    w = grip_span(r, c_dir, svc.calib.table_n[arm]) + 2 * OPEN_MARGIN
    if r.get("pinch_w") and (r.get("pinch") or (r.get("soft") and w > max_open)):
        return float(min(max_open, r["pinch_w"]))
    return float(min(max_open, w))


def any_dir(r: dict) -> bool:
    """开合方向不受物体宽度限制的目标：软物体（不必整件位于两指之间，可以只抓一部分）与捏取。"""
    return bool(r.get("soft") or r.get("pinch"))


FLIP_JOINTS = (0, 2, 4, 6)         # 判断翻转构型的关节：j1、j3、j5、j7（j2、j4、j6 为俯仰，接近桌面时本就变化大）。j7 只转动夹爪，不构成整臂
#                                    翻转；384 例可达性取样中去掉它不改变任何结果（“只因 j7 被判为翻转”的位置为 0），取样范围以外没有数据，保留
FLIP_DQ = np.radians(100.0)        # 上述关节相对 home 转过该值以上视为翻转构型，不用作预抓取位（2026-11-16 右臂抓纸巾：随机起点求得
#                                    j1 145°、j5 110°、j7 −84° 的构型并执行，途中相机转到夹爪下方；左臂抓水瓶 j5 −118°、j7 −47°）


LIMIT_PAD = np.radians(1.5)        # 机械臂停留并由此出发做下一段运动的位姿（预抓取位、过渡点 / 后退点、抬起位、释放位）的关节解，每个关节距限位至少
#                                    留出的距离 rad；不足的解不采用（near_limit）。限位取 robot_utils 后端的 joint_limits（连接时读取控制器上报值）。
#                                    防的事故：停在限位上时读数略超限位，之后以读数为起点 / 目标的指令被 robot_utils 的限位检查（容差 1e-9 rad）拒绝
#                                    （2026-11-16 螺丝刀：过渡点 j7 = 90°，JointLimitError；2026-11-19 木块：释放位 j7 = −90.0°，读数 −1.5708 /
#                                    限位 −1.570797，下放的直线规划被拒绝，物体在格上方松开）。读数超出的量是 1e-6 rad 量级。
#                                    取值依据：motion.inside_limits 把“在限位上或超出不多于 LIMIT_READ_TOL（1°）”的读数夹回限位以内
#                                    LIMIT_INSET（0.5°）；本值取两者之和 1.5°：按本值规划的停留点，读数误差在 1° 以内时仍在限位以内、也不在
#                                    inside_limits 会改动的范围内，两者不重叠。分工：本值保证规划出的停留点自身不贴限位（之后的关节运动
#                                    checked_move、绕行路径 move_path 都以读数为起点）；inside_limits 用于直线运动（释放位 → 下放位 →
#                                    退回、立起时的原地转腕）与同步关节运动（checked_move 流式执行）的起点，处理没有按本值筛选的位姿
#                                    （直线路径的终点可以正好在限位上：2026-11-25 立起后 j4 读数超出限位 0.13°，下一段搬运被拒绝）。
#                                    此前同一事故有三个余量：WRIST_EDGE 3°（预抓取位 / 过渡点，只查 j5~j7）、LIFT_PAD 2°（抬起位）、JOINT_PAD 5°
#                                    （释放位，7 个关节）。穷举基准中只套 5° 一条通过 134 / 387，去掉后全部规则的通过数 17 → 32；可达性取样
#                                    3° → 1° 可行 243 → 259 / 384。腕部贴近限位另有代价项 WRIST_MARGIN（只排序，不剔除）


def near_limit(svc, arm: str, q, pad: float = None) -> bool:
    """关节解 q 是否有关节（j1~j7）距限位不足 pad（缺省 LIMIT_PAD）。"""
    lim = np.asarray(svc.arm(arm).backend.joint_limits, float)
    q = np.asarray(q, float)[:7]
    return bool(np.min(np.minimum(q - lim[:, 0], lim[:, 1] - q)) < (LIMIT_PAD if pad is None else pad))


def flipped(svc, arm: str, q) -> bool:
    """关节解 q 相对 home 是否为翻转构型（FLIP_JOINTS 中任一关节转过 FLIP_DQ 以上）。"""
    q_home = np.asarray(svc.arm(arm).settings.home_joints, float)[:7]
    return bool(np.max(np.abs(np.asarray(q, float)[:7] - q_home)[list(FLIP_JOINTS)]) > FLIP_DQ)


def view_fits(svc, arm: str, pose6, c, r: dict, width: float) -> bool:
    """法兰位姿 pose6 的腕部图像中，目标（垂足 c、估计 r 的立方体）的投影离图像边界不少于 VIEW_MARGIN_PX，
    且与两指间距 width 时的夹爪遮挡区域重叠不超过其面积的 5%（末段修正要求轮廓完整）。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    import viz

    pts = viz.cuboid_corners(np.asarray(c, float), r["axis"], r["length"], r["width"], float(r.get("height_top", r["height"])), n)
    uv = cal.project_wrist(arm, pose6, pts)
    ign = gripper_ignore(svc, arm, width, width)
    H, W = ign.shape[:2]
    m = VIEW_MARGIN_PX
    if not ((uv[:, 0] >= m) & (uv[:, 0] < W - m) & (uv[:, 1] >= m) & (uv[:, 1] < H - m)).all():
        return False
    pm = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(pm, cv2.convexHull(np.rint(uv).astype(np.int32).reshape(-1, 1, 2)), 1)
    a_ = pm > 0
    return float((a_ & ign).sum()) <= 0.05 * max(float(a_.sum()), 1.0)


PREGRASP_TILTS = (0.0, -5.0, 5.0, -10.0, 10.0, -15.0, 15.0, -30.0, 30.0, -45.0, 45.0)   # 顶部下抓可用的接近倾角 °（负值为朝基座一侧倾斜）
# ±5° / ±10°：接近竖直时 j7 的转轴沿开合方向（水平），j7 决定夹爪的俯仰；TCP 升高时保持严格竖直所需的 j7 超过 ±90° 限位，
# 倾斜几度即可退回限位内（2026-11-16 水瓶：用户拖动的姿态偏离竖直 3.5°，TCP 26.5 cm 时 j7 = 88.4°；严格竖直的候选需 92~133°）
PREGRASP_TRY = 6                   # 按代价依次尝试的抓取姿态个数上限
LIFT_PROBE = 0.18                  # 选抓取姿态时试算的抬起高度 m（搬运高度通常为 18~22 cm）
LIFT_PROBE_N = 10                  # 试算抬起时按附加代价依次尝试的抬起姿态个数上限（free_cands：保持姿态、改变倾角、偏转）
GROUP_BIAS = 0.3                   # 开合方向的各组候选按优先顺序每组增加的代价
POSE_W_DQ = 0.5                    # 代价中“抓取位相对当前关节角的最大变化”的权重（每 rad）。此前为 0.15：2026-11-16 水瓶选中
#                                    关节变化 132° 的倾斜 45° 姿态（只加 0.35），而不是手腕几乎不转、相机朝上的近竖直姿态
CAM_UP_REF, CAM_LOW_W = 0.10, 5.0  # 相机光心高出 TCP 不足 CAM_UP_REF（m）时，每米不足计 CAM_LOW_W 的代价：倾斜时相机落到
#                                    夹爪下方一侧（倾斜 45° 时只高 2.8 cm），从侧面看目标，末段修正得不到俯视帧
WRIST_NEAR_TOL = np.radians(10.0)  # 与当前手腕朝向对应的开合方向和已有各组相差不足该值时不另加一组
SKEW_DEVS = (15.0, 30.0)           # 细长物体的开合方向相对“垂直于长边”的偏离候选 °（正负各一组）。腕部关节行程小（j6 −42°~50°、j7 ±90°），垂直于
#                                    长边的方向在工作区的一部分位置没有逆解：384 个位置 × 朝向的取样中只取垂直方向可行 63%，允许偏离 15° / 30° 后
#                                    74% / 81%；2026-11-18 ~ 20 实机 7 次“抓取位不可达”。偏斜夹持时两指先各以指面的一条边接触物体侧面，
#                                    闭合的力偶把物体带正到侧面贴住指面：夹紧后的朝向与闭合宽度见 pickplace.skew_grasp


def top_poses(svc, arm: str, c, r: dict, psi0: Optional[float] = None, q0=None) -> list:
    """顶部下抓的姿态候选（不求逆解）：[(组序号, 倾角 °, 开合方向 psi rad, 法兰姿态 R), ...]。选臂预检、预抓取位规划、
    下探前的备选姿态共用这一份候选。

    开合方向按优先顺序分组：第 0 组垂直于长边（psi0 给出时只有 psi0 这一组）；近似圆形或方形的物体（长 / 宽 < ROUND_RATIO）
    依次另加 90°、45°、135°；长条物体（长宽比小于 SLENDER_RATIO）在长边加两侧余量不超过夹爪量程时另加沿长边夹持，细长物体不加。
    细长物体另加偏离“垂直于长边” ±SKEW_DEVS 的方向（组序号 2 起，排在垂直方向与手腕朝向之后；见 SKEW_DEVS）。另加一组“与当前手腕朝向相同的开合方向”
    （wrist_psi，组序号按 1 计）：物体在该方向上的跨度加两侧余量放得进夹爪时，手腕基本不转、相机保持在上方（2026-11-16 水瓶：
    被误估为长条，各组都不含用户拖动示范的开合方向）。开合方向应跨过物体的短边：软物体的短边加两侧余量放得进夹爪时（soft_fits）
    与硬物体用同一套分组（跨度放不进夹爪的方向不出现），照常夹持、不捏取。只有捏取（模型指定）与短边本身放不进夹爪的软物体
    不受宽度限制：第 0 组仍为垂直于长边（捏取同样跨短边），当前手腕朝向与其余方向组序号按 1 计，由可达性与代价在各组之间选择。
    此前软物体一律以当前手腕朝向为第 0 组（2026-11-16 右臂抓纸巾：按硬盒子只允许垂直于长边时落到翻转构型）：2026-11-20 立着的
    纸巾包（9.7 × 3.8 cm，短边放得进）因此选了与长轴只差 38° 的开合方向，该方向上的宽度 10.0 cm 超出量程，被改为捏取，两指合到 0。
    每组在 PREGRASP_TILTS 的各倾角上取 psi 与 psi + 180° 两个等价朝向。q0：规划起点的关节角（缺省为当前），决定“当前手腕朝向”一组。
    倾斜绕开合方向进行（approach_R about_c），开合方向保持水平、两指内侧面竖直。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    c = np.asarray(c, float)
    fixed = psi0 is not None
    if psi0 is None:
        c0 = np.cross(n, _hz(r["axis"], n))
        psi0 = float(np.arctan2(c0[1], c0[0]))
    max_open = float(svc.arm(arm).backend.gripper_max_width_m)
    groups = [(0, psi0)]
    round_ = float(r["length"]) < ROUND_RATIO * float(r["width"])
    slender = float(r["length"]) >= SLENDER_RATIO * float(r["width"])     # 细长物体：不沿长边夹（见 SLENDER_RATIO）
    soft_fits = bool(r.get("soft")) and not r.get("pinch") and float(r["width"]) + 2 * OPEN_MARGIN <= max_open
    free = any_dir(r) and not soft_fits                     # 捏取，或短边本身放不进夹爪的软物体：开合方向不受宽度限制
    if not fixed and free:
        # 首选垂直于长边（跨短边），其次当前手腕朝向（手腕不转）与另外三个方向
        pw = wrist_psi(svc, arm, q0)
        groups = [(0, psi0)] + ([(1, pw)] if pw is not None and abs(np.angle(np.exp(2j * (pw - psi0)))) / 2 >= WRIST_NEAR_TOL else []) + \
            [(1, psi0 + np.radians(d)) for d in (90.0, 45.0, 135.0)
             if pw is None or abs(np.angle(np.exp(2j * (pw - psi0 - np.radians(d))))) / 2 >= WRIST_NEAR_TOL]
    elif not fixed and round_:
        groups += [(k + 1, psi0 + np.radians(d)) for k, d in enumerate((90.0, 45.0, 135.0))]
    elif not fixed and not slender and float(r["length"]) + 2 * OPEN_MARGIN <= max_open:
        groups += [(1, psi0 + np.pi / 2)]
    skew = []
    if not fixed and not free and slender:
        # 细长物体：偏离垂直方向的开合方向（偏斜夹持）。该方向上的夹持宽度（指面条带内）加两侧余量须放得进夹爪
        for k, dev in enumerate(SKEW_DEVS):
            for sg in (1.0, -1.0):
                p_ = psi0 + sg * np.radians(dev)
                phi = np.radians(dev)
                # 两指的指面须完整落在物体的长侧面上（距端部不少于 GRIP_OFF_END）：越出端部时夹在角上，不会被带正
                on_side = 0.5 * float(r["length"]) >= 0.5 * float(r["width"]) * np.tan(phi) + 0.5 * FINGER_W / np.cos(phi) + GRIP_OFF_END
                if on_side and grip_span(r, np.array([np.cos(p_), np.sin(p_), 0.0]), n) + 2 * OPEN_MARGIN <= max_open:
                    skew.append((2 + k, p_))
    if not fixed and not free:
        pw = wrist_psi(svc, arm, q0)
        if pw is not None and slender and abs(np.angle(np.exp(2j * (pw - psi0)))) / 2 > np.pi / 4:
            pw = None                                       # 细长物体：手腕朝向更接近长边（与垂直方向夹角 > 45°）时不加这一组
        # 近似圆形的物体各方向的跨度按长边（直径）计：按矩形计时斜向为对角线（6.5 cm 的瓶子 9.2 cm），放不进夹爪
        span = (float(r["length"]) if round_ else grip_span(r, np.array([np.cos(pw), np.sin(pw), 0.0]), n)) if pw is not None else None
        if pw is not None and span + 2 * OPEN_MARGIN <= max_open:
            near = [k for k, (_, p_) in enumerate(groups) if abs(np.angle(np.exp(2j * (pw - p_)))) / 2 < WRIST_NEAR_TOL]
            if near:                                        # 已有一组与之接近（圆形物体的 45° 组等）：该组的组序号按 1 计
                groups[near[0]] = (min(groups[near[0]][0], 1), groups[near[0]][1])
            else:
                groups.append((1, pw))
    # 偏斜夹持的各组排在最后；与已有各组（手腕朝向一组）相差不足 WRIST_NEAR_TOL 的不重复加入
    groups += [(gi, p_) for gi, p_ in skew if all(abs(np.angle(np.exp(2j * (p_ - q_)))) / 2 >= WRIST_NEAR_TOL for _, q_ in groups)]
    out = []
    for gi, p_ in groups:
        for tilt in PREGRASP_TILTS:
            for psi in (p_, p_ + np.pi):
                Rk = cal.approach_R(arm, c + (float(r["height_upper"]) + PREGRASP_CLEAR) * n, psi, np.radians(tilt), about_c=True)
                if Rk is not None:
                    out.append((gi, float(tilt), float(psi), Rk))
    return out


def start_pose(svc, arm: str, q0=None) -> np.ndarray:
    """规划起点的法兰位姿：q0（关节角，预先规划下一件时为释放位的解）的正运动学；q0 为 None 时取当前位姿。"""
    a = svc.arm(arm)
    p = None if q0 is None else a.fk_pose(np.asarray(q0, float)[:7])
    return np.asarray(a.get_pose() if p is None else p, float)


def start_joints(svc, arm: str, q0=None) -> np.ndarray:
    """规划起点的关节角：q0 给出时取 q0，否则取当前关节角。"""
    return np.asarray(svc.arm(arm).get_joints() if q0 is None else q0, float)[:7]


def wrist_psi(svc, arm: str, q0=None) -> Optional[float]:
    """当前（或起点 q0 处）手腕朝向对应的开合方向：法兰开合轴（第 3 列）在桌面上的投影的方向角 rad；开合轴接近竖直时返回 None。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    c_ = gg.pose_to_T(start_pose(svc, arm, q0))[:3, 2]
    c_ = c_ - (c_ @ n) * n
    if np.linalg.norm(c_) < 0.3:
        return None
    return float(np.arctan2(c_[1], c_[0]))


def cam_low_pen(svc, arm: str, tcp, Rk) -> float:
    """抓取位上相机光心高出 TCP 不足 CAM_UP_REF 的代价（见 CAM_LOW_W）。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    up = float((np.asarray(cal.wrist_cam_T(arm, cal.flange_for_R(arm, tcp, Rk)), float)[:3, 3] - np.asarray(tcp, float)) @ n)
    return CAM_LOW_W * max(0.0, CAM_UP_REF - up)


def lift_ok(svc, arm: str, p_tcp, R, q_from, obstacles, width, quick: bool) -> bool:
    """抓取之后能否抬起到 p_tcp：抬起位姿态由求解选择（free_cands 的前 LIFT_PROBE_N 个：保持姿态、绕桌面法向偏转、改变倾角，
    与搬运时 carry_seq 选抬起位的候选相同），有一个逆解可行且 q_from → 该解的关节插补路径通过 path_metrics 即可。
    此前只试“保持抓取姿态竖直抬起”：近竖直的姿态在高处 j7 超限，全部被判为抬起受阻（2026-11-16 水瓶），而实际搬运时
    抬起位可以改变姿态。"""
    # 按候选的附加代价排序：保持姿态、改变倾角在前，绕桌面法向偏转在后（偏转不改变 j7，解不了近竖直姿态在高处 j7 超限的问题）
    for _, _, pose in sorted(free_cands(svc, arm, p_tcp, R, w_yaw=LIFT_W_YAW), key=lambda x: x[0])[:LIFT_PROBE_N]:
        try:
            q_l = np.asarray(_plan_from(svc, arm, pose, q_from, quick)["q_to"], float)
        except Exception:  # noqa: BLE001
            continue
        if path_metrics(svc, arm, q_from, q_l, obstacles=obstacles, width=width, sync=sync_moves(svc, arm))["ok"]:     # 抬起等待到位
            return True
    return False


LOW_TILT_W = 0.4                   # 矮物体（low_object）的倾角另加的代价权重（每 rad）：倾斜时指尖须离桌面 tilt_floor，优先竖直下抓


def low_object(r: dict) -> bool:
    """顶面（估计与模型上限中较高者）低于 FINGER_LEN − 1 cm 的物体：抓取位由指尖离桌面的下限决定，竖直下抓时指尖可降到桌面。"""
    vlm = r.get("vlm")
    top = max(float(r.get("height_top", r.get("height", 0.0))), float(vlm[1]) if vlm is not None else 0.0)
    return top < FINGER_LEN - 0.01


TIP_OVERLAP_MIN = 0.004            # 矮物体：指尖与物体侧面的重叠高度（厚度 − 抓取位 TCP 离桌面的高度）至少为该值与厚度一半中较大者 m
TIP_LIFT_W = 0.5                   # 矮物体：倾斜使指尖离开桌面的高度占厚度的比例，在代价中的权重（每 1.0 折合的关节变化 rad）


def grip_thickness(r: dict) -> float:
    """判断指尖重叠时所用的物体厚度 m：模型给出高度范围（vlm）时取其下限与估计顶面中较小者，否则取估计顶面。薄物体的估计与模型范围
    都可能偏厚（2026-11-19 小遥控器实物约 0.9 cm，模型范围 1~2.5 cm、粗定位取中值 1.75 cm），取较小者偏于保守。"""
    h = float(r.get("height_top", r.get("height", 0.0)))
    vlm = r.get("vlm")
    return min(h, float(vlm[0])) if vlm is not None else h


def tip_overlap(r: dict, h_g: float) -> tuple:
    """抓取位 TCP 离桌面 h_g（grasp_height）时指尖与矮物体侧面的重叠：返回 (是否足够, 附加代价, 说明)。
    倾斜下抓时 TCP 不低于 tilt_floor（指尖下沿的端点低于 TCP），薄物体上两指只夹住上部：2026-11-19 小遥控器（厚约 0.9 cm、边缘圆滑）
    以 −15° / −30° 倾角抓取，TCP 抬到 7.6 / 10 mm，两次闭合后都从两指间滑出（夹持力 0.1 N）；前一天竖直或 −5° 抓取三次都夹到。
    要求重叠（厚度 − h_g）不少于 max(厚度 / 2, TIP_OVERLAP_MIN)，即指尖低于物体半高；h_g 不高于 GRASP_TABLE_CLEAR（指尖降到桌面以上
    2 mm，竖直下抓的最低处）时总是足够：此前只豁免 h_g 为 0，2026-12-01 指尖改为留 2 mm 后，保守厚度不足 6 mm 的薄物体（如 0.9 cm 的
    合成薄片，模型范围下限更小）各姿态都被剔除。附加代价 = TIP_LIFT_W × h_g / 厚度（不超过 1）。顶面不低于 FINGER_LEN − 1 cm 的物体
    （low_object 为假）不受限制。"""
    h_g = float(h_g) - float(r.get("table_lift") or 0.0)  # 相对实际接触的桌面（见 grasp_height 的 table_lift）
    if not low_object(r) or h_g <= GRASP_TABLE_CLEAR + 1e-4:
        return True, 0.0, ""
    t = max(grip_thickness(r), 1e-3)
    need = max(0.5 * t, TIP_OVERLAP_MIN)
    pen = TIP_LIFT_W * min(float(h_g) / t, 1.0)
    if t - float(h_g) < need - 1e-6:       # 容差：恰好等于所需重叠时通过（2026-12-01 16:28 眼镜盒厚 33.0 mm、指尖 16.5 mm，四个倾斜姿态因浮点误差被拒）
        return False, pen, f"指尖离桌面 {h_g * 1e3:.1f} mm，与厚 {t * 1e3:.1f} mm 的物体侧面重叠 {max(t - h_g, 0.0) * 1e3:.1f} mm，少于 {need * 1e3:.1f} mm"
    return True, pen, ""


def _top_options(svc, arm: str, c, r: dict, cands: list, obstacles, q_now, quick: bool):
    """按代价升序逐个产出 cands（top_poses）中可行的抓取姿态：(代价, 倾角, {"psi", "open_w"}, R)。

    代价 = 腕部贴近限位的惩罚 + POSE_W_TILT × 倾角（矮物体另加 LOW_TILT_W × 倾角）+ POSE_W_DQ × 相对当前关节角的最大变化 + GROUP_BIAS × 组序号
    + 相机低于夹爪的代价（cam_low_pen）+ 矮物体指尖抬高的代价（tip_overlap；指尖与物体侧面重叠不足的候选剔除），
    抬起受阻再加 1.0：抓取之后要抬起 LIFT_PROBE，抬起位的姿态可以改变（lift_ok），
    各抬起姿态都不可行（无解、关节跳变，或相机 / 夹爪本体经过相邻物体）的姿态排到后面。
    最佳优先搜索：每个候选的代价分三步算出，各步的值都是最终代价的下界（未求逆解：倾角、组与相机高度的部分；已求抓取位：不含抬起；
    已试算抬起：最终值）；每次取下界最小的候选推进一步，推进完的候选位于最前时产出。产出顺序与“全部算完再排序”相同，
    而下界高于已产出者的候选不必求解（2026-11-14 离线计时：近似圆形的物体 56 个候选原先全部求两次逆解，约 2.9 s）。
    抓取位上两指（张开到 open_width）、夹爪本体与相机进入相邻物体（间距 NEAR_MARGIN）或没有逆解的候选被剔除，原因写入
    svc._top_why。quick：逆解只接受与起点连续的解（见 _plan_from）。
    r 带以下两项时（只由 pickplace.run 在规划接近路径的估计上给出，target.coarse_estimate 随之携带；闭环估计不带，下探前的备选姿态不受影响）
    只改变候选的排序，不剔除候选，碰撞、路径与余量的判据不变：
      r["release_cost"](c, R, q_seed) → 附加代价：带格的放置目标在抓取姿态 R 下释放位没有逆解时为正值（pickplace.release_rank，判据与
          _take 的 release_probe 相同）。只对即将产出的候选求一次（第 2 步之后），有附加代价时加上后放回堆中，可行者先产出；
      r["pose_pref"] = {"poses": [(倾角 °, 开合方向 rad), ...], "bonus": 代价减少量}：上一件搬运期间预先求得的可行抓取姿态
          （pickplace.pre_carry），匹配者的代价自第 0 步起减去 bonus（各步仍为最终代价的下界）。"""
    import heapq

    cal, n = svc.calib, svc.calib.table_n[arm]
    w_tilt = POSE_W_TILT + (LOW_TILT_W if low_object(r) else 0.0)
    rel_cost = r.get("release_cost")
    pref = r.get("pose_pref") or {}
    pref_poses, pref_bonus = list(pref.get("poses") or ()), float(pref.get("bonus") or 0.0)
    heap, thin = [], {}
    for k, (gi, tilt, psi_k, Rk) in enumerate(cands):
        h_g0 = grasp_height(r, Rk, n)
        ok, pen, why_ = tip_overlap(r, h_g0)                # 矮物体：倾斜使指尖抬高，与物体侧面的重叠不足者剔除，其余计入代价
        if not ok:
            thin.setdefault(float(tilt), why_)
            continue
        if pref_poses and any(abs(float(tilt) - float(t_)) < 1e-6 and abs(np.angle(np.exp(1j * (float(psi_k) - float(p_))))) < 1e-3
                              for t_, p_ in pref_poses):
            pen -= pref_bonus
        heap.append((w_tilt * abs(np.radians(tilt)) + GROUP_BIAS * gi + cam_low_pen(svc, arm, c + h_g0 * n, Rk) + pen, 0, k, None))
    if thin and hasattr(svc, "_top_why"):
        svc._top_why.append(f"倾角 {'、'.join(f'{t_:.0f}°' for t_ in sorted(thin))}：{next(iter(thin.values()))}（指尖须低于物体半高）")
    heapq.heapify(heap)
    while heap:
        cost, stage, k, st = heapq.heappop(heap)
        gi, tilt, psi, Rk = cands[k]
        tag = f"倾角 {tilt:.0f}° 开合方向 {np.degrees(psi) % 180:.0f}°"
        if stage == 2:
            if rel_cost is not None and "rel" not in st:
                extra = float(rel_cost(c, Rk, st["q_g"]))
                st = dict(st, rel=extra)
                if extra > 0.0:                             # 释放位没有逆解：降级（加上附加代价后放回），不剔除
                    heapq.heappush(heap, (cost + extra, 2, k, st))
                    continue
            yield cost, tilt, {"psi": float(psi), "open_w": st["ow"]}, Rk
        elif stage == 0:
            ow = open_width(svc, arm, r, Rk[:, 2])
            h_g = grasp_height(r, Rk, n)
            gpose = cal.flange_for_R(arm, c + h_g * n, Rk)
            hit = grip_hit(svc, arm, gpose, ow, obstacles, NEAR_MARGIN, detail=True)
            if hit:
                svc._top_why.append(f"{tag}：抓取位（两指间距 {ow * 100:.1f} cm）进入 {hit}")
                svc._top_blocked = True                     # 抓取位进入相邻物体（plan_approach 据此改试偏离中心的抓取点）
                continue
            try:
                q_g = np.asarray(_plan_from(svc, arm, gpose, q_now, quick)["q_to"], float)
            except Exception as e:  # noqa: BLE001
                svc._top_why.append(f"{tag}：抓取位 {type(e).__name__}")
                continue
            heapq.heappush(heap, (cost + _lim_pen(svc, arm, q_g) + POSE_W_DQ * float(np.max(np.abs(q_g - q_now))), 1, k,
                                  {"ow": ow, "q_g": q_g, "h_g": h_g}))
        else:
            if not lift_ok(svc, arm, c + (st["h_g"] + LIFT_PROBE) * n, Rk, st["q_g"], obstacles, st["ow"], quick):
                cost += 1.0
            heapq.heappush(heap, (cost, 2, k, st))


def plan_pregrasp(svc, arm: str, c, r: dict, psi0: Optional[float] = None, obstacles=None, skip=(), q0=None, obj_c=None,
                  precheck: bool = False, quick_only: bool = False) -> Optional[dict]:
    """顶部下抓的预抓取位：TCP 在垂足 c 正上方、高出高度上界 clear；开合方向、接近倾角与两个等价朝向由求解按代价选择
    （候选见 top_poses，代价与搜索见 _top_options）。此前按固定的倾角顺序取第一个可达者：夹爪竖直向下只在工作空间的小部分区域
    可达，且取到的解常停在腕部限位边上，随后的下探 / 抬起 / 搬运没有连续的逆解。

    按代价依次取至多 PREGRASP_TRY 个抓取姿态求预抓取位：预抓取位须可达，且以它的解为起点求抓取位时关节变化不超过 BRANCH_DQ
    （否则下探 9 cm 需要整条臂重构，离线仿真 2026-11-13：161°）。高度余量 clear 取 PREGRASP_CLEARS 中第一个使目标在腕部图像中
    完整可见（view_fits）的值，都不满足时取其中第一个可行者；都不可行时再试 2 / 1 cm。
    skip：不再考虑的 (倾角, 开合方向) 组合（plan_approach 中路径检查不通过者）。没有可行姿态时返回 None，原因在 svc._top_why。
    q0：规划起点的关节角（缺省为当前关节角；预先规划下一件时为释放位的解）。obj_c：物体中心的垂足（抓取点 c 偏离中心时，判断目标在
    腕部图像中是否完整可见用；缺省同 c）。
    precheck（只规划阶段的预检 grasp_plannable）：按缺省重启筛选的第二遍只取首选开合方向（第 0 组）的候选，其余与规划相同。不可达的
    物体在第二遍中每个候选都要试完全部随机起点（每个约 0.4 s），全部分组都试时一件近似圆形的物体约 35 s。quick_only：只做第一遍。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    c = np.asarray(c, float)
    obj_c = c if obj_c is None else np.asarray(obj_c, float)
    obstacles = (getattr(svc, "path_obstacles", None) or []) if obstacles is None else obstacles
    h_up = float(r["height_upper"])
    q_now = start_joints(svc, arm, q0)
    cands = [x for x in top_poses(svc, arm, c, r, psi0, q0=q0)
             if not any(abs(x[1] - t_) < 1e-6 and abs(np.angle(np.exp(1j * (x[2] - p2)))) < 1e-3 for t_, p2 in skip)]

    def at(clear, tilt, meta, Rk):
        g = c + (h_up + clear) * n
        pose = np.asarray(cal.flange_for_R(arm, g, Rk), float)
        tag = f"倾角 {tilt:.0f}° 余量 {clear * 100:.0f} cm"
        g_tcp = c + grasp_height(r, Rk, n) * n
        gpose = cal.flange_for_R(arm, g_tcp, Rk)

        def bad(q_pg) -> Optional[str]:
            """预抓取位的解 q_pg 不合格的原因（合格为 None）：翻转构型、关节距限位不足，或以它为起点求得的抓取位不可达 / 不在同一分支 / 为翻转构型。"""
            if flipped(svc, arm, q_pg):
                return f"预抓取位的逆解为翻转构型（j1/j3/j5/j7 相对 home 转过 {np.degrees(FLIP_DQ):.0f}° 以上）"
            if near_limit(svc, arm, q_pg):
                return f"预抓取位的关节解距限位不足 {np.degrees(LIMIT_PAD):.1f}°"
            try:
                q_g = np.asarray(_plan_from(svc, arm, gpose, q_pg)["q_to"], float)
            except Exception as e:  # noqa: BLE001
                return f"从预抓取位求抓取位 {type(e).__name__}"
            if float(np.max(np.abs(q_g - q_pg))) > BRANCH_DQ:
                return "预抓取位与抓取位的逆解不在同一分支"
            if near_limit(svc, arm, q_g):
                # 抓取位同样是停留点（停住、夹紧、再以读数为起点抬起）。预抓取位的余量由 3° 降到 LIMIT_PAD 后，抓取位的解更常落在限位上：
                # 下探途中该关节先到限位，夹爪姿态偏离，指尖低于 TCP（回放：竖直下抓薄物体时指尖进入桌面约 2.5 mm）
                return f"抓取位的关节解距限位不足 {np.degrees(LIMIT_PAD):.1f}°"
            if flipped(svc, arm, q_g):
                # 预抓取位刚好不算翻转（例如 j5 相对 home 转过 95°）而下探后越过 FLIP_DQ：夹住之后的抬起须把该关节转回另一侧（回放 2026-11-19
                # 第三轮：右臂以 j5 = 109° 的抓取位夹住眼镜盒，抬起位的解 j5 = −71°，夹着物体单段转过 180°）
                return f"抓取位的逆解为翻转构型（j1/j3/j5/j7 相对 home 转过 {np.degrees(FLIP_DQ):.0f}° 以上）"
            return None

        try:
            svc.check_target(arm, pose, None)
            solve_qualified(svc, arm, pose, q_now, bad=bad)
        except Unqualified as e:
            svc._top_why.append(f"{tag}：{e.reason}")
            return None
        except Exception as e:  # noqa: BLE001
            svc._top_why.append(f"{tag}：预抓取位 {type(e).__name__}: {str(e)[:100]}")
            return None
        return {"mode": "top", "pose": pose, "R": Rk, "tilt": tilt, "clear": clear, "tcp": g, "psi": meta["psi"],
                "open_w": meta["open_w"], "grasp_tcp": g_tcp, "view_ok": view_fits(svc, arm, pose, obj_c, r, meta["open_w"])}

    # 抓取姿态的筛选（_top_options，数十个候选）先只取抓取位有连续解的；这样得不到预抓取位时再按缺省重启筛选一遍。
    # 选出的少数几个姿态求预抓取位时（at）始终按缺省重启求解：起点离得远时，“与起点连续”的解也可能关节变化很大
    # （离线仿真 2026-11-14：余量 4 cm 的预抓取位没有连续解，6 cm 有连续解但关节变化 144°、路径扫过篓子；余量 4 cm 按缺省重启
    # 求得的解关节变化 115°、路径可行）
    svc._top_why = []
    tried = set()
    for quick in ((True,) if quick_only else (True, False)):
        n_try = 0
        for _, tilt, meta, Rk in _top_options(svc, arm, c, r, cands if (quick or not precheck) else [x for x in cands if x[0] == 0],
                                              obstacles, q_now, quick):
            if n_try >= PREGRASP_TRY:
                break
            key = (tilt, round(meta["psi"], 6))
            if key in tried:                                # 第一遍试过的姿态在第二遍重新产出：先判重，不占用名额（此前先计数，
                continue                                    # 第二遍实际能试到的新姿态少于 PREGRASP_TRY 个，极端情况下为 0）
            tried.add(key)
            n_try += 1
            first = None
            for clear in PREGRASP_CLEARS:
                pg = at(clear, tilt, meta, Rk)
                if pg is not None and pg["view_ok"]:
                    return pg
                first = first or pg
            if first is not None:
                return first
            for clear in (0.02, 0.01):
                pg = at(clear, tilt, meta, Rk)
                if pg is not None:
                    return pg
    return None


SIDE_AUTO = True                   # 自动选用侧向抓取（与顶部下抓一起规划，见 plan_approach）
SIDE_H = 0.12                      # 高度初值不低于该值的物体用侧向抓取（夹爪水平、从基座一侧接近）m
SIDE_RATIO = 0.45                  # 侧向抓取位高度的下限 = 顶面高度 × 该值（不低于 4 cm）
SIDE_TOP_KEEP = 0.05               # 侧向抓取位 TCP 低于顶面的距离 m：夹在物体靠上的部分，手指上沿（TCP 以上 FINGER_W / 2）仍低于瓶肩
SIDE_BACK = 0.04                   # 侧向预抓取位：指尖离物体表面的距离 m
SIDE_TILTS = (90.0, 75.0, 60.0)    # 侧向抓取的接近倾角 °（90 为水平，越小越朝下）


def side_height(r: dict) -> float:
    """侧向抓取位 TCP 相对桌面的高度：顶面以下 SIDE_TOP_KEEP，不低于 SIDE_RATIO × 顶面高度与 4 cm，不高于顶面以下 3 cm。
    顶面取估计与影子检查测得的高度（top_meas）中较低者（与 grasp_height 的 top_lo 相同）。
    此前固定为顶面高度 × 0.45（用户 2026-12-01 指出应夹瓶子靠上的部分）：2026-12-01 20:17 实机，水瓶（高 17.7 cm）侧抓位在约 8 cm，
    放进 6 号圆格（沿口 10.8 ~ 12.0 cm）时夹爪须降到沿口以下，37 种释放姿态的下放段夹爪本体都经过其他格，搬运路径不通过。"""
    h_top = float(r.get("height_top", r["height"]))
    tm = r.get("top_meas")
    top_lo = min(h_top, float(tm)) if tm and float(tm) >= top_meas_min(r) else h_top
    lo = max(SIDE_RATIO * h_top, 0.04)
    return float(np.clip(top_lo - SIDE_TOP_KEEP, lo, max(top_lo - 0.03, lo)))


def pg_tcp(pg: dict, c, r: dict, n) -> tuple:
    """预抓取位与抓取位的 TCP（垂足 c、估计 r、姿态 pg["R"]）。返回 (预抓取位 TCP, 抓取位 TCP)。"""
    c = np.asarray(c, float)
    if pg["mode"] == "side":
        g = c + side_height(r) * n
        back = 0.5 * max(float(r["length"]), float(r["width"])) + SIDE_BACK
        return g - back * pg["R"][:, 0], g
    return c + (float(r["height_upper"]) + pg["clear"]) * n, c + grasp_height(r, pg["R"], n) * n


SIDE_AZ = (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)   # 侧向接近方向相对“基座 → 目标”径向的方位角 °


def side_R(n, h, tilt_deg: float) -> np.ndarray:
    """侧向接近姿态：接近方向由水平方向 h 朝下倾斜到倾角 tilt（90° 为水平），开合方向水平且垂直于 h。
    列顺序与 Calib.approach_R 相同：[接近方向, 开合 × 接近, 开合方向]。"""
    n = np.asarray(n, float)
    h = np.asarray(h, float) - (np.asarray(h, float) @ n) * n
    h /= np.linalg.norm(h)
    t = np.radians(tilt_deg)
    a = -np.cos(t) * n + np.sin(t) * h
    c = np.cross(n, h)
    c /= np.linalg.norm(c)
    return np.column_stack([a, np.cross(c, a), c])


SIDE_BACK2 = 0.08                  # 侧向后退点：预抓取位沿接近方向再后退的距离 m（同一高度、同一姿态，水平推进到预抓取位）
SIDE_NEAR_COS = -0.3               # 侧向接近方向与“目标 → 当前 TCP”水平方向的夹角余弦上限：只从靠近机械臂的一侧接近
SIDE_PG_CLEAR = 0.06               # 侧向预抓取位 TCP 与已登记物体的最小水平距离 m：更近的方位不作候选。2026-11-23 前在 _plan_approach 中按选出的
#                                    方位判断，不满足即整体放弃侧抓（离线：两件相邻物体挡住 ±45° 时 144 个格点全部不通过，其余方位可能空着）


def plan_side(svc, arm: str, c, r: dict, tcp0=None, q0=None, skip=(), obstacles=()) -> Optional[dict]:
    """侧向抓取：夹爪近似水平地从物体侧面接近，开合方向水平。接近方向依次试 SIDE_AZ（相对径向的方位角；离基座近的物体
    径向接近会使手腕折叠过度，需要从侧面或外侧接近）与 SIDE_TILTS。抓取位 TCP 在物体轴线上、高度 side_height；
    预抓取位沿接近方向后退到指尖离表面 SIDE_BACK。两个位姿都须可达；同一倾角下取手腕变化最小的方位。没有可行姿态时返回 None。
    skip：不再考虑的 (倾角, 方位) 组合（_plan_approach 中路径检查不通过者）；obstacles：已登记物体，预抓取位 TCP 与其水平距离
    小于 SIDE_PG_CLEAR 的方位不作候选。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    c = np.asarray(c, float)
    rr = np.array([c[0], c[1], 0.0])
    rr = rr - (rr @ n) * n
    rr /= np.linalg.norm(rr)
    pe = np.cross(n, rr)
    svc._side_why = []
    toward = None                                           # 目标 → 当前 TCP 的水平方向
    if tcp0 is not None:
        d = np.asarray(tcp0, float) - c
        d = d - (d @ n) * n
        if np.linalg.norm(d) > 0.05:
            toward = d / np.linalg.norm(d)
    for tilt in SIDE_TILTS:
        pcs = []
        for az in SIDE_AZ:
            h = np.cos(np.radians(az)) * rr + np.sin(np.radians(az)) * pe
            if toward is not None and float(h @ toward) > SIDE_NEAR_COS:
                continue                                    # 预抓取位在目标远侧或侧面：路径会经过目标
            if any(abs(tilt - t_) < 1e-6 and abs(az - a_) < 1e-6 for t_, a_ in skip):
                continue
            Rk = side_R(n, h, tilt)
            pg = {"mode": "side", "R": Rk, "clear": 0.0}
            tcp, gtcp = pg_tcp(pg, c, r, n)
            near = [o["name"] for o in obstacles if obs_dist(o, tcp, n) < SIDE_PG_CLEAR]
            if near:
                svc._side_why.append(f"倾角 {tilt:.0f}° 方位 {az:+.0f}°：预抓取位附近有 {near}")
                continue
            try:
                svc.check_target(arm, cal.flange_for_R(arm, gtcp, Rk), None)
                svc.plan(arm, cal.flange_for_R(arm, gtcp, Rk), seed=q0)
                pcs.append(({"az": float(az)}, cal.flange_for_R(arm, tcp, Rk)))
            except Exception as e:  # noqa: BLE001
                svc._side_why.append(f"倾角 {tilt:.0f}° 方位 {az:+.0f}°：抓取位 {type(e).__name__}: {str(e)[:80]}")
        if not pcs:
            continue
        try:
            best = svc.choose(arm, pcs, seed=q0)[0]
        except RuntimeError as e:
            svc._side_why.append(f"倾角 {tilt:.0f}°：预抓取位 {str(e)[:160]}")
            continue
        pose = np.asarray(best["pose"], float)
        R = gg.pose_to_T(pose)[:3, :3]
        pg = {"mode": "side", "pose": pose, "R": R, "tilt": tilt, "az": best["az"], "clear": 0.0,
              "psi": float(np.arctan2(R[1, 2], R[0, 2])), "open_w": open_width(svc, arm, r, R[:, 2])}
        pg["tcp"], pg["grasp_tcp"] = pg_tcp(pg, c, r, n)
        return pg
    if not svc._side_why:
        svc._side_why = ["靠近机械臂一侧的接近方向均不可用"]
    return None


SIDE_MIN_H = 0.05                  # 侧向抓取的最低物体高度 m（更矮的物体侧抓时手指贴近桌面）
SIDE_BIAS = 0.6                    # 高度不低于 SIDE_H 的物体顶部下抓的附加代价 rad（顶部夹持高物体不稳，搬运高度也更高）


def corridor_over(svc, arm: str, p0, p1, obstacles, dist: float) -> list:
    """水平线段 p0 → p1（取垂足）距占地不超过 dist 的已登记物体。返回 [物体, ...]。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    foot_of = lambda p: np.asarray(p, float) - cal.height_of(arm, np.asarray(p, float)) * n  # noqa: E731
    a_, b_ = foot_of(p0), foot_of(p1)
    k = max(2, int(np.linalg.norm(b_ - a_) / 0.01) + 1)
    pts = [a_ + u * (b_ - a_) for u in np.linspace(0.0, 1.0, k)]
    return [o for o in obstacles if min(obs_dist(o, p, n) for p in pts) < dist]


TOP_RETRY = 3                      # 顶部下抓：路径检查不通过时最多尝试的预抓取姿态（开合方向 / 倾角）数
SIDE_RETRY = 6                     # 侧向：路径检查不通过时最多尝试的接近姿态（倾角 × 方位）数。此前只试 plan_side 给出的一个（每个倾角取手腕变化最小的
#                                    方位）：2026-11-23 水瓶在 (−0.42, −0.08)，选出的方位从 home 过去要大幅翻转、路径扫过桌面，而用户拖动示教的
#                                    侧抓从桌面外侧接近（j1 +70°）可行

GRIP_OFF_FRACS = (1.0 / 6.0, 1.0 / 3.0)   # 中心抓取被相邻物体挡住时，沿长边偏离中心的抓取点：± 长度 × 该值（依次尝试）
GRIP_OFF_MAX = 0.07                # 抓取点偏离物体中点的上限 m：偏得越远，搬运时物体绕夹持点的力矩越大
GRIP_OFF_END = 0.01                # 偏离中心时两指（沿长边宽 FINGER_W）距物体端部至少该距离 m（两指完整落在物体上）
GRIP_OFF_MIN = 0.01                # 抓取点偏离物体中点不足该值 m 时按中心抓取处理（不补偿落点）


def grip_offsets(r: dict) -> list:
    """沿长边偏离中心的抓取点：带符号的偏移 m（相对 r["axis"]，按绝对值升序、正负交替）。偏移 = 长度 × GRIP_OFF_FRACS，不超过
    GRIP_OFF_MAX，且两指距物体端部不少于 GRIP_OFF_END。紧凑物体（长 < ROUND_RATIO × 宽，或两者相差不足 1 cm，没有明确的长边）
    与捏取不取。"""
    if r.get("pinch"):
        return []
    L, W = float(r["length"]), float(r["width"])
    if not (L >= ROUND_RATIO * W and L - W >= 0.01):
        return []
    lim = min(GRIP_OFF_MAX, 0.5 * L - 0.5 * FINGER_W - GRIP_OFF_END)
    out = []
    for f in GRIP_OFF_FRACS:
        d = min(f * L, lim)
        if d >= GRIP_OFF_MIN and all(abs(d - abs(x)) > 0.005 for x in out):
            out += [d, -d]
    return out


def plan_approach(svc, arm: str, foot, r: dict, obstacles=(), mode: str = "auto", q0=None, w0: Optional[float] = None) -> tuple:
    """求接近路径：抓取方式（top / side）、预抓取位、需要时的过渡点。返回 (pg, 各方式未采用的原因)。

    obstacles：需要避开的全部已登记物体（其他物体与容器）。mode=auto 时两种方式都规划（侧向只用于高度不低于 SIDE_MIN_H 的物体）。
    每种方式检查整段路径：当前位置 → 过渡点 → 预抓取位 → 抓取位，各段的逆解都可行，且关节插补路径满足 path_metrics
    （TCP 不凹陷；夹爪不经过已登记物体：途中两指闭合到 GRIP_CLOSED_W，距预抓取位 OPEN_NEAR 以内张开到 pg["open_w"]）。
    路径走廊（距占地 CORRIDOR 以内）内有高于预抓取位的物体（包括容器）时，顶部下抓先试直接路径，经过物体时改经过渡点
    （该物体高度上界以上 SAFE_CLEAR、与预抓取位姿态相同）。都可行时取代价小的：各段最大关节变化之和（与运动时间成正比），高度不低于 SIDE_H 的物体顶部下抓
    另加 SIDE_BIAS。pg["hi"] 为过渡点（没有时为 None），pg["segments"] 为各段路径指标。
    r["skip_poses"]：不采用的顶部下抓姿态 [(倾角 °, 开合方向 rad), ...]（上一次用该姿态没有夹到，重试时换姿态）；
    除此之外没有可行姿态时仍用这些姿态（结果的 skip_ignored 为 True）。
    q0 / w0：规划起点的关节角与两指间距（缺省为当前状态）。预先规划下一件时取释放位的关节角与释放后的开度（见 pickplace.plan_next）。

    抓取点（foot 为物体中心或模型指定部位的中点）：r["grip_pref"]（优先尝试的偏移列表，例如立起插入深格时靠上的一端，见
    pickplace.upright_pref）给出时先按这些偏移试；其后为中心；中心的顶部下抓因两指、本体、相机进入相邻物体，或路径经过相邻物体而
    不可行时，沿长边依次试偏离中心的抓取点（grip_offsets，中心优先、偏移由小到大；开合方向垂直于长边），取第一个可行者。
    中心的顶部下抓因没有可用的逆解而不可行时（物体在工作空间边缘；2026-11-20）同样试这些抓取点，只取与起点连续的解。
    结果的 pg["grip_off"] 为所用抓取点沿 r["axis"] 相对 foot 的偏移 m（中心为 0），approach.run 据此接近并在末段修正中保持该偏移；
    pg["grip_why"] 为采用偏移或抬高的原因（"pref" / "blocked" / "reach" / "raised"）。
    中心与偏离中心的抓取点都不可行（mode 为 "auto" 时侧抓同样不可行）且中心被相邻物体挡住时抬高抓取位（raise_floors）：中心由低到高逐级尝试，最高一级另试偏离中心的抓取点；结果的
    pg["grip_floor"] 为所用的 TCP 高度下限，approach.run 与 pickplace._take 把它写入之后的估计。
    2026-11-18 眼镜盒紧贴遥控器：两件只在中心被尝试，各姿态都“抓取位进入”对方，两臂都没有抓。
    """
    skip0 = [(float(t_), float(p_)) for t_, p_ in (r.get("skip_poses") or ())]
    cal, n = svc.calib, svc.calib.table_n[arm]
    foot = np.asarray(foot, float) - cal.height_of(arm, np.asarray(foot, float)) * n
    ax = _hz(r["axis"], n)
    c_perp = np.cross(n, ax)
    psi_perp = float(np.arctan2(c_perp[1], c_perp[0]))     # 偏离中心时开合方向垂直于长边（两指沿长边的宽度落在物体上）

    def at(off: float, mode_: str, psi0=None, quick_only: bool = False, r_: Optional[dict] = None) -> tuple:
        f_ = foot + off * ax
        r_ = r if r_ is None else r_
        b_, w_ = _plan_approach(svc, arm, f_, r_, obstacles, mode_, skip0, q0, w0, psi0=psi0, obj_c=foot, quick_only=quick_only)
        if b_ is None and skip0:
            b_, w2 = _plan_approach(svc, arm, f_, r_, obstacles, mode_, [], q0, w0, psi0=psi0, obj_c=foot, quick_only=quick_only)
            if b_ is not None:
                b_["skip_ignored"] = True
            w_ = w2 if b_ is None else w_
        if b_ is not None:
            b_["grip_off"] = float(off)
        return b_, w_

    why_pref = []
    pref = [float(x) for x in (r.get("grip_pref") or ()) if mode != "side"]
    for off in pref:
        b_, w_ = at(off, "top", psi_perp)
        if b_ is not None:
            b_["grip_why"] = "pref"
            return b_, w_
        why_pref.append(f"偏移 {off * 100:+.1f} cm：{'；'.join(f'{k}：{v}' for k, v in w_.items())[:200]}")
    svc._top_blocked = False                                # 中心的顶部下抓是否因相邻物体不可行（_top_options / _plan_approach 置位）
    best, why = at(0.0, mode)
    if why_pref:
        why["pref"] = "；".join(why_pref)
    if best is None and mode != "side" and getattr(svc, "_top_blocked", False):
        tried = []
        for off in grip_offsets(r):
            if any(abs(off - p) < 0.005 for p in pref):
                continue
            b_, w_ = at(off, "top", psi_perp)
            if b_ is not None:
                b_["grip_why"] = "blocked"
                b_["center_why"] = dict(why)
                return b_, w_
            tried.append(f"{off * 100:+.1f} cm")
        if tried:
            why["offset"] = f"偏离中心 {'、'.join(tried)} 的抓取点也不可行"
        floors = raise_floors(r, n)
        for k, gf in enumerate(floors):
            for off in [0.0] + (grip_offsets(r) if k == len(floors) - 1 else []):
                b_, w_ = at(off, "top", None if off == 0.0 else psi_perp, r_=dict(r, grip_floor=gf))
                if b_ is not None:
                    b_.update(grip_why="raised", grip_floor=gf, center_why=dict(why))
                    return b_, w_
        if floors:
            why["raised"] = f"抓取位抬高到 {floors[-1] * 100:.1f} cm 仍不可行"
    elif best is None and mode != "side":
        # 中心的顶部下抓不可行而原因不是相邻物体（各候选姿态的抓取位 / 预抓取位没有可用的逆解：物体在工作空间边缘）：同样沿长边试偏离
        # 中心的抓取点，只取与规划起点的关节角连续的解（plan_pregrasp 的 quick_only；不可达的抓取点按缺省重启筛选每个约 10 s）。
        # 只规划阶段的预检 grasp_plannable 按同样的顺序与取法判断，两者的结论一致
        tried = []
        for off in grip_offsets(r):
            if any(abs(off - p) < 0.005 for p in pref):
                continue
            b_, w_ = at(off, "top", psi_perp, quick_only=True)
            if b_ is not None:
                b_["grip_why"] = "reach"
                b_["center_why"] = dict(why)
                return b_, w_
            tried.append(f"{off * 100:+.1f} cm")
        if tried:
            why["offset"] = f"偏离中心 {'、'.join(tried)} 的抓取点（只取与起点连续的解）也不可行"
    return best, why


def _plan_approach(svc, arm: str, foot, r: dict, obstacles, mode: str, skip0: list, q0=None, w0=None, psi0=None, obj_c=None,
                   quick_only: bool = False) -> tuple:
    cal, n, a = svc.calib, svc.calib.table_n[arm], svc.arm(arm)
    foot_of = lambda p: np.asarray(p, float) - cal.height_of(arm, np.asarray(p, float)) * n  # noqa: E731
    foot = foot_of(foot)
    obstacles = list(obstacles)
    w_now = svc._width(arm) if w0 is None else float(w0)
    tcp0 = foot_of(cal.tcp_of(arm, start_pose(svc, arm, q0)))
    h0 = float(r.get("height_top", r["height"]))
    if mode in ("top", "side"):
        modes = [mode]
    else:
        modes = ["top"] + (["side"] if SIDE_AUTO and h0 >= SIDE_MIN_H else [])
    best, why = None, {}
    todo = list(modes)
    skip, top_errs = list(skip0), []
    side_skip, side_errs = [], []                           # 侧向：路径检查不通过的 (倾角, 方位) 与原因（SIDE_RETRY）
    # plan 指定侧抓（approach = "side"）只是优先方向：侧向各姿态都不通过时改试顶部下抓。2026-12-01 20:06 实机：水瓶侧向接近被纸巾包挡住
    # （“路径上有较高的物体”），只试了侧抓，这一次没有抓取
    top_after_side = mode == "side"
    while todo or (top_after_side and best is None):
        if not todo:
            todo, top_after_side = ["top"], False
        m_ = todo.pop(0)
        pg = plan_side(svc, arm, foot, r, tcp0, q0=q0, skip=side_skip, obstacles=obstacles) if m_ == "side" else plan_pregrasp(svc, arm, foot, r, psi0=psi0, obstacles=obstacles, skip=skip,
                                                                                             q0=q0, obj_c=obj_c, quick_only=quick_only)
        if pg is None and m_ == "top" and top_errs:
            why[m_] = "；".join(top_errs)
            continue
        if pg is None and m_ == "side" and side_errs:
            why[m_] = "；".join(side_errs)
            continue
        if pg is None:
            sub = getattr(svc, "_side_why" if m_ == "side" else "_top_why", [])[:3]
            why[m_] = "各接近姿态的预抓取位或抓取位不可达，或两指会进入相邻物体" + (f"（{'；'.join(sub)}）" if sub else "")
            continue
        # 过渡点：路径走廊内较高的物体（侧向时包括目标本身）须从上方越过；姿态与预抓取位相同
        h_pg = float(cal.height_of(arm, pg["tcp"]))
        h_hi, over = h_pg, []
        for o in corridor_over(svc, arm, tcp0, pg["tcp"], obstacles, CORRIDOR):
            if float(o["h_up"]) + SAFE_CLEAR > h_hi:
                h_hi = float(o["h_up"]) + SAFE_CLEAR
            if float(o["h_up"]) + SAFE_CLEAR > h_pg:
                over.append(o["name"])
        hi = None
        if m_ == "side":
            if h_hi > h_pg + 0.01:
                # 路径走廊（起点 → 该方位的预抓取位）内有较高的物体：只排除这一个倾角 / 方位，改试其余的（与路径检查不通过相同，至多
                # SIDE_RETRY 个）。此前直接放弃侧向、改用顶部下抓：走廊随方位变化，其他方位的走廊可能避开该物体
                side_errs.append(f"倾角 {pg['tilt']:.0f}° 方位 {pg['az']:+.0f}°：路径上有较高的物体 {over}，侧向需要在高处保持水平姿态")
                why[m_] = "；".join(side_errs)
                if len(side_skip) < SIDE_RETRY - 1:
                    side_skip.append((pg["tilt"], pg["az"]))
                    todo.insert(0, "side")
                continue
            # 后退点：预抓取位沿接近方向再后退 SIDE_BACK2，同一高度、同一姿态；从这里水平推进
            hi = {"pose": np.asarray(cal.flange_for_R(arm, pg["tcp"] - SIDE_BACK2 * pg["R"][:, 0], pg["R"]), float), "h": h_pg, "over": [],
                  "back": True}
        elif h_hi > h_pg + 0.01:
            hi = {"pose": np.asarray(cal.flange_for_R(arm, foot_of(pg["tcp"]) + h_hi * n, pg["R"]), float), "h": h_hi, "over": over}
        tail = [("预抓取位", pg["pose"]), ("抓取位", cal.flange_for_R(arm, pg["grasp_tcp"], pg["R"]))]
        # 顶部下抓先试直接路径（逐点检查夹爪与已登记物体），经过物体时才加过渡点；侧向始终经过后退点
        variants = ([None] if (m_ == "top" and hi is not None) else []) + [hi]
        errs = []
        for hv_ in variants:
            seq = ([("后退点" if hv_.get("back") else "过渡点", hv_["pose"])] if hv_ else []) + tail
            # 途中两指闭合到 GRIP_CLOSED_W，接近预抓取位时张开到 open_w；下探段按 open_w 检查
            ow = float(pg["open_w"])
            ch = check_chain(svc, arm, seq, obstacles=obstacles, q0=q0, width_of=lambda k, name: ow if name == "抓取位" else wsched(
                GRIP_CLOSED_W, ow if name == "预抓取位" else None, w_now if k == 1 else None),
                sync_from=len(seq), direct_first=True)      # 到预抓取位为止由闭环接近执行；只有最后的下探段等待到位。第一段要求
            #                                                 直接路径满足立柱 / 相机外壳 / 另一臂的安全距离（见 check_chain），否则换姿态
            segs, cost, err = ch["segs"], ch["cost"], ch["err"]
            if err is None:
                # 到预抓取位为止的各段（最后一段“预抓取位 → 抓取位”在接近结束之后执行）：按关节速度估计来不及的路径不采用
                err = approach_slow(svc, arm, [s_["dq"] for s_ in segs[:-1]])
            if err is None and hv_ is not None and ch["qs"] and near_limit(svc, arm, ch["qs"][0]):
                err = f"{'后退点' if hv_.get('back') else '过渡点'}的关节解距限位不足 {np.degrees(LIMIT_PAD):.1f}°"   # 见 LIMIT_PAD
            if err is None:
                if hv_ is None and hi is not None:
                    pg["transit_skipped"] = hi["over"]
                hi = hv_
                break
            errs.append(("直接路径：" if hv_ is None else "") + err)
            if m_ == "top" and "经过" in err:
                svc._top_blocked = True                     # 路径经过已登记物体（plan_approach 据此改试偏离中心的抓取点）
        if err is not None:
            why[m_] = "；".join(errs)
            if m_ == "top" and len(skip) - len(skip0) < TOP_RETRY - 1:   # 路径检查不通过：改试其余开合方向 / 倾角
                skip.append((pg["tilt"], pg["psi"]))
                top_errs.append(f"倾角 {pg['tilt']:.0f}° 开合方向 {np.degrees(pg['psi']) % 360:.0f}°：{why[m_]}")
                todo.insert(0, "top")
            elif m_ == "top" and top_errs:
                why[m_] = "；".join(top_errs + [f"倾角 {pg['tilt']:.0f}° 开合方向 {np.degrees(pg['psi']) % 360:.0f}°：{why[m_]}"])
            elif m_ == "side":
                side_errs.append(f"倾角 {pg['tilt']:.0f}° 方位 {pg['az']:+.0f}°：{why[m_]}")
                why[m_] = "；".join(side_errs)
                if len(side_skip) < SIDE_RETRY - 1:         # 改试其余倾角 / 方位
                    side_skip.append((pg["tilt"], pg["az"]))
                    todo.insert(0, "side")
            continue
        cost += SIDE_BIAS if (m_ == "top" and h0 >= SIDE_H) else 0.0
        max_open = float(a.backend.gripper_max_width_m)
        if m_ == "top" and min(float(r["length"]), float(r["width"])) + 2 * OPEN_MARGIN > max_open:
            cost += SIDE_BIAS                               # 顶面宽度使两侧余量不足：优先侧抓
        # q_pre：路径检查中预抓取位的关节解（seq 的倒数第二个位姿）；pickplace.pre_carry 以它作为到位时的关节角预先检查搬运序列
        pg.update({"hi": hi, "segments": segs, "cost": round(cost, 3), "q_pre": np.asarray(ch["qs"][-2], float)[:7]})
        if top_errs and m_ == "top":
            pg["top_tried"] = top_errs                      # 先前尝试过、路径检查不通过的顶部下抓姿态
        why.pop(m_, None)
        if best is None or cost < best["cost"]:
            if best is not None:
                why[best["mode"]] = f"代价 {best['cost']:.2f} 高于 {m_} 的 {cost:.2f}"
            best = pg
        else:
            why[m_] = f"代价 {cost:.2f} 高于 {best['mode']} 的 {best['cost']:.2f}"
    return best, why


GRASP_DEPTH = 0.05                 # 抓取位 TCP 低于顶面高度估计的距离 m（不低于桌面）。手指长 7.5 cm，夹爪本体仍高于顶面；
#                                    高度估计偏高 1~2 cm 时仍有足够的夹持长度（2026-11-13 口香糖瓶：高 8 cm，估计 9.1 cm）
OPEN_MARGIN = 0.015                # 下探前张开宽度在夹持宽度两侧各留的余量 m（末段修正后的对准误差约 3~4 mm）

CARRY_CLEAR = OBS_MARGIN + PATH_DIP + NEAR_MARGIN   # = 0.045：搬运与释放时物体底部高出容器 / 走廊内物体高度上界的距离 m。路径检查在中段要求
#                                    OBS_MARGIN 2 cm，另留关节插补允许的下凹 PATH_DIP 2 cm 与 5 mm（3 cm 时只剩约 1 cm 容纳下凹，2026-11-13 积木
#                                    多次因此被拒绝）。竖直余量链的定义见 motion.TOP_MARGIN 处的说明
SLOTS = (0.0, -0.25, 0.25, -0.12, 0.12)      # 容器内各次落点沿容器长边相对中心的偏移（× 容器长度）


TILT_FLOOR_MARGIN = 0.005          # 倾斜下抓：指尖最低点离桌面的余量 m（桌面标定误差、FINGER_W 的估计误差，以及下探段关节插补途中夹爪姿态的偏差）。
#                                    2026-11-20 试过改为 2 mm（厚 1 cm 的物体可用的倾角由 0° / ±5° 增加到 ±15°；可达性取样 384 例：细长物体（厚 3 cm）
#                                    2 mm 时可行 337、5 mm 时 311；细长薄物体（厚 1 cm）259 / 258）：
#                                    与停留点的关节余量 LIMIT_PAD 1.5° 同时生效时，回放中下探途中指尖进入桌面 2.6~2.9 mm（两次运行都出现；单独
#                                    恢复 5 mm 或把 LIMIT_PAD 取 3° 时不出现），没有采用。下探改为直线运动（途中姿态不偏）之后可以重新评估
TIP_HALF_OPEN = 0.05               # 估算指尖最低点时两指距 TCP 的距离上限 m（夹爪量程的一半）
GRASP_TABLE_CLEAR = 0.002          # 抓取位 TCP（指尖最下沿）离标定桌面的最小高度 m（grasp_height）。此前竖直下抓时为 0：矮于 GRASP_DEPTH 的物体
#                                    指尖正好对准标定的桌面，标定误差使指尖压到桌面（2026-12-01 实机 6 次抓取中 4 次 TCP 离桌面 0.0 mm；新旧两份
#                                    标定的桌面在工作区相差 −8 ~ +9 mm）。用户要求大于 1 mm、不按物体高度另设上限：5 mm 时扁平物体（厚约 1.3 cm）夹不住
TABLE_CLEAR_KEEP = 0.015           # 按厚度抬高指尖时，指尖与物体侧面至少保留的重叠高度 m（table_clear）
TABLE_CLEAR_MAX = 0.010            # 按厚度抬高指尖的上限 m：高于标定桌面的误差（约 ±5 mm）即可，不再随厚度增加
BODY_CLEAR = 0.015                 # 抓取位上夹爪本体（手指根部的前端面）高出“最高的顶面估计”的最小距离 m（grasp_height）
GRIP_KEEP = 0.02                   # 按 BODY_CLEAR 抬高抓取位时，指尖仍至少低于估计的顶面该距离 m（各来源的顶面估计相差很大时不至于夹空）


def tilt_floor(R: np.ndarray, n: np.ndarray) -> float:
    """抓取位 TCP（指尖最下沿在两指中间的点）相对桌面的最低高度。竖直（偏离不足 5°）时为 0：指尖可以降到桌面。
    倾斜时指尖下沿的端点低于 TCP：指尖宽 FINGER_W（沿法兰 y 轴）低 FINGER_W / 2 × |y·n|，两指沿开合轴（法兰 z 轴，
    top_poses 的候选保持水平）分开时另低 TIP_HALF_OPEN × |z·n|；下限取两者之和加 TILT_FLOOR_MARGIN。
    此前倾斜时固定为 1.5 cm：倾斜 15° 时指尖下沿实际只比 TCP 低约 3 mm，直径约 2 cm 的螺丝刀手柄被两指从上半部夹住，
    闭合后从两指下方滑出（2026-11-17 两次没有夹到）。"""
    if float(-R[:, 0] @ n) >= np.cos(np.radians(5.0)):
        return 0.0
    return 0.5 * FINGER_W * abs(float(R[:, 1] @ n)) + TIP_HALF_OPEN * abs(float(R[:, 2] @ n)) + TILT_FLOOR_MARGIN


def table_clear(e: dict) -> float:
    """竖直下抓时抓取位 TCP（指尖最下沿）离标定桌面的最小高度 m，按物体厚度取：厚度 − TABLE_CLEAR_KEEP，限制在
    [GRASP_TABLE_CLEAR, TABLE_CLEAR_MAX]。厚度取模型给的高度范围下限（e["thick_lo"]，没有时取 e["vlm"][0]）与估计顶面中较小者
    （只在估计经过俯视精修 e["refined"] 时与估计比较）；没有模型范围时不抬高（腕部估计的薄物体顶面偏高 1~2 cm，按它抬高会在物体上方合拢）。
    2026-12-01 15:43 实机（用户确认改为按厚度）：眼镜盒（厚 33 mm）与电视遥控器（厚 20 mm）的指尖都降到标定桌面以上 2 mm，夹爪碰到桌面；
    当天两份标定的桌面在工作区相差 −8 ~ +9 mm，2 mm 的间距不足以覆盖。按厚度：眼镜盒 10 mm、电视遥控器 5 mm，厚 13 mm 的细长遥控器
    仍为 2 mm（5 mm 时夹不住，见 GRASP_TABLE_CLEAR）。"""
    lo = e.get("thick_lo")
    if lo is None and e.get("vlm") is not None:
        lo = e["vlm"][0]
    if lo is None:
        return GRASP_TABLE_CLEAR
    t = float(lo)
    if e.get("refined"):
        # 俯视精修过的顶面高度可信，取两者中较小者。没有精修的闭环估计对矮物体的顶面误差超过 1 cm，不用来压低厚度：2026-12-01 16:24 实机，
        # 电视遥控器（厚 20 mm，模型下限 2 cm）估计顶面 7.5 mm，按较小者取厚度后指尖仍降到 2 mm，夹爪碰到桌面
        t = min(t, float(e.get("height_top", e.get("height", lo))))
    return float(min(max(t - TABLE_CLEAR_KEEP, GRASP_TABLE_CLEAR), TABLE_CLEAR_MAX))


TOP_MEAS_TOL = 0.02                # 影子检查测得的高度低于模型高度下限超过该值 m 时不用来压低抓取位（测量误差 −2.05 ~ +1.5 cm）


def top_meas_min(e: dict) -> float:
    """影子检查测得的高度（top_meas）可用来压低抓取位的下限 m：模型给的高度下限（thick_lo，没有时 vlm[0]）− TOP_MEAS_TOL；没有模型范围时为 0。
    2026-12-01 20:17 实机：纸巾包（侧放，高 9.5 cm，模型范围 [9, 10] cm）测得 0.5 cm（置信度 low），抓取位按它压到桌面以上 1.3 cm，
    夹爪下探过深、把纸巾包压扁；按估计顶面 10.1 cm 为 5.1 cm。夹爪本体避让（top_hi）仍计入测得的高度，只是不再按它压低。"""
    lo = e.get("thick_lo")
    if lo is None and e.get("vlm") is not None:
        lo = e["vlm"][0]
    return 0.0 if lo is None else float(lo) - TOP_MEAS_TOL


RAISE_STEP = 0.01                  # 顶部下抓被相邻物体挡住时抓取位逐级抬高的步长 m（raise_floors）
RAISE_KEEP_FRAC = 0.3              # 抬高后指尖没入顶面以下的深度不少于顶面高度的该比例与 GRIP_KEEP 中较大者


def seen_top(e: dict) -> float:
    """抬高抓取位时采用的顶面高度：估计的顶面与影子检查测得的高度（不低于 top_meas_min 时；粗定位估计中为 top_seen）中较低者。"""
    h_top = float(e.get("height_top", e["height"]))
    tm = e.get("top_meas") or e.get("top_seen")
    return min(h_top, float(tm)) if tm and float(tm) >= top_meas_min(e) else h_top


def raise_floors(r: dict, n) -> list:
    """中心与沿长边偏离中心的顶部下抓都因相邻物体不可行时，依次尝试的抓取位 TCP 高度下限 m（升序；没有可抬高的余量时为空）。
    只抬高指尖，张开宽度与碰撞余量不变。上限 = 顶面 − max(GRIP_KEEP, RAISE_KEEP_FRAC × 顶面)，顶面取 seen_top 与模型高度下限中较低者，
    因此瓶子、高度 2 cm 及以下的物体这类原抓取位已达上限者不抬高；捏取按自身的深度参数，不抬高。
    2026-12-04 new_4090：纸巾包（立放高约 9 cm，抓取位 3.5 cm）旁 2.6 cm 处是遥控器（登记高 4.5 cm），两指进入遥控器，两次实验都没有抓；
    抬到 5.5 cm 可规划。用户确认软包夹浅一些可以接受。"""
    if r.get("pinch"):
        return []
    n = np.asarray(n, float)
    e1 = _hz(r["axis"], n)
    R_down = np.column_stack([-n, e1, np.cross(-n, e1)])
    lo = r.get("thick_lo")
    if lo is None and r.get("vlm") is not None:
        lo = r["vlm"][0]
    top = seen_top(r) if lo is None else min(seen_top(r), float(lo))
    limit = top - max(GRIP_KEEP, RAISE_KEEP_FRAC * top)
    base = grasp_height(dict(r, grip_floor=None), R_down, n)
    out, h = [], base + RAISE_STEP
    while h < limit - 0.002:
        out.append(float(h))
        h += RAISE_STEP
    if limit > base + 0.002:
        out.append(float(limit))
    return out


def grasp_height(e: dict, R: np.ndarray, n: np.ndarray) -> float:
    """抓取位 TCP 相对桌面的高度。按“顶面高度”定：俯视精修的高度是轮廓最宽处的高度（球形物体只有一半），
    取它与整体拟合高度中较大者，再减 GRASP_DEPTH（不超过 FINGER_LEN − 1 cm，夹爪本体不碰顶面）。不低于 tilt_floor
    （倾斜时按指尖下沿的实际下垂量计算），也不低于桌面以上 table_clear（按物体厚度取 2~10 mm）。
    另按“最高的顶面估计”抬高（2026-12-01 用户确认）：夹爪本体（手指根部的前端面，倾斜时取其下沉的边缘，半宽 BODY_DEPTH）至少高出
    max(顶面估计, 估计的高度上界 height_upper, 影子检查测得的高度 top_meas（不论置信度，run 给出）) BODY_CLEAR；抬高后指尖仍至少低于
    顶面估计 GRIP_KEEP。只影响高于约手指长度的物体。此前本体只比顶面估计高 FINGER_LEN − GRASP_DEPTH = 2.5 cm，透明物体的高度估计
    偏低 10%~20%：2026-12-01 14:35 实机，绿色水瓶（高 17.7 cm）估计 15.75 cm（上界 17.25 cm，影子检查 18.0 cm），指尖 10.75 cm，
    本体只比瓶顶高约 0.5 cm、倾斜 10° 后碰到瓶盖；同日红盖水瓶（约 21.5 cm）估计 20.1 cm，本体离瓶盖约 1 cm。
    e["grip_floor"]（相邻物体挡住时 plan_approach 抬高的抓取位，见 raise_floors）另作为下限，指尖仍至少低于 seen_top 以下 GRIP_KEEP。"""
    h_top = float(e.get("height_top", e["height"]))       # 顶面高度的估计；没有倾斜视角时为模型给的范围中值
    # table_lift：该处机械臂实际接触桌面的高度高出标定桌面的距离（Calib.table_lift，target / _take 给出）。指尖离桌面的下限按实际接触的
    # 桌面算：2026-12-01 18:40 实测右臂 5 ~ 13 mm、左臂 5 ~ 13 mm，此前按标定桌面留 2 / 5 / 10 mm 时指尖压到桌面，夹紧时在桌面上拖动
    floor = max(tilt_floor(R, n), table_clear(e)) + float(e.get("table_lift") or 0.0)
    if e.get("grip_floor") is not None:
        floor = max(floor, min(float(e["grip_floor"]), seen_top(e) - GRIP_KEEP))
    vlm = e.get("vlm")
    if vlm is not None:
        # 有模型给的高度范围：指尖尽量低，只保证夹爪本体不碰顶面（顶面取估计与模型上限中较高者）。腕部估计的顶面高度误差达
        # 数厘米（2026-11-13 橙子 3.6~10.8 cm、小车 0.3~5.3 cm），按“估计 − 固定深度”定高度时，高估使两指在物体上部甚至
        # 物体上方闭合（没有夹到），低估使夹爪本体压到物体。物体不高于手指长度时指尖直接降到桌面附近
        return max(max(h_top, float(vlm[1])) - (FINGER_LEN - 0.01), floor)
    h = h_top - min(GRASP_DEPTH, FINGER_LEN - 0.01)
    # 估计的高度上界 height_upper 不超过模型给的高度上限（e["vlm_hi"]，pickplace._take 给出）：闭环估计不可信时上界偏高数厘米，
    # 2026-12-01 15:05 实机，眼镜盒（厚 3.3 cm，模型范围 [3, 5] cm）顶面估计 4.0 cm、上界 7.25~9.75 cm，本体避让把指尖抬到
    # h_top − GRIP_KEEP = 20 mm，只夹住上部 13 mm，各倾角的抓取位都被 tip_overlap 拒绝（grasp_segment_infeasible）。
    # 影子检查测得的高度 top_meas 是独立的测量，不截断
    h_up = float(e.get("height_upper") or 0.0)
    if e.get("vlm_hi") is not None:
        h_up = min(h_up, float(e["vlm_hi"]))
    # 没有经过俯视精修的顶面估计同样不超过模型上限：2026-12-01 16:28 实机，眼镜盒（厚 3.3 cm，模型范围 [3.3, 5] cm）顶面估计 5.2 cm，
    # 倾角 ±30° 的备选抓取姿态下本体避让把指尖抬到 16.5~17 mm，重叠不足半厚（16.5 mm）被拒；这两个姿态的释放位可达（alt_release_probe），
    # 竖直姿态（偏斜夹持 15°）的释放位没有逆解，该件没有抓取。按模型上限 5 cm 时指尖 15 mm，重叠 18 mm，姿态可用
    h_body_top = h_top if (e.get("refined") or e.get("vlm_hi") is None) else min(h_top, float(e["vlm_hi"]))
    top_hi = max(h_body_top, h_up, float(e.get("top_meas") or 0.0))
    tm_ = e.get("top_meas")
    if e.get("round") and tm_ is not None and abs(float(tm_) - h_top) <= TOP_MEAS_TOL:
        # 圆形物体（瓶子）：闭环估计的顶面与影子检查两个独立测量相差不超过 TOP_MEAS_TOL 时，夹爪本体按两者中较高者避让，不再取估计的
        # 高度上界 height_upper。按上界避让时指尖被抬到瓶肩以上，两指夹在瓶颈 / 瓶肩斜面上，搬运中瓶子绕夹持点摆动：2026-12-01 20:45
        # 与 20:52 new_4090 实机，水瓶（高 17.7 cm）估计顶面 17.9 cm、影子检查 17.5 cm、上界 19.4 cm，指尖在 14.0 cm，末段测宽 3.7 / 4.2 cm
        # （瓶身 6.6 cm），搬运中瓶身偏离竖直 30~40°，下放时瓶底压在圆格沿口上。按 17.9 cm 避让时指尖约 12 cm，夹在瓶肩以下的瓶身上
        top_hi = max(h_body_top, float(tm_))
        round_low = True
    else:
        round_low = False
    cos_t = min(1.0, max(0.0, float(-np.asarray(R, float)[:, 0] @ np.asarray(n, float))))
    h_body = top_hi + BODY_CLEAR - FINGER_LEN * cos_t + BODY_DEPTH * float(np.sqrt(1.0 - cos_t * cos_t))
    # 抬高的上限按各顶面测量中最低者留 GRIP_KEEP：2026-12-01 16:26 实机，水瓶（高 17.7 cm）闭环估计顶面 21.0 cm（偏高），影子检查测得
    # 17.8 cm，按估计顶面留 GRIP_KEEP 时指尖在 19.0 cm，两指在瓶盖上方合拢（闭合到 4.5 mm，没有夹到）；按测得的 17.8 cm 为 15.8 cm
    tm = e.get("top_meas")
    top_lo = min(h_top, float(tm)) if tm and float(tm) >= top_meas_min(e) else h_top
    if round_low:
        # 同上（圆形物体、顶面测量一致）：指尖取夹爪本体允许的最低处（本体高出顶面 BODY_CLEAR），不再限于顶面以下 GRASP_DEPTH，
        # 两指尽量夹在瓶肩以下的瓶身上
        return max(min(h_body, top_lo - GRIP_KEEP), floor)
    return max(min(h, top_lo - GRIP_KEEP), min(h_body, top_lo - GRIP_KEEP), floor)


POSE_TILTS = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0)    # 姿态候选的接近倾角 °（正值为朝外倾斜）
POSE_YAWS = (30.0, -30.0, 60.0, -60.0, 90.0, -90.0)   # 姿态候选：绕桌面法向相对参考姿态转过的角度 °
WRIST_MARGIN = np.radians(12.0)                       # 腕部关节（j5~j7）距限位不足该值时计入代价 rad（_lim_pen）。只影响候选的排序，不剔除：
#                                                       贴近限位的构型下一步稍有移动就没有连续的逆解（2026-11-13），与 LIMIT_PAD 防的事故不同，保留
POSE_W_TILT, POSE_W_YAW = 0.4, 0.15                   # 代价中倾角、偏转角的权重（每 rad 折合的关节变化 rad）
POSE_GOOD = 0.5                                       # 候选的代价低于该值即采用，不再求其余候选 rad


def joint_room(svc, arm: str, q) -> np.ndarray:
    """关节解 q 的各关节（j1~j7）距限位的距离 rad（超出限位时为负）。"""
    lim = np.asarray(svc.arm(arm).backend.joint_limits, float)
    q = np.asarray(q, float)[:7]
    return np.minimum(q - lim[:, 0], lim[:, 1] - q)


def _lim_pen(svc, arm: str, q, joints=slice(4, 7)) -> float:
    """关节贴近限位的惩罚：joints 中每个关节距限位不足 WRIST_MARGIN 的比例（0~1）之和；缺省只计腕部关节 j5~j7。停在限位边上的构型，
    下一步稍有移动就没有连续的逆解（2026-11-13 左臂 j7 在 84° / 限位 90° 处，抬高 8 cm 无解）。"""
    m = joint_room(svc, arm, q)[joints]
    return float(np.clip(1.0 - m / WRIST_MARGIN, 0.0, 1.0).sum())


def pad_bad(svc, arm: str, pad: float = None):
    """solve_qualified 的 bad：任一关节距限位不足 pad（缺省 LIMIT_PAD）时返回原因。"""
    pad = LIMIT_PAD if pad is None else float(pad)

    def bad(q) -> Optional[str]:
        rm = joint_room(svc, arm, q)
        j = int(np.argmin(rm))
        return None if float(rm[j]) >= pad else f"关节解 j{j + 1} 距限位 {np.degrees(rm[j]):.1f}°，不足 {np.degrees(pad):.1f}°"
    return bad


REJECT_LABELS = {                    # 候选姿态被拒绝的原因类别（ik_fail_kind、keep_cands 的 stats）→ 报错文本中的名称
    "no_ik": "运动学无解", "limit_pad": "关节解距限位不足", "table": "桌面检查不通过", "collision": "避障检查不通过",
    "step": "TCP 单次位移超过上限", "range": "TCP 超出工作空间", "near": "相邻放置位避让剔除", "tilt": "超出倾角上限 / 落定模型不接受",
    "fall": "松开后会倒出开口", "nodir": "该开合方向无法使物体竖直",
}


def ik_fail_kind(exc: BaseException) -> str:
    """求解一个目标位姿失败的原因类别（报错如实区分，见 reject_text）：
      "limit_pad"  有解，但关节解距限位不足 LIMIT_PAD（solve_qualified 的 Unqualified）；
      "step"       Service.check_target：TCP 相对当前位置的单次位移超过 Limits.max_step（不是逆解问题：规划期间机械臂停在预抓取位 / home）；
      "range"      Service.check_target：TCP 高度或位置超出工作空间；
      "collision"  逆解收敛的解中有被避障（立柱 / 相机外壳 / 另一臂 / 障碍物的安全距离）拒绝的；
      "table"      逆解收敛的解都被桌面检查拒绝（目标构型，或起点 → 目标的关节直线距桌面不足）；
      "no_ik"      其余：各起点都未收敛、解析预筛选判为够不到或越界（运动学无解）。
    依据 robot_utils 的异常文本（UnreachablePoseError 的原因计数“桌面 … n 次”“距离不足 n 次”）与 check_target 的文本。"""
    if isinstance(exc, Unqualified):
        return "limit_pad"
    msg = str(exc)
    if "单次位移" in msg:
        return "step"
    if "超出工作空间" in msg or ("TCP 高度" in msg and "超出" in msg):
        return "range"
    if type(exc).__name__ == "CollisionError" or "距离不足" in msg:
        return "collision"
    if "距桌面不足" in msg:
        return "table"
    return "no_ik"


def count_into(stats: Optional[dict], key: str, n: int = 1, sub: Optional[str] = None) -> None:
    """stats[key] += n；sub 给出时按子项计数（stats[key] 为 {子项: 次数}，相邻放置位避让按物体名称）。stats 为 None 时不计。"""
    if stats is None:
        return
    if sub is None:
        stats[key] = int(stats.get(key, 0)) + int(n)
    else:
        d = stats.setdefault(key, {})
        d[sub] = int(d.get(sub, 0)) + int(n)


def merge_counts(dst_: dict, src: dict) -> dict:
    """计数字典 src 累加到 dst_（值为整数或 {子项: 次数}）。"""
    for k, v in (src or {}).items():
        if isinstance(v, dict):
            for s_, m in v.items():
                count_into(dst_, k, m, s_)
        else:
            count_into(dst_, k, v)
    return dst_


def reject_text(stats: dict) -> str:
    """计数（ik_fail_kind 与 keep_cands 的类别）→ 报错中的说明，如“运动学无解 12、关节解距限位不足 3、相邻放置位避让剔除 6（remote_left 6）”。"""
    parts = []
    for k, name in REJECT_LABELS.items():
        v = stats.get(k)
        if not v:
            continue
        if isinstance(v, dict):
            parts.append(f"{name} {sum(v.values())}（{'、'.join(f'{s_} {m}' for s_, m in sorted(v.items(), key=lambda x: -x[1]))}）")
        else:
            parts.append(f"{name} {v}")
    return "、".join(parts)


def solve_options(svc, arm: str, cands: list, q_seed, good: Optional[float] = None, check=True, pad: Optional[float] = None,
                  stats: Optional[dict] = None) -> list:
    """姿态由求解选择：对候选 [(bias, 说明, pose6), ...] 逐个以 q_seed 为起点求逆解，返回可达者
    [{"pose", "q", "dq", "cost", "label"}]，按代价升序。代价 = 相对 q_seed 的关节最大变化 + 腕部贴近限位的惩罚 + bias。
    good 给出时，遇到代价低于它的候选即停止（候选按优先顺序排列）。
    pad 给出时（抬起位、释放位：LIMIT_PAD），任一关节距限位不足 pad 的解不采用（solve_qualified，与预检相同的判据），贴近限位的惩罚改为按全部 7 个关节计算：机械臂在这些
    位姿停住并由此出发做下一段运动，停在限位边上时读数略超限位，之后以读数为起点的规划被限位检查拒绝。

    机械臂腕部关节行程小（j6 −42°~50°、j7 ±90°）：同一个 TCP 位置，只有一部分姿态有连续的逆解。2026-11-13 离线统计（左臂
    工作空间 1200 个位置 / 高度）：夹爪严格竖直向下时 31% 可解，倾角与开合方向（±180° 等价）可选时 90% 可解。因此除了抓取
    对开合方向的要求外，姿态不预先指定，由本函数在候选中选。
    stats 给出且没有可达的候选时，按 ik_fail_kind 的类别累加各候选（最后一遍求解）不可达的原因（报错如实区分，见 reject_text）。"""
    q_seed = np.asarray(q_seed, float)[:7]
    # 规划期间的不可达位姿表（pickplace._take 在一件物体的规划开始时置为空字典、结束时清除）：带随机重启的求解（21 个起点）仍无解的
    # 位姿记下（值为 ik_fail_kind 的类别），同一件物体的规划中再次遇到时不再求解。无解的位姿每个耗时约为有解者的 10 倍；同一个释放位候选在不同的抬起位、
    # 释放阶段、备选抓取姿态与放置位重试中反复出现（2026-11-20 水瓶：4 个放置位的释放位都不可达，规划 365 s）
    unreach = getattr(svc, "_ik_unreach", None)
    cats: dict = {}                                         # 候选序号 → 不可达的原因类别（最后一遍求解）
    for quick in (True, False):                             # 先只求与 q_seed 连续的解；全部候选都没有时再按缺省重启求解
        out = []
        for i_c, (bias, label, pose) in enumerate(cands):
            key = None if unreach is None else (arm, np.round(np.asarray(pose, float), 4).tobytes())
            if key is not None and key in unreach:
                cats[i_c] = unreach.get(key, "no_ik") if isinstance(unreach, dict) else "no_ik"
                continue
            try:
                if check:
                    svc.check_target(arm, pose, None)
                # 与只规划阶段的预检共用 solve_qualified（同一个起点取法与余量判据）
                q = solve_qualified(svc, arm, pose, q_seed, quick, bad=None if pad is None else pad_bad(svc, arm, pad))
            except Unqualified:
                cats[i_c] = "limit_pad"
                continue
            except Exception as e:  # noqa: BLE001
                cats[i_c] = ik_fail_kind(e)
                if key is not None and not quick:
                    if isinstance(unreach, dict):
                        unreach[key] = cats[i_c]
                    else:
                        unreach.add(key)
                continue
            cats.pop(i_c, None)
            dq = float(np.max(np.abs(q - q_seed)))
            pen = _lim_pen(svc, arm, q) if pad is None else _lim_pen(svc, arm, q, slice(0, 7))
            out.append({"pose": np.asarray(pose, float), "q": q, "dq": dq, "cost": dq + pen + float(bias), "label": label})
            if good is not None and out[-1]["cost"] < good:
                break
        if out:
            break
    if not out and stats is not None:
        for cat in cats.values():
            count_into(stats, cat)
    return sorted(out, key=lambda o: o["cost"])


def free_cands(svc, arm: str, p_tcp, R_ref, extra_yaws=(), w_yaw: float = POSE_W_YAW) -> list:
    """TCP 位于 p_tcp、姿态不受任务约束（抬起、搬运、释放、后退）时的候选 [(bias, 说明, pose6)]：参考姿态 R_ref、
    绕桌面法向偏转（extra_yaws 在前，其后 POSE_YAWS）、以及按 POSE_TILTS 重新取倾角（开合方向沿用 R_ref 的方向）。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    psi = float(np.arctan2(R_ref[1, 2], R_ref[0, 2]))
    cands = [(0.0, "保持姿态", cal.flange_for_R(arm, p_tcp, R_ref))]
    seen = [0.0]
    for yaw in list(extra_yaws) + [float(np.radians(y)) for y in POSE_YAWS]:
        if any(abs(np.angle(np.exp(1j * (yaw - y0)))) < np.radians(8.0) for y0 in seen):
            continue
        seen.append(yaw)
        cands.append((w_yaw * abs(yaw) if yaw not in extra_yaws else 0.0, f"偏转 {np.degrees(yaw):+.0f}°",
                      cal.flange_for_R(arm, p_tcp, _rot_n(n, yaw) @ R_ref)))
    for tilt in POSE_TILTS:
        for dp in (0.0, np.pi):
            Rk = cal.approach_R(arm, p_tcp, psi + dp, np.radians(tilt))
            if Rk is not None:
                cands.append((POSE_W_TILT * abs(np.radians(tilt)) + 0.05, f"倾角 {tilt:+.0f}°", cal.flange_for_R(arm, p_tcp, Rk)))
    return cands


ALIGN_TILTS = (0.0, 15.0, -15.0, 30.0, -30.0)         # 开合方向给定时的倾角候选 °（绕开合方向；托盘上方夹爪严格竖直多数不可达）
ALIGN_ORDER_BIAS = 0.1                # 开合方向的多组候选（放置位中物体的不同方向）按优先顺序每组增加的代价 rad


def aligned_cands(svc, arm: str, p_tcp, psis, tilts=ALIGN_TILTS) -> list:
    """TCP 位于 p_tcp、开合方向须沿给定的水平方向角时的候选 [(bias, 说明, pose6)]：倾角绕开合方向取 tilts（两指内侧面保持竖直）。
    psis：方向角的列表，或方向角列表的列表（按优先顺序的多组，每组通常是相差 180° 的两个；第 k 组另加 k × ALIGN_ORDER_BIAS）。
    物体须按放置位的方向放入时用它代替 free_cands。"""
    cal, out = svc.calib, []
    groups = [list(psis)] if psis and np.ndim(psis[0]) == 0 else [list(g) for g in psis]
    for tilt in tilts:
        for k, grp in enumerate(groups):
            for psi in grp:
                Rk = cal.approach_R(arm, p_tcp, float(psi), float(np.radians(tilt)), about_c=True)
                if Rk is not None:
                    out.append((POSE_W_TILT * abs(np.radians(tilt)) + ALIGN_ORDER_BIAS * k, f"对齐（第 {k + 1} 组方向），倾角 {tilt:+.0f}°",
                                cal.flange_for_R(arm, p_tcp, Rk)))
    return out


KEEP_TOL = np.radians(0.5)            # 释放姿态中物体竖直轴偏离的数值容差 rad
LEAN_BIAS = 0.5                       # 释放姿态松开后斜靠在格壁上或倒在格内（pickplace.slot_place 的 "release_risk" 为 "lean"）时附加的代价 rad：排在回正落到
#                                       内底的候选之后，只在没有回正的可行姿态时采用。斜靠可接受（settle.acceptable），但登记的占地与顶端更大，会挡住之后
#                                       放进相邻格的物体。类别为 "fall"（物体整体在沿口以上倾斜松开、倒平后占地超出开口）的姿态不作为候选：2026-11-19
#                                       细长遥控器在格 6 上方偏离 41° 松开后滑进相邻的格。此前各候选只按关节变化与倾角排序，选到哪一类取决于逆解：
#                                       合成场景中同一布局各次运行的释放姿态不同（立起的长物体有时回正、有时斜靠；7 × 3 × 4 cm 的物体倒平后的占地
#                                       有时超出 7.8 cm 宽的格）


def keep_R(n, u_f, psi: float) -> Optional[np.ndarray]:
    """开合方向（法兰第 3 列）沿水平方向角 psi、且法兰系中的方向 u_f 在基座系中竖直向下的法兰姿态，列顺序同 Calib.approach_R：
    [接近方向 a, b = c × a, 开合方向 c]。u_f 为被夹持物体的悬挂方向（抓取时竖直向下的方向；立起放入时为物体长边朝下的一端），
    物体随夹爪刚性转动，该姿态下物体的悬挂方向竖直。绕开合轴的转动改变不了 u_f 在开合轴上的分量：只用其在 a-b 平面内的分量，
    该分量不足 0.5 时返回 None。
    夹爪竖直向下抓取（u_f = 法兰 x 轴）时即竖直姿态；从上方夹住平放的细长物体、u_f 为物体长边（法兰 y 轴）时即夹爪水平的立起姿态
    （与 side_R 倾角 90° 相同）。"""
    n = np.asarray(n, float)
    c = np.array([np.cos(psi), np.sin(psi), 0.0])
    c = c - (c @ n) * n
    c /= np.linalg.norm(c)
    ua, ub = float(u_f[0]), float(u_f[1])
    s = float(np.hypot(ua, ub))
    if s < 0.5:
        return None
    e1, e2 = -n, np.cross(c, -n)                            # 竖直向下，与开合方向垂直的水平方向（c × e1 = e2，c × e2 = −e1）
    a = (ua * e1 - ub * e2) / s
    return np.column_stack([a, np.cross(c, a), c])


def keep_tilts(tilt_max: float) -> list:
    """物体悬挂方向偏离竖直的候选角 rad：0，以及 ALIGN_TILTS 的各正值截断到 tilt_max 后的正负值（不足 1° 的不取），按绝对值升序。"""
    out = [0.0]
    for t in sorted({abs(float(x)) for x in ALIGN_TILTS if abs(float(x)) > 0}):
        v = min(np.radians(t), float(tilt_max))
        if v >= np.radians(1.0) and all(abs(v - abs(x)) > np.radians(0.5) for x in out):
            out += [v, -v]
    return out


def keep_cands(svc, arm: str, p_drop, hang, dirs, u=None, stats: Optional[dict] = None) -> list:
    """物体保持悬挂方向接近竖直放入时的释放姿态候选 [(bias, 说明, pose6)]（带格的放置目标，见 pickplace.slot_place）。

    hang：法兰系中从 TCP 指向被夹持物体最低端的向量（第 0 行，pickplace.slot_place 的 "hang"）；u：悬挂方向的单位向量（法兰系，
    缺省取 hang 第 0 行的方向；悬挂长度为 0 的平放矮物体由它给出方向）。dirs：[(开合方向的水平方向角, bias,
    说明, 允许的偏离角 rad[, 绕水平横轴的允许角 rad, 合成偏离的上限 rad, 合成判据, 释放姿态 → 松开后结果类别的函数])]（最后一项给出时，类别为 "fall"、"near" 的姿态不作为
    候选，"lean" 的另加 LEAN_BIAS、排在后面）。每个方向先取物体悬挂方向竖直的姿态（keep_R），再绕开合方向转
    keep_tilts(允许的偏离角) 中的各角度，给出横滚允许角时另绕“水平、垂直于开合方向”的轴（平放时即物体长边方向）转 keep_tilts(横滚允许角)
    中的各角度，附加代价 POSE_W_TILT × 各转角之和。合成判据（slot_place 的 "limits" 给出，fits(R, R_竖直) → 是否放得进）给出时，
    按它判定各候选（按格的方向分别检查悬挂段与外形角点的横向位移），不再用合成偏离的上限。只绕开合方向倾斜时，按格方向放入的平放物体常只在关节限位上有解（离线复现
    2026-11-19 托盘后排格 6：木块、两个遥控器的 10 个释放候选中可达者 j7 或 j6 距限位 0°，关节变化 118°~170°）；横滚 15°~30° 的候选
    关节变化 40°~60°、距限位 10° 以上。TCP 按悬挂段（hang 第 0 行随夹爪转动后的向量）的水平分量平移，使物体最低端位于 p_drop（放置位中心上方）的正下方：
    物体底部对准放置位中心，而不是 TCP。此前平移量按“悬挂长度 × 悬挂方向”计算，抓取点偏离物体中心的平放物体（hang 第 0 行指向底面中心，
    不沿悬挂方向）对不准：2026-11-19 细长遥控器（抓取点偏离中心 21 mm）释放时物体底面中心偏离格 6 中心 29 mm，一端越出开口，松开后滑进格 1。
    此前释放姿态的倾角在 0°、±15°、±30° 中按绝对值选择（与抓取时的姿态无关），物体随之倾斜：2026-11-18 水瓶从瓶颈处夹住、
    抓取时接近方向偏离竖直 4.7°，释放时取了倾斜 30° 的姿态，瓶身偏离竖直 33°，瓶底偏离 TCP 正下方 8.3 cm，没有进入 Ø87 mm 的圆格。
    stats 给出时累加枚举总数 "enum" 与未成为候选的原因（REJECT_LABELS 的 "nodir" / "tilt" / "near"（按挡住的相邻物体名称；dirs 第 9 项给出
    名称）/ "fall"）：报错须说明候选是被相邻放置位避让、倾角上限剔除，还是求逆解后无解（2026-12-01 实机：这些情形都报为“没有逆解”）。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    w0 = np.atleast_2d(np.asarray(hang, float))[0]
    L = float(np.linalg.norm(w0))
    u = (w0 / L if L > 1e-9 else None) if u is None else np.asarray(u, float) / np.linalg.norm(np.asarray(u, float))
    p_drop = np.asarray(p_drop, float)
    out = []
    for dr in dirs:
        psi, bias, label, tmax = dr[:4]
        rmax = float(dr[4]) if len(dr) > 4 else 0.0       # 绕水平横轴的允许角（缺省 0：不横滚）
        dmax = float(dr[5]) if len(dr) > 5 and dr[5] is not None else max(float(tmax), rmax)     # 两者合成后悬挂方向偏离竖直的上限（悬挂长度的限制）
        fits = dr[6] if len(dr) > 6 else None               # 合成判据（按格的方向，slot_place 的 "limits"）
        risk_of = dr[7] if len(dr) > 7 else None            # 释放姿态 → 松开后的结果类别（slot_place 的 "release_risk"）
        who_of = dr[8] if len(dr) > 8 else None             # 释放姿态 → 夹爪避不开的相邻物体名称（slot_place 的 "near_who"）
        Rv = keep_R(n, u, float(psi)) if u is not None else None
        if Rv is None:
            count_into(stats, "enum")
            count_into(stats, "nodir")
            continue
        # u 在开合轴上的分量使竖直姿态仍有残余偏离（实机的抓取姿态开合轴不严格水平）：绕开合轴的转角取允许值减去残余偏离
        res = float(np.arccos(np.clip(float(-(Rv @ u) @ n), -1.0, 1.0)))
        if res > max(float(tmax), KEEP_TOL):
            count_into(stats, "enum")
            count_into(stats, "tilt")
            continue
        b_ax = np.cross(n, Rv[:, 2])                        # 水平、垂直于开合方向的轴（平放时即物体长边方向）
        for d in keep_tilts(max(float(tmax) - res, 0.0)):
            for r_ in keep_tilts(rmax) if rmax > 0 else [0.0]:
                count_into(stats, "enum")
                R = _rot_n(b_ax, r_) @ _rot_n(Rv[:, 2], d) @ Rv
                v = R @ u
                dev = float(np.arccos(np.clip(float(-v @ n), -1.0, 1.0)))
                if fits is not None:
                    if not fits(R, Rv):
                        count_into(stats, "tilt")
                        continue
                elif (dev > max(dmax, KEEP_TOL) + 1e-9) if r_ else (dev > max(float(tmax), KEEP_TOL) + 1e-9):
                    count_into(stats, "tilt")
                    continue
                w = R @ w0                                  # 悬挂段末端（物体最低端 / 抓取点偏离中心时为底面中心）随夹爪转动后的位置
                tcp = p_drop - (w - (w @ n) * n)
                lab = (f"{label}，物体偏离竖直 {np.degrees(d):+.1f}°" if not r_ else
                       f"{label}，物体偏离竖直 {np.degrees(dev):.1f}°（绕开合方向 {np.degrees(d):+.0f}°、绕水平横轴 {np.degrees(r_):+.0f}°）")
                risk = None if risk_of is None else risk_of(R)       # 松开后的结果类别（slot_place 的 "release_risk"）
                if risk == "dup":                                     # 落入轮中与原有轮次相同的候选（已试过）
                    continue
                if risk in ("fall", "near"):                          # 整体在沿口以上倾斜松开、倒平后占地超出开口；或张开的夹爪避不开
                    # 相邻放置位里已登记的物体（slot_place 的 release_plan）：不作为候选
                    who = (who_of(R) if who_of is not None else None) if risk == "near" else None
                    count_into(stats, risk, 1, ((who or ["相邻物体"])[0]) if risk == "near" else None)
                    continue
                lean = risk == "lean"                                 # 松开后斜靠：排在回正的候选之后
                out.append((float(bias) + POSE_W_TILT * (abs(d) + abs(r_)) + (LEAN_BIAS if lean else 0.0),
                            lab + ("（松开后斜靠）" if lean else "") + ("（抬高后松开）" if risk == "drop" else ""), cal.flange_for_R(arm, tcp, R)))
    return sorted(out, key=lambda x: x[0])


def keep_dirs(place: dict, R, n, az: float) -> list:
    """keep_cands 的开合方向：place["psis"]（物体须按放置位的方向放入，或立起放入；按优先顺序分组，第 k 组另加 k × ALIGN_ORDER_BIAS）；
    为 None 时朝向不限，以抓取时的开合方向随 TCP 相对基座的方位角 az 转动为首选，另加保持抓取时的方向、POSE_YAWS 与 180°
    （偏转的代价同 free_cands）。允许的偏离角：place 有 "limits"（slot_place：(开合方向角, 组号) → (绕开合方向的允许角, 绕水平横轴的允许角,
    合成判据)，按倾斜方向相对格轴的方向分别计算）时逐个方向求出；否则取 place["tilt_max"]（数值，或与 psis 各组对应的列表）。
    朝向不限时不横滚（与此前相同）。place 有 "release_risk" 时各方向另带“释放姿态 → 松开后的结果类别”的函数（第 8 项，见 keep_cands 与 LEAN_BIAS）。"""
    lim = place.get("limits")
    tmx = place.get("tilt_max", np.radians(max(abs(float(x)) for x in ALIGN_TILTS)))
    psis = place.get("psis")
    risk = place.get("release_risk")                        # (释放姿态, 方向序号) → 松开后的结果类别（见 LEAN_BIAS）
    fall_of = lambda k_: None if risk is None else (lambda R_, k_=k_: risk(R_, k_))  # noqa: E731
    who = place.get("near_who")                             # 释放姿态 → 夹爪避不开的相邻物体名称（keep_cands 的计数）
    if psis and lim is not None:
        groups = [list(psis)] if np.ndim(psis[0]) == 0 else [list(g) for g in psis]
        gb = place.get("group_bias")                        # 各组的附加代价（扩展的释放姿态族：同一值，不按组号递增，见 pickplace.slot_place 的 "wide"）
        fam = place.get("family")                           # 释放姿态族的说明（扩展族：哪一端朝下 / 开合方向偏转）
        cap = place.get("tilt_cap")                         # 扩展族的倾角上限（候选个数与规划耗时）
        out = []
        for k, g in enumerate(groups):
            for p in g:
                t_c, t_b, fits = lim(float(p), k)
                if cap is not None:
                    t_c, t_b = min(float(t_c), float(cap)), min(float(t_b), float(cap))
                out.append((float(p), ALIGN_ORDER_BIAS * k if gb is None else float(gb[min(k, len(gb) - 1)]),
                            f"对齐（第 {k + 1} 组方向）" if fam is None else f"{fam[min(k, len(fam) - 1)]}", t_c, t_b, None, fits, fall_of(k), who))
        return out
    if psis:
        groups = [list(psis)] if np.ndim(psis[0]) == 0 else [list(g) for g in psis]
        tm = list(tmx) if np.ndim(tmx) else [float(tmx)] * len(groups)
        rmx, dmx = place.get("roll_max", 0.0), place.get("dev_max")
        rm = list(rmx) if np.ndim(rmx) else [float(rmx)] * len(groups)
        dm = [max(a_, b_) for a_, b_ in zip(tm, rm)] if dmx is None else (list(dmx) if np.ndim(dmx) else [float(dmx)] * len(groups))
        return [(float(p), ALIGN_ORDER_BIAS * k, f"对齐（第 {k + 1} 组方向）", tm[min(k, len(tm) - 1)], rm[min(k, len(rm) - 1)],
                 dm[min(k, len(dm) - 1)]) for k, g in enumerate(groups) for p in g]
    tm = float(np.min(tmx)) if np.ndim(tmx) else float(tmx)
    psi0 = float(np.arctan2(R[1, 2], R[0, 2])) + float(az)
    out, seen = [], []
    for yaw, w, label in [(0.0, 0.0, "随方位角转"), (-float(az), 0.0, "保持抓取时的朝向")] + \
            [(float(np.radians(y)), POSE_W_YAW * abs(np.radians(y)), f"偏转 {y:+.0f}°") for y in POSE_YAWS] + [(np.pi, POSE_W_YAW * np.pi, "偏转 180°")]:
        if any(abs(np.angle(np.exp(1j * (yaw - y0)))) < np.radians(8.0) for y0 in seen):
            continue
        seen.append(yaw)
        if lim is not None:
            t_c, _, fits = lim(psi0 + yaw, 0)
            out.append((psi0 + yaw, w, label, t_c, 0.0, None, fits, fall_of(0), who))
        else:
            out.append((psi0 + yaw, w, label, tm))
    return out


def _slerp(R_a, R_b, f: float) -> np.ndarray:
    """姿态 R_a → R_b 的比例 f 处（绕固定轴匀速转动）。"""
    return R_a @ cv2.Rodrigues(cv2.Rodrigues(R_a.T @ R_b)[0] * float(f))[0]


CORRIDOR = 0.08                    # 搬运走廊：物体边缘到“抓取点 → 落点”连线的水平距离小于该值的障碍物须从上方越过 m
SLOT_MARGIN = 0.02                 # 落点：物体（按最长边）的端部与容器端壁之间至少留出的距离 m


def carry_plan(svc, arm: str, c, h_g: float, dest: dict, drop: int, obstacles=(), extent: Optional[float] = None, slot: int = 0) -> tuple:
    """搬运高度（TCP 相对桌面）、落点（TCP）、走廊内的障碍物。物体底部在 TCP 下方 h_g：
    底部须高出放置位的沿口高度、以及走廊内每个障碍物的高度上界 CARRY_CLEAR。obstacles：[{"name", "foot", "radius", "h_up"}]。
    dest：放置目标（dest.py），slot 为其放置位的序号，drop 为该放置位内的第几次落点。
    落点沿放置位长边按 SLOTS 错开；extent（物体最长边 m）给出时，偏移量限制在“物体端部距容器端壁不少于 SLOT_MARGIN”的范围内
    （释放时的朝向由求解选择，按最长边估计；17 cm 的香蕉放在偏移 ±7 cm 的落点时一端会搭在 28 cm 长的篓子的端壁上）。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    box = slot_of(dest, slot)
    c = np.asarray(c, float) - cal.height_of(arm, np.asarray(c, float)) * n
    bc = np.asarray(box["centre"], float)
    bc = bc - cal.height_of(arm, bc) * n
    # 只有一个开口的容器：各次落点沿长边错开。带模型的放置位（松开方式 "lower"）每个只放一件，落点取中心
    off = 0.0 if dest.get("release") == "lower" else SLOTS[drop % len(SLOTS)] * float(box["length"])
    if extent is not None:
        off_max = max(0.0, 0.5 * float(box["length"]) - 0.5 * float(extent) - SLOT_MARGIN)
        off = float(np.clip(off, -off_max, off_max))
    drop_foot = bc + off * _hz(box["axis"], n)
    seg = drop_foot - c
    L2 = float(seg @ seg)
    top, hit = carry_top(dest, slot), []
    for o in obstacles:
        d = np.asarray(o["foot"], float) - c
        d = d - (d @ n) * n
        u = float(np.clip((d @ seg) / L2, 0.0, 1.0)) if L2 > 1e-9 else 0.0
        if float(np.linalg.norm(d - u * seg)) < float(o["radius"]) + CORRIDOR:
            top = max(top, float(o["h_up"]))
            hit.append(o["name"])
    carry = max(top + CARRY_CLEAR + h_g, h_g + 0.08)
    return carry, drop_foot + carry * n, hit


def memo_key(x):
    """plan_memo 缓存的键：数组按 dtype、形状与字节，字典按排序后的键值，列表 / 元组逐项；其余对象（函数等）按 id。输入完全相同才命中。"""
    if isinstance(x, np.ndarray):
        return ("a", x.dtype.str, x.shape, x.tobytes())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if x is None or isinstance(x, (bool, int, float, str, bytes)):
        return x
    if isinstance(x, (list, tuple)):
        return (type(x).__name__,) + tuple(memo_key(v) for v in x)
    if isinstance(x, dict):
        return ("d",) + tuple(sorted(((str(k), memo_key(v)) for k, v in x.items()), key=lambda kv: kv[0]))
    return ("id", id(x))


def plan_memo(svc, name: str) -> Optional[dict]:
    """一件物体在预抓取位规划期间（pickplace._take 设置 svc._plan_memo，规划结束或 take 抛出异常时清除）的结果缓存 name（"ik"：逆解，
    见 _plan_from；"place"：带格放置位的释放要求，见 pickplace.slot_place）。规划期间机械臂除采用备选姿态外不运动、场景不变，同一输入的
    结果相同；只在设置它的线程中使用（后台的预先规划用自己的 _PlanView），不在规划期间时为 None。"""
    m = getattr(svc, "_plan_memo", None)
    if not m or m.get("thread") != threading.get_ident():
        return None
    return m[name]


_MEMO_SKIP = ("StateTimeoutError",)    # 不缓存的异常：与位姿无关的暂时性错误（状态反馈超时，Service.plan 已重试）


def _plan_from(svc, arm: str, pose, q_seed, quick: bool = False, path: bool = False) -> dict:
    """以 q_seed 为起点求 pose 的逆解（svc.plan 的 seed）。quick=True：只接受与 q_seed 连续的解（restarts=0），没有时立即抛出
    异常。在多个候选姿态中筛选时用 quick：缺省的求解在起点不收敛时要再试 20 个随机起点，无解的候选每个耗时约为有解者的
    10 倍，得到的解也在另一条关节分支上（关节变化大，随后仍会被拒绝）。全部候选都没有连续解时，调用方再以 quick=False 重试。
    path=True：另检查 q_seed 到解的直接路径与立柱 / 相机外壳 / 另一臂的安全距离（svc.plan 的 path），不满足时抛出 CollisionError。
    预抓取位规划期间（plan_memo "ik"），位姿、起点、quick、path 完全相同的求解直接返回上一次的结果（含抛出的异常）：同一组释放位候选
    在各抬起位、各释放阶段、备选抓取姿态与放置位重试中以相同的起点（home、当前关节角、相同的抬起位解）反复求解，离线回放的长耗时规划中
    这类重复调用占逆解调用的 38~64%（2026-11-26）。求解器的随机起点序列固定，相同输入的结果相同。"""
    memo = plan_memo(svc, "ik") if q_seed is not None else None
    key = None
    if memo is not None:
        key = (arm, memo_key(np.asarray(pose, float)), memo_key(np.asarray(q_seed, float)[:7]), bool(quick), bool(path))
        hit = memo.get(key)
        if isinstance(hit, BaseException):
            raise hit.with_traceback(None)
        if hit is not None:
            return {k_: (v_.copy() if isinstance(v_, np.ndarray) else v_) for k_, v_ in hit.items()}
    try:
        res = svc.plan(arm, pose, seed=q_seed, restarts=0 if quick else None, **({"path": True} if path else {}))
    except Exception as e:  # noqa: BLE001
        if key is not None and type(e).__name__ not in _MEMO_SKIP:
            memo[key] = e
        raise
    if key is not None:
        memo[key] = {k_: (v_.copy() if isinstance(v_, np.ndarray) else v_) for k_, v_ in res.items()}
    return res


class Unqualified(PlanError):
    """位姿有逆解，但解不合格（翻转、贴限位等）；reason 为原因。"""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def solve_qualified(svc, arm: str, pose, q_seed, quick: bool = False, bad=None) -> np.ndarray:
    """求 pose 的逆解并按 bad 筛选，返回合格的关节解 (7,)。规划中“求解 → 检查解是否合格”的各处（预抓取位、抬起位 / 释放位的候选、
    只规划阶段的释放位预检、备选抓取姿态的释放位预筛）共用本函数：同一个起点取法（_plan_from；quick 的含义相同）、同一个余量判据。
    bad(q) 返回 q 不合格的原因（翻转构型、关节距限位不足 LIMIT_PAD、与抓取位不在同一分支等，由调用方给出）或 None。
    不合格时抛出 Unqualified（reason 为原因）；位姿无解时照原样抛出求解的异常。

    贴限位的解在这里被剔除。robot_utils 的 plan_p 支持 limit_margin 时（rb_server.IK_LIMIT_MARGIN，缺省启用），逆解本身在限位以内该距离处
    求解并沿自运动远离限位，不会因截断产生贴限位的解；不支持的版本仍靠这里剔除。
    没有采用的做法（2026-11-20 试验）：解不合格时改用“只改 j7 / j5 的备选起点”重求，并把求得的解作为路径检查与首次运动的目标。384 例
    可达性取样中预抓取位的可行数略有增加，但回放中：换到另一条手腕分支的预抓取位关节变化大（闭环接近 30 s 内未完成）；由它出发的
    抓取位构型不同，抬起时被夹持物体的两端擦到相邻物体（约 2 mm，个别运行中夹爪与被夹持物体在抬起途中低于桌面 1~2 cm）。被夹持
    物体在路径检查中只按悬挂段取样，这些路径没有被拒绝。"""
    q = np.asarray(_plan_from(svc, arm, pose, q_seed, quick)["q_to"], float)
    why = None if bad is None else bad(q)
    if why is not None:
        raise Unqualified(why)
    return q


def _hzv(v, n) -> np.ndarray:
    """向量 v 的水平分量（不归一化）。"""
    v = np.asarray(v, float)
    return v - (v @ np.asarray(n, float)) * np.asarray(n, float)


def _rot_n(n, ang: float) -> np.ndarray:
    """绕单位向量 n 转 ang（rad）的旋转矩阵。"""
    return cv2.Rodrigues(np.asarray(n, float) * float(ang))[0]


def check_chain(svc, arm: str, seq: list, width=None, width_of=None, below_from: int = 99, below: float = 0.0, obstacles=None,
                q0=None, sync_from: int = 1, direct_first: bool = False) -> dict:
    """位姿序列的逆解与路径检查；规划各阶段（接近、下探、搬运、试验）共用同一套判定。

    seq：[(名称, 法兰位姿), ...]。第一个位姿从当前关节角（q0 给出时为 q0）起算，其后每个以上一个位姿的解为起点（与执行时一致，各段落在同一条
    连续的关节分支上）。相邻位姿之间的关节插补路径由 path_metrics 检查：两指间距取 width（数值或 wsched 的返回值；缺省取当前
    开度），或由 width_of(段序号 k, 段终点名称) 逐段给出；第 k 段（k ≥ below_from，从 1 起算）按夹持物体检查（物体底部在 TCP
    下方 below）；obstacles 缺省取 svc.path_obstacles。第 k 段（k ≥ sync_from，缺省全部）执行时等待到位，按同步的关节空间直线取样
    （motion.sync_moves）；之前的各段由闭环接近执行（不等待到位，控制器 move_j 的轨迹模型）。
    direct_first：第一段（起点 → seq[0]）另按 robot_utils 检查直接路径与立柱 / 相机外壳 / 另一臂的安全距离（_plan_from 的 path）。
    夹持各段（k ≥ below_from）在 path_metrics 通过后另做 robot_utils 的直接路径检查（motion.ru_direct_reason，与执行时 checked_move 判断
    是否绕行的检查相同；motion.RU_DIRECT）：执行时会改走随机绕行路径的组合在规划阶段就不采用，由调用方换姿态或加过渡点。
    path_metrics 不含这三类几何；执行时该段由 checked_move 下发，直接路径不满足时由 robot_utils 随机规划绕行路径，绕行路径事先不可预知，
    也可能找不到（2026-11-24 实机：侧抓方位 +45° 的后退点，从 home 出发途中距头部相机 33 mm，绕行规划 3 s 内没有结果，未下发）。
    返回 {"err": 问题说明或 None, "qs": 已求出的各位姿关节解, "segs": 已检查各段的指标, "cost": 各段最大关节变化之和（与运动时间成正比）,
    "fail_at": 不通过时出问题的位姿在 seq 中的下标（该位姿不可达，或以它为终点的一段路径不通过；通过时为 None）}。"""
    qs, names = [start_joints(svc, arm, q0)], ["当前位置"]
    out = {"err": None, "qs": [], "segs": [], "cost": 0.0, "fail_at": None}
    for i_, (name, pose) in enumerate(seq):
        # direct 须在 try 之前赋值：此前在 check_target 之后赋值，第一段的 check_target 抛出异常时 except 分支读取 direct 抛出
        # UnboundLocalError，原因被掩盖（2026-12-03 17:00~17:11 实机，纸巾包 8 次在 0.2 s 内失败）
        direct = direct_first and i_ == 0
        try:
            svc.check_target(arm, pose, None)
            qs.append(np.asarray(_plan_from(svc, arm, pose, qs[-1], path=direct)["q_to"], float))
            names.append(name)
        except Exception as e:  # noqa: BLE001
            if direct and type(e).__name__ == "CollisionError":
                err = f"{names[0]} → {name}：直接路径不满足立柱 / 相机外壳 / 另一臂的安全距离（{str(e)[:100]}）"
            else:
                err = f"{name}不可达：{type(e).__name__}: {str(e)[:100]}"
            out.update(err=err, qs=[q.copy() for q in qs[1:]], fail_at=i_)
            return out
    out["qs"] = [q.copy() for q in qs[1:]]
    for k in range(1, len(qs)):
        m = path_metrics(svc, arm, qs[k - 1], qs[k], obstacles=obstacles, below=below if k >= below_from else 0.0,
                         width=width_of(k, names[k]) if width_of is not None else width, timed=k >= below_from,   # 夹持段：等待到位，见 timed
                         sync=k >= sync_from and sync_moves(svc, arm))                                            # 等待到位的段按同步的关节空间直线执行
        out["segs"].append({"from": names[k - 1], "to": names[k], **{x: round(float(m[x]), 4) for x in ("dev", "dev_low", "dip", "L", "dq")},
                            "ok": m["ok"]})
        if not m["ok"]:
            # 某一段关节变化大就是实际会发生的运动：在规划阶段拒绝，由调用方换姿态
            out["err"] = f"{names[k - 1]} → {names[k]}：{m['why']}"
            out["fail_at"] = k - 1
            return out
        if mo.RU_DIRECT and k >= below_from:
            ru_ = ru_direct_reason(svc, arm, qs[k - 1], qs[k], obstacles, sync=k >= sync_from and sync_moves(svc, arm))
            if ru_ is not None:
                out["segs"][-1]["ok"] = False
                out["err"] = (f"{names[k - 1]} → {names[k]}：直接路径不满足 robot_utils 的安全距离（立柱 / 相机外壳 / 另一臂 / 远处物体；"
                              f"执行时会改走随机绕行路径）：{ru_[:120]}")
                out["fail_at"] = k - 1
                return out
        out["cost"] += m["dq"]
    return out


STAND_AT = (0.0, 0.5, 1.0)          # 立起放入时原地转腕的位置：抬起位 → 释放位连线上的比例（依次尝试）
TRANSIT_MIDS = (0.25, 0.5, 0.75)     # 搬运途中立起（扩展的一轮，见 carry_seq）的中间点比例：本轮中间点少于两个时改用这三个
CARRY_LIFTS, CARRY_RELEASES = 4, 4   # 搬运序列：按代价依次尝试的抬起位、每个抬起位下的释放位的个数上限
LIFT_W_YAW = 0.8                     # 抬起位候选中偏转角的权重（每 rad 折合的关节变化 rad）
CARRY_GOOD = 1.3                     # 释放位候选的代价低于该值即先按它检查序列（横移 40 cm 左右时关节变化约 0.7~1.0 rad）rad
CARRY_MIDS = (0, 1, 2)             # 抬起位 → 释放位的关节插补不通过时，在搬运高度上等分插入的中间点数（依次尝试）
CARRY_DQ_MAX = np.radians(150.0)     # 搬运序列（抓取位 → 抬起位 → 中间点 → 释放位）各段最大关节变化之和超过该值（立起放入另加 90°）的组合排在后面：
#                                      其余组合都不通过时才采用。2026-11-19 木块的释放位关节变化 188°、浅蓝眼镜盒 147°、细长遥控器 136°（搬运 26 s，途中两次绕行）
REL_CLEAR = OBS_MARGIN + NEAR_MARGIN  # = 0.025：降低的释放位：物体最低点高出放置目标最高沿口（carry_top）与释放位正下方的已登记物体的距离 m
#                                      （路径检查的 OBS_MARGIN 2 cm + 5 mm；关节插补的下凹由搬运段的路径检查判定，不通过时换更高的释放位）
REL_STEP = 0.04                      # 降低的释放位：自搬运高度起每级降低的 TCP 高度 m（最后一级为 release_floor）
REL_UP_N = 2                         # 抬高的释放位（立起放入，carry_seq 的 "high" 阶段）：自搬运高度起每级抬高 REL_STEP，至多该级数。2026-12-01 离线：
#                                      右臂在 3 / 4 号格上方，立起物体沿格长边（axis）的释放姿态在 TCP 23~26 cm 没有逆解、29 cm 起有解；
#                                      释放位之后照常沿直线下放到下放位再松开（place["low"]），抬高只加长下放段
LOW_LIFTS = 2                        # 降低的释放位、倾斜进入：每个释放高度按代价依次尝试的抬起位个数上限（搬运高度的释放位为 CARRY_LIFTS）
LOW_RELEASES = 4                     # 同上：每个抬起位下尝试的释放位个数上限：每个开合方向（按 20° 分组）先取代价最低的一个（diverse_options），
#                                      搬运高度阶段按代价取前 CARRY_RELEASES 个时常全部来自同一方向（2026-11-19 离线：格 0 / 格 4 的 4 个释放位都是
#                                      夹爪本体朝向水瓶一侧的方向）
LOW_MIDS = ((), (0.85,), (0.5, 0.9))  # 同上：抬起位 → 释放位之间的过渡点（水平方向上的比例）：过渡点保持搬运高度，最后一段才下降到释放位。
#                                      从抬起位直线降到释放位时，途中的高物体在下降段下方（离线：灰色眼镜盒放格 0，搬运直线经过已放入的水瓶，
#                                      释放位降到 29 cm 时物体下端低于瓶顶）
SLANT_TILTS = (18.0, 12.0)           # 倾斜进入：物体沿格长边方向偏离竖直的角度候选 °（截断到该方向的允许值；2026-11-19 示教：灰色眼镜盒放进格 0 时
#                                      物体长边沿格长边偏离竖直 12°~18°，TCP 自约 31 cm 斜降到 13.1 cm）
SLANT_MIN = np.radians(8.0)          # 倾斜进入：沿格长边方向的允许倾斜（截断后）不足该值时不生成候选（与竖直下放的候选相差不大）
SLANT_AXIS_COS = np.cos(np.radians(30.0))    # 倾斜进入：绕开合方向 / 水平横轴的转动使悬挂段的位移方向与格长边夹角不超过 30° 时，才算“沿格长边倾斜”


def diverse_options(svc, arm: str, cands: list, q_seed, bin_deg: float = 20.0, stats: Optional[dict] = None) -> list:
    """释放位候选按开合方向（水平方向角，bin_deg 一组）分组，每组按 solve_options（good = CARRY_GOOD、pad = LIMIT_PAD）取代价最低的一个，
    按代价升序返回。降低的释放位与倾斜进入用它代替“按代价取前几个”，使各开合方向（格的两个方向及其反向）都有机会被检查。"""
    groups: dict = {}
    for c_ in cands:
        R_ = gg.pose_to_T(np.asarray(c_[2], float))[:3, :3]
        key = int(round(float(np.degrees(np.arctan2(R_[1, 2], R_[0, 2]))) / bin_deg)) % int(round(360.0 / bin_deg))
        groups.setdefault(key, []).append(c_)
    out = []
    for g in groups.values():
        r_ = solve_options(svc, arm, sorted(g, key=lambda x: x[0]), q_seed, good=CARRY_GOOD, pad=LIMIT_PAD, stats=stats)
        if r_:
            out.append(r_[0])
    return sorted(out, key=lambda o: o["cost"])


def _pose_key(pose) -> tuple:
    """位姿的字典键（6 位小数）：倾斜进入的候选按起点位姿查找其下放位。"""
    return tuple(np.round(np.asarray(pose, float).ravel(), 6).tolist())


def release_floor(svc, arm: str, dest: dict, slot: int, drop_foot, hb: float, reach: float, obstacles=()) -> float:
    """降低的释放位的最低 TCP 高度（相对桌面）：物体最低点（TCP 下方 hb）高出放置目标最高沿口（carry_top：托盘整体按最高沿口登记为
    障碍物，搬运段到释放位的路径按它检查）与释放位正下方的已登记物体（占地距落点不足 reach + NEAR_MARGIN 者，reach 为物体在释放位的
    水平半跨度；NEAR_MARGIN 与路径检查在路径端点附近要求的间距相同，motion._obs_margin）REL_CLEAR。释放位附近、不在物体正下方的高物体（相邻格里立着的水瓶等）不计入：夹爪本体的朝向由求解选择，经过它们与否由
    搬运段与下放段的路径检查判定。"""
    n = svc.calib.table_n[arm]
    top = float(carry_top(dest, slot))
    for o in obstacles or ():
        if obs_dist(o, drop_foot, n) < float(reach) + NEAR_MARGIN:
            top = max(top, float(o["h_up"]))
    return top + REL_CLEAR + float(hb)


def release_heights(carry: float, h_min: float) -> list:
    """降低的释放位的 TCP 高度候选（由高到低）：搬运高度 − REL_STEP × k（k = 1, 2, …）中高于 h_min 者，最后为 h_min；h_min 不低于
    搬运高度 − 1 cm 时为空。"""
    if h_min >= carry - 0.01:
        return []
    out, h = [], carry - REL_STEP
    while h > h_min + 0.01:
        out.append(float(h))
        h -= REL_STEP
    return out + [float(h_min)]


def slant_cands(svc, arm: str, place: dict, centre_foot, h_start: float, dirs) -> list:
    """倾斜进入的释放候选 [(bias, 说明, 起点位姿, 下放位姿, 下放位的 TCP 高度)]（带格的放置位，place 见 pickplace.slot_place，需有 "slot_axis"）。

    物体沿格的长边方向倾斜 θ（SLANT_TILTS 截断到该方向的允许角，正负两侧），下放位与竖直下放相同：TCP 高度 = place["low"](R)，悬挂段末端
    （物体底部）对准格中心 centre_foot；起点在下放位沿物体轴线向上的位置，TCP 高 h_start（物体最低点高出最高沿口，见 release_floor）。
    下放段沿物体轴线斜向直线运动（motion.move_line）：物体沿自身轴线滑入，穿过沿口平面的截面在下放途中不变，等于下放终点处的截面
    （与竖直下放的终点相同，允许角已按它计算）；起点相对格中心向倾斜的反方向偏出 (h_start − 下放高度) × tanθ，夹爪与机械臂离开格的正上方。
    dirs：keep_dirs 的输出（每项含绕开合方向 / 水平横轴的允许角与合成判据）。转动使悬挂段的位移方向与格长边的夹角超过 30° 的方向不生成。
    沿格长边没有允许 SLANT_MIN 以上的方向时（接近正方形的格，物体占地沿长边的余量小，如 tray7 格 3 / 4 中立起的眼镜盒），改沿格短边。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    sx = place.get("slot_axis")
    hang = place.get("hang")
    if sx is None or hang is None or place.get("low") is None:
        return []
    sx = np.asarray(sx, float)
    w0 = np.atleast_2d(np.asarray(hang, float))[0]
    u = np.asarray(place.get("hang_u") if place.get("hang_u") is not None else w0, float)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    centre_foot = np.asarray(centre_foot, float)
    out = []
    for e_ax, e_name in ((sx, "格长边"), (np.cross(n, sx), "格短边")):
        if out:                                             # 沿长边有候选时不再试短边
            break
        for dr in dirs:
            psi, bias, label, t_c = dr[:4]
            t_b = float(dr[4]) if len(dr) > 4 else 0.0
            fits = dr[6] if len(dr) > 6 else None
            Rv = keep_R(n, u, float(psi))
            if Rv is None:
                continue
            c_ = Rv[:, 2]
            b_ = np.cross(n, c_)
            if abs(float(b_ @ e_ax)) >= SLANT_AXIS_COS:      # 绕开合方向转动：悬挂段沿 b 移动
                k_ax, lim = c_, float(t_c)
            elif abs(float(c_ @ e_ax)) >= SLANT_AXIS_COS:    # 绕水平横轴转动：悬挂段沿开合方向移动
                k_ax, lim = b_, t_b
            else:
                continue
            angs = []
            for t in SLANT_TILTS:
                v_ = min(np.radians(t), lim)
                if v_ >= SLANT_MIN and all(abs(v_ - a_) > np.radians(0.5) for a_ in angs):
                    angs.append(float(v_))
            for th in angs:
                for sg in (1.0, -1.0):
                    Rk = _rot_n(k_ax, sg * th) @ Rv
                    if fits is not None and not fits(Rk, Rv):
                        continue
                    v = Rk @ u                              # 物体轴线（指向下端）
                    if float(-v @ n) < 0.5:
                        continue
                    h_low = float(place["low"](Rk))
                    tcp_low = centre_foot + h_low * n - _hzv(Rk @ w0, n)
                    D = (float(h_start) - h_low) / float(-v @ n)
                    if D < 0.01:
                        continue
                    tcp_s = tcp_low - D * v
                    out.append((float(bias) + POSE_W_TILT * th, f"{label}，倾斜进入：物体沿{e_name}偏离竖直 {np.degrees(sg * th):+.1f}°，沿物体轴线斜降 {D * 100:.1f} cm",
                                cal.flange_for_R(arm, tcp_s, Rk), cal.flange_for_R(arm, tcp_low, Rk), h_low))
    return sorted(out, key=lambda x: x[0])


def lower_end_bad(svc, arm: str, path) -> Optional[str]:
    """下放段（释放位 → 下放位的直线关节路径 path，(k, 7)）的终点关节解距限位不足 LIMIT_PAD 时返回原因，否则 None（carry_seq）。"""
    q_end = np.asarray(np.atleast_2d(path)[-1], float)[:7]
    rm = joint_room(svc, arm, q_end)
    j = int(np.argmin(rm))
    if float(rm[j]) >= LIMIT_PAD:
        return None
    return f"下放位的关节解 j{j + 1} 距限位 {np.degrees(rm[j]):.1f}°，不足 {np.degrees(LIMIT_PAD):.1f}°（松开后由此退回）"


LIFT_STEP = 0.04                    # 搬运高度上的抬起位不可达时，抬起位每级降低的高度 m（carry_seq）
LIFT_MIN = 0.08                     # 同上：抬起位 TCP 至少高出抓取位的高度 m
ESC_UP = 0.06                       # 抬起段的过渡点：抓取位竖直上方的高度 m（escape_options）
ESC_OUT = 0.06                      # 同上：再向远离邻近已登记物体的方向平移的距离 m
ESC_NEAR = 0.15                     # 同上：占地距抓取点不超过该水平距离的已登记物体决定平移方向 m


def escape_options(svc, arm: str, c, h_g: float, R) -> list:
    """抬起段的过渡点方案（carry_seq 的 escape）：抓取位 → 抬起位的直接运动经过立柱 / 相机外壳 / 已登记物体附近、在所有抬起位下都不通过时，
    先离开抓取位再去抬起位。依次为：[竖直上方 ESC_UP 的提升位]、[提升位, 再向外平移 ESC_OUT 的外移位]。“向外”为远离抓取点附近
    （ESC_NEAR 以内）已登记物体的方向（各物体占地中心指向抓取点的单位向量按距离倒数加权求和）；附近没有已登记物体时只有第一种。
    姿态保持抓取姿态 R。2026-11-24 实机任务 220418：细长遥控器紧贴托盘左前角，夹起后抬起段的直接路径不满足 robot_utils 的安全距离。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    c = np.asarray(c, float)
    t_g = c + h_g * n
    up = np.asarray(cal.flange_for_R(arm, t_g + ESC_UP * n, R), float)
    opts = [[("提升位", up)]]
    d = np.zeros(3)
    for o in getattr(svc, "path_obstacles", None) or ():
        dist = obs_dist(o, c, n)
        if dist > ESC_NEAR:
            continue
        v = c - np.asarray(o["foot"], float)
        v = v - (v @ n) * n
        nv = float(np.linalg.norm(v))
        if nv < 1e-6:
            continue
        d += v / nv / max(dist, 0.02)
    if float(np.linalg.norm(d)) > 1e-9:
        d /= float(np.linalg.norm(d))
        opts.append([("提升位", up), ("外移位", np.asarray(cal.flange_for_R(arm, t_g + ESC_UP * n + ESC_OUT * d, R), float))])
    return opts


def carry_seq(svc, arm: str, c, R, h_g: float, dest: dict, drop: int, obstacles=(), width=None, start=None,
              extent: Optional[float] = None, slot: int = 0, place: Optional[dict] = None, c_off=None,
              stages=("carry", "low", "slant"), deadline: Optional[float] = None, body=None, escape: Optional[list] = None) -> dict:
    """抓取位之后的搬运序列与检查：抓取位 → 抬起位 → （中间点）→ 释放位。返回 {"poses": [抬起位, 中间点..., 释放位], "carry",
    "drop", "over", "err", "release"}。dest / slot / drop：放置目标、放置位序号、该放置位内的第几次落点（见 carry_plan）。
    place（带格的放置位，pickplace.slot_place）：{"psis": 释放位开合方向的水平方向角（按优先顺序分组；None 为不限）,
    "hang": 法兰系中从 TCP 指向被夹持物体各端的向量（第 0 行为悬挂方向，抓取时竖直向下；立起放入时为长边朝下的一端）,
    "tilt_max": 释放时悬挂方向允许偏离竖直的角度 rad（数值，或与 psis 各组对应的列表）, "why": 该约束的说明（写入失败原因）,
    "low": 释放姿态 R → 下放后 TCP 相对桌面的高度（None 为不下放）, "open_w": 释放姿态 R → 松开时两指内侧面的间距（可缺省；下放段的
    路径检查取它与 width 中较小者）, "exempt": 下放段路径检查中不计入的已登记物体名称,
    "walls": 下放段改用的障碍物（dest.slot_walls：该放置位开口以外的部分）, "upright": 立起放入, "below": 抬起之后物体在 TCP 下方的
    长度（搬运高度；立起时为半长；缺省 h_g）}。释放姿态取 keep_cands（物体的悬挂方向保持接近竖直，物体底部对准放置位中心）；
    抬起之后各段（搬运、立起、下放）的路径检查按随夹爪转动的悬挂段（"hang"，motion.hang_points）检查被夹持物体，返回值的 "hang" 供
    deliver 执行时使用。没有 place 时（篓子等）释放姿态取 free_cands，物体按 TCP 正下方 h_g 处一点检查（原做法）。
    有下放位时另返回 "low"（下放位的法兰位姿）、"low_h"（其 TCP 相对桌面的高度）：到释放位后保持姿态沿直线竖直下放到该高度再松开
    （motion.line_path 判定可行，执行时 motion.move_line）；下放位不可达或直线路径检查不通过的释放姿态不采用。
    立起放入（place["upright"]）时 poses 为 [抬起位, 立起位, 中间点..., 释放位]，另返回 "stand"（立起位的下标）：立起位与抬起位的 TCP
    相同、姿态为释放姿态，由抬起位原地转腕到达（直线运动接口，TCP 不动；规划不通时为一段关节运动，"stand_mode"），之后保持该姿态平移。
    立起的位置依次取 STAND_AT（抬起位、中点、释放位）：不在抬起位时 poses 为 [抬起位, 立起前位（抓取姿态）, 立起位, ...]；在释放位时
    立起位即释放位（poses 的最后一个）。

    只有抓取位的姿态 R 是给定的；抬起位与释放位的姿态由 solve_options 选择（抬起位以抓取位的解为起点，释放位以抬起位的解为
    起点，取关节变化小、不贴限位者；任一关节距限位不足 LIMIT_PAD的解不采用，执行时的接力解另行复查）。各段最大关节变化之和超过
    CARRY_DQ_MAX 的组合排在后面（先记下，其余组合都不通过才采用）；结果的 "dq_carry" 为该和 rad。释放位的首选候选是夹爪随 TCP 相对基座的方位角一起转：保持抬起位的朝向横移时
    腕部关节会撞到限位，逆解落到关节变化 100° 以上的另一条分支（2026-11-13 橙子、口香糖瓶在搬运段停止）。
    各段的关节插补路径由 check_chain 检查（与执行时相同的接力求解）；长距离的关节插补会向下凹陷（2026-11-13：抬起位 → 篓子
    上方 20 cm 凹陷 2.5 cm），不通过时在搬运高度上等分插入 CARRY_MIDS 个中间点（姿态在两端之间匀速过渡）。
    start：从该位姿（先由当前位置转到这里）开始检查。extent：物体最长边（见 carry_plan）。
    c_off：抓取时从抓取点到物体中心的水平向量（抓取点偏离中心不少于 GRIP_OFF_MIN 时由 pickplace._take 给出）。没有 place 时（篓子）
    各释放姿态的 TCP 按该向量随夹爪转动后的水平分量平移，使物体中心（而不是 TCP）位于落点上方；带格的放置位由 place["hang"] 处理。
    stages：依次尝试的释放位阶段（"carry" 搬运高度、"low" 降低的释放位、"slant" 倾斜进入，见函数内说明；后两者只用于带下放的格）。
    pickplace._take 先只用 "carry" 试当前与备选抓取姿态（原做法），都不通过时再用 ("low", "slant") 试一遍。结果的 "stage" 为所用阶段，
    "rel_h" 为释放位的 TCP 高度；下放位不低于释放位时另给出 "lower_skipped"（下放位与释放位的高度，不下放）。
    body：被夹持物体外形表面的采样点（法兰系、相对 TCP，motion.body_points；带格的放置位取 place["body"]，篓子等由 pickplace._take 按
    flat_body 给出）。给出时抬起之后各段的路径检查另按外形检查被夹持物体与已登记物体、桌面；返回值的 "body" 供 deliver 执行时使用。
    escape：抓取位之后、抬起位之前插入的过渡点 [(名称, 法兰位姿), ...]（escape_options）。缺省 None：全部组合都因抓取位 → 抬起位一段
    不通过时，按 escape_options 的方案依次重试（只在同步的关节空间直线执行时，motion.sync_moves）；采用时 poses 以这些过渡点开头。
    deadline：规划时间预算的截止时刻（time.time()，pickplace._take 给出；None 为不限）。超过时不再试新的组合：已有排在后面的组合
    （"deferred"）时返回它，否则返回不通过（"fail_seg" 为 "budget"，说明中写明“超出规划时间预算”）。
    不通过时 "fail_seg" 给出失败所在的段（按 check_chain 的 "fail_at" 判定，不解析错误文本）："grasp"：抬起之前（当前位置 / 备选预抓取位
    → 抓取位、抓取位不可达），与放置位无关；"lift"：抓取位 → 抬起位（抬起高度随放置位的搬运走廊变化）；"place"：其余（中间点、立起、
    释放位、下放位）。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    c = np.asarray(c, float) - cal.height_of(arm, np.asarray(c, float)) * n
    hb = float(place["below"]) if place and place.get("below") is not None else h_g     # 抬起之后物体在 TCP 下方的长度
    hang = None if not place or place.get("hang") is None else np.atleast_2d(np.asarray(place["hang"], float))
    body = place["body"] if place and place.get("body") is not None else body
    # 抬起之后各段路径检查中的被夹持物体（motion.held_parts）：外形采样点 + 悬挂段；没有外形时为悬挂段，或 TCP 正下方 hb 处一点
    chk = {"hang": hang, "body": np.asarray(body, float)} if body is not None else (hb if hang is None else hang)
    carry, drop_tcp, over = carry_plan(svc, arm, c, hb, dest, drop, obstacles, extent, slot)
    rejects: dict = {}                                      # 释放姿态候选未采用的原因计数（REJECT_LABELS 的类别；失败信号的 release_rejects）
    out = {"poses": None, "carry": carry, "drop": drop_tcp, "over": over, "err": None, "hang": hang, "body": body, "rejects": rejects}
    keep_why = f"（释放姿态的约束：{place['why']}）" if place and place.get("why") else ""
    head = ([("备选预抓取位", start)] if start is not None else []) + [("抓取位", cal.flange_for_R(arm, c + h_g * n, R))]
    esc = [(nm_, np.asarray(p_, float)) for nm_, p_ in (escape or [])]     # 抓取位 → 抬起位之间的过渡点（escape）
    head_all = head + esc
    q = np.asarray(svc.arm(arm).get_joints(), float)[:7]
    for name, pose in head:                                 # 抓取位的解：抬起位候选的起点
        try:
            q = np.asarray(_plan_from(svc, arm, pose, q)["q_to"], float)
        except Exception as e:  # noqa: BLE001
            out["err"] = f"{name}不可达：{type(e).__name__}: {str(e)[:100]}"
            out["fail_seg"] = "grasp"
            return out
    t_l, t_d = c + carry * n, np.asarray(drop_tcp, float)
    # 抬起位：物体旁边常有相邻物体，绕桌面法向偏转会让相机 / 夹爪本体扫过它们，偏转的代价取 LIFT_W_YAW（高于改变倾角）
    lifts = solve_options(svc, arm, free_cands(svc, arm, t_l, R, w_yaw=LIFT_W_YAW), q, good=POSE_GOOD, pad=LIMIT_PAD)
    h_lift = carry
    if not lifts:
        # 搬运高度上的抬起位不可达：抬起位降低（LIFT_STEP 一级，不低于抓取位以上 LIFT_MIN），之后各段向容器升高。搬运高度由走廊内最高的
        # 已登记物体决定（托盘里立着的物体），抓取位附近不需要那么高；途中是否经过已登记物体由路径检查判定。2026-11-24 回放任务 220418：
        # 电视遥控器、浅蓝眼镜盒立起放入后，灰色眼镜盒的搬运高度 36.6 cm，右臂在抓取位正上方不可达
        for h_ in np.arange(carry - LIFT_STEP, h_g + LIFT_MIN - 1e-9, -LIFT_STEP):
            t_l2 = c + float(h_) * n
            lifts = solve_options(svc, arm, free_cands(svc, arm, t_l2, R, w_yaw=LIFT_W_YAW), q, good=POSE_GOOD, pad=LIMIT_PAD)
            if lifts:
                t_l, h_lift = t_l2, float(h_)
                break
    if not lifts:
        out["err"] = f"抬起位（TCP 高 {carry * 100:.1f} cm，降到 {(h_g + LIFT_MIN) * 100:.1f} cm 也）不可达（或关节解距限位不足 {np.degrees(LIMIT_PAD):.1f}°）"
        out["fail_seg"] = "lift"
        return out
    out["lift_h"] = h_lift
    r_l, r_d = t_l - (t_l @ n) * n, t_d - (t_d @ n) * n
    az = float(np.arctan2(np.cross(r_l, r_d) @ n, r_l @ r_d))    # TCP 相对基座的方位角变化：夹爪随它一起转时腕部关节变化最小
    errs, tried, deferred = [], 0, None
    segs_: list = []                                        # 与 errs 中由路径 / 关节检查给出的各项对应的失败段
    upright = bool(place and place.get("upright"))
    # 释放位的高度分三个阶段，前一阶段有结果（含关节变化合计过大、排在后面者）即返回，原做法可行时结果不变：
    #   carry  搬运高度上方的释放位（原做法：物体底部高出搬运走廊内全部已登记物体 CARRY_CLEAR），竖直下放；
    #   low    带下放的格（place["low"]）：降低的释放位（release_heights，由高到低，最低为 release_floor：物体最低点高出最高沿口与正下方的
    #          已登记物体 REL_CLEAR），竖直下放。搬运段（抬起位 → 释放位）与下放段照常检查路径，途中经过的高物体由路径检查判定；
    #   slant  矩形格：倾斜进入（slant_cands），起点 TCP 高 release_floor，沿物体轴线斜向下放；
    #   high   立起放入：抬高的释放位（搬运高度 + REL_STEP × k，k ≤ REL_UP_N，不超过 Limits.max_tcp_height − 2 cm），竖直下放；只在原有阶段与
    #          原有的释放姿态族都不通过时由扩展的一轮试（见末尾的 wide）。
    # 2026-11-19 左臂到托盘远端的格（格 4：搬运高度 35.6 cm）释放位没有逆解，而示教中在 15~31 cm 高度完成放入
    drop_foot = t_d - carry * n
    want = tuple(stages)
    stages = [("carry", [{"h": carry, "t_d": t_d}])] if "carry" in want else []
    hs, n_slant = [], 0
    if hang is not None and place.get("low") is not None and ("low" in want or "slant" in want):
        h_min = release_floor(svc, arm, dest, slot, drop_foot, hb, float(place.get("reach", 0.5 * float(extent or 0.0))), obstacles)
        hs = release_heights(carry, h_min) if "low" in want else []
        if hs:
            stages.append(("low", [{"h": h, "t_d": drop_foot + h * n} for h in hs]))
        if "slant" in want and place.get("slot_axis") is not None and h_min < carry - 0.01:
            stages.append(("slant", [{"h": h_min, "t_d": drop_foot + h_min * n, "slant": True}]))
    hs_up = []
    if "high" in want and hang is not None and place.get("low") is not None and upright:
        h_top = float(getattr(getattr(svc, "lim", None), "max_tcp_height", 0.5)) - 0.02
        hs_up = [float(carry + REL_STEP * k) for k in range(1, REL_UP_N + 1) if carry + REL_STEP * k <= h_top]
        if hs_up:
            stages.append(("high", [{"h": h, "t_d": drop_foot + h * n} for h in hs_up]))
    if not stages:
        out["err"] = "释放位：没有可试的阶段（降低的释放位与倾斜进入只用于带下放的格，且最低释放高度须低于搬运高度）"
        return out
    stage_tag = {"carry": "容器上方的释放位", "low": "降低的释放位", "slant": "倾斜进入的起点", "high": "抬高的释放位"}
    ch_lifts: dict = {}                                     # 立起放入：抓取位 → 抬起位的检查（与释放姿态无关，每个抬起位一次）
    for stage, targets in stages:
        n_lift = CARRY_LIFTS if stage == "carry" else LOW_LIFTS
        n_rel = CARRY_RELEASES if stage == "carry" else LOW_RELEASES
        mids_set = CARRY_MIDS if stage == "carry" else LOW_MIDS
        high = stage != "carry"                             # 降低的释放位、倾斜进入：过渡点与立起位保持搬运高度（LOW_MIDS）
        for tg in targets:
            h_rel, t_d = float(tg["h"]), np.asarray(tg["t_d"], float)
            low_of, cands_t = {}, None
            kc_stats: dict = {}                             # 释放姿态候选的枚举与剔除原因（keep_cands），报错与 "rejects" 用
            if tg.get("slant"):
                sc = slant_cands(svc, arm, place, drop_foot, h_rel, keep_dirs(place, R, n, az))
                n_slant += len(sc)
                cands_t = [(b_, l_, p_) for b_, l_, p_, _, _ in sc]
                low_of = {_pose_key(p_): (np.asarray(pl_, float), float(hl_)) for _, _, p_, pl_, hl_ in sc}
                if not cands_t:
                    errs.append(f"倾斜进入：没有沿格长边方向允许倾斜 {np.degrees(SLANT_MIN):.0f}° 以上的释放姿态{keep_why}")
                    continue
            elif hang is not None:                          # 带格的放置位：物体的悬挂方向保持接近竖直，开合方向按放置位的方向给定（立起放入同样）
                cands_t = keep_cands(svc, arm, t_d, hang, keep_dirs(place, R, n, az), u=place.get("hang_u"), stats=kc_stats)
                merge_counts(rejects, {k_: v_ for k_, v_ in kc_stats.items() if k_ != "enum"})
            for i_l, lift in enumerate(lifts[:n_lift]):
                R_l = gg.pose_to_T(lift["pose"])[:3, :3]
                ch_lift = ch_lifts.get(i_l)
                if cands_t is not None:
                    rel_cands = cands_t
                else:
                    rel_cands = free_cands(svc, arm, t_d, _rot_n(n, az) @ R_l, extra_yaws=(-az,))
                    if c_off is not None and float(np.linalg.norm(np.asarray(c_off, float))) >= GRIP_OFF_MIN:
                        off_f = R.T @ np.asarray(c_off, float)       # 抓取点 → 物体中心（法兰系）
                        rel_cands = [(b_, l_, cal.flange_for_R(arm, t_d - _hzv(gg.pose_to_T(p_)[:3, :3] @ off_f, n), gg.pose_to_T(p_)[:3, :3]))
                                     for b_, l_, p_ in rel_cands]
                # 先只求到第一个代价低于 CARRY_GOOD 的候选（通常是“随方位角转”，一次逆解）；它的序列检查不通过时再求其余候选。
                # 降低的释放位、倾斜进入：每个开合方向各取一个（diverse_options）
                ik_stats: dict = {}                         # 以抬起位的解为起点时各候选不可达的原因（ik_fail_kind）
                rels = solve_options(svc, arm, rel_cands, lift["q"], good=CARRY_GOOD, pad=LIMIT_PAD, stats=ik_stats) if not high else \
                    diverse_options(svc, arm, rel_cands, lift["q"], stats=ik_stats)
                if not rels and hang is not None:
                    # 物体保持竖直的释放姿态与抬起位相差大（托盘上方只有 30°~45° 的倾角可达）：以抬起位为起点的连续解与随机重启都可能求不出，
                    # 改以 home、当前关节角为起点再求（与 pickplace._take 的 release_probe 相同的起点；关节变化与路径仍由下方的序列检查判定）
                    for q_s in (np.asarray(svc.arm(arm).settings.home_joints, float)[:7], np.asarray(svc.arm(arm).get_joints(), float)[:7]):
                        rels = solve_options(svc, arm, rel_cands, q_s, good=CARRY_GOOD, pad=LIMIT_PAD) if not high else diverse_options(svc, arm, rel_cands, q_s)
                        if rels:
                            break
                if not rels:
                    # 如实写明原因（2026-12-01 实机：被相邻放置位避让、倾角上限剔除的候选与单次位移超限也都报为“没有逆解”）
                    kc_txt = reject_text(kc_stats)
                    if not rel_cands:
                        why_rel = (f"没有满足释放姿态约束的候选（未求逆解）" +
                                   (f"：枚举 {kc_stats.get('enum', 0)} 个释放姿态，{kc_txt}" if kc_txt else ""))
                    else:
                        if i_l == 0:                        # 各抬起位的候选相同：结构化计数只取第一个抬起位
                            merge_counts(rejects, ik_stats)
                        # 先写求逆解之前被剔除的（相邻放置位避让、倾角上限等，通常是多数），再写求逆解的候选的结果：
                        # 2026-12-02 报错以“运动学无解 6”开头，被相邻避让剔除的 24 个写在后面，现场被读作逆解问题
                        why_rel = ((f"不可达（枚举 {kc_stats.get('enum', 0)} 个释放姿态：{kc_txt}；其余 {len(rel_cands)} 个候选求逆解："
                                    f"{reject_text(ik_stats) or '没有逆解'}）") if kc_txt else
                                   f"不可达（{len(rel_cands)} 个候选姿态：{reject_text(ik_stats) or '没有逆解'}）")
                    errs.append(f"抬起位（{lift['label']}）：{stage_tag[stage]}（TCP 高 {h_rel * 100:.1f} cm）{why_rel}{keep_why}")
                    continue
                full = high or len(rels) == len(rel_cands) or rels[0]["cost"] >= CARRY_GOOD
                k_rel = 0
                next_lift = False
                while k_rel < min(len(rels), n_rel):
                    rel = rels[k_rel]
                    k_rel += 1
                    if k_rel == len(rels) and not full:             # 已求出的候选用完：求出全部候选，去掉试过的
                        done_poses = [r_["pose"] for r_ in rels]
                        more = [o for o in solve_options(svc, arm, rel_cands, lift["q"], pad=LIMIT_PAD)
                                if not any(np.allclose(o["pose"], d_, atol=1e-6) for d_ in done_poses)]
                        rels, full = rels + more, True
                    R_d = gg.pose_to_T(rel["pose"])[:3, :3]
                    t_r = cal.tcp_of(arm, np.asarray(rel["pose"], float))     # 释放位的 TCP（物体底部对准放置位中心时相对 t_d 有平移）
                    stand_cache: dict = {}                  # 立起放入：各立起位置的“立起前位 / 立起位”检查结果（与中间点个数无关，各 k 共用）
                    for k in mids_set:
                        if deadline is not None and time.time() > deadline:
                            if deferred is not None:
                                deferred["release"] += "；超出规划时间预算，其余组合未试"
                                deferred["deferred"] = True
                                return deferred
                            out["err"] = f"超出规划时间预算（已试 {tried} 种抬起 / 释放姿态与中间点的组合" + (f"；首选：{errs[0]}" if errs else "") + "）"
                            out["fail_seg"] = "budget"
                            return out
                        fr = list(k) if high else [j / (k + 1) for j in range(1, k + 1)]
                        tried += 1
                        seg_ = "place"                      # 本次失败所在的段：grasp（抬起之前）/ lift（抓取位 → 抬起位）/ place（其余，与放置位有关）
                        if upright:
                            # 立起放入：在搬运高度上某处原地转到释放姿态（立起位：TCP 不动，motion.move_line；规划不通时为一段关节运动），再保持
                            # 该姿态到释放位。抬起位到释放位之间同时转 90° 时，关节插补使 TCP 偏离直线约 19 cm、下凹约 18 cm，扫过收纳盒（离线）。
                            # 立起的位置依次取 STAND_AT（抬起位、中点、释放位）：TCP 不动地转腕会经过奇异位形（2026-11-18 右臂转到 95% 处 j1
                            # 不连续），离基座近的位置夹爪水平够不到（同日遥控器离右臂基座约 15 cm，立起位没有逆解）；释放位的水平姿态已有逆解，
                            # 在其上方转腕时物体下端仍高出整个放置目标（搬运高度：CARRY_CLEAR；降低的释放位：REL_CLEAR，由立起段的路径检查判定）
                            if ch_lift is None:
                                ch_lift = ch_lifts[i_l] = check_chain(svc, arm, head_all + [("抬起位", lift["pose"])], width=width, below_from=len(head) + 1, below=chk)
                            err, qs_seq, mids = ch_lift["err"], list(ch_lift["qs"]), []
                            if err is not None:
                                seg_ = "grasp" if ch_lift["fail_at"] < len(head) else "lift"
                            stand_mode, stand_idx = "line", None
                            if err is None:
                                errs_s = []
                                for f_s in STAND_AT:
                                    t_s = t_l + f_s * (_hzv(t_r - t_l, n) if high and f_s < 1 else (t_r - t_l))
                                    if f_s not in stand_cache:  # 立起前位与立起位：与中间点个数无关，只检查一次
                                        q_, poses_s, qs_s, err_f = qs_seq[-1], [], [], None
                                        if f_s > 0:                 # 保持抓取时的姿态平移到立起的位置
                                            pre = np.asarray(cal.flange_for_R(arm, t_s, R_l), float)
                                            ch_p = check_chain(svc, arm, [("立起前位", pre)], width=width, below_from=1, below=chk, q0=q_)
                                            if ch_p["err"]:
                                                err_f = f"在 {f_s:.1f} 处立起：{ch_p['err'].replace('当前位置', '抬起位')}"
                                            else:
                                                q_ = ch_p["qs"][-1]
                                                poses_s.append(pre)
                                                qs_s.append(np.asarray(q_, float))
                                        mode_ = "line"
                                        if err_f is None:
                                            stand = np.asarray(cal.flange_for_R(arm, t_s, R_d), float) if f_s < 1 else np.asarray(rel["pose"], float)
                                            try:
                                                q_st = line_path(svc, arm, stand, q_from=q_, below=chk, width=width)[-1]
                                            except PathError as e_s:
                                                ch_s = check_chain(svc, arm, [("立起位", stand)], width=width, below_from=1, below=chk, q0=q_)
                                                if ch_s["err"]:
                                                    err_f = f"在 {f_s:.1f} 处立起：直线 {e_s}；关节运动 {ch_s['err']}"
                                                else:
                                                    q_st, mode_ = ch_s["qs"][-1], "joint"
                                            if err_f is None:
                                                poses_s.append(stand)
                                                qs_s.append(np.asarray(q_st, float))
                                        stand_cache[f_s] = (err_f, poses_s, qs_s, mode_, q_st if err_f is None else None)
                                    err_f, poses_s, qs_s, mode_, q_st = stand_cache[f_s]
                                    if err_f is not None:
                                        errs_s.append(err_f)
                                        continue
                                    poses_s, qs_s = list(poses_s), list(qs_s)
                                    if f_s < 1:                     # 保持释放姿态到释放位
                                        mids_s = [np.asarray(cal.flange_for_R(arm, t_l + max(f, f_s) * _hzv(t_r - t_l, n) if high else t_s + f * (t_r - t_s), R_d), float)
                                                  for f in fr if not high or f > f_s]
                                        ch2 = check_chain(svc, arm, [(f"中间点{j + 1}", m) for j, m in enumerate(mids_s)] + [("释放位", rel["pose"])],
                                                          width=width, below_from=1, below=chk, q0=q_st)
                                        if ch2["err"]:
                                            errs_s.append(f"在 {f_s:.1f} 处立起：{ch2['err'].replace('当前位置', '立起位')}")
                                            continue
                                        mids, qs_seq = poses_s + mids_s, qs_seq + qs_s + ch2["qs"]
                                    else:                           # 立起位即释放位
                                        mids, qs_seq = poses_s[:-1], qs_seq + qs_s
                                    stand_idx, stand_mode = len(esc) + 1 + (1 if f_s > 0 else 0), mode_
                                    break
                                if stand_idx is None and place.get("transit"):
                                    # 修复 D（2026-12-01，只用于扩展的一轮）：原地立起在 STAND_AT 各处都不通过时，在搬运途中立起：抬起位 → 中间点 →
                                    # 释放位各段同时平移与转动（姿态按比例插值，与平放时的搬运段相同），由各段的路径检查（被夹持物体外形、桌面、
                                    # 已登记物体、立柱等）判定。离线排查：另一端朝下的释放位有解，而在抬起位原地立起 j7 差 32~43°、在释放位上方立起
                                    # 前的平移扫过托盘（16:28 眼镜盒、14:35 遥控器）
                                    fr_t = fr if len(fr) >= 2 else TRANSIT_MIDS     # 姿态变化大（约 90°）：至少两个中间点，使各段关节插补接近直线
                                    mids_t = [np.asarray(cal.flange_for_R(arm, t_l + f * (_hzv(t_r - t_l, n) if high else (t_r - t_l)), _slerp(R_l, R_d, f)), float)
                                              for f in fr_t]
                                    ch_t = check_chain(svc, arm, [(f"中间点{j + 1}", m) for j, m in enumerate(mids_t)] + [("释放位", rel["pose"])],
                                                       width=width, below_from=1, below=chk, q0=qs_seq[-1])
                                    if ch_t["err"] is None:
                                        mids, qs_seq, stand_mode = mids_t, qs_seq + ch_t["qs"], "transit"
                                    else:
                                        errs_s.append(f"搬运途中立起：{ch_t['err'].replace('当前位置', '抬起位')}")
                                if stand_idx is None and stand_mode != "transit":
                                    err = f"抬起位 → 立起位：{errs_s[0]}" + (f"；{errs_s[-1]}" if len(errs_s) > 1 else "")
                        else:
                            mids = [np.asarray(cal.flange_for_R(arm, t_l + f * (_hzv(t_r - t_l, n) if high else (t_r - t_l)), _slerp(R_l, R_d, f)), float) for f in fr]
                            seq = head_all + [("抬起位", lift["pose"])] + [(f"中间点{j + 1}", m) for j, m in enumerate(mids)] + [("释放位", rel["pose"])]
                            ch = check_chain(svc, arm, seq, width=width, below_from=len(head) + 1, below=chk)
                            err, qs_seq = ch["err"], ch["qs"]
                            if err is not None:
                                seg_ = "grasp" if ch["fail_at"] < len(head) else ("lift" if ch["fail_at"] <= len(head_all) else "place")
                        if err is None:
                            # 抬起位、释放位按执行时的关节解（check_chain 接力求解，可能与 solve_options 的解不在同一分支）复查距限位的余量
                            for nm_, q_, pad_ in (("抬起位", qs_seq[len(head_all)], LIMIT_PAD), ("释放位", qs_seq[-1], LIMIT_PAD)):
                                rm_ = joint_room(svc, arm, q_)
                                if float(np.min(rm_)) < pad_:
                                    j_ = int(np.argmin(rm_))
                                    err = (f"{'抓取位 → 抬起位：' if nm_ == '抬起位' else ''}{nm_}的关节解 j{j_ + 1} 距限位 {np.degrees(rm_[j_]):.1f}°，"
                                           f"不足 {np.degrees(pad_):.1f}°")
                                    seg_ = "lift" if nm_ == "抬起位" else "place"
                                    break
                        if err is None and len(head) and (not upright or stand_mode == "transit") and not sync_moves(svc, arm):
                            # 搬运循环的等待上限（motion.TIMEOUT）：按关节速度估计来不及的序列在规划阶段拒绝（见 motion.carry_slow）。
                            # 立起放入的序列中间有一段直线转腕（单独计时），不按该项估计。按同步的关节空间直线逐段到位时
                            # （sync_moves）没有共用的等待上限，各段由 path_metrics 的 timed 分别判定
                            err = carry_slow(svc, arm, qs_seq[len(head) - 1:])
                            seg_ = "place" if err else seg_
                        low, skipped = None, None
                        if err is None and place and place.get("low") is not None:
                            obs_ = [o for o in (getattr(svc, "path_obstacles", None) or []) if o["name"] not in (place.get("exempt") or ())] + list(place.get("walls") or ())
                            if tg.get("slant"):                 # 倾斜进入：沿物体轴线斜向直线下放到下放位（slant_cands 给出）
                                pose_low, h_low = low_of[_pose_key(rel["pose"])]
                            else:
                                h_low = float(place["low"](R_d))
                                pose_low = cal.flange_for_R(arm, t_r - (h_rel - h_low) * n, R_d) if h_low < h_rel - 0.005 else None
                            if pose_low is None:                # 下放位不低于释放位：不下放，在释放位松开（deliver），记事件 lower_skipped（_take）
                                skipped = {"low_h_cm": round(h_low * 100, 1), "release_h_cm": round(h_rel * 100, 1)}
                            else:                               # 下放：同一姿态沿直线下降；该段的路径检查不计入放置目标本身
                                # 下放段的两指间距：不超过 slot_place 为该释放姿态规划的松开宽度（"open_w"：为使两指留在放置位的开口以内
                                # 而收窄时小于搬运段所用的 width）
                                w_low = width
                                if width is not None and not callable(width) and place.get("open_w") is not None:
                                    w_low = min(float(width), float(place["open_w"](R_d)))
                                try:                            # 以释放位的关节解为起点规划（robot_utils plan_l），只判定可行；执行时重新规划
                                    path_l = line_path(svc, arm, pose_low, q_from=qs_seq[-1], obstacles=obs_, below=chk, width=w_low)
                                    # 下放位是机械臂停住、松开后由此退回的位姿：与抬起位、释放位相同，关节解距限位不足 LIMIT_PAD 的不采用。
                                    # 2026-12-01 18:04 实机：右臂把眼镜盒放进 4 号格，下放位的 j2 = 1.7454 rad（限位 1.7453），松开后的退回直线
                                    # 被复查拒绝（“move_path 路径第 0 点 j2 超出”）
                                    why_l = lower_end_bad(svc, arm, path_l)
                                    if why_l is None:
                                        low = (np.asarray(pose_low, float), h_low)
                                    else:
                                        err = f"释放位{'（倾斜进入的起点）' if tg.get('slant') else ''} → 下放位：{why_l}"
                                except PathError as e_l:
                                    err = f"释放位{'（倾斜进入的起点）' if tg.get('slant') else ''} → 下放位：{e_l}"
                        if err is None:
                            res = dict(out)
                            if low is not None:
                                res["low"], res["low_h"] = low
                            if skipped is not None:
                                res["lower_skipped"] = skipped
                            qq = [np.asarray(x, float) for x in qs_seq[len(head) - 1:]]
                            dq_c = float(sum(np.max(np.abs(qq[j] - qq[j - 1])) for j in range(1, len(qq))))     # 抓取位起各段最大关节变化之和
                            res["poses"] = [p_ for _, p_ in esc] + [np.asarray(lift["pose"], float)] + mids + [np.asarray(rel["pose"], float)]
                            res["qs"] = qs_seq[len(head):]          # 抬起位、中间点、释放位的关节解：执行时直接使用，不重新求逆解
                            res["q_grasp"] = qs_seq[len(head) - 1]  # 抓取位的关节解
                            res["mids"], res["tried"], res["dq_carry"] = k, tried, dq_c
                            res["drop"], res["rel_h"], res["stage"] = t_d, h_rel, stage
                            if esc:
                                res["escape"] = [nm_ for nm_, _ in esc]
                            res["release"] = ((f"抓取后先经过{'、'.join(nm_ for nm_, _ in esc)}，" if esc else "") +
                                              f"抬起位{lift['label']}，释放位{rel['label']}，关节变化 {np.degrees(rel['dq']):.0f}°"
                                              f"（搬运各段合计 {np.degrees(dq_c):.0f}°）" +
                                              ("" if stage == "carry" else
                                               f"；释放位 TCP 高 {h_rel * 100:.1f} cm（搬运高度 {carry * 100:.1f} cm 的释放位不通过，"
                                               f"{ {'low': '降低释放位', 'slant': '倾斜进入', 'high': '抬高释放位'}[stage]}）"))
                            if hang is not None:                    # 释放时物体悬挂方向的偏离与 TCP 为使物体底部对准中心所做的平移
                                u_ = np.asarray(place["hang_u"], float) if place.get("hang_u") is not None else hang[0] / max(float(np.linalg.norm(hang[0])), 1e-9)
                                v_ = R_d @ u_
                                d_ = t_r - np.asarray(t_d, float)
                                res["keep"] = {"tilt_deg": round(float(np.degrees(np.arccos(np.clip(-v_ @ n, -1.0, 1.0)))), 2),
                                               "shift_mm": round(float(np.linalg.norm(d_ - (d_ @ n) * n)) * 1e3, 1),
                                               "dq_carry_deg": round(float(np.degrees(dq_c)), 1), "stage": stage,
                                               "release_h_cm": round(h_rel * 100, 1), "carry_h_cm": round(carry * 100, 1)}
                            if upright:
                                res["stand"] = stand_idx            # poses[stand] 为立起位：到达后原地转腕（deliver 执行）；搬运途中立起时为 None
                                res["stand_mode"] = stand_mode      # "line"：TCP 不动（move_line）；"joint"：一段关节运动（checked_move）；"transit"：搬运途中立起
                            if dq_c <= CARRY_DQ_MAX + (np.pi / 2 if upright else 0.0):     # 立起放入本身含约 90° 的转腕
                                return res
                            # 关节变化合计过大的组合排在后面：先记下（取合计最小者），继续试其余抬起 / 释放姿态，都不通过时才采用
                            if deferred is None or dq_c < deferred["dq_carry"]:
                                deferred = res
                            errs.append(f"抬起位{lift['label']}、释放位{rel['label']}：搬运各段关节变化合计 {np.degrees(dq_c):.0f}°，"
                                        f"超过 {np.degrees(CARRY_DQ_MAX + (np.pi / 2 if upright else 0.0)):.0f}°，排在后面")
                            break
                        errs.append(err)
                        segs_.append(seg_)
                        if seg_ == "lift":
                            next_lift = True                        # 问题在抓取位 → 抬起位：换一个抬起位
                            break
                        if seg_ == "grasp":
                            out["err"] = err                        # 问题在抬起之前（当前位置 → 抓取位、抓取位本身）：换抬起 / 释放姿态无效
                            out["fail_seg"] = "grasp"
                            return out
                    if next_lift:
                        break
        if deferred is not None:
            deferred["release"] += "；其余组合不通过或关节变化合计更大"
            deferred["deferred"] = True                     # 关节变化合计过大、排在后面的组合（pickplace._take 据此再试降低的释放位 / 倾斜进入）
            return deferred
    out["err"] = f"{tried} 种抬起 / 释放姿态与中间点的组合都不通过；首选：{errs[0]}" + (f"；最后：{errs[-1]}" if len(errs) > 1 else "")
    out["fail_seg"] = "lift" if segs_ and len(segs_) == len(errs) and all(x == "lift" for x in segs_) else "place"
    wide_of = (place or {}).get("wide") if escape is None else None
    if wide_of is not None and "carry" not in want and out["fail_seg"] != "lift" and not (deadline is not None and time.time() > deadline):
        # 修复 D（2026-12-01）：原有的释放姿态族在搬运高度（上一轮）与降低的释放位 / 倾斜进入（本轮）都不通过时（原做法可行时不进入这里，
        # 结果与耗时不变），再依次试：扩展族（pickplace.upright_families：另一端朝下、同一端朝下的其余占地朝向）的全部阶段（搬运高度、抬高、
        # 降低、倾斜进入）；原有族的抬高释放位（"high"）。扩展的一轮另允许搬运途中立起（"transit"）。每族是完整的 slot_place：碰撞、
        # 桌面、相邻放置位避让、落定模型与路径检查与原有族相同。第一个通过的结果即返回，标出所用的族（"family"）。只在降低的释放位一轮
        # 进行：pickplace._take 先按原做法依次试搬运高度与降低的释放位，扩展族不占用原做法的规划时间。
        # 以上都不通过时，立起放入再试落入轮（pickplace.slot_place 的 drops / drop，2026-12-03）：同一组释放姿态族，为避开相邻格里的物体允许
        # 抬高到物体下端高出沿口，对准格中心竖直落入；排在最后，插入的释放姿态可行时不采用
        tiers = [(dict(wp, transit=True), ("carry", "high", "low", "slant"), wp.get("family_why")) for wp in wide_of()] + \
            ([(dict(place, wide=None, transit=True), ("high",), "原有释放姿态族、抬高的释放位")] if upright else [])
        drops_of = place.get("drops") if upright else None

        def all_tiers():
            yield from tiers
            for dp in (drops_of() if drops_of is not None else ()):   # 落入轮首次用到时才生成
                yield dict(dp, transit=True), ("carry", "high", "low", "slant"), dp.get("family_why")

        w_errs = []
        for pl_w, st_w, why_w in all_tiers():
            if deadline is not None and time.time() > deadline:
                w_errs.append("超出规划时间预算，其余扩展族未试")
                break
            # escape=[]：扩展的一轮不再加抬起段的过渡点重试（原有族的一轮已按需试过；限制规划耗时）
            r2 = carry_seq(svc, arm, c, R, h_g, dest, drop, obstacles, width=width, start=start, extent=extent, slot=slot, place=pl_w,
                           c_off=c_off, stages=st_w, deadline=deadline, body=None, escape=[])
            merge_counts(rejects, r2.get("rejects") or {})
            if not r2.get("err"):
                r2["family"] = why_w
                r2["place_used"] = pl_w                     # 所用的释放要求：_take 按它求松开宽度与落定结果（不是原有族的 slot_place）
                r2["release"] = f"{r2['release']}；扩展的释放姿态：{why_w}（原有释放姿态族 {tried} 种组合不通过）"
                r2["rejects"] = rejects
                return r2
            if r2.get("fail_seg") == "grasp":
                break
            w_errs.append(f"{why_w}：{str(r2['err'])[:240]}")
        if w_errs:
            out["err"] += "；扩展的释放姿态也不通过（" + "；".join(w_errs) + "）"
    if escape is None and segs_ and "lift" in segs_ and sync_moves(svc, arm):
        # 有组合因抓取位 → 抬起位一段不通过：先离开抓取位（竖直上移，再向外平移）再去抬起位，重试一遍（escape_options）
        esc_errs = []
        for esc_ in escape_options(svc, arm, c, h_g, R):
            if deadline is not None and time.time() > deadline:
                break
            r2 = carry_seq(svc, arm, c, R, h_g, dest, drop, obstacles, width=width, start=start, extent=extent, slot=slot, place=place,
                           c_off=c_off, stages=want, deadline=deadline, body=body, escape=esc_)
            if not r2.get("err"):
                return r2
            esc_errs.append(f"经{'、'.join(nm_ for nm_, _ in esc_)}：{str(r2['err'])[:160]}")
        if esc_errs:
            out["err"] += "；加过渡点重试也不通过（" + "；".join(esc_errs) + "）"
    if len(stages) > 1:
        out["err"] += (f"（搬运高度 {carry * 100:.1f} cm 之外另试降低的释放位 {len(hs)} 个高度" +
                       (f"（TCP {hs[0] * 100:.1f}~{hs[-1] * 100:.1f} cm）" if hs else "") +
                       ("" if not any(s_[0] == "slant" for s_ in stages) else f"、倾斜进入 {n_slant} 个候选") +
                       (f"、抬高的释放位 {len(hs_up)} 个高度（TCP {hs_up[0] * 100:.1f}~{hs_up[-1] * 100:.1f} cm）" if hs_up else "") + "）")
    if keep_why and keep_why not in out["err"]:
        out["err"] += keep_why
    return out


def reach_check(svc, arm: str, pose, pre_pose) -> bool:
    """选臂预检（grasp_reachable）对一个候选抓取位做的控制器侧检查（Service.check_target）：TCP 高度与工作空间按抓取位 pose 检查，
    单次位移上限（Limits.max_step，自当前位置起算）按预抓取位 pre_pose 检查。不通过时抛出 check_target 的异常。
    返回抓取位本身是否也在单次位移上限内（False：只有预抓取位在上限内，grasp_reachable 据此另做完整的预抓取位规划）。
    执行时机械臂从当前位置（home）先移到预抓取位、再下探到抓取位（plan_pregrasp 与 motion.checked_move 都按这两段检查单次位移），
    不会从 home 直接移到抓取位。2026-12-04 14:59 实机：右侧浅蓝眼镜盒（右臂基座前 62 cm）的抓取位距右臂 home 0.651~0.657 m，
    88 个候选全部按“单次位移超过上限 0.65 m”被拒绝，两臂都判为不可达、没有尝试抓取；其预抓取位距 home 约 0.61 m，用户手动把右臂
    摆到了该抓取位。"""
    try:
        svc.check_target(arm, pose, None)
        return True
    except Exception as e:  # noqa: BLE001
        if ik_fail_kind(e) != "step":
            raise
    svc.check_target(arm, pre_pose, None)          # check_target 先检查高度与工作空间，抓取位只在单次位移一项不通过
    return False


def grasp_reachable(svc, arm: str, t: dict, confirm: bool = True) -> tuple:
    """按粗定位判断 arm 能否抓到目标 t（make_target 的返回值），用于选臂。返回 (是否, 原因)。

    物体中心须在该臂的工作空间内，且顶部下抓的候选姿态（top_poses，与预抓取位规划相同的开合方向、倾角与朝向）中至少有
    一个抓取位存在逆解：先按“组、倾角由小到大”只求与当前关节角连续的解（通常前一两个候选即有解）；都没有时对首选开合方向的
    候选按缺省的随机起点重启再求一遍。高度不低于 SIDE_H 的物体，侧向抓取可达也算可达。
    这是规划的必要条件，不是充分条件：抓取位有逆解而预抓取位不可行的情形由 grasp_plannable（对所选的臂）在只规划阶段发现；
    路径不可行时规划阶段失败（PlanError），由任务层换另一条可达的臂重试（pickplace.retry_list）。此前的预检（coarse.reachable）检查“切向开合、夹爪竖直或朝基座倾斜 30°、TCP 在
    顶面上方 3 cm”两个固定位姿，与物体长边决定的开合方向无关。
    单次位移按预抓取位核对（reach_check）后，抓取位本身超出上限、只有预抓取位在上限内的候选（远处的物体）有逆解时，另以完整的
    预抓取位规划（grasp_plannable，与只规划阶段的预检相同）判定：这类目标的抓取位逆解常为执行时不采用的构型（翻转、贴限位等）。
    2026-12-04 离线回归：只核对必要条件时，物体距右臂 home 0.71 m 的场景判右臂可达，左臂失败后换右臂再规划一次，各候选都不可行，
    规划时间预算多用约 24 s；眼镜盒（抓取位只超出上限数毫米）的完整规划可行，仍判为可达。
    confirm=False：这类目标不在此处做完整规划，判为可达并在 t 中标记 "reach_unconfirmed"，由调用方在实际使用该臂之前确认
    （pickplace.run 的 confirm_arms 对选中的臂、换臂重试前对新的臂）。离线回归中该完整规划每次中位 0.53 s、最长 0.94 s（33 次），
    几乎都发生在离物体较远、不会被选中的那条臂上。"""
    cal, n, lim = svc.calib, svc.calib.table_n[arm], svc.lim
    foot = np.asarray(t["foot"], float)
    yr = lim.y_range_left if arm == "left" else lim.y_range_right
    if not (lim.x_range[0] <= foot[0] <= lim.x_range[1] and yr[0] <= foot[1] <= yr[1]):
        return False, f"物体中心 {np.round(foot[:2], 3).tolist()} 在工作空间 x∈{tuple(lim.x_range)} y∈{tuple(yr)} 之外"
    r = coarse_estimate(t)
    q_now = np.asarray(svc.arm(arm).get_joints(), float)[:7]
    cands = sorted([x for x in top_poses(svc, arm, foot, r) if tip_overlap(r, grasp_height(r, x[3], n))[0]],     # 与 _top_options 相同的指尖重叠要求
                   key=lambda x: (x[0], abs(x[1])))
    cats: dict = {}                                         # 候选序号 → 不可行的原因类别（ik_fail_kind；最后一遍求解）
    step_min = np.inf
    relaxed = False                                         # 有候选只在“单次位移按预抓取位核对”下有逆解（抓取位本身超出上限）
    for quick in (True, False):
        for i_c, (gi, _, _, Rk) in enumerate(cands):
            if not quick and gi > 0:
                break
            pose = cal.flange_for_R(arm, foot + grasp_height(r, Rk, n) * n, Rk)
            # 预抓取位：plan_pregrasp 可用的最高余量（PREGRASP_CLEARS 的最大值）。本函数是必要条件，取单次位移最小的一个
            pre = cal.flange_for_R(arm, foot + (float(r["height_upper"]) + max(PREGRASP_CLEARS)) * n, Rk)
            try:
                strict = reach_check(svc, arm, pose, pre)
                _plan_from(svc, arm, pose, q_now, quick)
            except Exception as e:  # noqa: BLE001
                cats[i_c] = ik_fail_kind(e)
                if cats[i_c] == "step":
                    step_min = min(step_min, float(np.linalg.norm(cal.tcp_of(arm, pre) - cal.tcp_of(arm, svc.arm(arm).get_pose()))))
                continue
            if strict:
                return True, ""
            relaxed = True
        if relaxed:
            break                                           # 不再按随机重启求解：由下面完整的预抓取位规划判定
    if float(t["h0"]) >= SIDE_H and plan_side(svc, arm, foot, r) is not None:
        return True, ""
    if relaxed:
        if not confirm:
            t["reach_unconfirmed"] = True
            return True, ""
        ok, why_p = grasp_plannable(svc, arm, t)
        if ok:
            return True, ""
        return False, (f"抓取位距当前位置超出单次位移上限 {float(lim.max_step):.2f} m、预抓取位在上限内，"
                       f"但完整的预抓取位规划不可行（{why_p}）")
    # 如实区分原因：单次位移上限（Limits.max_step，自当前位置起算，按预抓取位检查，见 reach_check）、工作空间、桌面、避障与运动学
    # 无解。2026-12-01 前一律报为“各接近姿态的抓取位都没有逆解”
    st: dict = {}
    for cat in cats.values():
        count_into(st, cat)
    why = reject_text(st) or "没有候选"
    if st.get("step"):
        why += f"（这些候选的预抓取位单次位移至少 {step_min:.2f} m，上限 {float(svc.lim.max_step):.2f} m，自当前位置起算）"
    return False, f"各接近姿态的抓取位都不可行（{len(cats)} 个候选：{why}）"


def grasp_plannable(svc, arm: str, t: dict) -> tuple:
    """只规划阶段对所选的臂做的预检：按粗定位，顶部下抓的预抓取位规划是否有结果。返回 (是否, 原因)。

    与执行时用同一个函数（plan_pregrasp，不计相邻物体），即同一份姿态候选（top_poses）与同一组判据：抓取位与预抓取位都有逆解、
    预抓取位的解不是翻转构型（flipped）、各关节不贴限位（near_limit）、两者的解在同一分支（BRANCH_DQ）、矮物体的指尖与侧面
    重叠足够（tip_overlap）。物体中心不可行时再试沿长边偏离中心的抓取点（grip_offsets，只取与当前关节角连续的解：与 plan_approach
    在中心没有可用逆解时的做法相同），有一个可行即通过。高度不低于 SIDE_MIN_H 的物体（捏取除外），侧向抓取的预抓取位
    可达也算通过（与执行时自动方式下的取舍相同）。
    与执行时的差别只有两处，都偏向“通过”一侧之外的耗时控制：按缺省重启筛选的第二遍只取首选开合方向（plan_pregrasp 的 precheck）；
    不检查路径与相邻物体（路径不可行时规划阶段失败，由任务层换臂重试，pickplace.retry_list）。
    grasp_reachable 只要求“某个候选的抓取位有逆解”，不看预抓取位、翻转构型与腕部限位：2026-11-20 灰色眼镜盒（右臂基座前 49 cm，
    开合方向须为 164°）在只规划阶段判为右臂可达，执行时各候选都被上述判据拒绝（该位置非翻转、腕部不贴限位的解只在开合方向
    195°~315° 之间），失败后占用约 80 s。本函数在不可达时较慢（一件细长物体约 10 s：每个候选试完全部随机起点），因此 pickplace.run
    只对 grasp_reachable 通过、且被选中的臂调用。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    foot = np.asarray(t["foot"], float)
    r = coarse_estimate(t)
    ax = _hz(r["axis"], n)
    c_perp = np.cross(n, ax)
    psi_perp = float(np.arctan2(c_perp[1], c_perp[0]))
    if plan_pregrasp(svc, arm, foot, r, obstacles=[], precheck=True) is not None:
        return True, ""
    why_c = list(getattr(svc, "_top_why", []))[:3]
    for off in grip_offsets(r):
        if plan_pregrasp(svc, arm, foot + off * ax, r, psi0=psi_perp, obstacles=[], obj_c=foot, quick_only=True) is not None:
            return True, ""
    if SIDE_AUTO and not r.get("pinch") and float(t["h0"]) >= SIDE_MIN_H and plan_side(svc, arm, foot, r) is not None:
        return True, ""                                     # 与 _plan_approach 相同：自动方式下高度不低于 SIDE_MIN_H 的物体另试侧向抓取
    return False, ("顶部下抓的各候选姿态在物体中心与沿长边偏离中心的抓取点上都不可行（与规划相同的判据：抓取位与预抓取位的逆解、"
                   "翻转构型、腕部限位、指尖重叠）" + (f"；物体中心：{'；'.join(why_c)}" if why_c else ""))
