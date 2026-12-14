"""运动安全层：夹爪的碰撞模型、关节插补路径的检查、经过检查的运动下发。

    grip_points / grip_hit      夹爪（两指、本体、腕部相机）的采样点模型，与已登记物体（占地 + 高度上界）的干涉判定
    hang_points                 被夹持物体的悬挂段（法兰系中随夹爪转动的向量）在某一位姿下的采样点
    body_points / held_body     被夹持物体的外形（长方体 / 圆柱）表面的采样点；body_pens：外形进入已登记物体范围的深度
    path_metrics                关节插补路径的指标与判定（偏离直线、向下凹陷、经过已登记物体）
    checked_move / go_home      规划 → 检查 → 下发（需要绕开立柱 / 另一臂 / 远处物体时由 robot_utils 规划路点）
    line_path / move_line       TCP 沿直线的规划与运动（robot_utils plan_l / move_path 连续执行）：托盘的下放与退回
    scene_boxes                把已登记物体转成 robot_utils 按次传入的障碍物盒子
    set_grip                    夹爪开合并记录指令

本模块不涉及感知与任务。"""

from __future__ import annotations

import contextlib
import inspect
import logging
import threading
import time
from typing import Optional

import numpy as np

import grasp_geom as gg
import hull as hl


TIMEOUT = 30.0

PATH_DEV = 0.03                    # 关节插补路径上 TCP 偏离“起点 → 终点”直线的上限 m（另加 0.25 × 直线长度）
PATH_DIP = 0.02                    # 路径上的 TCP 不得低于两端中较低者该值以上 m
PATH_SAMPLES = 12

SHORT_SEG = 0.12                   # 短于该长度的段（下降、推进、末段修正）要求走直线 m；更长的段只检查凹陷与已登记物体
ROTATE_SEG_L = 0.03                # 原地旋转段：TCP 的直线位移不超过该值 m，且法兰姿态转过 ROTATE_SEG_ANG 以上（末段修正的旋转夹爪、换抓取姿态）。
ROTATE_SEG_ANG = np.radians(15.0)  # 这类段不套用“TCP 偏离直线”的判据（rotate_segment）：关节插补转腕时 TCP 必然摆动数厘米，而“偏离直线”防的是
#                                    下探 / 推进时夹爪从侧面扫到目标；原地旋转发生在预抓取高度，只检查夹爪（采样点模型）与已登记物体的间距、向下
#                                    凹陷（PATH_DIP，目标在夹爪正下方）与整臂的安全距离（robot_utils）。2026-11-16 ~ 20 实机：final_rotate 被拒绝
#                                    80 次，其中 67 次只因偏离（没有经过任何物体）、53 次直线长度不足 1 cm；3 次因此整件失败
# 竖直方向的余量链（夹爪 / 被夹持物体越过已登记物体）。各层只在这里定义一次，其余常量由它们派生：
#   登记一侧  TOP_MARGIN 1 cm：登记的高度上界 = 高度估计的上界（桌面物体：plan 的 height_cm 上限；放入格内的物体：落定模型的顶端）+ TOP_MARGIN，
#             覆盖高度估计的误差。只加这一次（target.make_target 的 h_obs、pickplace 登记已放入物体时都引用本常量）
#   检查一侧  OBS_MARGIN 2 cm（路径中段）/ NEAR_MARGIN 5 mm（距路径两端 SHORT_SEG / 2 以内）：采样点与登记范围的间距，覆盖头部—臂的配准误差
#             （约 3~8 mm）与关节插补路径相对规划的偏差
#   采样点的竖直半径（手指 FINGER_RV 5 mm、本体 BODY_R 15 mm、相机 CAM_R 25 mm）是夹爪外形的几何量（采样点在外形内侧该距离处），不是余量
#   派生  poses.CARRY_CLEAR = OBS_MARGIN + PATH_DIP + NEAR_MARGIN = 4.5 cm（搬运时物体底部高出容器 / 走廊内物体：中段间距 + 关节插补允许的下凹 + 5 mm）；
#         poses.REL_CLEAR = OBS_MARGIN + NEAR_MARGIN = 2.5 cm（降低的释放位）
#   合计：路径中段夹爪 / 被夹持物体的最低点高出高度估计的上界 TOP_MARGIN + OBS_MARGIN = 3 cm，端点附近 1.5 cm。数值与此前相同
#   （此前 1 cm 在两处各写一次、4.5 / 2.5 cm 各自给出），只统一了定义
TOP_MARGIN = 0.01                  # 登记为障碍物的高度上界在高度估计上界之上另加的余量 m（见上）
OBS_MARGIN = 0.02                  # 路径与已登记物体（占地 + 高度上界）之间要求的最小间距 m
SCENE_MARGIN = 0.01                # 交给 robot_utils 的远处物体盒子（整条臂的检查）要求的最小间距 m。盒子本身已偏大：占地取头部掩码
#                                    （斜视时被拉长），高度取模型上限 + 1 cm。2026-11-16 螺丝刀：右臂抓取构型距湿巾包的盒子 17~19 mm，
#                                    按 20 mm 拒绝，而现场两者间隔很大
SWEEP_H = 0.15                     # 长段：TCP 低于该高度（相对桌面）的部分偏离直线不得超过 SWEEP_DEV + 0.25 × 直线长度 m
SWEEP_DEV = 0.10                   # （桌面上可能有未登记的物体；高处的绕行不受限）m

# 夹爪的碰撞模型（法兰系：接近方向 a = 第 1 列，b = 第 2 列，开合方向 c = 第 3 列；TCP 在指尖最下沿）。
# 2026-11-12 右臂抓取篓子旁的积木时，完全张开（10 cm）的手指扫到篓子壁，而当时的路径检查只检查 TCP。
FINGER_T = 0.007                   # 单指厚度（沿开合方向）m（2026-11-13 用户实测）
FINGER_W = 0.02                    # 单指宽度（沿 b 方向）m（估计值，未实测）
FINGER_R = 0.5 * FINGER_T + 0.001  # 手指采样点的水平半径 m：每个截面沿 b 方向取 3 点，包络为 (FINGER_T + 2 mm) × (FINGER_W + 2 mm)
FINGER_RV = 0.005                  # 手指采样点在竖直方向的余量 m（TCP 已标定在指尖最下沿，夹爪倾斜时手指下沿略低于 TCP）
FINGER_LEN = 0.075                 # 手指从指尖到夹爪最深处（本体前端面）的长度 m（2026-11-13 用户实测）
BODY_BACK = 0.09                   # 夹爪本体沿接近方向的长度 m（从手指根部向法兰）
BODY_HALF = 0.06                   # 夹爪本体沿开合方向的半宽 m（2026-11-12 由腕部图像中本体轮廓反算：指根处约 ±5.2 cm（左）、−5.9 ~ +4.2 cm（右））
BODY_DEPTH = 0.03                  # 夹爪本体沿 b 方向的半宽 m（估计值，未实测）
BODY_R = 0.015                     # 夹爪本体采样点的半径 m；采样点在包络内侧 BODY_R 处，包络即 BODY_HALF × BODY_DEPTH
CAM_R = 0.025                      # 腕部相机外壳按球近似的半径 m（光心由标定给出，在 TCP 后方约 11 cm、b 方向 −6.5 cm）
GRIP_CLOSED_W = 0.01               # 运输与接近途中的夹爪开度 m（与 home 位姿的开度相同）
OPEN_NEAR = 0.06                   # TCP 距预抓取位不超过该值时张开到下探宽度 m
NEAR_MARGIN = 0.005                # 距路径两端 SHORT_SEG / 2 以内（物体附近）夹爪与相邻物体之间要求的间距 m（头部与腕部之间的配准误差）


SYNC_MOVES = True                  # 等待到位的关节运动（下探、抬起、搬运各段、立起的关节运动、放回抓取位、松开后的后退、预抓取高度上的换姿态 / 平移）按同步的
#                                    关节空间直线执行：robot_utils Arm.move_path(continuous=True)，主机插值、100 Hz 流式下发，各关节同时到达；路径检查
#                                    按同一条直线取样（traj_samples 的 sync）。控制器的 move_j 各关节以相同角速度各自运动、先到先停，TCP 途中偏离两端
#                                    之间的直线并下沉：2026-11-21 离线基准（tray7 的 7 个格 × 两条臂 × 7 类物体 × 抓取位置，352 例）中，33.7 cm 的
#                                    搬运段关节最大变化 51° 时 TCP 低于两端 10.6 cm；按 move_j 的轨迹检查时放置位求解 321 / 352，其中除水瓶（首选的
#                                    竖直抓取姿态在托盘上方不可达）以外 309 / 328，不通过的都是抬起 / 搬运 / 立起各段偏离、下沉或经过托盘；按同步直线
#                                    检查时 340 / 352，除水瓶以外 328 / 328，规划耗时由 336 s 降到 196 s。10 cm 的下探段关节最大变化 15° 时，
#                                    move_j 的轨迹使指尖比终点低约 3 mm（回放 2026-11-19 第三轮，桌面下限 FLOOR_TOL 拒绝）。
#                                    流式下发的实机依据：2026-11-18 rb 左臂 7 关节同步时指尖横向偏差 0.9~3.2 mm（robot_utils README「流式运动」），
#                                    托盘的下放 / 退回 / 立起转腕已用同一执行器。robot_utils 不支持 continuous 的版本、测试用的假臂仍按 move_j（sync_moves）。
#                                    不等待到位的运动（闭环接近：途中不断更新目标）与回 home 不变：流式运动每次起步前先停稳，不能途中改目标


class PathError(RuntimeError):
    """关节插补路径偏离直线过多、向下凹陷，或夹爪经过已登记物体。"""


_GRIP_PTS: dict = {}


def grip_points(cal, arm: str, pose6, width: float) -> tuple:
    """夹爪碰撞模型的采样点（基座系）、各点的水平半径与竖直余量。第 0 个点为 TCP（半径 0），其后为两指（指尖到根部 4 个截面 ×
    沿 b 方向 3 点）、夹爪本体（3 个截面 × 开合方向 5 点 × b 方向 2 点）、腕部相机光心。width 为两指内侧面的间距 m。
    各点所属部位见 _part。"""
    t = np.asarray(cal.tcp[arm], float)
    key = (arm, round(float(width), 3), tuple(np.round(t, 6)), tuple(np.round(np.asarray(cal.T_flange_cam[arm], float)[:3, 3], 6)))
    if key not in _GRIP_PTS:
        P, r, rv = [t], [0.0], [0.0]
        for s in np.linspace(0.0, FINGER_LEN, 4):
            for sg in (1.0, -1.0):
                for kb in (-1.0, 0.0, 1.0):
                    P.append(t + np.array([-s, kb * (0.5 * FINGER_W - 0.5 * FINGER_T), sg * (0.5 * key[1] + 0.5 * FINGER_T)]))
                    r.append(FINGER_R)
                    rv.append(FINGER_RV)
        for s in (FINGER_LEN, FINGER_LEN + 0.5 * BODY_BACK, FINGER_LEN + BODY_BACK):
            for kc in np.linspace(-1.0, 1.0, 5):
                for kb in (-1.0, 1.0):
                    P.append(t + np.array([-s, kb * (BODY_DEPTH - BODY_R), kc * (BODY_HALF - BODY_R)]))
                    r.append(BODY_R)
                    rv.append(BODY_R)
        P.append(np.asarray(cal.T_flange_cam[arm], float)[:3, 3])
        r.append(CAM_R)
        rv.append(CAM_R)
        _GRIP_PTS[key] = (np.array(P), np.array(r), np.array(rv))
    Pf, rad, rv = _GRIP_PTS[key]
    T = gg.pose_to_T(pose6)
    return Pf @ T[:3, :3].T + T[:3, 3], rad, rv


def _hz(v, n) -> np.ndarray:
    v = np.asarray(v, float) - (np.asarray(v, float) @ n) * n
    return v / np.linalg.norm(v)


def obs_dist(o: dict, p, n) -> float:
    """点 p 到已登记物体占地（矩形：foot、axis、length、width；圆：foot、radius）的水平距离 m，在占地内为 0。"""
    d = np.asarray(p, float) - np.asarray(o["foot"], float)
    d = d - (d @ n) * n
    if o.get("axis") is not None:
        ax = _hz(o["axis"], n)
        dx = max(abs(float(d @ ax)) - 0.5 * float(o["length"]), 0.0)
        dy = max(abs(float(d @ np.cross(n, ax))) - 0.5 * float(o["width"]), 0.0)
        return float(np.hypot(dx, dy))
    return max(float(np.linalg.norm(d)) - float(o["radius"]), 0.0)


def _part(i: int) -> str:
    """grip_points 中第 i 个采样点所属的部位（TCP 1 个、手指 24 个、本体 30 个、相机 1 个）；其后追加的点为被夹持物体的悬挂段（hang_points）。"""
    return "TCP" if i == 0 else ("手指" if i <= 24 else ("夹爪本体" if i <= 54 else ("腕部相机" if i == 55 else "被夹持物体")))


GRIP_N_PTS = 56                    # grip_points 的采样点数（见 _part）
FINGER_PTS = slice(1, 25)          # grip_points 中手指的采样点
HANG_STEP = 0.02                   # 被夹持物体悬挂段的采样间隔 m


def held_parts(below) -> tuple:
    """路径检查中被夹持物体的描述 below → (悬挂段, 外形采样点)。below 的三种形式：数值（物体底部在 TCP 正下方该距离处）；向量 (3,) / (m, 3)
    （法兰系中的悬挂段，见 hang_points）；字典 {"hang": 悬挂段向量或 None, "body": 外形表面的采样点 (k, 3)（法兰系、相对 TCP，body_points）}。"""
    if isinstance(below, dict):
        return below.get("hang"), below.get("body")
    return below, None


def hang_points(cal, arm: str, pose6, below) -> tuple:
    """被夹持物体在法兰位姿 pose6 时的悬挂段：(采样点 (k, 3)（基座系）或 None, 物体最低点在 TCP 下方的深度 m)。

    below 为数值时是原来的约定：物体底部在 TCP 正下方 below 处，返回 (None, below)，由 _hits 只检查 TCP 正下方的一点。
    below 为向量 (3,) 或 (m, 3) 时是法兰系中从 TCP 指向被夹持物体各端的向量（随夹爪转动，见 pickplace.slot_place 的 "hang"）：
    每段从 TCP 起每 HANG_STEP 取一点（含端点）。夹爪倾斜时物体随之倾斜，底部不在 TCP 正下方：2026-11-18 水瓶（TCP 到瓶底
    15.5 cm）释放时偏离竖直 33°，瓶底水平偏离 TCP 8.3 cm，按“TCP 正下方一点”检查时下放段照常通过，瓶底没有进入格。
    below 为字典（held_parts）时悬挂段取其 "hang"，深度另计入外形采样点（"body"）的最低点；外形采样点本身由 held_body 给出。"""
    hang, body = held_parts(below)
    if body is None and (hang is None or np.ndim(hang) == 0):
        return None, float(hang or 0.0)
    n = np.asarray(cal.table_n[arm], float)
    T = gg.pose_to_T(pose6)
    t = T[:3, :3] @ np.asarray(cal.tcp[arm], float) + T[:3, 3]
    pts, deep = [], 0.0
    if hang is not None and np.ndim(hang) > 0:
        W = np.atleast_2d(np.asarray(hang, float)) @ T[:3, :3].T
        pts = [t + s * w for w in W for s in np.linspace(0.0, 1.0, max(1, int(np.ceil(np.linalg.norm(w) / HANG_STEP))) + 1)[1:]]
        deep = max(deep, float(np.max(-(W @ n))))
    if body is not None:
        deep = max(deep, float(np.max(-((np.asarray(body, float) @ T[:3, :3].T) @ n))))
    return np.array(pts).reshape(-1, 3), deep


BODY_STEP = 0.025                  # 被夹持物体外形表面的采样间隔 m
BODY_PEN_TOL = 0.002               # 被夹持物体的外形进入已登记物体范围的深度比路径起点处增加不超过该值时不算经过 m（与独立判定的碰撞容差、
#                                    pickplace.FINGER_TOUCH 相同）
FLOOR_TOL = 0.002                  # 路径上夹爪与被夹持物体的最低点低于“路径两端的最低点与桌面三者中最低者”不超过该值 m（同上）


def body_points(size, axes, centre, round_body: bool = False) -> np.ndarray:
    """被夹持物体外形表面的采样点 (k, 3)（法兰系、相对 TCP）。外形为长方体：size 为沿自身三个轴的尺寸 m，axes 的各列为这三个轴在法兰系中的
    方向，centre 为外形中心相对 TCP 的位置（法兰系）；round_body 时为圆柱：轴线沿第 3 个轴，直径取前两个尺寸中较大者（与 settle.settle 的外形
    约定相同，pickplace.slot_place / held_shape 给出）。各面按不超过 BODY_STEP 的间隔取网格（含棱与角点）。
    路径检查此前只按悬挂段（TCP → 物体各端的连线）取样：物体的宽度与两端的角点不在其中，夹爪在途中转动时物体的两端扫到相邻物体、
    倾斜时角点低于悬挂段的末端都不被发现（2026-11-20 回放：抬起时被夹持的细长遥控器进入相邻的电视遥控器 7.7 mm、进入桌面 9.6 mm）。"""
    size, A, c = np.asarray(size, float), np.asarray(axes, float), np.asarray(centre, float)
    grid = lambda L: np.linspace(-0.5 * L, 0.5 * L, max(2, int(np.ceil(L / BODY_STEP)) + 1))  # noqa: E731
    pts = []
    if round_body:
        dia, H = float(max(size[0], size[1])), float(size[2])
        k = max(8, int(np.ceil(np.pi * dia / BODY_STEP)))
        ring = [0.5 * dia * (np.cos(a) * A[:, 0] + np.sin(a) * A[:, 1]) for a in np.linspace(0.0, 2 * np.pi, k, endpoint=False)]
        for z in grid(H):
            pts += [c + z * A[:, 2] + r_ for r_ in ring]
        pts += [c + sg * 0.5 * H * A[:, 2] for sg in (-1.0, 1.0)]
    else:
        for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            for sg in (-1.0, 1.0):
                pts += [c + u * A[:, i] + v * A[:, j] + sg * 0.5 * size[k] * A[:, k] for u in grid(size[i]) for v in grid(size[j])]
    return np.unique(np.round(np.array(pts), 5), axis=0)


def held_body(cal, arm: str, pose6, below) -> Optional[np.ndarray]:
    """被夹持物体外形的采样点（held_parts 的 "body"）在法兰位姿 pose6 时的位置 (k, 3)（基座系）；below 不含外形时返回 None。"""
    body = held_parts(below)[1]
    if body is None:
        return None
    T = gg.pose_to_T(pose6)
    return (np.asarray(body, float) + np.asarray(cal.tcp[arm], float)) @ T[:3, :3].T + T[:3, 3]


def body_pens(cal, arm: str, B, obstacles, margin: float) -> dict:
    """被夹持物体外形的采样点 B（基座系）进入各已登记物体范围（占地向外 margin、高度上界以上 margin 以内）的最大深度 m：{名称: 深度}，
    只含深度大于 0 者。深度取水平方向（到范围侧面的距离）与竖直方向（到范围顶面的距离）中较小者：贴着相邻物体竖直抬起时深度不增加，
    途中朝它摆动、或从上方降到它的范围内时增加。路径检查按“深度比路径起点处增加超过 BODY_PEN_TOL”判定经过（path_metrics / _line_plan）：
    起点处已有的接近（物体原本就挨着相邻物体）是场景给定的，不是这段运动造成的。
    o["body"] 为 False 的障碍物不参与：放置位自身的格壁（dest.slot_walls），物体进入格时与格壁的关系由 pickplace.slot_place 的落定模型按
    每侧余量判定，这里再按路径检查的间距比较会把余量小于间距的放入全部拒绝。"""
    n = np.asarray(cal.table_n[arm], float)
    B = np.asarray(B, float)
    h = (B - np.asarray(cal.table_p[arm], float)) @ n
    out: dict = {}
    for o in obstacles or ():
        if o.get("body") is False:
            continue
        v = float(o["h_up"]) + margin - h
        low = v > 0
        if not low.any():
            continue
        d = B[low] - np.asarray(o["foot"], float)
        d = d - np.outer(d @ n, n)
        if o.get("axis") is not None:
            ax = _hz(o["axis"], n)
            hd = np.minimum(0.5 * float(o["length"]) + margin - np.abs(d @ ax), 0.5 * float(o["width"]) + margin - np.abs(d @ np.cross(n, ax)))
        else:
            hd = float(o["radius"]) + margin - np.linalg.norm(d, axis=1)
        pen = float(np.max(np.minimum(hd, v[low])))
        if pen > 0:
            out[o["name"]] = max(out.get(o["name"], 0.0), pen)
    return out


def body_hit(pens: dict, pens0: dict) -> Optional[str]:
    """外形进入深度 pens（body_pens）相对路径起点处 pens0 增加超过 BODY_PEN_TOL 的已登记物体：返回“名称（被夹持物体）”或 None。"""
    for name, p in pens.items():
        if p > pens0.get(name, 0.0) + BODY_PEN_TOL:
            return f"{name}（被夹持物体）"
    return None


def lowest_h(cal, arm: str, P, rv, tcp_h: float, deep: float) -> float:
    """夹爪采样点 P（竖直余量 rv，grip_points）与被夹持物体（TCP 高 tcp_h、最低点在 TCP 下方 deep）的最低点相对桌面的高度 m。"""
    h = (np.asarray(P, float) - np.asarray(cal.table_p[arm], float)) @ np.asarray(cal.table_n[arm], float) - np.asarray(rv, float)
    return float(min(float(h.min()), float(tcp_h) - float(deep)))


SCENE_NEAR = 0.10                  # 占地距路径起点或终点的 TCP 不足该水平距离的物体不交给 robot_utils：物体附近由 path_metrics 的
#                                    夹爪点模型检查（间距 NEAR_MARGIN）；robot_utils 的夹爪凸包较粗，会拒绝紧挨相邻物体的抓取位姿


def scene_boxes(svc, arm: str, ends, obstacles=None, margin: float = SCENE_MARGIN) -> list:
    """把已登记物体（缺省 svc.path_obstacles）转成 robot_utils 按次传入的盒子（该臂基座系）：占地矩形（没有长边方向时取外接
    正方形）× 桌面到高度上界。robot_utils 用整条臂的碰撞模型检查这些盒子并据此规划绕行路径，调用结束即丢弃，不保存。
    ends：路径起点与终点的 TCP；占地距其中任一点不足 SCENE_NEAR 的物体不包含（见 SCENE_NEAR）。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    obstacles = getattr(svc, "path_obstacles", None) if obstacles is None else obstacles
    out = []
    for k, o in enumerate(obstacles or ()):
        if any(obs_dist(o, p, n) < SCENE_NEAR for p in ends):
            continue
        h = max(float(o["h_up"]), 0.005)
        if o.get("axis") is not None:
            ax, lx, ly = _hz(o["axis"], n), float(o["length"]), float(o["width"])
        else:
            ax, lx, ly = hl._horizontal_basis(n)[0], 2.0 * float(o["radius"]), 2.0 * float(o["radius"])
        foot = np.asarray(o["foot"], float)
        foot = foot - cal.height_of(arm, foot) * n
        R = np.column_stack([ax, np.cross(n, ax), n])
        out.append({"name": str(o.get("name", f"物体{k}")), "box": [lx, ly, h], "xyz": (foot + 0.5 * h * n).tolist(),
                    "rpy": gg.R_to_rpy(R).tolist(), "margin": float(margin)})
    return out


RU_DIRECT = True                   # 规划阶段对夹持搬运各段另做 robot_utils 的直接路径检查（ru_direct_reason；poses.check_chain）


_PLAN_OTHER = threading.local()     # 本线程规划时另一臂按固定构型处理（plan_other_arm）：.other = (规划臂, 另一臂的 7 个关节角) 或 None


@contextlib.contextmanager
def plan_other_arm(svc, arm: str, q_other):
    """本线程中 arm 臂的规划按另一臂静止在 q_other（7 个关节角）检查：robot_utils 的规划上下文（逆解对候选解的检查、plan_l 等），以及
    ru_direct_reason 的直接路径检查。用于换臂时的预先规划（pickplace.run 的 start_pre）：另一臂此刻正在搬运，换臂之后它在 home。
    robot_utils 不提供规划上下文时只影响 ru_direct_reason。"""
    a = svc.arm(arm)
    q_other = np.asarray(q_other, float)[:7]
    prev = getattr(_PLAN_OTHER, "other", None)
    _PLAN_OTHER.other = (arm, q_other)
    try:
        if hasattr(a, "_planning"):
            with a._planning(q_other):
                yield
        else:
            yield
    finally:
        _PLAN_OTHER.other = prev


def ru_direct_reason(svc, arm: str, q0, q1, obstacles=None, sync: bool = False) -> Optional[str]:
    """robot_utils 对关节构型 q0 → q1 直接路径的检查：整条臂（含夹爪、腕部相机）与立柱 / 相机外壳 / 另一臂的安全距离，以及与远处已登记
    物体的盒子（scene_boxes，与执行时相同的取舍）的距离。与执行时 checked_move 调用 plan_joint_path 判断“直接路径是否可行”的检查相同：
    不通过时执行端改走 robot_utils 随机规划的绕行路径，绕行路径事先不可预知，常被 path_metrics 拒绝（2026-11-24 实机任务 220418：
    细长遥控器夹起后抬起段直接路径不满足安全距离，绕行路径第 1 段使腕部相机经过托盘，放回松开）。规划阶段 path_metrics 只检查夹爪附近的
    采样点，不含这些几何。通过、未启用 collision 或 robot_utils 不提供该检查时返回 None，否则返回原因文本。
    sync=True（该段按同步的关节空间直线流式执行，sync_moves）：另做流式下发前的复查（robot_utils _checked_points 的避障部分：关节空间直线按
    其检查步长取样，collision.check_samples，直线运动的安全距离）。执行时两项检查都要通过：前者决定是否绕行，后者不通过时不下发
    （2026-11-25 回放任务 220418：灰色眼镜盒夹起后搬运段流式复查距 head_camera 30 mm 不通过，放回松开）。"""
    a = svc.arm(arm)
    world = getattr(a, "_collision", None)
    if world is None or not hasattr(world, "check_path") or not hasattr(a, "_planning"):
        return None
    cal = svc.calib
    q0, q1 = np.asarray(q0, float)[:7], np.asarray(q1, float)[:7]
    f0, f1 = a.fk_pose(q0), a.fk_pose(q1)
    if f0 is None or f1 is None:
        return None
    boxes = scene_boxes(svc, arm, [cal.tcp_of(arm, f0), cal.tcp_of(arm, f1)], obstacles)
    scene = a._scene(boxes, None) if boxes and hasattr(a, "_scene") else None
    fixed = getattr(_PLAN_OTHER, "other", None)             # 换臂时的预先规划：另一臂按其换臂后的构型（plan_other_arm）
    with a._planning(fixed[1] if fixed is not None and fixed[0] == arm else "live"):
        r = world.check_path(a.side, [q0, q1], scene)
        if r is None and sync and hasattr(world, "check_samples") and hasattr(a, "_check_step"):
            try:
                from robot_utils.motion.trajectory import check_samples as _ru_samples, split_segments as _ru_split
                checks, _ = _ru_samples(_ru_split(np.vstack([q0, q1])), a._check_step())
            except Exception:  # noqa: BLE001
                checks = None
            if checks is not None and len(checks):
                r = world.check_samples(a.side, checks, scene)
                if r is not None:
                    r = f"流式下发前复查：{r}"
    return None if r is None else str(r)


def _hits(cal, arm: str, P, rad, obstacles, margin: float = OBS_MARGIN, below: float = 0.0, rv=None, detail: bool = False,
          hang=None) -> Optional[str]:
    """采样点 P（各点水平半径 rad、竖直余量 rv（缺省同 rad）；第 0 个点为 TCP，其下方 below 处为被夹持物体的底部）
    是否进入已登记物体的范围：占地（圆或矩形）向外 margin + 半径、高度上界以上 margin + 竖直余量以内。返回物体名称或 None；
    detail=True 时在名称后注明部位（P 为 grip_points 的采样点时）。hang：被夹持物体悬挂段的采样点（hang_points，基座系；
    给出时 below 取 0），按半径 0 的点检查，部位记为“被夹持物体”。
    软物体（o["soft"]，由模型在物体清单中标注，如纸巾包、毛绒玩具、布料）：P 为 grip_points 的采样点时不检查手指，允许手指压在
    其上或挤入其中；TCP（被夹持物体的底部）、悬挂段、夹爪本体与腕部相机仍须避开。"""
    n = cal.table_n[arm]
    P = np.asarray(P, float)
    rad = np.asarray(rad, float)
    rv = rad if rv is None else np.asarray(rv, float)
    grip = len(P) == GRIP_N_PTS
    if hang is not None and len(hang):
        k_ = len(hang)
        P, rad, rv = np.vstack([P, np.asarray(hang, float)]), np.append(rad, np.zeros(k_)), np.append(rv, np.zeros(k_))
    h = (P - np.asarray(cal.table_p[arm], float)) @ n - rv
    h[0] -= below
    for o in obstacles or ():
        low = h < float(o["h_up"]) + margin
        if o.get("soft") and grip:
            low[FINGER_PTS] = False
        if not low.any():
            continue
        d = P[low] - np.asarray(o["foot"], float)
        d = d - np.outer(d @ n, n)
        rr = rad[low] + margin
        if o.get("axis") is not None:                       # 矩形
            ax = _hz(o["axis"], n)
            hit = (np.abs(d @ ax) < 0.5 * float(o["length"]) + rr) & (np.abs(d @ np.cross(n, ax)) < 0.5 * float(o["width"]) + rr)
        else:
            hit = np.linalg.norm(d, axis=1) < float(o["radius"]) + rr
        if hit.any():
            if not detail:
                return o["name"]
            idx = np.nonzero(low)[0][hit]
            return f"{o['name']}（{'、'.join(dict.fromkeys(_part(int(i)) for i in idx))}）"
    return None


def grip_hit(svc, arm: str, pose6, width: float, obstacles, margin: float = 0.0, detail: bool = False) -> Optional[str]:
    """法兰位姿 pose6、两指间距 width 时夹爪（两指、本体、相机）是否进入已登记物体的范围。返回物体名称（detail 时注明部位）或 None。"""
    P, rad, rv = grip_points(svc.calib, arm, pose6, width)
    return _hits(svc.calib, arm, P, rad, obstacles, margin, rv=rv, detail=detail)


def _width_at(width, s: float, d_end: float) -> float:
    return float(width(s, d_end)) if callable(width) else float(width)


def wsched(w_far: float, w_near: Optional[float] = None, w_start: Optional[float] = None, near: float = OPEN_NEAR + 0.01):
    """路径检查用的夹爪宽度：距终点不超过 near 的采样点取 w_near（运动途中张开），路径前 30% 取 w_start 与 w_far 中较大者
    （起点处夹爪仍在闭合），其余取 w_far。"""
    def f(s, d_end):
        if w_near is not None and d_end <= near:
            return w_near
        if w_start is not None and s < 0.3:
            return max(w_start, w_far)
        return w_far
    return f


def sync_moves(svc, arm: str) -> bool:
    """等待到位的关节运动是否按同步的关节空间直线执行（SYNC_MOVES，且该臂的 robot_utils 支持 move_path(continuous=)）。规划阶段的路径
    检查（poses.check_chain / lift_ok）与执行（checked_move）都按它选择轨迹模型，两者一致。"""
    if not SYNC_MOVES:
        return False
    try:
        return "continuous" in inspect.signature(svc.arm(arm).move_path).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def traj_samples(a, q0, q1, sync: bool = False) -> list:
    """q0 → q1 实际关节轨迹上的采样构型（不含起点，含终点），相邻采样点的关节变化不超过约 4°、至少 PATH_SAMPLES + 1 个。

    Nero 控制器执行 move_j 时各关节以相同角速度各自运动、先到先停，轨迹不是关节空间直线（2026-11-13 右臂由篓子上方转向
    积木时实际轨迹进入头相机外壳 / 立柱，而直线上的距离为 10 cm）。robot_utils 提供 Arm.path_samples（与其碰撞检查相同的
    轨迹模型）时按它采样；旧版 robot_utils 按直线插补。
    sync=True：该段按同步的关节空间直线执行（sync_moves，流式下发），按直线取样。"""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dq = float(np.max(np.abs(q1 - q0)))
    step = max(min(np.radians(4.0), dq / (PATH_SAMPLES + 1)), 1e-4)
    if not sync and hasattr(a, "path_samples"):
        qs = [np.asarray(q, float) for q in a.path_samples(q0, q1, step)]
        return qs[1:] if len(qs) > 1 else [q1]
    k = max(PATH_SAMPLES, int(np.degrees(dq) / 4.0))
    return [q0 + s * (q1 - q0) for s in np.linspace(0.0, 1.0, k + 2)[1:]]


def _obs_margin(cal, arm: str, tq, t0, t1) -> float:
    """路径上 TCP 为 tq（起点 t0、终点 t1）的采样点与已登记物体要求的间距：与两端的水平距离都在 SHORT_SEG / 2 以内（物体附近的下降、
    推进、抬起）取 NEAR_MARGIN，其余取 OBS_MARGIN。"""
    d0, d1 = tq - t0, t1 - tq
    n_ = cal.table_n[arm]
    near = min(np.linalg.norm(d0 - (d0 @ n_) * n_), np.linalg.norm(d1 - (d1 @ n_) * n_)) < 0.5 * SHORT_SEG
    return NEAR_MARGIN if near else OBS_MARGIN


def rotate_segment(f0, f1, L: float) -> bool:
    """法兰位姿 f0 → f1（TCP 直线位移 L）是否为原地旋转段：L 不超过 ROTATE_SEG_L 且姿态转过 ROTATE_SEG_ANG 以上。"""
    if float(L) > ROTATE_SEG_L:
        return False
    R0, R1 = gg.pose_to_T(f0)[:3, :3], gg.pose_to_T(f1)[:3, :3]
    return bool(np.arccos(np.clip(0.5 * (float(np.trace(R0.T @ R1)) - 1.0), -1.0, 1.0)) >= ROTATE_SEG_ANG)


MOVE_TIME_FRAC = 0.9               # 等待到位的关节运动：按关节速度估计的时长超过“到位等待上限 × 该比例”时在规划阶段拒绝（move_seconds）


def move_seconds(svc, arm: str, dq: float, speed=None) -> Optional[float]:
    """关节最大变化 dq（rad）的一段关节运动的估计时长 s：dq /（后端的关节速度上限 max_joint_speed × 速度比例）。后端不提供关节速度上限
    （实机 Nero 后端）时返回 None：不作估计，调用方不据此拒绝。"""
    a = svc.arm(arm)
    v = getattr(getattr(a, "backend", None), "max_joint_speed", None)
    spd = speed or getattr(getattr(svc, "lim", None), "default_speed", None)
    if v is None or not spd or float(v) <= 0:
        return None
    return float(dq) / (float(v) * float(spd))


def carry_slow(svc, arm: str, qs, speed=None) -> Optional[str]:
    """搬运序列（关节解 qs：抓取位、抬起位、各中间点、释放位）按关节速度估计是否来不及：最后一段以外的各段（抬起、经过各中间点，
    pickplace 的搬运循环对它们共用一个等待上限 TIMEOUT）合计时长超过 TIMEOUT × MOVE_TIME_FRAC 时返回说明，否则返回 None。最后一段
    （到释放位，等待到位）由 path_metrics 的 timed 检查。后端不提供关节速度上限时返回 None（不检查）。"""
    qs = [np.asarray(q, float)[:7] for q in qs]
    if len(qs) < 3:
        return None
    ts = [move_seconds(svc, arm, float(np.max(np.abs(b_ - a_))), speed) for a_, b_ in zip(qs[:-2], qs[1:-1])]
    if any(t is None for t in ts) or sum(ts) <= MOVE_TIME_FRAC * TIMEOUT:
        return None
    return f"抬起位与各中间点合计关节变化按关节速度估计需 {sum(ts):.0f} s，超过搬运等待上限 {TIMEOUT:.0f} s 的 {MOVE_TIME_FRAC * 100:.0f}%"


def approach_slow(svc, arm: str, dqs, speed=None) -> Optional[str]:
    """接近路径（当前位置 → 过渡点 → 预抓取位）各段的最大关节变化 dqs 按关节速度估计是否来不及：合计时长超过闭环接近的时间上限
    TIMEOUT × MOVE_TIME_FRAC 时返回说明，否则 None。闭环接近整段（含跟踪初始化与末段修正）共用 TIMEOUT：超过它的路径必然中途停住
    （“30 s 内未完成接近”）。后端不提供关节速度上限时返回 None（不检查）。"""
    ts = [move_seconds(svc, arm, float(d), speed) for d in dqs]
    if not ts or any(t is None for t in ts) or sum(ts) <= MOVE_TIME_FRAC * TIMEOUT:
        return None
    return f"接近路径按关节速度估计需 {sum(ts):.0f} s，超过闭环接近的时间上限 {TIMEOUT:.0f} s 的 {MOVE_TIME_FRAC * 100:.0f}%"


def path_metrics(svc, arm: str, q0, q1, obstacles=None, below: float = 0.0, width=None, timed: bool = False, speed=None,
                 sync: bool = False) -> dict:
    """关节插补 q0 → q1 的路径指标与判定。

    dip：TCP 低于两端中较低者的最大深度，须不超过 PATH_DIP（不向下凹陷）。
    hit：夹爪（TCP、两指、本体、相机，见 grip_points）经过的已登记物体（obstacles，缺省取 svc.path_obstacles；
         夹持物体时 below 为 TCP 到物体底部的竖直距离，或法兰系中的悬挂段向量（随夹爪转动，见 hang_points））。
         width：两指间距 m，或 (s, 距终点距离) → 间距 的函数；缺省取当前开度。
    dev：TCP 偏离直线的最大距离；只对距桌面 SWEEP_H 以下的部分（dev_low）设限：短于 SHORT_SEG 的段（下降、推进、末段修正，
         都在物体附近）不超过 PATH_DEV + 0.25 L，更长的段不超过 SWEEP_DEV + 0.25 L。
         原地旋转段（rotate_segment：TCP 位移不超过 ROTATE_SEG_L、姿态转过 ROTATE_SEG_ANG 以上）不设偏离的上限，结果的 "rotate" 为 True。
    dip 同样只在低处设限：路径最低点（夹持物体时为物体底部）不低于 SWEEP_H 时不因凹陷拒绝。
    sink：夹爪（采样点连同竖直余量）与被夹持物体的最低点低于“路径两端的最低点与桌面三者中最低者”的最大深度，须不超过 FLOOR_TOL。
    below 含外形采样点（held_parts 的 "body"）时，另按外形检查被夹持物体与已登记物体：进入深度比路径起点处增加超过 BODY_PEN_TOL 即为经过。
    dq：最大关节变化 rad。
    timed：该段运动下发后等待到位（夹持物体的搬运各段）。按关节速度估计的时长（move_seconds，速度比例 speed，缺省取服务的缺省速度）超过
         到位等待上限（robot_utils 的 motion_timeout）× MOVE_TIME_FRAC 时不通过：执行到一半超时会使机械臂夹着物体停住（MotionTimeoutError，
         任务中止、等待人工接住物体）。回放 2026-11-19：搬运的一段 j5 转过 188°，Mock 按 0.1 rad/s 需 32 s，超过 30 s。后端不提供关节速度
         上限时不作该项检查。
    sync：该段按同步的关节空间直线执行（sync_moves），路径按直线取样；缺省按控制器 move_j 的轨迹模型（traj_samples）。"""
    cal, a = svc.calib, svc.arm(arm)
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    f0, f1 = a.fk_pose(q0), a.fk_pose(q1)
    dq = float(np.max(np.abs(q1 - q0)))
    if f0 is None or f1 is None:
        return {"ok": True, "dev": 0.0, "dev_low": 0.0, "dip": 0.0, "L": 0.0, "dq": dq, "why": "", "hit": None, "rotate": False, "sink": 0.0}
    width = svc._width(arm) if width is None else width
    t0, t1 = cal.tcp_of(arm, f0), cal.tcp_of(arm, f1)
    seg = t1 - t0
    L2 = float(seg @ seg)
    h_lo = min(cal.height_of(arm, t0), cal.height_of(arm, t1))
    obstacles = getattr(svc, "path_obstacles", None) if obstacles is None else obstacles
    hit, w_hit = None, None
    dev, dip, dev_low, h_obj = 0.0, 0.0, 0.0, float("inf")
    samples = traj_samples(a, q0, q1, sync)
    has_body = held_parts(below)[1] is not None
    pens0: dict = {}                                        # 间距 → 路径起点处被夹持物体的外形进入各已登记物体的深度（body_pens）

    def pens_start(margin: float) -> dict:
        if margin not in pens0:
            pens0[margin] = body_pens(cal, arm, held_body(cal, arm, f0, below), obstacles, margin)
        return pens0[margin]

    P0, _, rv0 = grip_points(cal, arm, f0, _width_at(width, 0.0, float(np.sqrt(L2))))
    lows = [lowest_h(cal, arm, P0, rv0, cal.height_of(arm, t0), hang_points(cal, arm, f0, below)[1])]     # 起点与各采样点处夹爪 / 被夹持物体的最低点
    for k_, q_ in enumerate(samples):                            # 含终点：抓取位的两指与相邻物体
        s_ = (k_ + 1) / len(samples)
        pose = a.fk_pose(q_)
        tq = cal.tcp_of(arm, pose)
        u = float(np.clip(((tq - t0) @ seg) / L2, 0.0, 1.0)) if L2 > 1e-12 else 0.0
        d_ = float(np.linalg.norm(tq - (t0 + u * seg)))
        dev = max(dev, d_)
        h_ = float(cal.height_of(arm, tq))
        dip = max(dip, h_lo - h_)
        hp, dep = hang_points(cal, arm, pose, below)
        h_obj = min(h_obj, h_ - dep)                            # 夹爪（夹持物体时为物体）的最低点
        if h_ < SWEEP_H:
            dev_low = max(dev_low, d_)
        w = _width_at(width, float(s_), float(np.linalg.norm(t1 - tq)))
        P, rad, rv = grip_points(cal, arm, pose, w)
        lows.append(lowest_h(cal, arm, P, rv, h_, dep))
        if hit is None and obstacles:
            # 与两端的水平距离在 SHORT_SEG / 2 以内（物体附近的下降、推进、抬起）间距 NEAR_MARGIN，其余部分 OBS_MARGIN。
            # 按水平距离而不是空间距离：竖直抬起时夹爪与旁边物体的水平间距不变，按空间距离会在抬到一半时改用 2 cm 的间距，
            # 紧挨容器壁的物体抓取位通过、抬起却被拒绝（离线仿真 2026-11-13）
            margin = _obs_margin(cal, arm, tq, t0, t1)
            hit = _hits(cal, arm, P, rad, obstacles, margin, dep if hp is None else 0.0, rv=rv, detail=True, hang=hp)
            if hit is None and has_body:                        # 被夹持物体的完整外形：进入深度比起点处增加才算经过（body_pens）
                hit = body_hit(body_pens(cal, arm, held_body(cal, arm, pose, below), obstacles, margin), pens_start(margin))
            w_hit = w if hit else None
    L = float(np.sqrt(L2))
    # 桌面：路径上夹爪与被夹持物体的最低点不得低于“两端的最低点与桌面三者中最低者”FLOOR_TOL 以上。关节插补途中各关节先后到位，TCP 与夹爪
    # 姿态都会偏离两端之间的直线；PATH_DIP 允许 TCP 比两端低 2 cm，起点在桌面上的抬起段因此可以把指尖与物体压进桌面
    # （2026-11-20 回放：抬起细长遥控器时手指进入桌面 5.9 mm、物体进入 9.6 mm，路径检查通过）
    sink = min(lows[0], lows[-1], 0.0) - min(lows)
    # 偏离直线与向下凹陷是“可能碰到未登记物体或目标本身”的间接指标，只在低处（距桌面 SWEEP_H 以下）作为拒绝条件；
    # 整段路径上夹爪与被夹持物体的最低点都高于 SWEEP_H 时只看是否进入已登记物体（hit）。此前高处同样按这两项拒绝：
    # 搬运途中在 20 cm 高度因“低于两端 2 cm”中止，机械臂夹着物体停住（离线仿真 2026-11-13）
    rotate = rotate_segment(f0, f1, L)                         # 原地旋转：不套用偏离直线的判据（见 ROTATE_SEG_L）
    straight = rotate or dev_low <= (PATH_DEV if L < SHORT_SEG else SWEEP_DEV) + 0.25 * L
    t_est = move_seconds(svc, arm, dq, speed) if timed else None
    t_max = float(getattr(getattr(a, "settings", None), "motion_timeout", 0.0) or 0.0)
    slow = t_est is not None and t_max > 0 and t_est > MOVE_TIME_FRAC * t_max
    floor_ok = sink <= FLOOR_TOL
    ok = straight and (dip <= PATH_DIP or h_obj >= SWEEP_H) and hit is None and not slow and floor_ok
    if slow and straight and (dip <= PATH_DIP or h_obj >= SWEEP_H) and hit is None and floor_ok:
        return {"ok": False, "dev": dev, "dip": dip, "L": L, "dq": dq, "dev_all": dev, "dev_low": dev_low, "hit": None, "rotate": rotate, "sink": sink,
                "why": f"关节最大变化 {np.degrees(dq):.0f}° 按关节速度估计需 {t_est:.0f} s，超过到位等待上限 {t_max:.0f} s 的 {MOVE_TIME_FRAC * 100:.0f}%"}
    why = "" if ok else (f"关节插补路径{f'上夹爪（两指间距 {w_hit * 100:.1f} cm）经过 {hit}；' if hit else ''}"
                         f"{'' if floor_ok else f'上夹爪 / 被夹持物体的最低点比两端与桌面低 {sink * 1e3:.1f} mm；'}"
                         f"TCP 偏离直线 {dev * 100:.1f} cm（距桌面 {SWEEP_H * 100:.0f} cm 以下 {dev_low * 100:.1f} cm）、"
                         f"低于两端 {dip * 100:.1f} cm（直线长 {L * 100:.1f} cm，关节最大变化 {np.degrees(dq):.0f}°）")
    return {"ok": ok, "dev": dev, "dip": dip, "L": L, "dq": dq, "why": why, "dev_all": dev, "dev_low": dev_low, "hit": hit, "rotate": rotate, "sink": sink}


GRIP_CMD_VALID = 3.0               # 最近一次夹爪指令在该时间内视为仍在执行（开合未完成）s


def set_grip(svc, arm: str, width: float, wait: bool = True) -> float:
    """把夹爪开合到 width（m，按量程截断），记录指令（checked_move 保持该目标，路径检查取较大者）。返回开合度 0~1。
    wait=False：不等待到位（机械臂运动中使用；只下发夹爪指令，不影响正在执行的关节目标）。"""
    a = svc.arm(arm)
    frac = float(np.clip(width / float(a.backend.gripper_max_width_m), 0.0, 1.0))
    a.set_gripper(frac, wait=wait)
    svc._grip_cmd = dict(getattr(svc, "_grip_cmd", {}) or {}, **{arm: (frac, time.time())})
    return frac


def _grip_target(svc, arm: str, any_age: bool = False) -> Optional[float]:
    """最近一次夹爪指令的开合度（any_age=False 时只取 GRIP_CMD_VALID 以内的指令）；没有时返回 None。"""
    c = (getattr(svc, "_grip_cmd", {}) or {}).get(arm)
    return c[0] if c is not None and (any_age or time.time() - c[1] < GRIP_CMD_VALID) else None


def checked_move(svc, arm: str, pose, speed, wait: bool, gripper: Optional[float] = None, holding: bool = False, below: float = 0.0,
                 width=None, q_goal=None, detour: bool = True) -> dict:
    """规划 → 检查关节插补路径 → 下发已检查的关节目标（move_j）。返回 svc.plan 的结果与路径指标。

    robot_utils 的 move_p（库内逆解）在关节空间插补；目标姿态需要较大的关节重构时，TCP 路径会远离直线
    （2026-11-12：侧向预抓取位使左臂 TCP 偏离直线约 20 cm、降到桌面上方 2 cm，撞到篓子）。robot_utils 的碰撞模型
    不包含桌面上的物体，因此在这里检查（path_metrics）：沿关节插补取点（至少 PATH_SAMPLES 个，关节变化每 4° 一个）做正运动学，TCP 偏离直线、
    向下凹陷，或夹爪（两指、本体、相机）进入已登记物体的范围时抛出 PathError，不下发。
    下发的是检查过的关节目标本身，不再让 move_p 重新求逆解。

    gripper：夹爪开合度 0~1（随 move_j 一起下发）；缺省保持最近一次夹爪指令的目标（开合未完成时不打断；夹持物体时
    始终保持夹紧指令的目标，不以当前宽度作为目标而松开），没有时保持当前开度。
    width：路径检查用的两指间距（数值或 wsched 的返回值）；缺省取当前开度与目标开度中较大者。
    below：被夹持物体（数值为 TCP 正下方的竖直距离；向量为法兰系中随夹爪转动的悬挂段，见 hang_points）。
    q_goal：pose 的已规划关节解 (7,)。给出时不再求逆解，直接以它为目标（路径检查照常）：规划阶段检查通过的序列，执行时
    重新求逆解会得到略有不同的关节路径，可能不再通过（离线仿真 2026-11-13：搬运段 6 例）。
    detour：直接路径不满足 robot_utils 的安全距离时是否执行它规划的绕行路径。贴近物体的下探 / 放回传 False：绕行路径是
    随机规划的关节路径，TCP 不沿直线，夹爪会从侧面扫过目标（2026-11-16：下探杯子时被判为距 10 cm 外的香蕉不足 2 cm，
    绕行路径的指尖斜向下降，碰动了杯子）；此时抛出 PathError，不下发。
    wait=True 且 sync_moves 时：路径按同步的关节空间直线检查，并以 move_path(continuous=True) 流式执行（各关节同时到达）；其余情形为控制器 move_j。
    流式执行时 robot_utils 按“当前读数 → 路径”检查限位：当前读数在限位上或略超出（inside_limits）时，路径检查以夹回后的关节角为起点，
    下发前先以一段关节运动移到该起点（step_inside_limits，同 move_line）。2026-11-25 细长遥控器立起后 j4 读数 2.1491 / 限位 2.1468，
    下一段同步关节运动被拒绝，任务在夹着物体时中止。
    """
    a = svc.arm(arm)
    spd = speed or svc.lim.default_speed
    max_open = float(a.backend.gripper_max_width_m)
    svc.require_gripper_ok(arm, holding)
    svc.check_target(arm, pose, spd)
    if q_goal is None:
        p = svc.plan(arm, pose)
    else:
        q_from = np.asarray(a.get_joints(), float)[:7]
        dq_ = np.abs(np.asarray(q_goal, float)[:7] - q_from)
        p = {"q_from": q_from, "q_to": np.asarray(q_goal, float)[:7], "dq_max": float(dq_.max()), "dq_wrist": float(dq_[4:].max()), "detour": False}
    q0, q1 = np.asarray(p["q_from"], float), np.asarray(p["q_to"], float)
    sync = bool(wait) and sync_moves(svc, arm)             # 等待到位的运动：按同步的关节空间直线检查与执行（SYNC_MOVES）
    q_read = q0
    q0, moved_in = inside_limits(svc, arm, q_read) if sync else (q_read, False)
    g_now = float(np.asarray(a.get_joints(), float)[7])
    g = (_grip_target(svc, arm, any_age=holding) if gripper is None else float(gripper))
    g = g_now if g is None else g
    if width is None:
        width = max(g_now, g) * max_open
    path = [q1]
    boxes = scene_boxes(svc, arm, [svc.calib.tcp_of(arm, np.asarray(a.get_pose(), float)), svc.calib.tcp_of(arm, np.asarray(pose, float))])
    kw = {"obstacles": boxes} if boxes else {}
    if hasattr(a, "plan_joint_path"):                      # 直接路径会碰到立柱 / 相机外壳 / 另一臂 / 远处的桌面物体时，robot_utils 规划绕开的路点
        try:
            path = [np.asarray(q, float) for q in np.atleast_2d(a.plan_joint_path(joints7=q1, **kw))]
        except Exception as e:  # noqa: BLE001
            raise PathError(f"[{arm}] 到目标的路径无法避开立柱 / 另一臂 / 桌面物体：{type(e).__name__}: {e}；未下发") from e

    def stream(points):
        """同步的关节空间折线（当前 → 各路点）：robot_utils 在下发前按该折线复查限位、桌面与安全距离，不通过时没有运动。"""
        if moved_in:
            step_inside_limits(svc, arm, q_read, q0, spd, "move_seed_inside_limits")
        try:
            a.move_path(np.atleast_2d(np.asarray(points, float)), gripper=g, speed=spd, wait=wait, continuous=True, **kw)
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ in _PLAN_ERRORS:
                raise PathError(f"[{arm}] 同步关节运动的下发前复查未通过：{type(e).__name__}: {e}；未下发") from e
            raise

    if len(path) == 1:
        m = path_metrics(svc, arm, q0, q1, below=below, width=width, timed=bool(wait and holding), speed=spd, sync=sync)
        if not m["ok"]:
            raise PathError(f"[{arm}] {m['why']}；未下发")
        if sync:
            stream(q1)
        else:
            a.move_j(np.append(q1, g), speed=spd, wait=wait)
    elif not detour:
        raise PathError(f"[{arm}] 直线路径不满足 robot_utils 的安全距离（它给出 {len(path)} 段绕行路径）；该段运动不绕行，未下发")
    else:
        # 绕行路径：逐段检查桌面上的已登记物体（夹爪宽度取整段最大值），通过后由 robot_utils 依次执行
        w_max = max(_width_at(width, 0.0, 1.0), _width_at(width, 1.0, 0.0))
        qa, devs, dips = q0, [], []
        for k_, qb in enumerate(path):
            m = path_metrics(svc, arm, qa, qb, below=below, width=w_max, sync=sync)
            if not m["ok"]:
                raise PathError(f"[{arm}] 避开立柱的绕行路径第 {k_ + 1}/{len(path)} 段：{m['why']}；未下发")
            devs.append(m["dev"])
            dips.append(m["dip"])
            qa = qb
        m = {"dev": max(devs), "dip": max(dips)}
        if getattr(svc, "rec", None) is not None:
            svc.rec.event("detour", arm=arm, waypoints=len(path))
        if sync:
            stream(path)
        else:
            a.move_path(np.asarray(path), gripper=g, speed=spd, wait=wait, **kw)
    if gripper is not None:
        svc._grip_cmd = dict(getattr(svc, "_grip_cmd", {}) or {}, **{arm: (float(gripper), time.time())})
    svc.cmd_pose[arm] = np.asarray(pose, float)
    svc.last_motion_end = time.time()
    return dict(p, path_dev=m["dev"], path_dip=m["dip"], waypoints=len(path))


LINE_ROT_TOL = 0.10                # 直线运动的姿态偏差上限 rad（约 5.7°）：robot_utils Arm.plan_l / move_l 的 rot_tol。名义姿态为起点到终点的
#                                    球面插值，只在腕部关节限位迫使时偏离。0.07 时眼镜盒立起后的下放在 30% 处需偏离 4.2° 而被拒绝（2026-11-18）
LINE_STEP = 0.01                   # 沿直线路径检查夹爪与已登记物体的采样间隔 m
_PLAN_ERRORS = ("UnreachablePoseError", "CollisionError", "InvalidCommandError", "JointLimitError")
LIMIT_READ_TOL = np.radians(1.0)   # 关节读数超出限位不超过该值时视为读数误差（停在限位上时读数略超限位），见 inside_limits
LIMIT_NEAR = np.radians(0.1)       # 关节读数距限位不足该值时按“在限位上”处理（inside_limits）rad：读数在两次读取之间的抖动约 1e-4 rad。此前为 1e-6：
#                                    2026-12-01 18:04 实机，右臂 j2 停在限位（1.7453 rad）以内不到 1e-4 rad，规划时的读数没有被夹回，move_path 下发前复查
#                                    时的读数 1.7454 rad 超出限位，松开后退回释放位的直线运动被拒绝
LIMIT_INSET = np.radians(0.5)      # 在限位上或略超出的关节夹回到限位以内该距离处 rad：直线规划的起点，执行前先以关节运动移到这里


def inside_limits(svc, arm: str, q) -> tuple:
    """关节角 q 中在限位上（距限位不足 LIMIT_NEAR）或超出不多于 LIMIT_READ_TOL 的关节夹回到限位以内 LIMIT_INSET 处：返回 (夹回后的
    关节角, 是否有改动)。超出更多的不改动（不是读数误差，按原值交给规划，由限位检查拒绝）。2026-11-19 木块：释放位解 j7 = −90.0°，
    停稳后读数略超限位（−1.5708 / 限位 −1.570797），下放的直线规划以该读数为起点被 robot_utils plan_l 的 seed 检查拒绝。"""
    q = np.asarray(q, float)[:7].copy()
    lim = getattr(getattr(svc.arm(arm), "backend", None), "joint_limits", None)
    if lim is None:
        return q, False
    lim = np.asarray(lim, float)
    lo, hi = lim[:, 0], lim[:, 1]
    fix_lo = (q < lo + LIMIT_NEAR) & (q >= lo - LIMIT_READ_TOL)
    fix_hi = (q > hi - LIMIT_NEAR) & (q <= hi + LIMIT_READ_TOL)
    q[fix_lo] = lo[fix_lo] + LIMIT_INSET
    q[fix_hi] = hi[fix_hi] - LIMIT_INSET
    return q, bool(fix_lo.any() or fix_hi.any())


def step_inside_limits(svc, arm: str, q_read, q_in, speed, event: str) -> None:
    """以一段关节运动（move_j，夹爪不变，各关节变化不超过 LIMIT_READ_TOL + LIMIT_INSET）从读数 q_read 移到 inside_limits 夹回后的
    关节角 q_in，并记录事件 event（before / after）。之后的 move_path(continuous=True) 按“当前读数 → 路径”检查限位，读数超限时整条路径
    被拒绝。下发前的检查没有通过时抛出 PathError（没有运动）。"""
    rec = getattr(svc, "rec", None)
    if rec is not None:
        try:
            rec.event(event, arm=arm, before=[round(float(x), 5) for x in np.asarray(q_read, float)[:7]],
                      after=[round(float(x), 5) for x in np.asarray(q_in, float)[:7]])
        except Exception:  # noqa: BLE001
            pass
    try:
        svc.arm(arm).move_j(np.append(np.asarray(q_in, float)[:7], np.nan), speed=speed, wait=True)    # 夹爪不变（NaN）
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ in _PLAN_ERRORS:                # 下发前的检查没有通过：没有运动
            raise PathError(f"[{arm}] 移到限位以内的起点未通过检查：{type(e).__name__}: {e}；未下发") from e
        raise


def _line_plan(svc, arm: str, pose, q_from, obstacles, below: float, width) -> tuple:
    """TCP 沿直线到法兰位姿 pose（姿态保持）的稠密关节路径 (k, 7)（不含起点）与交给 robot_utils 的障碍物盒子参数。

    路径由 robot_utils Arm.plan_l 逐点求逆解（TCP 每 2 mm 一个采样点，相邻点关节连续），它按路径本身检查关节限位、桌面、立柱 / 相机外壳 /
    另一臂与远处物体的盒子（scene_boxes）；这里再沿路径每 LINE_STEP 检查夹爪（两指、本体、相机，grip_points）、被夹持物体（悬挂段与外形，
    held_parts）与相邻的已登记物体（_obs_margin 的间距），以及夹爪 / 被夹持物体的最低点（FLOOR_TOL，同 path_metrics）。不通过时抛出 PathError。q_from：起点关节角（缺省当前）；width：两指间距，或 (s, 距终点距离) → 间距 的函数；
    below：被夹持物体，见 held_parts（数值为 TCP 正下方的竖直距离，向量为法兰系中随夹爪转动的悬挂段，字典另含外形采样点）。
    起点在限位上或略超出（读数误差）的关节先夹回限位以内（inside_limits）再规划；执行时 move_line 先以关节运动移到夹回后的起点。"""
    a, cal = svc.arm(arm), svc.calib
    q0 = np.asarray(a.get_joints(), float)[:7] if q_from is None else np.asarray(q_from, float)[:7]
    q0 = inside_limits(svc, arm, q0)[0]
    obstacles = getattr(svc, "path_obstacles", None) if obstacles is None else obstacles
    pose = np.asarray(pose, float)
    f0 = a.fk_pose(q0)
    t0, t1 = (None if f0 is None else cal.tcp_of(arm, f0)), cal.tcp_of(arm, pose)
    boxes = [] if t0 is None else scene_boxes(svc, arm, [t0, t1], obstacles=obstacles)
    kw = {"obstacles": boxes} if boxes else {}
    for attempt in range(3):
        try:
            path = np.atleast_2d(np.asarray(a.plan_l(pose, seed=q0, rot_tol=LINE_ROT_TOL, **kw), float))
            break
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ == "StateTimeoutError" and attempt < 2:        # 连续逆解占用 CPU 时状态反馈可能短暂超时（同 Service.plan）
                time.sleep(0.1)
                continue
            if type(e).__name__ in _PLAN_ERRORS:
                raise PathError(f"[{arm}] 直线运动无法规划：{type(e).__name__}: {e}；未下发") from e
            raise
    if t0 is not None:
        width = svc._width(arm) if width is None else width
        L = float(np.linalg.norm(t1 - t0))
        has_body = held_parts(below)[1] is not None
        pens0: dict = {}                                    # 间距 → 起点处被夹持物体的外形进入各已登记物体的深度（同 path_metrics）
        P0, _, rv0 = grip_points(cal, arm, f0, _width_at(width, 0.0, L))
        lows = [lowest_h(cal, arm, P0, rv0, cal.height_of(arm, t0), hang_points(cal, arm, f0, below)[1])]
        for i in sorted({int(round(x)) for x in np.linspace(0, len(path) - 1, max(2, int(L / LINE_STEP) + 1))}):
            f_i = a.fk_pose(path[i])
            tq = cal.tcp_of(arm, f_i)
            w = _width_at(width, (i + 1) / len(path), float(np.linalg.norm(t1 - tq)))
            P, rad, rv = grip_points(cal, arm, f_i, w)
            hp, dep = hang_points(cal, arm, f_i, below)
            lows.append(lowest_h(cal, arm, P, rv, cal.height_of(arm, tq), dep))
            if not obstacles:
                continue
            margin = _obs_margin(cal, arm, tq, t0, t1)
            hit = _hits(cal, arm, P, rad, obstacles, margin, dep if hp is None else 0.0, rv=rv, detail=True, hang=hp)
            if hit is None and has_body:
                if margin not in pens0:
                    pens0[margin] = body_pens(cal, arm, held_body(cal, arm, f0, below), obstacles, margin)
                hit = body_hit(body_pens(cal, arm, held_body(cal, arm, f_i, below), obstacles, margin), pens0[margin])
            if hit:
                raise PathError(f"[{arm}] 直线路径上夹爪（两指间距 {w * 100:.1f} cm）经过 {hit}；未下发")
        sink = min(lows[0], lows[-1], 0.0) - min(lows)      # 原地转腕（立起）时物体的角点可以低于两端，见 path_metrics 的 sink
        if sink > FLOOR_TOL:
            raise PathError(f"[{arm}] 直线路径上夹爪 / 被夹持物体的最低点比两端与桌面低 {sink * 1e3:.1f} mm；未下发")
    return path, kw


def line_path(svc, arm: str, pose, q_from=None, obstacles=None, below: float = 0.0, width=None) -> np.ndarray:
    """只规划不运动：TCP 沿直线到法兰位姿 pose 的稠密关节路径 (k, 7)（不含起点），含 _line_plan 的全部检查。
    q_from：起点关节角（缺省当前）。obstacles 缺省取 svc.path_obstacles；below：被夹持物体（TCP 到底部的竖直距离，或法兰系中的
    悬挂段向量，见 hang_points）。"""
    return _line_plan(svc, arm, pose, q_from, obstacles, below, width)[0]


def move_line(svc, arm: str, pose, speed, holding: bool = False, below: float = 0.0, width=None, not_before: Optional[float] = None) -> dict:
    """TCP 从当前位置沿直线到法兰位姿 pose（姿态保持），一段连续运动，到位后返回。

    规划与检查见 _line_plan；下发的就是检查过的那条关节路径（robot_utils Arm.move_path(continuous=True)，路径在其中按相同规则复查，
    不重新求逆解）：主机以 100 Hz 逐点下发，TCP 偏离直线 mm 级（robot_utils 的实机验收：5 cm 直线偏离 ≤ 5.4 mm）；
    控制器的整段关节插补偏离数厘米（2026-11-18 水瓶下放 12 cm 偏离 34 mm，推动了托盘）。夹爪的处理同 checked_move：夹持物体时保持夹紧指令的目标。
    不通过检查时抛出 PathError，没有下发；运动中受阻（跟踪偏差超限）等异常照原样抛出，机械臂保持在当前位置。
    当前关节读数在限位上或略超出（inside_limits）时，规划以夹回后的关节角为起点；路径通过检查后，先以一段关节运动（move_j，各关节变化
    不超过 LIMIT_READ_TOL + LIMIT_INSET）移到该起点，再下发直线路径（move_path 按“当前读数 → 路径”检查限位，读数超限时整条路径被拒绝）。
    not_before：不早于该时刻（time.time()）下发；规划与检查照常先做，等待与规划的耗时重叠（下放前等待被夹持物体的摆动衰减，见
    pickplace.deliver）。"""
    a = svc.arm(arm)
    spd = speed or svc.lim.default_speed
    svc.require_gripper_ok(arm, holding)
    svc.check_target(arm, pose, spd)
    q_all = np.asarray(a.get_joints(), float)
    g_now = float(q_all[7])
    g = _grip_target(svc, arm, any_age=holding)
    if width is None:
        width = max(g_now, g_now if g is None else g) * float(a.backend.gripper_max_width_m)
    q_in, moved_in = inside_limits(svc, arm, q_all[:7])
    path, kw = _line_plan(svc, arm, pose, q_in if moved_in else None, None, below, width)
    if not_before is not None and not_before > time.time():
        time.sleep(not_before - time.time())
    if moved_in:
        step_inside_limits(svc, arm, q_all[:7], q_in, spd, "line_seed_inside_limits")
    t0 = time.time()
    try:
        a.move_path(path, gripper=g, speed=spd, wait=True, continuous=True, **kw)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ in _PLAN_ERRORS:                # 下发前的复查没有通过（起点与规划时相差 mrad 级）：没有运动
            raise PathError(f"[{arm}] 直线运动复查未通过：{type(e).__name__}: {e}；未下发") from e
        raise
    svc.cmd_pose[arm] = np.asarray(pose, float)
    svc.last_motion_end = time.time()
    # path / q_start：实际下发的关节路径与它的起点（retrace 据此原路退回）
    return {"points": int(len(path)), "seconds": round(time.time() - t0, 2), "path": np.asarray(path, float)[:, :7].copy(),
            "q_start": np.asarray(q_in if moved_in else q_all[:7], float).copy()}


def retrace(svc, arm: str, done: dict, speed) -> dict:
    """沿 move_line 刚执行过的关节路径（done：它的返回值）反向退回起点，一段连续运动。不重新求逆解、不重新规划直线：这条路径来时已经
    通过全部检查并且实际走过，机械臂、夹爪与被放下的物体之间的相对位置只会比来时更宽松（夹爪已张开，开度由 slot_place 限制在开口以内）。
    下发前仍由 robot_utils move_path 按关节限位、桌面、立柱 / 另一臂复查。当前读数在限位上或略超出时先移到限位以内（同 move_line）。
    用于放入后退出放置位：重新规划的直线退回没有下发时（起点贴着限位、逆解不连续等），夹爪不能留在格里。不通过复查时抛出 PathError。"""
    a = svc.arm(arm)
    spd = speed or svc.lim.default_speed
    path = np.asarray(done["path"], float)[:, :7]
    back = np.vstack([path[-2::-1], np.asarray(done["q_start"], float)[None, :7]]) if len(path) > 1 else np.asarray(done["q_start"], float)[None, :7]
    lim = getattr(getattr(a, "backend", None), "joint_limits", None)
    if lim is not None:                                     # 路径点本身在限位以内；夹到限位以内 1e-4 rad，避免与限位相等时被复查拒绝
        lim = np.asarray(lim, float)
        back = np.clip(back, lim[:, 0] + 1e-4, lim[:, 1] - 1e-4)
    q_all = np.asarray(a.get_joints(), float)
    q_in, moved_in = inside_limits(svc, arm, q_all[:7])
    if moved_in:
        step_inside_limits(svc, arm, q_all[:7], q_in, spd, "retrace_seed_inside_limits")
    t0 = time.time()
    try:
        a.move_path(back, gripper=_grip_target(svc, arm, any_age=False), speed=spd, wait=True, continuous=True)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ in _PLAN_ERRORS:
            raise PathError(f"[{arm}] 原路退回复查未通过：{type(e).__name__}: {e}；未下发") from e
        raise
    svc.last_motion_end = time.time()
    return {"points": int(len(back)), "seconds": round(time.time() - t0, 2)}


def motion_diag(svc, arm: str) -> dict:
    """运动诊断快照（只读）：关节读数、控制器状态（ctrl_mode / arm_status / motion_status / err_code，读取 robot_utils Nero 后端的
    _read_control_state）、robot_utils 记录的速度百分比、距上一条运动指令结束的时间。读取失败的项记为错误信息，不抛出异常。"""
    a = svc.arm(arm)
    t_end = float(getattr(svc, "last_motion_end", 0.0) or 0.0)
    out = {"since_last_motion_s": round(time.time() - t_end, 3) if t_end > 0 else None,      # 服务启动后还没有运动过时为 None
           "speed_percent": getattr(a, "_speed_percent", None)}
    try:
        out["joints"] = [round(float(x), 4) for x in np.asarray(a.get_joints(), float)]
    except Exception as e:  # noqa: BLE001
        out["joints_error"] = f"{type(e).__name__}: {e}"[:120]
    be = a.backend
    try:
        st = be._read_control_state()
        out.update({k: st.get(k) for k in ("ctrl_mode", "arm_status", "mode_feedback", "motion_status", "err_code")})
        out["arm_status_name"], out["ctrl_mode_name"] = be._status_name(st["arm_status"]), be._ctrl_name(st["ctrl_mode"])
    except Exception as e:  # noqa: BLE001
        out["state_error"] = f"{type(e).__name__}: {e}"[:120]
    return out


def go_home(svc, arm: str, speed=None, wait: bool = True):
    """回到 home（空载）。robot_utils 提供 plan_joint_path 时先规划避开立柱 / 另一臂的路径（直接路径可行时即直接下发），
    否则直接 move_j。
    失败时（例如 MotionTimeoutError）把下发前后的诊断快照（motion_diag）、所用方式与路点数写入任务记录（事件 home_failed）与服务日志，
    再照原样抛出异常：2026-11-17 预先规划后紧接释放下发的回 home 指令 30 s 内机械臂完全没动，日志中没有任何错误，原因未查明。"""
    go_joints(svc, arm, np.asarray(svc.arm(arm).settings.home_joints, float), speed, wait, what="home")


START_CHECK_S = 1.0                # 关节运动下发后确认机械臂开始运动的时限 s（_move_j_started）
START_MOVED = 0.005                # 任一关节变化超过该值 rad 即视为已开始运动
START_FAR = 0.02                   # 目标与当前关节角相差超过该值 rad 时才做上述确认


def _settle_before_joint_move(svc, arm: str) -> None:
    """下发关节运动之前等待机械臂静止、并进入最近一次 move_j 的目标范围（robot_utils Arm._wait_still，流式运动起步前用的同一判据）。
    控制器仍在执行上一条 move_j 时收到新的关节目标会不响应：2026-12-01 21:13:57 new_4090 实机，右臂松开后竖直退回（流式路径 +
    收尾 move_j）结束 21 ms 后下发回 home 的 move_j，30 s 内完全没动、控制器无任何错误（MotionTimeoutError），任务中止；2026-11-17 rb
    上同样的现象。robot_utils 没有该方法时不等待。"""
    ws = getattr(svc.arm(arm), "_wait_still", None)
    if ws is None:
        return
    try:
        ws()
    except Exception as e:  # noqa: BLE001
        logging.getLogger("rb_server").warning("[%s] 关节运动下发前等待静止失败：%s: %s", arm, type(e).__name__, e)


def _move_j_started(svc, arm: str, q_target, spd, wait: bool, what: str) -> None:
    """move_j 到 q_target，并确认机械臂在 START_CHECK_S 内开始运动：没有动时重新下发一次同一目标（事件 joint_move_resend），
    之后照常等待到位（wait）。目标与当前关节角相差不足 START_FAR 时直接下发。"""
    a = svc.arm(arm)
    q0 = np.asarray(a.get_joints(), float)[:7]
    q_t = np.asarray(q_target, float)
    if float(np.max(np.abs(q_t[:7] - q0))) <= START_FAR:
        a.move_j(q_t, speed=spd, wait=wait)
        return
    a.move_j(q_t, speed=spd, wait=False)
    t_s = time.time()
    moved = False
    while time.time() - t_s < START_CHECK_S:
        time.sleep(0.05)
        if float(np.max(np.abs(np.asarray(a.get_joints(), float)[:7] - q0))) > START_MOVED:
            moved = True
            break
    if not moved:
        rec = getattr(svc, "rec", None)
        if rec is not None:
            try:
                rec.event("joint_move_resend", arm=arm, target=what, after_s=START_CHECK_S)
            except Exception:  # noqa: BLE001
                pass
        logging.getLogger("rb_server").warning("[%s] 移到 %s 的关节运动下发 %.1f s 后机械臂没有动，重新下发一次", arm, what, START_CHECK_S)
        _settle_before_joint_move(svc, arm)
    if not moved:
        a.move_j(q_t, speed=spd, wait=wait)     # 没有动：重新下发同一目标（wait 时等待到位）
    elif wait:
        _wait_reached(svc, arm, q_t[:7])        # 已在运动：不重发（重发同一目标会使控制器重新规划速度曲线），等待到位


def _wait_reached(svc, arm: str, q7) -> None:
    """等待关节到达 q7：各关节偏差不超过 settings.joint_tolerance 且连续 3 次读数静止（间隔 0.02 s，变化不超过 1 mrad），
    超过 settings.motion_timeout 时抛出 robot_utils 的 MotionTimeoutError。急停由 get_joints 照常抛出。"""
    from robot_utils.errors import MotionTimeoutError
    a = svc.arm(arm)
    tol = float(getattr(a.settings, "joint_tolerance", 0.01))
    t_end = time.time() + float(getattr(a.settings, "motion_timeout", 30.0))
    prev, ok, err = None, 0, float("inf")
    while time.time() < t_end:
        q = np.asarray(a.get_joints(), float)[:7]
        err = float(np.max(np.abs(q - np.asarray(q7, float))))
        still = prev is not None and float(np.max(np.abs(q - prev))) <= 1e-3
        ok = ok + 1 if (err <= tol and still) else 0
        if ok >= 3:
            return
        prev = q
        time.sleep(0.02)
    raise MotionTimeoutError(f"[{arm}] {float(getattr(a.settings, 'motion_timeout', 30.0)):.1f}s 内未到位，最大关节偏差 {err:.4f} rad")


def go_joints(svc, arm: str, q_target, speed=None, wait: bool = True, what: str = "home"):
    """空载移到关节目标 q_target（7 个关节 rad，可另加夹爪归一化开度）。路径规划与失败处理同 go_home；
    what 为写入事件与日志的目标名称（"home" / "VLA home"）。"""
    a = svc.arm(arm)
    q_home = np.asarray(q_target, float)
    spd = speed or svc.lim.max_speed
    before, how, t0 = motion_diag(svc, arm), "move_j", time.time()
    try:
        _settle_before_joint_move(svc, arm)
        if hasattr(a, "plan_joint_path"):
            path = np.atleast_2d(a.plan_joint_path(joints7=q_home[:7]))
            if len(path) > 1:
                how = f"move_path（{len(path)} 段）"
                a.move_path(path, gripper=float(q_home[7]) if q_home.size > 7 else None, speed=spd, wait=wait)
            else:
                _move_j_started(svc, arm, q_home, spd, wait, what)
        else:
            _move_j_started(svc, arm, q_home, spd, wait, what)
    except Exception as e:
        diag = {"arm": arm, "target": what, "how": how, "speed": spd, "seconds": round(time.time() - t0, 2),
                "error": f"{type(e).__name__}: {e}"[:200], "before": before, "after": motion_diag(svc, arm)}
        rec = getattr(svc, "rec", None)
        if rec is not None:
            try:
                rec.event("home_failed", **diag)
            except Exception:  # noqa: BLE001
                pass
        import logging
        logging.getLogger("rb_server").warning("移到 %s 失败：%s", what, diag)
        raise
    svc.cmd_pose.pop(arm, None)
    svc.last_motion_end = time.time()
