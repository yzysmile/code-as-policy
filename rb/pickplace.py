"""抓放执行与任务：闭环接近之后的下探、夹紧、抬起、搬运、释放，失败时的退路，以及多件物体的任务循环。

    take / deliver          单件物体：接近（approach.run）→ 下探 → 夹紧 → 搬运 → 释放；夹持状态在抬起后与释放前复查
    retreat / put_back      没有夹到时换姿态后退或回 home；夹着物体搬运失败时放回原处
    clear                   多件物体放进容器：选臂、先易后难排序、逐件执行、按失败类别重试（retry_list）
    motion_test / grasp_test  不搬运的运动试验与抓取试验

tray7 的格号自 2026-12-01 16:03 起改用用户的编号；此前注释、日志与回放记录中的格号为旧编号（对照见 dest_model.py 的模块说明）。
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np

import coarse
import dest as dst
import dest_model
import dest_pose
import opening
import grasp_geom as gg
import shadow
import hull as hl
import approach
import settle as stl
import signals as sig
import task_plan
from vec3 import cross3
from motion import (
    BODY_DEPTH, FINGER_LEN, FINGER_PTS, FINGER_W, GRIP_CLOSED_W, TOP_MARGIN, NEAR_MARGIN, PathError, TIMEOUT, _grip_target, _hz, checked_move, go_home,
    grip_hit, hang_points, move_line, retrace, obs_dist, path_metrics, set_grip, grip_points, GRIP_N_PTS, body_points, sync_moves, CAM_R, plan_other_arm,
)
from target import (
    HEAD_AXIS_TOL, RELOC_IOU_MOVED, RELOC_IOU_SAME, SIZE_PART_RATIO, _head_mask_src, _phrases, axis_gap_deg, elongated, extent_along, grip_axis, grip_skew, grip_span,
    gripper_ignore, head_axis, height_fields, make_target,
    part_mask_src,
    placed_states,
    released_into,
    relocate_mask,
)

REL_RIM = 0.01                     # 带模型的放置位：松开时指尖高出该放置位沿口的距离 m（指尖不进入格内）
REL_FLOOR = 0.01                   # 同上：松开时物体最低点高出放置位内底的距离 m
REL_RAISE_MAX = 0.04               # 同上：为使夹爪高出相邻放置位里已登记的物体，释放高度至多抬高该值 m（slot_place 的 release_plan）。抬高使物体多下落
#                                    同样的距离：平放的物体多下落 1~2 cm 可以接受，立起的物体由落定模型按抬高后的高度重新判定。超过该值的释放姿态不采用。
#                                    平放不检查插入深度（站着放的水瓶等高物体抬高后可能整体在沿口以上松开）：2026-12-02 晚的纸巾包失败离线回放中放宽到
#                                    20 cm 也没有多放入一件（失败在搬运高度上没有逆解），保持 4 cm
REL_RAISE_INSERT = 0.03            # 同上：立起放入的物体抬高释放高度之后，下端仍须低于沿口最低处该值以上 m（插入浅的细长件松开后容易搭在沿口上）
REL_RAISE_MAX_UPRIGHT = 0.12       # 立起放入的落入轮（slot_place 的 drop，poses.carry_seq 在原有族、扩展族与降低的释放位都不通过后才试）：为避开相邻放置位
#                                    里已登记的物体，释放高度至多抬高该值 m，下端另由 REL_DROP_RIM 限制，落定模型按抬高后的高度重新判定。立起时夹爪水平、
#                                    本体（指根之后 9 cm）位于相邻格上方，越过相邻格里立着的眼镜盒、遥控器须抬高 4~13 cm，插入 REL_RAISE_INSERT 时不超过约 4 cm
REL_DROP_RIM = 0.05                # 同上：落入轮抬高后物体下端至多高出该格沿口最高处该值 m（近似竖直、占地在开口以内，松开后竖直落入），且绕中心转正后截面
#                                    不越出开口（release_risk 的 settle.right_out）。沿口前低后高的格（tray7 1、2 号格 8.5~10.2 cm）中，眼镜盒立起时不抬高的
#                                    下放高度本身只插入 2.3 cm，抬高 1 mm 即不满足 REL_RAISE_INSERT；2026-12-02 实机蓝色眼镜盒放 2 号格 13 次失败中，左臂可达的
#                                    释放姿态都因本体压在 1 号格登记的物体上方被剔除（离线复现 24 件中放宽后可规划：0.03 时 16 件、0.05 时 21 件）。不加
#                                    right_out 时 0.05 / 0.04 下回放 20261119_r2 的灰色眼镜盒、0.03 下 20261119_r1 的电视遥控器在独立判定（test_judge.settle）
#                                    中搭在沿口上。2026-12-03 起排在最后（hotfix/vla-release 的落入轮结构）：此前与插入的候选同轮排序（只加代价），12-02 21:11
#                                    灰色眼镜盒放 4 号格原可插入 3.5 cm，被改为下端高出沿口 2.2 cm 松开；托盘回放中 3 件由插入改为沿口以上松开
REL_OPEN_MIN = 0.005               # 同上：松开时两指内侧面各自离开物体的距离下限 m（收窄后的松开宽度不小于“物体在开合方向上的尺寸 + 2 × 该值”）
UPRIGHT_RATIO = 1.5                # 立起放入：物体平放时的长边不小于该值 × max(短边, 厚度)。只在平放放不进时才尝试；2.0 时眼镜盒（8.6 × 5.1 cm）
#                                    不立起，平放又放不进 Ø8.8 cm 的圆筒（2026-11-18）
UPRIGHT_MAX_L = 0.25               # 立起放入的物体长边上限 m（立起后下端在 TCP 下方半长处）
UPRIGHT_MARGIN = 0.01              # 立起后物体下端在 TCP 下方的长度 = 半长 + 该值 m（抓取点相对物体中点的偏差）
CAVITY_H_CM = (3.0, 20.0)          # 格没有给 height_cm 时沿口高度的搜索范围 cm
INSERT_DEPTH = 0.03                # 内底未知的放置位（没有模型的收纳盒中的格，dest.cavity）：松开时物体最低点至多低于沿口该值 m，
#                                    防止物体顶到格底后被继续下压；物体落入格内的剩余高度由格壁约束
ROUND_FIT = 1.15                   # 实测占地的长宽比小于该值的物体选放置位时按圆形计（瓶子、杯子、水果）：占地取直径而不是对角线
from poses import (
    ALIGN_TILTS, GRIP_FIT_MARGIN, LIMIT_PAD, OPEN_MARGIN, POSE_GOOD, POSE_W_TILT, PREGRASP_CLEAR, PlanError, SIDE_BACK, SIDE_H, SLOTS, _hzv, _plan_from, _rot_n, _top_options,
    carry_plan, CARRY_CLEAR, aligned_cands, carry_seq, check_chain, fits_gripper, free_cands, grasp_height, grasp_plannable, grasp_reachable, joint_room, keep_cands,
    keep_dirs, keep_R, pad_bad, plan_approach, release_floor, side_height, slant_cands, solve_options, solve_qualified, tilt_floor, top_poses, GRIP_OFF_MIN, grip_offsets,
    SIDE_MIN_H, tip_overlap, SIDE_BACK2, memo_key, plan_memo,
)
from approach import MotionRecorder, motion_phase


class RegisterError(RuntimeError):
    """头部图像中没有找到任务涉及的物体（登记失败）。errors：逐个物体的说明。发生在运动之前。"""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("；".join(self.errors))


class RetreatBlocked(RuntimeError):
    """松开之后夹爪没有能退出放置位（deliver 的退回直线运动两次都没有下发）：夹爪仍在格里，run 中止任务、不做任何后续运动。"""


class GraspLost(RuntimeError):
    """夹紧之后物体从两指之间脱落（两指间距回到夹紧目标）。"""


GRASP_FORCE_MIN = 0.8              # 夹持力不低于该值即判为夹到 N
HELD_GAP = 0.004                   # 稳定后的两指间距比夹紧目标宽出该值以上（被物体挡住）即判为夹到 m
LOST_GAP = 0.002                   # 搬运途中两指间距与夹紧目标之差小于该值即判为物体已脱落 m

HOLD_FORCE_SAFE = 2.0              # 夹持物体时任务因错误停止后的夹持力 N


def ease_hold(svc, arm: str, what: str = "物体") -> str:
    """夹持物体时任务因错误停止：把夹持力降到 HOLD_FORCE_SAFE 并按最近一次夹紧目标重新下发，返回给操作员的提示。
    以 5 N 长时间堵转会触发夹爪电机过温保护（2026-11-13 左夹爪夹着小车停了约 8 分钟后过温、失能）。下一次夹紧时恢复原夹持力。"""
    a = svc.arm(arm)
    be = a.backend
    try:
        old = float(be.gripper_force_n)
        if old > HOLD_FORCE_SAFE:
            svc._grip_force_cfg = dict(getattr(svc, "_grip_force_cfg", {}) or {}, **{arm: old})
            be.gripper_force_n = HOLD_FORCE_SAFE
            g = _grip_target(svc, arm, any_age=True)
            a.set_gripper(float(np.asarray(a.get_joints(), float)[7]) if g is None else g, wait=False)
        note = f"夹持力已降到 {HOLD_FORCE_SAFE:.0f} N"
    except Exception as e:  # noqa: BLE001
        note = f"降低夹持力失败：{type(e).__name__}: {e}"
    return (f"{arm} 夹爪仍夹着 {what}（{note}）。请尽快接住物体，然后执行 ./mac/rb.sh gripper arm={arm} open=1 execute=true 张开夹爪；"
            f"长时间夹持会使夹爪电机过温")


def _restore_force(svc, arm: str):
    cfg = (getattr(svc, "_grip_force_cfg", {}) or {}).pop(arm, None)
    if cfg is not None:
        svc.arm(arm).backend.gripper_force_n = cfg


FORCE_RANGE = (1.0, 5.0)           # 每件物体可指定的夹持力范围 N（AGX 夹爪；5 N 为 robot_utils 缺省值）


def grip_force_default(svc, arm: str) -> Optional[float]:
    """服务启动时的夹持力（--gripper-force，记录在 svc.grip_force_default）；没有记录时取后端当前值，后端没有该属性时为 None。"""
    d = (getattr(svc, "grip_force_default", None) or {}).get(arm)
    return float(d) if d is not None else getattr(svc.arm(arm).backend, "gripper_force_n", None)


def set_grip_force(svc, arm: str, force_n=None) -> Optional[float]:
    """设置之后下发的夹爪指令所用的夹持力（后端属性 gripper_force_n，每次开合指令读取）；None 取启动时的缺省值。返回实际值；
    后端没有夹持力属性（Mock 等）时不设置，返回 None。"""
    be = svc.arm(arm).backend
    if not hasattr(be, "gripper_force_n"):
        return None
    f = grip_force_default(svc, arm) if force_n is None else float(np.clip(float(force_n), *FORCE_RANGE))
    be.gripper_force_n = f
    return f


def close_and_check(svc, arm: str, close_w: float, force_n=None) -> dict:
    """闭合到 close_w 并判断是否夹到：等夹爪宽度稳定（0.15 s 内变化小于 0.5 mm，最多 1.5 s）后读取宽度与夹持力。
    夹持力不低于 GRASP_FORCE_MIN，或稳定后的宽度比目标宽度大 HELD_GAP 以上（被物体挡住），判为夹到。
    force_n：这一件的夹持力 N（物体清单的 force_n；None 为启动时的缺省值），夹持期间保持，放下后由 take 恢复缺省值。"""
    t0 = time.time()
    _restore_force(svc, arm)                                # 先前因错误降低的夹持力恢复为配置值
    set_grip_force(svc, arm, force_n)
    set_grip(svc, arm, close_w)                             # 记录夹紧指令：夹持状态的运动保持该目标
    hist = []
    while time.time() - t0 < 1.5:
        hist.append((time.time(), svc._width(arm)))
        rec = [w for t_, w in hist if t_ >= time.time() - 0.15]
        if time.time() - t0 > 0.2 and len(rec) >= 3 and max(rec) - min(rec) < 0.0005:
            break
        time.sleep(0.02)
    width = svc._width(arm)
    force = abs(float(svc.gripper_health(arm).get("force_n") or 0.0))
    grasped = bool(force >= GRASP_FORCE_MIN or width - close_w >= HELD_GAP)
    return {"width": width, "force": force, "grasped": grasped, "seconds": time.time() - t0}


EMPTY_FRAC = 0.3                   # 闭合后两指间距不到预计夹持宽度的该比例、且相差 EMPTY_GAP 以上时判为没有夹到（empty_close）
EMPTY_GAP = 0.02                   # m


def empty_close(width: float, w_expect: float) -> bool:
    """硬物体闭合后两指间距 width 远小于预计的夹持宽度 w_expect（不到 EMPTY_FRAC 且相差 EMPTY_GAP 以上）：两指之间没有物体。
    薄物体（预计宽度小）不受影响：w_expect < EMPTY_GAP / (1 − EMPTY_FRAC) ≈ 2.9 cm 时恒为 False。软物体与捏取不适用（调用方排除）。"""
    return bool(width < EMPTY_FRAC * float(w_expect) and float(w_expect) - width > EMPTY_GAP)


def grasp_held(svc, arm: str, close_w: float, width0: float) -> bool:
    """夹紧之后物体是否仍在两指之间。夹紧时两指被物体挡在 width0（比夹紧目标 close_w 宽 HELD_GAP 以上）：物体脱落后两指会
    闭合到 close_w，间距与 close_w 之差小于 LOST_GAP 即判为脱落。夹紧时只凭夹持力判为夹到的薄物体（width0 − close_w <
    HELD_GAP）无法用间距区分，一律返回 True。只用两指间距，不用运动中的夹持力读数。"""
    if width0 - close_w < HELD_GAP:
        return True
    return bool(svc._width(arm) - close_w >= LOST_GAP)


CLOSE_MARGIN = 0.03               # 夹紧目标宽度 = 夹持宽度 − 该值


def retreat(svc, arm: str, back, R, speed=None) -> str:
    """没有夹持物体时从物体附近退出：先到 back（TCP 位置，姿态由 solve_options 在 free_cands 中选择，不要求保持 R），
    不可达或路径不通过时改为直接回 home（关节空间，robot_utils 规划路径）。返回采用的方式。

    此前固定用姿态 R 后退 / 抬高，位姿无解时整个任务终止（2026-11-13 橙子：没夹到之后抬高 8 cm 的逆解 21 次不收敛）。"""
    q_now = np.asarray(svc.arm(arm).get_joints(), float)[:7]
    for o in solve_options(svc, arm, free_cands(svc, arm, back, R), q_now, good=POSE_GOOD)[:3]:
        try:
            checked_move(svc, arm, o["pose"], speed, wait=True, q_goal=o["q"])     # 以选出的关节解为目标，不重新求逆解
            return f"后退（{o['label']}）"
        except Exception:  # noqa: BLE001
            continue
    go_home(svc, arm, speed)
    return "回 home"


def retreat_point(e: dict, c, h_g: float, R, mode: str, n) -> np.ndarray:
    """松开之后的后退点（TCP）：顶部下抓为物体上方的预抓取高度；侧向为沿接近方向退到指尖离物体表面 SIDE_BACK。"""
    c = np.asarray(c, float)
    if mode == "side":
        return c + h_g * n - (0.5 * max(float(e["length"]), float(e["width"])) + SIDE_BACK) * R[:, 0]
    return c + (float(e["height_upper"]) + PREGRASP_CLEAR) * n


def put_back(svc, arm: str, grasp_pose, open_w: float, speed=None, below=0.0, q_goal=None) -> bool:
    """夹着物体时搬运失败：回到抓取位（当前位置 → 抓取位，经 checked_move 按夹持状态检查，物体底部在 TCP 下方 below；below 也可以是
    法兰系中随夹爪转动的悬挂段，见 motion.hang_points）并张开夹爪。
    成功返回 True。抓取位是刚离开的位置，返回的路径通常可行；不可行时返回 False，由调用方按夹持状态停止。
    q_goal：抓取位已规划的关节解（回到离开时的同一构型，不重新求逆解）。"""
    try:
        checked_move(svc, arm, grasp_pose, speed, wait=True, holding=True, below=below, q_goal=q_goal, detour=False)
        set_grip(svc, arm, open_w)
        time.sleep(0.3)
        return True
    except Exception:  # noqa: BLE001
        return False


SKEW_MIN = np.radians(5.0)         # 开合方向偏离“垂直于长边”不足该值时不按偏斜夹持处理 rad（长边方向估计自身的误差量级）
SKEW_MAX = np.radians(45.0)        # 偏离超过该值时两指更接近夹在长边的两端，物体不会被带正：仍按“物体随夹爪刚性转动”处理 rad
SKEW_RESIDUAL = 1.0 / 3.0          # 偏斜夹持带正之后，物体长边相对“垂直于开合方向”的残余偏斜的上界 = 该比例 × 抓取时的偏斜角（15° → 5°，
#                                    30° → 10°）。假设值，没有实机数据：平面指面夹住直侧面的刚性物体时贴合是稳定状态，残余来自侧面不直（圆角、
#                                    弧面）与桌面摩擦；须用实机的偏斜抓取核对（夹紧后的两指间距、放入后的朝向）
SKEW_W_TOL = 0.0015                # 偏斜核对的宽度容差的下限 m（_take）；容差 = max(该值, SKEW_W_REL × 末段测宽)
SKEW_W_REL = 0.06                  # 偏斜核对的宽度容差相对末段测宽的比例：腕部闭环的宽度估计相对真值 −6% ~ +2%（2026-11-25 眼镜盒末段测宽
#                                    44.0 mm、真值 51 mm，−14%）。带正 / 没有带正两种假设的预计间距相差不足 2 倍容差时不作判断；判为没有带正
#                                    还须超过两者中点与“带正时的间距 + 容差”。此前固定 3 mm 且没有“可区分”的条件
SKIP_PSI_TOL = np.radians(5.0)     # 重试排除的姿态（t["skip_poses"]）与候选的开合方向相差该值以内视为同一姿态（两次的长边估计不同，不能精确比较）


def yaw_inflate(length: float, width: float, unc: float) -> tuple:
    """占地 length × width 的物体绕竖直轴的朝向有 ±unc（rad）的不确定度时，按名义朝向放置所须留出的占地（各朝向的并集的外接矩形）。"""
    c_, s_ = float(np.cos(unc)), float(np.sin(abs(unc)))
    return float(length) * c_ + float(width) * s_, float(width) * c_ + float(length) * s_


def upright_dims(length: float, width: float, sk: dict) -> tuple:
    """立起放入的选格尺寸与偏斜夹持的残余转角：(长, 宽, 残余转角 rad)。长、宽取物体本身的占地（不按朝向不确定度外扩），残余转角为
    skew_grasp 的 "unc"（不按偏斜处理时为 0），由 slot_place 的 yaw_unc 从允许的横滚角中扣除。

    机理：平放夹住时物体长边绕竖直轴的残余偏斜，在立起（绕开合方向转 90°）之后变为物体绕“抓取时的竖直方向”（释放时为水平、垂直于
    开合方向的轴 b）的转动，即悬挂方向沿开合方向的偏离，与 slot_place 中绕 b 的横滚同一方向；立起后的占地（宽 × 厚）不因它变大。
    此前按平放占地外扩后的宽作为立起后的宽：2026-12-01 16:28 实机灰色眼镜盒（闭环估计 14.9 × 5.8 × 5.2 cm）偏斜夹持 +14.6°（±4.9°），
    立起后的宽由 5.8 cm 外扩为 7.0 cm，3 号格（81.5 × 77.5 mm）的 across 方向每侧余量不足 4 mm 而不予考虑、axis 方向的允许倾角降到 4.5°，
    右臂在空托盘上方没有可达的释放姿态。"""
    return float(length), float(width), (float(sk["unc"]) if sk.get("skew") else 0.0)


def skew_grasp(e: dict, R, n, rigid: bool = False) -> dict:
    """顶部下抓时开合方向相对“垂直于估计 e 的长边”偏斜的处理：{"skew": 偏斜角 rad（带符号；不按偏斜处理时为 0）, "axis": 夹紧后物体长边
    的名义方向（基座系水平单位向量）, "unc": 夹紧后物体长边绕竖直轴的朝向不确定度 rad}。

    有明确长边的物体（target.elongated）、偏斜角在 SKEW_MIN ~ SKEW_MAX 之间时按偏斜夹持处理：两指闭合时各以指面的一条边先接触物体的
    长侧面，力偶使物体在桌面上转动，直到侧面贴住指面（带正）。据此：
      闭合宽度：夹紧目标按垂直于长边的宽度（带正后的两指间距）计，下探前的张开宽度按偏斜方向上的夹持宽度（target.grip_span）计，
               见 grasp_params；
      夹紧后的朝向：物体长边的名义方向取“垂直于开合方向”（带正到位），不再按“物体随夹爪刚性转动”沿用抓取前的长边方向；放置朝向
               （slot_place 的 delta、立起时的长边方向）与抓取点到物体中心的偏移都按该方向计算；
      不确定度：残余偏斜不超过 SKEW_RESIDUAL × |偏斜角|。平放时选格尺寸按该不确定度外扩（yaw_inflate，_take 的 fit_for）：每侧余量、
               允许的释放倾斜与落定模型的物体外形都按外扩后的占地计算；立起放入时占地不外扩，残余偏斜从允许的横滚角中扣除（upright_dims，
               slot_place 的 yaw_unc）；
      核对：带正（残余偏斜为上界）与没有带正（随夹爪刚性转动）两种假设下预计的两指间距相差不少于 2 倍容差（max(SKEW_W_TOL,
               SKEW_W_REL × 末段测宽)）时，夹紧后的间距更接近“没有带正”（超过两者中点，且超过带正的间距 + 容差）判为没有带正，带格的放置目标不搬运：张开夹爪、后退，
               按没有夹到返回（_take；重试时换抓取姿态）。两者相差不足时宽度估计的误差足以掩盖差别，不作判断。
      是否有明确的长边：调用方按抓取点处实测的宽度修正估计的短边（skew_basis）。
    rigid 为 True（捏取、软物体、侧向抓取：没有“侧面贴住指面”的带正）或不满足上述条件时 skew、unc 为 0，axis 为 e 的长边方向。"""
    n = np.asarray(n, float)
    ax = _hz(e["axis"], n)
    out = {"skew": 0.0, "axis": ax, "unc": 0.0}
    if rigid or not elongated(e):
        return out
    c_g = _hz(np.asarray(R, float)[:, 2], n)
    phi = grip_skew(e, c_g, n)
    if not SKEW_MIN <= abs(phi) <= SKEW_MAX:
        return out
    ax_al = np.cross(c_g, n)                                 # 垂直于开合方向的水平方向
    return {"skew": float(phi), "axis": ax_al if float(ax_al @ ax) >= 0 else -ax_al, "unc": SKEW_RESIDUAL * abs(float(phi))}


def grasp_params(svc, arm: str, r: dict, round_obj: bool = False, fp: Optional[dict] = None) -> dict:
    """由闭环接近的结果 r（run 的返回值）得到抓取参数（take 与 grasp_test 共用）：
    w 夹持宽度（两指接触物体时的间距）、w_flush 垂直于长边的宽度（顶部下抓取两指之间俯视测得的短边）、skew 开合方向的偏斜角（skew_grasp）、
    base_w 下探前的基本张开宽度（w + 2 × OPEN_MARGIN）、close_w 夹紧目标（w_flush − CLOSE_MARGIN：宽度高估时仍能夹住）、h_g 抓取位 TCP 的高度。
    顶部下抓：不偏斜时 w = w_flush；偏斜夹持时 w 为该方向上指面条带内的截面宽度（target.grip_span，宽取 w_flush、长与长边方向取估计），
    物体被带正后两指间距回到 w_flush。侧向抓取：w = w_flush = 估计的整件外接矩形在开合方向上的投影（target.extent_along）。
    没有抓取点处的测宽时：闭环估计不可信则按头部粗略占地 fp（make_target 的 "fp"）计算；round_obj（plan 标为 round）的宽度取直径（短边）。
    顶部下抓、闭环估计不可信或只看到一部分且头部占地细长时（target.head_axis），估计的长边方向与尺寸按头部占地（head_estimate），
    只采用局部长边与头部长边相差不超过 HEAD_AXIS_TOL 的测宽。
    w 放不进夹爪（poses.fits_gripper，与末段检查的 no_fit 是同一个判据）时抛出 PlanError。"""
    n, max_open = svc.calib.table_n[arm], float(svc.arm(arm).backend.gripper_max_width_m)
    e, R, fr, mode = r["estimate"], r["R"], r.get("final_rect"), r.get("mode", "top")
    sm = r.get("site_meas")
    skew = 0.0
    # 闭环估计不可信或只看到物体的一部分、头部占地细长时，估计的长边方向与尺寸改按头部占地（head_estimate，与 _take 相同）
    e, ax_h = head_estimate(e, fp, bool(r.get("trusted", True)), n) if mode == "top" else (e, None)
    # 顶部下抓的夹持宽度按抓取点处的截面（F3）：末段俯视测宽；没有时取接近途中抓取点处两侧边缘都可见的最近一次测量（site_meas）；
    # 两者都没有才按长方体估计在开合方向上的投影（长物体、弯曲物体偏大：2026-11-23 香蕉 20 × 8.3 cm 斜 25° 投影为 10.4 cm，实际截面约 3.5 cm）。
    # 偏斜角与条带截面按 grip_axis 选出的长边（F4：弯曲物体取抓取点处的局部长边）。
    # 头部占地的长边方向起作用时（ax_h），测宽所沿的局部长边与它相差超过 HEAD_AXIS_TOL 的测量不采用：测得的是混入相邻物体或背景的区域，
    # 或只看到的一部分沿错误方向的宽。2026-12-01 13:51 灰色眼镜盒（宽 62 mm）末段测宽 9.8 cm（局部长边与头部长边相差 56°），判为放不进
    # 夹爪；14:09 接近途中测得 4.9 cm（沿只看到的一部分的长边测得，与头部长边相差 66° 以上），按它张开会让手指落在物体上
    meas, off_h = None, []
    for m_, src_m in ((fr, "末段俯视测宽"), (sm, "接近途中在抓取点处测得的截面")):
        if not m_ or mode != "top":
            continue
        gap_ = None if ax_h is None or m_.get("axis") is None else axis_gap_deg(m_["axis"], ax_h, n)
        if gap_ is not None and gap_ > HEAD_AXIS_TOL:
            off_h.append(f"{src_m} {float(m_['width']) * 100:.1f} cm 所沿的局部长边与头部占地长边相差 {gap_:.0f}°，不采用")
            continue
        meas = (float(m_["width"]), m_.get("axis"), src_m)
        break
    if meas is not None:
        w = w_flush = meas[0]
        ax_g = grip_axis(e["axis"], meas[1], n)
        # 是否有明确的长边（偏斜夹持是否适用）按抓取点处实测的宽度判断（skew_basis）
        skew = skew_grasp(skew_basis(dict(e, axis=ax_g), w_flush), R, n)["skew"]
        src = meas[2] + ("（按局部长边）" if abs(float(ax_g @ _hz(e["axis"], n))) < 1.0 - 1e-9 else "")
        if skew:
            w = grip_span({"axis": ax_g, "length": max(float(e["length"]), w_flush), "width": w_flush}, np.asarray(R, float)[:, 2], n)
            src += " + 偏斜夹持的条带截面"
    else:
        # 没有抓取点处的测宽：按估计在开合方向上的投影。闭环估计不可信（r["trusted"] 为 False）时改用头部粗略占地 fp；按圆形计的物体
        # （round_obj）任何方向的宽度都是直径，取短边。2026-11-25 透明水瓶（Ø6.5 cm，plan 标 round）侧抓：闭环跟踪 33 帧都没有跟上，
        # 不可信的估计为 13.9 × 6.4 cm，按长方体投影得 15.3 cm，判为放不进夹爪，未抓取（头部占地 8.6 × 6.8 cm）
        e_w, src = e, ("侧向抓取的整件投影" if mode == "side" else "没有抓取点处的测宽，按长方体估计在开合方向上的投影")
        if fp is not None and not r.get("trusted", True):
            e_w = dict(e, length=max(float(fp["length"]), float(fp["width"])), width=min(float(fp["length"]), float(fp["width"])),
                       axis=np.asarray(fp["axis"], float))
            src += "（闭环估计不可信，按头部粗略占地）"
        elif ax_h is not None:
            src += "（闭环估计只看到了物体的一部分，按头部粗略占地）"
        if round_obj:
            Le_, We_ = sorted((float(e_w["length"]), float(e_w["width"])), reverse=True)
            w = w_flush = We_
            if Le_ > ROUND_FIT * max(We_, 1e-6):
                # 闭环估计不像圆形（侧抓时长边是高度方向，短边被遮挡或透明边缘削小）：短边偏小，张开宽度不够会在下探时推走物体。
                # 取闭环短边与头部粗略占地短边中较大者。2026-11-30 透明水瓶（Ø6.5 cm）侧抓：估计 8.2 × 3.7 cm，按 3.7 cm 张开 6.7 cm，
                # 下探时把瓶子推开，没有夹到
                Wh_ = min(float(fp["length"]), float(fp["width"])) if fp else 0.0
                w = w_flush = max(We_, Wh_)
                src += f"（圆形：估计 {Le_ * 100:.1f} × {We_ * 100:.1f} cm 不像圆形，直径取闭环短边与头部占地短边中较大者）"
            else:
                src += "（圆形：取直径）"
        else:
            w = w_flush = extent_along(e_w, R[:, 2], n)
    if off_h:
        src += "；" + "；".join(off_h)
    # 诊断：夹持宽度的来源，以及开合方向与估计长边的夹角（2026-11-23 香蕉：末段各帧都被判为截断，按 20 × 8.3 cm 的长方体投影得 10.4 cm，
    # 判为放不进夹爪；当时的记录里看不出宽度从何而来）
    cd = np.asarray(R, float)[:, 2] - (np.asarray(R, float)[:, 2] @ n) * n
    ax = np.asarray(e["axis"], float) - (np.asarray(e["axis"], float) @ n) * n
    ang = float(np.degrees(np.arccos(min(1.0, abs(float(cd @ ax)) / max(float(np.linalg.norm(cd) * np.linalg.norm(ax)), 1e-9)))))
    rec = getattr(svc, "rec", None)
    if rec is not None:
        # est_cm 为闭环估计本身；head_axis 为 True 时开合方向的夹角按头部占地的长边计（head_estimate）
        rec.event("grip_width", w_cm=round(w * 100, 1), w_flush_cm=round(w_flush * 100, 1), src=src, skew_deg=round(float(np.degrees(skew)), 1),
                  close_axis_deg=round(ang, 1), est_cm=[round(float(r["estimate"]["length"]) * 100, 1), round(float(r["estimate"]["width"]) * 100, 1)],
                  head_axis=ax_h is not None)
    if not fits_gripper(w, max_open):
        logging.getLogger("rb_server").warning("[%s] 夹持宽度 %.1f cm 放不进夹爪（来源：%s；开合方向与估计长边夹角 %.0f°，估计 %.1f × %.1f cm）",
                                               arm, w * 100, src, ang, float(e["length"]) * 100, float(e["width"]) * 100)
        raise sig.tag(PlanError(f"目标在开合方向上的夹持宽度 {w * 100:.1f} cm 放不进夹爪（张开宽度 {max_open * 100:.1f} cm，须留 {GRIP_FIT_MARGIN * 1e3:.0f} mm；"
                                f"宽度来源：{src}，开合方向与估计长边夹角 {ang:.0f}°）"),
                      "gripper_width_overflow", width_cm=round(w * 100, 1), max_open_cm=round(max_open * 100, 1), width_source=src)
    return {"w": w, "w_flush": w_flush, "w_meas": meas is not None, "skew": float(skew), "base_w": min(max_open, w + 2 * OPEN_MARGIN),
            "close_w": max(w_flush - CLOSE_MARGIN, 0.003), "h_g": side_height(e) if mode == "side" else grasp_height(e, R, n)}


def skew_basis(e: dict, w_meas: Optional[float]) -> dict:
    """判断偏斜夹持是否适用（skew_grasp 的 elongated）所用的估计：短边取闭环估计与抓取点处实测宽度 w_meas（末段俯视测宽，没有时为
    None）中较大者。闭环估计的短边偏小时，近似方形的物体会被当作有明确长边：2026-11-25 人偶估计 3.6 × 2.4 cm、末段测宽 3.5 cm，
    按偏斜 −15° 处理，夹紧后两指间距 40.5 mm 超出“带正后”的上限 39.6 mm，判为没有带正而松开重抓。"""
    if w_meas is None:
        return e
    return dict(e, width=max(float(e["width"]), float(w_meas)))


PINCH_WIDTH = 0.05                 # 捏取（grasp = "pinch"）缺省的张开宽度 m
PINCH_DEPTH = 0.015                # 捏取缺省的指尖低于顶面的深度 m
PINCH_CLOSE = 0.0                  # 捏取的夹紧目标宽度 m：完全闭合，由夹持力限制。用过一半的纸巾包顶面是两层叠在一起的塑料膜，厚度不足
                                   # 1 mm；目标 4 mm / 1 mm 时两指无阻挡地合到目标、夹持力 0.1~0.2 N，判为没夹到（2026-11-16 共 8 次）。
                                   # 空夹完全闭合时间距 0.00~0.03 mm、夹持力读数 |F| ≤ 0.05 N（两臂实测），低于 GRASP_FORCE_MIN，不会误判


PINCH_STEP = 0.02                  # 捏取空夹后原地再下探的深度 m（见 _take）
PINCH_RETRY = 2                    # 捏取空夹后原地加深重试的次数上限
PINCH_FLOOR = 0.015                # 加深时 TCP 距桌面的下限 m
PINCH_EMPTY_W = 0.003              # 闭合后两指间距不超过该值视为空夹（两指之间没有东西）

# 夹沿口（grasp = "rim"）：开口的圆形容器（碗、宽口杯）直径超出夹爪量程时，一指伸进容器、一指在外，沿半径方向闭合夹住器壁。
# 2026-12-05 new_4090：木碗（直径约 12 cm）按整体夹持宽度 11.0~13.2 cm 三次被判为放不进夹爪（张开 10 cm）；捏取落在碗心，两指闭合到 2.7 mm 没有夹到
RIM_OPEN = 0.05                    # 夹沿口的张开宽度 m
RIM_IN = 0.012                     # 抓取点（两指中点）在外沿以内的距离 m：外侧手指距外沿 RIM_OPEN / 2 − RIM_IN = 13 mm，内侧手指在外沿以内 37 mm
RIM_DEPTH = 0.025                  # 指尖低于沿口（估计的顶面）的深度 m
RIM_TIP_MIN = 0.01                 # 指尖至少低于模型高度范围下限的距离 m（顶面估计偏高时仍夹住器壁）
RIM_FORCE = 4.0                    # 夹沿口缺省的夹持力 N（plan 的 force_n 优先）：物体悬在夹持点一侧，绕夹持点的力矩比居中夹持大
RIM_TURNS = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0)   # 沿口抓取点的方位：当前开合方向绕竖直轴转过的角度 °（依次尝试；每个方位先试离基座近的一侧）


def is_rim(o: Optional[dict]) -> bool:
    """plan 物体指定夹沿口（grasp = "rim"）。"""
    return (o or {}).get("grasp") == "rim"


def pinch_like(o: Optional[dict]) -> bool:
    """plan 物体按捏取的流程执行（不按整体宽度夹持、完全闭合由夹持力限制）：捏取与夹沿口。"""
    return (o or {}).get("grasp") in ("pinch", "rim")


def target_marks(svc, arm: str, grip: dict, pinch: bool) -> dict:
    """目标上与夹持方式有关的标记（写入 make_target 的返回值，规划用的估计随之携带，见 target.grip_flags）：
    soft 软物体（grip["soft"]）、pinch 捏取（含夹沿口）、pinch_w 捏取的张开宽度（与 pinch_params 相同；夹沿口为 RIM_OPEN）、round 圆形物体
    （plan 的 round；approach.run 据此不做接近途中的转向长边）。"""
    max_open = float(svc.arm(arm).backend.gripper_max_width_m)
    w = RIM_OPEN * 100 if is_rim(grip) else grip.get("pinch_width_cm", PINCH_WIDTH * 100)
    return {"soft": bool(grip.get("soft")), "pinch": bool(pinch), "round": bool(grip.get("round")),
            "pinch_w": float(np.clip(0.01 * float(w), 0.02, max_open))}


def pinch_params(svc, arm: str, r: dict, grip: dict) -> dict:
    """捏取的抓取参数：软包装（湿巾、纸巾包等）整体宽于夹爪量程时，由模型指定捏取（"grasp": "pinch"），或物体标为软物体
    （"soft": true）且宽度超出量程时由 take 自动改用；两指张开 pinch_width_cm 落在顶面上、指尖压入顶面以下 pinch_depth_cm，
    完全闭合（由夹持力限制）把表面的塑料膜或布料夹住。不检查物体宽度。"""
    n, max_open = svc.calib.table_n[arm], float(svc.arm(arm).backend.gripper_max_width_m)
    e = r["estimate"]
    w = float(np.clip(0.01 * float(grip.get("pinch_width_cm", PINCH_WIDTH * 100)), 0.02, max_open))
    depth = 0.01 * float(grip.get("pinch_depth_cm", PINCH_DEPTH * 100))
    h_g = max(float(e.get("height_top", e["height"])) - depth, 0.0)
    return {"w": w, "base_w": w, "close_w": PINCH_CLOSE, "h_g": h_g}


def rim_params(svc, arm: str, r: dict) -> dict:
    """夹沿口的抓取参数：张开 RIM_OPEN、完全闭合（由夹持力限制）；指尖低于沿口 RIM_DEPTH。沿口高度取估计的顶面，限制在模型给的高度范围内
    （thick_lo / vlm_hi，_take 写入估计），且指尖至少低于范围下限 RIM_TIP_MIN；不低于桌面以上 PINCH_FLOOR（外侧手指在容器外，另加 table_lift）。
    抓取点的水平位置与开合方向见 _take 的 rim_sites。"""
    e = r["estimate"]
    top = float(e.get("height_top", e["height"]))
    lo, hi = e.get("thick_lo"), e.get("vlm_hi")
    if lo is not None and hi is not None:
        top = float(np.clip(top, float(lo), float(hi)))
    h_g = top - RIM_DEPTH
    if lo is not None:
        h_g = min(h_g, float(lo) - RIM_TIP_MIN)
    h_g = max(h_g, PINCH_FLOOR + float(e.get("table_lift") or 0.0))
    return {"w": RIM_OPEN, "base_w": RIM_OPEN, "close_w": PINCH_CLOSE, "h_g": float(h_g)}


def grasp_mode(o: dict) -> str:
    """plan 物体的抓取方式 → take 的 mode：grasp = "pinch" / "rim" 为捏取（夹沿口按捏取的流程执行，抓取点另选在沿口上）；approach = "top" / "side"
    为优先采用的抓取方向（不可行时按原有规则回退：顶抓的搬运不通过时改侧抓（SIDE_FALLBACK），侧抓跟踪不可信时检查顶抓（SIDE_TO_TOP））；
    其余为 "auto"（由程序选择）。"""
    if pinch_like(o):
        return "pinch"
    ap = (o or {}).get("approach")
    return ap if ap in ("top", "side") else "auto"


def take(svc, arm: str, t: dict, dest: dict, drop: int = 0, obstacles=(), speed=None, mode: str = "auto", grip=None,
         pre: Optional[dict] = None, on_carry=None, slot: Optional[int] = None, hint: Optional[int] = None, avoid=(), avoid_need=None,
         budget: Optional[float] = None, top_probe=None, veto=None) -> dict:
    """闭环接近 → 下探 → 夹紧 → 竖直抬起 → 移到放置位上方 → 释放。dest：放置目标（dest.py；容器由 dest.container(名称, 观察容器
    得到的估计) 构造，带格位的托盘由 dest.from_model 构造），slot 为其放置位的序号，drop 为该放置位内的第几次落点
    （见 poses.carry_plan）。松开方式：容器为“物体底部高出沿口后松开”（"above_rim"）；带模型的放置位为“到放置位正上方后
    竖直下放再松开”（"lower"，见 slot_place 与 deliver）。带模型的放置目标 slot 缺省为 None：闭环接近结束后按选格尺寸（fit_size：
    实测与头部粗略占地逐维取较大者）选一个放得进的空放置位（dest.choose_slot；hint 为用户指定或任务开始时分配给这件物体的放置位 id，
    放得进时优先，avoid 为分配给其他尚未放入的物体的放置位 id），没有时不抓取。选定的放置位放得进、但搬运 / 释放 / 下放的规划
    （含备选姿态与偏离中心的抓取点）不通过时，按选格的候选顺序改试其他放得进的空放置位（未分配给其他尚未放入的物体者优先），
    至多 SLOT_RETRY 个，每放弃一个记录事件 slot_rejected（原因、下一个改试的放置位）；全部不通过才抛出 PlanError。结果的 "slot_id"
    为所用放置位的 id，"slots_rejected" 为被放弃的放置位与原因（没有改试时不给出）。调用方给出 slot 时不改试。

    抓取位 TCP 的高度见 grasp_height；搬运高度使物体底部高出容器高度上界 CARRY_CLEAR，在该高度直接释放（手指不伸进容器）。
    结果的 released=True 表示已放入容器。没有夹到、或夹紧后物体脱落（dropped=True）时张开夹爪并返回 released 为假。
    抛出的异常带有 skip_ok（没有夹持物体，可以跳过这一件）与 kind（"plan"：规划 / 路径检查不通过，换一条臂或场景变化后可能可行；
    "other"：识别、跟踪等其他原因）；夹着物体且放回失败时带有 holding。
    grip：模型对这一件的抓取指导（物体清单中的字段）：force_n 夹持力 N（1~5，缺省为启动时的值：易变形的空瓶、软包装用小值，
    装水的瓶子等重物用大值）；mode = "pinch" 时为捏取，pinch_width_cm / pinch_depth_cm 见 pinch_params。
    pre：预先算好的接近规划（plan_next，见 approach.run）；其 "carry"（pre_carry 的结果）给出时到位后先复核预先求得的放置位与抓取姿态（见 _take）。
    budget：预抓取位规划的时间预算 s（缺省 PLAN_BUDGET_S），用完且没有可行解时异常带 deferrable（见 _take、run 的 PLAN_FIRST_S）。on_carry(q_release, w_release, placed)：搬运序列检查通过、开始抬起之前调用一次，
    给出释放位的关节解、释放后的两指间距与本件放入后的预计状态（placed：dest、slot、slot_id、estimate、upright、below、bottom_h；
    run 据此在搬运期间预先规划下一件，并把本件放入后会登记的障碍物计入）；其中的异常不影响本件。
    top_probe()（SIDE_TO_TOP，只由 run 给出）：侧向接近的闭环跟踪不可信时调用，返回 (顶部下抓的预先规划结果或 None, 不可行的原因)；
    得到结果时退回侧向后退点、不抓取，抛出带 to_top（该结果，作为改用顶部下抓时 take 的 pre）的 PlanError。
    veto(slot_id, top)（只由 run 给出）：执行时改选放置位（不是 hint）时的否决条件：本件放进该放置位、按顶端 top 登记为障碍物后，是否挡住
    其他尚未放入的物体（搬运高度抬到没有逆解，或释放位避不开它），返回说明或 None；见 _take 的 select_slot / sol_slot 与 run 的 slot_veto。
    """
    t0 = time.time()
    grip = dict(grip or {})
    try:
        dst.check(dest)
        if slot is None and dest.get("release") != "lower":
            slot = 0
        if slot is not None:
            dst.slot_of(dest, slot)
        out = _take(svc, arm, t, dest, drop, obstacles, speed, t0, mode, grip, pre, on_carry, slot, hint, avoid, avoid_need, budget=budget,
                    top_probe=top_probe, veto=veto)
        set_grip_force(svc, arm, None)                      # 放下或没有夹住：恢复缺省夹持力
        return out
    except Exception as e:
        svc._plan_memo = None                               # 规划中途抛出异常：清除规划期间的结果缓存（poses.plan_memo），不带到之后的规划
        if not getattr(e, "holding", False):
            e.skip_ok = True                                # 没有夹持物体：可以跳过这一件
            e.kind = "plan" if isinstance(e, (PlanError, PathError)) else "other"
            set_grip_force(svc, arm, None)
        raise


ALT_TRY = 6                        # 末段修正后下探或搬运路径不通过时，按代价依次尝试的备选抓取姿态个数上限
SLOT_SWAP_MIN = 0.5                # 放入后的格位核对：记录的格变化比例低于该值、另一个空格不低于该值时可改判为错位（slot_check）
SLOT_SWAP_RATIO = 4.0              # 同上：另一个空格的变化比例须不低于记录的格的该倍数
SIDE_FALLBACK = True               # 顶部下抓的搬运序列（抬起位 → 释放位）规划不通过、尚未抓取时，回 home 改用侧向抓取重试一次（高度不低于
#                                    poses.SIDE_MIN_H、不是软物体或捏取的物体）。侧抓时物体在 TCP 下方只有约半高，释放位比顶抓低（水瓶约低 9 cm）。
#                                    2026-11-24 实机（任务 154013）：水瓶顶抓的释放位 TCP 35.2 cm 不可达，未抓取即放弃
TOP_IMG_SCORE = 0.6                # 放入后的图像核对判为伸出沿口时，多视角表面高度的重合度不低于该值才按测得的高度降低登记（run 的 top_check）
TOP_IMG_MARGIN = 0.025             # 同上：登记的顶端 = 沿口最低处 + 测得的伸出高度 + 该余量 m


def checked_foot(foot: Optional[dict], how: str, picked: Optional[dict], s: dict, lowered: bool) -> Optional[dict]:
    """放入后的图像核对（run 的 top_check，slot_top_decide 的结论 how / picked）对登记占地（dest.placed_obstacle 的 foot）的修改；不修改时
    返回 None。s：该格（长 "length"、宽 "width"）；lowered：登记的顶端是否已降低。
      "slid" 且顶端已降低：斜躺，占地取整个开口，沿口以上伸出开口的范围（"reach"，[−x, +x, −y, +y]）取所选候选的；
      "ambiguous"（分辨不出是否滑倒，顶端保持原登记）：伸出范围按相符的斜躺候选登记，与原登记各侧取较大者，占地不变（原来没有占地时取整个
      开口）。此前保持原登记、伸出量为 0：2026-12-03 16:11 实机，1 号、3 号格的细长遥控器判为 ambiguous（相符候选伸出 1.1~3.3 cm），
      实际斜靠伸向 2 号格，随后眼镜盒立起放入 2 号格时下放受阻。
    伸出范围由释放高度使用（slot_place 的 near_lift：夹爪在其上方时须高出登记顶端），被夹持物体的路径检查不使用（取舍见
    dest.placed_obstacle）。"""
    if picked is None:
        return None
    full = {"cx": 0.0, "cy": 0.0, "lx": float(s["length"]), "ly": float(s["width"])}
    if how == "slid" and lowered:
        return dict(full, over=max(picked["reach"]), reach=list(picked["reach"]))
    if how == "ambiguous" and max(picked["reach"]) > 0:
        f_ = dict(foot or dict(full, over=0.0))
        f_["reach"] = [max(float(a_), float(b_)) for a_, b_ in zip(f_.get("reach") or [0.0] * 4, picked["reach"])]
        f_["over"] = max(float(f_.get("over") or 0.0), max(f_["reach"]))
        return f_
    return None


def slot_top_decide(top0: float, rim: float, protrude: str, surface: Optional[dict], cands: Optional[list], *, upright: bool) -> dict:
    """放入后的图像核对（run 的 top_check）对登记顶端的判定。top0：原登记的顶端（相对桌面）；rim：该格沿口的最低处；protrude：
    opening.protrude 的结论（"yes" / "no" / "unknown"）；surface：opening.cavity_state 的 "surface"（{"views", "score", "top": 物体表面
    最高处相对沿口的高度}）或 None；cands：立起放入时落定模型的各候选状态（settle.candidates；平放的物体为 None）；upright：是否立起放入。
    平放（保持桌面上的摆放姿态）的物体不按测得的高度调低登记（"measured" 只用于立起放入的物体，其余情形与立起相同）：平放的物体不会倒下，
    登记的竖直尺寸来自闭环估计与 plan 的高度范围（flat_vert），而图像测得的表面对透明物体偏低。2026-12-01 实机：透明水瓶（实际高约
    21.5 cm）平放进 5 号圆格，按 20.4 cm 登记，图像测得沿口以上 3.2 cm（重合度 0.74），登记降到 16.5 cm；左臂随后把电视遥控器立起放进
    4 号格时手腕从水瓶上方经过，下放途中跟踪偏差超限、夹着遥控器停下。
    返回 {"top": 新的登记顶端, "decided", "top_min": 物体在该格内几何上能达到的最低顶端或 None, "picked": settle.choose 的结果或 None}。
    图像的结果只在与某个候选状态相符时采用，不直接按测得的高度登记（"decided"）：
      "below_rim"   图像判为没有伸出，且物体在该格内几何上可以低到沿口（top_min ≤ rim + settle.CHOOSE_TOL，或没有候选状态）：降到 rim；
      "impossible"  图像判为没有伸出，而 top_min 高于沿口：判断有误，不采用，保持原登记；
      "slid"        多视角测到物体表面（至少两个视角、重合度 ≥ opening.TRI_MIN），测得的顶端与“滑倒后斜躺”的某个候选状态相符
                    （settle.choose）：降到该状态的顶端上界（不低于测得值、不高于原登记）。
                    2026-11-25 实机：细长遥控器立起放进 3 号格后滑倒，按“斜靠”登记 17.1 cm，测得沿口以上 1.9 cm（12.0 cm，重合度 0.48）；
                    灰色眼镜盒在 1 号格斜躺、一端搭在前沿口上，登记 16.9 cm，测得 2.0 cm（10.5 cm，重合度 0.33）；两件的登记挡住了相邻格的下放。
                    重合度门限 TOP_IMG_SCORE 不适用于这一分支，也不能靠降低它解决：同一晚电视遥控器（立着，伸出约 9.5 cm）测得 3.4 cm、
                    重合度 0.40，与两件斜躺的物体无法按重合度区分；它在 4 号格内斜躺时顶端也不低于 17.3 cm，测得的 13.5 cm 与任何候选状态
                    都不相符，保持原登记；
      "ambiguous"   与斜躺的候选相符，但落定模型判为直立、重合度低于 TOP_IMG_SCORE，且相符的候选同时有靠长边格壁与靠短边格壁的（两类斜躺
                    的倾角与顶端相差很大，测得值都符合说明它分辨不出状态）：不改判为滑倒，保持原登记（picked 照记，不采用）。2026-12-02 10:59
                    实机：电视遥控器立着放进 1 号格（落定模型直立，顶端 22.6 cm），测得沿口以上 7.2 cm（重合度 0.42），同时符合四面格壁的
                    斜躺，被判为 "slid"：登记的占地向四周伸出开口 4.6~5.9 cm，相邻 5 号格的纸巾包 30 种释放姿态全部被相邻避让剔除。
                    11-25 灰色眼镜盒（真的滑倒，落定模型也判为直立，重合度 0.33）只与两侧长边格壁（±x）相符，照旧判为 "slid"；
      "measured"    重合度不低于 TOP_IMG_SCORE：登记的顶端取“沿口 + 测得的伸出高度 + TOP_IMG_MARGIN”与原登记值中较低者。落定模型对斜靠 /
                    倒下的物体按最高的可能姿态登记（2026-11-24 实机任务 220418：灰色眼镜盒斜靠在 3 号格，登记 18.0 cm，图像测得伸出沿口
                    1.4 cm（重合度 0.78），水瓶放进相邻圆格的下放与细长遥控器的释放构型都被它挡住）。重合度低的测量不采用（同次电视遥控器
                    0.52，测得 1.9 cm，实际伸出约 8 cm）。2026-11-25 起不低于 top_min：竖直方向较长的物体测得的高度偏低（见 settle.choose），
                    而物体在该格内不可能低于 top_min（上例 161 mm 的灰色眼镜盒在 3 号格内斜躺时顶端不低于 14.6 cm，按测得值登记为 14.0 cm）；
      "kept"        其余（测得值低于全部候选 CHOOSE_TOL 以上：测量低估；高于斜躺的候选：仍立着；没有测到表面）：保持原登记。"""
    cands = cands or []
    t_min = stl.lowest_top(cands)
    seen = surface is not None and len(surface.get("views") or ()) >= 2
    score = float(surface.get("score") or 0.0) if seen else 0.0
    out = {"top": float(top0), "decided": "kept", "top_min": t_min, "picked": None}
    if protrude == "no":
        if t_min is not None and t_min > float(rim) + stl.CHOOSE_TOL:
            out["decided"] = "impossible"
        else:
            out.update(top=float(rim), decided="below_rim")
        return out
    if seen and score >= opening.TRI_MIN and t_min is not None:
        out["picked"] = stl.choose(cands, float(rim) + float(surface["top"]))
    if out["picked"] is not None and upright and cands and cands[0].get("state") == "upright" and score < TOP_IMG_SCORE \
            and {str(w_)[-1:] for w_ in out["picked"]["walls"]} >= {"x", "y"}:
        out["decided"] = "ambiguous"                        # 分辨不出是否滑倒：保持原登记（见上方说明）
    elif out["picked"] is not None:
        out.update(top=min(float(top0), float(out["picked"]["top"])), decided="slid")
    elif seen and score >= TOP_IMG_SCORE and upright:
        out.update(top=min(float(top0), max(float(rim) + float(surface["top"]) + TOP_IMG_MARGIN, t_min if t_min is not None else 0.0)),
                   decided="measured")
    return out


HEAD_FIX = True                    # 按带模型的托盘补偿头部外参的姿态（run 的 locate_models）。False：不补偿，使用标定文件的值
HEAD_FIX_MIN = 0.005               # 头部对齐与腕部对齐的托盘位置相差不足该值（m，路径检查的 NEAR_MARGIN）时不补偿：头部外参重新标定后自动不再生效
HEAD_FIX_MAX = np.radians(6.0)     # 补偿的总转角上限；超过时不采用（2026-11-30 实测 3.3°~3.9°）
FAR_FIRST = True                   # 执行时改选放置位且立起放入时，在放得进的空放置位中取离该臂基座最远者（_take）。2026-12-03 前另在 run 中
                                   # 把同一条臂、预计高出沿口的几件按放置位由远到近加入 before（far_first_pairs）；已由 order.py 的阻挡代价取代
RETRY_NOW = True                   # 没有夹到 / 脱落、或夹起后搬运被拒并放回的物体立即重试一次（run 的 skip），不排到其余物体之后
UNTRACKED_TO_SIDE = True           # 顶部下抓的闭环跟踪启动后一帧也没有跟上（frame_stats 只有 untracked）时不按头部粗估计下探，改用侧向抓取
#                                    （与 SIDE_FALLBACK 相同的条件）。2026-11-24 实机任务 220418：透明水瓶顶抓 11 帧都没有跟上，按粗估计下探，
#                                    中心偏 3 cm、没有夹到并把瓶子推动；同一水瓶随后侧抓时跟踪、对准正常
SIDE_TO_TOP = True                 # 放进格（松开方式 "lower"）、plan 没有指定抓取方式的物体：侧向接近的闭环跟踪不可信（没有可用帧或 trusted 为
#                                    False）时，先在侧向预抓取位按头部粗估计检查“从 home 顶部下抓 → 搬运 → 放入”的整个序列（plan_with_carry，
#                                    与预先规划相同的流程）；可行才退回侧向后退点、回 home 改用顶部下抓（run），不可行时照常按粗估计侧抓。
#                                    侧抓的可达范围更大（物体在 TCP 下方只有约半高，释放位比顶抓低；见 SIDE_FALLBACK），顶抓不可达时不放弃侧抓。
#                                    2026-11-25 实机任务 222143：透明水瓶侧向接近末段 14 帧都被判为截断，按头部粗估计夹取（与最终估计相差
#                                    19 mm），在 5 号圆格（每侧余量约 11 mm）上方松开后斜倒在沿口上；同晚顶部下抓的 4 次都放稳了
SIDE_TO_TOP_S = 8.0                # 上述检查的时间上限 s（机械臂停在侧向预抓取位等待）：到时没有得到可行解按不可行处理，照常侧抓
PLAN_BUDGET_S = 40.0             # 每件物体在预抓取位的规划时间预算 s（闭环接近结束 → 开始下探；机械臂停在预抓取位、没有夹持物体）。预定的放置位
#                                    当前姿态的搬运序列检查在 rb 上约 1~3 s（常规情形在 10 s 以内完成）；备选抓取姿态、降低的释放位 / 倾斜进入与
#                                    改用其他放置位属于困难情形，合计不超过该值。到预算时不再试新的候选：已有可行解（含排在后面的）即采用，
#                                    没有则按规划不通过处理，错误信息写明“超出规划时间预算”。2026-11-20 09:55 实机：水瓶在预抓取位规划 365 s
#                                    （4 个放置位各试一遍全部候选），灰色眼镜盒 140 s
PLAN_SLOT_S = 20.0                 # 其中每个放置位（预定的，或局部重新决定后改用的）至多占用的时间 s：预定的放置位把备选抓取姿态全部试完之前，
#                                    给改用其他放置位留出一半预算（预定的放置位被已放入的高物体挡住时，换一个放置位通常比换抓取姿态有效）
PLAN_HINT_SLOT_S = 13.0            # 预定的放置位（任务开始时分配给这件物体的格，决定放入顺序）至多占用的规划时间 s（不少于 PLAN_SLOT_S 按预算的
#                                    比例；见 _take）。2026-12-01 用户：托盘的放入顺序须按格的顺序，改放别的格只在预定格确实不可行时
PLAN_ALT_RESERVE_S = 2.0           # 同上：每件的预算中至少留给改试其他放置位的时间 s（离线复现中改试的放置位可行时一次检查 0.2~0.7 s；不可行时
#                                    第一次尝试按预算用完处理，run 把这一件排到其余物体之后用完整预算重试）
SLOT_RETRY = 3                     # 选定的放置位规划不通过时，改试的其他放置位个数上限（见 _take）。每个放置位的规划（当前姿态的搬运序列 +
#                                    备选姿态 + 偏离中心的抓取点）实机 14~19 s（2026-11-19 水瓶 14 s，两个眼镜盒各约 19 s），机械臂此间停在预抓取位、
#                                    没有夹持物体；tray7 共 7 格，需要改试时通常已有 2~3 格被占用，放得进的空格至多 4 个，3 个即可覆盖，
#                                    最坏情况多用约 1 min
RELEASE_PROBE_N = 12               # 备选抓取姿态的释放位预筛选（_take 的 release_probe）：按代价依次求逆解的释放姿态候选个数上限
# 预抓取位停顿的缩短（2026-11-25）。实机 11-20 至 11-24 共 58 次预抓取位规划：74% 不超过 1 s，1~5 s 6 次，5~15 s 4 次（都可行），超过 15 s
# 5 次，其中 4 次不可行（停顿 16~40 s 后未抓取离开），1 次 20 s 可行（11-23 电视遥控器，试了 2 个格）。不可行的原因多为下放路径被已放入
# 托盘的高物体挡住、释放位逆解不可达。以下三项只改变“何时算、算的顺序、候选排序”，碰撞、路径与余量的判据不变
PLAN_FIRST_S = 15.0                # 第一次尝试时预抓取位规划的时间上限 s（代替 PLAN_BUDGET_S；见上方实机分布：可行者除 1 次外都在 15 s 内得到，
#                                    超过 15 s 的 5 次中 4 次最终不可行）。到时没有可行解：不抓取，按规划失败跳过（kind "plan"），排到其余物体之后
#                                    用完整预算 PLAN_BUDGET_S 重试一次（run 的 skip / retry_list 的 "deferred"）。只在还有其他待处理物体、且该件
#                                    不是重试时生效；重试（含没有夹到后的立即重试 RETRY_NOW）一律用完整预算。每个放置位的时间按 PLAN_SLOT_S 与完整预算
#                                    的比例缩短为 7.5 s（见 _take 的 slot_s），预定的放置位不通过时仍有时间改试其他放置位
PRE_CARRY = True                   # 下一件仍由同一条臂抓取时，在本件搬运期间按头部粗估计预先求“可行的抓取姿态 + 放置位 + 搬运序列”（pre_carry）：
#                                    其抓取姿态作为下一件接近规划的优先姿态，到位后 _take 先按闭环实测复核该方案（一次搬运序列检查），通过即采用
PRE_CARRY_SKIP = True              # 预先规划判定下一件在预定放置位与其余全部放得进的空放置位、全部备选抓取姿态下都不可行，且各放置位不通过的段
#                                    都在释放 / 下放（poses.carry_seq 的 fail_seg 为 "place"）时，不去接近它，按规划失败跳过并排到其余物体之后
#                                    用完整预算重试一次（见 run 的 pre_skip）。超出时间、被取消、抓取段或抬起段不通过、还有没试过的空放置位时照常接近
PRE_SWITCH = True                  # 下一件换由另一条臂抓取时，同样在本件搬运期间预先规划（起点为该臂的 home，见 run 的 start_pre）；
#                                    换臂归位、重新拍摄后未完成的物体都没有变化才沿用，只采用可行的结论
PRE_CARRY_BONUS = 3.0              # 接近规划中预先求得的可行抓取姿态的代价减少量 rad（poses._top_options 的 pose_pref）：代价通常在 0.2~3 之间，
#                                    该值使其排在其余姿态之前；其预抓取位、抓取位与路径仍须通过原有检查，不通过时照常取其余姿态
REL_RANK = True                    # 带格的放置目标：接近规划选顶部下抓姿态时，释放位没有逆解的姿态降级（release_rank，判据与 release_probe 相同）
REL_RANK_BIAS = 2.0                # 上述降级的附加代价 rad（与抬起受阻的 1.0 同量级、更大）：释放位可达的姿态排在前面，不可达者仍保留为后备
REL_RANK_N = 8                     # 每件物体（每次接近规划的输入）至多对该个数的抓取姿态求释放位的可达性：plan_pregrasp 至多试 PREGRASP_TRY = 6 个
#                                    姿态，超过该个数后不再降级（不可达时每个候选约 72 次只取连续解的逆解）
HOME_TOL = 0.05                    # 关节读数与 home 相差不超过该值（rad）时视为在 home
MOVED_TOL = 0.01                   # take 失败后关节读数与开始时相差不超过该值（rad）时视为没有运动
SAME_INST_IOU = 0.8                # 两件被抓物体的头部掩码重合度不低于该值（或 point 相距不超过 shadow.SAME_POINT_PX）：判为登记在同一个实例上，
#                                    规划其中一件时不把另一件作为相邻物体；其中一件放入后另一件不再接近；重新拍摄时因此找不到的一件撤销其
#                                    相邻物体登记（run 的 same_inst / dup_reg）。
#                                    比影子检查的警告阈值（shadow.OVERLAP_IOU 0.5）严：部分重叠的两件不同物体仍互相避让。2026-12-03 13:17 实机：
#                                    纸巾包与浅蓝眼镜盒登记在同一实例（point 相同），纸巾包的顶部下抓都判为“进入 blue_glasses_case”


def plan_failed_away_from_home(svc, arm: str, e: Exception, q_start) -> bool:
    """take 因规划 / 路径检查不通过（kind == "plan"）而失败、失败前机械臂没有运动、且开始时不在 home 时返回 True：此时值得
    回 home 后再规划一次。规划从当前位姿出发，起点停在容器上方时到下一件的路径会让手指扫过容器而全部被拒绝（2026-11-16：
    小车与杯子各一次；小车回 home 后重试成功）。"""
    if not (getattr(e, "skip_ok", False) and getattr(e, "kind", None) == "plan"):
        return False
    a = svc.arm(arm)
    q_start = np.asarray(q_start, float)[:7]
    q_now = np.asarray(a.get_joints(), float)[:7]
    q_home = np.asarray(a.settings.home_joints, float)[:7]
    return float(np.abs(q_now - q_start).max()) <= MOVED_TOL and float(np.abs(q_start - q_home).max()) > HOME_TOL


def plan_next(svc, arm: str, t: dict, obstacles, mode: str, grip, starts) -> dict:
    """预先规划一件物体的接近路径（在后台线程中调用）：输入与 take → approach.run 的规划相同（捏取标记、approach.plan_inputs），
    起点依次取 starts 中的 (名称, 关节角, 两指间距)，返回第一个可行者 {"q0", "pg", "why", "start", "seconds"}；都不可行时
    pg 为 None（why 为最后一个起点的原因）。obstacles 须已含容器（由调用方在主线程中经 plan_inputs 合并，svc.path_extra 之后会被清空）。
    clear 用于在搬运期间规划下一件：起点先取本件释放位的解，不可行时取 home（到时先回 home 再执行），释放之后不必停住等待规划。"""
    grip = dict(grip or {})
    pinch = mode == "pinch"
    t = dict(t, **target_marks(svc, arm, grip, pinch))
    foot, coarse_r = approach.aim_inputs(t)                 # 与 approach.run 相同的瞄准点（模型指定抓取部位时为该部位的中点）
    out = {"q0": None, "pg": None, "why": {}, "start": None, "seconds": 0.0}
    t0 = time.time()
    for name, q0, w0 in starts:
        pg, why = plan_approach(svc, arm, foot, coarse_r, obstacles, "top" if pinch else mode, q0=q0, w0=w0)
        out.update(q0=np.asarray(q0, float)[:7], pg=pg, why=why, start=name)
        if pg is not None:
            break
    out["seconds"] = round(time.time() - t0, 2)
    return out


class _NullRec:
    """预先规划（后台线程，pre_carry）用的任务记录替身：各记录方法不做任何事，不写入正在搬运的那一件的记录。"""

    def __getattr__(self, name):
        return lambda *a, **k: None


class _ArmView:
    """预先规划用的机械臂视图：get_joints / get_pose 返回给定的虚拟状态（下一件到达预抓取位时的关节角与法兰位姿），其余属性与方法
    沿用真实的机械臂对象。规划中“从当前位置出发”的各处（poses.carry_seq、check_chain、release_probe 的起点）由此从预抓取位起算。"""

    def __init__(self, arm, q, pose):
        self._arm = arm
        self.q = np.asarray(q, float).copy()
        self.pose = np.asarray(pose, float).copy()

    def get_joints(self):
        return self.q.copy()

    def get_pose(self):
        return self.pose.copy()

    def __getattr__(self, name):
        return getattr(self._arm, name)


class _CancelDeadline(float):
    """dry 模式（pre_carry）传给 poses.carry_seq 的截止时刻：数值与原截止时刻相同；cancel 置位后，与当前时刻比较时视为已过。carry_seq 只以
    time.time() > deadline 判断截止：右操作数为 float 的子类且重载了反射方法 __lt__ 时，Python 先调用它。主线程需要接近规划的结果时，
    后台的搬运序列检查在下一个组合之前停止，而不是在整次检查结束后（rb 上困难情形的一次检查达数秒）。"""

    def __new__(cls, value, cancel: threading.Event):
        obj = super().__new__(cls, value)
        obj._cancel = cancel
        return obj

    def __lt__(self, other):
        return self._cancel.is_set() or float.__lt__(self, other)


class _PlanView:
    """预先规划（后台线程）用的服务视图：规划臂为 _ArmView；path_obstacles / path_extra 为下一件的障碍物（主线程中的 svc.path_obstacles
    属于正在搬运的这一件）；任务记录为 _NullRec；_take 与 poses 在规划期间写入的中间状态（_ik_unreach、_plan_memo、_top_why、_top_blocked、
    _side_why）写在本对象上，不与主线程共享。逆解（svc.plan）等其余属性与方法沿用真实对象；check_target 的单次位移上限按虚拟位姿计算。"""

    def __init__(self, svc, arm: str, q, pose, path_obstacles, path_extra):
        self._svc, self._name = svc, arm
        self._av = _ArmView(svc.arm(arm), q, pose)
        self.rec = _NullRec()
        self.path_obstacles, self.path_extra = list(path_obstacles), list(path_extra)
        self._ik_unreach, self._top_why, self._top_blocked, self._side_why = None, [], False, []
        self._plan_memo = None                              # 规划期间的结果缓存（poses.plan_memo）：本对象自己的，不读取真实对象的

    def arm(self, side):
        return self._av if side == self._name else self._svc.arm(side)

    def check_target(self, side, pose6, speed):
        f = getattr(type(self._svc), "check_target", None)
        return f(self, side, pose6, speed) if f is not None else self._svc.check_target(side, pose6, speed)

    def _width(self, side) -> float:
        a_ = self.arm(side)
        return float(a_.get_joints()[7] * a_.backend.gripper_max_width_m)

    def __getattr__(self, name):
        return getattr(self._svc, name)


def pre_carry(svc, arm: str, t: dict, dest: dict, drop: int, obstacles, path_obs, path_extra, mode: str, grip, pre: dict, slot_kw: dict,
              cancel: threading.Event) -> Optional[dict]:
    """预先检查搬运序列（PRE_CARRY，在上一件搬运期间的后台线程中调用）：假定闭环接近按预先规划的接近路径（pre：plan_next 的结果）到达
    预抓取位、闭环估计等于头部粗估计（approach.aim_inputs），用 _take 本身的规划流程（dry 模式：不运动、不记录，见 _take）按与执行时相同的
    输入（t / dest / obstacles / slot_kw 由 run 的 take_inputs、slot_inputs 给出，含正在搬运的这一件放入后的预计障碍物）求出可行的放置位、
    抓取姿态与搬运序列。规划预算与执行时相同（PLAN_BUDGET_S），cancel 置位后在下一次检查之间停止（主线程需要接近规划的结果时）。
    返回 _take dry 模式的结果（"ok" 为 True / False；见 _take 末尾），加 "seconds"；输入不适用时返回 None；规划中抛出异常（没有放得进的
    空放置位、夹持宽度放不进夹爪等，依赖闭环实测的判断）时 "ok" 为 None，不作为跳过的依据。"""
    pg = (pre or {}).get("pg")
    if pg is None or pg.get("q_pre") is None or dest.get("release") != "lower":
        return None
    t0 = time.time()
    cal, n = svc.calib, svc.calib.table_n[arm]
    a = svc.arm(arm)
    max_open = float(a.backend.gripper_max_width_m)
    w_frac = float(np.clip(float(pg.get("open_w") or max_open) / max_open, 0.0, 1.0))
    view = _PlanView(svc, arm, np.concatenate([np.asarray(pg["q_pre"], float)[:7], [w_frac]]), pg["pose"], path_obs, path_extra)
    foot, coarse_r = approach.aim_inputs(t)
    e = {k: v for k, v in coarse_r.items() if k not in ("release_cost", "pose_pref")}     # 与闭环估计相同的字段：下探前的备选姿态不带排序项
    g_tcp = np.asarray(pg.get("grasp_tcp") if pg.get("grasp_tcp") is not None else foot, float)
    r_dry = {"estimate": e, "centre_final": g_tcp - cal.height_of(arm, g_tcp) * n, "R": np.asarray(pg["R"], float), "mode": pg["mode"],
             "tilt": pg.get("tilt"), "psi": pg.get("psi"), "frames": 1, "trusted": False, "seconds": 0.0, "final_rect": None,
             "grip_floor": pg.get("grip_floor")}
    try:
        out = _take(view, arm, t, dest, drop, obstacles, None, t0, mode, grip, slot=None, dry={"r": r_dry, "cancel": cancel}, **slot_kw)
    except Exception as e_:  # noqa: BLE001
        return {"ok": None, "err": f"{type(e_).__name__}: {e_}"[:300], "seconds": round(time.time() - t0, 2)}
    out["seconds"] = round(time.time() - t0, 2)
    return out


def _same_pose(pg: dict, pose) -> bool:
    """接近规划的结果 pg 是否就是顶部下抓姿态 pose = (倾角, 开合方向角)。"""
    return pg.get("mode") == "top" and pg.get("psi") is not None and abs(float(pg["tilt"]) - float(pose[0])) < 1e-6 \
        and abs(np.angle(np.exp(1j * (float(pg["psi"]) - float(pose[1]))))) < 1e-3


def plan_with_carry(svc, arm: str, t: dict, obstacles, box_obs: dict, mode: str, grip, starts, dest: Optional[dict], drop: int, slot_kw: dict,
                    cancel: threading.Event, on_plan=None) -> dict:
    """按头部粗估计求“接近路径 + 可行的放置位、抓取姿态与搬运序列”：plan_next（起点依次取 starts）→ pre_carry；pre_carry 求得的可行
    抓取姿态与接近规划所用的不同时，以它为优先姿态（PRE_CARRY_BONUS）重新规划接近路径，到位时的姿态即为该姿态。obstacles 为相邻物体
    （不含容器 box_obs）；dest 为 None 时只规划接近路径。返回 plan_next 的结果，pre_carry 的结论在其 "carry" 中（可作为 take 的 pre）。
    on_plan(res)：每得到一个采用的接近规划结果时调用（预先规划在后台线程中把它交给主线程，搬运序列检查被取消时仍可用）。
    用于搬运期间预先规划下一件（run 的 start_pre）与侧抓跟踪不可信时的顶抓检查（SIDE_TO_TOP）。"""
    obs_all = list(obstacles) + [box_obs]
    res = plan_next(svc, arm, t, obs_all, mode, grip, starts)
    if on_plan is not None:
        on_plan(res)
    if dest is None or res["pg"] is None or cancel.is_set():
        return res
    pc = pre_carry(svc, arm, t, dest, drop, obstacles, obs_all, [box_obs], mode, grip, res, slot_kw, cancel)
    if pc is not None and pc.get("ok") and pc.get("pose") is not None and res["pg"].get("mode") == "top" \
            and not _same_pose(res["pg"], pc["pose"]) and not cancel.is_set():
        res2 = plan_next(svc, arm, dict(t, pose_pref={"poses": [tuple(pc["pose"])], "bonus": PRE_CARRY_BONUS}), obs_all, mode, grip, starts)
        pc["replanned"] = bool(res2["pg"] is not None and _same_pose(res2["pg"], pc["pose"]))
        if pc["replanned"]:
            res2["seconds"] = round(float(res["seconds"]) + float(res2["seconds"]), 2)
            res = res2
            if on_plan is not None:
                on_plan(res)
    if pc is not None:
        res["carry"] = pc
    return res


def release_probe_at(svc, arm: str, dest: dict, slot: int, drop: int, obstacles, extent: float, pl: dict, c, hb: float, R_, stages,
                     seeds) -> bool:
    """带格的放置位：抓取点 c、抓取姿态 R_ 夹住（物体在 TCP 下方 hb，释放要求 pl 见 slot_place）时，放置位上方是否有使物体悬挂方向保持
    接近竖直的释放姿态（poses.keep_cands）存在逆解：只求逆解（以 seeds 中各关节角为起点，只取连续解），不检查路径。stages 与
    poses.carry_seq 相同：含 "carry" 时试搬运高度的释放位；含 "low" / "slant" 时试最低的降低释放位（poses.release_floor）/ 倾斜进入的起点
    （poses.slant_cands）。_take 的 release_probe（备选抓取姿态的预筛选）与 release_rank（接近规划的姿态排序）共用本函数。"""
    n = svc.calib.table_n[arm]
    c = np.asarray(c, float)
    carry_, drop_, _ = carry_plan(svc, arm, c, hb, dest, drop, obstacles, extent, slot)
    r0, r1 = c - (c @ n) * n, np.asarray(drop_, float) - (np.asarray(drop_, float) @ n) * n
    az_ = float(np.arctan2(np.cross(r0, r1) @ n, r0 @ r1))
    dirs_ = keep_dirs(pl, R_, n, az_)

    def reachable(cands_) -> bool:
        for _, _, pose in cands_:
            for q_s in seeds:
                try:
                    svc.check_target(arm, pose, None)
                    # 与搬运序列的释放位要求相同（poses.solve_options 的 pad）：同一个求解与筛选函数、同一个余量判据
                    solve_qualified(svc, arm, pose, q_s, True, bad=pad_bad(svc, arm))
                    return True
                except Exception:  # noqa: BLE001
                    continue
        return False

    if "carry" in stages and reachable(keep_cands(svc, arm, drop_, pl["hang"], dirs_, u=pl.get("hang_u"))[:RELEASE_PROBE_N]):
        return True
    foot_ = np.asarray(drop_, float) - carry_ * n
    h_min = release_floor(svc, arm, dest, slot, foot_, hb, float(pl.get("reach", 0.5 * extent)), obstacles)
    if h_min >= carry_ - 0.01:
        return False
    if "low" in stages and reachable(keep_cands(svc, arm, foot_ + h_min * n, pl["hang"], dirs_, u=pl.get("hang_u"))[:RELEASE_PROBE_N]):
        return True
    return "slant" in stages and reachable([x[:3] for x in slant_cands(svc, arm, pl, foot_, h_min, dirs_)][:RELEASE_PROBE_N])


def release_rank(svc, arm: str, t: dict, dest: dict, drop: int, obstacles, mode: str, grip=None, hint=None, avoid=()):
    """接近规划选顶部下抓姿态时的释放位可达性（REL_RANK，poses._top_options 的 r["release_cost"]）：返回 cost(c, R, q_seed) → 0.0（可达）或
    REL_RANK_BIAS（不可达，降级）；不适用（放置目标不带下放、捏取、软物体、按头部粗略占地没有放得进的空放置位）时返回 None。
    放置位与释放要求按头部粗估计、以与 _take 相同的规则得到（select_slot 的选格顺序：hint 优先、avoid 尽量不占、平放放不进时立起；
    place_of 的偏斜外扩、抓取点偏移与立起时的悬挂长度），可达性判据与 _take 的 release_probe 相同（release_probe_at，搬运高度、降低的
    释放位与倾斜进入任一可达即可；起点为该候选抓取位的关节解与 home，对应 release_probe 的“当前关节角（预抓取位）与 home”）。
    偏斜夹持的姿态先比较尺寸：按该姿态的朝向不确定度外扩后在所选放置位中每侧余量不足 FIT_MARGIN_MIN 时直接降级（不求逆解，不计数）。
    每个 (抓取点, 姿态) 只求一次；求过 REL_RANK_N 个之后不再降级（返回 0.0）。判定出错时不降级。"""
    grip = dict(grip or {})
    if not REL_RANK or dest.get("release") != "lower" or mode in ("pinch", "side") or grip.get("soft") or t.get("pinch"):
        return None
    cal, n = svc.calib, svc.calib.table_n[arm]
    _, e = approach.aim_inputs(t)
    e = {k: v for k, v in e.items() if k not in ("release_cost", "pose_pref")}
    max_open = float(svc.arm(arm).backend.gripper_max_width_m)
    round_ = bool(grip.get("round")) or max(float(e["length"]), float(e["width"])) < ROUND_FIT * min(float(e["length"]), float(e["width"]))
    L0_, W0_, _ = fit_size(e, t.get("fp"), round_)
    T_ = float(e.get("height_top", e["height"]))
    only_up = bool(t.get("upright_only"))
    can_stand = not t.get("no_upright") and max(L0_, W0_) <= UPRIGHT_MAX_L \
        and (only_up or max(L0_, W0_) >= UPRIGHT_RATIO * max(min(L0_, W0_), T_))
    ch = None
    if hint is not None and t.get("slot_mode") == "upright" and can_stand:
        d_h = dict(dest, slots=[s_ if s_.get("id") == hint else dict(s_, occupied=True) for s_ in dest["slots"]])
        ch = None if only_up else dst.choose_slot(d_h, L0_, W0_, hint=hint, round_obj=round_)     # 平放进得了预定的放置位时平放（同 _take 的 select_slot）
        if ch is None:
            ch = dst.choose_slot(d_h, min(L0_, W0_), T_, hint=hint)
            ch = None if ch is None else dict(ch, upright=True)
    if ch is None and not only_up:
        ch = dst.choose_slot(dest, L0_, W0_, hint=hint, round_obj=round_, avoid=avoid)
    if ch is None and can_stand:
        ch = dst.choose_slot(dest, min(L0_, W0_), T_, hint=hint, avoid=avoid)
        ch = None if ch is None else dict(ch, upright=True)
    if ch is None:
        return None
    slot, upright = ch["slot"], bool(ch.get("upright"))
    alongs = ch.get("alongs") or [ch["along"]]
    extent = max(float(e["length"]), float(e["width"]))
    ax_e = _hz(e["axis"], n)
    foot_of = lambda p: np.asarray(p, float) - cal.height_of(arm, np.asarray(p, float)) * n  # noqa: E731
    ce = foot_of(e["centre"])
    q_home = np.asarray(svc.arm(arm).settings.home_joints, float)[:7]
    cache: dict = {}
    n_probe = [0]                                           # 已求过释放位可达性（求逆解）的 (抓取点, 姿态) 个数，上限 REL_RANK_N

    def cost(c, R, q_seed) -> float:
        cf = foot_of(c)
        R = np.asarray(R, float)
        key = (np.round(cf, 4).tobytes(), np.round(R, 5).tobytes())
        if key in cache:
            return cache[key]
        try:
            sk_ = skew_grasp(e, R, n, rigid=round_)
            Lr, Wr = yaw_inflate(L0_, W0_, sk_["unc"]) if sk_["skew"] else (L0_, W0_)
            unc_up = 0.0
            if upright:                                     # 立起放入：占地不外扩，残余偏斜从允许的横滚角中扣除（与 _take 的 place_of 相同）
                Lr, Wr, unc_up = upright_dims(L0_, W0_, sk_)
            unfit = False
            if sk_["skew"] and not upright:
                # 偏斜夹持的外扩使该放置位放不进（与 _take 的 place_of 判据相同）：降级。只做尺寸比较、不求逆解，不计入 REL_RANK_N。
                # 2026-11-25 记号笔重试时选中偏斜 −28.8° 的姿态，外扩后预定的 6 号格每侧余量不足 4 mm，执行时改占了分配给纸巾包的放置位
                f1_, f2_ = (min(Lr, Wr), T_) if upright else (Lr, Wr)
                unfit = max(dst.along_margin(dst.slot_of(dest, slot), f1_, f2_, a_, round_obj=max(f1_, f2_) < ROUND_FIT * min(f1_, f2_))
                            for a_ in alongs) < dst.FIT_MARGIN_MIN
        except Exception:  # noqa: BLE001
            return 0.0
        if unfit:
            cache[key] = REL_RANK_BIAS
            return cache[key]
        if n_probe[0] >= REL_RANK_N:
            return 0.0
        n_probe[0] += 1
        try:
            hg_ = grasp_height(e, R, n)
            v = float((ce - cf) @ ax_e) * ax_e
            co = v if float(np.linalg.norm(v)) >= GRIP_OFF_MIN else None
            if co is not None and sk_["skew"]:
                co = float(co @ ax_e) * sk_["axis"]
            below = 0.5 * extent + abs(float((cf - ce) @ ax_e)) + UPRIGHT_MARGIN if upright else None
            base_w = min(max_open, extent_along(e, R[:, 2], n) + 2 * OPEN_MARGIN)
            pl = slot_place(svc, arm, dest, slot, alongs, dict(e, length=Lr, width=Wr, axis=sk_["axis"]), R, hg_, upright=upright, below=below,
                            margins=None if sk_["skew"] and not upright else ch.get("margins"), c_off=co, release_w=min(max_open, base_w + 0.01),
                            yaw_unc=unc_up)
            ok = release_probe_at(svc, arm, dest, slot, drop, obstacles, extent, pl, cf, hg_ if below is None else below, R,
                                  ("carry", "low", "slant"), [np.asarray(q_seed, float)[:7], q_home])
        except Exception:  # noqa: BLE001
            ok = True
        cache[key] = 0.0 if ok else REL_RANK_BIAS
        return cache[key]

    return cost


PROBE_TILTS = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0)   # 释放位可达性预检的夹爪倾角 °：释放时物体保持抓取时的竖直轴，夹爪的倾角约等于
#                                    抓取时的倾角（poses.PREGRASP_TILTS 至 ±45°）；只查到 ±30° 会把只有 45° 可达的放置位误判为不可达


def release_reachable(svc, arm: str, dest: dict, slot: int, alongs, h_g: float, upright_len: Optional[float] = None,
                      heights: Optional[list] = None, upright_fp: Optional[tuple] = None) -> bool:
    """任务开始时的预检（统一决定放置位时的必要条件）：arm 在 dest 第 slot 个放置位上方的各候选释放高度、各候选倾角下是否有逆解。
    高度：搬运高度（最高沿口 + CARRY_CLEAR + 物体在 TCP 下方的长度）、最低的降低释放位（+ REL_CLEAR）及两者之间每 REL_STEP 一级
    （poses.release_heights）；倾角取 PROBE_TILTS（至 ±45°）。upright_len 给出时为立起放入（物体长边该值）：夹爪接近水平，物体长边
    竖直、两端各可朝下，物体在 TCP 下方半长 + UPRIGHT_MARGIN；有一个候选有解即返回。以下为平放的候选：
    TCP 高度 = 搬运时须高出的沿口 + CARRY_CLEAR + h_g。
    alongs（dest.choose_slot / assign_slots 的放得进的全部方向）含 None 时开合方向每 45° 取一个；否则每个方向取“垂直于物体长边在
    放置位中的方向”（假定抓取时开合方向垂直于物体长边）及其反向，另加绕水平横轴横滚 ±15°、±30° 的姿态。倾角取 poses.ALIGN_TILTS。
    关节解距限位不足 LIMIT_PAD 的不算可达；求解与筛选用 poses.solve_qualified（与搬运序列选抬起位 / 释放位相同的函数与余量）。只检查释放位有逆解（必要条件），
    不检查搬运路径；抓取之前 carry_seq 还会按实测再检查一次。上述高度没有逆解时，另按最低的降低释放位（物体底部高出最高沿口
    poses.REL_CLEAR，与 carry_seq 的 low 阶段相同，不计已登记物体）再求一次。"""
    from poses import REL_CLEAR, release_heights
    cal, n = svc.calib, svc.calib.table_n[arm]
    s = dst.slot_of(dest, slot)
    c = np.asarray(s["centre"], float)
    foot = c - cal.height_of(arm, c) * n
    alongs = list(alongs) if isinstance(alongs, (list, tuple)) else [alongs]
    hb = float(h_g) if upright_len is None else 0.5 * float(upright_len) + UPRIGHT_MARGIN
    top_ = float(dst.carry_top(dest, slot))
    if heights is None:                                     # heights 给出时只检查这些 TCP 高度（run 按执行顺序预计的搬运高度，见 release_conflicts）
        heights = [top_ + CARRY_CLEAR + hb] + release_heights(top_ + CARRY_CLEAR + hb, top_ + REL_CLEAR + hb)
    if upright_len is not None:
        # 立起放入：开合方向对着物体的宽，沿放置位长边还是短边取决于宽与厚的大小，判据与 _slot_place 相同（along 为 "axis" 时占地较大的
        # 一维沿格长边）。upright_fp = (宽, 厚)（立起后的占地）给出时只检查执行时会用的方向；没有给出时沿长边、短边都检查（必要条件）。
        # 2026-12-01：两个方向都检查时预检通过、执行时所用的方向没有任何释放姿态候选，任务开始时的分配据此选了执行时放不进的格
        # （回放 20261124_220418：浅蓝眼镜盒分到 0 号格，右臂“释放位没有满足释放姿态约束的候选”）。任意朝向时每 45° 一个。
        # 物体长边（法兰系中与接近方向成 90° − 倾角）竖直
        if None in alongs:
            psi_u = [k * np.pi / 4 for k in range(8)]
        elif upright_fp is not None:
            w_up, t_up = float(upright_fp[0]), float(upright_fp[1])
            psi_u = []
            for along in alongs:
                c_t = _hz(s["axis"], n) if (along == "axis") == (w_up >= t_up) else np.cross(n, _hz(s["axis"], n))
                psi_u += [float(np.arctan2(c_t[1], c_t[0])) + d_ for d_ in (0.0, np.pi)]
        else:
            psi_u = [float(np.arctan2(c_t[1], c_t[0])) + d_ for c_t in (_hz(s["axis"], n), np.cross(n, _hz(s["axis"], n))) for d_ in (0.0, np.pi)]
        seeds = [np.asarray(svc.arm(arm).settings.home_joints, float)[:7]]
        for h_ in heights:
            for tilt in PROBE_TILTS:
                for sg in (1.0, -1.0):
                    u_f = sg * np.array([np.sin(np.radians(tilt)), np.cos(np.radians(tilt)), 0.0])
                    for psi in psi_u:
                        R_ = keep_R(n, u_f, float(psi))
                        if R_ is None:
                            continue
                        try:
                            pose = cal.flange_for_R(arm, foot + h_ * n, R_)
                            svc.check_target(arm, pose, None)
                            # 与搬运序列选释放位（poses.solve_options）相同的求解与筛选（poses.solve_qualified）
                            solve_qualified(svc, arm, pose, seeds[0], True, bad=pad_bad(svc, arm))
                            return True
                        except Exception:  # noqa: BLE001
                            continue
        return False
    if None in alongs:
        psis = [k * np.pi / 4 for k in range(8)]
    else:
        psis = []
        for along in alongs:
            d = _hz(s["axis"], n) if along == "across" else np.cross(n, _hz(s["axis"], n))
            psi = float(np.arctan2(d[1], d[0]))
            psis.append([psi, psi + np.pi])
    q_home = np.asarray(svc.arm(arm).settings.home_joints, float)[:7]

    def cands_at(tcp) -> list:
        cands = aligned_cands(svc, arm, tcp, psis, tilts=PROBE_TILTS)
        if None not in alongs:                              # 与 keep_cands 相同：按格方向放入时另有绕水平横轴横滚的候选
            for b_, l_, p_ in list(cands):
                R_ = gg.pose_to_T(p_)[:3, :3]
                b_ax = np.cross(n, _hz(R_[:, 2], n))
                for r_ in np.radians([15.0, -15.0, 30.0, -30.0]):
                    cands.append((b_ + POSE_W_TILT * abs(float(r_)), f"{l_}，横滚 {np.degrees(r_):+.0f}°", cal.flange_for_R(arm, tcp, _rot_n(b_ax, float(r_)) @ R_)))
            cands.sort(key=lambda x: x[0])
        return cands

    for h_ in heights:
        # 只判断有没有可行候选：遇到第一个可行者即停（good = +inf）。此前传 POSE_GOOD：托盘上方的释放位相对 home 的关节变化多数超过它，
        # 找到可行解后仍把其余候选（8 个方向 × 7 个倾角）逐个求解。2026-11-24 离线（7 件 / 5 件进托盘）：选格的逆解 1914 → 401 次、
        # 1486 → 249 次，decide_s 3.92 → 0.82 s、2.93 → 0.50 s，分配、候选、顺序与所用的臂都不变
        if solve_options(svc, arm, cands_at(foot + h_ * n), q_home, good=float("inf"), pad=LIMIT_PAD):
            return True
    return False


def release_free(svc, arm: str, dest: dict, slot: int, alongs, size: tuple, upright: bool, near=(), margins=None) -> bool:
    """必要条件（近似，见下）：arm 在 dest 第 slot 个放置位上方是否有满足执行时释放姿态约束、且有逆解的释放姿态。约束与执行时生成释放位
    候选的流程相同（poses.carry_seq：slot_place 的允许倾斜、合成判据与松开后的结果类别 release_risk → poses.keep_dirs → poses.keep_cands），
    其中 release_risk 的 "near" 按 near（相邻放置位里已登记的物体，dest.placed_obstacle 的结果，带 "slot"）判定。逆解的求法与 _take 的
    释放位预筛（release_probe_at）相同：前 RELEASE_PROBE_N 个候选以 home 为起点求解（solve_qualified，余量 LIMIT_PAD）；高度取搬运高度
    （最高沿口与 near 中最高者 + CARRY_CLEAR + 物体在 TCP 下方的长度）与最低的降低释放位（poses.release_floor）。倾斜进入
    （poses.slant_cands）的候选先按下放终点（松开处）的 release_risk 筛选，再求起点的逆解：执行时倾斜进入的候选不经 release_risk，
    由下放段的路径检查判定，这里按松开处的同一判据近似。不检查路径。
    size = (长, 宽, 厚)：物体平放在桌面上时的占地与厚度；upright 为立起放入（立起后占地为 宽 × 厚，竖直尺寸为长）。alongs / margins：
    放得进的方向与各方向的每侧余量（dest.choose_slot 的结果，与 _take 传给 slot_place 的相同）。
    执行前抓取姿态未知，按名义的顶部下抓逐一检查：开合方向垂直于物体长边（两指跨过宽），倾角取 PROBE_TILTS，抓取高度与 run 的预检相同
    （厚 − (FINGER_LEN − 1 cm)），松开宽度与 _take 相同（宽 + 2 × OPEN_MARGIN + 1 cm）；立起放入时物体两端各朝下一次（抓取点偏向两端，
    slot_place 的 c_off）。任一名义抓取得到可达的释放姿态即返回 True；判定出错时返回 True（不据此限制选格）。
    只检查释放约束、不求逆解时过宽：名义抓取倾角 30°~45° 的释放姿态（夹爪本体抬高）避得开相邻物体，但右臂在托盘上方没有逆解（回放
    20261124_220418：执行时 21 个备选抓取姿态在搬运高度都没有可达的释放姿态）。
    2026-12-01 回放 20261124_220418：浅蓝眼镜盒分到立起放进 0 号格（右臂），执行时灰色眼镜盒的预定格 4 被拒、改放相邻的 1 号格（立起，
    顶端约 18 cm）；浅蓝眼镜盒在 0 号格上方的全部释放姿态都因张开的夹爪避不开 1 号格里的灰色眼镜盒（以及 2 号格里的纸巾包）被
    release_risk 判为 "near"，没有候选，报为“释放位没有满足释放姿态约束的候选”。本函数供执行时改选放置位的否决条件检查这种情形
    （run 的 slot_veto 的判据 ②）。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    try:
        s = dst.slot_of(dest, slot)
        c = np.asarray(s["centre"], float)
        foot = c - cal.height_of(arm, c) * n
        L_, W_, T_ = (float(x) for x in size)
        ax = _hz(s["axis"], n)                              # 名义的物体长边方向：只有抓取姿态相对长边的关系影响释放姿态
        c_g = np.cross(n, ax)                               # 名义抓取的开合方向：垂直于物体长边
        psi_g = float(np.arctan2(c_g[1], c_g[0]))
        e = {"length": L_, "width": W_, "height": T_, "height_top": T_, "axis": ax}
        h_g = max(T_ - (FINGER_LEN - 0.01), 0.0)
        rel_w = min(float(svc.arm(arm).backend.gripper_max_width_m), W_ + 2 * OPEN_MARGIN + 0.01)
        near = [o for o in (near or ()) if o.get("slot") is not None]
        hb = 0.5 * L_ + UPRIGHT_MARGIN if upright else h_g
        carry = max([float(dst.carry_top(dest, slot))] + [float(o["h_up"]) for o in near]) + CARRY_CLEAR + hb
        q_home = np.asarray(svc.arm(arm).settings.home_joints, float)[:7]
        offs = [0.01 * ax, -0.01 * ax] if upright else [None]
    except Exception:  # noqa: BLE001
        return True

    def reachable(poses_) -> bool:
        """前 RELEASE_PROBE_N 个位姿中有一个以 home 为起点有合格的逆解（与 release_probe_at 的 reachable 相同的求解与筛选）。"""
        for pose in poses_[:RELEASE_PROBE_N]:
            try:
                svc.check_target(arm, pose, None)
                solve_qualified(svc, arm, pose, q_home, True, bad=pad_bad(svc, arm))
                return True
            except Exception:  # noqa: BLE001
                continue
        return False

    for tilt in PROBE_TILTS:
        for co in offs:
            try:
                R = cal.approach_R(arm, foot, psi_g, float(np.radians(tilt)), about_c=True)
                pl = slot_place(svc, arm, dest, slot, alongs, e, R, h_g, upright=upright, margins=margins, c_off=co, release_w=rel_w, near=near)
                dirs = keep_dirs(pl, R, n, 0.0)
                h_min = release_floor(svc, arm, dest, slot, foot, hb, float(pl.get("reach", 0.5 * L_)), near)
                # 竖直下放的候选（keep_cands，已按 release_risk 排除 "near" / "fall"）与高度无关：搬运高度上没有候选时降低的释放位也没有
                cands = keep_cands(svc, arm, foot + carry * n, pl["hang"], dirs, u=pl.get("hang_u"))
                if cands and (reachable([p_ for _, _, p_ in cands]) or (h_min < carry - 0.01 and reachable(
                        [p_ for _, _, p_ in keep_cands(svc, arm, foot + h_min * n, pl["hang"], dirs, u=pl.get("hang_u"))]))):
                    return True
                if h_min < carry - 0.01 and pl.get("slot_axis") is not None:
                    ks = range(max(len(alongs), 1))
                    sl_ = [x for x in slant_cands(svc, arm, pl, foot, h_min, dirs)
                           if any(pl["release_risk"](gg.pose_to_T(x[3])[:3, :3], k_) not in ("near", "fall") for k_ in ks)]
                    if reachable([x[2] for x in sl_]):
                        return True
            except Exception:  # noqa: BLE001
                return True
    return False


POSE_KEEP_REL = 0.25               # 重新拍摄后被移动的物体：按原高度范围求得的新占地，长、宽与原占地之差都不超过该比例（或 POSE_KEEP_ABS）时
POSE_KEEP_ABS = 0.015              # 视为只是被推动 / 转动、摆放姿态没有变（pose_kept），保留模型的高度范围 m


UPRIGHT_ASPECT = 1.3              # 头部图像中掩码外接框的高 / 宽不小于该值视为立着（透明瓶子等头部占地退化时判断摆放姿态是否变了）


def mask_aspect(mask) -> Optional[float]:
    """掩码外接框的高 / 宽（头部图像像素）；空掩码为 None。"""
    ys, xs = np.nonzero(np.asarray(mask))
    if not len(ys):
        return None
    return float(ys.max() - ys.min() + 1) / float(xs.max() - xs.min() + 1)


def aspect_kept(mask_old, mask_new) -> bool:
    """头部占地退化、pose_kept 无法比较时，按掩码外接框的高宽比判断摆放姿态是否没有变：前后都立着（不小于 UPRIGHT_ASPECT），或高宽比变化
    不超过 25%。立着的瓶子被推开仍立着；倒下后外接框变宽、高宽比明显下降。2026-11-30 透明水瓶第一次侧抓被推开几厘米、仍立着，按退化占地判为
    姿态已变、丢掉高度范围，第二次按 12.5 cm 的初值把占地拉长成 26 × 7.2 cm，抓到瓶子旁边的空处。"""
    a, b = mask_aspect(mask_old), mask_aspect(mask_new)
    if a is None or b is None:
        return False
    return (a >= UPRIGHT_ASPECT and b >= UPRIGHT_ASPECT) or abs(b - a) <= 0.25 * a


def pose_kept(fp_old: Optional[dict], fp_new: Optional[dict]) -> bool:
    """重新拍摄时与原掩码重合不足（被移动）的物体，摆放姿态是否没有变：按同一高度范围求得的头部占地，长边、短边与原占地之差都不超过
    max(POSE_KEEP_REL × 原值, POSE_KEEP_ABS)。任一占地退化（widened：腐蚀几乎削空后改取的方块）或缺失时不能比较，按姿态已变处理。
    被推动、在桌面上转动的物体占地尺寸基本不变；倒下、立起的物体至少一边明显变化（立着的纸巾包 14.5 × 4.4 cm 平躺后 13 × 9.5 cm，
    立着的水瓶 5 × 5 cm 倒下后约 18 × 6 cm）。"""
    if not fp_old or not fp_new or fp_old.get("widened") or fp_new.get("widened"):
        return False
    a = sorted((float(fp_old["length"]), float(fp_old["width"])), reverse=True)
    b = sorted((float(fp_new["length"]), float(fp_new["width"])), reverse=True)
    return all(abs(y - x) <= max(POSE_KEEP_REL * x, POSE_KEEP_ABS) for x, y in zip(a, b))


def tip_block(e: dict, vlm, R, n, h_g: float) -> Optional[str]:
    """顶部下抓的抓取姿态 R、TCP 离桌面 h_g 时，指尖与矮物体侧面的重叠是否不足（poses.tip_overlap，与接近规划的候选筛选同一判据）：不足时
    返回说明，否则 None。厚度取模型给的高度范围下限 vlm[0] 与闭环估计顶面中较小者：闭环接近的估计不带模型范围（approach 的 "estimate"），
    薄物体的估计顶面偏高，按它判断时倾斜下抓的抬高被当作足够。2026-11-25 细长遥控器（145 × 35 × 13 mm，边缘圆滑）三次没有夹到：
    闭环估计厚 1.4 / 2.2 / 2.8 cm，以 −10° / −15° / −30° 倾角下抓，TCP 离桌面 6.7 / 7.6 / 10 mm，实际只夹住圆边的 3 ~ 6 mm。"""
    ok, _, why = tip_overlap(dict(e, vlm=vlm), float(h_g))
    return None if ok else why


FP_REHEIGHT_MIN = 0.01             # 闭环实测的顶面高度比头部占地所用的高度 h0 高出该值以上时，按实测高度重求头部占地（head_fp_measured） m


def head_fp_measured(svc, arm: str, t: dict, r: dict) -> Optional[dict]:
    """按闭环实测的高度重求头部粗略占地；不需要重求时返回 None（沿用 t["fp"]）。

    头部占地是掩码沿视线投影到桌面后、再沿视线方向腐蚀高度 h0 对应的长度（hull.footprint_from_mask），h0 为 plan 高度范围的中值。
    h0 低于真实高度时，斜视看到的侧面没有腐蚀掉，占地沿视线方向偏大；fit_size 逐维取大后，偏大的头部占地覆盖了准确的闭环实测。
    2026-11-24 纸巾包（13 × 9.5 × 5 cm，大面朝外立着）：plan 高度 [4, 8] cm，头部占地 16.0 × 10.3 cm，88 mm 宽的 2 号格放不进；
    腕部相机在预抓取位实测 13.2 × 5.5 cm、高 9.5 cm。
    只在闭环估计可信（r["trusted"]：多视角夹角足够或俯视精修，高度与深度可以区分）、没有判为不合理时重求，分两种情形：
      实测顶面高度比 h0 高出 FP_REHEIGHT_MIN 以上：重求（占地变小，更接近真实；重求的结果退化时不采用）；
      实测高度比 h0 低 FP_REHEIGHT_MIN 以上、且原占地已退化（hull.footprint_from_mask 的 widened：h0 偏高时腐蚀几乎削空，改取了投影近端
          横向宽度 × 横向宽度的方块）：重求，结果不再退化时采用。原占地没有退化时不重求：实测高度偏低时重求会放大占地。
          2026-11-25 纸巾包（立着、斜对头部相机）plan 高度 [9, 14] cm，头部占地退化为 12.2 × 11.6 cm 的方块，2 号格放不进。
    退化的占地短边是横向宽度，不是物体短边的下限，fit_size 不采用它（见该函数）。"""
    e = r.get("estimate") or {}
    if not r.get("trusted") or e.get("implausible") or t.get("head_mask") is None or t.get("h0") is None:
        return None
    h_m = float(e.get("height_top", e.get("height", 0.0)))
    lower = bool((t.get("fp") or {}).get("widened")) and FP_REHEIGHT_MIN < h_m <= float(t["h0"]) - FP_REHEIGHT_MIN
    if h_m < float(t["h0"]) + FP_REHEIGHT_MIN and not lower:
        return None
    try:
        fp = hl.footprint_from_mask(svc.calib, arm, t["head_mask"], h_m)
    except ValueError:
        return None
    if fp["widened"]:
        # 重求的结果退化（腐蚀几乎削空，改取了横向宽度 × 横向宽度的方块）：不比原占地更接近真实，不采用。实测高度更高时同样如此：
        # 2026-11-25 透明水瓶（实测顶面 19.0 cm，h0 17.2 cm）重求后由 4.9 × 4.0 cm 变为退化的 9.6 × 8.0 cm，按圆形取直径 8.0 cm，
        # Ø88 mm 的圆格放不进，第一次尝试未抓取（重试时闭环估计 5.2 × 5.1 cm，放入）
        return None
    return dict({k: fp[k] for k in ("centre", "length", "width", "axis", "widened")}, height=h_m)


HEAD_FP_LAT_MAX = 0.05             # 头部粗略占地的中心相对闭环估计中心、垂直于长边方向的偏离上限 m（head_fp_mismatch）。2026-12-03 ~ 04
#                                    new_4090 实机 300 次可信抓取的该偏离 p50 / p90 / p95 为 0.7 / 2.4 / 2.9 cm，超过 5 cm 的 4 次为 8.0 ~ 31 cm


def head_fp_mismatch(r: dict, fp: Optional[dict], n) -> Optional[float]:
    """头部粗略占地 fp（make_target 的 "fp"）与闭环接近结果 r 的估计不是同一区域时返回两者中心的横向偏离 m，否则返回 None。
    只在能够单独采用闭环实测时判断：闭环估计可信、有可用帧、长宽两端都被约束（*_open 为 False）。只看垂直于长边方向的分量：沿长边
    方向的偏离可以由闭环只看到物体的一部分造成。
    2026-12-04 18:50 new_4090：复用的 plan 的 point 落在眼镜盒旁的桌布上，头部占地 19.0 × 11.0 cm、中心横向偏 8.9 cm；放置尺寸逐维取大后
    宽 10.3 cm（腕部实测 6.7 cm），搬运规划两次超出时间预算。"""
    e = r.get("estimate")
    if fp is None or e is None or not r.get("trusted", True) or not r.get("frames") or e.get("implausible") \
            or e.get("length_open") or e.get("width_open"):
        return None
    n = np.asarray(n, float)
    ax = _hz(e["axis"], n)
    d = np.asarray(fp["centre"], float) - np.asarray(e["centre"], float)
    d = d - (d @ n) * n
    lat = float(np.linalg.norm(d - (d @ ax) * ax))
    return lat if lat > HEAD_FP_LAT_MAX else None


def head_estimate(e: dict, fp: Optional[dict], trusted: bool, n) -> tuple:
    """闭环估计 e 的水平占地在头部粗略占地 fp 更可靠时（target.head_axis：闭环估计不可信或只看到物体的一部分，且头部占地细长）改按头部
    占地：返回 (估计, 头部占地的长边方向)；不改时返回 (e, None)。长边方向取头部占地的长边；长取两者中较大者，但闭环估计不可信且其长边超过
    头部占地长边的 UNTRUSTED_GROW 倍时视为漂移，取头部占地的长边；只看到一部分（长边不足头部占地长边的 SIZE_PART_RATIO）时宽取头部占地的短边（那一部分的长宽沿错误的方向测得），
    否则沿用闭环估计（fit_size 再与头部占地逐维取大）。中心与高度沿用闭环估计。是否按圆形计、选格尺寸、偏斜夹持与立起放入时的悬挂方向都随之
    按头部占地（_take、grasp_params）。
    2026-12-01 22:04 new_4090 实机，灰色眼镜盒（长 16.1 cm）闭环估计不可信，25.4 × 4.4 cm，头部占地 16.3 × 5.3 cm；按两者取大为 25.4 cm，
    立起放入时 1、2、4 号格都判为放不进（no_free_placement_slot），没有抓取。同一只眼镜盒 14:36 闭环估计不可信但为 14.9 cm（头部 14.3 cm），
    取大更接近真值，保留。"""
    ax_h = head_axis(e, fp, trusted, n)
    if ax_h is None:
        return e, None
    Le, We = sorted((float(e["length"]), float(e["width"])), reverse=True)
    Lh, Wh = sorted((float(fp["length"]), float(fp["width"])), reverse=True)
    L = Lh if (not trusted and Le > UNTRUSTED_GROW * Lh) else max(Le, Lh)
    return dict(e, axis=ax_h, length=L, width=Wh if Le < SIZE_PART_RATIO * Lh else We), ax_h


UNTRUSTED_GROW = 1.25              # 不可信的闭环估计长边超过头部占地长边的该倍数时视为漂移，不采用（head_estimate）


def fit_size(e: dict, fp: Optional[dict], round_obj: bool = False) -> tuple:
    """选格与释放倾斜余量所用的物体水平尺寸 (长, 宽, 说明)：由闭环接近的估计 e 与任务开始时头部图像的粗略占地 fp（make_target 的
    "fp"；没有时只用 e）合并。

    两个来源各自的误差（2026-11-18 ~ 20 实拍对照卷尺真值）：
      闭环估计，该维两端都被约束（e 的 length_open / width_open 为 False）：与真值之差 −2.0 ~ +1.2 cm（13 例，8 例在 ±1 cm 以内）。
          偏小来自圆角、端部分割不全；透明、反光或被遮挡的物体可能只看到一部分（2026-11-19 水瓶只看清瓶盖，3.6 × 3.6 cm）。
          偏大只见于高度被低估的一例（+1.2 cm），没有系统性的偏大。
      闭环估计，该维有一端没有被约束（*_open 为 True：在图像边界以外或夹爪之下）：其值是 max(看得到的范围, 头部初值)，不是测得的
          尺寸；真实尺寸不小于看得到的范围，上界未知（estimate.py「不可观测的方向」）。
      头部粗略占地，平放的物体：与真值之差 −4.9 ~ +0.5 cm。偏小来自相邻物体遮挡；没有系统性的偏大。
      头部粗略占地，立着的物体：斜视时侧面也算进占地，长边偏大、短边接近直径（Ø6.5 cm 的水瓶：7.6 × 6.6、7.8 × 6.8 cm）。
    合并规则：
      一般物体：逐维取较大者（长边与长边、短边与短边比较）。依据是两个来源在各自有效时以偏小为主，较大者更接近真值；
          该规则成立的前提是闭环估计不在不可观测的方向上给出偏大的值（此前估计器在该方向上漂移，24.5、27.7 cm 被本规则原样
          采用）。*_open 的一维按同一规则合并，另在说明中写明，并在闭环值大于头部占地时给出警告（真实尺寸可能更大）。
      按圆形计的物体（round_obj：plan 标为 round，或估计 / 头部占地的长宽比小于 ROUND_FIT）：直径 = max(闭环长边, 头部占地短边)，
          闭环估计本身不像圆形（长宽比超过 ROUND_FIT）时闭环一项改取其短边并给出警告（2026-11-30 侧向抓取立着的水瓶：闭环估计
          25.8 × 3.1 cm，长边是瓶高方向，按它计直径 25.8 cm 任何格都放不进），
          长 = 宽。头部占地的长边含斜视的侧面，按它计时水瓶在 Ø87 mm 圆格中的每侧余量只剩 5.5 mm（实际 11 mm），允许的倾斜从
          3.3° 降到 1.3°，离线复现中释放位没有可行解；只按闭环估计（瓶盖 3.6 cm）时每侧余量 25.5 mm，允许 8.7°，瓶身卡在沿口。
    没有采用的规则（2026-11-20 试验）：“闭环估计的一维两端都被约束时只用闭环值，未约束的一维才与头部占地取较大者”。两端都被约束的
    闭环值仍会偏短（细长遥控器 14.5 cm 估为 12.5 cm；纸巾包 9 × 6 cm 估为 9.7 × 3.8 cm），头部占地在这些情形下是唯一的下限：离线测试中
    按偏小的尺寸选格后 3 个场景不通过（选进更小的格、松开时手指与物体接触 3.6 mm、搬运规划不通过），回放中纸巾包松开时的接触由
    4.7 mm 增到 12~17 mm。逐维取大造成的偏大（立着的物体头部占地长边 +1.1 ~ 1.3 cm）仍然存在。
    立着的物体中，头部占地退化（fp["widened"]）的一类（2026-11-25）：短边只用闭环实测，见下方；h0 偏高造成的退化先由 head_fp_measured
    按实测高度重求。
    说明：{"src": 采用的来源, "servo_cm": 闭环估计, "head_cm": 头部粗略占地（没有时为 None）, "open": 闭环估计中没有被约束的维
    （"length" / "width" 的列表，按闭环估计自己的长短边）, "warning": 警告（没有时为 None）}。"""
    dims = sorted(((float(e["length"]), bool(e.get("length_open")), "length"), (float(e["width"]), bool(e.get("width_open")), "width")),
                  key=lambda x: -x[0])
    (Le, open_l, _), (We, open_w, _) = dims
    opened = [k for _, o, k in dims if o]
    info = {"src": "闭环实测", "servo_cm": [round(Le * 100, 1), round(We * 100, 1)], "head_cm": None, "open": opened, "warning": None}
    warn = []
    if not fp:
        L, W = (Le, Le) if round_obj else (Le, We)
        Lh = Wh = None
    else:
        Lh, Wh = sorted((float(fp["length"]), float(fp["width"])), reverse=True)
        info["head_cm"] = [round(Lh * 100, 1), round(Wh * 100, 1)]
        if round_obj:
            De = We if Le > ROUND_FIT * max(We, 1e-6) else Le      # 闭环估计不像圆形时，其长边不是直径
            L = W = max(De, Wh)
            if Wh > De:
                info["src"] = "头部粗略占地（圆形：直径取头部占地的短边）"
            elif De < Le:
                info["src"] = "闭环实测（圆形：闭环估计不像圆形，直径取其短边）"
            if De < Le:
                warn.append(f"按圆形计的物体，闭环估计 {Le * 100:.1f} × {We * 100:.1f} cm 不像圆形（长宽比 {Le / max(We, 1e-6):.1f}），"
                            f"直径不采用其长边，按 {L * 100:.1f} cm 计")
        else:
            # 退化的头部占地（widened：腐蚀几乎削空后改取的“横向宽度 × 横向宽度”方块）的短边是掩码投影的横向宽度，不是物体短边的
            # 下限：斜对相机的扁长物体横向宽度接近其对角方向的投影（2026-11-25 立着的纸巾包 13 × 5 cm 斜对相机：退化占地 12.2 × 11.6 cm），
            # 短边只用闭环实测。长边仍逐维取大（横向宽度不小于物体在横向上的投影，作为长边的下限偏保守）
            Wh_ = None if fp.get("widened") else Wh
            L, W = max(Le, Lh), (We if Wh_ is None else max(We, Wh_))
            if Lh > Le and Wh_ is not None and Wh_ > We:
                info["src"] = "头部粗略占地"
            elif Lh > Le or (Wh_ is not None and Wh_ > We):
                info["src"] = f"逐维取大（长边：{'头部粗略占地' if Lh > Le else '闭环实测'}，短边：{'头部粗略占地' if Wh_ is not None and Wh_ > We else '闭环实测'}）"
            if Wh_ is None and Wh > We:
                info["src"] += "；头部占地已退化（横向宽度的方块），短边不采用"
        if Le < SIZE_PART_RATIO * Lh:
            warn.append(f"闭环实测的长边 {Le * 100:.1f} cm 不足头部粗略占地长边 {Lh * 100:.1f} cm 的 {SIZE_PART_RATIO * 100:.0f}%：可能只看到了"
                        f"物体的一部分（透明、反光或被遮挡），选格与倾斜余量按 {L * 100:.1f} × {W * 100:.1f} cm 计")
    for v_e, v_h, o_, name in ((Le, Lh, open_l, "长边"), (We, Wh, open_w, "短边")):
        if o_ and (v_h is None or v_e > v_h + 1e-9) and not (round_obj and name == "短边"):
            warn.append(f"闭环接近没有看到物体{name}的一端（在腕部图像边界以外或夹爪之下）：{v_e * 100:.1f} cm 是看得到的范围，真实尺寸可能更大")
    info["warning"] = "；".join(warn) or None
    return L, W, info


FINGER_TOUCH = 0.002               # 落定后物体进入张开的手指 / 夹爪本体（采样点连同其半径）不超过该值时不算压在手指上 m（与独立判定的碰撞容差相同）
TILT_SAFE = 0.002                  # 带格的放置位：选格的每侧余量中，扣除该值后余下的部分才允许被物体倾斜造成的横向偏移占用 m
UPRIGHT_TILT_MIN = np.radians(5.0)  # 立起插入时选抓取点（upright_offset）的经验上限：悬挂长度 × sin(该角) 不超过每侧余量 − TILT_SAFE，余量小的格里
#                                     不把抓取点取得太靠上。只用于选抓取点；释放时允许的倾斜由落定模型决定（slot_place），与该值无关


def depth_tilt(low, depth, rim: float, R_of, width: float, height: float, room: float, t_cap: float) -> tuple:
    """插入深度对释放倾斜的限制：返回 (允许的偏离角 rad, 偏离角为该值时的插入深度 m)。

    物体悬挂方向偏离竖直 θ、最低端对准放置位中心下放到终点时，物体最低点低于沿口 d（插入深度）。在沿口高度处，物体截面相对竖直
    放入时的横向占用增加 d × tanθ（轴线的偏移）+ width / 2 × (1 / cosθ − 1)（倾斜柱体截面的加宽），须不超过 room（每侧余量 − TILT_SAFE）。
    物体插入越深，允许的倾斜越小。物体整体的横向跨度（width / 2 × cosθ + height × sinθ，height 为竖直尺寸）是该占用的上限：扁平物体
    整个没入沿口以下时，格壁约束的是整体跨度。d ≤ 0（物体最低点不低于沿口，在沿口上方松开后落入）时按整体跨度计：落入时须整体放得进开口。
    low(R)：释放姿态 R 下放后的 TCP 高度（slot_place 的 low）；depth(R)：物体最低点在 TCP 下方的距离；R_of(θ)：偏离角 θ（带符号）的释放
    姿态；width：物体在倾斜平面内的宽度。按 ±θ 中较大的占用计；占用随 θ 单调增加，在 [0, t_cap] 内二分求解。"""
    w2, h_v = 0.5 * float(width), float(height)

    def worst(th: float) -> tuple:
        occ, d_w = 0.0, -np.inf
        span = w2 * np.cos(th) + h_v * np.sin(th) - w2      # 整体跨度的增加
        for s in (1.0, -1.0):
            R = R_of(s * th)
            d = float(rim) - (float(low(R)) - float(depth(R)))
            o = span if d <= 0 else min(d * np.tan(th) + w2 * (1.0 / np.cos(th) - 1.0), span)
            occ = max(occ, o)
            d_w = max(d_w, d)
        return occ, d_w

    if worst(t_cap)[0] <= room:
        return float(t_cap), worst(t_cap)[1]
    if room <= 0:
        return 0.0, worst(0.0)[1]
    lo, hi = 0.0, float(t_cap)
    for _ in range(18):                                     # 区间约 30° / 2^18：误差远小于 0.01°
        mid = 0.5 * (lo + hi)
        if worst(mid)[0] <= room:
            lo = mid
        else:
            hi = mid
    return lo, worst(lo)[1]


def upright_offset(s: dict, length: float, margin: float) -> float:
    """立起插入放置位 s 时抓取点相对物体中点的偏移量 m（≥ 0，取在立起后朝上的一端）。

    立起后物体下端在 TCP 下方“半长 + 偏移 + UPRIGHT_MARGIN”处；下放时 TCP 不低于沿口 + REL_RIM + BODY_DEPTH + NEAR_MARGIN（夹爪水平时
    本体下沿也须高出沿口，见 slot_place）。夹在中部时悬挂只有约半长，物体下端只进入格内很浅（8.6 cm 的眼镜盒约 1 cm）。希望的悬挂长度
    = 插入深度（沿口到 max(内底 + REL_FLOOR, 沿口 − INSERT_DEPTH)）+ TCP 须高出沿口的长度，并受以下约束取其中最长者：
    偏移不超过 poses.GRIP_OFF_MAX、两指距物体端部不少于 poses.GRIP_OFF_END；悬挂 × sin(UPRIGHT_TILT_MIN) 不超过每侧余量 − TILT_SAFE
    （抓取点选取的经验限制，沿用：余量小的格里不把抓取点取得太靠上。slot_place 的允许倾斜已不按悬挂长度计算，改由落定模型决定）。
    夹在中部已够长时返回 0。"""
    from poses import GRIP_OFF_END, GRIP_OFF_MAX
    from motion import FINGER_W

    rim = float(s["rim_h"])
    bottom_t = max(float(s["floor_h"]) + REL_FLOOR, rim - INSERT_DEPTH) if s.get("floor_h") is not None else rim - INSERT_DEPTH
    want = rim - bottom_t + REL_RIM + BODY_DEPTH + NEAR_MARGIN
    want = min(want, max(float(margin) - TILT_SAFE, 0.0) / np.sin(UPRIGHT_TILT_MIN))
    half = 0.5 * float(length)
    d_max = min(GRIP_OFF_MAX, half - 0.5 * FINGER_W - GRIP_OFF_END)
    return float(np.clip(want - half - UPRIGHT_MARGIN, 0.0, max(d_max, 0.0)))


HEAD_CENTRE_TOL = 0.015            # 头部粗略占地的中心沿长边的误差上界 m（头部外参与两臂之间的固定偏差 8~11 mm，另含分割边界），见 upright_below


def upright_below(length: float, seen: float, s0: float, s_head: Optional[float] = None) -> tuple:
    """立起放入时物体两端在 TCP 下方的长度上界 (沿长边方向 + 端, − 端) m = 半长（length：选格所用的长边）± 真实中点相对抓取点的偏移
    （取上界）+ UPRIGHT_MARGIN。s0：闭环估计的中点相对抓取点沿长边的偏移（带符号）；seen：闭环估计看到的长度。只看到一部分
    （seen < length）时估计的中点是看到的那一段的中点，真实中点在 s0 ± (length − seen) / 2 以内；s_head（头部粗略占地的中心相对抓取点的
    偏移）给出且与该区间相容时，再与 s_head ± HEAD_CENTRE_TOL 取交集。见 _take 的 below_of。"""
    u = max(0.0, 0.5 * (float(length) - float(seen)))
    lo, hi = float(s0) - u, float(s0) + u
    if u > 0 and s_head is not None:
        lo_h, hi_h = max(lo, float(s_head) - HEAD_CENTRE_TOL), min(hi, float(s_head) + HEAD_CENTRE_TOL)
        if lo_h <= hi_h:
            lo, hi = lo_h, hi_h
    return 0.5 * float(length) + hi + UPRIGHT_MARGIN, 0.5 * float(length) - lo + UPRIGHT_MARGIN


def flat_body(e: dict, R, n, h_g: float, c_off=None) -> tuple:
    """按抓取时的姿态被夹住的物体的外形（没有立起）：(尺寸 (3,), 各轴在法兰系中的方向（列）, 外形中心相对 TCP 的位置（法兰系）, 是否按圆柱)，
    即 settle.settle 与 motion.body_points 的外形约定。长 × 宽 × 顶面高度的长方体，底面在 TCP 下方 h_g（抓取时在桌面上）；水平方向以 TCP 的
    垂足为中心，c_off（抓取点 → 物体中心的水平向量，抓取点偏离中心时）给出时以物体中心为中心；长宽比小于 ROUND_FIT 的按圆柱。
    e：估计（axis / length / width / height_top）；R：抓取时的法兰姿态。"""
    R, n = np.asarray(R, float), np.asarray(n, float)
    ax = _hz(e["axis"], n)
    L_e, W_e, T_e = float(e["length"]), float(e["width"]), float(e.get("height_top", e["height"]))
    up_f = R.T @ n                                          # 抓取时的竖直向上方向（法兰系）
    o_c = np.zeros(3) if c_off is None else np.asarray(c_off, float) - (np.asarray(c_off, float) @ n) * n
    return (np.array([L_e, W_e, T_e]), np.column_stack([R.T @ ax, R.T @ np.cross(n, ax), up_f]), R.T @ o_c + (0.5 * T_e - float(h_g)) * up_f,
            max(L_e, W_e) < ROUND_FIT * min(L_e, W_e))


def slot_place(svc, arm: str, dest: dict, slot: int, alongs, e: dict, R, h_g: float, upright: bool = False,
               below: Optional[float] = None, margins=None, c_off=None, release_w: Optional[float] = None, near=None,
               yaw_unc: float = 0.0, flip: bool = False, family: Optional[str] = None, below_ends: Optional[tuple] = None,
               drop: bool = False) -> dict:
    """带格的放置位的释放要求，见 _slot_place。预抓取位规划期间（poses.plan_memo "place"）参数完全相同时直接返回上一次的结果（同一个
    字典：其中落定模型的倾角上限等按需计算的结果一并沿用）。同一抓取姿态在各释放阶段、释放位预筛与正式检查中各求一次，离线回放的长耗时
    规划中约一半的调用参数相同（2026-11-26）。dest 按对象本身区分（规划期间不变）。"""
    memo = plan_memo(svc, "place")
    if memo is None:
        return _slot_place(svc, arm, dest, slot, alongs, e, R, h_g, upright, below, margins, c_off, release_w, near, yaw_unc, flip, family,
                           below_ends, drop)
    key = (arm, id(dest), memo_key((slot, alongs, e, np.asarray(R, float), float(h_g), bool(upright), below, margins,
                                    None if c_off is None else np.asarray(c_off, float), release_w, list(near or ()), float(yaw_unc),
                                    bool(flip), family, None if below_ends is None else tuple(float(v) for v in below_ends), bool(drop))))
    if key not in memo:
        memo[key] = _slot_place(svc, arm, dest, slot, alongs, e, R, h_g, upright, below, margins, c_off, release_w, near, yaw_unc, flip, family,
                                below_ends, drop)
    return memo[key]


def _slot_place(svc, arm: str, dest: dict, slot: int, alongs, e: dict, R, h_g: float, upright: bool = False,
                below: Optional[float] = None, margins=None, c_off=None, release_w: Optional[float] = None, near=None,
                yaw_unc: float = 0.0, flip: bool = False, family: Optional[str] = None, below_ends: Optional[tuple] = None,
                drop: bool = False) -> dict:
    """带格的放置位的释放要求（poses.carry_seq 的 place）。e：闭环接近结束时的估计；R：抓取时的法兰姿态；h_g：TCP 到物体
    底部的距离；alongs：dest.choose_slot 给出的放得进的全部方向（按余量从大到小）；margins：各方向的每侧余量（choose_slot 的
    "margins"；缺省按 e 的占地与 dest.along_margin 计算）。c_off：抓取时从抓取点到物体中心的水平向量（抓取点偏离中心时给出，
    _take 的 coff_of）：平放时悬挂段的末端取物体底面中心，释放时物体中心（而不是 TCP）对准放置位中心；立起时较长的一端（物体中心
    所在的一侧）朝下。release_w：松开时两指内侧面的间距（缺省按物体在开合方向上的尺寸 + 2 × OPEN_MARGIN + 1 cm）。
    near：相邻放置位里已登记的物体（dest.placed_obstacle 的结果，该臂基座系；缺省没有）：释放高度与松开宽度须避开它们，见 low / open_w。

    body   被夹持物体外形表面的采样点（法兰系、相对 TCP，motion.body_points）：平放时为 flat_body 的外形，立起放入时为落定模型所用的外形
           （厚度方向按底面在 TCP 下方 h_g 放置）。搬运、立起、下放各段的路径检查按它检查被夹持物体与已登记物体、桌面（motion.path_metrics）。
    hang   被夹持物体的悬挂段：法兰系中从 TCP 指向物体最低端的向量（随夹爪刚性转动）。平放时为抓取时的竖直向下方向 × h_g；立起放入时
           第 0 行指向物体下端面的中心（长边朝下的一端：法兰 y 分量为正的一端，与夹爪水平的立起姿态一致，× below；另加厚度方向上
           “厚度 / 2 − h_g”的偏移），另一行为抓取时的竖直向下方向 × h_g。释放时对准放置位中心的是第 0 行的末端。
           （2026-11-21 之前立起时对准放置位中心的是 TCP 所在的直线，物体在厚度方向上偏离格中心“厚度 / 2 − h_g”，落定模型也按物体中线
           在该直线上计：回放 2026-11-20 灰色眼镜盒（厚 3.3 cm）立起放进 48.5 mm 宽的格 6，偏 16 mm，沿口以下的部分越出开口约 9 mm。
           11-20 试过改为对准下端面中心，夹爪相应外移约 1 cm，没有模型的收纳盒场景中下放时夹爪本体经过收纳盒而不通过，当时撤回；
           现在路径检查按被夹持物体的完整外形判定，重新采用。）
           搬运、立起、下放各段的路径检查按它检查被夹持物体（motion.hang_points）。
    limits 释放时悬挂方向允许偏离竖直的角度，按倾斜方向相对格轴的方向分别计算：(开合方向角 psi, 方向序号 k) → (绕开合方向的允许角,
           绕水平横轴的允许角, 合成判据 fits(R, R_竖直))，供 poses.keep_dirs / keep_cands 使用。绕开合方向 c 倾斜时悬挂段沿 b = n × c 移动、
           绕 b 横滚时沿 c 移动；该方向的位移允许量 room(t) 由格沿长边、沿短边的每侧余量（物体占地按释放时的朝向投影到格轴）扣除 TILT_SAFE
           得到（圆形格各方向相同）。三项限制取最小者，不超过 poses.ALIGN_TILTS 的最大值：① 落定模型（settle.py）：按物体外形、下放终点的
           位姿与该格（开口每侧扣除 TILT_SAFE）求松开后的落定结果，可接受（settle.acceptable：进格，回正落到内底，或斜靠在格壁上而重心在
           开口之内；搭在沿口上、翻出、与格壁干涉都不接受；斜靠时伸出开口的部分计入登记范围，settle.registered）且落定后物体不压在张开的手指与夹爪本体上（settle.hits，按落定后的位姿）的最大角度。此前为“悬挂长度
           L × sinθ ≤ room”（假定 TCP 以下整段都在格内，偏严：2026-11-19 离线穷举托盘第二轮场景，真实外形下可行的 387 个立起放入构型按它只剩
           37 个；直接去掉它时，只插入几厘米的高物体以 30° 倾斜松开后斜靠在格里，现由落定模型判定）；
           ② 松开后转回的位移：物体以最先着地的角点为支点转回原姿态，该角点的水平位移 ≤ room（平放的细长物体沿长边倾斜时为半长 × (1 − cosθ)；
           悬挂长度为 0 的薄物体由它限制）；③ 沿口截面（depth_tilt：沿口高度处截面的横向占用 d × tanθ + 宽 / 2 × (1 / cosθ − 1) ≤ room）。
           两个轴同时倾斜时由合成判据检查落定模型的结果与转回位移。释放姿态由 poses.keep_cands 生成：悬挂方向保持竖直
           （再在允许角内倾斜），TCP 平移使悬挂段末端对准放置位中心。每侧余量由选格尺寸决定（_take 的 fit_size：闭环实测与头部粗略占地逐维取较大者）。
           "tilt_max" / "roll_max"：各方向（alongs）代表开合方向角下绕 c / 绕 b 的允许角；"tilt_parts"：各项限制的值、插入深度与两个方向的余量；
           "why"：按格的长边 / 短边方向写明允许角与依据；"slot_axis"：矩形格的长边方向（倾斜进入，poses.slant_cands；圆形格为 None）；
           "reach"：物体占地的水平半跨度（poses.release_floor）。
    release_risk (释放姿态, 方向序号) → 松开后的结果类别："fall"（整体在沿口以上倾斜松开，倒平后占地超出开口，settle.fall_out）/ "lean"（斜靠或倒在
           格内）/ "near"（夹爪避不开相邻放置位里已登记的物体，见 low）/ None（回正）。poses.keep_cands 不采用 "fall"、"near" 的释放姿态，
           "lean" 的排在回正的候选之后（LEAN_BIAS）。
    settled (释放姿态, TCP 高度 = 缺省为下放后的高度) → 落定模型的结果（settle.settle；另带 "fingers_hit"），放入后登记顶端高度用（run 的 placed_entry）。
           此前各方向都按选格的最小余量计算：2026-11-19 灰色眼镜盒立起放进 81.5 × 77.5 mm 的格 4、浅蓝眼镜盒放进 123 × 77.5 mm 的格 0，
           允许约 4°，示教中物体沿格 0 的长边倾斜 12°~18° 放入。此前释放姿态的倾角按绝对值在 0°、±15°、±30° 中选择，与抓取姿态无关：
           2026-11-18 水瓶（L = 15.5 cm）释放时偏离竖直 33°，瓶底偏离 8.3 cm，没有进入 Ø87 mm 的圆格（每侧余量约 1.1 cm）。
    psis   释放位开合方向的水平方向角（按 alongs 的顺序分组）：平放且须按放置位的方向放入（alongs 不含 None）时，放置位的该方向转过
           “抓取时开合方向相对物体长边的夹角”（物体随夹爪刚性转动）及其反向；立起放入时开合方向对着物体立起后占地（宽 × 厚）中较长的宽，
           按 alongs 沿放置位的长边或短边（None 为每 45° 一个）；平放且任意朝向放得进时为 None（朝向由求解选择）。
    low    释放姿态 → 下放后 TCP 相对桌面的高度：指尖高出该放置位沿口 REL_RIM（倾斜时另加指尖下沿的下垂量；立起时夹爪水平，本体下沿
           也须高出沿口；平放时夹爪本体或腕部相机低于 TCP 的，同样按其最低处高出沿口，见 low0），且物体最低点高出内底 REL_FLOOR（内底未知时不低于沿口以下 INSERT_DEPTH），取两者中较高者。物体最低点按物体外形
           （平放的长方体，水平方向以 TCP 的垂足为中心；立起时沿长边取 ±below）随释放姿态转动后的最低角点计算。
           给出 near 时另加 release_plan 的抬高量（2026-11-25 起）：张开到松开宽度的夹爪（两指、本体、腕部相机的采样点，与路径检查相同的
           模型与 NEAR_MARGIN）位于相邻放置位里已登记物体的范围上方时（占地，或其沿口以上伸出开口的范围 "reach"），须高出该物体的登记高度：
           相邻格里的物体登记到多高，指尖就不低于它。依次：① 张开到 release_w 不进入任何相邻物体的范围：不抬高；② 收窄松开宽度（不小于
           物体在开合方向上的尺寸 + 2 × REL_OPEN_MIN）后两指不进入：不抬高，松开宽度取不进入的最大值（取整到 mm；手指留在本放置位的开口
           与格壁上方）；③ 抬高到高出相邻物体（不超过 REL_RAISE_MAX）；④ 其余：该释放姿态不采用（release_risk 为 "near"）。④ 只在最窄的
           松开宽度下夹爪仍进入相邻物体的范围时出现，这样的姿态下放段的路径检查同样不通过（判据相同），不比此前多排除。
           抬高使物体多下落同样的距离，只用于松开后竖直落入的释放姿态（raise_ok）：物体各棱偏离最近的竖直 / 水平方向不超过 settle.FREE_TILT
           （与 settle.fall_out 相同的判据），立起放入的物体抬高后下端仍低于沿口最低处 REL_RAISE_INSERT 以上（落入轮见下方 drop）；
           不满足时按 ④。落定模型
           （settled / limits / release_risk）都按抬高后的高度计算，立起的物体因此倒向格壁的由原有判据拒绝。
           2026-11-25 实机：深蓝眼镜盒平放进 0 号格（宽 77.5 mm），指尖高 11.2 cm（沿口 10.18 cm + REL_RIM），松开宽度 8.9 cm 大于格宽，
           手指位于相邻 2 号格里登记为 12.3 cm 的纸巾包上方以下，下放段被路径检查拒绝。
    drop   立起放入的落入轮（2026-12-03）：③ 的抬高上限改为 REL_RAISE_MAX_UPRIGHT，抬高后物体下端至多高出沿口最高处 REL_DROP_RIM（对准格中心、
           竖直落入；转正后截面越出开口的不采用，见 release_risk），下端高于沿口最低处 − REL_RAISE_INSERT 的为“抬高后松开”（release_risk 的
           "drop"），与前面轮次相同的候选（"dup"）不再试，其余判据不变。原有族的结果带 "drops"（同一组释放姿态族的落入轮，首次调用时
           生成）：poses.carry_seq 在原有族、扩展族与降低的释放位都不通过后才依次试，原做法可行时结果不变。2026-12-02 晚立起放入的失败中，相邻格里立着的眼镜盒、遥控器挡住了
           水平夹爪的本体，插入 REL_RAISE_INSERT 时抬高量不超过约 4 cm，越过它们须抬高 4~13 cm。
    open_w 释放姿态 → 松开时两指内侧面的间距 m（release_w，或上述 ② 收窄后的值）：下放段的路径检查（poses.carry_seq）与实际松开
           （_take → deliver）都按它。
    upright（立起放入，见 take）：物体在 TCP 下方 below（缺省半长 + UPRIGHT_MARGIN，见 take）。
    yaw_unc（立起放入，upright_dims）：偏斜夹持的残余转角 rad。立起后它是物体绕“抓取时的竖直方向”（释放时的水平横轴 b）的未知转动，
           与绕 b 的横滚同向：limits 给出的绕 b 允许角扣除该值（不足时该方向不给候选），合成判据与 release_risk 另按指令姿态绕该轴 ±yaw_unc
           的两个姿态判定（三者都满足才接受，结果类别取三者中最不利者）。占地不外扩（2026-12-01 实机，见 upright_dims）。"""
    n = svc.calib.table_n[arm]
    s = dst.slot_of(dest, slot)
    R = np.asarray(R, float)
    ax = _hz(e["axis"], n)
    ay = np.cross(n, ax)
    alongs = list(alongs) if isinstance(alongs, (list, tuple)) else [alongs]
    L_e, W_e = float(e["length"]), float(e["width"])
    T_e = float(e.get("height_top", e["height"]))
    if margins is None or len(margins) != len(alongs):
        fl, fw = (min(L_e, W_e), T_e) if upright else (L_e, W_e)
        margins = [dst.along_margin(s, fl, fw, a_, round_obj=max(fl, fw) < ROUND_FIT * min(fl, fw)) for a_ in alongs]
    down = R.T @ (-np.asarray(n, float))                    # 抓取时的竖直向下方向（法兰系）
    c_g = _hz(R[:, 2], n)
    delta = float(np.arctan2(n @ np.cross(ax, c_g), ax @ c_g))  # 平放：抓取时开合方向相对物体长边的夹角（物体随夹爪刚性转动）
    # 物体最低点的下限：内底已知（模型）时高出内底 REL_FLOOR；未知（dest.cavity）时至多低于沿口 INSERT_DEPTH
    bottom = float(s["floor_h"]) + REL_FLOOR if s.get("floor_h") is not None else float(s["rim_h"]) - INSERT_DEPTH
    c_off = None if c_off is None else np.asarray(c_off, float) - (np.asarray(c_off, float) @ n) * n
    if upright:
        hb = 0.5 * max(L_e, W_e) + UPRIGHT_MARGIN if below is None else float(below)
        u_ax = R.T @ ax
        if c_off is not None and float(np.linalg.norm(c_off)) > 0.005:
            u_ax = u_ax if float(ax @ c_off) >= 0 else -u_ax   # 抓取点偏离中点：物体中心所在的一侧（较长的一端）朝下
        else:
            u_ax = u_ax if u_ax[1] >= 0 else -u_ax          # 长边朝下的一端：法兰 y 分量为正（夹爪水平时法兰 y 轴竖直向下，见 poses.keep_R）
        if flip:
            # 扩展族（upright_families）：另一端朝下。没有 below_ends 时按中点已知计：抓取点偏离中点时朝下的是较短的一段，悬挂长度减少
            # 2 × 偏离量
            if below_ends is None and c_off is not None and float(np.linalg.norm(c_off)) > 0.005:
                hb = max(hb - 2.0 * float(np.linalg.norm(c_off)), 0.5 * max(L_e, W_e) - float(np.linalg.norm(c_off)) + UPRIGHT_MARGIN)
            u_ax = -u_ax
        if below_ends is not None:                          # 两端各自的悬挂长度上界（_take：upright_below，沿 e 的长边方向的 + 端、− 端）
            hb = float(below_ends[0] if float(u_ax @ (R.T @ ax)) >= 0 else below_ends[1])
        # 第 0 行指向物体下端面的中心：沿长边 hb，另加厚度方向上端面中心相对 TCP 的偏移（平放抓取时 TCP 在底面以上 h_g、厚度 T_e：
        # 立起后物体的中线偏离 TCP 所在的直线 T_e / 2 − h_g）。释放时对准放置位中心的是这一点（poses.keep_cands）
        hang = np.array([hb * u_ax + (0.5 * T_e - float(h_g)) * (R.T @ np.asarray(n, float)), float(h_g) * down])
        L_h, half_a = hb, hb
        if alongs == [None]:
            groups = [[k * np.pi / 4 for k in range(8)]]
        else:
            # 开合方向对着物体的宽（立起后占地为宽 × 厚）。along 的含义与选格相同（dest.along_margin）：“axis” 为占地两维中较大的一维沿格长边，
            # 因此宽不小于厚时开合方向沿格长边，厚大于宽时沿格短边。2026-11-30 此前 “axis” 一律取格长边：纸巾包立起后厚 8.0 / 9.1 cm、
            # 宽 7.4 / 6.3 cm，释放姿态比选格时核对的朝向转了 90°，两次都没有任何释放姿态候选，报为“释放位不可达”
            w_up = min(L_e, W_e)
            groups = []
            for along in alongs:
                if along is None:                           # 任意朝向（与其余方向同列时：扩展族中的另一端朝下）
                    groups.append([k * np.pi / 4 for k in range(8)])
                    continue
                if dst.is_yaw(along):                       # 占地较长的一维相对格长边转过 along°（dest.slot_fits 的 free_yaw、upright_families）
                    a_ = np.radians(float(along))
                    d_l = np.cos(a_) * _hz(s["axis"], n) + np.sin(a_) * np.cross(n, _hz(s["axis"], n))
                    c_t = d_l if w_up >= T_e else np.cross(n, d_l)
                else:
                    c_t = _hz(s["axis"], n) if (along == "axis") == (w_up >= T_e) else np.cross(n, _hz(s["axis"], n))
                psi = float(np.arctan2(c_t[1], c_t[0]))
                groups.append([psi, psi + np.pi])
    else:
        hb = None
        hang = np.array([float(h_g) * down])
        if c_off is not None:                               # 末端取物体底面中心（TCP → 物体中心的垂足），另检查 TCP 正下方
            hang = np.array([R.T @ (c_off - float(h_g) * np.asarray(n, float)), float(h_g) * down])
        L_h, half_a = float(h_g), 0.5 * L_e
        groups = None
        if None not in alongs:
            groups = []
            for along in alongs:
                tgt = _hz(s["axis"], n)
                if along == "across":
                    tgt = np.cross(n, tgt)
                c_rel = np.cos(delta) * tgt + np.sin(delta) * np.cross(n, tgt)
                psi = float(np.arctan2(c_rel[1], c_rel[0]))
                groups.append([psi, psi + np.pi])
    t_cap = np.radians(max(abs(float(x)) for x in ALIGN_TILTS))
    # 物体外形相对 TCP 的角点（抓取时，法兰系）：平放的长方体（长 × 宽 × 顶面高度，底面在桌面上）；立起放入时沿长边取 ±hb
    o_c = c_off if (c_off is not None and not upright) else np.zeros(3)     # 外形中心（平放时为物体中心）
    corners = np.array([o_c + sa * half_a * ax + sb * 0.5 * W_e * ay + z * np.asarray(n, float)
                        for sa in (-1, 1) for sb in (-1, 1) for z in (-float(h_g), T_e - float(h_g))]) @ R
    rim_body = BODY_DEPTH + NEAR_MARGIN if upright else 0.0
    # 落定模型（settle.py）的物体外形：尺寸、各轴在法兰系中的方向、外形中心相对 TCP 的位置（法兰系）。立起时长轴为物体长边（另加
    # UPRIGHT_MARGIN：抓取点沿长边的偏差），下端在 TCP 下方 hb；平放时为长 × 宽 × 顶面高度，近似圆形的物体按圆柱
    up_f = R.T @ np.asarray(n, float)                        # 抓取时的竖直向上方向（法兰系）
    unc_ = max(float(yaw_unc), 0.0) if upright else 0.0     # 偏斜夹持的残余转角（立起放入），见说明的 yaw_unc

    def dev_R(R_rel, dv: float) -> np.ndarray:
        """残余转角 dv：被夹持物体绕“抓取时的竖直方向”（释放姿态 R_rel 下为过 TCP 的水平轴）的转动（基座系），夹爪不动。"""
        return np.eye(3) if not dv else _rot_n(np.asarray(R_rel, float) @ up_f, float(dv))

    if upright:
        H_b = max(L_e, W_e) + UPRIGHT_MARGIN
        body_size = np.array([min(L_e, W_e), T_e, H_b])
        body_axes = np.column_stack([np.cross(up_f, u_ax), up_f, -u_ax])
        body_c = (hb - 0.5 * H_b) * u_ax + (0.5 * T_e - float(h_g)) * up_f     # 厚度方向按实际位置：平放抓取时底面在 TCP 下方 h_g
        body_round = False
    else:
        body_size, body_axes, body_c, body_round = flat_body(e, R, n, h_g, o_c)
    ext_c = float(max(L_e, W_e)) if body_round else float(np.abs(body_axes[2]) @ body_size)     # 物体在开合方向上的尺寸
    rel_w = float(release_w) if release_w is not None else ext_c + 2 * OPEN_MARGIN + 0.01
    # 夹爪碰撞模型的采样点（两指与本体，不含 TCP 与腕部相机），相对 TCP、法兰系
    _unit = type("C", (), {"tcp": {arm: np.zeros(3)}, "T_flange_cam": {arm: np.eye(4)}})()
    G_f, G_r, _ = grip_points(_unit, arm, np.zeros(6), rel_w)
    G_f, G_r = G_f[1:GRIP_N_PTS - 1], G_r[1:GRIP_N_PTS - 1]
    near_obs = list(near or ())
    # 相邻物体的判据参数（near_lift 每次调用都相同，预先求出）：(高度上界 + NEAR_MARGIN, 占地中心, 占地长轴, 占地短轴, 占地, 名称)
    near_pre = []
    for o in near_obs:
        fp = o.get("reach") or o
        ax_o = _hz(fp["axis"], n) if fp.get("axis") is not None else None
        near_pre.append((float(o["h_up"]) + NEAR_MARGIN, np.asarray(fp["foot"], float), ax_o, None if ax_o is None else cross3(n, ax_o), fp,
                         str(o.get("name"))))
    grip_cache: dict = {}
    plan_cache: dict = {}
    plan_who: dict = {}

    def grip_rel(w_: float) -> tuple:
        """两指间距 w_（取整到 mm）时夹爪采样点（两指、本体；标定中有腕部相机的位置时含相机）相对 TCP 的位置（法兰系）、水平半径、竖直余量。"""
        key = round(float(w_), 3)
        if key not in grip_cache:
            P_, r_, v_ = grip_points(_unit, arm, np.zeros(6), key)
            P_, r_, v_ = P_[1:GRIP_N_PTS - 1], r_[1:GRIP_N_PTS - 1], v_[1:GRIP_N_PTS - 1]
            cam_T, tcp_f = getattr(svc.calib, "T_flange_cam", None), getattr(svc.calib, "tcp", None)
            if cam_T is not None and tcp_f is not None and arm in cam_T and arm in tcp_f:
                P_ = np.vstack([P_, np.asarray(cam_T[arm], float)[:3, 3] - np.asarray(tcp_f[arm], float)])
                r_, v_ = np.append(r_, CAM_R), np.append(v_, CAM_R)
            grip_cache[key] = (P_, r_, v_)
        return grip_cache[key]

    def deep(R_rel) -> float:
        """释放姿态 R_rel 下物体最低点在 TCP 下方的距离（按外形角点）。"""
        return max(0.0, float(np.max(-(corners @ np.asarray(R_rel, float).T) @ n)))

    def body_drop(R_rel) -> float:
        """释放姿态 R_rel 下夹爪本体与腕部相机（采样点含竖直余量）的最低处在 TCP 下方的距离 m（高于 TCP 时为负）。"""
        P_, _, v_ = grip_rel(rel_w)
        k0 = FINGER_PTS.stop - FINGER_PTS.start             # grip_rel 不含 TCP：前面为手指，其后为本体与相机
        return float(np.max(-(P_[k0:] @ np.asarray(R_rel, float).T) @ n + v_[k0:]))

    def low0(R_rel) -> float:
        """不考虑相邻放置位里的物体时下放后 TCP 相对桌面的高度。"""
        R_rel = np.asarray(R_rel, float)
        # 立起时夹爪水平，本体在 TCP 后方、下沿比 TCP 低 BODY_DEPTH：本体也须高出沿口（2026-11-18 眼镜盒立起后夹持点以下约 6 cm，
        # 按指尖定的下放高度使本体低于沿口，下放段经过“该格以外的部分”被拒绝）。
        # 平放时按释放姿态计算本体与相机的最低处（顶抓时本体在 TCP 上方，为 0）：2026-12-01 23:15 实机水瓶侧抓（夹爪水平，抓取点在瓶底以上
        # 12.2 cm），此前只按指尖定下放高度，本体下沿低于 6 号圆格一带的沿口（10.8~12.0 cm），12 种释放姿态的下放直线都经过托盘被拒绝，改放 2 号格
        body_ = rim_body if upright else max(0.0, body_drop(R_rel) + NEAR_MARGIN)
        return max(float(s["rim_h"]) + REL_RIM + max(tilt_floor(R_rel, n), body_), bottom + deep(R_rel))

    def near_lift(R_rel, w_: float, h_tcp: float, hits_out: Optional[list] = None) -> float:
        """释放姿态 R_rel、TCP 高 h_tcp、两指间距 w_ 时，夹爪须再抬高多少才不进入相邻放置位里已登记物体的范围 m（≤ 0：不需要）。
        判据与路径检查（motion._hits，端点附近的间距 NEAR_MARGIN）相同：采样点的最低处低于“登记的高度上界 + NEAR_MARGIN”，且水平位置在
        占地外扩“采样点半径 + NEAR_MARGIN”以内。占地取该物体沿口以上伸出开口的范围（"reach"，有时）：夹爪始终在沿口以上。"""
        P_, r_, v_ = grip_rel(w_)
        D = P_ @ np.asarray(R_rel, float).T                   # 各采样点相对 TCP 的位置（基座系）
        tcp_hz = np.asarray(s["centre"], float) - _hzv(np.asarray(R_rel, float) @ w0, n)     # TCP 的水平位置（悬挂段末端对准放置位中心）
        h = float(h_tcp) + D @ n - v_
        lift = 0.0
        for top_o, foot_o, ax_o, ay_o, fp, name_o in near_pre:
            low_ = h < top_o
            if not low_.any():
                continue
            d = tcp_hz + D[low_] - foot_o
            d = d - np.outer(d @ n, n)
            rr = r_[low_] + NEAR_MARGIN
            if ax_o is not None:
                hit = (np.abs(d @ ax_o) < 0.5 * float(fp["length"]) + rr) & (np.abs(d @ ay_o) < 0.5 * float(fp["width"]) + rr)
            else:
                hit = np.linalg.norm(d, axis=1) < float(fp["radius"]) + rr
            if hit.any():
                lift = max(lift, float(np.max(top_o - h[low_][hit])))
                if hits_out is not None:                    # 挡住夹爪的相邻物体（名称与须抬高的量），供报错说明（near_who）
                    hits_out.append((float(np.max(top_o - h[low_][hit])), name_o))
        return lift

    def free_w(R_rel, h_tcp: float) -> Optional[float]:
        """释放姿态 R_rel、TCP 高 h_tcp 时，夹爪不进入相邻物体范围（near_lift ≤ 0）的最大松开宽度 m（取整到 mm，不超过 rel_w，不小于
        “物体在开合方向上的尺寸 + 2 × REL_OPEN_MIN”）；最窄时仍进入（夹爪本体在相邻物体上方，或手指收窄后仍在其范围内）为 None。"""
        lo_, hi_ = int(np.ceil((ext_c + 2 * REL_OPEN_MIN) * 1e3 - 1e-6)), int(np.floor(rel_w * 1e3 + 1e-6))
        if lo_ > hi_ or near_lift(R_rel, lo_ * 1e-3, h_tcp) > 0:
            return None
        while lo_ < hi_:                                    # 收窄时两指向内移动、远离两侧的相邻物体：单调，二分
            mid = (lo_ + hi_ + 1) // 2
            lo_, hi_ = (mid, hi_) if near_lift(R_rel, mid * 1e-3, h_tcp) <= 0 else (lo_, mid - 1)
        return lo_ * 1e-3

    def raise_ok(R_rel, h_tcp: float) -> bool:
        """释放姿态 R_rel 能否把释放高度抬到 TCP 高 h_tcp：物体各棱偏离最近的竖直 / 水平方向不超过 settle.FREE_TILT（多下落的一段中物体
        不受格壁约束，倾斜松开会偏转、搭在沿口上）；立起放入的物体下端另须低于沿口最低处 REL_RAISE_INSERT 以上。离线回放 2026-11-19 /
        11-20 / 11-24 的托盘任务：不加这两项时，偏离竖直 17° 立起的眼镜盒下端只在沿口以下 1.5 cm 处松开，独立判定中搭在沿口上。
        落入轮（drop）：立起放入的物体下端至多高出沿口最高处 REL_DROP_RIM（另由 release_risk 的 settle.right_out 检查转正后的占地）。"""
        Rb = np.asarray(R_rel, float) @ body_axes
        devs = [float(np.arccos(np.clip(abs(float(Rb[:, i_] @ n)), 0.0, 1.0))) for i_ in range(3)]
        if max(min(d_, 0.5 * np.pi - d_) for d_ in devs) > stl.FREE_TILT + 1e-9:
            return False
        if not upright:
            return True
        bottom = float(h_tcp) - deep(R_rel)
        if drop:
            return bottom <= float(s["rim_h"]) + REL_DROP_RIM + 1e-9
        return bottom <= float(s.get("rim_lo", s["rim_h"])) - REL_RAISE_INSERT + 1e-9

    def dropped(R_rel) -> bool:
        """立起放入的释放姿态 R_rel 是否为“抬高后松开”（只在落入轮出现）：release_plan 抬高了释放高度，且抬高后物体下端不低于沿口最低处
        REL_RAISE_INSERT。"""
        if not upright or release_plan(R_rel)[0] <= 0:
            return False
        return float(low(R_rel)) - deep(R_rel) > float(s.get("rim_lo", s["rim_h"])) - REL_RAISE_INSERT + 1e-9

    def release_plan(R_rel) -> tuple:
        """释放姿态 R_rel 的 (释放高度的抬高量 m, 松开时两指内侧面的间距 m, 是否不采用)，规则见上方说明的 low。没有 near 时为 (0, rel_w, False)。"""
        if not near_obs:
            return 0.0, rel_w, False
        R_rel = np.asarray(R_rel, float)
        key = np.round(R_rel, 5).tobytes()
        if key not in plan_cache:
            h0 = low0(R_rel)
            # 下放段的路径检查按“松开宽度 − 1 cm”（下探前的基本张开宽度，_take 的 check）：两个宽度都检查
            lift = max(near_lift(R_rel, w_, h0) for w_ in {rel_w, max(rel_w - 0.01, 0.0)})
            out_ = (0.0, rel_w, False)
            if lift > 0:
                w_free = free_w(R_rel, h0)
                if w_free is not None:
                    out_ = (0.0, w_free, False)
                elif lift <= (REL_RAISE_MAX_UPRIGHT if drop else REL_RAISE_MAX) and raise_ok(R_rel, h0 + lift + 0.001):
                    out_ = (lift + 0.001, rel_w, False)
                else:
                    out_ = (0.0, rel_w, True)
                    hits_: list = []                        # 最窄的松开宽度下仍挡住夹爪的相邻物体，按须抬高的量由大到小
                    near_lift(R_rel, (ext_c + 2 * REL_OPEN_MIN), h0, hits_)
                    plan_who[key] = list(dict.fromkeys(nm_ for _, nm_ in sorted(hits_, key=lambda x: -x[0])))
            plan_cache[key] = out_
        return plan_cache[key]

    def near_who(R_rel) -> list:
        """释放姿态 R_rel 因相邻放置位避让不采用（release_plan 的第 3 项为 True）时，挡住夹爪的相邻物体名称（须抬高的量由大到小）；其余为空。"""
        release_plan(R_rel)
        return plan_who.get(np.round(np.asarray(R_rel, float), 5).tobytes(), [])

    def low(R_rel) -> float:
        return low0(R_rel) + release_plan(R_rel)[0]

    # ---- 允许的倾斜：按倾斜方向相对格轴的方向分别计算 ----
    # keep_cands 绕开合方向（c）倾斜时悬挂段沿 b = n × c 移动，绕水平横轴 b 横滚时沿 c 移动。格的每侧余量按方向分开：矩形格沿长边
    # (长 − 物体占地在该方向的尺寸) / 2、沿短边 (宽 − …) / 2（物体占地的朝向由释放时的开合方向决定：立起时宽沿开合方向、厚沿 b；平放时
    # 长边 = 开合方向转回抓取时的夹角 delta）；圆形格各方向相同。沿水平方向 t 的位移允许量 room(t) = min((余量_x − TILT_SAFE) / |t·x|,
    # (余量_y − TILT_SAFE) / |t·y|)。三项限制各按 room(倾斜方向) 计算，取最小者，不超过 t_cap：
    #   悬挂长度  L × sinθ ≤ room（L：TCP 到物体最低点，平放为 h_g、立起为 below）；
    #   转回位移  松开后物体以最先着地的角点为支点转回原姿态，落定后的占地相对对准中心时平移该角点的水平位移（按外形角点计）：平放的
    #             细长物体沿长边倾斜 θ 时为半长 × (1 − cosθ)。悬挂长度为 0 的平放薄物体此前没有限制，倾斜取到上限（2026-11-19 细长遥控器
    #             14.5 cm 放进格 6，每侧余量 4.2 mm，释放姿态偏离竖直 41°，在搬运高度松开后滑进格 1）；
    #   插入深度  depth_tilt，宽度取物体在倾斜平面内的跨度。
    # 此前各方向都按选格的最小余量计算（tray7 格 0 为 123 × 77.5 mm，立起的眼镜盒沿长边余量 27 mm、沿短边 19 mm，按 19 mm 计），
    # 示教中物体沿格长边倾斜 12°~18° 放入，程序只允许约 4°~15°
    sx = _hz(s["axis"], n)
    sy = np.cross(n, sx)
    A_s, B_s = float(s["length"]), float(s["width"])
    rnd = s.get("shape") == "round"
    f1, f2 = (min(L_e, W_e), T_e) if upright else (L_e, W_e)     # 占地：立起时宽（沿开合方向）× 厚；平放时长（沿物体长边）× 宽
    round_o = max(f1, f2) < ROUND_FIT * min(f1, f2)
    hang_u = u_ax if upright else down
    Rv = keep_R(n, hang_u, 0.0)
    w0 = hang[0]
    Xf = corners - w0                                       # 外形角点相对悬挂段末端（对准放置位中心的点），法兰系

    def fp_axes(psi: float) -> tuple:
        """开合方向角 psi 释放时物体占地的两个方向（f1、f2 各自所沿的水平方向）。"""
        c_r = _hz(np.array([np.cos(psi), np.sin(psi), 0.0]), n)
        d1 = c_r if upright else np.cos(delta) * c_r - np.sin(delta) * cross3(n, c_r)
        return d1, cross3(n, d1)

    def margins_xy(psi: float, k: int) -> tuple:
        """开合方向角 psi、第 k 个方向（alongs）释放时格的每侧余量 (沿格长边, 沿格短边) m。选格给出的余量（margins）小于按几何计算的较小者时
        （选格尺寸与 e 不同、或指定的放置位按 0 计）两个方向一同减去差值。"""
        mk = float(margins[min(k, len(margins) - 1)])
        if rnd:
            return mk, mk
        d1, d2 = fp_axes(psi)
        if round_o:
            ex = ey = max(f1, f2)
        else:
            ex = f1 * abs(float(d1 @ sx)) + f2 * abs(float(d2 @ sx))
            ey = f1 * abs(float(d1 @ sy)) + f2 * abs(float(d2 @ sy))
        mx_, my_ = 0.5 * (A_s - ex), 0.5 * (B_s - ey)
        off = min(0.0, mk - min(mx_, my_))
        return mx_ + off, my_ + off

    S_ax = np.column_stack([sx, sy, np.asarray(n, float)])  # 格系的三个轴（基座系）
    # 落定模型只用于内底已知的格（带模型的放置位）。内底未知的格（没有模型的收纳盒）物体松开后还要下落未知的深度，回正 / 斜靠判断不了：
    # 允许的倾斜沿用“悬挂长度项”（偏严），放入后的顶端高度由 cavity_check 按图像修正
    floor_known = s.get("floor_h") is not None
    model_cache: dict = {}
    settled_cache: dict = {}

    def slot_eff(psi: float, k: int) -> dict:
        """落定模型所用的格：开口每侧扣除 TILT_SAFE；选格给出的余量小于按几何计算的值时（见 margins_xy）再扣除差值。"""
        mk = float(margins[min(k, len(margins) - 1)])
        if rnd:
            cut = TILT_SAFE + max(0.0, dst.along_margin(s, f1, f2, None, round_obj=round_o) - mk)
        else:
            d1, d2 = fp_axes(psi)
            ex, ey = (max(f1, f2),) * 2 if round_o else (f1 * abs(float(d1 @ sx)) + f2 * abs(float(d2 @ sx)), f1 * abs(float(d1 @ sy)) + f2 * abs(float(d2 @ sy)))
            cut = TILT_SAFE + max(0.0, min(0.5 * (A_s - ex), 0.5 * (B_s - ey)) - mk)
        return {"shape": "round" if rnd else "rect", "length": A_s - 2 * cut, "width": (A_s if rnd else B_s) - 2 * cut, "rim_h": float(s["rim_h"]),
                "rim_lo": float(s.get("rim_lo", s["rim_h"])), "floor_h": s.get("floor_h"), "rim_plane": s.get("rim_plane")}

    def settled(R_rel, tcp_h: Optional[float] = None, k: int = 0, eff: bool = False, dev: float = 0.0) -> dict:
        """释放姿态 R_rel、TCP 高 tcp_h（缺省为下放后的高度 low(R_rel)）、悬挂段末端对准格中心时松开，物体的落定结果（settle.settle）。
        eff：格的开口扣除安全余量（决定允许的倾斜时）；否则按格的实际开口（登记落定后的顶端高度时）。结果另带 "fingers_hit"：落定途中物体
        是否压在张开到 rel_w 的手指或夹爪本体上（松开瞬间已在物体外形内的采样点不计：捏取、侧向抓取时物体本就贴着本体）。
        dev：物体相对夹爪的残余转角（dev_R；TCP 位置仍按指令姿态，悬挂段末端随之偏离格中心）。
        eff 且按缺省高度时结果按 (R_rel, k, dev) 缓存（允许倾斜的搜索中约三分之一的调用重复）；调用方只读取，不修改返回的字典。"""
        R_rel = np.asarray(R_rel, float)
        key = (R_rel.tobytes(), int(k), float(dev)) if eff and tcp_h is None else None
        if key is not None and key in settled_cache:
            return settled_cache[key]
        h_ = float(low(R_rel)) if tcp_h is None else float(tcp_h)
        tcp_s = S_ax.T @ (h_ * np.asarray(n, float) - _hzv(R_rel @ w0, n))     # TCP 在格系中的位置
        c_r = _hzv(R_rel[:, 2], n)
        slot_m = slot_eff(float(np.arctan2(c_r[1], c_r[0])), k) if eff else \
            {"shape": "round" if rnd else "rect", "length": A_s, "width": A_s if rnd else B_s, "rim_h": float(s["rim_h"]),
             "rim_lo": float(s.get("rim_lo", s["rim_h"])), "floor_h": s.get("floor_h"), "rim_plane": s.get("rim_plane")}
        R_o = dev_R(R_rel, dev) @ R_rel                     # 物体的姿态（残余转角之后）
        Rb, cb = S_ax.T @ R_o @ body_axes, tcp_s + S_ax.T @ (R_o @ body_c)
        res_ = stl.settle(slot_m, body_size, Rb, cb, round_body=body_round)
        # 落定后物体是否压在张开的手指或夹爪本体上：按落定后的位姿判断，采样点进入物体外形超过 FINGER_TOUCH 才算（物体回正途中轻触
        # 张开的手指不妨碍落定；压在手指上则落不到位，退回时会被带动）
        P = tcp_s + G_f @ (S_ax.T @ R_rel).T
        free = ~stl.inside(P, G_r, body_size, (Rb, cb))
        res_["fingers_hit"] = bool(res_["entered"] and free.any() and
                                   stl.hits(P[free], G_r[free], body_size, [(res_["R"], res_["centre"])], margin=-FINGER_TOUCH))
        if key is not None:
            settled_cache[key] = res_
        return res_

    def model_ok(R_rel, k: int = 0, dev: float = 0.0) -> bool:
        res_ = settled(R_rel, k=k, eff=True, dev=dev)
        return stl.acceptable(res_) and not res_["fingers_hit"]

    def release_risk(R_rel, k: int = 0) -> Optional[str]:
        """释放姿态 R_rel（可接受的姿态之中）松开后的结果类别，供 poses.keep_cands 取舍与排序（"fall" 不作为候选，"lean" 排在后面）：
        "fall"：物体整体仍在沿口以上且倾斜，倒平后占地超出该格开口（settle.fall_out > 0；开口扣除安全余量，slot_eff），或抬高后松开（dropped）
                的物体绕中心转正后截面超出开口（settle.right_out > 0：下端落在沿口上）；
        "lean"：落定模型的结果不是回正（斜靠在格壁上 / 倒在格内：settle.acceptable 接受，但占地与顶端高度的登记范围更大，可能伸到相邻格上方）；
        "near"：张开的夹爪位于相邻放置位里已登记物体的范围上方，收窄松开宽度、抬高 REL_RAISE_MAX 以内都避不开（release_plan），不作为候选；
        "drop"：立起放入、为避让相邻物体抬高后松开（dropped，只在落入轮出现），落定模型判为回正：可接受；
        "dup"：落入轮中与原有轮次相同的候选（不抬高，或抬高不超过 REL_RAISE_MAX 且仍插入沿口以下 REL_RAISE_INSERT）：原有轮次已试过，不作为候选；
        None：回正落到内底。有残余转角（yaw_unc）时另按物体绕抓取时竖直方向 ±yaw_unc 的姿态判定 "fall" / "lean"，取最不利者。"""
        R_rel = np.asarray(R_rel, float)
        if release_plan(R_rel)[2]:
            return "near"
        if drop and release_plan(R_rel)[0] <= REL_RAISE_MAX + 0.001 + 1e-9 and not dropped(R_rel):
            return "dup"
        tcp_s = S_ax.T @ (float(low(R_rel)) * np.asarray(n, float) - _hzv(R_rel @ w0, n))
        c_r = _hzv(R_rel[:, 2], n)
        out_ = None
        for dv in ((0.0, unc_, -unc_) if unc_ > 0 else (0.0,)):
            R_o = dev_R(R_rel, dv) @ R_rel
            slot_m = slot_eff(float(np.arctan2(c_r[1], c_r[0])), k)
            pose_m = (S_ax.T @ R_o @ body_axes, tcp_s + S_ax.T @ (R_o @ body_c))
            if stl.fall_out(slot_m, body_size, *pose_m) > 1e-6 or (dropped(R_rel) and stl.right_out(slot_m, body_size, *pose_m, walled=False) > 1e-6):
                return "fall"
            if floor_known and settled(R_rel, k=k, eff=True, dev=dv)["state"] != "upright":
                out_ = "lean"
        return "drop" if out_ is None and dropped(R_rel) else out_

    def model_limit(kind: str, psi: float, k: int) -> float:
        """开合方向角 psi、第 k 个方向释放时，绕 c（kind = "c"）或绕 b（"b"）倾斜的允许角 rad：自 0 起每 2.5° 检查正负两侧的落定结果，
        取连续可接受的最大角度（其后二分到约 0.1°）；竖直松开也不可接受时为 0。"""
        key = (kind, round(float(psi), 4), int(k))
        if key in model_cache:
            return model_cache[key]
        Rp = keep_R(n, hang_u, float(psi))
        if Rp is None:
            model_cache[key] = 0.0
            return 0.0
        k_ax = Rp[:, 2] if kind == "c" else np.cross(n, Rp[:, 2])
        ok = lambda th: all(model_ok(_rot_n(k_ax, sg * th) @ Rp, k) for sg in ((1.0, -1.0) if th > 0 else (1.0,)))  # noqa: E731
        lo_, hi_ = 0.0, None
        if ok(0.0):
            for th in np.arange(np.radians(2.5), float(t_cap) + 1e-9, np.radians(2.5)):
                if not ok(float(th)):
                    hi_ = float(th)
                    break
                lo_ = float(th)
            if hi_ is not None:
                for _ in range(5):
                    mid = 0.5 * (lo_ + hi_)
                    lo_, hi_ = (mid, hi_) if ok(mid) else (lo_, mid)
            else:
                lo_ = float(t_cap)
        model_cache[key] = lo_
        return lo_

    def room(t, m) -> float:
        """沿水平方向 t 允许的横向位移（各方向余量扣除 TILT_SAFE）m。"""
        if rnd:
            return max(float(m[0]) - TILT_SAFE, 0.0)
        r_ = np.inf
        for e_, m_ in ((sx, m[0]), (sy, m[1])):
            k_ = abs(float(np.asarray(t, float) @ e_))
            if k_ > 1e-6:
                r_ = min(r_, (float(m_) - TILT_SAFE) / k_)
        return float(max(r_, 0.0))

    def settle_shift(R_t, R_0, dev: float = 0.0) -> np.ndarray:
        """姿态 R_0 → R_t 时最先着地的角点（R_t 下最低者，1 mm 以内并列者取位移大的）的水平位移（基座系，悬挂段末端不动）。
        dev：物体另有残余转角（dev_R，绕过 TCP 的轴；TCP 仍按 R_t 对准，悬挂段末端随之移动）。"""
        R_t = np.asarray(R_t, float)
        Y, Y0 = (Xf @ R_t.T if not dev else (Xf + w0) @ (dev_R(R_t, dev) @ R_t).T - R_t @ w0), Xf @ np.asarray(R_0, float).T
        z = Y @ n
        D = (Y - Y0)[z <= float(z.min()) + 1e-3]
        D = D - np.outer(D @ n, n)
        return D[int(np.argmax(np.linalg.norm(D, axis=1)))]

    c0 = None if Rv is None else Rv[:, 2]
    b0 = None if Rv is None else np.cross(n, c0)
    round_e = max(L_e, W_e) < ROUND_FIT * min(L_e, W_e)
    span_of = lambda d_: abs(L_e * float(ax @ d_)) + abs(W_e * float(ay @ d_))  # noqa: E731
    c_h = _hz(R[:, 2], n)
    b_h = np.cross(n, c_h)
    # 物体在倾斜平面内的宽度与竖直尺寸（depth_tilt）：绕 c 时为垂直于开合方向的水平跨度（立起时为厚度，近似圆形的物体为直径），
    # 绕 b 时为沿开合方向的跨度（立起时为宽，近似圆形的物体为直径）；竖直尺寸平放时为顶面高度，立起时为 2 × below
    if upright:
        w_c, w_b, h_v = T_e, min(L_e, W_e), 2.0 * float(hb)
    elif round_e:
        w_c = w_b = max(L_e, W_e)
        h_v = T_e
    else:
        w_c, w_b, h_v = span_of(b_h), span_of(c_h), T_e
    cache: dict = {}

    def axis_limit(kind: str, r_: float) -> dict:
        """绕 c（kind = "c"）或绕 b（"b"）倾斜、沿倾斜方向的位移允许量 r_ 时各项限制 rad 与插入深度。"""
        key = (kind, round(float(r_), 6))
        if key in cache:
            return cache[key]
        th_h = float(min(t_cap, np.arcsin(np.clip(r_ / L_h, 0.0, 1.0)))) if L_h > 1e-6 else float(t_cap)
        if Rv is None:
            out_ = {"hang": th_h, "settle": float(t_cap), "depth": float(t_cap), "insert": None, "width": w_c if kind == "c" else w_b}
            cache[key] = out_
            return out_
        k_ax = c0 if kind == "c" else b0

        def sh(th):
            return max(float(np.linalg.norm(settle_shift(_rot_n(k_ax, sg * th) @ Rv, Rv))) for sg in (1.0, -1.0))

        if sh(t_cap) <= r_:
            th_s = float(t_cap)
        else:
            lo_, hi_ = 0.0, float(t_cap)
            for _ in range(18):
                mid = 0.5 * (lo_ + hi_)
                lo_, hi_ = (mid, hi_) if sh(mid) <= r_ else (lo_, mid)
            th_s = lo_
        wd = w_c if kind == "c" else w_b
        th_d, d_d = depth_tilt(low, deep, float(s["rim_h"]), lambda th: _rot_n(k_ax, th) @ Rv, wd, h_v, float(r_), float(t_cap))
        out_ = {"hang": th_h, "settle": th_s, "depth": float(th_d), "insert": float(d_d), "width": wd}
        cache[key] = out_
        return out_

    def lims(psi: float, k: int) -> tuple:
        """开合方向角 psi、第 k 个方向释放时：(绕 c 的允许角, 绕 b 的允许角, 余量 (x, y), 绕 c 的各项, 绕 b 的各项)。"""
        m = margins_xy(psi, k)
        c_r = _hz(np.array([np.cos(psi), np.sin(psi), 0.0]), n)
        b_r = np.cross(n, c_r)
        pc, pb = dict(axis_limit("c", room(b_r, m))), dict(axis_limit("b", room(c_r, m)))
        if floor_known:
            pc["model"], pb["model"] = model_limit("c", psi, k), model_limit("b", psi, k)
        else:                                               # 内底未知：落定模型不适用，沿用“悬挂长度项”
            pc["model"], pb["model"] = pc["hang"], pb["hang"]
        # 残余转角（yaw_unc）与绕 b 的横滚同向：绕 b 的允许角扣除它（为负时该方向不给候选，见 fits_of）
        return min(pc["model"], pc["settle"], pc["depth"]), min(pb["model"], pb["settle"], pb["depth"]) - unc_, m, pc, pb

    def fits_of(k: int):
        def fits1(R_t, R_0, dev: float = 0.0) -> bool:
            """合成转动 R_0 → R_t（两个轴同时倾斜）：转回位移按格的方向分别不超过余量 − TILT_SAFE，且落定模型的结果可接受、落定途中
            物体不碰到张开的手指（model_ok）。dev：物体另有残余转角（dev_R）。"""
            c_r = _hz(np.asarray(R_0, float)[:, 2], n)
            m = margins_xy(float(np.arctan2(c_r[1], c_r[0])), k)
            ds = settle_shift(R_t, R_0, dev) if Rv is not None else np.zeros(3)
            if rnd:
                if float(np.linalg.norm(ds)) > m[0] - TILT_SAFE + 1e-6:
                    return False
            elif any(abs(float(ds @ e_)) > m_ - TILT_SAFE + 1e-6 for e_, m_ in ((sx, m[0]), (sy, m[1]))):
                return False
            if floor_known:
                return model_ok(R_t, k, dev)
            R_o = dev_R(R_t, dev) @ np.asarray(R_t, float)
            # 内底未知：悬挂段的横向偏移不超过余量 − TILT_SAFE（原判据）；有残余转角时另加悬挂段末端偏离格中心的距离
            hv = L_h * _hzv(R_o @ hang_u, n)
            sh = _hzv(R_o @ w0 - np.asarray(R_t, float) @ w0, n)
            if rnd:
                return float(np.linalg.norm(hv)) + float(np.linalg.norm(sh)) <= m[0] - TILT_SAFE + 1e-6
            return all(abs(float(hv @ e_)) + abs(float(sh @ e_)) <= m_ - TILT_SAFE + 1e-6 for e_, m_ in ((sx, m[0]), (sy, m[1])))
        if unc_ <= 0:
            return fits1

        def fits(R_t, R_0) -> bool:
            """有残余转角时：绕 b 的允许角扣除残余转角后不为负，且指令姿态与物体 ±yaw_unc 的两个姿态都满足 fits1。"""
            c_r = _hz(np.asarray(R_0, float)[:, 2], n)
            if lims(float(np.arctan2(c_r[1], c_r[0])), k)[1] < 0:
                return False
            return all(fits1(R_t, R_0, dv) for dv in (0.0, unc_, -unc_))
        return fits

    def limits(psi: float, k: int = 0) -> tuple:
        t_c, t_b = lims(float(psi), int(k))[:2]
        return t_c, t_b, fits_of(int(k))

    # 每个方向的代表开合方向角（说明与 tilt_max / roll_max 用）：按格方向分组时取该组第一个；朝向不限的平放物体取物体长边沿格长边的方向
    if groups is not None:
        reps = [float(groups[min(k, len(groups) - 1)][0]) for k in range(len(alongs))]
    else:
        c_rep = np.cos(delta) * sx + np.sin(delta) * np.cross(n, sx)
        reps = [float(np.arctan2(c_rep[1], c_rep[0]))] * len(alongs)
    rows = [lims(p_, k) for k, p_ in enumerate(reps)]
    tilt_max = [r_[0] for r_ in rows]
    roll_max = [r_[1] for r_ in rows]

    def raised_of(p_) -> str:
        """代表开合方向角 p_ 的竖直释放姿态为避开相邻物体抬高时的说明：抬高后插入深度减小，落定模型的允许角随之收紧，
        倾角上限剔除的原因是相邻物体。不抬高时为空。"""
        Rp = keep_R(n, hang_u, float(p_)) if near_obs else None
        lift = release_plan(Rp)[0] if Rp is not None else 0.0
        if lift <= 0:
            return ""
        hits_: list = []
        for w_ in {rel_w, max(rel_w - 0.01, 0.0)}:
            near_lift(Rp, w_, low0(Rp), hits_)
        names = list(dict.fromkeys(nm_ for _, nm_ in sorted(hits_, key=lambda x: -x[0])))
        return f"释放位为避开相邻物体 {'、'.join(names)} 抬高 {lift * 100:.1f} cm，"

    def why_of(a_, p_, row) -> str:
        t_c, t_b, m, pc, pb = row
        name = "任意朝向" if a_ is None else (f"占地转 {float(a_):.0f}°" if dst.is_yaw(a_) else a_)
        pre = raised_of(p_)

        def detail(pp_):
            return (f"{'落定模型' if floor_known else '悬挂长度项（内底未知）'}限 {np.degrees(pp_['model']):.1f}°（悬挂长度 {L_h * 100:.1f} cm），松开后转回的位移限 {np.degrees(pp_['settle']):.1f}°" +
                    ("" if pp_["insert"] is None else f"，插入深度 {max(pp_['insert'], 0.0) * 100:.1f} cm、宽 {pp_['width'] * 100:.1f} cm 限 {np.degrees(pp_['depth']):.1f}°"))
        if rnd:
            return (f"{name}：{pre}悬挂方向偏离竖直不超过 {np.degrees(t_c if groups is None else min(t_c, t_b)):.1f}°（每侧余量 {m[0] * 1e3:.1f} mm − {TILT_SAFE * 1e3:.0f} mm；"
                    f"{detail(pc)}）")
        c_r = _hz(np.array([np.cos(p_), np.sin(p_), 0.0]), n)
        along_x_is_c = abs(float(np.cross(n, c_r) @ sx)) >= abs(float(c_r @ sx))     # 绕 c 倾斜时悬挂段沿格长边移动
        (tx, px), (ty, py) = ((t_c, pc), (t_b, pb)) if along_x_is_c else ((t_b, pb), (t_c, pc))
        if groups is None:                                  # 朝向不限的平放物体不横滚：只有绕开合方向的倾斜
            return (f"{name}：{pre}按释放时的朝向分方向计算（物体长边沿格长边时：沿{'格长边' if along_x_is_c else '格短边'}方向偏离竖直不超过 "
                    f"{np.degrees(t_c):.1f}°；每侧余量沿长边 {m[0] * 1e3:.1f} mm、沿短边 {m[1] * 1e3:.1f} mm − {TILT_SAFE * 1e3:.0f} mm；{detail(pc)}）")
        return (f"{name}：{pre}沿格长边方向偏离竖直不超过 {np.degrees(tx):.1f}°（每侧余量 {m[0] * 1e3:.1f} mm − {TILT_SAFE * 1e3:.0f} mm；{detail(px)}），"
                f"沿格短边方向不超过 {np.degrees(ty):.1f}°（每侧余量 {m[1] * 1e3:.1f} mm − {TILT_SAFE * 1e3:.0f} mm；{detail(py)}）")

    why = "；".join(why_of(a_, p_, row) for a_, p_, row in zip(alongs, reps, rows))
    if unc_ > 0:
        neg = [str(a_) for a_, row in zip(alongs, rows) if row[1] < 0]
        why += (f"；偏斜夹持的残余转角 ±{np.degrees(unc_):.1f}° 已从绕水平横轴的允许角中扣除，并按物体 ±{np.degrees(unc_):.1f}° 的姿态复核落定模型"
                + (f"（{'、'.join(neg)} 扣除后不足 0°，该方向不给候选）" if neg else ""))
    out = {"psis": groups, "low": low, "exempt": dst.exempt_names(dest), "walls": dst.slot_walls(dest, slot), "hang": hang,
           "body": body_points(body_size, body_axes, body_c, body_round), "hang_u": hang_u, "tilt_max": tilt_max if groups is not None else min(tilt_max), "why": why,
           "roll_max": roll_max if groups is not None else 0.0, "limits": limits, "release_risk": release_risk,
           "slot_axis": None if rnd else sx, "reach": 0.5 * float(np.hypot(f1, f2)), "settled": settled,
           "open_w": lambda R_rel: release_plan(R_rel)[1], "release_plan": release_plan, "near_who": near_who,
           "tilt_parts": [{"hang": r_[3]["hang"], "model": r_[3]["model"], "depth": r_[3]["depth"], "insert": r_[3]["insert"], "width": r_[3]["width"], "roll": r_[1],
                           "settle": r_[3]["settle"], "margins_mm": [round(r_[2][0] * 1e3, 1), round(r_[2][1] * 1e3, 1)],
                           "about_b": {k_: r_[4][k_] for k_ in ("hang", "model", "settle", "depth", "insert", "width")}} for r_ in rows]}
    if upright:
        out.update(upright=True, below=hb)
        tag = "，对准后从沿口上方落入" if drop else ""
        if family is not None:                              # 扩展族自身（upright_families 生成）：不再扩展
            out.update(family_why=family + tag, group_bias=[WIDE_BIAS] * len(alongs), tilt_cap=WIDE_TILT_MAX,
                       family=[f"{family}（{why_of_dir(a_)}）{tag}" for a_ in alongs])
        elif drop:                                          # 原有族的落入轮：不再扩展
            out.update(family_why="原有释放姿态族" + tag)
        else:
            wide_: dict = {}

            def wide() -> list:
                """原有的释放姿态族不通过时再试的扩展族（upright_families），首次调用时生成。"""
                if "v" not in wide_:
                    wide_["v"] = upright_families(svc, arm, dest, slot, alongs, e, R, h_g, below, c_off, release_w, near, yaw_unc, below_ends)
                return wide_["v"]

            def drops() -> list:
                """原有族、扩展族都不通过时再试的落入轮（见说明的 drop）：原有族在前，其后为扩展族，首次调用时生成。"""
                if "v" not in drop_:
                    drop_["v"] = [slot_place(svc, arm, dest, slot, alongs, e, R, h_g, upright=True, below=below, margins=margins, c_off=c_off,
                                             release_w=release_w, near=near, yaw_unc=yaw_unc, below_ends=below_ends, drop=True)] + \
                        upright_families(svc, arm, dest, slot, alongs, e, R, h_g, below, c_off, release_w, near, yaw_unc, below_ends, drop=True)
                return drop_["v"]
            drop_: dict = {}
            out["wide"] = wide
            if near:                                        # 没有相邻物体时不抬高，落入轮与原有族相同
                out["drops"] = drops
    return out


def why_of_dir(along) -> str:
    """放入方向的说明（释放姿态的标签）。"""
    if along is None:
        return "任意朝向"
    return f"占地转 {float(along):.0f}°" if dst.is_yaw(along) else str(along)


WIDE_YAW_STEP = 30.0               # 扩展族：立起放入时占地朝向（开合方向）的枚举步长 °（0~180°；物体一端朝下时可达的开合方向约占半周）
WIDE_BIAS = 0.1                    # 扩展族各组的附加代价 rad（同一值，代价由关节变化决定；原有族按组号递增 ALIGN_ORDER_BIAS）
WIDE_TILT_MAX = np.radians(15.0)   # 扩展族的释放倾角上限 rad（绕开合方向 / 水平横轴各自；限制候选个数与规划耗时）


def upright_families(svc, arm: str, dest: dict, slot: int, alongs, e: dict, R, h_g: float, below, c_off, release_w, near, yaw_unc,
                     below_ends=None, drop: bool = False) -> list:
    """立起放入的扩展释放姿态族（修复 D，2026-12-01）：原有族（alongs 的方向、法兰 +y / 物体中心一侧朝下）的搬运序列都不通过时，
    poses.carry_seq 依次再试：
      ① 另一端朝下（slot_place 的 flip）：原有方向，其后为 ② 的朝向；
      ② 同一端朝下、占地朝向取 dest.upright_yaws 给出的其余朝向（每侧余量不少于 FIT_MARGIN_MIN；最大余量的朝向 θ* 在前）。
    每族都是一份完整的 slot_place（落定模型、残余转角、相邻放置位避让、开口以内的占地、下放高度与路径检查的外形都按该族计算），
    不放宽任何余量。离线排查（逆解根因，2026-12-01）：物体一端朝下时可达的开合方向约占半周，另一端朝下时为另外半周；原有族只取
    2~8 个方向且固定一端，常落在不可达的半周上（16:28 眼镜盒、14:35 遥控器、17:41 眼镜盒与遥控器）。
    drop：各族的落入轮（slot_place 的 drop）。"""
    s = dst.slot_of(dest, slot)
    L_e, W_e = float(e["length"]), float(e["width"])
    T_e = float(e.get("height_top", e["height"]))
    kw = dict(upright=True, below=below, c_off=c_off, release_w=release_w, near=near, yaw_unc=yaw_unc, below_ends=below_ends, drop=drop)
    out = []
    yaws = dst.upright_yaws(s, min(L_e, W_e), T_e, alongs)
    if yaws:
        out.append(slot_place(svc, arm, dest, slot, [a_ for a_, _ in yaws], e, R, h_g, margins=[m_ for _, m_ in yaws],
                              family="同一端朝下、占地转向", **kw))
    al_f = list(alongs) + [a_ for a_, _ in yaws]
    out.insert(0, slot_place(svc, arm, dest, slot, al_f, e, R, h_g, margins=None, flip=True, family="另一端朝下", **kw))
    return out


def placed_flat_vert(e: dict, trusted: bool, vlm=None) -> float:
    """平放放进格的物体登记用的竖直尺寸 m（run 的 placed_entry）：flat_vert(闭环估计的高度, plan 高度范围)。闭环估计不可信（trusted 为 False：
    跟踪帧不足或视线夹角不足，高度取的是几何上界或初值）且有 plan 范围时不用估计的高度，只按 plan 中值。2026-11-24 实机任务 220418：纸巾包
    （立着，高 9.5 cm）闭环估计不可信、高度 12 cm，登记为顶端 12.4 cm（plan [8.5, 11] cm），挡住了相邻格的释放构型。"""
    h = e.get("height") or e.get("height_upper")
    if vlm is not None and not trusted:
        h = None
    return flat_vert(h, vlm)


def flat_vert(height, vlm=None) -> float:
    """平放（保持桌面上的摆放姿态）的物体放进格后的竖直尺寸 m：登记的顶端 = 格的内底 + 该值（run 的 placed_entry，以及只规划时按执行顺序
    的预计 predicted_top）。取估计的高度（闭环估计；任务开始时为头部估计）与 plan 高度范围（vlm，m）中值中较大者。透明物体的闭环估计偏低
    （水瓶 ×0.80 ~ 0.88），只按它登记时顶端低于真实顶端（回放的 registered_top 一项），由 plan 的中值补足（水瓶 [16, 19] cm 取 17.5 cm，实测
    17.7 cm）。此前取闭环估计的上界（估计值 + 1.5 cm）与 plan 上限中较大者，几层上界叠加：2026-11-24 实机（任务 154013）口香糖罐（高 83 mm）
    按 plan 上限 12 cm 登记为顶端 13.4 cm、黑色摆件按上界 9.5 cm 登记为 10.9 cm，都高于格的沿口最低处（约 8.5 cm）而成为障碍物，实际顶端都在
    沿口附近或以下。"""
    v = float(height or 0.0)
    if vlm is not None:
        v = max(v, 0.5 * (float(vlm[0]) + float(vlm[1])))
    return v


def hold_reasons(res: dict, picks: list) -> list:
    """只规划的结果 res 中须先由模型 / 用户处理、不应直接执行的问题（run 的 execute="if_clean" 据此决定是否运动；结果的 "holds"）。
    picks：被搬运的物体名称。列入的情形：
      有物体两条臂都够不到（skipped：先告诉用户，可能要挪动物体）；
      带模型的容器中没有分配到放置位（slots[物体].id 为 None），或 plan 建议的放置位没有采用（hint_why）；
      按执行顺序预计的释放位冲突（release_conflicts）；
      影子检查判为 point 处的掩码疑似背景、或两件物体指向同一个实例（会抓错或抓空）。
    不列入（只在 warnings 中说明，执行照常）：托盘位姿只来自头部图像、tentative 的分配、点提示没有文本印证、高度范围与测量不一致。
    这几类 2026-11-24 的三次实机任务中每次都有（共 12 条），核对后都不需要改 plan。"""
    out = [f"{s_['name']}：两条臂都够不到（{s_['reason']}）" for s_ in res.get("skipped") or []]
    for k in picks:
        sl = (res.get("slots") or {}).get(k)
        if sl is not None and sl.get("id") is None:
            out.append(f"{k}：没有分配到放置位（{sl.get('why')}）")
        elif sl is not None and sl.get("hint_why"):
            out.append(f"{k}：建议的放置位 {sl.get('hint')} 没有采用（{sl['hint_why']}），改用 {sl.get('id')}")
    for cf in res.get("release_conflicts") or []:
        out.append(f"{cf['name']}：在 {cf['by']} 放入之后搬运高度没有逆解（放置位 {cf['slot']}）")
    for k, ck in (res.get("checks") or {}).items():
        pt = ck.get("point") or {}
        if pt.get("background"):
            out.append(f"{k}：point 处的掩码疑似背景")
        if pt.get("overlap"):
            out.append(f"{k}：与 {[x['with'] for x in pt['overlap']]} 可能指向同一个实例")
    return out


def carry_error(msg: str, mode: str) -> PlanError:
    """搬运序列（抬起位 → 释放位）规划不通过、尚未抓取时的异常：carry_mode 为这次所用的抓取方式（"top" / "side"）。
    run 据此在顶部下抓的搬运不通过时改用侧向抓取重试（SIDE_FALLBACK）。"""
    e = PlanError(msg)
    e.carry_mode = mode
    return e


def _take(svc, arm, t, dest, drop, obstacles, speed, t0, mode, grip=None, pre=None, on_carry=None, slot=None, hint=None, avoid=(), avoid_need=None,
          budget: Optional[float] = None, dry: Optional[dict] = None, top_probe=None, veto=None) -> dict:
    """take 的实现。budget：预抓取位规划的时间预算 s（缺省 PLAN_BUDGET_S；run 在第一次尝试时给 PLAN_FIRST_S），用完且没有可行解时抛出的
    异常带 deferrable = True（预算小于 PLAN_BUDGET_S 时：run 排到其余物体之后用完整预算重试）。
    pre["carry"]（pre_carry 的结果，"ok" 为 True 时）：到位后先按闭环实测复核预先求得的放置位与抓取姿态（一次搬运序列检查），通过即采用。
    dry（只由 pre_carry 给出，svc 为 _PlanView）：{"r": 假定的闭环接近结果, "cancel": threading.Event}。不调用 approach.run、不运动
    （采用备选姿态 / 抓取点时只更新虚拟的关节角）、不记录；规划结束（下探之前）返回规划结果而不抛出规划失败，见末尾。"""
    cal, n, a = svc.calib, svc.calib.table_n[arm], svc.arm(arm)
    grip = grip or {}
    pinch = mode == "pinch"
    rim = pinch and is_rim(grip)                            # 夹沿口：按捏取的流程，抓取点另选在沿口上（rim_sites）
    t = dict(t, **target_marks(svc, arm, grip, pinch))     # 软物体 / 捏取：开合方向不受宽度限制、按捏取开度规划（poses.top_poses / open_width）
    sol = None if (dry is not None or pre is None) else pre.get("carry")
    if dry is None:
        r = approach.run(svc, arm, t, speed=speed, execute=True, obstacles=obstacles, mode="top" if pinch else mode, pre=pre)
    else:
        r = dry["r"]
    if t.get("top_meas") is not None and r.get("estimate") is not None:
        # 影子检查测得的高度（run 的 apply_heights 记入目标描述）：抓取高度按“最高的顶面估计”留出夹爪本体的间距（poses.grasp_height）
        r = dict(r, estimate=dict(r["estimate"], top_meas=float(t["top_meas"])))
    if t.get("vlm") is not None and r.get("estimate") is not None:
        # 模型给的高度范围：闭环估计不带模型范围。下限（物体的最小厚度）决定抓取位指尖离桌面的高度（poses.table_clear），
        # 上限用来截断估计的高度上界（poses.grasp_height 的夹爪本体避让）
        r = dict(r, estimate=dict(r["estimate"], thick_lo=float(t["vlm"][0]), vlm_hi=float(t["vlm"][1])))
    if t.get("round") and r.get("estimate") is not None:
        # 圆形物体（plan 的 round，target_marks）：抓取高度的夹爪本体避让按两个独立的顶面测量计（poses.grasp_height 的 round）
        r = dict(r, estimate=dict(r["estimate"], round=True))
    if r.get("grip_floor") is not None and r.get("estimate") is not None:
        # 相邻物体挡住而抬高的抓取位（approach.run / plan_approach）：下探、备选抓取姿态与搬运高度按同一下限
        r = dict(r, estimate=dict(r["estimate"], grip_floor=float(r["grip_floor"])))
    if r.get("estimate") is not None:
        # 机械臂实际接触桌面的高度高出标定桌面的距离（grasp_geom.Calib.table_lift）：按闭环估计的中心求，抓取位的指尖高度按它抬高
        # （poses.grasp_height）。2026-12-01 18:20 实机按编码器指尖停在标定桌面以上 2 / 5 / 10 mm，现场三次都碰到桌面
        c_e = r["estimate"].get("centre")
        lift_ = float(svc.calib.table_lift(arm, c_e)) if c_e is not None and hasattr(svc.calib, "table_lift") else float(t.get("table_lift") or 0.0)
        r = dict(r, estimate=dict(r["estimate"], table_lift=lift_))

    def go(pose):
        """规划中改换起点的运动（备选抓取姿态、偏离中心的抓取点）：执行时下发并等待到位；dry 模式只把虚拟关节角更新为该位姿的解。"""
        if dry is None:
            checked_move(svc, arm, pose, speed, wait=True)
            return
        a.q[:7] = np.asarray(_plan_from(svc, arm, pose, a.get_joints()[:7])["q_to"], float)[:7]
        a.pose = np.asarray(pose, float)
    e, c, R = r["estimate"], np.asarray(r["centre_final"], float), r["R"]
    ax_h0, head_rejected = None, False
    if r.get("mode", "top") == "top" and not (grip.get("round") or t.get("round")):
        # 头部粗略占地与闭环实测不是同一区域：本次放置规划不再使用头部占地（长边方向、选格尺寸、悬挂长度、按实测高度的重求）。
        # 圆形物体除外：没有头部占地时直径只能取闭环长边，侧面入镜的估计会按瓶高计
        lat_ = head_fp_mismatch(r, t.get("fp"), n)
        if lat_ is not None:
            head_rejected = True
            fp0 = t["fp"]
            svc.rec.event("head_fp_rejected", lat_cm=round(lat_ * 100, 1),
                          head_cm=[round(float(fp0["length"]) * 100, 1), round(float(fp0["width"]) * 100, 1)],
                          servo_cm=[round(float(e["length"]) * 100, 1), round(float(e["width"]) * 100, 1)])
            if dry is None:
                logging.getLogger("rb_server").warning(
                    "[%s] %s 头部占地 %.1f × %.1f cm 的中心与腕部实测横向偏离 %.1f cm（超过 %.0f cm），放置只按腕部实测 %.1f × %.1f cm；核对该物体的 point",
                    arm, svc.rec.cur, float(fp0["length"]) * 100, float(fp0["width"]) * 100, lat_ * 100, HEAD_FP_LAT_MAX * 100,
                    float(e["length"]) * 100, float(e["width"]) * 100)
            t = dict(t, fp=None, head_mask=None)
    if r.get("mode", "top") == "top":
        # 闭环估计不可信或只看到物体的一部分、头部占地细长（target.head_axis）：长边方向、尺寸与是否按圆形计改按头部占地（head_estimate），
        # 选格、偏斜夹持、落定模型与立起放入时的悬挂方向随之按头部占地。2026-12-01 14:09 灰色眼镜盒（161 × 62 mm）闭环估计 5.0 × 4.4 cm
        # （只看到一部分），长边与开合方向只差 13.6°（真实长边与开合方向垂直），被判为圆形；立起放入时悬挂方向按它求得接近开合方向，
        # poses.keep_R 不给姿态，落定模型允许的倾角为 0°，两个格都没有释放姿态
        e, ax_h0 = head_estimate(e, t.get("fp"), bool(r.get("trusted", True)), n)
        if ax_h0 is not None:
            e0_ = r["estimate"]
            svc.rec.event("head_axis", servo_cm=[round(float(e0_["length"]) * 100, 1), round(float(e0_["width"]) * 100, 1)],
                          used_cm=[round(float(e["length"]) * 100, 1), round(float(e["width"]) * 100, 1)],
                          gap_deg=round(axis_gap_deg(e0_["axis"], ax_h0, n), 1), trusted=bool(r.get("trusted", True)))
    fs_ = r.get("frame_stats") or {}
    if UNTRACKED_TO_SIDE and SIDE_FALLBACK and r.get("mode", mode) == "top" and not pinch and not grip.get("soft") \
            and int(fs_.get("used", 0)) == 0 and int(fs_.get("untracked", 0)) > 0 and float(t.get("h0") or 0.0) >= SIDE_MIN_H:
        # 顶部下抓的闭环跟踪启动了、却一帧也没有跟上（透明 / 反光物体，或初始化选中的区域不对）：位置只有头部粗估计，不下探；
        # 按顶抓不通过处理（carry_error 的 carry_mode = "top"），run 回 home 改用侧向抓取重试（SIDE_FALLBACK）
        svc.rec.event("servo_untracked", frames=dict(fs_), init_tries=r.get("init_tries"), action="改用侧向抓取")
        raise carry_error(f"[{arm}] 顶部下抓的闭环跟踪 {int(fs_.get('untracked', 0))} 帧都没有跟上目标（透明 / 反光物体，或初始化选中的区域不对），"
                          f"位置只有头部粗估计（误差可达数厘米），不下探；未抓取，机械臂停在预抓取位", "top")
    if not r.get("frames") or not r.get("trusted", True):
        # 闭环跟踪没有可用帧或结果不可信：之后的抓取按头部粗估计执行（位置、朝向、宽度的误差都更大），在任务记录中写明
        svc.rec.event("servo_untrusted", frames=int(r.get("frames") or 0), trusted=bool(r.get("trusted", True)), init_tries=r.get("init_tries"),
                      note="闭环跟踪没有可用帧或不可信，按粗估计执行抓取")
        # mode 为 "side"：plan 指定侧抓（approach），同样在跟踪不可信时检查顶抓（2026-12-01 迁移时发现：此前只认 "auto"，run 为 "side"
        # 传入的 top_probe 不起作用）
        if SIDE_TO_TOP and top_probe is not None and dry is None and mode in ("auto", "side") and r.get("mode") == "side" and not grip.get("soft") \
                and dest.get("release") == "lower":
            # 侧向接近的跟踪不可信、要放进格：按粗估计夹取的位置误差可能超过格的余量。先检查顶部下抓（从 home 出发的整个序列）是否可行，
            # 可行才改用；不可行时照常按粗估计侧抓（侧抓的可达范围更大）
            t_p = time.time()
            pre_top, why_top = top_probe()
            svc.rec.event("side_untrusted_top", top_ok=pre_top is not None, seconds=round(time.time() - t_p, 2), reason=(why_top or "")[:300] or None,
                          slot_id=None if pre_top is None else (pre_top.get("carry") or {}).get("slot_id"),
                          action="退回后退点，回 home 改用顶部下抓" if pre_top is not None else "按粗估计侧抓")
            if pre_top is not None:
                p6 = np.asarray(a.get_pose(), float)
                R6 = gg.pose_to_T(p6)[:3, :3]
                how = retreat(svc, arm, cal.tcp_of(arm, p6) - SIDE_BACK2 * R6[:, 0], R6, speed)   # 沿接近方向退回侧向后退点（接近时的来路）
                e_t = PlanError(f"[{arm}] 侧向接近的闭环跟踪不可信（{int(r.get('frames') or 0)} 帧），按粗估计夹取放进格时位置误差可能超过格的余量；"
                                f"顶部下抓按头部粗估计可行，{how}，改用顶部下抓；未抓取")
                e_t.to_top = pre_top
                raise e_t
    max_open = float(a.backend.gripper_max_width_m)
    fr = r.get("final_rect")
    mode = r.get("mode", "top")
    if pinch:
        gp_ = rim_params(svc, arm, r) if rim else pinch_params(svc, arm, r, grip)
    else:
        try:
            gp_ = grasp_params(svc, arm, r, round_obj=bool(grip.get("round")), fp=t.get("fp"))
        except PlanError as e0:
            # 软物体（grip["soft"]）宽于夹爪量程时不必整件位于两指之间：改为捏取顶面的一部分（pinch_params）
            # 自动改用捏取只在物体本身的短边（俯视宽度）放不进夹爪时发生；短边放得进而开合方向上的宽度超出量程，是开合方向没有跨过短边：
            # 该抓取姿态不可行（PlanError，run 按规划失败处理、换臂 / 重试时另选姿态），不改为捏取
            if not (grip.get("soft") and mode == "top") or min(float(e["length"]), float(e["width"])) + 2 * OPEN_MARGIN <= max_open:
                if grip.get("soft") and mode == "top":
                    raise PlanError(f"{e0}；物体短边 {min(float(e['length']), float(e['width'])) * 100:.1f} cm 放得进夹爪，开合方向没有跨过短边，"
                                    "该抓取姿态不可行（不改为捏取）；未抓取") from e0
                raise
            pinch = True
            svc.rec.event("soft_pinch", reason=str(e0)[:160])
            gp_ = pinch_params(svc, arm, r, grip)
    w, base_w, close_w, h_g = gp_["w"], gp_["base_w"], gp_["close_w"], gp_["h_g"]
    extent = max(float(e["length"]), float(e["width"]))
    # 张开宽度：相邻物体允许的最大值（量程、宽度 + 5 cm、宽度 + 2 × OPEN_MARGIN 依次尝试，取第一个两指不进入相邻物体的）。
    # 宽度估计偏小时（2026-11-13 橙子：单帧区域 4.6 cm、实际约 7 cm，张开 7.6 cm 没有夹到），按“估计 + 固定余量”张开会让手指
    # 落在物体上；张得越开，对位置与宽度误差的容许量越大
    open_w = base_w
    if mode == "top" and not pinch:
        gp = cal.flange_for_R(arm, c + h_g * n, R)
        q_now = np.asarray(a.get_joints(), float)[:7]
        try:
            q_gp = np.asarray(_plan_from(svc, arm, gp, q_now)["q_to"], float)
        except Exception:  # noqa: BLE001
            q_gp = None
        for ow in (max_open, min(max_open, w + 0.05)):
            # 更大的开度须同时满足：抓取位上两指不进入相邻物体，且下探路径（当前位置 → 抓取位）在该开度下通过检查
            if ow > open_w and q_gp is not None and grip_hit(svc, arm, gp, ow, svc.path_obstacles or [], NEAR_MARGIN) is None \
                    and path_metrics(svc, arm, q_now, q_gp, width=ow, sync=sync_moves(svc, arm))["ok"]:
                open_w = ow
                break
    seg = {"approach": r["seconds"]}
    ch = None
    slot_given = slot is not None
    # 配对实验：一次预抓规划只试一个格。路径失败后的换格占用一次显式恢复机会。
    paired = sig.policy_of(svc).mode in ("abc_first", "abc_once")
    # 选格与释放倾斜余量所用的水平尺寸：闭环实测与头部粗略占地逐维取较大者（fit_size）；e_fit 只用于带格放置位的释放要求（slot_place）
    # 头部占地按 plan 的高度中值腐蚀；闭环实测的高度可信且明显更高时按实测高度重求（head_fp_measured）
    fp_ = t.get("fp")
    fp_m = head_fp_measured(svc, arm, t, r)
    if fp_m is not None:
        svc.rec.event("head_fp_remeasured", h0_cm=round(float(t["h0"]) * 100, 1), height_cm=round(fp_m["height"] * 100, 1),
                      before_cm=[round(float(fp_["length"]) * 100, 1), round(float(fp_["width"]) * 100, 1)] if fp_ else None,
                      after_cm=[round(float(fp_m["length"]) * 100, 1), round(float(fp_m["width"]) * 100, 1)],
                      widened_before=bool((fp_ or {}).get("widened")))
        fp_ = fp_m
    round_ = bool(grip.get("round")) or max(float(e["length"]), float(e["width"])) < ROUND_FIT * min(float(e["length"]), float(e["width"]))
    L0_, W0_, size_info = fit_size(e, fp_, round_)
    if fp_m is not None:
        size_info = dict(size_info, head_height_cm=round(fp_m["height"] * 100, 1))
    if ax_h0 is not None:                                   # slot 事件中写明：闭环估计本身的尺寸，以及长边方向与尺寸按头部占地
        size_info = dict(size_info, servo_cm=sorted([round(float(r["estimate"]["length"]) * 100, 1), round(float(r["estimate"]["width"]) * 100, 1)], reverse=True),
                         src=size_info["src"] + "；闭环估计不可信或只看到一部分，长边方向与尺寸按头部粗略占地")

    def skew_of(R_) -> dict:
        """抓取姿态 R_ 的偏斜夹持信息（skew_grasp）；捏取、软物体、侧向抓取与按圆形计的物体不按偏斜处理。是否有明确的长边按抓取点处
        实测的宽度判断（skew_basis，与 grasp_params 相同）。"""
        return skew_grasp(skew_basis(e, gp_["w_flush"] if gp_.get("w_meas") else None), R_, n,
                          rigid=bool(pinch or grip.get("soft") or mode != "top" or round_))

    def fit_for(R_) -> tuple:
        """抓取姿态 R_ 对应的平放选格尺寸与估计：(长, 宽, 带格放置位的释放要求所用的估计, 偏斜夹持信息)。偏斜夹持时占地按夹紧后的朝向不确定度
        外扩（yaw_inflate），估计的长边方向取带正后的名义方向。立起放入的尺寸见 up_dims。"""
        sk_ = skew_of(R_)
        Lr, Wr = yaw_inflate(L0_, W0_, sk_["unc"]) if sk_["skew"] else (L0_, W0_)
        return Lr, Wr, dict(e, length=Lr, width=Wr, axis=sk_["axis"]), sk_

    def up_dims(R_=None) -> tuple:
        """立起放入的选格尺寸与残余转角 (长, 宽, rad)，抓取姿态 R_ 缺省为当前姿态（upright_dims：占地不按偏斜夹持外扩，残余偏斜由
        slot_place 从允许的横滚角中扣除）。"""
        return upright_dims(L0_, W0_, sk0 if R_ is None else skew_of(R_))

    size_info0 = size_info

    def note_skew() -> None:
        """当前抓取姿态 R 的选格尺寸 L_ / W_ 与偏斜夹持信息（size_info、事件 skew_grasp）。"""
        nonlocal L_, W_, e_fit, sk0, size_info
        L_, W_, e_fit, sk0 = fit_for(R)
        size_info = size_info0
        if sk0["skew"]:
            size_info = dict(size_info0, skew_deg=round(float(np.degrees(sk0["skew"])), 1), yaw_unc_deg=round(float(np.degrees(sk0["unc"])), 1),
                             src=size_info0["src"] + f"，偏斜夹持 {np.degrees(sk0['skew']):+.0f}° 的朝向不确定度 ±{np.degrees(sk0['unc']):.0f}° 外扩")
            svc.rec.event("skew_grasp", skew_deg=size_info["skew_deg"], yaw_unc_deg=size_info["yaw_unc_deg"], span_mm=round(gp_["w"] * 1e3, 1),
                          flush_mm=round(gp_.get("w_flush", gp_["w"]) * 1e3, 1), size_cm=[round(L_ * 100, 1), round(W_ * 100, 1)])

    L_ = W_ = e_fit = sk0 = None
    note_skew()
    # 预定的放置位按物体本身的占地（L0_ × W0_）放得进、只因当前抓取姿态的偏斜外扩而放不进（hint_skew）：选格时仍取预定的放置位，
    # 规划时先在当前位置找外扩后放得进它、且搬运序列检查通过的其他抓取姿态（hint_pose_search，只转手腕），找不到才改选别的放置位。
    # 2026-11-25 记号笔第一次没夹到，重试时只排除了第一次的姿态，选中偏斜 −28.8° 的一组，占地由 14.6 × 1.8 外扩到 14.7 × 4.2 cm，
    # 预定的 6 号格（48.5 mm 宽）每侧余量 3.2 mm < 4 mm，改放了分配给纸巾包的 2 号格（夹紧后的核对显示笔已被带正），纸巾包没有格可放
    d_hint = None if hint is None else dict(dest, slots=[s_ if s_.get("id") == hint else dict(s_, occupied=True) for s_ in dest.get("slots") or []])
    ch_hint = None
    if dest.get("release") == "lower" and slot is None and hint is not None and sk0["skew"] and mode == "top" and not pinch \
            and t.get("slot_mode") != "upright" and not t.get("upright_only") and dst.choose_slot(d_hint, L_, W_, hint=hint, round_obj=round_) is None:
        ch_hint = dst.choose_slot(d_hint, L0_, W0_, hint=hint, round_obj=round_)
    hint_skew = ch_hint is not None

    def owner_stranded(id_, d_) -> bool:
        """S2：放置位 id_ 分配给了另一件尚未放入的物体（avoid_need，见 run），且它在其余空放置位中放不进时不占用（dest.owner_stranded）。
        分配给其余尚未放入的物体的放置位不算它的去处（reserved）。plan 的 slot 指定给那件物体的放置位（avoid_need 项的 "planned"）
        一律不占用：指定往往带有语义（立着的瓶子进圆格），几何上它“还放得进别的格”不代表可以让出（2026-11-30 实机：遥控器改占了
        plan 指定给水瓶的圆格 5）。"""
        it_ = (avoid_need or {}).get(id_)
        if it_ is not None and it_.get("planned"):
            return True
        return it_ is not None and "length" in it_ and dst.owner_stranded(d_, id_, it_, reserved=set(avoid_need) - {id_})

    def vetoed_by(id_, up_: bool) -> Optional[str]:
        """本件按 up_（立起 / 平放）改放进放置位 id_ 时的否决说明（run 给出的 veto，见其 slot_veto）；不否决时为 None。预计顶端为内底 +
        竖直尺寸（立起为选格尺寸的长边，平放为闭环估计的顶面高度），与 run 的 predicted_top 同一口径。"""
        if veto is None:
            return None
        s_ = next((x for x in dest["slots"] if x.get("id") == id_), None)
        if s_ is None or s_.get("floor_h") is None:
            return None
        return veto(id_, float(s_["floor_h"]) + (max(up_dims()[:2]) if up_ else float(e.get("height_top", e["height"]))))

    def select_slot(excl=()) -> dict:
        """带模型的放置目标：按选格尺寸选一个放得进的空放置位（dest.choose_slot：hint 优先；excl 中的 id 视为已占用）；没有时抛出
        PlanError（未抓取，机械臂停在预抓取位）。分配给其他尚未放入的物体、而那件物体别无去处的放置位不选（owner_stranded）。
        改选（不是 hint）时另按 veto（run 的 slot_veto）否决挡住其余尚未放入物体的放置位：使其搬运高度抬到没有逆解，或使其释放位避不开
        本件（任何一次放入都不必越过已放好的高物体，2026-11-25 用户确认的放置原则）。都被否决时抛出 PlanError，说明各放置位挡住了谁。
        owner_stranded 按调用方给出的 excl（本件规划不通过的放置位）判断对方的去处，不计本函数中途不选的放置位：因 veto 不选的放置位
        并没有被占用，仍是对方的去处（回放 20261124_220418：灰色眼镜盒不选 1 号格之后，0 号格的主人浅蓝眼镜盒还能去 1 号格）。"""
        excl0 = set(excl)
        d0 = dest if not excl0 else dict(dest, slots=[dict(s_, occupied=True) if s_.get("id") in excl0 else s_ for s_ in dest["slots"]])
        excl = set(excl0)
        vetoed: dict = {}
        while True:
            try:
                ch_ = select_slot_once(excl)
            except PlanError as e_:
                if not vetoed:
                    raise
                raise sig.tag(PlanError(f"[{arm}] {dest['name']} 中放得进的空放置位都会挡住其余尚未放入的物体："
                                        + "；".join(f"格 {k_}：{v_}" for k_, v_ in vetoed.items()) + "；未抓取，机械臂停在预抓取位"),
                              "no_free_placement_slot", container=dest["name"], vetoed=dict(vetoed)) from e_
            if ch_["id"] == hint:
                return ch_
            # 本件预定的格（hint）规划不通过、而它还空着时，它是对方的去处：两件互换。此前把 hint 也算作已占用，对方“别无去处”，
            # 本件不改用任何已分配的格。2026-12-01 16:28 实机：托盘全空，眼镜盒（右臂）预定的 3 号格释放位没有逆解，1、2、4 号格分别
            # 分配给三只遥控器（立起只能进 1~4 号格），三个格都被保留，眼镜盒没有抓取
            d_own = d0
            if hint is not None and hint in excl0 and hint not in set(avoid_need or ()):
                keep_ = excl0 - {hint}
                d_own = dest if not keep_ else dict(dest, slots=[dict(s_, occupied=True) if s_.get("id") in keep_ else s_ for s_ in dest["slots"]])
            if owner_stranded(ch_["id"], d_own):
                svc.rec.event("slot_spared", id=ch_["id"], reason="plan 指定给另一件尚未放入的物体" if ((avoid_need or {}).get(ch_["id"]) or {}).get("planned")
                              else "分配给另一件尚未放入的物体，它在其余空放置位中放不进")
                excl.add(ch_["id"])
                continue
            why = vetoed_by(ch_["id"], bool(ch_.get("upright")))
            if why is None:
                return ch_
            svc.rec.event("slot_spared", id=ch_["id"], reason=f"会挡住其余尚未放入的物体：{why}")
            vetoed[ch_["id"]] = why
            excl.add(ch_["id"])

    def select_slot_once(excl=()) -> dict:
        d_ = dest if not excl else dict(dest, slots=[dict(s_, occupied=True) if s_.get("id") in excl else s_ for s_ in dest["slots"]])
        T_ = float(e.get("height_top", e["height"]))         # 平放时的厚度
        only_up = bool(t.get("upright_only"))               # 必须立起放入（plan 的 upright 或托盘模型的放置规则）：不选平放，也不要求细长
        Lu_, Wu_ = up_dims()[:2]                            # 立起放入的尺寸：不按偏斜夹持外扩（upright_dims）
        can_stand = mode == "top" and not pinch and not t.get("no_upright") and max(Lu_, Wu_) <= UPRIGHT_MAX_L \
            and (only_up or max(Lu_, Wu_) >= UPRIGHT_RATIO * max(min(Lu_, Wu_), T_))      # no_upright：不得立起（同一来源）
        if hint is not None and t.get("slot_mode") == "upright" and can_stand and hint not in excl:
            # 任务开始时的统一决定为“立起放进预定的放置位”：按实测尺寸立起后仍放得进时照做（不因平放放得进别的放置位而改用别的）。
            # 按实测尺寸平放也放得进这个预定的放置位时改为平放（必须立起的物体除外）：开始时的决定来自头部粗略占地，立着的扁长物体
            # 被高估。2026-11-30 实机：纸巾包头部粗估 19.1 × 8.7 cm 定为立起，实测 15.2 × 6.3 cm 平放进得了 2 号格（每侧 6.7 mm），
            # 仍被立起放入，释放位抬到 27.4 cm、搬运各段关节合计转 182°；用户确认纸巾包平放、立起都可以，按省事的来
            d_h = dict(d_, slots=[s_ if s_.get("id") == hint else dict(s_, occupied=True) for s_ in d_["slots"]])
            ch_f = None if only_up else dst.choose_slot(d_h, L_, W_, hint=hint, round_obj=round_)
            if ch_f is not None:
                return ch_f
            ch_h = dst.choose_slot(d_h, min(Lu_, Wu_), T_, hint=hint, free_yaw=True)
            if ch_h is not None:
                return dict(ch_h, upright=True)
        ch_ = None if only_up else dst.choose_slot(d_, L_, W_, hint=hint, round_obj=round_, avoid=avoid)
        if ch_ is None and can_stand:
            # 细长物体平放放不进：从上方夹住，抬起后绕开合方向转 90° 立起放入，立起后的占地为宽 × 厚
            ch_ = dst.choose_slot(d_, min(Lu_, Wu_), T_, hint=hint, avoid=avoid, free_yaw=True)
            if ch_ is not None:
                ch_ = dict(ch_, upright=True)
            if ch_ is not None and excl and FAR_FIRST:
                # 执行时改选放置位（预定的规划不通过）且立起放入（放入后高出沿口）：在立起放得进的空放置位中取离该臂基座最远者，后放的
                # 物体不必从它上方经过（与排序的阻挡代价同一原则，见 order.py）。2026-11-25 回放任务 220418：灰色眼镜盒的格 4 释放位 j6 贴限位，
                # 按浪费面积改选了离右臂近的格 1，浅蓝眼镜盒再去远处的格 0 时下放段夹爪本体经过它
                def far_(s_):
                    v_ = np.asarray(s_["centre"], float)
                    return float(np.linalg.norm(v_ - (v_ @ n) * n))
                # 先取没有分配给其他尚未放入物体的空放置位（不在 avoid 中），其中按离该臂由远到近；avoid 中的排在最后。每次只留一个空放置位
                # 调用 choose_slot，它的 avoid 排序在这里不起作用，须在此排序。2026-11-30 实机：遥控器预定的格 6 释放位不可达，按远近改选了
                # 分配给水瓶的圆格 5（格 1 空着且没有分配给任何物体），水瓶随后没有放得进的空放置位
                # 托盘模型声明了放置顺序等级（order）时，同一档内按等级：不早于预定格（hint）的等级在前、其中小者先，早于它的排在最后（放进
                # 后排而前面已放好高物体时要越过它们）；等级相同的才按离该臂由远到近。2026-12-01 实机：左臂的遥控器预定的格 3 下放不通过，
                # 按离左臂最远改选了前排右列的格 1，右臂随后去格 0 / 3 的眼镜盒要越过它（另由 select_slot 的 veto 否决这类放置位）
                avoid_ = set(avoid)
                lv0 = next((s_.get("order") for s_ in dest["slots"] if s_.get("id") == hint), None) if hint is not None else None

                def lv_key(s_):
                    lv = s_.get("order")
                    if lv is None or lv0 is None:
                        return (0, 0)
                    return (1 if lv < lv0 else 0, lv)
                for s_far in sorted([s_ for s_ in d_["slots"] if not s_.get("occupied")],
                                    key=lambda s_: (s_.get("id") in avoid_, *lv_key(s_), -far_(s_))):
                    d_one = dict(d_, slots=[s_ if s_ is s_far else dict(s_, occupied=True) for s_ in d_["slots"]])
                    ch_far = dst.choose_slot(d_one, min(Lu_, Wu_), T_, avoid=avoid, free_yaw=True)
                    if ch_far is not None:
                        ch_ = dict(ch_far, upright=True)
                        break
        if ch_ is None:
            free = [s_.get("id") for s_ in d_["slots"] if not s_.get("occupied")]
            raise sig.tag(PlanError(f"[{arm}] {dest['name']} 中没有放得进的空放置位：物体占地 {L_ * 100:.1f} × {W_ * 100:.1f} cm（{size_info['src']}），"
                                    f"每侧余量按 {dst.FIT_MARGIN * 1e3:.0f} mm 与 {dst.FIT_MARGIN_MIN * 1e3:.0f} mm 两档都放不进，空放置位 {free}"
                                    f"{'（限定只能立起放入、只在允许的格中选；抓取方式 ' + str(mode) + '）' if only_up else ''}"
                                    f"{'（放置规则限定不得立起）' if t.get('no_upright') else ''}；未抓取，机械臂停在预抓取位"),
                          "no_free_placement_slot", container=dest["name"], footprint_cm=[round(L_ * 100, 1), round(W_ * 100, 1)], free_slots=free,
                          upright_only=only_up or None)
        return ch_

    def slot_event(ch_: dict) -> None:
        extra = {k: v for k, v in (("hint", hint), ("hint_why", ch_.get("hint_why")), ("warning", size_info["warning"]),
                                   ("servo_open", size_info["open"] or None),
                                   ("retry", ch_.get("retry")), ("rejected", ch_.get("rejected"))) if v is not None}
        svc.rec.event("slot", dest=dest["name"], id=ch_["id"], along=ch_["along"], margin_mm=None if ch_["margin"] is None else round(ch_["margin"] * 1e3, 1),
                      size_cm=[round(L_ * 100, 1), round(W_ * 100, 1)], size_src=size_info["src"], servo_cm=size_info["servo_cm"],
                      head_cm=size_info["head_cm"], tight=bool(ch_.get("tight")), alongs=ch_.get("alongs"), upright=bool(ch_.get("upright")), **extra)

    if dest.get("release") == "lower":
        # 带模型的放置目标：按选格尺寸选一个放得进的空放置位；没有时不抓取，机械臂停在预抓取位
        if slot is None:
            ch = ch_hint if hint_skew else select_slot()    # hint_skew：先保留预定的放置位，规划时换抓取姿态（hint_pose_search）
            slot = ch["slot"]
            if hint is not None and (ch["id"] != hint or (t.get("slot_mode") in ("flat", "upright") and
                                                           (t.get("slot_mode") == "upright") != bool(ch.get("upright")))):
                # 局部重新决定：闭环实测尺寸使预定的放置位放不进，或放入方式（平放 / 立起）须改变
                svc.rec.event("slot_redecided", reason="闭环实测尺寸与任务开始时的决定不符", from_id=hint, to_id=ch["id"],
                              mode=["flat", "upright"][bool(ch.get("upright"))], planned_mode=t.get("slot_mode"), detail=ch.get("hint_why"))
        else:
            s_x = dst.slot_of(dest, slot)
            m_x = dst.along_margin(s_x, L_, W_, None, round_obj=round_)
            ch = {"slot": slot, "id": s_x.get("id", slot), "along": None, "alongs": [None], "margin": None, "margins": [max(m_x, 0.0)]}
        slot_event(ch)
    upright = bool(ch and ch.get("upright"))
    ax_e = _hz(e["axis"], n)
    ce = np.asarray(e["centre"], float) - cal.height_of(arm, np.asarray(e["centre"], float)) * n     # 物体中心的垂足
    foot_ = lambda p: np.asarray(p, float) - cal.height_of(arm, np.asarray(p, float)) * n  # noqa: E731

    def coff_of(c_):
        """抓取点 c_ 到物体中心沿长边的水平向量（抓取时）；偏离不足 GRIP_OFF_MIN 时为 None（按中心抓取处理）。释放时按物体中心而不是
        TCP 对准放置位（带格的放置位见 slot_place，篓子见 poses.carry_seq）。夹沿口时取完整的水平向量（抓取点在沿口上，物体中心沿半径方向）。"""
        v = ce - foot_(c_) if rim else float((ce - foot_(c_)) @ ax_e) * ax_e
        v = v - float(v @ n) * n
        return v if float(np.linalg.norm(v)) >= GRIP_OFF_MIN else None

    L_seen = max(float(r["estimate"]["length"]), float(r["estimate"]["width"]))     # 闭环估计本身看到的长度（head_estimate 之前）

    def below_of(c_):
        """立起后物体下端在 TCP 下方的长度（搬运、下放的检查）：抓取点不一定在物体中点（闭环接近按最厚处选抓取点；偏离中心的抓取点；
        立起插入时靠上的一端），较长的一端朝下：半长 + 抓取点偏离中点的距离 + 中点位置的不确定量 + UPRIGHT_MARGIN。不立起时为 None。
        半长按选格所用的长边（fit_size：闭环实测与头部粗略占地取大）。中点 ce 是闭环估计看到的那一段的中点：看到的长度 L_seen 短于
        所用的长边时，真实中点在 ce 两侧 (长边 − L_seen) / 2 以内，再与头部粗略占地的中心 ± HEAD_CENTRE_TOL 取交集（upright_below），
        任一端离 TCP 的距离按上界计（扩展族中另一端朝下时同样适用）。
        2026-12-01 17:41 实机：电视遥控器（实物 20 cm）闭环估计只看到 12.9 cm，选格按头部占地 19.7 cm，悬挂长度却按 12.9 cm 的半长计为
        8.1 cm（真实约 13~14 cm），左臂立起放进 3 号格时物体下端碰到托盘。"""
        if not upright:
            return None
        return max(below_ends_of(c_))

    def below_ends_of(c_) -> Optional[tuple]:
        """抓取点 c_ 处夹住、立起放入时物体两端（沿 ax_e 的 + 端、− 端）在 TCP 下方的长度上界（upright_below）。不立起时为 None。"""
        if not upright:
            return None
        fp_c = (t.get("fp") or {}).get("centre")
        s_head = None if fp_c is None else float((foot_(fp_c) - foot_(c_)) @ ax_e)
        return upright_below(max(L0_, W0_, extent), L_seen, float((ce - foot_(c_)) @ ax_e), s_head)

    h_below = below_of(c)
    # 下探之前先确认抬起位与释放位可达：不可达时不抓取，机械臂停在预抓取位
    carry0, drop0, over0 = carry_plan(svc, arm, c, h_g if h_below is None else h_below, dest, drop, obstacles, extent, slot)
    try:
        cf = np.asarray(c, float) - cal.height_of(arm, np.asarray(c, float)) * n
        svc.rec.path(cal.project_head(arm, [cf + h_g * n, cf + carry0 * n, drop0]).tolist(), f"{carry0 * 100:.0f} cm", over0)
        svc.rec.obj_info(carry_height=carry0, over=over0, box=dst.slot_of(dest, slot), obstacles=list(obstacles))
    except Exception:  # noqa: BLE001
        pass

    def place_of(R_, c_=None):
        """抓取姿态 R_、抓取点 c_（缺省 c）对应的抓取高度与带格放置位的释放要求（slot_place；篓子等为 None）。松开时的两指间距按下探前的
        基本张开宽度 + 1 cm 计；带格的放置位实际松开到 slot_place 规划的宽度（"open_w"：该值，或为使两指留在开口以内而收窄后的值，见下方
        rel_open）。near：障碍物中已放进放置位的物体（dest.placed_obstacle 的结果，带 "slot"），释放高度与松开宽度须避开它们。"""
        c_ = c if c_ is None else c_
        hg_ = h_g if pinch else (side_height(e) if mode == "side" else grasp_height(e, R_, n))
        if ch is None:
            return hg_, None
        # 偏斜夹持（skew_grasp）：占地按该姿态的朝向不确定度外扩，长边方向与抓取点到物体中心的偏移取带正后的名义方向。备选抓取姿态的偏斜
        # 与选格时所用姿态不同的，每侧余量按外扩后的占地重新计算（slot_place 的 margins 缺省），各方向都不足 FIT_MARGIN_MIN 时该姿态不用于这个放置位
        Lr, Wr, e_r, sk_ = fit_for(R_)
        same = abs(sk_["unc"] - sk0["unc"]) < 1e-9
        unc_up = 0.0
        if upright:
            # 立起放入：占地取物体本身的尺寸（与选格相同，不随抓取姿态的偏斜变化），残余偏斜从允许的横滚角中扣除（upright_dims）
            Lu_, Wu_, unc_up = up_dims(R_)
            Lr, Wr, e_r = Lu_, Wu_, dict(e_r, length=Lu_, width=Wu_)
            same = True
        alongs_ = ch.get("alongs") or [ch["along"]]
        co = coff_of(c_)
        if co is not None and sk_["skew"]:
            co = float(co @ ax_e) * sk_["axis"]
        pl = slot_place(svc, arm, dest, slot, alongs_, e_r, R_, hg_, upright=upright, below=below_of(c_), below_ends=below_ends_of(c_),
                        margins=ch.get("margins") if same else None,
                        c_off=co, release_w=min(max_open, base_w + 0.01), near=[o_ for o_ in obstacles if o_.get("slot") is not None],
                        yaw_unc=unc_up)
        if not same:
            f1_, f2_ = (min(Lr, Wr), float(e.get("height_top", e["height"]))) if upright else (Lr, Wr)
            m_ = max(dst.along_margin(dst.slot_of(dest, slot), f1_, f2_, a_, round_obj=max(f1_, f2_) < ROUND_FIT * min(f1_, f2_)) for a_ in alongs_)
            if m_ < dst.FIT_MARGIN_MIN:
                pl = dict(pl, unfit=f"偏斜夹持 {np.degrees(sk_['skew']):+.0f}° 的朝向不确定度 ±{np.degrees(sk_['unc']):.0f}° 外扩后占地 {f1_ * 100:.1f} × "
                                    f"{f2_ * 100:.1f} cm，在该放置位中每侧余量至多 {m_ * 1e3:.1f} mm，少于 {dst.FIT_MARGIN_MIN * 1e3:.0f} mm")
        return hg_, pl

    t_plan0 = time.time()
    budget_ = PLAN_BUDGET_S if budget is None else float(budget)
    deadline_all = t_plan0 + budget_                        # 本件的规划时间预算（第一次尝试时为 PLAN_FIRST_S，见 run）
    # 每个放置位的时间：PLAN_SLOT_S 是完整预算的一半（给改用其他放置位留出一半）；预算缩短为 PLAN_FIRST_S 时按同一比例取一半（7.5 s），
    # 使第一次尝试在预定的放置位不通过时仍有时间改试其他放置位
    slot_s = min(PLAN_SLOT_S, PLAN_SLOT_S / PLAN_BUDGET_S * budget_)
    deadline = min(t_plan0 + slot_s, deadline_all)          # 当前放置位的截止时刻（改用其他放置位时重新计，见下方循环）
    svc._ik_unreach = {}                                    # 本件规划期间无解的位姿 → 原因类别（poses.solve_options）：机械臂不运动、场景不变，不重复求解
    svc._plan_memo = {"thread": threading.get_ident(), "ik": {}, "place": {}}     # 本件规划期间的结果缓存（poses.plan_memo）
    plan_stat = {"checks": 0, "reused": 0, "by_stage_s": {}, "slots": 1}
    grasp_fail: dict = {}                                   # (抓取姿态, 抓取点, 起点) → 抓取段不通过的结果：与放置位、释放阶段无关，只算一次

    def cancelled() -> bool:
        """dry 模式：主线程已需要接近规划的结果（pre_carry 的 cancel）。"""
        return dry is not None and dry["cancel"].is_set()

    def over_budget() -> bool:
        return time.time() > deadline or cancelled()

    def check(R_, start=None, c_=None, stages=("carry",)):
        """搬运序列检查（poses.carry_seq），带规划时间预算的截止时刻。抓取段（当前位置 / 备选预抓取位 → 抓取位）不通过的结果按
        (抓取姿态, 抓取点, 起点) 记下，在其他放置位、其他释放阶段中直接沿用（该段与放置位无关；规划期间机械臂不运动，起点不变）。"""
        c_ = c if c_ is None else c_
        key = (np.round(np.asarray(R_, float), 5).tobytes(), np.round(np.asarray(c_, float), 4).tobytes(),
               None if start is None else np.round(np.asarray(start, float), 4).tobytes())
        if key in grasp_fail:
            plan_stat["reused"] += 1
            return dict(grasp_fail[key])
        hg_, pl = place_of(R_, c_)
        if pl is not None and pl.get("unfit"):
            return {"err": pl["unfit"], "fail_seg": None, "poses": None, "carry": None, "over": None, "hang": None}
        if mode == "top" and not pinch:
            # 薄物体：倾斜下抓使指尖抬高，与物体侧面的重叠不足时不下探（按抓取段不通过处理：alt_search 改试其他倾角，都不通过时不改试
            # 其他放置位，run 按规划失败换臂 / 重试）。厚度按模型的高度范围下限计（tip_block）
            tb_ = tip_block(e, t.get("vlm"), R_, n, hg_)
            if tb_ is not None:
                return {"err": f"抓取位：{tb_}（薄物体倾斜下抓，指尖须低于物体半高）", "fail_seg": "grasp", "poses": None, "carry": None,
                        "over": None, "hang": None}
        t_c = time.time()
        # 序列检查用的两指间距取“宽度 + 2 × OPEN_MARGIN”：夹住之后两指贴着物体，搬运段不应按下探前张大的开度检查
        cs_ = carry_seq(svc, arm, c_, R_, hg_, dest, drop, obstacles, width=base_w, start=start, extent=extent, slot=slot, place=pl,
                        c_off=coff_of(c_), stages=stages, deadline=deadline if dry is None else _CancelDeadline(deadline, dry["cancel"]),
                        body=None if pl is not None else body_points(*flat_body(fit_for(R_)[2], R_, n, hg_, coff_of(c_))))
        plan_stat["checks"] += 1
        k_s = "+".join(stages)
        plan_stat["by_stage_s"][k_s] = round(plan_stat["by_stage_s"].get(k_s, 0.0) + time.time() - t_c, 2)
        if cs_["err"] and cs_.get("fail_seg") == "grasp":
            grasp_fail[key] = {"err": cs_["err"], "fail_seg": "grasp", "poses": None, "carry": cs_.get("carry"), "over": cs_.get("over"), "hang": None}
        return cs_

    def start_above(c_, R_):
        """抓取点 c_ 上方、与当前 TCP 同高、姿态 R_ 的预抓取位（换抓取点时先平移到这里再下探）。"""
        tcp_ = cal.tcp_of(arm, np.asarray(a.get_pose(), float))
        return np.asarray(cal.flange_for_R(arm, foot_(c_) + cal.height_of(arm, tcp_) * n, R_), float)

    def release_probe(R_, stages=("carry",)) -> bool:
        """带格的放置位：以抓取姿态 R_ 夹住时，放置位上方是否有使物体悬挂方向保持接近竖直的释放姿态（poses.keep_cands）存在逆解。
        只求逆解（与当前关节角或 home 连续的解），不检查路径；用于在备选抓取姿态中先排除释放位必然不可达者。物体保持竖直时，释放时
        夹爪的倾角约等于抓取时的倾角：托盘上方夹爪接近竖直多数不可达（离线：tray7 圆格上方 TCP 高 31 cm 处只有 30°~45° 可达），
        高物体须以相应的倾角抓取。stages 与 carry_seq 相同：含 "carry" 时试搬运高度的释放位（原做法）；含 "low" / "slant" 时试最低的
        降低释放位（poses.release_floor）/ 倾斜进入的起点（poses.slant_cands）。"""
        if over_budget():                                   # 规划时间预算已用完：不再预筛（备选抓取姿态也不再试）
            return False
        hg_, pl = place_of(R_)
        if pl is not None and pl.get("unfit"):
            return False
        hb_ = hg_ if h_below is None else h_below
        seeds = [np.asarray(a.get_joints(), float)[:7], np.asarray(a.settings.home_joints, float)[:7]]
        return release_probe_at(svc, arm, dest, slot, drop, obstacles, extent, pl, c, hb_, R_, stages, seeds)

    cs = None
    if ch is not None and not slot_given and dest.get("release") == "lower":
        # 每个放置位的时间上限（slot_s）是为改试其他放置位留出时间。预定的放置位（hint：任务开始时分配，决定放入顺序）的上限加到
        # PLAN_HINT_SLOT_S（至少给改试留 PLAN_ALT_RESERVE_S）；没有可改试的放置位（其余已占用、放不进、保留给其余物体或被否决）时用完整的
        # 预算。2026-12-01 实机 17:41 / 18:02：眼镜盒、遥控器的预定格按原有的释放姿态族与降低的释放位用去约 7.5 s 后改放了别的格，
        # 放入顺序被打乱；离线复现中扩展的释放姿态族（poses.carry_seq 的 wide）在 8~11 s 内得到预定格的可行序列
        if ch.get("id") == hint:
            deadline = min(t_plan0 + max(slot_s, min(budget_ - PLAN_ALT_RESERVE_S, PLAN_HINT_SLOT_S)), deadline_all)

    def no_alternative() -> bool:
        """当前放置位之外没有可改试的放置位（select_slot 不给出其他放置位）。只做选格判断：不记录事件，不调用改选的否决条件 veto（含逆解
        计算；被它否决的放置位按“可改试”计，此时本放置位的时间上限不延长）；只在第一次检查不通过后调用。"""
        nonlocal veto
        rec0, veto0 = svc.rec, veto
        svc.rec, veto = _NullRec(), None
        try:
            select_slot(excl={ch["id"]})
            return False
        except PlanError:
            return True
        finally:
            svc.rec, veto = rec0, veto0

    if t.get("grip_pref") and not upright and mode == "top" and not pinch and coff_of(c) is not None:
        # 任务开始时按头部粗略占地预判要立起插入，抓取点取在靠上的一端（run 的 upright_pref）；闭环接近结束按实测不立起：退回中部抓取
        # （平移到物体中心上方再下探）；中部不可行时保持原抓取点（按物体中心对准落点）
        c_mid = foot_(c) + coff_of(c)
        st_ = start_above(c_mid, R)
        cs_m = check(R, start=st_, c_=c_mid)
        if cs_m["err"] is None:
            go(st_)
            svc.rec.event("grip_center", reason="预判立起放入，实测不立起", shift_mm=round(float(np.linalg.norm(coff_of(c))) * 1e3, 1))
            c, cs, open_w = c_mid, cs_m, base_w
            h_below = below_of(c)
        else:
            svc.rec.event("grip_center_rejected", msg=cs_m["err"][:200])
    rim_info = None
    if rim:
        # 夹沿口（plan 的 grasp = "rim"）：抓取点从容器中心沿开合方向移到沿口上（外沿以内 RIM_IN），开合方向沿半径方向。方位依次取当前
        # 开合方向绕竖直轴转过 RIM_TURNS 的角度（每个方位先试离基座近的一侧），以该点上方、与当前 TCP 同高处为起点做完整的搬运序列检查，
        # 采用第一个通过的：先平移（同时转动手腕）到该点上方，再竖直下探，两指不在下探途中跨过器壁
        r_out = 0.5 * max(float(e["length"]), float(e["width"]))
        rad = max(r_out - RIM_IN, 0.0)
        c0 = foot_(c)
        cands_r = []
        for turn in RIM_TURNS:
            R_k = _rot_n(n, np.radians(turn)) @ np.asarray(R, float)
            u = _hz(R_k[:, 2], n)
            for s in sorted((1.0, -1.0), key=lambda s_: float(np.linalg.norm((c0 + s_ * rad * u)[:2]))):
                cands_r.append((turn, s, R_k, c0 + s * rad * u, s * u))
        tried, first_err = [], None
        for turn, s, R_k, c_k, u_k in cands_r:
            if tried and over_budget():
                break
            st_ = start_above(c_k, R_k)
            cs_k = check(R_k, start=st_, c_=c_k)
            err_k = cs_k["err"]
            if err_k is None:
                try:
                    go(st_)
                except Exception as e_g:  # noqa: BLE001
                    err_k = f"平移到沿口抓取点上方：{type(e_g).__name__}: {e_g}"
            tried.append({"turn_deg": turn, "side": s, "err": None if err_k is None else err_k[:160]})
            if err_k is None:
                c, R, cs, open_w = c_k, R_k, cs_k, base_w
                h_below = below_of(c)
                rim_info = {"turn_deg": turn, "radius_mm": round(r_out * 1e3, 1), "offset_mm": round(rad * 1e3, 1),
                            "dir": [round(float(x), 4) for x in u_k], "h_cm": round(float(h_g) * 100, 1)}
                break
            first_err = first_err or err_k
        svc.rec.event("rim_site", chosen=rim_info, tried=tried)
        if rim_info is None:
            raise PlanError(f"[{arm}] 夹沿口：{len(tried)} 个沿口抓取点（容器外径 {2 * r_out * 100:.1f} cm）都不通过；首个原因：{first_err}；"
                            "未抓取，机械臂停在预抓取位")
    pose_key = None if r.get("psi") is None else [float(r["tilt"]), float(r["psi"])]     # 采用的顶部下抓姿态（没夹到时重试换姿态）

    def sol_slot(id_, up_) -> Optional[dict]:
        """预先求得的放置位 id_（up_：立起放入）按闭环实测尺寸的选格结果，尺寸与放入方式的条件与 select_slot 相同；已占用、放不进、
        分配给另一件尚未放入且别无去处的物体（owner_stranded），或改放进它会挡住其余尚未放入的物体（vetoed_by）时为 None。"""
        if not any(s_.get("id") == id_ and not s_.get("occupied") for s_ in dest["slots"]) or \
                (id_ != hint and (owner_stranded(id_, dest) or vetoed_by(id_, up_) is not None)):
            return None
        d_one = dict(dest, slots=[s_ if s_.get("id") == id_ else dict(s_, occupied=True) for s_ in dest["slots"]])
        T_ = float(e.get("height_top", e["height"]))
        only_up = bool(t.get("upright_only"))
        if not up_:
            return None if only_up else dst.choose_slot(d_one, L_, W_, hint=id_, round_obj=round_)
        Lu_, Wu_ = up_dims()[:2]
        if t.get("no_upright") or not (mode == "top" and max(Lu_, Wu_) <= UPRIGHT_MAX_L and (only_up or UPRIGHT_RATIO * max(min(Lu_, Wu_), T_) <= max(Lu_, Wu_))):
            return None
        ch_ = dst.choose_slot(d_one, min(Lu_, Wu_), T_, hint=id_, free_yaw=True)
        return None if ch_ is None else dict(ch_, upright=True)

    def sol_check(sol_) -> Optional[dict]:
        """PRE_CARRY：上一件搬运期间按头部粗估计预先求得的方案 sol_（pre_carry）按闭环实测复核一次：在预先求得的放置位上，以预先求得的
        倾角与手腕朝向（开合方向取闭环实测的当前方向，即 alt_search 的同一份候选）做一次搬运序列检查。通过即采用（姿态不同时先转到
        该姿态，与 alt_search 相同）；不通过时恢复原选格并返回 None，由原流程从当前姿态、原选格开始（结果与没有预先方案时相同）。
        放置位与姿态都与原流程的第一次检查相同时，该次检查即原流程的第一次检查，结果直接返回（不重复检查）。"""
        nonlocal ch, slot, upright, h_below, R, h_g, open_w, pose_key
        same_slot = sol_["slot_id"] == ch["id"] and bool(sol_.get("upright")) == upright
        ch_s = ch if same_slot else sol_slot(sol_["slot_id"], bool(sol_.get("upright")))
        if ch_s is None:
            svc.rec.event("pre_carry_rejected", same=False, slot_id=sol_["slot_id"], reason="预先求得的放置位按闭环实测尺寸放不进或已不可用")
            return None
        R_s, st_s, key_s = R, None, pose_key
        if mode == "top" and sol_.get("pose") is not None and pose_key is not None:
            tl_s, ps_s = float(sol_["pose"][0]), float(sol_["pose"][1])
            psi_c = float(np.arctan2(R[1, 2], R[0, 2]))
            if not (abs(tl_s - float(r["tilt"])) < 1e-6 and abs(np.angle(np.exp(1j * (ps_s - psi_c)))) < np.pi / 2):
                m_ = [x for x in top_poses(svc, arm, c, e, psi0=psi_c)
                      if abs(x[1] - tl_s) < 1e-6 and abs(np.angle(np.exp(1j * (x[2] - ps_s)))) < np.pi / 2]
                if not m_:
                    svc.rec.event("pre_carry_rejected", same=False, slot_id=sol_["slot_id"], pose=list(sol_["pose"]),
                                  reason="当前开合方向下没有预先求得的倾角 / 手腕朝向的候选")
                    return None
                R_s, key_s = m_[0][3], [float(m_[0][1]), float(m_[0][2])]
                st_s = np.asarray(cal.flange_for_R(arm, cal.tcp_of(arm, np.asarray(a.get_pose(), float)), R_s), float)
        same = same_slot and st_s is None
        keep_ = (ch, slot, upright, h_below)
        ch, slot, upright = ch_s, ch_s["slot"], bool(ch_s.get("upright"))
        h_below = below_of(c)
        cs_s = check(R_s, start=st_s)
        if same:
            svc.rec.event("pre_carry_used" if cs_s["err"] is None else "pre_carry_rejected", same=True, slot_id=ch["id"], pose=key_s,
                          **({} if cs_s["err"] is None else {"reason": cs_s["err"][:200]}))
            return cs_s
        if cs_s["err"] is not None:
            ch, slot, upright, h_below = keep_
            svc.rec.event("pre_carry_rejected", same=False, slot_id=ch_s["id"], pose=key_s, reason=cs_s["err"][:200])
            return None
        if st_s is not None:
            go(st_s)
            R, h_g, open_w, pose_key = R_s, (h_g if pinch else grasp_height(e, R_s, n)), base_w, key_s
        if not same_slot:
            # 局部重新决定：预先规划判定原选格（预定的放置位）不可行而改用的放置位，按闭环实测复核通过
            svc.rec.event("slot_redecided", reason="上一件搬运期间的预先规划判定预定的放置位不可行，预先求得的放置位按闭环实测复核通过",
                          from_id=keep_[0]["id"], to_id=ch["id"], detail=str(sol_.get("rejected_why") or "")[:200],
                          elapsed_s=round(time.time() - t_plan0, 1))
            ch = dict(ch, hint_why=None if hint is None or ch["id"] == hint else
                      f"预先规划（头部粗估计）判定放置位 {keep_[0]['id']} 不可行：{str(sol_.get('rejected_why') or '')[:160]}")
            slot_event(ch)
            try:
                svc.rec.obj_info(box=dst.slot_of(dest, slot))
            except Exception:  # noqa: BLE001
                pass
        svc.rec.event("pre_carry_used", same=False, slot_id=ch["id"], pose=key_s, moved=st_s is not None)
        return cs_s

    def hint_pose_search() -> Optional[dict]:
        """hint_skew：在当前 TCP 位置找外扩后放得进预定放置位的其他顶部下抓姿态（候选与代价同预抓取位规划：top_poses / _top_options，
        不固定开合方向），先做搬运序列检查（check，起点为该姿态下的当前位置），通过才转过去采用；返回检查结果，找不到时返回 None
        （姿态不变）。不考虑：重试时排除的姿态（t["skip_poses"]：倾角相同、开合方向相差 SKIP_PSI_TOL 以内）、开合方向偏离“垂直于长边”
        超过 SKEW_MAX 者（沿长边夹持，夹持宽度不按长边计）。"""
        nonlocal ch, slot, R, r, gp_, w, base_w, close_w, h_g, open_w
        tcp_now = cal.tcp_of(arm, np.asarray(a.get_pose(), float))
        psi_now = float(np.arctan2(R[1, 2], R[0, 2]))
        e_b = skew_basis(e, gp_["w_flush"] if gp_.get("w_meas") else None)
        skip_ = [(float(t_), float(p_)) for t_, p_ in (t.get("skip_poses") or ())]

        def same_psi(p1, p2, tol):
            return abs(np.angle(np.exp(2j * (p1 - p2)))) / 2 < tol      # psi 与 psi + 180° 等价

        cands_h = []
        for x in top_poses(svc, arm, c, e):
            if (abs(x[1] - float(r.get("tilt", 0.0))) < 1e-6 and same_psi(x[2], psi_now, 1e-3)) \
                    or any(abs(x[1] - t_) < 1e-6 and same_psi(x[2], p_, SKIP_PSI_TOL) for t_, p_ in skip_):
                continue
            c_g = _hz(np.asarray(x[3], float)[:, 2], n)
            if elongated(e_b) and abs(grip_skew(e_b, c_g, n)) > SKEW_MAX:
                continue
            Lk, Wk = fit_for(x[3])[:2]
            if dst.choose_slot(d_hint, Lk, Wk, hint=hint, round_obj=round_) is not None:
                cands_h.append(x)
        keep_ = (ch, slot, R, r, gp_, w, base_w, close_w, h_g, open_w)
        n_h, cs_h, sk_old = 0, None, sk0
        for _, tilt_k, meta_k, Rk in _top_options(svc, arm, c, e, cands_h, svc.path_obstacles or [], np.asarray(a.get_joints(), float)[:7], True):
            if n_h >= ALT_TRY or over_budget():
                break
            n_h += 1
            try:
                gp_k = grasp_params(svc, arm, dict(r, R=Rk), round_obj=bool(grip.get("round")), fp=t.get("fp"))
            except PlanError:
                continue
            Lk, Wk = fit_for(Rk)[:2]
            ch_k = dst.choose_slot(d_hint, Lk, Wk, hint=hint, round_obj=round_)
            if ch_k is None:
                continue
            ch, slot = ch_k, ch_k["slot"]
            gp_, w, base_w, close_w, h_g = gp_k, gp_k["w"], gp_k["base_w"], gp_k["close_w"], gp_k["h_g"]
            start_k = np.asarray(cal.flange_for_R(arm, tcp_now, Rk), float)
            cs_k = check(Rk, start=start_k)
            if cs_k["err"] is None:
                go(start_k)                                 # 与 alt_search 相同：运动中的异常照常抛出
                R, r, open_w = Rk, dict(r, R=Rk, tilt=float(tilt_k), psi=float(meta_k["psi"])), base_w
                cs_h = cs_k
                break
            svc.rec.event("hint_pose_rejected", tilt=tilt_k, psi_deg=round(float(np.degrees(meta_k["psi"])) % 360, 1), msg=cs_k["err"][:200])
            ch, slot, R, r, gp_, w, base_w, close_w, h_g, open_w = keep_
        if cs_h is not None:
            note_skew()
        svc.rec.event("hint_pose", slot=hint, ok=cs_h is not None, tried=n_h, of=len(cands_h), skew_from_deg=round(float(np.degrees(sk_old["skew"])), 1),
                      skew_to_deg=None if cs_h is None else round(float(np.degrees(sk0["skew"])), 1), size_cm=[round(L_ * 100, 1), round(W_ * 100, 1)])
        return cs_h

    if cs is None and hint_skew:
        cs = hint_pose_search()
        if cs is None:
            # 没有放得进预定放置位的其他姿态：按当前姿态（外扩后的尺寸）改选（局部重新决定，与此前相同）
            ch = select_slot()
            slot, upright = ch["slot"], bool(ch.get("upright"))
            h_below = below_of(c)
            svc.rec.event("slot_redecided", reason="闭环实测尺寸与任务开始时的决定不符", from_id=hint, to_id=ch["id"],
                          mode=["flat", "upright"][bool(ch.get("upright"))], planned_mode=t.get("slot_mode"), detail=ch.get("hint_why"))
            slot_event(ch)
    if cs is None and sol is not None and sol.get("ok") and (not paired or (ch and sol.get("slot_id") == ch["id"])) and ch is not None and not slot_given and dest.get("release") == "lower" \
            and not pinch and sol.get("mode") == mode and not hint_skew:
        cs = sol_check(sol)
    if cs is None:
        cs = check(R)
    if paired or (cs["err"] and ch is not None and not slot_given and dest.get("release") == "lower" and no_alternative()):
        deadline = deadline_all                             # 没有可改试的放置位：本放置位用完整的预算（见上方 PLAN_HINT_SLOT_S 处）

    def alt_search(cs, stages=("carry",)) -> dict:
        """末段修正后下探或搬运路径不通过：在当前 TCP 位置改用其他倾角 / 手腕朝向（开合方向不变）。备选姿态与预抓取位规划用同一份
        候选与代价（top_poses / _top_options，只取与当前关节角连续的解），按代价依次试；从当前位置转到备选姿态、下探、搬运
        都通过检查才采用。返回最终的检查结果（采用备选时更新 R、h_g、c 等）。stages：搬运序列检查的释放位阶段（见 plan_here）。"""
        nonlocal R, h_g, open_w, pose_key, c, h_below
        first, n_alt, n_off = cs["err"], 0, 0
        segs = [cs.get("fail_seg")]                         # 当前姿态与各备选的失败段（poses.carry_seq 的 "fail_seg"）
        psi0 = float(np.arctan2(R[1, 2], R[0, 2]))
        tcp_now = cal.tcp_of(arm, np.asarray(a.get_pose(), float))
        cands = [x for x in top_poses(svc, arm, c, e, psi0=psi0)
                 if not (abs(x[1] - float(r["tilt"])) < 1e-6 and abs(np.angle(np.exp(1j * (x[2] - psi0)))) < 1e-3)]
        if rim:                                             # 夹沿口：开合方向须保持沿半径方向（rim_sites），只换倾角与手腕的正反朝向
            cands = [x for x in cands if abs(np.sin(x[2] - psi0)) < np.sin(np.radians(3.0))]
        # 带格的放置位：_top_options 产出的姿态（抓取位有连续解）先做释放位预筛（release_probe），释放位必然不可达者不做搬运序列检查，
        # 失败段记为 "place"。此前预筛在 _top_options 之前对全部候选进行：抓取位可达、只是释放位在本阶段不可达的姿态被剔除后，
        # 剩下的候选抓取位都不可达，失败被记为抓取段（grasp_only），more_stages 不再试降低的释放位。2026-12-03 12:30 new_4090 浅蓝眼镜盒
        # （左臂，离基座约 23 cm）：倾角 −15° 的抓取位 j4 须弯到 124°（限位 123°），21 个备选中只有朝基座倾斜 30° / 45° 的抓取位可达，
        # 两者都被搬运高度的预筛剔除，报“抓取段不通过（另试 0 个倾角）”；离线复现中 −30° 以降低的释放位放入 1 号格可行
        probe = ch is not None and not pinch
        probed, kept, rel_rej = 0, [], []
        svc._top_why = []
        for _, tilt, meta, Rk in _top_options(svc, arm, c, e, cands, svc.path_obstacles or [], np.asarray(a.get_joints(), float)[:7], True):
            if n_alt >= ALT_TRY or over_budget():
                break
            if probe:
                probed += 1
                if not release_probe(Rk, stages):
                    if over_budget():                       # release_probe 在预算用完时返回 False：不是释放位不可达
                        break
                    rel_rej.append(float(tilt))
                    segs.append("place")
                    continue
                kept.append(float(tilt))
            n_alt += 1
            start = np.asarray(cal.flange_for_R(arm, tcp_now, Rk), float)
            cs2 = check(Rk, start=start, stages=stages)
            segs.append(cs2.get("fail_seg"))
            if cs2["err"] is not None:
                svc.rec.event("alt_pose_rejected", tilt=tilt, psi_deg=round(float(np.degrees(meta["psi"])) % 360, 1), msg=cs2["err"][:240])
            if cs2["err"] is None:
                go(start)
                svc.rec.event("alt_pose", tilt=tilt, psi_deg=round(float(np.degrees(meta["psi"])) % 360, 1), reason=first[:160])
                R, h_g, cs, open_w = Rk, (h_g if pinch else grasp_height(e, Rk, n)), cs2, base_w
                pose_key = [float(tilt), float(meta["psi"])]
                break
        if probe:                                           # of：做了预筛的姿态（抓取位可达、按代价依次产出者）；cands：全部备选
            svc.rec.event("alt_release_probe", kept=len(kept), of=probed, cands=len(cands), tilts=sorted(set(kept)),
                          rejected_tilts=sorted(set(rel_rej)), stages=list(stages))
        if cs["err"] and not pinch and ("经过" in first or "进入" in first):
            # 被相邻物体挡住：沿长边改用偏离中心的抓取点（poses.grip_offsets，中心优先、偏移由小到大），姿态不变；先平移到该点上方再下探
            c_mid = foot_(c) + (coff_of(c) if coff_of(c) is not None else 0.0)
            cur = float((foot_(c) - c_mid) @ ax_e)
            for off in grip_offsets(e):
                if abs(off - cur) < 0.005 or over_budget():
                    continue
                c_o = c_mid + off * ax_e
                if grip_hit(svc, arm, cal.flange_for_R(arm, c_o + h_g * n, R), base_w, svc.path_obstacles or [], NEAR_MARGIN) is not None:
                    continue
                n_off += 1
                st_ = start_above(c_o, R)
                cs3 = check(R, start=st_, c_=c_o, stages=stages)
                segs.append(cs3.get("fail_seg"))
                if cs3["err"] is None:
                    go(st_)
                    svc.rec.event("alt_grip_offset", off_mm=round(off * 1e3, 1), reason=first[:160])
                    c, cs, open_w = c_o, cs3, base_w
                    h_below = below_of(c)
                    break
        if cs["err"]:
            rej_txt = (f"；另有 {len(rel_rej)} 个抓取位可达的姿态（倾角 {'、'.join(f'{t_:.0f}°' for t_ in sorted(set(rel_rej)))}）"
                       f"在放置位上方没有释放姿态的逆解") if rel_rej else ""
            cs["err"] = f"{first}（另试 {n_alt} 个倾角 / 手腕朝向{f'、{n_off} 个偏离中心的抓取点' if n_off else ''}均不通过{rej_txt}）"
            # 当前姿态与试过的全部备选都在抓取段（抬起之前）不通过：与放置位无关（见 grasp_only）。有一个备选的抓取段通过、在抬起或
            # 之后的段不通过时，失败与放置位（搬运高度、释放位）有关，按那一段记：此前当前姿态在抓取段不通过时一律保留 "grasp"，
            # 即使备选姿态是在抬起位不通过（2026-11-20 浅蓝眼镜盒：备选倾角 −30° 的抬起位 25.4 cm 不可达，仍记为“抓取段不通过，
            # 不改试其他放置位”）。释放位预筛剔除的备选（抓取位可达）同样按 "place" 计
            later = [x for x in segs if x not in (None, "grasp")]
            cs["fail_seg"] = "grasp" if not later and segs[0] == "grasp" else (later[0] if later else cs.get("fail_seg"))
        return cs

    def more_stages(cs) -> dict:
        """带下放的格：原做法（搬运高度的释放位；当前抓取姿态、备选抓取姿态、偏离中心的抓取点）都不通过时，按同样的顺序再试降低的
        释放位与倾斜进入（poses.carry_seq 的 "low" / "slant" 阶段）。原做法可行时不进入这里，结果不变；新阶段的规划耗时只在原做法
        都不通过时发生。唯一的例外：原做法只得到关节变化合计超过 CARRY_DQ_MAX、排在后面的组合（"deferred"，原本就是“其余组合都不通过
        时才采用”）时也再试新阶段，新阶段得到不排在后面的组合才替换它，否则仍用原组合（离线回放 2026-11-19 细长遥控器放格 6：倾斜
        上限按外形角点收紧后，搬运高度只剩关节变化合计 397° 的组合）。新阶段的备选抓取姿态会移动机械臂，此时只试当前抓取姿态。"""
        if ch is None or dest.get("release") != "lower" or grasp_only(cs):
            return cs
        if cs["err"] is None and not cs.get("deferred"):
            return cs
        if over_budget():                                   # 预算已用完：不再试降低的释放位 / 倾斜进入（已有排在后面的组合时采用它）
            return cs
        if cs["err"] is None:                               # 原做法的结果排在后面：只试当前姿态（不移动机械臂）
            cs2 = check(R, stages=("low", "slant"))
            if cs2["err"] is None and not cs2.get("deferred"):
                svc.rec.event("deferred_replaced", old=cs.get("release", "")[:200], new=cs2.get("release", "")[:200])
                return cs2
            return cs
        cs2 = check(R, stages=("low", "slant"))
        if cs2["err"] and mode == "top":
            cs2 = alt_search(cs2, ("low", "slant"))
        if cs2["err"] is None:
            return cs2
        return dict(cs, err=f"{cs['err']}；降低的释放位 / 倾斜进入也不通过：{cs2['err']}")

    def grasp_only(cs) -> bool:
        """规划不通过、且失败出在与放置位无关的抓取段（当前位置 / 备选预抓取位 → 抓取位、抓取位不可达；当前姿态与试过的全部备选
        抓取姿态、偏离中心的抓取点都如此，poses.carry_seq 的 "fail_seg" == "grasp"）：换放置位、降低释放位都不会改变结果，不改试。
        2026-11-19 22:11 电视遥控器：当前位置 → 抓取位时夹爪本体经过纸巾盒，仍依次改试格 4、0、1 并各自再试降低的释放位，三次原因相同，
        多等约 45 s。"""
        return bool(cs["err"]) and cs.get("fail_seg") == "grasp"

    rejected = []                                           # 规划不通过而放弃的放置位：[{"id", "upright", "reason"}]
    no_next = None                                          # 改选时其余放得进的空放置位都被 veto 否决的说明（写入最终的错误说明）
    own_done = False                                        # 预定的放置位已按完整流程（含备选抓取姿态）试过（S1），下方不再重复
    if cs["err"] and ch is not None and not slot_given and dest.get("release") == "lower" and cs.get("fail_seg") in ("place", "lift"):
        # 预定的放置位以当前抓取姿态不通过、且失败与放置位有关时：先用当前抓取姿态试预定放置位的降低释放位 / 倾斜进入；再在预定放置位上试
        # 备选抓取姿态与偏离中心的抓取点（S1，见下）；都不通过才用当前抓取姿态依次试其他放得进的空放置位（至多 SLOT_RETRY 个，各试搬运高度
        # 与降低的释放位 / 倾斜进入；分配给别的物体、而它别无去处的放置位不选，见 owner_stranded），仍不通过时由下方循环对其他放置位做完整规划。
        # 2026-11-23 前为“先粗后细”：先换放置位、后试备选姿态（换放置位通常只需一两次检查），结果优先占用其他物体的放置位。
        ch0, slot0, up0, hb0, cs0 = ch, slot, upright, h_below, cs
        cs_q = check(R, stages=("low", "slant"))
        if cs_q["err"] is None:
            cs = cs_q
        else:
            # S1（2026-11-23）：改试其他放置位之前，先在预定的放置位上试备选抓取姿态（alt_search：搬运高度；more_stages：降低的释放位 /
            # 倾斜进入，各自先排除释放位必然不可达的姿态），受该放置位的时间（PLAN_SLOT_S）约束；都不通过才用当前姿态改试其他放置位。
            # 此前只用当前姿态比较各放置位：2026-11-23 水瓶（顶部下抓，悬挂 10 cm）的预定格圆格 5 以当前姿态不可达（托盘里已有高出
            # 沿口的物体，释放高度被抬到 29~34 cm），随即改用分配给纸巾包的大格 2；离线复现同一场景，圆格 5 的 88 个备选抓取姿态中 26 个可行
            cs_a = alt_search(cs0) if mode == "top" else cs0
            cs_a = more_stages(cs_a)
            own_done, cs = True, cs_a
        if not paired and cs_q["err"] is not None and cs["err"] is not None and not grasp_only(cs_a):
            cs0 = cs_a                                      # 预定放置位的完整结果（含备选姿态），作为放弃它的原因
            deadline = min(time.time() + slot_s, deadline_all)     # 其他放置位重新计时
            tried_q = [ch0["id"]]
            for _ in range(SLOT_RETRY):
                if over_budget():
                    break
                try:
                    nxt = select_slot(excl=set(tried_q))
                except PlanError:
                    break
                tried_q.append(nxt["id"])
                ch, slot, upright = nxt, nxt["slot"], bool(nxt.get("upright"))
                h_below = below_of(c)
                cs_q = check(R)
                if cs_q["err"] and cs_q.get("fail_seg") != "grasp" and not over_budget():
                    cs_q = check(R, stages=("low", "slant"))
                if cs_q["err"] is None:
                    break
            if cs_q["err"] is None:                         # 局部重新决定：其他放置位以当前抓取姿态可行
                rejected.append({"id": ch0["id"], "upright": bool(ch0.get("upright")), "reason": cs0["err"]})
                svc.rec.event("slot_rejected", id=ch0["id"], upright=bool(ch0.get("upright")), reason=cs0["err"][:300], next=ch["id"], tried=1, quick=True)
                svc.rec.event("slot_redecided", reason="预定的放置位以当前抓取姿态不通过，改用以当前抓取姿态可行的放置位", from_id=ch0["id"], to_id=ch["id"],
                              detail=cs0["err"][:200], elapsed_s=round(time.time() - t_plan0, 1))
                plan_stat["slots"] += len(tried_q) - 1
                ch = dict(ch, retry=1, rejected=[ch0["id"]], hint_why=None if hint is None or ch["id"] == hint else
                          f"放置位 {ch0['id']} 放得进但以当前抓取姿态规划不通过：{cs0['err'][:200]}")
                slot_event(ch)
                try:
                    svc.rec.obj_info(box=dst.slot_of(dest, slot))
                except Exception:  # noqa: BLE001
                    pass
                cs = cs_q
            else:                                           # 都不通过：回到预定的放置位，继续原有流程
                ch, slot, upright, h_below, cs = ch0, slot0, up0, hb0, cs0
                deadline = min(time.time() + slot_s, deadline_all)
    if not own_done:
        if cs["err"] and mode == "top":
            cs = alt_search(cs)
        cs = more_stages(cs)
    if grasp_only(cs) and ch is not None and not slot_given:
        svc.rec.event("slot_rejected", id=ch["id"], upright=bool(ch.get("upright")), reason=cs["err"][:300], next=None, tried=1,
                      grasp_only=True, note="抓取段不通过，不改试其他放置位")
    while not paired and cs["err"] and ch is not None and not slot_given and not grasp_only(cs) and time.time() < deadline_all and not cancelled():
        # 选定的放置位（指定的、任务开始时分配的，或按尺寸选的）放得进、但搬运 / 释放 / 下放的规划不通过（不可达，或下放时夹爪经过
        # 已放入的高物体）：按选格的候选顺序（dest.choose_slot：未分配给其他尚未放入的物体者优先，其次是分配给它们的；同一档内取浪费
        # 面积小者）改试其他放得进的空放置位，每个放置位与首选者同样先试当前姿态、再试备选姿态与偏离中心的抓取点（alt_search）。
        # 2026-11-19 两个眼镜盒只试了圆格 5（下放时夹爪本体经过已放入的水瓶），格 0、1、4 空着、立起放得进，未抓取
        rejected.append({"id": ch["id"], "upright": bool(ch.get("upright")), "reason": cs["err"], "seg": cs.get("fail_seg")})
        nxt = None
        if len(rejected) <= SLOT_RETRY:
            try:
                nxt = select_slot(excl={x["id"] for x in rejected})
            except PlanError as e_:
                nxt = None
                if getattr(e_, "failure_details", {}).get("vetoed"):
                    no_next = str(e_)                       # 其余放得进的空放置位都会挡住其余物体（select_slot 的 veto）：写入最终的错误说明
        svc.rec.event("slot_rejected", id=ch["id"], upright=bool(ch.get("upright")), reason=cs["err"][:300],
                      next=None if nxt is None else nxt["id"], tried=len(rejected),
                      **({} if nxt is not None or len(rejected) <= SLOT_RETRY else {"limit": SLOT_RETRY}))
        if nxt is None:
            break
        if hint is not None and nxt["id"] != hint and any(x["id"] == hint for x in rejected):
            h_ = next(x for x in rejected if x["id"] == hint)
            nxt = dict(nxt, hint_why=f"放置位 {hint} 放得进但规划不通过：{h_['reason'][:200]}")
        # 局部重新决定：预定的放置位完整规划不通过，改用下一个放得进的空放置位（只重算这一件；受规划时间预算约束）
        svc.rec.event("slot_redecided", reason="预定的放置位规划不通过", from_id=ch["id"], to_id=nxt["id"], detail=cs["err"][:200],
                      elapsed_s=round(time.time() - t_plan0, 1))
        plan_stat["slots"] += 1
        deadline = min(time.time() + slot_s, deadline_all)
        ch = dict(nxt, retry=len(rejected), rejected=[x["id"] for x in rejected])
        slot, upright = ch["slot"], bool(ch.get("upright"))
        h_below = below_of(c)
        slot_event(ch)
        try:
            svc.rec.obj_info(box=dst.slot_of(dest, slot))
        except Exception:  # noqa: BLE001
            pass
        cs = check(R)
        if cs["err"] and mode == "top":
            cs = alt_search(cs)
        cs = more_stages(cs)
    t_plan = time.time() - t_plan0
    plan_stat["ik_unreachable"] = len(svc._ik_unreach or ())
    svc._ik_unreach = None
    svc._plan_memo = None
    svc.rec.event("plan_time", seconds=round(t_plan, 2), budget_s=budget_, exceeded=bool(t_plan > budget_), ok=cs["err"] is None,
                  slots=plan_stat["slots"], checks=plan_stat["checks"], reused=plan_stat["reused"], by_stage_s=plan_stat["by_stage_s"],
                  ik_unreachable=plan_stat["ik_unreachable"], **({"pre_carry": True} if sol is not None and sol.get("ok") else {}))
    timed_out = bool(cs["err"]) and (over_budget() or cs.get("fail_seg") == "budget") and not cancelled()
    if timed_out:
        # 截止时刻有两级：每个放置位 slot_s（PLAN_SLOT_S，第一次尝试时按比例缩短）、每件 PLAN_BUDGET_S（第一次尝试时 PLAN_FIRST_S）。此前两种情形的文本都以“超出规划时间预算”
        # 开头，总预算没有用完时（只是当前放置位的时间用完、且没有可改试的放置位）同样如此
        head_ = (f"超出规划时间预算（每件 {budget_:.0f} s" if t_plan >= budget_ - 0.5 else
                 f"当前放置位的规划时间用完（每个放置位 {slot_s:.0f} s；每件的预算 {budget_:.0f} s 没有用完")
        cs["err"] = f"{head_}，已用 {t_plan:.0f} s，试过 {plan_stat['slots']} 个放置位、{plan_stat['checks']} 次搬运序列检查）：{cs['err']}"
    if dry is not None:
        # pre_carry 的结果：规划结论与所用的放置位 / 抓取姿态（下探之前返回，不抛出规划失败）。tried：按完整流程试过的放置位；left：其余放得进、
        # 可选的空放置位中下一个会试的（None 表示已全部试过）；segs：各放置位不通过的段（poses.carry_seq 的 fail_seg）。run 的 pre_skip 据此判断
        tried = [x["id"] for x in rejected] + ([ch["id"]] if ch is not None and all(x["id"] != ch["id"] for x in rejected) else [])
        segs = [x.get("seg") for x in rejected] + ([cs.get("fail_seg")] if ch is not None and all(x["id"] != ch["id"] for x in rejected) else [])
        left = None
        if cs["err"] and ch is not None and not slot_given:
            try:
                left = select_slot(excl=set(tried))["id"]
            except PlanError:
                left = None
        return {"ok": cs["err"] is None, "err": cs["err"], "seg": cs.get("fail_seg"), "segs": segs, "tried": tried, "left": left,
                "budget": timed_out, "cancelled": cancelled(), "grasp_only": grasp_only(cs), "slot_id": None if ch is None else ch["id"],
                "upright": upright, "mode": mode, "pose": pose_key, "stage": cs.get("stage"),
                "rejected_why": rejected[0]["reason"][:300] if rejected else None, "checks": plan_stat["checks"], "plan_s": round(t_plan, 2),
                "release": cs.get("release"), "rel_h": cs.get("rel_h"), "dq_carry": cs.get("dq_carry"), "deferred": bool(cs.get("deferred")),
                "below": h_below, "carry": cs.get("carry"), "low_h": cs.get("low_h"), "rejects": cs.get("rejects")}
    if cs["err"]:
        vetoed_txt = f"；改选：{no_next[:400]}" if no_next else ""
        if len(rejected) > 1:                               # 改试过其他放置位：列出全部放置位，原因取首选的（其余见事件 slot_rejected）
            exc = carry_error(f"[{arm}] 搬运路径（放置位 {[x['id'] for x in rejected]} 均不通过）：{rejected[0]['reason']}{vetoed_txt}；未抓取，机械臂停在预抓取位", mode)
        elif grasp_only(cs):
            exc = PlanError(f"[{arm}] 抓取段不通过，不改试其他放置位：{cs['err']}；未抓取，机械臂停在预抓取位")
        else:
            exc = carry_error(f"[{arm}] 搬运路径：{cs['err']}{vetoed_txt}；未抓取，机械臂停在预抓取位", mode)
        # 第一次尝试的预算（PLAN_FIRST_S）用完、没有可行解：run 不改用侧向抓取，排到其余物体之后用完整预算重试（skip 的 deferred）
        exc.deferrable = bool(timed_out and budget_ < PLAN_BUDGET_S)
        sig.tag(exc, "planning_budget_exhausted" if timed_out else "grasp_segment_infeasible" if grasp_only(cs) else "transfer_path_infeasible",
                slots_tried=[x["id"] for x in rejected] or ([ch["id"]] if ch is not None else []), fail_seg=cs.get("fail_seg"),
                budget_s=round(float(budget_), 1), plan_s=round(float(t_plan), 2), grasp_mode=mode, reason=str(cs["err"])[:300],
                release_rejects=cs.get("rejects") or None)       # 释放姿态候选未采用的原因计数（poses.REJECT_LABELS 的类别）
        raise exc
    if cs.get("keep"):                                      # 带格的放置位：释放时物体悬挂方向的偏离、TCP 的平移、释放位的高度与阶段（见 poses.carry_seq）
        svc.rec.event("release_pose", label=cs.get("release"), **cs["keep"])
    if cs.get("lower_skipped"):
        # 下放位不低于释放位（倾斜时指尖下垂量大、或物体本身很薄）：不下放，在释放位松开。行为不变，只记录高度
        svc.rec.event("lower_skipped", **cs["lower_skipped"])
    # 最终采用的抓取姿态与抓取点对应的释放要求（落定模型的输入）。采用扩展族（另一端朝下 / 占地转向，poses.carry_seq 的 place_used）时按该族：
    # 2026-12-01 20:17 实机，电视遥控器按“另一端朝下”释放，落定结果与松开宽度仍按原有族（悬挂方向相反）计算，记为“与格壁干涉”
    pl_fin = cs.get("place_used") or place_of(R, c)[1]
    fp_t = t.get("fp") or {}                                # 头部粗略占地（下方 t 改作计时变量之前取出）
    len_up = max(float(e["length"]), float(e["width"]), float(fp_t.get("length") or 0.0), float(fp_t.get("width") or 0.0))

    def settled_of(pose6, tcp_h: float) -> Optional[dict]:
        """在法兰位姿 pose6、TCP 高 tcp_h 处松开后的落定结果摘要（slot_place 的 "settled"，按格的实际开口；篓子等为 None）。出错时为 None。"""
        if pl_fin is None:
            return None
        try:
            r_ = pl_fin["settled"](gg.pose_to_T(np.asarray(pose6, float))[:3, :3], float(tcp_h))
            reg_ = stl.registered(r_, dst.slot_of(dest, slot)) if r_["entered"] else None
            # 立起放入：各候选状态及其顶端（settle.candidates），放入后的图像核对据此选择（run 的 top_check）。斜躺时的长边取闭环估计与头部
            # 粗略占地中较长者（与 run 的 long_side 相同），不含落定模型外形中抓取点偏差的余量
            cands_ = stl.candidates(r_, dst.slot_of(dest, slot), length=len_up) if upright and r_["entered"] else None
            return {"state": r_["state"], "entered": bool(r_["entered"]), "top": float(r_["top"]), "floor": float(r_["floor"]), "reg": reg_, "cands": cands_,
                    "lean_deg": round(float(np.degrees(r_["lean"])), 1), "lean_min_deg": round(float(np.degrees(r_["lean_min"])), 1),
                    "overhang_mm": round(float(r_["overhang"]) * 1e3, 1), "drop_cm": round(float(r_["drop"]) * 100, 1),
                    "fingers_hit": bool(r_["fingers_hit"]), "why": r_["why"]}
        except Exception as e_s:  # noqa: BLE001
            svc.rec.event("settle_failed", error=f"{type(e_s).__name__}: {e_s}"[:200])
            return None
    hang = cs.get("hang")                                   # 抬起之后路径检查中的被夹持物体（带格的放置位为随夹爪转动的悬挂段）
    t = time.time()
    motion_phase(svc, "下探")
    set_grip(svc, arm, open_w)
    t_d = time.time()
    g_pose = cal.flange_for_R(arm, c + h_g * n, R)
    checked_move(svc, arm, g_pose, speed, wait=True, q_goal=cs.get("q_grasp"), detour=False)     # 下探只走直线，见 checked_move
    seg["descend"] = time.time() - t_d + (t_d - t)
    motion_phase(svc, "夹紧")
    cc = close_and_check(svc, arm, close_w, grip.get("force_n") if grip.get("force_n") is not None or not rim else RIM_FORCE)
    seg["close"] = cc["seconds"]
    width, force, grasped = cc["width"], cc["force"], cc["grasped"]
    if grasped and not pinch and not grip.get("soft") and empty_close(width, w):
        # 闭合后的两指间距远小于预计的夹持宽度：两指之间没有物体（夹持力读数来自两指互相压紧或擦过物体边缘）。2026-12-01 21:11
        # new_4090 实机：水瓶（Ø6.6 cm）被扫倒后在空处闭合到 4.4 mm，按夹持力判为夹到并搬运，结束时才判为 placement_unverified
        svc.rec.event("grasp_empty_width", width_mm=round(float(width) * 1e3, 1), expect_mm=round(float(w) * 1e3, 1), force_n=round(float(force), 2))
        grasped = False
    if pinch and not rim and not grasped:
        # 夹沿口空夹时不加深：两指没有跨住器壁（抓取点偏离沿口），加深只会让内侧手指压向容器内底。
        # 捏取空夹：指尖停在物体表面上方。捏取高度按整件物体的最高点计算（pinch_params），捏取点处的表面可能低得多（2026-11-17 娃娃仰躺、
        # 四肢与耳朵翘起，估计顶面 8.6 / 9.8 cm，两次在脸部上方 7.1 / 8.3 cm 处闭合到 0 mm）。闭合本身就是对该处表面高度的测量：
        # 原地张开、再下探 PINCH_STEP、重新闭合，至多 PINCH_RETRY 次，TCP 不低于桌面以上 PINCH_FLOOR。第一次的高度不变
        for _ in range(PINCH_RETRY):
            if width > PINCH_EMPTY_W or h_g - PINCH_STEP < PINCH_FLOOR:
                break
            set_grip(svc, arm, open_w)
            g_low = cal.flange_for_R(arm, c + (h_g - PINCH_STEP) * n, R)
            try:
                checked_move(svc, arm, g_low, speed, wait=True, detour=False)
            except Exception as e_d:  # noqa: BLE001
                svc.rec.event("pinch_deeper_rejected", h_cm=round((h_g - PINCH_STEP) * 100, 1), msg=f"{type(e_d).__name__}: {e_d}"[:160])
                break
            h_g, g_pose = h_g - PINCH_STEP, g_low
            cc = close_and_check(svc, arm, close_w, grip.get("force_n"))
            seg["close"] += cc["seconds"]
            width, force, grasped = cc["width"], cc["force"], cc["grasped"]
            svc.rec.event("pinch_deeper", h_cm=round(h_g * 100, 1), width_mm=round(width * 1e3, 1), force_n=round(float(force), 2), grasped=bool(grasped))
            if grasped:
                break
    out = {"arm": arm, "mode": "pinch" if pinch else mode, "grasped": grasped, "force_set_n": getattr(a.backend, "gripper_force_n", None), "width_closed_m": width, "close_width_m": close_w, "open_width_m": open_w,
           "force_n": force, "grasp_height": h_g, "servo": {k: r[k] for k in ("t_tracking", "init_tries", "motion_s", "retargets", "replans", "final_corrections",
                                                            "final_corrected_mm", "aligned", "trusted", "coarse_to_final_mm", "frames", "tilt")},
           "estimate": e, "final_rect": fr, "pose_key": pose_key, "upright": upright, "below": h_below}
    if rim_info is not None:
        out["rim"] = rim_info
    if rejected:                                            # 规划不通过而放弃的放置位（最终所用的见 deliver 的 "slot_id"）
        out["slots_rejected"] = [dict(x, reason=x["reason"][:300]) for x in rejected]
    sk_fin = skew_of(R)
    if grasped and sk_fin["skew"] and not pinch:
        # 偏斜夹持的核对（skew_grasp）：物体被带正后两指间距应回到垂直于长边的宽度；明显更接近“没有带正”时的间距时，
        # 物体没有被带正到假设的范围内。带格的放置目标须按朝向放入：不搬运，张开夹爪后退，按没有夹到返回（重试时换抓取姿态）；
        # 篓子等不要求朝向的放置目标照常搬运
        # 两种假设下的预计间距：带正（残余偏斜为上界）w_res，没有带正（随夹爪刚性转动）为偏斜方向上的夹持宽度 w_sp（grasp_params 的 w）。
        # 两者相差不足 2 倍容差（max(SKEW_W_TOL, SKEW_W_REL × w_fl)）时宽度估计的误差足以掩盖差别，不作判断（照常搬运）；否则按更接近
        # 哪一个判断（阈值取两者中点，且不低于 w_res + 容差）。此前只比较 w_res + SKEW_W_TOL：2026-11-25 眼镜盒偏斜 −10°，末段测宽 44.0 mm（真值 51 mm），
        # 上限 48.2 mm 而没有带正时的夹持宽度也只有 48.2 mm，夹紧到 50.4 mm（已带正、夹得很牢）被判为没有带正，松开重抓
        w_fl = float(gp_.get("w_flush", w))
        w_res = float(w_fl / np.cos(sk_fin["unc"]) + FINGER_W * np.tan(sk_fin["unc"]))
        w_sp = float(gp_["w"])
        tol_w = max(SKEW_W_TOL, SKEW_W_REL * w_fl)
        distinct = bool(w_sp - w_res >= 2 * tol_w)
        limit = max(w_res + tol_w, 0.5 * (w_res + w_sp))
        kept = bool(distinct and width > limit)
        svc.rec.event("skew_check", skew_deg=round(float(np.degrees(sk_fin["skew"])), 1), width_mm=round(float(width) * 1e3, 1),
                      flush_mm=round(w_fl * 1e3, 1), span_mm=round(w_sp * 1e3, 1), limit_mm=round(limit * 1e3, 1), distinct=distinct,
                      straightened=(not kept) if distinct else None)
        out["skew"] = {"deg": round(float(np.degrees(sk_fin["skew"])), 1), "unc_deg": round(float(np.degrees(sk_fin["unc"])), 1),
                       "straightened": (not kept) if distinct else None}
        if kept and dest.get("release") == "lower":
            grasped = out["grasped"] = False
            out["skew_kept"] = True
    if not grasped:
        motion_phase(svc, "未夹到，后退")
        set_grip(svc, arm, open_w)
        out["retreat"] = retreat(svc, arm, retreat_point(e, c, h_g, R, mode, n), R, speed)
        out.update({"segments_s": seg, "seconds": round(time.time() - t0, 2)})
        return out
    # 带格的放置位：松开时两指内侧面的间距取 slot_place 为最终释放姿态规划的宽度（"open_w"：基本张开宽度 + 1 cm，或为使两指留在本放置位的
    # 开口以内而收窄后的值；不小于夹紧时测得的间距 + 2 × REL_OPEN_MIN）。此前一律松开到“下探时的张开宽度 + 1 cm”：下探时为容许宽度估计的
    # 误差可张到量程 10 cm，宽于格的开口，手指进入相邻放置位的上方，也与规划时检查的宽度不一致
    rel_open = open_w
    if pl_fin is not None and pl_fin.get("release_plan") is not None and cs.get("poses"):
        try:
            R_fin = gg.pose_to_T(np.asarray(cs["low"] if cs.get("low") is not None else cs["poses"][-1], float))[:3, :3]
            lift_, w_fin, _ = pl_fin["release_plan"](R_fin)
            w_fin = max(float(w_fin), min(max_open, float(width) + 2 * REL_OPEN_MIN))
            rel_open = max(w_fin - 0.01, 0.0)               # deliver 松开到 release_w + 1 cm
            if lift_ > 0 or w_fin < min(max_open, base_w + 0.01) - 1e-6:
                # 为避开相邻放置位里已登记的物体：释放高度的抬高量、松开宽度（slot_place 的 release_plan）
                svc.rec.event("release_near", raise_cm=round(float(lift_) * 100, 1), open_cm=round(w_fin * 100, 1),
                              open_full_cm=round(min(max_open, base_w + 0.01) * 100, 1))
        except Exception as ex_:  # noqa: BLE001
            svc.rec.event("release_plan_failed", error=f"{type(ex_).__name__}: {ex_}"[:200])
    if on_carry is not None and cs.get("qs"):
        # 本件放入后的预计状态（按选定的放置位与估计的高度）：预先规划下一件时一并登记为障碍物（run 的 start_pre）
        hb_ = h_g if h_below is None else h_below
        placed = {"arm": arm, "dest": dest, "slot": slot, "slot_id": dst.slot_of(dest, slot).get("id", slot), "estimate": e, "upright": upright,
                  "below": h_below, "bottom_h": (cs["low_h"] if cs.get("low") is not None else cs.get("rel_h", cs["carry"])) - hb_,
                  "head_fp_rejected": head_rejected}
        h_rel_ = cs["low_h"] if cs.get("low") is not None else cs.get("rel_h", cs["carry"])
        placed["settled"] = settled_of(cs["low"] if cs.get("low") is not None else cs["poses"][-1], h_rel_)
        try:                                                # 释放位已规划：调用方据此在搬运期间预先规划下一件
            on_carry(np.asarray(cs["qs"][-1], float)[:7], min(max_open, rel_open + 0.01), placed)
        except Exception as ex_:  # noqa: BLE001
            svc.rec.event("pre_plan_failed", error=f"{type(ex_).__name__}: {ex_}"[:200])
    try:
        d = deliver(svc, arm, c, R, h_g, dest, drop, speed, obstacles, release_w=rel_open, poses=cs["poses"], qs=cs.get("qs"), extent=extent,
                    held=lambda: grasp_held(svc, arm, close_w, width), slot=slot,
                    low=cs.get("low"), below=h_below, stand=cs.get("stand"), stand_mode=cs.get("stand_mode", "line"), hang=hang, body=cs.get("body"))
    except GraspLost as ex:
        # 夹紧后物体脱落（两指已闭合到夹紧目标）：张开夹爪，按“没有放入”返回，不计为完成
        set_grip(svc, arm, open_w)
        svc.rec.event("grasp_lost", where=str(ex))
        out.update({"grasped": False, "dropped": True, "dropped_at": str(ex), "segments_s": seg, "seconds": round(time.time() - t0, 2)})
        return out
    except Exception as ex:
        # 夹着物体时搬运出错：先尝试把物体放回抓取位并松开（放回成功后这一件按“没有夹持”处理，可以跳过并继续），
        # 放回也失败时才停在原地等待人工接住
        why = f"{type(ex).__name__}: {ex}"[:300]
        if put_back(svc, arm, g_pose, open_w, speed, below=h_g if hang is None else hang, q_goal=cs.get("q_grasp")):
            svc.rec.event("put_back", reason=why[:200])
            raise sig.tag(PlanError(f"[{arm}] 搬运失败，物体已放回原处并松开：{why}"), "post_grasp_transfer_failed", put_back=True) from ex
        ex.holding = True                                   # 夹着物体且放回失败：不能跳过
        raise
    seg.update(d.pop("segments_s"))
    p_rel = d.pop("release_pose", None)
    out.update(d)
    # 下放受阻后抬起松开（deliver 的 lower_blocked）：物体相对格中心的偏差不可知，落定模型（悬挂段末端对准格中心）不适用，不求落定结果；
    # 登记按上界（run 的 placed_entry）
    if p_rel is not None and pl_fin is not None and not d.get("lower_blocked"):
        # 松开后的落定结果（settle.py，按实际松开时的姿态与 TCP 高度）：放入后登记顶端高度用（run 的 placed_entry）
        out["settled"] = settled_of(p_rel, float(cal.height_of(arm, cal.tcp_of(arm, np.asarray(p_rel, float)))))
        if out["settled"] is not None:
            svc.rec.event("settled", **{k: (round(v * 100, 1) if k in ("top", "floor") else v) for k, v in out["settled"].items() if k != "reg"},
                          reg_cm=None if not out["settled"].get("reg") else {k: ([round(x * 100, 1) for x in v] if isinstance(v, (list, tuple)) else round(v * 100, 1))
                                                                              for k, v in out["settled"]["reg"].items()})
    out.update({"segments_s": {k: round(float(v), 2) for k, v in seg.items()}, "seconds": round(time.time() - t0, 2), "plan_s": round(t_plan, 2),
                "head_fp_rejected": head_rejected})
    return out


def _move_through(svc, arm: str, poses: list, speed, n, h_switch: float, below: float = 0.0, qs=None, held=None) -> float:
    """依次经过 poses（夹持状态）。按同步的关节空间直线执行时（motion.sync_moves）逐段到位：抬起位、各中间点、最后一个位姿依次
    等待到位。否则（控制器 move_j）：TCP 升到 h_switch（相对桌面）以上即转向下一个位姿；中间点在 TCP 距其 2 cm 以内时转向下一个，
    不在中间点停下。返回耗时 s。每一段都经 checked_move 检查关节插补路径。qs：各位姿已规划的关节解（carry_seq 的 "qs"），
    给出时以它们为目标，不重新求逆解。held：() → bool，抬起之后调用一次，返回 False（物体已脱落）时停住并抛出 GraspLost。"""
    qs = list(qs) if qs is not None and len(qs) == len(poses) else [None] * len(poses)
    cal, a = svc.calib, svc.arm(arm)
    spd = speed or svc.lim.default_speed
    t0 = time.time()

    def wait_until(cond, what):
        while not cond():
            if time.time() - t0 > TIMEOUT:
                a.move_j(np.asarray(a.get_joints(), float))
                raise RuntimeError(f"[{arm}] {TIMEOUT:.0f} s 内未完成{what}，已停在当前位置")
            time.sleep(0.01)

    tcp_now = lambda: cal.tcp_of(arm, np.asarray(a.get_pose(), float))  # noqa: E731
    if len(poses) == 1:
        checked_move(svc, arm, poses[0], spd, wait=True, holding=True, below=below, q_goal=qs[0])
        return time.time() - t0
    if sync_moves(svc, arm):
        # 同步的关节空间直线（motion.SYNC_MOVES）：逐段到位后再走下一段，每段从规划时检查过的构型出发，与 check_chain 检查的“位姿 → 位姿”
        # 相同。流式运动每次起步前先停稳，不能像 move_j 那样途中改目标；同步直线的偏离与下沉小，中间点很少需要
        for i, (p, q_p) in enumerate(zip(poses, qs)):
            checked_move(svc, arm, p, spd, wait=True, holding=True, below=below, q_goal=q_p)
            if i == 0 and held is not None and not held():
                raise GraspLost("抬起时")
        return time.time() - t0
    def turn(p, wait, q_goal=None):
        """转向下一个位姿，返回其目标关节角。不等上一段到位就转向时，路径从途中的构型起算，与规划时检查的“位姿 → 位姿”
        不同，可能不通过：这时先走完上一段（回到规划时检查过的路径），再下发一次。"""
        nonlocal prev_q
        try:
            r = checked_move(svc, arm, p, spd, wait=wait, holding=True, below=below, q_goal=q_goal)
        except PathError:
            if prev_q is None:
                raise
            g_now = float(np.asarray(a.get_joints(), float)[7])
            a.move_j(np.append(prev_q, g_now), speed=spd, wait=True)
            r = checked_move(svc, arm, p, spd, wait=wait, holding=True, below=below, q_goal=q_goal)
        prev_q = np.asarray(r["q_to"], float)[:7]

    prev_q = None
    turn(poses[0], False, qs[0])
    wait_until(lambda: cal.height_of(arm, tcp_now()) >= h_switch, "抬起")
    if held is not None and not held():
        a.move_j(np.asarray(a.get_joints(), float))
        raise GraspLost("抬起时")
    for p, q_p in zip(poses[1:-1], qs[1:-1]):
        turn(p, False, q_p)
        t_p = cal.tcp_of(arm, np.asarray(p, float))
        wait_until(lambda: float(np.linalg.norm(tcp_now() - t_p)) < 0.02, "搬运")
    turn(poses[-1], True, qs[-1])
    return time.time() - t0


LOWER_BLOCK_LIFT = 0.02            # 下放受阻（跟踪偏差超限）后竖直抬起的高度 m：解除接触后在该处松开（deliver，见 lift_blocked）
LOWER_SETTLE_MAX = 1.0             # 下放前等待被夹持物体摆动衰减的时长上限 s（deliver，见 settle_wait）


def settle_wait(hang_len: float) -> float:
    """到达释放位后、开始下放之前至少等待的时长 s：以悬挂长度 hang_len（TCP 到物体最低点）为摆长的单摆周期 2π√(L / g)，不超过
    LOWER_SETTLE_MAX。两指夹在圆柱等窄的接触面上时，物体可绕两指连线摆动：搬运停下时仍在摆动的物体下放时最低端偏离格中心
    （2026-12-03 实机录像：瓶口夹持的水瓶抬起、搬运时绕两指连线摆动，下放时瓶底停在圆格沿口上）。等待从到达释放位起算，与下放段的规划重叠
    （motion.move_line 的 not_before）：此前规划约 0.3~0.5 s 后即开始下放。悬挂 18 cm 时约 0.85 s，5 cm 时约 0.45 s。
    只针对摆动；夹紧时已被挤歪的物体（静止的倾斜）不因等待而改善。"""
    return float(min(LOWER_SETTLE_MAX, 2.0 * np.pi * np.sqrt(max(float(hang_len), 0.0) / 9.81)))


def lower_blocked(svc, arm: str, e: BaseException) -> bool:
    """下放运动中受阻：robot_utils 流式运动的跟踪偏差超限（ArmFaultError “跟踪偏差 … 可能受阻”；机械臂已以 move_j 保持在实测位置）。
    急停、拖动模式与其他控制器故障不算，这些情形下不再运动。"""
    a = svc.arm(arm)
    return (type(e).__name__ == "ArmFaultError" and "跟踪偏差" in str(e)
            and not getattr(a, "is_emergency_stopped", False) and not getattr(a, "in_leader_mode", False))


def lift_blocked(svc, arm: str, err: BaseException, low, rel_pose, speed, low_ref, s: dict) -> dict:
    """下放受阻后的处理（deliver）：从停下的位置保持姿态沿直线竖直抬起 LOWER_BLOCK_LIFT（不超过释放位的高度），由调用方在抬起后的位置松开。

    受阻时物体最低端停在沿口或相邻物体上，夹爪继续下行，物体在两指间向上滑动（2026-12-03 实机：水瓶下放 31 次受阻 8 次，录像中瓶底停在
    圆格沿口上、两指沿瓶颈下滑 2~3 cm），直到跟踪偏差超过 robot_utils 的 stream_track_abort（0.05 rad）。此前异常向外抛出：放回抓取位的
    关节运动不通过，夹着物体停止，整次任务结束（11 次中 9 次，32 件未执行）。物体相对格中心的偏差方向不可知，不重新对准；抬起解除接触后
    松开，物体从低处落向开口，落定结果由放入后的图像核对（run 的 slot_check / top_check）确定。
    抬起段只检查夹爪：物体沿自身占据的空间向上移动，模型中的物体（按刚性夹持计，最低端低于沿口）在起点已与格壁相交。
    s：所放入的放置位（dest.slot_of）；low_ref：物体最低点的参照（见 deliver）。抬起的直线运动不通过时改为直线回到释放位 rel_pose，
    两者都不通过时抛出原异常（夹着物体，由调用方处理）。返回 lower_blocked 事件的内容，另带 "slip"：按“受阻时物体最低端不低于该格沿口
    最低处”估计的物体在两指间向上滑动的距离 m（松开时物体最低点的高度据此修正）。"""
    cal, n, a = svc.calib, svc.calib.table_n[arm], svc.arm(arm)
    p_stop = np.asarray(a.get_pose(), float)
    t_stop = cal.tcp_of(arm, p_stop)
    h_stop = float(cal.height_of(arm, t_stop))
    h_rel = float(cal.height_of(arm, cal.tcp_of(arm, np.asarray(rel_pose, float))))
    h_low = float(cal.height_of(arm, cal.tcp_of(arm, np.asarray(low, float))))
    bottom_stop = h_stop - hang_points(cal, arm, p_stop, low_ref)[1]     # 按刚性夹持计的物体最低点
    rim_lo = float(s.get("rim_lo", s["rim_h"]))
    lift = float(min(LOWER_BLOCK_LIFT, max(h_rel - h_stop, 0.0)))
    info = {"msg": str(err)[:200], "tcp_h_cm": round(h_stop * 100, 1), "low_h_cm": round(h_low * 100, 1), "rel_h_cm": round(h_rel * 100, 1),
            "done": round((h_rel - h_stop) / max(h_rel - h_low, 1e-6), 2), "bottom_cm": round(bottom_stop * 100, 1), "rim_lo_cm": round(rim_lo * 100, 1),
            "lift_cm": round(lift * 100, 1), "slip": max(rim_lo - bottom_stop, 0.0)}
    up = cal.flange_for_R(arm, t_stop + lift * np.asarray(n, float), gg.pose_to_T(p_stop)[:3, :3])
    try:
        move_line(svc, arm, up, speed, holding=True)
    except PathError as e_u:
        info["lift_failed"] = str(e_u)[:200]
        try:
            move_line(svc, arm, rel_pose, speed, holding=True)
        except PathError as e_r:
            info["back_failed"] = str(e_r)[:200]
            svc.rec.event("lower_blocked", **{k: v for k, v in info.items() if k != "slip"}, lifted=False)
            raise err from e_r
    svc.rec.event("lower_blocked", **{k: (round(v * 100, 1) if k == "slip" else v) for k, v in info.items()}, lifted=True)
    return info


def deliver(svc, arm: str, c, R, h_g: float, dest: dict, drop: int = 0, speed=None, obstacles=(), release_w: Optional[float] = None,
            poses=None, qs=None, extent: Optional[float] = None, held=None, slot: int = 0, low=None, below: Optional[float] = None,
            stand: Optional[int] = None, stand_mode: str = "line", hang=None, body=None) -> dict:
    """已夹住物体（TCP 在垂足 c 上方 h_g 处、法兰姿态 R）：竖直抬起到搬运高度 → （中间点）→ 移到放置位落点上方 → 张开到 release_w
    （缺省完全张开）释放。dest / slot / drop：放置目标、放置位序号、该放置位内的第几次落点（见 take）。
    poses：take 已检查过的 [抬起位, 中间点..., 释放位]；缺省按 carry_seq 求。extent：物体最长边（见
    carry_plan）。held：() → bool（grasp_held），抬起之后与释放之前各调用一次，物体已脱落时抛出 GraspLost（不计为放入容器）。
    返回值的 "bottom_h"：松开时物体最低点相对桌面的高度（TCP 高度 − below）；"release_pose"：松开时的法兰位姿。
    low：下放位的法兰位姿（carry_seq 的 "low"，带模型的放置位）：到释放位后保持姿态沿直线竖直下放（motion.move_line，一段连续运动；
    到达释放位后至少等待 settle_wait 再开始下放）再松开，松开后沿直线退回释放位。下放与退回两段的路径检查不计入放置目标本身（物体进入的就是它的格；指尖保持在沿口以上，放得进由选放置位时的
    余量保证；该放置位开口以外的部分仍按沿口高度参与检查，见 dest.slot_walls）。下放段规划或复查不通过时（没有运动）在释放位直接松开
    （事件 lower_rejected）；下放运动中受阻（跟踪偏差超限，lower_blocked）时竖直抬起 LOWER_BLOCK_LIFT 后松开、退回释放位，任务继续
    （lift_blocked；结果的 "lower_blocked" 为其事件内容，"bottom_h" 按物体在两指间的滑动修正）；其他异常（急停、拖动、抬起也不通过）
    向外抛出，夹着物体，由调用方处理。
    below：抬起之后物体在 TCP 下方的长度（立起放入时为半长，见 take）；缺省 h_g。用于搬运高度与搬运、下放的路径检查。
    stand：poses 中立起位的下标（carry_seq 的 "stand"，立起放入）：到抬起位后停下，原地转腕到立起位，再继续。stand_mode："line" 为
    TCP 不动的直线运动（move_line），"joint" 为一段关节运动（checked_move，以规划时的关节解为目标）。
    hang：法兰系中随夹爪转动的悬挂段（carry_seq 的 "hang"，带格的放置位）：给出时抬起之后各段的路径检查按它检查被夹持物体
    （motion.hang_points），"bottom_h" 按它的最低点计；缺省按 TCP 正下方 below 处一点（原做法）。
    body：被夹持物体外形表面的采样点（carry_seq 的 "body"，法兰系、相对 TCP）：给出时上述各段另按外形检查被夹持物体（motion.held_parts）。"""
    cal, n, a = svc.calib, svc.calib.table_n[arm], svc.arm(arm)
    dst.check(dest)
    c = np.asarray(c, float) - cal.height_of(arm, np.asarray(c, float)) * n
    hb = h_g if below is None else float(below)
    low_ref = hb if hang is None else np.asarray(hang, float)   # 松开时物体最低点的参照（悬挂段，或 TCP 正下方 hb）
    chk = low_ref if body is None else {"hang": None if hang is None else np.asarray(hang, float), "body": np.asarray(body, float)}   # 路径检查中的被夹持物体
    carry, _, over = carry_plan(svc, arm, c, hb, dest, drop, obstacles, extent, slot)
    if poses is None:
        cs = carry_seq(svc, arm, c, R, h_g, dest, drop, obstacles, extent=extent, slot=slot)
        if cs["err"]:
            raise RuntimeError(f"[{arm}] 搬运路径：{cs['err']}；物体仍被夹持，机械臂停在抓取位")
        poses, qs = cs["poses"], cs.get("qs")
    motion_phase(svc, "抬起、搬运")
    if stand is None:
        seg = {"lift_carry": _move_through(svc, arm, list(poses), speed, n, carry - 0.005, below=chk, qs=qs, held=held)}
    else:
        t_s = time.time()
        qs_ = list(qs) if qs is not None and len(qs) == len(poses) else [None] * len(poses)
        _move_through(svc, arm, list(poses[:stand]), speed, n, carry - 0.005, below=chk, qs=qs_[:stand])
        if held is not None and not held():
            raise GraspLost("抬起时")
        motion_phase(svc, "立起")
        if stand_mode == "joint":
            checked_move(svc, arm, poses[stand], speed, wait=True, holding=True, below=chk, q_goal=qs_[stand])
        else:
            move_line(svc, arm, poses[stand], speed, holding=True, below=chk)
        if len(poses) > stand + 1:                          # 立起位不是释放位：保持该姿态到释放位
            motion_phase(svc, "搬运")
            _move_through(svc, arm, list(poses[stand + 1:]), speed, n, carry - 0.005, below=chk, qs=qs_[stand + 1:])
        seg = {"lift_carry": time.time() - t_s}
    if held is not None and not held():
        raise GraspLost("搬运途中")
    t_arr = time.time()                                     # 到达释放位（下放前的等待由此起算，见 settle_wait）
    saved = (getattr(svc, "path_obstacles", None), getattr(svc, "path_extra", None))

    skip_ = dst.exempt_names(dest)                          # 放置目标本身与格所属的收纳盒：由 slot_walls 代替

    def without_dest():
        svc.path_obstacles = [o for o in (saved[0] or []) if o["name"] not in skip_] + dst.slot_walls(dest, slot)
        svc.path_extra = [o for o in (saved[1] or []) if o["name"] not in skip_]

    lowered, low_done, blocked = False, None, None
    if low is not None:
        motion_phase(svc, "下放")
        t = time.time()
        try:
            without_dest()
            hang_len = hang_points(cal, arm, np.asarray(a.get_pose(), float), low_ref)[1]
            low_done = move_line(svc, arm, low, speed, holding=True, below=chk, not_before=t_arr + settle_wait(hang_len))
            lowered = True
        except PathError as e_l:                            # 下放前的规划 / 复查没有通过：没有运动，在释放位直接松开
            svc.rec.event("lower_rejected", msg=str(e_l)[:200])
        except Exception as e_b:  # noqa: BLE001
            if not lower_blocked(svc, arm, e_b):
                raise
            blocked = lift_blocked(svc, arm, e_b, low, poses[-1], speed, low_ref, dst.slot_of(dest, slot))     # 抬起之后在该处松开
        finally:
            svc.path_obstacles, svc.path_extra = saved
        seg["lower"] = time.time() - t
    t = time.time()
    motion_phase(svc, "释放")
    p_rel = np.asarray(a.get_pose(), float)
    bottom_h = float(cal.height_of(arm, cal.tcp_of(arm, p_rel))) - hang_points(cal, arm, p_rel, low_ref)[1]     # 松开时物体最低点相对桌面的高度
    if blocked is not None:
        bottom_h += blocked["slip"]                         # 受阻时物体在两指间向上滑动（lift_blocked）
    set_grip(svc, arm, float(a.backend.gripper_max_width_m) if release_w is None else min(float(a.backend.gripper_max_width_m), release_w + 0.01))
    seg["open"] = time.time() - t
    if lowered or blocked is not None:                      # 沿直线竖直退回释放位（夹爪已张开）
        t = time.time()
        try:
            without_dest()
            try:
                move_line(svc, arm, poses[-1], speed)
            except PathError as e_r:
                # 重新规划的直线退回没有下发（没有运动）：沿下放时实际走过的关节路径原路退回（motion.retrace；用户 2026-12-01：能进去
                # 就能出来，这一步不需要人）。原路退回也没有下发时再按直线重试一次（关节读数已重新读取）。下放受阻时没有完整走过的
                # 下放路径，直接按直线重试
                svc.rec.event("raise_failed", msg=f"{type(e_r).__name__}: {e_r}"[:200], retry="retrace" if low_done is not None else "line")
                if low_done is None:
                    move_line(svc, arm, poses[-1], speed)
                else:
                    try:
                        r_back = retrace(svc, arm, low_done, speed)
                        svc.rec.event("raise_retraced", points=r_back["points"], seconds=r_back["seconds"])
                    except PathError as e_b:
                        svc.rec.event("raise_failed", msg=f"{type(e_b).__name__}: {e_b}"[:200], retry="line")
                        move_line(svc, arm, poses[-1], speed)
        except Exception as e_r:  # noqa: BLE001
            # 三次退回都没有下发，或运动中机械臂报故障：夹爪仍在放置位（格）里，此后任何关节运动（回 home、换臂归位）都会带着托盘一起动，
            # 因此不再继续，由 run 按出错中止（不回 home）。
            # 此前只记录 raise_failed 后照常返回：2026-12-01 18:04 实机，眼镜盒放进 4 号格松开后，退回释放位的直线运动因起点 j2 读数
            # 1.7454 rad 超出限位 1.7453 rad 被复查拒绝，随后右臂从格里直接做回 home 的关节运动，夹爪把托盘带起，机械臂状态反馈中断
            svc.rec.event("raise_failed", msg=f"{type(e_r).__name__}: {e_r}"[:200], retry=False)
            raise RetreatBlocked(f"[{arm}] 松开后夹爪没有退出 {dest['name']} 的放置位（{type(e_r).__name__}: {str(e_r)[:160]}）；物体已松开，"
                                 "机械臂保持在当前位置、不回 home：请操作员确认夹爪周围后手动抬起该臂") from e_r
        finally:
            svc.path_obstacles, svc.path_extra = saved
        seg["raise"] = time.time() - t
    svc.last_motion_end = time.time()
    s_ = dst.slot_of(dest, slot)
    return {"released": True, "carry_height": carry, "over": over, "dest": dest["name"], "slot": int(slot), "slot_id": s_.get("id", int(slot)),
            "drop": drop % len(SLOTS), "lowered": lowered, "bottom_h": bottom_h, "release_pose": p_rel.tolist(), "segments_s": seg,
            "lower_blocked": None if blocked is None else {k: v for k, v in blocked.items() if k != "slip"}}


# 放进普通容器（篓子，松开方式 above_rim）后，在后台等待该时长再拍摄该臂的腕部图像（不阻塞后续运动）：结束时头部图像中“没有看到”
# 的物体按它判断是否落进了容器（target.released_into）。2026-12-05 15:41 L0：遥控器竖着落进篓子后被随后放入的水瓶压住，结束时
# 头部图像容器内外都没有看到，左腕录像在松开后约 0.6 s 看得到它在篓子里。0 表示不拍摄
RELEASE_SNAP_S = 0.35

DIFF_CLEAR = 0.08                  # 先易后难：占地之间的最小水平距离不小于该值视为不拥挤 m
DIFF_W_WIDTH, DIFF_W_TALL = 0.5, 0.5   # 难度中夹持宽度比、需侧抓（高度不低于 SIDE_H）的权重；拥挤程度权重为 1
TALL_NEAR = 0.10                   # 直立的高物体（高度初值不低于 SIDE_H、非软物体）与周围物体占地的水平距离小于该值时先抓高物体 m
#                                    （order.py 规则 4）。2026-11-17 水瓶按难度排在最后，右臂先抓紧挨它的卷尺时把它碰倒


def _rect_obs(name: str, t: dict) -> dict:
    fp = t["fp"]
    return {"name": name, "foot": np.asarray(t["foot"], float), "axis": np.asarray(fp["axis"], float),
            "length": float(fp["length"]), "width": float(fp["width"])}


def _rect_dist(a: dict, b: dict, n) -> float:
    """两个占地矩形（_rect_obs）之间的最小水平距离 m（相交为 0），取各自边界上 16 个点到对方的距离的最小值。"""
    best = np.inf
    for p_, q_ in ((a, b), (b, a)):
        ax = _hz(p_["axis"], n)
        pe = np.cross(n, ax)
        for u in np.linspace(-0.5, 0.5, 5):
            for sa, sb in ((u, 0.5), (u, -0.5), (0.5, u), (-0.5, u)):
                pt = p_["foot"] + sa * p_["length"] * ax + sb * p_["width"] * pe
                best = min(best, obs_dist(q_, pt, n))
    return float(best)


def difficulty(svc, arm: str, name: str, t: dict, others: list) -> dict:
    """抓取难度（越大越难）= 拥挤程度 + DIFF_W_WIDTH × 夹持宽度比 + DIFF_W_TALL × 是否需侧抓。
    拥挤程度：占地到其他物体（含容器）占地的最小距离 d，d ≥ DIFF_CLEAR 为 0、d = 0 为 1；夹持宽度比：（短边 + 两侧余量）/ 夹爪量程。
    others：[(名称, make_target 的返回值), ...]。"""
    n = svc.calib.table_n[arm]
    me = _rect_obs(name, t)
    d = min([_rect_dist(me, _rect_obs(k, o), n) for k, o in others] + [1.0])
    crowd = float(np.clip((DIFF_CLEAR - d) / DIFF_CLEAR, 0.0, 1.0))
    max_open = float(svc.arm(arm).backend.gripper_max_width_m)
    wr = float(np.clip((min(t["fp"]["length"], t["fp"]["width"]) + 2 * OPEN_MARGIN) / max_open, 0.0, 1.0))
    tall = 1.0 if float(t["h0"]) >= SIDE_H else 0.0
    return {"score": round(crowd + DIFF_W_WIDTH * wr + DIFF_W_TALL * tall, 3), "clear_cm": round(d * 100, 1), "width_ratio": round(wr, 2),
            "tall": bool(tall)}


def tall_near(svc, arm: str, name: str, T: dict, pending, soft: dict) -> list:
    """pending 中须先于 name 抓取的直立高物体：高度初值 h0 不低于 SIDE_H、不是软物体，且与 name 的占地距离小于 TALL_NEAR。
    name 本身是高物体时返回空列表（高物体之间不互相约束）。T：名称 → 该臂的 make_target 返回值；soft：名称 → 是否软物体。"""
    tall = lambda k: float(T[k]["h0"]) >= SIDE_H and not soft.get(k)  # noqa: E731
    if tall(name):
        return []
    n = svc.calib.table_n[arm]
    me = _rect_obs(name, T[name])
    return [k for k in pending if k != name and tall(k) and _rect_dist(me, _rect_obs(k, T[k]), n) < TALL_NEAR]


def attempt_summary(r: dict) -> dict:
    """一次抓取尝试的结果摘要（失败上下文用）：臂、抓取方式、是否夹到、夹爪闭合宽度与夹持力、是否松开、放入检查。"""
    v = r.get("verify") if isinstance(r.get("verify"), dict) else {}
    out = {"arm": r.get("arm"), "mode": r.get("mode"), "grasped": r.get("grasped"),
           "width_closed_mm": None if r.get("width_closed_m") is None else round(float(r["width_closed_m"]) * 1e3, 1),
           "force_n": None if r.get("force_n") is None else round(float(r["force_n"]), 2),
           "released": r.get("released"), "verify": v.get("state"), "verify_why": v.get("why"),
           "error": None if r.get("error") is None else str(r.get("error"))[:300], "seconds": r.get("seconds")}
    return {k: x for k, x in out.items() if x is not None}


def with_history(failed: list, attempts: list, results: list) -> list:
    """终止失败按物体去重（保留最后一次；之前各次在 internal_attempts 中），并在 details 中附上本次 do 中该物体的全部内部尝试：
    internal_attempts（每次失败的 event_id、臂、类别、失败类型、错误）与 takes（每次抓取尝试的结果摘要，attempt_summary）。
    供调度器（sail/）把同一物体此前的完整失败上下文交给 Agent（2026-11-30 用户要求）；此前同一物体在一次 do 中失败几次就有几条
    终止失败，各条只有各自的错误。"""
    last: dict = {}
    for f in failed:
        last[f.get("name")] = f
    out = []
    for name, f in last.items():
        mine = [a for a in attempts if a.get("name") == name]
        hist = [{"seq": i + 1, "event_id": a.get("event_id"), "arm": a.get("arm"), "kind": a.get("kind"),
                 "failure_type": a.get("failure_type") or sig.classify(a.get("error") or "", a.get("kind", "other"))[0],
                 "error": str(a.get("error") or "")[:300]} for i, a in enumerate(mine)]
        for summary, attempt in zip(hist, mine):
            if attempt.get("details"):
                summary["details"] = dict(attempt["details"])
        takes = [attempt_summary(r) for r in results if r.get("name") == name]
        out.append(dict(f, details=dict(f.get("details") or {}, internal_attempts=hist, takes=takes)))
    return out


def retry_list(fails: dict, done, retried, feasible: dict, enabled: bool = True) -> list:
    """被跳过的物体中此刻值得再试一次的，返回 [(名称, 使用的臂), ...]。每件物体最多重试一次（retried 中的不再考虑）。

    fails：名称 → {"arm": 失败时所用的臂, "kind": 失败类别, "n_done": 失败时已完成的件数[, "deferred": True]}；feasible：名称 → {臂: 是否可达}。
      "plan"（规划或路径检查不通过）：另一条臂可达时换臂重试；否则只在其后有物体被搬走时（相邻物体可能已不在）用原臂重试。
             带 "deferred"（第一次尝试的规划时间 PLAN_FIRST_S 用完，或预先规划判定不可行而没有接近，见 run 的 skip）时，没有其他臂可用也用原臂
             重试，不要求其后有物体被搬走：这两种情形都没有用完整预算按闭环实测规划过。
      "miss"（没有夹到、夹紧后脱落）：用原臂重试。每次接近所用的图像帧与估计不同，高度 / 宽度估计的偶然偏差不会重现
                                    （2026-11-13：积木第一次没有夹到，重试时夹到）。
      其他（识别、跟踪初始化等）：只在其后有物体被搬走时用原臂重试。enabled=False（RecoveryPolicy.retry_later 关闭）时不重试。"""
    if not enabled:
        return []
    out = []
    for name, f in fails.items():
        if name in retried or name in done:
            continue
        other = [a for a, ok in (feasible.get(name) or {}).items() if ok and a != f["arm"]]
        if f["kind"] == "plan" and other:
            out.append((name, other[0]))
        elif f["kind"] == "miss" or f.get("deferred") or len(done) > f["n_done"]:
            out.append((name, f["arm"]))
    return out


def blockers_in(msg: str, name: str, names) -> list:
    """规划 / 路径检查失败的信息中挡住 name 的相邻物体：names 中在信息里以“经过 <名称>（”（路径上，motion.path_metrics）或
    “进入 <名称>（”（抓取位，poses._top_options）出现者。容器等不在 names 中的物体不计入。"""
    import re
    return [k for k in names if k != name and re.search(rf"(经过|进入) {re.escape(k)}（", msg or "")]


def unblocked(blocked: dict, removed: str, done, pending, unlocked: set) -> list:
    """removed 刚被搬走后应立即重新排队的物体：此前因 removed 挡住而失败（blocked：名称 → 挡住它的物体）、尚未完成、不在待处理队列中，
    且 (物体, removed) 没有解除过（unlocked，原地更新）。每个阻挡物的搬走对同一物体只解除一次，重试次数受物体数限制。"""
    out = []
    for f, bs in blocked.items():
        if removed in bs and f not in done and f not in pending and (f, removed) not in unlocked:
            unlocked.add((f, removed))
            out.append(f)
    return out


# 容器是否被移动，按头部掩码判定，但不要求与缓存重合：容器里放入的物体会挡住容器的一部分，可见部分只减少、不会超出原来的轮廓。
# 2026-11-17 篓子放入毛绒玩具后，头部掩码面积降到之前的 0.49、重合度 0.48（原判据为重合度 ≥ 0.9），被判为移动；重新观察时头部预测
# 只有前半个篓子，与腕部图像中完整的篓子对不上，任务中止。2026-11-16~17 的 25 对相邻运行中这种情况出现 4 次（面积 0.35~0.49）。
BOX_IN = 0.97                      # 现在的掩码落在缓存掩码（外扩 BOX_IN_PAD）内的比例下限。上述 25 对：未移动的 ≥ 0.999，移动过的 ≤ 0.86
BOX_IN_PAD = 4                     # px：分割边界的抖动
BOX_MOVE = 0.02                    # m：前下沿在桌面上的位移中位数上限（释放位置按容器中心，2 cm 的偏差不影响放入）
BOX_EDGE_MIN = 0.5                 # 两个掩码都有前下沿的列数占缓存掩码的比例下限；不足时无法比较，视为已移动
BOX_XFER = 0.015                   # 由另一条臂的估计换算时，容器长、宽各加的余量 m（两次头部外参误差的叠加）
BOX_FILE = "box_cache.npz"         # 缓存文件名（svc.state_dir 下）：服务重启后沿用。2026-11-17 重启服务后缓存丢失，只能重新观察


def _bottom_edge(mask: np.ndarray) -> np.ndarray:
    """每列最低的掩码像素的行号（没有掩码的列为 -1）。"""
    ys, xs = np.nonzero(mask)
    b = np.full(mask.shape[1], -1)
    np.maximum.at(b, xs, ys)
    return b


def box_unmoved(cal, ref, mask) -> tuple:
    """容器相对缓存掩码 ref 是否未被移动：返回 (结论, 依据)。两项都满足才判为未移动：
    1. 现在的掩码落在 ref（外扩 BOX_IN_PAD px）内的比例 ≥ BOX_IN：移动后会出现 ref 轮廓之外的像素；
    2. 前下沿（每列最低的像素：离头部相机最近，容器内的物体挡不到）在桌面上的位移中位数 ≤ BOX_MOVE：容器向 ref 轮廓内侧移动时，
       可见部分仍在 ref 内，第 1 项发现不了。"""
    import cv2

    ref, cur = np.asarray(ref, bool), np.asarray(mask, bool)
    if not ref.any() or not cur.any() or ref.shape != cur.shape:
        return False, {"inside": None, "edge_cover": None, "edge_shift_cm": None}
    k = 2 * BOX_IN_PAD + 1
    refd = cv2.dilate(ref.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    inside = float((refd & cur).sum()) / float(cur.sum())
    br, bc = _bottom_edge(ref), _bottom_edge(cur)
    cols = np.nonzero((br >= 0) & (bc >= 0))[0]
    cover = len(cols) / max(int((br >= 0).sum()), 1)
    shift = None
    if cover >= BOX_EDGE_MIN:
        sel = cols[np.linspace(0, len(cols) - 1, min(len(cols), 40)).astype(int)]
        arm = gg.ARMS[0]
        h, w = ref.shape
        shift = float(np.median([np.linalg.norm(cal.head_point(arm, [float(u), float(br[u])], 0.0, img_size=(w, h)) -
                                                cal.head_point(arm, [float(u), float(bc[u])], 0.0, img_size=(w, h))) for u in sel]))
    ok = inside >= BOX_IN and shift is not None and shift <= BOX_MOVE
    return ok, {"inside": round(inside, 3), "edge_cover": round(cover, 2), "edge_shift_cm": None if shift is None else round(shift * 100, 1)}


def _box_path(svc):
    d = getattr(svc, "state_dir", None)
    from pathlib import Path

    return None if d is None else Path(d) / BOX_FILE


def _calib_id(cal) -> str:
    """标定文件内容与 TCP 的摘要：标定或 TCP 变了，各臂基座系中的容器估计不再适用。"""
    import hashlib
    import json
    from pathlib import Path

    h = hashlib.sha1(Path(cal.path).read_bytes())
    h.update(json.dumps({a: [round(float(x), 6) for x in cal.tcp[a]] for a in sorted(cal.tcp)}).encode())
    return h.hexdigest()[:16]


BOX_CACHE_MAX = 8                  # 缓存的容器个数上限（最近写入的在前，超出时丢弃最早写入的）


def _box_cache(svc) -> list:
    """容器估计的缓存：[{"mask": 观察容器时的头部掩码, "est": {臂: 该臂基座系中的估计}}, ...]，每个容器一项，最近写入的在前。
    内存中没有时读取 svc.state_dir 下的 BOX_FILE（标定或 TCP 不同时不用；只含一个容器的旧格式按一项读取）；读取失败只记录警告。"""
    if getattr(svc, "_box_cache", None) is not None or getattr(svc, "_box_cache_loaded", False):
        return svc._box_cache
    svc._box_cache_loaded = True
    svc._box_cache = []
    path = _box_path(svc)
    if path is None or not path.exists():
        return svc._box_cache
    import json
    import logging

    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            masks = [np.asarray(z["mask"], bool)] if "mask" in z.files else [np.asarray(m, bool) for m in z["masks"]]
        if meta.get("calib") != _calib_id(svc.calib):
            logging.getLogger("rb_server").info("容器缓存 %s 的标定与当前不同，不使用", path)
            return svc._box_cache
        ests = [meta["est"]] if "est" in meta else [e["est"] for e in meta["entries"]]
        svc._box_cache = [{"mask": m, "est": {a: dict(e, centre=np.asarray(e["centre"], float), axis=np.asarray(e["axis"], float))
                                              for a, e in est.items()}} for m, est in zip(masks, ests)]
    except Exception as e:  # noqa: BLE001
        logging.getLogger("rb_server").warning("读取容器缓存 %s 失败：%s", path, e)
    return svc._box_cache


def _box_entry(svc, mask) -> tuple:
    """缓存中与现在的头部掩码相符（box_unmoved）的一项及其依据。都不相符时返回 (None, 现在的掩码落在其内比例最高的那一项的依据)；
    缓存为空时返回 (None, None)。"""
    best = None
    for e in _box_cache(svc):
        ok, info = box_unmoved(svc.calib, e["mask"], mask)
        if ok:
            return e, info
        if best is None or (info["inside"] or 0.0) > (best["inside"] or 0.0):
            best = info
    return None, best


def _box_save(svc) -> None:
    path = _box_path(svc)
    if path is None:
        return
    import json
    import logging
    import os

    c = svc._box_cache
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"calib": _calib_id(svc.calib), "saved": time.time(), "entries": [{"est": e["est"]} for e in c]}
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, masks=np.stack([np.asarray(e["mask"], bool) for e in c]),
                            meta=np.array(json.dumps(meta, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))))
        os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001
        logging.getLogger("rb_server").warning("保存容器缓存 %s 失败：%s", path, e)


def box_reference(svc, mask) -> tuple:
    """现在的容器头部掩码与缓存相符（box_unmoved）时返回 (缓存中观察容器时的掩码, 依据)，否则 (None, 依据)。容器未被移动时，
    容器的几何（排序时作为相邻物体、refresh 中判断物体已在容器内）按观察时的完整掩码，不按现在被内容物挡住的可见部分。"""
    e, info = _box_entry(svc, mask)
    return (None if e is None else e["mask"]), info


def box_cached(svc, arm: str, mask) -> Optional[dict]:
    """头部掩码与缓存相符（box_unmoved）时返回该臂的容器估计；只有另一条臂的估计时经两臂基座之间的变换（Calib.to_arm）换算，
    长、宽各加 BOX_XFER。没有可用的缓存时返回 None。"""
    c, info = _box_entry(svc, mask)
    if c is None:
        return None
    if arm in c["est"]:
        return dict(c["est"][arm], cached="same_arm", check=info)
    src, e = next(iter(c["est"].items()))
    cal, n = svc.calib, svc.calib.table_n[arm]
    P = cal.to_arm(src, arm, [np.asarray(e["centre"], float), np.asarray(e["centre"], float) + np.asarray(e["axis"], float)])
    centre = P[0] - cal.height_of(arm, P[0]) * n
    return dict(e, centre=centre, axis=_hz(P[1] - P[0], n), length=float(e["length"]) + BOX_XFER, width=float(e["width"]) + BOX_XFER,
                cached=f"from_{src}", check=info)


def box_cache_put(svc, arm: str, mask, est: dict):
    """记录 arm 观察容器得到的估计并写入缓存文件。缓存中有一项的掩码与 mask 相符（容器未被移动）时只补上该臂的估计、保留原掩码；
    否则以 mask 与该估计新增一项（放在最前；超过 BOX_CACHE_MAX 项时丢弃最早写入的）。被移动过的容器原来的那一项不再与任何掩码
    相符，随新项的加入逐步被丢弃。"""
    c, _ = _box_entry(svc, mask)
    if c is not None:
        c["est"][arm] = est
    else:
        cache = _box_cache(svc)
        cache.insert(0, {"mask": np.asarray(mask, bool), "est": {arm: est}})
        del cache[BOX_CACHE_MAX:]
    _box_save(svc)


def clear(svc, objects: list, container: dict, before=(), speed=None, execute: bool = False, instruction: Optional[str] = None) -> dict:
    """把 objects 放进 container（整理桌面）：run 的一种任务序列，每件物体一项“放进 container”。参数与返回值见 run。"""
    return run(svc, list(objects) + [container], [{"pick": o["name"], "place_in": container["name"]} for o in objects], before, speed,
               execute, instruction, kind="clear")


OBSTACLE_MIN_LARGEST = 0.9         # 障碍物按大件规则（容器的面积上限）分割时，掩码最大连通域占比的下限（implausible_obstacle_mask）
OBSTACLE_MIN_SOLIDITY = 0.6        # 同上：面积 / 凸包面积的下限


def implausible_obstacle_mask(m: np.ndarray) -> Optional[str]:
    """障碍物按大件规则（托盘、箱子：面积上限为图像的 30%）由点提示分割的掩码不像一件物体时返回原因，否则 None。判据：碎成多块（最大连通域
    占比低于 OBSTACLE_MIN_LARGEST）、或很不规则（实心度低于 OBSTACLE_MIN_SOLIDITY）且触及图像边缘。真实的大件障碍物是一整块、轮廓规则。
    2026-12-01 22:57 new_4090 实机：遥控器被移走后，point 落在桌布上，点提示分到整片桌布（32 万 px、178 个连通块、实心度 0.39、触及边缘），
    被登记为 121 × 48 cm 的障碍物。"""
    if not m.any():
        return "掩码为空"
    sh = shadow._mask_shape(m)
    if sh["largest"] < OBSTACLE_MIN_LARGEST:
        return f"碎成 {sh['components']} 块，最大一块只占 {sh['largest']:.2f}"
    if sh["solidity"] < OBSTACLE_MIN_SOLIDITY and sh["touches_border"]:
        return f"实心度 {sh['solidity']:.2f}（低于 {OBSTACLE_MIN_SOLIDITY}）且触及图像边缘"
    return None


OBST_REUSE_PX = 30                 # 沿用障碍物上一次登记的掩码时：头部图像灰度（5 × 5 高斯平滑后）相差超过该值的像素视为变化（obstacle_reuse）
OBST_REUSE_FRAC = 0.05             # 同上：掩码范围内变化像素的比例上限。2026-12-04 18:30 实机快照：静止区域 0.000，被机械臂遮挡的眼镜盒区域 0.20


def _gray(img) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(np.asarray(img)[..., :3]), cv2.COLOR_RGB2GRAY), (5, 5), 0)


def obstacle_cache_put(svc, name: str, point, mask, img, sid: str) -> None:
    """记录 name 本次登记所用的头部掩码及其范围内的头部图像（灰度），供之后分割失败时沿用（obstacle_reuse）。只在本次服务运行期间有效。"""
    m = np.asarray(mask) > 0
    if not m.any():
        return
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    cache = getattr(svc, "_obstacle_reg", None)
    if cache is None:
        cache = svc._obstacle_reg = {}
    cache[name] = {"point": [float(v) for v in point], "mask": np.asarray(mask).copy(), "box": (y0, y1, x0, x1),
                   "gray": _gray(img)[y0:y1, x0:x1].copy(), "sid": sid, "t": time.time()}


def obstacle_reuse(svc, name: str, point, img) -> tuple:
    """只作障碍物登记的物体本次分割失败时，可否沿用之前登记的掩码：返回 (掩码或 None, 说明)。条件：本次服务运行中登记过、plan 的 point
    与当时相同、掩码范围内的头部图像没有变化（灰度相差超过 OBST_REUSE_PX 的像素不超过 OBST_REUSE_FRAC）。物体被移动、被机械臂遮挡时
    图像有变化，不沿用。2026-12-04 11:28 new_4090：红色撮箕（只作障碍物）第 1 次登记成功，之后两次点提示碎成 80 块，整个 do 被拒绝；
    恢复 Agent 把它读成自己物体的 point 有误，两次重试都没有执行。"""
    c = (getattr(svc, "_obstacle_reg", None) or {}).get(name)
    if c is None:
        return None, "本次服务运行中没有登记过"
    if [float(v) for v in point] != c["point"]:
        return None, f"point 与上一次登记（{c['sid']}）时不同"
    if np.asarray(img).shape[:2] != np.asarray(c["mask"]).shape[:2]:
        return None, "头部图像尺寸不同"
    y0, y1, x0, x1 = c["box"]
    m = np.asarray(c["mask"])[y0:y1, x0:x1] > 0
    d = np.abs(_gray(img)[y0:y1, x0:x1].astype(np.int16) - c["gray"].astype(np.int16))[m]
    frac = float((d > OBST_REUSE_PX).mean()) if d.size else 1.0
    if frac > OBST_REUSE_FRAC:
        return None, f"该范围内的头部图像与上一次登记（{c['sid']}）时相比有 {frac:.0%} 的像素变化（物体被移动或被遮挡）"
    return c["mask"], f"沿用 {c['sid']} 的登记（掩码范围内图像变化 {frac:.1%}）"


DEST_HEAD_IOU_MIN = 0.5            # 带模型容器的位姿只来自头部图像时，头部掩码与模型外形投影的重合度下限（dest_untrusted）。
#                                    new_4090 2026-12-01 ~ 12-04 共 83 次位姿估计（不含沿用缓存）：有腕部对齐的 80 次重合度 0.71 ~ 0.99
#                                    （中位 0.97）；只来自头部图像的 3 次位姿都是错的：12-01 12:37 点提示只分到托盘的一部分（0.26），
#                                    12-04 11:48、11:51 point 落在桌布上、点提示分到桌布（0.17、0.30）


def dest_untrusted(est: dict, how: Optional[str], mask) -> Optional[str]:
    """带模型的放置目标的位姿 est（{臂: dest_pose.estimate / reconcile 的结果}）不可信时返回原因，可信时返回 None。不可信时不登记该容器
    （locate_models 抛出 RegisterError，do 在 resolve 阶段被拒绝，机械臂不运动）。
    有一条臂经腕部对齐（source 为 "wrist"）即可信：对齐在头部给出的初值附近搜索，边线对上才采用。两条臂都只来自头部图像时，以下任一项
    成立即不可信：重合度（两臂中较大者）低于 DEST_HEAD_IOU_MIN；头部掩码 mask 来自点提示（how 为 "point"）且疑似背景（shadow.background）。
    背景判据只用于点提示的掩码：文本提示分到的托盘被其中的物体遮挡时也会碎成几块（2026-12-01 23:15：5 块、最大一块 57%，腕部对齐正确）。
    2026-12-04 11:48 new_4090 实机：point 落在托盘左壁外的桌布上，点提示分到桌布（68 块），两条臂的腕部对齐都未采用，重合度 0.17 的位姿
    被采用，6 号格算到托盘左前方的桌面上，水瓶放在桌布上、登记为已放进 6 号格。"""
    if any(e.get("source") == "wrist" for e in est.values()):
        return None
    why = []
    iou = max(float(e["iou"]) for e in est.values())
    if iou < DEST_HEAD_IOU_MIN:
        why.append(f"头部掩码与模型外形投影的重合度 {iou:.2f}，低于 {DEST_HEAD_IOU_MIN}")
    if how == "point":
        bg, sh = shadow.background(mask)
        if bg:
            why.append(f"头部掩码来自点提示（文本短语没有分割到实例）且疑似背景：{shadow.background_text(sh)}")
    if not why:
        return None
    wr = "；".join(e["warning"] for e in est.values() if e.get("warning"))
    return "；".join(why) + f"；两条臂的腕部对齐都未采用（{wr}）"


def run(svc, objects: list, tasks: list, before=(), speed=None, execute=False, instruction: Optional[str] = None,
        kind: str = "do", t_request: Optional[float] = None) -> dict:
    """执行任务序列 tasks：[{"pick": 物体名称, "place_in": 容器名称}, ...]，每项把一件物体放进一个容器，各项的容器可以不同。
    execute：False 只规划；True 执行；"if_clean" 规划后没有须先处理的问题（结果的 "holds" 为空，见 hold_reasons）时接着执行，否则不运动、
    按只规划的结果返回并带 "held": True（同一次调用完成规划与执行，不把准备阶段再算一遍：2026-11-24 实机 5~7 件时准备阶段 13~16 s）。
    t_request：收到请求的时刻（epoch 秒；rb_server 的 do 给出，缺省为调用时刻）。返回值的 "timing" 为各阶段时间戳（t_* 为 epoch 秒，
    *_s 为耗时 s）：t_request、t_run、prep_s（准备阶段各子阶段的主线程耗时：register 拍摄与头部分割登记、target 目标描述、
    reach 可达性预检与 confirm_arms、rank 排序与结果汇总、checks 等待影子检查、decide 选格分配、conflicts 冲突预测；total 为合计）、
    checks（影子检查的方式 parallel / inline / late 与起止时刻）、t_prep_end；执行时另有 t_start_run（新建任务记录）、t_first_motion
    （任务中第一次下发运动）与 objects（每次 take：t_take、t_plan 开始规划接近、t_motion 第一个运动目标下发、t_pregrasp 到达预抓取位、
    plan_s 预抓取位的规划耗时、t_descend 开始下探、t_release 松开、t_end）；t_end 为返回时刻。同样写入任务记录的事件 timing 与结束结果。
    objects 为任务涉及的全部物体（被搬运的物体与容器），以及不参与任务、只作为障碍物登记的物体（没有出现在 tasks 中的；
    按任务开始时的头部图像登记，之后不重新定位）。kind：任务记录中的任务类别（"do" / "clear"）。
    容器带 "model"（dest_model.py 的模型名称）时是带格位的放置目标：位姿由图像估计，每件物体放进一个放得进的空格（任务的 "slot" 为
    指定的格 id，可缺省），到格的正上方后竖直下放再松开，见 take 与 docs/p2_tray_plan.md。
    被搬运的物体：[{"name", "point", "height_cm", "text"}]（可选 force_n、grasp、pinch_width_cm、pinch_depth_cm、
    soft：软物体，作为相邻物体时手指可以压在其上，作为目标且宽于夹爪量程时改为捏取一部分；grasp_part：抓取部位的英文名词（字符串，或按顺序尝试的列表），
    例如 "handle" / ["handle", "grip"]：粗细不均的物体（螺丝刀的柄与杆）按该部位的中点接近，见 target.part_mask_src），容器：{"name", "point", "height_cm", "text"}，
    point 为头部图像上的像素；text 可选，为分割用的英文短语（字符串或按顺序尝试的列表），头部掩码文本优先、退回点提示。before：[[先, 后], ...]。两条臂须在 home（头部图像只在开始时拍一次）。

    登记（头部掩码、占地、高度上界）→ 粗预检并选臂 → 排序（order.py；每完成一件按剩余物体重新排序：周围的直立高物体先抓
    （tall_near）、同一条臂的物体做完再换臂、臂内先易后难）→
    换臂与每轮重试之前两臂都在 home，重新拍摄头部图像并更新未完成物体的目标描述（refresh：被碰动的物体按新位置、新形状处理）→
    每件开始搬运时在后台规划下一件的接近路径（start_pre / plan_next，起点为本件释放位，不可行时为 home），释放后直接采用 →
    逐件：该臂第一次使用时取得容器的估计（头部掩码与
    缓存相符时沿用缓存，见 box_cached；否则观察容器），然后闭环接近、抓取、越过走廊内的物体搬到容器上方释放，
    接着从容器上方直接去下一件 → 换臂或结束时归位。各件的运动过程由 MotionRecorder 记录。
    没有夹持物体时的失败（接近、规划、没夹到、夹紧后脱落）跳过该件并继续。规划失败的信息中点名的相邻物体（blockers_in）记为
    该件的阻挡物：排序时阻挡物在前（order.py 规则 4），阻挡物被搬走后该件立即重新排队（unblocked），物体紧挨在一起时逐个解开。
    其余被跳过者在其余物体处理完之后按失败类别再试一次（retry_list：没夹到的用原臂重试，并换用上一次以外的抓取姿态；
    规划失败的换另一条可达的臂；其余在其后有物体被搬走时重试）。
    夹持物体时搬运出错先放回原处；放回也失败才停止（机械臂停在当前位置）。返回已完成各件的结果与失败原因。不带 execute 时只返回计划。
    """
    import order as od

    t0 = time.time()
    # 阶段时间戳（返回值与任务记录的 timing，见上）：与模型侧的时间按 epoch 秒拼接。只记录，不影响行为
    timing: dict = {"t_request": round(float(t0 if t_request is None else t_request), 3), "t_run": round(t0, 3), "prep_s": {}}
    t_lap = [t0]

    def lap(key: str) -> None:
        """准备阶段的子阶段 key 到此结束：prep_s[key] 记自上一个子阶段结束以来的主线程耗时（各子阶段首尾相接）。"""
        now_ = time.time()
        timing["prep_s"][key] = round(now_ - t_lap[0], 3)
        t_lap[0] = now_

    stale = getattr(svc, "_shadow_bg", None)
    if stale is not None:                                   # 上一次调用在取回影子检查结果之前抛出异常时留下的后台线程：先等它结束，
        stale.join()                                        # 其分割请求不与本次的登记交叠（见下方 shadow_bg）
        svc._shadow_bg = None
    # 带模型的物体（托盘）：模型登记的分割短语接在 plan 的 text 之后（dest_model.seg_text）。复制该物体的字典，不改调用方的 plan
    objects = [dict(o, text=dest_model.seg_text(dest_model.load(o["model"]), o.get("text"))) if o.get("model") else o for o in objects]
    by_name = {o["name"]: o for o in objects}
    if len(by_name) != len(objects):
        raise ValueError("objects 中有重复的 name")
    dest_of: dict = {}                                      # 被搬运的物体 → 它要放进的容器
    for t_ in tasks:
        if t_.get("pick") not in by_name or t_.get("place_in") not in by_name:
            raise ValueError(f"任务 {t_} 引用了 objects 中没有的名称")
        if t_["pick"] in dest_of:
            raise ValueError(f"物体 {t_['pick']!r} 出现在多项任务中")
        dest_of[t_["pick"]] = t_["place_in"]
    both = sorted(set(dest_of) & set(dest_of.values()))
    if both:
        raise ValueError(f"{both} 既被搬运又作为放置目标，尚未实现")
    containers = [by_name[c] for c in dict.fromkeys(dest_of.values())]
    # 没有模型的收纳盒中的格（part_of，dest.cavity）：任务的目标格，以及 plan 中列出、不是本次目标的格（其中已有物体，见 inside）。
    # 格都测量开口，但不单独登记为障碍物：它们已包含在所属收纳盒的占地里；按头部图像粗定位单独登记时范围偏移、偏大
    # （2026-11-18 前圆筒登记为 12 × 12 cm，盖住了相邻的后圆筒，遥控器的下放两次被拒绝）
    cav_objs = [o for o in objects if o.get("part_of")]
    parent_of = {o["name"]: o["part_of"] for o in cav_objs}         # 格 → 所属的收纳盒
    parent_names = list(dict.fromkeys(parent_of.values()))
    for c, p_ in parent_of.items():
        if c in dest_of or p_ not in by_name or p_ in dest_of or p_ in dest_of.values() or by_name[p_].get("part_of"):
            raise ValueError(f"格 {c} 的 part_of {p_!r} 须是 objects 中不参与任务的物体（收纳盒本身），格本身不能被搬运")
    idle_cavs = [o for o in cav_objs if o["name"] not in dest_of.values()]
    # 已在格里的物体（inside：以前放进去的）：不搬运，该格视为已占用。inside 为没有模型的格（带 part_of）时按该格测得的开口登记
    # （dest.held_obstacle）；为带模型的托盘（带 model）时由程序按 point 判断它在哪个格（dest.slot_by_points），按该格的开口登记。
    # inside 为普通容器（篓子：task_plan.is_plain_container，且不是格所属的收纳盒）时不单独登记、不限件数，高出沿口的部分并入容器的
    # 高度（plain_up）。2026-12-05 15:43 L0：篓子里已有三件物体，此前没有合法写法，模型自造一个格后被“一个格只放一件”拒绝
    inside_objs = [o for o in objects if o.get("inside")]
    for o in inside_objs:
        tgt = by_name.get(o["inside"]) or {}
        plain = bool(tgt) and task_plan.is_plain_container(tgt) and o["inside"] not in parent_names and o["inside"] not in dest_of
        if not (o["inside"] in parent_of or tgt.get("model") or plain) or o["name"] in dest_of or o["name"] in dest_of.values() \
                or o.get("part_of") or o.get("model"):
            raise ValueError(f"{o['name']} 的 inside {o['inside']!r} 须是 objects 中的一个格（带 part_of）、带模型的托盘（带 model）或普通容器，"
                             "且该物体不参与任务")
    plain_in = {o["name"]: o["inside"] for o in inside_objs if o["inside"] not in parent_of and not (by_name.get(o["inside"]) or {}).get("model")}
    plain_up: dict = {}                                     # 普通容器 → 其中物体高出沿口的上限 m（并入容器的高度）
    for k_, c_ in plain_in.items():
        plain_up[c_] = max(plain_up.get(c_, 0.0), float(by_name[k_]["height_cm"][1]) / 100.0)
    # 没有出现在任何任务中的其余物体：不搬运，只作为障碍物登记（规划与路径检查时与其余物体一样避让）
    extras = [o for o in objects if o["name"] not in dest_of and o["name"] not in dest_of.values() and not o.get("part_of") and not o.get("inside")]
    # 不是本次放置目标、但里面有物体高出沿口的普通容器：作为障碍物登记时高度上界加上高出的部分（作为目标时见 container_box）
    extras = [dict(o, height_cm=[float(o["height_cm"][0]), float(o["height_cm"][1]) + 100.0 * plain_up[o["name"]]])
              if plain_up.get(o["name"], 0.0) > 0 and o.get("height_cm") else o for o in extras]
    objects = [by_name[k] for k in dest_of]                 # 以下 objects 只指被搬运的物体（顺序为模型给出的任务顺序）
    sid = svc.cmd_snap()["snap_id"]
    arms = list(gg.ARMS)
    lim = svc.lim
    src, reg_errs = {}, []
    hdiag: dict = {}                                        # 各物体头部掩码的来源说明（影子检查用：文本提示为什么没有合格的实例），不影响登记

    def rim_lo(o: dict) -> Optional[float]:
        """格（part_of）的沿口高度下限 m（头部掩码选开口本身、不选含外壁的整段收纳盒，见 target._head_mask_src）；其余物体为 None。"""
        return 0.01 * float((o.get("height_cm") or CAVITY_H_CM)[0]) if o.get("part_of") else None

    # 格（part_of）按普通物体的规则分割：只取包含 point 的掩码；按容器的规则在四周找面积最大者会分到整个收纳盒。另按 rim_lo
    # 排除含外壁的掩码（点提示有时分到格所在的整段收纳盒）
    all_pts = {o_["name"]: o_["point"] for o_ in objects + containers + extras + idle_cavs if o_.get("point") is not None}
    moved_at_register: dict = {}                            # 登记时按文本提示在 point 附近找到的被移动物体 → 新的头部图像像素点
    reg_notes: list = []                                    # 登记阶段的事件（任务记录在开始执行时才新建，届时写入）
    for o, largest in [(o, False) for o in objects] + [(c_, not c_.get("part_of")) for c_ in containers] + [(o, False) for o in extras + idle_cavs]:
        movable = (o in objects or o in extras) and not o.get("part_of")
        try:
            src[o["name"]] = _head_mask_src(svc, sid, o["point"], largest=largest, text=o.get("text"), diag=hdiag.setdefault(o["name"], {}),
                                            rim_lo=rim_lo(o), near=movable,
                                            others=[p_ for k_, p_ in all_pts.items() if k_ != o["name"]] if movable else ())
            if src[o["name"]][1].startswith("text_near:"):
                # 物体被移动（plan 的 point 已过时）：按文本提示在附近找到的实例登记，point 改为该实例内离其中心最近的像素，随结果返回
                # （"relocated"，sail 据此更新 plan 与给 Agent 的 point）
                m_n = np.asarray(src[o["name"]][0]) > 0
                ys_, xs_ = np.nonzero(m_n)
                j_ = int(np.argmin((xs_ - xs_.mean()) ** 2 + (ys_ - ys_.mean()) ** 2))
                new_pt = [round(float(xs_[j_]), 1), round(float(ys_[j_]), 1)]
                reg_notes.append(("point_relocated", {"name": o["name"], "old": list(o["point"]), "new": new_pt, "how": src[o["name"]][1],
                                                      "dist_px": (hdiag.get(o["name"]) or {}).get("near", {}).get("dist_px")}))
                o["point"] = new_pt
                moved_at_register[o["name"]] = new_pt
        except RuntimeError as e_:                          # 该物体的 point / text 在头部图像中没有分割到物体：收齐后一起报告
            if o in extras:                                 # 障碍物可以是大件（托盘、箱子），超过普通物体的面积上限：按容器的规则再试
                try:
                    m_l, src_l = _head_mask_src(svc, sid, o["point"], largest=True, text=o.get("text"), diag=hdiag[o["name"]])
                    why_l = implausible_obstacle_mask(np.asarray(m_l) > 0) if src_l == "point" else None
                    if why_l is None:
                        src[o["name"]] = (m_l, src_l)
                        continue
                    reg_notes.append(("obstacle_mask_rejected", {"name": o["name"], "point": list(o["point"]), "why": why_l}))
                    e_ = RuntimeError(f"头部图像 {sid} 的 point {list(o['point'])} 处按大件分割的结果不像一件物体（{why_l}），不登记")
                except RuntimeError:
                    pass
                m_c, why_c = obstacle_reuse(svc, o["name"], o["point"], svc.snap_image(sid, "head"))
                if m_c is not None:
                    src[o["name"]] = (m_c, "cached")
                    reg_notes.append(("obstacle_mask_reused", {"name": o["name"], "point": list(o["point"]), "error": str(e_)[:200], "how": why_c}))
                    continue
                e_ = RuntimeError(f"{e_}。该物体不在本次任务中、只作障碍物登记，须修正它的 point（{why_c}，不能沿用之前的登记）")
            reg_errs.append(f"{o['name']}：{e_}")
    if reg_errs:
        raise RegisterError(reg_errs)
    img_reg = svc.snap_image(sid, "head")
    for o in objects + extras:                              # 本次登记成功的物体：之后只作障碍物、分割失败时可沿用（obstacle_reuse）
        if o["name"] in src and src[o["name"]][1] != "cached" and o.get("point") is not None:
            obstacle_cache_put(svc, o["name"], o["point"], src[o["name"]][0], img_reg, sid)
    masks = {k: v[0] for k, v in src.items()}
    box_ref, box_check = {}, {}
    for c_ in containers:
        box_ref[c_["name"]], box_check[c_["name"]] = box_reference(svc, masks[c_["name"]])
        if box_ref[c_["name"]] is not None:                 # 容器未被移动：按观察容器时的完整掩码（现在的可见部分被内容物挡住）
            masks[c_["name"]] = box_ref[c_["name"]]
    # 带模型的放置目标（容器的 "model" 字段，见 dest_model.py）：两臂在 home 时由头部掩码与各臂的腕部图像估计它在各臂基座系中的
    # 位姿（dest_pose.estimate），生成每个格一个放置位的 dest。头部掩码与上一次估计时相符（box_unmoved）时沿用上一次的位姿
    # 不是本次放置目标、但里面有物体（inside）的带模型托盘同样估计位姿：其中的物体按格登记
    models = {c_["name"]: dest_model.load(c_["model"]) for c_ in containers + [by_name[k] for k in dict.fromkeys(o["inside"] for o in inside_objs)
                                                                               if by_name[k] not in containers] if c_.get("model")}
    hints = {t_["pick"]: t_.get("slot") for t_ in tasks}    # 模型或用户指定的放置位 id
    # 放进带模型托盘时的硬约束：allow 物体 → 允许的格号集合；must_up 必须立起放入的物体；no_up 不得立起的物体（按桌面上的姿态放入）。
    # 来源：plan 任务的 slots / upright，没有写的项按托盘模型的放置规则（dest_model 的 place_rules，按物体的 name / text 匹配）。
    # 不满足时不放入，不改用别的格或放入方式。
    # 2026-11-30 用户要求：遥控器、眼镜盒立起放进 tray7 中间的四个格，不进纸巾包的 2 号格与瓶子的 5 号圆格（当晚眼镜盒被平放进 2 号格）。
    # 2026-12-01 用户要求：纸巾包不得立起（当天头部占地按偏低的 plan 高度腐蚀后偏大，平放判为放不进 2 号格，纸巾包被立起放入、高出沿口）
    allow, must_up, no_up, place_rules = {}, set(), set(), {}
    for t_ in tasks:
        c_ = t_.get("place_in")
        if c_ not in models:
            continue
        rule = dest_model.place_rule(models[c_], t_["pick"], by_name[t_["pick"]].get("text")) or {}
        sl_ = t_["slots"] if t_.get("slots") is not None else rule.get("slots")
        up_ = t_["upright"] if t_.get("upright") is not None else rule.get("upright")      # True 必须立起 / False 不得立起 / None 不限
        if up_ is True and by_name[t_["pick"]].get("round"):
            # 圆形物体（瓶、罐）按桌面上的姿态放入，“立起”（扁长物体转成长边竖直）不适用。2026-12-01 20:17 实机：恢复 Agent 给直立的水瓶
            # 写了 "upright": true，只在立起放入的格中选，没有放得进的空放置位，两次调用都没有抓取（6 号圆格按原姿态放得进）
            place_rules.setdefault(t_["pick"], {"slots": None, "upright": None, "source": "plan"})["upright_ignored"] = "圆形物体按桌面上的姿态放入"
            up_ = None
        if sl_ is not None:
            allow[t_["pick"]] = set(sl_)
        if up_ is True:
            must_up.add(t_["pick"])
        elif up_ is False:
            no_up.add(t_["pick"])
        if sl_ is not None or up_ is not None:
            place_rules[t_["pick"]] = {"slots": None if sl_ is None else sorted(sl_), "upright": up_,
                                       "source": "plan" if t_.get("slots") is not None or t_.get("upright") is not None else f"{models[c_]['name']} 的放置规则"}
        if sl_ is not None and hints.get(t_["pick"]) is not None and hints[t_["pick"]] not in allow[t_["pick"]]:
            place_rules[t_["pick"]]["hint_dropped"] = hints[t_["pick"]]
            hints[t_["pick"]] = None
        if hints.get(t_["pick"]) is None and rule.get("prefer") is not None and (sl_ is None or rule["prefer"] in sl_):
            hints[t_["pick"]] = rule["prefer"]              # 规则建议的格：与 plan 写了 slot 相同（放不进或到不了时仍可改用别的格）
            place_rules.setdefault(t_["pick"], {"slots": None, "upright": None, "source": f"{models[c_]['name']} 的放置规则"})["prefer"] = rule["prefer"]

    def can_stand_fp(k: str, L_: float, W_: float, T_: float) -> bool:
        """按占地 L_ × W_、厚 T_ 判断第 k 件能否立起放入：不得立起（no_up）时不能；否则不过长，且细长（必须立起的物体不要求细长）。
        捏取另行排除。"""
        return k not in no_up and max(L_, W_) <= UPRIGHT_MAX_L and (k in must_up or max(L_, W_) >= UPRIGHT_RATIO * max(min(L_, W_), T_))
    dests: dict = {a: {} for a in arms}                     # 臂 → {容器名称: 带模型的放置目标}
    pose_info: dict = {}

    def head_fix(sid_: str, mdl: dict, est: dict) -> dict:
        """按托盘补偿头部外参的姿态（HEAD_FIX）：位姿经腕部对齐的每条臂，把模型的沿口边线对齐到头部图像（dest_pose.align_head），
        它与腕部对齐的位姿之差即头部相机与该臂之间的配准偏差；偏差不小于 HEAD_FIX_MIN 时按绕光心的转动补偿（dest_pose.head_rotation，
        Calib.fix_head），其后头部图像上的点（物体与相邻物体的粗定位、inside 物体所在的格）都按补偿后的外参换算。
        2026-11-30 new_4090：头部外参与左臂相差约 3°（桌面上 3~4 cm），头部粗定位登记的相邻物体整体偏移，抓取下探被判为
        “夹爪本体经过相邻物体”；托盘内靠近隔板的物体被判进相邻的格。补偿后眼镜盒的粗定位偏差由 4.0 cm 降到 0.5 cm。
        返回 {臂: {"applied", "ok", "shift_mm", "dyaw_deg", "edge_px", "seed_px", "angle_deg": 补偿后的总转角, "why"}}。"""
        out = {}
        if not HEAD_FIX:
            return out
        img = svc.snap_image(sid_, "head")
        for a_ in arms:
            e_ = est[a_]
            if e_.get("source") != "wrist":
                out[a_] = {"applied": False, "why": "该臂的托盘位姿没有经腕部对齐"}
                continue
            h_ = dest_pose.align_head(svc.calib, a_, img, mdl, e_["origin"], e_["yaw"])
            info = {"applied": False, **{k_: h_[k_] for k_ in ("ok", "shift_mm", "dyaw_deg", "edge_px", "seed_px", "why")}}
            if h_["ok"] and h_["shift_mm"] >= HEAD_FIX_MIN * 1e3:
                R_, _, resid = dest_pose.head_rotation(svc.calib, a_, mdl, e_, h_)
                prev = (getattr(svc.calib, "head_fix", None) or {}).get(a_)
                R_all = R_ if prev is None else R_ @ prev
                total = float(np.arccos(np.clip((np.trace(R_all) - 1.0) / 2.0, -1.0, 1.0)))
                info.update(angle_deg=round(float(np.degrees(total)), 2), resid_deg=round(float(np.degrees(resid)), 3))
                if total <= HEAD_FIX_MAX:
                    svc.calib.fix_head(a_, R_all)
                    info["applied"] = True
                else:
                    info["why"] = f"补偿的总转角 {np.degrees(total):.1f}° 超过 {np.degrees(HEAD_FIX_MAX):.0f}°，不采用"
            out[a_] = info
        return out

    def locate_models(sid_: str, cmasks: dict, how: Optional[dict] = None) -> None:
        """估计 cmasks 中带模型的放置目标的位姿，生成各臂的 dest。how：{容器: 头部掩码的来源（_head_mask_src 的第二项）}，见 dest_untrusted。
        位姿不可信时抛出 RegisterError、不写入缓存（登记时 do 被拒绝；任务途中重新拍摄时由 refresh 记录 dest_pose_failed，沿用原来的位姿）。"""
        cache = getattr(svc, "_dest_poses", None)
        if cache is None:
            cache = svc._dest_poses = {}
        for cname, mdl in models.items():
            if cname not in cmasks:
                continue
            hit = cache.get(cname)
            if hit and hit["model"] == mdl["name"] and box_unmoved(svc.calib, hit["mask"], cmasks[cname])[0]:
                hit = dict(hit, cached=True)
            else:
                est = {}
                for a_ in arms:
                    w_ = float(svc.snaps[sid_]["grippers"][a_])
                    est[a_] = dest_pose.estimate(svc, a_, sid_, cmasks[cname], mdl, ignore=gripper_ignore(svc, a_, w_, w_))
                est = dest_pose.reconcile(svc.calib, est)   # 只来自头部图像、朝向与另一条臂的腕部对齐结果不一致的一方改用换算的位姿
                why_ = dest_untrusted(est, (how or {}).get(cname), cmasks[cname])
                if why_ is not None:
                    raise RegisterError([f"{cname}：位姿不可信，不登记（{why_}）；核对 {cname} 的 point（头部图像像素）{list(by_name[cname]['point'])} "
                                         f"是否落在它上面、text 是否能分割到它（头部图像 {sid_}）"])
                hit = cache[cname] = {"model": mdl["name"], "mask": np.asarray(cmasks[cname]) > 0, "est": est, "head": head_fix(sid_, mdl, est),
                                      "cached": False}
            for a_ in arms:
                e_ = hit["est"][a_]
                lift_f = (lambda p_, a2=a_: svc.calib.table_lift(a2, p_)) if hasattr(svc.calib, "table_lift") else None
                dests[a_][cname] = dst.from_model(cname, mdl, e_["origin"], dest_pose.axes(svc.calib, a_, e_["yaw"])[0], svc.calib.table_n[a_],
                                                  lift=lift_f)
            pose_info[cname] = {"model": mdl["name"], "cached": hit["cached"], "pose": {
                a_: {"source": e_["source"], "iou": e_["iou"], "edge_px": e_.get("edge_px"), "yaw_deg": round(float(np.degrees(e_["yaw"])), 1),
                     "warning": e_.get("warning")} for a_, e_ in hit["est"].items()}, "head_fix": hit["head"]}

    locate_models(sid, masks, {k: v[1] for k, v in src.items()})
    # 没有模型的收纳盒中的格：两臂在 home 时由头部与两张腕部图像测量开口（opening.measure），不移到格上方观察
    cav_meas: dict = {}

    def measure_cavities(sid_: str, cmasks: dict, keep: bool = False) -> dict:
        """测量 cmasks 中各格的开口，返回本次的测量结果 {格: opening.measure 的结果（另带 "snap_id"）}。
        keep=False（登记）：写入 cav_meas；keep=True（任务中途重新拍摄，refresh）：只有本次测到开口才替换 cav_meas 中的测量，
        没有测到时保留上一次的测量（此前一律替换：上一次测到、这次没有测到的格，之后放进它的物体被拒绝）。"""
        got = {}
        for c in parent_of:
            if c in cmasks:
                hc_ = by_name[c].get("height_cm") or CAVITY_H_CM
                m_ = opening.measure(svc, sid_, cmasks[c], (hc_[0] / 100.0, hc_[1] / 100.0), text=by_name[c].get("text"))
                m_["snap_id"] = sid_
                got[c] = m_
                if m_["ok"] or not keep or c not in cav_meas:
                    cav_meas[c] = m_
        return got

    measure_cavities(sid, masks)
    # 开口没有测到（含两视角回退不成立）的格：两臂仍在 home，重新拍摄一次，头部掩码按新图像重新分割后只对这些格再测一次。
    # 分割结果随图像噪声变化：2026-11-19 笔筒同一静止场景的 7 次拍摄中，头部点提示 3 次分到整个左侧塔体（现由 _head_mask_src 排除
    # 含外壁的掩码），左腕 2 次选中塔体（s003 由两视角回退解决；s008 三视角平均仍 ≥ IOU_MIN）。再失败才退回原有做法（格里的物体按头部
    # 粗定位登记、放进该格的物体不抓取）
    remeasure = None
    bad_cav = [c for c in parent_of if c in cav_meas and not cav_meas[c]["ok"]]
    if bad_cav:
        t_rm = time.time()
        remeasure = {"snap_id": None, "cavities": {}, "seconds": None, "error": None}
        try:
            sid_rm = svc.cmd_snap()["snap_id"]
            remeasure["snap_id"] = sid_rm
            for c in bad_cav:
                first = cav_meas[c]
                try:
                    hm_ = _head_mask_src(svc, sid_rm, by_name[c]["point"], largest=False, text=by_name[c].get("text"), rim_lo=rim_lo(by_name[c]))[0]
                except RuntimeError:
                    hm_ = masks[c]
                hc_ = by_name[c].get("height_cm") or CAVITY_H_CM
                m2 = opening.measure(svc, sid_rm, hm_, (hc_[0] / 100.0, hc_[1] / 100.0), text=by_name[c].get("text"))
                m2["remeasured"] = {"snap_id": sid_rm, "first_snap_id": sid, "first_warning": first["warning"]}
                if not m2["ok"]:
                    m2["warning"] = f"{first['warning']}；重新拍摄（{sid_rm}）后重测仍失败：{m2['warning']}"
                cav_meas[c] = m2
                remeasure["cavities"][c] = bool(m2["ok"])
        except Exception as e_rm:  # noqa: BLE001
            remeasure["error"] = f"{type(e_rm).__name__}: {e_rm}"[:200]
        remeasure["seconds"] = round(time.time() - t_rm, 2)
    # 格里的物体：格 → [{"name", "top": 顶端相对桌面的高度上界 m（None：不高出沿口，或另按头部图像登记）, "source"}]。
    # plan 中 inside 给出的（以前放进去的）在这里登记；本次放入的在放入之后登记（见下方循环）。有物体的格不再放第二件
    filled: dict = {}
    # 带模型的容器 → {放置位 id: {"name": 其中的物体, "top": 其顶端相对桌面的高度}}：plan 中 inside 给出的在这里登记，本次放入的在放入之后登记
    occupied: dict = {c: {} for c in models}
    inside_info: dict = {}
    for o in inside_objs:
        c = o["inside"]
        top, how, slot_id, why_ = None, "none", None, None
        hc_o = (float(o["height_cm"][0]), float(o["height_cm"][1]))
        if o["name"] in plain_in:
            # 普通容器（篓子）里的物体：不单独登记为障碍物（在容器的占地之内），不占格、不限再放入的件数。高出沿口的上限已并入容器的
            # 高度（plain_up）：作为放置目标时抬高搬运与松开高度（container_box），不是本次目标时抬高它作为障碍物的高度上界（见下方）
            inside_info[o["name"]] = {"cavity": c, "registered": "container" if hc_o[1] > 0 else "none",
                                      "top_cm": None, "above_rim_cm": round(hc_o[1], 1)}
            continue
        if c in models:
            # 带模型的托盘：point 是物体可见部分上的一点，高度在“所在格的沿口最低处 ~ 沿口 + 高出沿口的上限”之间。头部视线与该范围内各高度
            # 水平面的交点落在哪个格的开口内最多，即它所在的格（dest.slot_by_points）；判断不了时（交点都不在任何开口内，或两个格并列）
            # 退回头部图像的粗定位。占地取该格的开口，顶端 = 该格沿口 + 高出沿口的上限；不高出沿口（[0, 0]）时只标记占用。
            # 头部视线已按托盘补偿外参（locate_models 的 head_fix）。2026-11-30 补偿之前头部与左臂之间的配准偏差约 3 cm，1 号格中靠近隔板的
            # 遥控器在 L1 布局的 4 次拍摄中都判进 0 号格
            d0 = dests[arms[0]][c]
            hs = np.linspace(min(float(s_["rim_lo"]) for s_ in d0["slots"]), float(d0["rim_max"]) + hc_o[1] / 100.0, 9)
            k_s, votes = dst.slot_by_points(d0, [svc.calib.head_point(arms[0], o["point"], float(h_)) for h_ in hs], svc.calib.table_n[arms[0]])
            k_v = None                  # 与 inside_slot 明显不符时视线投票所在的格（序号）：与写明的格一起登记
            if o.get("inside_slot") is not None:
                # plan 直接写明所在的格（inside_slot：上一次任务的执行结果、或 dest_pose 的叠加图给出的格号）：以它为准，不按视线投票。
                # 立着的高物体各高度的视线交点跨过前方几个格，投票判断不了或判错。2026-11-25：立在后排格 6 的电视遥控器（高出沿口
                # 约 10 cm）被判到前排的格 0，与其中的灰色眼镜盒冲突，plan 被拒绝
                k_p = next((i_ for i_, s_ in enumerate(d0["slots"]) if s_["id"] == o["inside_slot"]), None)
                if k_p is None:
                    raise ValueError(f"{o['name']} 的 inside_slot {o['inside_slot']!r} 不是 {c} 的格号（{[s_['id'] for s_ in d0['slots']]}）")
                # 视线核对：投票明确（过半的交点落在同一个格）而写明的格一票都没有时，两个格都按该物体登记（都标记为已占用、各按其沿口
                # 登记顶端），不只信 inside_slot。立着的高物体各高度的交点分散在几个格，一般不过半，不触发。point 与托盘的 point 相同的条目
                # 由程序生成（vla.reservation / inside_entry：格号取自执行结果或 VLA 登记表，point 不在物体上），不核对。
                # 2026-12-02 11:19：规划模型把 1、3 号格中的两个遥控器（上一次任务刚放入）都写成 7 号格（实际是空格），视线投票为 1 号格
                # 6 票、3 号格 8 票（共 9 个高度），7 号格都是 0 票
                if k_s is not None and k_s != k_p and not votes.get(o["inside_slot"]) and 2 * votes[d0["slots"][k_s]["id"]] > len(hs) \
                        and list(o["point"]) != list(by_name[c]["point"]):
                    k_v = k_s
                k_s = k_p
            found = k_s is not None
            if found:
                s_in = d0["slots"][k_s]
                slot_id = s_in["id"]
                # 沿口取该格的最高处（rim_h），不取最低处（rim_lo）。plan 的 height_cm 是模型在斜视图像上估计的“顶端高出所在格沿口”的范围，
                # 没有说明相对同一格沿口的哪一处（tray7 同一格的沿口相差 1.2~2.3 cm）。2026-11-25 评估改用 rim_lo：纸巾包（2 号格，实际顶端
                # 约 9.9 cm）由 12.3 cm 降为 10.0 cm，与实际相符；但灰色眼镜盒（1 号格，斜躺、一端搭在前沿口上，图像测得 10.5 cm、按外形几何
                # 上端角点约 13 cm）写的同样是上限 1.5 cm，按 rim_lo 登记为 10.0 cm，低于实际 0.5~3 cm。模型对伸出量的估计偏小时 rim_lo 没有
                # 余量可以吸收，登记偏低的后果是夹爪碰到物体，因此保留 rim_h；偏高的部分由释放高度的抬高处理（slot_place 的 release_plan）
                notes = []
                if k_v is not None:
                    notes.append(f"写明的 {slot_id} 号格在视线投票中 0 票、投票为 {d0['slots'][k_v]['id']} 号格（{votes}），两个格都登记")
                for s_r, src_r in [(s_in, "plan")] + ([(d0["slots"][k_v], "plan_votes")] if k_v is not None else []):
                    top_r = float(s_r["rim_h"]) + hc_o[1] / 100.0 if hc_o[1] > 0 else float(s_r["floor_h"])
                    prev = occupied[c].get(s_r["id"])
                    if prev is None:
                        occupied[c][s_r["id"]] = {"name": o["name"], "top": top_r, "source": src_r}
                    else:
                        # 两件物体登记到同一个格：合并（顶端取较高者），不拒绝 plan——一个格里可能确实有两件物体，登记有误时也只是多占用格，
                        # 与本次任务无关的物体不应使整个任务无法执行。此前抛出 ValueError（2026-12-02 11:19：两个遥控器都写成 7 号格，
                        # 只放纸巾包的任务被拒绝）
                        prev["top"] = max(float(prev["top"]), top_r)
                        prev.setdefault("also", []).append(o["name"])
                        notes.append(f"与 {prev['name']} 登记到同一个格 {s_r['id']}，合并登记（顶端取较高者）")
                top_reg = float(s_in["rim_h"]) + hc_o[1] / 100.0 if hc_o[1] > 0 else float(s_in["floor_h"])
                top, how = (top_reg, "slot") if hc_o[1] > 0 else (None, "none")
            else:
                why_ = f"按 point 判断不出它在 {c} 的哪个格（各高度的视线交点落在各格开口内的个数 {votes}）"
                # 票数并列的格都标记为已占用（只标记，不另登记障碍物；物体本身仍按头部粗定位登记）：物体就在其中一个格里，把它所在的
                # 格当成空格会再分配给别的物体。2026-11-25：斜靠在 3 号格的细长遥控器 0 号格与 3 号格各 4 票，3 号格被分配给浅蓝眼镜盒
                tied = [i_ for i_, n_ in votes.items() if n_ == max(votes.values())] if votes else []
                for i_ in tied:
                    s_t = next((s_ for s_ in d0["slots"] if s_["id"] == i_), None)
                    if s_t is not None and i_ not in occupied[c]:
                        occupied[c][i_] = {"name": o["name"], "top": float(s_t["floor_h"]), "source": "plan_tie"}
                rim_cm = (100.0 * min(float(s_["rim_lo"]) for s_ in d0["slots"]), 100.0 * float(d0["rim_max"]))
        else:
            m_ = cav_meas[c]
            found = bool(m_["ok"])
            if found and hc_o[1] > 0:
                top, how = float(m_["height"]) + opening.RIM_MARGIN + hc_o[1] / 100.0, "opening"
            elif not found:
                why_ = f"所在的格 {c} 没有测到开口（{m_['warning']}）"
                rim_cm = by_name[c].get("height_cm") or by_name[parent_of[c]].get("height_cm") or CAVITY_H_CM
            filled.setdefault(c, []).append({"name": o["name"], "top": None, "source": "plan"})
        if hc_o[1] <= 0:
            # height_cm [0, 0]：不高出沿口。无论所在的格是否确定都不登记为障碍物，只标记该格已占用（此前该格没有测到开口时退回头部
            # 粗定位，按沿口的高度范围登记）；带模型的托盘判断不出格时没有可标记的格，warnings 中说明
            how = "none"
        elif not found:
            # 所在的格没有确定（没有模型的格没有测到开口：被里面的物体挡住等；托盘中按 point 判断不出格）：这件物体改按头部图像的粗定位登记，
            # 与其余障碍物相同。高度范围 = 沿口范围 + 高出沿口的范围。
            # 2026-11-19 任务 181144：笔筒没有测到开口，笔（height_cm [0, 2]）按高度范围 [11, 19] cm 登记（障碍物高度上界 15 cm）
            o2 = dict(o, height_cm=[rim_cm[0] + hc_o[0], rim_cm[1] + hc_o[1]])
            try:
                src[o["name"]] = _head_mask_src(svc, sid, o["point"], largest=False, text=o.get("text"))
            except RuntimeError as e_:
                raise RegisterError([f"{o['name']}：{why_}，按头部图像登记时也没有分割到：{e_}"]) from e_
            masks[o["name"]] = src[o["name"]][0]
            extras.append(o2)
            how = "head"
        if c not in models:
            filled[c][-1]["top"] = top
        inside_info[o["name"]] = {"cavity": c, "registered": how, "top_cm": None if top is None else round(top * 100, 1)}
        if c in models:
            inside_info[o["name"]]["slot"] = slot_id
            if found and notes:
                inside_info[o["name"]]["conflict"] = "；".join(notes)
        if why_ is not None and (how == "head" or c in models):
            inside_info[o["name"]]["why"] = why_
        if c in models and not found and tied:
            inside_info[o["name"]]["slots_tied"] = tied
    extra_names = [o["name"] for o in extras]
    parts ={o["name"]: part_mask_src(svc, sid, masks[o["name"]], o.get("text"), o["grasp_part"]) for o in objects if o.get("grasp_part")}
    lap("register")
    T = {a: {o["name"]: make_target(svc, a, sid, o["point"], o.get("height_cm"), head_mask=masks[o["name"]], text=o.get("text"),
                                    head_prompt=src[o["name"]][1], part_mask=parts.get(o["name"], (None, None))[0],
                                    part_name=o.get("grasp_part")) for o in list(objects) + containers + extras}
         for a in arms}
    # 格所属的收纳盒：按头部与两张腕部图像求占地（opening.footprint），代替单个头部掩码的粗定位（斜视时侧面也算进占地）；
    # 障碍物按沿长边分段的矩形登记（take_inputs）
    foot_meas: dict = {}

    def footprint_parents(sid_: str, pmasks: dict) -> None:
        for p_ in parent_names:
            if p_ not in pmasks:
                continue
            hc_ = by_name[p_].get("height_cm") or CAVITY_H_CM
            fm = opening.footprint(svc, sid_, pmasks[p_], (hc_[0] / 100.0, hc_[1] / 100.0), text=by_name[p_].get("text"))
            foot_meas[p_] = fm
            if fm["ok"]:
                for a_ in arms:
                    e_ = fm["est"][a_]
                    T[a_][p_].update(foot=np.asarray(e_["foot"], float), radius=0.5 * float(e_["length"]), parts=e_["parts"],
                                     fp=dict(T[a_][p_]["fp"], centre=np.asarray(e_["foot"], float), axis=np.asarray(e_["axis"], float),
                                             length=float(e_["length"]), width=float(e_["width"])))

    footprint_parents(sid, masks)
    part_warn = [f"{k}：" + (f"抓取部位 {next(o for o in objects if o['name'] == k)['grasp_part']!r} 不采用：{T[arms[0]][k]['part_why']}"
                             if m_ is not None and T[arms[0]][k].get("part_why") else
                             f"头部图像中没有分割到抓取部位 {next(o for o in objects if o['name'] == k)['grasp_part']!r}，按占地区域最厚处选抓取点")
                 for k, (m_, _) in parts.items() if m_ is None or T[arms[0]][k].get("part") is None]
    part_warn += [f"{d_['name']}：只作障碍物登记，本次分割不合格（{d_['error']}），{d_['how']}" for k_, d_ in reg_notes if k_ == "obstacle_mask_reused"]
    for o in objects:                                       # 软物体 / 捏取的标记：选臂预检与规划使用同一份姿态候选（poses.top_poses）
        for a in arms:
            T[a][o["name"]].update(target_marks(svc, a, o, pinch_like(o)))
    lap("target")
    # 影子检查（shadow.py）的输入：登记到此完成，取副本（任务途中 refresh 会替换掩码与描述）。在这里启动后台线程，与下面的可达性预检
    # （grasp_reachable / confirm_arms，只求逆解、不发分割请求）同时进行，高度修正与选格分配（apply_heights）之前取回结果。后台线程只读
    # 这些副本与快照；其中的腕部分割请求（svc.segment_each）每次新建与分割服务的连接，服务端单线程、按到达顺序处理，与主线程同时发出的
    # 请求只排队、结果互不影响
    shadow_out = None
    shadow_in, shadow_job = None, {}

    def shadow_bg() -> None:
        """后台线程：只调用 shadow.run_checks，结果或异常与起止时刻留在 shadow_job 中，由主线程在 shadow_checks 中按原有方式写入 res。"""
        shadow_job["t0"] = time.time()
        try:
            shadow_job["out"] = shadow.run_checks(svc, sid, shadow_in[0], shadow_in[1], shadow_in[2], shadow_in[3], shadow_in[4], ref=arms[0])
        except BaseException as e_:  # noqa: BLE001  原样交给主线程：Exception 记为 checks_error，其余照常抛出
            shadow_job["exc"] = e_
        shadow_job["t1"] = time.time()

    if shadow.ENABLED:
        roles = {o["name"]: "object" for o in objects}
        roles.update({c_["name"]: "tray" if c_.get("model") else "cavity" if c_.get("part_of") else "container" for c_ in containers})
        roles.update({o["name"]: "organizer" if o["name"] in parent_names else "inside" if o.get("inside") else "obstacle" for o in extras})
        roles.update({o["name"]: "cavity" for o in idle_cavs})
        roles.update({o["name"]: "inside" for o in inside_objs})
        shadow_in = ({k: dict(v) for k, v in by_name.items()}, dict(src), dict(masks), roles, None if hdiag is None else dict(hdiag))
        shadow_job["thread"] = svc._shadow_bg = threading.Thread(target=shadow_bg, name="shadow-checks", daemon=True)
        shadow_job["thread"].start()
    feas, cost, why = {}, {}, {}
    for o in objects:
        feas[o["name"]], cost[o["name"]], why[o["name"]] = {}, {}, {}
        for a in arms:
            t = T[a][o["name"]]
            ok, reason = grasp_reachable(svc, a, t, confirm=False)      # 只按单次位移放宽才可达的臂由 confirm_arms / 换臂重试前确认
            feas[o["name"]][a] = bool(ok)
            if not ok:
                why[o["name"]][a] = reason           # 各臂不可达的具体原因（工作空间之外 / 抓取位没有逆解），随跳过记录返回
            cost[o["name"]][a] = float(np.linalg.norm(t["foot"][:2]))
    chosen = coarse.choose_arms(feas, cost)

    def confirm_arms(keys) -> None:
        """对各件选中的臂做与规划相同判据的预检（poses.grasp_plannable：预抓取位规划有结果）。不通过的臂记为不可达（原因写入 why，
        随 skipped 返回），改选另一条 grasp_reachable 通过的臂并同样确认；都不通过时该件没有可用的臂，排序时列入 skipped。
        只确认选中的臂：通过时只多求几次逆解；不通过时每条臂约 10~25 s（各候选试完全部随机起点），仍远少于执行到该件才失败的代价
        （2026-11-20 灰色眼镜盒：预先规划 75 s 后失败，回 home 重试再失败）。"""
        for k in keys:
            while chosen.get(k) is not None:
                a_ = chosen[k]
                ok_, why_ = grasp_plannable(svc, a_, T[a_][k])
                T[a_][k].pop("reach_unconfirmed", None)
                if ok_:
                    break
                feas[k][a_], why[k][a_] = False, why_
                chosen[k] = coarse.choose_arms({k: feas[k]}, {k: cost[k]})[k]

    def confirm_switch(again) -> bool:
        """换臂重试（retry_list 给出的臂不是失败时所用的臂）之前：该臂只按单次位移放宽才判为可达（grasp_reachable 的
        "reach_unconfirmed"）时，先以 grasp_plannable 确认。不通过时记为不可达并返回 True（调用方按更新后的可达性重新列出重试）。"""
        changed = False
        for k, a_new in again:
            t_ = T[a_new][k]
            if a_new == fails[k]["arm"] or not t_.get("reach_unconfirmed"):
                continue
            ok_, why_ = grasp_plannable(svc, a_new, t_)
            t_.pop("reach_unconfirmed", None)
            if not ok_:
                feas[k][a_new], why[k][a_new] = False, why_
                rec.event("retry_arm_unplannable", name=k, arm=a_new, reason=why_[:200])
                changed = True
        return changed

    confirm_arms([o["name"] for o in objects])
    lap("reach")
    soft = {o["name"]: bool(o.get("soft")) for o in objects}
    heights = {o["name"]: o.get("height_cm") for o in objects}    # 模型给的高度范围；物体被移动后置为 None（见 refresh）

    rise: dict = {}                                         # 物体 → 任务开始时预计放入带模型的容器后是否高出沿口（dest.rise_above_rim，只作报告）
    slot_items: dict = {}                                   # 物体 → 任务开始时统一分配所用的占地（dest.assign_slots 的 items 项；_take 的 owner_stranded）
    assigned: dict = {}                                     # 物体 → 任务开始时分配给它的放置位 id（带模型的容器；None 为没有分配到）。
                                                            # 定义在 rank 之前：rank 的 place_of 读取它，分配之前的第一次排序时为空
    modes: dict = {}                                        # 物体 → 任务开始时决定的放入方式 "flat" / "upright"（没有分配到为 None）

    def slot_level(k: str) -> Optional[int]:
        """第 k 件分配到的放置位的放置顺序等级（托盘模型各格的 order，见 dest_model.py；只写入只规划的返回值 slots[物体].order，
        排序不再使用）。没有分配到、模型没有声明 order、分配到的放置位已被占用时为 None。"""
        c_, sid_ = dest_of.get(k), assigned.get(k)
        if c_ not in models or sid_ is None or sid_ in occupied[c_]:
            return None
        return next((s_.get("order") for s_ in models[c_]["slots"] if s_["id"] == sid_), None)

    def predicted_top(k: str, a_: str, s_: dict) -> float:
        """任务开始时预计 k 放进放置位 s_ 后的顶端高度（相对桌面）：平放为内底 + max(头部估计的高度, plan 高度范围的中值)，立起为
        内底 + 头部粗略占地的长边（与 placed_entry 一致；立起的物体放入后另按图像核对，这里按立着计）。"""
        floor_, t_ = float(s_.get("floor_h") or 0.0), T[a_][k]
        if modes.get(k) == "upright":
            return floor_ + max(float(t_["fp"]["length"]), float(t_["fp"]["width"]))
        return floor_ + flat_vert(t_["h0"], t_.get("vlm"))

    def place_of(k: str) -> Optional[dict]:
        """第 k 件的放置几何（order.place_geom：所用的臂、任务开始时分配到的放置位与放入方式、预计放入后的顶端），排序按它计算托盘中
        各件之间的阻挡代价。没有分配到、分配到的放置位已被占用（执行中改格的物体占了它：轮到时须重新选格）、没有可用的臂时为 None
        （该件不参与阻挡代价）。执行中 assigned 不随改格更新：改格的物体放入后不再参与排序。"""
        c_, sid_, a_ = dest_of.get(k), assigned.get(k), chosen.get(k)
        if c_ not in models or sid_ is None or sid_ in occupied[c_] or a_ is None or c_ not in dests[a_]:
            return None
        d_ = dests[a_][c_]
        i_s = next(i for i, s_ in enumerate(d_["slots"]) if s_["id"] == sid_)
        t_ = T[a_][k]
        return od.place_geom(d_, i_s, t_["foot"], predicted_top(k, a_, d_["slots"][i_s]), modes.get(k) == "upright",
                             max(float(t_["fp"]["length"]), float(t_["fp"]["width"])), max(float(t_["h0"]) - (FINGER_LEN - 0.01), 0.0))

    def rank(pending: list, done_: list, last_arm=None) -> tuple:
        """按剩余物体（不含已完成者）计算各件难度并排序（order.py）：先后关系（before、阻挡物先抓、周围的直立高物体先抓）之下取
        “托盘中的阻挡代价 + 换臂代价”最小的顺序，代价相同时臂内先易后难。返回 (排序结果, 任务列表, 难度)。"""
        diff, tall_ = {}, {}
        for k in pending:
            a_ = chosen.get(k) or arms[0]
            others = [(j, T[a_][j]) for j in [o["name"] for o in objects + containers + extras]
                      if j != k and j not in done_ and (j not in parent_of or j == dest_of.get(k))]     # 格已包含在所属收纳盒里
            diff[k] = difficulty(svc, a_, k, T[a_][k], others)
            tall_[k] = tall_near(svc, a_, k, T[a_], pending, soft)
        tk = [{"pick": k, "arm": chosen.get(k), "blockers": sorted(blocked.get(k, ())), "after_tall": tall_[k],
               "difficulty": diff[k]["score"], "place": place_of(k)} for k in pending]
        return od.order_tasks(tk, before, last_arm), tk, diff

    def cost_names(plan_: dict) -> dict:
        """排序结果的代价（order_tasks 的 cost，任务下标）换成物体名称；只用于对全部物体的排序（任务列表按 objects 的顺序）。"""
        c_ = plan_["cost"]
        return dict(c_, blocked=[dict(x, first=objects[x["first"]]["name"], then=objects[x["then"]]["name"]) for x in c_["blocked"]])

    blocked, unlocked, attempts = {}, set(), {}     # 名称 → 最近一次规划失败中挡住它的物体；已解除的 (物体, 阻挡物)；各件已尝试次数
    plan, tasks, diff0 = rank([o["name"] for o in objects], [])
    names = [objects[i]["name"] for i in plan["order"]]
    res = {"snap_id": sid, "order": names, "arms": {k: chosen[k] for k in names}, "head_prompt": {k: v[1] for k, v in src.items()},
           "part_prompt": {k: v[1] for k, v in parts.items()}, "part": {k: None if T[arms[0]][k].get("part") is None else
                                                                       {x: round(float(T[arms[0]][k]["part"][x]), 4) for x in ("off", "half")} for k in parts},
           "warnings": part_warn, "obstacles": [o["name"] for o in extras] + [k for k, v in inside_info.items() if v["registered"] in ("opening", "slot")],
           "containers": {c: None if box_check[c] is None else dict(box_check[c], cached=box_ref[c] is not None) for c in box_check},
           "dest": dict(dest_of), "relocated": dict(moved_at_register),
           "reordered": [dict(x, name=objects[x["task"]]["name"]) for x in plan["reordered"]],
           "skipped": [{"name": objects[s["task"]]["name"], "reason": s["reason"], "arms": why[objects[s["task"]]["name"]]}
                       for s in plan["skipped"]],
           "difficulty": diff0, "order_cost": cost_names(plan), "plan_s": round(time.time() - t0, 2), "executed": False}
    for p_, fm in foot_meas.items():
        e_ = fm["est"].get(arms[0]) or {}
        res.setdefault("footprints", {})[p_] = {"ok": fm["ok"], "warning": fm["warning"], "views": fm["views"],
                                                "size_cm": None if not e_ else [round(e_["length"] * 100, 1), round(e_["width"] * 100, 1)],
                                                "parts_cm": [[round(x["length"] * 100, 1), round(x["width"] * 100, 1)] for x in e_.get("parts") or []]}
        if not fm["ok"]:
            res["warnings"] = res["warnings"] + [f"{p_}：三路图像占地没有求出（{fm['warning']}），按头部图像的粗定位登记"]
    for cname, p_ in parent_of.items():
        res["containers"][cname] = dict(res["containers"].get(cname) or {}, part_of=p_, opening=opening.summary(cav_meas[cname]))
        if filled.get(cname):
            res["containers"][cname]["holds"] = [x["name"] for x in filled[cname]]
        if not cav_meas[cname]["ok"] and cname in dest_of.values():
            res["warnings"] = res["warnings"] + [f"{cname}：开口没有测到（{cav_meas[cname]['warning']}），放进该格的物体不会被抓取"]
    if remeasure is not None:                               # 第一次没有测到开口的格：重新拍摄后重测（快照、各格结果、耗时）
        res["remeasure"] = remeasure
    if place_rules:
        res["place_rules"] = place_rules
        res["warnings"] = res["warnings"] + [f"{k}：plan 建议的放置位 {v['hint_dropped']} 不在允许的格 {v['slots']} 中（{v['source']}），不采用"
                                             for k, v in place_rules.items() if v.get("hint_dropped") is not None]
    if inside_info:
        res["inside"] = inside_info
        res["warnings"] = res["warnings"] + [f"{k}：{v['why']}，改按头部图像的粗定位登记" for k, v in inside_info.items() if v["registered"] == "head"]
        res["warnings"] = res["warnings"] + [f"{k}：{v['why']}，height_cm 为 [0, 0]：没有标记任何格已占用" for k, v in inside_info.items()
                                             if v["registered"] == "none" and v.get("why") and v["cavity"] in models]
        res["warnings"] = res["warnings"] + [f"{k}：{v['conflict']}" for k, v in inside_info.items() if v.get("conflict")]
    for cname, info in pose_info.items():
        res["containers"][cname] = dict(info, holds={str(k_): v_["name"] for k_, v_ in occupied[cname].items()}) if occupied[cname] else info
        res["warnings"] = res["warnings"] + [f"{cname}@{a_}：{p_['warning']}" for a_, p_ in info["pose"].items() if p_["warning"]]
        res["warnings"] = res["warnings"] + [f"{cname}@{a_}：头部外参没有补偿（{h_['why']}），头部图像上的点含头部与机械臂之间的配准偏差"
                                             for a_, h_ in (info.get("head_fix") or {}).items() if not h_["applied"] and h_.get("why")]
    # 影子检查（shadow.py）：程序校验 point、测量高度，结果写入 checks / warnings / 任务记录。只有一处参与决定：置信度 high 的测得高度
    # 修正 plan 的高度范围（apply_heights，见下），之后的选格分配、避障、接近与抓取都按修正后的值；其余结果不改变之后的分配、顺序与执行。
    # 运行时机：执行与只规划相同，都在选格分配之前取回（检查本身已在可达性预检之前于后台启动，见 shadow_bg；实机约 1.7~2.0 s，执行时的
    # 准备阶段约 2.8 s）。2026-11-24 起 execute=True 时曾挪到任务结束之后（不推迟机械臂开始运动），测得的高度在执行中用不上：2026-12-01
    # 实机纸巾包立着高 9.5 cm、plan 高度 [4, 6] cm，只规划时测得 8.8 cm，执行时仍按 5 cm（见 apply_heights）。输入均为登记完成时的副本（shadow_in）

    def shadow_checks() -> None:
        """取回后台线程的结果（shadow_job 中有线程时等待它结束），或在当前线程中执行；写入 res 的内容与出错时的处理两种方式相同。"""
        nonlocal shadow_out
        bg = shadow_job.pop("thread", None)
        if bg is not None:
            bg.join()
            svc._shadow_bg = None
        t_s = shadow_job.get("t0", time.time())
        try:
            if bg is None:
                shadow_out = shadow.run_checks(svc, sid, shadow_in[0], shadow_in[1], shadow_in[2], shadow_in[3], shadow_in[4], ref=arms[0])
            elif "exc" in shadow_job:
                raise shadow_job["exc"]
            else:
                shadow_out = shadow_job["out"]
            res.update(checks=shadow_out["checks"], checks_s=shadow_out["seconds"], checks_requests=shadow_out["requests"])
            res["warnings"] = res["warnings"] + shadow_out["warnings"]
        except Exception as e_sh:  # noqa: BLE001
            res.update(checks_error=f"{type(e_sh).__name__}: {e_sh}"[:300], checks_s=round(shadow_job.get("t1", time.time()) - t_s, 2))
        timing["checks"] = {"mode": "parallel" if bg is not None else "inline", "t_start": round(t_s, 3),
                            "t_end": round(shadow_job.get("t1", time.time()), 3)}

    lap("rank")
    if shadow_in is not None:
        shadow_checks()
        lap("checks")
    fit_h: dict = {}                                        # 物体 → 按影子检查测得的高度修正后的高度初值 m（apply_heights）

    def apply_heights(checks: dict) -> None:
        """按影子检查测得的高度修正 plan 的高度范围（用户 2026-12-01 确认）。头部粗略占地按 h0（plan 高度中值）沿视线方向腐蚀，h0 偏低时斜视
        看到的侧面留在占地中、占地沿视线方向偏大；抓取高度（poses.grasp_height）也按它定。测得的高度置信度为 high、且比 h0 高出
        FP_REHEIGHT_MIN 以上时（或原占地已退化、测得的高度比 h0 低 FP_REHEIGHT_MIN 以上时，见 head_fp_measured），把该物体的高度范围平移到
        以测得的高度为中值（heights，refresh 重建目标时沿用），按它重求各臂的目标描述（target.height_fields：占地、h0、高度上界）。之后的
        选格分配（含立起判断）、避障登记、接近、执行时的选格与抓取高度都按修正后的值；闭环实测可信时执行中仍由它纠正（_take）。
        按修正后的高度重求的占地退化（widened）时不修正（与 head_fp_measured 相同）。影子检查高度的误差（置信度 high）为 −2.05 ~ +1.5 cm。
        2026-11-24 任务 192459：纸巾包（立着，高 9.5 cm）plan 高度 [4, 8] cm，头部占地 16.0 × 10.3 cm，分配为 tentative；影子检查测得 8.5 cm。
        2026-12-01 实机：纸巾包立着、plan 高度 [4, 6] cm；此前测得的高度只用于任务开始的分配，执行时闭环跟踪不可信，按 5 cm 腐蚀的头部占地
        16.5 × 10.6 cm 判为平放放不进 2 号格而被立起放入；抓取高度按 5 cm 定，指尖下到桌面，夹爪本体低于纸巾包顶面约 2 cm。"""
        for k in names:
            h_ = (checks.get(k) or {}).get("height") or {}
            if h_.get("est_cm") is not None:
                # 不论置信度，测得的高度都作为抓取时夹爪本体须避开的顶面估计之一（poses.grasp_height 的 top_meas，由 _take 放进闭环估计）
                for a_ in arms:
                    T[a_][k]["top_meas"] = 0.01 * float(h_["est_cm"])
            if h_.get("confidence") != "high" or h_.get("est_cm") is None:
                continue
            est = 0.01 * float(h_["est_cm"])
            h0_ = float(T[arms[0]][k]["h0"])
            # 测得的高度低于 h0 时只在原占地已退化（widened）时修正（与 head_fp_measured 相同）
            lower = bool(T[arms[0]][k]["fp"].get("widened")) and FP_REHEIGHT_MIN < est <= h0_ - FP_REHEIGHT_MIN
            if est < h0_ + FP_REHEIGHT_MIN and not lower:
                continue
            lo_, hi_ = heights[k] if heights.get(k) else (100.0 * h0_, 100.0 * h0_)
            d_ = 100.0 * est - 0.5 * (float(lo_) + float(hi_))
            rng = [round(float(lo_) + d_, 1), round(float(hi_) + d_, 1)]
            try:
                hf_ = {a_: height_fields(svc.calib, a_, masks[k], rng) for a_ in arms}
            except ValueError:
                continue
            if any(f_["fp"]["widened"] for f_ in hf_.values()):
                continue
            for a_, f_ in hf_.items():
                T[a_][k].update(f_)
            res["warnings"] = res["warnings"] + [
                f"{k}：plan 的高度 {heights.get(k)} cm 按影子检查测得的 {est * 100:.1f} cm 修正为 {rng} cm（选格、避障与抓取高度都按修正后的值）"]
            heights[k] = rng
            fit_h[k] = est

    if shadow_out is not None:
        apply_heights(shadow_out["checks"])
    if models:
        # 任务开始时一次决定各件的放置位与放入方式（dest.assign_slots）：按头部图像的粗略占地（平放放不进任何空放置位的细长物体按立起后的
        # 占地）、plan 给出的放置位建议（hints）与“所用的臂在该放置位的各候选释放高度 / 倾角下有逆解”（release_reachable，必要条件，
        # 结果按 (臂, 放置位, 方式, 高度档) 缓存）统一分配；放不进、到不了的在这里报告（warnings）。执行时各件只对预定的放置位做完整规划，
        # 与预定不符时才局部重新决定（_take：闭环实测尺寸不符、预定的放置位规划不通过，事件 slot_redecided；受 PLAN_BUDGET_S 约束）
        res["slots"] = {}
        t_dec = time.time()
        reach_cache: dict = {}                              # (臂, 容器, 放置位序号, mode, 方向, 高度档) → 释放位是否可达

        def stand_fp(k: str):
            """第 k 件立起后的占地 (宽, 厚)；不能立起（捏取、不够细长、过长）时为 None。判据与执行时相同（_take 的 select_slot）。"""
            o_, t_ = by_name[k], T[chosen.get(k) or arms[0]][k]
            fp_ = t_["fp"]
            L_, W_, T_ = float(fp_["length"]), float(fp_["width"]), float(t_["h0"])
            if pinch_like(o_) or not can_stand_fp(k, L_, W_, T_):
                return None
            return (min(L_, W_), T_)

        for c in models:
            items = []
            for k in names:
                if dest_of[k] != c:
                    continue
                t_k = T[chosen.get(k) or arms[0]][k]
                fp = t_k["fp"]
                L_, W_ = float(fp["length"]), float(fp["width"])
                rd_ = bool(by_name[k].get("round")) or max(L_, W_) < ROUND_FIT * min(L_, W_)
                if rd_:                                     # 圆形物体直径取头部占地的短边（长边含斜视的侧面，见 fit_size）
                    L_ = W_ = min(L_, W_)
                items.append({"name": k, "length": L_, "width": W_, "round": rd_, "hint": hints.get(k), "upright": stand_fp(k),
                              "long": max(float(fp["length"]), float(fp["width"])),
                              "slots": allow.get(k), "mode": "upright" if k in must_up else None})
            by_item = {it["name"]: it for it in items}
            slot_items.update(by_item)                      # 选格时判断“占用别人的放置位后对方是否还有去处”（_take 的 owner_stranded）

            def feasible(k: str, k_slot: int, mode_: str, alongs_, c=c, by_item=by_item) -> bool:
                """必要条件：所用的臂在该放置位的各候选释放高度 / 倾角下有逆解（release_reachable；不检查路径）。没有可用的臂时不限制。"""
                a_ = chosen.get(k)
                if a_ is None:
                    return True
                h_g0 = max(float(T[a_][k]["h0"]) - (FINGER_LEN - 0.01), 0.0)
                up_fp = by_item[k]["upright"] if mode_ == "upright" else None     # 立起后的占地 (宽, 厚)：决定开合方向（同 _slot_place）
                key = (a_, c, k_slot, mode_, tuple(str(x) for x in alongs_), round(h_g0 if mode_ == "flat" else by_item[k]["long"], 2),
                       None if up_fp is None else (round(float(up_fp[0]), 3), round(float(up_fp[1]), 3)))
                if key not in reach_cache:
                    reach_cache[key] = bool(release_reachable(svc, a_, dests[a_][c], k_slot, list(alongs_), h_g0,
                                                              upright_len=by_item[k]["long"] if mode_ == "upright" else None, upright_fp=up_fp))
                return reach_cache[key]

            d_c = dests[arms[0]][c]                           # plan 中 inside 给出的物体所在的格不参与分配
            d_occ = dict(d_c, slots=[dict(s_, occupied=s_["id"] in occupied[c]) for s_ in d_c["slots"]])
            cands: dict = {}                                # 各件的全部候选（放置位、平放 / 立起、是否 tentative），写入结果供核对
            got = dst.assign_slots(d_occ, items, feasible=feasible, options_out=cands)
            for it in items:
                g = got[it["name"]]
                assigned[it["name"]] = None if g is None else g["id"]
                modes[it["name"]] = None if g is None else g["mode"]
                info_ = {"id": None if g is None else g["id"], "along": None if g is None else g["along"],
                         "alongs": None if g is None else (g.get("alongs") or [g["along"]]),
                         "tentative": None if g is None else bool(g["tentative"]), "mode": None if g is None else g["mode"],
                         "reachable": None if g is None else True,
                         "size_cm": [round(it["length"] * 100, 1), round(it["width"] * 100, 1)],
                         "candidates": cands.get(it["name"], [])}
                if it["name"] in fit_h:                      # 选格尺寸按影子检查测得的高度重求（apply_heights）
                    info_["size_height_cm"] = round(fit_h[it["name"]] * 100, 1)
                if slot_level(it["name"]) is not None:       # 分配到的格的放置顺序等级（模型声明时才有；只作报告）
                    info_["order"] = slot_level(it["name"])
                if g is not None and g["tentative"]:
                    # tentative：按头部粗略占地留足余量放不进，只是不留余量（或建议的格）才放得进；执行时按实测尺寸确认，可能改选或放不进
                    res["warnings"] = res["warnings"] + [
                        f"{it['name']}：分配到放置位 {g['id']}（{'立起' if g['mode'] == 'upright' else '平放'}）是试探性的：按头部粗略占地"
                        f"{'（按影子检查测得的高度 %.1f cm 重求）' % (fit_h[it['name']] * 100) if it['name'] in fit_h else ''} "
                        f"{it['length'] * 100:.1f} × {it['width'] * 100:.1f} cm 留足余量放不进，执行时按实测尺寸确认，可能改选或放不进"]
                h_ = it.get("hint")
                if h_ is not None and (g is None or g["id"] != h_):
                    # 模型或用户建议的放置位没有被采用：说明原因（尺寸放不进 / 已占用 / 所用的臂到不了 / 留给了只有它放得进的物体）
                    k_h = next((i_ for i_, s_ in enumerate(d_occ["slots"]) if s_["id"] == h_), None)
                    why_h = dst.hint_reason(d_occ, h_, it["length"], it["width"], it["round"]) if k_h is None or d_occ["slots"][k_h].get("occupied") \
                        or (dst.along_margin(d_occ["slots"][k_h], it["length"], it["width"], None, it["round"]) < 0 and
                            max(dst.along_margin(d_occ["slots"][k_h], it["length"], it["width"], a2, it["round"]) for a2 in ("axis", "across")) < 0) else \
                        (f"{chosen.get(it['name'])} 臂到不了放置位 {h_} 上方的释放位（各候选高度 / 倾角都没有逆解）"
                         if not feasible(it["name"], k_h, "flat", [None]) else f"放置位 {h_} 留给了其他物体（放入的件数最多的分配）")
                    info_["hint"], info_["hint_why"] = h_, why_h
                    res["warnings"] = res["warnings"] + [f"{it['name']}：建议的放置位 {h_} 没有采用（{why_h}）" + ("" if g is None else f"，改用 {g['id']}")]
                if g is None:
                    fit_any = bool(dst.slot_fits(d_occ, it["length"], it["width"], 0.0, it["round"])) or \
                        (it["upright"] is not None and bool(dst.slot_fits(d_occ, it["upright"][0], it["upright"][1], 0.0)))
                    info_["why"] = ("按头部图像的粗略占地，平放、立起都放不进任何空放置位" if not fit_any else
                                    "放得进的空放置位所用的臂都到不了，或已分配给其他物体")
                    if it["name"] in place_rules:
                        pr_ = place_rules[it["name"]]
                        info_["why"] += f"（{pr_['source']}限定：格 {pr_['slots'] if pr_['slots'] is not None else '不限'}" \
                                        f"{'、必须立起' if pr_['upright'] else ''}）"
                    res["warnings"] = res["warnings"] + [f"{it['name']}：{c} 中没有分配到放置位（{info_['why']}）；执行时按实测尺寸再判断"]
                res["slots"][it["name"]] = info_
        res["decide_s"] = round(time.time() - t_dec, 2)
        lap("decide")

        # 预计各件放入后是否高出沿口（dest.rise_above_rim：只用任务开始时的信息，即 plan 的高度范围、round、头部粗略占地、上面的分配与
        # 模型的内底 / 沿口），写入只规划的返回值 rise 供核对；排序不使用（按 order.py 的阻挡代价，见 place_of）
        for k in [o["name"] for o in objects]:
            c = dest_of[k]
            if c not in models:
                continue
            a_ = chosen.get(k) or arms[0]
            o_ = by_name[k]
            fp, t_ = T[a_][k]["fp"], T[a_][k]
            L_, W_ = float(fp["length"]), float(fp["width"])
            rd_ = bool(o_.get("round")) or max(L_, W_) < ROUND_FIT * min(L_, W_)
            if rd_:
                L_ = W_ = min(L_, W_)
            hc_ = heights.get(k)                            # plan 的高度范围（按影子检查测得的高度修正后，见 apply_heights）
            h_rng = (0.01 * float(hc_[0]), 0.01 * float(hc_[1])) if hc_ else (float(t_["h0"]), float(t_.get("h_up", t_["h0"])))
            T_ = float(t_["h0"])
            stand = None if (pinch_like(o_) or not can_stand_fp(k, L_, W_, T_)) else T_
            d_c = dests[arms[0]][c]
            rise[k] = dst.rise_above_rim(dict(d_c, slots=[dict(s_, occupied=s_["id"] in occupied[c]) for s_ in d_c["slots"]]), L_, W_, h_rng,
                                         slot_id=assigned.get(k), round_obj=rd_, upright_thick=stand, upright=modes.get(k) == "upright")
        res["rise"] = {k: dict(v, container=dest_of[k]) for k, v in rise.items()}
        # 分配之后重新排序：分配之前的第一次排序没有放置几何（各件的阻挡代价为 0）
        plan, tasks, diff0 = rank([o["name"] for o in objects], [])
        names = [objects[i]["name"] for i in plan["order"]]
        res.update(order=names, arms={k: chosen[k] for k in names}, difficulty=diff0, order_cost=cost_names(plan),
                   reordered=[dict(x, name=objects[x["task"]]["name"]) for x in plan["reordered"]],
                   skipped=[{"name": objects[s_["task"]]["name"], "reason": s_["reason"], "arms": why[objects[s_["task"]]["name"]]}
                            for s_ in plan["skipped"]])

        # 只规划与执行一致（2026-11-24 起）：按执行顺序累积已放入物体的预计顶端（与放入后 placed_entry 的登记规则相同），复查后续各件在预定
        # 放置位上方的搬运高度（poses.carry_plan，与执行时相同）：被先放入的物体抬高、且在该高度没有逆解（release_reachable）时为冲突。
        # 先把它排到挡住它的物体之前（加入 before 约束，冲突件数减少时采用），仍冲突的在 warnings 中说明。此前只按任务开始时的托盘检查
        # （feasible），2026-11-24 实机（任务 154013）水瓶在其余各件放入后，容器上方的释放位被抬到 TCP 35.2 cm、不可达，只规划时没有发现
        def release_conflicts(order_: list) -> list:
            out_ = []
            for c in models:
                pred = {sid_: (info["name"], float(info["top"])) for sid_, info in occupied[c].items() if info.get("top") is not None}
                for k in order_:
                    if dest_of.get(k) != c or assigned.get(k) is None:
                        continue
                    a_ = chosen.get(k) or arms[0]
                    d_ = dests[a_][c]
                    i_s = next(i for i, s_ in enumerate(d_["slots"]) if s_["id"] == assigned[k])
                    n_ = svc.calib.table_n[a_]
                    obs_ = []
                    for sid2, (nm2, top2) in pred.items():
                        s2 = next(x for x in d_["slots"] if x["id"] == sid2)
                        if top2 > float(s2["rim_lo"]):
                            obs_.append(dst.placed_obstacle(f"{nm2}（预计已放入 {c}）", s2, top2 + TOP_MARGIN, n_))
                    if obs_:
                        up_ = modes.get(k) == "upright"
                        long_ = max(float(T[a_][k]["fp"]["length"]), float(T[a_][k]["fp"]["width"]))
                        h_g0 = max(float(T[a_][k]["h0"]) - (FINGER_LEN - 0.01), 0.0)
                        hb_ = 0.5 * long_ + UPRIGHT_MARGIN if up_ else h_g0
                        carry, _, hit = carry_plan(svc, a_, T[a_][k]["foot"], hb_, d_, 0, obs_, extent=long_, slot=i_s)
                        base = carry_plan(svc, a_, T[a_][k]["foot"], hb_, d_, 0, (), extent=long_, slot=i_s)[0]
                        if hit and carry > base + 1e-3:
                            alongs_ = (res["slots"].get(k) or {}).get("alongs") or [None]
                            if not release_reachable(svc, a_, d_, i_s, alongs_, h_g0, upright_len=long_ if up_ else None, heights=[carry],
                                                     upright_fp=(slot_items.get(k) or {}).get("upright") if up_ else None):
                                out_.append({"name": k, "container": c, "slot": assigned[k], "carry_cm": round(carry * 100, 1),
                                             "by": list(dict.fromkeys(h_.split("（")[0] for h_ in hit))})
                    pred[assigned[k]] = (k, predicted_top(k, a_, d_["slots"][i_s]))
            return out_

        conf = release_conflicts(names)
        tried_ = set()
        while conf:                                         # 逐条加入“被挡者在前”的约束：冲突件数减少才保留；成环或没有改善时撤销这一条
            cand = next(((cf["name"], j) for cf in conf for j in cf["by"] if j in by_name and j != cf["name"] and (cf["name"], j) not in tried_
                         and [cf["name"], j] not in [list(b) for b in before]), None)
            if cand is None:
                break
            tried_.add(cand)
            before_0 = [list(b) for b in before]
            before = before_0 + [list(cand)]
            try:
                plan2, _, diff2 = rank([o["name"] for o in objects], [])
                names2 = [objects[i]["name"] for i in plan2["order"]]
                conf2 = release_conflicts(names2)
            except ValueError:                              # 与 plan 的 before 等硬约束成环：不调整
                conf2 = None
            if conf2 is not None and len(conf2) < len(conf):
                names, conf = names2, conf2
                res.update(order=names, arms={k: chosen[k] for k in names}, difficulty=diff2, order_cost=cost_names(plan2),
                           reordered=[dict(x, name=objects[x["task"]]["name"]) for x in plan2["reordered"]],
                           skipped=[{"name": objects[s_["task"]]["name"], "reason": s_["reason"], "arms": why[objects[s_["task"]]["name"]]}
                                    for s_ in plan2["skipped"]])
                res["warnings"] = res["warnings"] + [f"调整顺序：{cand[0]} 排在 {cand[1]} 之前（{cand[1]} 放入后 {cand[0]} 的搬运高度没有逆解）"]
            else:
                before = before_0
        res["release_conflicts"] = conf
        res["warnings"] = res["warnings"] + [
            f"{cf['name']}：在 {cf['by']} 放入之后，{cf['container']} 放置位 {cf['slot']} 上方的搬运高度 TCP {cf['carry_cm']} cm 没有逆解"
            f"（只规划按执行顺序预计；执行时可能改用降低的释放位、侧向抓取，或放不进）" for cf in conf]
        lap("conflicts")
    res["holds"] = hold_reasons(res, [o["name"] for o in objects])
    timing["t_prep_end"] = round(time.time(), 3)
    timing["prep_s"]["total"] = round(timing["t_prep_end"] - t0, 3)
    res["timing"] = timing
    if execute == "if_clean" and res["holds"]:              # 有须先由模型 / 用户处理的问题：不运动，按只规划的结果返回
        res["held"] = True
        timing["t_end"] = round(time.time(), 3)
        return res
    if not execute or not names:                            # 只规划，或没有一项可执行（两条臂都够不到）：不运动、不新建任务记录
        timing["t_end"] = round(time.time(), 3)
        return res
    import viz

    rec = svc.rec
    policy = sig.policy_of(svc)                             # 内部恢复的开关（缺省全部开启；do 的 recovery_mode=immediate 时全部关闭）
    title = f"放进 {containers[0]['name']}（{len(objects)} 件）" if len(containers) == 1 else f"{len(objects)} 件放进 {len(containers)} 个容器"
    timing.update(t_start_run=round(time.time(), 3), t_first_motion=None, objects=[])
    rec.start_run(kind, title, request={"objects": objects, "containers": containers,
                                        "tasks": [dict({"pick": k, "place_in": c}, **({"slot": hints[k]} if hints.get(k) is not None else {})) for k, c in dest_of.items()],
                                        "obstacles": extras, "cavities": idle_cavs, "inside": inside_objs,
                                        "before": [list(b) for b in before]},
                  instruction=instruction)
    for k_n, d_n in reg_notes:                              # 登记阶段的事件（point_relocated / obstacle_mask_rejected）
        rec.event(k_n, **d_n)
    rec.scene(svc.snap_image(sid, "head"), [{"name": k, "role": "container" if k in box_check or k in parent_of else "obstacle" if k in extra_names else "object",
                                              "contour": viz.contour(m, eps=1.5)} for k, m in masks.items()])
    rec.plan({"order": names, "arms": res["arms"], "feasible": feas, "plan_s": res["plan_s"], "skipped": res["skipped"],
              "targets": {k: {"h0": T[chosen.get(k) or arms[0]][k]["h0"], "h_up": T[chosen.get(k) or arms[0]][k]["h_up"]} for k in T[arms[0]]},
              "reordered": [dict(x, name=objects[x["task"]]["name"]) for x in plan["reordered"]]})
    if "checks" in res or "checks_error" in res:            # 影子检查的结果
        rec.event("shadow_checks", checks=res.get("checks"), error=res.get("checks_error"), seconds=res.get("checks_s"),
                  requests=res.get("checks_requests"), warnings=None if shadow_out is None else shadow_out["warnings"],
                  heights_fixed={k: round(v * 100, 1) for k, v in fit_h.items()} or None)
    for c_ in parent_of:                                    # 登记时各格的开口测量（含两视角回退、重新拍摄后重测的记录）
        if c_ in cav_meas:
            rec.event("opening", name=c_, reason="登记", **opening.summary(cav_meas[c_]))
    if remeasure is not None:
        rec.event("opening_remeasure", **remeasure)
    # 准备阶段的时间戳（各次 take 的见其名下的 timing 事件，全部汇总在任务结束结果的 timing 中）
    rec.event("timing", stage="prep", **{k: v for k, v in timing.items() if k not in ("t_first_motion", "objects")})
    # boxes：臂 → {容器名称: 该臂基座系中的容器估计}；drops：容器名称 → 已放入的件数（下一件在容器内的落点序号）
    done, results, error, last, boxes, skipped_run = [], [], None, None, {a: {} for a in arms}, []
    relocated: dict = dict(moved_at_register)               # 重新拍摄后被移动的物体 → 新的头部图像像素点（随结果返回；含登记时按文本提示找到的）
    pick_names = {o["name"] for o in objects}
    same_inst = {frozenset((k, x["with"])) for k, ck in (res.get("checks") or {}).items() if k in pick_names
                 for x in (ck.get("point") or {}).get("overlap") or []
                 if x.get("with") in pick_names and (float(x.get("point_px", 1e9)) <= shadow.SAME_POINT_PX or float(x.get("iou", 0.0)) >= SAME_INST_IOU)}
    dup_reg: dict = {}                                      # 重新拍摄时因与另一件登记在同一实例而找不到的物体 → 另一件：不再作为相邻物体登记
    drops = {c_["name"]: 0 for c_ in containers}
    rel_snaps: dict = {}                                    # 放进普通容器的物体 → (臂, 松开后腕部图像的 snap_id)（snap_after_release）
    rel_jobs: list = []

    def snap_after_release(k_: str, a_: str) -> None:
        """后台线程：等待 RELEASE_SNAP_S 后拍摄臂 a_ 的腕部图像，记入 rel_snaps（失败时记为 (臂, None, 原因)）。不阻塞后续运动。"""
        def job():
            try:
                time.sleep(RELEASE_SNAP_S)
                rel_snaps[k_] = (a_, svc.cmd_snap([f"{a_}_wrist"])["snap_id"], None)
            except Exception as e_:  # noqa: BLE001
                rel_snaps[k_] = (a_, None, f"{type(e_).__name__}: {e_}"[:160])
        th = threading.Thread(target=job, name=f"release-snap-{k_}", daemon=True)
        th.start()
        rel_jobs.append(th)
    home_sid = sid                                          # 最近一次两臂都在 home 时的拍摄：放入格之前的参照图像（cavity_check）

    def model_boxes() -> None:
        """带模型的放置目标不需要观察：boxes 中直接填入其外形（作为障碍物与任务记录使用）。"""
        for a_ in arms:
            for c, d_ in dests[a_].items():
                boxes[a_][c] = {"centre": d_["centre"], "axis": d_["axis"], "length": d_["length"], "width": d_["width"],
                                "height": d_["rim_max"], "height_upper": d_["rim_max"], "model": d_["model"]}

    model_boxes()

    def cavity_boxes() -> None:
        """格的开口已测量：boxes 中直接填入各臂的估计（没有测到时为 None，放进该格的物体不抓取）。"""
        for c, m_ in cav_meas.items():
            for a_ in arms:
                boxes[a_][c] = m_["est"].get(a_)

    cavity_boxes()

    def home(a):
        go_home(svc, a, lim.max_speed)                      # 空载

    def stop_terminal(entry: dict, trigger: str) -> None:
        """把该物体的这一次失败记录（skipped_run 中的项，原地更新）转为终止失败，作为本次任务的 error 返回（调用方随即结束任务循环）。
        内部恢复关闭（immediate，SAIL 条件 b）或当场恢复一次之后（once，条件 d）使用。"""
        nonlocal error
        entry.update(sig.terminal(entry, trigger))
        error = dict(entry)
        rec.event("terminal_failure", name=entry["name"], event_id=entry["event_id"], failure_type=entry["failure_type"],
                  trigger=entry["trigger"], details=entry["details"])

    def once_arm(name: str, a: str, kind: str, msg: str) -> Optional[str]:
        """条件 d（RecoveryPolicy.recover_once）第一次失败后当场恢复所用的臂，规则与 internal 相同：没有夹到 / 脱落、搬运被拒已放回时
        原臂重试（同 retry_now）；其余按 retry_list（规划不通过且另一条臂可达时换臂）。此刻没有物体被搬走，retry_list 不给出
        “其后有物体被搬走”的原臂重试。不给出时返回 None（不再恢复，交给调度器）。"""
        if kind == "miss" or "物体已放回原处并松开" in msg:
            return a
        again = retry_list({name: fails[name]}, done, retried, feas)
        return again[0][1] if again else None

    def skip(name, a, msg, kind, deferred: bool = False, exc: Optional[BaseException] = None) -> bool:
        """没有夹持物体时跳过这一件：竖直抬高 8 cm（不可达且当前不够高时返回 False，停止任务）。
        kind：失败的类别（"miss" 没有夹到 / 脱落、"plan" 规划或路径检查不通过、"other"），决定之后是否重试（见 retry_list）。
        没有夹到 / 脱落，或夹起后搬运被拒、已放回原处的（与其他物体是否已放入无关的失败）：立即重试一次（RETRY_NOW），不排到队尾。
        2026-11-24 实机任务 220418：水瓶没有夹到、细长遥控器搬运被拒放回，重试排在其余 4 件之后，托盘里已放入的物体挡住了两件的放入。
        deferred：第一次尝试的规划时间（PLAN_FIRST_S）用完、或预先规划判定不可行而没有接近（pre_skip）：先做其余物体，之后按 retry_list
        用完整预算重试一次（不立即重试：立即重试时托盘与周围物体都没有变化）。每次失败记为带类型的中间事件（signals.failure，事件 code_failure）；
        内部恢复关闭（RecoveryPolicy.stop_on_first_failure，SAIL 条件 b）时这一次失败即为终止失败，任务到此返回。
        recover_once（条件 d）时第一次失败按 once_arm 当场恢复一次（先归位、重新拍摄，见任务循环中的 once_ready），恢复后再失败或没有可用的
        恢复即为终止失败，任务到此返回。"""
        nonlocal error, retry_now
        attempt = sig.failure(name, a, msg, kind, exc, deferred=bool(deferred))
        skipped_run.append(attempt)
        fails[name] = {"arm": a, "kind": kind, "n_done": len(done), "deferred": bool(deferred)}    # 最近一次失败：retry_list 按其类别与之后搬走的件数判断
        if deferred:
            rec.event("plan_deferred", name=name, reason=msg[:200])
        if policy.retry_now and RETRY_NOW and (kind == "miss" or "物体已放回原处并松开" in msg) and name not in retried and name not in done \
                and name not in pending:
            retried.add(name)
            pending.append(name)
            retry_now = name
            rec.event("retry_now", name=name, fail_kind=kind, reason=msg[:160])     # 字段不能叫 kind：与 Recorder.event 的事件类型参数重名（TypeError）
        logging.getLogger("rb_server").warning("[%s] %s 未放入（%s）：%s", a, name, kind, msg)          # 诊断：每次失败写入 server.log
        bs = blockers_in(msg, name, [o["name"] for o in objects]) if kind == "plan" else []
        attempt["details"]["blockers"] = bs
        blocked[name] = set(bs)
        rec.event("code_failure", name=name, event_id=attempt["event_id"], fail_kind=kind, failure_type=attempt["failure_type"],
                  type_source=attempt["type_source"], details=attempt["details"])
        if bs:
            rec.event("blocked_by", name=name, blockers=bs)
        p6 = np.asarray(svc.arm(a).get_pose(), float)
        try:
            T6 = gg.pose_to_T(p6)
            tcp = svc.calib.tcp_of(a, p6)
            h_tcp = float(svc.calib.height_of(a, tcp))
            top = max([float(o_["h_up"]) for o_ in (svc.path_obstacles or [])] + [0.0])
            if h_tcp < top + 0.05:                          # 当前不够高：先抬高（姿态由求解选择），不可达时直接回 home
                retreat(svc, a, tcp + min(0.08, max(0.0, svc.lim.max_tcp_height - h_tcp)) * svc.calib.table_n[a], T6[:3, :3], svc.lim.max_speed)
        except Exception as e2:  # noqa: BLE001
            error = sig.terminal(dict(attempt, error=f"{msg}；退出失败：{type(e2).__name__}: {e2}"[:400]), "exit_failed")
            return False
        if policy.stop_on_first_failure:
            stop_terminal(attempt, "first_typed_failure")
            return False
        if policy.recover_once:
            if name in retried:                             # 已当场恢复过一次
                stop_terminal(attempt, "internal_recovery_once_failed")
                return False
            arm_ = once_arm(name, a, kind, msg)
            if policy.mode == "abc_once":
                # 同一预算只做一次恢复。按既有放置约束，排除试过的格和其他物体预留的格。
                action = "replan"
                tried = set(attempt["details"].get("slots_tried") or [])
                if tried and attempt["failure_type"] in ("transfer_path_infeasible", "planning_budget_exhausted"):
                    dest_retry, opts = slot_inputs(name, a, done)
                    available = {s["id"] for s in (dest_retry or {}).get("slots", []) if not s.get("occupied")}
                    alternatives = available - tried - set(opts.get("avoid", ()))
                    if alternatives:
                        allow[name] = alternatives
                        hints[name] = None
                        assigned[name] = None
                        action, arm_ = "change_slot", a
                        attempt["details"]["candidate_slots"] = sorted(alternatives)
                if arm_ is None:
                    action = "give_up"
                    attempt["details"]["once_recovery"] = "没有适用的安全换臂、重规划或换格方案"
                attempt["details"]["internal_action"] = action
                rec.event("internal_recovery", name=name, action=action, arm=arm_, failure_type=attempt["failure_type"])
            if arm_ is None:
                stop_terminal(attempt, "first_typed_failure")
                return False
            retried.add(name)
            chosen[name] = arm_
            if name not in pending:
                pending.append(name)
            retry_now = name                                # 任务循环先归位、重新拍摄，再接着处理它（同 retry_now）
            rec.event("retry_once", name=name, arm=arm_, switch=arm_ != a, fail_kind=kind, reason=msg[:160])
        return True

    def cavity_check(sid_after: str) -> None:
        """本次放进格的物体（filled 中 source 为 "release"、尚未检查的）：按放入前后两次拍摄（两臂都在 home）的三路图像确认格里
        多了东西，并判断物体是否已落到沿口以下（opening.cavity_state）。格的内底未知：物体松开后落到多深只能由图像判断；只按松开时
        的位置登记时，落进深筒的物体仍被当作高出沿口约一个物体长度的障碍物，相邻的格放不进（2026-11-18 的实际布局：两个圆筒
        相距 0.9 cm，前圆筒里的物体登记为高出沿口 2 cm 时，夹爪水平向后圆筒下放的全部姿态都被拒绝）。
        是否伸出沿口由 opening.protrude 判断（"protrude"：yes / no / unknown，"protrude_basis"：prior / image）：物体竖直尺寸的下限高于
        沿口时必然伸出（先验）；看到物体表面时按其最高处（至少两个视角、重合度 ≥ TRI_MIN、低于 / 高于沿口 BELOW_MARGIN 以上）；看不到
        物体表面时，沿口以上的柱体在至少两个视角中看得到、没有两个视角一致的物体本身变化、明暗变化也少、物体与背景可区分且不疑似透明，
        并且物体的竖直尺寸不超过沿口高度（内底不会低于桌面）时判为没有伸出。判为没有伸出（"below_rim"）时不再登记为障碍物；
        其余情况保持按松开时的位置计的高度上界。出错只记录事件。"""
        for cav, items in filled.items():
            for it in items:
                if it.get("source") != "release" or it.get("checked"):
                    continue
                it["checked"] = True
                try:
                    st = opening.cavity_state(svc, it["before"], sid_after, cav_meas[cav]["est"], z_max=max(it["top"] - it["rim"], 0.0) + 0.02,
                                              obj_mask=masks.get(it["name"]))
                    # 物体竖直尺寸的估计（立起放入为长边，平放为高度上界；与松开时登记的上界相同）与是否疑似透明（闭环实测的长边明显小于
                    # 头部粗略占地的短边：闭环只看到瓶盖等不透明部分）
                    r_t = next((x for x in reversed(results) if x.get("name") == it["name"] and x.get("released")), None)
                    v_hi, see = float(it["vert_min"]), False
                    if r_t is not None:
                        e_t = r_t["estimate"]
                        v_hi = max(v_hi, long_side(it["name"], r_t) if r_t.get("upright")
                                   else float(e_t.get("height_upper") or e_t.get("height") or 0.0))
                        fp_t = (T.get(r_t.get("arm")) or {}).get(it["name"], {}).get("fp")
                        if fp_t is not None:
                            see = max(float(e_t["length"]), float(e_t["width"])) < opening.SEE_THROUGH * min(float(fp_t["length"]), float(fp_t["width"]))
                    pr = opening.protrude(st, it["rim"], it["vert_min"], v_hi, see_through=see)
                except Exception as e_s:  # noqa: BLE001
                    rec.event("cavity_check_failed", name=it["name"], cavity=cav, error=f"{type(e_s).__name__}: {e_s}"[:200])
                    continue
                top0, sf, col = it["top"], st["surface"], st.get("column")
                below = pr["protrude"] == "no"
                if below:
                    it["top"] = None
                it["state"] = {"occupied": st["occupied"], "views": st["views"], "area_cm2": round(st["area"] * 1e4, 1),
                               "surface": None if sf is None else {"views": sf["views"], "score": sf["score"],
                                                                   "height_cm": round(sf["height"] * 100, 1), "top_cm": round(sf["top"] * 100, 1)},
                               "protrude": pr["protrude"], "protrude_basis": pr["basis"], "protrude_why": pr["why"],
                               "vert_cm": [round(float(it["vert_min"]) * 100, 1), round(v_hi * 100, 1)], "rim_cm": round(float(it["rim"]) * 100, 1),
                               "see_through": see, "column": None if col is None else {k: col[k] for k in ("seen2", "support", "support_cm", "changed", "distinct")},
                               "below_rim": below, "top_cm": None if it["top"] is None else round(it["top"] * 100, 1),
                               "top_min_cm": None if pr["top_min"] is None else round(pr["top_min"] * 100, 1),
                               "top_release_cm": round(top0 * 100, 1)}
                rec.event("cavity_check", name=it["name"], cavity=cav, **it["state"])

    def top_check(c: str, d0: dict, occ_: dict, sid_, sid_before, sid_after: str) -> None:
        """刚放进带模型托盘、登记为高出沿口（顶端高于该格沿口最低处）的物体：按放入前后两次拍摄（两臂都在 home）的三路图像判断它是否真的
        伸出沿口（opening.cavity_state / protrude，与没有模型的格的 cavity_check 相同的判据；格的开口取模型的放置位、沿口取最低处）。
        判为没有伸出时把登记的顶端降到沿口最低处（之后不再作为障碍物）；伸出或判断不了时不改动。
        立起放入的物体另按落定模型的候选状态核对（2026-11-25 起，事件的 "decided"）：
          "below_rim"   图像判为没有伸出，且物体在该格内几何上可以低到沿口：降到沿口最低处；
          "impossible"  图像判为没有伸出，而物体在该格内几何上的最低顶端高于沿口：不采用，保持原登记；
          "slid"        测得的顶端与“滑倒后斜躺”的某个候选状态相符（settle.choose）：降到该状态的顶端上界；
          "ambiguous"   相符但分辨不出是否滑倒（落定模型直立、重合度低、长短边两类斜躺都相符）：保持原登记；
          "measured"    多视角重合度不低于 TOP_IMG_SCORE：按测得的高度登记（不低于几何上的最低顶端）；只用于立起放入的物体，平放的物体
                        不按测得的高度调低（2026-12-01 起，见 slot_top_decide）；
          "kept"        其余（测得值低于全部候选：测量低估；高于斜躺的候选：仍立着；没有测到表面）：保持原登记。
        2026-11-24 实机（任务 154013）：灰色眼镜盒（161 × 62 × 33 mm）立起放进 2 号格（165.5 × 87.5 mm）后倒下平躺，落定模型判为直立，按长边
        登记为顶端 19.4 cm；水瓶去相邻圆格的释放位因此被抬到 TCP 35.2 cm，不可达。"""
        info = occ_.get(sid_)
        if info is None or sid_before is None:
            return
        s_ = next(x for x in d0["slots"] if x["id"] == sid_)
        rim_ = float(s_["rim_lo"])
        top0 = float(info["top"])
        if top0 <= rim_:
            return
        r_t = next((x for x in reversed(results) if x.get("name") == info["name"] and x.get("released")), None)
        if r_t is None:
            return
        e_t = r_t["estimate"]
        dims = [float(e_t.get(k_) or 0.0) for k_ in ("length", "width", "height")]
        # 竖直尺寸的下限：立起放入的物体可能倒下，取最短的一边；平放的取闭环估计的高度
        v_lo = min([d_ for d_ in dims if d_ > 0] or [0.0]) if r_t.get("upright") else float(e_t.get("height") or 0.0)
        v_hi = top0 - float(s_.get("floor_h") or 0.0)
        see = False
        fp_t = (T.get(r_t.get("arm")) or {}).get(info["name"], {}).get("fp")
        if fp_t is not None:
            see = max(float(e_t["length"]), float(e_t["width"])) < opening.SEE_THROUGH * min(float(fp_t["length"]), float(fp_t["width"]))
        est = {"centre": s_["centre"], "axis": s_["axis"], "length": s_["length"], "width": s_["width"], "height": rim_}
        try:
            st = opening.cavity_state(svc, sid_before, sid_after, {arms[0]: est}, z_max=max(top0 - rim_, 0.0) + 0.02, arms=tuple(arms),
                                      obj_mask=masks.get(info["name"]))
            pr = opening.protrude(st, rim_, v_lo, v_hi, see_through=see)
        except Exception as e_s:  # noqa: BLE001
            rec.event("slot_top_check_failed", name=info["name"], container=c, slot=sid_, error=f"{type(e_s).__name__}: {e_s}"[:200])
            return
        sf = st.get("surface")
        # 立起放入的物体按落定模型的各候选状态核对（placed_entry 的 "cands"）：规则见 slot_top_decide
        dec = slot_top_decide(top0, rim_, pr["protrude"], sf, info.get("cands"), upright=bool(r_t.get("upright")))
        picked, how, t_min = dec["picked"], dec["decided"], dec["top_min"]
        info["top"] = dec["top"]
        foot_new = checked_foot(info.get("foot"), how, picked, s_, info["top"] < top0)
        if foot_new is not None:
            info["foot"] = foot_new
        if how == "slid" and info["top"] < top0:
            info["settled"] = "slid"
        rec.event("slot_top_check", name=info["name"], container=c, slot=sid_, protrude=pr["protrude"], basis=pr["basis"], why=pr["why"],
                  upright=bool(r_t.get("upright")), top_before_cm=round(top0 * 100, 1), top_cm=round(float(info["top"]) * 100, 1),
                  rim_cm=round(rim_ * 100, 1), vert_cm=[round(v_lo * 100, 1), round(v_hi * 100, 1)], see_through=see,
                  surface=None if sf is None else {"views": sf["views"], "score": sf["score"], "top_cm": round(sf["top"] * 100, 1)},
                  decided=how, top_min_cm=None if t_min is None else round(t_min * 100, 1),
                  picked=None if picked is None else {"walls": picked["walls"], "top_cm": round(picked["top"] * 100, 1),
                                                      "top_lo_cm": round(picked["top_lo"] * 100, 1),
                                                      "reach_cm": [round(v_ * 100, 1) for v_ in picked["reach"]]})

    def slot_check(sid_after: str) -> None:
        """本次放进带模型托盘的物体（occupied 中 source 为 "release"、尚未核对的）：按放入前后两次拍摄（两臂都在 home）的头部与腕部图像
        核对它实际在哪个格（opening.openings_changed：各格的开口投影到各视角，统计发生变化的比例）。
          记录的格发生变化的比例 ≥ opening.OCC_MIN：与记录一致（"ok"）；但记录的格低于 SLOT_SWAP_MIN、另一个当时空着的格不低于 SLOT_SWAP_MIN
          且不低于记录的格的 SLOT_SWAP_RATIO 倍（视角条件同下）时判为错位。
          记录的格没有变化，而另一个当时空着的格的比例 ≥ OCC_MIN 且不低于记录的格的 2 倍、并且至少两个视角都如此（只有一个视角看得到
          该格时比例须 ≥ 2 × OCC_MIN）：物体实际在那个格（"mismatch"，多个时取比例最大者）。改判会把记录的格恢复为空格，证据不足时不改。
          其余（各视角都看不到开口的一半、两处都没有变化）判断不了（"unknown"），不改动。
        不一致时更正占用登记（记录的格恢复为空格，实际所在的格标为已占用），顶端高度取“原登记值”与“实际所在格的内底 + 物体长边”中较高者
        （物体在该格中的姿态未知，按立着计：高于沿口时与其余已放入物体一样按该格的开口登记为障碍物），记事件 slot_mismatch，结果中带
        slot_actual。2026-11-19：细长遥控器记录在格 6、实际滑进格 1，之后格 6 被当作已占用、格 1 被当作空格。
        高出沿口的物体在斜视的头部图像中也盖住后方格的开口：记录的格本身有变化时一律判为一致，只在记录的格没有变化时才改判。出错只记录事件。
        核对格之后，登记为高出沿口的物体再按图像判断是否真的伸出沿口（top_check）。"""
        for c, occ_ in occupied.items():
            todo = [(sid_, info) for sid_, info in occ_.items() if info.get("source") == "release" and not info.get("checked")]
            if not todo:
                continue
            d0 = dests[arms[0]][c]
            ops = {s_["id"]: {"centre": s_["centre"], "axis": s_["axis"], "length": s_["length"], "width": s_["width"], "height": s_["rim_h"]}
                   for s_ in d0["slots"]}
            for sid_, info in todo:
                info["checked"] = True
                try:
                    sc = opening.openings_changed(svc, info["before"], sid_after, ops, arms[0], arms=tuple(arms))
                except Exception as e_s:  # noqa: BLE001
                    rec.event("slot_check_failed", name=info["name"], container=c, error=f"{type(e_s).__name__}: {e_s}"[:200])
                    continue
                score = {k_: v_["score"] for k_, v_ in sc.items()}
                s_r = score.get(sid_)
                state, actual = "unknown", None
                if s_r is not None:
                    cand = [k_ for k_, v_ in score.items() if k_ != sid_ and k_ not in occ_ and v_ is not None
                            and v_ >= max(opening.OCC_MIN, 2.0 * s_r)
                            and (sc[k_]["hits"] >= 2 or (sc[k_]["seen_views"] == 1 and v_ >= 2.0 * opening.OCC_MIN))]
                    if s_r >= opening.OCC_MIN:
                        # 记录的格有变化：只在另一个空格的变化明显更大（SLOT_SWAP_MIN 以上、且不低于记录的格的 SLOT_SWAP_RATIO 倍）时改判。
                        # 2026-12-01 20:06 实机：眼镜盒记录在 3 号格、实际落进 4 号格，比例 3 号 0.169、4 号 1.0，按“≥ OCC_MIN 即一致”判为 ok，
                        # 电视遥控器随后又被放进 4 号格
                        cand = [k_ for k_ in cand if score[k_] >= max(SLOT_SWAP_MIN, SLOT_SWAP_RATIO * s_r) and s_r < SLOT_SWAP_MIN]
                        state = "mismatch" if cand else "ok"
                    elif cand:
                        state = "mismatch"
                    if cand:
                        actual = max(cand, key=lambda k_: score[k_])
                rec.event("slot_check", name=info["name"], container=c, slot=sid_, state=state, actual=actual,
                          scores={str(k_): None if v_ is None else round(v_, 3) for k_, v_ in score.items()})
                if state != "mismatch":
                    top_check(c, d0, occ_, sid_, info.get("before"), sid_after)
                    continue
                s_a = next(s_ for s_ in d0["slots"] if s_["id"] == actual)
                r_t = next((x for x in reversed(results) if x.get("name") == info["name"] and x.get("released")), None)
                top_a = float(s_a["floor_h"]) + (long_side(info["name"], r_t) if r_t is not None else 0.0)
                del occ_[sid_]
                occ_[actual] = dict(info, top=max(float(info["top"]), top_a), moved_from=sid_)
                mm = {"name": info["name"], "container": c, "recorded": sid_, "actual": actual,
                      "changed": {"recorded": round(s_r, 3), "actual": round(score[actual], 3)}, "top_cm": round(occ_[actual]["top"] * 100, 1)}
                rec.event("slot_mismatch", **mm)
                res.setdefault("slot_mismatch", []).append(mm)
                if r_t is not None:
                    r_t.update(slot_actual=actual, slot_mismatch=True)
                top_check(c, d0, occ_, actual, info.get("before"), sid_after)

    def refresh(reason: str) -> dict:
        """两臂都在 home 时重新拍摄头部图像，更新未完成物体的头部掩码、目标描述 T、可达性与所用的臂。返回 {"ok": 是否完成, "updated": 描述
        已更新的物体, "lost": 找不到或不可达的物体}（换臂时据此决定是否沿用预先规划，见 start_pre）。此前头部图像只在开始时
        拍一次：物体被碰倒后仍按原来的直立模型抓取与避让（2026-11-17 水瓶倒下后两次在其上方 11.5 cm 处闭合）。
        与原掩码重合度不低于 RELOC_IOU_SAME 的物体不变；低于 RELOC_IOU_MOVED 的物体视为被移动，不再使用模型给的高度范围；
        找不到或移动后两条臂都不可达的物体记为失败，不再尝试。失败时记录事件并沿用原来的描述。"""
        nonlocal home_sid
        t_r = time.time()
        upd, moved, lost, kept = [], [], [], []
        try:
            sid2 = svc.cmd_snap()["snap_id"]
            cavity_check(sid2)
            slot_check(sid2)
            home_sid = sid2
            try:
                cm = None                                       # 各容器掩码之并：判断物体“已在容器内”
                for c_ in containers:
                    if filled.get(c_["name"]):                  # 已有物体的格：开口被物体挡住，沿用放入之前的掩码与测量
                        cm_ = np.asarray(masks[c_["name"]]) > 0
                        cm = cm_ if cm is None else (cm | cm_)
                        continue
                    cm_, how_ = _head_mask_src(svc, sid2, c_["point"], largest=not c_.get("part_of"), text=c_.get("text"), rim_lo=rim_lo(c_))
                    if c_["name"] in models:                # 带模型的放置目标：按新的头部图像重新估计位姿（未被移动时沿用）
                        try:
                            locate_models(sid2, {c_["name"]: cm_}, {c_["name"]: how_})
                            model_boxes()
                        except Exception as e_m:  # noqa: BLE001
                            rec.event("dest_pose_failed", name=c_["name"], error=f"{type(e_m).__name__}: {e_m}"[:200])
                    if c_["name"] in parent_of:             # 格：按新的图像重新测量开口（收纳盒可能被碰动）；只有测到开口才替换上一次的测量
                        try:
                            prev_ = cav_meas.get(c_["name"])
                            new_ = measure_cavities(sid2, {c_["name"]: cm_}, keep=True)[c_["name"]]
                            cavity_boxes()
                            if new_["ok"] or prev_ is None:
                                rec.event("opening", name=c_["name"], reason=f"重新拍摄（{reason}）", **opening.summary(new_))
                            else:                           # 重测没有测到开口：保留上一次的测量，记录本次失败的原因
                                rec.event("opening_remeasure_failed", name=c_["name"], reason=f"重新拍摄（{reason}）", snap_id=sid2,
                                          error=new_["warning"], measure=opening.summary(new_),
                                          kept={"snap_id": prev_.get("snap_id"), "ok": bool(prev_["ok"]),
                                                "rim_cm": None if prev_.get("height") is None else round(float(prev_["height"]) * 100, 1)})
                        except Exception as e_m:  # noqa: BLE001
                            rec.event("opening_failed", name=c_["name"], error=f"{type(e_m).__name__}: {e_m}"[:200])
                    cm_ref = box_reference(svc, cm_)[0]
                    cm_ = np.asarray(cm_ if cm_ref is None else cm_ref) > 0     # 容器未被移动：用观察时的完整掩码
                    cm = cm_ if cm is None else (cm | cm_)
                for p_ in parent_names:                     # 格所属的收纳盒：放进格里、高出沿口的物体投影在收纳盒上
                    cm = np.asarray(masks[p_]) > 0 if cm is None else (cm | (np.asarray(masks[p_]) > 0))
            except Exception:  # noqa: BLE001
                cm = None
            new = {}
            for o in objects:
                k = o["name"]
                if k in done or k in retried and k not in pending:
                    continue
                m, src_, iou = relocate_mask(svc, sid2, masks[k], o.get("text"), exclude=list(new.values()) + [masks[e] for e in extra_names], inside=cm)
                if m is None:
                    mk = np.asarray(masks[k]) > 0
                    twin = next((j for j, mj in new.items()
                                 if float((mk & (np.asarray(mj) > 0)).sum()) / max(float((mk | (np.asarray(mj) > 0)).sum()), 1.0) >= SAME_INST_IOU), None)
                    twin = twin or next((j for j in sorted(pick_names) if frozenset((k, j)) in same_inst), None)
                    if twin is not None:                    # 登记与另一件重复（同一实例）：撤销该件的相邻物体登记，避免挡住另一件或它原来的位置
                        dup_reg[k] = twin
                        lost.append((k, f"重新拍摄的头部图像中没有找到该物体：它与 {twin} 登记在同一个实例上，已撤销其相邻物体登记；核对它的 point"))
                    else:
                        lost.append((k, "重新拍摄的头部图像中没有找到该物体"))
                    continue
                new[k] = m
                if iou >= RELOC_IOU_SAME:
                    continue
                ys, xs = np.nonzero(m)
                j = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
                relocated[k] = [round(float(xs[j]), 1), round(float(ys[j]), 1)]      # 重新登记所用的头部图像像素点（sail 更新给 Agent 的 point）
                if iou < RELOC_IOU_MOVED:
                    moved.append(k)
                    keep_h = False
                    if heights[k] is not None:
                        # 只是被推动 / 转动（按原高度范围求得的占地尺寸不变，pose_kept）：模型的高度范围仍适用，保留。2026-11-25 细长遥控器
                        # 被相邻的抓取碰得转了一个角度、没夹到后又被推开，两次判为被移动、高度范围被丢弃，闭环估计的厚度 2.2 / 2.8 cm
                        # （实际 1.3 cm），倾斜下抓的指尖重叠被当作足够，两次都没有夹到
                        try:
                            t_k = make_target(svc, arms[0], sid2, [float(xs[j]), float(ys[j])], heights[k], head_mask=m, text=o.get("text"),
                                              head_prompt=src_)
                            fp_o_, fp_n_ = (T[arms[0]].get(k) or {}).get("fp"), t_k.get("fp")
                            keep_h = pose_kept(fp_o_, fp_n_)
                            if not keep_h and ((fp_o_ or {}).get("widened") or (fp_n_ or {}).get("widened")):
                                keep_h = aspect_kept(masks[k], m)       # 头部占地退化（透明物体等）：改按掩码的高宽比判断
                        except Exception:  # noqa: BLE001
                            keep_h = False
                    if keep_h:
                        kept.append(k)
                    else:
                        heights[k] = None                   # 摆放姿态已变：模型的高度范围不再适用
                        rise.pop(k, None)                   # 任务开始时“放入后是否高出沿口”的预计同样不再适用（排序不再按它调整）
                pm_ = part_mask_src(svc, sid2, m, o.get("text"), o["grasp_part"])[0] if o.get("grasp_part") else None   # 物体动过：部位也重新找
                for a_ in arms:
                    T[a_][k] = make_target(svc, a_, sid2, [float(xs[j]), float(ys[j])], heights[k], head_mask=m, text=o.get("text"),
                                           head_prompt=src_, part_mask=pm_, part_name=o.get("grasp_part"))
                    T[a_][k].update(target_marks(svc, a_, o, pinch_like(o)))
                    ok_, why_ = grasp_reachable(svc, a_, T[a_][k], confirm=False)
                    feas[k][a_] = bool(ok_)
                    cost[k][a_] = float(np.linalg.norm(T[a_][k]["foot"][:2]))
                    if ok_:
                        why[k].pop(a_, None)
                    else:
                        why[k][a_] = why_
                masks[k] = m
                chosen[k] = coarse.choose_arms({k: feas[k]}, {k: cost[k]})[k]
                confirm_arms([k])
                if chosen[k] is None:
                    lost.append((k, f"移动后两条臂都不可达：{why[k]}"))
                upd.append(k)
            for k, msg_ in lost:
                skipped_run.append({"name": k, "arm": chosen.get(k), "error": msg_, "kind": "missing"})
                retried.add(k)                              # 不再重试
                if k in pending:
                    pending.remove(k)
        except Exception as e_:  # noqa: BLE001
            rec.event("refresh_failed", reason=reason, error=f"{type(e_).__name__}: {e_}"[:200])
            return {"ok": False, "updated": upd, "lost": [k for k, _ in lost]}
        rec.event("refresh", reason=reason, updated=upd, moved=moved, kept_heights=kept, lost=[k for k, _ in lost], seconds=round(time.time() - t_r, 2),
                  dup={k: dup_reg[k] for k, _ in lost if k in dup_reg} or None)
        return {"ok": True, "updated": upd, "lost": [k for k, _ in lost]}

    def long_side(name: str, res_: dict) -> float:
        """立起放入的物体的竖直尺寸：物体的长边，取闭环实测与头部粗略占地中较长者（透明、被截断的物体实测偏短）。不按悬挂长度推算：
        抓取点不一定在物体中点（夹靠上的一端时悬挂长度大于半长），按 2 × 悬挂长度计会把顶端算高（2026-11-19 笔立起放进笔筒，悬挂约
        10.5 cm，登记的顶端 32.3 cm，实际不高出沿口，挡住了相邻圆筒的水瓶）。"""
        e_o = res_["estimate"]
        L_ = max(float(e_o["length"]), float(e_o["width"]))
        a_ = res_.get("arm")
        fp = (T.get(a_) or {}).get(name, {}).get("fp") if a_ else None
        if fp is None:
            fp = next((T[x][name]["fp"] for x in T if name in T[x]), None)
        if fp is not None and not res_.get("head_fp_rejected"):
            L_ = max(L_, float(fp["length"]), float(fp["width"]))
        return L_

    def placed_entry(cname: str, dest_: dict, name: str, res_: dict):
        """name 放进 cname 之后要登记的已占用状态：("occupied", 放置位 id, {"name", "top"})（带模型的容器）、("filled", 格名称, {...})
        （没有模型的格，见下方 filled）或 None（篓子等）。res_：take 的结果，或 take 在搬运开始时给出的预计状态（on_carry 的 placed）。
        实际放入之后与预先规划下一件（start_pre）共用：两者登记的障碍物一致。"""
        if cname in models and res_.get("slot_id") is not None:
            # 带模型的格：内底已知，物体松开后落到内底，顶端高度从内底算起、按落定模型（settle.py，take 结果的 "settled"）的最终姿态计，
            # 与任务开始时的预计（dest.rise_above_rim：内底 + 竖直尺寸）一致。登记值取 settle.registered：各可能姿态中顶端最高者
            # （直立：内底 + 长边；可能倒向格壁斜靠：长边 × cosθ + 截面宽 × sinθ 的最大值，至多 hypot(长边, 截面宽)），不再叠加格深；
            # 占地只在该格的开口内：物体在某个方向上站得住时取落定后的实际范围（两侧各加 1 cm），可能倒向格壁的方向取整个开口。
            # 立起放入的长边取 long_side（头部粗略占地更长时相应加高），下一次两臂都在 home 的拍摄中按实际姿态核对（slot_check：图像判为
            # 没有伸出沿口时不再登记为障碍物）；平放时为内底 + 竖直尺寸（见下方）。没有落定结果时按内底 + 竖直尺寸、占满
            # 开口；只有模型判为没有进格（搭在沿口上、翻出）时才按 min(松开时物体最低点, 沿口) + 竖直尺寸的上界。
            # 2026-11-20 09:55 实机：浅蓝眼镜盒（160 × 69 × 40 mm）立起放进格 2（165.5 × 87.5 mm，内底以上深约 10 cm），按
            # min(松开时最低点, 沿口) + 长边登记为顶端 22.5 cm、占满整个开口（格深被重复计入），水瓶去相邻圆格 5 的搬运高度被抬到
            # TCP 38.7 cm，不可达；按内底算起为约 17 cm。
            # 此前立起放入一律按松开时的最低点计：只插入几厘米就松开的物体落到内底后，登记的顶端比实际高出“松开时最低点 − 内底”（格深
            # 10 cm、插入 3 cm 时高出约 6 cm），相邻格的下放被拒绝。更早一律按内底 + 平放的厚度：2026-11-19 电视遥控器（约 20 cm）
            # 立起放进格 4 后顶端高出沿口约 10 cm，登记的顶端却低于沿口（没有登记为障碍物），之后左臂搬运小遥控器时撞上它
            s_o = dst.slot_of(dest_, res_["slot"])
            e_o = res_["estimate"]
            floor_, rim_ = float(s_o.get("floor_h") or 0.0), float(s_o["rim_h"])
            if res_.get("upright"):
                vert = long_side(name, res_)
                base = min(float(res_["bottom_h"]), rim_) if res_.get("bottom_h") is not None else floor_
            else:
                # 平放（保持桌面上的摆放姿态）：闭环估计的高度与 plan 高度范围中值中较大者（flat_vert）。闭环估计不可信（servo 的 trusted 为
                # False：视角夹角不足时高度取几何上界）时不用它的高度，只按 plan 中值（有 plan 范围时）。2026-11-24 实机任务 220418：纸巾包
                # （立着，高 9.5 cm）闭环估计不可信、高度 12 cm，登记为顶端 12.4 cm，挡住了相邻格的释放构型
                vlm_ = next((T[x][name].get("vlm") for x in ([res_.get("arm")] if res_.get("arm") in T else list(T)) if name in T[x]), None)
                vert = placed_flat_vert(e_o, bool((res_.get("servo") or {}).get("trusted", True)), vlm_)
                base = floor_
            st_, foot_reg = res_.get("settled"), None
            if res_.get("lower_blocked"):
                # 下放受阻后抬起松开（deliver）：物体最低端停在沿口或相邻物体上，最终在格内、搭在沿口上还是倒出都不确定。按
                # min(松开时物体最低点, 沿口) + 竖直尺寸登记上界、占满开口（松开时的最低点已按物体在两指间的滑动修正），由放入后的图像核对修正
                top = min(float(res_["bottom_h"]), rim_) + vert if res_.get("bottom_h") is not None else rim_ + vert
            elif st_ and not st_.get("entered"):
                top = base + vert                               # 模型判为没有进格：保留按松开位置计的上界
            elif st_ and st_.get("reg") and res_.get("upright"):
                H_m = float(st_["reg"]["top"]) - floor_         # 模型给出的落定后竖直尺寸（按闭环估计的长边 + 抓取点偏差）
                top, foot_reg = floor_ + max(H_m, vert), {k: st_["reg"].get(k, 0.0) for k in ("cx", "cy", "lx", "ly", "over")}
                foot_reg["reach"] = st_["reg"].get("reach")
            else:
                top = floor_ + vert                             # 平放，或没有落定结果：内底 + 竖直尺寸
                foot_reg = None if not (st_ and st_.get("reg")) else dict({k: st_["reg"].get(k, 0.0) for k in ("cx", "cy", "lx", "ly", "over")},
                                                                          reach=st_["reg"].get("reach"))
            # "cands"：立起放入时落定模型的各候选状态及其顶端（settle.candidates）。登记值是其中最高者；放入后的图像核对在候选状态中选择
            # （top_check：测得的顶端与“滑倒后斜躺”的状态相符时降到该状态）
            return "occupied", res_["slot_id"], {"name": name, "top": top, "foot": foot_reg, "settled": None if not st_ else st_["state"],
                                                  "cands": (st_.get("cands") if st_ and res_.get("upright") else None)}
        if cname in parent_of:
            # 放进没有模型的格：内底未知，物体松开后落到多深不知道，但只会下落。顶端的高度上界按松开时的位置计：
            # min(松开时物体最低点, 沿口) + 物体的竖直尺寸（立起时为长边，见 long_side；平放时为高度上界）。
            # 归位后再按放入前后的图像判断它是否已落到沿口以下（cavity_check）
            e_o = res_["estimate"]
            L_o, W_o, H_o = float(e_o["length"]), float(e_o["width"]), float(e_o.get("height_upper") or e_o.get("height") or 0.0)
            vert = long_side(name, res_) if res_.get("upright") else H_o
            rim_ = float(dst.slot_of(dest_, res_["slot"])["rim_h"])
            # 物体竖直尺寸的下限（能否整体低于沿口，见 cavity_check）：立起时为长边；平放时为顶面高度，模型给了高度范围时不低于其下限
            v_min = max(L_o, W_o) if res_.get("upright") else max(float(e_o.get("height_top", e_o["height"])),
                                                                   0.01 * float(heights[name][0]) if heights.get(name) else 0.0)
            return "filled", cname, {"name": name, "top": min(float(res_["bottom_h"]), rim_) + vert, "rim": rim_, "source": "release",
                                     "before": home_sid, "vert_min": v_min}
        return None

    def side_fallback_ok(k: str, a_: str, mode_: str, e_) -> bool:
        """顶部下抓的搬运序列不通过时能否改用侧向抓取重试（SIDE_FALLBACK）：异常来自顶抓的搬运（carry_error，尚未抓取、没有夹持物体），
        plan 没有指定抓取方式（auto / top）、不是软物体或捏取，头部估计的高度不低于 SIDE_MIN_H（更矮的物体侧抓时手指贴近桌面）。"""
        if not SIDE_FALLBACK or getattr(e_, "carry_mode", None) != "top" or getattr(e_, "holding", False) or mode_ not in ("auto", "top"):
            return False
        o_ = by_name.get(k) or {}
        if o_.get("soft") or pinch_like(o_):
            return False
        t_ = (T.get(a_) or {}).get(k)
        return t_ is not None and float(t_["h0"]) >= SIDE_MIN_H

    def top_probe(a_: str, t_use_: dict, dest_n: Optional[dict], drop_n: int, obs_: list, box_obs_: dict, grip_: dict, slot_kw_n: dict):
        """take 的 top_probe（SIDE_TO_TOP）：侧向接近的跟踪不可信时，按头部粗估计检查从 home 顶部下抓的整个序列（plan_with_carry，与预先
        规划相同的输入与判据，至多 SIDE_TO_TOP_S）。返回函数 () → (可行时的规划结果（作为 take 的 pre）或 None, 不可行的原因)；
        放置目标不是格（没有下放）时返回 None。"""
        if not SIDE_TO_TOP or dest_n is None or dest_n.get("release") != "lower":
            return None

        def probe():
            aa = svc.arm(a_)
            home_q = np.asarray(aa.settings.home_joints, float)
            w_home = float(home_q[7]) * float(aa.backend.gripper_max_width_m) if home_q.size > 7 else float(aa.backend.gripper_max_width_m)
            cancel = threading.Event()
            timer = threading.Timer(SIDE_TO_TOP_S, cancel.set)
            timer.daemon = True
            timer.start()
            try:
                res_ = plan_with_carry(svc, a_, t_use_, obs_, box_obs_, "top", grip_, [("home", home_q[:7], w_home)], dest_n, drop_n, slot_kw_n, cancel)
            finally:
                timer.cancel()
            if res_["pg"] is None:
                return None, f"顶部下抓的接近路径不可行：{(res_.get('why') or {}).get('top')}"
            pc_ = res_.get("carry") or {}
            if not pc_.get("ok"):
                over = "（检查超时）" if cancel.is_set() else ""
                return None, f"顶部下抓的搬运序列不可行{over}：{pc_.get('err') or '没有求得可行的放置位与抓取姿态'}"
            return res_, ""
        return probe

    def slot_veto(k: str, cname: str, others: list, occ: dict):
        """执行时改选放置位（_take 的 select_slot / sol_slot，不是预定的放置位）的否决条件：第 k 件改放进 sid、放入后顶端 top（m，相对桌面）
        高出沿口时，是否挡住 others 中尚未放入、已分配放置位的各件（不论哪条臂）。两项判据，任一成立即否决（先算开销小的 ①）：
          ① 搬运高度（lifted_carry）：j 在预定放置位上方的搬运高度因此抬高、且在该高度没有释放位逆解。与只规划时的 release_conflicts
             同一判据（poses.carry_plan 的走廊障碍物 + release_reachable），已放入的物体按 occ 登记的顶端计入。2026-12-01 实机：左臂的遥控器
             预定的格 3 下放不通过，按离左臂最远改选了前排右列的格 1 立起放入；右臂随后把眼镜盒放进格 0 / 3 时释放位要越过格 1、4 里立着的
             两个遥控器，抬到 TCP 35.9 cm、没有逆解。此前改选只看离本臂的远近。
          ② 释放姿态（blocked_release，S3）：j 因此在任何放得进的空放置位上方都没有满足释放姿态约束的候选（release_free：张开的夹爪避不开
             相邻放置位里登记的物体，release_risk 的 "near"），而第 k 件不放进 sid 时有。回放 20261124_220418：灰色眼镜盒的预定格 4 被拒、
             改放相邻的 1 号格（立起，顶端约 18 cm），浅蓝眼镜盒在 0 号格上方的全部释放姿态都被判为 "near"，其余空格放不进，未放入。
        返回 veto(sid, top) → 说明或 None（others 为空时总是 None）。"""
        rel_memo: dict = {}                                 # (物体, 放置位 id, 第 k 件改放的放置位, 其预计顶端；不放进时为 None) → 结果

        def release_ok_at(j: str, it_: dict, a_j: str, d_j: dict, sid_, near_: list) -> bool:
            """j 能否放进 d_j 中的放置位 sid_ 且其上方有满足释放姿态约束的候选（release_free）。选格判据与执行时相同（dest.choose_slot：每侧余量
            至少 FIT_MARGIN_MIN），尺寸取任务开始时的头部粗略占地（执行时的选格尺寸 fit_size 逐维不小于它）；放入方式同 _take 的 select_slot：
            平放放得进就平放（必须立起的除外），否则能立起时立起。"""
            i_s = next(i for i, s_ in enumerate(d_j["slots"]) if s_["id"] == sid_)
            d_one = dict(d_j, slots=[s_ if s_["id"] == sid_ else dict(s_, occupied=True) for s_ in d_j["slots"]])
            L_, W_ = float(it_["length"]), float(it_["width"])
            up_ = it_.get("upright")
            ch_ = None if j in must_up else dst.choose_slot(d_one, L_, W_, hint=sid_, round_obj=bool(it_.get("round")))
            if ch_ is not None:
                size_, upr_ = (L_, W_, float(T[a_j][j]["h0"])), False
            elif up_ is not None:
                ch_ = dst.choose_slot(d_one, float(up_[0]), float(up_[1]), hint=sid_)
                size_, upr_ = (float(it_.get("long") or max(L_, W_)), float(up_[0]), float(up_[1])), True
            if ch_ is None:
                return False
            return release_free(svc, a_j, d_j, i_s, ch_.get("alongs") or [ch_["along"]], size_, upr_, near_, margins=ch_.get("margins"))

        def blocked_release(taken, top: float) -> Optional[str]:
            """判据 ②。各件按它所用的臂（chosen）、在该臂基座系中判断（release_ok_at）。放得进的空放置位：未占用（occ）、在允许范围内（allow）、
            没有分配给其余尚未放入的物体；分配给它的放置位先试。相邻的障碍物：已放入的物体按 occ 登记（与 take_inputs 相同）；按任务顺序（names）
            排在 j 之前、尚未放入的其他物体按分配到的放置位与预计顶端（predicted_top）登记；第 k 件按 taken 与 top 登记。后两者只在顶端高出
            该格沿口最低处时登记（与 take_inputs 的登记条件相同），占地取整个开口、高度上界为顶端 + TOP_MARGIN（与 release_conflicts 的预计
            障碍物相同）。“不放进 taken 时也没有候选”的物体不算被第 k 件挡住（与本件的选择无关）。回放 20261124_220418：挡住浅蓝眼镜盒
            0 号格释放的是 1 号格里的灰色眼镜盒与之后放进 2 号格的纸巾包两者（两侧的释放朝向各被挡住一侧），只计已放入的物体时判为不挡住。"""
            out_ = []
            seq_ = [x for x in names if x in others]
            for j in others:
                it_ = slot_items.get(j)
                a_j = chosen.get(j) or arms[0]
                d_j = dests.get(a_j, {}).get(cname)
                if it_ is None or "length" not in it_ or d_j is None:
                    continue
                s_t = next((s_ for s_ in d_j["slots"] if s_["id"] == taken), None)
                if s_t is None or float(top) <= float(s_t["rim_lo"]):
                    continue
                n_j = svc.calib.table_n[a_j]
                near_ = []
                for c2, occ_ in occ.items():
                    for sid2, info in occ_.items():
                        s2 = next((x for x in (dests.get(a_j, {}).get(c2) or {}).get("slots", []) if x["id"] == sid2), None)
                        if s2 is not None and info["top"] > float(s2["rim_lo"]):
                            near_.append(dst.placed_obstacle(f"{info['name']}（已放入 {c2}）", s2, info["top"] + TOP_MARGIN, n_j, info.get("foot")))
                at_taken = []                               # 分配到 taken、排在 j 之前的其他物体：只在第 k 件不放进 taken 时登记
                for i_ in (seq_[:seq_.index(j)] if j in seq_ else []):
                    s_i = next((x for x in d_j["slots"] if x["id"] == assigned[i_]), None)
                    if s_i is None:
                        continue
                    top_i = predicted_top(i_, chosen.get(i_) or arms[0], s_i)
                    if top_i > float(s_i["rim_lo"]):
                        (at_taken if s_i["id"] == taken else near_).append(
                            dst.placed_obstacle(f"{i_}（预计放入 {cname}）", s_i, top_i + TOP_MARGIN, n_j))
                x_obs = dst.placed_obstacle(f"{k}（预计放入 {cname}）", s_t, float(top) + TOP_MARGIN, n_j)
                busy = set(occ.get(cname, {})) | {assigned[i] for i in others if i != j}

                def ok_j(with_x: bool, j=j, it_=it_, a_j=a_j, d_j=d_j, near_=near_, at_taken=at_taken, x_obs=x_obs, busy=busy) -> bool:
                    for sid_ in [assigned[j]] + [s_["id"] for s_ in d_j["slots"] if s_["id"] != assigned[j]]:
                        if sid_ in busy or (with_x and sid_ == taken) or (j in allow and sid_ not in allow[j]):
                            continue
                        key = (j, sid_, taken, round(float(top), 3) if with_x else None)
                        if key not in rel_memo:
                            rel_memo[key] = release_ok_at(j, it_, a_j, d_j, sid_, near_ + ([x_obs] if with_x else at_taken))
                        if rel_memo[key]:
                            return True
                    return False

                if not ok_j(True) and ok_j(False):
                    out_.append(f"{j}（{a_j} 臂，分配到放置位 {assigned[j]}）在放得进的空放置位上方都没有满足释放姿态约束的候选（张开的夹爪"
                                f"避不开相邻放置位里登记的物体，release_free），不占用放置位 {taken} 时有")
            return "；".join(out_) or None

        def lifted_carry(sid, top) -> Optional[str]:
            """判据 ①。"""
            for j in others:
                if assigned.get(j) == sid:
                    continue                                  # 占用的正是 j 的预定格：j 届时另选（owner_stranded 已判断它还有去处）
                a_j = chosen.get(j) or arms[0]
                d_ = dests[a_j][cname]
                s_new = next((x for x in d_["slots"] if x["id"] == sid), None)
                if s_new is None or float(top) <= float(s_new["rim_lo"]):
                    return None                               # 放入后不高出沿口：不抬高任何搬运高度
                n_ = svc.calib.table_n[a_j]
                i_s = next(i for i, s_ in enumerate(d_["slots"]) if s_["id"] == assigned[j])
                existing = []
                for sid2, info in (occ.get(cname) or {}).items():
                    s2 = next((x for x in d_["slots"] if x["id"] == sid2), None)
                    if s2 is not None and info.get("top") is not None and float(info["top"]) > float(s2["rim_lo"]):
                        existing.append(dst.placed_obstacle(f"{info['name']}（已放入 {cname}）", s2, float(info["top"]) + TOP_MARGIN, n_))
                new_ = dst.placed_obstacle(f"{k}（改选放进 {cname}）", s_new, float(top) + TOP_MARGIN, n_)
                up_ = modes.get(j) == "upright"
                long_ = max(float(T[a_j][j]["fp"]["length"]), float(T[a_j][j]["fp"]["width"]))
                h_g0 = max(float(T[a_j][j]["h0"]) - (FINGER_LEN - 0.01), 0.0)
                hb_ = 0.5 * long_ + UPRIGHT_MARGIN if up_ else h_g0
                c0 = carry_plan(svc, a_j, T[a_j][j]["foot"], hb_, d_, 0, existing, extent=long_, slot=i_s)[0]
                c1 = carry_plan(svc, a_j, T[a_j][j]["foot"], hb_, d_, 0, existing + [new_], extent=long_, slot=i_s)[0]
                if c1 <= c0 + 1e-3:
                    continue
                alongs_ = (res.get("slots", {}).get(j) or {}).get("alongs") or [None]
                if not release_reachable(svc, a_j, d_, i_s, alongs_, h_g0, upright_len=long_ if up_ else None, heights=[c1],
                                         upright_fp=(slot_items.get(j) or {}).get("upright") if up_ else None):
                    return f"{j}（{a_j} 臂，预定格 {assigned[j]}）的搬运高度会由 {c0 * 100:.1f} cm 抬到 {c1 * 100:.1f} cm，释放位没有逆解"
            return None

        def veto(sid, top) -> Optional[str]:
            return lifted_carry(sid, top) or blocked_release(sid, top)
        return veto

    def slot_inputs(k: str, a_: str, done_: list, occ: Optional[dict] = None) -> tuple:
        """第 k 件放进带模型的放置目标时的 (该臂基座系中带占用状态的 dest, take 的选格参数 {"hint", "avoid", "avoid_need"})；其余放置目标为
        (None, {})。实际抓取与预先规划（start_pre / pre_carry、release_rank）共用：occ 代替 occupied（预先规划时含正在搬运的这一件），
        done_ 为此时已完成的物体。优先用指定的或分配到的放置位；尽量不占用分配给其他尚未放入的物体的放置位。"""
        occ = occupied if occ is None else occ
        cname = dest_of[k]
        if cname not in models or cname not in dests[a_]:
            return None, {}
        dest_ = dict(dests[a_][cname], slots=[dict(s_, occupied=s_["id"] in occ.get(cname, {}) or (k in allow and s_["id"] not in allow[k]))
                                              for s_ in dests[a_][cname]["slots"]])   # 不在允许范围内的格（allow）视为已占用
        # 已重试过（或重新拍摄后找不到）且不在待处理队列中的物体不会再放入：分配给它的放置位不再为它保留。2026-11-25：0 号格一直留给
        # 已用完重试的深蓝眼镜盒，浅蓝眼镜盒（只有 0 号格放得进）因此没有可用的放置位
        gave_up = {j for j in retried if j not in pending}
        owners_ = [j for j in dest_of if j != k and j not in done_ and j not in gave_up and dest_of[j] == cname and assigned.get(j) is not None]
        return dest_, {"hint": hints.get(k) if hints.get(k) is not None else assigned.get(k),
                       "veto": slot_veto(k, cname, owners_, occ),
                       "avoid": {assigned[j] for j in owners_},
                       # planned：该放置位是 plan 的 slot 指定给 j 的（_take 的 owner_stranded 一律保留）
                       "avoid_need": {assigned[j]: dict(slot_items.get(j) or {}, planned=hints.get(j) is not None and hints.get(j) == assigned[j])
                                      for j in owners_ if j in slot_items or (hints.get(j) is not None and hints.get(j) == assigned[j])}}

    def container_box(a_: str, cname: str) -> dict:
        """臂 a_ 观察容器 cname 得到的估计。普通容器（篓子）里已有物体高出沿口时（plan 的 inside，plain_up），沿口高度上界抬高到
        这些物体的顶端：搬运与松开时物体底部高出它（dest.carry_top），容器作为障碍物的高度也按它登记。其余容器原样返回。"""
        bx = boxes[a_][cname]
        up = plain_up.get(cname, 0.0)
        return dict(bx, height_upper=float(bx["height_upper"]) + up) if up > 0 else bx

    def take_inputs(k: str, a_: str, done_: list, occ: Optional[dict] = None, fil: Optional[dict] = None) -> tuple:
        """第 k 件由臂 a_ 抓取时的输入（done_ 为此时已完成的物体）：(相邻物体, 容器, 目标描述（含重试换姿态）, 抓取方式, 夹持参数)。
        实际抓取与预先规划（start_pre）共用，两者的规划输入一致。容器指这一件要放进的那个（dest_of[k]）；任务中的其他容器
        与其余物体一样作为相邻物体（按头部图像的粗定位）。没有模型的格不单独登记（已包含在所属收纳盒的占地里）；格里的物体按该格
        测得的开口登记（dest.held_obstacle）。occ / fil：代替 occupied / filled 的已占用状态（预先规划时含正在搬运的这一件）。"""
        occ = occupied if occ is None else occ
        fil = filled if fil is None else fil
        cname = dest_of[k]
        obs = []
        for o in objects + [c_ for c_ in containers if c_["name"] != cname] + extras:
            if o["name"] == k or o["name"] in done_ or o["name"] in parent_of:      # 格不单独登记：已包含在所属收纳盒的占地里
                continue
            if frozenset((k, o["name"])) in same_inst or o["name"] in dup_reg:      # 与这一件登记在同一实例上 / 重复登记已撤销（SAME_INST_IOU）
                continue
            t_ = T[a_][o["name"]]
            base_ = {"name": o["name"], "h_up": t_["h_obs"], "soft": bool(o.get("soft"))}      # 软物体：手指可压在其上（motion._hits）
            if t_.get("parts"):                             # 三路图像求得的占地（收纳盒）：按分段的矩形登记，同名
                obs += [dict(base_, foot=np.asarray(x["foot"], float), radius=0.5 * float(np.hypot(x["length"], x["width"])),
                             axis=np.asarray(x["axis"], float), length=float(x["length"]), width=float(x["width"])) for x in t_["parts"]]
            else:
                obs.append(dict(base_, foot=t_["foot"], radius=t_["radius"], axis=np.asarray(t_["fp"]["axis"], float),
                                length=t_["fp"]["length"], width=t_["fp"]["width"]))
        for c2, occ_ in occ.items():                        # 已放进格内、顶面高出该格沿口的物体：之后的运动须避开
            for sid_, info in occ_.items():
                s2 = next(x for x in dests[a_][c2]["slots"] if x["id"] == sid_)
                if info["top"] > float(s2["rim_lo"]):       # 占地在该格的开口以内（settle.registered 给出时取落定后的范围）
                    obs.append(dst.placed_obstacle(f"{info['name']}（已放入 {c2}）", s2, info["top"] + TOP_MARGIN, svc.calib.table_n[a_], info.get("foot")))
        for cav, items in fil.items():                      # 没有模型的格里的物体（本次放入的，或 plan 中 inside 给出的）：按该格测得的开口登记
            est_ = boxes[a_].get(cav)
            for it in items:
                if it["top"] is not None and est_ is not None:
                    obs.append(dst.held_obstacle(it["name"], cav, est_, it["top"] + TOP_MARGIN))
        bx = container_box(a_, cname)
        box_obs = {"name": cname, "foot": np.asarray(bx["centre"], float), "axis": bx["axis"], "length": bx["length"],
                   "width": bx["width"], "h_up": bx["height_upper"]}
        og = next(o for o in objects if o["name"] == k)
        # grasp：夹沿口（"rim"）在 _take 中按 is_rim(grip) 选沿口抓取点、取 rim_params 与 RIM_FORCE，缺少该字段时按普通捏取在容器中心下探
        grip_ = {x: og[x] for x in ("force_n", "pinch_width_cm", "pinch_depth_cm", "soft", "round", "grasp") if og.get(x) is not None}
        sp = skip_pose.get(k)                               # 同一条臂上次没夹到时所用的姿态：重试换姿态（poses.plan_approach）
        t_use = dict(T[a_][k], skip_poses=sp[1]) if sp and sp[0] == a_ else T[a_][k]
        up_ = upright_pref(k, a_, occ)
        if up_ is not None:                                 # 预判立起插入：抓取点优先取在靠上的一端（poses.plan_approach 的 grip_pref）
            t_use = dict(t_use, grip_pref=up_["offs"], upright_pref=up_)
        if modes.get(k) is not None:                        # 任务开始时决定的放入方式（_take 的 select_slot 按实测尺寸确认）
            t_use = dict(t_use, slot_mode=modes[k])
        if k in must_up:                                    # 必须立起放入（硬约束）：_take 不选平放
            t_use = dict(t_use, upright_only=True)
        elif k in no_up:                                    # 不得立起（硬约束）：_take 不选立起
            t_use = dict(t_use, no_upright=True)
        if REL_RANK and cname in models:
            # 接近规划选顶部下抓姿态时释放位不可达的姿态降级（release_rank；与 _take 的 release_probe 相同的判据）
            d_r, kw_r = slot_inputs(k, a_, done_, occ)
            rc_ = None if d_r is None else release_rank(svc, a_, t_use, d_r, drops.get(cname, 0), obs, grasp_mode(og), grip_,
                                                         kw_r.get("hint"), kw_r.get("avoid") or ())
            if rc_ is not None:
                t_use = dict(t_use, release_cost=rc_)
        return obs, box_obs, t_use, grasp_mode(og), grip_

    def upright_pref(k: str, a_: str, occ: dict) -> Optional[dict]:
        """按头部图像的粗略占地预判第 k 件是否要立起放入（判据与 _take 相同：平放进不了任何空格、细长、立起后进得去）；是时返回
        {"offs": [+d, −d]（抓取点沿占地长边相对中心的偏移，两端依次尝试）, "slot", "length_cm", "offset_cm"}，见 upright_offset。
        闭环接近结束后 _take 按实测再判断，不立起时退回中部抓取。只用于带格的放置目标；捏取不立起（软物体可以立起：2026-11-30
        外覆绒布的眼镜盒被标为软物体，平放只放得进已分配给纸巾包的格，立起被禁止，任务失败）。"""
        o_ = by_name[k]
        cname = dest_of[k]
        if pinch_like(o_):
            return None
        if cname in models:
            d_ = dict(dests[a_][cname], slots=[dict(s_, occupied=s_["id"] in occ.get(cname, {}) or (k in allow and s_["id"] not in allow[k]))
                                               for s_ in dests[a_][cname]["slots"]])
        elif cname in parent_of and boxes[a_].get(cname) is not None:
            tp_ = T[a_][parent_of[cname]]
            d_ = dst.cavity(cname, boxes[a_][cname], {"name": parent_of[cname], "foot": tp_["foot"], "axis": tp_["fp"]["axis"],
                                                      "length": tp_["fp"]["length"], "width": tp_["fp"]["width"], "h_up": tp_["h_obs"]},
                            svc.calib.table_n[a_])
        else:
            return None
        fp_ = T[a_][k]["fp"]
        L_, W_, T_ = float(fp_["length"]), float(fp_["width"]), float(T[a_][k]["h0"])
        if k not in must_up and dst.choose_slot(d_, L_, W_, round_obj=bool(o_.get("round")) or max(L_, W_) < ROUND_FIT * min(L_, W_)) is not None:
            return None
        if not can_stand_fp(k, L_, W_, T_):
            return None
        ch_ = dst.choose_slot(d_, min(L_, W_), T_)
        if ch_ is None:
            return None
        d = upright_offset(dst.slot_of(d_, ch_["slot"]), max(L_, W_), ch_["margin"])
        if d < GRIP_OFF_MIN:
            return None
        return {"offs": [d, -d], "slot": ch_["id"], "length_cm": round(max(L_, W_) * 100, 1), "offset_cm": round(d * 100, 1)}

    pre_job: dict = {}                                      # 后台的预先规划：{"name", "arm", "n_done", "thread", "holder"}

    def pre_wait() -> Optional[dict]:
        """等待后台的预先规划结束并取出（之后的规划、重新拍摄不与它并发）；没有时返回 None。"""
        if not pre_job:
            return None
        pre_job["cancel"].set()                             # 搬运检查（pre_carry）尚未结束时在下一次检查之间停止：不延后下一件的接近
        pre_job["thread"].join()
        job_ = dict(pre_job)
        pre_job.clear()
        return job_

    def start_pre(cur: str, a_: str, q_rel, w_rel: float, placed: Optional[dict] = None) -> None:
        """take 的 on_carry：本件开始搬运时，按本件放入成功预测下一件；下一件仍由同一条臂抓取时，在后台规划其接近路径，起点先取
        本件释放位的解、不可行时取 home（plan_next）。释放之后直接采用，不再停在容器上方规划（2026-11-17：芒果、毛绒玩具在
        篓子上方各停 7.7 s、17.4 s，规划失败后回 home 重新规划）。
        下一件换由另一条臂抓取（且该臂已观察过它的容器）时同样预先规划（PRE_SWITCH），起点为该臂的 home（它此刻静止在 home）；规划中
        正在搬运的这条臂按它的 home 构型参与避障检查（motion.plan_other_arm：换臂时它先归位）。结果标记 from_home：换臂归位、重新拍摄
        之后，未完成的物体都没有更新或丢失才沿用（run 的换臂分支），且只采用可行的结论（不可行时照常接近，不按预先规划跳过：
        规划时另一臂在搬运途中，路径检查中的部分几何与换臂后不同）。2026-11-24/25 的 90 件放格中换臂接着做的 19 件此前都没有预先规划。
        placed（take 给出的本件放入后的预计状态）：本件放入后会登记的障碍物（顶面高出沿口的格内物体，placed_entry）一并计入规划输入。
        此前没有计入：2026-11-18 水瓶放进托盘后，左臂沿用搬运水瓶途中规划的接近路径，起步时被路径检查拒绝（夹爪经过“bottle（已放入
        tray）”），而当时被当作“其他错误”，没有回 home 重新规划。
        PRE_CARRY：下一件放进带模型的放置目标时，接近规划之后接着按头部粗估计预先检查搬运序列（pre_carry，与 _take 相同的规划流程与输入）；
        求得的可行抓取姿态与接近规划所用的不同时，以它为优先姿态（PRE_CARRY_BONUS）重新规划接近路径，到位时的姿态即为该姿态。结果放在
        预先规划结果的 "carry" 中：到位后 _take 先复核它（sol_check），判定为不可行时 run 不去接近（pre_skip）。"""
        done_ = done + [cur]
        pend = list(pending) + [f for f, bs in blocked.items()
                                if cur in bs and f not in done_ and f not in pending and (f, cur) not in unlocked]
        if not pend:
            return
        rk_, tk_, _ = rank(pend, done_, a_)
        if not rk_["order"]:
            return
        nxt = tk_[rk_["order"][0]]["pick"]
        a_n = chosen.get(nxt)                               # 抓取下一件的臂
        if a_n is None or dest_of[nxt] not in boxes[a_n]:   # 下一件的容器该臂还没有观察过：先要去观察，起点不成立
            return
        same = a_n == a_
        if not same and not PRE_SWITCH:
            return
        occ2, fil2 = occupied, filled
        pe = None if placed is None else placed_entry(dest_of[cur], placed["dest"], cur, placed)
        if pe is not None and pe[0] == "occupied":
            occ2 = {c_: dict(v_) for c_, v_ in occupied.items()}
            occ2[dest_of[cur]][pe[1]] = pe[2]
        elif pe is not None:
            fil2 = {c_: list(v_) for c_, v_ in filled.items()}
            fil2.setdefault(pe[1], []).append(pe[2])
        obs_, box_obs_, t_use_, mode_, grip_ = take_inputs(nxt, a_n, done_, occ=occ2, fil=fil2)
        if pe is not None:
            rec.event("pre_plan_placed", name=cur, entry=pe[0], top_cm=round(float(pe[2]["top"]) * 100, 1),
                      registered=[o["name"] for o in obs_ if o["name"].startswith(f"{cur}（")])
        aa = svc.arm(a_n)
        home_q = np.asarray(aa.settings.home_joints, float)
        w_home = float(home_q[7]) * float(aa.backend.gripper_max_width_m) if home_q.size > 7 else float(w_rel)
        starts = ([("释放位", np.asarray(q_rel, float)[:7], float(w_rel))] if same else []) + [("home", home_q[:7], w_home)]
        q_other = None if same else np.asarray(svc.arm(a_).settings.home_joints, float)[:7]     # 换臂：正在搬运的臂按其 home 参与检查
        holder: dict = {}
        dest_n, slot_kw_n = slot_inputs(nxt, a_n, done_, occ2)
        drop_n = drops[dest_of[nxt]] + (1 if dest_of[nxt] == dest_of[cur] else 0)     # 本件放入后该容器内的下一个落点序号
        cancel = threading.Event()

        def work():
            try:
                with (contextlib.nullcontext() if q_other is None else plan_other_arm(svc, a_n, q_other)):
                    plan_with_carry(svc, a_n, t_use_, obs_, box_obs_, mode_, grip_, starts, dest_n if PRE_CARRY else None, drop_n, slot_kw_n,
                                    cancel, on_plan=lambda r_: holder.__setitem__("result", r_))
            except Exception as e_:  # noqa: BLE001
                holder["error"] = f"{type(e_).__name__}: {e_}"[:200]

        th = threading.Thread(target=work, name=f"pre-plan-{nxt}", daemon=True)
        pre_job.update(name=nxt, arm=a_n, n_done=len(done_), thread=th, holder=holder, cancel=cancel, from_home=not same)
        th.start()

    def stamps_take(fresh: bool) -> dict:
        """取出 svc._stamps 中到此为止的阶段时间戳（approach.stamp），并记下任务中第一次下发运动的时刻（timing 的 t_first_motion）；
        fresh=True 时换一个空的 dict 继续记录，否则停止记录。"""
        st = getattr(svc, "_stamps", None) or {}
        svc._stamps = {} if fresh else None
        if timing["t_first_motion"] is None and st.get("motion") is not None:
            timing["t_first_motion"] = round(float(st["motion"]), 3)
        return st

    def take_timing(info: dict, out_: Optional[dict]) -> None:
        """一次 take 结束（返回或抛出异常）：把它的阶段时间戳写入 timing["objects"] 与该件名下的 timing 事件。各时刻为该次 take 中
        第一次出现者（回 home 后重试、改用侧向抓取时取第一次尝试的）；没有到达的阶段为 None。"""
        st = stamps_take(False)
        entry = dict(info, **{f: None if st.get(k) is None else round(float(st[k]), 3)
                              for f, k in (("t_plan", "规划"), ("t_motion", "motion"), ("t_pregrasp", "pregrasp"), ("t_descend", "下探"),
                                           ("t_release", "释放"))})
        entry.update(plan_s=None if out_ is None else out_.get("plan_s"), t_end=round(time.time(), 3), released=bool(out_ and out_.get("released")))
        timing["objects"].append(entry)
        rec.event("timing", stage="take", **entry)

    def pre_skip(name_: str, pc_: Optional[dict]) -> bool:
        """PRE_CARRY_SKIP：按预先规划的结论（pre_carry）不去接近 name_。判定依据是头部粗估计，只在以下条件都满足时成立，有疑问时照常接近：
        结论为不可行（不是出错，没有超出规划时间、没有被取消）；预定的放置位与其余放得进、可选的空放置位都按完整流程（含备选抓取姿态、
        降低的释放位 / 倾斜进入）试过（left 为 None）；各放置位不通过的段都在释放 / 下放（fail_seg 为 "place"：释放位逆解不可达、下放路径
        被已登记物体挡住等，不是依赖闭环实测位置与姿态的抓取段、抬起段）；该件不是重试；还有其他待处理物体（之后按 retry_list 的
        deferred 用完整预算、按闭环实测重试一次，不会因此不再尝试）。"""
        return bool(PRE_CARRY_SKIP and pc_ is not None and pc_.get("ok") is False and not pc_.get("budget") and not pc_.get("cancelled")
                    and not pc_.get("grasp_only") and pc_.get("left") is None and pc_.get("segs") and all(s_ == "place" for s_ in pc_["segs"])
                    and name_ not in retried and pending and defer_ok(name_))

    def defer_ok(name_: str) -> bool:
        """先做别的件（PLAN_FIRST_S 用完、pre_skip）不改变 plan 的硬约束与资源归属时才允许：没有待处理物体按 before 须排在 name_ 之后，
        没有其他待处理物体要放进同一个没有模型的格（一格一件，让出去之后 name_ 就放不进了）。带模型的托盘中分配给 name_ 的格已由
        avoid / owner_stranded 留给它。离线：相邻圆格场景（r → cup_a，before r→b→c，c 也放 cup_a）中 r 的第一次规划超过每格 7.5 s 被排到
        最后，c 占用 cup_a、r 放不进（不加本条件时 test_object_fallen_below_the_rim_does_not_block_the_neighbouring_cavity 失败）。"""
        if any(list(b_)[0] == name_ and list(b_)[1] in pending for b_ in before):
            return False
        c_ = dest_of.get(name_)
        return not (c_ in parent_of and any(dest_of.get(j) == c_ for j in pending))

    def once_ready(k: str) -> bool:
        """条件 d（recover_once）当场恢复之前（两臂已归位、已重新拍摄，见任务循环）的检查。重新拍摄后找不到该物体或两条臂都不可达
        （refresh 已记为失败、移出 pending），或换臂恢复所用的臂按 grasp_plannable 确认不可规划（confirm_switch，与队尾换臂重试相同）时
        不再恢复：该物体最近一次的失败记录转为终止失败（first_typed_failure：没有实际的恢复尝试），任务到此返回。"""
        a_new = chosen.get(k)
        if k in pending and not (a_new != fails[k]["arm"] and confirm_switch([(k, a_new)])):
            return True
        entry = [x for x in skipped_run if x.get("name") == k][-1]
        if k in pending:
            pending.remove(k)
            entry["details"] = dict(entry.get("details") or {}, once_recovery=f"换臂（{a_new}）恢复不可规划：{str(why[k].get(a_new) or '')[:200]}")
        stop_terminal(entry, "first_typed_failure")
        return False

    # 逐件执行：每次按剩余物体重新排序（周围的高物体先抓、同一条臂连续、臂内先易后难）；被跳过的物体在其余物体处理完之后
    # 按失败类别决定是否再试一次、是否换臂（retry_list）。换臂与每轮重试之前重新拍摄头部图像（refresh）。
    # 每件开始搬运时在后台规划下一件（start_pre），释放之后直接采用
    pending, fails, retried, picks, skip_pose = list(names), {}, set(), [], {}
    retry_now: Optional[str] = None                         # 立即重试的物体（skip 中设置）：先归位、重新拍摄，再接着处理它
    recheck = False                                         # 刚有物体放进没有模型的格：处理下一件之前先归位、重新拍摄并检查（cavity_check）。
    #                                                         放进带模型托盘的格（含立起后高出沿口的）不归位，见 placed_entry 之后
    carried: Optional[dict] = None                          # 换臂前完成的预先规划（from_home）：换臂归位、重新拍摄后沿用（见换臂分支）
    while True:
        job = pre_wait()
        if job is None and carried is not None:
            job = carried
        carried = None
        if recheck and pending:
            recheck = False
            if last is not None:
                try:
                    home(last)
                except Exception as e:  # noqa: BLE001
                    error = {"name": pending[0], "arm": last, "error": f"归位失败：{type(e).__name__}: {e}"[:400]}
                    break
                last = None
            refresh("放入格之后")
            job = None
        if retry_now is not None and retry_now in pending:
            if last is not None:                            # 立即重试之前：归位，两臂都在 home 时重新拍摄（失败的尝试可能碰动了物体）
                try:
                    home(last)
                except Exception as e:  # noqa: BLE001
                    error = {"name": retry_now, "arm": last, "error": f"归位失败：{type(e).__name__}: {e}"[:400]}
                    break
                last = None
            refresh("立即重试之前")
            job = None
        if policy.recover_once and retry_now is not None and not once_ready(retry_now):
            break
        if not pending:
            again = retry_list(fails, done, retried, feas, enabled=policy.retry_later)
            if not again:
                break
            if last is not None:                            # 重试之前：归位，两臂都在 home 时重新拍摄头部图像（失败的尝试可能碰动了物体）
                try:
                    home(last)
                except Exception as e:  # noqa: BLE001
                    error = {"name": again[0][0], "arm": last, "error": f"归位失败：{type(e).__name__}: {e}"[:400]}
                    break
                last = None
            refresh("重试之前")
            job = None
            again = retry_list(fails, done, retried, feas, enabled=policy.retry_later)  # 可达性与所用的臂可能已更新
            if confirm_switch(again):
                again = retry_list(fails, done, retried, feas, enabled=policy.retry_later)
            if not again:
                break
            for k, a_new in again:
                chosen[k] = a_new
            retried.update(k for k, _ in again)
            pending = [k for k, _ in again]
            rec.event("retry_skipped", names=pending, arms={k: chosen[k] for k in pending})
        rk, tk, dd = rank(pending, done, last)
        name = tk[rk["order"][0]]["pick"] if rk["order"] else pending[0]
        if retry_now is not None and retry_now in pending:
            name = retry_now
        a = chosen[name]
        if last is not None and a != last:
            # 换臂：当前臂先归位；两臂都在 home 时重新拍摄头部图像、更新目标描述，再重新排序
            try:
                home(last)
            except Exception as e:  # noqa: BLE001
                error = {"name": name, "arm": last, "error": f"归位失败：{type(e).__name__}: {e}"[:400]}
                break
            last = None
            ref = refresh("换臂")
            # 本件搬运期间为另一条臂做的预先规划（from_home）：未完成的物体在重新拍摄的图像中都没有变化才沿用
            if job is not None and job.get("from_home") and ref.get("ok") and not ref.get("updated") and not ref.get("lost"):
                carried = job
            continue
        pending.remove(name)
        retry_now = None
        picks.append({"name": name, "difficulty": dd[name], "pending": {k: dd[k]["score"] for k in dd}})
        svc.path_obstacles, svc.path_extra = None, None     # 坐标属于各臂的基座系：换物体 / 换臂时重新设置
        cont = last == a                                    # 同一条臂接着上一件（停在上一件的释放位），预先规划的起点才可能成立
        home_start = last is None                           # 两臂都在 home（换臂之后）：换臂时的预先规划（from_home）起点成立
        # 第一次尝试、还有其他待处理物体、且先做别的件不违反 before 与格的归属（defer_ok）时，预抓取位规划的时间上限为 PLAN_FIRST_S
        # （到时没有可行解则先做其余物体，见 skip 的 deferred）；其余情形（重试、最后一件、被约束的件）用完整预算
        budget_ = PLAN_FIRST_S if (policy.short_first_budget and name not in retried and pending and defer_ok(name)) else None
        svc._stamps, tk_info = {}, None                     # 阶段时间戳：先记观察容器（如有），take 开始时另起（stamps_take）
        try:
            cname = dest_of[name]                           # 这一件要放进的容器
            if a != last and last is not None:
                home(last)
            if cname in parent_of and boxes[a].get(cname) is None:
                e_c = PlanError(f"{cname} 的开口没有测到（{cav_meas[cname]['warning']}）；未抓取")
                e_c.skip_ok, e_c.kind = True, "plan"
                raise e_c
            if cname in parent_of and filled.get(cname):    # 内底未知：再放一件会压在前一件上。与带模型的托盘一样一格一件
                e_c = PlanError(f"{cname} 里已有 {[x['name'] for x in filled[cname]]}：一个格只放一件；未抓取")
                e_c.skip_ok, e_c.kind = True, "plan"
                raise e_c
            if cname not in boxes[a]:                       # 该臂第一次用到这个容器：沿用缓存，或移到容器上方观察
                cb = box_cached(svc, a, masks[cname])
                rec.obj_start(f"{cname}@{a}", a, "observe", {"cached": None if cb is None else cb["cached"]})
                if cb is not None:
                    boxes[a][cname] = cb
                    rec.obj_end({"cached": cb["cached"], "check": box_check[cname], "estimate": cb})
                    results.append({"name": cname, "arm": a, "observe_s": 0.0, "cached": cb["cached"], "check": box_check[cname],
                                    "estimate": {k: cb[k] for k in ("length", "width", "height", "height_upper")}})
                else:
                    try:
                        with MotionRecorder(svc, a):
                            b = approach.run(svc, a, T[a][cname], speed=speed, execute=True, pregrasp=False)
                    except Exception as e_obs:
                        e_obs.observe_container = cname     # 观察容器时失败：夹爪中没有物体（见循环后的回 home）
                        raise
                    rec.obj_end({k: v for k, v in b.items() if k not in ("R", "observe_pose")})
                    boxes[a][cname] = b["estimate"]
                    box_cache_put(svc, a, masks[cname], b["estimate"])
                    results.append({"name": cname, "arm": a, "observe_s": b["seconds"],
                                    "estimate": {k: b["estimate"][k] for k in ("length", "width", "height", "height_upper")}})
                    cont = home_start = False               # 机械臂已离开上一件的释放位 / home 去观察容器：预先规划的起点不再成立
            last = a
            slot_kw = {}
            if cname in models:                             # 带模型的放置目标：占用情况在两条臂之间共享（选格参数见 slot_inputs）
                dest_, slot_kw = slot_inputs(name, a, done)
            elif cname in parent_of:                        # 没有模型的收纳盒中的格：测得的开口 + 收纳盒整体（头部粗定位）
                p_ = parent_of[cname]
                tp_ = T[a][p_]
                dest_ = dst.cavity(cname, boxes[a][cname], {"name": p_, "foot": tp_["foot"], "axis": tp_["fp"]["axis"], "length": tp_["fp"]["length"],
                                                            "width": tp_["fp"]["width"], "h_up": tp_["h_obs"]}, svc.calib.table_n[a])
            else:
                dest_ = dst.container(cname, container_box(a, cname))
            obstacles, box_obs, t_use, mode, grip = take_inputs(name, a, done)
            svc.path_obstacles = obstacles + [box_obs]       # 运动路径不得经过的已登记物体（checked_move 使用）
            svc.path_extra = [box_obs]
            attempts[name] = attempts.get(name, 0) + 1
            stamps_take(True)
            tk_info = {"name": name, "arm": a, "attempt": attempts[name], "t_take": round(time.time(), 3)}
            rec.obj_start(name if attempts[name] == 1 else f"{name}#{attempts[name]}", a, "take", {"box": boxes[a][cname], "obstacles": obstacles,
                                                                                                 "upright_pref": t_use.get("upright_pref")})   # 重试另起记录
            pre = None
            from_home = bool(job is not None and job.get("from_home"))
            if (home_start if from_home else cont) and job is not None and (job["name"], job["arm"], job["n_done"]) == (name, a, len(done)):
                r_pre = job["holder"].get("result")
                rec.event("pre_plan", start=None if r_pre is None else r_pre["start"], ok=bool(r_pre and r_pre["pg"] is not None),
                          seconds=None if r_pre is None else r_pre["seconds"], error=job["holder"].get("error"), switch=from_home)
                pc_ = None if r_pre is None else r_pre.get("carry")
                if pc_ is not None:                         # 预先检查搬运序列（pre_carry）的结论
                    rec.event("pre_carry", verdict={True: "ok", False: "infeasible", None: "error"}[pc_.get("ok")], seconds=pc_.get("seconds"),
                              slot_id=pc_.get("slot_id"), pose=pc_.get("pose"), replanned=pc_.get("replanned"), tried=pc_.get("tried"),
                              segs=pc_.get("segs"), left=pc_.get("left"), budget=pc_.get("budget"), cancelled=pc_.get("cancelled"),
                              checks=pc_.get("checks"), reason=str(pc_.get("err") or "")[:300] or None)
                if policy.reorder and not from_home and pre_skip(name, pc_):     # 换臂时的预先规划只采用可行的结论（见 start_pre）
                    # 预先规划判定不可行：不去接近（机械臂不必过去悬停），先做其余物体，之后用完整预算按闭环实测重试一次
                    rec.event("pre_carry_skip", tried=pc_.get("tried"), segs=pc_.get("segs"), reason=str(pc_.get("err"))[:300])
                    e_p = PlanError(f"[{a}] 预先规划（上一件搬运期间，按头部粗估计）：放置位 {pc_.get('tried')} 在各备选抓取姿态下都不可行"
                                    f"（{str(pc_.get('err'))[:300]}）；未接近，先做其余物体，之后用完整预算重试")
                    e_p.skip_ok, e_p.kind, e_p.deferrable = True, "plan", True
                    sig.tag(e_p, "transfer_path_infeasible", slots_tried=pc_.get("tried"), stage="pre_plan", reason=str(pc_.get("err"))[:300])
                    raise e_p
                if r_pre is not None and r_pre["pg"] is not None:
                    if pc_ is not None and pc_.get("ok") and pc_.get("pose") is not None:
                        # 接近规划不沿用预先规划的结果（起点不符）而重新规划时，同样优先取预先求得的可行姿态
                        t_use = dict(t_use, pose_pref={"poses": [tuple(pc_["pose"])], "bonus": PRE_CARRY_BONUS})
                    if r_pre["start"] == "home":            # 从释放位出发不可行、从 home 可行：直接回 home，不再在容器上方规划
                        motion_phase(svc, "回 home")
                        home(a)
                    pre = r_pre
            q_start = np.asarray(svc.arm(a).get_joints(), float)[:7]
            # 放进没有模型的格之后要先归位检查（recheck），下一件从 home 重新规划：不在搬运期间预先规划
            on_carry = None if cname in parent_of else (lambda q_, w_, pl_=None, cur=name, a_=a: start_pre(cur, a_, q_, w_, pl_))
            # 侧向接近跟踪不可信时检查顶抓：自动选择，或 plan 指定侧抓（approach = "side"，不可行时回退到顶抓）
            probe = top_probe(a, t_use, dest_, drops[cname], obstacles, box_obs, grip, slot_kw) if mode in ("auto", "side") else None
            with MotionRecorder(svc, a):
                try:
                    try:
                        out = take(svc, a, t_use, dest_, drops[cname], obstacles, speed, mode, grip, pre=pre, on_carry=on_carry, budget=budget_,
                                   top_probe=probe, **slot_kw)
                    except Exception as e0:  # noqa: BLE001
                        if not policy.replan_from_home or not plan_failed_away_from_home(svc, a, e0, q_start):
                            raise
                        # 从当前位置（例如上一件释放后停在容器上方）规划不通过、机械臂没有动：回 home 后再规划一次
                        rec.event("retry_from_home", reason=f"{type(e0).__name__}: {e0}"[:200])
                        motion_phase(svc, "回 home")
                        home(a)
                        out = take(svc, a, t_use, dest_, drops[cname], obstacles, speed, mode, grip, on_carry=on_carry, budget=budget_,
                                   top_probe=probe, **slot_kw)
                except PlanError as e1:
                    if not policy.grasp_mode_switch:
                        raise
                    pre_top = getattr(e1, "to_top", None)
                    if pre_top is None and getattr(e1, "carry_mode", None) == "side" and not getattr(e1, "holding", False) \
                            and not getattr(e1, "deferrable", False):
                        # 侧向抓取的搬运序列不通过、尚未抓取：回 home 改用顶部下抓重试一次（plan 的 approach 只是优先方向）。2026-12-01 20:17 实机：
                        # 水瓶按 plan 的 "approach": "side" 侧抓，下放段夹爪本体经过其他格，报搬运路径不通过后交给 Agent，没有当场改用顶抓
                        rec.event("top_fallback", reason=f"{type(e1).__name__}: {e1}"[:300])
                        motion_phase(svc, "回 home")
                        home(a)
                        try:
                            out = take(svc, a, t_use, dest_, drops[cname], obstacles, speed, "top", grip, on_carry=on_carry, budget=budget_, **slot_kw)
                        except Exception as e4:  # noqa: BLE001
                            if not getattr(e4, "holding", False):
                                e4.args = (f"{e4}（此前侧向抓取：{str(e1)[:200]}）",)
                            raise
                    else:
                        if pre_top is None and (not side_fallback_ok(name, a, mode, e1) or getattr(e1, "deferrable", False)):
                            raise                           # 第一次尝试的规划时间用完（deferrable）：不改用侧抓，先做其余物体，之后用完整预算重试
                        e_side = e1
                        if pre_top is not None:
                            # 侧向接近的跟踪不可信、顶部下抓按头部粗估计可行（SIDE_TO_TOP，_take 已退回侧向后退点）：回 home，按求得的顶抓规划
                            # 重新接近（起点为 home 时 approach.run 直接采用，到位后 _take 先按闭环实测复核其放置位与抓取姿态）
                            rec.event("side_to_top", reason=f"{e1}"[:300])
                            motion_phase(svc, "回 home")
                            home(a)
                            try:
                                out = take(svc, a, t_use, dest_, drops[cname], obstacles, speed, "top", grip, pre=pre_top, on_carry=on_carry,
                                           budget=budget_, **slot_kw)
                            except PlanError as e3:
                                if not side_fallback_ok(name, a, mode, e3):
                                    e3.args = (f"{e3}（此前侧向抓取：{str(e1)[:200]}）",)
                                    raise
                                e_side = e3             # 顶抓按闭环实测不通过（或顶部跟踪一帧也没有跟上）：仍改回侧向抓取，接受粗估计
                        if pre_top is None or e_side is not e1:
                            # 顶部下抓的搬运序列不通过、尚未抓取（机械臂停在预抓取位）：回 home，改用侧向抓取重新接近、抓取与放入（SIDE_FALLBACK）。
                            # 显式给出 "side"：侧向接近的跟踪不可信时不再检查顶抓
                            rec.event("side_fallback", reason=f"{type(e_side).__name__}: {e_side}"[:300], after_top_switch=pre_top is not None)
                            motion_phase(svc, "回 home")
                            home(a)
                            try:
                                out = take(svc, a, t_use, dest_, drops[cname], obstacles, speed, "side", grip, on_carry=on_carry, budget=budget_, **slot_kw)
                            except Exception as e2:  # noqa: BLE001
                                if not getattr(e2, "holding", False):    # 两种方式都不通过：说明中保留顶抓的原因
                                    e2.args = (f"{e2}（此前顶部下抓：{str(e_side)[:200]}）",)
                                raise
            out["name"] = name
            take_timing(tk_info, out)
            tk_info = None
            rec.obj_end(out, "done" if out.get("released") else "failed")
            results.append(out)
            if not out.get("released"):                     # 没有夹到或夹紧后脱落：夹爪已张开，跳过这一件
                if not out.get("dropped") and out.get("pose_key"):
                    tl, ps = out["pose_key"]
                    skip_pose[name] = (a, [(tl, ps), (tl, ps + np.pi)])     # 两个等价朝向的夹持位置相同，都不再用
                why_miss = f"夹紧后物体脱落（{out.get('dropped_at')}）" if out.get("dropped") else \
                    f"没有夹到（夹持力 {out.get('force_n', 0):.2f} N，两指间距 {out.get('width_closed_m', 0) * 1e3:.0f} mm）"
                if not skip(name, a, why_miss, "miss"):
                    break
                continue
            done.append(name)
            drops[cname] += 1
            if execute and RELEASE_SNAP_S > 0 and dest_.get("release") == "above_rim":
                snap_after_release(name, a)
            for k2 in sorted(pick_names - set(done) - set(dup_reg)):  # 与这一件登记在同一实例上的物体（same_inst）：该实例已被带走，不再接近
                if frozenset((name, k2)) in same_inst:
                    dup_reg[k2] = name
                    skipped_run.append({"name": k2, "arm": chosen.get(k2), "kind": "missing",
                                        "error": f"与 {name} 登记在同一个实例上（point 相同或头部掩码重合度不低于 {SAME_INST_IOU}），该实例已由 {name} 放入，"
                                                 "不再接近；核对它的 point"})
                    retried.add(k2)                         # 不再重试
                    if k2 in pending:
                        pending.remove(k2)
                    rec.event("same_instance_skipped", name=k2, by=name)
            pe = placed_entry(cname, dest_, name, out)      # 放入后的已占用状态（预先规划下一件时按同一规则预计，见 start_pre）
            if pe is not None and pe[0] == "occupied":
                # 放进带模型的托盘：下一次两臂都在 home 的拍摄中核对它实际在哪个格（slot_check；参照图像为最近一次 home 时的拍摄）
                # 立起放入、按落定模型登记为高出沿口的物体同样在下一次两臂都在 home 时（换臂、重试、任务结束）按实际姿态核对（top_check），
                # 不为它单独归位拍摄，下一件直接接着抓；在那之前按落定模型的顶端登记（偏保守）。2026-11-24 ~ 12-01 曾在下一件之前先归位拍摄：
                # tray7 的遥控器、眼镜盒按放置规则都立起、都高出沿口，每件之后回 home 一次（2026-12-01 实机两次共 21 s，含重新拍摄 3.7 / 7.6 s），
                # 而两次核对时按格的几何该物体倒下后的最低顶端（15.4 / 12.5 cm）仍高于沿口，核对只把登记高度由 18.2 降到 15.4 cm 或维持不变；
                # 用户要求放完直接抓下一件
                occupied[cname][pe[1]] = dict(pe[2], source="release", before=home_sid)
            elif pe is not None:
                filled.setdefault(cname, []).append(pe[2])
                recheck = True                              # 放进没有模型的格：归位后按放入前后的图像检查（cavity_check）
            freed = unblocked(blocked, name, done, pending, unlocked)
            if freed:                                       # 阻挡物已搬走：被它挡住的物体立即重新排队（不等到队列末尾）
                pending.extend(freed)
                rec.event("unblocked", by=name, names=freed)
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"[:400]
            if tk_info is not None:                         # take 抛出异常：仍记录这次 take 已到达各阶段的时间戳
                take_timing(tk_info, None)
            else:
                stamps_take(False)
            rec.obj_end({"error": msg}, "failed")
            if getattr(e, "skip_ok", False):                # 没有夹持物体：竖直抬高 8 cm 后跳过这一件
                if not skip(name, a, msg, getattr(e, "kind", "other"), deferred=bool(getattr(e, "deferrable", False)), exc=e):
                    break
                continue
            error = {"name": name, "arm": a, "error": msg}
            if getattr(e, "observe_container", None):      # 失败的是观察容器，不是这一件物体
                error.update(name=f"{e.observe_container}@{a}", stage="observe_container", exc=e)
            if getattr(e, "holding", False):                # 夹着物体时出错：降低夹持力，提示操作员接住
                error["holding"] = True
                error["operator"] = ease_hold(svc, a, name)
                rec.event("holding_stop", msg=error["operator"])
            break
    pre_wait()                                              # 后台的预先规划结束后再返回
    svc.path_obstacles, svc.path_extra, svc._stamps = None, None, None
    motion_phase(svc, None)
    verify: dict = {}                                       # 名称 → (状态, 说明)，见 target.placed_states
    if error is None:
        for a in [x for x in (last,) if x]:
            # 回 home 失败（控制器不响应等）不使整个任务抛出异常：已放入的物体照常记为完成，失败单独返回（"home_error"），由调用方
            # （sail）处理。先重试一次。2026-12-01 21:13 new_4090 实机：大遥控器已放进 3 号格，回 home 30 s 未到位，异常使 do 失败，
            # 该件被记为失败并由 Agent 重复尝试
            for k_h in range(2):
                try:
                    home(a)
                    break
                except Exception as e_h:  # noqa: BLE001
                    if k_h == 1 or type(e_h).__name__ == "EmergencyStoppedError":
                        res["home_error"] = {"arm": a, "error": f"{type(e_h).__name__}: {e_h}"[:200]}
                        break
                    time.sleep(0.5)
        unchecked = any(it.get("source") == "release" and not it.get("checked") for items in filled.values() for it in items)
        unchecked_s = any(it.get("source") == "release" and not it.get("checked") for occ_ in occupied.values() for it in occ_.values())
        res["final_snap"] = svc.cmd_snap(None if unchecked or unchecked_s else ["head"])["snap_id"]     # 有刚放进格的物体：腕部图像也拍（cavity_check / slot_check）
        if unchecked:
            cavity_check(res["final_snap"])
        if unchecked_s:
            slot_check(res["final_snap"])
        if done:
            # 放入后的检查：松开只说明物体在容器上方被释放，不说明它留在了容器里（2026-11-16 水瓶落在收纳盒上弹到桌面，仍记为已放入）。
            # 两臂都在 home 时按结束时的头部图像判断：仍在容器外的桌面上看到的物体改记为失败。检查本身出错不影响任务结果
            t_v = time.time()
            try:
                prompt = {k: T[arms[0]][k].get("head_prompt") for k in dest_of}
                left = [k for k in dest_of if k not in done]
                cm = None
                for c_ in [c_["name"] for c_ in containers] + parent_names:     # 含格所属的收纳盒
                    cm_ = np.asarray(masks[c_]) > 0
                    cm = cm_ if cm is None else (cm | cm_)
                items = [{"name": k, "mask": masks[k], "prompt": prompt[k], "all_done": all(prompt[j] != prompt[k] for j in left)}
                         for k in done]
                verify = placed_states(svc, sid, res["final_snap"], items, known=[masks[k] for k in dest_of] + [masks[e] for e in extra_names], inside=cm,
                                       unsettled=left)
                # 放进没有模型的格的物体：落进格里之后头部图像中多半认不出（立着的、在深筒里的）。放入前后的图像显示该格里多了东西时，
                # “没有看到”改记为“在容器内”；已在容器外的桌面上看到的不改
                for cav, its in filled.items():
                    for it in its:
                        st_ = it.get("state") or {}
                        if st_.get("occupied") and verify.get(it["name"], ("",))[0] == "unseen":
                            pct = max([v_["changed"] for v_ in st_["views"].values() if v_.get("changed") is not None] + [0.0])
                            verify[it["name"]] = ("inside", f"放入前后的图像中格 {cav} 的开口内有 {pct * 100:.0f}% 发生变化")
                # 放进普通容器（篓子）、结束时没有看到的物体：按松开后该臂的腕部图像判断（被随后放入的物体压住、被篓壁挡住时头部图像
                # 看不到）。同一容器里另有同短语的物体（本次放入的、或 plan 的 inside）时无法区分是哪一件，不判断
                for th_ in rel_jobs:
                    th_.join(timeout=5.0)
                wrist_v: dict = {}
                for k_, (a_r, sid_r, err_r) in sorted(rel_snaps.items()):
                    if verify.get(k_, ("",))[0] != "unseen":
                        continue
                    if sid_r is None:
                        wrist_v[k_] = {"error": err_r}
                        continue
                    c_k = dest_of[k_]
                    ph_k = list(dict.fromkeys(([prompt[k_][5:]] if (prompt.get(k_) or "").startswith("text:") else [])
                                              + _phrases(by_name[k_].get("text"))))
                    peers = [j for j in done if j != k_ and dest_of.get(j) == c_k] + [j for j, c_j in plain_in.items() if c_j == c_k]
                    same_ph = [j for j in peers if set(_phrases(by_name[j].get("text"))) & set(ph_k)]
                    if same_ph:
                        wrist_v[k_] = {"snap": sid_r, "skipped": f"{c_k} 里另有同短语的物体 {same_ph}"}
                        continue
                    ok_w, why_w = released_into(svc, sid_r, a_r, ph_k, by_name[c_k].get("text"))
                    wrist_v[k_] = {"snap": sid_r, "inside": ok_w, "why": why_w}
                    if ok_w:
                        verify[k_] = ("inside", why_w)
                if wrist_v:
                    rec.event("verify_wrist", checks=wrist_v)
                    res["verify_wrist"] = wrist_v
                rec.event("verify", states={k: v[0] for k, v in verify.items()}, seconds=round(time.time() - t_v, 2))
            except Exception as e_v:  # noqa: BLE001
                rec.event("verify_failed", error=f"{type(e_v).__name__}: {e_v}"[:200])
    elif error.get("stage") == "observe_container":
        # 观察容器失败（识别、跟踪、规划）后停止：夹爪中没有物体，机械臂在容器上方的观察位附近或仍在 home，回 home。此前停在观察位，
        # 下一次任务要求两臂在 home，须先手动复位（2026-11-17）。急停、硬件故障等 robot_utils 异常（RobotError）不自动运动
        # 异常基类在 robot_utils.errors（包的顶层同样导出）。此前写成 robot_utils.exceptions（没有这个模块）：执行到这里时抛出
        # ModuleNotFoundError，观察容器失败后不回 home、任务记录不收尾、原始错误被覆盖
        from robot_utils.errors import RobotError

        if not isinstance(error.get("exc"), RobotError):
            try:
                home(error["arm"])
                error["homed"] = True
            except Exception as e_h:  # noqa: BLE001
                error["home_error"] = f"{type(e_h).__name__}: {e_h}"[:200]
    if error is not None:
        error.pop("exc", None)
    outside =[k for k in done if verify.get(k, ("",))[0] == "outside"]
    cav_state = {it["name"]: dict(it["state"], cavity=cav) for cav, its in filled.items() for it in its if it.get("state")}
    for r_ in results:
        if r_.get("released") and r_.get("name") in verify:
            r_["verified"] = r_["name"] not in outside
            r_["verify"] = {"state": verify[r_["name"]][0], "why": verify[r_["name"]][1]}
        if r_.get("released") and r_.get("name") in cav_state:
            r_["cavity_check"] = cav_state[r_["name"]]
    unverified = [{"name": k, "arm": chosen.get(k), "error": f"放入后的检查：{verify[k][1]}", "kind": "unverified"} for k in outside]
    # 带模型托盘的格的占用（含本次放入的与 plan 中 inside 的）：{容器: {格号: {"name", "source", "above_rim_cm"}}}，above_rim_cm 为登记的顶端
    # 高出该格沿口最高处（rim_h，与 inside 的登记方式相同）的高度 cm。vla.do 据此在后续各段把已放入的物体按 inside 登记
    occupancy: dict = {}
    for c_, occ_ in occupied.items():
        d0_ = dests[arms[0]].get(c_)
        if d0_ is None:
            continue
        rims_ = {s_["id"]: float(s_["rim_h"]) for s_ in d0_["slots"]}
        occupancy[c_] = {str(k_): {"name": v_["name"], "source": v_.get("source"),
                                   "above_rim_cm": None if v_.get("top") is None else round(max(0.0, (float(v_["top"]) - rims_[k_]) * 100.0), 1)}
                         for k_, v_ in occ_.items() if k_ in rims_}
    timing["t_end"] = round(time.time(), 3)
    res.update({"executed": True, "completed": [k for k in done if k not in outside], "occupancy": occupancy, "recovery": policy.to_dict(),
                "failed": with_history([sig.terminal(x) for x in skipped_run if x["name"] not in done] + [sig.terminal(x, "unverified") for x in unverified],
                                       skipped_run + unverified, results),
                "attempts_skipped": skipped_run,
                "verify": {k: {"state": v[0], "why": v[1]} for k, v in verify.items()},
                "retried": sorted(retried), "picks": picks, "results": results, "error": error, "seconds": round(time.time() - t0, 2),
                "relocated": relocated})
    rec.end_run({k: res[k] for k in ("completed", "seconds", "order", "arms", "timing")}, None if error is None else f"{error['name']}：{error['error']}")
    return res


def motion_test(svc, arm: str, point, height: float = 0.20, width: float = 0.065, mode: str = "auto", execute: bool = False,
                avoid=()) -> dict:
    """空桌面上的运动试验：在头部图像像素 point 处假设一个高 height、直径 width 的物体（不做视觉），按 plan_approach
    规划接近路径；execute=true 时依次经过 过渡点 → 预抓取位 → （张开到下探宽度）→ 抓取位 → 预抓取位 → （闭合）→ 过渡点，
    每段经 checked_move 检查（含夹爪与 avoid 中的物体），不夹取，最后归位。用于验证新的抓取姿态与路径检查。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    foot = cal.head_point(arm, list(point), 0.0)
    foot = foot - cal.height_of(arm, foot) * n
    e1, _ = hl._horizontal_basis(n)
    r = {"centre": foot, "axis": e1, "length": width, "width": width, "height": height, "height_top": height, "height_upper": height + 0.01}
    obs = []
    if avoid:                                               # 需要避开的物体：头部图像上的点 → 粗定位的占地矩形与高度上界
        sid = svc.cmd_snap(["head"])["snap_id"]
        for k, o in enumerate(avoid):
            t = make_target(svc, arm, sid, o["point"], o.get("height_cm"), largest=bool(o.get("container")), text=o.get("text"))
            obs.append({"name": o.get("name", f"物体{k}"), "foot": t["foot"], "axis": np.asarray(t["fp"]["axis"], float),
                        "length": t["fp"]["length"], "width": t["fp"]["width"], "h_up": t["h_obs"]})
    svc.path_obstacles = obs or None
    try:
        return _motion_test(svc, arm, foot, r, mode, execute, obs)
    finally:
        svc.path_obstacles = None


def _motion_test(svc, arm, foot, r, mode, execute, obs) -> dict:
    cal, a = svc.calib, svc.arm(arm)
    pg, why = plan_approach(svc, arm, foot, r, obs, mode)
    res = {"foot": foot, "mode": None if pg is None else pg["mode"], "not_used": why, "executed": False,
           "avoid": [{k: o[k] for k in ("name", "foot", "length", "width", "h_up")} for o in obs]}
    if pg is None:
        return res
    res.update({"tilt": pg["tilt"], "az": pg.get("az"), "cost": pg["cost"], "segments": pg["segments"],
                "transit_h": pg["hi"]["h"] if pg["hi"] else None, "pregrasp_tcp": pg["tcp"], "grasp_tcp": pg["grasp_tcp"]})
    if not execute:
        return res
    spd = svc.lim.max_speed
    max_open = float(a.backend.gripper_max_width_m)
    gc, go_ = GRIP_CLOSED_W / max_open, float(pg["open_w"]) / max_open
    via = [("后退点" if pg["hi"].get("back") else "过渡点", pg["hi"]["pose"], gc)] if pg["hi"] else []
    # 夹爪：途中闭合；到预抓取位后张开到下探宽度，下探、返回预抓取位后闭合，再经过渡点离开
    seq = via + [("预抓取位", pg["pose"], gc), ("张开", None, go_), ("抓取位", cal.flange_for_R(arm, pg["grasp_tcp"], pg["R"]), go_),
                 ("预抓取位", pg["pose"], go_), ("闭合", None, gc)] + via
    moves = []
    for name, pose, g in seq:
        t0 = time.time()
        if pose is None:
            set_grip(svc, arm, g * max_open)
            moves.append({"to": name, "seconds": round(time.time() - t0, 2), "width_mm": round(svc._width(arm) * 1e3, 1)})
            continue
        m = checked_move(svc, arm, pose, spd, wait=True, gripper=g)
        tcp = cal.tcp_of(arm, np.asarray(a.get_pose(), float))
        moves.append({"to": name, "seconds": round(time.time() - t0, 2), "path_dev_cm": round(m["path_dev"] * 100, 1),
                      "dq_max_deg": round(float(np.degrees(m["dq_max"])), 1),
                      "tcp_err_mm": round(float(np.linalg.norm(tcp - cal.tcp_of(arm, np.asarray(pose, float)))) * 1e3, 1)})
    go_home(svc, arm, spd)
    res.update({"executed": True, "moves": moves})
    return res


def grasp_test(svc, arm: str, point, height_cm=None, mode: str = "side", avoid=(), execute: bool = False, lift: float = 0.05,
               hold_s: float = 1.0, text=None) -> dict:
    """实物抓取试验：闭环接近（指定抓取方式）→ 下探 / 推进 → 夹紧 → 抬高 lift → 停 hold_s → 放回原处 → 松开 → 后退到预抓取位 → 归位。
    不搬运。avoid：需要避开的其他物体 [{"name", "point", "height_cm", "container"}]（头部图像上的点）。每段运动经 checked_move 检查。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    sid = svc.cmd_snap()["snap_id"]
    t = make_target(svc, arm, sid, point, height_cm, text=text)
    obs = []
    for k, o in enumerate(avoid or ()):
        to = make_target(svc, arm, sid, o["point"], o.get("height_cm"), largest=bool(o.get("container")), text=o.get("text"))
        obs.append({"name": o.get("name", f"物体{k}"), "foot": to["foot"], "axis": np.asarray(to["fp"]["axis"], float),
                    "length": to["fp"]["length"], "width": to["fp"]["width"], "h_up": to["h_obs"], "radius": to["radius"]})
    if not execute:
        svc.path_obstacles = obs or None
        try:
            return approach.run(svc, arm, t, execute=False, obstacles=obs, mode=mode)
        finally:
            svc.path_obstacles = None
    import viz

    rec = svc.rec
    rec.start_run("grasp_test", f"抓取试验 {arm} {mode}", request={"arm": arm, "point": point, "height_cm": height_cm, "mode": mode,
                                                                    "avoid": list(avoid or ())})
    rec.scene(svc.snap_image(sid, "head"), [{"name": "target", "role": "object", "contour": viz.contour(t["head_mask"], eps=1.5)}])
    rec.obj_start("target", arm, "take", {"obstacles": obs})
    svc.path_obstacles = obs or None
    seg, out = {}, {"arm": arm}
    mrec = MotionRecorder(svc, arm).__enter__()
    try:
        r = approach.run(svc, arm, t, execute=True, obstacles=obs, mode=mode)
        seg["approach"] = r["seconds"]
        e, c, R = r["estimate"], np.asarray(r["centre_final"], float), r["R"]
        mode_ = r.get("mode", "top")
        fr = r.get("final_rect")
        gp_ = grasp_params(svc, arm, r)
        open_w, close_w, h_g = gp_["base_w"], gp_["close_w"], gp_["h_g"]
        g_pose = cal.flange_for_R(arm, c + h_g * n, R)
        up_pose = cal.flange_for_R(arm, c + (h_g + lift) * n, R)
        err = check_chain(svc, arm, [("抓取位", g_pose), ("抬高位", up_pose)], below_from=2, below=h_g, width=open_w)["err"]
        if err:
            raise RuntimeError(f"[{arm}] {err}；未抓取")
        t0 = time.time()
        motion_phase(svc, "下探")
        set_grip(svc, arm, open_w)
        checked_move(svc, arm, g_pose, None, wait=True, detour=False)
        seg["descend"] = time.time() - t0
        cc = close_and_check(svc, arm, close_w)
        seg["close"] = cc["seconds"]
        width, force, grasped = cc["width"], cc["force"], cc["grasped"]
        out.update({"mode": mode_, "grasped": grasped, "width_closed_m": width, "close_width_m": close_w, "open_width_m": open_w,
                    "force_n": force, "grasp_height": h_g, "estimate": e, "final_rect": fr,
                    "servo": {k: r[k] for k in ("t_tracking", "init_tries", "motion_s", "retargets", "final_corrections", "aligned",
                                                "trusted", "coarse_to_final_mm", "frames", "tilt")}})
        if grasped:
            t0 = time.time()
            motion_phase(svc, "抬高、放回")
            checked_move(svc, arm, up_pose, None, wait=True, holding=True, below=h_g)
            seg["lift"] = time.time() - t0
            time.sleep(hold_s)
            out["width_lifted_m"] = svc._width(arm)
            out["held"] = bool(out["width_lifted_m"] - close_w >= 0.003)
            t0 = time.time()
            checked_move(svc, arm, g_pose, None, wait=True, holding=True, below=h_g, detour=False)
            seg["lower"] = time.time() - t0
        motion_phase(svc, "松开、后退、归位")
        set_grip(svc, arm, open_w)
        out["released_back"] = True
        t0 = time.time()
        out["retreat"] = retreat(svc, arm, retreat_point(e, c, h_g, R, mode_, n), R)
        seg["retreat"] = time.time() - t0
        if out["retreat"] != "回 home":
            go_home(svc, arm, svc.lim.max_speed)
        out["segments_s"] = {k: round(float(v), 2) for k, v in seg.items()}
        rec.obj_end(out, "done" if out.get("grasped") else "failed")
        rec.end_run({"grasped": out.get("grasped"), "held": out.get("held")})
        return out
    except Exception as e:
        held = bool(out.get("grasped")) and "released_back" not in out
        if held:                                            # 夹着物体时出错：降低夹持力，提示操作员接住
            note = ease_hold(svc, arm, "目标")
            e.args = (f"{e}；{note}",) + tuple(e.args[1:])
        rec.obj_end({"error": f"{type(e).__name__}: {e}"[:400]}, "failed")
        rec.end_run(error=f"{type(e).__name__}: {e}"[:400])
        raise
    finally:
        mrec.__exit__()
        motion_phase(svc, None)
        svc.path_obstacles = None
