"""影子检查：程序自己校验模型给出的 point、自己测量物体高度，只记录与警告，不改变任何行为。

pickplace.run 在登记、选臂、排序、分配放置位之后调用 run_checks（两臂都在 home，用任务开始时那一帧三路图像）。结果写入返回值的
checks[物体]、warnings（带前缀 WARN_TAG）与任务记录的事件 shadow_checks；之后的选臂、规划、选格与执行仍使用模型给出的 point 与
height_cm。本模块只读取已登记的掩码与快照，不修改任何输入（掩码、目标描述、物体清单）；ENABLED = False 时不运行。

point 校验（只用已登记的头部掩码，不另做分割请求）：
    prompt      头部掩码来自点提示（文本没有印证）：列出所用的短语、各短语为什么没有合格的实例（target._head_mask_src 的 diag）
    background  掩码疑似背景：最大连通域不足掩码面积的 BG_LARGEST，或掩码面积 / 凸包面积 < BG_SOLIDITY
    footprint   头部粗略占地（按 height_cm 中值求得，即 make_target 的 fp）明显小于掩码投影到桌面后的横向宽度：
                横向宽度（round 物体取短边）不足其 FOOT_RATIO → “height_cm 可能偏高”，并给出不再触发该警告的最大高度作为上限建议
    overlap     两个物体的 point 相距不超过 SAME_POINT_PX，或头部掩码重合度 ≥ OVERLAP_IOU，或面积相近（较小者 ≥ 较大者的 OVERLAP_CONTAIN[1]）
                且较小者的 OVERLAP_CONTAIN[0] 以上落在较大者内

高度的影子测量（height）：
    腕部掩码    头部掩码在若干高度（LAYERS，不依赖 height_cm）上反投影、投到腕部图像得到预测区域；第 1 轮每件物体取预测区域中心一个点，
                全部物体合并为每个腕部视角一次批量点提示（segment_each，每次至多 EACH_MAX 个点）；候选与预测区域的重合度低于 ROUND2_IOU
                的物体第 2 轮单独请求（中心与四周共 5 个点）。取与预测区域重合度最高的候选（见 _wrist_masks）
    高度        各视角的“两平面区域”（掩码外轮廓在桌面与高度 h 两个水平面上的反投影之交，即直柱体在高度 h 下的占地）在 ±SHIFT_MAX
                平移内对齐后的重合度，两两平均；在 H_RANGE 内取最高处。物体为直柱体且 h 等于其高度时各视角的结果都是真实占地；
                h 偏高 / 偏低时各视角沿各自的视线方向被削去 / 拉长，形状互不相同。平移对齐吸收头部与腕部之间的配准偏差（实拍 2~14 mm）。
                被夹爪或图像边界截断的腕部掩码（外轮廓紧邻遮挡区的比例 > OCC_MAX）不参与；少于两个视角时不给出
    置信度      峰值重合度 ≥ CONF_SCORE 且峰的宽度（重合度不低于峰值 − BAND_DROP 的高度范围）≤ CONF_BAND 为 "high"，否则 "low"
    一致性      只对 "high"：模型范围 [下限, 上限] 与测量值 e 相差超过 max(H_MARGIN[0], H_MARGIN[1] × e) 时判为不一致并警告

测得的是“等效直柱体高度”。顶部收窄或边缘圆滑的物体低于最高点。实拍快照（rb 会话 20261118_230307 的 s003 / s006 / s015、
20261118_205614 的 s004；真值为近似值）：置信度 high 的 15 件次误差 −2.05 ~ +1.5 cm，平均绝对误差 1.0 cm（圆角眼镜盒偏低 0.25~2 cm，
口香糖罐 8.0 cm、近似真值 6~7 待复核）；透明水瓶 17.5~17.8 cm（约 20.5，置信度 low）。一致性的余量据此取 2 cm / 25%。
合成长方体（标定一致；腕部掩码另平移 5~8 mm 模拟配准偏差）的误差见 test_shadow.py。
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

import hull as hl

ENABLED = True                     # pickplace.run 是否运行影子检查（关闭时返回值没有 checks 字段，行为相同）
WARN_TAG = "（影子检查）"            # 写入 warnings 的影子检查警告的前缀

# ---- point 校验 ----
SAME_POINT_PX = 6                  # 两个物体的 point 相距不超过该值 px 视为共用（与 target.HEAD_TEXT_TOL 相同）
OVERLAP_IOU = 0.5                  # 两个物体的头部掩码重合度不低于该值：可能是同一个实例
OVERLAP_CONTAIN = (0.8, 0.5)       # 较小的掩码有该比例以上落在较大的掩码内、且面积不小于较大者的该比例：可能是同一个实例。面积相差悬殊时
#                                    不算（容器与其中或其前方的物体、合成世界中互相遮挡的物体）
BG_LARGEST = 0.7                   # 背景判据 1：最大连通域不足掩码面积的该比例（由零散碎片组成）
BG_SOLIDITY = 0.35                 # 背景判据 2：掩码面积 / 凸包面积低于该值（细长交错的条纹）
#                                    依据：2026-11-18/19 实拍 4 张头部图像中 39 个物体掩码（遥控器、眼镜盒、水瓶、木块、托盘、篓子等）最大连通域
#                                    都 ≥ 99%，面积 / 凸包面积 ≥ 0.82，唯一例外是图像边缘的不规则黑色物体（0.46）；
#                                    2026-11-18 20:59 小遥控器的 point 落在桌布上，点提示得到的格子布条纹由 153 块组成，最大一块占 45%，比值 0.24。
#                                    “贴着图像边缘”不作判据：篓子、电视遥控器部分在视野外时掩码同样触及图像边缘
FOOT_RATIO = 0.6                   # 头部粗略占地的横向宽度（round 物体取短边）不足掩码横向宽度的该比例时警告 height_cm 可能偏高
FOOT_STEP = 0.005                  # 高度上限建议：从 height_cm 中值向下每 FOOT_STEP 求一次占地，取比例恢复到 FOOT_RATIO 以上（不再警告）的最大高度。
#                                    取“不再警告”而不是“占地完全恢复”：建议值偏低时物体作为障碍物的高度上界也偏低，有碰撞风险
#                                    （2026-11-19 口香糖罐按 85% 恢复为 5.0 cm，低于实际的约 6~7 cm）
FOOT_ROLES = ("object", "obstacle", "container")    # 做占地与高度检查的角色（不含托盘模型、格、收纳盒本身、格里的物体）

# ---- 高度的影子测量 ----
LAYERS = (0.0, 0.01, 0.02, 0.04, 0.07, 0.11, 0.16, 0.22, 0.30)    # 腕部预测区域所用的高度 m（不超过头部掩码的几何上界）
WRIST_Z_MIN = 0.05                 # 某一高度的预测区域上有点距腕部相机（沿光轴）不足该值 m 或在相机后方时不用这一层（_wrist_masks）。
#                                    机械臂不在 home、腕部相机低于该高度时投影坐标极大或为 NaN，cv2.fillPoly 极慢且区域错误：
#                                    2026-12-04 18:41 new_4090 条件 b 失败后左臂停在桌面上方 34 cm，影子检查在发出腕部分割请求之前
#                                    用了 77 s（离线复现 42 s，两臂在 home 时 0.07 s）
EACH_MAX = 15                      # 一次批量点提示的点数上限（分割服务一次至多 16 个物体）
PRED_IOU_MIN = 0.2                 # 腕部候选与预测区域的重合度下限（同 opening.PRED_IOU_MIN）
ROUND2_IOU = 0.5                   # 第 1 轮（每件一个点）候选与预测区域的重合度低于该值时，第 2 轮单独请求（中心与四周 5 个点）再选一次
AREA_MAX = 0.25                    # 腕部候选掩码的面积上限（占图像的比例）
OCC_MAX = 0.05                     # 腕部掩码外轮廓紧邻夹爪遮挡区或图像边界的比例上限：超过时被截断，不参与高度
H_RANGE = (0.005, 0.35)            # 高度搜索范围 m（不依赖 height_cm）
H_COARSE, H_FINE = 0.005, 0.0025   # 搜索步长：先粗后细（最优处 ±H_COARSE 内细搜）
GRID = 0.002                       # 两平面区域的栅格 m
SHIFT_MAX = 0.02                   # 两视角之间的平移对齐范围 m（头部与腕部之间的配准偏差）
GRID_MAX = 600                     # 栅格边长上限（格）：区域超过 1.2 m 时该高度不比较
CONF_SCORE, CONF_BAND, BAND_DROP = 0.85, 0.02, 0.03
H_MARGIN = (0.02, 0.25)            # 一致性的余量：max(2 cm, 25% × 测量值)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = float((a | b).sum())
    return float((a & b).sum()) / u if u > 0 else 0.0


def _mask_shape(m: np.ndarray) -> dict:
    """掩码的形状量：连通域数、最大连通域占比、面积 / 凸包面积、是否触及图像边缘（离边界 ≤ 3 px）。"""
    m8 = m.astype(np.uint8)
    k, _, st, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    area = float(m.sum())
    hull_a = float(cv2.contourArea(cv2.convexHull(cv2.findNonZero(m8))))
    ys, xs = np.nonzero(m)
    H, W = m.shape[:2]
    return {"area_px": int(area), "components": int(len(areas)), "largest": round(float(areas.max()) / max(area, 1.0), 3),
            "solidity": round(area / max(hull_a, 1.0), 3),
            "touches_border": bool(xs.min() <= 3 or ys.min() <= 3 or xs.max() >= W - 4 or ys.max() >= H - 4)}


def background(m: np.ndarray) -> tuple:
    """掩码 m 是否疑似背景（桌布花纹等，判据见 BG_LARGEST、BG_SOLIDITY）：返回 (结论, _mask_shape 的形状量)。
    影子检查（1b）、带模型容器的位姿可信度（pickplace.dest_untrusted）与 point 吸附（sail/generate_plan.py）共用。"""
    sh = _mask_shape(np.asarray(m) > 0)
    return bool(sh["largest"] < BG_LARGEST or sh["solidity"] < BG_SOLIDITY), sh


def background_text(sh: dict) -> str:
    """background 的形状量 → 中文说明。"""
    return (f"由 {sh['components']} 块组成，最大一块占 {sh['largest'] * 100:.0f}%，面积 / 凸包面积 {sh['solidity']:.2f}"
            f"（物体的掩码通常为一整块、该比值 ≥ 0.8）")


def _prompt_reasons(d: Optional[dict]) -> list:
    """target._head_mask_src 的 diag → 各短语为什么没有合格的实例（中文说明）。"""
    out = []
    for p in (d or {}).get("phrases", []):
        ph, n = p["phrase"], int(p["n"])
        if n == 0:
            out.append(f"{ph!r} 没有实例")
            continue
        parts = []
        if p["area_out"]:
            parts.append(f"{p['area_out']} 个面积超出范围")
        if p["miss"]:
            near = "" if p.get("nearest_px") is None else \
                f"，最近的距 point {p['nearest_px']:.0f} px（实例中心约 [{p['nearest_uv'][0]:.0f}, {p['nearest_uv'][1]:.0f}]）"
            parts.append(f"{p['miss']} 个不包含 point（容差 6 px）{near}")
        if p.get("wall"):                                   # 格：包含 point 但含外壁点的实例（可能是整段收纳盒，见 target._wall_uv）
            parts.append(f"{p['wall']} 个含格的外壁点（可能是整段收纳盒）")
        out.append(f"{ph!r} 有 {n} 个实例：" + "，".join(parts))
    return out


def _footprint(cal, ref: str, m: np.ndarray, h: float, round_obj: bool) -> dict:
    """按高度 h 求头部粗略占地（hull.footprint_from_mask，与 make_target 相同），并与掩码投影到桌面后的横向宽度比较。
    横向：垂直于头部视线的水平方向。物体放在桌面上、没有向外悬出的部分时，掩码投影的横向宽度等于物体的横向宽度，与高度无关；
    按偏高的高度沿视线方向腐蚀后，横向两侧的部分先被削去。round 物体（俯视为圆）的直径等于横向宽度，取占地的短边比较。"""
    n = cal.table_n[ref]
    fp = hl.footprint_from_mask(cal, ref, m, h)
    view = np.asarray(fp["view"], float)
    lat = np.cross(n, view)
    hv = hl.View.head(cal, ref, m)
    P = hv.backproject(hv.outline(400), cal.table_p[ref], n)
    mask_lat = float(np.ptp(P @ lat))
    ax = np.asarray(fp["axis"], float)
    pe = np.cross(n, ax)
    fp_lat = float(abs(fp["length"] * (ax @ lat)) + abs(fp["width"] * (pe @ lat)))
    q = (min(fp["length"], fp["width"]) if round_obj else fp_lat) / max(mask_lat, 1e-6)
    return {"fp": fp, "fp_lat": fp_lat, "mask_lat": mask_lat, "ratio": q}


# ---------------------------------------------------------------------- #
# 高度的影子测量
# ---------------------------------------------------------------------- #
def _wrist_masks(svc, sid: str, heads: dict, geom: dict, counter: list) -> dict:
    """各物体在两张腕部图像中的掩码：{名称: {相机: {"mask": 掩码或 None, "pred_iou": 与预测区域的最高重合度}}}（预测区域不在该图像内的不列出）。
    heads：{名称: 头部掩码}；geom：{名称: 头部掩码的几何高度上界 m}。

    分割服务把同一请求中的各点作为同一帧里的不同物体，掩码互不重叠：同一物体的多个点放在一个请求里时，物体被这几个点瓜分
    （实拍：中心点得到整件，四周的点只剩几十像素）；别的物体的点落在它上面时它也会被瓜分（2026-11-19 实拍 s003：
    浅蓝眼镜盒与其他物体的点同批时没有候选，单独请求时重合度 0.77）。因此分两轮：
      1. 每件物体只取预测区域中心一个点，全部物体合并为批量点提示（每次至多 EACH_MAX 个点）；
      2. 第 1 轮候选与预测区域的重合度低于 ROUND2_IOU 的物体，各自单独一次请求：中心及四周 4 个点（四周取预测区域范围的 ±0.2），
         与第 1 轮的候选一起取重合度最高者。"""
    from target import gripper_ignore

    cal = svc.calib
    snap = svc.snaps[sid]
    out: dict = {}
    if not hasattr(svc, "segment_each"):
        return out
    for arm in ("left", "right"):
        cam = f"{arm}_wrist"
        if cam not in (snap.get("files") or {}):
            continue
        pose = snap["poses"][arm]
        w = float(snap["grippers"][arm])
        ign = np.asarray(gripper_ignore(svc, arm, w, w)) > 0
        H, W = ign.shape[:2]
        cands, preds = {}, {}                               # 名称 → [(候选点, ...)]；名称 → 各高度的预测区域
        for k, m in heads.items():
            hv = hl.View.head(cal, arm, m)
            outline = hv.outline()
            layers = []
            for h in [x for x in LAYERS if x <= max(geom[k], 0.01)]:
                p, n = cal.plane(arm, h)
                P_ = hv.backproject(outline, p, n)
                z_ = cal.wrist_depth(arm, pose, P_)
                if not np.all(np.isfinite(z_)) or float(np.min(z_)) < WRIST_Z_MIN:
                    continue
                uv = cal.project_wrist(arm, pose, P_, img_size=(W, H))
                pm = np.zeros((H, W), np.uint8)
                cv2.fillPoly(pm, [np.rint(uv).astype(np.int32)], 1)
                layers.append(pm > 0)
            if not layers:
                continue
            union = np.logical_or.reduce(layers)
            if float((union & ~ign).sum()) < 50:
                continue
            mid = layers[min(len(layers) - 1, 1)]
            ys, xs = np.nonzero(mid if mid.any() else union)
            cu, cv_ = float(xs.mean()), float(ys.mean())
            du, dv = 0.2 * float(xs.max() - xs.min()), 0.2 * float(ys.max() - ys.min())
            pts = [[pu, pv] for pu, pv in ((cu, cv_), (cu + du, cv_), (cu - du, cv_), (cu, cv_ + dv), (cu, cv_ - dv))
                   if 0 <= pu < W and 0 <= pv < H and not ign[int(pv), int(pu)]]
            if pts:
                preds[k], cands[k] = layers, pts
                out.setdefault(k, {})[cam] = {"mask": None, "pred_iou": 0.0}

        def take(k, insts):
            """候选中与预测区域重合度最高者（面积在范围内，与此前的候选比较）；达到 PRED_IOU_MIN 时采用。"""
            best, bi = None, float(out[k][cam]["pred_iou"])
            for it in insts:
                cm = None if it.get("mask") is None else np.asarray(it["mask"]) > 0
                if cm is None or cm.shape != (H, W) or not 50 < cm.sum() < AREA_MAX * cm.size:
                    continue
                iou = max(_iou(cm, p_) for p_ in preds[k])
                if iou > bi:
                    best, bi = cm, iou
            if best is not None:
                out[k][cam] = {"mask": best if bi >= PRED_IOU_MIN else None, "pred_iou": round(bi, 3)}

        first = list(cands)                                 # 第 1 轮：每件一个点（中心；中心在夹爪区域内时取第一个可用的四周点），批量
        for i0 in range(0, len(first), EACH_MAX):
            ks = first[i0:i0 + EACH_MAX]
            counter[0] += 1
            for k, it in zip(ks, svc.segment_each(sid, cam, [cands[k][0] for k in ks])):
                take(k, [it])
        for k in cands:                                     # 第 2 轮：候选不够好的物体单独请求
            if out[k][cam]["pred_iou"] < ROUND2_IOU:
                counter[0] += 1
                take(k, svc.segment_each(sid, cam, cands[k]))
    return out


def _wrist_view(svc, sid: str, cam: str, mask: np.ndarray, ref: str) -> hl.View:
    """腕部视角（ref 臂基座系；另一条臂的腕部相机经两臂头部外参换算，同 grasp_geom.Calib.to_arm）。"""
    from target import gripper_ignore

    cal = svc.calib
    arm = cam.split("_")[0]
    snap = svc.snaps[sid]
    w = float(snap["grippers"][arm])
    T = np.linalg.inv(cal.wrist_cam_T(arm, snap["poses"][arm]))
    if arm != ref:
        T = T @ (cal.T_base_head[arm] @ np.linalg.inv(cal.T_base_head[ref]))
    return hl.View(cam, T, cal.cams[cam], mask, gripper_ignore(svc, arm, w, w))


def _score(cal, ref: str, outlines: list, views: list, h: float) -> tuple:
    """高度 h 下各视角两平面区域两两在 ±SHIFT_MAX 平移内的最高重合度的平均值，与各对的最优平移（m，第二个视角相对第一个）。"""
    n = cal.table_n[ref]
    e1, e2 = hl._horizontal_basis(n)
    p0 = np.asarray(cal.table_p[ref], float)
    polys = []
    for v, out in zip(views, outlines):
        ps = []
        for z in (0.0, h):
            P = v.backproject(out, p0 + z * n, n) - p0
            ps.append(np.column_stack([P @ e1, P @ e2]))
        polys.append(ps)
    allp = np.vstack([q for ps in polys for q in ps])
    lo = allp.min(axis=0) - 0.01
    size = np.ceil((allp.max(axis=0) + 0.01 - lo) / GRID).astype(int) + 1
    if size.max() > GRID_MAX:
        return 0.0, []
    regs = []
    for ps in polys:
        ms = []
        for q in ps:
            m = np.zeros((int(size[1]), int(size[0])), np.uint8)
            cv2.fillPoly(m, [np.rint((q - lo) / GRID).astype(np.int32)], 1)
            ms.append(m)
        regs.append((ms[0] & ms[1]).astype(np.float32))
    r = int(round(SHIFT_MAX / GRID))
    pairs = []
    for i in range(len(regs)):
        for j in range(i + 1, len(regs)):
            a, b = regs[i], regs[j]
            sa, sb = float(a.sum()), float(b.sum())
            if sa < 4 or sb < 4:
                pairs.append((0.0, (0.0, 0.0)))
                continue
            ys, xs = np.nonzero(b)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            big = np.zeros((a.shape[0] + 2 * r, a.shape[1] + 2 * r), np.float32)
            big[r:r + a.shape[0], r:r + a.shape[1]] = a
            inter = cv2.matchTemplate(big[y0:y1 + 2 * r, x0:x1 + 2 * r], b[y0:y1, x0:x1], cv2.TM_CCORR)
            iou = inter / np.maximum(sa + sb - inter, 1.0)
            k = np.unravel_index(int(np.argmax(iou)), iou.shape)
            pairs.append((float(iou[k]), ((int(k[1]) - r) * GRID, (int(k[0]) - r) * GRID)))
    return float(np.mean([p[0] for p in pairs])), pairs


def estimate_height(cal, ref: str, views: list) -> dict:
    """多视角两平面区域对齐的高度估计（见模块说明）。views：同一臂基座系中的视角（第一个为头部）。
    返回 {"est": m, "score", "band": (下, 上) m, "shifts": {"头部+腕部": (沿 e1, 沿 e2) m}, "confidence"}。"""
    outlines = [v.outline() for v in views]
    hs = np.arange(H_RANGE[0], H_RANGE[1] + 1e-9, H_COARSE)
    curve = [(float(h),) + _score(cal, ref, outlines, views, float(h)) for h in hs]
    k = int(np.argmax([c[1] for c in curve]))
    best = curve[k]
    for h in np.arange(max(H_RANGE[0], best[0] - H_COARSE), min(H_RANGE[1], best[0] + H_COARSE) + 1e-9, H_FINE):
        c = (float(h),) + _score(cal, ref, outlines, views, float(h))
        if c[1] > best[1]:
            best = c
    near = [c[0] for c in curve if c[1] >= best[1] - BAND_DROP]
    band = (min(near + [best[0]]), max(near + [best[0]]))
    names = [v.name for v in views]
    pair_names = [f"{names[i]}+{names[j]}" for i in range(len(names)) for j in range(i + 1, len(names))]
    conf = "high" if best[1] >= CONF_SCORE and band[1] - band[0] <= CONF_BAND else "low"
    return {"est": best[0], "score": best[1], "band": band, "shifts": dict(zip(pair_names, [p[1] for p in best[2]])), "confidence": conf}


# ---------------------------------------------------------------------- #
# 入口
# ---------------------------------------------------------------------- #
def run_checks(svc, sid: str, by_name: dict, src: dict, masks: dict, roles: dict, diag: Optional[dict] = None, ref: str = "left") -> dict:
    """影子检查（只读）。by_name：plan 中的全部物体 {名称: 物体（point、height_cm、text、round、part_of、inside）}；src：{名称: (头部掩码, 来源)}；
    masks：{名称: 登记所用的头部掩码}；roles：{名称: "object" 被搬运的物体 / "obstacle" / "container" 篓子等 / "tray" 带模型的容器 /
    "cavity" 格 / "organizer" 格所属的收纳盒 / "inside" 格里的物体}；diag：{名称: target._head_mask_src 的 diag}。
    返回 {"checks": {名称: {...}}, "warnings": [...], "seconds", "requests": 腕部分割请求数, "seconds_height"}。"""
    t0 = time.time()
    cal = svc.calib
    names = [k for k in by_name if k in masks]
    heads = {k: np.asarray(masks[k]) > 0 for k in names}
    checks = {k: {"role": roles.get(k), "point": {"prompt": (src.get(k) or (None, None))[1]}, "height": None, "warnings": []} for k in names}

    def warn(k, msg):
        checks[k]["warnings"].append(msg)

    # 1a. 头部掩码来自点提示
    for k in names:
        if checks[k]["point"]["prompt"] != "point":
            continue
        reasons = _prompt_reasons((diag or {}).get(k))
        checks[k]["point"]["text_reasons"] = reasons
        if not by_name[k].get("text"):
            warn(k, "头部掩码只来自点提示：plan 中没有给出 text，没有文本印证；核对 point 是否落在物体上")
        else:
            warn(k, f"头部掩码来自点提示，文本没有印证（{'；'.join(reasons) or '文本提示没有结果'}）；核对 point 是否落在物体上，或调整 text")
    # 1b. 掩码疑似背景
    for k in names:
        bg, sh = background(heads[k])
        checks[k]["point"].update(mask=sh, background=bg)
        if bg:
            warn(k, f"point 处的掩码疑似背景（桌布花纹等）：{background_text(sh)}；核对 point 是否落在物体上")
    # 1c. 头部粗略占地被高度削去
    geom = {}
    for k in names:
        o = by_name[k]
        hc = o.get("height_cm")
        try:
            geom[k] = float(hl.footprint_from_mask(cal, ref, heads[k])["height_geom"])
        except Exception:  # noqa: BLE001
            geom[k] = H_RANGE[1]
        if roles.get(k) not in FOOT_ROLES or not hc:
            continue
        try:
            h0 = 0.005 * (float(hc[0]) + float(hc[1]))
            rd = bool(o.get("round"))
            f0 = _footprint(cal, ref, heads[k], h0, rd)
            rec = {"h0_cm": round(h0 * 100, 1), "fp_cm": [round(f0["fp"]["length"] * 100, 1), round(f0["fp"]["width"] * 100, 1)],
                   "fp_lat_cm": round(f0["fp_lat"] * 100, 1), "mask_lat_cm": round(f0["mask_lat"] * 100, 1), "ratio": round(f0["ratio"], 2),
                   "basis": "短边（round）" if rd else "横向宽度", "widened": bool(f0["fp"]["widened"]), "cut": False, "suggest_max_cm": None}
            if f0["ratio"] < FOOT_RATIO and not f0["fp"]["widened"]:
                rec["cut"] = True
                h = h0 - FOOT_STEP
                while h >= H_RANGE[0]:
                    if _footprint(cal, ref, heads[k], h, rd)["ratio"] >= FOOT_RATIO:
                        rec["suggest_max_cm"] = float(np.ceil(h * 200) / 2)        # 向上取到 0.5 cm
                        break
                    h -= FOOT_STEP
                sug = "" if rec["suggest_max_cm"] is None else f"；按头部掩码，高度不超过约 {rec['suggest_max_cm']:.1f} cm 时占地不再被削去到 {FOOT_RATIO:.0%} 以下"
                warn(k, f"height_cm {list(hc)} 可能偏高（粗略占地被高度削去）：按中值 {h0 * 100:.1f} cm 求得的头部粗略占地 "
                        f"{rec['fp_cm'][0]} × {rec['fp_cm'][1]} cm，{rec['basis']}只有掩码投影横向宽度 {rec['mask_lat_cm']} cm 的 "
                        f"{f0['ratio'] * 100:.0f}%{sug}")
            checks[k]["point"]["footprint"] = rec
        except Exception as e:  # noqa: BLE001
            checks[k]["point"]["footprint"] = {"error": f"{type(e).__name__}: {e}"[:160]}
    # 1d. 共用 point / 掩码重合
    related = set()
    for k in names:
        p_ = by_name[k].get("part_of")
        if p_:
            related.add(frozenset((k, p_)))
        c_ = by_name[k].get("inside")
        if c_:
            related.add(frozenset((k, c_)))
            if by_name.get(c_, {}).get("part_of"):
                related.add(frozenset((k, by_name[c_]["part_of"])))
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if frozenset((a, b)) in related:
                continue
            pa, pb = by_name[a].get("point"), by_name[b].get("point")
            d = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1])) if pa and pb else 1e9
            ma, mb = heads[a], heads[b]
            inter = float((ma & mb).sum())
            iou = inter / max(float((ma | mb).sum()), 1.0)
            small, large = sorted((float(ma.sum()), float(mb.sum())))
            contain = inter / max(small, 1.0)
            if d <= SAME_POINT_PX or iou >= OVERLAP_IOU or (contain >= OVERLAP_CONTAIN[0] and small >= OVERLAP_CONTAIN[1] * large):
                why = "point 相同" if d <= SAME_POINT_PX else f"头部掩码重合度 {iou:.2f}，较小者有 {contain * 100:.0f}% 落在另一件的掩码内"
                for x, y in ((a, b), (b, a)):
                    checks[x]["point"].setdefault("overlap", []).append({"with": y, "point_px": round(d, 1), "iou": round(iou, 3),
                                                                         "contain": round(contain, 3)})
                warn(a, f"与 {b} 可能指向同一个实例（{why}）；核对两件物体的 point")
                checks[b]["warnings"].append(f"与 {a} 可能指向同一个实例（{why}）；核对两件物体的 point")
    # 2. 高度的影子测量
    t_h = time.time()
    counter = [0]
    items = [k for k in names if roles.get(k) in FOOT_ROLES]
    try:
        wm = _wrist_masks(svc, sid, {k: heads[k] for k in items}, geom, counter)
    except Exception as e:  # noqa: BLE001
        wm = {}
        for k in items:
            checks[k]["height"] = {"est_cm": None, "why": f"腕部分割出错：{type(e).__name__}: {e}"[:200]}
    for k in items:
        if checks[k]["height"] is not None:
            continue
        hc = by_name[k].get("height_cm")
        rec = {"est_cm": None, "model_cm": None if not hc else [float(hc[0]), float(hc[1])], "confidence": None, "consistent": None,
               "views": ["head"], "wrist": {}}
        try:
            views = [hl.View.head(cal, ref, heads[k])]
            for cam, w_ in (wm.get(k) or {}).items():
                info = {"pred_iou": w_["pred_iou"], "used": False}
                if w_["mask"] is not None:
                    v = _wrist_view(svc, sid, cam, w_["mask"], ref)
                    info["cut"] = round(v.occluded_fraction(), 3)
                    if info["cut"] <= OCC_MAX:
                        views.append(v)
                        info["used"] = True
                rec["wrist"][cam] = info
            rec["views"] = [v.name for v in views]
            if len(views) < 2:
                rec["why"] = "腕部图像中没有完整、相符的掩码（不在视野内、被夹爪或图像边界截断，或与预测区域不符）"
            else:
                e = estimate_height(cal, ref, views)
                rec.update(est_cm=round(e["est"] * 100, 1), score=round(e["score"], 3), band_cm=[round(e["band"][0] * 100, 1), round(e["band"][1] * 100, 1)],
                           shift_mm={p: [round(s[0] * 1e3), round(s[1] * 1e3)] for p, s in e["shifts"].items()}, confidence=e["confidence"])
                if hc and e["confidence"] == "high":
                    est = e["est"]
                    tol = max(H_MARGIN[0], H_MARGIN[1] * est)
                    lo, hi = 0.01 * float(hc[0]), 0.01 * float(hc[1])
                    high, low = lo > est + tol, hi < est - tol
                    rec["consistent"] = not (high or low)
                    if high or low:
                        warn(k, f"多视角测得高度约 {est * 100:.1f} cm（{' + '.join(rec['views'])}，重合度 {e['score']:.2f}），height_cm {list(hc)} "
                                f"可能{'偏高' if high else '偏低'}（相差超过 {tol * 100:.1f} cm）")
        except Exception as e_:  # noqa: BLE001
            rec["why"] = f"{type(e_).__name__}: {e_}"[:200]
        checks[k]["height"] = rec
    warnings = [f"{k}：{WARN_TAG}{w}" for k in names for w in checks[k]["warnings"]]
    return {"checks": checks, "warnings": warnings, "seconds": round(time.time() - t0, 2), "seconds_height": round(time.time() - t_h, 2),
            "requests": counter[0]}
