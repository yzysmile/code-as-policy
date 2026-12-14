"""没有模型的收纳盒：格（孔、筒、槽）的开口测量（measure）、收纳盒的占地（footprint）、放入物体前后格的状态（changed / cavity_state）。
都在两臂处于 home 时用头部图像与两张腕部图像完成，不运动。

开口测量：

原理：透过开口看到的内壁与内底都在沿口的投影之内，开口的掩码边界就是沿口在该视角中的投影。把各视角的掩码反投影到距桌面 h 的
水平面上，只有在沿口高度处各视角的结果重合（视角不同，高度不对时各自沿视线方向错开）。

    1. 腕部掩码    头部掩码按高度范围反投影后投到腕部图像，得到预测区域；在预测区域内取几个点做点提示（另加文本提示），
                   取与预测区域重合度最高的候选。整个收纳盒、相邻的格与预测区域的重合度低，不会被选中。
    2. 沿口高度    在高度范围内逐 2 mm 搜索，各视角足迹（掩码外轮廓反投影到该高度的平面）两两重合度的平均值最高处。三个视角都用：
                   两条腕部相机左右排开，高度变化时两者的足迹沿左右方向相对错开，开口沿左右方向较长时（长槽）重合度几乎不随高度
                   变化（2026-11-18 长槽：左右两腕 13.4 cm、左腕 + 头部 11.8 cm、右腕 + 头部 9.4 cm；同一区域的其他格三组相差
                   ≤ 0.6 cm）；头部相机在前上方，视差为前后方向，补上这一方向。每一对只在两者都看得到的平面区域内比较：开口伸出
                   图像边界或被夹爪挡住的部分按“看不到”处理，不按“不是开口”处理。
    3. 开口        各臂取自己腕部图像的足迹（该臂基座系；腕部手眼误差在“测量”与“放置”之间抵消，同 dest_pose），最小外接矩形给出
                   中心、长边方向与长宽。轮廓紧邻图像边界或夹爪遮挡区域（比例超过 OCCLUDED_MAX，被截断，足迹偏小）的视角不用于尺寸：
                   该臂的腕部图像被截断时取另一张腕部图像换算过来，都被截断时取头部图像。
    4. 两视角回退  三个视角两两平均重合度不足 IOU_MIN 时，剔除一张腕部掩码（与预测区域重合度较低、且它参与的两对在保留的一对的最优高度处
                   都明显较低者），用头部与另一张腕部图像重算（见 _two_view）。头部掩码不剔除：腕部掩码按头部掩码的预测区域选取，头部掩码
                   错了时与之相符的腕部掩码也不可信（2026-11-19 笔筒 s005：头部掩码为整个左侧塔体，左腕选中同一塔体，两者在 9.8 cm 处
                   重合度 0.66，实际沿口 14.2 cm）；也因此不出现“左腕 + 右腕”的组合（两腕基线沿左右方向，长槽沿左右方向时高度不可观测）。
                   被剔除的腕部图像也不用于尺寸。仍失败时由 pickplace.run 重新拍摄一次再测。

放入前后格的状态（cavity_state）：比较放入前、放入后两次拍摄，判断格里是否多了东西、看得到的物体表面是否在沿口以下、沿口以上的
柱体中有没有两个视角一致的物体本身变化；protrude 结合物体尺寸的先验判断物体是否伸出沿口（pickplace.run 据此决定刚放进格的物体是否
还要登记为障碍物）。实拍样例见 test_real.py。

    cd rb && CALIB=/tmp/calib_rb.json PYTHONPATH=../../robot_utils/src uv run --no-project --python 3.11 \\
      --with numpy --with pyyaml --with opencv-python-headless --with pin --with scipy --with pytest python -m pytest test_run.py test_real.py -q -k "cavity or cup or real"
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

import hull as hl

H_STEP = 0.002                     # 沿口高度的搜索步长 m
H_PAD = (0.02, 0.03)               # 搜索范围：模型给出的沿口高度范围向下、向上各扩展的量 m
GRID = 0.002                       # 足迹比较的栅格 m
IOU_MIN = 0.5                      # 最优高度处两个视角足迹的重合度下限：低于它时不采用测量结果
PRED_IOU_MIN = 0.2                 # 腕部候选掩码与预测区域的重合度下限（预测含头部与机械臂之间的配准偏差）
OCCLUDED_MAX = 0.02                # 腕部掩码外轮廓紧邻图像边界或夹爪遮挡区域的比例上限：超过时该视角只用于沿口高度，不用于尺寸
EDGE_PX = 3                        # 看得到的区域：投影离图像边界不小于该值 px，且不在夹爪遮挡区域内
AREA_MAX = 0.25                    # 腕部候选掩码的面积上限（占图像的比例）
RIM_MARGIN = 0.005                 # 沿口高度上界 = 测得的高度 + 该值 m
PRED_H = 5                         # 预测区域取高度范围内的几个高度（各自与候选比较，取最大重合度）
# 两视角回退（_two_view）。依据：2026-11-19 笔筒同一静止场景的 7 次拍摄（会话 20261119_180821 s001~s008）与 2026-11-18/19 的圆筒、长槽：
# 三视角成功时各对在最优高度处的重合度 0.72~0.87、峰宽 1.0~1.8 cm、腕部掩码与预测区域的重合度 0.71~0.90；s003 左腕选中整个左侧塔体
# （0.28），头部 + 右腕 0.84、峰宽 1.6 cm、在 14.0 cm 处；s005 头部掩码为塔体，与之相符的左腕 + 头部只有 0.66、峰宽 2.8 cm 且到达搜索下限。
# 两视角只有一对、且是从两对中挑出的较好者（选择偏差），判据比三视角（两两平均 ≥ IOU_MIN）严
IOU2_MIN = 0.7                     # 保留的一对（头部 + 一张腕部）在其最优高度处的重合度下限
PEAK_DROP = 0.05                   # 峰宽：重合度不低于峰值 − 该值的高度范围
PEAK_BAND = 0.025                  # 峰宽上限 m；峰值也不得在搜索范围的端点（高度不可观测或掩码错了时曲线平缓、峰贴着边界）
PRED_TRUST = 0.65                  # 保留的腕部掩码与预测区域的重合度下限
DROP_GAP = 0.2                     # 被剔除的腕部参与的两对，在保留的一对的最优高度处都比它低该值以上（确是离群的一路，不是三路都平平）


def _plane(cal, arm: str, h: float) -> tuple:
    n = np.asarray(cal.table_n[arm], float)
    return np.asarray(cal.table_p[arm], float) + h * n, n


def _footprint(cal, view, arm: str, h: float, to: str) -> np.ndarray:
    """视角 view（arm 基座系）掩码的外轮廓反投影到距桌面 h 的平面，换算到 to 臂基座系 (N, 3)。"""
    p, n = _plane(cal, arm, h)
    P = view.backproject(view.outline(), p, n)
    return P if to == arm else np.asarray(cal.to_arm(arm, to, P), float)


def _rasters(polys: list, origin, e1, e2, cells: bool = False):
    """同一平面上的多个多边形 (N, 3) → 共用栅格上的二值图（GRID 一格）。cells=True 时另返回各格中心 (rows, cols, 3)。"""
    uv = [np.column_stack([(P - origin) @ e1, (P - origin) @ e2]) for P in polys]
    allp = np.vstack(uv)
    lo = allp.min(axis=0) - 0.01
    size = np.ceil((allp.max(axis=0) + 0.01 - lo) / GRID).astype(int) + 1
    out = []
    for q in uv:
        m = np.zeros((int(size[1]), int(size[0])), np.uint8)
        cv2.fillPoly(m, [np.rint((q - lo) / GRID).astype(np.int32)], 1)
        out.append(m > 0)
    if not cells:
        return out
    jj, ii = np.mgrid[0:int(size[1]), 0:int(size[0])]
    C = origin + (lo[0] + ii[..., None] * GRID) * e1 + (lo[1] + jj[..., None] * GRID) * e2
    return out, C


def _seen(cal, k: str, arm: str, pose, ignore, shape, C: np.ndarray, ref: str) -> np.ndarray:
    """平面上的格中心 C (rows, cols, 3)（ref 臂基座系）在视角 k（"head" 或腕部，arm 为其所属臂）中是否看得到：投影在图像内
    （离边界不小于 EDGE_PX）且不在夹爪遮挡区域内。"""
    H, W = shape
    P = C.reshape(-1, 3)
    if arm != ref:
        P = np.asarray(cal.to_arm(ref, arm, P), float)
    uv = cal.project_head(arm, P, img_size=(W, H)) if k == "head" else cal.project_wrist(arm, pose, P, img_size=(W, H))
    u, v = uv[:, 0], uv[:, 1]
    ok = (u >= EDGE_PX) & (v >= EDGE_PX) & (u <= W - 1 - EDGE_PX) & (v <= H - 1 - EDGE_PX)
    if ignore is not None:
        ui, vi = np.clip(np.rint(u).astype(int), 0, W - 1), np.clip(np.rint(v).astype(int), 0, H - 1)
        ok &= ~(np.asarray(ignore) > 0)[vi, ui]
    return ok.reshape(C.shape[:2])


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = float((a | b).sum())
    return float((a & b).sum()) / u if u > 0 else 0.0


def _rect(cal, arm: str, P: np.ndarray, h: float) -> dict:
    """足迹 P（arm 基座系，距桌面 h 的平面上）的最小外接矩形 → 开口的估计（中心为桌面上的垂足）。"""
    n = np.asarray(cal.table_n[arm], float)
    e1, e2 = hl._horizontal_basis(n)
    o = P.mean(axis=0)
    q = np.column_stack([(P - o) @ e1, (P - o) @ e2]).astype(np.float32)
    (cx, cy), (w, l), _ = cv2.minAreaRect(q)
    box = cv2.boxPoints(((cx, cy), (w, l), _))
    d1, d2 = box[1] - box[0], box[2] - box[1]
    long_ = d1 if np.linalg.norm(d1) >= np.linalg.norm(d2) else d2
    ax = float(long_[0]) * e1 + float(long_[1]) * e2
    ax /= np.linalg.norm(ax)
    c = o + cx * e1 + cy * e2
    c = c - cal.height_of(arm, c) * n
    return {"centre": c, "axis": ax, "length": float(max(w, l)), "width": float(min(w, l)), "height": float(h),
            "height_top": float(h), "height_upper": float(h) + RIM_MARGIN}


def _wrist_mask(svc, snap_id: str, arm: str, head_mask, hs, text) -> tuple:
    """腕部图像中该格的掩码：返回 (掩码或 None, 与预测区域的重合度, 说明)。"""
    from target import _phrases

    cal = svc.calib
    cam = f"{arm}_wrist"
    snap = svc.snaps.get(snap_id) or {}
    if cam not in (snap.get("files") or {}):
        return None, 0.0, f"没有 {cam} 的图像"
    img = svc.snap_image(snap_id, cam)
    H, W = img.shape[:2]
    pose = snap["poses"][arm]
    head = hl.View.head(cal, arm, head_mask)
    preds = []
    for h in hs:
        p, n = _plane(cal, arm, h)
        uv = cal.project_wrist(arm, pose, head.backproject(head.outline(), p, n), img_size=(W, H))
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.rint(uv).astype(np.int32)], 1)
        preds.append(m > 0)
    union = np.logical_or.reduce(preds)
    if union.sum() < 50:
        return None, 0.0, f"{cam} 中按头部图像预测的区域不在图像内"
    ys, xs = np.nonzero(preds[len(preds) // 2] if preds[len(preds) // 2].any() else union)
    cu, cv_ = float(xs.mean()), float(ys.mean())
    du, dv = 0.2 * float(xs.max() - xs.min()), 0.2 * float(ys.max() - ys.min())
    cands = []
    for ph in _phrases(text):
        cands += [np.asarray(it["mask"]) > 0 for it in svc.segment(snap_id, cam, ph, None)]
    for pu, pv in ((cu, cv_), (cu + du, cv_), (cu - du, cv_), (cu, cv_ + dv), (cu, cv_ - dv)):
        if 0 <= pu < W and 0 <= pv < H:
            cands += [np.asarray(it["mask"]) > 0 for it in svc.segment(snap_id, cam, None, [pu, pv])]
    best, best_iou = None, 0.0
    for m in cands:
        if m.shape != (H, W) or not 50 < m.sum() < AREA_MAX * m.size:
            continue
        iou = max(_iou(m, p_) for p_ in preds)
        if iou > best_iou:
            best, best_iou = m, iou
    if best is None or best_iou < PRED_IOU_MIN:
        return None, best_iou, f"{cam} 中没有与预测区域相符的分割（最高重合度 {best_iou:.2f}）"
    return best, best_iou, None


def _two_view(curve: list, info: dict, arms) -> dict:
    """三个视角两两平均重合度不足时的两视角回退：剔除一张腕部掩码，保留头部与另一张腕部。curve：[(高度, {对: 重合度})]；info：measure
    的 views。返回 {"ok", "dropped": 被剔除的相机, "kept": 保留的视角, "pair_iou", "height", "band": 峰宽 m, "why"}；不成立时 ok 为 False，
    why 说明两个候选各自不成立的原因。
    候选为剔除左腕、剔除右腕（头部不剔除，见文件头）。保留的一对取其自身的最优高度 h*，须同时满足：
      1. 重合度 ≥ IOU2_MIN；
      2. 峰宽（重合度不低于峰值 − PEAK_DROP 的高度范围）≤ PEAK_BAND，且 h* 不在搜索范围的端点；
      3. 保留的腕部掩码与预测区域的重合度 ≥ PRED_TRUST，且高于被剔除者；
      4. 被剔除的腕部参与的两对在 h* 处都比保留的一对低 DROP_GAP 以上。
    两个候选都成立时取保留的一对重合度较高者。"""
    hs = [h for h, _ in curve]
    ww = f"{arms[0]}+{arms[1]}"
    cands, whys = [], []
    for d in arms:
        w = next(a for a in arms if a != d)
        ys = [p[f"{w}+head"] for _, p in curve]
        k = int(np.argmax(ys))
        s_ = float(ys[k])
        band = [h for h, y in zip(hs, ys) if y >= s_ - PEAK_DROP]
        bw = float(max(band) - min(band))
        pw, pd = float(info[f"{w}_wrist"]["pred_iou"]), float(info[f"{d}_wrist"]["pred_iou"])
        o1, o2 = float(curve[k][1][f"{d}+head"]), float(curve[k][1][ww])
        why = []
        if s_ < IOU2_MIN:
            why.append(f"头部 + {w} 腕部的重合度最高 {s_:.2f} < {IOU2_MIN}")
        if k in (0, len(hs) - 1):
            why.append(f"头部 + {w} 腕部的峰值在搜索范围的端点（{hs[k] * 100:.1f} cm）")
        elif bw > PEAK_BAND + 1e-9:
            why.append(f"头部 + {w} 腕部的峰宽 {bw * 100:.1f} cm > {PEAK_BAND * 100:.1f} cm")
        if pw < PRED_TRUST or pw <= pd:
            why.append(f"{w} 腕部掩码与预测区域的重合度 {pw:.2f}（下限 {PRED_TRUST}，{d} 腕部 {pd:.2f}）")
        if max(o1, o2) > s_ - DROP_GAP:
            why.append(f"{d} 腕部参与的两对在该高度处为 {o1:.2f} / {o2:.2f}，没有比保留的一对低 {DROP_GAP} 以上")
        rec = {"dropped": f"{d}_wrist", "kept": [w, "head"], "pair_iou": round(s_, 3), "height": float(hs[k]), "band": round(bw, 3)}
        if why:
            whys.append(f"剔除 {d} 腕部：" + "，".join(why))
        else:
            cands.append(rec)
    if not cands:
        return {"ok": False, "dropped": None, "kept": None, "pair_iou": None, "height": None, "band": None, "why": "；".join(whys)}
    return dict(max(cands, key=lambda c: c["pair_iou"]), ok=True, why=None)


def measure(svc, snap_id: str, head_mask, h_range, text=None, arms=("left", "right")) -> dict:
    """测量头部掩码 head_mask 所示的开口。h_range：(下限, 上限) m，模型给出的沿口高度范围；text：分割用的英文短语（可缺省）。
    snap 须在两臂都处于 home 时拍摄（腕部图像接近俯视、不被夹爪挡住）。

    返回 {"ok", "height": 沿口高度 m, "score": 最优高度处两两重合度的平均值, "pair": 参与比较的视角, "pairs": 最优高度处各对的重合度,
    "mode": "three_view" / "two_view"（只有一张腕部图像有可用的掩码，或三视角不足时剔除一张腕部掩码后的回退）,
    "fallback": None 或两视角回退的记录（见 _two_view：{"ok", "dropped", "kept", "pair_iou", "height", "band", "why"}）,
    "views": {相机: {"used", "pred_iou", "why", "cut", "for_size"（回退时被剔除者另带 "dropped": True）}},
    "est": {臂: 开口的估计（dest.cavity 的 est：centre / axis / length / width / height / height_upper，另带 "source"）}, "warning"}。
    ok 为 False 时 est 为空，warning 说明原因。三个视角正常（两两平均 ≥ IOU_MIN）时结果与没有回退时相同。"""
    cal = svc.calib
    snap = svc.snaps[snap_id]
    lo, hi = float(h_range[0]) - H_PAD[0], float(h_range[1]) + H_PAD[1]
    lo = max(lo, 0.0)
    hs_pred = list(np.linspace(float(h_range[0]), float(h_range[1]), PRED_H))
    from target import gripper_ignore

    views, info, whole = {}, {}, {}
    for a in arms:
        m, iou, why = _wrist_mask(svc, snap_id, a, head_mask, hs_pred, text)
        info[f"{a}_wrist"] = {"used": m is not None, "pred_iou": round(iou, 3), "why": why}
        if m is not None:
            w_ = float(snap["grippers"][a])
            views[a] = hl.View.wrist(cal, a, snap["poses"][a], m, ignore=gripper_ignore(svc, a, w_, w_))
            occ = views[a].occluded_fraction()
            whole[a] = occ <= OCCLUDED_MAX                  # 轮廓没有被截断：可用于尺寸
            info[f"{a}_wrist"].update(cut=round(occ, 3), for_size=bool(whole[a]))
    head_l = hl.View.head(cal, arms[0], head_mask)
    vs = [(a, views[a]) for a in arms if a in views] + [("head", head_l)]
    out = {"ok": False, "height": None, "score": 0.0, "pair": [k for k, _ in vs], "mode": "three_view" if len(vs) == 3 else "two_view",
           "fallback": None, "views": info, "est": {}, "warning": None}
    if len(vs) < 2:
        out["warning"] = "两张腕部图像都没有可用的开口掩码：" + "；".join(v["why"] for v in info.values() if v["why"])
        return out
    ref = arms[0]
    n = np.asarray(cal.table_n[ref], float)
    e1, e2 = hl._horizontal_basis(n)
    origin = np.asarray(cal.table_p[ref], float)
    best_h, best_s, best_pairs = None, -1.0, {}
    curve = []                                              # 各高度处各对的重合度（两视角回退用）
    for h in np.arange(lo, hi + 1e-9, H_STEP):
        polys = [_footprint(cal, v, ref if k == "head" else k, float(h), ref) for k, v in vs]
        r, C = _rasters(polys, origin + float(h) * n, e1, e2, cells=True)
        seen = [_seen(cal, k, ref if k == "head" else k, None if k == "head" else snap["poses"][k], v.ignore,
                      np.asarray(v.mask).shape[:2], C, ref) for k, v in vs]
        pairs = {}
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                both = seen[i] & seen[j]                    # 两个视角都看得到的区域
                pairs[f"{vs[i][0]}+{vs[j][0]}"] = _iou(r[i] & both, r[j] & both)
        curve.append((float(h), pairs))
        s = float(np.mean(list(pairs.values())))
        if s > best_s:
            best_h, best_s, best_pairs = float(h), s, pairs
    out.update(height=best_h, score=round(best_s, 3), pairs={k: round(v, 3) for k, v in best_pairs.items()})
    if best_s < IOU_MIN:
        warn = f"{' / '.join(k for k, _ in vs)} 的足迹在各高度都对不上（两两重合度的平均值最高 {best_s:.2f}）"
        if len(vs) < 3:
            out["warning"] = warn
            return out
        fb = _two_view(curve, info, arms)
        out["fallback"] = fb
        if not fb["ok"]:
            out["warning"] = f"{warn}；两视角回退不成立：{fb['why']}"
            return out
        # 两视角回退成立：剔除的腕部图像不参与沿口高度与尺寸
        d = fb["dropped"].split("_")[0]
        whole[d] = False
        info[fb["dropped"]].update(for_size=False, dropped=True)
        best_h = fb["height"]
        out.update(height=best_h, score=fb["pair_iou"], pair=fb["kept"], mode="two_view",
                   pairs={k: round(v, 3) for k, v in next(p for h_, p in curve if h_ == best_h).items()})
    for a in arms:
        if whole.get(a):
            src, P = "wrist", _footprint(cal, views[a], a, best_h, a)
        elif any(whole.get(k) for k in arms):
            b = next(k for k in arms if whole.get(k))
            src, P = f"{b}_wrist", _footprint(cal, views[b], b, best_h, a)
        else:
            src, P = "head", _footprint(cal, hl.View.head(cal, a, head_mask), a, best_h, a)
        out["est"][a] = dict(_rect(cal, a, P, best_h), source=src)
    out["ok"] = True
    return out


def summary(m: dict) -> dict:
    """measure 的结果 → 只规划返回值中的摘要（厘米）。"""
    s = {"ok": m["ok"], "rim_cm": None if m["height"] is None else round(m["height"] * 100, 1), "score": m["score"], "pair": m["pair"],
         "pairs": m.get("pairs"), "views": m["views"], "warning": m["warning"]}
    if m.get("mode"):
        s["mode"] = m["mode"]
    if m.get("fallback"):
        fb = m["fallback"]
        s["fallback"] = {"ok": fb["ok"], "dropped": fb["dropped"], "kept": fb["kept"], "pair_iou": fb["pair_iou"],
                         "rim_cm": None if fb["height"] is None else round(fb["height"] * 100, 1),
                         "band_cm": None if fb["band"] is None else round(fb["band"] * 100, 1), "why": fb["why"]}
    if m.get("remeasured"):                                 # pickplace.run 重新拍摄后重测（第一次测量失败）
        s["remeasured"] = m["remeasured"]
    for a, e in m["est"].items():
        s[a] = {"size_cm": [round(e["length"] * 100, 1), round(e["width"] * 100, 1)], "source": e["source"]}
    return s


FOOT_GRID = 0.004                  # 占地栅格 m（大件物体）
FOOT_PAD = 0.05                    # 占地的搜索范围：头部掩码在桌面上的反投影向外扩展的量 m
FOOT_H2 = 0.8                      # 第二个水平面的高度 = 该值 × 模型给出的高度下限（见 footprint）
FOOT_STRIPS = 3                    # 占地沿长边分成的段数：每段一个矩形（L 形的物体不按整体外接矩形登记）


def footprint(svc, snap_id: str, head_mask, h_range, text=None, arms=("left", "right")) -> dict:
    """较大物体（没有模型的收纳盒）在桌面上的占地：头部与两张腕部图像的掩码反投影到桌面的交集，两臂都在 home 时，不运动。

    单个斜视的头部掩码把物体的侧面也算进占地（2026-11-18 收纳盒按头部图像登记为 37 × 34 cm，挡住了十来厘米外水瓶的接近）。
    物体内的一点在桌面与高度 h2 = FOOT_H2 × 高度下限两个水平面上，从各个视角看都落在物体的轮廓内。三个视角都在机械臂一侧：
    物体远侧桌面上的点被物体挡住，只用桌面会把各视角重叠的“阴影”算进占地（实测多出约 10 cm）；同一位置在 h2 处是看得见的，
    被削去。近侧在桌面上看得见，被削去。比 h2 矮的部分（收纳盒底部的凸耳）不计入。每个视角只在看得到的区域（图像内、不被夹爪挡住）
    参与判断。腕部掩码的选取同 _wrist_mask（按头部掩码在 h_range 内反投影的预测区域选候选）。
    返回 {"ok", "views": {相机: {"used", "pred_iou", "why"}}, "est": {臂: {"foot", "axis", "length", "width", "parts"}}, "warning"}：
    foot / axis / length / width 为整体的最小外接矩形，parts 为沿长边分成 FOOT_STRIPS 段后各段的矩形（障碍物按 parts 登记）。"""
    from target import gripper_ignore

    cal = svc.calib
    snap = svc.snaps[snap_id]
    hs = list(np.linspace(float(h_range[0]), float(h_range[1]), PRED_H))
    ref = arms[0]
    vs, info = [("head", ref, None, None, np.asarray(head_mask) > 0)], {}
    for a in arms:
        m, iou, why = _wrist_mask(svc, snap_id, a, head_mask, hs, text)
        info[f"{a}_wrist"] = {"used": m is not None, "pred_iou": round(iou, 3), "why": why}
        if m is not None:
            w_ = float(snap["grippers"][a])
            vs.append((f"{a}_wrist", a, snap["poses"][a], gripper_ignore(svc, a, w_, w_), m))
    out = {"ok": False, "views": info, "est": {}, "warning": None}
    if len(vs) < 2:
        out["warning"] = "两张腕部图像都没有可用的掩码：" + "；".join(v["why"] for v in info.values() if v["why"])
        return out
    n = np.asarray(cal.table_n[ref], float)
    e1, e2 = hl._horizontal_basis(n)
    p0 = np.asarray(cal.table_p[ref], float)
    head = hl.View.head(cal, ref, np.asarray(head_mask) > 0)
    P = head.backproject(head.outline(), p0, n)
    q = np.column_stack([(P - p0) @ e1, (P - p0) @ e2])
    lo, hi = q.min(axis=0) - FOOT_PAD, q.max(axis=0) + FOOT_PAD
    nu, nv = (np.ceil((hi - lo) / FOOT_GRID).astype(int) + 1)
    jj, ii = np.mgrid[0:int(nv), 0:int(nu)]
    C = p0 + (lo[0] + ii[..., None] * FOOT_GRID) * e1 + (lo[1] + jj[..., None] * FOOT_GRID) * e2
    occ = np.ones(C.shape[:2], bool)
    for z in (0.0, FOOT_H2 * float(h_range[0])):
        Cz = (C + z * n).reshape(-1, 3)
        for name, arm, pose, ign, m in vs:
            H, W = m.shape[:2]
            Pa = Cz if arm == ref else np.asarray(cal.to_arm(ref, arm, Cz), float)
            uv = cal.project_head(arm, Pa, img_size=(W, H)) if name == "head" else cal.project_wrist(arm, pose, Pa, img_size=(W, H))
            u, v = uv[:, 0], uv[:, 1]
            seen = (u >= EDGE_PX) & (v >= EDGE_PX) & (u <= W - 1 - EDGE_PX) & (v <= H - 1 - EDGE_PX)
            ui, vi = np.clip(np.rint(u).astype(int), 0, W - 1), np.clip(np.rint(v).astype(int), 0, H - 1)
            if ign is not None:
                seen &= ~(np.asarray(ign) > 0)[vi, ui]
            occ &= (m[vi, ui] | ~seen).reshape(occ.shape)
    k_, lab = cv2.connectedComponents(occ.astype(np.uint8))
    if k_ < 2:
        out["warning"] = "各视角的掩码在桌面上没有交集"
        return out
    big = 1 + int(np.argmax([(lab == i).sum() for i in range(1, k_)]))
    ys, xs = np.nonzero(lab == big)
    pts = (p0 + np.outer(lo[0] + xs * FOOT_GRID, e1) + np.outer(lo[1] + ys * FOOT_GRID, e2))
    for a in arms:
        Pa = pts if a == ref else np.asarray(cal.to_arm(ref, a, pts), float)
        r = _rect(cal, a, Pa, 0.0)
        na = np.asarray(cal.table_n[a], float)
        ax = np.asarray(r["axis"], float)
        pe = np.cross(na, ax)
        d = Pa - np.asarray(r["centre"], float)
        s_, t_ = d @ ax, d @ pe
        edges = np.linspace(s_.min() - 0.5 * FOOT_GRID, s_.max() + 0.5 * FOOT_GRID, FOOT_STRIPS + 1)
        parts = []
        for k in range(FOOT_STRIPS):                        # 各段：该段内占地沿短边的范围
            sel = (s_ >= edges[k]) & (s_ <= edges[k + 1])
            if not sel.any():
                continue
            t0, t1 = float(t_[sel].min()) - 0.5 * FOOT_GRID, float(t_[sel].max()) + 0.5 * FOOT_GRID
            c_ = np.asarray(r["centre"], float) + 0.5 * (edges[k] + edges[k + 1]) * ax + 0.5 * (t0 + t1) * pe
            parts.append({"foot": c_, "axis": ax, "length": float(edges[k + 1] - edges[k]), "width": t1 - t0})
        out["est"][a] = {"foot": r["centre"], "axis": ax, "length": r["length"] + FOOT_GRID, "width": r["width"] + FOOT_GRID,
                         "parts": parts}
    out["ok"] = True
    return out


CHG_SIGMA = 2.0                    # 两次拍摄比较前的高斯平滑 px
CHG_THR = 28.0                     # 判为“外观发生变化”的颜色差（0~255；三个通道中的最大值，已减去整幅图像各通道差值的中位数）
CHG_OPEN = 5                       # 去除孤立像素的开运算核 px
CHG_AB = 10.0                      # 色度（Lab 的 a、b，8 位）之差超过该值：不是同一表面的明暗变化
SHADE = (0.5, 1.5)                 # 亮度（Lab 的 L）之比在该范围内、色度不变：按同一表面的明暗变化处理（阴影、相互反光）
POSE_TOL = (0.003, 0.01)           # 腕部相机两次拍摄的法兰位姿相差超过 (m, rad) 时不比较
STATE_GRID = 0.004                 # 开口内采样点的间距 m
STATE_INSET = 0.004                # 采样点距开口边缘的最小距离 m（边缘处的像素受配准误差与收纳盒轻微位移的影响）
OCC_MIN = 0.10                     # 开口内发生变化的比例不低于该值即判为格里多了东西
TRI_STEP = 0.005                   # 物体表面高度的搜索步长 m
TRI_DEPTH = 0.14                   # 搜索范围：沿口以下该深度 m（不低于桌面）
TRI_AREA = 150                     # 一个视角中物体本身的像素（与开口的投影相交的最大连通区域）不少于该值 px 才参与
TRI_PAD = 0.01                     # 各视角足迹重合处的中心到开口中心的水平距离上限 = 开口外接圆半径 + 该值 m
TRI_MIN = 0.3                      # 各视角足迹两两重合度的平均值不低于该值，才认为看到了同一个物体表面
TRI_KEEP = 0.7                     # 物体表面的最高处：重合度不低于峰值 × 该值的最高高度
BELOW_MARGIN = 0.005               # 物体表面的最高处低于沿口该值以上，才判为没有高出沿口 m
# 沿口以上的柱体（见 cavity_state 的 4、protrude）。依据：2026-11-19 实拍（笔放进笔筒、木块放进后圆筒、透明水瓶放进前圆筒）与 2026-11-18 的 8 例
COL_LAYERS = (0.005, 0.01, 0.02, 0.03)     # 柱体的采样高度（相对沿口）m：伸出沿口 BELOW_MARGIN 以上的物体必然穿过最低一层
COL_R_MAX = 0.05                   # 按 COL_TOL 换算的膨胀半径的上限（× 图像长边，1280 像素时 64 像素），见 _column
COL_TOL = 0.01                     # 跨视角对应的容差 m：各视角中物体本身的变化像素先膨胀该距离对应的像素数（头部与腕部的配准偏差，
#                                    影子检查实测对齐平移 2~14 mm）
COL_SEEN_MIN = 0.9                 # 柱体采样点中至少两个视角看得到的比例下限
COL_CHG_MAX = 0.10                 # 各视角中柱体采样点发生变化（含明暗变化）的比例上限：超过时“没有物体本身的变化”不足为据
#                                    （透明物体只改变透过它看到的背景：2026-11-19 水瓶 24~45%、物体本身 0；笔 ≤ 6%）
COL_DISTINCT_MIN = 0.4             # 物体与柱体背景可区分的比例下限（至少两个视角）：笔（白色笔身、黑色笔帽）0.49~0.54，木块 0.84~0.91
SEE_THROUGH = 0.85                 # 闭环实测的长边 < 该值 × 头部粗略占地的短边：疑似透明（闭环只看到瓶盖等不透明部分）。
#                                    2026-11-19 水瓶 5.0 / 6.4 cm = 0.78、3.6 / 6.6 = 0.55；不透明的 Ø6.5 cm 立着的物体约 6.5 / 6.6 = 0.98
CONTRAST_N = (300, 2000)           # 可区分比例的采样数：物体像素、背景点


def _lab(img) -> np.ndarray:
    """RGB 图像 → 高斯平滑后的 Lab（float32，8 位量程）。"""
    return cv2.cvtColor(cv2.GaussianBlur(np.ascontiguousarray(img, np.uint8), (0, 0), CHG_SIGMA), cv2.COLOR_RGB2LAB).astype(np.float32)


def _solid(lab0: np.ndarray, lab1: np.ndarray) -> np.ndarray:
    """两组 Lab 颜色之间的差别是否超出“同一表面的明暗变化”：色度之差超过 CHG_AB，或亮度之比在 SHADE 之外。"""
    dab = np.hypot(lab1[..., 1] - lab0[..., 1], lab1[..., 2] - lab0[..., 2])
    ratio = (lab1[..., 0] + 1.0) / (lab0[..., 0] + 1.0)
    return (dab > CHG_AB) | (ratio < SHADE[0]) | (ratio > SHADE[1])


def changed(svc, sid0: str, sid1: str, cam: str, solid: bool = False):
    """同一台相机两次拍摄之间外观发生变化的像素（H×W bool）。图像缺失、尺寸不同，或腕部相机两次拍摄时的位姿不同（超过 POSE_TOL）
    时返回 None。两幅图像各自高斯平滑后逐像素相减，减去整幅图像各通道差值的中位数（曝光、白平衡的整体变化），三个通道中差值最大者
    超过 CHG_THR 的像素判为发生变化，再做开运算去掉孤立像素。
    solid=True：只保留其中“不是同一表面的明暗变化”的像素（_solid）。格里放入物体后，物体挡光使整个内壁变暗（2026-11-18 实拍：
    眼镜盒放进白色圆筒，筒内 60~80% 的像素亮度下降 40~60，色度几乎不变），内壁的这部分变化不是物体本身。"""
    import grasp_geom as gg

    s0, s1 = svc.snaps.get(sid0) or {}, svc.snaps.get(sid1) or {}
    if cam not in (s0.get("files") or {}) or cam not in (s1.get("files") or {}):
        return None
    if cam != "head":
        arm = cam.split("_")[0]
        p0, p1 = np.asarray(s0["poses"][arm], float), np.asarray(s1["poses"][arm], float)
        dR = gg.pose_to_T(p0)[:3, :3].T @ gg.pose_to_T(p1)[:3, :3]
        ang = float(np.arccos(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0)))
        if float(np.linalg.norm(p0[:3] - p1[:3])) > POSE_TOL[0] or ang > POSE_TOL[1]:
            return None
    a, b = svc.snap_image(sid0, cam), svc.snap_image(sid1, cam)
    if a is None or b is None or a.shape != b.shape:
        return None
    d = cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), CHG_SIGMA) - cv2.GaussianBlur(np.asarray(b, np.float32), (0, 0), CHG_SIGMA)
    d = d.reshape(d.shape[0], d.shape[1], -1)
    d = np.abs(d - np.median(d.reshape(-1, d.shape[2]), axis=0)).max(axis=2)
    m = d > CHG_THR
    if solid:
        m &= _solid(_lab(a), _lab(b))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((CHG_OPEN, CHG_OPEN), np.uint8))
    return m > 0


def _opening_points(cal, ref: str, e: dict) -> tuple:
    """开口内（沿口平面上，边缘内缩 STATE_INSET）的采样点 (N, 3)（ref 臂基座系）与桌面法向。圆形开口取内接圆。"""
    from dest import ROUND_RATIO

    n = np.asarray(cal.table_n[ref], float)
    ax = np.asarray(e["axis"], float) - (np.asarray(e["axis"], float) @ n) * n
    ax /= np.linalg.norm(ax)
    pe = np.cross(n, ax)
    L, W = float(e["length"]), float(e["width"])
    c = np.asarray(e["centre"], float)
    c = c - cal.height_of(ref, c) * n + float(e["height"]) * n
    us = np.arange(-0.5 * L + STATE_INSET, 0.5 * L - STATE_INSET + 1e-9, STATE_GRID)
    vs = np.arange(-0.5 * W + STATE_INSET, 0.5 * W - STATE_INSET + 1e-9, STATE_GRID)
    uu, vv = np.meshgrid(us, vs)
    uu, vv = uu.ravel(), vv.ravel()
    if max(L, W) < ROUND_RATIO * min(L, W):                 # 圆形开口
        keep = uu ** 2 + vv ** 2 <= (0.5 * min(L, W) - STATE_INSET) ** 2
        uu, vv = uu[keep], vv[keep]
    return c + np.outer(uu, ax) + np.outer(vv, pe), n


def contrast(svc, sid0: str, obj_mask, cam: str, uv: np.ndarray) -> Optional[float]:
    """物体与背景可区分的比例：物体在桌面上时（拍摄 sid0）头部图像中掩码 obj_mask 内的颜色，与相机 cam 在同一次拍摄中 uv 处（沿口以上
    柱体的投影，即物体伸出沿口时挡住的背景）的颜色，两两按 _solid 判断“不是同一表面的明暗变化”的比例（0~1）。掩码过小时返回 None。
    物体颜色取头部图像：腕部相机拍不到桌面上的物体时也能比较；腕部相机的颜色响应与头部不同，按同样的明暗 / 色度阈值比较。"""
    m = cv2.erode((np.asarray(obj_mask) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if m.sum() < 30 or len(uv) == 0:
        return None
    ob = _lab(svc.snap_image(sid0, "head"))[m]
    ob = ob[np.linspace(0, len(ob) - 1, min(len(ob), CONTRAST_N[0])).astype(int)]
    lab = _lab(svc.snap_image(sid0, cam))
    H, W = lab.shape[:2]
    ui, vi = np.clip(np.rint(uv[:, 0]).astype(int), 0, W - 1), np.clip(np.rint(uv[:, 1]).astype(int), 0, H - 1)
    B = lab[vi, ui]
    B = B[np.linspace(0, len(B) - 1, min(len(B), CONTRAST_N[1])).astype(int)]
    return float(_solid(ob[:, None, :], B[None, :, :]).mean())


def _column(cal, ref: str, e: dict, views: list, project, svc, sid0: str, obj_mask) -> Optional[dict]:
    """沿口以上的柱体（开口内的采样点抬高到沿口以上 COL_LAYERS 各层）在各视角中的情况。views：cavity_state 的视角列表。
    返回 {"layers_cm", "views", "seen2": 至少两个视角看得到的点的比例, "support": 至少两个视角在该点有物体本身变化的点数,
    "support_cm": 有这种点的层, "changed": {相机: 各层中发生变化（含明暗变化）的比例的最大值}, "distinct": {相机: 可区分比例}（没有给出
    obj_mask 时为 None）}；没有采样点时返回 None。"""
    P0, n = _opening_points(cal, ref, e)
    if len(P0) == 0 or not views:
        return None
    P = np.vstack([P0 + float(z) * n for z in COL_LAYERS])
    lay = np.repeat(np.arange(len(COL_LAYERS)), len(P0))
    c0 = P0.mean(axis=0) + COL_LAYERS[0] * n
    ax = np.asarray(e["axis"], float)
    seen, sol, chg, out = [], [], [], {"layers_cm": [round(z * 100, 1) for z in COL_LAYERS], "views": [], "changed": {},
                                        "distinct": None if obj_mask is None else {}}
    for cam, arm, pose, ign, D, Ds in views:
        H, Wd = D.shape[:2]
        uv = project(cam, arm, pose, P, (H, Wd))
        u, v = uv[:, 0], uv[:, 1]
        s = (u >= EDGE_PX) & (v >= EDGE_PX) & (u <= Wd - 1 - EDGE_PX) & (v <= H - 1 - EDGE_PX)
        ui, vi = np.clip(np.rint(u).astype(int), 0, Wd - 1), np.clip(np.rint(v).astype(int), 0, H - 1)
        if ign is not None:
            s &= ~ign[vi, ui]
        uc = project(cam, arm, pose, np.array([c0, c0 + COL_TOL * ax]), (H, Wd))
        # 膨胀半径 = COL_TOL 在开口中心处对应的像素数，限制在 [1, COL_R_MAX × 图像长边]：开口中心靠近相机光心所在平面或在视野以外时，
        # 带畸变的投影可达 1e5~1e7 像素（2026-12-03 15:09 实机：结构元素按该半径申请 186 GB / 352 TB 内存，放入后的顶端核对两次失败）
        d_px = float(np.linalg.norm(uc[1] - uc[0]))
        r = int(np.clip(round(d_px), 1, COL_R_MAX * max(H, Wd))) if np.isfinite(d_px) else 1
        Dsd = cv2.dilate(Ds.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        seen.append(s)
        sol.append(s & Dsd[vi, ui])
        chg.append(s & D[vi, ui])
        out["views"].append(cam)
        fr = [float(chg[-1][lay == k].sum()) / float(s[lay == k].sum()) for k in range(len(COL_LAYERS)) if s[lay == k].any()]
        out["changed"][cam] = round(max(fr), 3) if fr else None
        if obj_mask is not None and s.any():
            p_ = contrast(svc, sid0, obj_mask, cam, uv[s])
            out["distinct"][cam] = None if p_ is None else round(p_, 2)
    seen, sol = np.array(seen), np.array(sol)
    sup = sol.sum(axis=0) >= 2
    out.update(seen2=round(float(np.mean(seen.sum(axis=0) >= 2)), 3), support=int(sup.sum()),
               support_cm=[round(COL_LAYERS[k] * 100, 1) for k in sorted(set(lay[sup].tolist()))])
    return out


def protrude(st: dict, rim: float, v_lo: float, v_hi: float, see_through: bool = False) -> dict:
    """放进格里的物体是否伸出沿口（cavity_state 的结果 st 加上物体尺寸的先验）。rim：沿口相对桌面的高度 m（测得的高度 + RIM_MARGIN）；
    v_lo / v_hi：物体竖直尺寸的下限 / 估计值 m（立起放入为长边，平放为高度上界）；see_through：闭环实测明显小于头部粗略占地（疑似透明）。
    返回 {"protrude": "yes" / "no" / "unknown", "basis": "prior" / "image" / None, "why", "top_min": 顶端相对桌面的下界 m 或 None}。按顺序：
      1. v_lo > rim：内底不低于桌面，物体必然伸出（先验，不看图像）；顶端的下界按物体竖直、落到桌面高度计 = v_lo。
      2. 看到的物体表面（surface，至少两个视角、重合度 ≥ TRI_MIN）最高处低于沿口 BELOW_MARGIN 以上：没有伸出（原有判据）。
      3. 物体表面最高处高出沿口 BELOW_MARGIN 以上：伸出。
      4. 沿口以上的柱体没有物体本身的变化：伸出沿口 BELOW_MARGIN 以上的物体必然穿过柱体的最低一层，在看得到该处的每个视角中都会
         挡住背景、留下变化；只在一个视角中有变化的位置是透过开口看到的、沿口以下的东西（不同视角的视线在沿口以上不交于同一处）。
         同时须：v_hi ≤ rim（物体可能整体在沿口以下）；柱体至少两个视角看得到的比例 ≥ COL_SEEN_MIN；没有点在两个以上视角中有物体本身
         的变化；各视角中发生变化（含明暗变化）的比例 < COL_CHG_MAX；至少两个视角中物体与柱体背景可区分的比例 ≥ COL_DISTINCT_MIN；
         不疑似透明。
      5. 其余：unknown（保持按松开时的位置计的上界）。"""
    sf, col = st.get("surface"), st.get("column")
    if v_lo > rim:
        return {"protrude": "yes", "basis": "prior", "top_min": float(v_lo),
                "why": f"物体竖直尺寸的下限 {v_lo * 100:.1f} cm 高于沿口 {rim * 100:.1f} cm（内底不低于桌面）"}
    if sf is not None and sf["score"] >= TRI_MIN and sf["top"] <= -BELOW_MARGIN:
        return {"protrude": "no", "basis": "image", "top_min": None, "why": f"物体表面最高处在沿口以下 {-sf['top'] * 100:.1f} cm"}
    if sf is not None and sf["score"] >= TRI_MIN and sf["top"] >= BELOW_MARGIN:
        return {"protrude": "yes", "basis": "image", "top_min": None, "why": f"物体表面最高处在沿口以上 {sf['top'] * 100:.1f} cm"}
    if col is None:
        return {"protrude": "unknown", "basis": None, "top_min": None, "why": "没有沿口以上柱体的采样点"}
    why = []
    if v_hi > rim:
        why.append(f"物体竖直尺寸 {v_hi * 100:.1f} cm 高于沿口 {rim * 100:.1f} cm")
    if col["seen2"] < COL_SEEN_MIN:
        why.append(f"柱体只有 {col['seen2'] * 100:.0f}% 的点在两个以上视角中看得到")
    if col["support"] > 0:
        why.append(f"柱体中 {col['support']} 个点在两个以上视角中有物体本身的变化（沿口以上 {col['support_cm']} cm）")
    big = {k: v for k, v in col["changed"].items() if v is not None and v >= COL_CHG_MAX}
    if big:
        why.append(f"柱体在 {sorted(big)} 中发生变化的比例 {max(big.values()) * 100:.0f}%（含明暗变化，可能是透明物体）")
    dist = col.get("distinct")
    n_ok = 0 if dist is None else sum(1 for v in dist.values() if v is not None and v >= COL_DISTINCT_MIN)
    if n_ok < 2:
        why.append("物体与沿口以上的背景可区分的视角不足两个" + ("" if dist is None else f"（{dist}）"))
    if see_through:
        why.append("闭环实测明显小于头部粗略占地，疑似透明")
    if why:
        return {"protrude": "unknown", "basis": None, "top_min": None, "why": "；".join(why)}
    return {"protrude": "no", "basis": "image", "top_min": None,
            "why": f"沿口以上 {col['layers_cm'][0]}~{col['layers_cm'][-1]} cm 的柱体在 {col['views']} 中没有两个视角一致的物体本身变化"}


def openings_changed(svc, sid0: str, sid1: str, openings: dict, ref: str, arms=("left", "right")) -> dict:
    """一组开口在两次拍摄（sid0、sid1，两臂都在 home）之间各自发生变化的比例：把各开口（沿口平面上，边缘内缩 STATE_INSET 的采样点）
    投影到头部图像与两张腕部图像，统计看得到的采样点中外观发生变化（changed）的比例。不运动。占用的判据与 cavity_state 第 2 步相同。

    openings：{键: 开口}，开口为 ref 臂基座系中的 {"centre", "axis", "length", "width", "height": 沿口高度}（带模型托盘的各格，或 measure 的估计）。
    返回 {键: {"views": {相机: {"seen": 看得到的比例, "changed": 其中发生变化的比例}}, "score": 看得到开口一半以上的各视角中变化比例的
    最大值（没有这样的视角时为 None）, "seen_views": 看得到开口一半以上的视角数, "hits": 其中变化比例 ≥ OCC_MIN 的视角数}}。
    用于核对刚放入托盘的物体实际在哪个格（pickplace.run 的 slot_check）。"""
    from target import gripper_ignore

    cal = svc.calib
    snap = svc.snaps[sid1]
    views = []
    for cam, arm in [("head", ref)] + [(f"{a}_wrist", a) for a in arms]:
        D = changed(svc, sid0, sid1, cam)
        if D is None:
            continue
        ign = None
        if cam != "head":
            w_ = float(snap["grippers"][arm])
            ign = np.asarray(gripper_ignore(svc, arm, w_, w_)) > 0
        views.append((cam, arm, None if cam == "head" else snap["poses"][arm], ign, D))
    out = {}
    for key, e in openings.items():
        P0, _ = _opening_points(cal, ref, e)
        o = {"views": {}, "score": None, "seen_views": 0, "hits": 0}
        for cam, arm, pose, ign, D in views if len(P0) else ():
            H, Wd = D.shape[:2]
            Pa = P0 if arm == ref else np.asarray(cal.to_arm(ref, arm, P0), float)
            uv = cal.project_head(arm, Pa, img_size=(Wd, H)) if cam == "head" else cal.project_wrist(arm, pose, Pa, img_size=(Wd, H))
            u, v = uv[:, 0], uv[:, 1]
            seen = (u >= EDGE_PX) & (v >= EDGE_PX) & (u <= Wd - 1 - EDGE_PX) & (v <= H - 1 - EDGE_PX)
            ui, vi = np.clip(np.rint(u).astype(int), 0, Wd - 1), np.clip(np.rint(v).astype(int), 0, H - 1)
            if ign is not None:
                seen &= ~ign[vi, ui]
            fs = float(seen.mean())
            fc = float((D[vi, ui] & seen).sum()) / float(seen.sum()) if seen.any() else None
            o["views"][cam] = {"seen": round(fs, 2), "changed": None if fc is None else round(fc, 3)}
            if fs >= 0.5 and fc is not None:
                o["score"] = fc if o["score"] is None else max(o["score"], fc)
                o["seen_views"] += 1
                o["hits"] += int(fc >= OCC_MIN)
        out[key] = o
    return out


def cavity_state(svc, sid0: str, sid1: str, ests: dict, z_max: float, arms=("left", "right"), obj_mask=None) -> dict:
    """一个格在放入物体前后（sid0、sid1 两次拍摄，两臂都在 home）的对比：格里是否多了东西，看得到的物体表面有多高。不运动。

    ests：放入之前测得的开口（measure 的 "est"：臂 → 估计）；z_max：物体表面的高度搜索到沿口以上该高度 m。
      1. 各视角（头部、两个腕部）中外观发生变化的像素（changed），以及其中不是明暗变化的像素（changed(solid=True)，物体本身）。
      2. 占用：开口（沿口平面上，边缘内缩 STATE_INSET）在各视角中的投影里发生变化的比例。看得到开口一半以上的视角中，最大比例
         不低于 OCC_MIN 即判为格里多了东西。
      3. 物体表面的高度（"surface"）：各视角取物体本身的像素中与开口的投影相交的最大连通区域（落在格里的物体只能透过开口
         看到；相邻格里的物体、物体原来在桌面上的位置不与开口的投影相交），其外轮廓反投影到不同高度的水平面，
         两两重合度的平均值最高处即看得到的物体表面的高度（与 measure 求沿口高度的做法相同：只有在物体表面所在的高度，各视角的
         足迹才重合）。竖直方向有一定长度的物体，重合度在其可见部分的高度范围内都较高："top" 取重合度不低于峰值 × TRI_KEEP 的最高
         高度。至少两个视角看到物体、且重合处在该格开口的范围内才给出。
    只按轮廓求交（多视角都落在变化像素上的最高层）不够：落在沿口以下的物体使整个内壁变暗，轮廓求交的结果仍在沿口以上数厘米；
    透明物体的瓶身检测不到，结果又偏低（2026-11-18 实拍：圆筒底部的眼镜盒按轮廓求交为沿口以上 5 cm，物体表面的高度为沿口以下
    2.4 cm；高出沿口约 6 cm 的透明水瓶按轮廓求交为 3 cm，由瓶盖给出的物体表面高度为沿口以上 5.9 cm）。
    看不到物体（深处被筒壁挡住、与内壁同色、透明且没有不透明的部分）时 "surface" 为 None：不能据此判断物体没有高出沿口。
      4. 沿口以上的柱体（"column"，见 _column）：开口内的采样点抬高到沿口以上 COL_LAYERS 各层，各视角中是否看得到、是否有物体本身的
         变化（先膨胀 COL_TOL）、发生变化（含明暗变化）的比例；给出 obj_mask（物体在 sid0 的头部图像中的掩码，物体还在桌面上）时另给出
         物体与柱体背景可区分的比例（contrast）。看不到物体表面时，由 protrude 据此判断物体是否伸出沿口。
    返回 {"views": {相机: {"seen": 开口在该视角中看得到的比例, "changed": 其中发生变化的比例, "solid": 其中属于物体本身的比例}},
    "occupied": True / False / None（没有视角看得到开口的一半）, "area": 沿口平面上发生变化的面积 m²（各视角中的最大值）,
    "surface": None 或 {"views": 参与的相机, "score": 峰值重合度, "height": 峰值处相对沿口的高度 m, "top": 物体表面最高处相对沿口的高度 m},
    "column": None 或 _column 的结果}。"""
    from target import gripper_ignore

    cal = svc.calib
    ref = arms[0] if arms[0] in ests else next(iter(ests))
    e = ests[ref]
    P0, n = _opening_points(cal, ref, e)
    out = {"views": {}, "occupied": None, "area": 0.0, "surface": None, "column": None}
    if len(P0) == 0:
        return out
    snap = svc.snaps[sid1]
    views = []
    for cam, arm in [("head", ref)] + [(f"{a}_wrist", a) for a in arms]:
        D = changed(svc, sid0, sid1, cam)
        if D is None:
            continue
        ign = None
        if cam != "head":
            w_ = float(snap["grippers"][arm])
            ign = np.asarray(gripper_ignore(svc, arm, w_, w_)) > 0
        views.append((cam, arm, None if cam == "head" else snap["poses"][arm], ign, D, changed(svc, sid0, sid1, cam, solid=True)))

    def project(cam, arm, pose, P, shape):
        H, Wd = shape
        Pa = P if arm == ref else np.asarray(cal.to_arm(ref, arm, P), float)
        return cal.project_head(arm, Pa, img_size=(Wd, H)) if cam == "head" else cal.project_wrist(arm, pose, Pa, img_size=(Wd, H))

    cell = STATE_GRID ** 2
    occ, inside_px = [], []
    for cam, arm, pose, ign, D, Ds in views:
        H, Wd = D.shape[:2]
        uv = project(cam, arm, pose, P0, (H, Wd))
        u, v = uv[:, 0], uv[:, 1]
        seen = (u >= EDGE_PX) & (v >= EDGE_PX) & (u <= Wd - 1 - EDGE_PX) & (v <= H - 1 - EDGE_PX)
        ui, vi = np.clip(np.rint(u).astype(int), 0, Wd - 1), np.clip(np.rint(v).astype(int), 0, H - 1)
        if ign is not None:
            seen &= ~ign[vi, ui]
        inside_px.append((vi[seen], ui[seen]))              # 开口在该视角中的投影（看得到的采样点）
        chg, sol = D[vi, ui] & seen, Ds[vi, ui] & seen
        fs = float(seen.mean())
        fc = float(chg.sum()) / float(seen.sum()) if seen.any() else None
        out["views"][cam] = {"seen": round(fs, 2), "changed": None if fc is None else round(fc, 3),
                             "solid": None if fc is None else round(float(sol.sum()) / float(seen.sum()), 3)}
        if fs >= 0.5:
            occ.append(fc)
            out["area"] = max(out["area"], float(chg.sum()) * cell)
    if occ:
        out["occupied"] = bool(max(occ) >= OCC_MIN)
    out["column"] = _column(cal, ref, e, views, project, svc, sid0, obj_mask)
    # 物体表面的高度：各视角取物体本身的像素中与开口的投影相交的最大连通区域
    rim = float(e["height"])
    lo, hi = max(rim - TRI_DEPTH, 0.0), rim + float(z_max)
    obj = []
    for (cam, arm, pose, ign, D, Ds), (vi, ui) in zip(views, inside_px):
        m = Ds if ign is None else (Ds & ~ign)
        k_, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        ids = [i for i in np.unique(lab[vi, ui]) if i > 0 and int(stats[i, cv2.CC_STAT_AREA]) >= TRI_AREA]
        if not ids:
            continue
        mk = lab == max(ids, key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
        obj.append((cam, arm, hl.View.head(cal, arm, mk) if cam == "head" else hl.View.wrist(cal, arm, pose, mk)))
    if len(obj) >= 2:
        e1, e2 = hl._horizontal_basis(n)
        origin = np.asarray(cal.table_p[ref], float)
        c0 = np.asarray(e["centre"], float)
        reach = 0.5 * float(np.hypot(e["length"], e["width"])) + TRI_PAD
        best = None
        curve = []
        for h in np.arange(lo, hi + 1e-9, TRI_STEP):
            polys = [_footprint(cal, v, arm, float(h), ref) for _, arm, v in obj]
            r = _rasters(polys, origin + float(h) * n, e1, e2)
            s_ = float(np.mean([_iou(r[i], r[j]) for i in range(len(r)) for j in range(i + 1, len(r))]))
            curve.append((float(h), s_))
            if best is None or s_ > best[1]:
                best = (float(h), s_, np.mean([p_.mean(axis=0) for p_ in polys], axis=0))
        d = best[2] - c0
        if best[1] > 0 and float(np.linalg.norm(d - (d @ n) * n)) <= reach:     # 重合处在该格开口的范围内
            h_top = max(h for h, s_ in curve if s_ >= TRI_KEEP * best[1])
            out["surface"] = {"views": [x[0] for x in obj], "score": round(best[1], 3), "height": round(best[0] - rim, 4),
                              "top": round(h_top - rim, 4)}
    return out
