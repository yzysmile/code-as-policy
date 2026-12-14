"""带模型的放置目标（dest_model.py）在桌面上的位姿估计：位置 (x, y) 与绕桌面法向的朝向 yaw，共 3 个量。

两步：
  fit_head      头部掩码与“模型外形投影”的重合度。给出位置与朝向的初值；外形接近正方形的模型有 4 个相差 90° 的朝向，
                外轮廓几乎相同，逐个细化后都作为假设返回。
  refine_wrist  某条臂的腕部图像（两臂在 home 时接近俯视）中，把模型的沿口边线（外沿与各放置位的开口边线）对齐到图像边缘：
                各假设分别在初值附近搜索，取边线到最近图像边缘的平均距离最小者。得到的是该臂基座系中的位姿：放置由同一条臂
                完成，腕部手眼的误差在“测量”与“放置”之间抵消；头部相机与机械臂之间的配准偏差（2026-11-17 图像边缘处实测
                2.7 cm）不进入结果。

另有 align_head：以上述结果为初值，在头部图像中对齐沿口边线，得到与头部图像一致的位姿；它与腕部对齐的位姿之差即头部相机与该臂
之间的配准偏差，head_rotation 据此求头部外参的姿态补偿量（pickplace.run 的 locate_models 经 Calib.fix_head 应用）。

朝向 yaw 定义为模型 x 轴相对“该臂基座 x 轴在桌面上的投影”的角度（绕桌面法向）。

    cd rb && CALIB=/tmp/calib_rb.json uv run --no-project --python 3.11 --with numpy --with opencv-python-headless --with pytest \
      python -m pytest test_dest_pose.py -q
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

HEAD_SCALE = 0.25                  # 头部掩码比较时的缩小比例
EDGE_CAP = 15.0                    # 边线点到最近图像边缘的距离上限 px（超过按上限计：远处的边缘不提供信息）
EDGE_OK = 4.0                      # 腕部对齐后平均距离不超过该值才采用 px
EDGE_MARGIN = 0.85                 # 最优假设的平均距离须不超过次优假设的该比例，否则朝向不确定
VISIBLE_MIN = 0.35                 # 落在腕部图像内（且不被夹爪遮挡）的边线点比例下限
SEARCH = ((0.04, 0.01, 8.0, 2.0), (0.01, 0.0025, 2.0, 0.5), (0.003, 0.001, 0.6, 0.2))   # 逐级搜索：(位置范围 m, 步长, 朝向范围 °, 步长)
HEAD_SEARCH = ((0.06, 0.01, 6.0, 2.0), (0.01, 0.0025, 2.0, 0.5), (0.003, 0.001, 0.6, 0.2))  # 头部图像对齐（align_head）：首级位置范围大于
#                                    头部相机与机械臂之间的配准偏差（2026-11-30 tray7 实测左臂 27~31 mm、朝向约 3°）


def geometry(model: dict) -> dict:
    """模型的点集（米，模型系）：outline 底面外形、rim 外沿顶面、slots 各放置位的开口边线。"""
    out = np.asarray(model["outline"], float) / 1e3
    return {"base": np.column_stack([out, np.zeros(len(out))]), "rim": np.asarray(model["rim"], float) / 1e3,
            "slots": [np.asarray(s["contour"], float) / 1e3 for s in model["slots"]]}


def axes(cal, arm: str, yaw: float) -> tuple:
    """朝向 yaw 时模型 x、y 轴在该臂基座系中的方向，以及桌面法向。"""
    n = cal.table_n[arm]
    e1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    xdir = np.cos(yaw) * e1 + np.sin(yaw) * e2
    return xdir, np.cross(n, xdir), n


def to_arm(cal, arm: str, pts, origin, yaw: float) -> np.ndarray:
    """模型系的点 (N, 3) → 该臂基座系。origin：模型原点在桌面上的位置。"""
    xdir, ydir, n = axes(cal, arm, yaw)
    p = np.asarray(pts, float).reshape(-1, 3)
    return np.asarray(origin, float) + p[:, :1] * xdir + p[:, 1:2] * ydir + p[:, 2:3] * n


def _on_table(cal, arm: str, p) -> np.ndarray:
    p = np.asarray(p, float)
    return p - cal.height_of(arm, p) * cal.table_n[arm]


def _silhouette(cal, arm, geom, origin, yaw, shape, scale) -> np.ndarray:
    uv = cal.project_head(arm, to_arm(cal, arm, np.vstack([geom["base"], geom["rim"]]), origin, yaw)) * scale
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(cv2.convexHull(uv.astype(np.float32))).astype(np.int32).reshape(-1, 2), 1)
    return m > 0


def fit_head(cal, arm: str, mask: np.ndarray, model: dict) -> list:
    """头部掩码 → 按重合度从高到低排列的假设 [{"origin", "yaw", "iou"}]（4 个，朝向相差 90°，各自细化）。"""
    geom = geometry(model)
    full = np.asarray(mask) > 0
    small = cv2.resize(full.astype(np.uint8), None, fx=HEAD_SCALE, fy=HEAD_SCALE, interpolation=cv2.INTER_AREA) > 0
    area = float(small.sum())
    xdir0, ydir0, n = axes(cal, arm, 0.0)

    def iou(origin, yaw):
        pred = _silhouette(cal, arm, geom, origin, yaw, small.shape, HEAD_SCALE)
        return float((pred & small).sum()) / max(float((pred | small).sum()), 1.0)

    def search(origin, yaw, rng, step, yrng, ystep):
        best = (iou(origin, yaw), origin, yaw)
        for dy in np.radians(np.arange(-yrng, yrng + 1e-9, ystep)):
            for dx in np.arange(-rng, rng + 1e-9, step):
                for dz in np.arange(-rng, rng + 1e-9, step):
                    o = origin + dx * xdir0 + dz * ydir0
                    s = iou(o, yaw + dy)
                    if s > best[0]:
                        best = (s, o, yaw + dy)
        return best

    ys, xs = np.nonzero(full)
    if area < 20 or len(xs) == 0:
        raise ValueError("头部掩码为空，无法估计放置目标的位姿")
    h_mid = 0.5 * float(model["size"][2]) / 1e3
    origin = _on_table(cal, arm, cal.head_point(arm, [float(xs.mean()), float(ys.mean())], h_mid, img_size=(full.shape[1], full.shape[0])))
    s, origin, yaw = search(origin, 0.0, 0.08, 0.02, 45.0, 5.0)           # 朝向以 90° 为周期搜索，其余三个朝向见下
    out = []
    for k in range(4):
        b = (0.0, origin, yaw + k * np.pi / 2)
        for rng, step, yrng, ystep in ((0.03, 0.01, 5.0, 2.5), (0.01, 0.0025, 2.5, 0.5)):
            b = search(b[1], b[2], rng, step, yrng, ystep)
        out.append({"origin": b[1], "yaw": float(np.arctan2(np.sin(b[2]), np.cos(b[2]))), "iou": round(b[0], 4)})
    return sorted(out, key=lambda h: -h["iou"])


def edge_distance(image, ignore: Optional[np.ndarray] = None) -> np.ndarray:
    """图像（BGR / RGB / 灰度）→ 每个像素到最近图像边缘的距离 px（上限 EDGE_CAP）。ignore（夹爪遮挡区）内的边缘不计。"""
    g = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    med = float(np.median(g))
    edges = cv2.Canny(g, int(max(10, 0.5 * med)), int(max(30, 1.0 * med)))
    if ignore is not None:
        edges[cv2.dilate((np.asarray(ignore) > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 0
    return np.minimum(cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3), EDGE_CAP)


def _edge_cost(cal, arm: str, dist: np.ndarray, pts, project, ignore: Optional[np.ndarray] = None):
    """边线点 pts（模型系）在位姿 (origin, yaw) 下经 project(该臂基座系的点, (w, h)) 投影到图像后，到最近图像边缘的平均距离。
    返回 cost(origin, yaw) → (平均距离 px, 落在图像内且不在 ignore 内的边线点比例)；比例低于 VISIBLE_MIN 时距离按 EDGE_CAP 计。"""
    h, w = dist.shape[:2]
    ign = None if ignore is None else np.asarray(ignore) > 0

    def cost(origin, yaw):
        uv = np.rint(project(to_arm(cal, arm, pts, origin, yaw), (w, h))).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        if ign is not None:
            ok[ok] &= ~ign[uv[ok, 1], uv[ok, 0]]
        vis = float(ok.mean())
        if vis < VISIBLE_MIN:
            return EDGE_CAP, vis
        return float(dist[uv[ok, 1], uv[ok, 0]].mean()), vis

    return cost


def _search(cal, arm: str, cost, origin, yaw: float, levels) -> tuple:
    """从 (origin, yaw) 出发按 levels 逐级搜索 cost 最小的位姿，返回 (平均距离, 可见比例, origin, yaw)。"""
    xdir0, ydir0, _ = axes(cal, arm, 0.0)
    o = np.asarray(origin, float)
    best = (*cost(o, yaw), o, float(yaw))
    for rng, step, yrng, ystep in levels:
        o0, y0 = best[2], best[3]
        for dy in np.radians(np.arange(-yrng, yrng + 1e-9, ystep)):
            for dx in np.arange(-rng, rng + 1e-9, step):
                for dz in np.arange(-rng, rng + 1e-9, step):
                    oc = o0 + dx * xdir0 + dz * ydir0
                    c, vis = cost(oc, y0 + dy)
                    if c < best[0]:
                        best = (c, vis, oc, y0 + dy)
    return best


def refine_wrist(cal, arm: str, pose6, image, model: dict, hyps: list, ignore: Optional[np.ndarray] = None) -> dict:
    """腕部图像（拍摄时法兰位姿 pose6）中对齐模型的沿口边线。hyps：fit_head 的假设（origin 须已换算到该臂基座系）。

    返回 {"origin", "yaw", "edge_px": 对齐后边线到图像边缘的平均距离, "visible": 落在图像内的边线点比例, "ok": 是否可采用,
    "why": 不采用的原因, "second_px": 次优假设的平均距离}。"""
    geom = geometry(model)
    pts = np.vstack([geom["rim"]] + geom["slots"])
    cost = _edge_cost(cal, arm, edge_distance(image, ignore), pts, lambda P, size: cal.project_wrist(arm, pose6, P, img_size=size), ignore)
    res = sorted((_search(cal, arm, cost, hyp["origin"], float(hyp["yaw"]), SEARCH) for hyp in hyps), key=lambda r: r[0])
    c, vis, o, yaw = res[0]
    second = res[1][0] if len(res) > 1 else EDGE_CAP
    why = None
    if vis < VISIBLE_MIN:
        why = f"放置目标在腕部图像中可见的边线点比例 {vis:.2f} 不足 {VISIBLE_MIN}"
    elif c > EDGE_OK:
        why = f"边线到图像边缘的平均距离 {c:.1f} px 超过 {EDGE_OK} px"
    elif c > EDGE_MARGIN * second:
        why = f"朝向不确定：最优与次优假设的平均距离为 {c:.1f} / {second:.1f} px"
    return {"origin": o, "yaw": float(np.arctan2(np.sin(yaw), np.cos(yaw))), "edge_px": round(c, 2), "visible": round(vis, 2),
            "second_px": round(second, 2), "ok": why is None, "why": why}


def align_head(cal, arm: str, image, model: dict, origin, yaw: float) -> dict:
    """以该臂基座系中的位姿 (origin, yaw)（estimate / reconcile 的结果）为初值，把模型的沿口边线对齐到头部图像（image）的边缘，
    得到与头部图像一致的位姿。头部图像上的像素（plan 中的 point）经头部视线换算到该臂基座系后，须与这一位姿下的格比较：
    estimate 的位姿来自腕部图像，与头部视线之间相差头部相机与机械臂之间的配准偏差。2026-11-30 tray7（L1 布局，4 次拍摄）该偏差为
    左臂 27~31 mm、朝向约 3°，按腕部位姿判断所在的格时，1 号格中靠近 0、1 号格隔板的遥控器每次都判进 0 号格。

    返回 {"origin", "yaw", "edge_px": 对齐后的平均距离, "seed_px": 初值处的平均距离, "visible", "ok", "why",
    "shift_mm" / "dyaw_deg": 相对初值的水平平移与朝向变化}。"""
    geom = geometry(model)
    pts = np.vstack([geom["rim"]] + geom["slots"])
    cost = _edge_cost(cal, arm, edge_distance(image), pts, lambda P, size: cal.project_head(arm, P, img_size=size))
    o0 = np.asarray(origin, float)
    seed_px = cost(o0, yaw)[0]
    c, vis, o, y = _search(cal, arm, cost, o0, float(yaw), HEAD_SEARCH)
    n = cal.table_n[arm]
    d = o - o0
    d = d - (d @ n) * n
    why = None
    if vis < VISIBLE_MIN:
        why = f"放置目标在头部图像中可见的边线点比例 {vis:.2f} 不足 {VISIBLE_MIN}"
    elif c > EDGE_OK:
        why = f"边线到头部图像边缘的平均距离 {c:.1f} px 超过 {EDGE_OK} px"
    return {"origin": o, "yaw": float(np.arctan2(np.sin(y), np.cos(y))), "edge_px": round(c, 2), "seed_px": round(seed_px, 2),
            "visible": round(vis, 2), "ok": why is None, "why": why, "shift_mm": round(float(np.linalg.norm(d)) * 1e3, 1),
            "dyaw_deg": round(float(np.degrees(y - float(yaw))), 1)}


def estimate(svc, arm: str, snap_id: str, head_mask: np.ndarray, model: dict, ignore: Optional[np.ndarray] = None) -> dict:
    """放置目标在 arm 基座系中的位姿：头部掩码给出假设，snap 中有该臂的腕部图像时用它对齐。

    返回 {"origin", "yaw", "source": "wrist" | "head", "iou": 头部重合度, "edge_px" / "visible"（腕部对齐时）, "warning": 说明或 None}。
    腕部对齐不可用（没有图像、目标不在视野内、边线对不上、朝向不确定）时退回头部的结果，并在 warning 中说明：此时位置含头部
    相机与机械臂之间的配准偏差，外形接近正方形的模型朝向可能差 90° 的整数倍。"""
    cal = svc.calib
    hyps = fit_head(cal, arm, head_mask, model)
    out = {"origin": hyps[0]["origin"], "yaw": hyps[0]["yaw"], "source": "head", "iou": hyps[0]["iou"], "warning": None}
    cam = f"{arm}_wrist"
    snap = svc.snaps.get(snap_id) or {}
    if cam not in (snap.get("files") or {}):
        out["warning"] = f"没有 {cam} 的图像，位姿只来自头部图像"
        return out
    r = refine_wrist(cal, arm, snap["poses"][arm], svc.snap_image(snap_id, cam), model, hyps, ignore)
    if r["ok"]:
        out.update(origin=r["origin"], yaw=r["yaw"], source="wrist", edge_px=r["edge_px"], visible=r["visible"], second_px=r["second_px"])
    else:
        out.update(warning=f"{cam} 对齐未采用（{r['why']}），位姿只来自头部图像", edge_px=r["edge_px"], visible=r["visible"])
    return out


def head_rotation(cal, arm: str, model: dict, pose: dict, head: dict) -> tuple:
    """头部外参的姿态补偿量：绕头部相机光心的转动 R（该臂基座系，相对当前的 cal.T_base_head[arm]），使头部视线下的托盘（align_head 的
    位姿 head）与该臂腕部对齐的托盘（estimate 的位姿 pose）重合。按模型的沿口点在两个位姿下相对光心的方向拟合（最小二乘）。
    返回 (R, 转角 rad, 拟合后方向的平均残差 rad)。偏差按转动而不是桌面内的平移建模：位移与视线长度成正比。2026-11-30 new_4090
    实测左臂转角 3.3°~3.9°、拟合残差 0.07°（沿口处 0.7 mm）；沿口高度处位移 27~29 mm，桌面上平放的眼镜盒处预测 3.5 cm、
    闭环实测 4.0 cm（补偿后剩余 0.5 cm）；桌面内平移的模型在桌面高度处少估约 0.7 cm。"""
    geom = geometry(model)
    pts = np.vstack([geom["rim"]] + geom["slots"])
    o = np.asarray(cal.T_base_head[arm], float)[:3, 3]
    a = to_arm(cal, arm, pts, head["origin"], head["yaw"]) - o
    b = to_arm(cal, arm, pts, pose["origin"], pose["yaw"]) - o
    a, b = a / np.linalg.norm(a, axis=1)[:, None], b / np.linalg.norm(b, axis=1)[:, None]
    U, _, Vt = np.linalg.svd(b.T @ a)
    R = U @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))]) @ Vt
    angle = float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    resid = float(np.mean(np.arccos(np.clip(np.sum((a @ R.T) * b, axis=1), -1.0, 1.0))))
    return R, angle, resid


YAW_AGREE = np.radians(20.0)       # 两条臂的结果换算到同一坐标系后朝向相差超过该值：只来自头部图像的一方朝向不可信（见 reconcile）


def reconcile(cal, est: dict) -> dict:
    """两条臂各自的估计 est {臂: estimate 的结果} 之间的一致性处理，返回同样结构的结果（不修改输入）。

    一条臂的位姿经腕部图像对齐（source 为 "wrist"）、另一条臂只来自头部图像，且换算到同一坐标系后朝向相差超过 YAW_AGREE 时，
    后者改用前者换算过来的位姿（source 记为 "other_arm"，warning 说明）：外形接近正方形的模型只凭头部掩码的外形分不清 90° 的整数倍，
    格内的边线又被已放入的物体挡住。2026-11-25 tray7 放满 6 件之后（服务重启，缓存的位姿已丢失）：右臂经腕部对齐，朝向 90.8°；
    左臂的腕部对齐未采用（边线平均距离 5.3 px > 4 px），头部假设的朝向 −178.5°，各格的编号整体转了 90°，plan 中 inside 的物体
    被判到错误的格。换算含两臂基座之间的标定误差（约 11 mm），小于转错 90° 的后果；朝向相差不超过 YAW_AGREE 时不改动。"""
    out = {a: dict(e) for a, e in est.items()}
    for a, e in est.items():
        if e.get("source") == "wrist":
            continue
        for b, eb in est.items():
            if b == a or eb.get("source") != "wrist":
                continue
            p = cal.to_arm(b, a, to_arm(cal, b, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], eb["origin"], eb["yaw"]))
            xdir, _, n = axes(cal, a, 0.0)
            d = p[1] - p[0]
            d = d - (d @ n) * n
            yaw = float(np.arctan2(d @ np.cross(n, xdir), d @ xdir))
            dy = float(abs((yaw - float(e["yaw"]) + np.pi) % (2.0 * np.pi) - np.pi))
            if dy > YAW_AGREE:
                out[a].update(origin=_on_table(cal, a, p[0]), yaw=yaw, source="other_arm",
                              warning=f"{a} 臂只凭头部图像得到的朝向与 {b} 臂经腕部对齐的结果相差 {np.degrees(dy):.0f}°，改用 {b} 臂的位姿换算（含两臂之间的标定误差）"
                                      + (f"；原因：{e['warning']}" if e.get("warning") else ""))
            break
    return out


def overlay(cal, arm: str, image, model: dict, origin, yaw: float, pose6=None, color=(0, 0, 255)) -> np.ndarray:
    """在图像上画出模型的外沿与各放置位的开口边线（按给定位姿投影）及放置位编号。pose6 给出时按腕部相机投影，否则按头部相机。"""
    geom = geometry(model)
    img = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]

    def proj(p):
        P = to_arm(cal, arm, p, origin, yaw)
        return cal.project_head(arm, P, img_size=(w, h)) if pose6 is None else cal.project_wrist(arm, pose6, P, img_size=(w, h))

    cv2.polylines(img, [np.rint(proj(geom["rim"])).astype(np.int32)], True, color, 2)
    for s, c in zip(model["slots"], geom["slots"]):
        uv = np.rint(proj(c)).astype(np.int32)
        cv2.polylines(img, [uv], True, color, 2)
        u, v = uv.mean(axis=0)
        cv2.putText(img, str(s["id"]), (int(u) - 8, int(v) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return img
