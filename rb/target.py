"""目标识别与几何：由头部图像得到目标的描述，在腕部图像中确认同一个目标，以及由掩码求占地与抓取点。

    _head_mask_src / make_target    头部掩码（文本优先、点提示兜底；格取开口本身、排除含外壁的掩码）→ 占地估计、高度初值与上界
    init_point                      腕部图像中按几何对应（必含区 / 可能区）选出头部所识别的目标，给出跟踪器的提示点
    two_plane_region / grasp_site   腕部掩码在顶面与桌面两个平面上反投影的交集 → 抓取点、夹持宽度、局部长边方向
    shape_class / extent_along      物体大类（紧凑 / 长条 / 未知）与任意方向上的宽度
    grip_span / grip_skew           顶部夹持时两指指面条带内的截面宽度、开合方向偏离“垂直于长边”的角度
    gripper_ignore                  腕部图像中夹爪遮挡的区域

本模块不下发运动。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import grasp_geom as gg
import hull as hl
from motion import FINGER_W, TOP_MARGIN


INIT_STEP, INIT_DIST_MAX = 50, 100  # 跟踪初始化：候选点间距 px；头部与腕部之间配准平移的搜索范围 px
# 点候选的配准平移上限 px（任一方向达到即不合格）：2026-12-01 ~ 12-03 new_4090 的初始化离线回放，正确的点候选平移不超过 64 px
# （12-03 14:45 实机水瓶 76 px，选对）；头部预测偏离实际位置时选中相邻物体的点候选为 96 ~ 100 px（换用本机夹爪掩码后可见的必含区改变，
# 12-01 13:52 灰色眼镜盒误选托盘里的遥控器时的平移由 −100 变为 −96，只按搜索边界判断时不再被拒）。取 76 与 96 的中点
INIT_POINT_SHIFT_MAX = 86
# 跟踪初始化的几何对应（见 init_point）：候选掩码覆盖必含区的比例下限、落在可能区内的比例下限、可能区的外扩 px
INIT_COVER_MIN, INIT_INSIDE_MIN, INIT_OUTER_PAD = 0.6, 0.8, 20
INIT_CORE_H = 0.10                 # 必含区直柱体的高度上限 m：高物体的上部常常收窄（瓶颈、瓶盖），按占地拉到整体高度的直柱体在近距离俯视时
#                                    比实际轮廓大得多（2026-11-18 水瓶高约 21 cm，接近位在其正上方，必含区 12.6 万 px，正确的候选只覆盖 0.24，
#                                    跟踪初始化两次失败）；10 cm 以下的物体不受影响
INIT_CORE_RETRY = (1.0, 0.8, 0.6, 0.4)   # 必含区的两平面交集为空时依次按这些倍数降低高度重求（高度估计偏高时交集为空）
INIT_SAT_MIN = 40.0                # 头部掩码内平均饱和度（0~255）低于该值（白、灰、黑等无彩色物体）时分值中不计颜色：两台相机的白平衡不同，
#                                    无彩色物体的色调直方图不稳定（2026-11-13：空的白色篓子相似度 0.18）。颜色只参与排序，不作门限
#                                    （2026-11-13 口香糖瓶：头部看到侧面、腕部看到瓶盖，正确的候选颜色相似度只有 0.20）
# 选取的证据是否充分（见 init_point）：必含区可见比例下限（其余被夹爪遮挡或在图像外时不在这一帧初始化）；计算整个必含区时画布四周外扩的 px；
# 判断“另有一个相符的候选”时对文本候选的区内比例下限；两个候选掩码的重叠（交集 / 较小者面积）不低于 INIT_SAME 时视为同一物体。
# INIT_VIS_MIN：按本机拍摄的夹爪掩码（new_4090 为 gripper_masks/new_4090）计算。2026-12-01 ~ 12-03 new_4090 的初始化离线回放：两次选错的
# 遥控器在初始化帧为 0.24 与 0.43（目标刚进入视野、一部分在指尖之后），只有该判据能拒绝；275 次正确选取中 56 次在初始化帧不足 0.5，
# 按回放帧的关节读数逐帧计算，都在同一运动阶段的后续帧达到（推迟中位数 0.2 s、最长 1.7 s）。取 0.7 时有 20 次在接近阶段
# 始终达不到（夹爪下探时两指挡住目标的一部分，最高 0.52 ~ 0.69）。此前使用 rb 拍摄的掩码（与 new_4090 的夹爪相差数十 px）时取 0.7
INIT_VIS_MIN, INIT_VIS_PAD = 0.5, 1280
INIT_AMBIG_INSIDE, INIT_SAME = 0.5, 0.5

# 分档夹爪掩码的缺省目录（rb 上拍摄）；其他机器由 rb_server --gripper-masks 指定（Service.gripper_mask_dir）
GRIPPER_MASK_DIR = Path(__file__).resolve().parent / "gripper_masks"
_GMASKS: dict = {}                    # (目录, arm) → {"list": [(间距 m, 掩码)], "cache": {...}}


def gripper_ignore(svc, arm: str, w_lo: float, w_hi: float) -> np.ndarray:
    """两指间距在 [w_lo, w_hi] 内变化时腕部图像中夹爪可能遮挡的区域（H×W bool，已膨胀 9 px）。

    掩码由 <目录>/<arm>_<间距 mm>.png 给出（home 位姿拍摄 10 ~ 100 mm 共 7 个间距，见 gripper_masks/README.md），
    目录取 svc.gripper_mask_dir（各机器的夹爪与腕部相机相对位置不同），svc 为 None 或未设置时为 GRIPPER_MASK_DIR；
    取覆盖 [w_lo, w_hi] 的相邻间距的掩码之并。没有这些文件时退回张开与闭合两张掩码之并。"""
    d = Path(getattr(svc, "gripper_mask_dir", None) or GRIPPER_MASK_DIR)
    gkey = (str(d), arm)
    if gkey not in _GMASKS:
        ms = []
        for f in sorted(d.glob(f"{arm}_*.png")) if d.is_dir() else []:
            m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                ms.append((float(f.stem.split("_")[1]) / 1000.0, m > 0))
        _GMASKS[gkey] = {"list": sorted(ms, key=lambda x: x[0]), "cache": {}}
    g = _GMASKS[gkey]
    lst = g["list"]
    if not lst:
        union = None
        for m in (svc.gripper_masks.get(arm), svc.gripper_masks_closed.get(arm)):
            if m is not None:
                union = (np.asarray(m) > 0) if union is None else (union | (np.asarray(m) > 0))
        return cv2.dilate(union.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ws = [w for w, _ in lst]
    lo = max([k for k, w in enumerate(ws) if w <= min(w_lo, w_hi) + 1e-4], default=0)
    hi = min([k for k, w in enumerate(ws) if w >= max(w_lo, w_hi) - 1e-4], default=len(ws) - 1)
    key = (lo, max(lo, hi))
    if key not in g["cache"]:
        u = np.zeros(lst[0][1].shape, bool)
        for k in range(key[0], key[1] + 1):
            u |= lst[k][1]
        g["cache"][key] = cv2.dilate(u.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return g["cache"][key]


class InitError(RuntimeError):
    """跟踪初始化失败；data 为候选与预测的记录（网页显示用）。"""

    def __init__(self, msg: str, data: dict):
        super().__init__(msg)
        self.data = data


def _appearance(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """掩码内像素的颜色直方图（色调 12 × 饱和度 4 × 亮度 4，归一化）。"""
    hsv = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], mask.astype(np.uint8), [12, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, None, 1.0, 0.0, cv2.NORM_L1)


def _phrases(text) -> list:
    """文本提示：None / 字符串 / 字符串列表 → 非空短语列表（按顺序尝试）。"""
    if not text:
        return []
    items = [text] if isinstance(text, str) else list(text)
    return [str(s).strip() for s in items if str(s).strip()]


def _outer_region(svc, arm: str, pose0, head_mask: np.ndarray, h_up: float, shape) -> np.ndarray:
    """可能区：头部掩码的视锥在桌面到 h_up 之间的部分投影到腕部图像（H×W bool）。物体整体位于该视锥内。

    头部掩码外轮廓反投影到桌面以上 6 个高度的平面，各层投影到腕部图像后填充；相邻两层之间按轮廓的每一段填充四边形
    （视锥侧面），保留非凸物体的形状。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    hv = hl.View.head(cal, arm, np.asarray(head_mask) > 0)
    cnt = hv.outline()
    out = np.zeros(shape, np.uint8)
    layers = [np.rint(cal.project_wrist(arm, pose0, hv.backproject(cnt, cal.table_p[arm] + z * n, n))).astype(np.int32)
              for z in np.linspace(0.0, max(float(h_up), 0.01), 6)]
    for poly in layers:
        cv2.fillPoly(out, [poly.reshape(-1, 1, 2)], 1)
    for a, b in zip(layers[:-1], layers[1:]):
        for q in np.stack([a, np.roll(a, -1, 0), np.roll(b, -1, 0), b], axis=1):
            cv2.fillConvexPoly(out, q.reshape(-1, 1, 2), 1)
    return out > 0


def _core_region(svc, arm: str, pose0, head_mask: np.ndarray, height: float, shape, top: Optional[float] = None,
                 pad: int = 0) -> Optional[np.ndarray]:
    """必含区：头部掩码在桌面与高度 height 两个水平面上的反投影之交（two_plane_region，即按实际形状削去高度造成的部分的占地）
    的直柱体（桌面到 height，给出 top 时不超过 top）投影到腕部图像（H×W uint8）。用实际形状而不是外接矩形：弯曲物体（香蕉）的
    外接矩形有一大块落在弯曲内侧的空白处（2026-11-13：整根香蕉的掩码只覆盖外接矩形的 0.58）。交集为空时返回 None。
    pad > 0：画在四周各外扩 pad px 的画布上（(H + 2 pad) × (W + 2 pad)，图像原点在 (pad, pad)），图像外的部分也计入（可见比例的分母）。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    e1, e2 = hl._horizontal_basis(n)
    region, lo = two_plane_region(cal, arm, hl.View.head(cal, arm, np.asarray(head_mask) > 0), height, e1, e2, top_fallback=False)
    cs, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    poly = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    if len(poly) < 3:
        return None
    ab = lo + poly * TWO_PLANE_RES
    p0 = np.asarray(cal.table_p[arm], float)
    out = np.zeros((shape[0] + 2 * pad, shape[1] + 2 * pad), np.uint8)
    layers = [np.rint(cal.project_wrist(arm, pose0, p0 + np.outer(ab[:, 0], e1) + np.outer(ab[:, 1], e2) + z * n) + pad).astype(np.int32)
              for z in np.linspace(0.0, max(height if top is None else min(height, top), 0.0), 4)]
    for q in layers:
        cv2.fillPoly(out, [q.reshape(-1, 1, 2)], 1)
    for a, b in zip(layers[:-1], layers[1:]):
        for q in np.stack([a, np.roll(a, -1, 0), np.roll(b, -1, 0), b], axis=1):
            cv2.fillConvexPoly(out, q.reshape(-1, 1, 2), 1)
    return out


def _register(m: np.ndarray, core: np.ndarray, r: int, k: int = 4) -> tuple:
    """必含区 core 在 ±r px 内平移，求候选掩码 m 覆盖它的最大比例（头部与腕部之间的配准偏差由该平移吸收）。
    按 1/k 缩小后用模板匹配（互相关）计算。返回 (覆盖比例 0~1, 平移 (du, dv) px)。"""
    ys, xs = np.nonzero(core)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    h, w = core.shape
    big = np.zeros((h + 2 * r, w + 2 * r), np.float32)
    big[r:r + h, r:r + w] = m
    win = big[y0:y1 + 2 * r, x0:x1 + 2 * r]                # 左上角对应原图 (x0 − r, y0 − r)
    tpl = core[y0:y1, x0:x1].astype(np.float32)
    ws = cv2.resize(win, (max(1, win.shape[1] // k), max(1, win.shape[0] // k)), interpolation=cv2.INTER_AREA)
    ts = cv2.resize(tpl, (max(1, tpl.shape[1] // k), max(1, tpl.shape[0] // k)), interpolation=cv2.INTER_AREA)
    res = cv2.matchTemplate(ws, ts, cv2.TM_CCORR)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return min(1.0, float(mx) / max(float(ts.sum()), 1e-6)), (int(loc[0] * k - r), int(loc[1] * k - r))


def init_point(svc, arm: str, snap_id: str, fp: dict, height: float, ignore: np.ndarray, head_mask: np.ndarray, head_img=None,
               h_up: Optional[float] = None, text=None, convex: bool = False) -> dict:
    """在腕部图像（snap 时的位姿）中选出头部所识别的目标（几何对应）。返回 {"uv": 落在所选掩码内的初始化点, "points": 交给跟踪器的
    提示点, "area", "pred_area", "offset_px", "tried", "prompt"}。

    识别由头部完成（文本优先，见 _head_mask_src）；腕部只按几何关系确认对应，不依赖外观：腕部视角逐渐变为俯视，物体外观与头部
    斜视差别大（2026-11-13 口香糖瓶：头部看到侧面、腕部看到瓶盖，颜色相似度 0.20），文本提示也会失效。
      必含区 C：头部掩码两平面交集（实际形状的占地，_core_region）的直柱体（桌面到 min(height, INIT_CORE_H)）投影到腕部图像——一定属于物体的
               部分；交集异常时退回占地估计 fp 的外接矩形。
      可能区 O：头部掩码的视锥在桌面到 h_up 之间的部分投影到腕部图像——物体不会超出（_outer_region）。
    候选掩码 M 须在 ±INIT_DIST_MAX px 的配准平移 s 下覆盖 C 的至少 INIT_COVER_MIN（只分到物体局部的掩码不合格，
    2026-11-13 橙子：点提示分到叶子，面积只有预测的 0.47），且 M 至少 INIT_INSIDE_MIN 落在平移后外扩 INIT_OUTER_PAD 的 O 内
    （桌布图案、相邻物体不合格）。分值 = 覆盖 × 区内比例 + 0.1 × 颜色相似度 − 0.2 × |s| / INIT_DIST_MAX；颜色只参与排序
    （无彩色物体按 1 计）。
    候选：text 的第一个短语做一次文本提示，与预测中心周围 3×3 个点提示在同一请求中完成；有文本候选合格时优先取文本候选，
    否则取点候选。
    证据不足时不选（抛出 InitError，_Init 换下一帧重试），宁可晚一些初始化也不选错：
      · 必含区在图像内、夹爪区域以外的部分不到整个必含区的 INIT_VIS_MIN（目标大部分被夹爪挡住或在图像外）；
      · 配准平移在任一方向达到 INIT_POINT_SHIFT_MAX 的点候选不合格（头部预测偏离实际位置时，相邻物体在搜索边界附近与预测相符）；
        文本候选另有文本提示的依据，不受此限；
      · 除所选候选外，另有一个与之不重叠（_overlap < INIT_SAME）、平移不在边界、也与预测相符的候选（两个不同的东西都与预测相符）：
        所选为点候选时，相符指文本候选覆盖必含区 INIT_COVER_MIN 以上且区内比例不低于 INIT_AMBIG_INSIDE，或点候选合格；所选为文本候选
        时只比较其他文本候选（点候选只有几何依据，与文本候选并存时不构成歧义）。
    convex=True（容器）：候选掩码取凸包后再与 C、O 比较。容器里有物体时，分割只给出容器壁，内容物与底面不在掩码内，覆盖率
    达不到 INIT_COVER_MIN（2026-11-16 篓子装有 7 件物体：文本候选覆盖 0.47，跟踪初始化失败）；容器的占地是凸的，凸包即其轮廓。
    交给跟踪器的提示点与返回的面积、轮廓仍取原掩码（容器壁），提示点不落在内容物上。
    """
    himg = svc.snap_image(snap_id, "head") if head_img is None else head_img
    ref = _appearance(himg, head_mask)
    sat = float(cv2.cvtColor(np.ascontiguousarray(himg[..., :3]), cv2.COLOR_RGB2HSV)[..., 1][np.asarray(head_mask) > 0].mean())
    use_colour = sat >= INIT_SAT_MIN
    wimg = svc.snap_image(snap_id, f"{arm}_wrist")
    cal, n = svc.calib, svc.calib.table_n[arm]
    cam = f"{arm}_wrist"
    pose0 = svc.snaps[snap_id]["poses"][arm]
    ax, c = np.asarray(fp["axis"], float), np.asarray(fp["centre"], float)
    pe = np.cross(n, ax)
    ring = [c + sa * fp["length"] / 2 * ax + sb * fp["width"] / 2 * pe + hh * n
            for hh in (0.0, min(float(height), INIT_CORE_H)) for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    uv = cal.project_wrist(arm, pose0, ring)
    h_img, w_img = ignore.shape[:2]
    # 必含区只计图像内、夹爪区域以外的部分：大件物体在图像边缘被截断时，掩码也只有可见部分
    # 两平面交集在高度估计偏高时为空（2026-11-18 水瓶实际约 18 cm，按 21 cm 求交集为空，退回的外接矩形按全高拉成直柱体，
    # 必含区 12.9 万 px，正确候选只覆盖 0.24）：依次降低高度重求，仍为空时才退回外接矩形
    P = INIT_VIS_PAD
    pm_all = None
    for f_ in INIT_CORE_RETRY:
        pm_all = _core_region(svc, arm, pose0, head_mask, f_ * float(height), (h_img, w_img), top=INIT_CORE_H, pad=P)
        if pm_all is not None:
            break
    if pm_all is None:                                      # 头部两平面交集异常：退回占地估计的外接矩形
        pm_all = np.zeros((h_img + 2 * P, w_img + 2 * P), np.uint8)
        cv2.fillConvexPoly(pm_all, cv2.convexHull(np.rint(uv + P).astype(np.int32).reshape(-1, 1, 2)), 1)
    a_all = float(np.count_nonzero(pm_all))
    pm = (pm_all[P:P + h_img, P:P + w_img] > 0) & ~ignore
    a_pred = float(pm.sum())
    vis = a_pred / max(a_all, 1.0)
    if a_pred < 1.0:
        raise InitError(f"腕部图像 {snap_id} 中目标的预测位置全部在图像外或夹爪区域内",
                        {"ring_uv": uv.tolist(), "pred_area": 0, "visible": 0.0, "tried": []})
    # 证据不足：必含区相当一部分被夹爪遮挡或在图像外时，目标自身的掩码只是局部，剩下的必含区也容易被别的掩码覆盖，几何对应不能区分
    # 目标与背景，不在这一帧初始化（_Init 换下一帧重试；初始化通常发生在转到目标上方的途中，目标随后完整进入视野）。
    # 2026-12-02 20:47 new_4090 遥控器（tv_remote）：初始化帧拍摄时腕部仍在转向目标，遥控器刚进入视野、下半部分在两指指尖之后（可见比例
    # 0.68）；夹爪掩码（rb 上拍摄）与 new_4090 的实际夹爪位置相差数十 px，指尖附近有一部分夹爪不在忽略区内，被指尖挡住的部分仍计入
    # 可见的必含区，遥控器自身的掩码只覆盖 0.44，不合格；桌布花纹在平移 82 px 后覆盖 0.88，被选为目标，跟踪器之后一直跟着花纹。
    # 0.4 s 后遥控器完整可见（可见比例 1.0）。
    # 同日 20:34 遥控器（black_remote_right）情形相同（可见比例 0.48）
    if vis < INIT_VIS_MIN:
        raise InitError(f"腕部图像 {snap_id} 中目标的预测位置只有 {vis:.0%} 可见（其余被夹爪遮挡或在图像外），等目标进入视野",
                        {"ring_uv": uv.tolist(), "pred_area": int(a_pred), "visible": round(vis, 2), "tried": []})
    h_up = 1.25 * float(height) + 0.01 if h_up is None else max(float(h_up), float(height))
    outer = _outer_region(svc, arm, pose0, head_mask, h_up, (h_img, w_img))
    outer_d = cv2.dilate(outer.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * INIT_OUTER_PAD + 1,) * 2))
    ys_p, xs_p = np.nonzero(pm)
    c_pred = np.array([xs_p.mean(), ys_p.mean()])
    cand = []
    for dv in (0, -INIT_STEP, INIT_STEP):
        for du in (0, -INIT_STEP, INIT_STEP):
            p = c_pred + [du, dv]
            if 0 <= p[0] < w_img and 0 <= p[1] < h_img and not ignore[int(p[1]), int(p[0])]:
                cand.append((du, dv, p))
    phrase = (_phrases(text) or [None])[0]
    if hasattr(svc, "segment_each"):                       # 一次请求得到文本与各候选点的掩码（一次图像编码）
        insts = svc.segment_each(snap_id, cam, [[float(p[0]), float(p[1])] for _, _, p in cand], text=phrase) if phrase \
            else svc.segment_each(snap_id, cam, [[float(p[0]), float(p[1])] for _, _, p in cand])
        text_insts = [it for it in insts if it.get("prompt") == "text"]
        groups = [[it] for it in insts if it.get("prompt") != "text"]
    else:
        text_insts = svc.segment(snap_id, cam, phrase, None) if phrase else []
        groups = [svc.segment(snap_id, cam, None, [float(p[0]), float(p[1])]) for _, _, p in cand]
    items = [("text", None, None, None, it) for it in text_insts] + \
            [("point", du, dv, p, it) for (du, dv, p), its in zip(cand, groups) for it in its]
    best, tried, masks, kinds = {}, [], [], []
    for kind, du, dv, p, it in items:
        if it.get("mask") is None:
            continue
        m = (np.asarray(it["mask"]) > 0) & ~ignore
        area = int(m.sum())
        if area < 50:
            continue
        ys, xs = np.nonzero(m)
        cen = np.array([xs.mean(), ys.mean()])
        mc = _convex_fill(m) & ~ignore if convex else m          # 与必含区 / 可能区比较的掩码（容器取凸包）
        cover, (su, sv) = _register(mc, pm, INIT_DIST_MAX)
        shifted = cv2.warpAffine(mc.astype(np.uint8), np.float32([[1, 0, -su], [0, 1, -sv]]), (w_img, h_img))
        inside = float((shifted.astype(bool) & (outer_d > 0)).sum()) / max(int(mc.sum()), 1)
        shift = float(np.hypot(su, sv))
        # 配准平移达到搜索范围的边界：最佳对齐可能在范围之外，覆盖比例不说明该掩码就是目标。2026-12-01 14:09 ~ 14:20 new_4090 灰色眼镜盒
        # 连续 3 次：头部预测偏离实际位置 140 px 以上，眼镜盒的文本候选覆盖 0.01；托盘里的遥控器在平移 (−100, −100)（边界）时覆盖 0.94，
        # 被选为目标；13:53 灰色眼镜盒在平移 (−100, −32) 时选中了托盘的一个格（都是点候选）。点候选在任一方向平移达到 INIT_POINT_SHIFT_MAX
        # 即不合格（far）；文本候选另有文本提示的依据，在边界时仍可选取（12-01 ~ 12-03 的 4 次都是对的），但不作为歧义判断中的另一个相符候选
        edge = max(abs(su), abs(sv)) >= INIT_DIST_MAX
        far = kind == "point" and max(abs(su), abs(sv)) >= INIT_POINT_SHIFT_MAX
        sim = 1.0 - float(cv2.compareHist(ref, _appearance(wimg, m), cv2.HISTCMP_BHATTACHARYYA))
        score = cover * inside + 0.1 * (sim if use_colour else 1.0) - 0.2 * shift / INIT_DIST_MAX
        u, v = (float(p[0]), float(p[1])) if p is not None else (float(cen[0]), float(cen[1]))
        tried.append({"prompt": kind if kind == "point" else f"text:{phrase}", "du": du, "dv": dv, "u": u, "v": v, "area": area,
                      "cover": round(cover, 2), "inside": round(inside, 2), "shift": [su, sv], "edge": edge, "far": far, "colour": round(sim, 2),
                      "score": round(score, 2), "chosen": False})
        masks.append(mc)
        kinds.append(kind)
        if cover >= INIT_COVER_MIN and inside >= INIT_INSIDE_MIN and not far and \
                (kind not in best or score > best[kind][0]):
            best[kind] = (score, m, cen, shift, len(tried) - 1)
    import viz

    pick = best.get("text") or best.get("point")
    rec = {"ring_uv": uv.tolist(), "pred_area": int(a_pred), "visible": round(vis, 2), "tried": tried, "head_sat": round(sat, 1),
           "use_colour": use_colour, "outer_contour": viz.contour(outer)}
    if pick is None:
        raise InitError(f"腕部图像 {snap_id} 中没有与头部预测相符的目标（必含区 {a_pred:.0f} px，候选 {len(tried)} 个均不合格）", rec)
    # 另有一个与所选掩码不重叠、也与头部预测相符的候选：几何对应不能确定哪一个是目标，不在这一帧初始化（相符的含义见文档字符串）。
    # 2026-12-02 new_4090：11:50 遥控器的文本候选（就是它，覆盖 1.0、区内比例 0.62：头部占地估计偏短）与桌布花纹的点候选
    # （区内比例 0.97）并存，选中了花纹；17:26 水瓶的文本候选与 (0, 0) 处的点候选（都是它，区内比例 0.79 / 0.83）与桌布花纹（0.97）并存，
    # 必含区只有 681 px，选中了花纹。两次都没有夹到。所选为文本候选时点候选不算：12-01 ~ 12-03 new_4090 的 205 次文本选取中有 10 次另有
    # 不重叠的点候选也相符（桌布花纹、相邻物体），这些文本选取都是对的。平移在边界的候选不算：同期 9 次文本选取另有一只遥控器的文本候选
    # 在平移约 120 px（边界）时相符，所选的平移约 20 px，选取都是对的
    def _rival(k: int) -> bool:
        t_ = tried[k]
        if k == pick[4] or t_["edge"] or t_["far"] or t_["cover"] < INIT_COVER_MIN:
            return False
        if kinds[k] == "text":
            ok_ = t_["inside"] >= INIT_AMBIG_INSIDE
        else:
            ok_ = kinds[pick[4]] == "point" and t_["inside"] >= INIT_INSIDE_MIN
        return ok_ and _overlap(masks[k], masks[pick[4]]) < INIT_SAME
    rivals = [k for k in range(len(tried)) if _rival(k)]
    if rivals:
        rec["rivals"] = rivals
        raise InitError(f"腕部图像 {snap_id} 中另有 {len(rivals)} 个与所选掩码不重叠的候选也与头部预测相符（{tried[rivals[0]]['prompt']}，"
                        f"覆盖 {tried[rivals[0]]['cover']}、区内 {tried[rivals[0]]['inside']}），不能确定目标", rec)
    tried[pick[4]]["chosen"] = True
    rec["prompt"] = tried[pick[4]]["prompt"]
    m, cen = pick[1], pick[2]
    best = pick
    if not m[int(cen[1]), int(cen[0])]:                    # 中心不在掩码内（凹形物体）：取离中心最近的掩码像素
        ys, xs = np.nonzero(m)
        k = int(np.argmin((xs - cen[0]) ** 2 + (ys - cen[1]) ** 2))
        cen = np.array([xs[k], ys[k]], float)
    # 交给跟踪器的提示点：掩码内靠近中心以及向四个方向偏移 0.3 倍范围处的像素（_mask_points）。
    # 只给一个点时，落在物体表面局部结构上的点会让跟踪器只跟该局部（2026-11-12：橙子的蒂）
    return dict(rec, uv=[float(cen[0]), float(cen[1])], points=_mask_points(m), area=int(m.sum()), offset_px=round(best[3], 1),
                contour=viz.contour(m))


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """两个掩码的交集占较小者面积的比例（一个是另一个的局部时接近 1，互不相交时为 0）。"""
    return float(np.count_nonzero(a & b)) / max(float(min(np.count_nonzero(a), np.count_nonzero(b))), 1.0)


def _convex_fill(m: np.ndarray) -> np.ndarray:
    """掩码像素的凸包（填充）。"""
    pts = cv2.findNonZero(m.astype(np.uint8))
    out = np.zeros(m.shape[:2], np.uint8)
    if pts is not None:
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out > 0


HEAD_TEXT_TOL = 6                  # 头部文本提示：掩码距给定点不超过该距离（px）即认为包含该点
TEXT_NEAR_PX = 120                 # _head_mask_src(near=True)：没有文本实例包含给定点时，距给定点不超过该距离（px，1280×960 头部图像，桌面上约
#                                    8~10 cm）的文本实例视为同一物体被移动后的位置（物体被碰动或被人挪动，plan 的 point 已过时）
TEXT_NEAR_AMBIG_PX = 30            # 同上：次近的实例与最近者的距离相差不足该值时无法区分，不采用（退回点提示）
CAV_ENCLOSED = 0.9                 # 格：负点提示的结果须有该比例以上落在点提示的结果（含外壁的整段收纳盒）之内，才采用


def _wall_uv(svc, point, rim_lo: float) -> Optional[tuple]:
    """格（没有模型的收纳盒中的孔、筒、槽）的外壁点：头部图像中 point 的视线与“距桌面 rim_lo 的水平面”的交点 X，其正下方
    桌面点 X0 在头部图像中的像素 (u, v)（取整）；不在图像内时为 None。rim_lo 为该格沿口高度的下限（plan 的 height_cm 下限）。

    X0 在格的正下方（rim_lo 不高于实际沿口时，X 位于开口以内或其后方），从头部相机看被收纳盒本身挡住：视线在实际沿口高度处
    从开口的前方经过时落在格前方的外壁上。因此含外壁的整段收纳盒的掩码必含该像素，开口的掩码（沿口的投影及透过开口看到的
    内壁、内底）不含。视线从开口内经过时（开口在 X0 前方的长度超过“实际沿口高度 × cot(视线俯角)”；头部相机俯角约 40°~57°，
    沿口 10 cm 时约 6.5~12 cm）开口的掩码也含该像素，判据不能区分。"""
    cal = svc.calib
    arm = gg.ARMS[0]
    X = np.asarray(cal.head_point(arm, [float(point[0]), float(point[1])], float(rim_lo)), float)
    X0 = X - float(cal.height_of(arm, X)) * np.asarray(cal.table_n[arm], float)
    u, v = np.rint(np.asarray(cal.project_head(arm, [X0]), float)[0]).astype(int)
    return (int(u), int(v)) if 0 <= u < 1280 and 0 <= v < 960 else None


def _point_on_other(svc, snap_id: str, u0: int, v0: int, cap: float, others_uv) -> bool:
    """头部图像中 (u0, v0) 处的点提示分割到的普通物体（面积在 (50, cap × 图像面积) 内、包含该点）是否包含 others_uv 中的任一点
    （HEAD_TEXT_TOL 以内）：给定点落在另一件已登记的物体上。"""
    if not others_uv:
        return False
    r = HEAD_TEXT_TOL
    for it in svc.segment(snap_id, "head", None, [float(u0), float(v0)]):
        m = np.asarray(it["mask"]) > 0
        if not 50 < m.sum() < cap * m.size or not m[v0, u0]:
            continue
        if any(m[max(0, ov - r):ov + r + 1, max(0, ou - r):ou + r + 1].any() for ou, ov in others_uv):
            return True
    return False


def _head_mask_src(svc, snap_id: str, point, largest: bool = False, text=None, diag: Optional[dict] = None,
                   rim_lo: Optional[float] = None, near: bool = False, others=()) -> tuple:
    """头部图像中 point 处物体的掩码与其来源（"text:<短语>"、"text_near:<短语>" 或 "point"）。

    文本优先：text 的短语按顺序做文本提示，取包含 point 的实例（多个时取得分最高者；容器只要求外接框包含 point）；
    文本提示给出的是整个物体，不会只分到表面的局部（2026-11-13 橙子：点提示的结果在网页上标成了叶子）。
    各短语都没有合格实例时退回点提示：在 point 及其四周各做一次点提示，取面积最大的掩码：单个点落在物体表面的局部结构
    上时只会分到该局部（2026-11-12：积木的凸点；容器里已有物体时落在内底上的点只分到内底的一小块）。
    面积上限：普通物体不超过图像的 3%，largest=True（容器）不超过 30%（点提示四周取 60 px）。
    near=True（普通物体，pickplace.run 的登记）：各短语都没有包含 point 的实例时，先在 point 附近 TEXT_NEAR_PX 以内找文本实例（不包含
    others 中任一点：那是其他已登记物体），最近且可区分（次近者远出 TEXT_NEAR_AMBIG_PX 以上）的视为同一物体被移动后的位置，来源记为
    "text_near:<短语>"，调用方据此更新 point；没有时照原做法退回点提示。2026-12-01 22:57 new_4090 实机：遥控器在执行中途被人平移约
    6 cm，文本提示在新位置找到它（距原 point 62 px），但因不包含原 point 被弃用；退回的点提示落在桌布上，任务物体被拒绝（resolve_rejected），
    作为障碍物时按容器的规则分到整片桌布（32 万 px），登记为 121 × 48 cm 的障碍物，挡住了旁边纸巾包的全部抓取位。
    point 处的点提示分割到包含 others 中某点的普通物体时（_point_on_other：point 落在另一件已登记的物体上，plan 把两件物体指向了
    同一个实例）不重新定位，照原做法退回点提示，由登记阶段的“同一个实例”核对拦截（只在找到可区分的附近实例时多做这一次点提示）。
    rim_lo：给出时 point 处是没有模型的收纳盒中的一个格（plan 中的 part_of），值为该格沿口高度的下限 m。格的掩码须是开口本身，
    不能是格所在的整段收纳盒（含外壁）。判据：不含外壁点（_wall_uv）。文本实例含外壁点时不采用（改做点提示）；点提示的结果中
    取不含外壁点者中面积最大的；点提示的结果都含外壁点时（例如都分到整段收纳盒），在 point 处另做一次以外壁点为负点的点提示，结果包含 point、
    不含外壁点、且 CAV_ENCLOSED 以上落在点提示的结果之内时采用。仍没有时退回原做法（有含外壁点的文本实例时用它，否则取点提示中
    面积最大者）：开口沿视线方向较长、外壁点透过开口可见时判据不能区分，结果与原做法相同。
    依据：2026-11-19 笔筒（开口约 11.9 × 11.7 cm、沿口 14.2 cm）同一场景 7 次拍摄（会话 20261119_180821 的 s001 ~ s008，
    不含 s004），五个点提示的结果是开口（约 0.8 万 ~ 0.9 万 px，部分带前壁竖槽）或整个左侧塔体（约 2.8 万 ~ 3.3 万 px），
    s001 / s005 两种都有、s008 全是塔体，原做法取面积最大者，3 次选中塔体；塔体都含外壁点，开口都不含；s008 以外壁点为负点
    提示得到开口（0.9 万 px）。只取面积较小者解决不了 s008；实心度不能区分两者（开口带竖槽时 0.81~0.85，塔体 0.85~0.93）。
    2026-11-18 / 19 共 8 个会话中圆筒、长槽、红色格的 84 次选取：83 次与原做法相同（13 次文本实例、68 次点提示、2 次后圆筒的外壁点
    透过开口可见而退回原做法），1 次新旧都没有分割到；笔筒 14 次中原做法 7 次选中塔体，现在都选中开口。
    diag：给出时（影子检查用，不影响结果）清空后写入 {"phrases": [{"phrase", "n": 实例数, "area_out": 面积超出范围的个数,
    "miss": 不包含 point 的个数, "nearest_px": 其中离 point 最近的距离, "nearest_uv": 该实例的中心, "wall": 包含 point 但含外壁点
    的个数（格）}]}；格另写 "cavity": {"wall_uv": 外壁点, "areas": 各点提示结果的面积, "walled": 是否含外壁点,
    "neg_area": 负点提示结果的面积（没有做时为 None）, "how": "point" / "point_neg" / "fallback"（都含外壁点，退回原做法）,
    "area": 采用的面积}。"""
    u0, v0 = int(round(point[0])), int(round(point[1]))
    step, cap = (60, 0.30) if largest else (12, 0.03)       # 普通物体：四周 12 px，面积不超过图像的 3%，且须包含给定点
    wall = None if rim_lo is None else _wall_uv(svc, point, rim_lo)

    def walled(m) -> bool:                                  # 掩码含外壁点（格）
        return wall is not None and wall[1] < m.shape[0] and wall[0] < m.shape[1] and bool(m[wall[1], wall[0]])

    if diag is not None:
        diag.clear()
        diag["phrases"] = []
    walled_text = None                                      # 格：含外壁点的文本实例（第一个有这类实例的短语中得分最高者），退回原做法时采用
    near_ok = bool(near and not largest and wall is None)
    others_uv = [(int(round(o_[0])), int(round(o_[1]))) for o_ in (others or ())]
    near_cands: list = []                                   # (距 point 的距离 px, 掩码, 短语)：不包含 point、也不包含 others 的文本实例
    for ph in _phrases(text):
        found = None
        rec = {"phrase": ph, "n": 0, "area_out": 0, "miss": 0, "nearest_px": None, "nearest_uv": None, "wall": 0}
        for it in svc.segment(snap_id, "head", ph, None):
            m = np.asarray(it["mask"]) > 0
            rec["n"] += 1
            if not 50 < m.sum() < cap * m.size:
                rec["area_out"] += 1
                continue
            r = HEAD_TEXT_TOL
            hit = bool(m[max(0, v0 - r):v0 + r + 1, max(0, u0 - r):u0 + r + 1].any())
            if not hit and largest:
                ys, xs = np.nonzero(m)
                hit = bool(xs.min() <= u0 <= xs.max() and ys.min() <= v0 <= ys.max())
            if not hit and (diag is not None or near_ok):   # 不包含 point 的实例：记录离 point 最近者的距离与中心
                ys, xs = np.nonzero(m)
                d = float(np.sqrt(((xs - u0) ** 2 + (ys - v0) ** 2).min()))
                if diag is not None:
                    rec["miss"] += 1
                    if rec["nearest_px"] is None or d < rec["nearest_px"]:
                        rec["nearest_px"], rec["nearest_uv"] = round(d, 1), [round(float(xs.mean()), 1), round(float(ys.mean()), 1)]
                if near_ok and d <= TEXT_NEAR_PX and not any(
                        m[max(0, ov - r):ov + r + 1, max(0, ou - r):ou + r + 1].any() for ou, ov in others_uv):
                    near_cands.append((d, m, ph))
            score = float(it.get("score") or 0.0)
            if hit and walled(m):                           # 格：实例含外壁点（可能是整段收纳盒），先不采用
                rec["wall"] += 1
                if walled_text is None or (walled_text[2] == ph and score > walled_text[0]):
                    walled_text = (score, m, ph)
                continue
            if hit and (found is None or score > found[0]):
                found = (score, m)
        if diag is not None:
            diag["phrases"].append(rec)
        if found is not None:
            return found[1], f"text:{ph}"
    if near_cands:                                          # 没有实例包含 point：point 附近、可区分的最近实例（物体被移动）
        near_cands.sort(key=lambda x: x[0])
        d0, m0, ph0 = near_cands[0]
        rivals = [x for x in near_cands[1:] if x[0] - d0 < TEXT_NEAR_AMBIG_PX and float((x[1] & m0).sum()) < 0.5 * float(x[1].sum())]
        if diag is not None:
            ys, xs = np.nonzero(m0)
            diag["near"] = {"phrase": ph0, "dist_px": round(d0, 1), "uv": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
                            "ambiguous": bool(rivals)}
        on_other = rivals or _point_on_other(svc, snap_id, u0, v0, cap, others_uv)
        if diag is not None:
            diag["near"]["on_other"] = bool(on_other and not rivals)
        if not on_other:
            return m0, f"text_near:{ph0}"
    pts = [[float(point[0] + du), float(point[1] + dv)] for du, dv in ((0, 0), (step, 0), (-step, 0), (0, step), (0, -step))]
    cands = []
    for p in pts:
        for it in svc.segment(snap_id, "head", None, p):
            m = np.asarray(it["mask"]) > 0
            if not 50 < m.sum() < cap * m.size:
                continue
            if not largest and not m[v0, u0]:
                continue
            cands.append(m)
    if wall is None:
        if not cands:
            raise RuntimeError(f"头部图像 {snap_id} 的 point {list(point)} 处没有分割到物体")
        return max(cands, key=lambda m: int(m.sum())), "point"
    ok, how, neg_area = [m for m in cands if not walled(m)], "point", None
    if not ok and cands:                                    # 都含外壁点：以外壁点为负点，在 point 处再提示一次
        big = max(cands, key=lambda m: int(m.sum()))
        for it in svc.segment(snap_id, "head", None, [float(u0), float(v0)], neg=[[float(wall[0]), float(wall[1])]]):
            m = np.asarray(it["mask"]) > 0
            neg_area = int(m.sum())
            if 50 < m.sum() < cap * m.size and m[v0, u0] and not walled(m) and float((m & big).sum()) >= CAV_ENCLOSED * float(m.sum()):
                ok.append(m)
        how = "point_neg" if ok else "fallback"
    if ok:
        best, src_ = max(ok, key=lambda m: int(m.sum())), "point"
    elif walled_text is not None:                           # 判据不能区分：按原做法用文本实例
        best, src_, how = walled_text[1], f"text:{walled_text[2]}", "fallback"
    elif cands:                                             # 判据不能区分：按原做法取点提示中面积最大者
        best, src_, how = max(cands, key=lambda m: int(m.sum())), "point", "fallback"
    else:
        raise RuntimeError(f"头部图像 {snap_id} 的 point {list(point)} 处没有分割到物体")
    if diag is not None:
        diag["cavity"] = {"wall_uv": list(wall), "areas": [int(m.sum()) for m in cands], "walled": [walled(m) for m in cands],
                          "neg_area": neg_area, "how": how, "area": int(best.sum())}
    return best, src_


RELOC_IOU_SAME = 0.9               # 重新拍摄的头部掩码与原掩码的重合度不低于该值：物体没有动，沿用原来的目标描述
RELOC_IOU_MOVED = 0.5              # 重合度低于该值：物体被移动（碰倒、推开），模型给的高度范围描述的是原来的摆放姿态，不再使用
RELOC_PT_STEP = 12                 # 点提示回退：中心一点的结果与原掩码重合不足时，在中心四周该距离 px 处补做点提示（与 _head_mask_src 的普通物体相同）
RELOC_PAD = 40                     # 搜索被移动物体的范围：原掩码中心周围“外接框对角线 + 该值”px（倒下的物体中心移动约半个高度）


RELOC_INSIDE = 0.8                 # 候选掩码落在容器掩码凸包内的比例不低于该值时视为容器里的物体，不作为候选


def relocate_mask(svc, snap_id: str, old_mask: np.ndarray, text=None, exclude=(), inside=None) -> tuple:
    """在新的头部图像 snap_id 中找回原掩码 old_mask 对应的物体，返回 (新掩码, 来源, 与原掩码的重合度)；找不到时新掩码为 None。

    候选：text 各短语的文本提示实例（面积限制与 _head_mask_src 相同），没有文本或没有候选时在原掩码中心做点提示。
    与 exclude 中的掩码（其他物体已找回的掩码）重合度不低于 RELOC_IOU_MOVED 的候选、以及落在容器掩码 inside 的凸包内
    （RELOC_INSIDE，已放进容器的物体）的候选不用。取与原掩码重合度最高者；都不重合时取中心离原掩码中心最近、且距离
    不超过“原掩码外接框对角线 + RELOC_PAD”者（倒下的物体整体离开原位置）。"""
    old = np.asarray(old_mask) > 0
    ys, xs = np.nonzero(old)
    c0 = np.array([xs.mean(), ys.mean()])
    reach = RELOC_PAD + float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
    iou = lambda a, b: float((a & b).sum()) / max(float((a | b).sum()), 1.0)  # noqa: E731
    cap = 0.03 * old.size
    box = None if inside is None else _convex_fill(np.asarray(inside) > 0) > 0

    def keep(cs):
        return [(m, s) for m, s in cs if all(iou(m, np.asarray(x) > 0) < RELOC_IOU_MOVED for x in exclude)
                and (box is None or float((m & box).sum()) < RELOC_INSIDE * float(m.sum()))]

    text_c = []
    for ph in _phrases(text):
        for it in svc.segment(snap_id, "head", ph, None):
            m = np.asarray(it["mask"]) > 0
            if 50 < m.sum() < cap:
                text_c.append((m, f"text:{ph}"))
    cands = keep(text_c)
    if not cands or max(iou(m, old) for m, _ in cands) <= 0.0:
        # 文本没有候选，或候选都在别处（同类的其他物体、已被排除）：在原掩码中心补做点提示。有文本候选时，点提示的结果须与原掩码
        # 重合 RELOC_IOU_MOVED 以上（物体没动）才采用，避免物体被挪走后把原位置上的别的东西当成它。2026-11-17 芒果：“mango” 没有
        # 结果、“orange fruit” 返回的是旁边的橘子（被排除），此前不做点提示，芒果被判为找不到、没有去抓
        u, v = int(round(c0[0])), int(round(c0[1]))
        if not old[v, u]:                                   # 中心不在掩码上（弯曲物体）：取掩码上离中心最近的点
            k = int(np.argmin((xs - c0[0]) ** 2 + (ys - c0[1]) ** 2))
            u, v = int(xs[k]), int(ys[k])
        def at(u_: int, v_: int) -> list:
            return keep([(m_, "point") for m_ in (np.asarray(it["mask"]) > 0 for it in svc.segment(snap_id, "head", None, [float(u_), float(v_)]))
                         if 50 < m_.sum() < cap])

        pt_c = at(u, v)
        if not pt_c or max(iou(m, old) for m, _ in pt_c) < RELOC_IOU_MOVED:
            # 中心一点分到的只是表面的局部（或没有结果）：在原掩码上中心四周再取四点（间距与 _head_mask_src 的点提示相同），候选合并后
            # 仍按与原掩码的重合度选取。2026-11-25 浅蓝眼镜盒：掩码中心正落在盒面中央的扣件上，点提示只返回扣件（约 360 px，整盒约
            # 9800 px）；有文本候选时扣件因重合度不足被丢弃、物体判为找不到（两次），没有文本候选时扣件被采用、物体判为被移动，
            # 目标按扣件重建，腕部跟踪初始化失败
            h_, w_ = old.shape
            for du, dv in ((RELOC_PT_STEP, 0), (-RELOC_PT_STEP, 0), (0, RELOC_PT_STEP), (0, -RELOC_PT_STEP)):
                u2, v2 = u + du, v + dv
                if 0 <= u2 < w_ and 0 <= v2 < h_ and old[v2, u2]:
                    pt_c += at(u2, v2)
        if text_c:
            pt_c = [(m, s) for m, s in pt_c if iou(m, old) >= RELOC_IOU_MOVED]
        cands += pt_c
    if not cands:
        return None, None, 0.0
    m, s = max(cands, key=lambda x: iou(x[0], old))
    if iou(m, old) > 0.0:
        return m, s, iou(m, old)
    dist = [float(np.hypot(*(np.argwhere(m_).mean(axis=0)[::-1] - c0))) for m_, _ in cands]
    k = int(np.argmin(dist))
    if dist[k] > reach:
        return None, None, 0.0
    return cands[k][0], cands[k][1], 0.0


PLACED_SAME = 0.5                  # 两个头部掩码的重合度不低于该值：同一个物体在同一位置
PLACED_AREA = (1.0 / 3.0, 3.0)     # 桌面上新出现的同短语实例与原掩码的面积比范围（物体离开原位置后远近与朝向变化）


def placed_states(svc, snap0: str, snap1: str, items: list, known=(), inside=None, unsettled=()) -> dict:
    """任务结束后检查被记为“已放进容器”的物体是否仍在容器外的桌面上。snap0 / snap1：任务开始与结束时的头部图像（两臂都在 home）。

    items：[{"name", "mask": 抓取前最后一次的头部掩码, "prompt": 登记时成功的提示（_head_mask_src 的来源："text:<短语>" 或 "point"）,
    "all_done": 使用同一短语的物体是否都已记为放入}]。known：全部已登记物体最后一次的头部掩码。inside：各容器头部掩码之并。
    unsettled：没有完成的物体名称（没有夹到、规划失败、重新拍摄时丢失或被移动）。它们现在的位置不一定是登记的掩码，外观也可能被
    另一件的短语匹配（同为遥控器）：有这类物体时依据 ② 不使用，新出现的实例不归给任何一件（保持 "inside" / "unseen"，说明中写明）。
    2026-11-19 细长黑遥控器（未完成，重新拍摄时丢失）被移到别处，结束时按电视遥控器的短语 "tv remote control" 在桌面上找到它，
    把已立在格 4 里的电视遥控器判为 outside。
    返回 {名称: (状态, 说明)}：
      "outside"  在容器外看到它。两种依据：① 原位置上仍有与原掩码重合（≥ PLACED_SAME）的实例（没有被搬走）；② 桌面上新出现一个
                 同短语的实例：不在容器内、不与任何已登记物体的掩码重合、任务开始时该处没有同短语的实例、面积为原掩码的 PLACED_AREA
                 倍以内（放入后弹出或滚落）。② 只在 all_done 时使用：还有同短语的物体留在桌面上时，无法区分新出现的实例是哪一件；
                 一个新实例只归给一件物体。
      "inside"   容器掩码的凸包内看到同短语的实例（整体或下沿在凸包内，见 in_box）。
      "unseen"   两处都没有看到（被容器壁或其他物体挡住，或分割没有检出），不作判断。
    只有 "outside" 表示放置失败。点提示登记的物体只按依据 ① 判断。"""
    iou = lambda a, b: float((a & b).sum()) / max(float((a | b).sum()), 1.0)  # noqa: E731
    hull_ = None if inside is None else _convex_fill(np.asarray(inside) > 0) > 0
    known = [np.asarray(x) > 0 for x in known]
    cache: dict = {}

    def insts(sid, text=None, point=None):
        key = (sid, text, None if point is None else tuple(point))
        if key not in cache:
            ms = [np.asarray(it["mask"]) > 0 for it in svc.segment(sid, "head", text, point)]
            cache[key] = [m for m in ms if 50 < m.sum() < 0.03 * m.size]
        return cache[key]

    def in_box(m):
        """m 在容器内：掩码的 RELOC_INSIDE 以上落在容器轮廓的凸包内，或掩码下沿（每列最低的像素：物体与支撑面或容器沿口相接处，
        离头部相机最近）的 RELOC_INSIDE 以上落在其内。高出沿口的物体（2026-11-18 水瓶在托盘圆格里，高出沿口约 6 cm）在斜视的
        头部图像中上半部投影到容器轮廓之外，只按整体比例会判为“在容器外的桌面上”。紧贴容器后方的物体下沿被容器挡住，也会判为在内。"""
        if hull_ is None:
            return False
        if float((m & hull_).sum()) >= RELOC_INSIDE * float(m.sum()):
            return True
        ys, xs = np.nonzero(m)
        if not len(xs):
            return False
        bottom = np.full(m.shape[1], -1)
        np.maximum.at(bottom, xs, ys)
        cols = np.nonzero(bottom >= 0)[0]
        return float(hull_[bottom[cols], cols].mean()) >= RELOC_INSIDE

    out, used = {}, []
    for it in items:
        old = np.asarray(it["mask"]) > 0
        prompt = it.get("prompt") or "point"
        if not prompt.startswith("text:"):
            ys, xs = np.nonzero(old)
            k = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
            now = [m for m in insts(snap1, None, [float(xs[k]), float(ys[k])]) if not in_box(m)]
            same = any(iou(m, old) >= PLACED_SAME for m in now)
            out[it["name"]] = ("outside", "原位置上仍有与抓取前重合的物体") if same else ("unseen", "点提示登记，只检查了原位置")
            continue
        ph = prompt[5:]
        now = insts(snap1, ph)
        free = [m for m in now if not in_box(m)]
        if any(iou(m, old) >= PLACED_SAME for m in free):
            out[it["name"]] = ("outside", "原位置上仍有与抓取前重合的物体")
            continue
        state = ("inside", f"容器内看到 {ph!r}") if any(in_box(m) for m in now) else ("unseen", f"容器内外都没有看到 {ph!r}")
        if it.get("all_done"):
            before = insts(snap0, ph)
            for m in free:
                ratio = float(m.sum()) / max(float(old.sum()), 1.0)
                if any(m is u for u in used) or not PLACED_AREA[0] <= ratio <= PLACED_AREA[1]:
                    continue
                if any(iou(m, x) >= PLACED_SAME for x in known) or any(iou(m, b) >= PLACED_SAME for b in before):
                    continue
                used.append(m)
                v, u = np.argwhere(m).mean(axis=0)
                if unsettled:
                    state = (state[0], f"{state[1]}；容器外的桌面上新出现一个 {ph!r} 实例（头部图像像素约 [{u:.0f}, {v:.0f}]），但还有没有完成的"
                                       f"物体 {list(unsettled)}（位置可能已变化，外观可能与同一提示相符），不归给本件")
                else:
                    state = ("outside", f"容器外的桌面上新出现一个 {ph!r} 实例，头部图像像素约 [{u:.0f}, {v:.0f}]")
                break
        out[it["name"]] = state
    return out


RELEASED_GRIP_MAX = 0.3            # 实例与夹爪遮挡区域重合的比例超过该值时不计（夹爪本身，或仍夹在两指之间的物体）
RELEASED_MIN_PX = 200              # 腕部图像中物体实例的最小面积 px


def released_into(svc, snap_id: str, arm: str, phrases, box_phrases) -> tuple:
    """松开后该臂腕部图像（snap_id：松开约 pickplace.RELEASE_SNAP_S 后的拍摄，机械臂仍在容器上方）中是否看到物体落在容器内。

    phrases：物体的分割短语（依次尝试）；box_phrases：容器的分割短语（取第一个有实例的短语，其全部实例之并）。
    判据：某个物体实例的 RELOC_INSIDE 以上落在容器掩码的凸包内，面积不小于 RELEASED_MIN_PX，与夹爪遮挡区域（gripper_ignore，两指
    全部间距之并）的重合不超过 RELEASED_GRIP_MAX。返回 (是否看到, 说明)；没有看到时不作判断（调用方保持 "unseen"）。
    只看物体是否落进容器，不判断它此后是否留在其中：结束时在容器外的桌面上看到它的判断（placed_states 的 "outside"）优先。"""
    cam = f"{arm}_wrist"
    phrases, box_phrases = _phrases(phrases), _phrases(box_phrases)
    if not phrases or not box_phrases:
        return False, "物体或容器没有分割短语，不按腕部图像判断"
    box = None
    for ph in box_phrases:
        ms = [np.asarray(it["mask"]) > 0 for it in svc.segment(snap_id, cam, ph)]
        if ms:
            box = np.logical_or.reduce(ms)
            break
    if box is None:
        return False, f"松开后的腕部图像（{snap_id}）中没有分割到容器 {box_phrases}"
    hull_ = _convex_fill(box) > 0
    try:
        ign = gripper_ignore(svc, arm, 0.0, 1.0)
    except Exception:  # noqa: BLE001  没有夹爪掩码：不排除夹爪区域
        ign = None
    for ph in phrases:
        for it in svc.segment(snap_id, cam, ph):
            m = np.asarray(it["mask"]) > 0
            a = float(m.sum())
            if a < RELEASED_MIN_PX:
                continue
            if ign is not None and ign.shape == m.shape and float((m & ign).sum()) > RELEASED_GRIP_MAX * a:
                continue
            if float((m & hull_).sum()) >= RELOC_INSIDE * a:
                return True, f"松开后的腕部图像（{snap_id}）中在容器内看到 {ph!r}"
    return False, f"松开后的腕部图像（{snap_id}）中容器内没有看到 {phrases}"


def make_target(svc, arm: str, snap_id: str, point, height_cm=None, largest: bool = False, head_mask=None, text=None,
                head_prompt: Optional[str] = None, part_mask=None, part_name: Optional[str] = None) -> dict:
    """由头部图像上的一个点得到目标的描述（该臂基座系）：头部掩码、占地估计、高度初值 h0、高度上界 h_up、半径。

    text：分割用的英文短语（字符串或按顺序尝试的列表），头部掩码文本优先、退回点提示（_head_mask_src）；腕部跟踪初始化
    使用头部成功的短语（头部退回点提示时用第一个短语）。head_mask 由调用方给出时，head_prompt 为其来源。
    part_mask / part_name：模型指定的抓取部位的头部掩码（part_mask_src）与名称；给出时结果的 "part" 为部位相对物体沿长边方向的
    位置（part_offset），接近时瞄准该部位（aim_foot）并限制末段修正选点的范围（approach.run）。部位中点超出头部粗略占地范围时不采用
    （"part" 为 None，"part_why" 为原因，见下方）。"""
    cal = svc.calib
    if head_mask is None:
        mask, head_prompt = _head_mask_src(svc, snap_id, point, largest, text)
    else:
        mask = head_mask
    phrases = _phrases(text)
    wrist_text = head_prompt[5:] if head_prompt and head_prompt.startswith("text:") else (phrases[0] if phrases else None)
    hf = height_fields(cal, arm, mask, height_cm)
    part, part_why = None, None
    if part_mask is not None:
        part = part_offset(cal, arm, mask, part_mask, hf["fp"]["axis"], 0.5 * hf["h0"])
        L = float(hf["fp"]["length"])
        if part is not None and abs(float(part["off"])) > 0.5 * L:
            # part_offset 把两个掩码投影到高度 h0 / 2 的平面，只对部位在该高度附近的物体（平放的螺丝刀、杯子的把手）成立。部位是物体的一部分，
            # 其中点须落在占地范围内；超出时部位不在该高度，偏移主要是部位的实际高度与 h0 / 2 之差沿视线方向的放大（下述水瓶处每 1 cm 高度差
            # 约 2 cm），头部图像无法确定其水平位置，不采用，按物体占地中心接近。2026-12-01 直立透明水瓶（高 17.7 cm）按 grasp_part "cap" 求得偏移 −10.3 / −11.7 /
            # −10.1 cm（占地长 7.6 ~ 7.8 cm），瞄准点都落在瓶子远离头部相机一侧 10 cm 外（机器人的左前方）：三次顶部下抓的跟踪都没有跟上，
            # 侧向抓取按该点规划预抓取位后闭环修正，横向移动时夹爪扫过瓶身，把瓶子推开 10 cm，未夹到
            part_why = (f"头部图像中抓取部位相对物体中点的偏移 {abs(float(part['off'])) * 100:.1f} cm 超出占地范围（长 {L * 100:.1f} cm）："
                        f"部位不在高度 {50.0 * float(hf['h0']):.1f} cm 附近（例如直立物体顶部的瓶盖），按物体中心接近")
            part = None
        if part is not None:
            part["name"] = part_name
    return {"head_mask": mask, "head_snap": snap_id, **hf, "text": phrases, "head_prompt": head_prompt or "point", "wrist_text": wrist_text,
            "part": part, "part_why": part_why,
            # 该处机械臂实际接触桌面的高度高出标定桌面的距离（grasp_geom.Calib.table_lift，没有实测时为 0）：抓取位的指尖高度按它抬高
            "table_lift": float(getattr(cal, "table_lift", lambda *a_: 0.0)(arm, hf["foot"]))}


def height_fields(cal, arm: str, mask, height_cm=None) -> dict:
    """目标描述中由高度范围决定的各项（make_target；pickplace.run 按影子检查测得的高度修正时重求）：头部掩码沿视线方向腐蚀高度初值后的
    占地 fp、高度初值 h0（height_cm 的中值；没有时为几何估计）、高度上界 h_up / h_obs、垂足 foot、半径 radius、模型的高度范围 vlm（m）。
    height_cm：[下限, 上限] cm 或 None。"""
    n = cal.table_n[arm]
    h0 = None if height_cm is None else 0.005 * (float(height_cm[0]) + float(height_cm[1]))
    fp = hl.footprint_from_mask(cal, arm, mask, h0)
    h0 = float(fp["height_est"]) if h0 is None else h0
    h_up = float(fp["height_geom"]) if height_cm is None else min(float(fp["height_geom"]), 0.0125 * float(height_cm[1]) + 0.01)
    c = np.asarray(fp["centre"], float)
    # h_obs：作为其他物体的障碍物时的高度上界（模型上限 + 1 cm；没有模型范围时取几何上界）。h_up 另含 1.25 倍放大，只用于目标自身
    h_obs = float(fp["height_geom"]) if height_cm is None else min(float(fp["height_geom"]), 0.01 * float(height_cm[1]) + TOP_MARGIN)
    vlm = None if height_cm is None else (0.01 * float(height_cm[0]), 0.01 * float(height_cm[1]))
    return {"fp": {k: fp[k] for k in ("centre", "length", "width", "axis", "widened")}, "h0": h0, "h_up": max(h_up, h0), "h_obs": max(h_obs, h0),
            "foot": c - cal.height_of(arm, c) * n, "radius": 0.5 * float(fp["length"]), "vlm": vlm}


def coarse_estimate(t: dict) -> dict:
    """目标 t（make_target 的返回值）按粗定位写成的立方体估计：规划接近路径、选臂预检用，字段与 run() 的估计相同。
    t["skip_poses"]（clear 在没有夹到之后重试时给出）与 t["grip_pref"]（优先尝试的抓取点偏移，立起插入深格时由 pickplace.run 给出）
    随之传给 poses.plan_approach。t["release_cost"] 与 t["pose_pref"]（pickplace.run 给出：释放位可达性的附加代价、预先求得的可行抓取姿态）
    同样随之传给 poses._top_options，只改变顶部下抓候选的排序。"""
    fp = t["fp"]
    return {"centre": np.asarray(t["foot"], float), "axis": np.asarray(fp["axis"], float), "length": float(fp["length"]),
            "width": float(fp["width"]), "height": float(t["h0"]), "height_top": float(t["h0"]), "height_upper": float(t["h_up"]),
            "vlm": t.get("vlm"), "skip_poses": t.get("skip_poses"), "grip_pref": t.get("grip_pref"),
            "release_cost": t.get("release_cost"), "pose_pref": t.get("pose_pref"),
            "top_seen": t.get("top_meas"),      # 影子检查测得的高度：只用于抬高抓取位的上限（poses.seen_top）
            **grip_flags(t)}


def grip_flags(t: dict) -> dict:
    """目标 t 上与夹持方式有关的标记（规划用的估计随之携带）：soft 软物体、pinch 捏取、pinch_w 捏取的张开宽度 m（见 poses.open_width）。"""
    return {k: t[k] for k in ("soft", "pinch", "pinch_w") if t.get(k) is not None}


def _visible(svc, arm: str, pose6, t: dict, ignore: np.ndarray) -> bool:
    """目标的预测位置在该位姿的腕部图像内（留 60 px 边距）、不在夹爪区域、深度与预测面积合理。"""
    cal, n = svc.calib, svc.calib.table_n[arm]
    p = t["foot"] + 0.5 * t["h0"] * n
    if float((np.linalg.inv(cal.wrist_cam_T(arm, pose6)) @ np.append(p, 1.0))[2]) < 0.12:
        return False
    uv = cal.project_wrist(arm, pose6, [p])[0]
    h, w = ignore.shape[:2]
    return bool(60 <= uv[0] < w - 60 and 60 <= uv[1] < h - 60 and not ignore[int(uv[1]), int(uv[0])])


def _frame_snap(svc, arm: str, img: np.ndarray, pose6, ts: float) -> str:
    """把运动中取得的一帧腕部图像登记为 snap（init_point、segment 按 snap_id 读取图像与位姿）。"""
    cam = f"{arm}_wrist"
    svc._mseq = getattr(svc, "_mseq", 0) + 1
    sid = f"m{svc._mseq:04d}"
    raw = Path(svc.out) / "snaps" / f"{sid}_{cam}.jpg"
    raw.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(raw), cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    svc.snaps[sid] = {"images": {cam: img}, "files": {cam: {"raw": str(raw), "size": [img.shape[1], img.shape[0]], "timestamp": ts}},
                      "poses": {arm: np.asarray(pose6, float)}, "grippers": {arm: svc._width(arm)}}
    return sid


def _latest_frame(svc, cam: str, after_ts: float):
    """最新一帧腕部图像；没有比 after_ts 更新的帧或图像暂时过期时返回 None。"""
    from robot_utils import CameraName

    try:
        f = svc.robot.get_image(CameraName(cam))
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ != "CameraTimeoutError":
            raise
        return None
    return f if f.timestamp > after_ts else None


def _mask_points(m: np.ndarray) -> list:
    """掩码内靠近中心以及向四个方向偏移 0.3 倍范围处的 5 个像素（交给跟踪器的提示点）。"""
    ys, xs = np.nonzero(m)
    wx, wy = 0.3 * (xs.max() - xs.min()), 0.3 * (ys.max() - ys.min())
    cx, cy = float(xs.mean()), float(ys.mean())
    pts = []
    for dx, dy in ((0, 0), (wx, 0), (-wx, 0), (0, wy), (0, -wy)):
        k = int(np.argmin((xs - (cx + dx)) ** 2 + (ys - (cy + dy)) ** 2))
        pts.append([float(xs[k]), float(ys[k])])
    return pts


ROUND_RATIO = 1.3                  # 长边 / 短边小于该值的物体视为近似圆形或方形：垂直于长边的开合方向被相邻物体挡住时，可改用其他方向
SLENDER_RATIO = 2.0                # 长边 / 短边不小于该值的物体视为细长：只沿垂直于长边的方向夹持，不沿长边夹（两指落在两端，端部常是细杆或
                                   # 锥形，且头部占地估计常丢失细的一端而低估长度；2026-11-17 螺丝刀按 4.5 cm 估计后沿长边夹在柄的两端）

TWO_PLANE_RES = 0.001              # 两平面交集的栅格边长 m


def two_plane_region(cal, arm: str, hv, h_top: float, e1, e2, top_fallback: bool = True) -> tuple:
    """腕部掩码外轮廓分别反投影到顶面高度 h_top 与桌面（高度 0）两个水平面，返回两区域交集的栅格 (mask, 原点 lo)，
    栅格边长 TWO_PLANE_RES，坐标为桌面基点 table_p 沿 e1、e2 的分量。

    斜视时轮廓包含物体侧面：投影到顶面平面时侧面落在相机一侧，投影到桌面平面时顶面落在远离相机一侧；直立物体的真实截面
    同时在两区域内，交集去掉了两侧多出的部分。只用顶面平面时中心偏向相机（2026-11-13 口香糖瓶：高 8 cm、估计 9.1 cm，
    中心朝相机方向偏约 14 mm，下探时手指碰倒瓶子）。交集面积小于较小区域的 20% 时（高度估计严重偏差）退回顶面平面的区域；
    top_fallback=False 时不退回，直接返回交集（init_point 的必含区：圆形物体的交集本来就小）。"""
    n = cal.table_n[arm]
    p0 = np.asarray(cal.table_p[arm], float)
    out = hv.outline(120)
    polys = []
    for h in (float(h_top), 0.0):
        q = hv.backproject(out, p0 + h * n, n) - p0
        polys.append(np.column_stack([q @ e1, q @ e2]))
    lo = np.minimum(polys[0].min(0), polys[1].min(0)) - 0.005
    hi = np.maximum(polys[0].max(0), polys[1].max(0)) + 0.005
    size = np.ceil((hi - lo) / TWO_PLANE_RES).astype(int) + 1
    if size.max() > 2000:                                  # 区域异常大：只取顶面平面的区域，降低分辨率
        lo = polys[0].min(0) - 0.005
        size = np.minimum(np.ceil((polys[0].max(0) + 0.005 - lo) / TWO_PLANE_RES).astype(int) + 1, 2000)
        polys = polys[:1]
    masks = []
    for poly in polys:
        m = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillPoly(m, [np.rint((poly - lo) / TWO_PLANE_RES).astype(np.int32).reshape(-1, 1, 2)], 1)
        masks.append(m > 0)
    if len(masks) == 1:
        return masks[0], lo
    inter = masks[0] & masks[1]
    if top_fallback and inter.sum() < 0.2 * min(masks[0].sum(), masks[1].sum()):
        return masks[0], lo
    return inter, lo


def shape_class(est: dict, trusted: bool) -> str:
    """按多视角估计的长宽把物体分为三大类，决定末段修正是否旋转夹爪（不针对具体物体）：
      "compact"    紧凑（圆形、方形）：长边 < ROUND_RATIO × 短边，或两者相差 < 1 cm —— 只平移；
      "elongated"  长条 —— 平移，开合方向与局部长边夹角不足时旋转；
      "unknown"    估计不可信（视角不够分散、估计被判为不合理）—— 只平移。"""
    if not trusted or est.get("implausible"):
        return "unknown"
    length, width = float(est["length"]), float(est["width"])
    return "elongated" if length >= ROUND_RATIO * width and length - width >= 0.01 else "compact"


def grasp_site(mask: np.ndarray, lo, hint=None, radius=None) -> dict:
    """在占地区域（two_plane_region）内选抓取点：离边界最远的点（区域最厚处；接近最大值 90% 的点组成的片中取离区域重心最近的一片的中段），
    夹持宽度取该处内切圆直径，长边方向取该点周围（半径 max(1.5 × 宽度, 3 cm)）区域像素的主方向。
    弯曲物体（香蕉）的外接矩形中心落在弯曲内侧的空白处（2026-11-13：一指夹空），最厚处总在物体上。
    hint（(e1, e2) 分量，与 lo 同一坐标）与 radius（m）：只在以 hint 为圆心、radius 为半径的圆内找最厚处（模型指定了抓取部位，
    见 part_mask_src），并以 hint 代替区域重心作为取最近点的基准；圆内没有区域时忽略。
    返回 {"centre": (e1, e2 分量), "width", "length" / "rect_width"（外接矩形长边 / 短边）, "axis": (e1, e2 分量),
    "rect_centre" / "rect_axis"（外接矩形的中心与长边方向，(e1, e2) 分量）}。"""
    m8 = mask.astype(np.uint8)
    dist = cv2.distanceTransform(m8, cv2.DIST_L2, 5)
    gy, gx = np.nonzero(m8)
    cy, cx = gy.mean(), gx.mean()
    if hint is not None and radius is not None:
        hx, hy = (np.asarray(hint, float) - np.asarray(lo, float)) / TWO_PLANE_RES
        yy, xx = np.ogrid[:dist.shape[0], :dist.shape[1]]
        disc = (xx - hx) ** 2 + (yy - hy) ** 2 <= (float(radius) / TWO_PLANE_RES) ** 2
        if bool((dist[disc] > 0).any()):
            dist, cx, cy = np.where(disc, dist, 0.0), float(hx), float(hy)
    dmax = float(dist.max())
    # 最厚处（接近最大值 90% 的点）可能是分开的几片：取离基准点最近的一片，再取该片内离其重心最近的点。弯曲物体（香蕉）的这一片是
    # 一条弧，重心在弧外，离重心最近的点仍在弧的中段；粗细不均的物体（螺丝刀）的这一片是柄，取到柄的中段，而不是靠近杆的那一端
    # （此前直接取离区域重心最近的点：柄的内端，离柄中点 20~25 mm，一指压在柄的边缘上）
    ridge = (dist >= 0.9 * dmax).astype(np.uint8)
    ys, xs = np.nonzero(ridge)
    k = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
    _, lab = cv2.connectedComponents(ridge, connectivity=8)
    ys, xs = np.nonzero(lab == lab[ys[k], xs[k]])
    k = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
    sx, sy = float(xs[k]), float(ys[k])
    width = 2.0 * dmax * TWO_PLANE_RES
    r_px = max(1.5 * width, 0.03) / TWO_PLANE_RES
    near = (gx - sx) ** 2 + (gy - sy) ** 2 <= r_px ** 2
    pts = np.column_stack([gx[near], gy[near]]).astype(float)
    pts -= pts.mean(0)
    w_, v_ = np.linalg.eigh(pts.T @ pts)
    ax = v_[:, int(np.argmax(w_))]
    (rcx, rcy), (ra, rb), ang = cv2.minAreaRect(np.column_stack([gx, gy]).astype(np.float32))
    t_ = np.radians(ang)
    rax = np.array([np.cos(t_), np.sin(t_)]) if ra >= rb else np.array([-np.sin(t_), np.cos(t_)])   # 外接矩形长边方向（栅格行列即 e1、e2 分量）
    return {"centre": np.asarray(lo, float) + np.array([sx, sy]) * TWO_PLANE_RES, "width": width,
            "length": max(ra, rb) * TWO_PLANE_RES, "rect_width": min(ra, rb) * TWO_PLANE_RES, "axis": ax / np.linalg.norm(ax),
            "rect_centre": np.asarray(lo, float) + np.array([rcx, rcy]) * TWO_PLANE_RES, "rect_axis": rax / np.linalg.norm(rax)}


SITE_EDGE_PAD = 0.01               # 抓取点处的局部截断判据（site_edges）：窗口沿局部长边 ±(FINGER_W / 2 + 该值)、横向 ±(宽 / 2 + 该值) m
SITE_EDGE_BAD = 0.05               # 窗口内紧邻图像边界或夹爪遮挡的轮廓点比例上限（与整体判据 CuboidEstimator.TRUNCATED_MAX 相同）
SITE_LOCAL_R = 0.025               # 整体被截断的帧只在当前瞄准点附近（该半径 m）找抓取点：截断的区域重心不可靠，不重新选点
LOCAL_AXIS_DEG = 10.0              # 抓取点处的局部长边与多视角估计的长边相差不小于该角度时，开合方向的决策按局部长边（grip_axis）


def site_edges(cal, arm: str, hv, h_top: float, e1, e2, site: dict, finger_w: float = FINGER_W, pad: float = SITE_EDGE_PAD) -> dict:
    """抓取点处两侧的边缘是否都被看到（局部截断判据）：外轮廓（hull.View.outline_flags，与 two_plane_region 同样取 120 点）反投影到
    顶面与桌面两个水平面，落在以 site["centre"] 为中心、沿局部长边 site["axis"] ±(finger_w / 2 + pad)、横向 ±(site["width"] / 2 + pad)
    窗口内的点中，紧邻图像边界或夹爪遮挡的比例不超过 SITE_EDGE_BAD，且两侧都有未截断的点时 ok。
    整体判据（occluded_fraction）统计整个外轮廓：长物体、大物体在预抓取位必然有一端出画面或被夹爪本体挡住，整帧都被判为截断，末段测宽与
    对准都不执行（2026-11-23 香蕉 17~20 cm：到位后各帧全部被拒，夹持宽度退回长方体投影 10.4 cm）；两指要夹的那一段只要两侧边缘可见，
    这一帧在抓取点处的宽度与局部长边就是可靠的。返回 {"ok", "bad"（比例）, "sides"（两侧未截断的点数）}。"""
    n = cal.table_n[arm]
    p0 = np.asarray(cal.table_p[arm], float)
    out, bad = hv.outline_flags(120)
    c = np.asarray(site["centre"], float)
    ax = np.asarray(site["axis"], float)
    ax = ax / np.linalg.norm(ax)
    ay = np.array([-ax[1], ax[0]])
    half_l, half_w = 0.5 * float(finger_w) + pad, 0.5 * float(site["width"]) + pad
    n_in, n_bad, sides = 0, 0, [0, 0]
    for h in (float(h_top), 0.0):
        q = hv.backproject(out, p0 + h * n, n) - p0
        uv = np.column_stack([q @ e1, q @ e2]) - c
        s_, t_ = uv @ ax, uv @ ay
        win = (np.abs(s_) <= half_l) & (np.abs(t_) <= half_w)
        n_in += int(win.sum())
        n_bad += int((win & bad).sum())
        good = win & ~bad
        sides[0] += int((good & (t_ > 0)).sum())
        sides[1] += int((good & (t_ < 0)).sum())
    frac = n_bad / max(n_in, 1)
    return {"ok": bool(n_in > 0 and frac <= SITE_EDGE_BAD and min(sides) > 0), "bad": round(float(frac), 3), "sides": sides}


def grip_axis(est_axis, local_axis, n) -> np.ndarray:
    """开合方向的决策（接近途中转向、末段旋转、偏斜角与夹持宽度）所用的长边方向（水平单位向量）：抓取点处的局部长边与多视角估计的长边
    相差不小于 LOCAL_AXIS_DEG 时取局部长边，否则取估计的长边。弯曲物体（香蕉）的估计长边是两端连线，与夹持处的实际方向相差 20~30°，
    按它定开合方向时两指斜跨物体（2026-11-23）；直的物体两者一致，用多视角估计（单帧的局部方向有噪声）。"""
    n = np.asarray(n, float)
    g = np.asarray(est_axis, float) - (np.asarray(est_axis, float) @ n) * n
    g /= np.linalg.norm(g)
    if local_axis is None:
        return g
    lo_ = np.asarray(local_axis, float) - (np.asarray(local_axis, float) @ n) * n
    if float(np.linalg.norm(lo_)) < 1e-9:
        return g
    lo_ /= np.linalg.norm(lo_)
    ang = float(np.degrees(np.arccos(min(1.0, abs(float(g @ lo_))))))
    return lo_ if ang >= LOCAL_AXIS_DEG else g


SIZE_PART_RATIO = 0.6              # 闭环估计的长边不足头部粗略占地长边的该比例时，判为只看到了物体的一部分（透明、反光、被遮挡）：
#                                    pickplace.fit_size 在 slot 事件中给出警告；头部占地细长时长边方向与尺寸改按头部占地（head_axis）
HEAD_AXIS_RATIO = 2.0              # 头部粗略占地的长宽比不小于该值（细长物体）时，其长边方向可作为物体长边方向的依据（head_axis）
HEAD_AXIS_TOL = 30.0               # head_axis 给出方向时，腕部图像中测宽所沿的局部长边与它相差超过该角度（°）判为与头部占地矛盾，不采用该测量。
#                                    完整的闭环估计与头部占地的长边相差不超过 2.5°（2026-12-01 实机 13 次）；弯曲物体的局部长边与整体相差
#                                    20~30°（香蕉）；2026-12-01 两次误测分别相差 56° 与 76°


def head_axis(est: dict, fp: Optional[dict], trusted: bool, n) -> Optional[np.ndarray]:
    """头部粗略占地 fp（make_target 的 "fp"）的长边方向（水平单位向量）：它比闭环估计 est 的长边更可靠时给出，否则为 None。
    条件：头部占地细长（长宽比不小于 HEAD_AXIS_RATIO），且闭环估计不可信（trusted 为 False）或只看到了物体的一部分（长边不足头部占地长边的
    SIZE_PART_RATIO）。此时闭环估计的长边方向、长宽与形状都不可靠，开合方向的旋转、夹持宽度与放置的长边方向都按头部占地（approach 的
    末段检查，pickplace.head_estimate / grasp_params）。
    2026-12-01 实机灰色眼镜盒（161 × 62 × 33 mm，头部占地 14.3 × 5.2 ~ 15.2 × 5.9 cm），9 次尝试闭环估计都不可信：
      13:51 估计 8.2 × 8.1 cm，末段检查按一帧区域的局部长边把夹爪转到开合方向与真实长边只差 34°，再按该帧测宽 9.8 cm，判为放不进夹爪；
      14:09 估计 5.0 × 4.4 cm、长边与真实长边相差 76°，被判为圆形，立起放入时按它求悬挂方向，没有任何释放姿态（允许倾角 0°）；
      14:09 第 3 次末段检查按一帧区域（开合方向与其局部长边只差 10°、跨度 13.2 cm）要求旋转夹爪，旋转不通过，未下探。"""
    if not fp:
        return None
    Lh, Wh = sorted((float(fp["length"]), float(fp["width"])), reverse=True)
    if Lh < HEAD_AXIS_RATIO * max(Wh, 1e-6):
        return None
    if trusted and max(float(est["length"]), float(est["width"])) >= SIZE_PART_RATIO * Lh:
        return None
    n = np.asarray(n, float)
    ax = np.asarray(fp["axis"], float) - (np.asarray(fp["axis"], float) @ n) * n
    return ax / np.linalg.norm(ax)


def axis_gap_deg(a, b, n) -> float:
    """两个方向（不区分正反）在水平面内的夹角 °，范围 [0, 90]。"""
    n = np.asarray(n, float)
    a_ = np.asarray(a, float) - (np.asarray(a, float) @ n) * n
    b_ = np.asarray(b, float) - (np.asarray(b, float) @ n) * n
    c_ = abs(float(a_ @ b_)) / max(float(np.linalg.norm(a_) * np.linalg.norm(b_)), 1e-12)
    return float(np.degrees(np.arccos(min(1.0, c_))))


PART_PAD = 6                       # 部位掩码须落在物体掩码外扩该距离（px）之内
PART_INSIDE = 0.8                  # 部位掩码落在上述范围内的比例不低于该值（排除别处的同名部位，例如篓子的把手）
PART_MAX_FRAC = 0.9                # 部位掩码面积不超过物体的该比例（接近整个物体时说明提示词没有分到部位）
PART_MIN_PX = 30                   # 部位掩码的最小面积 px


def part_mask_src(svc, snap_id: str, obj_mask: np.ndarray, text, part) -> tuple:
    """头部图像中物体 obj_mask 的某个部位（模型在物体清单中给出的 grasp_part：英文名词，或按顺序尝试的多个，例如 ["handle", "grip"]）
    的掩码与来源。

    提示词依次为“<物体短语> <部位>”（text 的各个短语 × 各个部位）与“<部位>”；候选须落在物体掩码内（外扩 PART_PAD，比例不低于
    PART_INSIDE，排除别处的同名部位），面积在 [PART_MIN_PX, PART_MAX_FRAC × 物体面积]（几乎等于整体的结果是没有分到部位），多个时取得分
    最高者。没有合格的结果时返回 (None, None)，调用方退回按占地区域最厚处选抓取点。部位的说法需要备选：2026-11-17 实测（SAM 3.1，头部
    图像 1280 × 960）同一支螺丝刀，摆放 A 下 “screwdriver handle” 分到 59 px 宽的柄（整体 131 px），摆放 B 下它返回整支螺丝刀
    （面积 97%），而 “screwdriver grip” 分到 56 px 宽的柄（整体 122 px）。"""
    obj = np.asarray(obj_mask) > 0
    k = 2 * PART_PAD + 1
    near = cv2.dilate(obj.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    area = float(obj.sum())
    parts = _phrases(part)
    for ph in [f"{p} {q}" for q in parts for p in _phrases(text)] + parts:
        best = None
        for it in svc.segment(snap_id, "head", ph, None):
            m = np.asarray(it["mask"]) > 0
            s = float(m.sum())
            if s < PART_MIN_PX or s > PART_MAX_FRAC * area or float((m & near).sum()) < PART_INSIDE * s:
                continue
            sc = float(it.get("score") or 0.0)
            if best is None or sc > best[0]:
                best = (sc, m)
        if best is not None:
            return best[1], f"text:{ph}"
    return None, None


def part_offset(cal, arm: str, obj_mask: np.ndarray, part_mask: np.ndarray, axis, height: float) -> Optional[dict]:
    """部位相对物体沿长边方向的位置（头部图像，两个掩码的外轮廓投影到桌面上方 height 的平面）：
    {"off": 部位中点相对物体中点沿 axis0 的偏移 m（带符号）, "half": 部位沿长边方向的半长 m, "axis0": 长边方向（水平单位向量，与 off 同号约定）,
    "d_lo" / "d_hi": 部位在 axis0 负 / 正方向一侧距物体端部的距离 m}。
    中点取沿长边方向的范围中点（与多视角估计的长方体中心同一定义，不是面积重心：柄粗杆细时重心偏向柄）；偏移是两个掩码之间的相对量，
    头部与机械臂之间的配准误差在其中相互抵消。d_lo / d_hi 供腕部帧按“离部位较近的那一端”定位部位（approach.part_hint）：粗细不均的
    物体在腕部掩码里细的一端常被分割丢失，物体的中点随之偏移，端部距离不受影响。轮廓为空时返回 None。"""
    n = cal.table_n[arm]
    ax = np.asarray(axis, float)
    ax = ax - (ax @ n) * n
    ax /= np.linalg.norm(ax)
    size = (int(obj_mask.shape[1]), int(obj_mask.shape[0]))

    def proj(mask):
        cs, _ = cv2.findContours((np.asarray(mask) > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return None
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
        c = c[:: max(1, len(c) // 200)]
        return np.array([float(cal.head_point(arm, uv, height, size) @ ax) for uv in c])

    po, pp = proj(obj_mask), proj(part_mask)
    if po is None or pp is None:
        return None
    return {"off": float(0.5 * (pp.min() + pp.max()) - 0.5 * (po.min() + po.max())), "half": float(0.5 * (pp.max() - pp.min())),
            "axis0": ax, "d_lo": float(pp.min() - po.min()), "d_hi": float(po.max() - pp.max())}


def aim_foot(t: dict) -> np.ndarray:
    """规划接近路径时的水平瞄准点：物体占地中心；模型指定了抓取部位（t["part"]，make_target）时再沿长边方向移到该部位的中点。"""
    foot = np.asarray(t["foot"], float)
    p = t.get("part")
    return foot if not p else foot + float(p["off"]) * np.asarray(p["axis0"], float)


def extent_along(e: dict, d, n) -> float:
    """立方体估计 e 的整件外接矩形在水平方向 d 上的投影宽度（|长 × cos| + |宽 × sin|）。平行夹爪从顶部夹持时两指只在指面宽度的条带内
    接触物体，所需的开度见 grip_span；本函数只用于侧向抓取（指面的宽度方向竖直，开合方向上须容纳整件）与按整件占地计算的场合。"""
    d = np.asarray(d, float) - (np.asarray(d, float) @ n) * n
    d /= np.linalg.norm(d)
    ax = np.asarray(e["axis"], float)
    ax = ax - (ax @ n) * n
    ax /= np.linalg.norm(ax)
    return float(abs(e["length"] * (ax @ d)) + abs(e["width"] * (np.cross(n, ax) @ d)))


def elongated(e: dict) -> bool:
    """估计 e 是否有明确的长边：长 ≥ ROUND_RATIO × 宽且两者相差不少于 1 cm（与 shape_class、poses.grip_offsets 的判据相同）。"""
    L, W = float(e["length"]), float(e["width"])
    return L >= ROUND_RATIO * W and L - W >= 0.01


def grip_skew(e: dict, d, n) -> float:
    """开合方向 d 相对“垂直于估计 e 的长边”的方向偏离的角度 rad（带符号，绕桌面法向 n，范围 (−π/2, π/2]）。0 为垂直于长边夹持。"""
    d = np.asarray(d, float) - (np.asarray(d, float) @ n) * n
    ax = np.asarray(e["axis"], float)
    ax = ax - (ax @ n) * n
    p = np.cross(n, ax)                                      # 垂直于长边的水平方向
    a = float(np.arctan2(-float(d @ ax), float(d @ p)))      # d 相对 p 绕 n 逆时针的角度（n × p = −ax；p 与 −p 等价）
    return float((a + 0.5 * np.pi) % np.pi - 0.5 * np.pi)


def grip_span(e: dict, d, n, finger_w: float = FINGER_W) -> float:
    """顶部夹持时物体在两指指面条带内沿开合方向 d 的截面宽度 m：条带以抓取点（按占地中心计）为中心、沿 d 延伸、宽 finger_w（指面宽度，
    夹爪模型 motion.FINGER_W）。占地按估计 e 的长 × 宽矩形计，条带与矩形的交集在 d 上的范围即两指接触物体时的间距：开合方向偏离
    “垂直于长边” φ 时为 宽 / cosφ + finger_w × tanφ，不超过整件外接矩形的投影（extent_along；条带越出物体端部时由交集自动截断）。
    此前开度、放不进夹爪的判据一律按整件外接矩形的投影计：15.5 × 5 cm 的物体偏 15° 时投影 8.8 cm，两指实际只需 5.7 cm。
    抓取点偏离占地中心时条带更靠近端部，交集不大于按中心计的值（本函数偏大，偏于保守）。"""
    d = np.asarray(d, float) - (np.asarray(d, float) @ n) * n
    d /= np.linalg.norm(d)
    ax = np.asarray(e["axis"], float)
    ax = ax - (ax @ n) * n
    ax /= np.linalg.norm(ax)
    ay = np.cross(n, ax)
    v_dir = np.cross(n, d)
    hl_, hw_ = 0.5 * float(e["length"]), 0.5 * float(e["width"])
    poly = [np.array([float(p @ d), float(p @ v_dir)]) for p in (hl_ * ax + hw_ * ay, -hl_ * ax + hw_ * ay, -hl_ * ax - hw_ * ay, hl_ * ax - hw_ * ay)]
    for sg in (1.0, -1.0):                                   # 依次按条带的两条边裁剪（sg × v ≤ finger_w / 2）
        out = []
        for i_, p in enumerate(poly):
            q = poly[(i_ + 1) % len(poly)]
            fp_, fq_ = sg * p[1] - 0.5 * finger_w, sg * q[1] - 0.5 * finger_w
            if fp_ <= 0:
                out.append(p)
            if (fp_ < 0 < fq_) or (fq_ < 0 < fp_):
                out.append(p + (q - p) * (fp_ / (fp_ - fq_)))
        poly = out
        if not poly:
            return 0.0
    u = [float(p[0]) for p in poly]
    return float(max(u) - min(u))
