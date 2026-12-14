"""多视角轮廓体（visual hull）：由若干已标定视角的目标掩码，求支撑面上方目标占据的体素，并给出抓取所需的几何量。

不依赖物体的形状假设。输入为各视角的掩码与相机位姿，输出体素占据栅格 Hull，可查询：
  - 任一高度的水平截面：中心、最小外接矩形的长边 / 短边 / 长边方向；
  - 高度的两个估计：height_upper（上界）与 height_flat（平顶假设下的估计）。

高度估计的固有偏差：相机俯视时，轮廓体在目标上方多出一个楔形区域。对平顶物体，单个视角给出的列高度为
H + (该列到目标远端边缘的水平距离) × tan(俯角)，只在远端边缘处等于真实高度 H。因此
height_upper（所有列高度的最大值）只能作为避障用的上界；height_flat 利用“参考视角从顶面远端边缘开始切削”
这一关系估计 H（见 Hull._flat_height），合成数据上的误差为 0~+10 mm（体素边长 5 mm）。

    from hull import View, carve
    views = [View.head(calib, "left", mask_head), View.wrist(calib, "left", pose6, mask_wrist)]
    h = carve(views, centre=coarse_point, plane_p=calib.table_p["left"], plane_n=calib.table_n["left"])
    d = h.describe()
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

import grasp_geom as gg


@dataclass
class View:
    """一个已标定视角。T_cam_base 把基座系点变换到相机系；mask 为目标掩码（H×W，非零为目标）。

    ignore 为该视角中不参与判定的区域（H×W，非零为忽略），用于腕部图像中夹爪遮挡目标的部分：
    投影落在该区域内的体素视为该视角不可见，不会因为掩码在遮挡处被截断而被删除。
    """

    name: str
    T_cam_base: np.ndarray
    cam: gg.CameraModel
    mask: np.ndarray
    ignore: Optional[np.ndarray] = None

    @classmethod
    def head(cls, calib: gg.Calib, arm: str, mask: np.ndarray) -> "View":
        return cls("head", np.linalg.inv(calib.T_base_head[arm]), calib.cams["head"], mask)

    @classmethod
    def wrist(cls, calib: gg.Calib, arm: str, pose6, mask: np.ndarray, name: Optional[str] = None,
              ignore: Optional[np.ndarray] = None) -> "View":
        return cls(name or f"{arm}_wrist", np.linalg.inv(calib.wrist_cam_T(arm, pose6)), calib.cams[f"{arm}_wrist"],
                   mask, ignore)

    def backproject(self, uv: np.ndarray, plane_p: np.ndarray, plane_n: np.ndarray) -> np.ndarray:
        """像素 (N, 2) → 平面 (plane_p, plane_n) 上的点 (N, 3)，基座系。"""
        h, w = self.mask.shape[:2]
        pts = np.asarray(uv, np.float64).reshape(-1, 1, 2)
        xy = cv2.undistortPoints(pts, self.cam.K_for((w, h)), self.cam.dist).reshape(-1, 2)
        T = np.linalg.inv(self.T_cam_base)
        d = (T[:3, :3] @ np.column_stack([xy, np.ones(len(xy))]).T).T
        o = T[:3, 3]
        t = ((np.asarray(plane_p, float) - o) @ plane_n) / (d @ plane_n)
        return o + t[:, None] * d

    def outline(self, max_pts: int = 240) -> np.ndarray:
        """掩码最大连通域的外轮廓像素 (N, 2)。"""
        cs, _ = cv2.findContours((np.asarray(self.mask) > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            raise ValueError(f"视角 {self.name} 的掩码为空")
        c = max(cs, key=cv2.contourArea).reshape(-1, 2)
        return c[:: max(1, len(c) // max_pts)].astype(np.float64)

    def outline_flags(self, max_pts: int = 240, margin_px: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """外轮廓像素 (N, 2)（同 outline）与各点是否被截断 (N,)：紧邻图像边界或忽略区域（夹爪遮挡）的点不是物体真实的边缘。"""
        out = self.outline(max_pts)
        c = np.rint(out).astype(int)
        h, w = self.mask.shape[:2]
        bad = (c[:, 0] <= margin_px) | (c[:, 1] <= margin_px) | (c[:, 0] >= w - 1 - margin_px) | (c[:, 1] >= h - 1 - margin_px)
        if self.ignore is not None:
            k = 2 * margin_px + 1
            near = cv2.dilate((np.asarray(self.ignore) > 0).astype(np.uint8), np.ones((k, k), np.uint8))
            bad |= near[np.clip(c[:, 1], 0, h - 1), np.clip(c[:, 0], 0, w - 1)] > 0
        return out, bad

    def occluded_fraction(self, margin_px: int = 3) -> float:
        """外轮廓中紧邻忽略区域（夹爪遮挡）或图像边界的比例；比例高时轮廓被截断，由轮廓求出的中心与尺寸不可靠。
        只看抓取点附近是否被截断时用 target.site_edges（局部判据）。"""
        return float(self.outline_flags(margin_px=margin_px)[1].mean())

    def classify(self, P_base: np.ndarray, dilate_px: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """返回 (visible, inside)：visible 为点落在图像范围内，inside 为点落在掩码内。"""
        mask = (np.asarray(self.mask) > 0).astype(np.uint8)
        if dilate_px > 0:
            k = 2 * dilate_px + 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        h, w = mask.shape[:2]
        Pc = (self.T_cam_base[:3, :3] @ P_base.T).T + self.T_cam_base[:3, 3]
        z = Pc[:, 2]
        front = z > 0.02
        # 先用无畸变针孔模型粗筛：有理畸变模型对视场外很远的点会给出折返的像素坐标
        K = self.cam.K_for((w, h))
        zs = np.where(front, z, 1.0)
        u0 = K[0, 0] * Pc[:, 0] / zs + K[0, 2]
        v0 = K[1, 1] * Pc[:, 1] / zs + K[1, 2]
        rough = front & (u0 > -0.15 * w) & (u0 < 1.15 * w) & (v0 > -0.15 * h) & (v0 < 1.15 * h)
        visible = np.zeros(len(P_base), bool)
        inside = np.zeros(len(P_base), bool)
        idx = np.flatnonzero(rough)
        if len(idx):
            uv = np.rint(self.cam.project(Pc[idx], (w, h))).astype(int)
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            if self.ignore is not None:
                ok &= ~(np.asarray(self.ignore)[np.clip(uv[:, 1], 0, h - 1), np.clip(uv[:, 0], 0, w - 1)] > 0)
            visible[idx[ok]] = True
            inside[idx[ok]] = mask[uv[ok, 1], uv[ok, 0]] > 0
        return visible, inside


@dataclass
class Hull:
    """体素占据栅格。occ[i, j, k] 对应点 origin + (i·e1 + j·e2 + k·n)·voxel；k = 0 层的体素中心高于支撑面 voxel/2。"""

    occ: np.ndarray
    origin: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    n: np.ndarray
    voxel: float
    n_views: int
    occ_others: Optional[np.ndarray] = None    # 去掉参考视角（俯角最小者）后的占据栅格，用于高度估计
    ref_dir: Optional[np.ndarray] = None       # 参考视角光轴的水平方向（远离相机），基座系单位向量

    @property
    def empty(self) -> bool:
        return not bool(self.occ.any())

    def point(self, i: float, j: float, k: float) -> np.ndarray:
        return self.origin + (i * self.e1 + j * self.e2 + k * self.n) * self.voxel

    def layer_of(self, height: float) -> int:
        return int(np.clip(np.floor(height / self.voxel), 0, self.occ.shape[2] - 1))

    def column_heights(self) -> np.ndarray:
        """各列最高占据体素的上表面高度（m），空列为 0。"""
        nz = self.occ.shape[2]
        top = nz - np.argmax(self.occ[:, :, ::-1], axis=2)
        return np.where(self.occ.any(axis=2), top * self.voxel, 0.0)

    def slice_at(self, height: float) -> Optional[dict]:
        """高度 height 处的水平截面。截面为空时返回 None。

        返回 centre（基座系，位于该层高度）、length / width（最小外接矩形的长边 / 短边，m）、
        axis（长边方向的单位向量，基座系）、area（m²）。
        """
        k = self.layer_of(height)
        cells = np.argwhere(self.occ[:, :, k])
        if len(cells) == 0:
            return None
        ij = cells.mean(axis=0)
        (_, _), (a, b), ang = cv2.minAreaRect(cells.astype(np.float32))
        # minAreaRect 的边长按体素中心计，两端各补半个体素
        a, b = (a + 1.0) * self.voxel, (b + 1.0) * self.voxel
        t = np.radians(ang)
        d_a = np.cos(t) * self.e1 + np.sin(t) * self.e2
        d_b = -np.sin(t) * self.e1 + np.cos(t) * self.e2
        length, width, axis = (a, b, d_a) if a >= b else (b, a, d_b)
        return {
            "centre": self.point(ij[0], ij[1], k),
            "length": float(length),
            "width": float(width),
            "axis": axis / np.linalg.norm(axis),
            "area": float(len(cells) * self.voxel**2),
            "height": float((k + 0.5) * self.voxel),
        }

    def _flat_height_percentile(self, col: np.ndarray, percentile: float) -> float:
        """回退估计：去掉占地最外一圈体素后列高度的低分位数。俯视视锥在顶面以下向外扩张，该估计偏低。"""
        foot = (col > 0).astype(np.uint8)
        inner = cv2.erode(foot, np.ones((3, 3), np.uint8)) > 0
        sel = col[inner] if inner.sum() >= 4 else col[foot > 0]
        return float(np.percentile(sel, percentile))

    def _flat_height(self, col: np.ndarray, percentile: float) -> float:
        """平顶假设下的高度。

        参考视角（俯角最小的视角）从目标顶面的远端边缘开始切削其余视角的交集：顶面以下，两者在远离相机一侧的
        边界一致；顶面以上，每升高 Δ，参考视角把远端边界向相机方向推进 Δ / tan(俯角)。自上而下找到
        远端边界相差不超过 1 个体素的最高一层，该层上表面即估计高度。只有一个视角时回退到分位数估计。
        """
        if self.occ_others is None or self.ref_dir is None:
            return self._flat_height_percentile(col, percentile)
        a1, a2 = float(self.ref_dir @ self.e1), float(self.ref_dir @ self.e2)
        for k in range(self.occ.shape[2] - 1, -1, -1):
            c_all = np.argwhere(self.occ[:, :, k])
            if len(c_all) < 4:
                continue
            c_oth = np.argwhere(self.occ_others[:, :, k])
            far_all = float((c_all[:, 0] * a1 + c_all[:, 1] * a2).max())
            far_oth = float((c_oth[:, 0] * a1 + c_oth[:, 1] * a2).max())
            if far_oth - far_all <= 0.75:
                return (k + 1) * self.voxel
        return self._flat_height_percentile(col, percentile)

    def describe(self, flat_percentile: float = 5.0) -> dict:
        """抓取所需的几何量。体素为空时抛出 ValueError。

        height_upper：列高度最大值，真实高度不超过该值（用于避障与预抓取间距）。
        height_flat：见 _flat_height，目标最高处为水平面时接近真实高度。
        top：height_flat 下方一层的截面（顶部下抓的抓取中心与宽度）。
        base：最低的非空层的截面（占地范围）；通常即贴近支撑面的一层。
        """
        if self.empty:
            raise ValueError("轮廓体为空：各视角掩码没有公共区域，检查掩码、标定或粗定位中心")
        col = self.column_heights()
        height_flat = self._flat_height(col, flat_percentile)
        height_upper = float(col.max())
        top = self.slice_at(max(height_flat - 1.5 * self.voxel, 0.0))
        k_base = int(np.argmax(self.occ.any(axis=(0, 1))))        # 最低的非空层（底层可能因标定误差被削空）
        base = self.slice_at(k_base * self.voxel)
        return {
            "height_upper": height_upper,
            "height_flat": height_flat,
            "top": top,
            "base": base,
            "n_voxels": int(self.occ.sum()),
            "n_views": self.n_views,
            "voxel": self.voxel,
        }


def _horizontal_basis(n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - (ref @ n) * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _largest_component(occ: np.ndarray) -> np.ndarray:
    """按占地投影的连通域保留体素数最多的一块，去除其他物体或掩码噪声留下的孤立体素。"""
    foot = occ.any(axis=2).astype(np.uint8)
    num, labels = cv2.connectedComponents(foot, connectivity=8)
    if num <= 2:
        return occ
    counts = [int(occ[labels == i].sum()) for i in range(1, num)]
    keep = labels == (1 + int(np.argmax(counts)))
    return occ & keep[:, :, None]


def carve(views: Sequence[View], centre, plane_p, plane_n, size: float = 0.30, max_height: float = 0.30,
          voxel: float = 0.005, dilate_px: int = 0, min_views: Optional[int] = None) -> Hull:
    """由各视角掩码求轮廓体。

    Args:
        views: 视角列表。体素投影落在某视角图像之外时，该视角不参与该体素的判定。
        centre: 目标的粗略位置（基座系），栅格以该点在支撑面上的垂足为水平中心。
        plane_p, plane_n: 支撑面上一点与法向（基座系，法向朝上）。
        size: 栅格水平边长 m；max_height: 栅格高度 m；voxel: 体素边长 m。
        dilate_px: 掩码膨胀像素数。0 用于抓取量的计算；大于 0 用于避障（抵消标定误差导致的体素误删）。
        min_views: 体素至少被多少个视角看到才保留；缺省为 min(2, 视角数)。
    """
    if not views:
        raise ValueError("至少需要一个视角")
    n = np.asarray(plane_n, float)
    n = n / np.linalg.norm(n)
    p0 = np.asarray(plane_p, float)
    c = np.asarray(centre, float)
    c = c - ((c - p0) @ n) * n                               # 垂足
    e1, e2 = _horizontal_basis(n)
    m = int(round(size / voxel))
    nz = int(round(max_height / voxel))
    origin = c + (-(m - 1) / 2.0 * (e1 + e2) + 0.5 * n) * voxel
    ii, jj, kk = np.meshgrid(np.arange(m), np.arange(m), np.arange(nz), indexing="ij")
    P = origin + (ii.reshape(-1, 1) * e1 + jj.reshape(-1, 1) * e2 + kk.reshape(-1, 1) * n) * voxel
    need = min(2, len(views)) if min_views is None else min_views
    passed, vis = [], []
    for v in views:
        visible, inside = v.classify(P, dilate_px)
        passed.append(~visible | inside)
        vis.append(visible)
    seen = np.sum(vis, axis=0)
    occ = (np.all(passed, axis=0) & (seen >= need)).reshape(m, m, nz)
    occ = _largest_component(occ)
    occ_others = ref_dir = None
    if len(views) >= 2:
        # 参考视角：光轴与支撑面夹角最小（最接近水平）的视角
        axes = [np.linalg.inv(v.T_cam_base)[:3, 2] for v in views]
        r = int(np.argmin([abs(float(a @ n)) for a in axes]))
        d = axes[r] - (axes[r] @ n) * n
        if np.linalg.norm(d) > 0.2:
            ref_dir = d / np.linalg.norm(d)
            rest = [i for i in range(len(views)) if i != r]
            occ_others = np.all([passed[i] for i in rest], axis=0) & (np.sum([vis[i] for i in rest], axis=0) >= 1)
            occ_others = occ_others.reshape(m, m, nz) & occ.any(axis=2)[:, :, None]
    return Hull(occ, origin, e1, e2, n, voxel, len(views), occ_others, ref_dir)


def _need_map(view: View, P: np.ndarray, top: np.ndarray, tol_px: int) -> np.ndarray:
    """各像素被解释所需的最小截断高度：投影落在该像素 tol_px 邻域内的体素中，上表面高度的最小值；没有体素时为 inf。"""
    h, w = np.asarray(view.mask).shape[:2]
    Pc = (view.T_cam_base[:3, :3] @ P.T).T + view.T_cam_base[:3, 3]
    z = Pc[:, 2]
    K = view.cam.K_for((w, h))
    zs = np.where(z > 0.02, z, 1.0)
    u0 = K[0, 0] * Pc[:, 0] / zs + K[0, 2]
    v0 = K[1, 1] * Pc[:, 1] / zs + K[1, 2]
    rough = (z > 0.02) & (u0 > -0.15 * w) & (u0 < 1.15 * w) & (v0 > -0.15 * h) & (v0 < 1.15 * h)   # 见 View.classify
    big = np.float32(1e6)
    need = np.full((h, w), big, np.float32)
    sel = np.flatnonzero(rough)
    if len(sel):
        uv = np.rint(view.cam.project(Pc[sel], (w, h))).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        np.minimum.at(need, (uv[ok, 1], uv[ok, 0]), top[sel[ok]].astype(np.float32))
    k = 2 * int(tol_px) + 1
    need = cv2.erode(need, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))      # 邻域内的最小值
    return np.where(need >= big / 2, np.inf, need)


def _needs(views: Sequence[View], centre, plane_p, plane_n, h_max: float, tol_px: Sequence[int],
           size: float, voxel: float) -> List[np.ndarray]:
    """各视角掩码内每个像素被解释所需的最小截断高度（升序；无法解释为 inf）。required_height 与 explain 的公共部分。"""
    n = np.asarray(plane_n, float)
    n = n / np.linalg.norm(n)
    wide = []
    for v, t in zip(views, tol_px):
        k = 2 * int(t) + 1
        m = cv2.dilate((np.asarray(v.mask) > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        wide.append(View(v.name, v.T_cam_base, v.cam, m, v.ignore))
    # min_views=1：目标只有一部分落在某个视角的图像内时，图像外的部分由其余视角决定
    hull = carve(wide, centre, plane_p, n, size=size, max_height=h_max, voxel=voxel, min_views=1)
    idx = np.argwhere(hull.occ)
    P = hull.origin + (idx[:, 0:1] * hull.e1 + idx[:, 1:2] * hull.e2 + idx[:, 2:3] * hull.n) * hull.voxel
    top = (idx[:, 2] + 1.0) * hull.voxel                       # 体素上表面高度
    out = []
    for v, t in zip(views, tol_px):
        mask = np.asarray(v.mask) > 0
        if v.ignore is not None:
            mask = mask & ~(np.asarray(v.ignore) > 0)
        if not mask.any():
            out.append(np.zeros(0, np.float32))
        elif len(idx) == 0:
            out.append(np.full(int(mask.sum()), np.inf, np.float32))
        else:
            out.append(np.sort(_need_map(v, P, top, t)[mask]))
    return out


def _required(needs: List[np.ndarray], outlier: float) -> float:
    out = 0.0
    for vals in needs:
        if len(vals):
            out = max(out, float(vals[min(len(vals) - 1, int(np.ceil((1.0 - outlier) * len(vals))) - 1)]))
    return out


def required_height(views: Sequence[View], centre, plane_p, plane_n, h_max: float, tol_px: Sequence[int],
                    size: float = 0.40, voxel: float = 0.005, outlier: float = 0.02) -> float:
    """各视角的掩码共同要求目标至少有多高（m）：轮廓体在高度 H 处截断后仍能解释全部掩码的最小 H。

    单个视角无法区分“高”与“沿视线方向长”：其掩码的反投影体同时包含这两种可能。两个光心位置不同的视角的轮廓体中，
    目标较矮时，低处的体素即可解释两个掩码；目标较高时，其上部在某个视角中的像素只能由高处的体素解释
    （另一个视角排除了“平放、沿视线方向延伸”的解释）。因此该值是目标高度的下界估计，用于检验“目标不高于某值”的假设：
    返回值大于假设的高度即假设不成立。各视角的光心相距越远、方位差别越大，判别越灵敏。

    tol_px：各视角的像素容差（先膨胀掩码再求轮廓体，并在解释像素时取邻域），覆盖标定误差与运动中拍摄的时间对齐误差；
    容差使结果偏小，调用方应另加余量。outlier：每个视角允许不被解释的掩码像素比例。ignore 区域不参与。
    任一视角有超过 outlier 比例的像素在 h_max 以下都无法解释时返回 inf（各掩码不是同一物体，或 h_max 不够大）。
    """
    return _required(_needs(views, centre, plane_p, plane_n, h_max, tol_px, size, voxel), outlier)


def explain(views: Sequence[View], centre, plane_p, plane_n, h_max: float, tol_px: Sequence[int],
            size: float = 0.40, voxel: float = 0.005, outlier: float = 0.02) -> dict:
    """各视角的掩码能否由同一个物体解释（跨视角关联的判据），不依赖物体形状。

    求各视角掩码（按 tol_px 膨胀）的轮廓体，再看每个视角的掩码像素有多大比例能被轮廓体中的体素解释
    （体素投影落在该像素的 tol_px 邻域内）。同一个物体的掩码：各视角的比例都接近 1。掩码只覆盖物体的一部分时，
    其余视角中未被覆盖的部分无法解释；掩码属于另一个物体时，轮廓体为空或只解释很小一部分。

    返回 {"explained": [各视角被解释的像素比例], "score": 其中的最小值, "required": 同 required_height}。
    """
    needs = _needs(views, centre, plane_p, plane_n, h_max, tol_px, size, voxel)
    frac = [float(np.isfinite(v).mean()) if len(v) else 1.0 for v in needs]
    return {"explained": frac, "score": min(frac), "required": _required(needs, outlier)}


FOOT_LAT_MIN = 0.5                 # 占地估计的横向宽度不足桌面投影横向宽度的该比例时视为退化，改取投影近端的一段（见 footprint_from_mask）


def footprint_from_mask(calib: gg.Calib, arm: str, mask: np.ndarray, height_est: Optional[float] = None,
                        res: float = 0.002) -> dict:
    """由头部掩码求目标在支撑面上的占地与高度范围。只假设目标放在支撑面上，不假设形状与朝向。

    掩码外轮廓沿视线投影到支撑面，得到“桌面投影” S。S 等于目标的真实占地，加上因目标高度沿视线方向（远离相机一侧）
    多出的一段；高度 h 处的点多出的长度为 h × d / (H_cam − h)（d：该点到相机垂足的水平距离，H_cam：相机高度）。

      height_geom  几何高度上界：S 沿视线方向的最长弦全部由高度造成时对应的高度。成立条件：目标最高处的正下方
                   直到支撑面都被目标自身遮挡（最高处不是朝相机一侧悬空的部分）。
      height_est   高度估计，只用于估计占地：缺省取 height_geom 的一半（单个视角无法区分“高”与“沿视线方向长”，
                   取中间值时占地中心沿视线方向的误差不超过最长弦的 1/4）；调用方有先验或其他视角的估计时传入。
      占地估计     S 沿视线方向腐蚀 height_est 对应的长度：点 x 属于占地估计，当且仅当 x 与“x 沿视线方向外移该长度”
                   之间的线段都在 S 内。目标为直柱体（任意底面形状与朝向）且 height_est 等于真实高度时与真实占地一致。
                   上细下粗的物体（瓶子）或 height_est 高于真实高度时腐蚀后几乎为空：横向宽度不足 S 的 FOOT_LAT_MIN 时
                   改取 S 近端、深度等于 S 横向宽度的一段（widened 为 True）。

    返回（长度 m，点在基座系）：
      centre 占地估计的面积中心（位于支撑面上）；width / length / axis 占地估计的最小外接矩形的短边、长边与长边方向；
      radius 占地估计相对 centre 的外接圆半径；height_geom / height_est；
      shadow S 的凸包顶点 (N, 2)（基座系 x-y，包含真实占地）；shadow_length S 的最小外接矩形的长边（目标长度的上界）；
      reach S 相对 centre 的外接圆半径（轮廓体栅格须覆盖的范围）；view 头部相机到目标的水平视线方向。
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if not m.any():
        raise ValueError("掩码为空")
    h_img, w_img = m.shape[:2]
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    cnt = cnt[:: max(1, len(cnt) // 400)]
    n = calib.table_n[arm]
    P = np.array([calib.head_point(arm, uv, 0.0, (w_img, h_img)) for uv in cnt])
    o = calib.T_base_head[arm][:3, 3]
    cam_h = calib.height_of(arm, o)
    o_f = o - cam_h * n                                        # 相机在支撑面上的垂足
    c0 = P.mean(axis=0)
    view = c0 - o_f
    view = view - (view @ n) * n
    dist = float(np.linalg.norm(view))
    view /= dist
    lat = np.cross(n, view)
    a, b = (P - c0) @ lat, (P - c0) @ view                     # 平面坐标：a 横向，b 沿视线方向（远离相机为正）
    a0, b0 = a.min() - 2 * res, b.min() - 2 * res
    occ = np.zeros((int((b.max() - b0) / res) + 3, int((a.max() - a0) / res) + 3), np.uint8)
    cv2.fillPoly(occ, [np.column_stack([(a - a0) / res, (b - b0) / res]).round().astype(np.int32)], 1)

    def point(col, row):
        return c0 + (a0 + col * res) * lat + (b0 + row * res) * view

    chord = occ.sum(axis=0)
    col = int(chord.argmax())
    rows = np.flatnonzero(occ[:, col])
    near, far = point(col, rows.min()), point(col, rows.max())
    height_geom = max(0.0, calib.height_on_vertical(arm, near, calib.project_head(arm, [far], (w_img, h_img))[0], (w_img, h_img)))
    h_est = 0.5 * height_geom if height_est is None else float(np.clip(height_est, 0.0, height_geom))
    s_est = h_est * dist / max(cam_h - h_est, 1e-6)            # 高度 h_est 对应的投影延伸长度
    k = min(int(round(s_est / res)), int(chord.max()) - 2)     # 至少保留最长弦近端的 2 格
    while True:
        foot = occ.copy()
        for j in range(1, k + 1):
            foot[:-j] &= occ[j:]
            foot[-j:] = 0
        if foot.any() or k == 0:                               # 最长弦所在列不连续（凹形投影）时可能被削空：减小腐蚀长度
            break
        k = k * 3 // 4
    # 上细下粗的物体（瓶子等）不满足直柱体假设：高处的轮廓窄于底面，沿视线方向腐蚀后只剩最长弦近端的几格，占地与作为障碍物的
    # 范围退化（2026-11-17 水瓶：4 mm × 2 mm，碰撞检查中几乎不占空间，右臂抓相邻的卷尺时把它碰倒）。占地估计的横向宽度不足
    # S 横向宽度的 FOOT_LAT_MIN 时，改取 S 近端、深度等于 S 横向宽度的一段：底面至少横向占满 S（物体任一高度的横向投影都在
    # S 内且底面最宽时二者相等），近端由底面决定
    lat_rows = [np.flatnonzero(row) for row in occ]
    lat_s = max((int(x[-1] - x[0] + 1) for x in lat_rows if len(x)), default=0)
    fc = np.flatnonzero(foot.any(axis=0))
    widened = bool(len(fc) and (fc[-1] - fc[0] + 1) < FOOT_LAT_MIN * lat_s)
    if widened:
        r0 = int(np.flatnonzero(occ.any(axis=1))[0])
        foot = occ.copy()
        foot[:r0] = 0
        foot[r0 + lat_s:] = 0
    rr, cc = np.nonzero(foot)
    centre = point(cc.mean(), rr.mean())
    (_, _), (ra, rb), ang = cv2.minAreaRect(np.column_stack([cc, rr]).astype(np.float32))
    t = np.radians(ang)
    d_a, d_b = np.cos(t) * lat + np.sin(t) * view, -np.sin(t) * lat + np.cos(t) * view
    ra, rb = (ra + 1.0) * res, (rb + 1.0) * res
    length, width, axis = (ra, rb, d_a) if ra >= rb else (rb, ra, d_b)
    cells = np.array([point(c, r) for r, c in zip(rr[:: max(1, len(rr) // 500)], cc[:: max(1, len(cc) // 500)])])
    sr, sc = np.nonzero(occ)
    (_, _), (sa, sb), _ = cv2.minAreaRect(np.column_stack([sc, sr]).astype(np.float32))
    hull_xy = cv2.convexHull(P[:, :2].astype(np.float32).reshape(-1, 1, 2)).reshape(-1, 2).astype(float)
    return {"centre": centre, "width": float(width), "length": float(length), "axis": axis / np.linalg.norm(axis),
            "radius": float(np.linalg.norm(cells - centre, axis=1).max() + res),
            "height_geom": float(height_geom), "height_est": float(h_est), "widened": widened,
            "shadow": hull_xy, "shadow_length": float((max(sa, sb) + 1.0) * res),
            "reach": float(np.linalg.norm(P - centre, axis=1).max()), "view": view}


def coarse_from_mask(calib: gg.Calib, arm: str, mask: np.ndarray) -> np.ndarray:
    """由头部掩码求目标的粗略位置（基座系，位于支撑面上）：footprint_from_mask 的占地估计的面积中心。"""
    return footprint_from_mask(calib, arm, mask)["centre"]


# ---------------------------------------------------------------------- #
# 两个腕部视角的视差：只依赖机械臂的相对运动，不依赖头部相机与机械臂之间的配准
# ---------------------------------------------------------------------- #
def _polygon_on_plane(view: View, height: float, plane_p, n, e1, e2) -> np.ndarray:
    """视角外轮廓反投影到高度 height 的水平面，返回平面内坐标 (N, 2)（m，以 plane_p 的垂足为原点）。"""
    P = view.backproject(view.outline(), np.asarray(plane_p, float) + height * n, n)
    q = P - np.asarray(plane_p, float)
    return np.column_stack([q @ e1, q @ e2])


def _centroid(poly: np.ndarray) -> np.ndarray:
    m = cv2.moments((poly * 1e4).astype(np.float32).reshape(-1, 1, 2))      # 0.1 mm 单位，避免小数值的精度损失
    if abs(m["m00"]) < 1e-9:
        return poly.mean(axis=0)
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]) / 1e4


def parallax_top(view_a: View, view_b: View, plane_p, plane_n, h_max: float = 0.30, step: float = 0.0005) -> dict:
    """由两个位置不同的腕部视角求目标顶面轮廓的高度与几何量。

    把两个视角的掩码外轮廓分别反投影到高度 h 的水平面；h 等于轮廓实际所在高度时两者重合。
    取两个轮廓的面积中心距离最小的 h 作为高度，再由 view_b 在该高度的轮廓求中心、最小外接矩形的
    长边 / 短边 / 长边方向。

    适用条件：两个视角的外轮廓都是目标的顶部边缘。相机光心位于顶面正上方（水平位置落在顶面范围内）时，
    直壁或上大下小的物体满足该条件；光心在顶面范围之外时会看到侧壁，高度被低估。轮廓只取决于光心位置，
    与相机朝向无关。两个光心需要有水平间距 baseline（建议不小于 3 cm）。
    返回 residual 为最小中心距离（m）；residual 大于几毫米说明两个轮廓不是同一条边缘。
    """
    n = np.asarray(plane_n, float)
    n = n / np.linalg.norm(n)
    e1, e2 = _horizontal_basis(n)
    p0 = np.asarray(plane_p, float)
    oa = np.linalg.inv(view_a.T_cam_base)[:3, 3]
    ob = np.linalg.inv(view_b.T_cam_base)[:3, 3]
    base = (ob - oa) - ((ob - oa) @ n) * n
    baseline = float(np.linalg.norm(base))
    if baseline < 0.015:
        raise ValueError(f"两个视角的水平基线只有 {baseline * 1e3:.0f} mm，不足以求高度")
    cam_h = min(float((oa - p0) @ n), float((ob - p0) @ n))
    hs = np.arange(0.0, min(h_max, cam_h - 0.03), step)
    if len(hs) == 0:
        raise ValueError("相机距支撑面过近，无法求高度")
    dist = np.array([float(np.linalg.norm(_centroid(_polygon_on_plane(view_a, h, p0, n, e1, e2))
                                          - _centroid(_polygon_on_plane(view_b, h, p0, n, e1, e2)))) for h in hs])
    i = int(np.argmin(dist))
    h = float(hs[i])
    return {"height": h, "residual": float(dist[i]), "baseline": baseline, **outline_rect(view_b, h, p0, n),
            "occluded_a": view_a.occluded_fraction(), "occluded_b": view_b.occluded_fraction()}


def outline_on_plane(view: View, height: float, plane_p, plane_n) -> np.ndarray:
    """视角的掩码外轮廓反投影到高度 height 的水平面上的点 (N, 3)，基座系。"""
    n = np.asarray(plane_n, float)
    n = n / np.linalg.norm(n)
    return view.backproject(view.outline(), np.asarray(plane_p, float) + height * n, n)


def chords(poly: np.ndarray, p, d) -> list:
    """直线 p + t·d（d 归一化）落在多边形 poly (N, 2) 内部的各段 [(t0, t1), ...]，按 t 升序。

    用于非凸轮廓（弯曲、凹形的物体）：沿手指开合方向穿过轮廓的每一段是一处可以夹持的实体。
    """
    poly = np.asarray(poly, float)
    p = np.asarray(p, float)
    d = np.asarray(d, float) / np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    side = (poly - p) @ nrm
    ts = []
    for i in range(len(poly)):
        a, b, sa, sb = poly[i], poly[(i + 1) % len(poly)], side[i], side[(i + 1) % len(poly)]
        if (sa > 0) != (sb > 0):
            ts.append(float((a + (b - a) * sa / (sa - sb) - p) @ d))
    ts.sort()
    return [(ts[i], ts[i + 1]) for i in range(0, len(ts) - 1, 2)]


def outline_rect(view: View, height: float, plane_p, plane_n) -> dict:
    """把视角的掩码外轮廓反投影到高度 height 的水平面，返回面积中心 centre（基座系）与最小外接矩形的
    长边 length / 短边 width / 长边方向 axis。外轮廓为目标顶部边缘且 height 为其实际高度时结果准确。"""
    n = np.asarray(plane_n, float)
    n = n / np.linalg.norm(n)
    e1, e2 = _horizontal_basis(n)
    p0 = np.asarray(plane_p, float)
    poly = _polygon_on_plane(view, height, p0, n, e1, e2)
    c = _centroid(poly)
    (_, _), (a, b), ang = cv2.minAreaRect(poly.astype(np.float32))
    t = np.radians(ang)
    d_a = np.cos(t) * e1 + np.sin(t) * e2
    d_b = -np.sin(t) * e1 + np.cos(t) * e2
    length, width, axis = (a, b, d_a) if a >= b else (b, a, d_b)
    return {"centre": p0 + c[0] * e1 + c[1] * e2 + height * n, "length": float(length), "width": float(width),
            "axis": axis / np.linalg.norm(axis)}
