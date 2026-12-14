"""运动中的目标定位：由腕部相机的逐帧掩码与对应法兰位姿，增量估计目标的立方体模型。

模型：底面在支撑面上的立方体，6 个量（中心 x、y，长边朝向，长，宽，高）。把 8 个顶点投影到各视角，其凸包与掩码的
重合度（IoU，夹爪遮挡区域不计）作为目标函数。

    接近途中    6 个量一起做逐步缩小步长的坐标搜索，每来一帧以上一次结果为初值。视角都在同一竖直平面内时，宽度与高度
                互相牵连（“高而窄”与“矮而宽”的投影相近），这一阶段只用其中心修正运动目标。
    到达上方后  取最接近正上方且轮廓完整的一帧：长、宽、朝向、中心取该帧掩码外轮廓在高度 h 上的外接矩形，
                只对 h 做一维搜索（倾斜视角下轮廓位置随 h 平移 h·tan θ，高度敏感）。结果的 refined 为 True。

高度上界 height_upper = max(两个阶段的高度) + UPPER_MARGIN，只用于避免碰撞（下探前的指尖间距、搬运时越过容器边沿）。

帧的取舍（add 的 last 字段给出结果）：已有 2 个视角后，掩码外轮廓被图像边界或夹爪截断超过 TRUNCATED_MAX 的帧不加入；
已有 CONSIST_VIEWS 个视角后，当前估计在该帧上的投影与掩码的重合度低于 CONSIST_MIN 的帧（跟踪器跟到相邻物体或背景）不加入。
估计尚未由俯视帧确定时，不相符的也可能是估计本身：丢弃之前按“已有视角加这一帧”中相符的视角数判断，见 _reseed。
freeze() 之后长、宽、高度不再变化，坐标搜索只调整中心与朝向。

不可观测的方向（2026-11-20）：重合度只在图像范围内、夹爪遮挡区域以外计算，模型伸进这些区域的部分既不加分也不扣分。物体的一端
在图像边界以外或在夹爪之下时，沿该方向加长模型不改变目标函数（平台），而坐标搜索的“平移中心”与“对称改变长度”两步组合会把
被遮住的一端越推越远、从不拉回：2026-11-19 / 20 实拍中 20.0 cm 的电视遥控器被估计为 24.5、27.7 cm，16.0 cm 的眼镜盒为
19.3 cm，随后各帧因轮廓截断只更新位置，偏大的长度保留到选格。处理：
    尺寸的搜索步改为“移动一端、另一端不动”（_move_end），各端分别由看得到它的视角约束；
    目标函数减去 SIZE_PENALTY × (|长 − 初值的长| + |宽 − 初值的宽|)：重合度相同的模型中取尺寸最接近初值（头部粗略占地）的
    一个。被遮住的一端停在“初值的长度”处；看得到的范围已经超过初值时停在可观测范围的边界；
    投影前把模型裁剪到视锥内（_visible_points）：图像外很远的顶点经有理畸变模型给出折返的像素坐标，凸包在图像内的边线失真，
    重合度不再与看不到的一端无关；
    每次拟合后对四个端各做一次“外伸 OPEN_PROBE”的试探（_open_ends）：各视角的重合度都基本不变的一端没有被约束，结果中记
    length_open / width_open。此时 length / width 不是测得的尺寸，而是 max(看得到的范围, 初值)，真实尺寸不小于看得到的范围、
    上界未知；两端都被约束时误差的典型值按 SIZE_TOL 计（实拍 13 例两端都被约束的估计与卷尺真值之差 −2.0 ~ +1.2 cm，其中 8 例
    在 ±1 cm 以内（8 例取自实机任务记录中视角充分的估计，5 例为 testdata/20261120_length 的离线重放）；偏小来自圆角与端部分割
    不全，偏大的一例高度被低估、沿视线方向的尺寸相应偏大，见 README「运动中定位」）。
使用者（pickplace.fit_size）须把 *_open 的一维与头部粗略占地等其他来源合并，不能当作测得的尺寸。

已知限制：坐标搜索只能到达局部最优。大件物体（长边 20 cm 以上）在初值的高度偏大一倍、或朝向偏差超过约 15° 且长宽偏差
超过约 30% 时，途中的中心可能偏 3 cm 左右，
到俯视帧之后才被纠正；头部掩码给出的占地估计通常在该范围之内。曾尝试从多个高度 / 朝向初值重新搜索，会使高度偏低、
高度上界低于真值（2026-11-12 录像：橙子上界 3.5 cm，实际约 6 cm），未采用。

离线验证见 README「运动中定位」。
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

import grasp_geom as gg
import hull as hl
from vec3 import cross3

_SIGN = np.array([(sa, sb, sc) for sa in (1, -1) for sb in (1, -1) for sc in (0, 1)], float)
_EDGES = np.array([(i, j) for i in range(8) for j in range(i + 1, 8) if int((_SIGN[i] != _SIGN[j]).sum()) == 1])   # 长方体的 12 条棱（顶点序号对）
FOV_PAD = 0.15                     # 投影前把模型裁剪到图像范围外扩该比例的视锥内（与 hull.View.classify 的粗筛范围相同）
Z_NEAR = 0.03                      # 视锥的近平面 m


class CuboidEstimator:
    MARGIN_PX = 80                 # 掩码包围框向外扩的像素数：重合度只在该范围内计算
    MAX_VIEWS = 8                  # 参与拟合的视角数上限（按时间均匀抽取，始终包含最新一帧）
    STEPS = (0.016, 0.016, np.radians(20.0), 0.016, 0.016, 0.02)      # 坐标搜索的初始步长：x、y m，朝向 rad，长、宽、高 m；
    #                                                                   位置与长宽的步长不小于 长边 × 8%
    LOW = (0.008, 0.008, 0.003)    # 长、宽、高的下限 m
    HIGH = (0.60, 0.60, 0.35)      # 长、宽、高的上限 m
    NADIR_MAX_DEG = 12.0           # 相机到目标的视线偏离竖直方向不超过该角度的视角可作为俯视帧
    NADIR_GAP_DEG = 8.0            # 一维搜索高度时，只使用偏离角与俯视帧相差不小于该角度的视角
    TRUNCATED_MAX = 0.05           # 俯视帧掩码外轮廓被图像边界或夹爪截断的比例上限
    UPPER_MARGIN = 0.015           # 高度上界的余量 m
    H_MAX = 0.30                   # 一维搜索高度的上限 m
    CONSIST_VIEWS = 4              # 已有该数目的视角后才检查新帧与估计的一致性
    CONSIST_MIN = 0.3              # 新帧掩码与当前估计投影的重合度下限（低于该值的帧不加入）
    SIZE_PENALTY = 0.1             # 搜索的目标函数 = 重合度 − SIZE_PENALTY × (|长 − 初值| + |宽 − 初值|) /m：只用于在重合度相同的模型中
    #                                取最接近初值者。看得到的一端移动 1 cm，重合度变化在 0.02 以上（20 × 5 cm 的物体约 0.05），该项为 0.001，
    #                                对有约束的尺寸的影响不足 0.5 mm
    OPEN_PROBE = 0.02              # 判断某一端是否被约束：该端外伸该长度 m
    OPEN_FRAC = 0.25               # 外伸后某一视角的重合度下降达到预期降幅的该比例时，该端被这个视角约束（见 _open_ends）
    SIZE_TOL = 0.01                # 两端都被约束的尺寸的典型误差 m（实拍对照卷尺真值，见模块说明）

    def __init__(self, calib: gg.Calib, arm: str, centre, length: float, width: float, axis, height: float,
                 ignore: Optional[np.ndarray] = None):
        """centre / length / width / axis：占地估计（头部掩码的桌面投影模型）；height：高度的初值（模型给出的范围中值）。

        ignore：腕部图像中夹爪所在的区域（H×W，非零为忽略）。
        """
        self.cal, self.arm = calib, arm
        self.n, self.p0 = calib.table_n[arm], calib.table_p[arm]
        self.e1, self.e2 = hl._horizontal_basis(self.n)
        self.cam = calib.cams[f"{arm}_wrist"]
        self.ignore = None if ignore is None else np.asarray(ignore) > 0
        c = np.asarray(centre, float) - self.p0
        ax = np.asarray(axis, float)
        self.p = np.array([c @ self.e1, c @ self.e2, np.arctan2(ax @ self.e2, ax @ self.e1), float(length), float(width), float(height)])
        self.p_init = self.p.copy()                        # 占地估计给出的初值（_reseed 的朝向、长、宽、高）
        self.views: list = []
        self.h_fit = float(height)                         # 6 个量一起拟合得到的高度
        self.refined: Optional[dict] = None                # 俯视帧给出的结果
        self.score = 0.0
        self.frozen: Optional[dict] = None                 # freeze() 时的尺寸与高度
        self.last: dict = {}                               # 最近一次 add 的取舍：{"used", "why", "consist", "truncated"}
        self._frusta: dict = {}                             # 图像尺寸 → 视锥（_frustum）
        self.open = np.zeros(4, bool)                       # self.p 的四个端（长 +、长 −、宽 +、宽 −）是否没有被任何视角约束（_open_ends）

    # ------------------------------------------------------------------ #
    def _corners(self, p) -> np.ndarray:
        x, y, yaw, length, width, h = p
        ax = np.cos(yaw) * self.e1 + np.sin(yaw) * self.e2
        pe = cross3(self.n, ax)
        c = self.p0 + x * self.e1 + y * self.e2
        return c + _SIGN[:, :1] * 0.5 * length * ax + _SIGN[:, 1:2] * 0.5 * width * pe + _SIGN[:, 2:3] * h * self.n

    def _frustum(self, size) -> np.ndarray:
        """图像范围外扩 FOV_PAD 的视锥（无畸变针孔模型）与近平面，表示为相机系中的 5 个半空间 A @ P ≥ b（A 为 5×3）。"""
        key = tuple(size)
        if key not in self._frusta:
            K = self.cam.K_for(size)
            w, h = size
            x0, x1 = (-FOV_PAD * w - K[0, 2]) / K[0, 0], ((1 + FOV_PAD) * w - K[0, 2]) / K[0, 0]
            y0, y1 = (-FOV_PAD * h - K[1, 2]) / K[1, 1], ((1 + FOV_PAD) * h - K[1, 2]) / K[1, 1]
            A = np.array([[1, 0, -x0], [-1, 0, x1], [0, 1, -y0], [0, -1, y1], [0, 0, 1]], float)
            rays = np.array([[x, y, 1.0] for x in (x0, x1) for y in (y0, y1)])
            self._frusta[key] = (A, np.array([0, 0, 0, 0, Z_NEAR], float), rays)
        return self._frusta[key]

    def _visible_points(self, pc: np.ndarray, size) -> Optional[np.ndarray]:
        """长方体（相机系顶点 pc，8×3，顺序同 _SIGN）在视锥内的部分的顶点（相机系，N×3）；全部在视锥外时为 None。

        8 个顶点都在视锥内时原样返回。否则逐条棱裁剪到视锥内（保留棱与视锥边界的交点），再加上被长方体盖住的视锥四角：这些点的
        凸包的投影 = 长方体的投影与外扩图像范围的交集。不裁剪而直接投影 8 个顶点时，图像外很远的顶点经有理畸变模型给出折返的像素
        坐标，凸包在图像内的边线随之失真，重合度随“看不到的一端伸出多远”变化，搜索会把这一端推到使失真的边线凑巧贴合掩码的
        位置（2026-11-20 实拍：初始化帧中遥控器被图像右边界截断，模型的远端被推到图像外 800 px，长度 16.0 → 31.8 cm）。"""
        A, b, rays = self._frustum(size)
        d = pc @ A.T - b                                     # 各顶点到 5 个面的有向距离，≥ 0 为内侧
        if (d >= 0).all():
            return pc
        d0, d1 = d[_EDGES[:, 0]], d[_EDGES[:, 1]]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(np.abs(d0 - d1) > 1e-12, d0 / (d0 - d1), 0.0)       # 棱 P0 + t (P1 − P0) 与各面的交点参数
        t_in = np.where((d0 < 0) & (d1 >= 0), t, 0.0).max(axis=1)            # 由外到内：进入点
        t_out = np.where((d0 >= 0) & (d1 < 0), t, 1.0).min(axis=1)           # 由内到外：离开点
        ok = (t_in <= t_out) & ~((d0 < 0) & (d1 < 0)).any(axis=1)
        P0, P1 = pc[_EDGES[ok, 0]], pc[_EDGES[ok, 1]]
        pts = [P0 + t_in[ok, None] * (P1 - P0), P0 + t_out[ok, None] * (P1 - P0)]
        # 视锥四角的射线与长方体相交时，取射线进入长方体的点（长方体盖住了图像的一角）
        o, ex, ey, ez = pc[6], pc[2] - pc[6], pc[4] - pc[6], pc[7] - pc[6]   # 顶点 6 = (−, −, 0)；2 = (+, −, 0)；4 = (−, +, 0)；7 = (−, −, 1)
        M = np.column_stack([ex, ey, ez])
        if abs(np.linalg.det(M)) > 1e-12:
            Mi = np.linalg.inv(M)
            a0, ad = -(Mi @ o), (Mi @ rays.T).T              # 射线 s · ray 在长方体坐标（各轴 0 ~ 1）中为 a0 + s · ad
            with np.errstate(divide="ignore", invalid="ignore"):
                s0, s1 = (0.0 - a0) / ad, (1.0 - a0) / ad
            s_in, s_out = np.nanmax(np.minimum(s0, s1), axis=1), np.nanmin(np.maximum(s0, s1), axis=1)
            hit = (s_in <= s_out) & (s_out > Z_NEAR)
            if hit.any():
                pts.append(np.maximum(s_in[hit], Z_NEAR)[:, None] * rays[hit])
                pts.append(s_out[hit, None] * rays[hit])
        pts = np.vstack(pts)
        return pts if len(pts) >= 3 else None

    def _iou(self, p, views) -> float:
        vals = [x for x in self._ious(p, views) if x is not None]
        return float(np.mean(vals)) if vals else 0.0

    def _ious(self, p, views) -> list:
        """模型 p 在各视角中的重合度（模型不在该视角的视锥内时为 None）。"""
        corners = self._corners(p)
        out_ = []
        for v in views:
            pc = self._visible_points((v["T"][:3, :3] @ corners.T).T + v["T"][:3, 3], v["size"])
            if pc is None:
                out_.append(None)
                continue
            uv = self.cam.project(pc, v["size"]) - v["o"]
            hull = cv2.convexHull(np.rint(uv).astype(np.int32).reshape(-1, 1, 2))
            # 模型投影在夹爪遮挡区以外的面积、其中落在掩码内的面积（uint8 按位与 + countNonZero，比布尔数组运算快）。只在凸包的包围框与
            # 裁剪框的交集内计算：框外的投影为 0，两个面积不变（多边形按整数平移后的填充结果逐像素相同）
            bx, by, bw, bh = cv2.boundingRect(hull)
            hh, ww = v["m8"].shape
            x0, y0, x1, y1 = max(bx, 0), max(by, 0), min(bx + bw, ww), min(by + bh, hh)
            if x0 >= x1 or y0 >= y1:
                n_pred = inter = 0
            else:
                pred = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.fillConvexPoly(pred, hull - np.array([x0, y0], np.int32), 1)
                n_pred = cv2.countNonZero(cv2.bitwise_and(pred, v["keep8"][y0:y1, x0:x1]))
                inter = cv2.countNonZero(cv2.bitwise_and(pred, v["m8"][y0:y1, x0:x1]))
            out_.append(inter / max(n_pred + v["area"] - inter, 1))
        return out_

    def _select(self, views) -> list:
        if len(views) <= self.MAX_VIEWS:
            return list(views)
        return [views[j] for j in np.unique(np.linspace(0, len(views) - 1, self.MAX_VIEWS).astype(int))]

    def _move_end(self, p, k: int, side: float, d: float) -> np.ndarray:
        """长（k = 3）或宽（k = 4）的一端（side = ±1）沿其方向外移 d（负值为收回），另一端不动：尺寸 + d，中心沿该方向移 side × d / 2。"""
        q = p.copy()
        q[k] = np.clip(p[k] + d, self.LOW[k - 3], self.HIGH[k - 3])
        ax = np.array([np.cos(p[2]), np.sin(p[2])])          # 长边方向在 (e1, e2) 中的分量
        u = ax if k == 3 else np.array([-ax[1], ax[0]]) * float(np.cross(self.e1, self.e2) @ self.n)   # 宽度方向 = n × 长边方向
        q[:2] = p[:2] + side * 0.5 * (q[k] - p[k]) * u
        return q

    def _open_ends(self, p, views) -> np.ndarray:
        """p 的四个端（长 +、长 −、宽 +、宽 −）是否没有被 views 约束。

        某一端外伸 OPEN_PROBE：该端看得到的视角中，伸出的部分落在看得到的背景上，重合度约降为原来的 尺寸 / (尺寸 + OPEN_PROBE)；
        该端在图像边界以外或夹爪遮挡之下的视角中重合度基本不变（镜头畸变使凸包边线略有变化，实测 0.003 的量级）。任一视角中的
        下降达到预期降幅的 OPEN_FRAC 即认为该端被约束（逐视角判断：只有一个视角看得到该端时，各视角的平均降幅会被冲淡）。"""
        base = self._ious(p, views)
        opened = []
        for k in (3, 4):
            expect = self.OPEN_PROBE / (float(p[k]) + self.OPEN_PROBE)
            for sd in (1.0, -1.0):
                ext = self._ious(self._move_end(p, k, sd, self.OPEN_PROBE), views)
                opened.append(not any(b is not None and e is not None and b - e >= self.OPEN_FRAC * expect * b for b, e in zip(base, ext)))
        return np.array(opened)

    def _search(self, p, views, rounds: int, scale: float) -> tuple:
        """从 p 出发的坐标搜索，返回 (模型, 重合度)。搜索步：中心 x、y 与朝向各 ± 一步；尺寸未冻结时另加四个端各外移 / 收回一步
        （_move_end）与高度 ± 一步。比较用的目标函数含尺寸项（SIZE_PENALTY），返回的重合度不含。"""
        lo = np.array([-np.inf, -np.inf, -np.inf, *self.LOW])
        hi = np.array([np.inf, np.inf, np.inf, *self.HIGH])

        def value(q) -> tuple:
            s_ = self._iou(q, views)
            return s_ - self.SIZE_PENALTY * float(abs(q[3] - self.p_init[3]) + abs(q[4] - self.p_init[4])), s_

        best, score = value(p)
        step = np.array(self.STEPS) * scale
        big = 0.08 * max(float(p[3]), float(p[4])) * scale    # 大件物体的位置与尺寸步长随尺寸放大，否则初值偏差大时搜索不动
        step[[0, 1, 3, 4]] = np.maximum(step[[0, 1, 3, 4]], big)

        def coord(k, sg):
            def f(p_):
                q = p_.copy()
                q[k] = np.clip(q[k] + sg * step[k], lo[k], hi[k])
                return q
            return f

        moves = [coord(k, sg) for k in range(3) for sg in (1.0, -1.0)]
        if self.frozen is None:
            moves += [(lambda p_, k=k, sd=sd, sg=sg: self._move_end(p_, k, sd, sg * step[k])) for k in (3, 4) for sd in (1.0, -1.0) for sg in (1.0, -1.0)]
            moves += [coord(5, sg) for sg in (1.0, -1.0)]
        for _ in range(rounds):
            improved = True
            while improved:
                improved = False
                for f in moves:
                    q = f(p)
                    v, s = value(q)
                    if v > best + 1e-4:
                        p, best, score, improved = q, v, s, True
            step = step / 2.0
        return p, score

    def _rect_at(self, view, h: float) -> np.ndarray:
        """俯视帧的掩码外轮廓在高度 h 的水平面上的外接矩形 → 模型的 6 个量。"""
        pts = view["hv"].backproject(view["outline"], self.p0 + h * self.n, self.n) - self.p0
        (cx, cy), (ra, rb), ang = cv2.minAreaRect(np.column_stack([pts @ self.e1, pts @ self.e2]).astype(np.float32))
        yaw = np.radians(ang)
        if rb > ra:
            ra, rb, yaw = rb, ra, yaw + np.pi / 2.0
        return np.array([cx, cy, yaw, max(ra, self.LOW[0]), max(rb, self.LOW[1]), h])

    def _refine(self) -> Optional[dict]:
        cand = [v for v in self.views if v["off_deg"] <= self.NADIR_MAX_DEG and v["truncated"] <= self.TRUNCATED_MAX]
        if not cand:
            return None
        top = min(cand, key=lambda v: v["off_deg"])
        others = self._select([v for v in self.views if v["off_deg"] - top["off_deg"] >= self.NADIR_GAP_DEG])
        if not others:
            return None
        best = None
        lo, hi, step = 0.0, self.H_MAX, 0.02
        for _ in range(3):                                  # 由粗到细：步长 2 cm → 5 mm → 1.25 mm
            for h in np.arange(lo, hi + 1e-9, step):
                p = self._rect_at(top, float(h))
                s = self._iou(p, others)
                if best is None or s > best[0]:
                    best = (s, p)
            lo, hi, step = max(best[1][5] - step, 0.0), min(best[1][5] + step, self.H_MAX), step / 4.0
        return {"p": best[1], "score": float(best[0]), "off_deg": float(top["off_deg"]), "n_views": len(others)}

    def _reseed(self, v, centre) -> bool:
        """新的一帧 v 与当前估计不相符、将被丢弃或起不了作用（调用条件见 add），且估计尚未由俯视帧确定（refined 为空、未冻结）时，
        判断“不相符”的是这一帧还是估计本身：另取一个起点（中心为这一帧掩码质心的反投影 centre，朝向、长、宽、高为占地估计给出的
        初值）做局部搜索，与当前估计分别统计“已有视角（_select）加这一帧”中重合度不低于 CONSIST_MIN 的视角数。当前估计只与不到
        半数的视角相符、而新起点相符的视角更多时改用新起点，返回 True；否则保持当前估计（跟踪器跳到别处的个别帧不改变估计；细长、
        不规则物体与立方体模型的重合度本来就低，个别帧低于 CONSIST_MIN 时估计仍与多数视角相符），这一帧照原来的规则处理。

        坐标搜索是局部搜索，投影与掩码不相交时目标函数没有梯度：估计一旦离开目标（单个视角可以沿视线平移、同时改变高度而保持
        重合度；最初的掩码与位姿不符时第一次拟合就会离开），之后的帧无法把它拉回，视角数达到 CONSIST_VIEWS 后这些帧还会被一致性
        检查逐帧丢弃，估计停在错误的位置直到接近结束（离线测试：最初一个视角的掩码偏 100 px 时，其后 460 帧全部被丢弃，中心偏
        7.8 cm，TCP 落点偏 4.6 cm）。一致性检查原本只有一个结论“这一帧不对”（跟踪器跟到相邻物体或背景）；估计只由少数视角支持时，
        不对的也可能是估计。"""
        ev = self._select(self.views) + [v]
        agree = lambda p: sum(1 for x in ev if self._iou(p, [x]) >= self.CONSIST_MIN)  # noqa: E731
        n_cur = agree(self.p)
        if 2 * n_cur >= len(ev):                            # 当前估计与半数以上的视角相符：不改（原来的规则），不必再搜索
            return False
        seed = np.array([*(np.asarray(centre, float) - self.p0) @ np.column_stack([self.e1, self.e2]), *self.p_init[2:]])
        fz = self.frozen
        if v["truncated"] > self.TRUNCATED_MAX:              # 截断帧不足以约束尺寸与高度：只搜索位置与朝向
            self.frozen = {}
        try:
            alt, s_alt = self._search(seed, ev, rounds=3, scale=1.0)
        finally:
            self.frozen = fz
        n_alt = agree(alt)
        self.last["reseed"] = {"cur": n_cur, "alt": n_alt, "views": len(ev)}
        if n_alt <= n_cur:
            return False
        self.p, self.score = alt, s_alt
        self.h_fit = float(alt[5])
        self.open = self._open_ends(alt, ev)
        return True

    # ------------------------------------------------------------------ #
    def add(self, pose6, mask: np.ndarray, ignore: Optional[np.ndarray] = None) -> Optional[dict]:
        """加入一帧（法兰位姿、目标掩码），更新并返回估计；掩码为空或过小时不更新，返回上一次的估计（没有时为 None）。

        ignore：这一帧的夹爪遮挡区域（夹爪开度在途中变化时逐帧给出）；缺省用构造时的 ignore。
        """
        self.last = {"used": False, "why": None, "consist": None, "truncated": None, "pos_only": False, "reseeded": False}
        m = np.asarray(mask) > 0
        ign = self.ignore if ignore is None else np.asarray(ignore) > 0
        if ign is not None:
            m = m & ~ign
        if int(m.sum()) < 200:
            self.last["why"] = "small"
            return self.result() if self.views else None
        h_img, w_img = m.shape[:2]
        ys, xs = np.nonzero(m)
        x0, y0 = max(int(xs.min()) - self.MARGIN_PX, 0), max(int(ys.min()) - self.MARGIN_PX, 0)
        x1, y1 = min(int(xs.max()) + self.MARGIN_PX, w_img - 1), min(int(ys.max()) + self.MARGIN_PX, h_img - 1)
        keep = np.ones((y1 - y0 + 1, x1 - x0 + 1), bool) if ign is None else ~ign[y0:y1 + 1, x0:x1 + 1]
        hv = hl.View.wrist(self.cal, self.arm, pose6, m, ignore=ign)
        cam = np.linalg.inv(hv.T_cam_base)[:3, 3]
        g = hv.backproject(np.array([[xs.mean(), ys.mean()]]), self.p0 + 0.5 * self.p[5] * self.n, self.n)[0]
        d = cam - g
        off = float(np.degrees(np.arctan2(np.linalg.norm(d - (d @ self.n) * self.n), d @ self.n)))
        # m8 / keep8：裁剪框内的掩码（已去掉夹爪遮挡区）与夹爪遮挡区以外的区域，uint8（_ious 用）
        v = {"T": hv.T_cam_base, "o": np.array([x0, y0]), "m8": np.ascontiguousarray(m[y0:y1 + 1, x0:x1 + 1]).astype(np.uint8),
             "keep8": np.ascontiguousarray(keep).astype(np.uint8),
             "area": int(m.sum()), "size": (w_img, h_img), "hv": hv, "outline": hv.outline(120),
             "off_deg": off, "truncated": hv.occluded_fraction()}
        self.last["truncated"] = round(float(v["truncated"]), 3)
        if self.views and self.refined is None and self.frozen is None:
            # 这一帧在当前估计下起不了作用时，先判断不相符的是这一帧还是估计本身（_reseed）：视角数已达 CONSIST_VIEWS、重合度低于
            # CONSIST_MIN（下面的一致性检查将丢弃它）；或是截断帧（只搜索位置与朝向）且与估计的投影完全不相交（局部搜索没有梯度）
            ci0 = self._iou(self.p, [v])
            cut = v["truncated"] > self.TRUNCATED_MAX and len(self.views) >= 2
            if (len(self.views) >= self.CONSIST_VIEWS and ci0 < self.CONSIST_MIN) or (cut and ci0 <= 0.0):
                g0 = hv.backproject(np.array([[xs.mean(), ys.mean()]]), self.p0 + 0.5 * self.p_init[5] * self.n, self.n)[0]
                self.last["reseeded"] = self._reseed(v, g0)
        if v["truncated"] > self.TRUNCATED_MAX and len(self.views) >= 2:
            # 截断帧（目标被夹爪或图像边界截断）：轮廓拟合把夹爪遮挡与裁剪框外的部分当作未知，截断帧仍能约束位置与朝向，但不足以约束
            # 尺寸与高度。只按它更新位置与朝向（不加入视角列表，尺寸与高度不变），记 pos_only。此前整帧丢弃：2026-11-17 益达瓶在右臂远端、
            # 倾斜 45° 接近，跟踪初始化完成时瓶子已贴着手指，之后 23 帧全部丢弃，位置停在头部给出的值（偏 4.7 cm），夹在瓶子前方。
            # 离线重放这些帧：截断帧参与全部 6 个量时中心偏 1.1 cm、高度估为 15.2 cm（实际 8.9 cm）
            self.last["why"] = "truncated"
            if len(self.views) >= self.CONSIST_VIEWS:
                ci = self._iou(self.p, [v])
                self.last["consist"] = round(float(ci), 3)
                if ci < self.CONSIST_MIN:
                    return self.result()
            fz, self.frozen = self.frozen, (self.frozen if self.frozen is not None else {})    # _search 只搜索位置与朝向
            try:
                self.p, self.score = self._search(self.p, self._select(self.views) + [v], rounds=2, scale=0.5)
            finally:
                self.frozen = fz
            self.last["pos_only"] = True
            return self.result()
        if len(self.views) >= self.CONSIST_VIEWS:
            ci = self._iou(self.p, [v])
            if self.refined is not None:
                ci = max(ci, self._iou(self.refined["p"], [v]))
            self.last["consist"] = round(float(ci), 3)
            if ci < self.CONSIST_MIN:
                self.last["why"] = "inconsistent"
                return self.result()
        self.views.append(v)
        self.last["used"] = True
        first = len(self.views) == 1
        sel = self._select(self.views)
        self.p, self.score = self._search(self.p, sel, rounds=5 if first else 3, scale=1.0 if first else 0.5)
        self.h_fit = float(self.p[5])
        self.open = self._open_ends(self.p, sel)
        r = self._refine()
        if r is not None:
            self.refined = r
        return self.result()

    def freeze(self):
        """冻结长、宽、高度（取当前结果）；之后的坐标搜索只调整中心与朝向。"""
        r = self.result()
        self.frozen = {k: r[k] for k in ("length", "width", "height", "height_top", "height_upper", "length_open", "width_open")}

    def spread_deg(self) -> float:
        """各视角视线方向（相机光心 → 当前估计的中心）两两之间的最大夹角 °。

        斜视角下图像纵向长度 ≈ 深度 × sin(俯仰角) + 高度 × cos(俯仰角)：同一方向的视角无法区分高度与深度。
        两个视角的视线夹角为 Δ 时，两者的方程组的条件与 sin Δ 成正比，夹角越大，高度、深度、宽度越能同时确定。
        """
        if len(self.views) < 2:
            return 0.0
        c = self.p0 + self.p[0] * self.e1 + self.p[1] * self.e2 + 0.5 * self.p[5] * self.n
        d = np.array([np.linalg.inv(v["T"])[:3, 3] - c for v in self.views])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        cosmin = float(np.clip((d @ d.T).min(), -1.0, 1.0))
        return float(np.degrees(np.arccos(cosmin)))

    def nadir_result(self, height: float, height_upper: float) -> Optional[dict]:
        """没有倾斜视角时（在观察位才开始跟踪）的估计：最接近正上方且轮廓完整的一帧在给定高度上的外接矩形。
        高度与高度上界由调用者给出（模型给的范围）；没有合格的俯视帧时返回 None。"""
        cand = [v for v in self.views if v["off_deg"] <= self.NADIR_MAX_DEG and v["truncated"] <= self.TRUNCATED_MAX]
        if not cand:
            return None
        r = self.result(self._rect_at(min(cand, key=lambda v: v["off_deg"]), float(height)))
        r.update({"height_upper": max(float(height_upper), float(height)), "height_top": float(height), "refined": False,
                  "length_open": False, "width_open": False})    # 轮廓完整的俯视帧：四个端都看得到
        return r

    def result(self, p=None) -> dict:
        """当前估计。refined 为 True 时长、宽、朝向、中心、高度来自俯视帧，否则来自 6 个量的整体拟合。
        length_open / width_open：该维至少有一端没有被任何视角约束（在图像边界以外或夹爪遮挡之下），此时该维的值是看得到的范围
        与初值中较大者，不是测得的尺寸（真实尺寸的上界未知）；为 False 时误差的典型值为 size_tol。俯视帧（轮廓完整）给出的结果两维都为 False。"""
        fitted = p is None and self.refined is None          # 结果取自整体拟合 self.p：端部是否被约束见 self.open
        if p is None:
            p = self.refined["p"] if self.refined is not None else self.p
        ax = np.cos(p[2]) * self.e1 + np.sin(p[2]) * self.e2
        length, width = float(p[3]), float(p[4])
        l_open, w_open = (bool(self.open[:2].any()), bool(self.open[2:].any())) if fitted else (False, False)
        if width > length:
            length, width, ax = width, length, np.cross(self.n, ax)
            l_open, w_open = w_open, l_open
        centre = self.p0 + p[0] * self.e1 + p[1] * self.e2
        height = float(p[5])
        r = {"centre": centre, "axis": ax, "length": length, "width": width, "height": height,
             "height_upper": max(height, self.h_fit) + self.UPPER_MARGIN, "height_top": max(height, self.h_fit),
             "refined": self.refined is not None, "spread_deg": self.spread_deg(),
             "score": float(self.refined["score"] if self.refined is not None else self.score), "n_views": len(self.views),
             "fit_centre": self.p0 + self.p[0] * self.e1 + self.p[1] * self.e2, "fit_height": self.h_fit, "frozen": self.frozen is not None,
             "length_open": l_open, "width_open": w_open, "size_tol": self.SIZE_TOL}
        if self.frozen is not None:
            r.update(self.frozen)
        return r
