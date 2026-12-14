"""合成世界的独立判定（test_run.World 与 test_approach.install 共用）及判定本身的单元测试。

两项判定只用合成世界中物体的真实外形与 Mock 机械臂实际执行的运动，不用被测程序的模型（已登记的障碍物表、估计的尺寸与高度、
grasp_height / tip_overlap 等）：

    碰撞判定   Mock 后端每次仿真推进（MockBackend._advance：各关节以相同角速度各自趋向目标、先到先停，夹爪匀速）的起止状态与
               目标被逐次记录，按同一运动规律重建为连续轨迹后沿关节路径取样。每个样本做正运动学，检查夹爪（两指、本体、腕部相机）
               与被夹持物体是否进入场景实体（其余物体、容器的真实外形、已放入的物体、桌面）。取样间隔按当前样本到场景的距离自适应：
               远离物体时放宽，接近时不超过 STEP_MIN（关节变化的最大值；夹爪上各点在相邻样本之间的位移不超过 R_SUM × STEP_MIN）。
               记录在运动线程中只做数组复制，检查在世界状态变化之前（闭合、松开）与测试结束时成批执行，不改变运动的时序。
               流式下发的运动（MockBackend.send_joints 的 "js"：关节角直接置为目标，不经过 _advance）每一步另记为一段“当前 → 目标”的
               运动（2026-11-21 起；此前没有记录，托盘的直线下放 / 退回 / 立起转腕不在判定之内）
    夹取判定   夹爪静止时收到闭合指令：两指之间有物体，物体在开合方向上的截面落在张开的两指之间、每指与物体侧面的竖直重叠不少于
               need_overlap(厚度)、物体宽于夹紧目标时判为夹到：两指停在物体宽度处（Mock 夹爪的开度被物体挡住），物体移到两指中间
               （平行夹爪对中）并随夹爪刚性运动；否则两指闭合到目标（夹持力读数为 0，与实机没夹到时的读数形式相同）
    释放       夹持物体时收到更宽的开合指令即松开：物体从松开时的位姿转正（最接近竖直的一条棱转到竖直），再竖直下落到支撑面
               （桌面、容器的内底、格的内底、托盘 / 收纳盒顶面、其他物体的顶面）

几何：夹爪尺寸取 motion 中的常数（FINGER_T / FINGER_W / FINGER_LEN / BODY_BACK / BODY_HALF / BODY_DEPTH / CAM_R），按长方体（手指、
本体）与球（腕部相机）计，表面取样；不含 motion.grip_points 的采样余量（FINGER_RV 等）。法兰系：接近方向 a = 第 1 列、b = 第 2 列、
开合方向 c = 第 3 列；TCP 在指尖最下沿两指中间。

允许的接触：被夹持物体与两指（不检查）；没夹到时两指与该物体之间（到两指重新张开超过物体宽度为止）；松开时被夹持物体与它落入的
容器之间（松开时仍在接触、深度不超过 RELEASE_TOUCH）。其余穿透深度超过 TOL 的接触记为碰撞事件。

不模拟：摩擦与滑动、物体被推动或碰倒、物体之间的碰撞、夹持力的大小。

    cd rb && uv run --no-project --python 3.11 --with numpy --with opencv-python-headless --with pytest python -m pytest test_judge.py -q
"""

from __future__ import annotations

import threading
import time

import numpy as np

from motion import BODY_BACK, BODY_DEPTH, BODY_HALF, CAM_R, FINGER_LEN, FINGER_T, FINGER_W

TOL = 0.002                # 穿透深度超过该值记为碰撞 m（不足者视为贴合：取样与几何近似的毫米级误差）
RELEASE_TOUCH = 0.005      # 松开时被夹持物体与它落入的容器之间允许的接触深度 m
STEP_MIN = 0.001           # 关节路径取样间隔的下限（各关节变化的最大值）rad
STEP_MAX = 0.05            # 取样间隔的上限 rad
R_SUM = 2.6                # 关节变化（各关节变化的最大值）1 rad 时 TCP、夹爪本体角点、相机光心位移的上界 m（Nero 两臂随机构型下
#                            各关节雅可比列范数之和的最大值 2.55 m）
W_ROT = 7.0                # 末端转角相对关节变化（各关节变化的最大值）的上界倍数：被夹持物体上距 TCP d 处的点另加 W_ROT × d
GRIP_RATE = 0.5            # MockBackend 夹爪的开合速度 m/s（与 MockBackend._advance 中的常数相同）
OVERLAP_MIN = 0.004        # 夹到所需的手指与物体侧面竖直重叠的下限 m
OVERLAP_CAP = 0.01         # 所需重叠按物体厚度的一半计，不超过该值 m
OVERLAP_STRIP = 0.25       # 竖直重叠按手指宽度中间一半（|b| ≤ OVERLAP_STRIP × FINGER_W）的接触计
STILL = 0.02               # 关节目标与当前值之差不超过该值（rad）视为静止（robot_utils 的到位判据 joint_tolerance 为 0.01 rad）
CONTAINERS = ("basket", "tray", "organizer")
PARTS = ("手指", "夹爪本体", "腕部相机", "被夹持物体")


def need_overlap(thickness: float) -> float:
    """夹到所需的每指与物体侧面的竖直重叠 m：max(OVERLAP_MIN, min(厚度 / 2, OVERLAP_CAP))。

    厚度的一半针对薄物体：边缘圆滑的薄物体只被两指夹住上半部时，闭合后从两指下方滑出（2026-11-19 小遥控器厚约 0.9 cm，倾斜 15° / 30°
    抓取时指尖离桌面 7.6 / 10 mm，两次滑脱）；4 mm 为手指能可靠夹持的最小接触高度。厚物体（≥ 2 cm）只要求接触伸到顶边以下 1 cm：
    已越过常见物体的圆角，不再按厚度的一半要求（否则从顶部附近夹住的高物体（水瓶 20 cm）要求 10 cm，超过手指长度 7.5 cm）。"""
    return max(OVERLAP_MIN, min(0.5 * float(thickness), OVERLAP_CAP))


# ---------------------------------------------------------------- 取样 ----
def _ticks(lo: float, hi: float, step: float) -> np.ndarray:
    k = max(int(np.ceil((hi - lo) / step - 1e-9)), 1)
    return np.linspace(lo, hi, k + 1)


def box_surface(half, step: float) -> np.ndarray:
    """中心在原点、半尺寸 half 的轴对齐长方体表面上的点（间隔不超过 step，含棱与角）。"""
    half = np.asarray(half, float)
    ax = [_ticks(-h, h, step) for h in half]
    out = []
    for k in range(3):
        i, j = [x for x in range(3) if x != k]
        g0, g1 = np.meshgrid(ax[i], ax[j], indexing="ij")
        for s in (-half[k], half[k]):
            P = np.zeros((g0.size, 3))
            P[:, i], P[:, j], P[:, k] = g0.ravel(), g1.ravel(), s
            out.append(P)
    return np.unique(np.vstack(out).round(9), axis=0)


def sphere_surface(k: int = 160) -> np.ndarray:
    """单位球面上近似均匀的 k 个点（斐波那契点阵）。"""
    i = np.arange(k) + 0.5
    phi, th = np.arccos(1.0 - 2.0 * i / k), np.pi * (1.0 + 5 ** 0.5) * i
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def _tf(T, P) -> np.ndarray:
    return np.asarray(P, float) @ T[:3, :3].T + T[:3, 3]


def translation(v) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = v
    return T


# ---------------------------------------------------------------- 实体 ----
class Box:
    """有向长方体：中心 c、三个轴 R（列）、半尺寸 half。场景物体与被夹持物体的真实外形（合成世界生成点云所用的长方体）。"""

    kind = "object"

    def __init__(self, c, R, half, name: str = "", kind: str = "object"):
        self.c, self.R, self.half = np.asarray(c, float), np.asarray(R, float), np.asarray(half, float)
        self.name, self.kind = name, kind
        self.r = float(np.linalg.norm(self.half))

    @staticmethod
    def on_table(foot, d1, n, length: float, width: float, height: float, name: str = "", kind: str = "object") -> "Box":
        """底面中心在 foot（桌面上）、长边方向 d1 的长方体（与 test_hull.box 的约定相同：长 × 宽 × 高沿 d1、n × d1、n）。"""
        n = np.asarray(n, float)
        d1 = np.asarray(d1, float) - (np.asarray(d1, float) @ n) * n
        d1 /= np.linalg.norm(d1)
        return Box(np.asarray(foot, float) + 0.5 * height * n, np.column_stack([d1, np.cross(n, d1), n]),
                   [0.5 * length, 0.5 * width, 0.5 * height], name, kind)

    def moved(self, T) -> "Box":
        return Box(T[:3, :3] @ self.c + T[:3, 3], T[:3, :3] @ self.R, self.half, self.name, self.kind)

    def local(self, P) -> np.ndarray:
        return (np.asarray(P, float).reshape(-1, 3) - self.c) @ self.R

    def depth(self, P) -> np.ndarray:
        """各点进入盒内的深度（到最近表面的距离），盒外为 0。"""
        m = self.half - np.abs(self.local(P))
        return np.where((m > 0).all(axis=1), m.min(axis=1), 0.0)

    def gap(self, p, r: float) -> float:
        """球（中心 p、半径 r）到盒的距离（相交时为 0）。"""
        d = np.maximum(np.abs(self.local(p)[0]) - self.half, 0.0)
        return max(float(np.linalg.norm(d)) - float(r), 0.0)

    def surface(self, step: float) -> np.ndarray:
        return box_surface(self.half, step) @ self.R.T + self.c

    def support(self, P, n, p0) -> np.ndarray:
        """P 处（只用水平位置）该盒顶面的高度；盒的一个轴不接近竖直、或不在其上方时为 −inf。"""
        P = np.asarray(P, float).reshape(-1, 3)
        k = int(np.argmax(np.abs(self.R.T @ n)))
        if abs(float(self.R[:, k] @ n)) < 0.99:
            return np.full(len(P), -np.inf)
        o = [i for i in range(3) if i != k]
        L = self.local(P)
        inside = (np.abs(L[:, o[0]]) < self.half[o[0]]) & (np.abs(L[:, o[1]]) < self.half[o[1]])
        top = float((self.c - p0) @ n) + self.half[k]
        return np.where(inside, top, -np.inf)


class Holed:
    """底面在桌面上的长方体外形减去自上而下开口的格（从各自的内底贯通到顶面）：托盘（带模型）与没有模型的收纳盒的真实外形。
    顶面为平面 h = top[0] + top[1]·x + top[2]·y（x、y 为外形系水平坐标 m，原点在外形中心）。cavities：[{"shape": "rect" | "round",
    "c": 开口中心（桌面上的点）, "axis": 长边方向, "length", "width": 开口尺寸 m（圆形取 length 为直径）, "floor": 内底高度 m}]。"""

    def __init__(self, name: str, kind: str, foot, xdir, n, p0, length: float, width: float, top, cavities):
        self.name, self.kind = name, kind
        self.n, self.p0 = np.asarray(n, float), np.asarray(p0, float)
        x = np.asarray(xdir, float) - (np.asarray(xdir, float) @ self.n) * self.n
        self.x = x / np.linalg.norm(x)
        self.y = np.cross(self.n, self.x)
        self.foot, self.L2, self.W2 = np.asarray(foot, float), 0.5 * float(length), 0.5 * float(width)
        self.top = tuple(float(v) for v in top)
        hmax = self.top[0] + abs(self.top[1]) * self.L2 + abs(self.top[2]) * self.W2
        self.bbox = Box.on_table(self.foot, self.x, self.n, length, width, hmax)
        self.cav = []
        for cv in cavities:
            d = np.asarray(cv["c"], float) - self.foot
            ax = np.asarray(cv["axis"], float)
            self.cav.append({"x": float(d @ self.x), "y": float(d @ self.y), "u": (float(ax @ self.x), float(ax @ self.y)),
                             "round": cv["shape"] == "round", "hl": 0.5 * float(cv["length"]), "hw": 0.5 * float(cv["width"]),
                             "floor": float(cv["floor"])})

    def _xyh(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        d = P - self.foot
        return d @ self.x, d @ self.y, (P - self.p0) @ self.n

    def _cav_xy(self, cv, x, y):
        """格 cv 的开口内（水平）与到开口边界的水平距离（开口外为正）。"""
        dx, dy = x - cv["x"], y - cv["y"]
        if cv["round"]:
            rr = np.hypot(dx, dy)
            return rr < cv["hl"], rr - cv["hl"]
        u = dx * cv["u"][0] + dy * cv["u"][1]
        v = -dx * cv["u"][1] + dy * cv["u"][0]
        du, dv = np.abs(u) - cv["hl"], np.abs(v) - cv["hw"]
        return (du < 0) & (dv < 0), np.hypot(np.maximum(du, 0.0), np.maximum(dv, 0.0))

    def depth(self, P) -> np.ndarray:
        x, y, h = self._xyh(P)
        top = self.top[0] + self.top[1] * x + self.top[2] * y
        dep = np.minimum.reduce([self.L2 - np.abs(x), self.W2 - np.abs(y), h, top - h])
        solid = dep > 0
        for cv in self.cav:
            in_xy, d_wall = self._cav_xy(cv, x, y)
            above = h > cv["floor"]
            solid &= ~(in_xy & above)
            dep = np.minimum(dep, np.where(above, d_wall, np.where(in_xy, cv["floor"] - h, np.hypot(d_wall, cv["floor"] - h))))
        return np.where(solid, dep, 0.0)

    def gap(self, p, r: float) -> float:
        return self.bbox.gap(p, r)

    def support(self, P, n=None, p0=None) -> np.ndarray:
        x, y, _ = self._xyh(P)
        inside = (np.abs(x) < self.L2) & (np.abs(y) < self.W2)
        out = self.top[0] + self.top[1] * x + self.top[2] * y
        for cv in self.cav:
            out = np.where(self._cav_xy(cv, x, y)[0], cv["floor"], out)
        return np.where(inside, out, -np.inf)


class OpenBox:
    """敞口的篓子：四面壁（厚 wall），没有单独的内底（物体落到桌面上）。"""

    def __init__(self, name: str, foot, xdir, n, length: float, width: float, height: float, wall: float = 0.005):
        self.name, self.kind = name, "basket"
        n = np.asarray(n, float)
        x = np.asarray(xdir, float) - (np.asarray(xdir, float) @ n) * n
        x /= np.linalg.norm(x)
        y = np.cross(n, x)
        foot = np.asarray(foot, float)
        self.walls = [Box.on_table(foot + s * (0.5 * length - 0.5 * wall) * x, x, n, wall, width, height) for s in (-1, 1)] + \
                     [Box.on_table(foot + s * (0.5 * width - 0.5 * wall) * y, x, n, length, wall, height) for s in (-1, 1)]
        self.bbox = Box.on_table(foot, x, n, length, width, height)

    def depth(self, P) -> np.ndarray:
        return np.max([w.depth(P) for w in self.walls], axis=0)

    def gap(self, p, r: float) -> float:
        return min(w.gap(p, r) for w in self.walls)

    def support(self, P, n, p0) -> np.ndarray:
        return np.max([w.support(P, n, p0) for w in self.walls], axis=0)


class Solid:
    """场景中的一件物体：由若干长方体组成（合成螺丝刀为柄与杆两段），名称与类别相同。"""

    def __init__(self, name: str, boxes, kind: str = "object"):
        self.name, self.kind, self.boxes = name, kind, list(boxes)

    def depth(self, P) -> np.ndarray:
        return np.max([b.depth(P) for b in self.boxes], axis=0)

    def gap(self, p, r: float) -> float:
        return min(b.gap(p, r) for b in self.boxes)

    def support(self, P, n, p0) -> np.ndarray:
        return np.max([b.support(P, n, p0) for b in self.boxes], axis=0)


class Table:
    name, kind = "桌面", "table"

    def __init__(self, n, p0):
        self.n, self.p0 = np.asarray(n, float), np.asarray(p0, float)

    def depth(self, P) -> np.ndarray:
        return np.maximum(-((np.asarray(P, float).reshape(-1, 3) - self.p0) @ self.n), 0.0)

    def gap(self, p, r: float) -> float:
        return max(float((np.asarray(p, float).reshape(3) - self.p0) @ self.n) - float(r), 0.0)

    def support(self, P, n=None, p0=None) -> np.ndarray:
        return np.zeros(len(np.asarray(P, float).reshape(-1, 3)))


def cylinder(foot, n, diameter: float, height: float, name: str = "") -> list:
    """竖直圆柱（底面中心 foot）的近似：8 个内接于圆的长方体（0.98 d × 0.19 d，每 22.5° 一个）之并，各方向的半径为圆半径的 0.98 ~ 1.0 倍。"""
    n = np.asarray(n, float)
    e1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return [Box.on_table(foot, np.cos(a) * e1 + np.sin(a) * e2, n, 0.98 * diameter, 0.19 * diameter, height, name)
            for a in np.radians(np.arange(8) * 22.5)]


def box_from_points(pts, n, p0, name: str = "") -> Box:
    """由竖直棱柱状物体的点云求其外形长方体：水平投影的最小外接矩形 × 高度范围（test_hull.box 生成的点云下为精确值）。"""
    import cv2

    pts = np.asarray(pts, float).reshape(-1, 3)
    n = np.asarray(n, float)
    e1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    h = (pts - p0) @ n
    (cx, cy), (w, l), ang = cv2.minAreaRect(np.column_stack([pts @ e1, pts @ e2]).astype(np.float32))
    a = np.radians(ang)
    d1 = np.cos(a) * e1 + np.sin(a) * e2
    base = cx * e1 + cy * e2
    base = base + (float((p0 - base) @ n) + float(h.min())) * n
    return Box.on_table(base, d1, n, max(float(w), 1e-3), max(float(l), 1e-3), max(float(h.max() - h.min()), 1e-3), name)


# ---------------------------------------------------------------- 夹爪 ----
class Gripper:
    """夹爪的真实外形在法兰系中的表面取样（两指 2.5 mm、本体 5 mm、相机球面 160 点）与各部位的包围球。"""

    def __init__(self, cal, arm: str):
        self.t = np.asarray(cal.tcp[arm], float)
        # 一根手指：a ∈ [−FINGER_LEN, 0]、b ∈ ±FINGER_W / 2、c ∈ [0, FINGER_T]（按两指间距 w 平移到 ±w / 2 之外）
        self.finger = box_surface([0.5 * FINGER_LEN, 0.5 * FINGER_W, 0.5 * FINGER_T], 0.0025) + [-0.5 * FINGER_LEN, 0.0, 0.5 * FINGER_T]
        self.f_r = float(np.linalg.norm([0.5 * FINGER_LEN, 0.5 * FINGER_W, 0.5 * FINGER_T]))
        bc = self.t + [-(FINGER_LEN + 0.5 * BODY_BACK), 0.0, 0.0]
        self.body = box_surface([0.5 * BODY_BACK, BODY_DEPTH, BODY_HALF], 0.005) + bc
        self.body_c, self.body_r = bc, float(np.linalg.norm([0.5 * BODY_BACK, BODY_DEPTH, BODY_HALF]))
        self.cam_c = np.asarray(cal.T_flange_cam[arm], float)[:3, 3]
        self.cam = sphere_surface() * CAM_R + self.cam_c

    def parts(self, T, w: float) -> list:
        """法兰位姿 T（4 × 4，世界系）、两指间距 w 时的各部位：[(部位, 包围球中心, 半径, () → 表面点), ...]。"""
        out = []
        for s in (1.0, -1.0):
            cf = self.t + [-0.5 * FINGER_LEN, 0.0, s * (0.5 * w + 0.5 * FINGER_T)]
            out.append(("手指", _tf(T, cf[None])[0], self.f_r,
                        lambda s=s: _tf(T, self.t + self.finger * [1.0, 1.0, s] + [0.0, 0.0, s * 0.5 * w])))
        out.append(("夹爪本体", _tf(T, self.body_c[None])[0], self.body_r, lambda: _tf(T, self.body)))
        out.append(("腕部相机", _tf(T, self.cam_c[None])[0], CAM_R, lambda: _tf(T, self.cam)))
        return out


# ---------------------------------------------------------------- 夹取 ----
def grasp_contact(T, tcp_f, w0: float, close_w: float, P, n, p0) -> dict:
    """夹爪在法兰位姿 T（世界系）、两指间距 w0 时闭合到 close_w，物体表面点 P（世界系，间隔约 1 mm）的接触判定。

    两指内侧面的扫掠区（pad）：a ∈ [−FINGER_LEN, 0]、|b| ≤ FINGER_W / 2（相对 TCP）。物体落在 pad 内的点在开合方向上的范围
    [c_lo, c_hi] 即两指闭合后的接触位置；夹到的条件：
      1. 截面落在张开的两指之间：−w0 / 2 ≤ c_lo、c_hi ≤ w0 / 2（容差 1 mm）。超出时手指落在物体上（不是从两侧夹住）
      2. 物体宽度 c_hi − c_lo 大于夹紧目标 close_w：否则两指合到目标仍未接触，没有夹持力
      3. 每指与物体侧面的竖直重叠（接触带内、手指宽度中间一半的点的高度范围）不少于 need_overlap(厚度)。只取中间一半：倾斜时手指两侧的
         指尖一高一低，只有低的一角伸到物体侧面不算夹住；物体侧面为竖直线接触（圆柱）时按该线在手指中部的长度计
    返回 {"in_pad", "grasped", "why", "width", "c_lo", "c_hi", "overlap": [+c 一侧, −c 一侧], "need", "dist"}。"""
    T = np.asarray(T, float)
    R = T[:3, :3]
    t = R @ np.asarray(tcp_f, float) + T[:3, 3]
    P = np.asarray(P, float).reshape(-1, 3)
    d = P - t
    a, b, c = d @ R[:, 0], d @ R[:, 1], d @ R[:, 2]
    pad = (a <= 0.0005) & (a >= -FINGER_LEN) & (np.abs(b) <= 0.5 * FINGER_W)
    out = {"in_pad": bool(pad.any()), "grasped": False, "why": "", "width": 0.0, "overlap": [0.0, 0.0], "need": 0.0,
           "dist": float(np.linalg.norm(d[pad], axis=1).min()) if pad.any() else float("inf")}
    if not pad.any():
        out["why"] = "两指之间没有物体"
        return out
    c_lo, c_hi = float(c[pad].min()), float(c[pad].max())
    h = (P - np.asarray(p0, float)) @ np.asarray(n, float)
    need = need_overlap(float(h.max() - h.min()))
    ov = []
    for ce in (c_hi, c_lo):
        sel = pad & (np.abs(c - ce) <= 0.0015) & (np.abs(b) <= OVERLAP_STRIP * FINGER_W)
        ov.append(float(h[sel].max() - h[sel].min()) if sel.sum() >= 2 else 0.0)
    out.update(c_lo=c_lo, c_hi=c_hi, width=c_hi - c_lo, overlap=ov, need=need)
    if c_hi > 0.5 * w0 + 0.001 or c_lo < -0.5 * w0 - 0.001:
        out["why"] = (f"物体在开合方向上的截面 [{c_lo * 1e3:.1f}, {c_hi * 1e3:.1f}] mm 超出张开的两指 ±{0.5 * w0 * 1e3:.1f} mm"
                      "（手指落在物体上，不是从两侧夹住）")
    elif c_hi - c_lo <= close_w + 0.0005:
        out["why"] = f"物体宽 {(c_hi - c_lo) * 1e3:.1f} mm，不大于夹紧目标 {close_w * 1e3:.1f} mm：两指合到目标仍未接触"
    elif min(ov) < need:
        out["why"] = f"手指与物体侧面的竖直重叠 {ov[0] * 1e3:.1f} / {ov[1] * 1e3:.1f} mm，少于 {need * 1e3:.1f} mm（夹住上沿后滑脱）"
    else:
        out["grasped"] = True
    return out


SQUARE_MIN, SQUARE_MAX = np.radians(5.0), np.radians(45.0)   # 带正：指面法向与物体侧面法向的夹角在该范围内时物体被转到贴住指面
SQUARE_RATIO = 1.3                 # 带正只对被夹的一对侧面较长的长方体发生：沿侧面的尺寸不小于两侧面间距的该倍数


def square_up(T, tcp, boxes, n):
    """平行夹爪闭合时把偏斜的长方体带正的刚体变换（世界系 4 × 4）；不发生带正时返回 None。条件：物体是单个长方体、一个轴竖直（平放在
    桌面上）、夹爪自上而下（接近方向与竖直向下的夹角不超过 60°）；物体的两个水平轴中与开合方向更接近的一个（被夹的一对侧面的法向）与开合
    方向的水平夹角在 SQUARE_MIN ~ SQUARE_MAX 之间，且另一个水平轴上的尺寸不小于它的 SQUARE_RATIO 倍（长侧面被夹）。变换为绕过 TCP 的
    竖直轴把该侧面法向转到开合方向上。合成世界此前按刚体保持原朝向：偏斜夹持（poses.SKEW_DEVS）在实机上会被带正，朝向与两指间距随之改变。"""
    if len(boxes) != 1:
        return None
    b, n = boxes[0], np.asarray(n, float)
    R = np.asarray(T, float)[:3, :3]
    if float(-R[:, 0] @ n) < 0.5:
        return None
    k = int(np.argmax(np.abs(b.R.T @ n)))
    if abs(float(b.R[:, k] @ n)) < 0.99:
        return None
    c = R[:, 2] - (R[:, 2] @ n) * n
    if np.linalg.norm(c) < 0.5:
        return None
    c /= np.linalg.norm(c)
    i, j = [m for m in range(3) if m != k]
    if abs(float(b.R[:, i] @ c)) < abs(float(b.R[:, j] @ c)):
        i, j = j, i                                              # i：被夹的一对侧面的法向
    if b.half[j] < SQUARE_RATIO * b.half[i]:
        return None
    u = b.R[:, i] * (1.0 if float(b.R[:, i] @ c) >= 0 else -1.0)
    u = u - (u @ n) * n
    u /= np.linalg.norm(u)
    ang = float(np.arctan2(float(np.cross(u, c) @ n), float(u @ c)))
    if not SQUARE_MIN <= abs(ang) <= SQUARE_MAX:
        return None
    import cv2

    Rz = cv2.Rodrigues(n * ang)[0]
    Tq = np.eye(4)
    Tq[:3, :3] = Rz
    Tq[:3, 3] = np.asarray(tcp, float) - Rz @ np.asarray(tcp, float)
    return Tq


WALL_SHIFT = 0.05                  # 松开后转正时，下端已在格内的物体被格壁推回开口内的水平位移上限 m（settle）


def settle(boxes, supports, n, p0) -> np.ndarray:
    """松开后的落点：最大的长方体中最接近竖直的一条棱转到竖直（绕其中心），再整体竖直下落到支撑面（supports 各自的 support）。
    只下落不上抬：底面已有一部分低于其下方的支撑面（物体卡在开口处）时保持松开时的高度。返回作用于松开时位姿的刚体变换（4 × 4）。
    格壁的约束：松开时物体的最低点已低于周围的沿口（下端在格内）时，转正不能使底面越到沿口上方。转正后底面有一部分压在高于“松开时
    最低点”的支撑面上（格壁）时，把物体水平平移回开口内（WALL_SHIFT 以内位移最小者，步长 2 mm），再下落；找不到这样的位移时不平移。
    绕中心转正会使下端横移“半长 × sin 倾角”：下端已在格内的物体实际被格壁挡住，不会出现在沿口上方（此前这种情形判为卡在开口处）。
    在沿口上方松开的物体不受此约束（底面的一部分在开口以外时仍判为落在沿口上）。"""
    n, p0 = np.asarray(n, float), np.asarray(p0, float)
    main = max(boxes, key=lambda b: float(np.prod(b.half)))
    k = int(np.argmax(np.abs(main.R.T @ n)))
    v = main.R[:, k] * np.sign(float(main.R[:, k] @ n))
    axis, c = np.cross(v, n), float(v @ n)
    s = float(np.linalg.norm(axis))
    Rr = np.eye(3)
    if s > 1e-9:
        kx = axis / s
        K = np.array([[0, -kx[2], kx[1]], [kx[2], 0, -kx[0]], [-kx[1], kx[0], 0]])
        Rr = np.eye(3) + s * K + (1 - c) * K @ K
    T1 = np.eye(4)
    T1[:3, :3], T1[:3, 3] = Rr, main.c - Rr @ main.c
    bottom = []
    for b in boxes:
        S = b.moved(T1).surface(0.005)
        hh = (S - p0) @ n
        bottom.append(S[hh <= hh.min() + 0.001])
    B = np.vstack(bottom)
    hb = (B - p0) @ n
    sup_of = lambda P: np.max([np.asarray(sp.support(P, n, p0), float) for sp in supports], axis=0)  # noqa: E731
    sup = sup_of(B)
    shift = np.zeros(3)
    z_low = min(float(((b.surface(0.005) - p0) @ n).min()) for b in boxes)      # 松开时物体的最低点
    over = sup > hb + 1e-4
    if over.any() and float(sup[over].max()) > z_low + 0.002:                   # 底面压在比“松开时最低点”更高的支撑面上：格壁
        e1 = np.cross(n, [1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.cross(n, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        g = np.arange(-WALL_SHIFT, WALL_SHIFT + 1e-9, 0.002)
        cand = sorted(((float(np.hypot(u, v)), u, v) for u in g for v in g if np.hypot(u, v) <= WALL_SHIFT), key=lambda x: x[0])
        for _, u, v in cand[1:]:
            s_ = sup_of(B + u * e1 + v * e2)
            if not (s_ > hb + 1e-4).any():
                shift, sup = u * e1 + v * e2, s_
                break
    return translation(shift + min(float(np.max(sup - hb)), 0.0) * n) @ T1


# ---------------------------------------------------------------- 记录与判定 ----
class Judge:
    """碰撞判定与夹取判定（见模块说明）。安装在 svc 两条臂的 Mock 后端上（替换实例的 _advance、send_gripper 与 send_joints）。

    world_arm：场景坐标所在的基座系。scene() → 当前的场景实体（不含被夹持物体与桌面）；graspable() → {名称: [Box, ...]}（可被夹起的
    物体）。on_grasp(arm, 名称, T_shift, T)：夹到时调用（T 为夹到时的法兰位姿（场景基座系），T_shift 为物体对中的平移）；
    on_release(arm, 名称, T_settle, T)：松开时调用（T 为松开时的法兰位姿，T_settle 为松开时位姿 → 落定位姿的刚体变换）。"""

    def __init__(self, svc, world_arm: str, scene, graspable, on_grasp=None, on_release=None):
        self.svc, self.cal, self.W = svc, svc.calib, world_arm
        self.n = np.asarray(self.cal.table_n[world_arm], float)
        self.p0 = np.asarray(self.cal.table_p[world_arm], float)
        self.table = Table(self.n, self.p0)
        self.scene_fn, self.graspable_fn = scene, graspable
        self.on_grasp, self.on_release = on_grasp, on_release
        self.lock = threading.RLock()
        self.buf: list = []
        self.held: dict = {}                    # 臂 → 被夹持物体（法兰系中的外形、表面点、包围球）
        self.exempt: dict = {}                  # 臂 → [没夹到的物体, 两指闭合到该间距以下、再张开到该间距以上后解除豁免, 是否已闭合到该间距以下]
        self.events: list = []
        self.open: dict = {}
        self.grasps: list = []                  # 每次闭合的判定结果
        self.state: dict = {}
        self.samples, self.seconds = 0, 0.0
        self.t0 = time.monotonic()
        self.grip, self.fk, self.base = {}, {}, {}
        for arm in ("left", "right"):
            self._install(arm)

    # ---- 安装 ----
    def _install(self, arm: str):
        from robot_utils import ArmSide
        from robot_utils.ik.pinocchio_clik import PinocchioCLIK

        be = self.svc.arm(arm).backend
        m = PinocchioCLIK(ArmSide(arm), table_z=None)           # 与 test_approach.svc 中 read_pose 的运动学相同
        self.fk[arm] = lambda q, m=m: np.asarray(m.fk(np.asarray(q, float)[:7]).homogeneous, float)
        if arm == self.W:
            self.base[arm] = np.eye(4)
        else:                                                   # 该臂基座系 → 场景基座系
            P = self.cal.to_arm(arm, self.W, np.vstack([np.zeros(3), np.eye(3)]))
            B = np.eye(4)
            B[:3, :3], B[:3, 3] = (P[1:] - P[0]).T, P[0]
            self.base[arm] = B
        self.grip[arm] = Gripper(self.cal, arm)
        adv0, send0 = be._advance, be.send_gripper

        def advance(be=be, arm=arm, adv0=adv0):
            with self.lock:
                q0, g0, t_ = be._q.copy(), float(be._gripper), be._t
                tq, tg = be._q_target.copy(), float(be._gripper_target)
                adv0()
                dt = be._t - t_
                if dt > 0 and (np.any(be._q != q0) or be._gripper != g0):
                    self.buf.append((arm, q0, tq, be.max_joint_speed * be.speed_percent / 100.0 * dt, g0, tg, GRIP_RATE * dt,
                                     time.monotonic(), getattr(self.svc, "_motion_phase", None)))

        def send_gripper(width_m, be=be, arm=arm, send0=send0):
            with self.lock:
                be._advance()
            send0(self._gripper_cmd(arm, float(np.clip(width_m, 0.0, be.gripper_max_width_m))))

        sendj0 = be.send_joints

        def send_joints(joints7, mode, be=be, arm=arm, sendj0=sendj0):
            """流式下发（mode == "js"，robot_utils 的 move_l / move_path(continuous=True)）：Mock 后端把关节角直接置为目标，不经过 _advance
            的积分。把这一步记为一段运动（当前关节角 → 目标，一步走完）；否则流式执行的运动（托盘的直线下放 / 退回 / 立起转腕，以及按
            同步的关节空间直线执行的下探、抬起、搬运，motion.SYNC_MOVES）不在碰撞判定之内。"""
            with self.lock:
                if mode == "js":
                    be._advance()                               # 先记下此前按 _advance 积分的运动（夹爪开合等）
                    q0, g0 = be._q.copy(), float(be._gripper)
                    tq = np.asarray(joints7, float)[:7].copy()
                    step = float(np.max(np.abs(tq - q0)))
                    if step > 0:
                        self.buf.append((arm, q0, tq, step, g0, g0, 0.0, time.monotonic(), getattr(self.svc, "_motion_phase", None)))
                sendj0(joints7, mode)

        be._advance, be.send_gripper, be.send_joints = advance, send_gripper, send_joints

    def T_of(self, arm: str, q) -> np.ndarray:
        """关节角 q 时 arm 的法兰位姿（场景基座系）。"""
        return self.base[arm] @ self.fk[arm](q)

    # ---- 夹爪指令：夹到 / 松开 ----
    def _gripper_cmd(self, arm: str, w: float) -> float:
        be = self.svc.arm(arm).backend
        h = self.held.get(arm)
        if h is not None:
            if w <= h["width"] + 0.001:
                return h["width"]                               # 物体挡住两指
            self.flush()
            self._release(arm)
            return w
        if w < float(be._gripper) - 0.001 and float(np.max(np.abs(be._q_target - be._q))) < STILL:
            self.flush()
            r = self._grasp(arm, w)
            if r is not None and r["grasped"]:
                return max(w, r["width"])
        return w

    def _grasp(self, arm: str, close_w: float):
        be = self.svc.arm(arm).backend
        T = self.T_of(arm, be._q_target)                        # 静止时闭合：按到位后的构型（与当前值相差不超过 STILL）
        w0 = float(be._gripper)
        tcp = T[:3, :3] @ self.grip[arm].t + T[:3, 3]
        best = None
        for name, boxes in self.graspable_fn().items():
            if min(float(np.linalg.norm(b.c - tcp)) - b.r for b in boxes) > FINGER_LEN + FINGER_W:
                continue
            r = grasp_contact(T, self.grip[arm].t, w0, close_w, np.vstack([b.surface(0.001) for b in boxes]), self.n, self.p0)
            if r["in_pad"] and (best is None or r["dist"] < best[1]["dist"]):
                best = (name, r, boxes)
        if best is None:
            self.grasps.append({"arm": arm, "name": None, "grasped": False, "why": "两指之间没有物体",
                                "tcp_h": float((tcp - self.p0) @ self.n)})
            return None
        name, r, boxes = best
        # 偏斜夹持的带正：两指各以指面的一条边接触长方体的长侧面，闭合的力偶使物体绕竖直轴转到侧面贴住指面（见 square_up）。
        # 带正之前的接触在指面的边上（指面中部与侧面没有重叠），按带正之后的位姿判定是否夹到
        Tq = square_up(T, tcp, boxes, self.n)
        if Tq is not None:
            sq = [b.moved(Tq) for b in boxes]
            r2 = grasp_contact(T, self.grip[arm].t, w0, close_w, np.vstack([b.surface(0.001) for b in sq]), self.n, self.p0)
            if r2["grasped"]:
                boxes, r = sq, dict(r2, squared=True, width_before=r["width"])
            else:
                Tq = np.eye(4)
        else:
            Tq = np.eye(4)
        self.grasps.append(dict(r, arm=arm, name=name, tcp_h=float((tcp - self.p0) @ self.n)))
        if not r["grasped"]:
            print(f"合成世界：{arm} 在 {name} 处闭合没有夹到（TCP 离桌面 {self.grasps[-1]['tcp_h'] * 1e3:.1f} mm）：{r['why']}")
            self.exempt[arm] = [name, r["width"] + 0.002, False]
            return r
        Ts = translation(-0.5 * (r["c_lo"] + r["c_hi"]) * T[:3, 2])     # 平行夹爪对中：物体移到两指中间
        Ts_all = Ts @ Tq                                                  # on_grasp 作用于原位姿的物体：先带正、再对中
        Ti = np.linalg.inv(T)
        bw = [b.moved(Ts) for b in boxes]
        Pf = _tf(Ti, np.vstack([b.surface(0.003) for b in bw]))
        cf = 0.5 * (Pf.min(0) + Pf.max(0))
        self.held[arm] = {"name": name, "width": r["width"], "boxes": [b.moved(Ti) for b in bw], "P": Pf, "c": cf,
                          "r": float(np.linalg.norm(Pf - cf, axis=1).max()), "d": float(np.linalg.norm(Pf - self.grip[arm].t, axis=1).max())}
        if self.on_grasp is not None:
            self.on_grasp(arm, name, Ts_all, T)
        return r

    def _release(self, arm: str):
        be = self.svc.arm(arm).backend
        h = self.held.pop(arm)
        T = self.T_of(arm, be._q)
        bw = [b.moved(T) for b in h["boxes"]]
        Tr = settle(bw, list(self.scene_fn()) + [self.table], self.n, self.p0)
        for key, ev in list(self.open.items()):                  # 松开时仍在接触的、被夹持物体与它落入的容器：允许
            if key[0] == arm and key[1] == "被夹持物体":
                if ev["kind"] in CONTAINERS and ev["depth"] <= RELEASE_TOUCH:
                    ev["allowed"] = "松开时与落入的容器接触"
                self.events.append(self.open.pop(key))
        if self.on_release is not None:
            self.on_release(arm, h["name"], Tr, T)

    # ---- 轨迹取样与检查 ----
    def flush(self):
        """检查已记录、尚未检查的运动（按当时的世界状态：调用方在改变世界状态之前调用）。"""
        with self.lock:
            buf, self.buf = self.buf, []
        if not buf:
            return
        t_ = time.perf_counter()
        scene = list(self.scene_fn()) + [self.table]
        for rec in buf:
            self._walk(rec, scene)
        for arm, st in self.state.items():
            if st.get("pending"):
                self._eval(arm, st["q_end"], st["g_end"], st["t_end"], st["phase"], scene, st)
        self.seconds += time.perf_counter() - t_

    def _walk(self, rec, scene):
        arm, q0, tq, s, g0, tg, gs, t, phase = rec
        st = self.state.setdefault(arm, {})
        if "q_end" not in st or float(np.max(np.abs(q0 - st["q_end"]))) > 1e-6 or abs(g0 - st["g_end"]) > 1e-6:
            self._eval(arm, q0, g0, t, phase, scene, st)       # 新的起点：首次记录，或关节被直接设置（不是运动）
        dq, dg = tq - q0, tg - g0
        mq, mg = float(np.max(np.abs(dq))), abs(dg)
        pq = lambda u: min(u * s, mq)                           # noqa: E731  该段内的关节路径长度（各关节变化的最大值）
        pg = lambda u: min(u * gs, mg)                          # noqa: E731
        u = 0.0
        while True:
            uq = (pq(u) + st["next"] - st["acc"]) / s if s > 0 and pq(u) + st["next"] - st["acc"] <= min(s, mq) else np.inf
            ug = (pg(u) + st["gnext"] - st["gacc"]) / gs if gs > 0 and pg(u) + st["gnext"] - st["gacc"] <= min(gs, mg) else np.inf
            ue = min(uq, ug)
            if ue > 1.0:
                st["acc"] += pq(1.0) - pq(u)
                st["gacc"] += pg(1.0) - pg(u)
                break
            self._eval(arm, q0 + np.clip(dq, -ue * s, ue * s), g0 + float(np.clip(dg, -ue * gs, ue * gs)), t, phase, scene, st)
            u = ue
        st["q_end"], st["g_end"], st["t_end"], st["phase"] = q0 + np.clip(dq, -s, s), g0 + float(np.clip(dg, -gs, gs)), t, phase
        st["pending"] = st["acc"] > 0 or st["gacc"] > 0

    def _eval(self, arm, q, g, t, phase, scene, st):
        T = self.T_of(arm, q)
        parts = self.grip[arm].parts(T, g)
        h = self.held.get(arm)
        if h is not None:
            parts.append(("被夹持物体", _tf(T, h["c"][None])[0], h["r"], lambda: _tf(T, h["P"])))
        ex = self.exempt.get(arm)
        clear, hits, ex_gap = np.inf, {}, np.inf
        for part, c, r, pts in parts:
            P = None
            for sol in scene:
                if part == "手指" and ex is not None and sol.name == ex[0]:
                    ex_gap = min(ex_gap, sol.gap(c, r))
                    continue
                gp = sol.gap(c, r)
                clear = min(clear, gp)
                if gp > 0.0:
                    continue
                if P is None:
                    P = pts()
                d = float(np.max(sol.depth(P)))
                if d > TOL and d > hits.get((part, sol.name), (0.0,))[0]:
                    hits[(part, sol.name)] = (d, sol.kind)
        self.samples += 1
        tcp = T[:3, :3] @ self.grip[arm].t + T[:3, 3]
        for key, (d, kind) in hits.items():
            k2 = (arm,) + key
            ev = self.open.get(k2)
            if ev is None:
                self.open[k2] = {"arm": arm, "part": key[0], "object": key[1], "kind": kind, "t0": t - self.t0, "t1": t - self.t0,
                                 "depth": d, "phase": phase, "tcp_h": float((tcp - self.p0) @ self.n), "width": g,
                                 "holding": h["name"] if h is not None else None, "allowed": None}
            else:
                ev["t1"], ev["depth"] = t - self.t0, max(ev["depth"], d)
        for k2 in [k for k in self.open if k[0] == arm and k[1:] not in hits]:
            self.events.append(self.open.pop(k2))
        if ex is not None:
            ex[2] = ex[2] or g < ex[1]
            if ex[2] and (g >= ex[1] or ex_gap > 0.0):
                del self.exempt[arm]                            # 闭合之后两指重新张开超过物体宽度，或已离开该物体
        rr = R_SUM + (W_ROT * h["d"] if h is not None else 0.0)
        st["next"] = float(np.clip((clear - TOL) / rr, STEP_MIN, STEP_MAX))
        st["gnext"] = max(0.002, 2.0 * (clear - TOL))
        st["acc"] = st["gacc"] = 0.0
        st["pending"] = False

    # ---- 结果 ----
    def collisions(self, allow=()) -> list:
        """检查全部已记录的运动，返回不允许的碰撞事件。allow：允许的 (部位, 物体名称) 或物体名称。"""
        self.flush()
        for k2 in list(self.open):
            self.events.append(self.open.pop(k2))
        allow = set(allow)
        return [e for e in self.events if not e["allowed"] and e["object"] not in allow and (e["part"], e["object"]) not in allow]

    @staticmethod
    def describe(e: dict) -> str:
        hold = f"，夹着 {e['holding']}" if e.get("holding") else ""
        return (f"{e['t0']:.1f}~{e['t1']:.1f} s「{e['phase'] or '—'}」{e['arm']} {e['part']}进入 {e['object']} {e['depth'] * 1e3:.1f} mm"
                f"（TCP 高 {e['tcp_h'] * 1e3:.0f} mm，两指间距 {e['width'] * 1e3:.0f} mm{hold}）")

    def report(self, allow=()) -> str:
        bad = self.collisions(allow)
        return f"碰撞 {len(bad)} 次：" + "；".join(self.describe(e) for e in bad) if bad else "无碰撞"


class Bodies:
    """只有若干物体、没有容器的场景（test_approach.install 使用）：{名称: [Box, ...]}。物体被夹起后随夹爪运动，松开后按 settle 落定。"""

    def __init__(self, svc, world_arm: str, solids: dict):
        self.solids, self.held, self.held_f = dict(solids), {}, {}
        self.judge = Judge(svc, world_arm, self.scene, self.graspable, self.on_grasp, self.on_release)

    def scene(self) -> list:
        return [Solid(k, b) for k, b in self.solids.items() if k not in self.held.values()]

    def graspable(self) -> dict:
        return {k: b for k, b in self.solids.items() if k not in self.held.values()}

    def on_grasp(self, arm, name, Ts, T):
        self.held[arm] = name
        self.held_f[arm] = [b.moved(np.linalg.inv(T) @ Ts) for b in self.solids[name]]

    def on_release(self, arm, name, Tr, T):
        self.solids[name] = [b.moved(Tr @ T) for b in self.held_f.pop(arm)]
        self.held.pop(arm, None)


# ---------------------------------------------------------------- 单元测试（不需要机械臂） ----
def _tcp_frame(tilt_deg: float, h_tcp: float) -> np.ndarray:
    """接近方向朝下、绕开合方向（世界 x 轴，水平）倾斜 tilt_deg 的法兰位姿；法兰原点即 TCP，离桌面 h_tcp。"""
    t = np.radians(tilt_deg)
    c = np.array([1.0, 0.0, 0.0])
    a = np.array([0.0, np.sin(t), -np.cos(t)])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([a, np.cross(c, a), c]), [0.0, 0.0, h_tcp]
    return T


N0, P00 = np.array([0.0, 0.0, 1.0]), np.zeros(3)


def test_thin_object_tilted_grasp_slips():
    """薄物体（12 × 3.6 × 0.9 cm，2026-11-19 小遥控器）：竖直抓取、指尖降到桌面时夹到（重叠 9 mm）；倾斜 15° / 30°、TCP 离桌面
    7.6 / 10 mm（当时的 tilt_floor）时手指中部与侧面的重叠约 3 / 2 mm（少于 4.5 mm），判为没夹到。开合方向横跨 3.6 cm 的宽度。"""
    P = Box.on_table([0, 0, 0], [0, 1, 0], N0, 0.12, 0.036, 0.009).surface(0.001)       # 长边沿 y，宽度沿 x（开合方向）
    r = grasp_contact(_tcp_frame(0.0, 0.0), np.zeros(3), 0.06, 0.006, P, N0, P00)
    assert r["grasped"] and abs(r["width"] - 0.036) < 1e-3 and min(r["overlap"]) > 0.0085, r
    for tilt, h in ((15.0, 0.0076), (30.0, 0.010)):
        r = grasp_contact(_tcp_frame(tilt, h), np.zeros(3), 0.06, 0.006, P, N0, P00)
        assert not r["grasped"] and "滑脱" in r["why"] and max(r["overlap"]) < 0.004, (tilt, r)
    r = grasp_contact(_tcp_frame(15.0, 0.0035), np.zeros(3), 0.06, 0.006, P, N0, P00)    # 指尖低于物体半高：夹到
    assert r["grasped"], r


def test_finger_landing_on_the_object_or_narrow_object_is_not_a_grasp():
    """物体宽于张开的两指（手指落在物体上）、或窄于夹紧目标（两指合到目标仍未接触）：都判为没夹到；正常情况下两指停在物体宽度处。"""
    P = Box.on_table([0, 0, 0], [0, 1, 0], N0, 0.07, 0.03, 0.04).surface(0.001)
    assert not grasp_contact(_tcp_frame(0.0, 0.0), np.zeros(3), 0.025, 0.0, P, N0, P00)["grasped"]
    assert "超出张开的两指" in grasp_contact(_tcp_frame(0.0, 0.0), np.zeros(3), 0.025, 0.0, P, N0, P00)["why"]
    assert "不大于夹紧目标" in grasp_contact(_tcp_frame(0.0, 0.0), np.zeros(3), 0.08, 0.035, P, N0, P00)["why"]
    off = _tcp_frame(0.0, 0.0)
    off[0, 3] = 0.03                                           # TCP 偏开 3 cm：一指落在物体上
    assert not grasp_contact(off, np.zeros(3), 0.08, 0.0, P, N0, P00)["grasped"]
    r = grasp_contact(_tcp_frame(0.0, 0.01), np.zeros(3), 0.08, 0.0, P, N0, P00)
    assert r["grasped"] and abs(r["width"] - 0.03) < 1e-3 and abs(r["c_lo"] + r["c_hi"]) < 1e-3, r


def test_tilted_fingers_hold_a_cylinder_along_a_line_contact():
    """圆柱（Ø6.5 × 20 cm 水瓶，cylinder 近似）从顶部附近以 35° 倾角夹住、TCP 离桌面 15 cm：侧面与手指为竖直线接触，手指中部与该线的
    竖直重叠约 1 / sin 35° × 1 cm ≈ 1.7 cm，判为夹到（只夹住顶边以下不足 1 cm 时判为没夹到）。"""
    P = np.vstack([b.surface(0.001) for b in cylinder([0, 0, 0], N0, 0.065, 0.20)])
    r = grasp_contact(_tcp_frame(35.0, 0.15), np.zeros(3), 0.08, 0.035, P, N0, P00)
    assert r["grasped"] and abs(r["width"] - 0.065) < 0.0015 and min(r["overlap"]) > 0.012, r
    r = grasp_contact(_tcp_frame(35.0, 0.195), np.zeros(3), 0.08, 0.035, P, N0, P00)
    assert not r["grasped"] and "滑脱" in r["why"], r


def test_holed_solid_is_hollow_inside_its_cavities():
    """带格的外形：格内（内底以上）为空、格壁与内底以下为实体；顶面为斜面时按该处的高度。"""
    h = Holed("tray", "tray", [0, 0, 0], [1, 0, 0], N0, P00, 0.2, 0.2, (0.10, 0.0, 0.1),
              [{"shape": "round", "c": [0.05, 0.0, 0.0], "axis": [1, 0, 0], "length": 0.06, "width": 0.06, "floor": 0.004},
               {"shape": "rect", "c": [-0.05, 0.0, 0.0], "axis": [0, 1, 0], "length": 0.12, "width": 0.04, "floor": 0.004}])
    P = np.array([[0.05, 0.0, 0.05], [-0.05, 0.05, 0.05], [0.0, 0.0, 0.05], [0.05, 0.0, 0.002], [0.0, 0.09, 0.105], [0.0, -0.09, 0.105],
                  [0.0, 0.0, 0.15]])
    d = h.depth(P)
    assert d[0] == 0 and d[1] == 0 and d[2] > 0.005 and d[3] > 0 and d[4] > 0 and d[5] == 0 and d[6] == 0, d
    s = h.support(np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0], [0.3, 0.0, 0.0]]))
    assert abs(s[0] - 0.004) < 1e-9 and abs(s[1] - 0.10) < 1e-9 and s[2] == -np.inf


def test_settle_stands_or_lays_the_released_object():
    """松开后的落点：立着被松开、略有倾斜的长物体转正后立在格的内底上；平放的物体落到桌面上。"""
    h = Holed("org", "organizer", [0, 0, 0], [1, 0, 0], N0, P00, 0.2, 0.2, (0.10, 0.0, 0.0),
              [{"shape": "rect", "c": [0.0, 0.0, 0.0], "axis": [1, 0, 0], "length": 0.085, "width": 0.085, "floor": 0.0}])
    tilt = np.radians(4.0)
    R = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    up = Box([0.0, 0.0, 0.12], R @ np.column_stack([[0, 0, 1], [1, 0, 0], [0, 1, 0]]), [0.08, 0.0175, 0.01])   # 长 16 cm、长边接近竖直
    Tr = settle([up], [h, Table(N0, P00)], N0, P00)
    b = up.moved(Tr)
    assert abs(abs(b.R[2, 0]) - 1.0) < 1e-9 and abs(b.c[2] - 0.08) < 1e-6, (b.R, b.c)
    flat = Box([0.3, 0.0, 0.2], np.eye(3), [0.035, 0.015, 0.02])
    assert abs(flat.moved(settle([flat], [h, Table(N0, P00)], N0, P00)).c[2] - 0.02) < 1e-6


def test_settle_keeps_an_inserted_object_inside_the_walls():
    """格壁的约束：下端已在格内（低于沿口 3 cm）、偏 25° 松开的长物体，绕中心转正时下端横移约 3.4 cm、越到沿口上方；被格壁推回开口内后
    落到内底。同样的物体在沿口上方 1 cm 处松开时不受约束，落在沿口上（保持松开时的高度）。"""
    h = Holed("org", "organizer", [0, 0, 0], [1, 0, 0], N0, P00, 0.2, 0.2, (0.10, 0.0, 0.0),
              [{"shape": "rect", "c": [0.0, 0.0, 0.0], "axis": [1, 0, 0], "length": 0.085, "width": 0.085, "floor": 0.0}])
    tilt = np.radians(25.0)
    R = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    Rb = R @ np.column_stack([[0, 0, 1], [1, 0, 0], [0, 1, 0]])               # 长 16 cm（长轴偏 25°）、宽 6 cm、厚 4 cm
    half = [0.08, 0.03, 0.02]
    for z_low, inside in ((0.07, True), (0.11, False)):
        c = np.array([0.0, 0.0, z_low + 0.08 * np.cos(tilt) + 0.02 * np.sin(tilt)]) + 0.08 * np.sin(tilt) * np.array([0.0, -1.0, 0.0])
        b0 = Box(c, Rb, half)
        b = b0.moved(settle([b0], [h, Table(N0, P00)], N0, P00))
        assert abs(abs(b.R[2, 0]) - 1.0) < 1e-9
        if inside:
            assert abs(b.c[2] - 0.08) < 1e-6 and abs(b.c[1]) <= 0.0425 - 0.02 + 1e-6, b.c      # 落到内底，底面在开口内
        else:
            assert b.c[2] > 0.10 + 0.08 - 1e-6, b.c                                           # 落在沿口上


def test_skewed_parallel_grasp_squares_up_an_elongated_box():
    """偏斜夹持的带正（square_up）：夹爪自上而下、开合方向偏离“垂直于长边” 30° 夹住平放的长方体时，物体绕过 TCP 的竖直轴转到长侧面贴住
    指面；偏离不足 5°、方形物体（没有较长的一对侧面）、由多个长方体组成的物体不转。"""
    n, p0 = np.array([0.0, 0.0, 1.0]), np.zeros(3)
    box_ = Box.on_table(np.array([0.3, 0.1, 0.0]), np.array([0.0, 1.0, 0.0]), n, 0.155, 0.05, 0.03)

    def T_of(deg):
        c = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0])
        T = np.eye(4)
        T[:3, :3] = np.column_stack([-n, np.cross(c, -n), c])
        T[:3, 3] = [0.3, 0.1, 0.01]
        return T

    T = T_of(30.0)
    Tq = square_up(T, T[:3, 3], [box_], n)
    assert Tq is not None
    b2 = box_.moved(Tq)
    assert abs(float(b2.R[:, 0] @ T[:3, 2])) < 1e-6                              # 长边垂直于开合方向
    assert np.allclose(Tq[:3, :3] @ T[:3, 3] + Tq[:3, 3], T[:3, 3])             # 绕过 TCP 的竖直轴
    r0 = grasp_contact(T, np.zeros(3), 0.10, 0.02, box_.surface(0.001), n, p0)
    r1 = grasp_contact(T, np.zeros(3), 0.10, 0.02, b2.surface(0.001), n, p0)
    assert r0["width"] > 0.065 and abs(r1["width"] - 0.05) < 0.002              # 带正前为条带内的截面宽度，带正后为物体的宽
    assert square_up(T_of(3.0), T[:3, 3], [box_], n) is None
    assert square_up(T, T[:3, 3], [Box.on_table(np.array([0.3, 0.1, 0.0]), np.array([0.0, 1.0, 0.0]), n, 0.06, 0.05, 0.03)], n) is None
    assert square_up(T, T[:3, 3], [box_, box_], n) is None
