"""抓取几何：加载标定数据，像素与基座坐标换算，TCP 与法兰位姿构造，腕部相机相对修正。

坐标约定（与 robot_utils 一致）：
- pose6 = [x, y, z, roll, pitch, yaw]：各臂基座系下的法兰（URDF link7，即控制器上报的法兰）位姿，
  单位 m / rad，R = Rz(yaw)·Ry(pitch)·Rx(roll)。
- link7 的 +x 为夹爪接近方向，+z 为手指开合方向（由 URDF flange_joint 与 gripper 关节推出）。
- 相机为 OpenCV 约定（x 右、y 下、z 沿光轴）。像素坐标一律为采集原图坐标（头部与腕部均为 1280×960），
  内参按原图与标定分辨率之比缩放。
- 桌面高度 h 指沿桌面法向、相对标定桌面平面的距离。

标定文件两种格式：
- 统一标定文件（robot_calibration/1，YAML，robot_calib 导出，由 robot_utils.calibration 读取）：运动学经过标定，
  手眼与头部外参与之配套。rb_server 把同一文件传给 robot_utils（配置 calibration），get_pose / move_p 使用同一运动学；
- nero_calib 的 calibration.json（旧格式）：取与名义 URDF 配套的 handeye_urdf，robot_utils 不配置 calibration。
两种格式不能混用：统一标定文件的手眼配到名义运动学（控制器上报位姿）上有厘米级误差。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

# 统一标定文件（robot_calib 导出，运动学与手眼、头部外参配套）；不存在时退回旧格式：
# 2026-11-13 头部相机被撞动后的 nero_calib 文件（在 calib_20261107 基础上只替换头部相机内参与外参）
UNIFIED_CALIB = "/home/roban/yp_ws/calibration/rb_calibration.yaml"
LEGACY_CALIB = "/home/roban/nero_calib/runs/calib_20261113_headfix/calibration.json"
DEFAULT_CALIB = UNIFIED_CALIB if Path(UNIFIED_CALIB).exists() else LEGACY_CALIB
ARMS = ("left", "right")
#: 夹爪轴与法兰 x 轴的最大允许夹角（°）：本模块按「法兰 x 轴 = 夹爪接近方向」构造法兰位姿
MAX_TOOL_AXIS_DEG = 0.1


# ---------------------------------------------------------------------- #
# 旋转与位姿
# ---------------------------------------------------------------------- #
def rpy_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def R_to_rpy(R: np.ndarray) -> np.ndarray:
    """R = Rz·Ry·Rx 的分解；pitch ∈ [-π/2, π/2]。pitch = ±π/2 时取 roll = 0。"""
    s = -float(np.clip(R[2, 0], -1.0, 1.0))
    pitch = float(np.arcsin(s))
    if abs(abs(s) - 1.0) < 1e-12:
        return np.array([0.0, pitch, float(np.arctan2(-R[0, 1], R[1, 1]))])
    roll = float(np.arctan2(R[2, 1], R[2, 2]))
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return np.array([roll, pitch, yaw])


def pose_to_T(pose6: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_to_R(*pose6[3:6])
    T[:3, 3] = pose6[:3]
    return T


def T_to_pose(T: np.ndarray) -> np.ndarray:
    return np.concatenate([T[:3, 3], R_to_rpy(T[:3, :3])])


def ray_plane(origin: np.ndarray, direction: np.ndarray, p0: np.ndarray, n: np.ndarray) -> np.ndarray:
    denom = float(direction @ n)
    if abs(denom) < 1e-9:
        raise ValueError("射线与平面平行")
    t = float((p0 - origin) @ n) / denom
    if t <= 0:
        raise ValueError("平面位于相机后方")
    return origin + t * direction


# ---------------------------------------------------------------------- #
# 相机模型
# ---------------------------------------------------------------------- #
@dataclass
class CameraModel:
    K: np.ndarray            # 标定分辨率下的内参
    dist: np.ndarray         # OpenCV 畸变系数（rational，14 项）
    size: Tuple[int, int]    # 标定分辨率 (w, h)

    def K_for(self, img_size: Tuple[int, int]) -> np.ndarray:
        sx, sy = img_size[0] / self.size[0], img_size[1] / self.size[1]
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return K

    def ray(self, uv: Sequence[float], img_size: Tuple[int, int]) -> np.ndarray:
        """像素 → 相机系方向（z = 1）。"""
        pts = np.asarray(uv, dtype=np.float64).reshape(1, 1, 2)
        xy = cv2.undistortPoints(pts, self.K_for(img_size), self.dist).reshape(2)
        return np.array([xy[0], xy[1], 1.0])

    def project(self, P_cam: np.ndarray, img_size: Tuple[int, int]) -> np.ndarray:
        """相机系点 (N, 3) → 像素 (N, 2)。"""
        P = np.asarray(P_cam, dtype=np.float64).reshape(-1, 3)
        uv, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), self.K_for(img_size), self.dist)
        return uv.reshape(-1, 2)


# ---------------------------------------------------------------------- #
# 标定数据
# ---------------------------------------------------------------------- #
class Calib:
    """rb 标定文件的只读视图。各量都在对应臂自己的基座系。

    Args:
        path: 统一标定文件（.yaml）或 nero_calib 的 calibration.json。
        tcp_override: {"left": [x, y, z], ...}，TCP 在 link7 系的偏移；缺省取标定文件中的 TCP
            （统一标定文件的 tcp_in_flange；旧格式由 tcp_cam 经 handeye_urdf 换算）。
    """

    def __init__(self, path: str = DEFAULT_CALIB, tcp_override: Optional[Dict[str, Sequence[float]]] = None):
        self.path = str(path)
        self._load_contact()
        #: unified：统一标定文件（标定后运动学，robot_utils 须配置同一文件）；legacy：nero_calib 旧格式（名义运动学）
        self.mode = "unified" if Path(path).suffix.lower() in (".yaml", ".yml") else "legacy"
        if self.mode == "unified":
            self._load_unified(tcp_override)
            return
        d = json.loads(Path(path).read_text())
        self.version = d.get("version")
        self.cams = {
            name: CameraModel(np.array(c["K"], float), np.array(c["dist"], float), tuple(c["size"]))
            for name, c in d["cameras"].items()
        }
        self.table_p: Dict[str, np.ndarray] = {}
        self.table_n: Dict[str, np.ndarray] = {}
        self.T_base_head: Dict[str, np.ndarray] = {}
        self.T_flange_cam: Dict[str, np.ndarray] = {}
        self.tcp: Dict[str, np.ndarray] = {}
        self.tcp_source: Dict[str, str] = {}
        for arm in ARMS:
            a = d["arms"][arm]
            n = np.array(a["table"]["normal"], float)
            n /= np.linalg.norm(n)
            if n[2] < 0:
                n = -n
            self.table_p[arm] = np.array(a["table"]["point"], float)
            self.table_n[arm] = n
            self.T_base_head[arm] = np.array(a["head"]["T_base_head"], float)
            # handeye_urdf 与名义 URDF link7 配套，和 move_p / get_pose 的法兰一致
            self.T_flange_cam[arm] = np.array(a["handeye_urdf"]["T_flange_cam"], float)
            if tcp_override and arm in tcp_override:
                self.tcp[arm] = np.array(tcp_override[arm], float)
                self.tcp_source[arm] = "override"
            else:
                tc = np.append(np.array(a["tcp_cam"], float), 1.0)
                self.tcp[arm] = (self.T_flange_cam[arm] @ tc)[:3]
                self.tcp_source[arm] = "calib tcp_cam + handeye_urdf"

    def _load_contact(self) -> None:
        """机械臂接触桌面的实测平面（可选）：与标定文件同名、扩展名为 .contact.json 的文件，由 table_probe.py 的结果拟合得到：
        {"arms": {臂: {"point": [x, y, z], "normal": [nx, ny, nz], "lift_range_mm": [下限, 上限]}}, ...}（各臂基座系，m）。
        2026-12-01 18:40 new_4090 实测：夹爪竖直向下逐步下降，指尖在标定桌面以上 5 ~ 13 mm 处就压住了纸（右臂 4 点、左臂 4 点），偏差随
        伸出距离增大（机械臂下垂或运动学误差，不是相机标定的桌面有误：影子检查测得的矮物体高度偏低而不是偏高）。相机一侧的几何（掩码投影、
        物体高度）仍按标定桌面；只有指尖离桌面的高度按接触平面修正（table_lift）。没有该文件时修正量为 0，行为与此前相同。"""
        self.contact: Dict[str, dict] = {}
        p = Path(self.path)
        f = p.with_name(p.stem + ".contact.json")
        if not f.exists():
            return
        d = json.loads(f.read_text(encoding="utf-8"))
        for arm, c in (d.get("arms") or {}).items():
            n = np.asarray(c["normal"], float)
            n = n / np.linalg.norm(n)
            lo, hi = (float(v) * 1e-3 for v in c.get("lift_range_mm", (0.0, 15.0)))
            self.contact[arm] = {"p": np.asarray(c["point"], float), "n": n if n[2] >= 0 else -n, "lo": lo, "hi": hi}
        self.contact_path = str(f)

    def table_lift(self, arm: str, p) -> float:
        """桌面上 p（该臂基座系）处，机械臂实际接触桌面的高度比标定桌面高出的距离 m（沿标定桌面法向）。没有实测平面时为 0。
        超出实测范围的外推按 lift_range_mm 截断：实测点只覆盖工作区的一部分，平面外推到远处时偏差可能很大。"""
        c = getattr(self, "contact", {}).get(arm)
        if c is None:
            return 0.0
        p = np.asarray(p, float)
        n = self.table_n[arm]
        foot = p - self.height_of(arm, p) * n                # 标定桌面上的垂足
        # 沿标定桌面法向从垂足到接触平面的距离
        den = float(n @ c["n"])
        lift = float((c["p"] - foot) @ c["n"]) / den if abs(den) > 1e-6 else 0.0
        return float(min(max(lift, c["lo"]), c["hi"]))

    def _load_unified(self, tcp_override) -> None:
        """统一标定文件：相机内参、桌面、头部外参、手眼、TCP 取自同一份标定，运动学由 robot_utils 使用。"""
        from robot_utils.calibration import load_calibration
        rc = load_calibration(self.path)
        self.rig = rc
        self.version = f"{rc.provenance.get('tool', '-')} {rc.created}"
        self.cams = {name: CameraModel(c.K.copy(), c.dist.copy(), tuple(c.size)) for name, c in rc.cameras.items()}
        self.table_p, self.table_n, self.T_base_head, self.T_flange_cam, self.tcp, self.tcp_source = {}, {}, {}, {}, {}, {}
        for arm in ARMS:
            a = rc.arms.get(arm)
            if a is None or a.T_flange_cam is None or a.T_base_head is None or a.table_point is None:
                raise ValueError(f"标定文件 {self.path} 缺少 {arm} 臂的手眼、头部外参或桌面平面")
            ax = a.tool_axis_in_flange / np.linalg.norm(a.tool_axis_in_flange)
            ang = float(np.degrees(np.arccos(np.clip(ax[0], -1.0, 1.0))))
            if ang > MAX_TOOL_AXIS_DEG:
                raise ValueError(f"标定文件 {self.path} 中 {arm} 臂的夹爪轴与法兰 x 轴相差 {ang:.2f}°；"
                                 "本模块按法兰 x 轴为夹爪接近方向构造位姿，不支持该标定")
            n = a.table_normal / np.linalg.norm(a.table_normal)
            self.table_p[arm], self.table_n[arm] = a.table_point.copy(), (n if n[2] >= 0 else -n)
            self.T_base_head[arm] = a.T_base_head.copy()
            self.T_flange_cam[arm] = a.T_flange_cam.copy()          # 与文件中的运动学配套
            if tcp_override and arm in tcp_override:
                self.tcp[arm], self.tcp_source[arm] = np.array(tcp_override[arm], float), "override"
            elif a.tcp_in_flange is not None:
                self.tcp[arm], self.tcp_source[arm] = a.tcp_in_flange.copy(), "calib tcp_in_flange"
            else:
                raise ValueError(f"标定文件 {self.path} 缺少 {arm} 臂的 TCP，且未给出 tcp_override")

    # -------------------------- 桌面 -------------------------- #
    def plane(self, arm: str, height: float) -> Tuple[np.ndarray, np.ndarray]:
        return self.table_p[arm] + height * self.table_n[arm], self.table_n[arm]

    def height_of(self, arm: str, p: np.ndarray) -> float:
        return float((np.asarray(p) - self.table_p[arm]) @ self.table_n[arm])

    # -------------------------- 头部相机 -------------------------- #
    def fix_head(self, arm: str, R=None) -> None:
        """头部外参的姿态补偿：T_base_head[arm] 的光心不变，姿态取 R · 标定文件中的姿态（R 为该臂基座系中的转动，是相对标定文件的总量）；
        R=None 恢复标定文件的值。头部相机的全部换算（head_ray / head_point / project_head、hull、shadow、to_arm）都经由 T_base_head，
        补偿对它们同时生效。R 由带模型的托盘估计（dest_pose.head_rotation，pickplace.run 的 locate_models）。"""
        base = self.__dict__.setdefault("_T_base_head_file", {})
        T0 = base.setdefault(arm, self.T_base_head[arm].copy())
        T = T0.copy()
        if R is not None:
            T[:3, :3] = np.asarray(R, float) @ T0[:3, :3]
        self.T_base_head[arm] = T
        self.__dict__.setdefault("head_fix", {})[arm] = None if R is None else np.asarray(R, float)

    def head_ray(self, arm: str, uv, img_size=(1280, 960)) -> Tuple[np.ndarray, np.ndarray]:
        T = self.T_base_head[arm]
        d = T[:3, :3] @ self.cams["head"].ray(uv, img_size)
        return T[:3, 3].copy(), d / np.linalg.norm(d)

    def head_point(self, arm: str, uv, height: float, img_size=(1280, 960)) -> np.ndarray:
        """头部像素 → 桌面上方 height 平面上的点。"""
        o, d = self.head_ray(arm, uv, img_size)
        return ray_plane(o, d, *self.plane(arm, height))

    def height_on_vertical(self, arm: str, foot: np.ndarray, uv, img_size=(1280, 960)) -> float:
        """过 foot 的桌面法线与头部像素射线的最近点，返回该点相对桌面的高度。"""
        o, d = self.head_ray(arm, uv, img_size)
        n = self.table_n[arm]
        # 最小化 |o + s d − (foot + t n)|
        A = np.array([[d @ d, -(d @ n)], [d @ n, -(n @ n)]])
        b = np.array([(foot - o) @ d, (foot - o) @ n])
        s, t = np.linalg.solve(A, b)
        return self.height_of(arm, foot + t * n)

    def cup_from_head(self, arm: str, bottom_uv, rim_center_uv, rim_left_uv, rim_right_uv,
                      img_size=(1280, 960)) -> dict:
        """由头部图像的四个像素估计直立圆杯的位置与尺寸。

        bottom_uv：杯子与桌面接触处、轮廓最下沿的中点；rim_center_uv：杯口椭圆中心；
        rim_left_uv / rim_right_uv：杯口椭圆左右端点。
        """
        o, _ = self.head_ray(arm, bottom_uv, img_size)
        front = self.head_point(arm, bottom_uv, 0.0, img_size)
        n = self.table_n[arm]
        view = front - o
        view_h = view - (view @ n) * n
        view_h /= np.linalg.norm(view_h)
        # 先用杯口左右端点在“粗高度”平面上求直径，再迭代求中心与高度
        height = 0.08
        diameter = 0.07
        for _ in range(5):
            centre = front + 0.5 * diameter * view_h          # 底面中心（近似：底面与杯口同直径）
            height = self.height_on_vertical(arm, centre, rim_center_uv, img_size)
            pl = self.head_point(arm, rim_left_uv, height, img_size)
            pr = self.head_point(arm, rim_right_uv, height, img_size)
            diameter = float(np.linalg.norm(pl - pr))
        rim_centre = self.head_point(arm, rim_center_uv, height, img_size)
        return {"centre_table": centre, "rim_centre": rim_centre, "height": height, "diameter": diameter}

    # -------------------------- 腕部相机 -------------------------- #
    def wrist_cam_T(self, arm: str, pose6) -> np.ndarray:
        return pose_to_T(pose6) @ self.T_flange_cam[arm]

    def wrist_point(self, arm: str, pose6, uv, height: float, img_size=(1280, 960)) -> np.ndarray:
        T = self.wrist_cam_T(arm, pose6)
        d = T[:3, :3] @ self.cams[f"{arm}_wrist"].ray(uv, img_size)
        return ray_plane(T[:3, 3], d / np.linalg.norm(d), *self.plane(arm, height))

    def servo_delta(self, arm: str, pose6, uv, height: float, img_size=(1280, 960)) -> Tuple[np.ndarray, np.ndarray]:
        """腕部像素指向的目标点与 TCP 接近轴之间的横向偏差（基座系）。返回 (delta, 目标点)。

        TCP 平移 delta 后，接近轴（link7 +x）穿过目标点。只依赖相机与 TCP 的相对关系，名义运动学的
        绝对误差只影响平面求交的深度。
        """
        P = self.wrist_point(arm, pose6, uv, height, img_size)
        T = pose_to_T(pose6)
        p_tcp = T[:3, :3] @ self.tcp[arm] + T[:3, 3]
        a = T[:3, 0]
        v = P - p_tcp
        return v - (v @ a) * a, P

    # -------------------------- TCP 与法兰 -------------------------- #
    def tcp_of(self, arm: str, pose6) -> np.ndarray:
        T = pose_to_T(pose6)
        return T[:3, :3] @ self.tcp[arm] + T[:3, 3]

    def approach_R(self, arm: str, p_tcp, psi: float, tilt: float = 0.0, about_c: bool = False) -> Optional[np.ndarray]:
        """接近姿态：接近方向由 −桌面法向朝“基座 → p_tcp”水平径向（向外）倾斜 tilt；
        手指开合方向取水平方向角 psi（与基座 x 轴夹角）在接近方向垂面上的投影。tilt = 0 即垂直向下。
        开合方向与接近方向平行（无法投影）时返回 None。

        about_c=True（顶部下抓）：开合方向保持水平（psi），接近方向只在与开合方向垂直的竖直面内倾斜，即绕开合方向转 tilt；
        倾斜方向取该面内与“基座 → p_tcp”径向同侧者（正值向外，与径向垂直时取 n × c）。两指内侧面因此始终竖直。
        按径向倾斜时，开合方向接近径向则内侧面随之倾斜，张开时两指尖高差 ≈ 开口 × sin(倾角)：2026-11-16 积木（高 2 cm）
        倾斜 15°、内侧面偏离竖直 14°、指尖高差 25 mm，一指在积木上方，没有夹到；杯子三次内侧面偏离 11~14°，手指碰到杯口。
        """
        n = self.table_n[arm]
        r = np.array([p_tcp[0], p_tcp[1], 0.0], float)
        r -= (r @ n) * n
        r /= np.linalg.norm(r)
        if about_c:
            c = np.array([np.cos(psi), np.sin(psi), 0.0])
            c -= (c @ n) * n
            c /= np.linalg.norm(c)
            d = np.cross(n, c)                              # 与开合方向垂直的水平方向
            if d @ r < 0:
                d = -d
            a = -np.cos(tilt) * n + np.sin(tilt) * d
            return np.column_stack([a, np.cross(c, a), c])
        a = -np.cos(tilt) * n + np.sin(tilt) * r
        c = np.array([np.cos(psi), np.sin(psi), 0.0])
        c = c - (c @ a) * a
        if np.linalg.norm(c) < 1e-6:
            return None
        c /= np.linalg.norm(c)
        return np.column_stack([a, np.cross(c, a), c])

    def topdown_R(self, arm: str, psi: float) -> np.ndarray:
        """垂直向下（接近方向 = −桌面法向）、手指开合方向在桌面内与基座 x 轴夹角 psi 的法兰姿态。"""
        return self.approach_R(arm, np.array([-1.0, 0.0, 0.0]), psi, 0.0)

    def flange_for_R(self, arm: str, p_tcp, R: np.ndarray) -> np.ndarray:
        """TCP 位于 p_tcp、法兰姿态为 R 时的法兰位姿 pose6。"""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, np.asarray(p_tcp, float) - R @ self.tcp[arm]
        return T_to_pose(T)

    def flange_for_tcp(self, arm: str, p_tcp, psi: float, tilt: float = 0.0) -> np.ndarray:
        return self.flange_for_R(arm, p_tcp, self.approach_R(arm, p_tcp, psi, tilt))

    def flange_for_camera_nadir(self, arm: str, cam_centre, phi: float) -> np.ndarray:
        """腕部相机光心位于 cam_centre、光轴沿 −桌面法向（垂直向下）、绕光轴转角为 phi 时的法兰位姿 pose6。

        腕部相机光轴与接近轴（link7 +x）不平行，光心也不在接近轴上；该位姿下夹爪相对竖直方向倾斜。
        用于让相机从目标正上方拍摄：轮廓只取决于光心位置，光心在目标顶面正上方时看不到直壁物体的侧壁。
        """
        n = self.table_n[arm]
        ref = np.array([1.0, 0.0, 0.0]) - n[0] * n
        ref /= np.linalg.norm(ref)
        x = np.cos(phi) * ref + np.sin(phi) * np.cross(n, ref)
        z = -n
        Rc = np.column_stack([x, np.cross(z, x), z])
        Tc = np.eye(4)
        Tc[:3, :3], Tc[:3, 3] = Rc, np.asarray(cam_centre, float)
        return T_to_pose(Tc @ np.linalg.inv(self.T_flange_cam[arm]))

    def to_arm(self, src: str, dst: str, P_src) -> np.ndarray:
        """把 src 臂基座系中的点 (N, 3) 换算到 dst 臂基座系。两臂之间的变换经各自的头部相机外参得到
        （T_dst_src = T_base_head[dst] · T_base_head[src]⁻¹），误差为两次头部标定误差的叠加。"""
        T = self.T_base_head[dst] @ np.linalg.inv(self.T_base_head[src])
        P = np.asarray(P_src, float).reshape(-1, 3)
        return (T[:3, :3] @ P.T).T + T[:3, 3]

    def flange_for_camera_lookat(self, arm: str, target, az: float, elev: float, dist: float, roll: float) -> np.ndarray:
        """腕部相机光轴指向 target（本臂基座系）时的法兰位姿 pose6。

        光心位于 target 周围：水平方位角 az（从基座 x 轴起算）、高于 target 的仰角 elev、距离 dist；roll 为绕光轴的转角。
        """
        n = self.table_n[arm]
        e1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        d = np.cos(elev) * (np.cos(az) * e1 + np.sin(az) * e2) + np.sin(elev) * n
        z = -d
        x0 = np.cross(n, z)
        x0 /= np.linalg.norm(x0)
        x = np.cos(roll) * x0 + np.sin(roll) * np.cross(z, x0)
        Tc = np.eye(4)
        Tc[:3, :3], Tc[:3, 3] = np.column_stack([x, np.cross(z, x), z]), np.asarray(target, float) + dist * d
        return T_to_pose(Tc @ np.linalg.inv(self.T_flange_cam[arm]))

    def rot_about_normal(self, arm: str, theta: float) -> np.ndarray:
        """绕桌面法向旋转 theta 的旋转矩阵（保持接近方向相对桌面的倾角，用于放置时选择姿态）。"""
        n = self.table_n[arm]
        K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
        return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

    def flange_shift(self, pose6, delta) -> np.ndarray:
        """保持姿态，法兰（亦即 TCP）平移 delta。"""
        out = np.array(pose6, float)
        out[:3] += np.asarray(delta, float)
        return out

    # -------------------------- 杯口与指尖 -------------------------- #
    def rim_circle(self, arm: str, centre, diameter: float, n_pts: int = 24) -> np.ndarray:
        """以 centre 为圆心、位于桌面平行平面内的圆（杯口），返回 (n_pts, 3) 点列。"""
        n = self.table_n[arm]
        e1 = np.cross(n, [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        t = np.linspace(0.0, 2 * np.pi, n_pts, endpoint=False)
        return np.asarray(centre, float) + 0.5 * diameter * (np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2))

    @staticmethod
    def finger_tips(p_tcp, R: np.ndarray, width: float) -> np.ndarray:
        """两指内侧面中点：TCP 沿开合方向（R 第 3 列）± width / 2。返回 (2, 3)。"""
        c = R[:, 2]
        p = np.asarray(p_tcp, float)
        return np.array([p + 0.5 * width * c, p - 0.5 * width * c])

    def finger_path_check(self, arm: str, tcp_path, R: np.ndarray, width: float, axis_p, diameter: float,
                          rim_height: float, finger_margin: float, rim_margin: float, n_samples: int = 40) -> dict:
        """检查 TCP 沿折线 tcp_path 平移（姿态 R、张开宽度 width）时两指是否与杯沿干涉。

        干涉判据：指尖低于杯口 rim_margin 以内（高度 < rim_height + rim_margin），且与杯轴（过 axis_p 的桌面法线）
        水平距离 < 杯口半径 + finger_margin。按直线插值近似实际轨迹，每段取 n_samples 个点。
        """
        n = self.table_n[arm]
        axis_p = np.asarray(axis_p, float)
        limit = 0.5 * diameter + finger_margin
        fingers = []
        for k in range(2):
            min_dist, hit_at = None, None
            for a, b in zip(tcp_path[:-1], tcp_path[1:]):
                a, b = np.asarray(a, float), np.asarray(b, float)
                for s in np.linspace(0.0, 1.0, n_samples):
                    f = self.finger_tips(a + s * (b - a), R, width)[k]
                    if self.height_of(arm, f) >= rim_height + rim_margin:
                        continue
                    v = f - axis_p
                    d = float(np.linalg.norm(v - (v @ n) * n))
                    min_dist = d if min_dist is None else min(min_dist, d)
                    if d < limit and hit_at is None:
                        hit_at = f
            fingers.append({"min_dist_below_rim": min_dist, "hit_at": hit_at})
        return {"hit": any(f["hit_at"] is not None for f in fingers), "limit": limit, "fingers": fingers}

    # -------------------------- 投影（核对用） -------------------------- #
    def project_head(self, arm: str, P_base, img_size=(1280, 960)) -> np.ndarray:
        T = np.linalg.inv(self.T_base_head[arm])
        P = np.asarray(P_base, float).reshape(-1, 3)
        Pc = (T[:3, :3] @ P.T).T + T[:3, 3]
        return self.cams["head"].project(Pc, img_size)

    def wrist_depth(self, arm: str, pose6, P_base) -> np.ndarray:
        """基座系中的点在腕部相机系中沿光轴的深度 m（负值在相机后方）。深度接近 0 或为负的点经 project_wrist 投影后坐标极大或镜像。"""
        T = np.linalg.inv(self.wrist_cam_T(arm, pose6))
        P = np.asarray(P_base, float).reshape(-1, 3)
        return (T[:3, :3] @ P.T).T[:, 2] + T[2, 3]

    def project_wrist(self, arm: str, pose6, P_base, img_size=(1280, 960)) -> np.ndarray:
        T = np.linalg.inv(self.wrist_cam_T(arm, pose6))
        P = np.asarray(P_base, float).reshape(-1, 3)
        Pc = (T[:3, :3] @ P.T).T + T[:3, 3]
        return self.cams[f"{arm}_wrist"].project(Pc, img_size)
