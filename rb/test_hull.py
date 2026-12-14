"""hull 离线测试（不需要硬件）：按标定把已知形状渲染成各视角的合成掩码，检查轮廓体还原的中心、宽度与高度。

    scp rb:/home/roban/nero_calib/runs/calib_20261107/calibration.json /tmp/calib_rb.json
    cd rb && CALIB=/tmp/calib_rb.json uv run --no-project --python 3.11 --with numpy --with opencv-python-headless \
      --with pytest python -m pytest test_hull.py -q -s

加 -s 可查看各物体、各视角组合的误差表。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import grasp_geom as gg
import hull as hl

CALIB = os.environ.get("CALIB", gg.DEFAULT_CALIB)
pytestmark = pytest.mark.skipif(not os.path.exists(CALIB), reason=f"缺少标定文件 {CALIB}")
ARM = "left"
SIZE = (1280, 960)
XY = (-0.40, 0.12)          # 物体位置（左臂基座系 x, y）


@pytest.fixture(scope="module")
def cal():
    return gg.Calib(CALIB)


def foot_point(cal, xy):
    p0, n = cal.plane(ARM, 0.0)
    p = np.array([xy[0], xy[1], 0.0])
    p[2] = p0[2] - ((p[:2] - p0[:2]) @ n[:2]) / n[2]
    return p


def basis(cal):
    n = cal.table_n[ARM]
    e1 = np.array([1.0, 0.0, 0.0])
    e1 -= (e1 @ n) * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1), n


def revolve(cal, foot, profile, step=0.0015):
    """回转体的体积采样点。profile: [(高度, 半径), ...]，按高度线性插值。"""
    e1, e2, n = basis(cal)
    hs = np.arange(0.0, profile[-1][0] + 1e-9, step)
    rs = np.interp(hs, [p[0] for p in profile], [p[1] for p in profile])
    pts = []
    for h, r in zip(hs, rs):
        g = np.arange(-r, r + 1e-9, step)
        a, b = np.meshgrid(g, g)
        m = a**2 + b**2 <= r**2
        pts.append(foot + a[m][:, None] * e1 + b[m][:, None] * e2 + h * n)
    return np.vstack(pts)


def box(cal, foot, lx, ly, h, yaw, step=0.0015):
    e1, e2, n = basis(cal)
    d1 = np.cos(yaw) * e1 + np.sin(yaw) * e2
    d2 = -np.sin(yaw) * e1 + np.cos(yaw) * e2
    a, b, c = np.meshgrid(np.arange(-lx / 2, lx / 2 + 1e-9, step), np.arange(-ly / 2, ly / 2 + 1e-9, step),
                          np.arange(0.0, h + 1e-9, step))
    return foot + a.reshape(-1, 1) * d1 + b.reshape(-1, 1) * d2 + c.reshape(-1, 1) * n, d1


def render(view: hl.View, pts) -> np.ndarray:
    """把体积采样点投影并填充为掩码。"""
    w, h = SIZE
    Pc = (view.T_cam_base[:3, :3] @ pts.T).T + view.T_cam_base[:3, 3]
    uv = np.rint(view.cam.project(Pc, SIZE)).astype(int)
    ok = (Pc[:, 2] > 0.02) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    mask = np.zeros((h, w), np.uint8)
    mask[uv[ok, 1], uv[ok, 0]] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def make_views(cal, pts, top_point, names):
    """head：头部相机；top：TCP 位于顶面中心正上方 10 cm；oblique：接近方向向外倾斜 30°、TCP 距顶面中心 22 cm。"""
    views = []
    blank = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    n = cal.table_n[ARM]
    for name in names:
        if name == "head":
            v = hl.View.head(cal, ARM, blank)
        elif name == "top":
            pose = cal.flange_for_tcp(ARM, top_point + 0.10 * n, np.radians(225), 0.0)
            v = hl.View.wrist(cal, ARM, pose, blank, "top")
        else:
            R = cal.approach_R(ARM, top_point, np.radians(225), np.radians(30))
            pose = cal.flange_for_R(ARM, top_point - 0.22 * R[:, 0], R)
            v = hl.View.wrist(cal, ARM, pose, blank, "oblique")
        v.mask = render(v, pts)
        assert v.mask.sum() > 500, f"{name} 视角看不到物体"
        views.append(v)
    return views


def run(cal, pts, top_point, names, voxel=0.005):
    views = make_views(cal, pts, top_point, names)
    centre = hl.coarse_from_mask(cal, ARM, views[0].mask)
    h = hl.carve(views, centre, cal.table_p[ARM], cal.table_n[ARM], voxel=voxel)
    return h.describe(), centre


def horiz(cal, v):
    n = cal.table_n[ARM]
    return float(np.linalg.norm(v - (v @ n) * n))


CUP = [(0.0, 0.029), (0.07, 0.041)]                              # 上大下小的杯子：底部直径 5.8 cm，杯口 8.2 cm，高 7 cm
CAN = [(0.0, 0.033), (0.12, 0.033)]                              # 圆柱罐
BOTTLE = [(0.0, 0.033), (0.14, 0.033), (0.16, 0.013), (0.20, 0.013)]   # 瓶子：瓶身直径 6.6 cm，瓶口 2.6 cm，高 20 cm


@pytest.mark.parametrize("name,profile", [("cup", CUP), ("can", CAN)])
@pytest.mark.parametrize("names", [("head", "top"), ("head", "oblique", "top")])
def test_flat_top_revolved(cal, name, profile, names):
    foot = foot_point(cal, XY)
    H, r_top = profile[-1]
    top = foot + H * cal.table_n[ARM]
    d, centre = run(cal, revolve(cal, foot, profile), top, names)
    e_c = horiz(cal, d["top"]["centre"] - top)
    print(f"\n{name:6s} {'+'.join(names):18s} 粗定位误差 {horiz(cal, centre - foot) * 1e3:5.1f} mm | 顶面中心误差 {e_c * 1e3:4.1f} mm | "
          f"顶面宽度 {d['top']['width'] * 1e3:5.1f} mm（真值 {2 * r_top * 1e3:.0f}）| "
          f"height_flat {d['height_flat'] * 1e3:5.1f} mm，height_upper {d['height_upper'] * 1e3:5.1f} mm（真值 {H * 1e3:.0f}）")
    assert e_c < 0.005
    assert abs(d["top"]["width"] - 2 * r_top) < 0.012
    assert abs(d["height_flat"] - H) < 0.012
    assert d["height_upper"] >= H - 0.005


def test_box_axis(cal):
    foot = foot_point(cal, XY)
    yaw = np.radians(30)
    pts, d1 = box(cal, foot, 0.12, 0.06, 0.04, yaw)
    top = foot + 0.04 * cal.table_n[ARM]
    d, _ = run(cal, pts, top, ("head", "oblique", "top"))
    t = d["top"]
    ang = np.degrees(np.arccos(min(1.0, abs(float(t["axis"] @ d1)))))
    print(f"\nbox    顶面中心误差 {horiz(cal, t['centre'] - top) * 1e3:4.1f} mm | 长 {t['length'] * 1e3:5.1f} / 宽 {t['width'] * 1e3:5.1f} mm"
          f"（真值 120 / 60）| 主轴夹角误差 {ang:4.1f}° | height_flat {d['height_flat'] * 1e3:5.1f} mm（真值 40）")
    assert horiz(cal, t["centre"] - top) < 0.006
    assert ang < 8.0
    assert abs(t["width"] - 0.06) < 0.012 and abs(t["length"] - 0.12) < 0.015
    assert abs(d["height_flat"] - 0.04) < 0.012


def test_bottle_height(cal):
    """顶部收窄的物体：height_flat 取到瓶口高度，height_upper 不低于真实高度。"""
    foot = foot_point(cal, XY)
    top = foot + 0.20 * cal.table_n[ARM]
    d, _ = run(cal, revolve(cal, foot, BOTTLE), top, ("head", "oblique", "top"))
    print(f"\nbottle height_flat {d['height_flat'] * 1e3:5.1f} mm，height_upper {d['height_upper'] * 1e3:5.1f} mm（真值 200）| "
          f"底部截面宽度 {d['base']['width'] * 1e3:5.1f} mm（真值 66）")
    assert d["height_upper"] >= 0.195
    assert abs(d["height_flat"] - 0.20) < 0.012
    assert abs(d["base"]["width"] - 0.066) < 0.012


def test_calibration_error_tolerance(cal):
    """腕部相机位姿加入 5 mm 平移误差：未膨胀的掩码仍能得到非空轮廓体，顶面中心误差与位姿误差同量级。"""
    foot = foot_point(cal, XY)
    top = foot + 0.07 * cal.table_n[ARM]
    views = make_views(cal, revolve(cal, foot, CUP), top, ("head", "top"))
    T = np.linalg.inv(views[1].T_cam_base)
    T[:3, 3] += np.array([0.005, 0.0, 0.0])
    views[1].T_cam_base = np.linalg.inv(T)
    h = hl.carve(views, hl.coarse_from_mask(cal, ARM, views[0].mask), cal.table_p[ARM], cal.table_n[ARM])
    d = h.describe()
    e = horiz(cal, d["top"]["centre"] - top)
    print(f"\ncup    腕部位姿偏 5 mm 时顶面中心误差 {e * 1e3:4.1f} mm")
    assert e < 0.009


def test_empty_hull_raises(cal):
    foot = foot_point(cal, XY)
    top = foot + 0.07 * cal.table_n[ARM]
    views = make_views(cal, revolve(cal, foot, CUP), top, ("head", "top"))
    h = hl.carve(views, foot + np.array([0.5, 0.0, 0.0]), cal.table_p[ARM], cal.table_n[ARM])
    with pytest.raises(ValueError, match="轮廓体为空"):
        h.describe()


def nadir_views(cal, pts, centre_a, centre_b):
    """两个相机光心垂直向下的腕部视角：光心分别位于 centre_a、centre_b。"""
    blank = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    views = []
    for i, c in enumerate((centre_a, centre_b)):
        v = hl.View.wrist(cal, ARM, cal.flange_for_camera_nadir(ARM, c, np.radians(200)), blank, f"nadir{i}")
        v.mask = render(v, pts)
        assert v.mask.sum() > 500
        assert v.occluded_fraction() < 0.02, "物体轮廓触及图像边界"
        views.append(v)
    return views


@pytest.mark.parametrize("name,profile", [("cup", CUP), ("can", CAN)])
def test_parallax_top(cal, name, profile):
    """相机光心位于顶面正上方的两个腕部视角（水平间距 4 cm、高度相差 5 cm）的视差高度与顶面尺寸。"""
    e1, e2, n = basis(cal)
    foot = foot_point(cal, XY)
    H, r_top = profile[-1]
    top = foot + H * n
    # 第一个视角的光心相对顶面中心偏 1 cm，模拟粗定位误差
    views = nadir_views(cal, revolve(cal, foot, profile), top + 0.01 * e1 + 0.20 * n, top + 0.03 * e2 + 0.15 * n)
    r = hl.parallax_top(views[0], views[1], cal.table_p[ARM], n)
    print(f"\n{name:6s} 视差高度 {r['height'] * 1e3:5.1f} mm（真值 {H * 1e3:.0f}）| 中心误差 {horiz(cal, r['centre'] - top) * 1e3:4.1f} mm | "
          f"宽度 {r['width'] * 1e3:5.1f} mm（真值 {2 * r_top * 1e3:.0f}）| baseline {r['baseline'] * 1e3:.0f} mm，residual {r['residual'] * 1e3:.1f} mm")
    assert abs(r["height"] - H) < 0.004
    assert horiz(cal, r["centre"] - top) < 0.003
    assert abs(r["width"] - 2 * r_top) < 0.004


def test_parallax_box(cal):
    e1, e2, n = basis(cal)
    foot = foot_point(cal, XY)
    pts, d1 = box(cal, foot, 0.12, 0.06, 0.04, np.radians(30))
    top = foot + 0.04 * n
    views = nadir_views(cal, pts, top + 0.01 * e1 + 0.20 * n, top + 0.02 * e2 + 0.15 * n)
    r = hl.parallax_top(views[0], views[1], cal.table_p[ARM], n)
    ang = np.degrees(np.arccos(min(1.0, abs(float(r["axis"] @ d1)))))
    print(f"\nbox    视差高度 {r['height'] * 1e3:5.1f} mm（真值 40）| 中心误差 {horiz(cal, r['centre'] - top) * 1e3:4.1f} mm | "
          f"长 {r['length'] * 1e3:5.1f} / 宽 {r['width'] * 1e3:5.1f} mm（真值 120 / 60）| 主轴夹角误差 {ang:.1f}°")
    assert abs(r["height"] - 0.04) < 0.004
    assert abs(r["width"] - 0.06) < 0.004 and abs(r["length"] - 0.12) < 0.004 and ang < 3.0


def test_parallax_underestimates_when_wall_visible(cal):
    """光心在顶面范围之外时能看到直壁物体的侧壁，高度被低估（适用条件的反例）。"""
    e1, e2, n = basis(cal)
    foot = foot_point(cal, XY)
    top = foot + 0.12 * n
    views = nadir_views(cal, revolve(cal, foot, CAN), top + 0.09 * e1 + 0.20 * n, top + 0.15 * n)
    r = hl.parallax_top(views[0], views[1], cal.table_p[ARM], n)
    assert r["height"] < 0.12 - 0.008


def test_part_offset_between_head_masks(cal):
    """头部图像中部位相对物体沿长边方向的位置：柄在物体的一端（柄 5.5 cm、整体 12.5 cm）。偏移取范围中点之差，d_lo / d_hi 为
    部位距物体两端的距离；柄粗杆细时面积重心偏向柄，范围中点不受影响。"""
    import target as tg

    foot = foot_point(cal, XY)
    e1, e2, n = basis(cal)
    d1 = e1
    handle, _ = box(cal, foot + 0.035 * d1, 0.055, 0.018, 0.02, 0.0)
    shaft, _ = box(cal, foot - 0.0275 * d1, 0.07, 0.008, 0.008, 0.0)
    blank = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    head = hl.View.head(cal, ARM, blank)
    m_obj, m_part = render(head, np.vstack([handle, shaft])) > 0, render(head, handle) > 0
    for sign in (1.0, -1.0):
        p = tg.part_offset(cal, ARM, m_obj, m_part, sign * d1, 0.01)
        assert p is not None
        assert abs(abs(p["off"]) - 0.035) < 0.012 and abs(p["half"] - 0.0275) < 0.008, p
        assert abs(float(p["axis0"] @ d1)) > 0.99
        near, far = sorted([p["d_lo"], p["d_hi"]])
        assert near < 0.012 and abs(far - 0.07) < 0.015, (p["d_lo"], p["d_hi"])                    # 柄贴着一端，距另一端约 7 cm


def test_make_target_aims_at_part_of_lying_object(cal):
    """平放的物体（柄 5.5 cm、整体 12.5 cm，高 2 cm）：部位在投影高度附近，瞄准点移到柄的中点（物体中点沿长边方向 +3.5 cm）。"""
    import target as tg

    foot = foot_point(cal, XY)
    e1, _, _ = basis(cal)
    handle, _ = box(cal, foot + 0.035 * e1, 0.055, 0.018, 0.02, 0.0)
    shaft, _ = box(cal, foot - 0.0275 * e1, 0.07, 0.008, 0.008, 0.0)
    head = hl.View.head(cal, ARM, np.zeros((SIZE[1], SIZE[0]), np.uint8))
    m_obj, m_part = render(head, np.vstack([handle, shaft])) > 0, render(head, handle) > 0
    t = tg.make_target(SimpleNamespace(calib=cal), ARM, "s", None, [1, 3], head_mask=m_obj, head_prompt="text:screwdriver",
                       part_mask=m_part, part_name="handle")
    assert t["part"] is not None and t["part_why"] is None
    assert horiz(cal, tg.aim_foot(t) - (foot + 0.035 * e1)) < 0.015, tg.aim_foot(t) - foot


BOTTLE_20261201 = Path(__file__).resolve().parent / "testdata/20261201_bottle"


def test_make_target_ignores_cap_offset_of_upright_bottle_20261201():
    """2026-12-01 17:42 实机（new_4090，左臂，14:20 标定）：直立的透明水瓶（高 17.7 cm、直径 6.5 cm），模型给出 grasp_part "cap"、
    高度 [18, 24] cm。头部掩码为记录的瓶身掩码；瓶盖掩码取 17:43 同一瓶子的瓶盖分割结果（"water bottle cap"），平移到瓶身掩码顶端
    （记录的部位偏移 −11.72 cm，用此掩码求得 −11.2 cm）。瓶盖在瓶子轴线正上方，瞄准点须落在瓶子上：修正前瞄准点在瓶子远离头部相机一侧
    约 12 cm 外（三次顶部下抓跟踪失败、一次侧向抓取扫过瓶身把瓶子推开），修正后与瓶子中心相差不超过 2 cm。瓶子中心的真值：
    瓶子模型按标定投影到头部图像后与瓶身掩码重合度（IoU 0.90）最高的位置。"""
    pytest.importorskip("robot_utils.calibration")
    import target as tg

    tcp = json.loads((Path(__file__).resolve().parent / "tcp_override_robot_calib_new4090.json").read_text())
    c = gg.Calib(str(BOTTLE_20261201 / "calibration_robot_calib_20261201_1420.yaml"), {a: tcp[a] for a in ("left", "right")})
    m_obj = cv2.imread(str(BOTTLE_20261201 / "174109_s008_head_water_bottle.png"), cv2.IMREAD_GRAYSCALE) > 0
    m_cap = cv2.imread(str(BOTTLE_20261201 / "174109_s008_head_cap.png"), cv2.IMREAD_GRAYSCALE) > 0
    t = tg.make_target(SimpleNamespace(calib=c), "left", "s008", None, [18, 24], head_mask=m_obj, head_prompt="text:water bottle",
                       text=["water bottle", "bottle", "cap"], part_mask=m_cap, part_name=["cap"])
    truth = np.array([-0.4728, -0.2263])
    aim = tg.aim_foot(t)[:2]
    assert np.linalg.norm(aim - truth) < 0.02, (aim, truth)
    assert np.linalg.norm(aim - np.asarray(t["fp"]["centre"])[:2]) <= 0.5 * t["fp"]["length"]      # 瞄准点在瓶子的占地范围内
    assert t["part"] is None and "超出占地范围" in t["part_why"]
