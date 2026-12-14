"""grasp_geom 离线测试（不需要硬件）。

    CALIB=/path/to/calibration.json uv run --no-project --with numpy --with opencv-python-headless --with pytest \
        python -m pytest rb/test_geom.py -q
"""

import os

import numpy as np
import pytest

import grasp_geom as gg

CALIB = os.environ.get("CALIB", gg.DEFAULT_CALIB)
pytestmark = pytest.mark.skipif(not os.path.exists(CALIB), reason=f"缺少标定文件 {CALIB}")


@pytest.fixture(scope="module")
def cal():
    return gg.Calib(CALIB)


def test_rpy_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        rpy = rng.uniform([-np.pi, -np.pi / 2, -np.pi], [np.pi, np.pi / 2, np.pi])
        R = gg.rpy_to_R(*rpy)
        assert np.allclose(gg.rpy_to_R(*gg.R_to_rpy(R)), R, atol=1e-9)


@pytest.mark.parametrize("arm", gg.ARMS)
def test_topdown_orientation(cal, arm):
    for psi in np.radians([0, 30, 90, 150]):
        R = cal.topdown_R(arm, psi)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(R[:, 0], -cal.table_n[arm])
        # rpy 往返（垂直向下接近 pitch = π/2 奇异位置）
        rpy = gg.R_to_rpy(R)
        assert abs(rpy[1]) <= np.pi / 2 and np.allclose(gg.rpy_to_R(*rpy), R, atol=1e-9)


@pytest.mark.parametrize("arm", gg.ARMS)
def test_flange_tcp_roundtrip(cal, arm):
    p = np.array([-0.45, 0.1 if arm == "left" else -0.1, 0.10])
    pose = cal.flange_for_tcp(arm, p, np.radians(30))
    assert np.allclose(cal.tcp_of(arm, pose), p, atol=1e-9)


@pytest.mark.parametrize("arm", gg.ARMS)
def test_head_roundtrip(cal, arm):
    for uv in ([640, 480], [300, 700], [1000, 800]):
        P = cal.head_point(arm, uv, 0.05)
        assert np.isclose(cal.height_of(arm, P), 0.05, atol=1e-9)
        assert np.allclose(cal.project_head(arm, [P])[0], uv, atol=1e-3)


@pytest.mark.parametrize("arm", gg.ARMS)
def test_wrist_roundtrip_and_servo(cal, arm):
    target = np.array([-0.45, 0.15 if arm == "left" else -0.15, cal.table_p[arm][2] + 0.08])
    h = cal.height_of(arm, target)
    hover_tcp = target + 0.12 * cal.table_n[arm]
    pose = cal.flange_for_tcp(arm, hover_tcp, np.radians(20))
    uv = cal.project_wrist(arm, pose, [target])[0]
    assert np.allclose(cal.wrist_point(arm, pose, uv, h), target, atol=1e-6)
    delta, P = cal.servo_delta(arm, pose, uv, h)
    assert np.linalg.norm(delta) < 1e-6          # 目标在接近轴上：无需修正
    off = np.array([0.02, -0.01, 0.0])
    off -= (off @ cal.table_n[arm]) * cal.table_n[arm]      # 偏移保持在同一高度平面内
    uv2 = cal.project_wrist(arm, pose, [target + off])[0]
    delta2, _ = cal.servo_delta(arm, pose, uv2, h)
    assert np.allclose(delta2, off, atol=1e-6)


@pytest.mark.parametrize("arm", gg.ARMS)
def test_cup_from_head_synthetic(cal, arm):
    n = cal.table_n[arm]
    centre = cal.table_p[arm] + np.array([0.05, 0.02 if arm == "left" else -0.02, 0.0])
    centre = centre - ((centre - cal.table_p[arm]) @ n) * n
    r, H = 0.037, 0.095
    o = cal.T_base_head[arm][:3, 3]
    view = centre - o
    view_h = view - (view @ n) * n
    view_h /= np.linalg.norm(view_h)
    side = np.cross(n, view_h)
    bottom = cal.project_head(arm, [centre - r * view_h])[0]
    rim_c = centre + H * n
    rim = cal.project_head(arm, [rim_c, rim_c + r * side, rim_c - r * side])
    left, right = sorted([rim[1], rim[2]], key=lambda p: p[0])
    est = cal.cup_from_head(arm, bottom, rim[0], left, right)
    assert np.linalg.norm(est["centre_table"] - centre) < 0.005
    assert abs(est["height"] - H) < 0.005
    assert abs(est["diameter"] - 2 * r) < 0.005


def test_finger_path_check(cal):
    """开合方向沿 x 的竖直向下姿态：指尖从杯口内侧上方斜向下降判为干涉，竖直下降不干涉。"""
    R = cal.topdown_R("left", 0.0)
    n = cal.table_n["left"]
    axis = cal.table_p["left"] + np.array([-0.4, 0.1, 0.0])
    axis = axis + (0.065 - cal.height_of("left", axis)) * n               # 杯口中心，高 6.5 cm
    c = R[:, 2]
    kw = dict(R=R, width=0.1, axis_p=axis, diameter=0.08, rim_height=0.065, finger_margin=0.003, rim_margin=0.02)
    start = axis - 0.027 * c + 0.03 * n                                    # 一侧指尖距杯轴 2.3 cm
    target = axis - 0.03 * n
    assert cal.finger_path_check("left", [start, target], **kw)["hit"]
    above = axis + 0.045 * n
    assert not cal.finger_path_check("left", [start, above, target], **kw)["hit"]
    assert not cal.finger_path_check("left", [axis + 0.03 * n, target], **kw)["hit"]
    tips = cal.finger_tips(axis, R, 0.1)
    assert np.allclose(np.linalg.norm(tips - axis, axis=1), 0.05)


def test_rim_circle(cal):
    centre = np.array([-0.4, 0.1, 0.05])
    pts = cal.rim_circle("left", centre, 0.08)
    assert np.allclose(np.linalg.norm(pts - centre, axis=1), 0.04)
    assert np.allclose((pts - centre) @ cal.table_n["left"], 0.0)
