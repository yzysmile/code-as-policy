"""运动中定位（estimate.py）的离线测试：合成物体，相机沿一条从斜上方到正上方的路径接近。

    cd rb && CALIB=/tmp/calib_rb.json PYTHONPATH=../../robot_utils/src uv run --no-project --python 3.11 \
      --with numpy --with pyyaml --with opencv-python-headless --with pin --with pytest python -m pytest test_estimate.py -q
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import grasp_geom as gg
import hull as hl
from estimate import CuboidEstimator
from test_hull import basis, box, foot_point, render, revolve

ARM = "left"
CALIB = os.environ.get("CALIB", "/tmp/calib_rb.json")


@pytest.fixture(scope="module")
def cal():
    if not os.path.exists(CALIB):
        pytest.skip(f"缺少标定文件 {CALIB}")
    return gg.Calib(CALIB)


def approach(cal, foot, pts, start=0.26, n_views=12, ignore=None):
    """相机光轴竖直向下，从水平距离 start、高 0.50 m 处接近到目标正上方 0.36 m。返回 [(pose6, mask), ...]。"""
    e1, _, n = basis(cal)
    blank = np.zeros((960, 1280), np.uint8)
    out = []
    for s in np.linspace(1.0, 0.0, n_views):
        pose = cal.flange_for_camera_nadir(ARM, foot + s * start * e1 + (0.36 + 0.14 * s) * n, 0.0)
        out.append((pose, render(hl.View.wrist(cal, ARM, pose, blank), pts) > 0))
    return out


def horiz(cal, v):
    n = cal.table_n[ARM]
    return float(np.linalg.norm(v - (v @ n) * n))


@pytest.mark.parametrize("dims, yaw", [((0.062, 0.035, 0.012), 0.6), ((0.07, 0.03, 0.05), -0.4), ((0.25, 0.175, 0.09), 0.3)])
def test_box_shapes_converge(cal, dims, yaw):
    """扁平积木、条形物体、盒子：初值的中心偏 2 cm、尺寸、朝向与高度都不准，接近结束时中心、长宽、高度收敛到真值附近。"""
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, 0.10))
    pts, d1 = box(cal, foot, dims[0], dims[1], dims[2], yaw)
    # 初值的偏差取头部占地估计的量级：中心 2 cm，长宽 ±15%，朝向 10°，高度偏大 30% + 1 cm。偏差更大时大件物体会停在局部最优
    # （见 estimate.py 的“已知限制”）
    ax0 = np.cos(yaw + np.radians(10.0)) * e1 + np.sin(yaw + np.radians(10.0)) * e2
    est = CuboidEstimator(cal, ARM, foot + 0.02 * e2 - 0.01 * e1, dims[0] * 1.15, dims[1] * 0.85, ax0, dims[2] * 1.3 + 0.01)
    hist = [est.add(p, m) for p, m in approach(cal, foot, pts)]
    r = hist[-1]
    assert r["refined"] and r["n_views"] == 12
    assert horiz(cal, r["centre"] - foot) < 0.004, horiz(cal, r["centre"] - foot)
    assert abs(r["length"] - dims[0]) < 0.008 and abs(r["width"] - dims[1]) < 0.008, (r["length"], r["width"])
    assert abs(r["height"] - dims[2]) < 0.01, r["height"]
    assert r["height_upper"] >= dims[2]
    assert abs(abs(r["axis"] @ d1) - 1.0) < 0.03                              # 长边方向
    # 途中（还没有俯视帧）中心已在 1 cm（大件物体为长边的 6%）以内。取第 7 帧：大件物体在前 6 帧中一端位于图像边界附近，模型的这一端
    # 在图像之外、没有被约束（length_open），长度保持初值（偏大 15%），中心偏约 2 cm；该端进入图像后即收敛
    mid = hist[6]
    assert not mid["refined"] and horiz(cal, mid["centre"] - foot) < max(0.01, 0.06 * dims[0]), horiz(cal, mid["centre"] - foot)


def test_round_object_height_upper_covers_the_top(cal):
    """球形物体：俯视轮廓在赤道高度，高度估计偏低是预期的；高度上界须不低于最高点。"""
    e1, _, n = basis(cal)
    foot = foot_point(cal, (-0.42, 0.10))
    r0 = 0.035
    prof = [(r0 - r0 * np.cos(t), r0 * np.sin(t)) for t in np.linspace(0.05, np.pi - 0.05, 30)]      # (高度, 半径)
    pts = revolve(cal, foot, prof)
    est = CuboidEstimator(cal, ARM, foot + 0.015 * e1, 0.05, 0.05, e1, 0.065)
    r = [est.add(p, m) for p, m in approach(cal, foot, pts)][-1]
    assert r["refined"] and horiz(cal, r["centre"] - foot) < 0.004
    assert abs(r["length"] - 2 * r0) < 0.008 and abs(r["width"] - 2 * r0) < 0.008
    assert r["height_upper"] >= 2 * r0 - 0.005, (r["height"], r["height_upper"])


def test_empty_masks_do_not_update(cal):
    e1, _, _ = basis(cal)
    foot = foot_point(cal, (-0.42, 0.10))
    pts, _ = box(cal, foot, 0.06, 0.03, 0.03, 0.0)
    views = approach(cal, foot, pts)
    est = CuboidEstimator(cal, ARM, foot, 0.06, 0.03, e1, 0.03)
    assert est.add(views[0][0], np.zeros((960, 1280), bool)) is None           # 还没有任何有效帧
    a = est.add(*views[0])
    b = est.add(views[1][0], np.zeros((960, 1280), bool))                        # 跟踪丢失的帧：沿用上一次的估计
    assert b["n_views"] == 1 and np.allclose(a["centre"], b["centre"])


@pytest.mark.parametrize("shift_cm", [4.5, 6.0])
def test_first_view_that_does_not_match_its_pose_is_outvoted(cal, shift_cm):
    """第一个视角的掩码与它的位姿不符（掩码在偏移 shift_cm 的位姿上渲染）：单个视角可以沿视线平移、同时压低高度而拟合上，估计的中心
    随之离开目标；之后的帧与这个估计完全不相交。估计尚未由俯视帧确定时，丢弃一帧之前按“相符的视角数”判断不相符的是哪一方
    （CuboidEstimator._reseed），第五帧起改用以新帧为起点的估计，接近结束时中心、高度回到真值。此前这些帧被逐帧丢弃，估计停在
    错误的位置（本测试偏移 4.5~6 cm：中心偏 4.5~5.4 cm、只有 4 个视角、没有俯视精修；2026-11-18 合成世界的篓子场景：其后 460 帧
    全部被丢弃，中心偏 7.8 cm）。偏移不超过 4 cm（仍有重合，局部搜索自己能回来）或超过 6.5 cm（第一帧与初值不相交，拟合不动）时不触发。"""
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, 0.10))
    dims = (0.07, 0.03, 0.04)
    pts, d1 = box(cal, foot, *dims, 0.5)
    views = approach(cal, foot, pts, n_views=16)
    p0 = np.asarray(views[0][0], float)
    p_bad = p0.copy()
    p_bad[:3] += shift_cm / 100.0 * e2
    views[0] = (p0, render(hl.View.wrist(cal, ARM, p_bad, np.zeros((960, 1280), np.uint8)), pts) > 0)
    est = CuboidEstimator(cal, ARM, foot + 0.003 * e1, dims[0] * 1.1, dims[1] * 1.1, d1, dims[2])
    hist, reseeded = [], []
    for p, m in views:
        hist.append(est.add(p, m))
        reseeded.append(bool(est.last["reseeded"]))
    assert horiz(cal, hist[0]["centre"] - foot) > 0.5 * shift_cm / 100.0          # 第一帧之后估计确实被带偏
    assert not any(reseeded[:4]) and reseeded[4], reseeded                        # 视角数达到 CONSIST_VIEWS、新的一帧将被丢弃时改用新起点
    r = hist[-1]
    assert r["refined"] and r["n_views"] >= 14
    assert horiz(cal, r["centre"] - foot) < 0.004, horiz(cal, r["centre"] - foot)
    assert abs(r["height"] - dims[2]) < 0.01, r["height"]


def test_single_outlier_frame_does_not_replace_the_estimate(cal):
    """估计与已有视角相符时，单独一帧不相符的掩码（跟踪器跳到别处）不改变估计：相符的视角数不占多数。"""
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, 0.10))
    dims = (0.07, 0.03, 0.04)
    pts, d1 = box(cal, foot, *dims, 0.5)
    other = box(cal, foot + 0.09 * e2, *dims, 0.5)[0]                            # 9 cm 外的另一件物体
    views = approach(cal, foot, pts, n_views=16)
    est = CuboidEstimator(cal, ARM, foot + 0.003 * e1, dims[0] * 1.1, dims[1] * 1.1, d1, dims[2])
    for k, (p, m) in enumerate(views[:6]):
        if k in (1, 4):                                                          # 第 2、5 帧的掩码落在另一件物体上
            m = render(hl.View.wrist(cal, ARM, p, np.zeros((960, 1280), np.uint8)), other) > 0
        r = est.add(p, m)
        assert not est.last["reseeded"], k
        if k >= 2:
            assert horiz(cal, r["centre"] - foot) < 0.012, (k, horiz(cal, r["centre"] - foot))


def _cut(mask, y_max: float):
    """把图像第 y_max 行以下当作夹爪遮挡区：返回 (遮挡区以外的掩码, ignore)。"""
    ign = np.zeros(mask.shape, bool)
    ign[int(y_max):] = True
    return mask & ~ign, ign


@pytest.mark.parametrize("prior_len", [0.16, 0.20, 0.26])
def test_hidden_end_does_not_inflate_the_length(cal, prior_len):
    """细长物体（20 × 4.8 × 2 cm）的一端始终在夹爪遮挡区之下（各帧掩码沿长边被遮去靠近图像下方的 30%）：这一端沿长边加长模型不改变
    重合度。估计的长度不得超过 max(看得到的范围, 初值) + 1 cm，且结果标明长度没有被约束（length_open）；宽度两侧都看得到，
    width_open 为 False。此前坐标搜索把被遮住的一端越推越远（2026-11-19 / 20 实拍：24.5、27.7 cm，见 test_real）。"""
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, 0.10))
    dims = (0.20, 0.048, 0.02)
    pts, d1 = box(cal, foot, *dims, np.pi / 2)                                   # 长边沿 e2：在俯视图像中沿纵向
    views = approach(cal, foot, pts, n_views=8)
    r = None
    est = CuboidEstimator(cal, ARM, foot + 0.01 * e1, prior_len, dims[1], d1, dims[2])
    for p, m in views:
        ys = np.nonzero(m.any(axis=1))[0]
        cut = ys.min() + 0.7 * (ys.max() - ys.min())                             # 图像下方 30% 被遮住
        m2, ign = _cut(m, cut)
        r = est.add(p, m2, ignore=ign)
    visible = 0.7 * dims[0]
    assert r["length_open"] and not r["width_open"], (r["length_open"], r["width_open"])
    assert r["length"] <= max(visible, prior_len) + 0.01, (r["length"], visible, prior_len)
    assert r["length"] >= visible - 0.015, (r["length"], visible)
    # 截断帧只更新位置与朝向，尺寸由最初两个视角确定（同一竖直平面内，宽度与高度互相牵连）：宽度的容差放宽到 1.5 cm
    assert abs(r["width"] - dims[1]) < 0.015, r["width"]


def test_fully_visible_object_reports_closed_ends(cal):
    """整件物体都看得到时两维都有约束（length_open / width_open 为 False），尺寸与此前相同的精度。"""
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, 0.10))
    dims = (0.15, 0.035, 0.013)
    pts, d1 = box(cal, foot, *dims, 0.4)
    est = CuboidEstimator(cal, ARM, foot + 0.01 * e1, dims[0] * 0.8, dims[1] * 1.1, d1, dims[2])
    hist = [est.add(p, m) for p, m in approach(cal, foot, pts)]
    for r in hist[2:]:
        assert not r["length_open"] and not r["width_open"]
    assert not hist[4]["refined"] and abs(hist[4]["length"] - dims[0]) < 0.01, hist[4]["length"]
