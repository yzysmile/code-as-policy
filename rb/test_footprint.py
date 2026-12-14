"""桌面投影模型（hull.footprint_from_mask）与跨视角关联判据（hull.explain）的离线测试：不同形状、朝向、位置。

运行（Mac 本地，标定文件从 rb 复制到 /tmp/calib_rb.json）：
    cd rb && CALIB=/tmp/calib_rb.json uv run --no-project --python 3.11 --with numpy --with opencv-python-headless \
        --with pytest python -m pytest -q test_footprint.py
"""

from __future__ import annotations

import numpy as np
import pytest

import hull as hl
from test_hull import ARM, SIZE, box, cal, foot_point, render, revolve  # noqa: F401  （cal 为 fixture）

POSITIONS = [(-0.45, 0.10), (-0.35, 0.30), (-0.55, -0.05), (-0.30, 0.45)]        # 工作范围内的 4 个位置（含靠近图像边缘处）
CYLINDER = [(0.0, 0.035), (0.10, 0.035)]
BOWL = [(0.0, 0.03), (0.055, 0.07)]                                               # 上宽下窄
CUP = [(0.0, 0.025), (0.08, 0.0375)]
PLATE = [(0.0, 0.06), (0.02, 0.10)]


def head_mask(cal, pts):
    v = hl.View.head(cal, ARM, np.zeros((SIZE[1], SIZE[0]), np.uint8))
    return render(v, pts) > 0


def horiz(cal, v):
    n = cal.table_n[ARM]
    return float(np.linalg.norm(v - (v @ n) * n))


@pytest.mark.parametrize("xy", POSITIONS)
@pytest.mark.parametrize("dims", [(0.18, 0.04, 0.04), (0.12, 0.06, 0.03), (0.25, 0.03, 0.02), (0.08, 0.08, 0.05)])
def test_box_any_yaw(cal, xy, dims):
    """平放的长方体，每 15° 一个朝向：给出真实高度时，中心误差 ≤ 1.5 cm、长宽误差 ≤ 2 cm；
    不给高度时中心误差不超过“最长弦的 1/4 + 1 cm”；几何上界不低于真实高度。"""
    foot = foot_point(cal, xy)
    lx, ly, h = dims
    for yaw in np.radians(np.arange(0.0, 180.0, 15.0)):
        pts, _ = box(cal, foot, lx, ly, h, yaw)
        m = head_mask(cal, pts)
        fp = hl.footprint_from_mask(cal, ARM, m, h)
        assert fp["height_geom"] >= h - 0.005, (np.degrees(yaw), fp["height_geom"])
        assert horiz(cal, fp["centre"] - foot) <= 0.015, (np.degrees(yaw), horiz(cal, fp["centre"] - foot))
        assert abs(fp["length"] - max(lx, ly)) <= 0.02 and abs(fp["width"] - min(lx, ly)) <= 0.02, (np.degrees(yaw), fp["length"], fp["width"])
        assert fp["shadow_length"] >= max(lx, ly) - 0.005
        f0 = hl.footprint_from_mask(cal, ARM, m)
        n = cal.table_n[ARM]
        o = cal.T_base_head[ARM][:3, 3]
        k = horiz(cal, foot - o) / cal.height_of(ARM, o)                 # 单位高度对应的投影延伸长度
        assert horiz(cal, f0["centre"] - foot) <= 0.25 * k * f0["height_geom"] + 0.01, (np.degrees(yaw), horiz(cal, f0["centre"] - foot))


@pytest.mark.parametrize("xy", POSITIONS)
@pytest.mark.parametrize("name,profile,tol", [("cylinder", CYLINDER, 0.015), ("cup", CUP, 0.02), ("bowl", BOWL, 0.03),
                                              ("plate", PLATE, 0.03)])
def test_revolved_with_true_height(cal, xy, name, profile, tol):
    """回转体：给出真实高度时的中心误差。直柱体 ≤ 1.5 cm；上宽下窄的物体（杯、碗、盘）的占地估计含上沿的投影，误差较大。"""
    foot = foot_point(cal, xy)
    m = head_mask(cal, revolve(cal, foot, profile))
    h = profile[-1][0]
    fp = hl.footprint_from_mask(cal, ARM, m, h)
    assert fp["height_geom"] >= h - 0.005
    assert horiz(cal, fp["centre"] - foot) <= tol, horiz(cal, fp["centre"] - foot)
    assert fp["reach"] >= profile[-1][1]


def test_centre_inside_object_for_elongated_diagonal(cal):
    """2026-11-11 实机故障的情形：斜放的细长物体（18 × 4 × 4 cm），不给高度时粗定位中心仍在物体中部
    （误差 ≤ 4 cm，即长度的 1/4 以内；原实现落在端头，误差约 9 cm）。"""
    foot = foot_point(cal, (-0.43, 0.05))
    for yaw in np.radians([30.0, 45.0, 60.0, 120.0, 135.0, 150.0]):
        pts, _ = box(cal, foot, 0.18, 0.04, 0.04, yaw)
        c = hl.coarse_from_mask(cal, ARM, head_mask(cal, pts))
        assert horiz(cal, c - foot) <= 0.04, (np.degrees(yaw), horiz(cal, c - foot))


def wrist_view(cal, centre, pts, height=0.30):
    n = cal.table_n[ARM]
    pose = cal.flange_for_camera_nadir(ARM, centre + height * n, 0.0)
    v = hl.View.wrist(cal, ARM, pose, np.zeros((SIZE[1], SIZE[0]), np.uint8))
    v.mask = render(v, pts)
    return v


def along_view(cal, foot):
    """头部相机到 foot 的水平视线方向在 test_hull.basis 中的方位角。"""
    from test_hull import basis
    e1, e2, n = basis(cal)
    v = foot - cal.T_base_head[ARM][:3, 3]
    v = v - (v @ n) * n
    return float(np.arctan2(v @ e2, v @ e1))


def test_explain_accepts_same_object_and_rejects_fragment_or_other(cal):
    """跨视角关联：同一物体的两个掩码被完全解释；只覆盖物体一端的小块、相邻的另一个物体、两个物体并成的掩码被拒绝。"""
    n = cal.table_n[ARM]
    foot = foot_point(cal, (-0.43, 0.05))
    pts, d1 = box(cal, foot, 0.18, 0.04, 0.04, along_view(cal, foot) + np.radians(60.0))     # 与头部视线成 60°
    other = revolve(cal, foot_point(cal, (-0.43, 0.20)), PLATE)
    vh = hl.View.head(cal, ARM, head_mask(cal, pts))
    args = dict(centre=foot, plane_p=cal.table_p[ARM], plane_n=n, h_max=0.10, tol_px=(8, 30))
    whole = wrist_view(cal, foot, pts)
    assert hl.explain([vh, whole], **args)["score"] >= 0.98
    for end in (1.0, -1.0):
        frag = wrist_view(cal, foot, pts)
        frag.mask = render(frag, pts[end * ((pts - foot) @ d1) > 0.075])  # 物体一端 1.5 cm 长的一段
        assert frag.mask.sum() > 50 and hl.explain([vh, frag], **args)["score"] < 0.6
    wrong = wrist_view(cal, foot, pts)
    wrong.mask = render(wrong, other)
    assert wrong.mask.sum() > 500 and hl.explain([vh, wrong], **args)["score"] < 0.5
    both = wrist_view(cal, foot, pts)
    both.mask = render(both, np.vstack([pts, other]))                    # 把两个物体并成一个掩码
    assert hl.explain([vh, both], **args)["score"] < 0.9


def test_fragment_along_view_needs_more_height_than_whole(cal):
    """物体沿头部视线方向放置时，“近端的一小块 + 很高”也能解释头部掩码（单个头部视角无法区分长与高）；
    这种候选所需的高度远大于整个物体的掩码，按所需高度最小选择即可排除。"""
    n = cal.table_n[ARM]
    foot = foot_point(cal, (-0.43, 0.05))
    pts, d1 = box(cal, foot, 0.18, 0.04, 0.04, along_view(cal, foot))
    vh = hl.View.head(cal, ARM, head_mask(cal, pts))
    args = dict(centre=foot, plane_p=cal.table_p[ARM], plane_n=n, h_max=0.25, tol_px=(8, 30))
    whole = hl.explain([vh, wrist_view(cal, foot, pts)], **args)
    frag = wrist_view(cal, foot, pts)
    frag.mask = render(frag, pts[(pts - foot) @ d1 < -0.075])            # 靠近头部相机一端的 1.5 cm
    part = hl.explain([vh, frag], **args)
    assert whole["score"] >= 0.98 and whole["required"] <= 0.06
    assert part["required"] >= whole["required"] + 0.05, (part, whole)


def test_explain_tolerates_registration_error(cal):
    """头部与腕部之间 1 cm 的配准误差（腕部视角整体平移）：同一物体仍被接受。"""
    n = cal.table_n[ARM]
    foot = foot_point(cal, (-0.40, 0.15))
    pts, _ = box(cal, foot, 0.18, 0.04, 0.04, np.radians(120.0))
    vh = hl.View.head(cal, ARM, head_mask(cal, pts))
    shifted = wrist_view(cal, foot, pts + np.array([0.008, 0.006, 0.0]))
    e = hl.explain([vh, shifted], foot, cal.table_p[ARM], n, h_max=0.10, tol_px=(8, 30))
    assert e["score"] >= 0.9, e
