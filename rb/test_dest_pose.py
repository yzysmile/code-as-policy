"""带模型的放置目标的位姿估计（dest_pose.py）的离线测试：合成的头部轮廓与腕部边线图像，不需要机械臂。

    cd rb && CALIB=/tmp/calib_rb.json uv run --no-project --python 3.11 --with numpy --with opencv-python-headless --with pytest \
      python -m pytest test_dest_pose.py -q
"""

from __future__ import annotations

import cv2
import numpy as np

import dest_model
import dest_pose as dp
from test_hull import ARM, cal, foot_point  # noqa: F401  （cal 为 fixture）

MODEL = dest_model.load("tray7")


def yaw_diff(a, b, period=2 * np.pi):
    return abs((a - b + period / 2) % period - period / 2)


def test_fit_head_recovers_position_and_orientation_up_to_quarter_turns(cal):  # noqa: F811
    """头部掩码 → 位置误差 ≤ 1 cm；4 个假设相差 90°，其中一个的朝向误差 ≤ 3°。外形接近正方形，头部轮廓不足以区分这 4 个朝向。"""
    geom = dp.geometry(MODEL)
    origin, yaw = foot_point(cal, (-0.44, 0.22)), np.radians(25.0)
    mask = dp._silhouette(cal, ARM, geom, origin, yaw, (960, 1280), 1.0)
    hyps = dp.fit_head(cal, ARM, mask, MODEL)
    assert len(hyps) == 4 and hyps[0]["iou"] > 0.93
    best = min(hyps, key=lambda h: yaw_diff(h["yaw"], yaw))
    assert yaw_diff(best["yaw"], yaw) < np.radians(3.0), np.degrees(best["yaw"])
    assert np.linalg.norm(best["origin"] - origin) < 0.01
    ys = sorted(np.degrees(h["yaw"]) % 360 for h in hyps)
    assert all(abs((ys[(i + 1) % 4] - ys[i]) % 360 - 90) < 8 for i in range(4)), ys


def test_refine_wrist_aligns_rim_lines_and_picks_the_orientation(cal):  # noqa: F811
    """腕部图像中画有托盘的沿口边线：从偏 1.5 cm、4° 的初值出发，4 个朝向假设里选出正确的一个，位置误差 ≤ 3 mm、朝向误差 ≤ 1°。"""
    geom = dp.geometry(MODEL)
    n = cal.table_n[ARM]
    origin, yaw = foot_point(cal, (-0.44, 0.22)), np.radians(25.0)
    pose6 = cal.flange_for_camera_nadir(ARM, origin + 0.45 * n, 0.0)
    img = np.full((960, 1280), 220, np.uint8)
    for pts in [geom["rim"]] + geom["slots"]:
        uv = np.rint(cal.project_wrist(ARM, pose6, dp.to_arm(cal, ARM, pts, origin, yaw))).astype(np.int32)
        cv2.polylines(img, [uv], True, 40, 3)
    xdir, ydir, _ = dp.axes(cal, ARM, 0.0)
    hyps = [{"origin": origin + 0.015 * xdir - 0.01 * ydir, "yaw": yaw + np.radians(4.0) + k * np.pi / 2} for k in range(4)]
    r = dp.refine_wrist(cal, ARM, pose6, img, MODEL, hyps)
    assert r["ok"], r
    assert yaw_diff(r["yaw"], yaw) < np.radians(1.0) and np.linalg.norm(r["origin"] - origin) < 0.003, r
    assert r["edge_px"] < dp.EDGE_MARGIN * r["second_px"]
    blank = dp.refine_wrist(cal, ARM, pose6, np.full((960, 1280), 220, np.uint8), MODEL, hyps)      # 没有边缘的图像：不采用
    assert not blank["ok"] and "平均距离" in blank["why"]


def test_align_head_recovers_head_registration_offset(cal):  # noqa: F811
    """头部图像中画有托盘的沿口边线，初值（腕部对齐的位姿）偏 3 cm、3°（2026-11-30 实测的头部—左臂配准偏差）：
    对齐后位置误差 ≤ 5 mm（头部相机离托盘较远且斜视，1 px 对应的距离大于腕部图像）、朝向误差 ≤ 0.5°；没有边缘的图像不采用。"""
    geom = dp.geometry(MODEL)
    origin, yaw = foot_point(cal, (-0.44, 0.22)), np.radians(98.0)
    img = np.full((960, 1280), 220, np.uint8)
    for pts in [geom["rim"]] + geom["slots"]:
        uv = np.rint(cal.project_head(ARM, dp.to_arm(cal, ARM, pts, origin, yaw))).astype(np.int32)
        cv2.polylines(img, [uv], True, 40, 2)
    xdir, ydir, _ = dp.axes(cal, ARM, 0.0)
    seed = origin + 0.005 * xdir - 0.03 * ydir
    r = dp.align_head(cal, ARM, img, MODEL, seed, yaw + np.radians(3.0))
    assert r["ok"], r
    assert np.linalg.norm(r["origin"] - origin) < 0.005 and yaw_diff(r["yaw"], yaw) < np.radians(0.5), r
    assert r["edge_px"] < r["seed_px"] and 25.0 < r["shift_mm"] < 35.0
    blank = dp.align_head(cal, ARM, np.full((960, 1280), 220, np.uint8), MODEL, seed, yaw)
    assert not blank["ok"] and "平均距离" in blank["why"]


def test_head_rotation_compensates_a_head_extrinsic_tilt(cal):  # noqa: F811
    """头部外参带 3° 的姿态误差（绕光心）：头部图像中托盘的沿口边线偏离腕部对齐的位姿约 3 cm。align_head 测出偏差，head_rotation 求出
    补偿转动，Calib.fix_head 应用后：离托盘 30 cm 的桌面上一点，头部投影与真值之差由 36.6 px 降到 4.2 px，托盘处再次对齐的偏差 ≤ 6 mm；
    fix_head(None) 恢复。剩余的约 4 px 是绕“相机 → 托盘”视线的转动分量：一个托盘确定不了它，再补偿一轮也不减小。"""
    geom = dp.geometry(MODEL)
    origin, yaw = foot_point(cal, (-0.44, 0.22)), np.radians(98.0)
    img = np.full((960, 1280), 220, np.uint8)
    for pts in [geom["rim"]] + geom["slots"]:                 # 真实外参下拍到的头部图像
        cv2.polylines(img, [np.rint(cal.project_head(ARM, dp.to_arm(cal, ARM, pts, origin, yaw))).astype(np.int32)], True, 40, 2)
    probe = foot_point(cal, (-0.30, -0.05))                  # 桌面上远离托盘的一点
    uv_true = cal.project_head(ARM, [probe])[0]
    T_true = cal.T_base_head[ARM].copy()
    axis = np.array([0.3, -0.5, 0.81]) / np.linalg.norm([0.3, -0.5, 0.81])
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = np.radians(3.0)
    try:
        cal.T_base_head[ARM] = T_true.copy()
        cal.T_base_head[ARM][:3, :3] = (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)) @ T_true[:3, :3]   # 标定文件中的（有误差的）外参
        assert np.linalg.norm(cal.project_head(ARM, [probe])[0] - uv_true) > 15.0
        h = dp.align_head(cal, ARM, img, MODEL, origin, yaw)
        assert h["ok"] and h["shift_mm"] > 15.0, h
        R, angle, resid = dp.head_rotation(cal, ARM, MODEL, {"origin": origin, "yaw": yaw}, h)
        assert abs(np.degrees(angle) - 3.0) < 0.6 and np.degrees(resid) < 0.5
        cal.fix_head(ARM, R)
        assert np.linalg.norm(cal.project_head(ARM, [probe])[0] - uv_true) < 6.0      # 一次补偿：36.6 → 4.2 px
        assert dp.align_head(cal, ARM, img, MODEL, origin, yaw)["shift_mm"] <= 6.0
        cal.fix_head(ARM, None)
        assert np.linalg.norm(cal.project_head(ARM, [probe])[0] - uv_true) > 15.0
    finally:
        cal.T_base_head[ARM] = T_true
        cal.__dict__.pop("_T_base_head_file", None)
        cal.__dict__.pop("head_fix", None)
