"""夹爪碰撞模型、开度掩码选择与容器估计缓存（pickplace.box_cached）的离线测试，不需要机械臂与标定文件。

    cd rb && uv run --no-project --python 3.11 --with numpy --with opencv-python-headless --with scipy --with pytest \
        python -m pytest test_gripper_model.py -q
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import motion as mo
import target as tg
import poses as ps
import pickplace as pp
import grasp_geom as gg

N = np.array([0.0, 0.0, 1.0])


def calib():
    T_cam = np.eye(4)
    T_cam[:3, 3] = [0.0635, -0.0619, -0.0252]
    return SimpleNamespace(tcp={"left": np.array([0.18, 0.0, 0.0])}, T_flange_cam={"left": T_cam},
                           table_n={"left": N}, table_p={"left": np.zeros(3)},
                           height_of=lambda arm, p: float(np.asarray(p, float) @ N))


def topdown_pose(tcp, cal, psi=0.0):
    """夹爪竖直向下（接近方向 −z）、开合方向与 x 轴夹角 psi 时 TCP 位于 tcp 的法兰位姿。"""
    a = -N
    c = np.array([np.cos(psi), np.sin(psi), 0.0])
    R = np.column_stack([a, np.cross(c, a), c])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(tcp, float) - R @ cal.tcp["left"]
    return gg.T_to_pose(T), R


def test_finger_points_follow_opening_width():
    cal = calib()
    pose, R = topdown_pose([0.3, 0.0, 0.05], cal)
    P, r, _ = mo.grip_points(cal, "left", pose, 0.06)
    assert np.allclose(P[0], [0.3, 0.0, 0.05], atol=1e-9) and r[0] == 0.0
    tips = P[[2, 5]]                                         # 指尖截面中线：TCP 沿开合方向 ±(w/2 + FINGER_T/2)
    off = 0.03 + 0.5 * mo.FINGER_T
    assert np.allclose(sorted(t[0] for t in tips), [0.3 - off, 0.3 + off], atol=1e-9)
    assert len(P) == 56 and mo._part(24) == "手指" and mo._part(25) == "夹爪本体" and mo._part(55) == "腕部相机"
    assert np.allclose(P[-1], gg.pose_to_T(pose)[:3, :3] @ cal.T_flange_cam["left"][:3, 3] + gg.pose_to_T(pose)[:3, 3])


def test_open_fingers_hit_wall_beside_target_but_closed_do_not():
    """2026-11-12 右臂场景：积木紧挨容器，TCP 在积木上方、低于容器上沿。完全张开的手指进入容器占地，闭合时不进入；
    开合方向平行于容器壁时张开也不进入。"""
    cal, svc = calib(), SimpleNamespace(calib=calib())
    box = {"name": "篓子", "foot": np.array([0.3, 0.155, 0.0]), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.30, "width": 0.20,
           "h_up": 0.08}                                            # 篓子壁距 TCP 5.5 cm；完全张开时手指外侧面在 5.7 cm
    pose, _ = topdown_pose([0.3, 0.0, 0.06], cal, psi=np.pi / 2)  # 开合方向朝向篓子
    assert mo.grip_hit(svc, "left", pose, 0.10, [box]) == "篓子"
    assert mo.grip_hit(svc, "left", pose, 0.01, [box]) is None
    pose2, _ = topdown_pose([0.3, 0.0, 0.06], cal, psi=0.0)       # 开合方向平行于篓子壁
    assert mo.grip_hit(svc, "left", pose2, 0.10, [box]) is None


def test_fingers_may_press_on_soft_neighbour_but_body_may_not():
    """2026-11-16：芒果紧挨纸巾包，张开 10 cm 时一根手指落在纸巾包上。纸巾包标为软物体时手指不计；夹爪本体进入时仍拒绝。"""
    cal, svc = calib(), SimpleNamespace(calib=calib())
    pack = {"name": "tissue", "foot": np.array([0.3, 0.09, 0.0]), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.13, "width": 0.08,
            "h_up": 0.05}                                           # 占地边缘距 TCP 5 cm；手指外侧面在 5.x cm
    pose, _ = topdown_pose([0.3, 0.0, 0.03], cal, psi=np.pi / 2)  # 开合方向朝向纸巾包
    assert mo.grip_hit(svc, "left", pose, 0.10, [pack], detail=True) == "tissue（手指）"
    assert mo.grip_hit(svc, "left", pose, 0.10, [dict(pack, soft=True)]) is None
    tall = dict(pack, soft=True, h_up=0.30)                          # 高的软物体：夹爪本体也进入，仍拒绝
    assert mo.grip_hit(svc, "left", pose, 0.10, [tall], detail=True).startswith("tissue（夹爪本体")


def test_gripper_body_hits_taller_wall():
    """容器上沿高于夹爪本体下沿（TCP 上方 FINGER_LEN）时，本体沿开合方向的半宽 BODY_HALF 也计入。"""
    cal, svc = calib(), SimpleNamespace(calib=calib())
    box = {"name": "篓子", "foot": np.array([0.3, 0.155, 0.0]), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.30, "width": 0.20,
           "h_up": 0.12}                                            # 篓子壁距 TCP 5.5 cm（< BODY_HALF）
    pose, _ = topdown_pose([0.3, 0.0, 0.03], cal, psi=np.pi / 2)  # 本体下沿在 TCP 上方 7.5 cm，即距桌面 10.5 cm
    assert mo.grip_hit(svc, "left", pose, 0.01, [box]) == "篓子"
    assert mo.grip_hit(svc, "left", pose, 0.01, [box], detail=True) == "篓子（夹爪本体）"
    pose_hi, _ = topdown_pose([0.3, 0.0, 0.13], cal, psi=np.pi / 2)
    assert mo.grip_hit(svc, "left", pose_hi, 0.01, [box]) is None


def test_points_above_obstacle_height_are_ignored_and_held_object_counts():
    cal = calib()
    o = {"name": "杯子", "foot": np.array([0.3, 0.0, 0.0]), "radius": 0.04, "h_up": 0.10}
    P = np.array([[0.3, 0.0, 0.15]])
    assert mo._hits(cal, "left", P, np.array([0.0]), [o], 0.0) is None
    assert mo._hits(cal, "left", P, np.array([0.0]), [o], 0.0, below=0.06) == "杯子"   # 夹持物体底部在 9 cm


def test_fingertips_just_above_container_after_release_do_not_hit():
    """释放后 TCP 在容器高度上界以上 CARRY_CLEAR（扁平物体 h_g = 0）：长段的间距 OBS_MARGIN 下不判为进入容器。"""
    cal, svc = calib(), SimpleNamespace(calib=calib())
    box = {"name": "篓子", "foot": np.array([0.3, 0.0, 0.0]), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.30, "width": 0.20, "h_up": 0.12}
    pose, _ = topdown_pose([0.3, 0.0, 0.12 + ps.CARRY_CLEAR], cal)
    assert mo.grip_hit(svc, "left", pose, 0.08, [box], margin=mo.OBS_MARGIN) is None


def test_obs_dist_rect_and_circle():
    rect = {"foot": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.2, "width": 0.1}
    assert mo.obs_dist(rect, [0.05, 0.02, 0.3], N) == 0.0
    assert abs(mo.obs_dist(rect, [0.13, 0.09, 0.0], N) - np.hypot(0.03, 0.04)) < 1e-9
    assert abs(mo.obs_dist({"foot": np.zeros(3), "radius": 0.05}, [0.1, 0.0, 0.0], N) - 0.05) < 1e-9


def test_width_schedule():
    f = mo.wsched(0.01, 0.06, w_start=0.10)
    assert f(0.1, 0.5) == 0.10 and f(0.5, 0.5) == 0.01 and f(0.9, 0.05) == 0.06
    assert mo.wsched(0.01)(0.9, 0.0) == 0.01


def test_gripper_ignore_uses_bracketing_masks():
    tg._GMASKS.clear()
    m = tg.gripper_ignore(None, "left", 0.04, 0.04)
    lo = tg.gripper_ignore(None, "left", 0.01, 0.01)
    span = tg.gripper_ignore(None, "left", 0.01, 0.10)
    assert m.shape == (960, 1280) and m.any()
    assert (span | m).sum() == span.sum() and (span | lo).sum() == span.sum()        # 区间的并包含各间距的掩码
    assert m.sum() != lo.sum()
    mid = tg.gripper_ignore(None, "left", 0.047, 0.047)                              # 两个拍摄间距之间：取两侧之并
    assert (mid | m).sum() == mid.sum() and (mid | tg.gripper_ignore(None, "left", 0.055, 0.055)).sum() == mid.sum()


def _box_calib(tmp_path, tcp=0.18):
    """容器缓存测试用的标定：头部像素 (u, v) 线性对应桌面点 (u, v) mm，path 指向一个标定文件。"""
    f = tmp_path / "calib.yaml"
    if not f.exists():
        f.write_text("calib: test\n")
    return SimpleNamespace(path=str(f), tcp={"left": np.array([tcp, 0.0, 0.0]), "right": np.array([tcp, 0.0, 0.0])},
                           table_n={"left": N, "right": N}, height_of=lambda arm, p: float(np.asarray(p, float) @ N),
                           head_point=lambda arm, uv, h, img_size=None: np.array([uv[0] * 1e-3, uv[1] * 1e-3, 0.0]),
                           to_arm=lambda src, dst, P: [np.asarray(x, float) for x in P])


def _basket(top=600, bottom=850, left=560, right=800, shape=(960, 1280)):
    m = np.zeros(shape, bool)
    m[top:bottom, left:right] = True
    return m


EST = {"centre": np.array([0.3, 0.2, 0.0]), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.3, "width": 0.2, "height": 0.1,
       "height_upper": 0.12}


def test_box_cache_tolerates_contents_but_detects_moves(tmp_path):
    """容器未被移动：放入的物体挡住一部分（可见部分只减少）时仍沿用缓存；平移、或向原轮廓内侧移动（可见部分仍在原轮廓内，
    由前下沿发现）时不用。2026-11-17 篓子放入毛绒玩具后头部掩码面积降到 0.49、与缓存的重合度 0.48，原判据（重合度 ≥ 0.9）判为移动。"""
    svc = SimpleNamespace(calib=_box_calib(tmp_path))
    full = _basket()
    assert pp.box_cached(svc, "left", full) is None
    pp.box_cache_put(svc, "left", full, EST)
    hit = pp.box_cached(svc, "left", full)
    assert hit["cached"] == "same_arm" and hit["check"]["inside"] == 1.0
    occluded = full.copy()
    occluded[600:730, 600:800] = False                                               # 后半部分被内容物挡住：面积约 0.57
    assert pp.box_cached(svc, "left", occluded)["cached"] == "same_arm"
    assert pp.box_reference(svc, occluded)[0] is not None and pp.box_reference(svc, occluded)[0].sum() == full.sum()
    assert pp.box_cached(svc, "left", _basket(left=600, right=840)) is None          # 平移 40 px（4 cm）：出现原轮廓外的像素
    inward = _basket(top=600, bottom=820)                                            # 向远离头部相机的方向移动 3 cm：可见部分仍在原轮廓内
    inward[600:700] = False
    ok, info = pp.box_unmoved(svc.calib, full, inward)
    assert not ok and info["inside"] == 1.0 and info["edge_shift_cm"] == 3.0
    other = pp.box_cached(svc, "right", occluded)                                    # 另一条臂：由左臂的估计换算
    assert other["cached"] == "from_left" and other["length"] == EST["length"] + pp.BOX_XFER


def test_box_cache_put_keeps_the_full_mask_and_persists(tmp_path):
    """观察过的容器：另一条臂补充估计时保留观察时的完整掩码；缓存写入 state_dir，服务重启（新的 svc）后沿用；标定或 TCP 改变时不用。"""
    cal = _box_calib(tmp_path)
    svc = SimpleNamespace(calib=cal, state_dir=tmp_path / "state")
    full = _basket()
    pp.box_cache_put(svc, "left", full, EST)
    occluded = full.copy()
    occluded[600:730] = False
    pp.box_cache_put(svc, "right", occluded, dict(EST, centre=np.array([0.31, -0.2, 0.0])))
    assert len(svc._box_cache) == 1 and svc._box_cache[0]["mask"].sum() == full.sum() and set(svc._box_cache[0]["est"]) == {"left", "right"}
    assert (tmp_path / "state" / pp.BOX_FILE).exists()
    svc2 = SimpleNamespace(calib=cal, state_dir=tmp_path / "state")                  # 重启后
    hit = pp.box_cached(svc2, "right", occluded)
    assert hit["cached"] == "same_arm" and np.allclose(hit["centre"], [0.31, -0.2, 0.0]) and isinstance(hit["centre"], np.ndarray)
    svc3 = SimpleNamespace(calib=_box_calib(tmp_path, tcp=0.19), state_dir=tmp_path / "state")   # TCP 改变
    assert pp.box_cached(svc3, "left", full) is None
    svc4 = SimpleNamespace(calib=cal)                                                # 不保存（单元测试、离线复现）
    pp.box_cache_put(svc4, "left", full, EST)
    assert pp.box_cached(svc4, "left", full)["cached"] == "same_arm"


def test_box_cache_keeps_several_containers_and_reads_the_single_container_file(tmp_path):
    """任务中有多个容器时各占一项；服务重启后都沿用；只含一个容器的旧格式文件按一项读取；超过上限时丢弃最早写入的。"""
    import json

    cal = _box_calib(tmp_path)
    svc = SimpleNamespace(calib=cal, state_dir=tmp_path / "state")
    a, b = _basket(), _basket(top=200, bottom=400, left=100, right=400)
    pp.box_cache_put(svc, "left", a, EST)
    pp.box_cache_put(svc, "left", b, dict(EST, length=0.2))
    assert len(svc._box_cache) == 2
    assert pp.box_cached(svc, "left", a)["length"] == 0.3 and pp.box_cached(svc, "left", b)["length"] == 0.2
    svc2 = SimpleNamespace(calib=cal, state_dir=tmp_path / "state")                  # 重启后
    assert pp.box_cached(svc2, "left", a)["length"] == 0.3 and pp.box_cached(svc2, "left", b)["length"] == 0.2
    old = tmp_path / "old"
    old.mkdir()
    meta = {"calib": pp._calib_id(cal), "saved": 0.0,
            "est": {"left": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in EST.items()}}}
    np.savez_compressed(old / pp.BOX_FILE, mask=a, meta=np.array(json.dumps(meta)))   # 2026-11-17 之前的文件格式
    svc3 = SimpleNamespace(calib=cal, state_dir=old)
    hit = pp.box_cached(svc3, "left", a)
    assert hit["cached"] == "same_arm" and hit["length"] == 0.3 and pp.box_cached(svc3, "left", b) is None
    for i in range(pp.BOX_CACHE_MAX):
        pp.box_cache_put(svc3, "left", _basket(top=100, bottom=200, left=40 + 120 * i, right=100 + 120 * i), EST)
    assert len(svc3._box_cache) == pp.BOX_CACHE_MAX and pp.box_cached(svc3, "left", a) is None


# ---------------------------------------------------------------- 偏斜夹持（审查第 1 项）----
def test_grip_span_is_the_section_inside_the_finger_strip():
    """夹持宽度按两指指面条带（宽 FINGER_W）内物体的截面宽度计：15.5 × 5 cm 的物体偏 15° 时整件外接矩形的投影为 8.8 cm，条带内为
    宽 / cosφ + FINGER_W × tanφ = 5.7 cm；垂直于长边时等于宽；条带越出物体端部时由交集截断，不超过外接矩形的投影。"""
    n = np.array([0.0, 0.0, 1.0])
    e = {"axis": np.array([0.0, 1.0, 0.0]), "length": 0.155, "width": 0.05}
    d = lambda deg: np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0])  # noqa: E731
    assert np.isclose(tg.grip_span(e, d(0), n), 0.05)
    for phi in (15.0, 30.0, -30.0):
        want = 0.05 / np.cos(np.radians(phi)) + mo.FINGER_W * np.tan(np.radians(abs(phi)))
        assert np.isclose(tg.grip_span(e, d(phi), n), want, atol=1e-9), phi
        assert tg.grip_span(e, d(phi), n) < tg.extent_along(e, d(phi), n)
    assert np.isclose(tg.extent_along(e, d(15), n), 0.0884, atol=1e-3) and np.isclose(tg.grip_span(e, d(15), n), 0.0571, atol=1e-3)
    assert np.isclose(tg.grip_span(e, d(90), n), 0.155)                          # 沿长边：两端之间
    sq = {"axis": np.array([1.0, 0.0, 0.0]), "length": 0.065, "width": 0.065}
    assert tg.grip_span(sq, d(45), n) <= tg.extent_along(sq, d(45), n) + 1e-9    # 方形物体斜向：不超过对角线
    assert np.isclose(np.degrees(tg.grip_skew(e, d(15), n)), 15.0) and np.isclose(np.degrees(tg.grip_skew(e, d(195), n)), 15.0)
    assert np.isclose(np.degrees(tg.grip_skew(e, d(-30), n)), -30.0) and abs(tg.grip_skew(e, d(180), n)) < 1e-9


def test_one_gripper_fit_criterion_with_a_named_margin():
    """放不进夹爪的判据只有 poses.fits_gripper 一个（余量 GRIP_FIT_MARGIN）：抓取参数（pickplace.grasp_params）与末段检查（approach 的 no_fit）
    共用。宽 8.9~9.6 cm 的物体（2026-11-16 ~ 20 实机 5 次因无名的 1.2 cm 余量被拒绝）在 10 cm 的量程内放得进；9.7 cm 以上放不进。"""
    assert ps.GRIP_FIT_MARGIN == 0.004
    assert all(ps.fits_gripper(w, 0.10) for w in (0.084, 0.089, 0.092, 0.096)) and not ps.fits_gripper(0.097, 0.10)
    n = np.array([0.0, 0.0, 1.0])
    svc = SimpleNamespace(calib=SimpleNamespace(table_n={"left": n}), arm=lambda a: SimpleNamespace(backend=SimpleNamespace(gripper_max_width_m=0.10)))
    R = np.column_stack([-n, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])])      # 夹爪竖直向下，开合方向沿 x
    cup = {"axis": np.array([1.0, 0.0, 0.0]), "length": 0.096, "width": 0.092, "height": 0.09, "height_top": 0.09}
    g = pp.grasp_params(svc, "left", {"estimate": cup, "R": R, "final_rect": {"width": 0.096}, "mode": "top"})
    assert np.isclose(g["w"], 0.096) and g["skew"] == 0.0 and np.isclose(g["base_w"], 0.10) and np.isclose(g["close_w"], 0.096 - pp.CLOSE_MARGIN)
    import pytest
    with pytest.raises(ps.PlanError):
        pp.grasp_params(svc, "left", {"estimate": cup, "R": R, "final_rect": {"width": 0.098}, "mode": "top"})


def test_skewed_grasp_opens_by_the_strip_width_and_closes_to_the_flush_width():
    """偏斜夹持（开合方向偏离“垂直于长边” 5°~45°、有明确长边的物体）：下探前按该方向上指面条带内的截面宽度张开，夹紧目标按垂直于长边的
    宽度（物体被带正后的两指间距）；夹紧后物体长边的名义方向为“垂直于开合方向”，朝向不确定度为 SKEW_RESIDUAL × 偏斜角，选格尺寸据此外扩。
    近似圆形的物体、捏取 / 软物体 / 侧向抓取（rigid）与偏斜不足 5° 的抓取不按偏斜处理。"""
    n = np.array([0.0, 0.0, 1.0])
    svc = SimpleNamespace(calib=SimpleNamespace(table_n={"left": n}), arm=lambda a: SimpleNamespace(backend=SimpleNamespace(gripper_max_width_m=0.10)))
    case = {"axis": np.array([0.0, 1.0, 0.0]), "length": 0.155, "width": 0.05, "height": 0.03, "height_top": 0.03}

    def R_of(deg):
        c = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0])
        return np.column_stack([-n, np.cross(c, -n), c])

    g0 = pp.grasp_params(svc, "left", {"estimate": case, "R": R_of(0.0), "final_rect": {"width": 0.05}, "mode": "top"})
    assert g0["skew"] == 0.0 and np.isclose(g0["w"], 0.05)
    g = pp.grasp_params(svc, "left", {"estimate": case, "R": R_of(30.0), "final_rect": {"width": 0.05}, "mode": "top"})
    span = 0.05 / np.cos(np.radians(30)) + mo.FINGER_W * np.tan(np.radians(30))
    assert np.isclose(np.degrees(g["skew"]), 30.0) and np.isclose(g["w"], span) and np.isclose(g["w_flush"], 0.05)
    assert np.isclose(g["base_w"], span + 2 * ps.OPEN_MARGIN) and np.isclose(g["close_w"], 0.05 - pp.CLOSE_MARGIN)
    sk = pp.skew_grasp(case, R_of(30.0), n)
    assert np.isclose(np.degrees(sk["unc"]), 10.0) and abs(float(sk["axis"] @ R_of(30.0)[:, 2])) < 1e-9 and float(sk["axis"] @ case["axis"]) > 0.8
    assert pp.skew_grasp(case, R_of(3.0), n)["skew"] == 0.0 and pp.skew_grasp(case, R_of(30.0), n, rigid=True)["skew"] == 0.0
    assert pp.skew_grasp(case, R_of(60.0), n)["skew"] == 0.0                     # 更接近沿长边夹在两端：不会被带正，按刚性处理
    assert pp.skew_grasp(dict(case, length=0.055), R_of(30.0), n)["skew"] == 0.0  # 没有明确的长边
    L, W = pp.yaw_inflate(0.155, 0.05, np.radians(10.0))
    assert np.isclose(L, 0.155 * np.cos(np.radians(10)) + 0.05 * np.sin(np.radians(10))) and np.isclose(W, 0.05 * np.cos(np.radians(10)) + 0.155 * np.sin(np.radians(10)))
    assert pp.yaw_inflate(0.155, 0.05, 0.0) == (0.155, 0.05)


# ---------------------------------------------------------------- 原地旋转段（审查第 2 项）----
def _swing_svc(swing: float, dip: float = 0.0, shift: float = 0.0):
    """假臂：关节 1 即夹爪绕竖直轴的转角；转动途中 TCP 沿 x 摆出 swing × sin(π × 进度)、下沉 dip × sin(π × 进度)，终点另平移 shift（沿 y）。"""
    cal = calib()
    cal.tcp_of = lambda arm, pose: gg.pose_to_T(pose)[:3, :3] @ cal.tcp["left"] + gg.pose_to_T(pose)[:3, 3]
    q_end = np.radians(64.0)

    def fk(q):
        s = float(q[0]) / q_end
        tcp = np.array([-0.4 + swing * np.sin(np.pi * s), 0.1 + shift * s, 0.10 - dip * np.sin(np.pi * s)])
        return topdown_pose(tcp, cal, psi=float(q[0]))[0]

    arm = SimpleNamespace(fk_pose=fk)
    return SimpleNamespace(calib=cal, arm=lambda a: arm, path_obstacles=None, _width=lambda a: 0.06), np.zeros(7), np.r_[q_end, np.zeros(6)]


def test_in_place_rotation_is_not_judged_by_tcp_deviation():
    """原地旋转夹爪（末段修正的 final_rotate：TCP 直线位移 ≤ ROTATE_SEG_L、姿态转过 ROTATE_SEG_ANG 以上）不套用“TCP 偏离直线 ≤ PATH_DEV”：
    关节最大变化 64°、TCP 途中摆出 6 cm 的旋转此前被拒绝（实机 67 次）。夹爪经过已登记物体、向下凹陷超过 PATH_DIP 时仍然拒绝；
    TCP 位移超过 ROTATE_SEG_L 的短段（下探、推进、平移修正）照旧按偏离直线判定。"""
    svc, q0, q1 = _swing_svc(0.06)
    m = mo.path_metrics(svc, "left", q0, q1, obstacles=[])
    assert m["rotate"] and m["ok"] and m["dev_low"] > mo.PATH_DEV + 0.25 * m["L"]
    wall = {"name": "wall", "foot": np.array([-0.31, 0.1, 0.0]), "axis": np.array([0.0, 1.0, 0.0]), "length": 0.2, "width": 0.02, "h_up": 0.20}
    m = mo.path_metrics(svc, "left", q0, q1, obstacles=[wall])
    assert m["rotate"] and not m["ok"] and "wall" in m["hit"]                 # 摆动途中手指进入已登记物体：拒绝
    svc, q0, q1 = _swing_svc(0.0, dip=0.04)
    m = mo.path_metrics(svc, "left", q0, q1, obstacles=[])
    assert m["rotate"] and not m["ok"]                                         # 向下凹陷 4 cm：拒绝（目标在夹爪正下方）
    svc, q0, q1 = _swing_svc(0.06, shift=0.05)
    m = mo.path_metrics(svc, "left", q0, q1, obstacles=[])
    assert not m["rotate"] and not m["ok"]                                     # 平移 5 cm 的短段：仍按偏离直线判定
    svc, q0, q1 = _swing_svc(0.06)
    q1 = np.r_[np.radians(10.0), np.zeros(6)]                                  # 只转 10°（不足 ROTATE_SEG_ANG）：不算原地旋转
    assert not mo.rotate_segment(svc.arm("left").fk_pose(q0), svc.arm("left").fk_pose(q1), 0.0)


def test_waited_moves_that_cannot_finish_within_the_motion_timeout_are_rejected_when_planned():
    """夹持物体、下发后等待到位的关节运动（path_metrics 的 timed）：按后端关节速度上限估计的时长超过到位等待上限的 MOVE_TIME_FRAC 时在规划
    阶段不通过。回放 2026-11-19 第一轮：搬运的一段 j5 转过 188°，Mock 以 0.1 rad/s 需 32 s，30 s 时 MotionTimeoutError，机械臂夹着物体停住。
    后端不提供关节速度上限（实机 Nero 后端）时不作该项检查；不等待到位的段不检查。"""
    svc, q0, _ = _swing_svc(0.0)
    arm = svc.arm("left")
    arm.backend, arm.settings, svc.lim = SimpleNamespace(max_joint_speed=1.0), SimpleNamespace(motion_timeout=30.0), SimpleNamespace(default_speed=0.1)
    q_far = np.r_[np.radians(188.0), np.zeros(6)]
    assert np.isclose(mo.move_seconds(svc, "left", np.radians(188.0)), np.radians(188.0) / 0.1)
    m = mo.path_metrics(svc, "left", q0, q_far, obstacles=[], timed=True)
    assert not m["ok"] and "到位等待上限" in m["why"]
    assert mo.path_metrics(svc, "left", q0, q_far, obstacles=[])["ok"]                         # 不等待到位：不检查
    assert mo.path_metrics(svc, "left", q0, np.r_[np.radians(120.0), np.zeros(6)], obstacles=[], timed=True)["ok"]    # 21 s：通过
    assert mo.path_metrics(svc, "left", q0, q_far, obstacles=[], timed=True, speed=0.2)["ok"]  # 速度加倍：16 s
    arm.backend = SimpleNamespace()                                                            # 没有关节速度上限：不估计
    assert mo.move_seconds(svc, "left", 3.0) is None and mo.path_metrics(svc, "left", q0, q_far, obstacles=[], timed=True)["ok"]


def test_carry_sequence_slower_than_the_carry_wait_limit_is_reported():
    """搬运序列中最后一段以外的各段（抬起、经过中间点）共用 motion.TIMEOUT 的等待上限：按关节速度估计合计超过其 MOVE_TIME_FRAC 时
    carry_slow 给出说明（poses.carry_seq 据此在规划阶段拒绝该组合）；后端没有关节速度上限时不检查。"""
    svc = SimpleNamespace(arm=lambda a: SimpleNamespace(backend=SimpleNamespace(max_joint_speed=1.0)), lim=SimpleNamespace(default_speed=0.1))
    q = lambda d: np.r_[np.radians(d), np.zeros(6)]  # noqa: E731
    assert mo.carry_slow(svc, "left", [q(0), q(60), q(120), q(300)]) is None                 # 抬起 + 中间点 21 s；最后一段不计
    assert "搬运等待上限" in mo.carry_slow(svc, "left", [q(0), q(90), q(180), q(190)])       # 31 s
    assert mo.carry_slow(svc, "left", [q(0), q(300)]) is None                                # 只有一段：由 path_metrics 的 timed 检查
    bare = SimpleNamespace(arm=lambda a: SimpleNamespace(backend=SimpleNamespace()), lim=SimpleNamespace(default_speed=0.1))
    assert mo.carry_slow(bare, "left", [q(0), q(90), q(180), q(190)]) is None


def test_approach_path_slower_than_the_approach_time_limit_is_reported():
    """接近路径各段按关节速度估计合计超过闭环接近时间上限（motion.TIMEOUT）的 MOVE_TIME_FRAC 时 approach_slow 给出说明
    （poses._plan_approach 据此换姿态）；后端没有关节速度上限时不检查。"""
    svc = SimpleNamespace(arm=lambda a: SimpleNamespace(backend=SimpleNamespace(max_joint_speed=1.0)), lim=SimpleNamespace(default_speed=0.1))
    assert mo.approach_slow(svc, "left", [np.radians(100.0), np.radians(40.0)]) is None          # 24 s
    assert "时间上限" in mo.approach_slow(svc, "left", [np.radians(150.0), np.radians(20.0)])    # 30 s
    bare = SimpleNamespace(arm=lambda a: SimpleNamespace(backend=SimpleNamespace()), lim=SimpleNamespace(default_speed=0.1))
    assert mo.approach_slow(bare, "left", [np.radians(300.0)]) is None


# ---------------------------------------------------------------- 被夹持物体的完整外形与桌面下限 ----
def _lift_svc(yaw_end: float, h_end: float = 0.15, dip: float = 0.0, h0: float = 0.01):
    """假臂：关节 1 为进度 0 → 1。夹爪竖直向下，TCP 从 (0.3, 0, h0) 竖直抬到 h_end，途中绕竖直轴匀速转过 yaw_end，另下沉 dip × sin(π × 进度)。"""
    cal = calib()
    cal.tcp_of = lambda arm, pose: gg.pose_to_T(pose)[:3, :3] @ cal.tcp["left"] + gg.pose_to_T(pose)[:3, 3]

    def fk(q):
        s = float(q[0])
        return topdown_pose([0.3, 0.0, h0 + (h_end - h0) * s - dip * np.sin(np.pi * s)], cal, psi=yaw_end * s)[0]

    arm = SimpleNamespace(fk_pose=fk)
    return SimpleNamespace(calib=cal, arm=lambda a: arm, path_obstacles=None, _width=lambda a: 0.06), np.zeros(7), np.r_[1.0, np.zeros(6)]


def _flat_remote():
    """竖直下抓、平放的 20 × 5 × 2 cm 物体：长边沿法兰 y（垂直于开合方向），底面在 TCP 下方 1 cm。返回 (外形采样点, 悬挂段)。"""
    axes = np.column_stack([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])      # 长、宽、竖直向上（法兰 x 为接近方向，朝下）
    return mo.body_points([0.20, 0.05, 0.02], axes, np.zeros(3)), np.array([[0.01, 0.0, 0.0]])


def test_body_points_cover_the_faces_of_a_box_and_a_cylinder():
    P = mo.body_points([0.20, 0.05, 0.02], np.eye(3), [0.0, 0.0, -0.01])
    assert np.allclose(P.min(axis=0), [-0.10, -0.025, -0.02]) and np.allclose(P.max(axis=0), [0.10, 0.025, 0.0])
    assert len(np.unique(np.round(P[:, 0], 5))) == 9                         # 20 cm 的长边每 2.5 cm 一个截面
    C = mo.body_points([0.065, 0.060, 0.177], np.eye(3), np.zeros(3), round_body=True)
    assert np.isclose(np.hypot(C[:, 0], C[:, 1]).max(), 0.0325, atol=2e-5) and np.isclose(C[:, 2].max() - C[:, 2].min(), 0.177)   # 采样点取到 0.01 mm
    cal = calib()
    pose, R = topdown_pose([0.3, 0.0, 0.05], cal)
    body, hang = _flat_remote()
    B = mo.held_body(cal, "left", pose, {"hang": hang, "body": body})
    assert np.isclose(B[:, 2].min(), 0.04) and np.isclose(B[:, 2].max(), 0.06) and np.isclose(B[:, 1].max() - B[:, 1].min(), 0.20)
    assert mo.held_body(cal, "left", pose, hang) is None and mo.held_body(cal, "left", pose, 0.01) is None
    pts, deep = mo.hang_points(cal, "left", pose, {"hang": None, "body": body})
    assert len(pts) == 0 and np.isclose(deep, 0.01)                         # 只有外形时：没有悬挂段的采样点，最低点按外形


def test_held_body_may_be_lifted_beside_a_neighbour_but_not_swung_into_it():
    """被夹持物体按完整外形检查：物体的一端原本就挨着相邻物体（间隔 3 mm，小于 NEAR_MARGIN）时竖直抬起通过——进入深度不比起点处大；
    抬起途中夹爪转动、物体的一端扫进相邻物体时拒绝。只按悬挂段（TCP 正下方的连线）检查时后者照常通过（2026-11-20 回放：抬起时被夹持的
    细长遥控器进入相邻的电视遥控器 7.7 mm）。"""
    body, hang = _flat_remote()
    near = {"name": "邻居", "foot": np.array([0.3, 0.133, 0.0]), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.20, "width": 0.06, "h_up": 0.03}
    svc, q0, q1 = _lift_svc(0.0)
    m = mo.path_metrics(svc, "left", q0, q1, obstacles=[near], below={"hang": hang, "body": body}, width=0.05)
    assert m["ok"] and m["hit"] is None
    svc, q0, q1 = _lift_svc(np.radians(30.0), h_end=0.03)
    m = mo.path_metrics(svc, "left", q0, q1, obstacles=[near], below={"hang": hang, "body": body}, width=0.05)
    assert not m["ok"] and m["hit"] == "邻居（被夹持物体）"
    assert mo.path_metrics(svc, "left", q0, q1, obstacles=[near], below=hang, width=0.05)["ok"]       # 只有悬挂段：发现不了
    # 放置位自身的格壁（"body": False）不与外形比较，仍与悬挂段比较
    wall = dict(near, name="格壁", body=False)
    assert mo.path_metrics(svc, "left", q0, q1, obstacles=[wall], below={"hang": hang, "body": body}, width=0.05)["ok"]
    cal = svc.calib
    B = mo.held_body(cal, "left", svc.arm("left").fk_pose(q0), {"hang": hang, "body": body})
    assert np.isclose(mo.body_pens(cal, "left", B, [near], mo.NEAR_MARGIN)["邻居"], 0.002) and mo.body_pens(cal, "left", B, [wall], mo.NEAR_MARGIN) == {}
    assert mo.body_hit({"邻居": 0.0045}, {"邻居": 0.002}) == "邻居（被夹持物体）" and mo.body_hit({"邻居": 0.0035}, {"邻居": 0.002}) is None


def test_gripper_and_held_object_may_not_sink_below_the_table_on_the_way():
    """桌面下限：路径上夹爪与被夹持物体的最低点低于“两端的最低点与桌面三者中最低者”超过 FLOOR_TOL 时拒绝。起点在桌面上的抬起段，
    TCP 途中先下沉 4 mm：按 PATH_DIP（2 cm）通过，按桌面下限拒绝。高处（最低点高于桌面）的同样下沉不因本项拒绝。"""
    body, hang = _flat_remote()
    held = {"hang": hang, "body": body}
    svc, q0, q1 = _lift_svc(0.0, dip=0.0)
    assert mo.path_metrics(svc, "left", q0, q1, obstacles=[], below=held, width=0.05)["ok"]
    svc, q0, q1 = _lift_svc(0.0, dip=0.06)
    m = mo.path_metrics(svc, "left", q0, q1, obstacles=[], below=held, width=0.05)
    assert not m["ok"] and m["dip"] < mo.PATH_DIP and mo.FLOOR_TOL < m["sink"] < 0.01 and "比两端与桌面低" in m["why"]
    svc, q0, q1 = _lift_svc(0.0, dip=0.06, h0=0.10, h_end=0.24)
    m = mo.path_metrics(svc, "left", q0, q1, obstacles=[], below=held, width=0.05)
    assert m["sink"] <= 0.0                                                   # 整段在桌面以上：最低点不低于桌面


def test_waited_moves_are_checked_and_executed_as_synchronised_joint_lines(monkeypatch):
    """等待到位的关节运动（motion.SYNC_MOVES）：路径检查按同步的关节空间直线取样，执行用 move_path(continuous=True)；不等待到位的运动
    （闭环接近）仍按 Arm.path_samples 的 move_j 轨迹模型检查、以 move_j 执行。假臂的 move_j 轨迹模型在途中下沉 6 cm（各关节先到先停），
    同步直线不下沉。"""
    cal = calib()
    cal.tcp_of = lambda arm, pose: gg.pose_to_T(pose)[:3, :3] @ cal.tcp["left"] + gg.pose_to_T(pose)[:3, 3]
    fk = lambda q: topdown_pose([0.2 + 0.2 * float(q[0]), 0.0, 0.10 - 0.06 * float(q[1])], cal)[0]  # noqa: E731
    log = []

    def move_path(path, gripper=None, speed=None, wait=True, continuous=None, obstacles=None):
        log.append(("path", continuous, np.asarray(path).shape))

    arm = SimpleNamespace(fk_pose=fk, move_path=move_path, move_j=lambda q, speed=None, wait=True: log.append(("j",)),
                          get_joints=lambda: np.zeros(8), get_pose=lambda: fk(np.zeros(7)), backend=SimpleNamespace(gripper_max_width_m=0.1),
                          path_samples=lambda q0, q1, step: [q0 + s * (q1 - q0) + np.r_[0.0, np.sin(np.pi * s), np.zeros(5)] for s in np.linspace(0.0, 1.0, 15)])
    svc = SimpleNamespace(calib=cal, arm=lambda a: arm, path_obstacles=None, _width=lambda a: 0.06, require_gripper_ok=lambda a, h: None,
                          check_target=lambda *a: None, lim=SimpleNamespace(default_speed=0.3), cmd_pose={})
    q0, q1 = np.zeros(7), np.r_[1.0, np.zeros(6)]
    assert not mo.path_metrics(svc, "left", q0, q1, obstacles=[])["ok"] and mo.path_metrics(svc, "left", q0, q1, obstacles=[], sync=True)["ok"]
    assert mo.sync_moves(svc, "left")
    mo.checked_move(svc, "left", fk(q1), None, wait=True, holding=True, q_goal=q1)
    mo.checked_move(svc, "left", fk(q1), None, wait=True, q_goal=q1)
    assert log == [("path", True, (1, 7))] * 2                              # 等待到位（夹持与否）：同步直线通过检查，流式执行
    log.clear()
    try:
        mo.checked_move(svc, "left", fk(q1), None, wait=False, q_goal=q1)   # 不等待到位：按 move_j 的轨迹模型检查，下沉 6 cm 被拒绝
        raise AssertionError("应当抛出 PathError")
    except mo.PathError:
        assert log == []
    monkeypatch.setattr(mo, "SYNC_MOVES", False)
    assert not mo.sync_moves(svc, "left")
    monkeypatch.setattr(mo, "SYNC_MOVES", True)
    arm.move_path = lambda path, gripper=None, speed=None, wait=True: None    # 旧版 robot_utils：move_path 没有 continuous
    assert not mo.sync_moves(svc, "left")


def test_synchronised_moves_first_step_inside_the_limits_when_the_reading_is_slightly_over():
    """2026-11-25 细长遥控器立起（直线转腕，终点在限位上）后 j4 读数 2.1491 超出限位 2.1468，下一段同步关节运动被 robot_utils 按
    “当前读数 → 路径”的限位检查拒绝，任务在夹着物体时中止。现在先以 move_j 移到 inside_limits 夹回后的关节角（事件
    move_seed_inside_limits），再流式执行；读数在限位以内时不加这一段。"""
    cal = calib()
    cal.tcp_of = lambda arm, pose: gg.pose_to_T(pose)[:3, :3] @ cal.tcp["left"] + gg.pose_to_T(pose)[:3, 3]
    fk = lambda q: topdown_pose([0.2 + 0.2 * float(q[0]), 0.0, 0.10], cal)[0]  # noqa: E731
    lim = np.tile([-3.0, 3.0], (7, 1))
    lim[3] = [-1.0123, 2.1468]
    q_now, log, events = np.zeros(8), [], []

    def move_path(path, gripper=None, speed=None, wait=True, continuous=None, obstacles=None):
        q = q_now[:7]                                                       # robot_utils：起点为当前读数，按 1e-9 rad 检查限位
        if np.any(q > lim[:, 1] + 1e-9) or np.any(q < lim[:, 0] - 1e-9):
            raise type("JointLimitError", (Exception,), {})("路径第 0 点超出限位")
        log.append("path")
        q_now[:7] = np.asarray(path, float)[-1]

    def move_j(q, speed=None, wait=True):
        log.append(("j", np.asarray(q, float)[:7].copy()))
        q_now[:7] = np.asarray(q, float)[:7]

    arm = SimpleNamespace(fk_pose=fk, move_path=move_path, move_j=move_j, get_joints=lambda: q_now.copy(), get_pose=lambda: fk(q_now),
                          backend=SimpleNamespace(gripper_max_width_m=0.1, joint_limits=lim))
    svc = SimpleNamespace(calib=cal, arm=lambda a: arm, path_obstacles=None, _width=lambda a: 0.06, require_gripper_ok=lambda a, h: None,
                          check_target=lambda *a: None, lim=SimpleNamespace(default_speed=0.3), cmd_pose={},
                          rec=SimpleNamespace(event=lambda kind, **k: events.append((kind, k))))
    q_now[3] = 2.1491
    q1 = np.r_[0.5, 0.0, 0.0, 2.10, 0.0, 0.0, 0.0]
    mo.checked_move(svc, "left", fk(q1), None, wait=True, holding=True, q_goal=q1)
    assert [x if isinstance(x, str) else x[0] for x in log] == ["j", "path"]
    assert np.isclose(log[0][1][3], lim[3, 1] - mo.LIMIT_INSET) and np.allclose(np.delete(log[0][1], 3), 0.0)
    assert events and events[0][0] == "move_seed_inside_limits" and events[0][1]["before"][3] == 2.1491
    assert np.allclose(q_now[:7], q1)
    log.clear()
    q2 = np.r_[1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]
    mo.checked_move(svc, "left", fk(q2), None, wait=True, q_goal=q2)        # 读数在限位以内：直接流式执行
    assert log == ["path"]


def test_side_grasp_width_of_an_untracked_round_object():
    """2026-11-25 透明水瓶（Ø6.5 cm，plan 标 round）侧抓：闭环跟踪一帧都没有跟上，不可信的估计为 13.9 × 6.4 cm，按长方体在开合方向
    （与估计长边夹 29°）上的投影得 15.3 cm，判为放不进夹爪。没有测宽时：不可信的估计改用头部粗略占地（8.6 × 6.8 cm），圆形取直径（短边）。"""
    n = np.array([0.0, 0.0, 1.0])
    svc = SimpleNamespace(calib=SimpleNamespace(table_n={"left": n}), arm=lambda a: SimpleNamespace(backend=SimpleNamespace(gripper_max_width_m=0.10)))
    a = np.radians(29.0)
    c = np.array([np.cos(a), np.sin(a), 0.0])                                             # 开合方向与估计长边（x）夹 29°
    R = np.column_stack([n, np.cross(c, n), c])                                           # 侧抓：法兰 z 水平，开合方向取第 3 列
    bad = {"axis": np.array([1.0, 0.0, 0.0]), "length": 0.139, "width": 0.064, "height": 0.175, "height_top": 0.175}
    fp = {"length": 0.086, "width": 0.068, "axis": np.array([0.5, 0.866, 0.0])}
    r = {"estimate": bad, "R": R, "final_rect": None, "mode": "side", "trusted": False}
    import pytest
    with pytest.raises(ps.PlanError):
        pp.grasp_params(svc, "left", r)                                                  # 改前的行为：按不可信的长方体投影
    g = pp.grasp_params(svc, "left", r, round_obj=True, fp=fp)
    assert np.isclose(g["w"], 0.068) and np.isclose(g["w_flush"], 0.068)
    g = pp.grasp_params(svc, "left", dict(r, trusted=True), round_obj=True, fp=fp)
    # 可信但不像圆形的估计（13.9 × 6.4 cm，长宽比 2.2）：2026-11-30 起直径取闭环短边与头部占地短边中较大者（6.8 cm），短边偏小时
    # 张开不够会在下探时推走物体（透明水瓶按 3.7 cm 张开 6.7 cm 被推开）
    assert np.isclose(g["w"], 0.068)
    g = pp.grasp_params(svc, "left", dict(r, trusted=True, estimate=dict(bad, length=0.066, width=0.064)), round_obj=True, fp=fp)
    assert np.isclose(g["w"], 0.064)                                                     # 像圆形的估计：仍取估计的短边
