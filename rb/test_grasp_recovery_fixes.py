"""2026-11-30 实机修复的执行层部分（离线，不连接机器人）：开放抓取方向（approach）、圆形物体的夹持宽度、透明物体被推动后按掩码
高宽比保留高度、终止失败附带同一物体的全部内部尝试。调度层部分（relocated 回填、replan 坐标换算、执行前拒绝进入失败历史）见 sail/ 的测试。
2026-12-01 实机修复：闭环估计不可信或只看到物体的一部分时，长边方向、尺寸与测宽的取舍按头部粗略占地（灰色眼镜盒，见文件末尾）。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import pickplace as pp
import poses as ps
import signals as sig
import task_plan as tp

PLAN = {"objects": [{"name": "tray", "text": "organizer tray", "point": [640, 700], "height_cm": [10, 13], "model": "tray7"},
                    {"name": "block", "text": "wooden block", "point": [400, 600], "height_cm": [3, 5]}],
        "tasks": [{"pick": "block", "place_in": "tray"}]}


# ---------------- 开放抓取方向 ----------------
def _plan_with(**obj):
    return dict(PLAN, objects=[PLAN["objects"][0], dict(PLAN["objects"][1], **obj)])


def test_approach_field_is_validated():
    assert tp.validate(_plan_with(approach="top")) == []
    assert tp.validate(_plan_with(approach="side")) == []
    errs = tp.validate(_plan_with(approach="front"))
    assert errs and "approach" in errs[0]
    errs = tp.validate(_plan_with(grasp="top"))
    assert errs and "抓取方向用 approach" in errs[0]


def test_grasp_mode_from_plan_object():
    assert pp.grasp_mode({}) == "auto"
    assert pp.grasp_mode({"approach": "top"}) == "top"
    assert pp.grasp_mode({"approach": "side"}) == "side"
    assert pp.grasp_mode({"approach": "side", "grasp": "pinch"}) == "pinch"
    assert pp.grasp_mode({"approach": "bogus"}) == "auto"


# ---------------- 圆形物体的夹持宽度 ----------------
def _svc():
    return SimpleNamespace(calib=SimpleNamespace(table_n={"left": np.array([0.0, 0.0, 1.0])}),
                           arm=lambda a: SimpleNamespace(backend=SimpleNamespace(gripper_max_width_m=0.1)))


def _side_r(length, width):
    e = {"length": length, "width": width, "axis": [1.0, 0.0, 0.0], "height": 0.19, "height_top": 0.19}
    return {"estimate": e, "R": np.eye(3), "mode": "side", "trusted": True}


def test_round_grip_width_uses_head_short_side_when_estimate_not_round():
    """透明水瓶侧抓（2026-11-30）：闭环估计 8.2 × 3.7 cm 不像圆形，不再按 3.7 cm 张开。"""
    g = pp.grasp_params(_svc(), "left", _side_r(0.082, 0.037), round_obj=True,
                        fp={"length": 0.050, "width": 0.048, "axis": [1.0, 0.0, 0.0]})
    assert abs(g["w"] - 0.048) < 1e-9
    assert g["base_w"] > 0.07


def test_round_grip_width_unchanged_for_round_estimate():
    g = pp.grasp_params(_svc(), "left", _side_r(0.066, 0.062), round_obj=True,
                        fp={"length": 0.090, "width": 0.080, "axis": [1.0, 0.0, 0.0]})
    assert abs(g["w"] - 0.062) < 1e-9


# ---------------- 头部占地退化时按掩码高宽比判断姿态 ----------------
def _mask(h, w, H=200, W=200):
    m = np.zeros((H, W), bool)
    m[20:20 + h, 30:30 + w] = True
    return m


def test_aspect_kept_for_pushed_upright_bottle_and_not_for_fallen():
    upright, pushed = _mask(120, 40), _mask(118, 42)
    fallen = _mask(40, 120)
    assert pp.aspect_kept(upright, pushed) is True
    assert pp.aspect_kept(upright, fallen) is False
    assert pp.aspect_kept(upright, np.zeros((10, 10), bool)) is False


# ---------------- 终止失败附带同一物体的全部内部尝试 ----------------
def test_terminal_failures_are_deduplicated_per_object_with_history():
    a1 = sig.failure("bottle", "left", "没有夹到（夹持力 0.10 N，两指间距 50 mm）", "miss")
    a2 = sig.failure("bottle", "right", "PlanError: [right] 搬运路径：抬起位无逆解；未抓取", "plan")
    b1 = sig.failure("cup", "left", "PathError: 接近路径经过 bottle", "plan")
    results = [{"name": "bottle", "arm": "left", "mode": "side", "grasped": False, "width_closed_m": 0.0044, "force_n": 1.0, "released": False},
               {"name": "cup", "arm": "left", "mode": "top", "grasped": True, "released": True}]
    out = pp.with_history([sig.terminal(a1), sig.terminal(a2), sig.terminal(b1)], [a1, a2, b1], results)
    assert [f["name"] for f in out] == ["bottle", "cup"]
    bt = out[0]
    assert bt["arm"] == "right" and bt["terminal"]                     # 保留最后一次
    hist = bt["details"]["internal_attempts"]
    assert [(h["seq"], h["arm"], h["failure_type"]) for h in hist] == [(1, "left", "missed_grasp"), (2, "right", "transfer_path_infeasible")]
    assert bt["details"]["takes"] == [{"arm": "left", "mode": "side", "grasped": False, "width_closed_mm": 4.4, "force_n": 1.0, "released": False}]


# ---------------- 闭环估计只看到一部分时按头部占地的长边（2026-12-01 实机，灰色眼镜盒 161 × 62 × 33 mm） ----------------
# 数值取自回放 20261201_135259（13:51）、20261201_140954（14:09）与 20261201_143650（14:36）：头部占地（info.fp）、预抓取位的开合方向角
# （pre_carry 的 pose[1]，rad）、闭环估计（grip_width 的 est_cm）、测宽及其与开合方向的夹角（grip_width、final_check）
N = np.array([0.0, 0.0, 1.0])
FP_1351 = {"length": 0.1428, "width": 0.0516, "axis": [-0.99989, 0.01374, 0.00534]}
FP_1409 = {"length": 0.15195, "width": 0.05868, "axis": [-0.9998, 0.01927, 0.0053]}
FP_1436 = {"length": 0.13719, "width": 0.06159, "axis": [-0.86522, 0.50123, -0.0126]}


def _dir(deg):
    return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0])


def _top_R(psi_deg):
    """竖直向下抓取、开合方向沿水平方向角 psi_deg 的法兰姿态（列为 [接近方向, b, 开合方向]，同 poses.keep_R）。"""
    a, c = np.array([0.0, 0.0, -1.0]), _dir(psi_deg)
    return np.column_stack([a, np.cross(c, a), c])


def _est(length, width, axis_deg):
    return {"length": length, "width": width, "axis": _dir(axis_deg), "height": 0.035, "height_top": 0.035, "height_upper": 0.07}


def test_final_width_across_a_merged_region_is_not_used_against_the_head_axis():
    """13:51：闭环估计 8.2 × 8.1 cm、不可信；末段一帧区域的局部长边与开合方向夹角 33.7°（与头部长边相差 56°），该帧测宽 9.8 cm。
    改前按 9.8 cm 判为放不进夹爪（gripper_width_overflow）。开合方向保持垂直于头部长边时（approach 的末段检查不再按这样的一帧旋转夹爪），
    该测宽不采用，夹持宽度按头部占地在开合方向上的投影，即头部占地的短边 5.2 cm。"""
    psi = np.degrees(-1.5845)
    r = {"estimate": _est(0.082, 0.081, -15.3), "R": _top_R(psi), "mode": "top", "trusted": False,
         "final_rect": {"width": 0.098, "axis": _dir(psi - 33.7)}}
    g = pp.grasp_params(_svc(), "left", r, fp=FP_1351)
    assert abs(g["w"] - 0.0516) < 0.002 and not g["w_meas"], g


def test_section_measured_along_a_fragment_is_replaced_by_the_head_short_side():
    """14:09 第 2 次：闭环估计 5.0 × 4.4 cm（只看到一部分）、长边与开合方向只差 13.6°（真实长边与开合方向垂直），接近途中在抓取点处
    测得 4.9 cm（沿这一部分的长边测得，与头部长边相差 76°）。改前按 4.9 cm 计（真实宽 6.2 cm，张开宽度不够时手指落在物体上）；
    改后按头部占地，即其短边 5.9 cm。"""
    psi = np.degrees(-1.59003)
    r = {"estimate": _est(0.050, 0.044, psi - 13.6), "R": _top_R(psi), "mode": "top", "trusted": False, "final_rect": None,
         "site_meas": {"width": 0.049, "axis": _dir(psi - 13.6)}}
    g = pp.grasp_params(_svc(), "left", r, fp=FP_1409)
    assert abs(g["w"] - 0.0587) < 0.002 and not g["w_meas"], g


def test_fragment_estimate_takes_the_head_long_axis_for_the_upright_hang():
    """14:09 第 2 次（续）：改前 _take 按闭环估计 5.0 × 4.4 cm 判为圆形，立起放入时物体长边（悬挂方向）取估计的长边，与开合方向只差
    13.6°：poses.keep_R 求不出悬挂方向竖直的释放姿态，落定模型允许的倾角为 0°，两个格都没有释放姿态（transfer_path_infeasible）。
    改后所用的估计按头部占地：长 15.2 cm、宽 5.9 cm，不按圆形计，悬挂方向垂直于开合方向，各开合方向角都有释放姿态。"""
    psi = np.degrees(-1.59003)
    R, e0 = _top_R(psi), _est(0.050, 0.044, psi - 13.6)
    assert all(ps.keep_R(N, R.T @ e0["axis"], np.radians(p)) is None for p in range(0, 360, 45))   # 改前的失败机理
    e, ax_h = pp.head_estimate(e0, FP_1409, False, N)
    L, W = sorted((float(e["length"]), float(e["width"])), reverse=True)
    assert ax_h is not None and abs(L - 0.15195) < 1e-6 and abs(W - 0.05868) < 1e-6 and L >= pp.ROUND_FIT * W
    assert pp.fit_size(e, FP_1409)[:2] == (L, W)
    assert all(ps.keep_R(N, R.T @ np.asarray(e["axis"], float), np.radians(p)) is not None for p in range(0, 360, 45))


def test_measurements_and_estimates_consistent_with_the_head_are_kept():
    """14:36 同一只眼镜盒：闭环估计 14.9 × 6.0 cm、不可信，末段测宽 5.8 cm 沿估计长边测得（与头部长边相差约 1°）：照常采用该测宽，
    估计的长取两者中较大者 14.9 cm、宽沿用 6.0 cm。闭环估计可信且完整时估计不改。"""
    psi = np.degrees(-2.09629)
    r = {"estimate": _est(0.149, 0.060, psi + 88.7), "R": _top_R(psi), "mode": "top", "trusted": False,
         "final_rect": {"width": 0.058, "axis": _dir(psi + 88.7)}}
    g = pp.grasp_params(_svc(), "left", r, fp=FP_1436)
    assert abs(g["w"] - 0.058) < 1e-9 and g["w_meas"], g
    e, ax_h = pp.head_estimate(r["estimate"], FP_1436, False, N)
    assert ax_h is not None and (e["length"], e["width"]) == (0.149, 0.060)
    e_ok = _est(0.151, 0.058, 0.0)
    e2, ax2 = pp.head_estimate(e_ok, {"length": 0.162, "width": 0.042, "axis": [1.0, 0.0, 0.0]}, True, N)
    assert ax2 is None and e2 is e_ok


# ---------------------------------------------------------------------------------------------- 2026-12-01 21:11 实机的修复
def test_empty_close_rejects_a_closed_gripper_on_a_round_bottle():
    """水瓶（Ø6.6 cm）被扫倒后在空处闭合到 4.4 mm：夹持力读数达到阈值也判为没有夹到；薄物体与正常夹住不受影响。"""
    assert pp.empty_close(0.0044, 0.066)
    assert not pp.empty_close(0.060, 0.066)                  # 夹住瓶身
    assert not pp.empty_close(0.004, 0.013)                  # 薄物体：预计宽度小，不按宽度判断
    assert not pp.empty_close(0.010, 0.025)


def _vertical(n):
    return np.column_stack([-n, np.cross(np.array([0.0, 1.0, 0.0]), -n), np.array([0.0, 1.0, 0.0])])


def test_round_bottle_grasp_height_follows_consistent_top_measurements():
    """2026-12-01 20:45 / 20:52 实机：水瓶（高 17.7 cm）估计顶面 17.9 cm、影子检查 17.5 cm、高度上界 19.4 cm，按上界避让时指尖在
    13.4 cm（倾角 0°），两指夹在瓶颈 / 瓶肩斜面上；圆形物体按两个一致的顶面测量避让时指尖降到约 11.9 cm（本体仍高出瓶顶 1.5 cm）。"""
    n = np.array([0.0, 0.0, 1.0])
    R = _vertical(n)
    e = {"height": 0.17875, "height_top": 0.17875, "height_upper": 0.19375, "top_meas": 0.175, "vlm_hi": 0.23, "thick_lo": 0.18}
    h_old = ps.grasp_height(e, R, n)
    h_new = ps.grasp_height(dict(e, round=True), R, n)
    assert h_old == pytest.approx(0.1337, abs=1e-3)
    assert h_new == pytest.approx(0.17875 + ps.BODY_CLEAR - ps.FINGER_LEN, abs=1e-3)
    # 两个测量不一致（影子检查偏低 3 cm）时不放宽，仍按高度上界避让
    assert ps.grasp_height(dict(e, round=True, top_meas=0.145), R, n) == pytest.approx(h_old, abs=1e-3)


class _StuckArm:
    """回 home 的第一次 move_j 被控制器忽略（2026-12-01 21:13:57 实机），重新下发后运动。"""

    def __init__(self, q0, target):
        self.q = np.asarray(q0, float)
        self.target = np.asarray(target, float)
        self.sends = 0
        self.settings = SimpleNamespace(joint_tolerance=0.01, motion_timeout=5.0)

    def get_joints(self):
        return np.concatenate([self.q, [0.0]])

    def move_j(self, q, speed=None, wait=True):
        self.sends += 1
        if self.sends >= 2:                                   # 第二次起控制器响应：直接到位
            self.q = np.asarray(q, float)[:7].copy()


def test_joint_move_is_resent_when_the_arm_does_not_start():
    import motion as mo
    q0, q1 = np.zeros(7), np.full(7, 0.3)
    arm = _StuckArm(q0, q1)
    events = []
    svc = SimpleNamespace(arm=lambda a: arm, rec=SimpleNamespace(event=lambda k, **kw: events.append(k)))
    mo._move_j_started(svc, "right", q1, 0.2, True, "home")
    assert arm.sends == 2 and np.allclose(arm.q, q1)
    assert events == ["joint_move_resend"]


def test_untrusted_estimate_that_drifted_far_beyond_the_head_footprint_is_not_used():
    """2026-12-01 22:04 new_4090：灰色眼镜盒（161 mm）闭环估计不可信，25.4 × 4.4 cm；头部占地 16.3 × 5.3 cm。此前长取两者中较大者
    25.4 cm，立起放入时 1、2、4 号格都放不进。超过头部长边 UNTRUSTED_GROW 倍的不可信长边视为漂移，取头部占地的长边。"""
    fp = {"length": 0.16315, "width": 0.0533, "axis": [1.0, 0.0, 0.0]}
    e, ax_h = pp.head_estimate(_est(0.254, 0.044, 0.0), fp, False, N)
    assert ax_h is not None and abs(e["length"] - 0.16315) < 1e-9
    assert abs(pp.fit_size(e, fp)[0] - 0.16315) < 1e-9
