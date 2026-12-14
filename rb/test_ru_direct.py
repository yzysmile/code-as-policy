"""条件 a（全程直控）的 robot_utils 直控指令（rb_server 的 ru_*）：直接调用 robot_utils 的 plan_p / plan_l / move_p / move_l / move_j / set_gripper，
对 Agent 不可见的安全防线（check_target：速度上限、TCP 高度、工作空间、单次位移）先于 robot_utils 检查（2026-12-02）。"""

from __future__ import annotations

import numpy as np
import pytest

import grasp_geom as gg
from test_approach import ARM, svc  # noqa: F401  （fixture：与实机相同的 home 位姿）


def _flange_for_tcp_shift(svc, d):
    """home 位姿的法兰位姿平移 d（基座系）。"""
    pose = np.asarray(svc.arm(ARM).get_pose(), float).copy()
    pose[:3] += np.asarray(d, float)
    return pose


def test_plan_p_and_plan_l_only_plan(svc):  # noqa: F811
    a = svc.arm(ARM)
    q0 = np.asarray(a.get_joints(), float).copy()
    target = _flange_for_tcp_shift(svc, [0.0, 0.0, -0.05])
    out = svc.cmd_ru_plan_p(ARM, target.tolist())
    assert np.asarray(out["joints"]).shape == (7,)
    out = svc.cmd_ru_plan_l(ARM, target.tolist())
    assert out["waypoints"] > 1 and np.asarray(out["end_joints"]).shape == (7,)
    assert np.allclose(a.get_joints(), q0)                                   # 只规划，没有运动


@pytest.mark.parametrize("cmd", ["ru_move_p", "ru_move_l"])
def test_move_p_and_move_l_execute_only_with_execute(svc, cmd):  # noqa: F811
    a = svc.arm(ARM)
    target = _flange_for_tcp_shift(svc, [0.0, 0.0, -0.04])
    q0 = np.asarray(a.get_joints(), float).copy()
    assert getattr(svc, f"cmd_{cmd}")(ARM, target.tolist()) == {"executed": False}
    assert np.allclose(a.get_joints(), q0)
    assert getattr(svc, f"cmd_{cmd}")(ARM, target.tolist(), speed=0.1, execute=True) == {"executed": True}
    assert np.allclose(a.get_pose()[:3], target[:3], atol=2e-3), (a.get_pose(), target)


def test_move_j_accepts_seven_or_eight_values_and_keeps_the_gripper_with_seven(svc):  # noqa: F811
    a = svc.arm(ARM)
    q = np.asarray(a.get_joints(), float).copy()
    q[0] += 0.05
    svc.cmd_ru_move_j(ARM, q[:7].tolist(), execute=True)
    got = np.asarray(a.get_joints(), float)
    assert np.allclose(got[:7], q[:7], atol=1e-2) and abs(got[7] - q[7]) < 1e-6
    q2 = q.copy()
    q2[7] = 0.3
    svc.cmd_ru_move_j(ARM, q2.tolist(), execute=True)
    assert abs(np.asarray(a.get_joints(), float)[7] - 0.3) < 1e-6
    with pytest.raises(ValueError, match="7 个关节角"):
        svc.cmd_ru_move_j(ARM, [0.0] * 5)


def test_safety_guards_run_before_robot_utils(svc):  # noqa: F811
    """与 move_tcp 相同的防线：速度、TCP 高度、工作空间、单次位移；move_j 按 fk_pose 算出的法兰位姿检查。"""
    base = _flange_for_tcp_shift(svc, [0, 0, 0])
    q0 = np.asarray(svc.arm(ARM).get_joints(), float).copy()
    with pytest.raises(ValueError, match="speed"):
        svc.cmd_ru_move_p(ARM, base.tolist(), speed=svc.lim.max_speed + 0.1, execute=True)
    with pytest.raises(ValueError, match="TCP 高度"):
        svc.cmd_ru_move_p(ARM, _flange_for_tcp_shift(svc, [0, 0, 0.8]).tolist(), execute=True)
    with pytest.raises(ValueError, match="工作空间"):
        svc.cmd_ru_plan_p(ARM, _flange_for_tcp_shift(svc, [0.6, 0, 0]).tolist())
    with pytest.raises(ValueError, match="6 个有限数"):
        svc.cmd_ru_plan_l(ARM, [0, 0, 0])
    with pytest.raises(ValueError, match="6 个有限数"):
        svc.cmd_ru_move_l(ARM, [float("nan")] * 6, execute=True)
    for j, d, why in ((0, 0.8, "工作空间"), (3, -0.8, "TCP 高度")):                 # 关节角算出的法兰位姿越界：先被防线拒绝
        q = q0.copy()
        q[j] += d
        with pytest.raises(ValueError, match=why):
            svc.cmd_ru_move_j(ARM, q[:7].tolist(), execute=True)
    assert np.allclose(svc.arm(ARM).get_joints(), q0)                        # 以上都没有下发运动


def test_set_gripper_and_info(svc):  # noqa: F811
    out = svc.cmd_ru_set_gripper(ARM, 0.4, execute=True)
    assert out["executed"] is True and abs(out["target_open"] - 0.4) < 1e-9 and "width_after_m" in out
    svc.ru_collision = {"obstacle_margin": 0.04, "obstacles": {"head_pillar": {"box": [0.03, 0.04, 0.57]}}}
    info = svc.cmd_ru_info()
    assert info["collision"]["obstacles"]["head_pillar"]["box"] == [0.03, 0.04, 0.57]
    assert info["max_speed"] == svc.lim.max_speed and set(info["gripper_max_width_m"]) == set(gg.ARMS)
