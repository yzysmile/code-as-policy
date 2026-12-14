"""选臂预检（poses.grasp_reachable）与选臂（coarse.choose_arms）的离线测试（Mock 机械臂，逆解为真实的 pinocchio 逆解）。

    cd rb && CALIB=/tmp/calib_rb.json PYTHONPATH=../../robot_utils/src uv run --no-project --python 3.11 \
      --with numpy --with pyyaml --with opencv-python-headless --with pin --with scipy --with pytest python -m pytest test_coarse.py -q
"""

from __future__ import annotations

import time

import numpy as np

import coarse
import poses as ps
import target as tg
from test_approach import svc  # noqa: F401  （fixture：与实机相同的 home 位姿）


def target(cal, arm, xy, h, length=0.06, width=0.04, ang=0.0):
    """make_target 返回值中 grasp_reachable 用到的字段（粗定位）。xy 为 arm 基座系中的水平坐标，垂足取在该臂的桌面平面上。"""
    p0, n = np.asarray(cal.table_p[arm], float), cal.table_n[arm]
    foot = np.array([xy[0], xy[1], 0.0])
    foot[2] = p0[2] - ((foot[:2] - p0[:2]) @ n[:2]) / n[2]
    ax = np.array([np.cos(ang), np.sin(ang), 0.0])
    ax = ax - (ax @ n) * n
    return {"foot": foot, "fp": {"axis": ax / np.linalg.norm(ax), "length": length, "width": width},
            "h0": h, "h_up": h + 0.015, "vlm": None}


def test_reachable_true_false(svc):  # noqa: F811
    cal = svc.calib
    for xy, expect in (((-0.42, 0.10), True), ((-0.30, 0.20), True), ((-0.95, 0.10), False), ((-0.40, 0.90), False)):
        ok, why = ps.grasp_reachable(svc, "left", target(cal, "left", xy, 0.05))
        assert ok is expect, (xy, why)
        assert (why == "") is expect


def test_precheck_is_a_necessary_condition_for_planning(svc):  # noqa: F811
    """预检是规划的必要条件：能求出预抓取位（plan_pregrasp）的位置与朝向，预检一定判为可达（不会把可规划的物体排除在外）。
    反过来不保证：右臂远端长边沿切向的香蕉，抓取位有逆解（预检通过）而预抓取位没有，规划失败后由 retry_list 换臂重试。"""
    cal = svc.calib
    n_plan = 0
    for arm, xy in (("left", (-0.30, -0.15)), ("left", (-0.50, 0.0)), ("left", (-0.40, 0.30)), ("right", (-0.35, -0.10)),
                    ("right", (-0.536, -0.004)), ("left", (-0.70, 0.45))):
        for ang in (0.0, np.pi / 2):
            t = target(cal, arm, xy, 0.04, length=0.17, width=0.045, ang=ang)
            pg = ps.plan_pregrasp(svc, arm, t["foot"], tg.coarse_estimate(t), obstacles=[])
            if pg is not None:
                n_plan += 1
                assert ps.grasp_reachable(svc, arm, t)[0], (arm, xy, ang)
    assert n_plan >= 6                                                       # 用例中确有足够多可规划的位置


def test_six_objects_two_arms_within_two_seconds(svc):  # noqa: F811
    """2026-11-12 实机场景的规模：6 件物体 × 2 条臂。"""
    cal = svc.calib
    objs = {"brick": ((-0.43, -0.08), 0.01), "car": ((-0.27, -0.11), 0.03), "gum": ((-0.32, 0.01), 0.08),
            "orange": ((-0.30, 0.15), 0.065), "figure": ((-0.33, -0.63), 0.08), "bottle": ((-0.45, -0.45), 0.175)}
    t0 = time.time()
    feasible = {name: {arm: ps.grasp_reachable(svc, arm, target(cal, arm, xy, h))[0] for arm in ("left", "right")}
                for name, (xy, h) in objs.items()}
    dt = time.time() - t0
    assert dt < 2.0, dt
    assert feasible["figure"]["right"] is False                         # y = −0.63 超出右臂工作空间
    cost = {name: {arm: float(np.hypot(*xy)) for arm in ("left", "right")} for name, (xy, _) in objs.items()}
    arms = coarse.choose_arms(feasible, cost)
    assert all(arms[k] is not None for k in ("brick", "car", "gum", "orange"))
    print(f"选臂预检 6 件 × 2 臂：{dt * 1000:.0f} ms，{feasible}")


def test_choose_arms_prefers_lower_cost_and_reports_unreachable():
    f = {"a": {"left": True, "right": True}, "b": {"left": False, "right": True}, "c": {"left": False, "right": False}}
    c = {"a": {"left": 0.5, "right": 0.3}, "b": {"left": 0.1, "right": 0.9}, "c": {"left": 0.1, "right": 0.1}}
    assert coarse.choose_arms(f, c) == {"a": "right", "b": "right", "c": None}


def test_precheck_rejects_what_the_planner_rejects(svc):  # noqa: F811
    """预检与规划用同一判据（2026-11-20 实机：灰色眼镜盒在右臂基座前 49 cm、长边方向 74°，开合方向须为 164°；该位置非翻转构型、
    腕部不贴限位的解只在开合方向 195°~315° 之间）。此前的预检只要求某个候选的抓取位有逆解，判为可达；执行时预抓取位规划的全部候选
    被拒绝，预检随后改为与规划相同的判据（判为不可达）。细长物体增加偏离垂直方向 ±15°、±30° 的开合方向之后（poses.SKEW_DEVS），该物体
    按偏斜的开合方向可以规划：只取垂直方向（psi0 指定）时仍然没有结果；不指定时规划与预检都通过，所用的开合方向偏离垂直 10°~35°。
    同一物体转过 90°（开合方向 254°）照旧可达。"""
    cal = svc.calib
    n = cal.table_n["right"]
    xy = (-0.470, 0.123)
    bad = target(cal, "right", xy, 0.035, length=0.159, width=0.051, ang=np.radians(74.0))
    good = target(cal, "right", xy, 0.035, length=0.159, width=0.051, ang=np.radians(164.0))
    for t_ in (bad, good):
        t_["h_up"] = 0.06
    r = tg.coarse_estimate(bad)
    c_perp = np.cross(n, r["axis"])
    assert ps.plan_pregrasp(svc, "right", bad["foot"], r, psi0=float(np.arctan2(c_perp[1], c_perp[0])), obstacles=[]) is None
    pg = ps.plan_pregrasp(svc, "right", bad["foot"], r, obstacles=[])
    assert pg is not None and 10.0 < abs(np.degrees(tg.grip_skew(r, pg["R"][:, 2], n))) < 35.0
    assert ps.grasp_reachable(svc, "right", bad)[0]
    ok, why = ps.grasp_plannable(svc, "right", bad)                                  # 预检与规划的结论一致
    assert ok, why
    assert ps.grasp_plannable(svc, "right", good)[0]


def test_strict_precheck_never_rejects_what_plan_approach_can_plan(svc):  # noqa: F811
    """只规划阶段的预检（grasp_plannable）与执行时的接近规划（plan_approach，不放障碍物）在工作空间边缘的若干位置与朝向上对照：
    规划得出的，预检必须通过（不误杀）；预检通过而规划没有结果的只能出在路径检查上（预检不检查路径）。位置取 2026-11-20 实机
    失败的两处（右臂基座前 49 cm 与 55 cm）及其内侧一处，长边方向每 45° 一个；物体为 14.5 × 3.5 × 2 cm。"""
    cal = svc.calib
    n_ok = n_plan = 0
    for xy in ((-0.470, 0.123), (-0.545, 0.054), (-0.42, 0.10)):
        for ang in np.radians([20.0, 65.0, 110.0, 155.0]):
            t = target(cal, "right", xy, 0.02, length=0.145, width=0.035, ang=float(ang))
            t["vlm"] = (0.015, 0.025)
            ok, why = ps.grasp_plannable(svc, "right", t)
            pg, why_p = ps.plan_approach(svc, "right", t["foot"], tg.coarse_estimate(t), [], "auto")
            n_ok += bool(ok)
            n_plan += pg is not None
            assert ok or pg is None, (xy, float(np.degrees(ang)), why, pg and (pg["tilt"], pg.get("grip_off")))
            if ok and pg is None:
                assert any(k_ in str(why_p) for k_ in ("路径", "经过", "偏离直线", "关节", "腕部")), (xy, float(np.degrees(ang)), why_p)
    print(f"12 个位置 / 朝向：预检通过 {n_ok} 个，规划得出 {n_plan} 个")
    # 规划得出的预检都通过（上面逐例断言）。robot_utils 的逆解不留限位边距时，这 12 例里有预检判为不可达的；逆解留边距并沿自运动远离限位
    # （plan_p(limit_margin=)，rb_server.IK_LIMIT_MARGIN）之后 12 例都可规划
    assert 0 < n_plan <= n_ok <= 12
    if "limit_margin" not in svc.plan_opts("right"):
        assert n_ok < 12                                                         # 旧版逆解：既有可规划的，也有预检判为不可达的
