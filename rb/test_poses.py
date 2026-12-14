"""姿态选择、序列检查与任务层判定的单元测试（不需要机械臂与 robot_utils）：最佳优先搜索的产出顺序、候选筛选的两遍求解、
落点限制、失败重试的判定、夹持复查。

    cd rb && uv run --no-project --python 3.11 --with numpy --with opencv-python-headless --with scipy --with pytest \
      python -m pytest test_poses.py -q
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import dest as dst
import pickplace as pp
import poses as ps

N = np.array([0.0, 0.0, 1.0])


def fake_world(monkeypatch, seed=0, n_groups=3):
    """随机生成每个候选的属性（是否进入相邻物体、抓取位有无逆解、腕部惩罚、关节变化、能否抬起），并把 poses 中依赖机械臂的
    函数换成查表。返回 (svc, 候选, 属性表, 逆解调用计数)。"""
    rng = np.random.default_rng(seed)
    combos = list(itertools.product(range(n_groups), ps.PREGRASP_TILTS, (0.0, np.pi)))
    cands = [(gi, float(tilt), float(psi), np.eye(3) * (k + 1)) for k, (gi, tilt, psi) in enumerate(combos)]
    tab = [{"hit": rng.random() < 0.1, "ik": rng.random() > 0.3, "lim": float(rng.choice([0.0, 0.0, 0.4, 1.2])),
            "dq": float(rng.uniform(0.3, 2.5)), "lift": rng.random() > 0.3, "cam": float(rng.choice([0.0, 0.0, 0.1, 0.36]))} for _ in cands]
    calls = {"ik": 0}
    key = lambda R, p: (int(round(R[0, 0])) - 1, round(float(np.asarray(p)[2]), 3))  # noqa: E731
    cal = SimpleNamespace(table_n={"left": N}, flange_for_R=lambda arm, p, R: key(R, p))
    svc = SimpleNamespace(calib=cal, _top_why=[])

    def plan_from(svc_, arm, pose, q_seed, quick=False, path=False):
        calls["ik"] += 1
        k, h = pose
        if not tab[k]["ik"]:                                    # 抓取位
            raise RuntimeError("UnreachablePoseError")
        return {"q_to": np.array([tab[k]["dq"], 0, 0, 0, 0, 0, float(k) * 1e-9])}

    def lift_ok(svc_, arm, p, R, q_from, obstacles, width, quick):
        calls["ik"] += 1
        return tab[int(round(R[0, 0])) - 1]["lift"]

    monkeypatch.setattr(ps, "_plan_from", plan_from)
    monkeypatch.setattr(ps, "lift_ok", lift_ok)
    monkeypatch.setattr(ps, "cam_low_pen", lambda svc_, arm, tcp, R: tab[int(round(R[0, 0])) - 1]["cam"])
    monkeypatch.setattr(ps, "open_width", lambda *a, **k: 0.06)
    monkeypatch.setattr(ps, "grasp_height", lambda r, R, n: 0.0)
    monkeypatch.setattr(ps, "grip_hit", lambda svc_, arm, pose, *a, **k: "wall" if tab[pose[0]]["hit"] else None)
    monkeypatch.setattr(ps, "_lim_pen", lambda svc_, arm, q: tab[int(round(q[6] * 1e9))]["lim"])
    monkeypatch.setattr(ps, "path_metrics", lambda *a, **k: {"ok": True})
    return svc, cands, tab, calls


def brute_force(cands, tab, r=None):
    """全部算完再排序的参考实现：[(代价, 候选下标)]。r：目标估计（矮物体的倾角另加 LOW_TILT_W）。"""
    w_tilt = ps.POSE_W_TILT + (ps.LOW_TILT_W if ps.low_object(r or {}) else 0.0)
    out = []
    for k, (gi, tilt, _, _) in enumerate(cands):
        t = tab[k]
        if t["hit"] or not t["ik"]:
            continue
        out.append((w_tilt * abs(np.radians(tilt)) + ps.GROUP_BIAS * gi + t["cam"] + t["lim"] + ps.POSE_W_DQ * t["dq"]
                    + (0.0 if t["lift"] else 1.0), k))
    return sorted(out)


@pytest.mark.parametrize("seed,r", [(0, {}), (1, {}), (2, {"height_top": 0.15}), (3, {"height_top": 0.03, "vlm": (0.10, 0.14)})])
def test_best_first_yields_same_order_as_full_sort(monkeypatch, seed, r):
    svc, cands, tab, calls = fake_world(monkeypatch, seed)
    got = list(ps._top_options(svc, "left", np.zeros(3), r, cands, [], np.zeros(7), True))
    ref = brute_force(cands, tab, r)
    assert len(got) == len(ref)
    assert np.allclose([g[0] for g in got], [c for c, _ in ref])
    assert [int(round(g[3][0, 0])) - 1 for g in got] == [k for _, k in ref]


def test_best_first_solves_fewer_candidates_for_the_first_option(monkeypatch):
    svc, cands, tab, calls = fake_world(monkeypatch, 0, n_groups=4)
    first = next(ps._top_options(svc, "left", np.zeros(3), {}, cands, [], np.zeros(7), True))
    n_first = calls["ik"]
    full = sum(1 for t in tab if not t["hit"]) + sum(1 for t in tab if not t["hit"] and t["ik"])     # 每个候选：抓取位 1 次 + 抬起 1 次
    assert np.isclose(first[0], brute_force(cands, tab)[0][0])
    assert n_first < 0.6 * full, (n_first, full)


@pytest.mark.parametrize("seed", [0, 1])
def test_release_cost_and_pose_pref_only_reorder_candidates(monkeypatch, seed):
    """r["release_cost"]（pickplace.release_rank：释放位没有逆解的姿态降级）与 r["pose_pref"]（pickplace.pre_carry 预先求得的可行姿态）
    只改变 _top_options 的产出顺序：产出的候选集合与不带这两项时相同（不剔除），顺序等于“基本代价 + 附加代价 − 优先姿态的减少量”的
    全排序；附加代价对每个候选至多求一次，且只对产出之前到达第 2 步的候选求（只取第一个时远少于候选总数）。"""
    svc, cands, tab, calls = fake_world(monkeypatch, seed)
    base = brute_force(cands, tab)
    bad = {k for i, (_, k) in enumerate(base) if i % 2 == 0}          # 按基本代价排在第 1、3、5…位的候选释放位不可达
    pref_k = base[-1][1]                                             # 基本代价最高的候选为预先求得的可行姿态
    asked = []

    def release_cost(c, R, q_seed):
        k = int(round(R[0, 0])) - 1
        asked.append(k)
        return 2.0 if k in bad else 0.0

    r = {"release_cost": release_cost, "pose_pref": {"poses": [(cands[pref_k][1], cands[pref_k][2])], "bonus": 3.0}}
    got = list(ps._top_options(svc, "left", np.zeros(3), r, cands, [], np.zeros(7), True))
    ref = sorted((c + (2.0 if k in bad else 0.0) - (3.0 if (cands[k][1], cands[k][2]) == (cands[pref_k][1], cands[pref_k][2]) else 0.0), k)
                 for c, k in base)
    assert sorted(int(round(g[3][0, 0])) - 1 for g in got) == sorted(k for _, k in base)          # 不剔除
    assert [int(round(g[3][0, 0])) - 1 for g in got] == [k for _, k in ref]
    assert np.allclose([g[0] for g in got], [c for c, _ in ref])
    assert len(asked) == len(set(asked)) == len(base)
    asked.clear()
    first = next(ps._top_options(svc, "left", np.zeros(3), r, cands, [], np.zeros(7), True))
    assert int(round(first[3][0, 0])) - 1 == ref[0][1] and len(asked) < len(base) / 2, (len(asked), len(base))


def _tilted_R(tilt_deg: float) -> np.ndarray:
    """绕开合轴（法兰 z，水平）倾斜 tilt_deg 的法兰姿态：x 为接近方向（竖直时朝下），y 为指尖宽度方向。"""
    t = np.radians(tilt_deg)
    x = np.array([np.sin(t), 0.0, -np.cos(t)])
    z = np.array([0.0, 1.0, 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def test_tilt_floor_follows_finger_geometry():
    """竖直时指尖可降到桌面以上 GRASP_TABLE_CLEAR（2 mm，2026-12-01 起；此前为 0，指尖压到桌面）；倾斜时下限 = 指尖宽度的一半 × sin(倾角)
    + 余量，倾斜 15° 约 7.6 mm（此前固定 15 mm，2026-11-17 直径约 2 cm 的螺丝刀手柄两次从两指下方滑出）。"""
    assert ps.tilt_floor(_tilted_R(0.0), N) == 0.0
    assert ps.tilt_floor(_tilted_R(3.0), N) == 0.0
    f15 = ps.tilt_floor(_tilted_R(15.0), N)
    assert np.isclose(f15, 0.5 * ps.FINGER_W * np.sin(np.radians(15.0)) + ps.TILT_FLOOR_MARGIN)
    assert f15 < 0.01 and ps.tilt_floor(_tilted_R(45.0), N) > f15
    e = {"height": 0.03, "height_top": 0.03}                # 平放的螺丝刀：抓取位由下限决定
    assert np.isclose(ps.grasp_height(e, _tilted_R(-15.0), N), f15)
    assert ps.grasp_height(e, _tilted_R(0.0), N) == ps.GRASP_TABLE_CLEAR


def test_grasp_height_keeps_the_gripper_body_above_the_highest_top_estimate():
    """夹爪本体（手指根部的前端面，倾斜时取下沉的边缘）至少高出各来源中最高的顶面估计 BODY_CLEAR（2026-12-01 用户确认）。
    数据取当天 14:35 实机：绿色水瓶（真值高 17.7 cm）闭环估计顶面 15.75 cm、上界 17.25 cm，影子检查测得 18.0 cm（置信度 low），夹爪倾斜 10°。
    此前指尖 10.75 cm、本体边缘约 17.7 cm，碰到瓶盖；现在本体边缘高出真值 1.5 cm 以上，指尖仍低于估计的顶面至少 GRIP_KEEP。
    矮物体（遥控器）不受影响；顶面估计相差很大（测得 30 cm）时指尖只抬到估计顶面以下 GRIP_KEEP，不至于夹空。"""
    R10 = _tilted_R(10.0)
    bottle = {"height": 0.1575, "height_top": 0.1575, "height_upper": 0.1725, "top_meas": 0.18}
    h = ps.grasp_height(bottle, R10, N)
    c = float(-R10[:, 0] @ N)
    body = h + ps.FINGER_LEN * c - ps.BODY_DEPTH * np.sqrt(1.0 - c * c)
    assert h > 0.1075 + 0.015 and body >= 0.177 + 0.015 and h <= 0.1575 - ps.GRIP_KEEP, (h, body)
    assert abs(ps.grasp_height(dict(bottle, top_meas=None), R10, N) - (0.1725 + ps.BODY_CLEAR - ps.FINGER_LEN * c + ps.BODY_DEPTH * np.sqrt(1 - c * c))) < 1e-9
    remote = {"height": 0.025, "height_top": 0.025, "height_upper": 0.04, "top_meas": 0.03}
    assert ps.grasp_height(remote, _tilted_R(0.0), N) == ps.GRASP_TABLE_CLEAR
    assert ps.grasp_height(dict(bottle, top_meas=0.30), R10, N) == pytest.approx(0.1575 - ps.GRIP_KEEP)


def test_low_objects_prefer_vertical_approach():
    assert ps.low_object({"height_top": 0.03}) and ps.low_object({"height_top": 0.03, "vlm": (0.02, 0.04)})
    assert not ps.low_object({"height_top": 0.03, "vlm": (0.10, 0.14)}) and not ps.low_object({"height_top": 0.16})


def test_solve_options_uses_restarts_only_when_no_continuous_solution():
    seen = []
    A, B, C = (np.full(6, v) for v in (1.0, 2.0, 3.0))                       # 三个候选位姿（内容只用于区分）

    def plan(arm, pose, seed=None, restarts=None):
        seen.append((float(pose[0]), restarts))
        if restarts == 0 and pose[0] != 2.0:                                  # 只有 B 存在与起点连续的解
            raise RuntimeError("UnreachablePoseError")
        return {"q_to": np.full(7, 0.2 if pose[0] == 2.0 else 0.5)}

    lim = np.column_stack([np.full(7, -3.0), np.full(7, 3.0)])
    arm = SimpleNamespace(backend=SimpleNamespace(joint_limits=lim))
    svc = SimpleNamespace(plan=plan, check_target=lambda *a: None, arm=lambda a: arm)
    out = ps.solve_options(svc, "left", [(0.0, "a", A), (0.1, "b", B)], np.zeros(7))
    assert [o["label"] for o in out] == ["b"] and all(r == 0 for _, r in seen)       # 有连续解：不再按缺省重启求解
    seen.clear()
    out = ps.solve_options(svc, "left", [(0.0, "a", A), (0.1, "c", C)], np.zeros(7))
    assert [o["label"] for o in out] == ["a", "c"]                                   # 都没有连续解：按缺省重启再求一遍
    assert [r for _, r in seen] == [0, 0, None, None]


def test_drop_point_keeps_long_object_inside_container():
    cal = SimpleNamespace(table_n={"left": N}, height_of=lambda arm, p: float(np.asarray(p)[2]))
    svc = SimpleNamespace(calib=cal)
    box = dst.container("box", {"centre": np.array([-0.4, 0.2, 0.0]), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.28, "width": 0.18,
                                "height_upper": 0.13})
    c = np.array([-0.4, -0.1, 0.0])
    off = lambda slot, extent: float(ps.carry_plan(svc, "left", c, 0.03, box, slot, (), extent)[1][0] + 0.4)  # noqa: E731
    assert abs(off(1, None) - ps.SLOTS[1] * 0.28) < 1e-9                      # 不给尺寸：原偏移 −7 cm
    assert abs(off(1, 0.05) - ps.SLOTS[1] * 0.28) < 1e-9                      # 小物体：不受限
    assert abs(off(1, 0.17) + (0.14 - 0.085 - ps.SLOT_MARGIN)) < 1e-9         # 17 cm 的物体：偏移限制在 3.5 cm
    assert abs(off(2, 0.17) - (0.14 - 0.085 - ps.SLOT_MARGIN)) < 1e-9
    assert abs(off(1, 0.40)) < 1e-9                                           # 比容器还长：放在中心


def test_retry_list_by_failure_kind():
    feas = {"a": {"left": True, "right": True}, "b": {"left": True, "right": False}, "c": {"left": True, "right": True},
            "d": {"left": True, "right": False}}
    fails = {"a": {"arm": "left", "kind": "plan", "n_done": 0},          # 规划失败、另一条臂可达：换臂
             "b": {"arm": "left", "kind": "plan", "n_done": 0},          # 规划失败、没有另一条臂、之后也没有物体被搬走：不重试
             "c": {"arm": "right", "kind": "miss", "n_done": 0},         # 没有夹到：原臂重试
             "d": {"arm": "left", "kind": "other", "n_done": 0}}         # 其他：之后没有物体被搬走时不重试
    assert pp.retry_list(fails, [], set(), feas) == [("a", "right"), ("c", "right")]
    assert pp.retry_list(fails, ["x"], set(), feas) == [("a", "right"), ("b", "left"), ("c", "right"), ("d", "left")]
    assert pp.retry_list(fails, ["x", "c"], {"a"}, feas) == [("b", "left"), ("d", "left")]      # 已重试 / 已完成的不再列入


def test_blockers_from_plan_errors():
    """2026-11-16 实机的失败信息：芒果被纸巾挡住（下探路径）、眼镜盒被透明瓶挡住（抓取位）；容器与自身不计入。"""
    names = ["mango", "tissue", "case", "clear_bottle", "water_bottle", "bottle"]
    m1 = ("PlanError: [right] 搬运路径：当前位置 → 抓取位：关节插补路径上夹爪（两指间距 10.0 cm）经过 tissue（腕部相机）；"
          "TCP 偏离直线 2.0 cm；未抓取，机械臂停在预抓取位")
    m2 = ("PlanError: [left] 按粗定位求接近路径：{'top': '倾角 0° 开合方向 157°：抓取位（两指间距 8.3 cm）进入 clear_bottle（腕部相机）；"
          "倾角 -15° 开合方向 157°：抓取位（两指间距 8.3 cm）进入 clear_bottle（夹爪本体）'}")
    assert pp.blockers_in(m1, "mango", names) == ["tissue"]
    assert pp.blockers_in(m2, "case", names) == ["clear_bottle"]                   # 名称是另一名称的后缀时（bottle）不误配
    assert pp.blockers_in("…经过 box（夹爪本体）…", "mango", names) == []          # 容器不在物体清单中
    assert pp.blockers_in("宽度估计 10.1 cm 超过夹爪张开宽度", "mango", names) == []


def test_unblocked_requeues_once_per_blocker():
    blocked = {"mango": {"tissue"}, "water_bottle": {"plush"}, "case": {"clear_bottle", "tissue"}}
    unlocked: set = set()
    assert pp.unblocked(blocked, "tissue", ["tissue"], [], unlocked) == ["mango", "case"]
    assert pp.unblocked(blocked, "tissue", ["tissue"], [], unlocked) == []                     # 同一阻挡物只解除一次
    assert pp.unblocked(blocked, "plush", ["plush"], ["water_bottle"], unlocked) == []           # 已在队列中
    assert pp.unblocked(blocked, "clear_bottle", ["clear_bottle", "case"], [], unlocked) == []   # 已完成


def test_grasp_held_uses_width_only_when_object_blocked_the_fingers():
    svc = SimpleNamespace(_width=lambda arm: 0.031)
    assert pp.grasp_held(svc, "left", close_w=0.030, width0=0.065) is False      # 夹紧时被挡在 6.5 cm，现在回到夹紧目标：已脱落
    svc._width = lambda arm: 0.062
    assert pp.grasp_held(svc, "left", close_w=0.030, width0=0.065) is True       # 软物体被压缩几毫米：仍夹着
    svc._width = lambda arm: 0.003
    assert pp.grasp_held(svc, "left", close_w=0.003, width0=0.005) is True       # 夹紧时只凭夹持力判定的薄物体：不用间距判断


def test_plan_failed_away_from_home():
    """规划失败且机械臂没有动、开始时不在 home → 回 home 重试；其余情况不重试。"""
    home = np.zeros(7)
    away = np.full(7, 0.3)
    state = {"q": away.copy()}
    arm = SimpleNamespace(get_joints=lambda: np.append(state["q"], 0.1), settings=SimpleNamespace(home_joints=np.append(home, 0.1)))
    svc = SimpleNamespace(arm=lambda a: arm)

    def err(kind, skip_ok=True):
        e = RuntimeError("x")
        e.kind, e.skip_ok = kind, skip_ok
        return e

    assert pp.plan_failed_away_from_home(svc, "left", err("plan"), away)
    assert not pp.plan_failed_away_from_home(svc, "left", err("other"), away)            # 识别、跟踪等其他原因
    assert not pp.plan_failed_away_from_home(svc, "left", err("plan", skip_ok=False), away)  # 夹着物体
    assert not pp.plan_failed_away_from_home(svc, "left", err("plan"), home)            # 开始时已在 home
    state["q"] = away + 0.05                                                             # 失败前已经运动
    assert not pp.plan_failed_away_from_home(svc, "left", err("plan"), away)


def test_approach_tilts_about_opening_direction():
    """顶部下抓（about_c）：任意开合方向与倾角下，开合方向保持水平（两指内侧面竖直）、与接近轴垂直，接近轴倾角等于 tilt，
    倾斜朝径向外侧（与径向垂直时取 n × c）；姿态为右手正交阵。"""
    import grasp_geom as gg

    n = np.array([0.0, 0.0, 1.0])
    cal = SimpleNamespace(table_n={"left": n})
    p = np.array([-0.30, -0.10, 0.10])
    r = np.array([p[0], p[1], 0.0]) / np.linalg.norm(p[:2])
    for psi in np.radians(np.arange(0.0, 360.0, 30.0)):
        for tilt in np.radians([-45.0, -15.0, 0.0, 30.0]):
            R = gg.Calib.approach_R(cal, "left", p, psi, tilt, about_c=True)
            a, c = R[:, 0], R[:, 2]
            assert abs(c @ n) < 1e-9 and abs(a @ c) < 1e-9
            assert np.degrees(np.arccos(-a @ n)) == pytest.approx(abs(np.degrees(tilt)), abs=1e-6)
            assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) == pytest.approx(1.0)
            a_h = a - (a @ n) * n
            if abs(tilt) > 1e-9 and abs(c @ r) < 0.99:
                assert np.sign(a_h @ r) == np.sign(tilt)                               # 正值朝外


def test_grip_force_per_object_and_default():
    """每件物体的夹持力限制在 FORCE_RANGE 内；None 恢复启动时的缺省值。"""
    be = SimpleNamespace(gripper_force_n=2.0)
    svc = SimpleNamespace(arm=lambda a: SimpleNamespace(backend=be), grip_force_default={"left": 2.0})
    assert pp.set_grip_force(svc, "left", 5.0) == 5.0 and be.gripper_force_n == 5.0
    assert pp.set_grip_force(svc, "left", 9.0) == pp.FORCE_RANGE[1]
    assert pp.set_grip_force(svc, "left", 0.2) == pp.FORCE_RANGE[0]
    assert pp.set_grip_force(svc, "left", None) == 2.0 and be.gripper_force_n == 2.0


def test_pinch_params_ignore_object_width():
    """捏取：张开宽度取模型给的 pinch_width_cm（不检查物体宽度），指尖在顶面以下 pinch_depth_cm，夹紧目标为 PINCH_CLOSE。"""
    be = SimpleNamespace(gripper_max_width_m=0.10)
    svc = SimpleNamespace(calib=SimpleNamespace(table_n={"left": np.array([0.0, 0.0, 1.0])}), arm=lambda a: SimpleNamespace(backend=be))
    r = {"estimate": {"length": 0.17, "width": 0.11, "height": 0.05, "height_top": 0.05}}
    gp = pp.pinch_params(svc, "left", r, {"pinch_width_cm": 5, "pinch_depth_cm": 2})
    assert gp["base_w"] == pytest.approx(0.05) and gp["h_g"] == pytest.approx(0.03) and gp["close_w"] == pp.PINCH_CLOSE
    assert pp.pinch_params(svc, "left", r, {})["h_g"] == pytest.approx(0.05 - pp.PINCH_DEPTH)


def _svc_open(max_open=0.10, home=(0.0, -0.73, 0.0, 1.8, -0.03, 0.0, 1.26)):
    cal = SimpleNamespace(table_n={"left": N}, approach_R=lambda arm, p, psi, tilt, about_c=False: np.eye(3))
    arm = SimpleNamespace(backend=SimpleNamespace(gripper_max_width_m=max_open), settings=SimpleNamespace(home_joints=list(home) + [0.01]))
    return SimpleNamespace(calib=cal, arm=lambda a: arm)


def test_open_width_uses_pinch_width_for_pinch_and_wide_soft_targets():
    """2026-11-16 纸巾包 14 × 7.5 cm：捏取只张开 5~6 cm，此前规划按 10 cm 检查路径。"""
    svc = _svc_open()
    pack = {"axis": np.array([1.0, 0.0, 0.0]), "length": 0.14, "width": 0.06}
    along, across = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    assert np.isclose(ps.open_width(svc, "left", pack, across), 0.06 + 2 * ps.OPEN_MARGIN)           # 硬物体：按宽度
    assert np.isclose(ps.open_width(svc, "left", dict(pack, pinch=True, pinch_w=0.06), across), 0.06)  # 捏取：按捏取开度
    soft = dict(pack, soft=True, pinch_w=0.05)
    assert np.isclose(ps.open_width(svc, "left", soft, along), 0.05)          # 软物体、该方向放不进夹爪：抓取时改为捏取
    assert np.isclose(ps.open_width(svc, "left", soft, across), 0.06 + 2 * ps.OPEN_MARGIN)             # 放得进：按宽度


def test_soft_targets_open_across_the_short_side(monkeypatch):
    """开合方向跨过物体的短边。短边本身放不进夹爪的软物体与捏取不受宽度限制，第 0 组仍为垂直于长边，当前手腕朝向与其余方向为第 1 组；
    短边放得进的软物体（2026-11-20 立着的纸巾包 9.7 × 3.8 cm）与硬物体用同一套分组：跨度放不进夹爪的方向（含当前手腕朝向）不出现。"""
    svc = _svc_open()
    monkeypatch.setattr(ps, "wrist_psi", lambda svc_, arm, q0=None: np.radians(271.0))
    pack = {"axis": np.array([0.078, -0.997, 0.0]), "length": 0.14, "width": 0.075, "height_upper": 0.065}
    psis = lambda cands, g: sorted({round(float(np.degrees(p)) % 180) for gi, _, p, _ in cands if gi == g})  # noqa: E731
    soft = ps.top_poses(svc, "left", np.zeros(3), dict(pack, soft=True))
    assert psis(soft, 0) == [4] and 91 in psis(soft, 1) and len(psis(soft, 1)) >= 3   # 短边 7.5 cm + 余量放不进：方向不限，首选跨短边
    tissue = {"axis": np.array([np.cos(np.radians(-127.5)), np.sin(np.radians(-127.5)), 0.0]), "length": 0.097, "width": 0.038, "height_upper": 0.16}
    monkeypatch.setattr(ps, "wrist_psi", lambda svc_, arm, q0=None: np.radians(-89.4))    # 与长轴只差 38°：该方向上的跨度约 9.9 cm
    got = ps.top_poses(svc, "left", np.zeros(3), dict(tissue, soft=True))
    assert psis(got, 0) == [142] and psis(got, 1) == [], (psis(got, 0), psis(got, 1))      # 只有垂直于长边（−127.5° + 90° ≡ 142.5°）
    assert psis(ps.top_poses(svc, "left", np.zeros(3), dict(tissue, soft=True, pinch=True)), 0) == [142]   # 指定捏取：同样首选跨短边
    hard = ps.top_poses(svc, "left", np.zeros(3), pack)
    assert psis(hard, 0) == [4] and psis(hard, 1) == []                       # 只能垂直于长边；沿长边 14 cm 放不进夹爪


def test_flipped_configuration_relative_to_home():
    svc = _svc_open()
    deg = np.radians
    assert ps.flipped(svc, "left", deg([145, -70, -100, 70, 110, 50, -84]))   # 2026-11-16 右臂抓纸巾
    assert ps.flipped(svc, "left", deg([57, 63, -96, 98, -118, -21, -47]))    # 左臂抓水瓶（倾斜 45°）
    assert not ps.flipped(svc, "left", deg([-1, 10, -19, 70, 6, -18, 85]))   # 竖直下抓水瓶
    assert not ps.flipped(svc, "left", deg([0, 49, 26, 80, -5, 27, 50]))     # j2 变化 91°（俯仰关节不计）


def test_one_limit_pad_for_every_dwell_configuration():
    """停留点（预抓取位、过渡点、抬起位、释放位）的关节余量只有 poses.LIMIT_PAD 一处定义（此前 WRIST_EDGE 3° / LIFT_PAD 2° / JOINT_PAD 5°），
    取 motion.LIMIT_READ_TOL + motion.LIMIT_INSET = 1.5°：按它规划的停留点，读数误差在 1° 以内时仍在限位以内，也不在 inside_limits 会改动
    的范围内。2026-11-16 螺丝刀：过渡点 j7 = 90°（限位），停车时按当前关节角下发被限位检查拒绝。near_limit 检查全部 7 个关节。"""
    import motion as mo

    assert np.isclose(ps.LIMIT_PAD, mo.LIMIT_READ_TOL + mo.LIMIT_INSET) and np.radians(1.0) <= ps.LIMIT_PAD <= np.radians(2.0)
    assert not any(hasattr(ps, k) for k in ("WRIST_EDGE", "LIFT_PAD", "JOINT_PAD"))
    lim = np.radians([[-155, 155], [-100, 100], [-158, 158], [-58, 123], [-158, 158], [-42, 50], [-90, 90]])
    svc = SimpleNamespace(arm=lambda a: SimpleNamespace(backend=SimpleNamespace(joint_limits=lim)))
    deg = np.radians
    assert ps.near_limit(svc, "right", deg([-5, 31, -36, 67, 15, -27, 90]))
    assert ps.near_limit(svc, "left", deg([-1, 27, -12, 65, 4, -11, 89]))          # j7 距限位 1°
    assert not ps.near_limit(svc, "left", deg([-1, 27, -12, 65, 4, -11, 88]))      # 距限位 2°：此前按 3° 剔除
    assert ps.near_limit(svc, "left", deg([154.5, 27, -12, 65, 4, -11, 60]))       # j1 距限位 0.5°：腕部以外的关节同样检查
    assert not ps.near_limit(svc, "left", deg([-1, 10, -19, 70, 6, -18, 85]))      # 实机水瓶抓取位
    # 与 inside_limits 的配合：距限位 LIMIT_PAD 的停留点，读数向限位一侧偏 1°（LIMIT_READ_TOL）仍在限位以内，inside_limits 不改动
    q = deg([0, 30, 0, 80, 0, 10, 90]) - np.r_[np.zeros(6), ps.LIMIT_PAD]
    q_read = q + np.r_[np.zeros(6), mo.LIMIT_READ_TOL]
    q_in, moved = mo.inside_limits(svc, "left", q_read)
    assert not moved and np.allclose(q_in, q_read) and q_read[6] < lim[6, 1]


def _rect(h, w, x0, y0, x1, y1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_relocate_mask_finds_moved_object_and_skips_container_contents():
    """refresh：物体没动时重合度接近 1；倒下后整体离开原位置时按中心距离找回（2026-11-17 水瓶）；容器内同类物体与远处的
    同类物体不作为候选。"""
    import target as tg
    H, W = 480, 640
    old = _rect(H, W, 300, 100, 330, 250)                                   # 直立的瓶子：窄而高
    box = _rect(H, W, 400, 150, 600, 400)                                   # 容器
    fallen = _rect(H, W, 190, 255, 295, 290)                                # 倒下：宽而矮，与原掩码不重合
    assert not (fallen & old).any()
    in_box = _rect(H, W, 450, 200, 500, 260)
    far = _rect(H, W, 20, 400, 60, 460)
    out = {"same": [old, in_box], "moved": [fallen, in_box], "far": [far, in_box]}
    for case, ms in out.items():
        svc = SimpleNamespace(segment=lambda sid, cam, text, point, ms=ms: [{"mask": m} for m in ms])
        m, src, iou = tg.relocate_mask(svc, "s1", old, "bottle", inside=box)
        if case == "same":
            assert np.array_equal(m, old) and iou == 1.0 and src == "text:bottle"
        elif case == "moved":
            assert np.array_equal(m, fallen) and iou == 0.0
        else:
            assert m is None


def test_tall_near_lists_standing_neighbours_only():
    n = np.array([0.0, 0.0, 1.0])
    svc = SimpleNamespace(calib=SimpleNamespace(table_n={"right": n}))
    fp = lambda x, y, L, Wd, h: {"fp": {"axis": np.array([1.0, 0.0, 0.0]), "length": L, "width": Wd},  # noqa: E731
                                 "foot": np.array([x, y, 0.0]), "h0": h}
    T = {"tape": fp(0.0, 0.0, 0.07, 0.07, 0.04), "bottle": fp(0.07, 0.0, 0.066, 0.066, 0.165),
         "plush": fp(0.0, 0.08, 0.13, 0.11, 0.15), "far_bottle": fp(0.40, 0.0, 0.066, 0.066, 0.165)}
    soft = {"plush": True}
    assert pp.tall_near(svc, "right", "tape", T, list(T), soft) == ["bottle"]       # 软的高物体、远处的高物体不计
    assert pp.tall_near(svc, "right", "bottle", T, list(T), soft) == []             # 高物体之间不互相约束


def _handle_shaft_region():
    """柄（宽 18 mm、长 55 mm）与杆（宽 8 mm、长 70 mm）首尾相接的占地区域，1 mm 栅格，列为 e1、行为 e2。"""
    m = np.zeros((60, 140), np.uint8)
    m[21:39, 5:60] = 1
    m[26:34, 60:130] = 1
    return m > 0


def test_grasp_site_is_the_middle_of_the_thickest_piece():
    """最厚处取柄的中段，不是靠近杆的一端（此前取离区域重心最近的点：柄的内端，离柄中点 20~25 mm）。"""
    import target as tg

    m = _handle_shaft_region()
    site = tg.grasp_site(m, np.zeros(2))
    x, y = site["centre"] / tg.TWO_PLANE_RES
    assert abs(x - 32.0) < 6.0 and abs(y - 29.5) < 2.0, (x, y)
    assert abs(site["width"] - 0.018) < 0.002
    assert abs(abs(site["rect_axis"][0]) - 1.0) < 0.05 and abs(site["length"] - 0.125) < 0.004   # 外接矩形：整体 125 mm，沿 e1
    assert abs(site["rect_centre"][0] / tg.TWO_PLANE_RES - 67.5) < 2.0


def test_grasp_site_hint_restricts_the_search_and_is_ignored_outside_the_region():
    import target as tg

    m = _handle_shaft_region()
    near_shaft = tg.grasp_site(m, np.zeros(2), hint=np.array([0.100, 0.0295]), radius=0.025)   # 圆心在杆上：只在杆的范围内选点
    x, _ = near_shaft["centre"] / tg.TWO_PLANE_RES
    assert 75.0 <= x <= 125.0 and abs(near_shaft["width"] - 0.008) < 0.002, (x, near_shaft["width"])
    far = tg.grasp_site(m, np.zeros(2), hint=np.array([0.9, 0.9]), radius=0.02)                # 圆内没有区域：忽略提示
    plain = tg.grasp_site(m, np.zeros(2))
    assert np.allclose(far["centre"], plain["centre"])


def test_grasp_site_stays_on_a_curved_object():
    """弯曲物体（香蕉）：最厚处的一片是一条弧，重心在弧外，选出的点仍在物体上。"""
    import cv2
    import target as tg

    m = np.zeros((160, 200), np.uint8)
    cv2.ellipse(m, (100, 40), (80, 70), 0, 20, 160, 1, 14)                                      # 宽 14 mm 的弧
    site = tg.grasp_site(m > 0, np.zeros(2))
    x, y = np.rint(site["centre"] / tg.TWO_PLANE_RES).astype(int)
    assert m[y, x] == 1


def test_part_mask_src_keeps_only_a_part_inside_the_object():
    """部位须落在物体范围内、面积小于整体：排除别处的同名部位（篓子的把手）与几乎等于整体的结果（提示词没有分到部位）。"""
    import target as tg

    H, W = 200, 300
    obj = np.zeros((H, W), bool)
    obj[80:100, 100:200] = True
    handle = np.zeros((H, W), bool)
    handle[80:100, 100:140] = True
    basket_handle = np.zeros((H, W), bool)
    basket_handle[20:40, 220:260] = True
    whole = obj.copy()
    calls = []

    def segment(sid, cam, text, point):
        calls.append(text)
        return {"screwdriver handle": [{"mask": basket_handle, "score": 0.9}, {"mask": whole, "score": 0.95}],       # 说法一：只有别处的把手与整体
                "screwdriver grip": [{"mask": handle, "score": 0.7}, {"mask": whole, "score": 0.95}]}.get(text, [])    # 说法二：分到了柄

    svc = SimpleNamespace(segment=segment)
    m, src = tg.part_mask_src(svc, "s1", obj, ["screwdriver", "tool"], ["handle", "grip"])
    assert src == "text:screwdriver grip" and np.array_equal(m, handle)                          # 第一个说法没有合格结果，改用第二个
    assert calls[:2] == ["screwdriver handle", "tool handle"]
    m2, src2 = tg.part_mask_src(SimpleNamespace(segment=lambda *a: [{"mask": basket_handle, "score": 0.9}]), "s1", obj, "screwdriver", "handle")
    assert m2 is None and src2 is None                                                           # 只有别处的把手：没有合格的部位


def test_aim_foot_moves_to_the_part_only_when_specified():
    import target as tg

    t = {"foot": np.array([-0.4, 0.1, 0.0])}
    assert np.allclose(tg.aim_foot(t), t["foot"])
    t["part"] = {"off": 0.03, "axis0": np.array([0.0, 1.0, 0.0])}
    assert np.allclose(tg.aim_foot(t), [-0.4, 0.13, 0.0])


def test_slender_objects_are_never_grasped_along_their_long_side(monkeypatch):
    """细长物体（长宽比 ≥ SLENDER_RATIO）不沿长边夹持：头部占地估计低估了长度（2026-11-17 螺丝刀 4.5 × 0.6 cm）时，
    “沿长边夹”与“接近长边的手腕朝向”两组都不加；短而宽的长条物体（积木）仍可沿长边夹。细长物体另有偏离垂直方向 ±15°、±30° 的各组
    （poses.SKEW_DEVS，组序号排在垂直方向之后），只在两指的指面完整落在长侧面上时加入：4.5 cm 长的物体只有 ±15°。"""
    svc = _svc_open()
    psis = lambda cands: sorted({round(float(np.degrees(p)) % 180) for _, _, p, _ in cands})  # noqa: E731
    ax_y = np.array([0.0, 1.0, 0.0])                                         # 长轴沿 y：垂直于长边的开合方向为 0°（180°）
    monkeypatch.setattr(ps, "wrist_psi", lambda svc_, arm, q0=None: np.radians(271.0))     # 手腕朝向沿长边（实机起点）
    screwdriver = {"axis": ax_y, "length": 0.045, "width": 0.006, "height_upper": 0.03}
    cands = ps.top_poses(svc, "left", np.zeros(3), screwdriver)
    assert psis(cands) == [0, 15, 165]
    assert {round(float(np.degrees(p)) % 180): g for g, _, p, _ in cands} == {0: 0, 15: 2, 165: 2}      # 偏斜的各组排在垂直方向之后
    case = {"axis": ax_y, "length": 0.155, "width": 0.05, "height_upper": 0.04}                          # 眼镜盒：±15°（第 2 组）、±30°（第 3 组）
    cands = ps.top_poses(svc, "left", np.zeros(3), case)
    assert {round(float(np.degrees(p)) % 180): g for g, _, p, _ in cands} == {0: 0, 15: 2, 165: 2, 30: 3, 150: 3}
    assert psis(ps.top_poses(svc, "left", np.zeros(3), case, psi0=0.0)) == [0]                           # 指定开合方向时只有这一组
    wide = {"axis": ax_y, "length": 0.16, "width": 0.062, "height_upper": 0.04}                          # 偏 30° 的夹持宽度 8.3 cm + 两侧余量放不进 10 cm
    assert psis(ps.top_poses(svc, "left", np.zeros(3), wide)) == [0, 15, 165]
    brick = {"axis": ax_y, "length": 0.045, "width": 0.03, "height_upper": 0.03}                      # 长宽比 1.5
    assert psis(ps.top_poses(svc, "left", np.zeros(3), brick)) == [0, 90]
    monkeypatch.setattr(ps, "wrist_psi", lambda svc_, arm, q0=None: np.radians(20.0))      # 手腕朝向接近垂直方向：照常加这一组
    assert 20 in psis(ps.top_poses(svc, "left", np.zeros(3), dict(screwdriver, length=0.06, width=0.02)))


def test_relocate_mask_falls_back_to_a_point_prompt_when_text_finds_other_objects():
    """2026-11-17 芒果：“mango” 没有结果、“orange fruit” 返回旁边的橘子（已作为橘子的新掩码被排除）。此前不做点提示，芒果被判为
    找不到；现在在原位置补做点提示，物体没动时找回。物体被挪走、原位置点提示得到的是别的东西（与原掩码不重合）时不采用。"""
    import target as tg
    H, W = 480, 640
    mango = _rect(H, W, 500, 200, 560, 260)
    orange = _rect(H, W, 100, 200, 150, 250)
    table_patch = _rect(H, W, 505, 205, 515, 215)                                # 原位置点提示得到的一小块别的东西

    def seg(text_map, point_res):
        return SimpleNamespace(segment=lambda sid, cam, text, point: [{"mask": m} for m in (text_map.get(text, []) if text else point_res)])

    svc = seg({"orange fruit": [orange]}, [mango])
    m, src, iou = tg.relocate_mask(svc, "s1", mango, ["mango", "orange fruit"], exclude=[orange])
    assert np.array_equal(m, mango) and src == "point" and iou == 1.0
    svc = seg({"orange fruit": [orange]}, [table_patch])
    m, _, _ = tg.relocate_mask(svc, "s1", mango, ["mango", "orange fruit"], exclude=[orange])
    assert m is None


def test_relocate_mask_tries_points_around_the_centre_when_the_centre_hits_a_surface_detail():
    """2026-11-25 浅蓝眼镜盒：掩码中心正落在盒面中央的扣件上，中心一点的点提示只返回扣件。有文本候选（同短语的另一件，已被排除）时
    扣件因重合度不足被丢弃、物体判为找不到；没有文本候选时扣件被采用、物体判为被移动。现在中心一点的结果与原掩码重合不足时在中心
    四周补做点提示，找回整件；中心一点已经找回整件时不多发请求。"""
    import target as tg
    H, W = 480, 640
    case = _rect(H, W, 400, 200, 480, 300)
    clasp = _rect(H, W, 430, 250, 450, 270)                                       # 中心 (440, 250) 在扣件上沿
    other = _rect(H, W, 100, 200, 150, 250)
    calls = []

    def seg(text_map):
        def segment(sid, cam, text, point):
            if text:
                return [{"mask": m} for m in text_map.get(text, [])]
            calls.append(tuple(point))
            return [{"mask": clasp if clasp[int(point[1]), int(point[0])] else case}]
        return SimpleNamespace(segment=segment)

    for text_map, kw in (({"blue case": [other]}, {"exclude": [other]}), ({}, {})):
        calls.clear()
        m, src, iou = tg.relocate_mask(seg(text_map), "s1", case, ["light blue case", "blue case"], **kw)
        assert np.array_equal(m, case) and src == "point" and iou == 1.0, (src, iou)
        assert len(calls) > 1
    calls.clear()
    svc = SimpleNamespace(segment=lambda sid, cam, text, point: [] if text else (calls.append(tuple(point)) or [{"mask": case}]))
    m, _, iou = tg.relocate_mask(svc, "s1", case, ["light blue case"])
    assert np.array_equal(m, case) and iou == 1.0 and len(calls) == 1


def test_placed_states_flags_objects_still_outside_the_container():
    """放入后的检查（target.placed_states）：仍在原处、或放入后弹到桌面上的物体判为 outside；容器内看到的判为 inside；
    看不到的不作判断。任务开始时就在桌面上的同类物体（未登记）不算新出现；还有同短语的物体留在桌面上时不按“新出现”判断。"""
    import target as tg
    H, W = 480, 640
    box = _rect(H, W, 400, 150, 600, 400)
    old = {k: _rect(H, W, *r) for k, r in {"a": (100, 100, 140, 150), "b": (200, 300, 250, 340), "c": (60, 380, 100, 420),
                                         "d": (300, 60, 340, 100), "e": (160, 200, 200, 240)}.items()}
    in_box = _rect(H, W, 450, 200, 490, 250)
    bounced = _rect(H, W, 300, 420, 350, 460)                               # 桌面上新出现的位置
    bystander = _rect(H, W, 20, 20, 60, 60)                                 # 任务开始时就在桌面上的同类物体
    text = {("s0", "cup"): [old["a"], bystander], ("s1", "cup"): [in_box, bystander],     # a：进了容器
            ("s0", "box"): [old["b"]], ("s1", "box"): [bounced],                           # b：弹到桌面上
            ("s0", "can"): [old["c"]], ("s1", "can"): [old["c"]]}                          # c：没有被搬走
    point = {"s1": [old["d"]]}                                              # d（点提示登记）：原位置上还有东西；e 的原位置已空

    def segment(sid, cam, txt, pt):
        if txt is not None:
            return [{"mask": m} for m in text.get((sid, txt), [])]
        return [{"mask": m} for m in point.get(sid, []) if m[int(pt[1]), int(pt[0])]]

    svc = SimpleNamespace(segment=segment)
    items = [{"name": "a", "mask": old["a"], "prompt": "text:cup", "all_done": True},
             {"name": "b", "mask": old["b"], "prompt": "text:box", "all_done": True},
             {"name": "c", "mask": old["c"], "prompt": "text:can", "all_done": True},
             {"name": "d", "mask": old["d"], "prompt": "point", "all_done": True},
             {"name": "e", "mask": old["e"], "prompt": "point", "all_done": True}]
    st = tg.placed_states(svc, "s0", "s1", items, known=list(old.values()), inside=box)
    assert {k: v[0] for k, v in st.items()} == {"a": "inside", "b": "outside", "c": "outside", "d": "outside", "e": "unseen"}
    assert "新出现" in st["b"][1] and "原位置" in st["c"][1]
    items[1]["all_done"] = False                                            # 还有一个 box 留在桌面上：新出现的实例无法归属
    assert tg.placed_states(svc, "s0", "s1", items[1:2], known=list(old.values()), inside=box)["b"][0] == "unseen"


def test_placed_states_counts_tall_objects_standing_in_the_container():
    """高出容器沿口的物体：斜视的头部图像中上半部投影到容器轮廓之外，下沿在轮廓内，判为 inside（2026-11-18 水瓶在托盘圆格里被误判为
    在容器外）。下沿也在轮廓外的物体仍判为 outside。"""
    import target as tg
    H, W = 480, 640
    box = _rect(H, W, 400, 300, 600, 420)                                   # 托盘（矮）
    old = _rect(H, W, 100, 300, 140, 400)                                   # 水瓶原来在桌面上
    standing = _rect(H, W, 450, 200, 490, 330)                              # 放进格里：下沿 y = 329 在托盘轮廓内，上半部在轮廓之上
    assert float((standing & box).sum()) < tg.RELOC_INSIDE * float(standing.sum())
    outside = _rect(H, W, 200, 330, 240, 430)

    def run(now):
        seg = {("s0", "bottle"): [old], ("s1", "bottle"): [now]}
        svc = SimpleNamespace(segment=lambda sid, cam, txt, pt: [{"mask": m} for m in seg.get((sid, txt), [])])
        return tg.placed_states(svc, "s0", "s1", [{"name": "b", "mask": old, "prompt": "text:bottle", "all_done": True}], known=[old], inside=box)["b"][0]

    assert run(standing) == "inside" and run(outside) == "outside"


def test_released_into_finds_the_object_inside_the_container_on_the_wrist_image(monkeypatch):
    """松开后腕部图像的判断（target.released_into）：物体实例落在容器掩码凸包内即看到；与夹爪遮挡区域大部分重合的实例
    （夹爪本身、仍夹在两指间的物体）不计；没有分割到容器或没有短语时不作判断。"""
    import target as tg
    H, W = 480, 640
    basket = _rect(H, W, 100, 80, 540, 400)
    inside = _rect(H, W, 250, 200, 330, 300)
    grip = _rect(H, W, 260, 380, 380, 480)                                  # 夹爪区域（图像下沿中部）
    in_grip = _rect(H, W, 280, 390, 360, 470)                               # 实例几乎全在夹爪区域内
    monkeypatch.setattr(tg, "gripper_ignore", lambda svc, arm, lo, hi: grip)

    def svc_with(objs, boxes=(basket,)):
        seg = {"white basket": list(boxes), "remote control": list(objs)}
        return SimpleNamespace(segment=lambda sid, cam, txt, pt=None: [{"mask": m} for m in seg.get(txt, [])])

    ok, why = tg.released_into(svc_with([inside]), "s9", "left", ["remote control"], "white basket")
    assert ok and "s9" in why and "remote control" in why
    assert not tg.released_into(svc_with([in_grip]), "s9", "left", "remote control", ["white basket"])[0]
    assert not tg.released_into(svc_with([_rect(H, W, 560, 20, 620, 80)]), "s9", "left", "remote control", "white basket")[0]   # 容器外
    ok, why = tg.released_into(svc_with([inside], boxes=()), "s9", "left", "remote control", "white basket")
    assert not ok and "没有分割到容器" in why
    assert not tg.released_into(svc_with([inside]), "s9", "left", None, "white basket")[0]


def test_upright_release_poses_keep_the_gripper_horizontal():
    """立起放入的释放姿态（悬挂方向为夹在两指间的物体长边，即法兰 y 轴）：夹爪水平，开合方向水平且沿给定方向角，法兰 y 轴竖直向下，
    与 side_R 倾角 90° 相同。"""
    for psi in np.radians([0.0, 90.0, 200.0]):
        R = ps.keep_R(N, np.array([0.0, 1.0, 0.0]), psi)
        a, b, c = R[:, 0], R[:, 1], R[:, 2]
        assert abs(a @ N) < 1e-9 and abs(c @ N) < 1e-9 and np.allclose(b, -N, atol=1e-9)
        assert np.allclose(c, [np.cos(psi), np.sin(psi), 0.0], atol=1e-9)
        assert np.allclose(R, ps.side_R(N, np.cross(c, N), 90.0), atol=1e-9)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) == pytest.approx(1.0)


def _keep_svc():
    cal = SimpleNamespace(table_n={"left": N}, tcp={"left": np.zeros(3)}, flange_for_R=lambda arm, p, R: (np.asarray(p, float), R))
    return SimpleNamespace(calib=cal)


def test_release_keeps_the_grasp_vertical_axis_and_centres_the_bottom():
    """带格的放置位：释放姿态由抓取姿态导出（poses.keep_cands）。抓取时接近方向偏离竖直 4.7°（2026-11-18 水瓶），物体悬挂方向在各候选中
    偏离竖直不超过允许值；TCP 平移使物体最低端位于放置位中心正下方；偏离角候选为 0 与 ALIGN_TILTS 截断到允许值的正负值。"""
    Rg = _tilted_R(4.7)
    hang = np.array([0.155 * (Rg.T @ -N)])                  # TCP 到瓶底 15.5 cm
    drop = np.array([-0.44, 0.13, 0.30])
    tmax = np.radians(3.0)
    assert [round(float(np.degrees(t)), 3) for t in ps.keep_tilts(tmax)] == [0.0, 3.0, -3.0]
    assert [round(float(np.degrees(t)), 3) for t in ps.keep_tilts(np.radians(30.0))] == [0.0, 15.0, -15.0, 30.0, -30.0]
    out = ps.keep_cands(_keep_svc(), "left", drop, hang, [(0.3, 0.0, "a", tmax), (0.3 + np.pi / 2, 0.1, "b", tmax)])
    assert len(out) == 6 and out[0][2][1] is not None
    for _, _, (tcp, R) in out:
        v = R @ hang[0]
        dev = np.degrees(np.arccos(-v @ N / np.linalg.norm(v)))
        assert dev <= 3.0 + 1e-6
        bottom = tcp + v
        assert np.allclose(bottom[:2], drop[:2], atol=1e-9)                 # 物体最低端在放置位中心正下方
        assert np.linalg.norm(tcp[:2] - drop[:2]) <= 0.155 * np.sin(np.radians(3.0)) + 1e-9
    _, _, (_, R0) = out[0]
    assert np.allclose(R0 @ hang[0] / 0.155, -N, atol=1e-9)                   # 偏离角 0：物体竖直
    assert abs(np.degrees(np.arccos(-R0[:, 0] @ N)) - 4.7) < 1e-6             # 夹爪保持抓取时的倾角（不是绝对的 0° / ±15° / ±30°）


def test_slot_place_limits_the_tilt_by_the_slot_margin():
    """slot_place：允许的偏离角取落定模型（settle.py）、转回位移、沿口截面三项中最小者，不超过 ALIGN_TILTS 的最大值；高物体（Ø65 mm、
    悬挂 15.5 cm、余量 11 mm、插入 10.6 cm）约 4.8°（落定模型：再偏则瓶身侧面越过格壁；此前按“悬挂长度项”为 3.3°），平放的矮物体
    （悬挂 1 cm）可到上限 30°。下放高度按物体外形随释放姿态转动后的最低点计。"""
    svc = SimpleNamespace(calib=SimpleNamespace(table_n={"left": N}))
    d = dst.from_model("tray", {"name": "t", "size": [270.0, 270.0, 120.0], "slots": [
        {"id": 5, "shape": "round", "centre": [0.0, 0.0], "size": [87.0, 87.0], "angle_deg": 0.0, "rim": [108.0, 120.0], "floor": 3.8}]},
        np.zeros(3), np.array([1.0, 0.0, 0.0]), N)
    Rg = _tilted_R(4.7)
    bottle = {"centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.065, "width": 0.065, "height": 0.205, "height_top": 0.205}
    pl = pp.slot_place(svc, "left", d, 0, [None], bottle, Rg, 0.155, margins=[0.011])
    part = pl["tilt_parts"][0]
    assert pl["psis"] is None and np.isclose(pl["tilt_max"], min(part["model"], part["depth"])) and 4.5 < np.degrees(pl["tilt_max"]) < 5.0
    assert abs(part["model"] - part["depth"]) < np.radians(0.2)                    # 两项的几何相同：瓶身侧面在沿口处到格壁的距离
    assert np.allclose(pl["hang"][0], 0.155 * (Rg.T @ -N)) and "落定模型限 4.8°" in pl["why"]
    # 下放高度：物体竖直时最低点在 TCP 下方 15.5 cm → TCP = 内底 + REL_FLOOR + 15.5 cm（高于沿口 + REL_RIM）
    Rv = ps.keep_R(N, Rg.T @ -N, 0.0)
    assert pl["low"](Rv) == pytest.approx(0.0038 + pp.REL_FLOOR + 0.155)
    # 2026-11-18 的释放姿态（夹爪倾斜 30°，物体偏离竖直约 34°）：悬挂段最低点浅于竖直时，下放高度随之降低，但偏离远超允许值
    R30 = _tilted_R(-30.0)
    assert np.degrees(np.arccos(-(R30 @ pl["hang"][0]) @ N / 0.155)) > 30.0 > np.degrees(pl["tilt_max"])
    flat = {"centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.06, "width": 0.03, "height": 0.03, "height_top": 0.03}
    pl2 = pp.slot_place(svc, "left", d, 0, [None], flat, _tilted_R(0.0), 0.01)
    assert np.isclose(pl2["tilt_max"], np.radians(30.0))                      # 余量按 dest.along_margin 计算：(87 − 67) / 2 mm


def test_slot_place_keeps_the_side_grip_body_above_the_rim():
    """平放时夹爪本体低于 TCP（侧抓，夹爪水平）：下放高度使本体下沿也高出沿口 REL_RIM + NEAR_MARGIN。此前只按指尖：2026-12-01 23:15 实机
    水瓶侧抓（Ø6.4 cm、高 17.4 cm，抓取点在瓶底以上 12.2 cm），下放后本体下沿约 10.9 cm，低于 tray7 的 6 号圆格（沿口 10.8~12.0 cm），
    12 种释放姿态的下放直线都经过托盘被拒绝，改放 2 号格。顶抓（本体在 TCP 上方）的下放高度不变。"""
    import dest_model

    svc = SimpleNamespace(calib=SimpleNamespace(table_n={"left": N}))
    d = dst.from_model("organizer_tray", dest_model.load("tray7"), np.zeros(3), np.array([1.0, 0.0, 0.0]), N)
    k = next(i for i, s_ in enumerate(d["slots"]) if s_["id"] == 6)
    s6 = d["slots"][k]
    bottle = {"centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.064, "width": 0.064, "height": 0.174, "height_top": 0.174}
    Rs = _tilted_R(90.0)                                                       # 接近方向水平，指尖宽度方向（法兰 y）竖直
    pl = pp.slot_place(svc, "left", d, k, [None], bottle, Rs, 0.122, margins=[0.0115])
    h = pl["low"](Rs)
    assert h == pytest.approx(s6["rim_h"] + pp.REL_RIM + pp.BODY_DEPTH + pp.NEAR_MARGIN)
    assert h - pp.BODY_DEPTH >= s6["rim_h"] + pp.REL_RIM                       # 本体下沿高出沿口
    assert h > s6["floor_h"] + pp.REL_FLOOR + 0.122                            # 此前的下放高度（瓶底贴内底）更低
    # 顶抓（接近方向偏离竖直 4.7°）：本体在 TCP 上方，下放高度仍按瓶底与内底
    Rg = _tilted_R(4.7)
    top = pp.slot_place(svc, "left", d, k, [None], bottle, Rg, 0.155, margins=[0.0115])
    Rv = ps.keep_R(N, Rg.T @ -N, 0.0)
    assert top["low"](Rv) == pytest.approx(s6["floor_h"] + pp.REL_FLOOR + 0.155)


def test_grip_offsets_prefer_the_centre_and_keep_the_fingers_on_the_object():
    """偏离中心的抓取点：长度的 ±1/6、±1/3（由小到大、正负交替），不超过 GRIP_OFF_MAX，两指距端部不少于 GRIP_OFF_END；紧凑物体、捏取没有。"""
    remote = {"length": 0.22, "width": 0.05}
    offs = ps.grip_offsets(remote)
    assert offs == pytest.approx([0.22 / 6, -0.22 / 6, ps.GRIP_OFF_MAX, -ps.GRIP_OFF_MAX])
    case = {"length": 0.10, "width": 0.05}
    assert ps.grip_offsets(case) == pytest.approx([0.10 / 6, -0.10 / 6, 0.05 - 0.5 * ps.FINGER_W - ps.GRIP_OFF_END, -(0.05 - 0.5 * ps.FINGER_W - ps.GRIP_OFF_END)])
    assert ps.grip_offsets({"length": 0.07, "width": 0.065}) == [] and ps.grip_offsets(dict(remote, pinch=True)) == []


def test_upright_offset_lengthens_the_hang_to_the_insertion_depth():
    """立起插入：悬挂长度 = 插入深度（INSERT_DEPTH）+ TCP 须高出沿口的长度（REL_RIM + BODY_DEPTH + NEAR_MARGIN）；夹在中部已够长时为 0；
    受偏离上限与“两指完整落在物体上”的限制；余量小时悬挂不超过使释放时仍允许 UPRIGHT_TILT_MIN 倾斜的长度。"""
    cup = {"rim_h": 0.10, "floor_h": None}
    want = pp.INSERT_DEPTH + pp.REL_RIM + pp.BODY_DEPTH + pp.NEAR_MARGIN
    assert pp.upright_offset(cup, 0.10, 0.02) == pytest.approx(want - 0.05 - pp.UPRIGHT_MARGIN)
    assert pp.upright_offset(cup, 0.16, 0.02) == 0.0                                  # 半长 8 cm：夹在中部已够长
    assert pp.upright_offset(cup, 0.06, 0.02) == pytest.approx(0.03 - 0.5 * ps.FINGER_W - ps.GRIP_OFF_END)    # 短物体：两指须落在物体上
    tight = pp.upright_offset(cup, 0.10, 0.004)                                      # 余量 4 mm：悬挂不超过 2 mm / sin 5° ≈ 2.3 cm
    assert tight == 0.0


def test_new_instance_is_not_attributed_while_other_objects_are_unsettled():
    """2026-11-19：细长黑遥控器没有完成（重新拍摄时丢失）、被移到别处；结束时按电视遥控器的短语 "tv remote control" 在桌面上找到它，把
    已立在格 4 里的电视遥控器判为 outside。还有没有完成的物体（unsettled）时，新出现的实例不归给本件：容器内看到时保持 inside，
    说明中写明原因；全部完成时仍按“新出现”判为 outside。"""
    import target as tg
    H, W = 480, 640
    box = _rect(H, W, 400, 150, 600, 400)
    tv_old, slim_old = _rect(H, W, 100, 100, 260, 130), _rect(H, W, 100, 300, 240, 325)
    tv_in = _rect(H, W, 450, 200, 470, 300)                                 # 立在格里
    slim_new = _rect(H, W, 250, 420, 390, 445)                              # 细长遥控器被移到这里
    seg = {("s0", "tv remote control"): [tv_old], ("s1", "tv remote control"): [tv_in, slim_new]}
    svc = SimpleNamespace(segment=lambda sid, cam, txt, pt: [{"mask": m} for m in seg.get((sid, txt), [])])
    items = [{"name": "tv_remote", "mask": tv_old, "prompt": "text:tv remote control", "all_done": True}]
    st = tg.placed_states(svc, "s0", "s1", items, known=[tv_old, slim_old], inside=box, unsettled=["slim_remote"])
    assert st["tv_remote"][0] == "inside" and "slim_remote" in st["tv_remote"][1] and "不归给本件" in st["tv_remote"][1]
    assert tg.placed_states(svc, "s0", "s1", items, known=[tv_old, slim_old], inside=box)["tv_remote"][0] == "outside"


def test_fit_size_takes_the_larger_of_servo_and_head_sizes():
    """选格尺寸（pickplace.fit_size）：闭环实测与头部粗略占地逐维取较大者；按圆形计的物体直径取 max(实测长边, 头部占地短边)（立着的物体
    头部占地的长边含斜视的侧面）。2026-11-19 水瓶只看清瓶盖（实测 3.6 × 3.6 cm，头部 7.6 × 6.6 cm）：直径 6.6 cm 并给出警告；按矩形计时
    逐维取大为 7.6 × 6.6；木块（实测 6.6 × 2.9 cm，头部 5.9 × 1.7 cm）：按实测；两者各有一维较大时逐维取大。"""
    L, W, info = pp.fit_size({"length": 0.036, "width": 0.036}, {"length": 0.076, "width": 0.066}, round_obj=True)
    assert (L, W) == (0.066, 0.066) and info["src"].startswith("头部粗略占地") and "一部分" in info["warning"]
    L, W, info = pp.fit_size({"length": 0.036, "width": 0.036}, {"length": 0.076, "width": 0.066})
    assert (L, W) == (0.076, 0.066) and info["src"] == "头部粗略占地"
    assert pp.fit_size({"length": 0.055, "width": 0.055}, {"length": 0.066, "width": 0.044}, round_obj=True)[:2] == (0.055, 0.055)  # 口香糖瓶
    L, W, info = pp.fit_size({"length": 0.0663, "width": 0.0293}, {"length": 0.059, "width": 0.015})
    assert (L, W) == (0.0663, 0.0293) and info["src"] == "闭环实测" and info["warning"] is None
    L, W, info = pp.fit_size({"length": 0.151, "width": 0.073}, {"length": 0.136, "width": 0.074})
    assert (L, W) == (0.151, 0.074) and info["src"].startswith("逐维取大") and info["warning"] is None
    assert pp.fit_size({"length": 0.05, "width": 0.03}, None)[:2] == (0.05, 0.03)


def test_fit_size_ignores_the_short_side_of_a_degenerate_head_footprint():
    """2026-11-25 纸巾包立着、斜对头部相机：plan 高度偏高，头部占地腐蚀后退化为横向宽度的方块（widened）12.2 × 11.6 cm，闭环实测
    12.8 × 5.8 cm。退化占地的短边不是物体短边的下限：短边只用闭环实测（12.8 × 5.8 放得进 88 mm 宽的 2 号格），长边仍逐维取大。
    按圆形计的物体不受影响（水瓶的退化占地即直径 × 直径）。"""
    L, W, info = pp.fit_size({"length": 0.128, "width": 0.058}, {"length": 0.122, "width": 0.116, "widened": True})
    assert (L, W) == (0.128, 0.058) and "退化" in info["src"]
    L, W, _ = pp.fit_size({"length": 0.12, "width": 0.058}, {"length": 0.122, "width": 0.116, "widened": True})
    assert (L, W) == (0.122, 0.058)
    assert pp.fit_size({"length": 0.128, "width": 0.058}, {"length": 0.122, "width": 0.116})[:2] == (0.128, 0.116)   # 没有退化：逐维取大
    assert pp.fit_size({"length": 0.036, "width": 0.036}, {"length": 0.068, "width": 0.066, "widened": True}, round_obj=True)[:2] == (0.066, 0.066)


def test_skew_basis_uses_the_measured_grip_width():
    """2026-11-25 人偶：闭环估计 3.6 × 2.4 cm（被当作有明确长边，按偏斜 −15° 夹持处理），末段俯视测宽 3.5 cm：按实测宽度修正后近似方形，
    不按偏斜夹持处理；没有实测宽度时不变；眼镜盒（6.9 × 4.1 cm，测宽 4.4 cm）仍有明确长边。"""
    from target import elongated
    assert elongated({"length": 0.036, "width": 0.024}) and not elongated(pp.skew_basis({"length": 0.036, "width": 0.024}, 0.035))
    assert pp.skew_basis({"length": 0.036, "width": 0.024}, None)["width"] == 0.024
    assert elongated(pp.skew_basis({"length": 0.069, "width": 0.041}, 0.044))


def test_tray_bottle_tilt_limit_with_the_insertion_depth():
    """2026-11-19 水瓶（Ø6.5 cm、高 20.5 cm，悬挂 15.5 cm）放进 tray7 圆格（Ø87 mm，沿口 119.8 mm，内底 3.8 mm）。按实物直径（每侧余量 11 mm）：
    下放终点物体最低点在内底以上 REL_FLOOR，插入深度约 10.6 cm，沿口截面按 d × tanθ + 半径 × (1 / cosθ − 1) ≤ 9 mm 限约 4.8°，落定模型
    （瓶身侧面不越过格壁、松开后回正）同为约 4.8°；实机的 8.7° 释放姿态被拒绝（keep_cands 的候选都不超过限值）。此前另有“悬挂长度项”
    asin(9 / 155) = 3.33°（tilt_parts 的 "hang" 仍给出该值，只作记录）。按瓶盖的实测（3.6 cm，余量 25.5 mm）约 8.0°（落定模型：细而高的
    外形再偏则不回正）；按选格尺寸（fit_size：头部占地短边 6.6 cm，余量 10.5 mm）约 4.5°；按头部占地长边（7.4 cm，余量 6.5 mm）约 2.4°。"""
    svc = SimpleNamespace(calib=SimpleNamespace(table_n={"left": N}, tcp={"left": np.zeros(3)}, flange_for_R=lambda arm, p, R: (np.asarray(p, float), R)))
    d = dst.from_model("tray", {"name": "t", "size": [270.0, 270.0, 120.0], "slots": [
        {"id": 5, "shape": "round", "centre": [0.0, 0.0], "size": [87.0, 87.0], "angle_deg": 0.0, "rim": [107.9, 119.8], "floor": 3.8}]},
        np.zeros(3), np.array([1.0, 0.0, 0.0]), N)
    Rg = _tilted_R(15.0)                                    # 抓取时夹爪倾斜（实机抬起位倾角 +15°）
    lim = {}
    for tag, dia, margin in (("实物", 0.065, 0.011), ("瓶盖实测", 0.036, 0.0255), ("头部", 0.074, 0.0065), ("选格尺寸", 0.066, 0.0105)):
        e = {"centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": dia, "width": dia, "height": 0.205, "height_top": 0.205}
        pl = pp.slot_place(svc, "left", d, 0, [None], e, Rg, 0.155, margins=[margin])
        lim[tag] = (float(pl["tilt_max"]), pl["tilt_parts"][0])
    t_real, part = lim["实物"]
    assert np.isclose(part["hang"], np.arcsin(0.009 / 0.155)) and 0.100 < part["insert"] < 0.112
    assert 4.3 < np.degrees(part["depth"]) < 5.3 and np.isclose(t_real, min(part["model"], part["depth"])) and part["model"] > part["hang"]
    assert np.degrees(t_real) < 8.7 - 3.5                                                  # 实机的 8.7° 被拒绝
    # 按瓶盖的实测（3.6 cm）：此前约 8.0°（落定模型只接受回正）；斜靠在格壁上而重心在开口之内也接受之后约 12.3°（由沿口截面项限制）。
    # 尺寸只看到一部分的情形由选格尺寸（fit_size：圆形物体的直径取 max(闭环长边, 头部占地短边)）处理，不靠倾斜余量
    assert 11.5 < np.degrees(lim["瓶盖实测"][0]) < 13.0 and np.degrees(lim["头部"][0]) < 2.6 and 4.3 < np.degrees(lim["选格尺寸"][0]) < 4.7
    pl = pp.slot_place(svc, "left", d, 0, [None], {"centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.065, "width": 0.065,
                                                   "height": 0.205, "height_top": 0.205}, Rg, 0.155, margins=[0.011])
    for _, _, (tcp, R) in ps.keep_cands(svc, "left", np.array([0.0, 0.0, 0.31]), pl["hang"], ps.keep_dirs(pl, Rg, N, 0.3), u=pl["hang_u"]):
        v = R @ pl["hang_u"]
        assert np.degrees(np.arccos(-v @ N)) <= np.degrees(t_real) + 1e-6


def test_flat_object_in_a_narrow_slot_gets_roll_candidates_within_the_slot_margin():
    """平放、按格方向放入的物体（细长遥控器 14.5 × 3.5 × 1.6 cm 放进 158.5 × 48.5 mm 的格 6）：除绕开合方向倾斜外，另有绕物体长边（水平横轴）
    横滚的释放候选，横滚角使整体跨度的增加 W / 2 × (cosφ − 1) + 厚 × sinφ 不超过每侧余量 − TILT_SAFE（在沿口上方松开、落入时须整体放得进）。"""
    svc = SimpleNamespace(calib=SimpleNamespace(table_n={"left": N}, tcp={"left": np.zeros(3)}, flange_for_R=lambda arm, p, R: (np.asarray(p, float), R)))
    d = dst.from_model("tray", {"name": "t", "size": [270.0, 270.0, 120.0], "slots": [
        {"id": 6, "shape": "rect", "centre": [0.0, 0.0], "size": [158.5, 48.5], "angle_deg": 90.0, "rim": [112.9, 119.8], "floor": 3.8}]},
        np.zeros(3), np.array([1.0, 0.0, 0.0]), N)
    # 抓取时竖直下抓、开合方向沿 y（_tilted_R 的开合轴），物体长边沿 x；释放时按格的方向（长边沿格的长边）转过
    e = {"centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.145, "width": 0.035, "height": 0.016, "height_top": 0.016}
    R0 = _tilted_R(0.0)
    f = dst.slot_fits(d, 0.145, 0.035, dst.FIT_MARGIN_MIN)[0]
    pl = pp.slot_place(svc, "left", d, 0, f["alongs"], e, R0, 0.0, margins=f["margins"])
    room = f["margins"][0] - pp.TILT_SAFE
    r_max = pl["roll_max"][0]
    assert 0.0 < r_max < np.radians(30.0)
    assert 0.5 * 0.035 * (np.cos(r_max) - 1) + 0.016 * np.sin(r_max) <= room + 1e-6
    cands = ps.keep_cands(svc, "left", np.array([0.0, 0.0, 0.25]), pl["hang"], ps.keep_dirs(pl, R0, N, 0.0), u=pl["hang_u"])
    rolled = [c for c in cands if "绕水平横轴" in c[1]]
    assert rolled and len(cands) > 10
    assert cands[0][0] <= min(c[0] for c in rolled)                                         # 不横滚的竖直姿态代价最低


def test_solve_options_with_pad_rejects_solutions_near_a_joint_limit():
    """抬起位、释放位（pad = LIMIT_PAD）：任一关节距限位不足 1.5° 的解不采用，贴近限位的惩罚按全部 7 个关节计。2026-11-19 木块的释放位
    解 j7 = −90.0°（限位 ±90°），下放的直线规划以停稳后的读数为起点被拒绝。距限位 1° 的解同样不采用；距限位 4° 的解此前（5°）被剔除，现在可用。"""
    lim = np.radians([[-155, 155], [-100, 100], [-158, 158], [-58, 123], [-158, 158], [-42, 50], [-90, 90]])
    qs = {1.0: np.radians([0, 30, 0, 80, 0, 10, -90]),          # j7 在限位上
          2.0: np.radians([0, 30, 0, 80, 0, 10, -89]),          # 距限位 1°
          4.0: np.radians([0, 30, 0, 80, 0, 10, -86]),          # 距限位 4°
          3.0: np.radians([0, 30, 0, 80, 0, 10, -20])}         # 离限位远，但关节变化大
    arm = SimpleNamespace(backend=SimpleNamespace(joint_limits=lim))
    svc = SimpleNamespace(plan=lambda a_, pose, seed=None, restarts=None: {"q_to": qs[float(pose[0])]}, check_target=lambda *a: None, arm=lambda a: arm)
    cands = [(0.0, k, np.full(6, k)) for k in (1.0, 2.0, 4.0, 3.0)]
    seed = np.radians([0, 30, 0, 80, 0, 10, -88])
    assert {o["label"] for o in ps.solve_options(svc, "left", cands, seed)} == {1.0, 2.0, 4.0, 3.0}  # 不加 pad：贴近限位的解也在候选中
    out = ps.solve_options(svc, "left", cands, seed, pad=ps.LIMIT_PAD)
    assert [o["label"] for o in out] == [4.0, 3.0]
    assert np.allclose(ps.joint_room(svc, "left", qs[4.0])[6], np.radians(4.0))


def test_inside_limits_clamps_only_reading_errors_at_the_limit():
    """直线规划的起点（motion.inside_limits）：在限位上或略超出（读数误差，≤ 1°）的关节夹回到限位以内 0.5°；超出更多的不改动。"""
    import motion as mo
    lim = np.radians([[-155, 155], [-100, 100], [-158, 158], [-58, 123], [-158, 158], [-42, 50], [-90, 90]])
    svc = SimpleNamespace(arm=lambda a: SimpleNamespace(backend=SimpleNamespace(joint_limits=lim)))
    q = np.radians([0, 30, 0, 80, 0, 10, 0])
    q[6] = -1.5708 - 3e-5                                      # 2026-11-19 木块的读数：略超 −1.570797
    q2, moved = mo.inside_limits(svc, "left", q)
    assert moved and np.isclose(q2[6], lim[6, 0] + mo.LIMIT_INSET) and np.allclose(q2[:6], q[:6])
    q[6] = lim[6, 1]                                           # 恰在上限
    assert np.isclose(mo.inside_limits(svc, "left", q)[0][6], lim[6, 1] - mo.LIMIT_INSET)
    q[6] = lim[6, 1] + np.radians(3.0)                         # 超出 3°：不是读数误差
    assert not mo.inside_limits(svc, "left", q)[1]
    q[6] = 0.0
    assert not mo.inside_limits(svc, "left", q)[1]


def test_thin_objects_are_not_grasped_with_the_fingertips_above_half_their_thickness(monkeypatch):
    """薄物体（小遥控器厚约 0.9 cm、模型范围 0.9~2.5 cm）：倾斜下抓时 TCP 不低于 tilt_floor（15° 约 7.6 mm），两指只夹住上部，2026-11-19 两次
    以 −15° / −30° 抓取都滑脱。指尖与物体侧面的重叠（厚度 − 抓取位高度）不足 max(厚度 / 2, 4 mm) 的姿态剔除，其余按指尖抬高量计入代价；
    即使倾斜姿态的关节变化更小，选出的也是竖直或 ≤ 5° 的姿态。木块（模型范围 1.5~3.5 cm，厚度按下限 1.5 cm）允许到 ±10°。
    指尖离桌面的余量 TILT_FLOOR_MARGIN 保持 5 mm（改为 2 mm 的试验没有采用，原因见该常量的注释）。"""
    svc, cands, tab, calls = fake_world(monkeypatch, 4)
    for t_ in tab:                                              # 倾斜的候选关节变化小、竖直的大：不加限制时会选倾斜姿态
        t_.update(hit=False, ik=True, lift=True, cam=0.0, lim=0.0)
    for k, (gi, tilt, _, _) in enumerate(cands):
        tab[k]["dq"] = 2.0 - abs(tilt) / 45.0
    tilt_of = {k: c[1] for k, c in enumerate(cands)}
    monkeypatch.setattr(ps, "grasp_height", lambda r, R, n: ps.tilt_floor(_tilted_R(tilt_of[int(round(R[0, 0])) - 1]), N))
    thin = {"height": 0.0175, "height_top": 0.0175, "vlm": (0.009, 0.025)}
    svc._top_why = []
    got = list(ps._top_options(svc, "left", np.zeros(3), thin, cands, [], np.zeros(7), True))
    assert got and all(abs(g[1]) <= 5.0 for g in got), sorted({g[1] for g in got})
    assert any("半高" in w for w in svc._top_why)
    block = {"height": 0.025, "height_top": 0.025, "vlm": (0.015, 0.035)}
    got = list(ps._top_options(svc, "left", np.zeros(3), block, cands, [], np.zeros(7), True))
    assert max(abs(g[1]) for g in got) == 10.0
    assert ps.TILT_FLOOR_MARGIN == 0.005
    assert ps.tip_overlap(thin, 0.0)[0] and not ps.tip_overlap(thin, 0.0076)[0]
    assert ps.tip_overlap({"height_top": 0.20, "vlm": (0.18, 0.23)}, 0.155)[0]               # 高物体不受限制


def _tray_one(slot: dict):
    return dst.from_model("tray", {"name": "t", "size": [270.0, 270.0, 120.0], "slots": [slot]}, np.zeros(3), np.array([1.0, 0.0, 0.0]), N)


def _fake_cal_svc():
    return SimpleNamespace(calib=SimpleNamespace(table_n={"left": N}, tcp={"left": np.zeros(3)}, flange_for_R=lambda arm, p, R: (np.asarray(p, float), R)))


def test_tilt_limits_follow_the_slot_direction():
    """按倾斜方向分别计算允许角（slot_place 的 limits）：立起的灰色眼镜盒（宽 62、厚 33 mm，悬挂 9 cm）放进 tray7 格 0（123 × 77.5 mm，
    沿长边放入）：沿格长边每侧余量 30.5 mm、沿短边 22.25 mm。允许角由落定模型按方向给出：沿格短边（物体的厚度方向）受回正判据限制
    （长 × sinθ ≤ 0.8 × 厚 × cosθ，约 8.8°；再偏则倒向格壁斜靠，沿口以上伸出开口约 4 cm），沿格长边（物体的宽度方向）约 11.5°
    （回正判据约 16°，另受松开时侧面不越过格壁与落定后不压在张开的手指上的限制）。此前按“悬挂长度项”为 18.5° / 13°：13° 时物体的重心已越过支点，松开后不回正。keep_cands 的候选按方向
    分别不超过各自的允许角。"""
    svc = _fake_cal_svc()
    d = _tray_one({"id": 0, "shape": "rect", "centre": [0.0, 0.0], "size": [123.0, 77.5], "angle_deg": 0.0, "rim": [85.0, 101.8], "floor": 3.8})
    e = {"centre": np.zeros(3), "axis": np.array([0.0, 1.0, 0.0]), "length": 0.161, "width": 0.062, "height": 0.033, "height_top": 0.033}
    R0 = _tilted_R(0.0)                                     # 开合方向沿 y，物体长边沿 y：抓取时横跨宽度应沿 x，这里只用于立起后的几何
    R0 = np.column_stack([R0[:, 0], -R0[:, 2], R0[:, 1]])   # 开合方向改沿 x（横跨物体的宽），物体长边沿 y
    f = dst.slot_fits(d, 0.062, 0.033)[0]
    pl = pp.slot_place(svc, "left", d, 0, f["alongs"], e, R0, 0.0, upright=True, below=0.09, margins=f["margins"])
    assert f["alongs"][0] == "axis" and abs(f["margins"][0] - 0.02225) < 1e-4       # slot_fits 的余量保留 4 位小数
    psi = pl["psis"][0][0]
    t_c, t_b, fits = pl["limits"](psi, 0)
    long_, short_ = (t_b, t_c)                              # 开合方向沿格长边：绕水平横轴横滚时悬挂段沿格长边移动
    H_b = 0.161 + pp.UPRIGHT_MARGIN
    # 沿格短边（物体的厚度方向）：回正判据为 atan(0.8 × 厚 / 长) ≈ 8.8°，再偏则倒向格壁斜靠、沿口以上伸出开口约 4 cm。斜靠而重心在开口之内
    # 可接受（settle.acceptable），但物体的厚度方向按实际位置计（平放抓取时两指夹在靠底面的一侧，立起后物体的中线偏离 TCP 所在的直线）：
    # 倒向两指一侧时落定后压在张开的手指上，不可接受；允许角按两侧都可接受取，停在回正判据处
    assert abs(np.degrees(short_) - np.degrees(np.arctan(0.8 * 0.033 / H_b))) < 0.5, np.degrees(short_)
    assert 10.0 < np.degrees(long_) <= 30.0
    Rp = ps.keep_R(N, pl["hang_u"], psi)
    sides = [pl["settled"](ps._rot_n(Rp[:, 2], sg * np.radians(13.0)) @ Rp, eff=True) for sg in (1.0, -1.0)]    # 13°：不回正，斜靠并伸出开口，重心在开口之内
    assert all(o["state"] == "leaning" and o["overhang"] > 0.02 and o["com_out"] <= 0.0 and pp.stl.acceptable(o) for o in sides)
    assert sorted(bool(o["fingers_hit"]) for o in sides) == [False, True]                    # 倒向两指一侧的那一个压在手指上
    over = sides[0]
    assert np.allclose(pl["hang"][0], [-0.0165, 0.09, 0.0], atol=1e-6)                       # 悬挂段末端为下端面中心：厚度方向偏 厚 / 2 − h_g
    reg = pp.stl.registered(over, {"shape": "rect", "length": 0.123, "width": 0.0775})
    # 登记的占地不超出开口（2026-11-25 起；此前向倾斜一侧延伸伸出量），伸出量记在 over 与倾斜一侧的 reach 中
    assert reg["over"] > 0.02 and reg["ly"] == 0.0775 and max(reg["reach"][2:]) == reg["over"] and max(reg["reach"][:2]) == 0.0
    ok5 = pl["settled"](ps._rot_n(np.cross(N, Rp[:, 2]), np.radians(5.0)) @ Rp, eff=True)   # 沿开合方向偏 5°：回正，落定后不压在手指上
    assert ok5["state"] == "upright" and not ok5["fingers_hit"]
    cands = ps.keep_cands(svc, "left", np.array([0.0, 0.0, 0.3]), pl["hang"], ps.keep_dirs(pl, R0, N, 0.0), u=pl["hang_u"])
    sx = np.array([1.0, 0.0, 0.0])
    for _, lab, (tcp, R) in cands:
        if "绕水平横轴" in lab:                             # 两个轴同时倾斜：由合成判据按各自的插入深度检查
            continue
        v = R @ pl["hang_u"]
        # 只绕一个轴倾斜：悬挂方向按格的两个方向的偏离分别不超过该方向的允许角
        assert np.arctan2(abs(v @ sx), -v @ N) <= long_ + 1e-6 and np.arctan2(abs(v[1]), -v @ N) <= short_ + 1e-6


def test_thin_flat_object_tilt_is_limited_by_its_corners_and_centred():
    """平放的薄物体（细长遥控器 150 × 35 × 8 mm，悬挂长度 0，抓取点偏离中心 21 mm）放进 158.5 × 48.5 mm 的格：沿长边倾斜受“松开后转回的位移”
    半长 × (1 − cosθ) ≤ 余量 − TILT_SAFE 限制（约 14°，此前取上限 30°）；释放候选使物体底面中心（而不是 TCP）对准格的中心。"""
    svc = _fake_cal_svc()
    d = _tray_one({"id": 6, "shape": "rect", "centre": [0.0, 0.0], "size": [158.5, 48.5], "angle_deg": 0.0, "rim": [112.5, 119.8], "floor": 3.8})
    e = {"centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.150, "width": 0.035, "height": 0.008, "height_top": 0.008}
    R0 = _tilted_R(0.0)                                     # 开合方向沿 y，横跨物体的宽
    c_off = np.array([0.021, 0.0, 0.0])
    f = dst.slot_fits(d, 0.150, 0.035, dst.FIT_MARGIN_MIN)[0]
    pl = pp.slot_place(svc, "left", d, 0, f["alongs"], e, R0, 0.0, margins=f["margins"], c_off=c_off)
    room = 0.5 * (0.1585 - 0.150) - pp.TILT_SAFE
    t_c, t_b, _ = pl["limits"](pl["psis"][0][0], 0)         # 绕开合方向：物体长边倾斜
    assert abs(0.075 * (1 - np.cos(t_c)) - room) < 2e-4 and np.degrees(t_c) < 15.0
    drop = np.array([0.0, 0.0, 0.2])
    cands = ps.keep_cands(svc, "left", drop, pl["hang"], ps.keep_dirs(pl, R0, N, 0.0), u=pl["hang_u"])
    assert cands
    for _, _, (tcp, R) in cands:
        centre = tcp + R @ pl["hang"][0]                    # 底面中心随夹爪转动后的位置
        assert np.allclose(centre[:2], drop[:2], atol=1e-9)


def test_release_heights_descend_to_the_floor_height():
    """降低的释放位：自搬运高度每 REL_STEP 一级，最后一级为 release_floor；最低高度不低于搬运高度 − 1 cm 时没有候选。"""
    assert ps.release_heights(0.356, 0.235) == pytest.approx([0.316, 0.276, 0.235])       # 0.236 与最低一级相差不足 1 cm，不另列
    assert ps.release_heights(0.30, 0.295) == []


def test_robot_error_is_imported_from_the_module_that_exists():
    """pickplace.run 的“观察容器失败后回 home”分支引用 robot_utils 的异常基类 RobotError：它在 robot_utils.errors（没有 exceptions 模块）。
    此前的导入路径不存在，执行到该分支时抛出 ModuleNotFoundError：不回 home、任务记录不收尾、原始错误被覆盖。"""
    import importlib
    import inspect

    pytest.importorskip("robot_utils")
    src = inspect.getsource(pp)
    assert "import RobotError" in src and "from robot_utils.exceptions" not in src
    for line in (ln.strip() for ln in src.splitlines() if ln.strip().startswith("from robot_utils") and "import" in ln):
        mod, names = line.split()[1], line.split("import", 1)[1]
        m = importlib.import_module(mod)                                           # 源码中每一处 robot_utils 的导入都指向存在的模块与名称
        assert all(hasattr(m, x.strip()) for x in names.split(",")), line
    from robot_utils.errors import RobotError, UnreachablePoseError
    assert issubclass(UnreachablePoseError, RobotError)


# ---------------------------------------------------------------- 逆解的求解与筛选（审查第 10 项）----
_LIM = np.radians([[-155, 155], [-100, 100], [-158, 158], [-58, 123], [-158, 158], [-42, 50], [-90, 90]])


def test_solve_qualified_is_the_single_solve_and_check_used_by_precheck_and_execution():
    """poses.solve_qualified：求逆解并按调用方的判据筛选。搬运序列选抬起位 / 释放位（solve_options 的 pad）与只规划阶段的释放位预检、
    备选抓取姿态的释放位预筛（pickplace.release_reachable / release_probe）共用它与 pad_bad：同一个起点取法、同一个余量 LIMIT_PAD。
    解不合格时抛出 Unqualified（带原因），位姿无解时照原样抛出求解的异常。"""
    import inspect

    deg = np.radians
    arm = SimpleNamespace(backend=SimpleNamespace(joint_limits=_LIM))
    q_edge, q_good = deg([0, 30, 0, 80, 0, 10, 89.5]), deg([5, 28, -3, 82, 20, 5, -15])
    sols = {1.0: q_edge, 2.0: q_good}

    def plan(a_, pose, seed=None, restarts=None):
        if float(pose[0]) not in sols:
            raise RuntimeError("UnreachablePoseError")
        return {"q_to": sols[float(pose[0])]}

    svc = SimpleNamespace(plan=plan, arm=lambda a: arm, check_target=lambda *a: None)
    bad = ps.pad_bad(svc, "left")
    assert np.allclose(ps.solve_qualified(svc, "left", np.full(6, 2.0), np.zeros(7), bad=bad), q_good)
    with pytest.raises(ps.Unqualified, match="距限位 0.5°，不足 1.5°"):
        ps.solve_qualified(svc, "left", np.full(6, 1.0), np.zeros(7), bad=bad)
    assert np.allclose(ps.solve_qualified(svc, "left", np.full(6, 1.0), np.zeros(7)), q_edge)        # 不给判据：照原样返回
    with pytest.raises(RuntimeError, match="Unreachable"):
        ps.solve_qualified(svc, "left", np.full(6, 3.0), np.zeros(7), bad=bad)
    out = ps.solve_options(svc, "left", [(0.0, k, np.full(6, k)) for k in (1.0, 2.0, 3.0)], np.zeros(7), pad=ps.LIMIT_PAD)
    assert [o["label"] for o in out] == [2.0]
    for fn in (pp.release_reachable, pp.release_probe_at):                                             # 预检与预筛调用的是同一个函数与判据
        src = inspect.getsource(fn)
        assert "solve_qualified(" in src and "pad_bad(svc, arm)" in src
    for fn in (pp._take, pp.release_rank):                     # 备选姿态的预筛（release_probe）与接近规划的姿态排序共用 release_probe_at
        assert "release_probe_at(" in inspect.getsource(fn)


def test_pregrasp_try_counts_only_poses_not_tried_before(monkeypatch):
    """plan_pregrasp 的第二遍（缺省重启）先判重再计数：第一遍试过的姿态在第二遍重新产出时不占用 PREGRASP_TRY 的名额。此前先计数，
    第二遍实际能试到的新姿态少于 PREGRASP_TRY 个：这里第一遍的 6 个姿态预抓取位都不合格，第二遍应另试 6 个新姿态。"""
    svc, cands, tab, calls = fake_world(monkeypatch, 1, n_groups=2)
    for t_ in tab:
        t_.update(hit=False, ik=True, lift=True, cam=0.0, lim=0.0)
    seen = []
    orig = ps._top_options
    order = sorted(range(len(cands)), key=lambda k: tab[k]["dq"])

    def options(svc_, arm, c, r, cs, obstacles, q_now, quick):
        ks = order[:6] if quick else order                      # 第一遍只产出 6 个；第二遍产出全部（前 6 个与第一遍相同）
        for k in ks:
            yield tab[k]["dq"], cands[k][1], {"psi": cands[k][2], "open_w": 0.06}, cands[k][3]

    monkeypatch.setattr(ps, "_top_options", options)
    monkeypatch.setattr(ps, "top_poses", lambda *a, **k: cands)
    monkeypatch.setattr(ps, "start_joints", lambda svc_, arm, q0=None: np.zeros(7))
    monkeypatch.setattr(ps, "solve_qualified", lambda svc_, arm, pose, q, quick=False, bad=None: (_ for _ in ()).throw(ps.Unqualified("不合格")))
    svc.check_target = lambda *a: seen.append(a[1]) if False else None
    svc.calib.flange_for_R = lambda arm, p, R: (int(round(R[0, 0])) - 1, round(float(np.asarray(p)[2]), 3))
    tried = []
    monkeypatch.setattr(svc, "check_target", lambda arm, pose, spd: tried.append(pose[0]), raising=False)
    r = {"height_upper": 0.05, "height": 0.04, "axis": np.array([1.0, 0, 0]), "length": 0.1, "width": 0.04}
    assert ps.plan_pregrasp(svc, "left", np.zeros(3), r, obstacles=[]) is None
    assert len(set(tried)) == 2 * ps.PREGRASP_TRY, len(set(tried))
    assert orig is not None


def test_service_passes_ik_options_only_when_robot_utils_supports_them(monkeypatch):
    """rb_server.Service.plan：IK_LIMIT_MARGIN 已设置且 robot_utils 的 plan_p 支持 limit_margin 时传入，salt 在支持时传入；
    不支持的版本（未改动的 robot_utils）不传、照常求解。已标定模式下整臂与固定物的安全距离调低，直线运动的一项只在支持时传入。"""
    import rb_server as rs

    assert np.isclose(rs.IK_LIMIT_MARGIN, ps.LIMIT_PAD)                           # 缺省启用，数值同 LIMIT_PAD（见该常量的注释）
    monkeypatch.setattr(rs, "IK_LIMIT_MARGIN", float(ps.LIMIT_PAD))               # 启用时取与 LIMIT_PAD 相同的数值
    got = {}

    class NewArm:
        def get_joints(self):
            return np.zeros(8)

        def plan_p(self, pose, *, seed=None, restarts=None, check_path=True, limit_margin=None, salt=None):
            got.update(limit_margin=limit_margin, salt=salt, restarts=restarts)
            return np.zeros(7)

    class OldArm:
        def get_joints(self):
            return np.zeros(8)

        def plan_p(self, pose, *, seed=None, restarts=None, check_path=True):
            got.update(old=True, restarts=restarts)
            return np.zeros(7)

    for arm, want in ((NewArm(), {"limit_margin", "salt"}), (OldArm(), set())):
        svc = rs.Service.__new__(rs.Service)
        svc._plan_check_path_kw, svc._plan_kw, svc.arm = None, None, (lambda side, a_=arm: a_)
        got.clear()
        svc.plan("left", np.zeros(6), seed=np.zeros(7), restarts=0, salt=3)
        assert svc.plan_opts("left") == want
        if want:
            assert np.isclose(got["limit_margin"], rs.IK_LIMIT_MARGIN) and got["salt"] == 3 and got["restarts"] == 0
            monkeypatch.setattr(rs, "IK_LIMIT_MARGIN", None)
            got.clear()
            svc.plan("left", np.zeros(6), seed=np.zeros(7))
            assert got["limit_margin"] is None                                    # 不启用：不传入
            monkeypatch.setattr(rs, "IK_LIMIT_MARGIN", float(ps.LIMIT_PAD))
        else:
            assert got == {"old": True, "restarts": 0}
    col = {"obstacle_margin": 0.06, "arm_margin": 0.04}
    assert rs.collision_overrides(col, True, True) == {"obstacle_margin": rs.STATIC_MARGIN_CALIB, "line_obstacle_margin": rs.LINE_MARGIN_CALIB}
    assert rs.collision_overrides(col, True, False) == {"obstacle_margin": rs.STATIC_MARGIN_CALIB}       # 未改动的 robot_utils：不传新键
    assert rs.collision_overrides(col, False, True) == {} and rs.collision_overrides(None, True, True) == {}
    assert rs.collision_overrides({"obstacle_margin": 0.03}, True, True) == {}                           # 只会调低，不会调高
    assert 0.03 <= rs.LINE_MARGIN_CALIB <= rs.STATIC_MARGIN_CALIB <= 0.04


def test_release_candidates_that_do_not_settle_upright_are_ranked_last():
    """释放姿态按松开后的结果类别取舍与排序（poses.LEAN_BIAS，slot_place 的 "release_risk"）。类别：立起的灰色眼镜盒（宽 62、厚 33 mm，悬挂 9 cm）
    放进 tray7 格 0，竖直松开回正（None），沿厚度方向偏 13° 松开后斜靠在格壁上（"lean"）；“整体在沿口以上倾斜松开、倒平后占地超出开口”（"fall"）
    的判据见 test_settle.test_fall_out_measures_the_flattened_footprint_of_objects_released_above_the_rim。
    keep_cands 给 "lean" 的候选另加代价并注明，回正的排在前面；"fall" 的姿态不作为候选。"""
    svc = _fake_cal_svc()
    d = _tray_one({"id": 0, "shape": "rect", "centre": [0.0, 0.0], "size": [123.0, 77.5], "angle_deg": 0.0, "rim": [85.0, 101.8], "floor": 3.8})
    e = {"centre": np.zeros(3), "axis": np.array([0.0, 1.0, 0.0]), "length": 0.161, "width": 0.062, "height": 0.033, "height_top": 0.033}
    R0 = _tilted_R(0.0)
    R0 = np.column_stack([R0[:, 0], -R0[:, 2], R0[:, 1]])
    f = dst.slot_fits(d, 0.062, 0.033)[0]
    pl = pp.slot_place(svc, "left", d, 0, f["alongs"], e, R0, 0.0, upright=True, below=0.09, margins=f["margins"])
    Rp = ps.keep_R(N, pl["hang_u"], pl["psis"][0][0])
    assert pl["release_risk"](Rp, 0) is None and pl["release_risk"](ps._rot_n(Rp[:, 2], np.radians(13.0)) @ Rp, 0) == "lean"
    # 排序：同一组方向、同样的倾角候选，类别由调用方给出的函数决定
    risk = lambda R: "lean" if np.degrees(np.arccos(np.clip(float(-(R @ pl["hang_u"]) @ N), -1, 1))) > 5.0 else None   # noqa: E731
    dirs = [(0.0, 0.0, "对齐", np.radians(15.0), 0.0, None, None, risk)]
    cands = ps.keep_cands(svc, "left", np.array([0.0, 0.0, 0.25]), pl["hang"], dirs, u=pl["hang_u"])
    kinds = [risk(R) for _, _, (_, R) in cands]
    plain = ps.keep_cands(svc, "left", np.array([0.0, 0.0, 0.25]), pl["hang"], [dirs[0][:7]], u=pl["hang_u"])
    assert None in kinds and "lean" in kinds and len(plain) == len(cands)
    assert max(i for i, k in enumerate(kinds) if k is None) < min(i for i, k in enumerate(kinds) if k == "lean")       # 回正的全部排在斜靠的之前
    assert all(("松开后斜靠" in c[1]) == (k == "lean") for c, k in zip(cands, kinds))
    by_pose = {np.round(c[2][1], 6).tobytes(): c[0] for c in plain}
    assert all(np.isclose(c[0] - by_pose[np.round(c[2][1], 6).tobytes()], ps.LEAN_BIAS if k == "lean" else 0.0) for c, k in zip(cands, kinds))
    fall = lambda R: "fall" if risk(R) == "lean" else None    # noqa: E731  同样的姿态改判为“倒平后占地超出开口”：不作为候选
    kept = ps.keep_cands(svc, "left", np.array([0.0, 0.0, 0.25]), pl["hang"], [dirs[0][:7] + (fall,)], u=pl["hang_u"])
    assert len(kept) == kinds.count(None) and all(risk(R) is None for _, _, (_, R) in kept)


# ---------------------------------------------------------------- 释放高度与松开宽度避开相邻放置位里的物体（2026-11-25）----
def _tray_front():
    """tray7 前排的三个格（模型坐标与尺寸同 dest_models/tray7.json）：0 号格（123 × 77.5 mm）左侧为 2 号格（壁厚 10.5 mm）、右侧为 1 号格（壁厚 3.5 mm）。
    本地模型沿用旧格号 0、1、2（本节各用例的说明同此），即用户编号（2026-12-01 16:03 起）的 1、2、5 号格。"""
    slots = [{"id": 0, "shape": "rect", "centre": [9.3, -69.0], "size": [123.0, 77.5], "angle_deg": 90.0, "rim": [85.1, 101.8], "floor": 3.8},
             {"id": 1, "shape": "rect", "centre": [90.3, -69.0], "size": [123.0, 77.5], "angle_deg": 90.0, "rim": [85.0, 101.8], "floor": 3.8},
             {"id": 2, "shape": "rect", "centre": [-83.7, -45.7], "size": [165.5, 87.5], "angle_deg": 90.0, "rim": [85.2, 107.9], "floor": 3.8}]
    return dst.from_model("tray", {"name": "t", "size": [267.0, 269.0, 119.9], "slots": slots}, np.zeros(3), np.array([1.0, 0.0, 0.0]), N)


def _open_along_x():
    R0 = _tilted_R(0.0)
    return np.column_stack([R0[:, 0], -R0[:, 2], R0[:, 1]])     # 夹爪竖直，开合方向沿 x（横跨物体的宽），物体长边沿 y


def test_release_height_rises_above_objects_registered_in_adjacent_slots():
    """B1：松开时张开的夹爪位于相邻放置位里已登记物体的范围上方、收窄松开宽度也避不开时，释放高度抬到高出该物体（slot_place 的 low /
    release_plan）。深蓝眼镜盒（闭环估计 9.9 × 5.8 cm）平放进 0 号格（宽 77.5 mm，沿口最高 10.18 cm），指尖高 11.2 cm；右侧 1 号格（壁厚
    3.5 mm）里的物体登记为 12.3 cm（障碍物高度上界 13.3 cm）：最窄的松开宽度（物体宽 + 2 × REL_OPEN_MIN = 6.8 cm）下手指仍在它的范围上方
    以下，抬高到指尖采样点的最低处高出障碍物高度上界 NEAR_MARGIN（与路径检查相同的判据）；物体多下落同样的距离，落定模型按抬高后的高度
    计算。没有相邻物体、或相邻物体低于指尖时不抬高；平放须抬高 REL_RAISE_MAX 以上、倾斜松开、立起件抬高后下端高出沿口 REL_DROP_RIM 以上的
    释放姿态不采用。"""
    svc = _fake_cal_svc()
    d = _tray_front()
    e = {"centre": np.zeros(3), "axis": np.array([0.0, 1.0, 0.0]), "length": 0.099, "width": 0.058, "height": 0.04, "height_top": 0.04}
    R0 = _open_along_x()
    f = next(x for x in dst.slot_fits(d, 0.099, 0.058) if x["id"] == 0)
    kw = dict(margins=f["margins"], release_w=0.058 + 2 * ps.OPEN_MARGIN + 0.01)
    s2 = next(s for s in d["slots"] if s["id"] == 2)
    s1 = next(s for s in d["slots"] if s["id"] == 1)
    case = dst.placed_obstacle("grey_case（已放入 tray）", s1, 0.123 + pp.TOP_MARGIN, N)
    plain = pp.slot_place(svc, "left", d, 0, f["alongs"], e, R0, 0.02, **kw)
    Rp = ps.keep_R(N, plain["hang_u"], plain["psis"][0][0])
    h0 = plain["low"](Rp)
    assert abs(h0 - (0.1018 + pp.REL_RIM)) < 1e-9 and plain["open_w"](Rp) == pytest.approx(0.098) and plain["release_risk"](Rp, 0) is None
    near = pp.slot_place(svc, "left", d, 0, f["alongs"], e, R0, 0.02, near=[case], **kw)
    lift, w_open, blocked = near["release_plan"](Rp)
    # 指尖采样点的最低处（TCP 高度 − FINGER_RV）高出 13.3 cm + NEAR_MARGIN
    assert not blocked and w_open == pytest.approx(0.098) and abs(h0 + lift - (0.133 + pp.NEAR_MARGIN + 0.005 + 0.001)) < 1e-6, (lift, w_open)
    assert near["low"](Rp) == pytest.approx(h0 + lift) and 0.02 < lift < pp.REL_RAISE_MAX
    # 路径检查的判据（motion._hits，端点附近的间距）在抬高后的释放位通过、抬高前不通过；检查的两指间距为松开宽度 − 1 cm（下探前的基本张开宽度）
    from motion import _hits, grip_points
    cal = SimpleNamespace(table_n={"left": N}, table_p={"left": np.zeros(3)}, tcp={"left": np.zeros(3)}, T_flange_cam={"left": np.eye(4)})
    s0 = next(s for s in d["slots"] if s["id"] == 0)
    for w_ in (0.088, 0.098):
        for h_, hit in ((h0, True), (h0 + lift, False)):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = Rp, np.array([s0["centre"][0], s0["centre"][1], h_])
            P, rad, rv = grip_points(cal, "left", pp.gg.T_to_pose(T), w_)
            got = _hits(cal, "left", P[:-1], rad[:-1], [case], pp.NEAR_MARGIN, rv=rv[:-1])
            assert (got is not None) == hit, (w_, h_, got)
    # 落定模型按抬高后的高度计算：下落距离增加抬高量
    assert near["settled"](Rp)["drop"] == pytest.approx(plain["settled"](Rp)["drop"] + lift) and near["settled"](Rp)["state"] == "upright"
    # 相邻物体登记得低（高度上界 10.9 cm）：只抬高约 0.8 cm；低于指尖 1 cm 以上的不抬高
    low_t = pp.slot_place(svc, "left", d, 0, f["alongs"], e, R0, 0.02, near=[dict(case, h_up=0.109)], **kw)
    assert 0.005 < low_t["release_plan"](Rp)[0] < 0.01
    assert pp.slot_place(svc, "left", d, 0, f["alongs"], e, R0, 0.02, near=[dict(case, h_up=0.095)], **kw)["release_plan"](Rp)[0] == 0.0
    # 抬高只用于松开后竖直落入的释放姿态：偏离竖直 15°（> settle.FREE_TILT）的姿态不抬高，不采用
    Rt = ps._rot_n(Rp[:, 2], np.radians(15.0)) @ Rp
    assert near["release_plan"](Rt)[2] and near["release_risk"](Rt, 0) == "near" and near["low"](Rt) == pytest.approx(plain["low"](Rt))
    # 立起放入的物体（灰色眼镜盒，悬挂 9 cm：下端在沿口最低处以下 2.8 cm）：抬高后下端不高出沿口最高处 REL_DROP_RIM，采用；插入不足
    # REL_RAISE_INSERT 时为“抬高后松开”（release_risk "drop"，只在落入轮出现）。2026-12-02 实机：左臂放 2 号格时本体在
    # 1 号格上方，原规则（抬高后仍须插入 3 cm）使 16 件可拖动完成的放置报“释放位不可达”
    e_up = {"centre": np.zeros(3), "axis": np.array([0.0, 1.0, 0.0]), "length": 0.161, "width": 0.062, "height": 0.033, "height_top": 0.033}
    f_up = next(x for x in dst.slot_fits(d, 0.062, 0.033) if x["id"] == 0)
    both = [dst.placed_obstacle("a（已放入 tray）", s2, 0.123 + pp.TOP_MARGIN, N), dst.placed_obstacle("b（已放入 tray）", s1, 0.123 + pp.TOP_MARGIN, N)]
    up = pp.slot_place(svc, "left", d, 0, f_up["alongs"], e_up, R0, 0.0, upright=True, below=0.09, margins=f_up["margins"], near=both)
    plans = [up["release_plan"](ps.keep_R(N, up["hang_u"], psi_)) for grp in up["psis"] for psi_ in grp]
    assert all(pl_[0] == 0.0 for pl_ in plans) and any(pl_[2] for pl_ in plans), plans
    # 落入轮（drop，2026-12-03）：原有族、扩展族都不通过后才试的同一组释放姿态，抬高至多 REL_RAISE_MAX_UPRIGHT、下端不高出沿口最高处
    # REL_DROP_RIM；原有族带 "drops"，落入轮自身不再扩展
    assert "drops" in up and "drops" not in pp.slot_place(svc, "left", d, 0, f_up["alongs"], e_up, R0, 0.0, upright=True, below=0.09,
                                                           margins=f_up["margins"])
    dn = pp.slot_place(svc, "left", d, 0, f_up["alongs"], e_up, R0, 0.0, upright=True, below=0.09, margins=f_up["margins"], near=both, drop=True)
    assert "落入" in dn["family_why"] and "drops" not in dn and "wide" not in dn
    Rs = [ps.keep_R(N, dn["hang_u"], psi_) for grp in dn["psis"] for psi_ in grp]
    plans = [dn["release_plan"](R_) for R_ in Rs]
    assert all(pl_[0] > 0.0 and not pl_[2] for pl_ in plans), plans
    s0_rim = float(s0["rim_h"])
    assert all(dn["low"](R_) - 0.09 <= s0_rim + pp.REL_DROP_RIM + 1e-6 for R_ in Rs)
    assert all(dn["release_risk"](R_, 0) == "drop" for R_ in Rs)
    # 相邻物体高到下端须高出沿口最高处 REL_DROP_RIM 以上（登记顶端 25 cm）：落入轮也不采用
    tall = [dict(o_, h_up=0.25) for o_ in both]
    dn_t = pp.slot_place(svc, "left", d, 0, f_up["alongs"], e_up, R0, 0.0, upright=True, below=0.09, margins=f_up["margins"], near=tall, drop=True)
    assert all(dn_t["release_plan"](R_)[2] for R_ in Rs)
    # 相邻的高物体（电视遥控器登记 23 cm）：抬高超过 REL_RAISE_MAX，这一释放姿态不采用，low 不变
    tv = dst.placed_obstacle("tv_remote（已放入 tray）", s1, 0.2295 + pp.TOP_MARGIN, N)
    tall = pp.slot_place(svc, "left", d, 0, f["alongs"], e, R0, 0.02, near=[tv], **kw)
    assert tall["release_plan"](Rp)[2] and tall["release_risk"](Rp, 0) == "near" and tall["low"](Rp) == pytest.approx(h0)
    assert ps.keep_cands(svc, "left", np.array([s0["centre"][0], s0["centre"][1], 0.3]), tall["hang"], ps.keep_dirs(tall, R0, N, 0.0), u=tall["hang_u"]) == []
    assert ps.keep_cands(svc, "left", np.array([s0["centre"][0], s0["centre"][1], 0.3]), near["hang"], ps.keep_dirs(near, R0, N, 0.0), u=near["hang_u"])


def test_release_width_narrows_to_keep_fingers_off_the_neighbouring_object():
    """B2：张开到松开宽度的手指位于相邻放置位里已登记物体的范围上方以下时，先收窄松开宽度：取夹爪不进入相邻物体范围的最大值（取整到
    mm，不小于“物体宽 + 2 × REL_OPEN_MIN”），释放高度不变；手指留在本放置位的开口与格壁上方。
      2026-11-25 实机的情形：深蓝眼镜盒（宽 5.8 cm）放进 0 号格（宽 77.5 mm），左侧 2 号格（壁厚 10.5 mm）里的纸巾包登记为 12.3 cm：
      松开宽度由 9.8 cm 收窄到 7.2 cm，不抬高（此前下放段因“夹爪（两指间距 8.9 cm）经过 tissue（手指）”不通过）；下放段的路径检查按收窄
      后的宽度通过。
      窄物体（宽 3.5 cm，松开宽度 7.5 cm），右侧 1 号格（壁厚 3.5 mm）里有登记为 13 cm 的物体：收窄到 5.8 cm，手指外侧面仍在本格的
      开口以内。指尖高于相邻物体时不收窄。
      相邻物体沿口以上伸出本格开口（"reach"）2.3 cm：收窄也避不开，改为抬高。"""
    svc = _fake_cal_svc()
    d = _tray_front()
    R0 = _open_along_x()
    s0 = next(s for s in d["slots"] if s["id"] == 0)
    s1 = next(s for s in d["slots"] if s["id"] == 1)
    s2 = next(s for s in d["slots"] if s["id"] == 2)
    blue = {"centre": np.zeros(3), "axis": np.array([0.0, 1.0, 0.0]), "length": 0.099, "width": 0.058, "height": 0.04, "height_top": 0.04}
    f = next(x for x in dst.slot_fits(d, 0.099, 0.058) if x["id"] == 0)
    tissue = dst.placed_obstacle("tissue（已放入 tray）", s2, 0.123 + pp.TOP_MARGIN, N)
    pl = pp.slot_place(svc, "left", d, 0, f["alongs"], blue, R0, 0.02, margins=f["margins"], release_w=0.098, near=[tissue])
    Rp = ps.keep_R(N, pl["hang_u"], pl["psis"][0][0])
    lift, w_open, blocked = pl["release_plan"](Rp)
    assert lift == 0.0 and not blocked and w_open == pytest.approx(0.072) and pl["low"](Rp) == pytest.approx(0.1018 + pp.REL_RIM), (lift, w_open)
    from motion import _hits, grip_points
    cal = SimpleNamespace(table_n={"left": N}, table_p={"left": np.zeros(3)}, tcp={"left": np.zeros(3)}, T_flange_cam={"left": np.eye(4)})
    for w_, hit in ((0.088, True), (min(0.088, w_open), False)):       # 下放段的两指间距：搬运段的宽度与规划的松开宽度中较小者
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rp, np.array([s0["centre"][0], s0["centre"][1], pl["low"](Rp)])
        P, rad, rv = grip_points(cal, "left", pp.gg.T_to_pose(T), w_)
        assert (_hits(cal, "left", P[:-1], rad[:-1], [tissue], pp.NEAR_MARGIN, rv=rv[:-1]) is not None) == hit, w_
    e = {"centre": np.zeros(3), "axis": np.array([0.0, 1.0, 0.0]), "length": 0.099, "width": 0.035, "height": 0.02, "height_top": 0.02}
    kw = dict(margins=next(x for x in dst.slot_fits(d, 0.099, 0.035) if x["id"] == 0)["margins"], release_w=0.035 + 2 * ps.OPEN_MARGIN + 0.01)
    case = dst.placed_obstacle("grey_case（已放入 tray）", s1, 0.13 + pp.TOP_MARGIN, N)
    pl = pp.slot_place(svc, "left", d, 0, ["axis"], e, R0, 0.01, near=[case], **kw)
    Rp = ps.keep_R(N, pl["hang_u"], pl["psis"][0][0])
    lift, w_open, blocked = pl["release_plan"](Rp)
    assert lift == 0.0 and not blocked and w_open == pytest.approx(0.058) and pl["open_w"](Rp) == pytest.approx(0.058), (lift, w_open)
    assert w_open + 2 * (0.007 + 0.001) <= 0.0775 + 1e-9 and w_open >= 0.035 + 2 * pp.REL_OPEN_MIN        # 手指外侧面在本格的开口以内
    assert pl["low"](Rp) == pytest.approx(0.1018 + pp.REL_RIM)
    # 指尖高于相邻物体：不收窄
    assert pp.slot_place(svc, "left", d, 0, ["axis"], e, R0, 0.01, near=[dict(case, h_up=0.09)], **kw)["open_w"](Rp) == pytest.approx(0.075)
    # 相邻物体的上端越过格壁伸到本格上方 2.3 cm（settle.choose 的 reach）：收窄也避不开，抬高到高出它
    over = dst.placed_obstacle("grey_case（已放入 tray）", s1, 0.13 + pp.TOP_MARGIN, N,
                               {"cx": 0.0, "cy": 0.0, "lx": 0.123, "ly": 0.0775, "over": 0.023, "reach": [0.0, 0.0, 0.023, 0.023]})
    assert over["width"] == 0.0775 and over["reach"]["width"] == pytest.approx(0.0775 + 0.046)
    lift2, w2, blocked2 = pp.slot_place(svc, "left", d, 0, ["axis"], e, R0, 0.01, near=[over], **kw)["release_plan"](Rp)
    assert not blocked2 and w2 == pytest.approx(0.075) and lift2 == pytest.approx(0.14 + pp.NEAR_MARGIN + 0.005 + 0.001 - (0.1018 + pp.REL_RIM))


def test_top_check_decision_follows_the_settle_candidates():
    """放入后图像核对的判定（pickplace.slot_top_decide）：只在与落定模型的某个候选状态相符时采用图像的结果。数据取 2026-11-25 晚三轮任务的
    slot_top_check 事件（原登记、沿口最低处、测得的伸出高度与重合度）与闭环估计的尺寸，格取 tray7 的 1 / 3 / 4 号格：
      细长遥控器（3 号格）17.1 cm、测得 +1.9 cm（0.48）→ "slid" 13.4 cm；灰色眼镜盒（1 号格）16.9 cm、测得 +2.0 cm（0.33）→ "slid" 12.3 cm；
      电视遥控器（4 号格）23.0 cm、测得 +3.4 cm（0.40）→ "kept"（比斜躺的下界 17.3 cm 低 3.8 cm：测量低估；重合度即使达到 TOP_IMG_SCORE，
      登记也不低于 17.3 cm）；纸巾包（平放，没有候选）9.9 cm、测得 +2.5 cm（0.76）→ "kept"（2026-12-01 起平放的物体不按测得的高度调低）。
    图像判为没有伸出：电视遥控器在 4 号格里不可能低到沿口（"impossible"，保持原登记）；161 mm 的灰色眼镜盒在 165.5 mm 长的 2 号格里
    可以平躺（"below_rim"，2026-11-24 任务 154013 的情形）；没有候选状态的物体照旧降到沿口。"""
    import settle as st

    slot1 = {"shape": "rect", "length": 0.123, "width": 0.0775, "rim_h": 0.1018, "rim_lo": 0.085, "floor_h": 0.0038, "rim_plane": (0.0944, 0.1326, -0.0005)}
    slot3 = {"shape": "rect", "length": 0.0815, "width": 0.0775, "rim_h": 0.1129, "rim_lo": 0.101, "floor_h": 0.0038, "rim_plane": (0.1083, 0.1337, 0.0007)}
    slot2 = {"shape": "rect", "length": 0.1655, "width": 0.0875, "rim_h": 0.1079, "rim_lo": 0.0852, "floor_h": 0.0038}
    views = ["head", "left_wrist", "right_wrist"]
    sf = lambda score, top: {"views": views, "score": score, "top": top}     # noqa: E731
    bar = [{"state": "leaning", "top": 0.1706}] + st.lying(slot3, 0.1534, (0.0382, 0.0055))
    d = pp.slot_top_decide(0.1706, 0.101, "yes", sf(0.482, 0.019), bar, upright=True)
    assert d["decided"] == "slid" and abs(d["top"] - 0.134) < 0.002 and abs(d["top_min"] - 0.125) < 0.002 and max(d["picked"]["reach"]) < 0.02, d
    case = [{"state": "upright", "top": 0.1686}] + st.lying(slot1, 0.1526, (0.0586, 0.0225))
    d = pp.slot_top_decide(0.1686, 0.085, "yes", sf(0.325, 0.020), case, upright=True)
    assert d["decided"] == "slid" and abs(d["top"] - 0.123) < 0.002 and sorted(d["picked"]["walls"]) == ["+x", "-x"], d
    tv = [{"state": "upright", "top": 0.2295}] + st.lying(slot3, 0.2109, (0.0521, 0.010))
    d = pp.slot_top_decide(0.2295, 0.101, "yes", sf(0.401, 0.034), tv, upright=True)
    assert d["decided"] == "kept" and d["top"] == 0.2295 and d["picked"] is None and abs(d["top_min"] - 0.173) < 0.002, d
    # 2026-12-02 10:59 电视遥控器立着放进 1 号格（落定模型直立，登记 22.6 cm），测得沿口以上 7.2 cm（重合度 0.42），四面格壁的斜躺都相符
    # （候选取当次 settled 事件）：分辨不出是否滑倒，保持原登记；此前判为 "slid"，占地向四周伸出 4.6~5.9 cm，挡住了相邻 5 号格的纸巾包
    tv1 = [{"state": "upright", "top": 0.22598},
           {"state": "slid", "wall": "+x", "rest": "rim", "top_lo": 0.14768, "top": 0.16771, "over": 0.04557},
           {"state": "slid", "wall": "-x", "rest": "rim", "top_lo": 0.13298, "top": 0.15472, "over": 0.05618},
           {"state": "slid", "wall": "+y", "rest": "rim", "top_lo": 0.1783, "top": 0.20051, "over": 0.05881},
           {"state": "slid", "wall": "-y", "rest": "rim", "top_lo": 0.17828, "top": 0.20051, "over": 0.05884}]
    d = pp.slot_top_decide(0.226, 0.088, "yes", sf(0.421, 0.072), tv1, upright=True)
    assert d["decided"] == "ambiguous" and d["top"] == 0.226 and sorted(d["picked"]["walls"]) == ["+x", "+y", "-x", "-y"], d
    d = pp.slot_top_decide(0.226, 0.088, "yes", sf(0.421, 0.072), [dict(tv1[0], state="leaning")] + tv1[1:], upright=True)
    assert d["decided"] == "slid", d                                        # 落定模型本就判为斜靠：照旧采用
    d = pp.slot_top_decide(0.2295, 0.101, "yes", sf(0.70, 0.034), tv, upright=True)        # 重合度高的低估测量：不低于几何上的最低顶端
    assert d["decided"] == "measured" and abs(d["top"] - d["top_min"]) < 1e-9 and d["top"] > 0.101 + 0.034 + pp.TOP_IMG_MARGIN
    d = pp.slot_top_decide(0.099, 0.085, "yes", sf(0.756, 0.025), None, upright=False)   # 纸巾包（平放）：不按测得的高度调低
    assert d["decided"] == "kept" and d["top"] == 0.099 and d["top_min"] is None
    # 2026-12-01 13:51 透明水瓶（平放进 5 号圆格，实际高约 21.5 cm）：登记 20.4 cm、测得沿口以上 3.2 cm（0.74）。此前降到 16.5 cm，
    # 左臂随后立起放入电视遥控器时手腕从它上方经过、下放途中受阻停下；现在保持原登记
    d = pp.slot_top_decide(0.204, 0.108, "yes", sf(0.74, 0.032), None, upright=False)
    assert d["decided"] == "kept" and d["top"] == 0.204, d
    assert pp.slot_top_decide(0.18, 0.101, "yes", sf(0.78, 0.014), None, upright=True)["top"] == pytest.approx(0.101 + 0.014 + pp.TOP_IMG_MARGIN)
    assert pp.slot_top_decide(0.18, 0.101, "yes", sf(0.52, 0.014), None, upright=True)["decided"] == "kept"
    # 图像判为没有伸出
    d = pp.slot_top_decide(0.2295, 0.101, "no", sf(0.5, -0.01), tv, upright=True)
    assert d["decided"] == "impossible" and d["top"] == 0.2295
    flat = [{"state": "upright", "top": 0.194}] + st.lying(slot2, 0.161, (0.062, 0.033))
    d = pp.slot_top_decide(0.194, 0.0852, "no", None, flat, upright=True)
    assert d["decided"] == "below_rim" and d["top"] == 0.0852
    assert pp.slot_top_decide(0.12, 0.085, "no", None, None, upright=False) == {"top": 0.085, "decided": "below_rim", "top_min": None, "picked": None}
    assert pp.slot_top_decide(0.2295, 0.101, "unknown", None, tv, upright=True)["decided"] == "kept"


def _tilt_R(deg: float) -> np.ndarray:
    """绕开合方向（x 轴，水平）倾斜 deg 的顶部下抓姿态：第 0 列接近方向（竖直时向下）、第 2 列开合方向。"""
    s, c = np.sin(np.radians(deg)), np.cos(np.radians(deg))
    return np.column_stack([[0.0, s, -c], [0.0, c, s], [1.0, 0.0, 0.0]])


def test_thin_object_is_not_grasped_with_raised_fingertips_when_the_estimate_is_too_thick():
    """2026-11-25 细长遥控器（厚 13 mm、边缘圆滑）三次没有夹到：闭环估计厚 1.4 ~ 2.8 cm，−10° ~ −30° 倾斜下抓时 TCP 离桌面 6.7 ~ 10 mm，
    按估计的厚度判断指尖重叠足够。tip_block 按模型高度范围的下限（0.8 cm）判断：倾斜下抓不通过，竖直下抓（指尖降到桌面）通过；
    厚的物体（浅蓝眼镜盒，模型 [3.5, 5] cm）倾斜 15° 照常通过。没有模型范围时只按估计判断（被移动、丢掉范围后的旧情形）。"""
    n = np.array([0.0, 0.0, 1.0])
    bar = {"height": 0.022, "height_top": 0.022}
    for deg in (-10.0, -15.0, -30.0):
        R = _tilt_R(deg)
        h_g = ps.grasp_height(bar, R, n)
        assert h_g > 0.006
        assert pp.tip_block(bar, (0.008, 0.02), R, n, h_g) is not None, deg
        assert pp.tip_block(bar, None, R, n, h_g) is None, deg
    R0 = _tilt_R(0.0)
    assert pp.tip_block(bar, (0.008, 0.02), R0, n, ps.grasp_height(bar, R0, n)) is None
    case = {"height": 0.042, "height_top": 0.042}
    R15 = _tilt_R(15.0)
    assert pp.tip_block(case, (0.035, 0.05), R15, n, ps.grasp_height(case, R15, n)) is None


def test_pushed_object_keeps_its_pose_but_a_toppled_one_does_not():
    """重新拍摄时被移动的物体：占地尺寸基本不变（被推动、转动）时保留模型的高度范围（pose_kept），倒下 / 立起时不保留；占地退化或缺失时不比较。"""
    bar = {"length": 0.149, "width": 0.026, "widened": False}
    assert pp.pose_kept(bar, {"length": 0.147, "width": 0.022, "widened": False})
    assert pp.pose_kept(bar, {"length": 0.026, "width": 0.152, "widened": False})              # 长短边次序不影响
    tissue = {"length": 0.145, "width": 0.044, "widened": False}
    assert not pp.pose_kept(tissue, {"length": 0.130, "width": 0.095, "widened": False})     # 立着 → 平躺
    bottle = {"length": 0.05, "width": 0.05, "widened": False}
    assert not pp.pose_kept(bottle, {"length": 0.18, "width": 0.06, "widened": False})      # 立着 → 倒下
    assert not pp.pose_kept(bar, dict(bar, widened=True)) and not pp.pose_kept(None, bar) and not pp.pose_kept(bar, None)


def test_head_footprint_is_not_replaced_by_a_degenerate_remeasurement(monkeypatch):
    """2026-11-25 透明水瓶：实测顶面 19.0 cm 高于 h0 17.2 cm，按实测高度重求的头部占地退化为 9.6 × 8.0 cm 的方块（原占地 4.9 × 4.0 cm），
    按圆形取直径后圆格放不进。重求的结果退化时不采用（返回 None，沿用原占地）；不退化时照常采用。"""
    t = {"head_mask": np.ones((4, 4), bool), "h0": 0.172, "fp": {"length": 0.049, "width": 0.040, "widened": False}}
    r = {"trusted": True, "estimate": {"height": 0.19, "height_top": 0.19}}
    svc = SimpleNamespace(calib=None)
    out = {"centre": [0.0, 0.0, 0.0], "length": 0.096, "width": 0.080, "axis": [1.0, 0.0, 0.0], "widened": True}
    monkeypatch.setattr(pp.hl, "footprint_from_mask", lambda cal, arm, mask, h: dict(out))
    assert pp.head_fp_measured(svc, "left", t, r) is None
    out.update(length=0.046, width=0.038, widened=False)
    got = pp.head_fp_measured(svc, "left", t, r)
    assert got is not None and abs(got["length"] - 0.046) < 1e-9 and abs(got["height"] - 0.19) < 1e-9


def test_upright_object_thicker_than_wide_opens_across_the_slot():
    """立起后厚大于宽的物体（2026-11-30 的纸巾包：宽 63、厚 91 mm）放进 tray7 格 2（165.5 × 87.5 mm）：选格（slot_fits）按占地中较大的一维
    沿格长边核对，释放时厚沿格长边、开合方向（对着物体的宽）沿格短边，并有释放姿态候选。此前开合方向一律沿格长边：厚落在格短边方向上
    放不进（每侧余量 −1.8 mm），没有任何候选，报为“释放位不可达”。宽不小于厚时（上一条测试的眼镜盒）开合方向仍沿格长边。"""
    svc = _fake_cal_svc()
    d = _tray_one({"id": 2, "shape": "rect", "centre": [0.0, 0.0], "size": [165.5, 87.5], "angle_deg": 0.0, "rim": [85.0, 101.8], "floor": 3.8})
    e = {"centre": np.zeros(3), "axis": np.array([0.0, 1.0, 0.0]), "length": 0.147, "width": 0.063, "height": 0.091, "height_top": 0.091}
    R0 = _tilted_R(0.0)
    R0 = np.column_stack([R0[:, 0], -R0[:, 2], R0[:, 1]])   # 开合方向沿 x（横跨物体的宽），物体长边沿 y
    f = dst.slot_fits(d, 0.063, 0.091)[0]
    assert f["alongs"][0] == "axis" and f["margins"][0] > 0.01
    pl = pp.slot_place(svc, "left", d, 0, f["alongs"], e, R0, 0.0, upright=True, below=0.079, margins=f["margins"])
    ax = np.asarray(d["slots"][0]["axis"], float)
    for psi in pl["psis"][0]:
        assert abs(np.array([np.cos(psi), np.sin(psi), 0.0]) @ ax) < 1e-6          # 开合方向沿格短边
    assert ps.keep_cands(svc, "left", np.array([0.0, 0.0, 0.3]), pl["hang"], ps.keep_dirs(pl, R0, N, 0.0), u=pl["hang_u"])


def test_fingertip_table_clearance_follows_object_thickness():
    """2026-12-01 15:43 实机：眼镜盒（厚 33 mm）与电视遥控器（厚 20 mm）的指尖降到标定桌面以上 2 mm，夹爪碰到桌面。
    按模型给的厚度下限抬高：眼镜盒 10 mm（上限）、电视遥控器 5 mm、细长遥控器（13 mm）仍为 2 mm；没有模型范围时不抬高；
    抬高后指尖与物体侧面的重叠仍满足 tip_overlap。"""
    V = _tilted_R(0.0)
    case = {"height": 0.035, "height_top": 0.0415, "thick_lo": 0.033}
    tv = {"height": 0.014, "height_top": 0.022, "thick_lo": 0.02}
    slim = {"height": 0.014, "height_top": 0.02, "thick_lo": 0.013}
    assert ps.grasp_height(case, V, N) == pytest.approx(ps.TABLE_CLEAR_MAX)
    assert ps.grasp_height(tv, V, N) == pytest.approx(0.005)
    assert ps.grasp_height(slim, V, N) == ps.GRASP_TABLE_CLEAR
    assert ps.grasp_height({"height": 0.035, "height_top": 0.0415}, V, N) == ps.GRASP_TABLE_CLEAR
    # 俯视精修过的估计顶面低于模型下限时按估计（较小者）：不在物体上方合拢；没有精修的估计不用来压低厚度
    # （2026-12-01 16:24 电视遥控器估计顶面 7.5 mm，真实厚 20 mm，指尖降到 2 mm 碰到桌面）
    assert ps.grasp_height(dict(case, height_top=0.016, refined=True), V, N) == ps.GRASP_TABLE_CLEAR
    assert ps.grasp_height(dict(tv, height_top=0.0075), V, N) == pytest.approx(0.005)
    # 规划一侧的目标描述带 vlm 而没有 thick_lo：同一结果
    assert ps.grasp_height({"height": 0.035, "height_top": 0.0415, "vlm": (0.033, 0.05)}, V, N) == pytest.approx(ps.TABLE_CLEAR_MAX)
    for r in (case, tv, slim):
        q = dict(r, vlm=(r["thick_lo"], r["thick_lo"] + 0.015))
        assert ps.tip_overlap(q, ps.grasp_height(q, V, N))[0]


def test_height_upper_is_capped_by_the_model_range_for_body_clearance():
    """2026-12-01 15:05 实机：眼镜盒（厚 3.3 cm，模型范围 [3, 5] cm）闭环估计不可信，顶面 4.0 cm、高度上界 9.75 cm，夹爪本体避让把指尖
    抬到 20 mm（h_top − GRIP_KEEP），抓取被拒绝。高度上界按模型上限截断后指尖回到按厚度取的高度；水瓶（模型上限高于估计上界）不受影响，
    影子检查测得的高度不截断。"""
    V = _tilted_R(0.0)
    case = {"height": 0.035, "height_top": 0.04, "height_upper": 0.0975}
    assert ps.grasp_height(case, V, N) == pytest.approx(0.04 - ps.GRIP_KEEP)                     # 没有模型范围：与此前相同
    got = ps.grasp_height(dict(case, thick_lo=0.03, vlm_hi=0.05), V, N)
    assert got == pytest.approx(ps.TABLE_CLEAR_MAX) and ps.tip_overlap(dict(case, vlm=(0.03, 0.05)), got)[0]
    bottle = {"height": 0.1575, "height_top": 0.1575, "height_upper": 0.1725, "top_meas": 0.18}
    R10 = _tilted_R(10.0)
    assert ps.grasp_height(dict(bottle, thick_lo=0.17, vlm_hi=0.24), R10, N) == pytest.approx(ps.grasp_height(bottle, R10, N))
    assert ps.grasp_height(dict(bottle, thick_lo=0.10, vlm_hi=0.12), R10, N) == pytest.approx(ps.grasp_height(bottle, R10, N))   # top_meas 不截断


def test_fingertips_stay_below_the_lowest_measured_top():
    """2026-12-01 16:26 实机：水瓶（高 17.7 cm）闭环估计顶面 21.0 cm、上界 22.5 cm，影子检查测得 17.8 cm，夹爪倾斜 10°；指尖按估计顶面
    留 GRIP_KEEP 停在 19.0 cm，在瓶盖上方合拢。现在按各顶面测量中最低者留 GRIP_KEEP：指尖不高于 15.8 cm。"""
    R10 = _tilted_R(10.0)
    bottle = {"height": 0.21, "height_top": 0.21, "height_upper": 0.225, "top_meas": 0.178, "thick_lo": 0.19, "vlm_hi": 0.24}
    h = ps.grasp_height(bottle, R10, N)
    assert h == pytest.approx(0.178 - ps.GRIP_KEEP), h


def test_tip_overlap_accepts_exactly_the_required_overlap():
    """2026-12-01 16:28 实机：眼镜盒厚 33.0 mm，倾角 ±30° 时指尖离桌面 16.5 mm，重叠 16.5 mm 恰等于所需的一半厚度，因浮点误差被拒（四个姿态）。"""
    r = {"height_top": 0.04, "vlm": (0.033, 0.05)}
    assert ps.tip_overlap(r, 0.033 - 0.0165)[0] and ps.tip_overlap(r, 0.0165)[0]
    assert not ps.tip_overlap(r, 0.0175)[0]


def test_tilted_grasp_of_a_low_object_is_not_lifted_by_an_overestimated_top():
    """2026-12-01 16:28 实机：托盘全空，眼镜盒（厚 3.3 cm，模型范围 [3.3, 5] cm）顶面估计 5.2 cm（未精修）。倾角 ±30° 的备选抓取姿态被
    本体避让抬到约 17 mm、重叠不足半厚而被拒，眼镜盒没有抓取。顶面估计按模型上限截断后指尖 15 mm，重叠 18 mm ≥ 16.5 mm。"""
    case = {"height": 0.052, "height_top": 0.052, "height_upper": 0.067, "thick_lo": 0.033, "vlm_hi": 0.05}
    for tilt in (30.0, -30.0):
        h = ps.grasp_height(case, _tilted_R(tilt), N)
        assert h == pytest.approx(0.015, abs=5e-4) and ps.tip_overlap(dict(case, vlm=(0.033, 0.05)), h)[0], (tilt, h)
    h_ref = ps.grasp_height(dict(case, refined=True), _tilted_R(30.0), N)          # 俯视精修过的估计不截断
    assert h_ref > 0.0165


def test_inside_limits_treats_a_reading_within_jitter_of_the_limit_as_on_the_limit():
    """2026-12-01 18:04 实机：右臂 j2 停在上限 1.7453 rad 以内不到 1e-4 rad，规划时的读数没有被夹回（此前只认距限位不足 1e-6 rad），
    move_path 下发前复查时的读数 1.7454 rad 超出限位，松开后退回释放位的直线运动被拒绝，夹爪留在格里。距限位不足 LIMIT_NEAR（0.1°）的读数
    现在按在限位上处理，夹回到限位以内 LIMIT_INSET；距限位 0.5° 的读数不改动。"""
    import motion as mo

    class _A:
        class backend:
            joint_limits = [(-1.7453, 1.7453)] * 7
    class _S:
        def arm(self, _):
            return _A
    q = np.zeros(7)
    q[1] = 1.7453 - 5e-5
    q_in, moved = mo.inside_limits(_S(), "right", q)
    assert moved and q_in[1] == pytest.approx(1.7453 - mo.LIMIT_INSET)
    q[1] = 1.7454
    assert mo.inside_limits(_S(), "right", q)[1]
    q[1] = 1.7453 - np.radians(0.5)
    assert not mo.inside_limits(_S(), "right", q)[1]


def test_fingertip_clearance_is_measured_from_where_the_arm_actually_touches_the_table(tmp_path):
    """2026-12-01 18:40 new_4090 实测（table_probe.py）：夹爪竖直下降，指尖在标定桌面以上 5 ~ 13 mm 处就压住了纸，偏差随伸出距离增大；
    此前按标定桌面留 2 / 5 / 10 mm 时三种物体都碰到桌面。标定文件旁的 .contact.json 给出接触平面，Calib.table_lift 为该处接触平面高出
    标定桌面的距离（超出实测范围的外推按 lift_range_mm 截断）；grasp_height 的指尖下限按它抬高，tip_overlap 按实际接触的桌面计算重叠。
    没有 .contact.json 时修正量为 0。"""
    import json as js
    import os
    import grasp_geom as gg
    src = os.environ.get("CALIB")
    if not src or not os.path.exists(src):
        pytest.skip("需要 CALIB 指向离线测试的标定文件")
    calib = tmp_path / ("c" + os.path.splitext(src)[1])
    calib.write_bytes(open(src, "rb").read())
    cal0 = gg.Calib(str(calib))
    p = np.array([-0.40, 0.05, 0.0])
    assert cal0.table_lift("right", p) == 0.0
    tp, tn = cal0.table_p["right"], cal0.table_n["right"]
    contact = {"arms": {"right": {"point": list(tp + 0.008 * tn), "normal": list(tn), "lift_range_mm": [3.0, 15.0]}}}
    (tmp_path / "c.contact.json").write_text(js.dumps(contact))
    cal = gg.Calib(str(calib))
    assert cal.table_lift("right", p) == pytest.approx(0.008, abs=1e-6)
    assert cal.table_lift("left", p) == 0.0
    contact["arms"]["right"]["point"] = list(tp + 0.030 * tn)                 # 超出实测范围：截断到 15 mm
    (tmp_path / "c.contact.json").write_text(js.dumps(contact))
    assert gg.Calib(str(calib)).table_lift("right", p) == pytest.approx(0.015, abs=1e-6)
    V = _tilted_R(0.0)
    for e, real_mm in (({"height": 0.013, "height_top": 0.019, "thick_lo": 0.013, "vlm_hi": 0.025}, 2.0),
                       ({"height": 0.02, "height_top": 0.0275, "thick_lo": 0.02, "vlm_hi": 0.035}, 5.0),
                       ({"height": 0.0365, "height_top": 0.0365, "thick_lo": 0.033, "vlm_hi": 0.05}, 10.0)):
        h = ps.grasp_height(dict(e, table_lift=0.011), V, N)
        assert h - 0.011 == pytest.approx(real_mm * 1e-3, abs=1e-6), (e, h)            # 实际离桌面的高度与此前按标定桌面的设定相同
        assert ps.tip_overlap(dict(e, vlm=(e["thick_lo"], e["vlm_hi"]), table_lift=0.011), h)[0]


def test_side_grasp_holds_the_upper_part_of_a_tall_object():
    """侧向抓取位在顶面以下 SIDE_TOP_KEEP（用户 2026-12-01：无论侧抓还是顶抓都应夹瓶子靠上的部分）。2026-12-01 20:17 实机：水瓶（高 17.7 cm，
    闭环估计顶面 17.5 cm，影子检查 17.2 cm）侧抓位按顶面 × 0.45 约 8 cm，放进 6 号圆格（沿口 10.8 ~ 12.0 cm）时夹爪须降到沿口以下，
    搬运路径不通过。现在为 12.2 cm。矮物体不低于原做法（顶面 × 0.45、4 cm），也不高于顶面以下 3 cm；明显低于模型高度下限的测得值不采用。"""
    bottle = {"height": 0.175, "height_top": 0.175, "top_meas": 0.172}
    assert ps.side_height(bottle) == pytest.approx(0.172 - ps.SIDE_TOP_KEEP)
    assert ps.side_height(dict(bottle, top_meas=None)) == pytest.approx(0.175 - ps.SIDE_TOP_KEEP)
    assert ps.side_height({"height": 0.07, "height_top": 0.07}) == pytest.approx(0.04)
    assert ps.side_height({"height": 0.10, "height_top": 0.10}) == pytest.approx(0.05)
    assert ps.side_height(dict(bottle, top_meas=0.02, thick_lo=0.17)) == pytest.approx(0.175 - ps.SIDE_TOP_KEEP)


def test_grasp_height_ignores_a_measured_top_far_below_the_model_range():
    """影子检查测得的高度低于模型高度下限 TOP_MEAS_TOL 以上时不用来压低抓取位。2026-12-01 20:17 实机：纸巾包（侧放，高 9.5 cm，模型 [9, 10] cm）
    测得 0.5 cm，抓取位压到桌面以上 1.3 cm，把纸巾包压扁（用户要求至少抬高 2 cm）；现在按估计顶面 10.1 cm 取 5.1 cm。
    测得值在模型范围附近时照常采用（水瓶 17.8 cm，见上方用例）。"""
    tissue = {"height": 0.10125, "height_top": 0.10125, "height_upper": 0.11625, "top_meas": 0.005, "thick_lo": 0.09, "vlm_hi": 0.10}
    h = ps.grasp_height(tissue, _tilted_R(0.0), N)
    assert h == pytest.approx(0.10125 - ps.GRASP_DEPTH) and h >= 0.0133 + 0.02, h
    bottle = {"height": 0.21, "height_top": 0.21, "height_upper": 0.225, "top_meas": 0.178, "thick_lo": 0.18, "vlm_hi": 0.24}
    assert ps.grasp_height(bottle, _tilted_R(0.0), N) <= 0.178 - ps.GRIP_KEEP + 1e-9


def _upright_pack(**kw):
    """2026-12-04 18:50 的纸巾包粗定位估计（软包立放，模型高度 9 ~ 10 cm，影子检查测得 8 cm）。"""
    return dict({"axis": np.array([1.0, 0.0, 0.0]), "length": 0.12, "width": 0.065, "height": 0.095, "height_top": 0.095,
                 "height_upper": 0.11, "vlm": (0.09, 0.10), "top_seen": 0.08, "soft": True}, **kw)


def test_raise_floors_only_lift_when_the_object_is_tall_enough_above_the_nominal_grasp():
    """相邻物体挡住时抬高抓取位的各级高度：纸巾包有余量（上限不超过测得顶面的 70%）；瓶子原抓取位已高于上限、矮物体与捏取不抬高。"""
    pack = _upright_pack()
    R = _tilted_R(0.0)
    base = ps.grasp_height(pack, R, N)
    floors = ps.raise_floors(pack, N)
    assert floors and floors == sorted(floors) and floors[0] == pytest.approx(base + ps.RAISE_STEP)
    assert floors[-1] == pytest.approx(0.08 * (1.0 - ps.RAISE_KEEP_FRAC))
    for h in floors:
        assert ps.grasp_height(dict(pack, grip_floor=h), R, N) == pytest.approx(h)
    bottle = {"axis": np.array([1.0, 0.0, 0.0]), "height": 0.177, "height_top": 0.177, "height_upper": 0.19, "vlm": (0.17, 0.19),
              "length": 0.065, "width": 0.065}
    remote = {"axis": np.array([1.0, 0.0, 0.0]), "height": 0.02, "height_top": 0.02, "length": 0.16, "width": 0.045}
    assert ps.raise_floors(bottle, N) == [] and ps.raise_floors(remote, N) == [] and ps.raise_floors(_upright_pack(pinch=True), N) == []


def test_grip_floor_never_lifts_the_fingertips_above_the_measured_top():
    h = ps.grasp_height(_upright_pack(grip_floor=0.30), _tilted_R(0.0), N)
    assert h == pytest.approx(0.08 - ps.GRIP_KEEP)


def test_head_footprint_far_to_the_side_of_the_servo_estimate_is_rejected():
    """2026-12-04 18:50 眼镜盒：头部占地中心偏到长边侧面 8.9 cm（落在桌布上）。只在闭环估计可信、长宽两端都被约束时判断；
    沿长边方向的偏离（闭环只看到物体的一部分）不判。"""
    e = {"centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.156, "width": 0.067}
    r = {"estimate": e, "trusted": True, "frames": 10}
    side = {"centre": [0.02, 0.089, 0.0], "length": 0.171, "width": 0.103}
    assert pp.head_fp_mismatch(r, side, N) == pytest.approx(0.089)
    assert pp.head_fp_mismatch(r, dict(side, centre=[0.089, 0.0, 0.0]), N) is None
    assert pp.head_fp_mismatch(r, dict(side, centre=[0.0, 0.03, 0.0]), N) is None
    assert pp.head_fp_mismatch(r, None, N) is None
    for bad in (dict(r, trusted=False), dict(r, frames=0), dict(r, estimate=dict(e, length_open=True)), dict(r, estimate=dict(e, width_open=True))):
        assert pp.head_fp_mismatch(bad, side, N) is None

