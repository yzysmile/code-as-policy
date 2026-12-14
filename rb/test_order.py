"""任务排序（order.py）的离线测试。托盘场景为合成的：tray7 放在两臂之间的正前方，两臂基座与托盘的相对位置见 BASES / TRAY。

    cd rb && LLM_GRASP_VCLOCK=cpu PYTHONPATH=../../robot_utils/src:. uv run --no-project --python 3.11 --with numpy --with pyyaml \
      --with opencv-python-headless --with pin --with scipy --with pytest python -m pytest test_order.py -q
"""

from __future__ import annotations

import time

import numpy as np
import pytest

import dest as dst
import dest_model
import order
from order import order_tasks


def T(pick, arm, blockers=()):
    return {"pick": pick, "arm": arm, "blockers": list(blockers)}


def names(tasks, r):
    return [tasks[i]["pick"] for i in r["order"]]


def test_keeps_model_order_when_nothing_requires_a_change():
    tasks = [T("a", "left"), T("b", "left"), T("c", "left")]
    r = order_tasks(tasks)
    assert names(tasks, r) == ["a", "b", "c"] and r["reordered"] == [] and r["skipped"] == []


def test_blocked_target_waits_for_its_neighbour():
    tasks = [T("wedged", "left", blockers=["neighbour", "not_a_task"]), T("neighbour", "left")]
    r = order_tasks(tasks)
    assert names(tasks, r) == ["neighbour", "wedged"]
    assert r["reordered"][0]["reason"] == "相邻物体需先搬走" or r["reordered"][1]["reason"] == "相邻物体需先搬走"


def test_same_arm_tasks_are_grouped():
    tasks = [T("a", "left"), T("b", "right"), T("c", "left"), T("d", "right")]
    r = order_tasks(tasks)
    assert names(tasks, r) == ["a", "c", "b", "d"]
    assert names(tasks, order_tasks(tasks, last_arm="right")) == ["b", "d", "a", "c"]


def test_unreachable_tasks_are_skipped_with_dependants():
    tasks = [T("bowl", None), T("cup", "left"), T("spoon", "left")]
    r = order_tasks(tasks, before=[["bowl", "cup"]])
    assert names(tasks, r) == ["spoon"]
    assert {s["task"] for s in r["skipped"]} == {0, 1}


def test_contradicting_hard_constraints_raise():
    tasks = [T("a", "left"), T("b", "left")]
    with pytest.raises(ValueError, match="互相矛盾"):
        order_tasks(tasks, before=[["a", "b"], ["b", "a"]])


def test_one_arm_finishes_before_switching_then_easy_first():
    """同一条臂的任务做完再换臂（2026-11-17 一次任务换臂 7 次）；臂内按难度分档（DIFF_TIE）从低到高。
    没有当前臂时从最容易的一项开始。"""
    tasks = [dict(T("hard", "left"), difficulty=0.9), dict(T("easy_r", "right"), difficulty=0.05),
             dict(T("easy_l", "left"), difficulty=0.1), dict(T("mid", "right"), difficulty=0.5)]
    r = order_tasks(tasks, last_arm="left")
    assert names(tasks, r) == ["easy_l", "hard", "easy_r", "mid"]
    assert {x["task"]: x["reason"] for x in r["reordered"]}[0] == "先易后难"
    assert names(tasks, order_tasks(tasks)) == ["easy_r", "mid", "easy_l", "hard"]


def test_tall_object_goes_before_its_neighbours():
    """周围的直立高物体先抓（after_tall，先后关系）：即使高物体更难、或在另一条臂上。"""
    tasks = [dict(T("tape", "right"), difficulty=0.5, after_tall=["bottle"]),
             dict(T("bottle", "right"), difficulty=1.3), dict(T("gum", "left"), difficulty=0.1)]
    r = order_tasks(tasks, last_arm="right")
    assert names(tasks, r) == ["bottle", "tape", "gum"]
    assert {x["task"]: x["reason"] for x in r["reordered"]}[0] == "周围的高物体先抓"


def test_before_still_beats_difficulty():
    tasks = [dict(T("hard", "left"), difficulty=0.9), dict(T("easy", "left"), difficulty=0.0)]
    assert names(tasks, order_tasks(tasks, before=[["hard", "easy"]])) == ["hard", "easy"]


def test_a_cycle_through_before_drops_the_soft_precedence_instead_of_raising():
    """before 与“阻挡物先抓”成环：放弃环中的阻挡物先后关系，不报错；只由 before 构成的环才报错（见上）。"""
    tasks = [T("a", "left", blockers=["b"]), T("b", "left")]
    assert names(tasks, order_tasks(tasks, before=[["a", "b"]])) == ["a", "b"]


# 合成的托盘场景：机器人在托盘的 −y 一侧（与 tray7 模型的约定相同），x 向右；两臂基座在 x = ∓0.2 m，托盘中心在正前方 0.45 m。
# 两臂基座系只相差平移。格号为用户的编号：7 后排；3 中间一列、4 其右；1 前排中间、2 其右；5 左侧大格、6 左后圆格
BASES = {"left": np.array([-0.2, 0.0, 0.0]), "right": np.array([0.2, 0.0, 0.0])}
TRAY = np.array([0.0, 0.45, 0.0])
MODEL = dest_model.load("tray7")
LONG = 0.15                                         # 立起插入的遥控器长 15 cm：放入后顶端约 15.4 cm，高出沿口
LOW = 0.045                                         # 平放的小盒子：顶端约 4.9 cm，低于沿口，不登记为障碍物


def tray_task(pick, arm, slot_id, at, top=None, upright=True, **kw):
    """放进合成托盘第 slot_id 号格的任务：at 为物体在桌面上的位置（世界系 x, y）；top 缺省时立起插入按 LONG、平放按 LOW。"""
    d = dst.from_model("tray", MODEL, TRAY - BASES[arm], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    s = d["slots"][slot_id - 1]
    top = s["floor_h"] + (LONG if upright else LOW) if top is None else top
    foot = np.array([at[0], at[1], 0.0]) - BASES[arm]
    return dict(T(pick, arm), place=order.place_geom(d, slot_id - 1, foot, top, upright, LONG, 0.0), **kw)


LEFT_TABLE, RIGHT_TABLE = (-0.30, 0.45), (0.30, 0.45)


def test_far_central_slot_goes_before_the_slot_in_front_of_it():
    """需求 1：先放离机器人远、在中间的格。3 号格在 1 号格正后方：先放 1 号，后放 3 号时立起插入的夹爪手指与本体朝基座伸出、正好在
    1 号格里高出沿口的遥控器上方；先放 3 号，后放 1 号时夹爪伸向前方，只有搬运走廊经过 3 号格（搬运高度抬高，代价小）。"""
    tasks = [tray_task("front", "right", 1, RIGHT_TABLE), tray_task("back", "right", 3, RIGHT_TABLE)]
    r = order_tasks(tasks)
    assert names(tasks, r) == ["back", "front"], r
    assert order.block_cost(tasks[0]["place"], tasks[1]["place"]) == 1.0
    assert order.block_cost(tasks[1]["place"], tasks[0]["place"]) < 0.5
    assert {x["task"]: x["reason"] for x in r["reordered"]}[0] == "减少托盘中的阻挡"
    assert r["cost"]["blocked"] == [{"first": 1, "then": 0, "cost": r["cost"]["total"]}] and r["cost"]["total"] < 0.5


def test_small_low_object_goes_before_a_tall_one_next_to_it():
    """需求 2：先放小物体。平放后不高出沿口的小盒子不登记为障碍物，不阻挡任何任务；先放立起的遥控器则抬高小盒子的搬运高度。"""
    tasks = [tray_task("remote", "left", 4, LEFT_TABLE), tray_task("box", "left", 3, LEFT_TABLE, upright=False)]
    r = order_tasks(tasks)
    assert names(tasks, r) == ["box", "remote"], r
    assert order.block_cost(tasks[1]["place"], tasks[0]["place"]) == 0.0
    assert order.block_cost(tasks[0]["place"], tasks[1]["place"]) > 0.0


def test_tall_object_blocking_others_on_the_table_goes_first_despite_the_tray_cost():
    """需求 3：桌面上的直立高物体挡住周围物体（after_tall）时先抓它，即使它先放入托盘会挡住后放的物体；没有 after_tall 时按代价。"""
    bottle = tray_task("bottle", "left", 1, LEFT_TABLE, top=0.19)
    case = tray_task("case", "left", 3, LEFT_TABLE)
    assert names([bottle, case], order_tasks([bottle, case])) == ["case", "bottle"]
    case_t = dict(case, after_tall=["bottle"])
    r = order_tasks([case_t, bottle])
    assert names([case_t, bottle], r) == ["bottle", "case"], r
    assert {x["task"]: x["reason"] for x in r["reordered"]}[0] == "周围的高物体先抓" and r["cost"]["total"] >= 1.0


def test_cross_side_placement_goes_first():
    """需求 4：物体放进与所用的臂相反一侧的格时先放。3 号（中间）与 4 号（右侧）两格各放一个立起的遥控器：
    左臂做时先放 4 号（夹爪本体朝左侧基座伸出，经过 3 号格）；右臂做时先放 3 号（夹爪本体朝右侧基座伸出，经过 4 号格）。"""
    left = [tray_task("mid", "left", 3, LEFT_TABLE), tray_task("right_slot", "left", 4, LEFT_TABLE)]
    assert names(left, order_tasks(left)) == ["right_slot", "mid"]
    right = [tray_task("right_slot", "right", 4, RIGHT_TABLE), tray_task("mid", "right", 3, RIGHT_TABLE)]
    assert names(right, order_tasks(right)) == ["mid", "right_slot"]


def test_arm_switch_is_traded_against_blocking():
    """需求 5：换臂与阻挡在同一个代价中比较。左臂刚做完一件；左臂还有前排 1 号格的遥控器与一件桌面上的普通物体，右臂有后排 3 号格的
    遥控器。按“同一条臂连续”先做完左臂再换臂只换一次，但 1 号格的遥控器挡住右臂在 3 号格的释放（代价 1）；多换一次臂（2 × SWITCH_COST
    < 1）让右臂先放 3 号格。换臂代价大于阻挡时按臂连续。"""
    tasks = [T("cup", "left"), tray_task("front", "left", 1, LEFT_TABLE), tray_task("back", "right", 3, RIGHT_TABLE)]
    r = order_tasks(tasks, last_arm="left")
    got = names(tasks, r)
    assert got.index("back") < got.index("front") and r["cost"]["switches"] == 2, r
    carry = order.block_cost(tasks[2]["place"], tasks[1]["place"])      # 3 号格的遥控器只抬高 1 号格的搬运高度
    assert r["cost"]["total"] == pytest.approx(2 * order.SWITCH_COST + carry, abs=1e-3) and carry < 0.5
    old = order.SWITCH_COST
    try:
        order.SWITCH_COST = 0.9                     # 多换一次臂（0.9）比阻挡与搬运抬高之差（1 − carry）贵
        got = names(tasks, order_tasks(tasks, last_arm="left"))
        assert got[-1] == "back", got
    finally:
        order.SWITCH_COST = old


def test_before_beats_blocking_cost():
    """模型声明的 before 是硬约束：即使先放前排会挡住后排，也按 before。"""
    tasks = [tray_task("front", "right", 1, RIGHT_TABLE), tray_task("back", "right", 3, RIGHT_TABLE)]
    r = order_tasks(tasks, before=[["front", "back"]])
    assert names(tasks, r) == ["front", "back"] and r["reordered"] == [] and r["cost"]["total"] == 1.0


def test_whole_tray_is_ordered_within_50_ms():
    """8 件（tray7 的 7 个格各一件 + 一件放到别处）、两条臂：精确求解在 50 ms 以内，结果满足先后关系且总代价不高于模型顺序。"""
    tasks = [tray_task("r1", "right", 1, RIGHT_TABLE), tray_task("r2", "right", 2, RIGHT_TABLE), tray_task("l3", "left", 3, LEFT_TABLE),
             tray_task("r4", "right", 4, RIGHT_TABLE), tray_task("l5", "left", 5, LEFT_TABLE, upright=False, top=0.10),
             tray_task("l6", "left", 6, LEFT_TABLE, upright=False, top=0.19), tray_task("r7", "right", 7, RIGHT_TABLE, top=0.13),
             dict(T("cup", "left"), blockers=["l6"])]
    t0 = time.perf_counter()
    r = order_tasks(tasks, before=[["r2", "r4"]])
    dt = time.perf_counter() - t0
    got = names(tasks, r)
    assert dt < 0.05, dt
    assert sorted(got) == sorted(x["pick"] for x in tasks) and got.index("r2") < got.index("r4") and got.index("l6") < got.index("cup")
    model = order_tasks(tasks, before=[[tasks[i]["pick"], tasks[i + 1]["pick"]] for i in range(len(tasks) - 1)])
    assert names(tasks, model) == [x["pick"] for x in tasks] and r["cost"]["total"] <= model["cost"]["total"]


def test_many_tasks_fall_back_to_greedy_and_keep_constraints():
    """超过 DP_MAX 件时逐步贪心，仍满足先后关系、每件恰好一次。"""
    tasks = [tray_task(f"s{k}", "left" if k % 2 else "right", k, LEFT_TABLE if k % 2 else RIGHT_TABLE) for k in range(1, 8)]
    tasks += [T(f"x{k}", "left" if k % 2 else "right") for k in range(order.DP_MAX - 6)]
    r = order_tasks(tasks, before=[["x1", "s2"]])
    got = names(tasks, r)
    assert len(tasks) > order.DP_MAX and sorted(got) == sorted(x["pick"] for x in tasks) and got.index("x1") < got.index("s2")


def test_release_constants_match_the_executor():
    """order.py 的释放高度近似使用的常数与执行器相同（pickplace 不能被 order.py 导入）。"""
    import pickplace
    assert (order.REL_RIM, order.UPRIGHT_MARGIN) == (pickplace.REL_RIM, pickplace.UPRIGHT_MARGIN)
