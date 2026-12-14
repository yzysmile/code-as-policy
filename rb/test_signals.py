"""signals.py 的单元测试（不需要机械臂；只依赖标准库）。"""

import pytest

import signals as sig


def test_policy_modes():
    p, q = sig.RecoveryPolicy.of("internal"), sig.RecoveryPolicy.of("immediate")
    assert all(v for k, v in p.to_dict().items() if k != "mode") and not p.stop_on_first_failure
    assert not any(v for k, v in q.to_dict().items() if k != "mode") and q.stop_on_first_failure
    o = sig.RecoveryPolicy.of("once")                      # 条件 d：当场恢复一次，规划层回退照常，不排队、不延后
    assert o.recover_once and not o.stop_on_first_failure and not p.recover_once and not q.recover_once
    assert (o.retry_now, o.retry_later, o.reorder, o.short_first_budget) == (False, False, False, False)
    assert o.replan_from_home and o.grasp_mode_switch
    assert "internal_recovery_once_failed" in sig.TRIGGERS and "once" in sig.MODES
    with pytest.raises(ValueError):
        sig.RecoveryPolicy.of("sometimes")
    assert sig.policy_of(object()).mode == "internal"


def test_explicit_tag_wins_over_text_and_survives_wrapping():
    inner = sig.tag(RuntimeError("搬运路径：与 bottle 干涉"), "no_free_placement_slot", container="tray", free_slots=[1, 2])
    try:
        try:
            raise inner
        except RuntimeError as e:
            raise ValueError("外层：接近超时") from e
    except ValueError as outer:
        assert sig.classify(str(outer), "plan", outer) == ("no_free_placement_slot", "explicit")
        assert sig.details_of(outer) == {"container": "tray", "free_slots": [1, 2]}
    with pytest.raises(ValueError):
        sig.tag(RuntimeError("x"), "not_a_type")


@pytest.mark.parametrize("msg,kind,expect", [
    ("没有夹到（夹持力 0.10 N，两指间距 50 mm）", "miss", ("missed_grasp", "kind")),
    ("PlanError: [left] tray 中没有放得进的空放置位：物体占地 13.0 × 9.5 cm", "plan", ("no_free_placement_slot", "text")),
    ("PlanError: [right] 超出规划时间预算（每件 15 s，已用 15 s）：搬运路径不通过", "plan", ("planning_budget_exhausted", "text")),
    ("PlanError: 目标在开合方向上的夹持宽度 9.8 cm 放不进夹爪（张开宽度 9.0 cm）", "plan", ("gripper_width_overflow", "text")),
    ("PlanError: [left] 搬运失败，物体已放回原处并松开：PathError: 关节 4 超限", "plan", ("post_grasp_transfer_failed", "text")),
    ("PlanError: [left] 抓取段不通过，不改试其他放置位：下探与桌面干涉；未抓取", "plan", ("grasp_segment_infeasible", "text")),
    ("PlanError: [left] 搬运路径：抬起位无逆解；未抓取，机械臂停在预抓取位", "plan", ("transfer_path_infeasible", "text")),
    ("PathError: 接近路径经过 slim_remote", "plan", ("approach_path_infeasible", "text")),
    ("KeyError: 'q'", "other", ("unknown", "none")),
])
def test_classify_fallbacks(msg, kind, expect):
    assert sig.classify(msg, kind) == expect


def test_failure_and_terminal_records():
    class InitError(RuntimeError):
        pass

    f = sig.failure("cup", "left", "InitError: 掩码为空", "other", InitError("掩码为空"), deferred=False)
    assert (f["failure_type"], f["type_source"], f["cls"], f["terminal"]) == ("tracking_init_failed", "class", "intermediate", False)
    t = sig.terminal(f)
    assert t["terminal"] and t["cls"] == "terminal" and t["trigger"] == "internal_recovery_exhausted" and not f["terminal"]
    assert t["event_id"] == f["event_id"]
    legacy = sig.terminal({"name": "x", "arm": None, "error": "放入后的检查：物体不在格内", "kind": "unverified"}, "unverified")
    # 放入后的检查不通过：2026-12-01 起类型为 placement_unverified（kind 判断），此前按文本归为 unknown
    assert legacy["failure_type"] == "placement_unverified" and legacy["trigger"] == "unverified" and legacy["event_id"]


def test_unverified_placement_has_its_own_type():
    """放入后的检查不通过（kind = unverified）：类型 placement_unverified，不按文本归类（此前归为 unknown）。"""
    e = sig.terminal({"name": "a", "arm": "left", "error": "放入后的检查：格内没有新增物体", "kind": "unverified"}, "unverified")
    assert (e["failure_type"], e["type_source"], e["trigger"]) == ("placement_unverified", "kind", "unverified")


def test_rejection_before_motion_names_the_objects_in_the_errors():
    plan = {"tasks": [{"pick": "a", "place_in": "tray"}, {"pick": "b", "place_in": "tray"}]}
    fs = sig.rejected(plan, "resolve", ["b：头部图像 s009 的 point [282, 636] 处没有分割到物体"])
    assert [(f["name"], f["failure_type"], f["trigger"], f["cls"]) for f in fs] == [("b", "resolve_rejected", "rejected", "terminal")]
    assert fs[0]["details"] == {"stage": "resolve", "errors": ["b：头部图像 s009 的 point [282, 636] 处没有分割到物体"]}
    assert [f["name"] for f in sig.rejected(plan, "capability", ["plan 中的 place_on 尚未实现"])] == ["a", "b"]   # 没有点名：全部任务物体
    assert [f["name"] for f in sig.rejected({"tasks": "bad"}, "format", [])] == [None]                         # 读不出任务物体
    with pytest.raises(ValueError):
        sig.rejected(plan, "motion", ["x"])
