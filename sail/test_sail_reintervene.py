"""SAILOR 实验文档 a/b/c/d 的 Agent 重新介入、完整失败上下文与直控工具反馈（2026-11-30）。
离线：FakeTransport / FakeAgent 不连接机器人与网络。"""

from __future__ import annotations

import json

import sail
from test_sail import PLAN, FakeAgent, FakeTransport, action, failure, rejected, result


def _payload(agent, k):
    """第 k 次 Agent 调用的 JSON 负载（user 消息中的第一段文本，去掉开头的说明行）。"""
    text = agent.messages[k][1]["content"][0]["text"]
    return json.loads(text.split("\n", 1)[1])


def test_c_invalid_replan_fields_are_fed_back_and_agent_reintervenes(tmp_path):
    transport = FakeTransport([result(failed=[failure()]), result(completed=["block"])])
    agent = FakeAgent([action("replan", object={"grasp_hint": "side"}), action("replan", task={"slot": 3})])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", max_calls_per_item=2, agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["completed"] == ["block"] and out["agent_calls"] == {"block": 2}
    second = _payload(agent, 1)
    assert second["failure"]["type"] == "agent_action_invalid"
    assert second["previous_attempts"][0]["action"] == "replan" and "grasp_hint" in second["previous_attempts"][0]["error"]
    assert "grasp_part" in second["action_fields"]["replan.object"]
    events = [json.loads(line)["event"] for line in runner.log_path.read_text(encoding="utf-8").splitlines()]
    assert "recovery_reintervene" in events


def test_b_agent_intervenes_once_per_object_even_after_an_invalid_action(tmp_path):
    """条件 b：每件物体只介入一次（B_CALLS_PER_ITEM）。动作无效时也不再询问，该件即为失败。"""
    transport = FakeTransport([result(failed=[failure(trigger="first_typed_failure")], recovery_mode="immediate")])
    agent = FakeAgent([action("teleport"), action("give_up", reason="no")])
    runner = sail.LegacyRunner(PLAN, "b", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["failed"] == ["block"] and out["agent_calls"] == {"block": 1} and len(agent.messages) == 1
    assert _payload(agent, 0)["agent_call_budget"]["max"] == 1


def test_agent_message_lists_container_slots(tmp_path):
    transport = FakeTransport([result(failed=[failure()])])
    agent = FakeAgent([action("give_up", reason="x")])
    sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    slots = _payload(agent, 0)["containers"]["tray"]["slots"]
    assert {s["id"] for s in slots} == set(range(1, 8))               # 用户的编号（2026-12-01 16:03 起）
    assert next(s for s in slots if s["id"] == 6)["shape"] == "round"


def test_failure_history_keeps_internal_attempts_and_agent_actions(tmp_path):
    first = dict(failure(), details={"internal_attempts": [{"arm": "left", "failure_type": "missed_grasp"}],
                                     "takes": [{"arm": "left", "grasped": False}]})
    transport = FakeTransport([result(failed=[first]), result(failed=[failure(kind="missed_grasp")])])
    agent = FakeAgent([action("change_slot", slot=1), action("give_up", reason="x")])
    sail.LegacyRunner(PLAN, "c", agent_scope="item", max_calls_per_item=2, agent=agent, transport=transport, out=tmp_path, execute=True).run()
    history = _payload(agent, 1)["failure_history"]
    assert [h["source"] for h in history] == ["code", "agent", "code"]
    assert history[0]["details"]["internal_attempts"][0]["failure_type"] == "missed_grasp"
    assert history[0]["details"]["takes"] == [{"arm": "left", "grasped": False}]
    assert history[1]["action"] == "change_slot" and history[1]["ok"] is False
    assert history[2]["failure_type"] == "missed_grasp" and history[2]["execution_id"] == "exec_0002"


class ErrorOnFirstMove(FakeTransport):
    def __init__(self, msg):
        super().__init__()
        self.msg = msg
        self.raised = False

    def __call__(self, req):
        if req["cmd"] in ("move_rel", "ru_move_p") and not self.raised:
            self.calls.append(dict(req))
            self.raised = True
            raise sail.SailError(self.msg)
        return super().__call__(req)


def test_condition_a_tool_error_is_fed_back_and_direct_control_continues(tmp_path):
    transport = ErrorOnFirstMove("move_rel 失败：ValueError: TCP 高度 0.5268 m 超出 [-0.001, 0.5]")
    agent = FakeAgent([action("move_p", arm="left", pose=[-0.4, 0, 0.6, 0, 1.5, 0]), action("move_p", arm="left", pose=[-0.4, 0, 0.3, 0, 1.5, 0]),
                       action("done", reason="ok")])
    out = sail.LegacyRunner(PLAN, "a", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    assert out["direct"]["ok"] is True and out["agent_calls"] == {"direct": 3}
    recent = json.loads(agent.messages[1][1]["content"][0]["text"])["recent_steps"]
    assert recent[0]["ok"] is False and "TCP 高度" in recent[0]["error"]


def test_condition_a_estop_error_stops_direct_control(tmp_path):
    transport = ErrorOnFirstMove("move_rel 失败：EmergencyStoppedError: [left] 急停状态")
    agent = FakeAgent([action("move_p", arm="left", pose=[-0.4, 0, 0.3, 0, 1.5, 0])])
    out = sail.LegacyRunner(PLAN, "a", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    assert out["direct"]["ok"] is False and out["direct"]["safety"] is True and out["agent_calls"] == {"direct": 1}


def test_condition_a_runs_without_initial_plan(tmp_path):
    transport = FakeTransport()
    agent = FakeAgent([action("done", reason="desk tidy")])
    out = sail.LegacyRunner({"instruction": "整理桌面"}, "a", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    assert out["direct"]["ok"] is True and out["completed"] == [] and out["failed"] == []
    assert not [c for c in transport.calls if c["cmd"] == "do"]


# ---------------- 实验一：Agent 的恢复动作不能选 VLA 技能 ----------------
def test_operation_skill_is_invalid_and_hidden_when_vla_is_not_allowed(tmp_path):
    transport = FakeTransport([result(failed=[failure()])])
    agent = FakeAgent([action("operation_skill", skill="tissue"), action("give_up", reason="x")])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", max_calls_per_item=2, agent=agent, transport=transport, out=tmp_path, execute=True, allow_vla=False)
    out = runner.run()
    assert out["failed"] == ["block"] and out["agent_calls"] == {"block": 2}
    assert len([c for c in transport.calls if c["cmd"] == "do"]) == 1          # VLA 技能没有下发
    first, second = _payload(agent, 0), _payload(agent, 1)
    assert "operation_skill" not in first["action_menu"] and "vla" not in first["skill_cards"]
    assert second["failure"]["type"] == "agent_action_invalid" and "VLA" in second["failure"]["error"]


def test_replan_vla_is_invalid_when_vla_is_not_allowed(tmp_path):
    transport = FakeTransport([result(failed=[failure()])])
    agent = FakeAgent([action("replan", task={"vla": "tissue"}), action("give_up", reason="x")])
    out = sail.LegacyRunner(PLAN, "c", agent_scope="item", max_calls_per_item=2, agent=agent, transport=transport, out=tmp_path, execute=True, allow_vla=False).run()
    assert out["failed"] == ["block"] and len([c for c in transport.calls if c["cmd"] == "do"]) == 1
    assert _payload(agent, 1)["failure"]["type"] == "agent_action_invalid"


def test_operation_skill_stays_available_by_default(tmp_path):
    transport = FakeTransport([result(failed=[failure()])])
    agent = FakeAgent([action("give_up", reason="x")])
    sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    first = _payload(agent, 0)
    assert "operation_skill" in first["action_menu"] and "vla" in first["skill_cards"]


# ---------------- 重新定位的坐标给 Agent，replan 的 point 为 0–1000（自 test_grasp_recovery_fixes.py 迁入） ----------------
def test_relocated_point_reaches_agent_and_replan_point_is_converted(tmp_path):
    r1 = result(failed=[failure(kind="missed_grasp")], relocated={"block": [200.0, 300.0]})
    transport = FakeTransport([r1, result(completed=["block"])])
    agent = FakeAgent([action("replan", object={"point": [500, 500]})])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True)
    assert runner.run()["completed"] == ["block"]
    p0 = _payload(agent, 0)
    assert p0["current_object"]["point"] == [156, 312]       # 像素 [200, 300] → 0–1000
    assert "replan.object" in p0["action_field_guide"] and "approach" in p0["action_field_guide"]["replan.object"]
    retry = [c for c in transport.calls if c["cmd"] == "do"][1]
    block = next(o for o in retry["plan"]["objects"] if o["name"] == "block")
    assert block["point"] == [640, 480]                      # Agent 的 0–1000 坐标换算回像素


def test_out_of_range_replan_point_is_fed_back_as_invalid(tmp_path):
    transport = FakeTransport([result(failed=[failure()])])
    agent = FakeAgent([action("replan", object={"point": [1280, 960]}), action("give_up", reason="x")])
    out = sail.LegacyRunner(PLAN, "c", agent_scope="item", max_calls_per_item=2, agent=agent, transport=transport, out=tmp_path, execute=True).run()
    assert out["agent_calls"] == {"block": 2} and _payload(agent, 1)["failure"]["type"] == "agent_action_invalid"


# ---------------- 执行前被拒绝：rb_server 自带的带类型失败（signals.rejected） ----------------
RESOLVE_ERR = "block：头部图像 s009 的 point [282, 636] 处没有分割到物体"


def test_rb_rejected_failure_format_is_what_sail_consumes():
    f = rejected("resolve", [RESOLVE_ERR])["failed"][0]
    assert {k: f[k] for k in ("name", "arm", "kind", "cls", "failure_type", "type_source", "terminal", "trigger")} == {
        "name": "block", "arm": None, "kind": "plan", "cls": "terminal", "failure_type": "resolve_rejected",
        "type_source": "explicit", "terminal": True, "trigger": "rejected"}
    assert f["details"]["stage"] == "resolve" and f["details"]["errors"] == [RESOLVE_ERR]


def test_resolve_rejection_on_retry_reaches_agent_as_typed_failure(tmp_path):
    transport = FakeTransport([result(failed=[failure()]), rejected("resolve", [RESOLVE_ERR])])
    agent = FakeAgent([action("change_slot", slot=1), action("give_up", reason="x")])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", max_calls_per_item=2, agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["failed"] == ["block"]
    second = _payload(agent, 1)
    assert second["failure"]["type"] == "resolve_rejected" and second["failure"]["trigger"] == "rejected"
    assert "没有分割到物体" in second["failure"]["error"]
    codes = [h for h in second["failure_history"] if h["source"] == "code"]
    assert codes[-1]["failure_type"] == "resolve_rejected" and codes[-1]["trigger"] == "rejected"


def test_initial_rb_rejection_enters_failure_history_and_triggers_agent(tmp_path):
    # 第一次 do 即被 rb_server 拒绝（resolve，机械臂没有运动）：返回值自带的 failed 原样进入失败历史，并触发 Agent 介入
    transport = FakeTransport([rejected("resolve", [RESOLVE_ERR]), result(completed=["block"])])
    agent = FakeAgent([action("replan", object={"point": [300, 650]})])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["completed"] == ["block"] and out["agent_calls"] == {"block": 1}
    first = _payload(agent, 0)
    assert first["failure"]["type"] == "resolve_rejected" and first["failure"]["trigger"] == "rejected"
    assert first["failure"]["details"]["stage"] == "resolve"
    assert first["failure_history"] == [{
        "source": "code", "execution_id": "exec_0001", "recovery_mode": "internal", "tasks": ["block"], "arm": None,
        "failure_type": "resolve_rejected", "trigger": "rejected", "error": RESOLVE_ERR,
        "details": {"stage": "resolve", "errors": [RESOLVE_ERR]}}]
    events = [json.loads(line) for line in runner.log_path.read_text(encoding="utf-8").splitlines()]
    code_result = next(e for e in events if e["event"] == "code_result")
    assert code_result["accepted"] is False and code_result["failed"][0]["failure_type"] == "resolve_rejected"


def test_precheck_rejection_keeps_rb_type_over_skipped(tmp_path):
    # precheck 被拒绝时 skipped 与 failed 列出同一物体：以 rb 的 precheck_rejected 为准，调度器不按 skipped 另行归类
    err = "block：两条臂都够不到（工作空间之外）（{'left': '工作空间之外'}）"
    res = rejected("precheck", [err], skipped=[{"name": "block", "reason": "工作空间之外", "arms": {"left": "工作空间之外"}}])
    transport = FakeTransport([res])
    agent = FakeAgent([action("give_up", reason="x")])
    out = sail.LegacyRunner(PLAN, "b", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    assert out["failed"] == ["block"]
    assert _payload(agent, 0)["failure"]["type"] == "precheck_rejected"


def test_rejection_without_failed_is_not_synthesized_by_sail(tmp_path):
    # rb_server 的拒绝自带 failed；调度器不再为缺少 failed 的拒绝合成 <stage>_rejected（不留兼容分支）
    transport = FakeTransport([{"accepted": False, "stage": "resolve", "errors": [RESOLVE_ERR], "recovery_mode": "internal"}])
    agent = FakeAgent([])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["agent_calls"] == {} and out["remaining"] == ["block"] and runner.failure_history == {}


def _do_plans(transport):
    return [c["plan"] for c in transport.calls if c["cmd"] == "do"]


def test_pinch_is_dropped_for_a_grippable_object_after_a_placement_failure(tmp_path):
    """2026-12-02 10:59：纸巾包（13.9 × 6.4 cm，整体夹得住）放置规划失败，Agent 把长边当成宽、改为捏取 4 cm，只捏住塑料膜、搬运中滑脱。
    Agent 消息的 current_object 带 gripper_fit（短边、能否整体夹住）；失败与夹持无关时 replan 中的捏取被去掉（pinch_dropped），其余修改照常执行。"""
    first = dict(failure(kind="transfer_path_infeasible", trigger="first_typed_failure"))
    r1 = result(failed=[first], recovery_mode="immediate", slots={"block": {"id": 5, "size_cm": [13.9, 6.4]}})
    transport = FakeTransport([r1, result(completed=["block"])])
    agent = FakeAgent([action("replan", object={"grasp": "pinch", "pinch_width_cm": 4.0, "pinch_depth_cm": 1.0, "force_n": 3})])
    runner = sail.LegacyRunner(PLAN, "b", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["completed"] == ["block"]
    fit = _payload(agent, 0)["current_object"]["gripper_fit"]
    assert fit["footprint_cm"] == [13.9, 6.4] and fit["fits_whole"] and fit["max_open_cm"] == sail.GRIP_MAX_OPEN_CM
    retry = next(o for o in _do_plans(transport)[-1]["objects"] if o["name"] == "block")
    assert "grasp" not in retry and "pinch_width_cm" not in retry and retry["force_n"] == 3
    events = [json.loads(line) for line in runner.log_path.read_text(encoding="utf-8").splitlines()]
    assert any(e["event"] == "pinch_dropped" and e["failure_type"] == "transfer_path_infeasible" for e in events)


def test_pinch_is_kept_after_a_missed_grasp_or_for_an_object_wider_than_the_gripper(tmp_path):
    """没夹到（missed_grasp）后改为捏取照常执行；短边放不进夹爪（短边 + 两侧余量超过最大张开）的物体也照常执行。"""
    for kind, size in (("missed_grasp", [13.9, 6.4]), ("transfer_path_infeasible", [20.0, 8.0])):
        out_dir = tmp_path / kind
        r1 = result(failed=[failure(kind=kind, trigger="first_typed_failure")], recovery_mode="immediate", slots={"block": {"size_cm": size}})
        transport = FakeTransport([r1, result(completed=["block"])])
        agent = FakeAgent([action("replan", object={"grasp": "pinch", "pinch_width_cm": 4.0})])
        sail.LegacyRunner(PLAN, "b", agent=agent, transport=transport, out=out_dir, execute=True).run()
        retry = next(o for o in _do_plans(transport)[-1]["objects"] if o["name"] == "block")
        assert retry.get("grasp") == "pinch" and retry.get("pinch_width_cm") == 4.0, (kind, size)
