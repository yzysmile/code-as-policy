"""SAIL 调度的离线测试；FakeTransport 不连接机器人，FakeAgent 不调用网络。

执行层（rb/）自身的行为（cmd_do 的 recovery_mode、失败分类、vla_stop）由 rb/ 下的测试覆盖，这里只测调度器。
"""

from __future__ import annotations

import copy
import json
import socket
import sys
import tempfile
import threading
from pathlib import Path

import pytest

import sail
import signals                                   # rb/signals.py（import sail 时已把 rb/ 加入 sys.path）


PLAN = {
    "instruction": "把积木放进托盘",
    "objects": [
        {"name": "tray", "point": [640, 520], "model": "tray7"},
        {"name": "block", "point": [400, 600], "text": "wooden block", "height_cm": [3, 5]},
    ],
    "tasks": [{"pick": "block", "place_in": "tray"}],
}


def failure(name="block", kind="approach_path_infeasible", trigger="internal_recovery_exhausted"):
    return {"name": name, "arm": "left", "error": "接近路径不可行", "kind": "plan", "failure_type": kind,
            "terminal": True, "trigger": trigger, "details": {"blockers": []}}


def result(completed=(), failed=(), **kw):
    return {"accepted": True, "completed": list(completed), "failed": list(failed), "results": [],
            "occupancy": {}, "error": None, "seconds": 1.0, **kw}


def rejected(stage, errors, plan=PLAN, **kw):
    """rb_server 的 do 在运动之前被拒绝时的返回值：自带 failed（signals.rejected，类型 <stage>_rejected，trigger rejected）。"""
    return {"accepted": False, "stage": stage, "errors": list(errors), "failed": signals.rejected(plan, stage, errors),
            "timing": {"t_request": 1.0, "t_end": 1.1}, "recovery_mode": "internal", **kw}


class FakeTransport:
    def __init__(self, results=()):
        self.results = [copy.deepcopy(r) for r in results]
        self.calls = []

    def __call__(self, req):
        self.calls.append(copy.deepcopy(req))
        cmd = req["cmd"]
        if cmd == "snap":
            return {"snap_id": f"s{sum(c['cmd'] == 'snap' for c in self.calls):03d}", "files": {}}
        if cmd == "state":
            return {"left": {"joints": [0] * 7}, "right": {"joints": [0] * 7}}
        if cmd in ("do", "vla_run"):
            assert self.results, "没有剩余的 do 结果"
            return self.results.pop(0)
        return {"executed": req.get("execute", False), "command": cmd}


class FakeAgent:
    def __init__(self, actions):
        self.actions = [copy.deepcopy(a) for a in actions]
        self.messages = []

    def decide(self, messages):
        self.messages.append(copy.deepcopy(messages))
        assert self.actions, "没有剩余的 Agent 动作"
        return self.actions.pop(0), {"model": "fake", "usage": {"input_tokens": 10, "output_tokens": 5}}


def action(name, **params):
    return {"action": name, "params": params, "reason": "test"}


def test_socket_transport_uses_real_unix_json_envelope():
    # 不用 pytest 的 tmp_path：macOS 上它的路径超过 AF_UNIX 的 104 字节上限（bind 抛出 OSError: AF_UNIX path too long）
    tmp = tempfile.TemporaryDirectory(prefix="sail")
    address = str(Path(tmp.name) / "s.sock")
    received = []
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(address)
    server.listen(1)

    def serve():
        conn, _ = server.accept()
        with conn:
            data = b""
            while not data.endswith(b"\n"):
                data += conn.recv(65536)
            received.append(json.loads(data))
            conn.sendall(b'{"ok":true,"data":{"accepted":true}}\n')
        server.close()

    thread = threading.Thread(target=serve)
    thread.start()
    out = sail.SocketTransport(address, 2.0)({"cmd": "do", "execute": False})
    thread.join(timeout=2)
    tmp.cleanup()
    assert out == {"accepted": True} and received[0]["cmd"] == "do"
    assert not thread.is_alive()


def test_parse_action_accepts_fence_and_rejects_invalid():
    assert sail.parse_action('```json\n{"action":"give_up","params":{"reason":"x"}}\n```')["action"] == "give_up"
    with pytest.raises(sail.SailError):
        sail.parse_action("not json")
    with pytest.raises(sail.SailError):
        sail.parse_action('{"params":{}}')


def test_condition_default_keeps_internal_recovery_and_never_calls_agent(tmp_path):
    transport = FakeTransport([result(completed=["block"])])
    runner = sail.LegacyRunner(PLAN, "default", transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["completed"] == ["block"] and out["agent_calls"] == {}
    assert transport.calls[0]["recovery_mode"] == "internal"
    assert len(transport.calls) == 1


def test_do_request_carries_trial_and_execution_ids(tmp_path):
    transport = FakeTransport([result(failed=[failure()]), result(completed=["block"])])
    agent = FakeAgent([action("change_slot", slot=2)])
    sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True, trial_id="t1").run()
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert [(c["trial_id"], c["execution_id"]) for c in dos] == [("t1", "exec_0001"), ("t1", "exec_0002")]
    assert all(c["vla_observe"] is False for c in dos)


def test_plan_only_c_does_not_require_agent(tmp_path):
    transport = FakeTransport([result()])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", transport=transport, out=tmp_path, execute=False)
    assert runner.run()["agent_calls"] == {}
    assert transport.calls[0]["execute"] is False


def test_condition_c_recovers_terminal_failure_with_typed_message(tmp_path):
    transport = FakeTransport([result(failed=[failure()]), result(completed=["block"])])
    agent = FakeAgent([action("change_slot", slot=2)])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["completed"] == ["block"] and out["failed"] == []
    assert out["agent_calls"] == {"block": 1}
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    # 初次执行按条件 c 开启内部恢复；Agent 的恢复动作引起的执行不做内部重试 / 换臂（AGENT_RECOVERY_MODE），每次调用只尝试一次
    assert len(dos) == 2 and [c["recovery_mode"] for c in dos] == ["internal", sail.AGENT_RECOVERY_MODE]
    assert dos[1]["plan"]["tasks"][0]["slot"] == 2
    text = json.dumps(agent.messages[0], ensure_ascii=False)
    assert "approach_path_infeasible" in text and "内部恢复" not in text


def test_untyped_is_explicit_real_execution_configuration(tmp_path):
    transport = FakeTransport([result(failed=[failure()])])
    agent = FakeAgent([action("give_up", reason="stop")])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True, message_mode="untyped")
    out = runner.run()
    text = agent.messages[0][1]["content"][0]["text"]
    assert out["failed"] == ["block"]
    assert '"stopped": true' in text.lower()
    assert "approach_path_infeasible" not in text and "接近路径不可行" not in text


def test_condition_b_uses_immediate_mode_and_stops_on_give_up(tmp_path):
    transport = FakeTransport([result(failed=[failure(trigger="first_typed_failure")], recovery_mode="immediate")])
    agent = FakeAgent([action("give_up", reason="unsafe")])
    runner = sail.LegacyRunner(PLAN, "b", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["failed"] == ["block"]
    assert transport.calls[0]["recovery_mode"] == "immediate"


def test_condition_b_resumes_remaining_objects_after_recovery(tmp_path):
    plan = copy.deepcopy(PLAN)
    plan["objects"].append({"name": "cup", "point": [500, 600], "height_cm": [8, 12]})
    plan["tasks"].append({"pick": "cup", "place_in": "tray"})
    transport = FakeTransport([
        result(failed=[failure(trigger="first_typed_failure")], recovery_mode="immediate"),
        result(completed=["block"], recovery_mode="immediate"),
        result(completed=["cup"], recovery_mode="immediate"),
    ])
    agent = FakeAgent([action("change_slot", slot=2)])
    runner = sail.LegacyRunner(plan, "b", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["completed"] == ["block", "cup"] and out["remaining"] == []
    assert len([c for c in transport.calls if c["cmd"] == "do"]) == 3


@pytest.mark.parametrize("condition", ["b", "c", "d"])
def test_recovery_sends_free_arms_home_before_the_observation(tmp_path, condition):
    """T1：Agent 恢复拍摄观察图像之前让空爪的臂回 home（b 的首次失败即停、c 的首轮执行之后机械臂可能停在物体上方遮挡头部相机；
    2026-12-04 18:30 右臂停在眼镜盒上方，之后的 do 全部在登记阶段被拒绝）。夹着物体的臂不移动。"""
    class LeftHolding(FakeTransport):
        def __call__(self, req):
            if req["cmd"] == "state":
                self.calls.append(copy.deepcopy(req))
                return {"left": {"gripper": {"force_n": 2.0}}, "right": {"gripper": {"force_n": 0.0}}}
            return super().__call__(req)

    trigger = {"b": "first_typed_failure", "c": "internal_recovery_exhausted", "d": "internal_recovery_once_failed"}[condition]
    transport = LeftHolding([result(failed=[failure(trigger=trigger)])])
    sail.LegacyRunner(PLAN, condition, agent=FakeAgent([action("give_up", reason="x")]), transport=transport, out=tmp_path,
                    execute=True).run()
    cmds = [c["cmd"] for c in transport.calls]
    first_snap = cmds.index("snap")
    assert "home" in cmds[cmds.index("do"):first_snap]
    assert [c["arms"] for c in transport.calls[:first_snap] if c["cmd"] == "home"] == [["right"]]


# ------------------------------------------------------------------ 2026-12-04 条件编号与 b、c 配对
def test_conditions_follow_the_20261204_scheme():
    # 2026-12-04 晚新增 d（首次失败后当场恢复一次）：不是旧编号的 d（现 c），旧记录没有 condition_scheme，据此区分
    assert sail.LEGACY_CONDITIONS == ("default", "a", "b", "c", "d") and sail.LEGACY_SCHEME == "20261204"
    assert sail.LEGACY_MODES["d"] == "once" and sail.LEGACY_PER_ITEM == ("b", "c", "d")
    with pytest.raises(ValueError):
        sail.LegacyRunner(PLAN, "e", transport=FakeTransport())


def test_condition_d_uses_once_mode_and_resumes_remaining_objects_like_b(tmp_path):
    """d：首轮与之后各轮的 do 用 recovery_mode once（执行器当场恢复一次后再失败即停下），Agent 的动作仍以 AGENT_RECOVERY_MODE 执行一次；
    与 b 相同，恢复之后剩余物体继续执行。"""
    plan = copy.deepcopy(PLAN)
    plan["objects"].append({"name": "cup", "point": [500, 600], "height_cm": [8, 12]})
    plan["tasks"].append({"pick": "cup", "place_in": "tray"})
    transport = FakeTransport([
        result(failed=[failure(trigger="internal_recovery_once_failed")], recovery_mode="once"),
        result(completed=["block"], recovery_mode="immediate"),
        result(completed=["cup"], recovery_mode="once"),
    ])
    agent = FakeAgent([action("change_slot", slot=2),
                       action("final_check", verdicts=[{"name": "block", "placed": True}, {"name": "cup", "placed": True}])])
    out = sail.LegacyRunner(plan, "d", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    assert out["completed"] == ["block", "cup"] and out["remaining"] == [] and out["agent_calls"] == {"block": 1, "final_check": 1}
    assert out["final_check"]["retry"] == [] and not out["final_check"]["mismatch"]["executor_done_agent_not_placed"]
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert [c["recovery_mode"] for c in dos] == ["once", sail.AGENT_RECOVERY_MODE, "once"]
    payload = json.loads(agent.messages[0][1]["content"][0]["text"].split("\n", 1)[1])
    assert payload["failure"]["trigger"] == "internal_recovery_once_failed"


def _two_objects_plan():
    plan = copy.deepcopy(PLAN)
    plan["objects"].append({"name": "cup", "point": [500, 600], "text": "red cup", "height_cm": [8, 12]})
    plan["tasks"].append({"pick": "cup", "place_in": "tray"})
    return plan


def test_d_final_check_retries_only_objects_never_given_to_the_agent_and_keeps_executor_results(tmp_path):
    """d 的结束检查：逐件恢复结束后调用 Agent 一次（不占每件一次的预算），判定与执行器不一致的物体只记录。cup 由执行器判为已放入、Agent 判为
    不在：此前没有调用过 Agent 恢复，可再试一次（recovery_mode single，撤销其在格里的登记、按新的 point 登记）；再试失败仍记完成。block 此前
    Agent 已放弃，列入 retry 也不再试。"""
    transport = FakeTransport([
        result(completed=["cup"], failed=[failure(trigger="internal_recovery_once_failed")], recovery_mode="once"),
        result(failed=[failure("cup", kind="missed_grasp", trigger="first_typed_failure")], recovery_mode="single"),
    ])
    agent = FakeAgent([action("give_up", reason="放不进"),
                       action("final_check", verdicts=[{"name": "block", "placed": False, "why": "在桌面上"},
                                                       {"name": "cup", "placed": False, "why": "掉在托盘外"}],
                              retry=[{"pick": "cup"}, {"pick": "block"}], objects=[{"name": "cup", "point": [300, 700]}],
                              unlisted=[{"text": "black pen", "point": [100, 900]}])])
    out = sail.LegacyRunner(_two_objects_plan(), "d", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    fc = out["final_check"]
    assert out["completed"] == ["cup"] and out["failed"] == ["block"], out          # 不改结果
    assert out["agent_calls"] == {"block": 1, "final_check": 1}
    assert fc["retry_allowed"] == ["cup"] and "give_up" in fc["retry_not_allowed"]["block"]
    assert fc["retry"] == ["cup"] and fc["retry_result"] == {"cup": "failed_kept_completed"}
    assert fc["mismatch"]["executor_done_agent_not_placed"] == ["cup"] and fc["unlisted"] == [{"text": "black pen", "point": [100, 900]}]
    assert any("block" in n for n in fc["notes"])
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert [c["recovery_mode"] for c in dos] == ["once", sail.FINAL_RETRY_MODE]
    assert [t["pick"] for t in dos[-1]["plan"]["tasks"]] == ["cup"]
    cup = next(o for o in dos[-1]["plan"]["objects"] if o["name"] == "cup")
    assert "inside" not in cup and cup["point"] != [500, 600]                      # 按 Agent 给出的新 point 登记
    payload = json.loads(agent.messages[-1][1]["content"][0]["text"].split("\n", 1)[1])
    assert payload["retry_allowed"] == ["cup"] and set(payload["action_menu"]) == {"final_check"}
    assert payload["skill_cards"]["code_policy"]["recovery"] == sail.CODE_RECOVERY_ONCE
    cmds = [c["cmd"] for c in transport.calls]
    assert "home" in cmds[cmds.index("do"):len(cmds) - cmds[::-1].index("snap")]   # 结束检查拍摄之前回 home
    events = [json.loads(line)["event"] for line in Path(out["log"]).read_text(encoding="utf-8").splitlines()]
    assert events.index("final_check_start") < events.index("final_check_end") < events.index("run_end")


def test_d_final_check_retries_an_object_left_unprocessed(tmp_path):
    """运行提前结束、没有处理到的物体（这里是执行器返回了任务之外的失败，逐件恢复中止）：结束检查判为不在、再试成功即记为完成。"""
    transport = FakeTransport([result(failed=[failure("ghost")], recovery_mode="once"), result(completed=["block"], recovery_mode="single")])
    agent = FakeAgent([action("final_check", verdicts={"block": {"placed": False, "why": "在桌面上"}}, retry=[{"pick": "block"}])])
    out = sail.LegacyRunner(PLAN, "d", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    assert out["completed"] == ["block"] and out["remaining"] == [] and out["final_check"]["retry_result"] == {"block": "completed"}
    assert out["final_check"]["verdicts"] == {"block": {"placed": False, "why": "在桌面上"}}       # 字典写法的 verdicts


def test_d_final_check_does_not_retry_on_invalid_output_or_when_an_arm_holds_an_object(tmp_path):
    transport = FakeTransport([result(completed=["block"], recovery_mode="once")])
    out = sail.LegacyRunner(PLAN, "d", agent=FakeAgent([action("give_up", reason="x")]), transport=transport, out=tmp_path / "x",
                          execute=True).run()
    assert out["completed"] == ["block"] and "无效的动作" in out["final_check"]["skipped"]
    assert len([c for c in transport.calls if c["cmd"] == "do"]) == 1

    class Holding(FakeTransport):
        def __call__(self, req):
            if req["cmd"] == "state":
                self.calls.append(copy.deepcopy(req))
                return {"left": {"gripper": {"force_n": 2.0}}, "right": {"gripper": {"force_n": 0.0}}}
            return super().__call__(req)

    agent = FakeAgent([])
    out = sail.LegacyRunner(PLAN, "d", agent=agent, transport=Holding([result(completed=["block"], recovery_mode="once")]), out=tmp_path / "h",
                          execute=True).run()
    assert out["final_check"] == {"called": False, "skipped": out["final_check"]["skipped"]} and not agent.messages


@pytest.mark.parametrize("condition", ["b", "c"])
def test_final_check_is_only_for_d(tmp_path, condition):
    out = sail.LegacyRunner(PLAN, condition, agent=FakeAgent([]), transport=FakeTransport([result(completed=["block"])]), out=tmp_path,
                          execute=True).run()
    assert "final_check" not in out and "final_check" not in out["agent_calls"]


def test_d_skipped_objects_are_first_typed_failures():
    """d 的选臂预检跳过（两条臂都够不到）没有可用的当场恢复：与 b 相同记为 first_typed_failure。"""
    item = {"name": "block", "reason": "两条臂都不可达：接近姿态不可行", "arms": {}}
    for mode, trig in (("once", "first_typed_failure"), ("immediate", "first_typed_failure"), ("internal", "internal_recovery_exhausted")):
        ev = sail.LegacyRunner._events({"skipped": [item], "recovery_mode": mode})
        assert [e["trigger"] for e in ev] == [trig], (mode, ev)


def test_c_defaults_to_one_agent_call_per_item_after_the_first_round(tmp_path):
    """c 缺省逐件介入、每件一次：首轮（内部恢复开启）返回后 Agent 决策一次，按其动作再执行一次仍失败即该件失败，不再询问。"""
    transport = FakeTransport([result(failed=[failure()]), result(failed=[failure()])])
    agent = FakeAgent([action("change_slot", slot=2)])
    runner = sail.LegacyRunner(PLAN, "c", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert runner.agent_scope == "item" and runner.max_calls_per_item == 1
    assert out["failed"] == ["block"] and out["agent_calls"] == {"block": 1}
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert [c["recovery_mode"] for c in dos] == ["internal", sail.AGENT_RECOVERY_MODE]
    assert (out["condition_scheme"], out["agent_scope"], out["max_calls_per_item"]) == ("20261204", "item", 1)
    events = [json.loads(line) for line in Path(out["log"]).read_text(encoding="utf-8").splitlines()]
    assert events and all(e["condition_scheme"] == "20261204" for e in events)


def test_b_and_c_send_the_same_prompt_action_menu_and_budget(tmp_path):
    """b 与 c 只差调用 Agent 的时机：系统提示、动作表、技能卡片与调用预算相同，都不含直控。"""
    seen = {}
    firsts = {"b": result(failed=[failure(trigger="first_typed_failure")], recovery_mode="immediate"), "c": result(failed=[failure()])}
    for cond, first in firsts.items():
        agent = FakeAgent([action("give_up", reason="x")])
        sail.LegacyRunner(PLAN, cond, agent=agent, transport=FakeTransport([first]), out=tmp_path / cond, execute=True, allow_vla=False).run()
        payload = json.loads(agent.messages[0][1]["content"][0]["text"].split("\n", 1)[1])
        seen[cond] = (agent.messages[0][0]["content"], payload["action_menu"], payload["skill_cards"], payload["agent_call_budget"])
    assert seen["b"] == seen["c"]
    assert "direct_control" not in seen["c"][1] and "direct_control" not in seen["c"][2]


def test_d_differs_from_b_only_in_the_code_policy_recovery_text(tmp_path):
    """d 的系统提示、动作表与调用预算同 b；技能卡片只有 code_policy.recovery 按 d 的恢复方式改写，b 的仍为 CODE_CARD 原文。"""
    seen = {}
    firsts = {"b": result(failed=[failure(trigger="first_typed_failure")], recovery_mode="immediate"),
              "d": result(failed=[failure(trigger="internal_recovery_once_failed")], recovery_mode="once")}
    for cond, first in firsts.items():
        agent = FakeAgent([action("give_up", reason="x")] + ([action("final_check", verdicts=[])] if cond == "d" else []))
        sail.LegacyRunner(PLAN, cond, agent=agent, transport=FakeTransport([first]), out=tmp_path / cond, execute=True, allow_vla=False).run()
        payload = json.loads(agent.messages[0][1]["content"][0]["text"].split("\n", 1)[1])
        seen[cond] = (agent.messages[0][0]["content"], payload["action_menu"], payload["skill_cards"], payload["agent_call_budget"])
    assert seen["b"][0] == seen["d"][0] and seen["b"][1] == seen["d"][1] and seen["b"][3] == seen["d"][3]
    assert seen["b"][2]["code_policy"]["recovery"] == sail.CODE_CARD["recovery"]
    assert seen["d"][2]["code_policy"]["recovery"] == sail.CODE_RECOVERY_ONCE
    assert {k: v for k, v in seen["d"][2]["code_policy"].items() if k != "recovery"} == \
        {k: v for k, v in seen["b"][2]["code_policy"].items() if k != "recovery"}
    assert sail.CODE_CARD["recovery"].startswith("internal")      # 模块常量没有被改写


def test_direct_control_chosen_in_recovery_is_invalid(tmp_path):
    transport = FakeTransport([result(failed=[failure()])])
    agent = FakeAgent([action("direct_control", goal="put block in tray")])
    out = sail.LegacyRunner(PLAN, "c", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    assert out["failed"] == ["block"] and out["agent_calls"] == {"block": 1}
    assert not [c for c in transport.calls if c["cmd"].startswith("ru_") or c["cmd"] in ("move_tcp", "move_rel", "gripper")]


def test_holding_error_stops_without_agent_call(tmp_path):
    err = dict(failure(), holding=True)
    transport = FakeTransport([result(failed=[failure()], error=err)])
    agent = FakeAgent([])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["failed"] == ["block"] and out["agent_calls"] == {}
    assert not agent.messages


def test_move_blocker_moves_blocker_then_retries_original(tmp_path):
    plan = copy.deepcopy(PLAN)
    plan["objects"].append({"name": "bottle", "point": [500, 600], "height_cm": [15, 20]})
    transport = FakeTransport([
        result(failed=[failure()]), result(completed=["bottle"]), result(completed=["block"]),
    ])
    agent = FakeAgent([action("move_blocker", blocker="bottle", place_in="tray", slot=1)])
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert out["completed"] == ["block"]
    assert dos[1]["plan"]["tasks"] == [{"pick": "bottle", "place_in": "tray", "slot": 1}]
    assert dos[2]["plan"]["tasks"][0]["pick"] == "block"
    assert "bottle" not in {o["name"] for o in dos[2]["plan"]["objects"]}


@pytest.mark.parametrize("skill_action", ["operation_skill", "vla_skill"])
def test_vla_skill_action_uses_registered_skill(tmp_path, skill_action):
    plan = copy.deepcopy(PLAN)
    plan["objects"][1]["name"] = "tablet"
    plan["tasks"][0]["pick"] = "tablet"
    transport = FakeTransport([result(failed=[failure("tablet")]), result(completed=["tablet"])])
    agent = FakeAgent([action(skill_action, skill="tablet"), action("done", reason="placed")])
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["completed"] == ["tablet"]
    assert [c for c in transport.calls if c["cmd"] == "do"][-1]["plan"]["tasks"][0]["vla"] == "tablet"


@pytest.mark.real_vla_registry
def test_skill_cards_read_vla_registry_of_rb():
    cards = sail.LegacyRunner.skill_cards()
    assert set(cards["vla"]) == {"tablet", "power_bank"}   # rb/vla_tasks.json 中登记的任务（纸巾包 2026-12-04 起停用 VLA）
    assert cards["vla"]["tablet"]["slot"] == 7 and cards["vla"]["power_bank"]["slot"] == 2


def test_replan_updates_task_and_object(tmp_path):
    transport = FakeTransport([result(failed=[failure()]), result(completed=["block"])])
    agent = FakeAgent([action("replan", task={"slot": 3}, object={"grasp_part": "edge", "force_n": 3})])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True)
    assert runner.run()["completed"] == ["block"]
    req = [c for c in transport.calls if c["cmd"] == "do"][-1]
    assert req["plan"]["tasks"][0]["slot"] == 3
    obj = next(o for o in req["plan"]["objects"] if o["name"] == "block")
    assert obj["grasp_part"] == "edge" and obj["force_n"] == 3


def test_replan_accepts_slots_upright_and_approach(tmp_path):
    transport = FakeTransport([result(failed=[failure()]), result(completed=["block"])])
    agent = FakeAgent([action("replan", task={"slots": [3, 4], "upright": True}, object={"approach": "side"})])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True)
    assert runner.run()["completed"] == ["block"]
    req = [c for c in transport.calls if c["cmd"] == "do"][-1]
    assert req["plan"]["tasks"][0]["slots"] == [3, 4] and req["plan"]["tasks"][0]["upright"] is True
    assert next(o for o in req["plan"]["objects"] if o["name"] == "block")["approach"] == "side"
    guide = json.loads(agent.messages[0][1]["content"][0]["text"].split("\n", 1)[1])["action_field_guide"]
    assert {"slots", "upright"} <= set(guide["replan.task"]) and "approach" in guide["replan.object"]


def test_replan_cannot_set_upright_against_the_tray_place_rule(tmp_path):
    """Agent 的 replan.task 写的 upright 与托盘模型的放置规则相反时判为无效动作：不执行，原因反馈给 Agent，它在调用预算内重新决策。
    2026-12-01 14:35 实机：纸巾包按偏低的高度算得过宽、规则又不许立起而没有放入，Agent 写了 "upright": true（并把高度改成 [3, 5] cm），
    纸巾包被立起放进左侧的大格（当时编号为 2 号格，2026-12-01 16:03 起为 5 号格）。这里第一个动作被拒（高度的改写也不生效），第二个动作只改高度，照常执行；没有规则的物体见上一个用例。"""
    plan = copy.deepcopy(PLAN)
    plan["objects"][1] = {"name": "tissue_pack", "point": [400, 600], "text": "tissue pack", "height_cm": [4, 8], "soft": True}
    plan["tasks"] = [{"pick": "tissue_pack", "place_in": "tray"}]
    transport = FakeTransport([result(failed=[failure("tissue_pack", "no_free_placement_slot")]), result(completed=["tissue_pack"])])
    agent = FakeAgent([action("replan", task={"upright": True}, object={"height_cm": [3, 5]}),
                       action("replan", object={"height_cm": [9, 10]})])
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", max_calls_per_item=2, agent=agent, transport=transport, out=tmp_path, execute=True)
    assert runner.run()["completed"] == ["tissue_pack"]
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert len(dos) == 2 and "upright" not in dos[-1]["plan"]["tasks"][0], dos[-1]["plan"]["tasks"]
    assert next(o for o in dos[-1]["plan"]["objects"] if o["name"] == "tissue_pack")["height_cm"] == [9, 10]
    fb = json.dumps(agent.messages[1], ensure_ascii=False)
    assert "不得立起" in fb and "不能把 upright 改成 true" in fb, fb[:2000]


def test_direct_control_condition_a_executes_tools_until_done(tmp_path):
    transport = FakeTransport()
    agent = FakeAgent([action("move_p", arm="left", pose=[-0.4, 0, 0.3, 0, 1.5, 0]), action("done", reason="reached")])
    runner = sail.LegacyRunner(PLAN, "a", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    moves = [c for c in transport.calls if c["cmd"] == "ru_move_p"]
    assert moves[0]["execute"] is True
    assert out["completed"] == ["block"] and out["agent_calls"] == {"direct": 2}
    assert out["direct"]["ok"] is True


def test_second_recovery_keeps_latest_task_parameters(tmp_path):
    transport = FakeTransport([
        result(failed=[failure()]), result(failed=[failure()]), result(completed=["block"]),
    ])
    agent = FakeAgent([action("change_slot", slot=2), action("replan")])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", max_calls_per_item=2, agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert out["completed"] == ["block"] and out["agent_calls"] == {"block": 2}
    assert dos[1]["plan"]["tasks"][0]["slot"] == 2
    assert dos[2]["plan"]["tasks"][0]["slot"] == 2


def test_agent_call_budget_is_enforced(tmp_path):
    transport = FakeTransport([result(failed=[failure()]), result(failed=[failure()])])
    agent = FakeAgent([action("replan")])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True, max_calls_per_item=1)
    out = runner.run()
    assert out["failed"] == ["block"] and out["agent_calls"] == {"block": 1}


def test_scheduler_failure_types_are_consistent_with_signals():
    # 调度器自身产生的（Agent 一侧）类型不与执行器的重名；调度器为 skipped 归类所用的类型与兜底类型都在执行器的词表中
    assert not set(sail.AGENT_FAILURE_TYPES) & set(signals.FAILURE_TYPES)
    skipped = {"skipped": [{"name": "a", "reason": "工作空间之外", "arms": {}}, {"name": "b", "reason": "顶部下抓的各候选姿态都不可行"}]}
    types = {e["failure_type"] for e in sail.LegacyRunner._events(skipped)}
    types.add(sail.LegacyRunner._event("c", {})["failure_type"])
    assert types <= set(signals.FAILURE_TYPES)
    # 选臂预检的原因按类别计数（2026-12-01 起不含“逆解”二字）：仍归为接近不可行，与此前“各接近姿态的抓取位都没有逆解”相同
    new = {"skipped": [{"name": "d", "reason": "left：各接近姿态的抓取位都不可行（110 个候选：TCP 单次位移超过上限 110）"}]}
    assert [e["failure_type"] for e in sail.LegacyRunner._events(new)] == ["approach_path_infeasible"]


def test_vla_monitor_is_configurable_and_cancelled(tmp_path, monkeypatch):
    plan = copy.deepcopy(PLAN)
    plan["objects"][1]["name"] = "tablet"
    plan["tasks"][0].update(pick="tablet", vla="tablet")
    transport = FakeTransport([result(completed=["tablet"])])

    def ping_transport(req):
        if req["cmd"] == "ping":
            return {"out": str(tmp_path)}
        return transport(req)

    created = []

    class Monitor:
        completed = True

        def __init__(self, agent, transport_, root, interval_s, log, **kw):
            self.calls, self.triggered = 2, False
            self.started = False
            created.append(Path(root))

        def start(self):
            self.started = True

        def stop(self):
            self.started = False
            created.append("stopped")

    monkeypatch.setattr(sail, "VlaAgentMonitor", Monitor)
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", agent=FakeAgent([]), transport=ping_transport, out=tmp_path / "out",
                             execute=True, vla_monitor=True, vla_monitor_interval_s=2.5)
    out = runner.run()
    req = next(c for c in transport.calls if c["cmd"] == "do")
    assert req["vla_observe"] is True and created == [tmp_path / "vla", "stopped"]   # 观测目录：<ping 的 out>/vla
    assert out["vla_monitor"] and out["vla_monitor_interval_s"] == 2.5 and out["vla_monitor_calls"] == 2
    with pytest.raises(ValueError):
        sail.LegacyRunner(PLAN, "default", transport=transport, out=tmp_path, execute=True, vla_monitor=True)


def test_vla_agent_done_stops_without_failure_recovery(tmp_path, monkeypatch):
    plan = copy.deepcopy(PLAN)
    plan["objects"][1]["name"] = "tablet"
    plan["tasks"][0].update(pick="tablet", vla="tablet")
    err = {"name": "tablet", "error": "VLA aborted", "vla": True}
    transport = FakeTransport([result(failed=[failure("tablet")], error=err)])

    def ping_transport(req):
        return {"out": str(tmp_path)} if req["cmd"] == "ping" else transport(req)

    class Monitor:
        completed, triggered, calls = True, True, 1

        def __init__(self, *args, **kw):
            pass

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(sail, "VlaAgentMonitor", Monitor)
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", agent=FakeAgent([]), transport=ping_transport, out=tmp_path / "out",
                             execute=True, vla_monitor=True)
    out = runner.run()
    assert out["completed"] == ["tablet"] and out["failed"] == [] and out["remaining"] == []
    assert out["vla_monitor_takeovers"] == 1


def two_vla_plan():
    plan = copy.deepcopy(PLAN)
    plan["objects"][1]["name"] = "tablet"
    plan["objects"].append({"name": "tissue", "point": [700, 500]})
    plan["tasks"] = [{"pick": "tablet", "place_in": plan["tasks"][0]["place_in"], "vla": "tablet"},
                     {"pick": "tissue", "place_in": plan["tasks"][0]["place_in"], "vla": "tissue"}]
    return plan


def vla_seg(task, run):
    return {"kind": "vla", "task": task, "result": {"attempts": [{"attempt": 1, "observation_dir": f"/out/vla/{run}"}]}}


def monitor_with(decision):
    real = sail.VlaAgentMonitor

    class Monitor:
        """周期监测的替身；结束判定（stop_vla=False）仍用真实的 VlaAgentMonitor。"""
        completed = decision["action"] == "done"

        def __new__(cls, *args, **kw):
            return real(*args, **kw) if kw.get("stop_vla") is False else super().__new__(cls)

        triggered, calls = True, 1

        def __init__(self, *args, **kw):
            self.decision = decision
            self.decisions = [decision]
            self.takeovers = int(decision["action"] == "stop")

        def start(self):
            pass

        def stop(self):
            pass

    return Monitor


def test_vla_monitor_done_is_recorded_for_the_task_whose_run_it_judged(tmp_path, monkeypatch):
    """同一次 do 中两项 VLA 任务，判定 done 针对第二项（纸巾）的观测目录：完成记到纸巾，平板由 rb 的结果决定。"""
    plan = two_vla_plan()
    t_tablet, t_tissue = plan["tasks"]
    segs = [vla_seg(t_tablet, "100000_tablet_1_obs"), vla_seg(t_tissue, "100100_tissue_1_obs")]
    transport = FakeTransport([result(completed=["tablet"], failed=[failure("tissue")], segments=segs)])

    def ping_transport(req):
        return {"out": str(tmp_path)} if req["cmd"] == "ping" else transport(req)

    monkeypatch.setattr(sail, "VlaAgentMonitor", monitor_with({"action": "done", "reason": "ok", "run": "100100_tissue_1_obs"}))
    agent = FakeAgent([action("done", reason="tablet placed")])                 # 平板的结束判定
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", agent=agent, transport=ping_transport, out=tmp_path / "out",
                             execute=True, vla_monitor=True)
    runner._execute(plan)
    assert "tissue" in runner.agent_verified and "tissue" in runner.completed
    ev = [json.loads(x) for x in runner.log_path.read_text(encoding="utf-8").splitlines()]
    assert [(e["name"], e["phase"]) for e in ev if e["event"] == "vla_agent_verified"] == [("tissue", "monitor"), ("tablet", "final")]


def test_vla_monitor_stop_reason_is_merged_into_the_failure_event(tmp_path, monkeypatch):
    plan = two_vla_plan()
    t_tablet = plan["tasks"][0]
    rb_fail = {"name": "tablet", "kind": "vla", "error": "已在原处松开夹爪、两臂回 home"}
    transport = FakeTransport([result(failed=[rb_fail], segments=[vla_seg(t_tablet, "100000_tablet_1_obs")])])

    def ping_transport(req):
        return {"out": str(tmp_path)} if req["cmd"] == "ping" else transport(req)

    decision = {"action": "stop", "reason": "铲子从平板下滑出", "run": "100000_tablet_1_obs", "seq": 12, "elapsed_s": 31.2,
                "vla_stopped": True}
    monkeypatch.setattr(sail, "VlaAgentMonitor", monitor_with(decision))
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", agent=FakeAgent([]), transport=ping_transport,
                             out=tmp_path / "out", execute=True, vla_monitor=True)
    res = runner._execute(plan)
    f = next(x for x in res["failed"] if x["name"] == "tablet")
    assert f["error"].startswith("Agent 监测判定偏离并停止 VLA：铲子从平板下滑出") and f["trigger"] == sail.AGENT_MONITOR_STOP
    assert f["details"]["agent_monitor"] == decision
    assert runner.vla_final_calls == 0                    # 监测已判定 stop：不再作结束判定（不改写失败事件）
    hist = runner.failure_history["tablet"][-1]
    assert hist["trigger"] == sail.AGENT_MONITOR_STOP and "铲子从平板下滑出" in hist["error"]
    assert hist["details"]["agent_monitor"]["reason"] == "铲子从平板下滑出"
    # 恢复时交给 Agent 的失败说明含判定理由
    msgs = runner._messages(runner._observe(), "tablet", f, t_tablet, [])
    payload = json.loads(msgs[-1]["content"][0]["text"].split("\n", 1)[1])
    assert "铲子从平板下滑出" in payload["failure"]["error"] and payload["failure"]["trigger"] == sail.AGENT_MONITOR_STOP


def test_v0_uses_one_final_agent_judgment_without_periodic_monitoring(tmp_path):
    plan = copy.deepcopy(PLAN)
    plan["objects"][1]["name"] = "tablet"
    plan["tasks"][0].update(pick="tablet", vla="tablet")
    transport = FakeTransport([result(completed=["tablet"], segments=[{"kind": "vla", "task": plan["tasks"][0]}])])
    agent = FakeAgent([action("done", reason="goal reached")])
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True, vla_monitor=False)
    out = runner.run()
    assert out["completed"] == ["tablet"] and out["failed"] == []
    assert out["vla_monitor_calls"] == 0 and out["vla_final_calls"] == 1


def test_final_agent_rejection_of_a_skill_without_fallback_is_terminal(tmp_path):
    """V0 结束判定未判完成即为 VLA 失败。平板登记为不回退（实验二，2026-12-03 用户确定“平板失败了就失败了”）：记为失败，
    不进入 Agent 恢复（此前进入逐件恢复，Agent 调用一次）。"""
    plan = copy.deepcopy(PLAN)
    plan["objects"][1]["name"] = "tablet"
    plan["tasks"][0].update(pick="tablet", vla="tablet")
    transport = FakeTransport([result(completed=["tablet"], segments=[{"kind": "vla", "task": plan["tasks"][0]}])])
    agent = FakeAgent([action("continue")])
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True, vla_monitor=False)
    out = runner.run()
    assert out["completed"] == [] and out["failed"] == ["tablet"]
    assert out["vla_final_calls"] == 1 and out["agent_calls"] == {} and out["vla_fallbacks"] == {}


def test_final_agent_rejection_falls_back_to_the_code_policy(tmp_path):
    plan = copy.deepcopy(PLAN)
    plan["objects"][1]["name"] = "tissue"
    plan["tasks"][0].update(pick="tissue", vla="tissue")
    transport = FakeTransport([result(completed=["tissue"], segments=[{"kind": "vla", "task": plan["tasks"][0]}]),
                               result(completed=["tissue"])])
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", agent=FakeAgent([action("continue")]), transport=transport, out=tmp_path,
                             execute=True, vla_monitor=False)
    out = runner.run()
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert len(dos) == 2 and dos[1]["plan"]["tasks"] == [{"pick": "tissue", "place_in": "tray"}]
    assert out["completed"] == ["tissue"] and out["agent_calls"] == {}
    assert out["vla_fallbacks"]["tissue"]["ok"] is True
    assert out["vla_fallbacks"]["tissue"]["failure"]["trigger"] == sail.AGENT_SEMANTIC_INCOMPLETE


def test_experiment_artifacts_preserve_full_plan_state_timing_and_ids(tmp_path):
    transport = FakeTransport([
        result(failed=[failure()], timing={"t_request": 1.0, "t_end": 2.0}),
        result(completed=["block"], timing={"t_request": 3.0, "t_end": 5.0}),
    ])
    agent = FakeAgent([action("change_slot", slot=2)])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path,
                             execute=True, trial_id="layout03_b_run02", layout_id="layout03")
    out = runner.run()
    assert out["layout_id"] == "layout03" and out["completed"] == ["block"]

    events = [json.loads(line) for line in runner.log_path.read_text().splitlines()]
    assert len({event["event_id"] for event in events}) == len(events)
    assert all(event["layout_id"] == "layout03" for event in events)
    assert next(event for event in events if event["event"] == "run_start")["plan"] == PLAN
    observation = next(event for event in events if event["event"] == "observation")
    assert observation["state"]["left"]["joints"] == [0] * 7
    agent_action = next(event for event in events if event["event"] == "agent_action")
    assert agent_action["item_id"] == agent_action["object_name"] == "block"

    requests = [event for event in events if event["event"] == "code_request"]
    results = [event for event in events if event["event"] == "code_result"]
    assert len(requests) == len(results) == 2
    assert requests[0]["plan"] == PLAN
    assert all(Path(event["plan_path"]).is_file() for event in requests)
    assert all(Path(event["result_path"]).is_file() for event in results)
    assert results[0]["timing"]["t_end"] == 2.0 and results[1]["timing"]["t_end"] == 5.0
    first_result = json.loads(Path(results[0]["result_path"]).read_text())
    assert first_result["timing"] == {"t_request": 1.0, "t_end": 2.0}

    plan_files = sorted((tmp_path / "plans").glob("exec_*_plan.json"))
    assert len(plan_files) == 2
    second_plan = json.loads(plan_files[1].read_text())
    assert second_plan["tasks"][0]["slot"] == 2


def test_condition_default_summary_marks_terminal_failures_as_failed(tmp_path):
    transport = FakeTransport([result(failed=[failure()])])
    runner = sail.LegacyRunner(PLAN, "default", transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["failed"] == ["block"] and out["remaining"] == []
    assert out["agent_calls"] == {}


def test_rec_notes_are_forwarded_only_for_socket_transport(tmp_path):
    transport = FakeTransport([result(completed=["block"])])
    runner = sail.LegacyRunner(PLAN, "default", transport=transport, out=tmp_path, execute=True)
    runner.run()
    assert not runner.rec_notes and not [c for c in transport.calls if c["cmd"] == "rec_note"]

    class Socketish(sail.SocketTransport):
        def __init__(self):
            super().__init__("/nonexistent.sock", 1.0)
            self.fake = FakeTransport([result(completed=["block"])])

        def __call__(self, req):
            return self.fake(req)

    sock = Socketish()
    runner = sail.LegacyRunner(PLAN, "default", transport=sock, out=tmp_path / "s", execute=True, trial_id="t9")
    runner.run()
    notes = [c for c in sock.fake.calls if c["cmd"] == "rec_note"]
    assert notes and {n["trial_id"] for n in notes} == {"t9"}
    assert [n["kind"] for n in notes][0] == "run_start" and notes[-1]["kind"] == "run_end"
    code_req = next(n for n in notes if n["kind"] == "code_request")
    assert code_req["data"]["tasks"] == ["block"] and "plan" not in code_req["data"]


class SocketishFake(sail.SocketTransport):
    """被视为真实 rb_server 连接（转发 rec_note）的替身：请求交给 FakeTransport。"""
    def __init__(self, results):
        super().__init__("/nonexistent.sock", 1.0)
        self.fake = FakeTransport(results)

    def __call__(self, req):
        return self.fake(req)


def test_keep_record_forwards_phase_end_and_prefixes_execution_ids(tmp_path):
    """2026-12-05 用户要求 VLA 先行与其后的程序、Agent 合为一条 7091 记录：VLA 先行的 sail（--keep-record --execution-prefix vla）
    结束时转发 phase_end（不结束记录），事件日志中仍为 run_end；执行编号与事件编号带前缀，与下一阶段的 exec_0001 不重复。"""
    res = result(completed=["tablet"], segments=[first_vla_seg("tablet", True)])
    sock = SocketishFake([res])
    runner = sail.LegacyRunner({"instruction": "整理桌面"}, "b", agent=FakeAgent([]), transport=sock, out=tmp_path, execute=True,
                             vla_first=["tablet"], trial_id="t5", keep_record=True, execution_prefix="vla")
    runner.run()
    notes = [c for c in sock.fake.calls if c["cmd"] == "rec_note"]
    kinds = [n["kind"] for n in notes]
    assert kinds[0] == "run_start" and kinds[-1] == "phase_end" and "run_end" not in kinds
    assert {n["trial_id"] for n in notes} == {"t5"}
    assert [c["execution_id"] for c in sock.fake.calls if c["cmd"] == "vla_run"] == ["vla_0001"]
    events = [json.loads(line) for line in (tmp_path / "t5.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event"] == "run_end" and all(e["event_id"].startswith("t5_vla_evt") for e in events)
    # 缺省（plan 执行）：转发 run_end，执行编号 exec_0001，事件编号不带前缀
    sock2 = SocketishFake([result(completed=["block"])])
    sail.LegacyRunner(PLAN, "default", transport=sock2, out=tmp_path / "p", execute=True, trial_id="t5").run()
    notes2 = [c for c in sock2.fake.calls if c["cmd"] == "rec_note"]
    assert notes2[-1]["kind"] == "run_end" and "phase_end" not in [n["kind"] for n in notes2]
    assert [c["execution_id"] for c in sock2.fake.calls if c["cmd"] == "do"] == ["exec_0001"]
    with pytest.raises(ValueError):
        sail.LegacyRunner(PLAN, "default", out=tmp_path / "x", execution_prefix="vla_1")


def test_plan_generation_event_carries_request_and_response_times(tmp_path):
    """VLM 生成 plan 的事件带请求与响应时刻（plan.timing.json）：VLA 先行之后生成的 plan 在合并记录中按时刻画在时间线内。"""
    sock = SocketishFake([result(completed=["block"])])
    timing = {"seconds": 12.5, "model": "m", "attempts": 1, "t_request": 1000.0, "t_response": 1012.5}
    sail.LegacyRunner(PLAN, "default", transport=sock, out=tmp_path, execute=True, trial_id="t6", plan_timing=timing).run()
    pg = next(c for c in sock.fake.calls if c["cmd"] == "rec_note" and c["kind"] == "plan_generation")
    assert pg["data"]["t_request"] == 1000.0 and pg["data"]["t_response"] == 1012.5 and pg["data"]["seconds"] == 12.5


def test_openai_agent_supports_ark_thinking_configuration(monkeypatch):
    captured = {}

    def request(url, api_key, timeout, body):
        captured["url"] = url
        captured["body"] = body
        return {"choices": [{"message": {"content": '{"action":"give_up","params":{},"reason":"stop"}'}}]}

    monkeypatch.setenv("ARK_API_KEY", "offline-test-key")
    monkeypatch.setattr(sail.gp, "_request_json", request)
    agent = sail.OpenAIAgent("doubao-seed-2-1-pro-260915", "https://ark.cn-beijing.volces.com/api/v3",
                             "ARK_API_KEY", thinking={"type": "disabled"}, stream=False)
    agent.decide([])
    assert captured["url"] == "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
    assert captured["body"]["model"] == "doubao-seed-2-1-pro-260915"
    assert captured["body"]["thinking"] == {"type": "disabled"}


def test_openai_agent_default_timeout_covers_thinking_responses(monkeypatch):
    """2026-12-02 11:56：条件 a 的 Agent 请求读超时 60 s（3 次共 180 s）使直控 0 步结束；缺省改为 300 s，可由 --agent-timeout 改。"""
    monkeypatch.setenv("LLM_API_KEY", "k")
    seen = []
    monkeypatch.setattr(sail, "stream_chat", lambda url, key, timeout, body, on_chunk=None: seen.append(timeout) or
                        {"choices": [{"message": {"content": '{"action":"give_up","params":{},"reason":"x"}'}}]})
    sail.OpenAIAgent("m").decide([])
    sail.OpenAIAgent("m", timeout=120).decide([])
    assert seen == [300.0, 120.0] and sail.AGENT_TIMEOUT_S == 300.0


def test_openai_agent_requires_key_from_environment(monkeypatch):
    monkeypatch.delenv("SAIL_TEST_MISSING_KEY", raising=False)
    with pytest.raises(sail.SailError, match="SAIL_TEST_MISSING_KEY"):
        sail.OpenAIAgent("m", "https://example.invalid/v1", "SAIL_TEST_MISSING_KEY")


def test_last_allowed_call_is_not_presented_as_exhausted_budget(tmp_path):
    # 2026-12-01：Agent 在第 2 次（最后一次可用）调用上看到 used 2 / max 2，以“预算已用尽”为由 give_up
    transport = FakeTransport([result(failed=[failure()]), result(failed=[failure()]), result(completed=["block"])])
    agent = FakeAgent([action("replan"), action("replan")])
    out = sail.LegacyRunner(PLAN, "c", agent_scope="item", max_calls_per_item=2, agent=agent, transport=transport, out=tmp_path, execute=True).run()
    assert out["completed"] == ["block"]
    budgets = []
    for messages in agent.messages:
        text = messages[1]["content"][0]["text"]
        budgets.append(json.loads(text.split("\n", 1)[1])["agent_call_budget"])
    assert [(b["this_call"], b["remaining_after_this_call"]) for b in budgets] == [(1, 1), (2, 0)]
    assert all("used" not in b for b in budgets)
    assert "不是 give_up 的理由" in agent.messages[0][0]["content"]


def test_agent_reasks_once_when_output_is_not_json(monkeypatch):
    # 2026-12-01 15:05：Agent 输出的引号、冒号为全角字符，解析失败后直接按 Agent 不可用结束
    monkeypatch.setenv("LLM_API_KEY", "k")
    replies = ['{“action”：“replan”，“params”：{}}', '{"action": "replan", "params": {"object": {"approach": "top"}}}']
    bodies = []

    def fake_request(url, key, timeout, body=None):
        bodies.append(copy.deepcopy(body))
        return {"choices": [{"message": {"content": replies[len(bodies) - 1]}}], "usage": {}}

    monkeypatch.setattr(sail.gp, "_request_json", fake_request)
    agent = sail.OpenAIAgent("m", stream=False)
    act, _ = agent.decide([{"role": "user", "content": "x"}])
    assert act["action"] == "replan" and act["params"]["object"]["approach"] == "top"
    assert agent.last_output == replies[1]                      # 最终输出为重新输出的那一次（落盘为 <调用>_response.txt）
    assert len(bodies) == 2 and bodies[1]["messages"][-2] == {"role": "assistant", "content": replies[0]}
    assert "半角" in bodies[1]["messages"][-1]["content"]

    replies[1] = "still not json"
    bodies.clear()
    with pytest.raises(sail.SailError):
        agent.decide([{"role": "user", "content": "x"}])
    assert len(bodies) == 2 and agent.last_output == "still not json"


def test_plan_with_two_picked_objects_at_the_same_point_is_rejected():
    # 2026-12-01 16:28：VLM 把白色遥控器的 point 写成与细长黑遥控器相同，两件登记在同一位置，互相挡住，都没有抓取
    gp = sail.gp
    plan = {"instruction": "x", "objects": [
        {"name": "tray", "text": ["organizer tray"], "point": [564, 698], "height_cm": [10, 13], "model": "tray7"},
        {"name": "thin_remote", "text": ["remote control"], "point": [990, 692], "height_cm": [1.3, 2.5]},
        {"name": "white_remote", "text": ["white remote"], "point": [990, 692], "height_cm": [1.5, 3]}],
        "tasks": [{"pick": "thin_remote", "place_in": "tray"}, {"pick": "white_remote", "place_in": "tray"}]}
    errs = gp.same_point_errors(plan)
    assert len(errs) == 1 and "thin_remote" in errs[0] and "white_remote" in errs[0]
    plan["objects"][2]["point"] = [890, 758]
    assert gp.same_point_errors(plan) == []
    plan["objects"][2]["point"] = [564, 698]            # 与容器（不是被抓物体）的 point 相同不在此检查
    assert gp.same_point_errors(plan) == []


def _fake_seg(monkeypatch, tmp_path, shape, by_text: dict, regions: list):
    """代替 rb/segment.request：文本提示按 by_text（短语 → 矩形列表）给出实例，点提示给出包含该点的矩形（regions）。矩形为 (x0, y0, x1, y1)。"""
    import cv2
    import numpy as np
    import segment

    n = [0]

    def mask(r):
        m = np.zeros(shape, np.uint8)
        m[r[1]:r[3], r[0]:r[2]] = 255
        n[0] += 1
        path = tmp_path / f"m{n[0]}.png"
        cv2.imwrite(str(path), m)
        return {"mask_png": str(path)}

    def request(head, text=None, points=None, out_dir=None, sock=None):
        if text is not None:
            return {"instances": [mask(r) for r in by_text.get(text, [])]}
        x, y = points[0]
        return {"instances": [mask(r) for r in regions if r[0] <= x < r[2] and r[1] <= y < r[3]][:1]}

    monkeypatch.setattr(segment, "request", request)


def test_snap_does_not_move_a_point_onto_a_text_instance_far_away(monkeypatch, tmp_path):
    # 2026-12-03 13:17 实机：“light blue case / blue case” 只分割出蓝色纸巾包，浅蓝眼镜盒的 point（正确）被吸附到 703 px 外的纸巾包上，
    # 两件登记在同一实例，都没有尝试。离 point 超过 SNAP_MAX_PX 的文本实例不采用，改在原 point 做点提示
    gp = sail.gp
    tissue, case = (20, 160, 80, 200), (600, 150, 660, 190)
    _fake_seg(monkeypatch, tmp_path, (240, 720), {"blue case": [tissue], "tissue pack": [tissue]}, [tissue, case])
    plan = {"objects": [{"name": "tissue_pack", "text": ["tissue pack"], "point": [45, 178]},
                        {"name": "blue_glasses_case", "text": ["light blue case", "blue case"], "point": [628, 166]}],
            "tasks": [{"pick": "tissue_pack", "place_in": "tray"}, {"pick": "blue_glasses_case", "place_in": "tray"}]}
    s = gp.snap_points_to_masks(tmp_path / "head.png", plan, "sock", tmp_path / "out")
    pts = {o["name"]: o["point"] for o in plan["objects"]}
    assert case[0] <= pts["blue_glasses_case"][0] < case[2] and case[1] <= pts["blue_glasses_case"][1] < case[3], pts
    assert tissue[0] <= pts["tissue_pack"][0] < tissue[2], pts
    assert list(s["far"]) == ["blue_glasses_case"] and not s["reverted"]
    assert gp.same_point_errors(plan) == []


def test_snap_reverts_the_larger_move_when_two_picked_objects_land_on_one_instance(monkeypatch, tmp_path):
    # 吸附之后复查 point 相同（parse_plan 的 same_point_errors 只查原始 point）：两件落到同一实例时，吸附位移较大者退回原始 point
    gp = sail.gp
    monkeypatch.setattr(gp, "SNAP_MAX_PX", 1e9)            # 不限距离（2026-12-03 之前的吸附）
    tissue, case = (20, 160, 80, 200), (600, 150, 660, 190)
    _fake_seg(monkeypatch, tmp_path, (240, 720), {"blue case": [tissue], "tissue pack": [tissue]}, [tissue, case])
    plan = {"objects": [{"name": "tissue_pack", "text": ["tissue pack"], "point": [45, 178]},
                        {"name": "blue_glasses_case", "text": ["blue case"], "point": [628, 166]},
                        {"name": "tray", "text": ["tray"], "point": [300, 100]}],
            "tasks": [{"pick": "tissue_pack", "place_in": "tray"}, {"pick": "blue_glasses_case", "place_in": "tray"}]}
    s = gp.snap_points_to_masks(tmp_path / "head.png", plan, "sock", tmp_path / "out")
    pts = {o["name"]: o["point"] for o in plan["objects"]}
    assert pts["blue_glasses_case"] == [628, 166] and list(s["reverted"]) == ["blue_glasses_case"], s
    assert tissue[0] <= pts["tissue_pack"][0] < tissue[2] and "tissue_pack" in s["changed"]
    assert pts["tray"] == [300, 100] and "tray" in s["unchanged_or_failed"]
    assert gp.same_point_errors(plan) == []


def _cloth(shape):
    """点提示分到的桌布：大量互不相连的小块（rb/shadow.background 判为背景）。"""
    import numpy as np

    m = np.zeros(shape, np.uint8)
    for y in range(0, shape[0], 12):
        for x in range(0, shape[1], 12):
            m[y:y + 5, x:x + 5] = 255
    return m


def _seg_with_cloth(monkeypatch, tmp_path, shape, by_text: dict, regions: list):
    """代替 rb/segment.request：文本提示按 by_text 给出矩形实例；点提示落在 regions 的某个矩形内时给出该矩形，否则给出桌布（_cloth）。
    返回请求记录 [(text, points)]。"""
    import cv2
    import numpy as np
    import segment

    calls, n = [], [0]

    def save(m):
        n[0] += 1
        path = tmp_path / f"c{n[0]}.png"
        cv2.imwrite(str(path), m)
        return {"mask_png": str(path)}

    def request(head, text=None, points=None, out_dir=None, sock=None):
        calls.append((text, points))
        if text is not None:
            out = []
            for r in by_text.get(text, []):
                m = np.zeros(shape, np.uint8)
                m[r[1]:r[3], r[0]:r[2]] = 255
                out.append(save(m))
            return {"instances": out}
        x, y = points[0]
        for r in regions:
            if r[0] <= x < r[2] and r[1] <= y < r[3]:
                m = np.zeros(shape, np.uint8)
                m[r[1]:r[3], r[0]:r[2]] = 255
                return {"instances": [save(m)]}
        return {"instances": [save(_cloth(shape))]}

    monkeypatch.setattr(segment, "request", request)
    return calls


def test_snap_does_not_move_a_point_onto_a_background_mask(monkeypatch, tmp_path):
    # 2026-12-04 11:48 new_4090：tray7 的 point 落在托盘左壁外的桌布上，文本没有实例，点提示分到桌布（68 块），point 被吸附到桌布上。
    # 疑似背景的点提示掩码不采用：point 保持不变，记入 "background"（调用方据此请模型改正）
    gp = sail.gp
    tray = (500, 450, 800, 750)
    _seg_with_cloth(monkeypatch, tmp_path, (960, 1280), {}, [tray])
    plan = {"objects": [{"name": "box", "text": ["white box"], "point": [400, 600]}], "tasks": []}
    s = gp.snap_points_to_masks(tmp_path / "head.png", plan, "sock", tmp_path / "out")
    assert plan["objects"][0]["point"] == [400, 600] and s["unchanged_or_failed"] == ["box"] and not s["changed"]
    assert list(s["background"]) == ["box"] and "'white box'" in s["background"]["box"] and "疑似背景" in s["background"]["box"], s


def test_snap_uses_the_segmentation_phrases_registered_in_the_model(monkeypatch, tmp_path):
    # “organizer tray” 在 2026-12-04 11:30 之后的头部图像上常分割不到托盘；tray7 模型登记的 “organizer” 接在 plan 的短语之后尝试，
    # 离托盘外壁 23 px 的 point（11:48 的情形）吸附到托盘内
    gp = sail.gp
    tray = (440, 450, 800, 750)
    calls = _seg_with_cloth(monkeypatch, tmp_path, (960, 1280), {"organizer": [tray]}, [tray])
    plan = {"objects": [{"name": "tray7", "text": ["organizer tray"], "point": [417, 691], "model": "tray7"}], "tasks": []}
    s = gp.snap_points_to_masks(tmp_path / "head.png", plan, "sock", tmp_path / "out")
    pt = plan["objects"][0]["point"]
    assert tray[0] <= pt[0] < tray[2] and tray[1] <= pt[1] < tray[3] and "tray7" in s["changed"] and not s["background"], (pt, s)
    assert [c[0] for c in calls] == ["organizer tray", "organizer", "desk organizer"]
    assert plan["objects"][0]["text"] == ["organizer tray"]             # plan 的 text 不改


def test_generate_plan_asks_the_model_once_to_fix_a_point_on_the_background(monkeypatch, tmp_path):
    # 吸附发现托盘的 point 处只分到桌布：把原输出与说明交还模型改正一次，采用改正后的 plan；timing 记录改正的物体
    import cv2
    import numpy as np

    gp = sail.gp
    tray, block = (500, 450, 800, 750), (120, 100, 180, 160)
    _seg_with_cloth(monkeypatch, tmp_path, (960, 1280), {"block": [block]}, [tray, block])
    for k in ("head", "left", "right"):
        cv2.imwrite(str(tmp_path / f"{k}.png"), np.zeros((960, 1280, 3), np.uint8))

    def reply(tray_pt):
        return json.dumps({"instruction": "把积木放进托盘", "objects": [
            {"name": "tray7", "text": ["organizer tray"], "point": tray_pt, "height_cm": [10, 13], "model": "tray7"},
            {"name": "block", "text": "block", "point": [117, 135], "height_cm": [2, 4]}],
            "tasks": [{"pick": "block", "place_in": "tray7"}]})

    replies, bodies = [reply([300, 500]), reply([500, 625])], []

    def fake_request(url, key, timeout, body=None):
        bodies.append(copy.deepcopy(body))
        return {"choices": [{"message": {"content": replies[len(bodies) - 1]}}]}

    monkeypatch.setattr(gp, "_request_json", fake_request)
    monkeypatch.setenv("PLAN_TEST_KEY", "k")
    out = tmp_path / "plan.json"
    monkeypatch.setattr(sys, "argv", ["generate_plan.py", "--head", str(tmp_path / "head.png"), "--left-wrist", str(tmp_path / "left.png"),
                                      "--right-wrist", str(tmp_path / "right.png"), "--instruction", "把积木放进托盘", "--model", "m",
                                      "--base-url", "http://gateway.invalid/v1", "--api-key-env", "PLAN_TEST_KEY",
                                      "--config", str(tmp_path / "none.json"), "--output", str(out), "--seg-sock", "sock"])
    assert gp.main() == 0
    assert len(bodies) == 2 and bodies[1]["messages"][-2] == {"role": "assistant", "content": replies[0]}
    fix = bodies[1]["messages"][-1]["content"]
    assert "tray7：point [300, 500]" in fix and "背景" in fix and "block" not in fix, fix
    pt = {o["name"]: o["point"] for o in json.loads(out.read_text())["objects"]}["tray7"]
    assert tray[0] <= pt[0] < tray[2] and tray[1] <= pt[1] < tray[3], pt
    timing = json.loads(out.with_suffix(".timing.json").read_text())
    assert list(timing["repoint"]) == ["tray7"] and timing["attempts"] == 1, timing

    replies[1] = reply([300, 500])                         # 改正后仍在桌布上：不再请求，保留模型给出的 point
    bodies.clear()
    assert gp.main() == 0
    assert len(bodies) == 2 and {o["name"]: o["point"] for o in json.loads(out.read_text())["objects"]}["tray7"] == [384, 480]


def test_agent_message_marks_occupied_slots(tmp_path):
    transport = FakeTransport([result(failed=[failure()]), result(completed=["block"])])
    agent = FakeAgent([action("replan")])
    plan = copy.deepcopy(PLAN)
    plan["objects"].append({"name": "case", "point": [640, 520], "text": "grey case", "height_cm": [0, 4], "inside": "tray", "inside_slot": 1})
    sail.LegacyRunner(plan, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    text = agent.messages[0][1]["content"][0]["text"]
    slots = {s["id"]: s["occupied_by"] for s in json.loads(text.split("\n", 1)[1])["containers"]["tray"]["slots"]}
    assert slots[1] == "case" and slots[3] is None and set(slots) == {1, 2, 3, 4, 5, 6, 7}


def test_replan_cannot_make_a_round_object_upright(tmp_path):
    """圆形物体（瓶、罐）本来就立着，replan.task 写 "upright": true 判为无效动作。2026-12-01 20:17 实机：Agent 给直立的水瓶写了
    "upright": true，rb 只在立起放入的格中选，两次调用都没有抓取。第二个动作不写 upright，照常执行。"""
    plan = copy.deepcopy(PLAN)
    plan["objects"][1] = {"name": "water_bottle", "point": [400, 600], "text": "water bottle", "height_cm": [17, 19], "round": True}
    plan["tasks"] = [{"pick": "water_bottle", "place_in": "tray"}]
    transport = FakeTransport([result(failed=[failure("water_bottle", "transfer_path_infeasible")]), result(completed=["water_bottle"])])
    agent = FakeAgent([action("replan", task={"upright": True, "slot": 2}, object={"approach": "top"}),
                       action("replan", object={"approach": "top"})])
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", max_calls_per_item=2, agent=agent, transport=transport, out=tmp_path, execute=True)
    assert runner.run()["completed"] == ["water_bottle"]
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert len(dos) == 2 and "upright" not in dos[-1]["plan"]["tasks"][0], dos[-1]["plan"]["tasks"]
    assert "圆形物体" in json.dumps(agent.messages[1], ensure_ascii=False)


PLAN2 = {
    "instruction": "把东西放进托盘",
    "objects": [
        {"name": "tray", "point": [640, 520], "model": "tray7"},
        {"name": "block", "point": [400, 600], "text": "wooden block", "height_cm": [3, 5]},
        {"name": "bottle", "point": [300, 600], "text": "bottle", "height_cm": [16, 20], "round": True},
        {"name": "remote", "point": [800, 700], "text": "remote", "height_cm": [1, 2]},
    ],
    "tasks": [{"pick": "block", "place_in": "tray"}, {"pick": "bottle", "place_in": "tray"}, {"pick": "remote", "place_in": "tray"}],
}


def test_agent_message_lists_every_task_object_status(tmp_path):
    """2026-12-01 21:12 new_4090：水瓶已失败，Agent 介入大遥控器的消息里只有当前物体。task_status 给出全部任务物体的状态。"""
    transport = FakeTransport([result(completed=["remote"], failed=[failure("block"), failure("bottle", kind="placement_unverified")]),
                               result(completed=["block"]), result(completed=["bottle"])])
    agent = FakeAgent([action("change_slot", slot=2), action("change_slot", slot=3)])
    sail.LegacyRunner(PLAN2, "c", agent_scope="item", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    first = json.loads(agent.messages[0][1]["content"][0]["text"].split("\n", 1)[1])
    st = {x["name"]: x for x in first["task_status"]}
    assert st["block"]["status"] == "current" and st["remote"]["status"] == "completed"
    assert st["bottle"]["status"] == "failed_pending" and st["bottle"]["last_failure_type"] == "placement_unverified"


def test_arms_go_home_at_the_end_and_holding_arm_is_skipped(tmp_path):
    """任务结束时两臂空载回 home（rb_server 的 home 指令）；夹持力不低于 HOLDING_FORCE_N 的臂视为夹着物体，不回 home。"""
    class Holding(FakeTransport):
        def __call__(self, req):
            if req["cmd"] == "state":
                self.calls.append(copy.deepcopy(req))
                return {"left": {"gripper": {"force_n": 2.0}}, "right": {"gripper": {"force_n": 0.0}}}
            return super().__call__(req)

    transport = Holding([result(completed=["block"])])
    sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True).run()
    homes = [c for c in transport.calls if c["cmd"] == "home"]
    assert homes == [{"cmd": "home", "arms": ["right"], "execute": True}]


def test_executor_home_error_triggers_home(tmp_path):
    """执行器回 home 失败（do 返回 home_error）时，调度器再让两臂回 home；已放入的物体照常记为完成。"""
    transport = FakeTransport([result(completed=["block"], home_error={"arm": "right", "error": "MotionTimeoutError: 30.0s 内未到位"})])
    out = sail.LegacyRunner(PLAN, "c", agent_scope="item", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True).run()
    assert out["completed"] == ["block"]
    assert sum(c["cmd"] == "home" for c in transport.calls) >= 1


# ------------------------------------------------------------------ 条件 c：整体重新规划一次（agent_scope = batch，缺省）
def test_batch_agent_intervenes_once_and_the_new_plan_runs_once_in_single_mode(tmp_path):
    """2026-12-01 用户定义：初次执行把物体都处理完、仍有物体没放入时，Agent 只介入一次，整体重新规划剩余物体；程序按新计划每件再抓一次
    （single：不重试、不换臂），再失败即为任务失败，不再询问 Agent。"""
    transport = FakeTransport([result(completed=["remote"], failed=[failure("block"), failure("bottle", kind="transfer_path_infeasible")]),
                               result(completed=["block"], failed=[failure("bottle", kind="transfer_path_infeasible")])])
    agent = FakeAgent([action("replan_all", tasks=[{"pick": "bottle", "place_in": "tray", "slot": 6}, {"pick": "block", "place_in": "tray", "slot": 2}],
                              objects=[{"name": "block", "point": [500, 500], "height_cm": [3, 4]}])])
    out = sail.LegacyRunner(PLAN2, "c", agent_scope="batch", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert [c["recovery_mode"] for c in dos] == ["internal", sail.BATCH_RECOVERY_MODE]
    assert [t["pick"] for t in dos[1]["plan"]["tasks"]] == ["bottle", "block"]
    assert dos[1]["plan"]["tasks"][1]["slot"] == 2
    blk = next(o for o in dos[1]["plan"]["objects"] if o["name"] == "block")
    assert blk["height_cm"] == [3, 4] and blk["point"] == [640, 480]          # 0–1000 → 1280×960 原图像素
    assert out["completed"] == ["block", "remote"] and out["failed"] == ["bottle"]
    assert out["agent_calls"] == {"replan_all": 1} and len(agent.messages) == 1
    msg = json.loads(agent.messages[0][1]["content"][0]["text"].split("\n", 1)[1])
    assert msg["remaining"] == ["block", "bottle"] and set(msg["failures"]) == {"block", "bottle"}
    assert msg["intervention"]["max"] == 1 and "direct_control" not in json.dumps(msg["action_menu"])


def test_batch_give_up_ends_the_task_without_another_execution(tmp_path):
    transport = FakeTransport([result(failed=[failure()])])
    out = sail.LegacyRunner(PLAN, "c", agent_scope="batch", agent=FakeAgent([action("give_up", reason="放不进")]), transport=transport, out=tmp_path,
                          execute=True).run()
    assert out["failed"] == ["block"] and sum(c["cmd"] == "do" for c in transport.calls) == 1


def test_batch_invalid_entries_are_ignored_and_unlisted_objects_keep_their_task(tmp_path):
    """唯一的一次介入不因个别字段无效而作废：无效条目（未知物体、已完成物体、未知字段）忽略并记录，没有列出的剩余物体按原任务再执行，
    skip 中的物体不再尝试。"""
    transport = FakeTransport([result(completed=["remote"], failed=[failure("block"), failure("bottle")]), result(completed=["block"])])
    agent = FakeAgent([action("replan_all", tasks=[{"pick": "remote", "place_in": "tray"}, {"pick": "ghost"},
                                                   {"pick": "block", "place_in": "tray", "colour": "red"}], skip=["bottle"])])
    out = sail.LegacyRunner(PLAN2, "c", agent_scope="batch", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert [t["pick"] for t in dos[1]["plan"]["tasks"]] == ["block"] and "colour" not in dos[1]["plan"]["tasks"][0]
    assert out["completed"] == ["block", "remote"] and out["failed"] == ["bottle"]
    notes = [json.loads(l) for l in open(tmp_path / next(p.name for p in tmp_path.iterdir() if p.suffix == ".jsonl"))]
    assert any(e["event"] == "recovery_batch_notes" for e in notes)


def test_batch_task_without_vla_switches_to_the_code_policy(tmp_path):
    """2026-12-03 18:13、18:33：Agent 在 replan_all 中省略 vla 并说明“本轮不再用 VLA”，此前按补丁合并保留了原任务的 vla，VLA 又执行了
    一次。现在列出的任务不写 vla 即改由程序抓取，写了 vla 的继续交给 VLA，没有列出的剩余物体按原任务（含 vla）再执行。"""
    plan = two_vla_plan()
    runner = sail.LegacyRunner(plan, "c", agent_scope="batch", agent=FakeAgent([]), transport=FakeTransport([]), out=tmp_path)
    tray = plan["tasks"][0]["place_in"]
    tasks, _, _ = runner._batch_plan({"tasks": [{"pick": "tablet", "place_in": tray, "slot": 7}]}, ["tablet", "tissue"])
    assert "vla" not in tasks[0] and tasks[1]["vla"] == "tissue"
    tasks, _, _ = runner._batch_plan({"tasks": [{"pick": "tablet", "place_in": tray, "vla": "tablet"}]}, ["tablet"])
    assert tasks[0]["vla"] == "tablet"
    assert "不写 vla 即改由程序抓取" in sail.BATCH_ACTION_MENU["replan_all"]["tasks"]


# ------------------------------------------------------------------ 条件 b：每件物体首次失败即由 Agent 介入一次（代替 Code 的内部重试）
def test_b_agent_action_runs_once_and_the_failed_object_does_not_block_the_rest(tmp_path):
    """某件第一次失败即停下交给 Agent；Agent 的动作只执行一次（AGENT_RECOVERY_MODE），再失败即该件失败，不再询问；其余物体照常继续。"""
    plan = copy.deepcopy(PLAN)
    plan["objects"].append({"name": "cup", "point": [500, 600], "height_cm": [8, 12]})
    plan["tasks"].append({"pick": "cup", "place_in": "tray"})
    transport = FakeTransport([
        result(failed=[failure(trigger="first_typed_failure")], recovery_mode="immediate"),
        result(failed=[failure(kind="missed_grasp", trigger="first_typed_failure")], recovery_mode="immediate"),
        result(completed=["cup"], recovery_mode="immediate"),
    ])
    agent = FakeAgent([action("change_slot", slot=2)])
    out = sail.LegacyRunner(plan, "b", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert [c["recovery_mode"] for c in dos] == ["immediate", sail.AGENT_RECOVERY_MODE, "immediate"]
    assert [t["pick"] for t in dos[2]["plan"]["tasks"]] == ["cup"]
    assert out["completed"] == ["cup"] and out["failed"] == ["block"] and out["agent_calls"] == {"block": 1}


def test_b_menu_has_no_direct_control_and_rejects_it(tmp_path):
    transport = FakeTransport([result(failed=[failure(trigger="first_typed_failure")], recovery_mode="immediate")])
    agent = FakeAgent([action("direct_control", goal="put block in tray")])
    out = sail.LegacyRunner(PLAN, "b", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    msg = json.loads(agent.messages[0][1]["content"][0]["text"].split("\n", 1)[1])
    assert "direct_control" not in msg["action_menu"] and "direct_control" not in msg["skill_cards"]
    assert out["failed"] == ["block"] and not any(c["cmd"] in ("move_tcp", "move_rel", "gripper") for c in transport.calls)


def test_two_vla_runs_in_one_do_each_get_their_own_decision(tmp_path, monkeypatch):
    """接管后 rb 继续执行后续各段：同一次 do 中平板被判定 stop（已停止 VLA）、纸巾被判定 done（VLA 不停止），两个判定各自生效。"""
    plan = two_vla_plan()
    t_tablet, t_tissue = plan["tasks"]
    segs = [vla_seg(t_tablet, "100000_tablet_1_obs"), vla_seg(t_tissue, "100100_tissue_1_obs")]
    rb_fail = {"name": "tablet", "kind": "vla", "error": "已在原处松开夹爪、两臂回 home"}
    transport = FakeTransport([result(completed=["tissue"], failed=[rb_fail], segments=segs)])

    def ping_transport(req):
        return {"out": str(tmp_path)} if req["cmd"] == "ping" else transport(req)

    decisions = [{"action": "stop", "reason": "铲子滑落", "run": "100000_tablet_1_obs", "vla_stopped": True},
                 {"action": "done", "reason": "纸巾已入盒", "run": "100100_tissue_1_obs", "vla_stopped": False}]

    class Monitor:
        completed, triggered, calls, takeovers = True, True, 5, 1

        def __init__(self, *args, **kw):
            self.decisions = decisions

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(sail, "VlaAgentMonitor", Monitor)
    runner = sail.LegacyRunner(plan, "c", agent_scope="item", agent=FakeAgent([]), transport=ping_transport, out=tmp_path / "out",
                             execute=True, vla_monitor=True)
    res = runner._execute(plan)
    assert "tissue" in runner.agent_verified and "tablet" not in runner.completed
    assert next(f for f in res["failed"] if f["name"] == "tablet")["trigger"] == sail.AGENT_MONITOR_STOP
    assert runner.vla_final_calls == 0 and runner.vla_monitor_takeovers == 1


# ------------------------------------------------------------------ 实验二：VLA 优先，VLA 失败后按登记表自动回退为程序抓取
def vla_failed(name, error="VLA 结束后仍在原位置（掩码重合度 0.9），已重试 1 次"):
    return {"name": name, "kind": "vla", "error": error}


def do_requests(transport):
    return [c for c in transport.calls if c["cmd"] == "do"]


def agent_payload(messages, key):
    """Agent 消息中含 key 的 JSON（调度器把输入写成单独一行 JSON，前面可能有一行说明）。"""
    for m in messages:
        parts = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        for part in parts:
            for line in (part.get("text") or "").splitlines() if part.get("type") == "text" else ():
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                if isinstance(data, dict) and key in data:
                    return data
    raise AssertionError(f"Agent 消息中没有 {key}")


def test_a_vla_failure_falls_back_to_the_code_policy_once(tmp_path):
    plan = two_vla_plan()
    plan["tasks"][1]["slot"] = 5
    transport = FakeTransport([result(completed=["tablet"]), result(failed=[vla_failed("tissue")]), result(completed=["tissue"])])
    out = sail.LegacyRunner(plan, "default", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True).run()
    dos = do_requests(transport)
    assert [[t["pick"] for t in d["plan"]["tasks"]] for d in dos] == [["tablet"], ["tissue"], ["tissue"]]   # 每项 VLA 一次 do
    assert dos[2]["recovery_mode"] == "internal"
    assert dos[2]["plan"]["tasks"] == [{"pick": "tissue", "place_in": "tray"}]          # 去掉 vla 与 VLA 的目标格，由程序分配
    assert out["completed"] == ["tablet", "tissue"] and out["failed"] == [] and out["experiment"] == 2
    assert out["vla_fallbacks"] == {"tissue": {"vla": "tissue", "ok": True, "called": True, "failure": {
        "failure_type": None, "trigger": None, "error": vla_failed("tissue")["error"]}}}
    assert out["vla_disabled"]["name"] == "tissue"


def test_a_fallback_failure_is_terminal_and_the_tablet_does_not_fall_back(tmp_path):
    """平板的 VLA 先失败：停用 VLA，纸巾包的 VLA 不再调用，直接回退为程序抓取（再失败即终止）；平板不回退。"""
    plan = two_vla_plan()
    transport = FakeTransport([result(failed=[vla_failed("tablet")]), result(failed=[failure("tissue")])])
    runner = sail.LegacyRunner(plan, "default", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    dos = do_requests(transport)
    assert [[t["pick"] for t in d["plan"]["tasks"]] for d in dos] == [["tablet"], ["tissue"]]
    assert "vla" not in dos[1]["plan"]["tasks"][0]
    assert out["failed"] == ["tablet", "tissue"] and out["vla_fallbacks"]["tissue"]["ok"] is False and "tablet" not in out["vla_fallbacks"]
    assert out["vla_fallbacks"]["tissue"]["called"] is False and out["vla_fallbacks"]["tissue"]["failure"]["trigger"] == sail.VLA_DISABLED
    events = [json.loads(line)["event"] for line in runner.log_path.read_text().splitlines()]
    assert "vla_failed_no_fallback" in events and "vla_fallback_start" in events and "vla_fallback_end" in events
    assert events.count("vla_disabled") == 1


def test_b_fallback_failure_goes_to_the_agent_with_the_code_task(tmp_path):
    plan = two_vla_plan()
    plan["tasks"] = plan["tasks"][1:]
    transport = FakeTransport([result(failed=[vla_failed("tissue")]),
                               result(failed=[failure("tissue", trigger="first_typed_failure")]),
                               result(completed=["tissue"])])
    agent = FakeAgent([action("change_slot", slot=3)])
    runner = sail.LegacyRunner(plan, "b", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    dos = do_requests(transport)
    assert [d["recovery_mode"] for d in dos] == ["immediate", "immediate", sail.AGENT_RECOVERY_MODE]
    assert all("vla" not in t for d in dos[1:] for t in d["plan"]["tasks"]) and dos[2]["plan"]["tasks"][0]["slot"] == 3
    assert out["completed"] == ["tissue"] and out["agent_calls"] == {"tissue": 1}
    # Agent 看到的是回退之后的失败与当前任务（程序抓取），失败历史含 VLA 与回退两轮
    assert [h["source"] for h in runner.failure_history["tissue"]] == ["code", "code", "agent"]


def test_c_batch_replans_the_fallback_object_but_not_the_tablet(tmp_path):
    plan = two_vla_plan()
    transport = FakeTransport([result(failed=[vla_failed("tablet")]), result(failed=[failure("tissue")])])
    agent = FakeAgent([action("give_up", reason="放不进")])
    out = sail.LegacyRunner(plan, "c", agent_scope="batch", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    assert len(do_requests(transport)) == 2 and out["failed"] == ["tablet", "tissue"]
    payload = agent_payload(agent.messages[0], "remaining")
    assert payload["remaining"] == ["tissue"]
    assert [t for t in payload["tasks"] if t["pick"] == "tissue"] == [{"pick": "tissue", "place_in": "tray"}]


def test_no_fallback_after_a_safety_stop(tmp_path):
    plan = two_vla_plan()
    plan["objects"].append({"name": "cup", "point": [300, 500]})
    plan["tasks"].append({"pick": "cup", "place_in": "tray"})
    err = {"name": "tissue", "error": "VLA 运行中触发急停", "vla": True, "holding": True}
    transport = FakeTransport([result(completed=["tablet"]), result(failed=[vla_failed("tissue")], error=err)])
    out = sail.LegacyRunner(plan, "default", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True).run()
    assert len(do_requests(transport)) == 2 and out["vla_fallbacks"] == {}      # 安全停止：不回退，其余物体也不再执行
    assert out["remaining"] == ["cup"]


def test_a_vla_chosen_by_the_agent_does_not_fall_back(tmp_path):
    plan = two_vla_plan()
    plan["tasks"] = [{"pick": "tissue", "place_in": "tray"}]
    transport = FakeTransport([result(failed=[failure("tissue", trigger="first_typed_failure")]), result(failed=[vla_failed("tissue")])])
    agent = FakeAgent([action("operation_skill", skill="tissue")])
    out = sail.LegacyRunner(plan, "b", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    dos = do_requests(transport)
    assert len(dos) == 2 and dos[1]["plan"]["tasks"][0]["vla"] == "tissue"
    assert out["failed"] == ["tissue"] and out["vla_fallbacks"] == {}


def test_experiment_one_does_not_fall_back(tmp_path):
    transport = FakeTransport([result(failed=[failure()])])
    out = sail.LegacyRunner(PLAN, "default", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True, allow_vla=False).run()
    assert len(do_requests(transport)) == 1 and out["experiment"] == 1 and out["vla_fallbacks"] == {}


def exp2_plan(*tasks, before=None):
    """托盘 tray（tray7）与各物体；tasks 为 (物体名, VLA 技能 id 或 None)。"""
    pts = {"tablet": [400, 600], "tissue": [700, 500], "power_bank": [450, 650], "block": [300, 600], "cup": [250, 500], "bottle": [200, 550]}
    plan = {"instruction": "把桌面上的东西放进收纳盒", "objects": [{"name": "tray", "point": [640, 520], "model": "tray7"}],
            "tasks": []}
    for name, vid in tasks:
        plan["objects"].append({"name": name, "point": pts[name]})
        plan["tasks"].append({"pick": name, "place_in": "tray", **({"vla": vid} if vid else {})})
    if before:
        plan["before"] = before
    return plan


def do_tasks(transport):
    return [[t["pick"] for t in d["plan"]["tasks"]] for d in do_requests(transport)]


def test_vla_tasks_run_first_one_do_each_then_the_rest_in_one_do(tmp_path):
    """2026-12-03 用户要求“先把 VLA 的物品跑完，再进行其它”：VLA 任务按 plan 的顺序逐项执行（每项一次 do），其余物体最后一次 do；
    VLA 放入的物体在其后的 do 中按登记表的目标格登记（平板 7 号格、高出沿口 3~15 cm，纸巾包 5 号格）。"""
    plan = exp2_plan(("block", None), ("tablet", "tablet"), ("cup", None), ("tissue", "tissue"))
    transport = FakeTransport([result(completed=["tablet"]), result(completed=["tissue"]), result(completed=["block", "cup"])])
    out = sail.LegacyRunner(plan, "default", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True).run()
    assert do_tasks(transport) == [["tablet"], ["tissue"], ["block", "cup"]]
    assert out["completed"] == ["block", "tablet", "cup", "tissue"] and out["vla_disabled"] is None
    objs = {o["name"]: o for o in do_requests(transport)[2]["plan"]["objects"]}
    assert objs["tablet"] == {"name": "tablet", "point": [640, 520], "inside": "tray", "inside_slot": 7, "height_cm": [3.0, 15.0]}
    assert objs["tissue"]["inside_slot"] == 5 and objs["tissue"]["height_cm"] == [0.0, 3.0]


def test_before_puts_a_blocking_object_into_the_vla_do_and_reserves_later_vla_slots(tmp_path):
    """before 要求先搬走的普通物体（例如压在平板上的积木）与该 VLA 任务同一次 do、排在它之前；该次 do 中预留其后 VLA 任务的目标格。
    普通物体放入的格（rb 返回的 occupancy）在其后的 do 中登记。"""
    plan = exp2_plan(("block", None), ("cup", None), ("tablet", "tablet"), ("tissue", "tissue"), before=[["block", "tablet"]])
    occ = {"tray": {"3": {"name": "block", "above_rim_cm": 2.0}}}
    transport = FakeTransport([result(completed=["block", "tablet"], occupancy=occ), result(completed=["tissue"]), result(completed=["cup"])])
    sail.LegacyRunner(plan, "default", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True).run()
    dos = do_requests(transport)
    assert do_tasks(transport) == [["block", "tablet"], ["tissue"], ["cup"]]
    assert dos[0]["plan"]["before"] == [["block", "tablet"]] and dos[2]["plan"]["before"] == []
    reserved = {o["name"]: o for o in dos[0]["plan"]["objects"]}["vla_reserved_tissue"]
    assert reserved["inside_slot"] == 5 and reserved["height_cm"] == [0, 0]
    objs = {o["name"]: o for o in dos[2]["plan"]["objects"]}
    assert objs["block"]["inside_slot"] == 3 and objs["block"]["height_cm"] == [0.0, 2.0] and objs["tablet"]["inside_slot"] == 7
    assert "vla_reserved_tissue" not in objs


def test_after_a_vla_failure_the_remaining_vla_tasks_are_not_called(tmp_path):
    """2026-12-03 21:03 实机：充电宝的 VLA 被判定停住不动并停止后，仍按 plan 调用了平板的 VLA（用户切到拖动模式中止）。
    现在第一次 VLA 失败即停用：平板（不回退）记为失败、不调用；纸巾包不调用 VLA，与充电宝一起回退为程序抓取，和其余物体同一次 do。"""
    plan = exp2_plan(("power_bank", "power_bank"), ("bottle", None), ("tablet", "tablet"), ("tissue", "tissue"))
    transport = FakeTransport([result(failed=[vla_failed("power_bank", "Agent 监测判定偏离并停止 VLA：停住不动")]),
                               result(completed=["power_bank", "bottle", "tissue"])])
    runner = sail.LegacyRunner(plan, "b", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert do_tasks(transport) == [["power_bank"], ["power_bank", "bottle", "tissue"]]
    assert all("vla" not in t and "slot" not in t for t in do_requests(transport)[1]["plan"]["tasks"])
    assert out["completed"] == ["power_bank", "bottle", "tissue"] and out["failed"] == ["tablet"] and out["agent_calls"] == {}
    assert out["vla_disabled"]["name"] == "power_bank"
    assert out["vla_fallbacks"]["power_bank"]["called"] is True and out["vla_fallbacks"]["tissue"]["called"] is False
    hist = runner.failure_history["tablet"]
    assert hist[-1]["trigger"] == sail.VLA_DISABLED and "power_bank 的 VLA 已失败" in hist[-1]["error"]


def test_agent_cannot_choose_vla_after_a_vla_failure(tmp_path):
    """VLA 停用后 Agent 的动作表与技能卡片不含 VLA，仍选择 operation_skill 时为无效动作，不再执行 VLA。"""
    plan = exp2_plan(("tissue", "tissue"))
    transport = FakeTransport([result(failed=[vla_failed("tissue")]), result(failed=[failure("tissue", trigger="first_typed_failure")])])
    agent = FakeAgent([action("operation_skill", skill="tissue")])
    out = sail.LegacyRunner(plan, "b", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    msg = agent_payload(agent.messages[0], "action_menu")
    assert "operation_skill" not in msg["action_menu"] and "vla" not in msg["skill_cards"]
    assert len(do_requests(transport)) == 2 and out["failed"] == ["tissue"]


def test_vla_judged_done_by_the_agent_is_registered_in_its_slot(tmp_path):
    """V0 结束判定完成的 VLA 物体：在其后的 do 中按登记表的目标格登记（此前记为 None、不再登记，后续 do 可能把物体放进该格）。"""
    plan = exp2_plan(("tablet", "tablet"), ("block", None))
    transport = FakeTransport([result(completed=["tablet"], segments=[{"kind": "vla", "task": plan["tasks"][0]}]), result(completed=["block"])])
    agent = FakeAgent([action("done", reason="平板已在 7 号格")])
    sail.LegacyRunner(plan, "c", agent_scope="batch", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    objs = {o["name"]: o for o in do_requests(transport)[1]["plan"]["objects"]}
    assert objs["tablet"]["inside"] == "tray" and objs["tablet"]["inside_slot"] == 7


def test_vla_refused_at_precheck_disables_vla_and_falls_back(tmp_path):
    """VLA 模型服务不可用（do 在 precheck 被拒绝，提示含 VLA）：视为 VLA 失败，回退为程序抓取。此前整个 do 被拒绝、不回退。"""
    plan = exp2_plan(("tissue", "tissue"), ("cup", None))
    errs = ["VLA 模型服务 ws://localhost:8767 无法连接：先在机械臂上位机运行 vla/start_model.sh"]
    transport = FakeTransport([rejected("precheck", errs, plan={**plan, "tasks": plan["tasks"][:1]}), result(completed=["tissue", "cup"])])
    out = sail.LegacyRunner(plan, "default", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True).run()
    assert do_tasks(transport) == [["tissue"], ["tissue", "cup"]] and out["completed"] == ["tissue", "cup"]
    assert out["vla_disabled"]["name"] == "tissue" and out["vla_fallbacks"]["tissue"]["ok"] is True


def test_vla_skill_cards_state_the_fallback():
    cards = sail.LegacyRunner.skill_cards()["vla"]
    assert "自动回退为程序抓取" in cards["tissue"]["on_failure"] and "自动回退为程序抓取" in cards["power_bank"]["on_failure"]
    assert cards["tablet"]["on_failure"] == "不回退，记为失败"


# ------------------------------------------------------------------ 实验二：VLA 失败后停止本次执行，由 run_task.sh 确认后重新规划（vla_replan）
def events_of(runner):
    return [json.loads(line) for line in runner.log_path.read_text().splitlines()]


@pytest.mark.parametrize("condition", ["default", "b", "c"])
def test_vla_replan_stops_after_the_first_vla_failure(tmp_path, condition):
    """2026-12-03 用户要求“VLA 失败后弹窗，确认后重新规划，按原有的 a/b/c/d 执行（不再调用 VLA）”：第一次 VLA 失败后本次执行即停止，
    不回退为程序抓取、不执行其余物体、不调用 Agent；两臂空载回 home；结果列出失败的物体与全部剩余物体。"""
    plan = exp2_plan(("power_bank", "power_bank"), ("bottle", None), ("tablet", "tablet"), ("tissue", "tissue"))
    transport = FakeTransport([result(failed=[vla_failed("power_bank", "Agent 监测判定偏离并停止 VLA：取物失败")])])
    runner = sail.LegacyRunner(plan, condition, agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True, vla_replan=True)
    out = runner.run()
    assert do_tasks(transport) == [["power_bank"]]
    assert [c["arms"] for c in transport.calls if c["cmd"] == "home"] == [["left", "right"]]
    assert out["vla_replan"]["name"] == "power_bank" and "取物失败" in out["vla_replan"]["error"]
    assert out["completed"] == [] and out["failed"] == [] and out["remaining"] == ["power_bank", "bottle", "tablet", "tissue"]
    assert out["vla_fallbacks"] == {} and out["agent_calls"] == {}
    ev = [e for e in events_of(runner) if e["event"] == "vla_replan_requested"]
    assert len(ev) == 1 and ev[0]["not_run"] == ["bottle", "tablet", "tissue"]
    assert "vla_replan_requested" in sail.LegacyRunner.NOTE_EVENTS


def test_vla_replan_keeps_what_earlier_vla_tasks_and_their_predecessors_completed(tmp_path):
    """平板（before 要求先搬走积木）完成后纸巾包的 VLA 失败：已完成的不在剩余物体中，其余普通物体没有执行。"""
    plan = exp2_plan(("block", None), ("tablet", "tablet"), ("tissue", "tissue"), ("cup", None), before=[["block", "tablet"]])
    transport = FakeTransport([result(completed=["block", "tablet"]), result(failed=[vla_failed("tissue")])])
    out = sail.LegacyRunner(plan, "default", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True, vla_replan=True).run()
    assert do_tasks(transport) == [["block", "tablet"], ["tissue"]]
    assert out["completed"] == ["block", "tablet"] and out["remaining"] == ["tissue", "cup"] and out["vla_replan"]["name"] == "tissue"


def test_vla_replan_also_follows_a_precheck_refusal(tmp_path):
    """VLA 模型服务不可用（do 在 precheck 被拒绝）同样视为 VLA 失败：停止并交给重新规划。"""
    plan = exp2_plan(("tissue", "tissue"), ("cup", None))
    errs = ["VLA 模型服务 ws://localhost:8767 无法连接：先在机械臂上位机运行 vla/start_model.sh"]
    transport = FakeTransport([rejected("precheck", errs, plan={**plan, "tasks": plan["tasks"][:1]})])
    out = sail.LegacyRunner(plan, "default", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True, vla_replan=True).run()
    assert do_tasks(transport) == [["tissue"]] and out["vla_replan"]["name"] == "tissue" and out["remaining"] == ["tissue", "cup"]


def test_vla_replan_is_not_requested_after_a_safety_stop(tmp_path):
    """VLA 急停或放下失败（error 带 holding，机械臂可能夹着物体）：按安全停止处理，不请求重新规划。"""
    plan = exp2_plan(("tissue", "tissue"), ("cup", None))
    err = {"name": "tissue", "error": "VLA 运行中触发急停", "vla": True, "holding": True}
    transport = FakeTransport([result(failed=[vla_failed("tissue")], error=err)])
    out = sail.LegacyRunner(plan, "b", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True, vla_replan=True).run()
    assert out["vla_replan"] is None and out["failed"] == ["tissue"] and len(do_requests(transport)) == 1


def test_vla_replan_without_a_vla_failure_runs_as_before(tmp_path):
    plan = exp2_plan(("tablet", "tablet"), ("cup", None))
    transport = FakeTransport([result(completed=["tablet"]), result(completed=["cup"])])
    out = sail.LegacyRunner(plan, "default", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True, vla_replan=True).run()
    assert do_tasks(transport) == [["tablet"], ["cup"]] and out["completed"] == ["tablet", "cup"] and out["vla_replan"] is None


TRAY_ERR = ("tray：位姿不可信，不登记（头部掩码与模型外形投影的重合度 0.17，低于 0.5；两条臂的腕部对齐都未采用（…））；"
            "核对 tray 的 point（头部图像像素）[640, 520] 是否落在它上面、text 是否能分割到它（头部图像 s001）")


def _plan_with_cup():
    plan = copy.deepcopy(PLAN)
    plan["objects"].append({"name": "cup", "point": [500, 600], "height_cm": [8, 12]})
    plan["tasks"].append({"pick": "cup", "place_in": "tray"})
    return plan


def test_b_agent_corrects_the_tray_point_and_the_rest_rerun_without_asking(tmp_path):
    """2026-12-04：托盘位姿不可信时 do 在 resolve 阶段被拒绝，全部任务物体各得到一条同样的失败。Agent 经 replan.other_objects 改正
    托盘的 point 后，同一原因被拒绝的其余物体不再逐件询问 Agent，下一轮按改正后的 plan 再执行。"""
    plan = _plan_with_cup()
    transport = FakeTransport([
        rejected("resolve", [TRAY_ERR], plan=plan),
        result(completed=["block"], recovery_mode="immediate"),
        result(completed=["cup"], recovery_mode="immediate"),
    ])
    agent = FakeAgent([action("replan", other_objects=[{"name": "tray", "point": [500, 540], "text": ["organizer"]}])])
    runner = sail.LegacyRunner(plan, "b", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["completed"] == ["block", "cup"] and out["agent_calls"] == {"block": 1}
    msg = json.loads(agent.messages[0][1]["content"][0]["text"].split("\n", 1)[1])
    assert msg["other_objects"] == [{"name": "tray", "point": [500, 542], "model": "tray7"}]
    assert "replan.other_objects" in msg["action_fields"] and "other_objects" in msg["action_menu"]["replan"]
    dos = [c for c in transport.calls if c["cmd"] == "do"]
    assert [[t["pick"] for t in d["plan"]["tasks"]] for d in dos] == [["block", "cup"], ["block"], ["cup"]]
    for d in dos[1:]:
        tray = next(o for o in d["plan"]["objects"] if o["name"] == "tray")
        assert tray["point"] == [640, 518] and tray["text"] == ["organizer"]
    events = [json.loads(x) for x in runner.log_path.read_text(encoding="utf-8").splitlines()]
    assert [e["name"] for e in events if e["event"] == "recovery_deferred"] == ["cup"]
    assert any(e["event"] == "other_object_patched" and e["object"] == "tray" for e in events)


def test_b_tray_fix_rejected_again_does_not_defer_the_rest(tmp_path):
    """改正后的 do 仍因托盘被拒绝：改正不算数，其余物体照常各自询问 Agent。"""
    plan = _plan_with_cup()
    transport = FakeTransport([
        rejected("resolve", [TRAY_ERR], plan=plan),
        rejected("resolve", [TRAY_ERR], plan={"tasks": [{"pick": "block", "place_in": "tray"}]}),
    ])
    agent = FakeAgent([action("replan", other_objects=[{"name": "tray", "point": [500, 540]}]), action("give_up", reason="托盘找不到")])
    runner = sail.LegacyRunner(plan, "b", agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["failed"] == ["block", "cup"] and out["agent_calls"] == {"block": 1, "cup": 1}
    assert runner.fixed_others == set()


def test_replan_other_objects_only_changes_point_or_text_of_objects_not_being_moved(tmp_path):
    """当前物体（要搬运的）不能经 other_objects 修改；不搬运的物体只能改 point、text。无效时不执行、反馈给 Agent。"""
    transport = FakeTransport([rejected("resolve", [TRAY_ERR])])
    agent = FakeAgent([action("replan", other_objects=[{"name": "block", "point": [300, 300]}]),
                       action("replan", other_objects=[{"name": "tray", "height_cm": [0, 5]}])])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="item", max_calls_per_item=2, agent=agent, transport=transport, out=tmp_path, execute=True)
    out = runner.run()
    assert out["failed"] == ["block"] and len([c for c in transport.calls if c["cmd"] == "do"]) == 1
    second = json.loads(agent.messages[1][1]["content"][0]["text"].split("\n", 1)[1])
    assert second["failure"]["type"] == "agent_action_invalid" and "name 须为 other_objects 中的物体" in second["failure"]["error"]
    assert next(o for o in runner.plan["objects"] if o["name"] == "tray")["point"] == [640, 520]
    events = [json.loads(x) for x in runner.log_path.read_text(encoding="utf-8").splitlines()]
    last = [e for e in events if e["event"] == "recovery_action_result"][-1]
    assert "只能改 point、text" in last["error"]


def test_replan_all_can_correct_the_tray_point(tmp_path):
    """条件 c 的整体重新规划（--agent-scope batch）：objects 中可以改不搬运的托盘的 point（此前已支持，说明中写明）。"""
    transport = FakeTransport([rejected("resolve", [TRAY_ERR]), result(completed=["block"], recovery_mode=sail.BATCH_RECOVERY_MODE)])
    agent = FakeAgent([action("replan_all", tasks=[{"pick": "block"}], objects=[{"name": "tray", "point": [500, 540]}])])
    out = sail.LegacyRunner(PLAN, "c", agent_scope="batch", agent=agent, transport=transport, out=tmp_path, execute=True).run()
    assert out["completed"] == ["block"]
    tray = next(o for o in [c for c in transport.calls if c["cmd"] == "do"][-1]["plan"]["objects"] if o["name"] == "tray")
    assert tray["point"] == [640, 518]


# ------------------------------------------------------------------ 实验二：VLA 先行（vla_first，run_task.sh --vla；2026-12-04）
def first_vla_seg(vid, ok, error=None):
    return {"kind": "vla", "task": {"pick": vid, "place_in": "tray7", "vla": vid},
            "result": {"vla": vid, "name": vid, "ok": ok, "verified": "unknown" if ok else None, "error": error,
                       "attempts": [{"result": "done" if ok else "timeout", "reason": "x"}]}}


@pytest.mark.parametrize("condition", ["default", "b", "c"])
def test_vla_first_runs_the_given_vla_tasks_without_a_plan(tmp_path, condition):
    """2026-12-04 用户要求“vla 模式不用写 plan，直接调用 vla，vla 结束后人工确认再写 plan”：一次 vla_run 按顺序执行给出的任务，
    不发送 do、不调用 Agent（VLA 是否放好由操作员确认），结束后两臂回 home；summary 的 vla_first 列出各项结果。"""
    res = result(completed=["tablet"], failed=[vla_failed("power_bank", "VLA 超时")],
                 segments=[first_vla_seg("tablet", True), first_vla_seg("power_bank", False, "VLA 超时")])
    transport = FakeTransport([res])
    out = sail.LegacyRunner({"instruction": "整理桌面"}, condition, agent=FakeAgent([]), transport=transport, out=tmp_path,
                          execute=True, vla_first=["tablet", "power_bank"]).run()
    runs = [c for c in transport.calls if c["cmd"] in ("do", "vla_run")]
    assert [(c["cmd"], c["vla"], c["vla_observe"]) for c in runs] == [("vla_run", ["tablet", "power_bank"], False)]
    assert [(i["vla"], i["ok"], i["attempted"], i["error"]) for i in out["vla_first"]] == [
        ("tablet", True, True, None), ("power_bank", False, True, "VLA 超时")]
    assert out["safety_stop"] is False and out["completed"] == ["tablet"] and out["failed"] == ["power_bank"]
    assert out["agent_calls"] == {} and [c["arms"] for c in transport.calls if c["cmd"] == "home"] == [["left", "right"]]


def test_vla_first_safety_stop_does_not_go_home(tmp_path):
    """VLA 急停或放下失败（error 带 holding，机械臂可能夹着物体）：不回 home，summary 的 safety_stop 为 True（run_task.sh 不弹窗）。"""
    err = {"name": "tablet", "error": "VLA 运行中触发急停", "vla": True, "holding": True}
    transport = FakeTransport([result(failed=[vla_failed("tablet", "急停")], error=err, segments=[first_vla_seg("tablet", False, "急停")])])
    out = sail.LegacyRunner({"instruction": "x"}, "default", transport=transport, out=tmp_path, execute=True, vla_first=["tablet"]).run()
    assert out["safety_stop"] is True and not any(c["cmd"] == "home" for c in transport.calls)


class VerifyTransport(FakeTransport):
    """vla_verify 按 checks 返回各任务的目标格核对结果；checks 为异常时抛出（模拟 rb_server 出错）。"""
    def __init__(self, results, checks):
        super().__init__(results)
        self.checks = checks

    def __call__(self, req):
        if req["cmd"] == "vla_verify":
            self.calls.append(copy.deepcopy(req))
            if isinstance(self.checks, Exception):
                raise self.checks
            return {"snap_id": "s009", "results": {v: self.checks[v] for v in req["vla"]}}
        return super().__call__(req)


def test_vla_first_verify_registers_only_checked_tasks(tmp_path):
    """-y（sail.py --vla-verify）：VLA 报告完成的任务优先用已有的核对（监测判定完成 agent、rb 掩码核对 mask），其余做一次目标格核对
    （回 home 之后）；vla_verified 只列出经过核对的任务。核对不通过、无法核对与 VLA 报告失败的任务不列出。"""
    segs = [first_vla_seg("tablet", True), first_vla_seg("power_bank", True), first_vla_seg("tissue", True)]
    segs[2]["result"]["verified"] = "moved"
    res = result(completed=["tablet", "power_bank", "tissue"], segments=segs)
    transport = VerifyTransport([res], {"tablet": {"in_slot": True, "overlap": 0.9, "why": "7 号格内看到"},
                                        "power_bank": {"in_slot": None, "overlap": None, "why": "朝向不确定"}})
    out = sail.LegacyRunner({"instruction": "整理桌面"}, "default", transport=transport, out=tmp_path, execute=True,
                          vla_first=["tablet", "power_bank", "tissue"], vla_verify=True).run()
    cmds = [c["cmd"] for c in transport.calls]
    assert cmds.index("home") < cmds.index("vla_verify")
    assert [c["vla"] for c in transport.calls if c["cmd"] == "vla_verify"] == [["tablet", "power_bank"]]
    assert {i["vla"]: i["verified_by"] for i in out["vla_first"]} == {"tablet": "slot", "power_bank": None, "tissue": "mask"}
    assert out["vla_verified"] == ["tablet", "tissue"] and out["homed"] is True


def test_vla_first_verify_prefers_the_monitor_and_tolerates_server_errors(tmp_path):
    """监测判定完成的任务不再做目标格核对；rb_server 的核对出错时按无法核对处理（不登记），VLA 先行照常结束。"""
    res = result(completed=["tablet", "power_bank"], segments=[first_vla_seg("tablet", True), first_vla_seg("power_bank", True)])
    transport = VerifyTransport([res], sail.SailError("vla_verify 失败：分割服务不可用"))
    runner = sail.LegacyRunner({"instruction": "整理桌面"}, "c", agent=FakeAgent([]), transport=transport, out=tmp_path, execute=True,
                             vla_first=["tablet", "power_bank"], vla_verify=True)
    runner.agent_verified.add("tablet")
    out = runner.run()
    assert [c["vla"] for c in transport.calls if c["cmd"] == "vla_verify"] == [["power_bank"]]
    assert out["vla_verified"] == ["tablet"] and out["vla_first"][1]["verified_by"] is None


def test_vla_first_without_verify_does_not_check_and_reports_homed(tmp_path):
    """不给 vla_verify（操作员确认）时不做目标格核对；两臂回 home 成功时 homed 为 True，run_task.sh 据此不再重复回 home。"""
    transport = FakeTransport([result(completed=["tablet"], segments=[first_vla_seg("tablet", True)])])
    out = sail.LegacyRunner({"instruction": "x"}, "default", transport=transport, out=tmp_path, execute=True, vla_first=["tablet"]).run()
    assert not any(c["cmd"] == "vla_verify" for c in transport.calls)
    assert out["homed"] is True and out["vla_verified"] == [] and out["vla_first"][0]["verified_by"] is None


def test_vla_first_homed_is_false_when_an_arm_holds_something(tmp_path):
    class Holding(FakeTransport):
        def __call__(self, req):
            if req["cmd"] == "state":
                self.calls.append(copy.deepcopy(req))
                return {"left": {"gripper": {"force_n": 2.0}}, "right": {"gripper": {"force_n": 0.0}}}
            return super().__call__(req)

    transport = Holding([result(completed=["tablet"], segments=[first_vla_seg("tablet", True)])])
    out = sail.LegacyRunner({"instruction": "x"}, "default", transport=transport, out=tmp_path, execute=True, vla_first=["tablet"]).run()
    assert out["homed"] is False and [c["arms"] for c in transport.calls if c["cmd"] == "home"] == [["right"]]


def test_vla_first_rejects_unknown_tasks_and_condition_a(tmp_path):
    with pytest.raises(ValueError, match="没有登记"):
        sail.LegacyRunner({"instruction": "x"}, "default", out=tmp_path, vla_first=["laptop"])
    with pytest.raises(ValueError, match="全程直控不支持"):
        sail.LegacyRunner({"instruction": "x"}, "a", out=tmp_path, vla_first=["tablet"])
    with pytest.raises(ValueError, match="允许 VLA"):
        sail.LegacyRunner({"instruction": "x"}, "default", out=tmp_path, vla_first=["tablet"], allow_vla=False)


def test_vla_first_cli_needs_no_plan(tmp_path, monkeypatch, capsys):
    """--vla-first 不需要 --plan；不带 --execute 时不调用机械臂。没有 --vla-first 时仍须给出 --plan。"""
    monkeypatch.setattr(sys, "argv", ["sail.py", "--vla-first", "tablet,power_bank", "--instruction", "整理桌面",
                                      "--condition", "default", "--out", str(tmp_path / "o")])
    assert sail.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["vla_first"] == [] and "需要 --execute" in out["note"]
    monkeypatch.setattr(sys, "argv", ["sail.py", "--condition", "default", "--out", str(tmp_path / "p")])
    with pytest.raises(SystemExit):
        sail.main()
