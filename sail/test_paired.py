"""配对调度、技能分配与布局复用的离线回归。"""
import json

import cv2
import numpy as np
import pytest

import paired_layout
import sail
import select_skills
from test_sail import FakeAgent, FakeTransport, PLAN, _two_objects_plan, action, failure, result


def failed(name, count):
    event = failure(name, trigger="first_typed_failure" if count == 1 else "internal_recovery_once_failed")
    event["details"]["internal_attempts"] = [{"seq": i + 1, "error": f"{name}-{i}"} for i in range(count)]
    return result(failed=[event], error=event)


def final():
    return action("final_check", verdicts=[])


@pytest.mark.parametrize("condition", ["a", "b", "c"])
def test_two_failures(condition, tmp_path):
    count = 1 if condition == "a" else 2
    initial = "abc_first" if condition == "a" else "abc_once"
    block, cup = failed("block", count), failed("cup", count)
    block_ok, cup_ok = result(["block"]), result(["cup"])
    if condition == "b":
        responses = [block, cup, block_ok, cup_ok]
        modes = [initial, initial, "abc_first", "abc_first"]
    else:
        responses = [block, block_ok, cup, cup_ok]
        retry = "abc_once" if condition == "a" else "abc_first"
        modes = [initial, retry, initial, retry]
    transport = FakeTransport(responses)
    agent = FakeAgent([action("replan"), action("replan"), final()])
    runner = sail.SailRunner(_two_objects_plan(), condition, agent, transport, tmp_path, execute=True)
    out = runner.run()
    assert out["completed"] == ["block", "cup"] and not out["failed"]
    assert out["condition"] == condition and out["condition_scheme"] == "20261212"
    assert out["item_requests"] == {"block": 1, "cup": 1} and out["final_check"]["called"]
    assert out["agent_scope"] == "item"
    assert out["recovery_requests"] == 2
    assert sum(out["agent_calls"].values()) == len(agent.messages) == 3
    assert out["agent_calls"]["final_check"] == 1
    assert out["final_check"]["retry_allowed"] == []
    assert [r["recovery_mode"] for r in transport.calls if r["cmd"] == "do"] == modes
    reports = {}
    for name, messages in zip(("block", "cup"), agent.messages[:2]):
        payload = json.loads(messages[1]["content"][0]["text"])
        assert set(payload["action_menu"]) == {"replan", "change_slot", "give_up"}
        assert list(payload["failures"]) == [name]
        assert next(t for t in payload["task_status"] if t["name"] == name)["status"] == "current"
        reports.update(payload["failures"])
    for name in ("block", "cup"):
        assert [a["error"] for a in reports[name]["attempts"]] == [f"{name}-{i}" for i in range(count)]


@pytest.mark.parametrize("condition", ["a", "b", "c"])
def test_one_final_check_on_success(condition, tmp_path):
    agent = FakeAgent([final()])
    transport = FakeTransport([result(["block"])])
    out = sail.SailRunner(PLAN, condition, agent, transport, tmp_path, execute=True).run()
    assert len(agent.messages) == 1 and out["agent_calls"] == {"final_check": 1}
    assert out["item_requests"] == {} and out["recovery_requests"] == 0


@pytest.mark.parametrize("invalid", [action("move_blocker", blocker="block", place_in="tray"),
                                     action("replan", task={"pick": "tray"}), action("operation_skill", skill="tablet"),
                                     action("decide", decisions=[])])
def test_reject_out_of_menu_or_bad_targets(tmp_path, invalid):
    transport = FakeTransport([failed("block", 1)])
    agent = FakeAgent([invalid, final()])
    out = sail.SailRunner(PLAN, "b", agent, transport, tmp_path, execute=True).run()
    assert out["failed"] == ["block"]
    assert json.loads(agent.messages[0][1]["content"][0]["text"])["failures"]["block"]["attempt_count"] == 1


def test_holding_during_recovery_interrupts_remaining_items(tmp_path):
    transport = FakeTransport([failed("block", 2), failed("cup", 2), result(error={"holding": True})])
    agent = FakeAgent([action("replan")])
    with pytest.raises(sail.SailError):
        sail.SailRunner(_two_objects_plan(), "b", agent, transport, tmp_path, execute=True).run()
    assert transport.calls[-1]["cmd"] == "do"


def test_layout_lock(tmp_path):
    layout = tmp_path / "L1"
    head = tmp_path / "head.png"
    cv2.imwrite(str(head), np.zeros((240, 320, 3), dtype=np.uint8))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(PLAN))
    config = paired_layout.settings(PLAN["instruction"], ["0","0.2"])
    paired_layout.freeze(layout, tmp_path, head, head, config, "", "")
    paired_layout.check_scene(layout, tmp_path, "initial", head)
    assert (layout / "shared_plan.json").read_bytes() == plan.read_bytes()
    with pytest.raises(ValueError):
        paired_layout.check_settings(layout, dict(config, options=["0.1"]))
    with pytest.raises(ValueError):
        paired_layout.freeze(layout, tmp_path, head, head, config, "tablet", "")
    cv2.imwrite(str(head), np.full((240, 320, 3), 255, dtype=np.uint8))
    with pytest.raises(ValueError):
        paired_layout.check_scene(layout, tmp_path, "script", head)
    plan.write_text("{}")
    with pytest.raises(ValueError):
        paired_layout.freeze(layout, tmp_path, head, head, config, "", "")
    (layout / "shared_plan.json").write_text("{}")
    with pytest.raises(ValueError):
        paired_layout.check_settings(layout, config)


def test_vla_runs_share_initial_tasks_only(tmp_path):
    layout = tmp_path / "vla"
    head = tmp_path / "head.png"
    cv2.imwrite(str(head), np.zeros((240, 320, 3), dtype=np.uint8))
    config = paired_layout.settings(PLAN["instruction"], ["1", "0.2"])
    paired_layout.register(layout, tmp_path, head, head, config, "tablet")
    hashes = set()
    for i, placed in enumerate(["tablet", "", "tablet"]):
        run = tmp_path / str(i)
        run.mkdir()
        plan = json.loads(json.dumps(PLAN))
        plan["objects"][1]["point"][0] += 5 * i
        (run / "plan.json").write_text(json.dumps(plan))
        script_head = run / "script.png"
        cv2.imwrite(str(script_head), np.full((240, 320, 3), 90 * i, dtype=np.uint8))
        paired_layout.freeze(layout, run, head, script_head, config, "tablet", placed)
        record = json.loads((run / "pair.json").read_text())
        assert record["placed"] == placed
        hashes.add(record["plan_sha256"])
    assert len(hashes) == 3
    assert not (layout / "shared_plan.json").exists() and not (layout / "script.png").exists()
    with pytest.raises(ValueError):
        paired_layout.register(layout, tmp_path, head, head, config, "power_bank")


@pytest.mark.parametrize("condition", ["b", "c"])
def test_one_failure_includes_no_retry_reason(condition, tmp_path):
    first = failed("block", 1)
    first["failed"][0]["details"]["once_recovery"] = "无可达的替代手臂"
    agent = FakeAgent([action("give_up"), final()])
    transport = FakeTransport([first])
    out = sail.SailRunner(PLAN, condition, agent, transport, tmp_path, execute=True).run()
    info = json.loads(agent.messages[0][1]["content"][0]["text"])["failures"]["block"]
    assert info["attempt_count"] == 1 and info["no_retry_reason"] == "无可达的替代手臂"
    assert "give_up" in out["final_check"]["retry_not_allowed"]["block"]


@pytest.mark.parametrize("condition", ["a", "b", "c"])
def test_final_check_only_retries_confirmed_omissions_once(condition, tmp_path):
    miss = failed("block", 1 if condition == "a" else 2)
    ok = result(["cup"])
    transport = FakeTransport([miss, ok, result(["cup"])])
    agent = FakeAgent([action("give_up"), action("final_check", verdicts={"block": False, "cup": False},
                                                retry=[{"pick": "block"}, {"pick": "cup"}, {"pick": "cup"}])])
    out = sail.SailRunner(_two_objects_plan(), condition, agent, transport, tmp_path, execute=True).run()
    assert out["final_check"]["retry_result"] == {"cup": "completed"}
    assert out["failed"] == ["block"]
    assert [c["recovery_mode"] for c in transport.calls if c["cmd"] == "do"][-1] == "abc_first"


def test_final_check_unknown_cannot_retry(tmp_path):
    agent = FakeAgent([action("final_check", verdicts={"block": None}, retry=[{"pick":"block"}])])
    transport = FakeTransport([result(["block"])])
    out = sail.SailRunner(PLAN, "b", agent, transport, tmp_path, execute=True).run()
    assert out["final_check"]["retry"] == []


def test_skill_selection_only_from_available_cards(tmp_path):
    agent = FakeAgent([action("select_skills", skills=["tablet"]), action("select_skills", skills=["tissue"])])
    agent.model = "test"
    assert select_skills.select(agent, "整理桌面", {}, ["tablet"], tmp_path) == ["tablet"]
    with pytest.raises(ValueError):
        select_skills.select(agent, "整理桌面", {}, ["tablet"], tmp_path)



@pytest.mark.parametrize("condition", ["a", "b", "c"])
def test_vla_first_monitor_for_all_conditions(condition, tmp_path, monkeypatch):
    from test_sail import first_vla_seg
    transport = FakeTransport([result(completed=["tablet"], segments=[first_vla_seg("tablet", True)])])
    def send(req):
        return {"out": str(tmp_path)} if req["cmd"] == "ping" else transport(req)

    kwargs = dict(agent=FakeAgent([]), transport=send, out=tmp_path, execute=True, vla_first=["tablet"])
    with pytest.raises(ValueError, match="VLA 监测"):
        sail.SailRunner({}, condition, **kwargs)
    with pytest.raises(ValueError, match="VLA 监测"):
        sail.SailRunner({}, condition, vla_monitor=True, vla_monitor_perceive=False, **kwargs)
    monkeypatch.setattr(sail.VlaAgentMonitor, "start", lambda self: None)
    monkeypatch.setattr(sail.VlaAgentMonitor, "stop", lambda self: None)
    runner = sail.SailRunner({}, condition, vla_monitor=True, **kwargs)
    runner.run()
    assert [c["vla_observe"] for c in transport.calls if c["cmd"] == "vla_run"] == [True]
    assert not any(c["cmd"] == "do" for c in transport.calls)
