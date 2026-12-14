import json
import pytest
import sail
import trial_metrics as tm
from test_paired import failed, final
from test_sail import FakeTransport, FakeAgent, PLAN, action, result


def perform(tmp_path, condition, results, actions):
    agent = FakeAgent(actions + [final()])
    transport = FakeTransport(results)
    out = sail.SailRunner(PLAN, condition, agent, transport, tmp_path / "exec", execute=True,
                          trial_id="t_" + condition, layout_id="L").run()
    modes = [req["recovery_mode"] for req in transport.calls if req["cmd"] == "do"]
    assert out["agent_calls"]["final_check"] == 1
    return out, modes


def attempt(count, success):
    res = result(["block"]) if success else failed("block", count)
    res["picks"] = [{"name": "block"}] * count
    return res


@pytest.mark.parametrize("condition", ["a", "b", "c"])
@pytest.mark.parametrize("success", [True, False])
def test_three_attempts_and_correct_credit(tmp_path, condition, success):
    early = condition == "a"
    out, modes = perform(tmp_path, condition, [attempt(1 if early else 2, False),
                                             attempt(2 if early else 1, success)], [action("replan")])
    assert modes == (["abc_first", "abc_once"] if early else ["abc_once", "abc_first"])
    seq = out["attempts_by_item"]["block"]
    assert [a["stage"] for a in seq] == (["first", "agent", "internal"] if early else ["first", "internal", "agent"])
    assert [a["success"] for a in seq] == [False, False, success]
    m = out["metrics"]
    assert m["first_attempt"]["rate"] == 0
    assert m["internal_recovery"]["rate"] == int(early and success)
    assert m["agent_recovery"]["rate"] == int(not early and success)
    assert m["agent_intervention_count"] == 1
    assert m["script_item"]["rate"] == int(success)


def test_a_direct_success(tmp_path):
    out, _ = perform(tmp_path, "a", [attempt(1, False), attempt(1, True)], [action("change_slot", slot=2)])
    assert out["metrics"]["internal_recovery"]["rate"] is None
    assert out["metrics"]["agent_recovery"]["rate"] == 1


def test_no_retry_or_agent_attempt_on_give_up(tmp_path):
    miss = attempt(1, False)
    miss["retried"] = ["block"]
    out, modes = perform(tmp_path, "c", [miss], [action("give_up")])
    assert modes == ["abc_once"]
    assert out["metrics"]["agent_intervention_count"] == 1
    assert out["metrics"]["agent_recovery"]["rate"] is None
    assert out["metrics"]["internal_recovery"]["rate"] is None


def test_a_no_extra_recovery_for_final_check(tmp_path):
    transport = FakeTransport([attempt(1, True), attempt(1, False)])
    agent = FakeAgent([action("final_check", verdicts={"block": False}, retry=[{"pick": "block"}])])
    out = sail.SailRunner(PLAN, "a", agent, transport, tmp_path, execute=True).run()
    assert [r["recovery_mode"] for r in transport.calls if r["cmd"] == "do"] == ["abc_first", "abc_first"]
    m = out["metrics"]
    assert m["first_attempt"]["rate"] == 1 and m["script_item"]["rate"] == 0
    assert m["final_retry"]["rate"] == 0 and m["agent_intervention_count"] == 0


def write(path, data):
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("with_vla", [False, True])
def test_record_and_review(tmp_path, with_vla):
    out, _ = perform(tmp_path, "a", [attempt(1, True)], [])
    write(tmp_path / "exec.json", out)
    write(tmp_path / "plan.json", PLAN)
    write(tmp_path / "pair.json", {"config": {"planning": "post_vla" if with_vla else "shared"},
                                   "skills": "tablet" if with_vla else ""})
    write(tmp_path / "plan.timing.json", {"seconds": 12})
    if with_vla:
        (tmp_path / "vla").mkdir()
        write(tmp_path / "vla/exec.json", {"trial_id": out["trial_id"], "vla_verified": [], "phase_seconds": 18,
                                          "vla_monitor_calls": 4})
    row = tm.record_run(tmp_path)
    assert row["task"]["rate"] == int(not with_vla)
    assert row["total_execution_time_s"] == pytest.approx(out["phase_seconds"] + (30 if with_vla else 0))
    assert row["agent_intervention_count"] == 0
    assert tm.collect([tmp_path]) == [row]
    with pytest.raises(ValueError):
        tm.collect([tmp_path], True)
    labels = tm.read(tmp_path / "review.json")
    labels.update(task_success=False, script_status={"block": False})
    labels["attempts"]["block"][0]["success"] = False
    write(tmp_path / "review.json", labels)
    tm.record_run(tmp_path)
    assert tm.collect([tmp_path], True)[0]["first_attempt"]["rate"] == 0
    assert tm.collect([tmp_path])[0]["first_attempt"]["rate"] == 1


def test_aggregate_pools_counts_and_splits_experiments():
    r = {key: tm.fraction([True]) for key in tm.RATES}
    r.update(source="automatic", planning="shared", condition="b", agent_intervention_count=1,
             total_execution_time_s=4, final_check_calls=1, vla_monitor_calls=0)
    rows = list(tm.aggregate([r, dict(r, internal_recovery=tm.fraction([False, False, True])),
                              dict(r, planning="post_vla")]))
    assert len(rows) == 2
    assert rows[1]["internal_recovery_success_rate"] == 0.5
    assert rows[1]["agent_intervention_count"] == 2
    assert rows[1]["mean_total_execution_time_s"] == 4


def test_missing_during_refresh_does_not_inflate_internal_attempts(tmp_path):
    miss = attempt(1, False)
    miss["failed"][0]["details"]["internal_attempts"].append({"kind": "missing", "error": "复拍时不可达"})
    agent = FakeAgent([action("give_up"), final()])
    out = sail.SailRunner(PLAN, "c", agent, FakeTransport([miss]), tmp_path, execute=True).run()
    report = json.loads(agent.messages[0][1]["content"][0]["text"])["failures"]["block"]
    assert report["attempt_count"] == 1 and report["no_retry_reason"] == "复拍时不可达"
    assert out["metrics"]["internal_recovery"]["total"] == 0


def test_precheck_rejection_not_counted_as_attempt(tmp_path):
    res = failed("block", 1)
    res["accepted"] = False
    out, modes = perform(tmp_path, "a", [res], [action("give_up")])
    assert out["metrics"]["first_attempt"]["total"] == 0
    assert out["metrics"]["script_item"]["rate"] == 0
