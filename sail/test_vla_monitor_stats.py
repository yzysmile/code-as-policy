"""vla_monitor_stats 的离线测试：按 sail 事件日志与 do 结果的格式构造一次实验目录。"""

import json

import vla_monitor_stats as st


def make_trial(tmp_path, trial_id="t1"):
    d = tmp_path / trial_id
    (d / "results").mkdir(parents=True)
    ev = [
        {"t": 100.0, "event": "vla_monitor_start"},
        {"t": 105.0, "event": "vla_monitor_call", "seconds": 2.0, "obs_age_s": 2.3, "usage": {"prompt_tokens": 800,
                                                                                            "prompt_tokens_details": {"cached_tokens": 0}}},
        {"t": 110.0, "event": "vla_monitor_call", "seconds": 3.0, "obs_age_s": 3.4, "usage": {"prompt_tokens": 1600,
                                                                                            "prompt_tokens_details": {"cached_tokens": 800}}},
        {"t": 110.05, "event": "vla_monitor_takeover", "reason": "铲子滑落", "elapsed_s": 31.0, "result": {"vla_stopped": True}},
        {"t": 111.0, "event": "vla_monitor_discard_stale"},
    ]
    (d / f"{trial_id}.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in ev) + "\n", encoding="utf-8")
    (d / "summary.json").write_text(json.dumps({"trial_id": trial_id, "condition": "d", "vla_monitor": True,
                                                "vla_monitor_interval_s": 5.0, "vla_final_calls": 0}), encoding="utf-8")
    res = {"segments": [{"kind": "vla", "result": {"attempts": [{"release": {"left": {}}, "to_home_s": 6.5}]}},
                        {"kind": "vla", "result": {"attempts": [{"to_home_s": 4.0}]}}]}           # 正常结束的回 home 不计入
    (d / "results" / "exec_0001_result.json").write_text(json.dumps(res), encoding="utf-8")
    return d


def test_trial_stats_from_logs(tmp_path):
    r = st.trial_stats(make_trial(tmp_path), {})
    assert r["calls"] == 2 and r["stale"] == 1 and r["errors"] == 0
    assert r["request_s"] == [2.0, 3.0] and r["obs_age_s"] == [2.3, 3.4]
    assert (r["prompt_tokens"], r["cached_tokens"]) == (2400, 800)
    assert r["stops"] == 1 and r["dones"] == 0 and r["takeover_latency_s"] == [0.05]
    assert r["release_s"] == [6.5] and "label" not in r


def test_labels_give_detection_delay_misses_and_false_stops(tmp_path):
    d = make_trial(tmp_path)
    r = st.trial_stats(d, {"t1": {"should_stop": True, "anomaly_elapsed_s": 25.0}})
    assert r["detect_delay_s"] == 6.0 and r["missed"] is False and r["false_stop"] is False
    r = st.trial_stats(d, {"t1": {"should_stop": False, "anomaly_elapsed_s": None}})
    assert r["false_stop"] is True and r["detect_delay_s"] is None
    total = st.aggregate([r])
    assert total["false_stop"] == 1 and total["calls"] == 2


def test_cli_prints_table_and_writes_json(tmp_path, capsys, monkeypatch):
    d = make_trial(tmp_path)
    out = tmp_path / "s.json"
    monkeypatch.setattr("sys.argv", ["vla_monitor_stats.py", str(d), "--json", str(out)])
    assert st.main() == 0
    text = capsys.readouterr().out
    assert "接管延迟" in text and "合计" in text and "33%" in text
    assert json.loads(out.read_text(encoding="utf-8"))["total"]["stops"] == 1
