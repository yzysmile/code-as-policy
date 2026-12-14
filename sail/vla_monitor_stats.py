"""实验二（VLA 监测）的指标统计：读取 sail 的实验目录（logs/sail/<trial_id>/），汇总 Agent 周期监测与接管的各项数值。

由日志直接得到的指标（每次实验一行，最后一行为合计）：
  监测调用        vla_monitor_call 次数，及按请求种类（感知 perceive / 复核 recheck / 判定 judge，2026-12-03 晚之前的日志只有判定）的次数；
                  失败（vla_monitor_error）与作废（vla_monitor_discard_stale，判定期间该次运行已结束）的次数
  在途请求时间    每次监测请求从发出到 Agent 返回的秒数（p50 / max）
  观测龄期        观测拍摄（latest.json 的 wall_s）到 Agent 给出判定的秒数（p50 / max）：判定所依据画面的陈旧程度
  缓存命中        cached_tokens / prompt_tokens（方舟隐式缓存）
  接管            判定 stop（vla_monitor_takeover）与 done（vla_monitor_complete）的次数；判定时 VLA 已运行的秒数与判定来源
                  （judge：思考判定；perceive：感知 + 复核；stall：程序按关节角判定停住不动）
  接管延迟        Agent 返回 stop 判定到 vla_stop 返回（rb_server 已停止下发）的秒数（done 不停止 VLA，不计入）
  放下并回 home   接管后放下夹持的工具或物体（放回取起处或原处松开）、抬高、回 home 的秒数（do 结果中 VLA 段 attempts[].to_home_s）
  结束判定        V0 方式的结束判定调用次数（vla_final_calls）
  自动回退        VLA 失败后自动回退为程序抓取的次数与其中成功的次数（summary.json 的 vla_fallbacks，2026-12-03 晚起）
机器人实际等待：监测期间 VLA 照常执行，监测本身不使机器人等待，接管后的等待即“放下并回 home”。

需要人工标签的指标（--labels 给出时计算）：标签文件为 JSON，{"<trial_id>": {"should_stop": true/false,
"anomaly_elapsed_s": VLA 开始后出现需要接管的异常的秒数或 null}}。据此给出 异常发现延迟（判定 stop 时 VLA 已运行秒数 −
anomaly_elapsed_s）、漏检（should_stop 但没有判定 stop）、误停止（判定 stop 但 should_stop 为 false）。实验成功仍以人工标签为准。

用法：
  python sail/vla_monitor_stats.py logs/sail/20261203_150000_d logs/sail/20261203_152000_d
  python sail/vla_monitor_stats.py logs/sail/*_d --labels labels.json --json stats.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _events(trial_dir: Path) -> list:
    out = []
    for path in sorted(trial_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and "event" in item:
                out.append(item)
    return sorted(out, key=lambda e: e.get("t") or 0.0)


def _release_seconds(trial_dir: Path) -> list:
    """接管后的放下并回 home 用时：各次 do 结果中带 release 的 VLA 尝试的 to_home_s。"""
    out = []
    for path in sorted((trial_dir / "results").glob("*_result.json")):
        try:
            res = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for seg in res.get("segments") or []:
            if seg.get("kind") != "vla":
                continue
            for att in (seg.get("result") or {}).get("attempts") or []:
                if att.get("release") is not None and att.get("to_home_s") is not None:
                    out.append(float(att["to_home_s"]))
    return out


CHANNELS = ("perceive", "recheck", "judge")


def _p50_max(values: list):
    return (round(statistics.median(values), 2), round(max(values), 2)) if values else (None, None)


def trial_stats(trial_dir: Path, labels: dict) -> dict:
    ev = _events(trial_dir)
    summary = {}
    if (trial_dir / "summary.json").is_file():
        summary = json.loads((trial_dir / "summary.json").read_text(encoding="utf-8"))
    trial_id = summary.get("trial_id") or trial_dir.name
    calls = [e for e in ev if e["event"] == "vla_monitor_call"]
    prompt = sum(int(((e.get("usage") or {}).get("prompt_tokens")) or 0) for e in calls)
    cached = sum(int((((e.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")) or 0) for e in calls)
    lat = []
    decisions = []
    for e in ev:
        if e["event"] not in ("vla_monitor_takeover", "vla_monitor_complete"):
            continue
        prev = [c for c in calls if c["t"] <= e["t"]]
        if prev and e["event"] == "vla_monitor_takeover":
            lat.append(e["t"] - prev[-1]["t"])
        decisions.append({"action": "stop" if e["event"] == "vla_monitor_takeover" else "done", "reason": e.get("reason"),
                          "source": e.get("source") or "judge", "elapsed_s": e.get("elapsed_s"),
                          "vla_stopped": bool((e.get("result") or {}).get("vla_stopped"))})
    stops = [d for d in decisions if d["action"] == "stop"]
    # condition_scheme：条件编号的版本（2026-12-04 起写入）；没有该字段的记录按 2026-12-03 的编号解读（见 sail.CONDITION_SCHEME）
    row = {"trial_id": trial_id, "condition": summary.get("condition"), "condition_scheme": summary.get("condition_scheme"),
           "vla_monitor": summary.get("vla_monitor"),
           "interval_s": summary.get("vla_monitor_interval_s"), "calls": len(calls),
           "calls_by_channel": {ch: sum((e.get("channel") or "judge") == ch for e in calls) for ch in CHANNELS},
           "errors": sum(e["event"] == "vla_monitor_error" for e in ev),
           "stale": sum(e["event"] == "vla_monitor_discard_stale" for e in ev),
           "request_s": [float(e["seconds"]) for e in calls if e.get("seconds") is not None],
           "obs_age_s": [float(e["obs_age_s"]) for e in calls if e.get("obs_age_s") is not None],
           "prompt_tokens": prompt, "cached_tokens": cached,
           "stops": len(stops), "dones": len(decisions) - len(stops), "decisions": decisions,
           "takeover_latency_s": [round(x, 3) for x in lat], "release_s": _release_seconds(trial_dir),
           "final_calls": summary.get("vla_final_calls"), "completed": summary.get("completed"), "failed": summary.get("failed"),
           "fallbacks": len(summary.get("vla_fallbacks") or {}),
           "fallbacks_ok": sum(bool(v.get("ok")) for v in (summary.get("vla_fallbacks") or {}).values())}
    lab = labels.get(trial_id)
    if lab is not None:
        should = bool(lab.get("should_stop"))
        onset = lab.get("anomaly_elapsed_s")
        row["label"] = lab
        row["missed"] = should and not stops
        row["false_stop"] = bool(stops) and not should
        row["detect_delay_s"] = (round(float(stops[0]["elapsed_s"]) - float(onset), 2)
                                 if should and stops and onset is not None and stops[0].get("elapsed_s") is not None else None)
    return row


def _fmt(v):
    return "-" if v is None else str(v)


def print_table(rows: list) -> None:
    head = ["实验", "调用", "感知/复核/判定", "失败/作废", "在途 p50/max s", "观测龄期 p50/max s", "缓存命中", "stop/done", "接管延迟 max s",
            "放下回 home max s", "结束判定", "回退 成功/总", "发现延迟 s", "漏检", "误停止"]
    print("\t".join(head))
    for r in rows:
        hit = f"{r['cached_tokens'] / r['prompt_tokens']:.0%}" if r["prompt_tokens"] else "-"
        by = r.get("calls_by_channel") or {}
        print("\t".join([r["trial_id"], str(r["calls"]), "/".join(str(by.get(ch, 0)) for ch in CHANNELS), f"{r['errors']}/{r['stale']}", "/".join(map(_fmt, _p50_max(r["request_s"]))),
                         "/".join(map(_fmt, _p50_max(r["obs_age_s"]))), hit, f"{r['stops']}/{r['dones']}",
                         _fmt(max(r["takeover_latency_s"]) if r["takeover_latency_s"] else None),
                         _fmt(max(r["release_s"]) if r["release_s"] else None), _fmt(r["final_calls"]),
                         f"{r.get('fallbacks_ok', 0)}/{r.get('fallbacks', 0)}",
                         _fmt(r.get("detect_delay_s")), _fmt(r.get("missed")), _fmt(r.get("false_stop"))]))


def aggregate(rows: list) -> dict:
    allv = lambda k: [x for r in rows for x in r[k]]  # noqa: E731
    lab = [r for r in rows if "label" in r]
    delays = [r["detect_delay_s"] for r in lab if r.get("detect_delay_s") is not None]
    return {"trial_id": "合计", "calls": sum(r["calls"] for r in rows),
            "calls_by_channel": {ch: sum((r.get("calls_by_channel") or {}).get(ch, 0) for r in rows) for ch in CHANNELS},
            "errors": sum(r["errors"] for r in rows),
            "stale": sum(r["stale"] for r in rows), "request_s": allv("request_s"), "obs_age_s": allv("obs_age_s"),
            "prompt_tokens": sum(r["prompt_tokens"] for r in rows), "cached_tokens": sum(r["cached_tokens"] for r in rows),
            "stops": sum(r["stops"] for r in rows), "dones": sum(r["dones"] for r in rows),
            "takeover_latency_s": allv("takeover_latency_s"), "release_s": allv("release_s"),
            "final_calls": sum(int(r["final_calls"] or 0) for r in rows),
            "fallbacks": sum(r.get("fallbacks", 0) for r in rows), "fallbacks_ok": sum(r.get("fallbacks_ok", 0) for r in rows),
            **({"detect_delay_s": round(statistics.median(delays), 2) if delays else None,
                "missed": sum(bool(r["missed"]) for r in lab), "false_stop": sum(bool(r["false_stop"]) for r in lab)} if lab else {})}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials", nargs="+", type=Path, help="sail 实验目录（logs/sail/<trial_id>/，含 <trial_id>.jsonl 与 summary.json）")
    ap.add_argument("--labels", type=Path, help="人工标签 JSON（见上文）；给出时计算异常发现延迟、漏检与误停止")
    ap.add_argument("--json", dest="json_out", type=Path, help="另把逐次实验与合计写入该 JSON 文件")
    args = ap.parse_args()
    labels = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels else {}
    rows = [trial_stats(d, labels) for d in args.trials if d.is_dir()]
    if not rows:
        ap.error("没有找到实验目录")
    total = aggregate(rows)
    print_table(rows + [total])
    if args.json_out:
        args.json_out.write_text(json.dumps({"trials": rows, "total": total}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
