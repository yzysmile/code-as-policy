"""a/b/c 实验记录与汇总。仅读写实验文件，不连接执行器或模型。"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

VERSION = "abc_equal_budget_v1"
STAGES = {"first": "first_attempt", "internal": "internal_recovery", "agent": "agent_recovery",
          "final": "final_retry"}
RATES = ["task", "script_item", *STAGES.values()]


def record(history, result, names, stage):
    """picks 在进入一次物体规划/执行时追加。retried 在复拍之前就可能被设置，不能用来计数。"""
    picks = Counter(p["name"] for p in result.get("picks", []))
    completed = set(result.get("completed", []))
    for name in names:
        count = picks[name]
        # 简化的离线记录可能缺少 picks，只有已知完成或有失败尝试明细时才推断。
        if "picks" not in result and result.get("accepted", True):
            missed = sum(f.get("name") == name for f in result.get("attempts_skipped", []))
            event = next((e for e in result.get("failed", []) if e.get("name") == name), {})
            count = max(missed + int(name in completed),
                        len((event.get("details") or {}).get("internal_attempts", [])))
        for index in range(count):
            history[name].append({"stage": stage if index == 0 else "internal",
                                  "success": name in completed and index == count - 1})


def fraction(flags):
    return {"successes": sum(flags), "total": len(flags), "rate": sum(flags) / len(flags) if flags else None}


def attempt_metrics(history):
    return {key: fraction([a["success"] for seq in history.values() for a in seq if a["stage"] == stage])
            for stage, key in STAGES.items()}


def script_metrics(history, completed, check, requests, seconds):
    # 旧版执行器会保留补抓失败前的 completed。计分时单列这种冲突，避免把已知遗漏记为成功。
    status = {n: n in completed for n in history}
    for n in check.get("mismatch", {}).get("executor_done_agent_not_placed", []):
        status[n] = check.get("retry_result", {}).get(n) == "completed"
    return {"version": VERSION, **attempt_metrics(history), "script_status": status,
            "script_item": fraction(list(status.values())), "agent_intervention_count": requests,
            "script_seconds": seconds}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record_run(run):
    script, pair = read(run / "exec.json"), read(run / "pair.json")
    m = script["metrics"]
    if m["version"] != VERSION:
        raise ValueError("实验统计版本不匹配")
    kind = pair["config"]["planning"]
    vla = read(run / "vla/exec.json") if pair["skills"] else {}
    if vla and vla["trial_id"] != script["trial_id"]:
        raise ValueError("两个执行阶段的 trial_id 不一致")
    vla_status = {k: k in vla.get("vla_verified", []) for k in pair["skills"].split(",") if k}
    post_plan = float(read(run / "plan.timing.json")["seconds"]) if kind == "post_vla" else 0.0
    vla_seconds = float(vla["phase_seconds"]) if vla else 0.0
    plan = read(run / "plan.json")
    status = m["script_status"]
    checks = script.get("final_check") or {}
    missing = checks.get("unlisted") or []
    unable = plan.get("unable") or []
    success = bool(status or vla_status) and all(status.values()) and all(vla_status.values()) and not (missing or unable)
    data = {**m, "trial_id": script["trial_id"], "layout_id": script["layout_id"], "condition": script["condition"],
            "planning": kind, "task": fraction([success]), "source": "automatic",
            "attempts": script["attempts_by_item"], "vla_status": vla_status,
            "unlisted": missing, "unable": unable, "vla_seconds": vla_seconds, "post_vla_plan_seconds": post_plan,
            "total_execution_time_s": m["script_seconds"] + vla_seconds + post_plan,
            "final_check_calls": script["agent_calls"].get("final_check", 0),
            "vla_monitor_calls": vla.get("vla_monitor_calls", 0), "final_mismatch": checks.get("mismatch", {})}
    labels = run / "review.json"
    if not labels.exists():
        template = {"trial_id": data["trial_id"], "task_success": None,
                    "script_status": {n: None for n in status},
                    "attempts": {n: [{"stage": a["stage"], "success": None} for a in seq]
                                 for n, seq in data["attempts"].items()}}
        labels.write_text(json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    path = run / "metrics.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"指标文件 {path}")
    return data


def reviewed(data, labels):
    """人工口径要求完整标注，避免未标注项被自动结果填充。"""
    if labels["trial_id"] != data["trial_id"] or type(labels["task_success"]) is not bool:
        raise ValueError("请核对 trial_id 并标注整任务成功与否")
    attempts, status = labels["attempts"], labels["script_status"]
    if set(attempts) != set(data["attempts"]) or set(status) != set(data["script_status"]):
        raise ValueError("人工标注物体与执行记录不一致")
    for name, seq in attempts.items():
        if ([a["stage"] for a in seq] != [a["stage"] for a in data["attempts"][name]]
                or any(type(a["success"]) is not bool for a in seq) or type(status[name]) is not bool):
            raise ValueError(f"{name} 的阶段或标注不完整")
    if labels["task_success"] and not all(status.values()):
        raise ValueError("整任务成功与单件判定矛盾")
    return {**data, **attempt_metrics(attempts), "source": "reviewed", "attempts": attempts,
            "script_status": status, "script_item": fraction(list(status.values())),
            "task": fraction([labels["task_success"]])}


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"], r["planning"], r["condition"]].append(r)
    for (source, planning, condition), group in sorted(groups.items()):
        row = dict(source=source, planning=planning, condition=condition, trials=len(group))
        for key in RATES:
            total = sum(r[key]["total"] for r in group)
            hits = sum(r[key]["successes"] for r in group)
            row[key + "_success_rate"] = hits / total if total else None
            row[key + "_successes"] = hits
            row[key + "_total"] = total
        for key in ("agent_intervention_count", "total_execution_time_s", "final_check_calls", "vla_monitor_calls"):
            row[key] = sum(r[key] for r in group)
            row["mean_" + key] = row[key] / len(group)
        yield row


def collect(roots, use_review=False):
    files = set()
    for root in roots:
        if not root.exists():
            raise ValueError(f"找不到 {root}")
        files.update(p.resolve() for p in ([root] if root.is_file() else root.rglob("metrics.json")))
    rows = []
    for path in sorted(files):
        data = read(path)
        if not isinstance(data, dict) or data.get("version") != VERSION:
            continue
        if use_review:
            try:
                data = reviewed(data, read(path.with_name("review.json")))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                raise ValueError(f"{path.parent} 人工复核未通过，{exc}") from exc
        rows.append(data)
    if not rows:
        raise ValueError("未找到新版实验 metrics.json")
    if len({r["trial_id"] for r in rows}) != len(rows):
        raise ValueError("有重复的 trial_id，请排除重复拷贝")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", type=Path, help="实验目录或 logs 根目录")
    ap.add_argument("--record", type=Path, help="从单次运行目录生成指标")
    ap.add_argument("--reviewed", action="store_true", help="要求完整 review.json，按人工判定计分")
    ap.add_argument("--csv", type=Path, help="输出分组汇总 CSV")
    args = ap.parse_args()
    if args.record:
        rows = [record_run(args.record)]
    else:
        rows = collect(args.paths or [Path(__file__).resolve().parent.parent / "logs"], args.reviewed)
    summary = list(aggregate(rows))
    for row in summary:
        def display(key):
            rate = row[key + "_success_rate"]
            return "N/A" if rate is None else f"{rate:.1%} ({row[key + '_successes']}/{row[key + '_total']})"
        print(f"{row['source']} {row['planning']} {row['condition']}  整任务 {display('task')}  "
              f"首尝试 {display('first_attempt')}  内部恢复 {display('internal_recovery')}  "
              f"Agent 恢复 {display('agent_recovery')}  介入 {row['agent_intervention_count']} 次  "
              f"总执行 {row['total_execution_time_s']:.2f} s  平均 {row['mean_total_execution_time_s']:.2f} s")
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError) as exc:
        sys.exit(str(exc))

