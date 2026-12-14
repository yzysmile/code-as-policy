"""Agent 配置与 plan 生成（generate_plan）的离线测试：假网关，不发送网络请求。"""

import json
import sys
import time

import pytest

import generate_plan as gp


PLAN = {
    "instruction": "把积木放进托盘",
    "objects": [
        {"name": "tray", "point": [640, 520], "model": "tray7"},
        {"name": "block", "point": [400, 600], "text": "wooden block", "height_cm": [3, 5]},
    ],
    "tasks": [{"pick": "block", "place_in": "tray"}],
}


def test_load_agent_config_defaults_and_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    default = gp.load_agent_config(tmp_path / "missing.json")
    assert default == {"provider": "openai", "model": "", "base_url": gp.DEFAULT_BASE_URL,
                       "api_key_env": "LLM_API_KEY", "thinking": None}

    path = tmp_path / "agent.json"
    path.write_text(json.dumps({"model": "configured-model", "base_url": "https://example.invalid/v1",
                                "api_key_env": "CUSTOM_AGENT_KEY"}))
    assert gp.load_agent_config(path) == {
        "provider": "openai", "model": "configured-model", "base_url": "https://example.invalid/v1",
        "api_key_env": "CUSTOM_AGENT_KEY", "thinking": None
    }


def test_generate_plan_saves_timing_without_token_usage(tmp_path, monkeypatch):
    config = tmp_path / "agent.json"
    config.write_text(json.dumps({"provider": "ark", "model": "doubao-seed-2-1-pro-260915",
                                  "base_url": "https://ark.cn-beijing.volces.com/api/v3",
                                  "api_key_env": "ARK_API_KEY", "thinking": {"type": "disabled"}}))
    images = {}
    for flag, name in (("--head", "head"), ("--left-wrist", "left"), ("--right-wrist", "right")):
        path = tmp_path / f"{name}.png"
        path.write_bytes(b"test image")
        images[flag] = path
    monkeypatch.setenv("ARK_API_KEY", "offline-test-key")
    monkeypatch.setattr(gp, "image_url", lambda path, quality=85, size=None: "data:image/png;base64,AA==")
    captured = {}

    def request(url, api_key, timeout, body):
        captured["url"] = url
        captured["body"] = body
        return {"choices": [{"message": {"content": json.dumps(PLAN)}}], "usage": {"total_tokens": 999}}

    monkeypatch.setattr(gp, "_request_json", request)
    output = tmp_path / "plan.json"
    argv = ["generate_plan.py", "--config", str(config), "--instruction", PLAN["instruction"],
            "--output", str(output), "--no-snap", "--trial-id", "layout03_b_run02", "--layout-id", "layout03"]
    for flag, path in images.items():
        argv.extend([flag, str(path)])
    monkeypatch.setattr(sys, "argv", argv)

    assert gp.main() == 0
    assert captured["url"] == "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
    assert captured["body"]["model"] == "doubao-seed-2-1-pro-260915"
    assert captured["body"]["thinking"] == {"type": "disabled"}
    timing = json.loads((tmp_path / "plan.timing.json").read_text())
    assert timing["model"] == "doubao-seed-2-1-pro-260915"
    assert timing["trial_id"] == "layout03_b_run02" and timing["layout_id"] == "layout03"
    assert timing["seconds"] >= 0 and timing["attempts"] == 1
    assert "usage" not in timing and "tokens" not in timing
    saved = json.loads(output.read_text())
    # 模型输出的 point 是 0–1000 归一化坐标，保存的 plan 为头部图像像素（1280×960）
    assert [o["point"] for o in saved["objects"]] == [[819, 499], [512, 576]]
    assert {k: v for k, v in saved.items() if k != "objects"} == {k: v for k, v in PLAN.items() if k != "objects"}


def test_default_ark_profile_reads_key_only_from_environment():
    config = gp.load_agent_config(gp.DEFAULT_AGENT_CONFIG)
    assert gp.DEFAULT_AGENT_CONFIG.parent.name == "sail"
    assert config["model"]
    assert config["base_url"] == "https://ark.cn-beijing.volces.com/api/v3"
    assert config["api_key_env"] == "ARK_API_KEY"
    assert config["thinking"] == {"type": "enabled"}
    # 配置文件只写环境变量名，不保存 key
    for path in (gp.DEFAULT_AGENT_CONFIG, gp.SAIL_DIR / "agent_config.hub.json"):
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert not {k for k in stored if "key" in k.lower()} - {"api_key_env"}


def test_vlm_prompt_is_the_sail_copy():
    assert gp.PROMPT_PATH == gp.SAIL_DIR / "plan_prompt_vlm.md" and gp.PROMPT_PATH.is_file()
    text = gp.PROMPT_PATH.read_text(encoding="utf-8")
    assert "1000×1000" in text and '"vla"' in text


def test_norm_to_pixels_scales_points_and_leaves_bad_values_to_validation():
    plan = {"objects": [{"name": "a", "point": [0, 0]}, {"name": "b", "point": [500, 500]},
                        {"name": "c", "point": [1000, 1000]}, {"name": "d", "point": [1300, 500]},
                        {"name": "e", "point": "bad"}],
            "tasks": [{"pick": "a", "place_at": [250, 750]}]}
    changed = gp.norm_to_pixels(plan, (1280, 960))
    pts = {o["name"]: o["point"] for o in plan["objects"]}
    assert pts["a"] == [0, 0] and pts["b"] == [640, 480] and pts["c"] == [1279, 959]
    assert pts["d"] == [1664, 480]          # 超出 0–1000：不截断，由 task_plan.validate 报告越界
    assert pts["e"] == "bad" and changed["b"] == ([500, 500], [640, 480])
    assert plan["tasks"][0]["place_at"] == [320, 720]


def _run_main(tmp_path, monkeypatch, plan, extra_args):
    config = tmp_path / "agent.json"
    config.write_text(json.dumps({"model": "m", "base_url": "https://example.invalid/v1", "api_key_env": "LLM_API_KEY"}))
    monkeypatch.setenv("LLM_API_KEY", "offline-test-key")
    monkeypatch.setattr(gp, "image_url", lambda path, quality=85, size=None: "data:image/png;base64,AA==")
    captured = {}

    def request(url, api_key, timeout, body):
        captured["body"] = body
        return {"choices": [{"message": {"content": json.dumps(plan)}}]}

    monkeypatch.setattr(gp, "_request_json", request)
    output = tmp_path / "plan.json"
    argv = ["generate_plan.py", "--config", str(config), "--instruction", plan["instruction"], "--output", str(output),
            "--no-snap", *extra_args]
    for flag in ("--head", "--left-wrist", "--right-wrist"):
        path = tmp_path / f"{flag.strip('-')}.png"
        path.write_bytes(b"img")
        argv.extend([flag, str(path)])
    monkeypatch.setattr(sys, "argv", argv)
    return gp.main(), output, captured


VLA_PLAN = {
    "instruction": "整理桌面",
    "objects": [{"name": "tray", "point": [500, 500], "model": "tray7"},
                {"name": "tissue", "point": [200, 700], "height_cm": [6, 10]}],
    "tasks": [{"pick": "tissue", "place_in": "tray", "vla": "tissue"}],
}


def test_no_vla_moves_vla_tasks_to_unable_and_saves_the_plan(tmp_path, monkeypatch, capsys):
    """--no-vla 时模型仍写出 VLA 任务：移入 unable 并打印警告，物体留作障碍物，before 中的先后关系一并删除，plan 照常保存。
    此前 return 1，run_task.sh 随之结束（VLA 先行之后其余物体都不再执行）。"""
    plan = json.loads(json.dumps(VLA_PLAN))
    plan["objects"].append({"name": "cup", "point": [700, 700], "height_cm": [8, 10]})
    plan["tasks"].append({"pick": "cup", "place_in": "tray"})
    plan["before"] = [["tissue", "cup"]]
    rc, output, captured = _run_main(tmp_path, monkeypatch, plan, ["--no-vla"])
    assert rc == 0 and output.exists()
    assert gp.NO_VLA_NOTE in captured["body"]["messages"][1]["content"][0]["text"]
    out = json.loads(output.read_text())
    assert out["tasks"] == [{"pick": "cup", "place_in": "tray"}] and "before" not in out
    assert [o["name"] for o in out["objects"]] == ["tray", "tissue", "cup"]
    assert out["unable"][-1]["instruction"] == "收纳 tissue" and "移入 unable" in out["unable"][-1]["reason"]
    assert json.loads((tmp_path / "plan.timing.json").read_text())["vla_stripped"] == ["tissue"]
    assert "已移入 unable" in capsys.readouterr().err


def test_no_vla_note_follows_rule_6_and_lists_vla_tools_as_obstacles():
    """未登记的 VLA 物体：已在格内的按规则 6 写 inside（不写 unable），桌面上的平板写 unable 并列入 objects；铲子只作障碍物。"""
    note = gp.NO_VLA_NOTE
    assert "按规则 6" in note and "不写进 tasks、不写入 unable" in note
    assert "桌面上的平板电脑" in note and "写入 unable" in note
    assert "铲子" in note and "只作为障碍物" in note


def test_vla_allowed_without_flag(tmp_path, monkeypatch):
    rc, output, captured = _run_main(tmp_path, monkeypatch, VLA_PLAN, [])
    assert rc == 0 and output.exists()
    assert gp.NO_VLA_NOTE not in captured["body"]["messages"][1]["content"][0]["text"]


def _exec_result(task_dir, n, occupancy, completed, plan_objects=None):
    res = task_dir / "exec" / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / f"exec_{n:04d}_result.json").write_text(json.dumps({"occupancy": occupancy, "completed": completed}))
    if plan_objects is not None:
        (task_dir / "plan.json").write_text(json.dumps({"objects": plan_objects}))


def test_last_occupancy_is_given_to_the_planner(tmp_path, monkeypatch):
    """2026-12-02 11:19：上一次任务刚把两个遥控器放进 1、3 号格，规划模型没有这个信息，按图像给两件都写了 inside_slot 7。
    --last-run-from 取最近一次真机执行（最后一次 do）结束时的托盘登记交给模型；只规划的任务（没有 exec 结果）跳过；
    该次放入但没有完成的物体不计入；超过 LAST_MAX_AGE_H 的不提供。"""
    logs = tmp_path / "logs"
    t1 = logs / "20261202_105207" / "task_20261202_105743_e"
    _exec_result(t1, 1, {"tray": {"3": {"name": "slim_remote", "source": "release", "above_rim_cm": 5.3},
                                  "1": {"name": "tv_remote", "source": "release", "above_rim_cm": 9.6}}}, ["slim_remote", "tv_remote"],
                 [{"name": "slim_remote", "text": ["remote control", "black remote"]}, {"name": "tv_remote", "text": "tv remote"}])
    _exec_result(t1, 2, {"tray": {"1": {"name": "tv_remote", "source": "plan", "above_rim_cm": 9.6},
                                  "3": {"name": "slim_remote", "source": "plan", "above_rim_cm": 5.3},
                                  "5": {"name": "tissue_pack", "source": "release", "above_rim_cm": 0.0}}}, [])
    (logs / "20261202_111244" / "task_20261202_111816_e" / "plan_only").mkdir(parents=True)     # 只规划：没有 exec 结果
    last = gp.last_occupancy(logs)
    assert last["task"] == "task_20261202_105743_e"
    assert last["slots"] == {"tray": {1: {"name": "tv_remote", "text": "tv remote", "above_rim_cm": 9.6},
                                      3: {"name": "slim_remote", "text": "remote control / black remote", "above_rim_cm": 5.3}}}
    assert gp.last_occupancy(logs, now=time.time() + (gp.LAST_MAX_AGE_H + 1) * 3600) is None

    rc, output, captured = _run_main(tmp_path, monkeypatch, PLAN, ["--last-run-from", str(logs)])
    text = captured["body"]["messages"][1]["content"][0]["text"]
    assert rc == 0 and "1 号格：tv_remote（tv remote）" in text and "3 号格：slim_remote" in text and "tissue_pack" not in text
    assert json.loads((tmp_path / "plan.timing.json").read_text())["last_occupancy"]["task"] == "task_20261202_105743_e"
    rc, output, captured = _run_main(tmp_path, monkeypatch, PLAN, [])
    assert "一律不写 inside_slot" in captured["body"]["messages"][1]["content"][0]["text"]


def test_last_occupancy_prefers_the_replanned_execution_of_the_task(tmp_path):
    """实验二 VLA 失败后确认重新规划：重新规划后的执行（<任务>/replan/exec）在原执行之后，任务结束时的登记取它；分割短语取 replan/plan.json。"""
    logs = tmp_path / "logs"
    t1 = logs / "20261203_220440" / "task_20261203_221000_b"
    _exec_result(t1, 1, {}, [], [{"name": "tissue", "text": "tissue pack"}])
    _exec_result(t1 / "replan", 1, {"tray": {"5": {"name": "tissue", "source": "release", "above_rim_cm": 0.5}}}, ["tissue"],
                 [{"name": "tissue", "text": "blue tissue pack"}])
    assert gp.last_occupancy(logs)["slots"] == {"tray": {5: {"name": "tissue", "text": "blue tissue pack", "above_rim_cm": 0.5}}}


def test_vla_placed_objects_are_registered_in_their_slots(tmp_path, monkeypatch):
    """VLA 先行（run_task.sh --vla）后操作员确认放好（y）：提示模型不写这些物体；生成后按登记表登记在目标格（point 取托盘的 point）。
    模型仍写出的同名物体、登记在同一格的物体、以它们为 pick 的任务与 before、tasks 的 slots 中的该格一并去掉。"""
    plan = {"instruction": "整理桌面",
            "objects": [{"name": "tray", "point": [500, 500], "model": "tray7"},
                        {"name": "tablet", "point": [300, 700], "height_cm": [0.5, 1]},
                        {"name": "remote", "point": [600, 700], "height_cm": [1, 2]},
                        {"name": "old_box", "point": [520, 300], "inside": "tray", "inside_slot": 2, "height_cm": [0, 1]}],
            "tasks": [{"pick": "tablet", "place_in": "tray"}, {"pick": "remote", "place_in": "tray", "slots": [2, 6]}],
            "before": [["tablet", "remote"]]}
    rc, output, captured = _run_main(tmp_path, monkeypatch, plan, ["--no-vla", "--vla-placed", "tablet,power_bank"])
    text = captured["body"]["messages"][1]["content"][0]["text"]
    assert rc == 0 and "7 号格：平板电脑（tablet）" in text and "2 号格：充电宝（power_bank）" in text
    out = json.loads(output.read_text())
    tray = next(o for o in out["objects"] if o["name"] == "tray")
    inside = {o["name"]: o for o in out["objects"] if o.get("inside") == "tray"}
    assert inside == {"tablet": {"name": "tablet", "point": tray["point"], "inside": "tray", "inside_slot": 7, "height_cm": [3.0, 15.0]},
                      "power_bank": {"name": "power_bank", "point": tray["point"], "inside": "tray", "inside_slot": 2,
                                     "height_cm": [0.0, 5.0]}}
    assert [o["name"] for o in out["objects"]] == ["tray", "remote", "tablet", "power_bank"]
    assert out["tasks"] == [{"pick": "remote", "place_in": "tray", "slots": [6]}] and not out.get("before")
    assert json.loads((tmp_path / "plan.timing.json").read_text())["vla_placed"] == ["tablet", "power_bank"]
    rc, output, captured = _run_main(tmp_path, monkeypatch, PLAN, ["--no-vla"])
    assert "VLA（操作模型）已把以下物体" not in captured["body"]["messages"][1]["content"][0]["text"]


def test_vla_placed_needs_a_registered_task_and_the_tray():
    with pytest.raises(ValueError, match="没有登记"):
        gp.vla_placed_specs(["laptop"])
    plan = {"objects": [{"name": "cup", "point": [1, 2]}], "tasks": []}
    notes = gp.inject_vla_placed(plan, gp.vla_placed_specs(["tablet"]))
    assert plan["objects"] == [{"name": "cup", "point": [1, 2]}] and "没有托盘" in notes[0]


def test_plan_vla_placed_reads_the_registration_recorded_with_the_plan(tmp_path):
    """run_task.sh 复用 plan 前比较登记集合：读取 plan 旁 .timing.json 的 vla_placed（排序、去重）；没有记录或文件时为空。"""
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    assert gp.plan_vla_placed(plan) == []
    (tmp_path / "plan.timing.json").write_text(json.dumps({"vla_placed": None}))
    assert gp.plan_vla_placed(plan) == []
    (tmp_path / "plan.timing.json").write_text(json.dumps({"vla_placed": ["tablet", "power_bank", "tablet"]}))
    assert gp.plan_vla_placed(plan) == ["power_bank", "tablet"]
    (tmp_path / "plan.timing.json").write_text("not json")
    assert gp.plan_vla_placed(plan) == []


def test_help_is_chinese(capsys):
    parser = gp.zh_parser("说明")
    parser.add_argument("--x", help="参数")
    try:
        parser.parse_args(["--help"])
    except SystemExit:
        pass
    out = capsys.readouterr().out
    assert out.startswith("用法：") and "选项" in out and "显示本帮助后退出" in out
    assert "usage" not in out and "show this help" not in out
