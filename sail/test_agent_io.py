"""交给模型的输入与模型的最终输出落盘（2026-12-03：条件 b 的 Agent 调用只在事件日志记了解析后的动作，输入文本与输出原文都没有保存）。

覆盖 sail 的逐件恢复（b/d）、整体重新规划（d）、d 的直控、VLA 监测，以及 generate_plan 的 plan 生成。离线：假 Agent、假传输，图像编码替换为固定字符串。
"""

from __future__ import annotations

import copy
import json
import sys

import pytest

import generate_plan as gp
import sail
from test_sail import PLAN, PLAN2, FakeTransport, action, failure, result
from vla_monitor import VlaAgentMonitor

FAKE_URL = "data:image/jpeg;base64,QUFBQQ=="


class SnapTransport(FakeTransport):
    """snap 返回三路原图路径（gp.image_url 已替换，不读取文件内容）。"""

    def __call__(self, req):
        out = super().__call__(req)
        if req["cmd"] == "snap":
            sid = out["snap_id"]
            out["files"] = {cam: {"raw": f"/snaps/{sid}_{cam}.png", "size": [1280, 960]} for cam in sail.CAMERAS}
        return out


class OutputAgent:
    """像 OpenAIAgent 一样记录最终输出原文（last_output）；actions 中的 Exception 在决策时抛出。"""

    def __init__(self, actions):
        self.actions = [copy.deepcopy(a) for a in actions]
        self.messages = []
        self.last_output = None

    def decide(self, messages):
        self.messages.append(copy.deepcopy(messages))
        a = self.actions.pop(0)
        self.last_output = None
        if isinstance(a, Exception):
            raise a
        self.last_output = "```json\n" + json.dumps(a, ensure_ascii=False) + "\n```"
        return a, {"model": "fake", "usage": {}}


@pytest.fixture(autouse=True)
def fake_images(monkeypatch):
    monkeypatch.setattr(gp, "image_url", lambda path, quality=85, size=None: FAKE_URL)


def events(out_dir, trial_id):
    return [json.loads(l) for l in (out_dir / f"{trial_id}.jsonl").read_text(encoding="utf-8").splitlines()]


def test_b_recovery_saves_full_input_and_final_output(tmp_path):
    agent = OutputAgent([action("change_slot", slot=2)])
    runner = sail.LegacyRunner(PLAN, "b", agent=agent, transport=SnapTransport([
        result(failed=[failure(trigger="first_typed_failure")], recovery_mode="immediate"), result(completed=["block"])]),
        out=tmp_path, execute=True)
    runner.run()
    act = next(e for e in events(tmp_path, runner.trial_id) if e["event"] == "agent_action")
    assert act["request_file"] == "agent_io/recover_block_01_request.json"
    assert act["response_file"] == "agent_io/recover_block_01_response.txt"
    req = json.loads((tmp_path / act["request_file"]).read_text(encoding="utf-8"))
    sent = agent.messages[0]
    # 文本部分与交给 Agent 的完全一致；图像只去掉 base64 数据
    assert req["messages"][0] == sent[0]
    assert [p for p in req["messages"][1]["content"] if p["type"] == "text"] == [p for p in sent[1]["content"] if p["type"] == "text"]
    assert FAKE_URL not in json.dumps(req["messages"])
    assert req["images"]["head"] == {"path": "/snaps/s001_head.png", "sent_size": list(gp.MODEL_HEAD_SIZE)}
    assert req["images"]["left_wrist"]["sent_size"] == [1280, 960]
    assert (tmp_path / act["response_file"]).read_text(encoding="utf-8") == agent.last_output


def test_unavailable_agent_still_leaves_the_request_on_disk(tmp_path):
    agent = OutputAgent([sail.SailError("Agent 响应超时")])
    runner = sail.LegacyRunner(PLAN, "b", agent=agent, transport=SnapTransport([
        result(failed=[failure(trigger="first_typed_failure")], recovery_mode="immediate")]), out=tmp_path, execute=True)
    runner.run()
    ev = next(e for e in events(tmp_path, runner.trial_id) if e["event"] == "agent_unavailable")
    assert (tmp_path / ev["request_file"]).is_file() and "response_file" not in ev


def test_batch_replan_saves_input_and_output(tmp_path):
    agent = OutputAgent([action("give_up")])
    runner = sail.LegacyRunner(PLAN2, "c", agent_scope="batch", agent=agent, transport=SnapTransport([
        result(completed=["remote"], failed=[failure("block"), failure("bottle")])]), out=tmp_path, execute=True)
    runner.run()
    act = next(e for e in events(tmp_path, runner.trial_id) if e["event"] == "agent_action")
    assert act["request_file"] == "agent_io/replan_all_01_request.json"
    req = json.loads((tmp_path / act["request_file"]).read_text(encoding="utf-8"))
    assert json.loads(req["messages"][1]["content"][0]["text"].split("\n", 1)[1])["remaining"] == ["block", "bottle"]
    assert json.loads((tmp_path / act["response_file"]).read_text(encoding="utf-8").strip("`json\n"))["action"] == "give_up"


def test_vla_monitor_saves_input_and_output_with_archived_image_paths(tmp_path):
    agent = OutputAgent([{"action": "continue", "params": {}, "reason": "ok"}])
    runner = sail.LegacyRunner(PLAN, "c", agent_scope="batch", agent=agent, transport=SnapTransport(), out=tmp_path / "o")
    logged = []
    mon = VlaAgentMonitor(agent, runner.transport, tmp_path, 0.01, lambda kind, **kw: logged.append((kind, kw)),
                          ask=runner._ask_agent, io_prefix="exec_0001_vla_monitor")
    manifest = {"seq": 3, "wall_s": 0.0, "prompt": "put tablet away", "state": [0.0] * 16, "images": {"head": "000003_head.jpg"},
                "archive_dir": str(tmp_path / "arc")}
    mon.process(tmp_path / "obs" / "latest.json", manifest)
    kind, kw = logged[0]
    assert kind == "vla_monitor_call" and kw["request_file"] == "agent_io/exec_0001_vla_monitor_001_request.json"
    req = json.loads((tmp_path / "o" / kw["request_file"]).read_text(encoding="utf-8"))
    assert req["images"]["head"]["archive"] == str(tmp_path / "arc" / "000003_head.jpg")
    assert (tmp_path / "o" / kw["response_file"]).is_file()


def test_generate_plan_saves_request_and_final_output_including_the_correction(tmp_path, monkeypatch):
    from test_agent_config import PLAN as GP_PLAN

    config = tmp_path / "agent.json"
    config.write_text(json.dumps({"provider": "ark", "model": "m", "base_url": "https://x/v1", "api_key_env": "ARK_API_KEY",
                                  "thinking": None}))
    monkeypatch.setenv("ARK_API_KEY", "offline-test-key")
    replies = ["不是 JSON", json.dumps(GP_PLAN)]
    monkeypatch.setattr(gp, "_request_json", lambda url, key, timeout, body: {"choices": [{"message": {"content": replies.pop(0)}}]})
    output = tmp_path / "run" / "plan.json"
    argv = ["generate_plan.py", "--config", str(config), "--instruction", GP_PLAN["instruction"], "--output", str(output), "--no-snap"]
    for flag, name in (("--head", "head"), ("--left-wrist", "left"), ("--right-wrist", "right")):
        (tmp_path / f"{name}.png").write_bytes(b"x")
        argv += [flag, str(tmp_path / f"{name}.png")]
    monkeypatch.setattr(sys, "argv", argv)
    assert gp.main() == 0
    req = json.loads(output.with_suffix(".request.json").read_text(encoding="utf-8"))
    assert req["model"] == "m" and "api_key" not in json.dumps(req) and FAKE_URL not in json.dumps(req)
    assert [m["role"] for m in req["messages"]] == ["system", "user", "assistant", "user"]        # 含原输出与纠正消息
    assert req["messages"][2]["content"] == "不是 JSON"
    assert req["images"]["head"]["sent_size"] == list(gp.MODEL_HEAD_SIZE) and req["images"]["right_wrist"]["sent_size"] is None
    assert output.with_suffix(".response.txt").read_text(encoding="utf-8") == json.dumps(GP_PLAN)   # 最终输出原文（换算坐标之前）
