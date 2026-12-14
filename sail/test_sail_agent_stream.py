"""Agent 请求的流式响应、读超时不重发、请求过程写入事件日志（2026-12-02：c 第 2 步思考约 580 s，非流式请求在 300 s 时读超时、
原样重发后又等了 281 s，期间日志没有任何更新）。"""

from __future__ import annotations

import json
import urllib.error

import pytest

import sail
from test_sail import FakeTransport

OK = '{"action":"done","params":{},"reason":"x","notes":"n"}'


class FakeResponse:
    def __init__(self, lines):
        self.lines = [ln.encode("utf-8") for ln in lines]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self.lines)


def _sse(*chunks):
    return [f"data: {json.dumps(c, ensure_ascii=False)}\n" for c in chunks] + ["\n", "data: [DONE]\n"]


def test_stream_chat_joins_reasoning_and_content(monkeypatch):
    seen = {}

    def urlopen(request, timeout):
        seen["body"] = json.loads(request.data.decode("utf-8"))
        seen["timeout"] = timeout
        return FakeResponse([": keep-alive\n"] + _sse(
            {"choices": [{"delta": {"reasoning_content": "先求"}}]},
            {"choices": [{"delta": {"reasoning_content": "交点"}}]},
            {"choices": [{"delta": {"content": '{"action":'}}]},
            {"choices": [{"delta": {"content": '"done"}'}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"completion_tokens": 9}}))

    monkeypatch.setattr(sail.urllib.request, "urlopen", urlopen)
    counts = []
    out = sail.stream_chat("https://x/chat/completions", "k", 300.0, {"model": "m", "messages": []}, lambda r, c: counts.append((r, c)))
    assert out["choices"][0]["message"] == {"content": '{"action":"done"}', "reasoning_content": "先求交点"}
    assert out["usage"] == {"completion_tokens": 9}
    assert seen["body"]["stream"] is True and seen["body"]["stream_options"] == {"include_usage": True} and seen["timeout"] == 300.0
    assert counts[-1] == (4, 17)


def test_stream_chat_raises_on_error_chunk(monkeypatch):
    monkeypatch.setattr(sail.urllib.request, "urlopen", lambda request, timeout: FakeResponse(_sse({"error": {"message": "quota"}})))
    with pytest.raises(ValueError, match="quota"):
        sail.stream_chat("https://x", "k", 1.0, {}, None)


def _agent(monkeypatch, replies):
    """replies：依次返回的响应或要抛出的异常；返回 (agent, 调用次数列表, 事件列表)。"""
    monkeypatch.setenv("LLM_API_KEY", "k")
    calls, events = [], []

    def fake(url, key, timeout, body, on_chunk=None):
        calls.append(body)
        r = replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        if on_chunk is not None:
            on_chunk(10, 0)
        return r

    monkeypatch.setattr(sail, "stream_chat", fake)
    agent = sail.OpenAIAgent("m")
    agent.on_event = lambda event, data: events.append((event, data))
    return agent, calls, events


def _reply(content, reasoning=None):
    return {"choices": [{"message": {"content": content, "reasoning_content": reasoning}}], "usage": {"completion_tokens": 1}}


def test_read_timeout_is_not_resent(monkeypatch):
    agent, calls, events = _agent(monkeypatch, [TimeoutError("The read operation timed out"), _reply(OK)])
    with pytest.raises(sail.SailError, match="不重发"):
        agent.decide([])
    assert len(calls) == 1 and [e for e, _ in events] == ["agent_request"]


def test_connection_failure_is_retried_and_logged(monkeypatch):
    agent, calls, events = _agent(monkeypatch, [urllib.error.URLError(ConnectionRefusedError("refused")), _reply(OK)])
    act, _ = agent.decide([])
    assert act["action"] == "done" and len(calls) == 2
    assert [e for e, _ in events] == ["agent_request", "agent_retry", "agent_request"] and events[2][1]["attempt"] == 2


def test_unparsable_output_is_logged_and_both_reasonings_are_kept(monkeypatch):
    agent, calls, events = _agent(monkeypatch, [_reply("先移到上方再说", "长时间思考"), _reply(OK, "只输出 JSON")])
    act, meta = agent.decide([])
    assert act["notes"] == "n" and len(meta["usage_all"]) == 2
    assert "长时间思考" in agent.last_reasoning and "只输出 JSON" in agent.last_reasoning
    bad = [d for e, d in events if e == "agent_unparsable"]
    assert bad and bad[0]["output"] == "先移到上方再说"
    assert [d["reparse"] for e, d in events if e == "agent_request"] == [False, True]
    assert "notes" in calls[1]["messages"][-1]["content"]                     # 重新输出时保留 notes


def test_progress_is_emitted_while_streaming(monkeypatch):
    monkeypatch.setattr(sail, "AGENT_PROGRESS_S", 0.0)
    agent, _, events = _agent(monkeypatch, [_reply(OK)])
    agent.decide([])
    prog = [d for e, d in events if e == "agent_progress"]
    assert prog and prog[0]["reasoning_chars"] == 10 and "elapsed_s" in prog[0]


def test_runner_writes_agent_request_events_to_the_log(tmp_path, monkeypatch):
    agent, _, _ = _agent(monkeypatch, [_reply('{"action":"give_up","params":{},"reason":"x"}')])
    runner = sail.LegacyRunner({"instruction": "x"}, "a", agent=agent, transport=FakeTransport(), out=tmp_path, execute=True)
    runner.run()
    kinds = [json.loads(ln)["event"] for ln in runner.log_path.read_text(encoding="utf-8").splitlines()]
    assert "agent_request" in kinds and kinds.index("agent_request") < kinds.index("direct_action")
