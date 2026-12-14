"""周期 VLA Agent 监测的离线测试：假模型、假传输和本地 manifest。"""

import json
import time

from vla_monitor import VlaAgentMonitor


def manifest(seq=1, wall_s=None):
    return {"seq": seq, "wall_s": time.time() if wall_s is None else wall_s, "elapsed_s": 1.0,
            "prompt": "put tablet away", "state": [0.0] * 16, "images": {}, "chunks": 2,
            "started": True, "runtime_event": None}


class Agent:
    def __init__(self, actions, delay=0.0, on_call=None):
        self.actions = list(actions)
        self.delay = delay
        self.on_call = on_call
        self.active = 0
        self.max_active = 0
        self.starts = []
        self.messages = []
        self.cache_keys = []

    def decide(self, messages, **kw):
        self.messages.append(messages)
        self.cache_keys.append(kw.get("cache_key"))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.starts.append(time.monotonic())
        if self.on_call is not None:
            self.on_call()
        if self.delay:
            time.sleep(self.delay)
        self.active -= 1
        return self.actions.pop(0) if self.actions else {"action": "continue", "params": {}}, {"usage": {}}


class Transport:
    def __init__(self):
        self.calls = []

    def __call__(self, req):
        self.calls.append(req)
        return {"executed": True, "vla_stopped": True}


def monitor(tmp_path, agent, interval=0.01):
    transport = Transport()
    events = []
    mon = VlaAgentMonitor(agent, transport, tmp_path, interval, lambda kind, **kw: events.append((kind, kw)))
    return mon, transport, events


def test_continue_does_not_stop_vla(tmp_path):
    agent = Agent([{"action": "continue", "params": {}}])
    mon, transport, _ = monitor(tmp_path, agent)
    mon.process(tmp_path / "latest.json", manifest())
    assert mon.calls == 1 and not mon.triggered and transport.calls == []


def test_stop_uses_dedicated_vla_stop(tmp_path):
    agent = Agent([{"action": "stop", "params": {}, "reason": "object falling"}])
    mon, transport, events = monitor(tmp_path, agent)
    mon.process(tmp_path / "latest.json", manifest())
    assert transport.calls == [{"cmd": "vla_stop", "run": tmp_path.name, "action": "stop", "reason": "object falling"}]
    assert mon.triggered and any(k == "vla_monitor_takeover" for k, _ in events)
    assert mon.decision["action"] == "stop" and mon.decision["reason"] == "object falling" and mon.decision["run"] == tmp_path.name


def test_done_marks_completion_without_stopping_vla(tmp_path):
    """方案 B（用户 2026-12-03 选择）：done 只记为完成、不发送 vla_stop，VLA 继续执行到自行结束（放回铲子）。"""
    agent = Agent([{"action": "done", "params": {}, "reason": "tablet placed"}])
    mon, transport, events = monitor(tmp_path, agent)
    mon.process(tmp_path / "latest.json", manifest())
    assert transport.calls == []
    assert mon.completed and not mon.triggered and mon.takeovers == 0
    assert mon.decision == dict(mon.decision, action="done", reason="tablet placed", run=tmp_path.name, vla_stopped=False)
    assert any(k == "vla_monitor_complete" for k, _ in events)
    assert not mon._closing.is_set()                                  # 只结束该次运行的监测


def test_response_after_normal_completion_is_discarded(tmp_path):
    agent = Agent([{"action": "stop", "params": {}}])
    mon, transport, events = monitor(tmp_path, agent)
    mon._closing.set()
    mon.process(tmp_path / "latest.json", manifest())
    assert transport.calls == [] and not mon.triggered
    assert any(k == "vla_monitor_discard_after_stop" for k, _ in events)


def test_periodic_loop_has_single_flight_and_consumes_latest(tmp_path):
    root = tmp_path / "run_obs"
    root.mkdir()
    path = root / "latest.json"
    state = {"seq": 0}

    def publish():
        state["seq"] += 1
        path.write_text(json.dumps(manifest(state["seq"])))

    agent = Agent([], delay=0.04, on_call=publish)
    mon, transport, _ = monitor(tmp_path, agent)
    mon.start()
    publish()
    time.sleep(0.16)
    mon.stop()
    assert agent.max_active == 1 and agent.starts and len(agent.starts) >= 2
    assert all(b - a >= 0.035 for a, b in zip(agent.starts, agent.starts[1:]))
    assert transport.calls == []


def test_stale_observation_does_not_trigger_agent(tmp_path):
    root = tmp_path / "old_obs"
    root.mkdir()
    (root / "latest.json").write_text(json.dumps(manifest(wall_s=0.0)))
    agent = Agent([])
    mon, _, _ = monitor(tmp_path, agent)
    mon.start()
    time.sleep(0.08)
    mon.stop()
    assert mon.calls == 0


class RejectingTransport(Transport):
    """rb_server 拒绝 vla_stop（例如该指令尚未实现、VLA 已结束）。"""

    def __call__(self, req):
        self.calls.append(req)
        raise RuntimeError("vla_stop 失败：未知指令 'vla_stop'")


def test_failed_vla_stop_is_logged_and_monitoring_continues(tmp_path):
    """vla_stop 发送失败：VLA 没有被停止，stop 判定不生效，下一个周期照常监测并可再次判定 stop。"""
    agent = Agent([{"action": "stop", "params": {}, "reason": "falling"}, {"action": "stop", "params": {}, "reason": "falling"}])
    transport = RejectingTransport()
    events = []
    mon = VlaAgentMonitor(agent, transport, tmp_path, 0.01, lambda kind, **kw: events.append((kind, kw)))
    mon.process(tmp_path / "latest.json", manifest(1))
    assert [c["cmd"] for c in transport.calls] == ["vla_stop"]
    assert not mon.triggered and mon.decision is None and not mon._closing.is_set()
    assert any(k == "vla_monitor_error" and "vla_stop" in kw["error"] for k, kw in events)
    mon.transport = Transport()
    mon.process(tmp_path / "latest.json", manifest(2))
    assert mon.triggered and mon.takeovers == 1


# ---- 观测历史、缓存 key 与图像缩放（2026-12-03） ---------------------------------------------------------------------- #

def hist_monitor(tmp_path, agent, **kw):
    events = []
    mon = VlaAgentMonitor(agent, Transport(), tmp_path, 0.01, lambda kind, **k: events.append((kind, k)), **kw)
    return mon, events


def roles(messages):
    return [m["role"] for m in messages]


def test_history_appends_previous_observations_and_judgments_in_order(tmp_path):
    acts = [{"action": "continue", "params": {}, "reason": f"step {i}"} for i in range(3)]
    agent = Agent(acts)
    mon, events = hist_monitor(tmp_path, agent, history_calls=8)
    run = tmp_path / "093000_tablet_1_obs" / "latest.json"
    for seq in (1, 2, 3):
        mon.process(run, manifest(seq))
    first, third = agent.messages[0], agent.messages[2]
    assert roles(first) == ["system", "user"]
    assert roles(third) == ["system", "user", "assistant", "user", "assistant", "user"]
    assert [json.loads(m["content"])["reason"] for m in third if m["role"] == "assistant"] == ["step 0", "step 1"]
    assert json.loads(third[-1]["content"][0]["text"])["elapsed_s"] == 1.0
    # 前缀不变（方舟隐式缓存的条件）：第 3 次请求的开头与第 2 次请求完全相同
    assert third[:len(agent.messages[1])] == agent.messages[1]
    assert "此前各次的观测" in first[0]["content"]
    assert len(set(agent.cache_keys)) == 1 and agent.cache_keys[0].startswith("vla_monitor_")
    assert [k["history"] for kind, k in events if kind == "vla_monitor_call"] == [0, 1, 2]


def test_history_resets_for_a_new_vla_run_and_uses_a_new_cache_key(tmp_path):
    agent = Agent([])
    mon, _ = hist_monitor(tmp_path, agent, history_calls=8)
    mon.process(tmp_path / "a_obs" / "latest.json", manifest(1))
    mon.process(tmp_path / "a_obs" / "latest.json", manifest(2))
    mon.process(tmp_path / "b_obs" / "latest.json", manifest(1))
    assert roles(agent.messages[2]) == ["system", "user"]
    assert agent.cache_keys[0] == agent.cache_keys[1] != agent.cache_keys[2]


def test_history_is_trimmed_by_half_when_it_exceeds_the_limit(tmp_path):
    agent = Agent([])
    mon, _ = hist_monitor(tmp_path, agent, history_calls=4)
    run = tmp_path / "r_obs" / "latest.json"
    for seq in range(1, 8):
        mon.process(run, manifest(seq))
    sent = [roles(m).count("assistant") for m in agent.messages]
    assert sent == [0, 1, 2, 3, 4, 2, 3]          # 第 6 次超过 4 轮：保留最近 2 轮后继续累积
    assert max(sent) <= 4


def test_failed_call_is_not_added_to_history(tmp_path):
    class Flaky(Agent):
        def decide(self, messages, **kw):
            if len(self.messages) == 1:
                self.messages.append(messages)
                raise RuntimeError("timeout")
            return super().decide(messages, **kw)

    agent = Flaky([])
    mon, events = hist_monitor(tmp_path, agent, history_calls=8)
    run = tmp_path / "r_obs" / "latest.json"
    for seq in (1, 2, 3):
        mon.process(run, manifest(seq))
    assert roles(agent.messages[2]) == ["system", "user", "assistant", "user"]
    assert any(kind == "vla_monitor_error" for kind, _ in events)


def test_default_keeps_single_frame_full_size_high_detail_without_cache_key(tmp_path):
    import cv2
    import numpy as np

    obs = tmp_path / "r_obs"
    obs.mkdir()
    cv2.imwrite(str(obs / "000001_head.jpg"), np.zeros((960, 1280, 3), np.uint8))
    m = dict(manifest(1), images={"head": "000001_head.jpg"})
    agent = Agent([])
    mon, _ = hist_monitor(tmp_path, agent)
    mon.process(obs / "latest.json", m)
    mon.process(obs / "latest.json", dict(m, seq=2))
    assert roles(agent.messages[1]) == ["system", "user"] and agent.cache_keys == [None, None]
    assert "此前各次的观测" not in agent.messages[0][0]["content"]
    part = agent.messages[0][1]["content"][2]
    assert part["image_url"]["detail"] == "high"
    img = cv2.imdecode(np.frombuffer(__import__("base64").b64decode(part["image_url"]["url"].split(",", 1)[1]), np.uint8), 1)
    assert img.shape[:2] == (960, 1280)


def test_images_are_downscaled_with_the_requested_detail(tmp_path):
    import base64

    import cv2
    import numpy as np

    obs = tmp_path / "r_obs"
    obs.mkdir()
    cv2.imwrite(str(obs / "000001_head.jpg"), np.zeros((960, 1280, 3), np.uint8))
    cv2.imwrite(str(obs / "000001_left_wrist.jpg"), np.zeros((300, 400, 3), np.uint8))
    m = dict(manifest(1), images={"head": "000001_head.jpg", "left_wrist": "000001_left_wrist.jpg"})
    agent = Agent([])
    mon, _ = hist_monitor(tmp_path, agent, history_calls=2, image_side=640, detail="low")
    mon.process(obs / "latest.json", m)
    parts = [p for p in agent.messages[0][1]["content"] if p["type"] == "image_url"]
    shapes = [cv2.imdecode(np.frombuffer(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]), np.uint8), 1).shape[:2]
              for p in parts]
    assert shapes == [(480, 640), (300, 400)]      # 不大于长边上限的图像按原尺寸发送
    assert {p["image_url"]["detail"] for p in parts} == {"low"}


def test_request_file_records_history_images_and_cache_key(tmp_path):
    from test_agent_io import OutputAgent

    import sail

    agent = OutputAgent([{"action": "continue", "params": {}, "reason": "a"}, {"action": "continue", "params": {}, "reason": "b"}])
    seen = []
    orig = agent.decide

    def decide(messages, **kw):
        seen.append(kw.get("cache_key"))
        return orig(messages)

    agent.decide = decide
    from test_sail import PLAN

    runner = sail.LegacyRunner(PLAN, "c", agent_scope="batch", agent=agent, transport=lambda req: {}, out=tmp_path / "o")
    logged = []
    mon = VlaAgentMonitor(agent, runner.transport, tmp_path, 0.01, lambda kind, **kw: logged.append((kind, kw)),
                          ask=runner._ask_agent, io_prefix="exec_0001_vla_monitor", history_calls=4)
    import cv2
    import numpy as np

    run = tmp_path / "x_obs" / "latest.json"
    run.parent.mkdir()
    for seq in (1, 2):
        cv2.imwrite(str(run.parent / f"00000{seq}_head.jpg"), np.zeros((96, 128, 3), np.uint8))
    mon.process(run, dict(manifest(1), images={"head": "000001_head.jpg"}, archive_dir=str(tmp_path / "arc")))
    mon.process(run, dict(manifest(2), images={"head": "000002_head.jpg"}, archive_dir=str(tmp_path / "arc")))
    req = json.loads((tmp_path / "o" / logged[1][1]["request_file"]).read_text(encoding="utf-8"))
    assert req["images"]["head"]["archive"] == str(tmp_path / "arc" / "000002_head.jpg")
    assert req["history_images"][0]["head"]["archive"] == str(tmp_path / "arc" / "000001_head.jpg")
    assert req["cache_key"] == seen[0] == seen[1] and seen[0]


def test_openai_agent_sends_prompt_cache_key(monkeypatch):
    import sail

    monkeypatch.setenv("ARK_API_KEY", "offline-test-key")
    agent = sail.OpenAIAgent("m", "https://x/v1", "ARK_API_KEY", stream=False)
    bodies = []

    def fake_request(body, t0):
        bodies.append(body)
        return {"choices": [{"message": {"content": '{"action":"continue","params":{},"reason":"ok"}'}}], "usage": {}}

    monkeypatch.setattr(agent, "_request", fake_request)
    agent.decide([{"role": "user", "content": "x"}], cache_key="vla_monitor_abc")
    agent.decide([{"role": "user", "content": "x"}])
    assert bodies[0]["prompt_cache_key"] == "vla_monitor_abc" and "prompt_cache_key" not in bodies[1]


# ---- 判定针对的运行已经结束（rb_server 回复没有停止）与结束判定（2026-12-03） --------------------------------------- #

class NotRunningTransport(Transport):
    def __call__(self, req):
        self.calls.append(req)
        return {"executed": False, "vla_stopped": False, "note": "VLA 已经结束"}


def test_stale_decision_is_discarded_and_monitoring_continues(tmp_path):
    """判定期间该次运行已经结束（rb_server 回复 vla_stopped: false）：判定作废，不记完成、不进入接管，继续监测下一次运行。"""
    agent = Agent([{"action": "stop", "params": {}, "reason": "old frame"}, {"action": "stop", "params": {}, "reason": "new run"}])
    transport = NotRunningTransport()
    events = []
    mon = VlaAgentMonitor(agent, transport, tmp_path, 0.01, lambda kind, **kw: events.append((kind, kw)))
    mon.process(tmp_path / "a_obs" / "latest.json", manifest())
    assert not mon.completed and not mon.triggered and mon.decision is None and not mon._closing.is_set()
    assert any(k == "vla_monitor_discard_stale" and kw["run"] == "a_obs" for k, kw in events)
    mon.transport = Transport()
    mon.process(tmp_path / "b_obs" / "latest.json", manifest())
    assert mon.triggered and mon.decision["run"] == "b_obs" and mon.transport.calls[0]["run"] == "b_obs"


def test_final_judgment_does_not_send_vla_stop(tmp_path):
    """V0 的结束判定（stop_vla=False）在 VLA 结束后进行：不发送 vla_stop，done 直接记为完成。"""
    agent = Agent([{"action": "done", "params": {}, "reason": "placed"}])
    transport = NotRunningTransport()
    mon = VlaAgentMonitor(agent, transport, tmp_path, 0.01, lambda kind, **kw: None, stop_vla=False)
    mon.process(tmp_path / "latest.json", manifest())
    assert transport.calls == [] and mon.completed and not mon.triggered and mon.decision["action"] == "done"


def test_system_prompt_states_the_completion_condition(tmp_path):
    """完成条件（用户 2026-12-03 给出）：目标物体被放入收纳盒；周期监测与结束判定都使用。"""
    for kw in ({}, {"history_calls": 4}):
        agent = Agent([])
        mon, _ = hist_monitor(tmp_path, agent, **kw)
        mon.process(tmp_path / "r_obs" / "latest.json", manifest())
        system = agent.messages[0][0]["content"]
        assert "目标物体已被放入收纳盒" in system and "目标物体尚未放入收纳盒时不要 done" in system


def test_decided_run_is_no_longer_monitored_but_later_runs_are(tmp_path):
    """某次运行判定 stop / done 后不再监测该次运行；同一次 do 中之后的 VLA 运行照常监测。"""
    for name, seq in (("a_obs", 1), ("b_obs", 1)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "latest.json").write_text(json.dumps(manifest(seq)))
    agent = Agent([{"action": "done", "params": {}, "reason": "placed"}])
    mon, _, _ = monitor(tmp_path, agent)
    mon.start_wall = 0.0
    mon.process(tmp_path / "a_obs" / "latest.json", manifest(1))
    (tmp_path / "a_obs" / "latest.json").write_text(json.dumps(manifest(2)))          # 该次运行继续发布（放回铲子）
    latest = mon._latest()
    assert latest is not None and latest[0].parent.name == "b_obs"
    mon._seen["judge"].add(latest[2])
    assert mon._latest() is None


# ---- 多个请求同时在途、技能说明与思考强度（2026-12-03 晚，18:31 铲取失败到 61.9 s 才判定 stop） ------------------------- #

def payload_elapsed(messages, index=-1):
    return json.loads([m for m in messages if m["role"] == "user"][index]["content"][0]["text"])["elapsed_s"]


def test_a_later_request_can_stop_while_a_slow_one_is_in_flight(tmp_path):
    """max_inflight=2：第 1 个请求在途很久时，按周期对更新的观测发起第 2 个请求；第 2 个的 stop 先生效，第 1 个随后返回的判定作废。"""
    import threading

    root = tmp_path / "r_obs"
    root.mkdir()
    path = root / "latest.json"
    gate = threading.Event()
    first_started = threading.Event()
    lock = threading.Lock()
    state = {"active": 0, "max_active": 0}

    class Slow:
        def decide(self, messages, **kw):
            with lock:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            first = payload_elapsed(messages) == 1.0
            if first:
                first_started.set()
                gate.wait(2.0)
            with lock:
                state["active"] -= 1
            return {"action": "stop", "params": {}, "reason": "slow" if first else "fast"}, {"usage": {}}

    transport = Transport()
    events = []
    mon = VlaAgentMonitor(Slow(), transport, tmp_path, 0.02, lambda kind, **kw: events.append((kind, kw)), max_inflight=2)
    mon.start()
    path.write_text(json.dumps(dict(manifest(1), elapsed_s=1.0)))        # 早于 start 的观测视为上一次运行的，不监测
    assert first_started.wait(2.0)
    path.write_text(json.dumps(dict(manifest(2), elapsed_s=2.0)))
    deadline = time.time() + 2.0
    while not transport.calls and time.time() < deadline:
        time.sleep(0.01)
    gate.set()
    mon.stop()
    assert [c["reason"] for c in transport.calls] == ["fast"] and state["max_active"] == 2
    assert mon.takeovers == 1 and mon.decision["reason"] == "fast"
    assert any(k == "vla_monitor_discard_after_stop" and kw["action"]["reason"] == "slow" for k, kw in events)


def test_single_flight_waits_for_the_previous_request(tmp_path):
    """max_inflight=1（缺省，V0 与此前的 V1）：上一请求返回之前不发起下一请求。"""
    root = tmp_path / "r_obs"
    root.mkdir()
    path = root / "latest.json"
    state = {"seq": 0}

    def publish():
        state["seq"] += 1
        path.write_text(json.dumps(manifest(state["seq"])))

    agent = Agent([], delay=0.05, on_call=publish)
    mon, _, _ = monitor(tmp_path, agent, interval=0.005)
    mon.start()
    publish()
    time.sleep(0.2)
    mon.stop()
    assert agent.max_active == 1 and len(agent.starts) >= 2


def test_history_keeps_observation_order_when_requests_return_out_of_order(tmp_path):
    """同时在途的请求可能晚于更新的观测返回：该轮按观测序号插入历史，之后的请求看到的仍是时间顺序。"""
    agent = Agent([])
    mon, _ = hist_monitor(tmp_path, agent, history_calls=8)
    run = tmp_path / "r_obs" / "latest.json"
    mon.process(run, dict(manifest(3), elapsed_s=3.0))
    mon.process(run, dict(manifest(1), elapsed_s=1.0))        # 较早的观测较晚返回
    mon.process(run, dict(manifest(5), elapsed_s=5.0))
    last = agent.messages[-1]
    assert [payload_elapsed(last, i) for i in range(3)] == [1.0, 3.0, 5.0]


def test_skill_notes_are_appended_to_the_system_message_by_prompt(tmp_path):
    agent = Agent([])
    mon, _ = hist_monitor(tmp_path, agent, history_calls=2, notes={"put tablet away": "铲子是红色撮箕。"})
    mon.process(tmp_path / "a_obs" / "latest.json", manifest())
    mon.process(tmp_path / "b_obs" / "latest.json", dict(manifest(), prompt="other skill"))
    assert agent.messages[0][0]["content"].endswith("本技能的场景与过程：铲子是红色撮箕。")
    assert "本技能的场景与过程" not in agent.messages[1][0]["content"]
    assert "取物失败" in agent.messages[1][0]["content"]                 # 立即 stop 的通用情形对各技能都发送


def test_reasoning_effort_is_passed_to_the_agent_only_when_set(tmp_path):
    seen = []

    class Recording(Agent):
        def decide(self, messages, **kw):
            seen.append(kw)
            return super().decide(messages, **kw)

    mon, _ = hist_monitor(tmp_path, Recording([]), reasoning_effort="low")
    mon.process(tmp_path / "latest.json", manifest())
    mon, _ = hist_monitor(tmp_path, Recording([]))
    mon.process(tmp_path / "latest.json", manifest())
    assert seen == [{"reasoning_effort": "low"}, {}]


def test_openai_agent_sends_reasoning_effort_unless_thinking_is_disabled(monkeypatch):
    import sail

    monkeypatch.setenv("ARK_API_KEY", "offline-test-key")
    bodies = []

    def fake_request(body, t0):
        bodies.append(body)
        return {"choices": [{"message": {"content": '{"action":"continue","params":{},"reason":"ok"}'}}], "usage": {}}

    for thinking in ({"type": "enabled"}, {"type": "disabled"}):
        agent = sail.OpenAIAgent("m", "https://x/v1", "ARK_API_KEY", stream=False, thinking=thinking)
        monkeypatch.setattr(agent, "_request", fake_request)
        agent.decide([{"role": "user", "content": "x"}], reasoning_effort="low")
    assert bodies[0]["reasoning_effort"] == "low" and "reasoning_effort" not in bodies[1]   # disabled 时方舟只接受 minimal


def test_openai_agent_keeps_the_last_output_per_thread(monkeypatch):
    """多个监测请求在不同线程中同时调用 decide：各线程读到的 last_output 是自己那次请求的输出（agent_io 的 response 文件）。"""
    import threading

    import sail

    monkeypatch.setenv("ARK_API_KEY", "offline-test-key")
    agent = sail.OpenAIAgent("m", "https://x/v1", "ARK_API_KEY", stream=False)
    barrier = threading.Barrier(2)

    def fake_request(body, t0):
        text = body["messages"][0]["content"]
        barrier.wait(1.0)                       # 两个请求都在途之后才返回
        return {"choices": [{"message": {"content": json.dumps({"action": "continue", "params": {}, "reason": text})}}], "usage": {}}

    monkeypatch.setattr(agent, "_request", fake_request)
    got = {}

    def call(text):
        agent.decide([{"role": "user", "content": text}])
        got[text] = json.loads(agent.last_output)["reason"]

    threads = [threading.Thread(target=call, args=(t,)) for t in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == {"a": "a", "b": "b"}


# ---- 单帧感知 + 程序判定 + 复核，停住不动由关节角判定（2026-12-03 晚，用户同意） -------------------------------------- #

NEAR = {"target_on_table": "yes", "target_in_tool": "no", "target_in_box": "no", "tool": "held_near_target",
        "evidence": "铲口贴在充电宝旁"}
AWAY_EMPTY = {"target_on_table": "yes", "target_in_tool": "no", "target_in_box": "no", "tool": "held_away",
              "evidence": "空铲子在收纳盒旁"}
IN_BOX = {"target_on_table": "no", "target_in_tool": "no", "target_in_box": "yes", "tool": "held_away",
          "evidence": "充电宝在 2 号格内"}


class Perceiver:
    """按观测的 elapsed_s 回答感知字段；记录每次请求的关键字参数与消息条数。"""

    def __init__(self, by_elapsed):
        self.by_elapsed = by_elapsed
        self.kw = []
        self.sizes = []

    def decide(self, messages, **kw):
        self.kw.append(kw)
        self.sizes.append(len(messages))
        elapsed = payload_elapsed(messages)
        return {"action": "continue", "params": dict(self.by_elapsed.get(elapsed, {})), "reason": "画面"}, {"usage": {}}


def perceive_monitor(tmp_path, agent, **kw):
    transport = Transport()
    events = []
    mon = VlaAgentMonitor(agent, transport, tmp_path, 0.01, lambda kind, **k: events.append((kind, k)), perceive=True, **kw)
    return mon, transport, events


def frame(seq, elapsed, state=None, started=True):
    return dict(manifest(seq), elapsed_s=elapsed, state=state if state is not None else [0.1 * seq] * 16, started=started)


def tick(mon, run, seq, elapsed, newer=None, **kw):
    """以 seq 的观测做一个感知周期；newer 给出时 latest.json 已更新到该帧（复核取用）。"""
    run.parent.mkdir(exist_ok=True)
    run.write_text(json.dumps(frame(*(newer or (seq, elapsed)), **kw)))
    mon.perceive_tick(run, frame(seq, elapsed, **kw))


def test_pick_failure_is_stopped_after_the_recheck_agrees(tmp_path):
    agent = Perceiver({1.0: NEAR, 2.0: AWAY_EMPTY, 2.4: AWAY_EMPTY})
    mon, transport, events = perceive_monitor(tmp_path, agent)
    run = tmp_path / "r_obs" / "latest.json"
    tick(mon, run, 5, 1.0)
    assert transport.calls == []
    tick(mon, run, 10, 2.0, newer=(12, 2.4))
    assert [c["cmd"] for c in transport.calls] == ["vla_stop"] and "取物失败" in transport.calls[0]["reason"]
    assert "感知 seq 10 与复核 seq 12 一致" in transport.calls[0]["reason"]
    assert mon.decision["source"] == "perceive" and mon.decision["seq"] == 12 and mon.takeovers == 1
    assert all(k == {"thinking": {"type": "disabled"}} for k in agent.kw) and set(agent.sizes) == {2}   # 关闭思考、不带历史
    assert [k.get("channel") for kind, k in events if kind == "vla_monitor_call"] == ["perceive", "perceive", "recheck"]


def test_a_recheck_that_disagrees_does_not_stop(tmp_path):
    agent = Perceiver({1.0: NEAR, 2.0: AWAY_EMPTY, 2.4: NEAR})
    mon, transport, events = perceive_monitor(tmp_path, agent)
    run = tmp_path / "r_obs" / "latest.json"
    tick(mon, run, 5, 1.0)
    tick(mon, run, 10, 2.0, newer=(12, 2.4))
    assert transport.calls == [] and mon.decision is None
    assert any(kind == "vla_monitor_recheck" and k["confirmed"] is False for kind, k in events)


def test_the_tool_leaving_before_it_reached_the_target_is_not_a_pick_failure(tmp_path):
    """拿起铲子移向目标物体的途中：铲子被夹着、不在目标物体旁，目标物体本来就在桌面上，不算取物失败，也不复核。"""
    agent = Perceiver({1.0: AWAY_EMPTY, 2.0: AWAY_EMPTY})
    mon, transport, events = perceive_monitor(tmp_path, agent)
    run = tmp_path / "r_obs" / "latest.json"
    tick(mon, run, 5, 1.0)
    tick(mon, run, 10, 2.0)
    assert transport.calls == [] and len(agent.kw) == 2 and not any(kind == "vla_monitor_recheck" for kind, _ in events)


def test_target_in_box_is_completed_after_the_recheck_without_stopping_vla(tmp_path):
    agent = Perceiver({3.0: IN_BOX, 3.4: IN_BOX})
    mon, transport, _ = perceive_monitor(tmp_path, agent)
    tick(mon, tmp_path / "r_obs" / "latest.json", 15, 3.0, newer=(17, 3.4))
    assert transport.calls == [] and mon.completed and mon.decision["action"] == "done" and mon.decision["source"] == "perceive"


def test_a_pause_is_not_stopped_by_the_monitor(tmp_path):
    """2026-12-04 11:09 实机：铲子抬起后两臂静止约 17 s 被停住不动的规则停止，用户判断不应介入、至多等 1 分钟。监测不再按关节角判定
    停住不动（停滞由 rb 的结束判定在指令 60 s 不变时结束），两臂静止 55 s 期间不停止 VLA。"""
    agent = Perceiver({})
    mon, transport, events = perceive_monitor(tmp_path, agent)
    run = tmp_path / "r_obs" / "latest.json"
    still = [0.3] * 16
    tick(mon, run, 1, 0.0, state=[0.0] * 16, started=False)
    for k in range(1, 12):
        tick(mon, run, 25 * k, 5.0 * k, state=still)
    assert transport.calls == [] and mon.decision is None and len(agent.kw) == 12
    assert not [e for e in events if e[0] == "vla_monitor_rule"]


# ---- 反复开合夹爪（2026-12-04 10:32 实机：左夹爪空夹约 60 s，97 s 才由思考判定 stop） ------------------------------- #

def square_grip(t0, t1, period, low=0.02, high=0.095, right=0.005):
    """t0~t1 s 每 0.2 s 一帧：左夹爪每 period s 先张开（high）后合拢（low）一次，右夹爪保持夹着铲子（right）。"""
    rows, k = [], 0
    while t0 + 0.2 * k < t1 - 1e-9:
        t = round(t0 + 0.2 * k, 1)
        rows.append((t, high if (t - t0) % period < period / 2 else low, right))
        k += 1
    return rows


def write_states(tmp_path, rows, tail=""):
    """追加到归档目录的 states.jsonl（格式同 vla/observation.py）；tail 为写到一半、尚无换行的内容。"""
    archive = tmp_path / "r_archive"
    archive.mkdir(exist_ok=True)
    with open(archive / "states.jsonl", "a", encoding="utf-8") as f:
        for t, wl, wr in rows:
            f.write(json.dumps({"seq": 0, "wall_s": 0.0, "elapsed_s": t, "state": [0.0] * 7 + [wl] + [0.0] * 7 + [wr]}) + "\n")
        f.write(tail)


def grip_tick(mon, tmp_path, seq, elapsed):
    run = tmp_path / "r_obs" / "latest.json"
    m = dict(frame(seq, elapsed), archive_dir=str(tmp_path / "r_archive"))
    run.parent.mkdir(exist_ok=True)
    run.write_text(json.dumps(m))
    mon.perceive_tick(run, m)


def test_repeated_gripper_closing_alone_does_not_stop_monitoring(tmp_path):
    agent = Perceiver({})
    mon, transport, _ = perceive_monitor(tmp_path, agent)
    write_states(tmp_path, square_grip(0.0, 20.0, 4.0))
    grip_tick(mon, tmp_path, 100, 20.0)
    assert transport.calls == [] and mon.decision is None and len(agent.kw) == 1


def test_gripper_closing_that_is_sparse_or_small_is_not_a_repeat(tmp_path):
    """合拢间隔 6 s（20 s 内至多 4 次）、或开合幅度只有 2 cm（夹持时的波动）：不判定；右夹爪一直夹着铲子也不计。"""
    for rows in (square_grip(0.0, 40.0, 6.0), square_grip(0.0, 40.0, 2.0, low=0.03, high=0.05)):
        agent = Perceiver({})
        mon, transport, _ = perceive_monitor(tmp_path, agent)
        (tmp_path / "r_archive").mkdir(exist_ok=True)
        (tmp_path / "r_archive" / "states.jsonl").write_text("")
        for i in range(0, len(rows), 25):          # 每 5 s 一个感知周期
            write_states(tmp_path, rows[i:i + 25])
            grip_tick(mon, tmp_path, i + 1, rows[min(i + 24, len(rows) - 1)][0])
        assert transport.calls == [] and len(agent.kw) == len(range(0, len(rows), 25))


def test_a_half_written_state_line_is_read_in_the_next_cycle(tmp_path):
    """半行数据在下一周期补全后才更新夹爪状态。"""
    rows = square_grip(0.0, 18.2, 4.0)
    assert rows[-1] == (18.0, 0.02, 0.005)
    t, wl, wr = rows[-1]
    last = json.dumps({"seq": 0, "elapsed_s": t, "state": [0.0] * 7 + [wl] + [0.0] * 7 + [wr]})
    mon, transport, _ = perceive_monitor(tmp_path, Perceiver({}))
    write_states(tmp_path, rows[:-1], tail=last[:20])
    grip_tick(mon, tmp_path, 1, 18.0)
    assert transport.calls == []
    write_states(tmp_path, [], tail=last[20:] + "\n")
    grip_tick(mon, tmp_path, 2, 18.2)
    assert transport.calls == []
    assert mon._state("r_obs")["grip"]["left"]["t"] == 18.0


# ---- 取物失败的前提：没有夹爪夹着物体（2026-12-04 10:46 实机误停止：左夹爪已从铲中夹起充电宝、右臂放回空铲子） -------- #

def hold_tick(mon, tmp_path, seq, elapsed, newer=None):
    """带归档目录的感知周期；newer 给出时 latest.json 已更新到该帧（复核取用）。"""
    run = tmp_path / "r_obs" / "latest.json"
    run.parent.mkdir(exist_ok=True)
    archive = {"archive_dir": str(tmp_path / "r_archive")}
    run.write_text(json.dumps(dict(frame(*(newer or (seq, elapsed))), **archive)))
    mon.perceive_tick(run, dict(frame(seq, elapsed), **archive))


def test_a_gripper_holding_an_object_suppresses_a_misperceived_pick_failure(tmp_path):
    """感知把桌上外观相近的物体认作目标物体（字段满足取物失败），但左夹爪宽度 1.7 cm 已保持 2 s（夹着物体）：不判定，记 skipped；
    只夹着铲柄（右夹爪 0.5 cm）不算夹着物体，取物失败照常判定。"""
    agent = Perceiver({1.0: NEAR, 2.0: AWAY_EMPTY, 2.4: AWAY_EMPTY})
    mon, transport, events = perceive_monitor(tmp_path, agent)
    write_states(tmp_path, [(round(0.2 * k, 1), 0.017 if k >= 1 else 0.095, 0.005) for k in range(11)])   # 0.2~2.0 s 左夹爪 1.7 cm
    hold_tick(mon, tmp_path, 5, 1.0)
    hold_tick(mon, tmp_path, 10, 2.0, newer=(12, 2.4))
    assert transport.calls == [] and mon.decision is None
    skipped = [k for kind, k in events if kind == "vla_monitor_rule_skipped"]
    assert len(skipped) == 1 and "左夹爪宽度 1.7 cm、已保持 1.8 s" in skipped[0]["holding"]

    agent2 = Perceiver({1.0: NEAR, 2.0: AWAY_EMPTY, 2.4: AWAY_EMPTY})
    other = tmp_path / "scoop_only"
    other.mkdir()
    mon2, transport2, _ = perceive_monitor(other, agent2)
    write_states(other, [(round(0.2 * k, 1), 0.003, 0.005) for k in range(11)])      # 左夹爪全闭、右夹爪夹着铲柄
    hold_tick(mon2, other, 5, 1.0)
    hold_tick(mon2, other, 10, 2.0, newer=(12, 2.4))
    assert [c["cmd"] for c in transport2.calls] == ["vla_stop"] and "取物失败" in transport2.calls[0]["reason"]


TOOL_ON_TABLE = {"target_on_table": "yes", "target_in_tool": "no", "target_in_box": "no", "tool": "on_table",
                 "evidence": "铲子放在桌面上，平板仍平放在桌面"}


def test_a_tool_released_while_the_target_stays_on_the_table_is_stopped(tmp_path):
    """2026-12-04 11:43 实机平板：铲子到过平板旁后右夹爪松开铲子（约 40 s），平板仍在桌面。张开之前感知把夹着、贴在桌面上的铲子
    答成在桌面上，不判定；张开之后同样的感知经复核判定 stop。左夹爪夹着物体（1.7 cm）时不判定，记 skipped。"""
    agent = Perceiver({1.0: NEAR, 3.0: TOOL_ON_TABLE, 5.0: TOOL_ON_TABLE, 5.4: TOOL_ON_TABLE})
    mon, transport, events = perceive_monitor(tmp_path, agent)
    write_states(tmp_path, [(round(0.2 * k, 1), 0.003, 0.005 if k else 0.1) for k in range(6)])   # 0.2~1.0 s 右夹爪夹着铲柄
    hold_tick(mon, tmp_path, 5, 1.0)
    write_states(tmp_path, [(round(0.2 * k, 1), 0.003, 0.005) for k in range(6, 16)])      # 1.2~3.0 s 仍夹着
    hold_tick(mon, tmp_path, 15, 3.0)
    assert transport.calls == []
    write_states(tmp_path, [(round(0.2 * k, 1), 0.003, 0.1) for k in range(16, 28)])       # 3.2 s 起右夹爪张开
    hold_tick(mon, tmp_path, 25, 5.0, newer=(27, 5.4))
    assert [c["cmd"] for c in transport.calls] == ["vla_stop"]
    assert "右夹爪在 3 s 张开后铲子在桌面上" in transport.calls[0]["reason"] and mon.decision["source"] == "perceive"

    held = tmp_path / "held"
    held.mkdir()
    mon2, transport2, events2 = perceive_monitor(held, Perceiver({1.0: NEAR, 5.0: TOOL_ON_TABLE}))
    write_states(held, [(round(0.2 * k, 1), 0.003, 0.005 if k else 0.1) for k in range(6)])
    hold_tick(mon2, held, 5, 1.0)
    write_states(held, [(round(0.2 * k, 1), 0.017, 0.1) for k in range(6, 26)])           # 右夹爪张开，左夹爪夹着物体
    hold_tick(mon2, held, 25, 5.0)
    assert transport2.calls == [] and [k["rule"] for kind, k in events2 if kind == "vla_monitor_rule_skipped"] == ["tool_released"]


def test_a_gripper_passing_through_the_holding_width_is_not_holding(tmp_path):
    """夹爪合拢或张开途中经过 0.8~7 cm（每帧变化超过 2 mm、不足 1 s）：不算夹着物体。"""
    mon, _, _ = perceive_monitor(tmp_path, Perceiver({}))
    widths = [0.095, 0.08, 0.065, 0.05, 0.035, 0.02, 0.005, 0.003, 0.003]
    write_states(tmp_path, [(round(0.2 * k, 1), w, 0.005) for k, w in enumerate(widths)])
    mon._ingest_states("r_obs", {"archive_dir": str(tmp_path / "r_archive")})
    assert mon._holding("r_obs") == {}
    write_states(tmp_path, [(round(1.8 + 0.2 * k, 1), 0.017 + 0.001 * (k % 2), 0.005) for k in range(1, 7)])   # 1.7~1.8 cm 抖动 1.2 s
    mon._ingest_states("r_obs", {"archive_dir": str(tmp_path / "r_archive")})
    assert set(mon._holding("r_obs")) == {"left"}


def test_perception_and_judge_requests_run_at_their_own_intervals(tmp_path):
    import threading

    root = tmp_path / "r_obs"
    root.mkdir()
    lock = threading.Lock()
    state = {"seq": 0, "perceive": 0, "judge": 0, "active_perceive": 0, "max_perceive": 0}

    class Both:
        def decide(self, messages, **kw):
            kind = "perceive" if kw.get("thinking") == {"type": "disabled"} else "judge"
            with lock:
                state[kind] += 1
                if kind == "perceive":
                    state["active_perceive"] += 1
                    state["max_perceive"] = max(state["max_perceive"], state["active_perceive"])
            time.sleep(0.01)
            with lock:
                if kind == "perceive":
                    state["active_perceive"] -= 1
            return {"action": "continue", "params": {}, "reason": kind}, {"usage": {}}

    mon = VlaAgentMonitor(Both(), Transport(), tmp_path, 0.05, lambda kind, **k: None, perceive=True, judge_interval_s=0.4,
                          history_calls=4, reasoning_effort="low")
    mon.start()
    t_end = time.time() + 0.6
    while time.time() < t_end:
        state["seq"] += 1
        (root / "latest.json").write_text(json.dumps(frame(state["seq"], state["seq"] * 0.01)))
        time.sleep(0.005)
    mon.stop()
    assert state["judge"] >= 2 and state["perceive"] >= 2 * state["judge"] and state["max_perceive"] == 1


def test_openai_agent_per_request_thinking_override(monkeypatch):
    import sail

    monkeypatch.setenv("ARK_API_KEY", "offline-test-key")
    bodies = []

    def fake_request(body, t0):
        bodies.append(body)
        return {"choices": [{"message": {"content": '{"action":"continue","params":{},"reason":"ok"}'}}], "usage": {}}

    agent = sail.OpenAIAgent("m", "https://x/v1", "ARK_API_KEY", stream=False, thinking={"type": "enabled"})
    monkeypatch.setattr(agent, "_request", fake_request)
    agent.decide([{"role": "user", "content": "x"}], thinking={"type": "disabled"}, reasoning_effort="low")
    agent.decide([{"role": "user", "content": "x"}], reasoning_effort="low")
    assert bodies[0]["thinking"] == {"type": "disabled"} and "reasoning_effort" not in bodies[0]
    assert bodies[1]["thinking"] == {"type": "enabled"} and bodies[1]["reasoning_effort"] == "low"
