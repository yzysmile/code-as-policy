"""条件 a 独立直控：只给图像、关节角、夹爪与参考文件（标定、URDF、碰撞模型），不给程序算出的位姿（2026-11-30）；
Agent 通过 robot_utils 的接口（plan_p / plan_l / move_p / move_l / move_j / set_gripper）直接控制，看不到执行指令的服务名与仓库名（2026-12-02）。"""

from __future__ import annotations

import json

import pytest

import sail
from test_sail import PLAN, FakeAgent, FakeTransport, action, failure, result


class PoseTransport(FakeTransport):
    """state 带位姿 / TCP，ping 给出标定文件路径，move_tcp 结果带位姿：用于检查条件 a 不把这些交给 Agent。"""

    def __init__(self, calib, results=()):
        super().__init__(results)
        self.calib = calib

    def __call__(self, req):
        if req["cmd"] == "ping":
            self.calls.append(dict(req))
            return {"calib": str(self.calib), "tcp_link7": {"left": [0.175, 0, -0.0235]}, "tcp_source": {"left": "test"}}
        if req["cmd"] == "state":
            self.calls.append(dict(req))
            arm = {"joints": [0.1] * 7, "gripper_open": 0.5, "gripper_width_m": 0.05, "gripper": {"force_n": 0.2},
                   "pose": [0.1, 0.2, 0.3, 0, 0, 0], "tcp": [0.1, 0.2, 0.1], "tcp_height": 0.1, "estop": False}
            return {"left": dict(arm), "right": dict(arm)}
        if req["cmd"] == "ru_info":
            self.calls.append(dict(req))
            return {"collision": {"obstacle_margin": 0.04, "obstacles": {"head_pillar": {"box": [0.03, 0.04, 0.57]}}},
                    "max_speed": 0.2, "default_speed": 0.1, "gripper_max_width_m": {"left": 0.1, "right": 0.1}}
        if req["cmd"] in ("ru_move_p", "ru_plan_p"):
            self.calls.append(dict(req))
            return {"pose": [1, 2, 3, 0, 0, 0], "executed": True, "q": [0] * 7, "joints": [0.1] * 7}
        return super().__call__(req)


def _direct_payload(agent, k):
    return json.loads(agent.messages[k][1]["content"][0]["text"])


def test_condition_a_gets_joint_state_and_reference_files_only(tmp_path):
    calib = tmp_path / "calibration_test.yaml"
    calib.write_text("schema: robot_calibration/1\ncameras: {}\n", encoding="utf-8")
    transport = PoseTransport(calib)
    agent = FakeAgent([action("move_p", arm="left", pose=[-0.4, 0.0, 0.2, 0, 1.57, 0]), action("done", reason="ok")])
    out = sail.LegacyRunner({"instruction": "把瓶子放进收纳盒"}, "a", agent=agent, transport=transport,
                          out=tmp_path / "o", execute=True).run()
    assert out["direct"]["ok"] is True
    first = _direct_payload(agent, 0)
    st = first["robot_state"]["left"]
    assert st["joints_rad"] == [0.1] * 7 and "pose" not in st and "tcp" not in st and "tcp_height" not in st
    refs = first["reference_files"]
    assert refs["calibration_test.yaml"].startswith("schema") and "tcp_link7" in refs
    assert refs["collision_model"]["collision"]["obstacles"]["head_pillar"]["box"] == [0.03, 0.04, 0.57]
    assert "right_base" in refs["collision_model"]["说明"] and refs["robot_params"]["max_speed"] == 0.2
    assert first["skill_card"]["goal"] == sail.DIRECT_CARD_C["goal"]
    assert "没有任何现成的感知或抓取程序" in agent.messages[0][0]["content"]
    assert "robot_utils" in agent.messages[0][0]["content"] and "move_p" in agent.messages[0][0]["content"]
    # Agent 的动作按 robot_utils 的名字，映射到控制器指令并带 execute；工具结果只回传白名单字段
    sent = [c for c in transport.calls if c["cmd"] == "ru_move_p"]
    assert sent == [{"cmd": "ru_move_p", "arm": "left", "pose": [-0.4, 0.0, 0.2, 0, 1.57, 0], "execute": True}]
    recent = _direct_payload(agent, 1)["recent_steps"][0]
    assert recent["ok"] is True and "pose" not in recent["result"] and "'q'" not in recent["result"] and "'executed': True" in recent["result"]


def test_condition_a_never_shows_the_server_or_repository_names_to_the_agent(tmp_path):
    """交给 Agent 的全部文字（system、技能卡片、参考文件、每一步的反馈）不含 rb_server / llm_grasp / 内部指令名 / 旧工具名；
    控制器的报错（含 Python 的缺参数报错带函数名）经 scrub_for_agent 处理，日志保留原文。"""
    calib = tmp_path / "calibration_test.yaml"
    calib.write_text("schema: robot_calibration/1\n", encoding="utf-8")

    class ErrTransport(PoseTransport):
        def __call__(self, req):
            if req["cmd"] == "ru_move_l":
                self.calls.append(dict(req))
                raise sail.SailError("cmd_ru_move_l() missing 1 required positional argument: 'pose'；无法连接 rb_server /tmp/llm_grasp.sock")
            return super().__call__(req)

    transport = ErrTransport(calib)
    agent = FakeAgent([action("move_l", arm="left"), action("move_l", arm="left", speed=0.1, bogus=1), action("move_xyz", arm="left"),
                       action("done", reason="ok")])
    out = sail.LegacyRunner({"instruction": "把瓶子放进收纳盒"}, "a", agent=agent, transport=transport, out=tmp_path / "o", execute=True).run()
    assert out["direct"]["ok"] is True
    texts = [json.dumps(m, ensure_ascii=False) for msgs in agent.messages for m in msgs]
    for t in texts:
        for word in ("rb_server", "llm_grasp", "cmd_ru", "ru_move", "ru_plan", "ru_set", "rbctl"):
            assert word not in t, (word, t[:200])
    steps = _direct_payload(agent, 3)["recent_steps"]
    assert steps[0]["ok"] is False and "move_l 缺少" not in steps[0]["error"] and "控制器" in steps[0]["error"] and "move_l" in steps[0]["error"]
    assert steps[1]["ok"] is False and "bogus" in steps[1]["error"]                      # 未知参数：不下发
    assert sum(c["cmd"] == "ru_move_l" for c in transport.calls) == 1
    assert steps[2]["ok"] is False and "非法直控动作 move_xyz" in steps[2]["error"]


def test_condition_a_also_offers_move_tcp_move_rel_and_gripper(tmp_path):
    """move_tcp / move_rel / gripper（以 TCP 为对象的原有工具）与 robot_utils 的接口一并提供：按原指令下发并带 execute，参数与结果同样受限。"""
    calib = tmp_path / "calibration_test.yaml"
    calib.write_text("schema: robot_calibration/1\n", encoding="utf-8")
    transport = PoseTransport(calib)
    agent = FakeAgent([action("move_tcp", arm="left", p=[-0.4, 0.0, 0.2], psi=0.0, tilt=0.1), action("move_rel", arm="left", d=[0, 0, 0.01]),
                       action("gripper", arm="left", width_m=0.05), action("move_tcp", arm="left", p=[-0.4, 0, 0.2], psi=0, pose=[0] * 6),
                       action("done", reason="ok")])
    out = sail.LegacyRunner({"instruction": "把瓶子放进收纳盒"}, "a", agent=agent, transport=transport, out=tmp_path / "o", execute=True).run()
    assert out["direct"]["ok"] is True
    cmds = [c for c in transport.calls if c["cmd"] in ("move_tcp", "move_rel", "gripper")]
    assert [(c["cmd"], c["execute"]) for c in cmds] == [("move_tcp", True), ("move_rel", True), ("gripper", True)]
    assert cmds[0]["tilt"] == 0.1 and cmds[2]["width_m"] == 0.05
    card = _direct_payload(agent, 0)["skill_card"]["tools"]
    assert {"move_tcp", "move_rel", "gripper", "move_p", "set_gripper"} <= set(card)
    assert "move_tcp" in agent.messages[0][0]["content"]
    last = _direct_payload(agent, 4)["recent_steps"]
    assert last[-1]["ok"] is False and "pose" in last[-1]["error"]                       # move_tcp 没有 pose 参数：不下发


def test_condition_a_has_no_time_limit_by_default_and_carries_time_reasons_and_notes(tmp_path):
    """2026-12-02 14:07：c 在 900 s 内只走了 7 步。此后 c 缺省不限时；每一步给已用 / 剩余时间、最近几步的理由与 Agent 的 notes，
    不再提供 get_images；交给 Agent 的文本、思考内容与 Agent 实际收到的工具结果另存，返回总用时与模型决策用时。"""
    calib = tmp_path / "calibration_test.yaml"
    calib.write_text("schema: robot_calibration/1\n", encoding="utf-8")
    transport = PoseTransport(calib)
    first = dict(action("move_p", arm="left", pose=[-0.4, 0.0, 0.2, 0, 1.57, 0]), reason="纸巾中心约 (-0.38,-0.06)",
                 notes={"tissue": [-0.38, -0.06, 0.0]})
    agent = FakeAgent([first, action("get_images"), action("done", reason="ok")])
    agent.last_reasoning = "先按桌面平面求交点……"
    runner = sail.LegacyRunner({"instruction": "将纸巾放到收纳盒"}, "a", agent=agent, transport=transport, out=tmp_path / "o", execute=True)
    assert runner.direct_time_budget_s == float("inf")
    out = runner.run()
    assert out["direct"]["ok"] is True and out["direct"]["elapsed_s"] >= out["direct"]["decide_s"] >= 0
    p0, p1, p2 = (_direct_payload(agent, k) for k in range(3))
    assert p0["time"]["remaining_s"] is None and p0["notes"] is None and "get_images" not in p0["skill_card"]["tools"]
    assert "get_images" not in agent.messages[0][0]["content"] and "notes" in agent.messages[0][0]["content"]
    assert p1["recent_steps"][0]["reason"] == "纸巾中心约 (-0.38,-0.06)" and p1["notes"] == {"tissue": [-0.38, -0.06, 0.0]}
    assert p2["notes"] == {"tissue": [-0.38, -0.06, 0.0]}                         # 不输出 notes 时保留上一次的内容
    assert p2["recent_steps"][-1]["ok"] is False and "非法直控动作 get_images" in p2["recent_steps"][-1]["error"]
    io = tmp_path / "o" / "agent_io"
    req = json.loads((io / "direct01_request.json").read_text(encoding="utf-8"))
    assert req["payload"]["reference_files"] == sorted(p0["reference_files"]) and "robot_utils" in req["system"]
    assert "calibration_test.yaml" in json.loads((io / "direct_reference_files.json").read_text(encoding="utf-8"))
    assert (io / "direct01_reasoning.txt").read_text(encoding="utf-8") == "先按桌面平面求交点……"
    events = [json.loads(l) for l in (tmp_path / "o" / f"{runner.trial_id}.jsonl").read_text(encoding="utf-8").splitlines()]
    acts = [e for e in events if e["event"] == "direct_action"]
    assert acts[0]["request_file"] == "agent_io/direct01_request.json" and acts[0]["reasoning_chars"] == len(agent.last_reasoning)
    res = [e for e in events if e["event"] == "direct_tool_result"][0]
    assert "pose" in res["result"] and res["agent_result"] == {"executed": True, "joints": [0.1] * 7}


def test_condition_a_time_budget_still_applies_when_given(tmp_path):
    calib = tmp_path / "calibration_test.yaml"
    calib.write_text("schema: robot_calibration/1\n", encoding="utf-8")
    agent = FakeAgent([action("move_p", arm="left", pose=[-0.4, 0.0, 0.2, 0, 1.57, 0])])
    out = sail.LegacyRunner({"instruction": "x"}, "a", agent=agent, transport=PoseTransport(calib), out=tmp_path / "o", execute=True,
                          direct_time_budget_s=0.0).run()
    assert out["direct"]["ok"] is False and "时间预算用完" in out["direct"]["error"] and agent.messages == []
    assert sail.LegacyRunner(PLAN, "c", agent_scope="batch", transport=PoseTransport(calib), out=tmp_path / "b").direct_time_budget_s == sail.DIRECT_TIME_BUDGET_S


def test_openai_agent_keeps_reasoning_content(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "k")
    replies = [{"choices": [{"message": {"content": '{"action":"done","params":{},"reason":"x"}', "reasoning_content": "想了很久"}}]},
               {"choices": [{"message": {"content": '{"action":"done","params":{},"reason":"x"}'}}]}]
    monkeypatch.setattr(sail.gp, "_request_json", lambda url, key, timeout, body=None: replies.pop(0))
    agent = sail.OpenAIAgent("m", stream=False)
    agent.decide([])
    assert agent.last_reasoning == "想了很久"
    agent.decide([])
    assert agent.last_reasoning is None


@pytest.mark.parametrize("text, action, expect", [
    ("cmd_ru_plan_p() got an unexpected keyword argument 'x'", "plan_p", "plan_p got an unexpected keyword argument 'x'"),
    ("无法连接 rb_server /tmp/llm_grasp.sock", None, "无法连接 控制器 /tmp/控制器.sock"),
    ("TCP 高度 0.7 m 超出 [-0.001, 0.5]", "move_p", "TCP 高度 0.7 m 超出 [-0.001, 0.5]"),
])
def test_scrub_for_agent(text, action, expect):
    assert sail.scrub_for_agent(text, action) == expect


