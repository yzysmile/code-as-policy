"""同一次实验（SAIL trial_id）的任务记录续写与调度事件（viz.Recorder.group / note），以及 rb_server 供 SAIL 调度器使用的指令
（home / rec_note / vla_stop / do 的 trial_id、execution_id、vla_observe）。离线：不连接机器人与网络。

new_4090 副本的同名测试（2026-11-30）中 Recorder 的用例按 feat/vla 的回放目录（<代码目录>/replays/<日期_时分秒_类型>/）改写；
其中 pickplace（失败类型、内部尝试）与 sail（失败历史、事件转发）的用例随这两个模块各自移植，不在本文件。

    cd rb && PYTHONPATH=<robot_utils>/src uv run --no-project --python 3.11 --with numpy --with pyyaml --with opencv-python-headless \\
        --with pin --with scipy --with pytest python -m pytest test_trial_record.py -q
"""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest

import motion
import rb_server
import viz


def recorder(tmp_path):
    return viz.Recorder(tmp_path / "replays", source={"code_root": "/code/a", "host": "test"})


def on_disk(tmp_path, rid) -> dict:
    return json.loads((tmp_path / "replays" / rid / "run.json").read_text(encoding="utf-8"))


# ---------------- viz：同一次实验续写到同一条记录 ----------------
def test_recorder_groups_executions_and_notes_into_one_run(tmp_path):
    rec = recorder(tmp_path)
    rec.note("t1", "run_start", {"condition": "b", "instruction": "整理桌面"})
    rid = rec.run["id"]
    assert rec.run["kind"] == "sail" and rec.run["live"] is True
    rec.group, rec.exec_label = "t1", "exec_0001"
    assert rec.start_run("do", "放进 tray（1 件）") == rid
    rec.plan({"order": ["bottle"], "arms": {"bottle": "left"}, "skipped": [], "plan_s": 2.0})
    rec.obj_start("bottle", "left", "take", {})
    rec.event("code_failure", name="bottle", failure_type="missed_grasp")
    rec.obj_end({"error": "没有夹到"}, status="failed")
    rec.end_run({"completed": []}, None)
    assert rec.run["live"] is True                      # 调度仍在进行
    rec.group = None
    rec.note("t1", "agent_action", {"name": "bottle", "seconds": 35.3, "action": {"action": "change_slot"}})
    rec.group, rec.exec_label = "t1", "exec_0002"
    assert rec.start_run("do", "放进 tray（1 件）") == rid
    rec.plan({"order": ["bottle"], "arms": {"bottle": "right"}, "skipped": [], "plan_s": 1.0})
    rec.obj_start("bottle", "right", "take", {})
    rec.obj_end({"released": True}, status="done")
    rec.end_run({"completed": ["bottle"]}, None)
    rec.group = None
    rec.note("t1", "run_end", {"completed": ["bottle"]})
    r = on_disk(tmp_path, rid)
    assert r["live"] is False and r["sail_live"] is False and set(r["objects"]) == {"bottle", "bottle#2"}
    assert [x["execution_id"] for x in r["executions"]] == ["exec_0001", "exec_0002"]
    assert [x["execution_id"] for x in r["results"]] == ["exec_0001", "exec_0002"]
    kinds = [e["kind"] for e in r["events"] if e.get("src") == "sail"]
    assert kinds[0] == "run_start" and "agent_action" in kinds and "execution_start" in kinds and kinds[-1] == "run_end"
    assert r["objects"]["bottle"]["info"]["execution_id"] == "exec_0001"
    assert r["objects"]["bottle#2"]["info"]["execution_id"] == "exec_0002"
    # 规划合并到第一次的（顺序去重、臂取后一次、任务开始时的规划时间取第一次的），各次原样存入 plans
    assert r["plan"]["order"] == ["bottle"] and r["plan"]["arms"] == {"bottle": "right"} and r["plan"]["plan_s"] == 2.0
    assert len(r["plans"]) == 2
    assert [x["id"] for x in rec.runs()] == [rid]


def test_first_do_of_a_trial_creates_the_record(tmp_path):
    """没有 run_start（调度事件未转发）时，第一次 do 新建该实验的记录，后续 do 续写；记录随每次 do 结束。"""
    rec = recorder(tmp_path)
    rec.group, rec.exec_label = "t2", "exec_0001"
    rid = rec.start_run("do", "第一次")
    rec.end_run({}, None)
    assert rec.run["live"] is False and rec.run["group"] == "t2"
    rec.exec_label = "exec_0002"
    assert rec.start_run("do", "第二次") == rid and rec.run["live"] is True
    rec.end_run({}, "失败")
    r = on_disk(tmp_path, rid)
    assert r["live"] is False and [x["execution_id"] for x in r["executions"]] == ["exec_0001", "exec_0002"]


def test_recorder_without_group_keeps_separate_runs(tmp_path):
    rec = recorder(tmp_path)
    a = rec.start_run("do", "A")
    rec.end_run({}, None)
    b = rec.start_run("do", "B")
    rec.end_run({}, None)
    assert a != b and "group" not in on_disk(tmp_path, a) and on_disk(tmp_path, b)["title"] == "B"


def test_layout_id_of_a_trial_is_listed(tmp_path):
    """布局编号（run_start 的 layout_id）写入记录并由 runs() 列出；更早的记录（没有 layout_id 字段）取 run_start 事件中的值。"""
    rec = recorder(tmp_path)
    rec.note("t1", "run_start", {"condition": "b", "layout_id": "L1", "instruction": "整理桌面"})
    with_layout = rec.run["id"]
    rec.note("t1", "run_end", {})
    rec.note("t2", "run_start", {"condition": "b", "layout_id": None})
    without = rec.run["id"]
    rec.note("t2", "run_end", {})
    d = tmp_path / "replays" / "20261204_145715_sail"                 # 2026-12-04 之前写入的记录
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"id": d.name, "kind": "sail", "t0": 1.0, "objects": {}, "source": {"code_root": "/code/a"},
                                            "events": [{"kind": "run_start", "src": "sail", "layout_id": "L8"}]}))
    assert on_disk(tmp_path, with_layout)["layout_id"] == "L1"
    assert {r["id"]: r["layout_id"] for r in rec.runs()} == {with_layout: "L1", without: None, d.name: "L8"}


def test_events_of_unknown_trial_are_dropped(tmp_path):
    rec = recorder(tmp_path)
    rec.note("t9", "agent_action", {"seconds": 1.0})
    assert rec.run is None and not (tmp_path / "replays").exists()


def test_superseded_trial_record_is_ended(tmp_path):
    """调度仍在进行（sail_live）的记录被新任务取代时结束，不保持“进行中”。"""
    rec = recorder(tmp_path)
    rec.note("t1", "run_start", {"condition": "e"})
    old = rec.run["id"]
    new = rec.start_run("do", "手动任务")
    assert new != old
    r = on_disk(tmp_path, old)
    assert r["live"] is False and r["sail_live"] is False and r["error"] == "被新任务取代"


class StubVideo:
    """代替 viz.CameraVideo：记录相机名、开始 / 停止与时长上限，不启动录像线程。"""
    made: list = []

    def __init__(self, source, run_dir, on_done, encoder=None, max_s=None, name="head"):
        self.dir, self.max_s, self.stopped, self.name = run_dir, max_s, False, name
        self.info = {"file": f"{name}.webm", "recording": True}
        StubVideo.made.append(self)

    def stop(self):
        self.stopped = True


def test_trial_video_spans_executions_until_run_end(tmp_path, monkeypatch):
    StubVideo.made = []
    monkeypatch.setattr(viz, "CameraVideo", StubVideo)
    rec = recorder(tmp_path)
    rec.head_source = lambda: np.zeros((4, 4, 3), np.uint8)
    rec.note("t1", "run_start", {"condition": "b"})
    for k in (1, 2):
        rec.group, rec.exec_label = "t1", f"exec_000{k}"
        rec.start_run("do", f"第 {k} 次")
        rec.end_run({}, None)
        rec.group = None
    assert len(StubVideo.made) == 1 and StubVideo.made[0].max_s == viz.GROUP_VIDEO_MAX_S and not StubVideo.made[0].stopped
    rec.note("t1", "run_end", {})
    assert StubVideo.made[0].stopped
    rec.start_run("do", "单次任务")                                     # 不属于某次实验：录像不设上限，任务结束即停止
    rec.end_run({}, None)
    assert len(StubVideo.made) == 2 and StubVideo.made[1].max_s is None and StubVideo.made[1].stopped


def test_vla_first_and_plan_execution_share_one_record(tmp_path, monkeypatch):
    """实验二 VLA 先行（2026-12-05 用户要求合为一条记录）：VLA 先行的 sail 结束时转发 phase_end，记录保持进行中、三路录像继续；
    plan 执行的 sail 以同一 trial_id 的 run_start 续写，它的 run_end 结束记录并停止三路录像；run_task.sh 补发的 run_end 被丢弃。"""
    StubVideo.made = []
    monkeypatch.setattr(viz, "CameraVideo", StubVideo)
    rec = recorder(tmp_path)
    rec.head_source = lambda: np.zeros((4, 4, 3), np.uint8)
    rec.wrist_sources = {c: (lambda: np.zeros((4, 4, 3), np.uint8)) for c in viz.WRIST_CAMS}
    rec.note("t1", "run_start", {"condition": "b", "instruction": "整理桌面"})
    rid = rec.run["id"]
    assert [v.name for v in StubVideo.made] == ["head", "left_wrist", "right_wrist"]
    assert all(v.max_s == viz.GROUP_VIDEO_MAX_S for v in StubVideo.made)
    assert set(rec.run["wrist_video"]) == {"left_wrist", "right_wrist"}
    rec.group, rec.exec_label = "t1", "vla_0001"                       # rb vla_run（VLA 先行）
    assert rec.start_run("vla", "VLA tablet（先行，不经 plan）") == rid
    rec.obj_start("tablet", "both", "vla", {})
    rec.obj_end({"ok": True}, status="done")
    rec.end_run({"ok": True}, None)
    rec.group = None
    rec.note("t1", "phase_end", {"completed": ["tablet"], "failed": []})
    rec.note("t1", "vla_decision", {"choice": "y", "placed": ["tablet"]})
    assert rec.run["live"] is True and not any(v.stopped for v in StubVideo.made)
    rec.note("t1", "run_start", {"condition": "b", "instruction": "整理桌面"})   # plan 执行的 sail
    assert rec.run["id"] == rid
    rec.group, rec.exec_label = "t1", "exec_0001"
    assert rec.start_run("do", "放进 tray（1 件）") == rid
    rec.obj_start("bottle", "left", "take", {})
    rec.obj_end({"released": True}, status="done")
    rec.end_run({"completed": ["bottle"]}, None)
    rec.group = None
    assert rec.run["live"] is True and not any(v.stopped for v in StubVideo.made)
    rec.note("t1", "run_end", {"completed": ["bottle"], "failed": [], "remaining": []})
    assert len(StubVideo.made) == 3 and all(v.stopped for v in StubVideo.made)
    n_events = len(rec.run["events"])
    rec.note("t1", "run_end", {"reason": "run_task.sh 在执行 plan 之前退出（退出码 0）", "exit_code": 0, "source": "run_task.sh"})
    r = on_disk(tmp_path, rid)
    assert len(r["events"]) == n_events and r["sail_result"]["completed"] == ["bottle"] and "reason" not in r["sail_result"]
    assert r["live"] is False and [x["execution_id"] for x in r["executions"]] == ["vla_0001", "exec_0001"]
    assert set(r["objects"]) == {"tablet", "bottle"} and [x["id"] for x in rec.runs()] == [rid]
    kinds = [e["kind"] for e in r["events"] if e.get("src") == "sail"]
    assert kinds.count("run_start") == 2 and "phase_end" in kinds and "vla_decision" in kinds and kinds[-1] == "run_end"


def test_run_task_closes_a_record_left_open_after_vla_first(tmp_path, monkeypatch):
    """VLA 先行之后、plan 执行开始之前 run_task.sh 退出（选 n、出错）：补发的 run_end（带 reason）结束记录并停止录像。"""
    StubVideo.made = []
    monkeypatch.setattr(viz, "CameraVideo", StubVideo)
    rec = recorder(tmp_path)
    rec.head_source = lambda: np.zeros((4, 4, 3), np.uint8)
    rec.note("t2", "run_start", {"condition": "c"})
    rid = rec.run["id"]
    rec.note("t2", "phase_end", {"completed": [], "failed": ["tablet"]})
    assert rec.run["live"] is True and not StubVideo.made[0].stopped
    rec.note("t2", "run_end", {"reason": "操作员选择 n：结束本次任务，没有生成 plan", "exit_code": 0, "source": "run_task.sh"})
    r = on_disk(tmp_path, rid)
    assert r["live"] is False and r["sail_live"] is False and StubVideo.made[0].stopped
    assert r["sail_result"]["reason"].startswith("操作员选择 n")


# ---------------- rb_server：供 SAIL 调度器使用的指令 ----------------
class FakeArm:
    def __init__(self, q, home):
        self.q = np.asarray(q, float)
        self.settings = type("Settings", (), {"home_joints": list(home)})()

    def get_joints(self):
        return self.q.copy()


class FakeRobot:
    def __init__(self):
        home = [0.0] * 7 + [0.0]
        self.left_arm = FakeArm([0.3] + [0.0] * 6 + [0.5], home)
        self.right_arm = FakeArm([0.0, -0.2] + [0.0] * 5 + [0.5], home)


@pytest.fixture
def svc(tmp_path):
    s = rb_server.Service(FakeRobot(), None, tmp_path, rb_server.Limits())
    return s


def test_home_without_execute_only_reports_the_gap(svc, monkeypatch):
    monkeypatch.setattr(motion, "go_home", lambda *a, **k: pytest.fail("不带 execute 时不应运动"))
    out = svc.cmd_home()
    assert out["max_dq_rad"] == {"left": 0.3, "right": 0.2} and "executed" not in out


def test_home_execute_goes_home_arm_by_arm(svc, monkeypatch):
    calls = []

    def go_home(svc_, arm, speed=None, wait=True):
        calls.append((arm, speed))
        svc_.arm(arm).q = np.asarray(svc_.arm(arm).settings.home_joints, float)

    monkeypatch.setattr(motion, "go_home", go_home)
    out = svc.cmd_home(execute=True)
    assert calls == [("left", svc.lim.max_speed), ("right", svc.lim.max_speed)]           # 缺省先左后右，速度为 max_speed
    assert out["executed"] and out["max_dq_rad_before"] == {"left": 0.3, "right": 0.2}
    assert out["max_dq_rad_after"] == {"left": 0.0, "right": 0.0}
    calls.clear()
    svc.cmd_home(arms="right", execute=True)
    assert calls == [("right", svc.lim.max_speed)]
    with pytest.raises(ValueError):
        svc.cmd_home(arms=["left", "middle"], execute=True)


def test_rec_note_and_vla_stop_do_not_wait_for_a_running_command(svc, monkeypatch):
    """do 执行期间（持有 self.lock）rec_note 与 vla_stop 照常返回；需要锁的指令等待。"""
    monkeypatch.setattr(motion, "go_home", lambda *a, **k: None)
    got = {}

    def call(name, req):
        got[name] = svc.handle(dict(req))

    with svc.lock:
        ths = {n: threading.Thread(target=call, args=(n, r)) for n, r in (
            ("rec_note", {"cmd": "rec_note", "trial_id": "t1", "kind": "run_start", "data": {"condition": "b"}}),
            ("vla_stop", {"cmd": "vla_stop"}),
            ("home", {"cmd": "home"}))}
        for th in ths.values():
            th.start()
        ths["rec_note"].join(5.0)
        ths["vla_stop"].join(5.0)
        assert not ths["rec_note"].is_alive() and not ths["vla_stop"].is_alive()
        assert ths["home"].is_alive()                                       # 需要锁的指令仍在等待
    ths["home"].join(5.0)
    assert got["rec_note"] == {"ok": True, "data": {"noted": True}, "seconds": got["rec_note"]["seconds"]}
    assert svc.rec.run["group"] == "t1" and svc.rec.run["live"] is True
    assert got["vla_stop"]["ok"] and got["vla_stop"]["data"]["vla_stopped"] is False        # 没有正在运行的 VLA：不做任何操作
    assert got["home"]["ok"]


def test_vla_stop_only_stops_a_running_vla(svc):
    class Runner:
        def __init__(self, running):
            self.running, self.reasons = running, []

        def request_stop(self, reason, takeover=None):
            self.reasons.append(reason)
            return self.running

    svc.robot.emergency_stop = lambda: pytest.fail("vla_stop 不应触发硬件急停")
    svc.vla_runner = Runner(True)
    assert svc.cmd_vla_stop() == {"executed": True, "vla_stopped": True} and svc.vla_runner.reasons
    svc.vla_runner = Runner(False)                                          # 已经结束
    assert svc.cmd_vla_stop()["vla_stopped"] is False
    svc.vla_runner = None
    assert svc.cmd_vla_stop()["executed"] is False


def test_vla_stop_checks_the_run_and_passes_the_agent_decision(svc):
    """run 与正在运行的 VLA 的观测目录不符时不停止（判定针对的运行已经结束）；相符时把 action / reason 交给 request_stop。"""
    class Runner:
        observation_run = "120000_tissue_1_obs"

        def __init__(self):
            self.got = []

        def request_stop(self, reason, takeover=None):
            self.got.append((reason, takeover))
            return True

    svc.robot.emergency_stop = lambda: pytest.fail("vla_stop 不应触发硬件急停")
    svc.vla_runner = r = Runner()
    res = svc.cmd_vla_stop(run="115900_tablet_1_obs", action="stop", reason="x")
    assert res["vla_stopped"] is False and "不停止" in res["note"] and r.got == []
    assert svc.cmd_vla_stop(run="120000_tissue_1_obs", action="stop", reason="纸巾掉落")["vla_stopped"] is True
    reason, takeover = r.got[0]
    assert "stop" in reason and takeover["action"] == "stop" and takeover["reason"] == "纸巾掉落"
    assert takeover["run"] == "120000_tissue_1_obs"
    assert svc.handle({"cmd": "vla_stop", "run": "120000_tissue_1_obs", "action": "done", "reason": "放好了"})["ok"]


def test_do_sets_the_trial_group_only_during_the_call(svc, monkeypatch):
    seen = []

    def fake_do(plan, speed=None, execute=False, vla_dry_run=False, vla_observe=False):
        seen.append((svc.rec.group, svc.rec.exec_label, vla_observe, svc.recovery is not None))
        if plan.get("boom"):
            raise RuntimeError("boom")
        return {"accepted": True}

    monkeypatch.setattr(svc, "_do", fake_do)
    out = svc.cmd_do({}, trial_id="t1", execution_id="exec_0003", vla_observe=True)
    assert out == {"accepted": True, "recovery_mode": "internal"} and seen[-1] == ("t1", "exec_0003", True, True)
    assert (svc.rec.group, svc.rec.exec_label) == (None, None)
    svc.cmd_do({})
    assert seen[-1] == (None, None, False, True)
    with pytest.raises(RuntimeError):
        svc.cmd_do({"boom": True}, trial_id="t1", execution_id="exec_0004")
    assert (svc.rec.group, svc.rec.exec_label) == (None, None)               # 出错时同样复位


def test_service_loads_the_gripper_outline_from_the_machine_mask_directory(tmp_path):
    """--gripper-masks 目录中有 gripper_mask_<arm>.png / _closed.png 时取代 rb/ 下的同名文件（任务记录中的夹爪轮廓）；没有时用 rb/ 下的。"""
    import cv2
    d = tmp_path / "masks"
    d.mkdir()
    m = np.zeros((960, 1280), np.uint8)
    m[900:, :50] = 255
    cv2.imwrite(str(d / "gripper_mask_left.png"), m)
    s = rb_server.Service(FakeRobot(), None, tmp_path / "out", rb_server.Limits(), gripper_mask_dir=d)
    assert s.gripper_mask_dir == d and int(s.gripper_masks["left"].sum()) == 60 * 50
    ref = cv2.imread(str(rb_server.HERE / "gripper_mask_right.png"), cv2.IMREAD_GRAYSCALE) > 0
    assert (s.gripper_masks["right"] == ref).all()
    s0 = rb_server.Service(FakeRobot(), None, tmp_path / "out0", rb_server.Limits())
    assert s0.gripper_mask_dir == rb_server.HERE / "gripper_masks"


def test_vla_run_sets_the_trial_group_only_during_the_call(svc, monkeypatch):
    """vla_run（VLA 先行）：与 do 相同，调用期间任务记录续写到该实验（trial_id），单个任务 id 视为列表。"""
    import vla as vla_mod

    seen = []

    def fake_run_direct(svc_, ids, speed=None, t_request=None, dry_run=False, observe=False):
        seen.append((ids, svc.rec.group, svc.rec.exec_label, observe))
        return {"accepted": True}

    monkeypatch.setattr(vla_mod, "run_direct", fake_run_direct)
    assert svc.cmd_vla_run("tablet", trial_id="t1_vla", execution_id="exec_0001", vla_observe=True) == {"accepted": True}
    assert seen[-1] == (["tablet"], "t1_vla", "exec_0001", True) and (svc.rec.group, svc.rec.exec_label) == (None, None)
    svc.cmd_vla_run(["tablet", "power_bank"])
    assert seen[-1] == (["tablet", "power_bank"], None, None, False)
