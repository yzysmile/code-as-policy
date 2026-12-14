"""VLA 任务的分段执行（vla.py）的离线测试：模拟的服务对象、机械臂与 VLA 执行器（vla_exec.run），不需要机械臂、标定文件与模型服务。
执行器本身的测试见 test_vla_exec.py。

    cd rb && uv run --no-project --python 3.11 --with numpy --with opencv-python-headless --with pyyaml --with pytest \\
        python -m pytest test_vla.py -q
"""

from __future__ import annotations

import copy
import json
import threading
from pathlib import Path

import numpy as np
import pytest

import motion
import pickplace
import task_plan as tp
import vla
from test_task_plan import VPLAN


class FakeRec:
    def __init__(self):
        self.events, self.runs, self.items = [], [], []

    def event(self, kind, **kw):
        self.events.append((kind, kw))

    def obj_start(self, key, arm, kind, info):
        self.items.append({"key": key, "arm": arm, "kind": kind, "info": info, "frames": [], "end": None})

    def obj_end(self, result, status="done"):
        self.items[-1]["end"] = (result, status)

    def frame(self, img, data):
        self.items[-1]["frames"].append((img, data))

    def t_obj(self, ts=None):
        return 0.0

    def start_run(self, kind, title, request=None, instruction=None):
        self.runs.append({"kind": kind, "title": title, "end": None})

    def end_run(self, result=None, error=None):
        self.runs[-1]["end"] = (result, error)


class FakeRobot:
    def __init__(self, log):
        self.log = log

    def move_js(self, left=None, right=None, *, check_limits=True, speed=None):
        self.log.append("move_js")


class FakeArm:
    class backend:
        gripper_max_width_m = 0.1


class FakeSvc:
    def __init__(self, tmp: Path):
        self.log = []
        self.robot = FakeRobot(self.log)
        self.rec = FakeRec()
        self.out = tmp
        self.stop_event = threading.Event()
        self.snaps = 0

    def arm(self, side):
        return FakeArm()

    def cmd_snap(self):
        self.snaps += 1
        return {"snap_id": f"s{self.snaps:03d}"}


@pytest.fixture
def svc(tmp_path, monkeypatch):
    s = FakeSvc(tmp_path)
    monkeypatch.setattr(motion, "go_joints", lambda svc_, arm, q, speed=None, wait=True, what="home": s.log.append(("go", arm, what,
                                                                                                                  np.round(q, 3).tolist())))
    monkeypatch.setattr(motion, "go_home", lambda svc_, arm, speed=None, wait=True: s.log.append(("home", arm)))
    monkeypatch.setattr(vla, "preflight", lambda svc_, reg, cfg, ids: [])
    return s


def fake_run(monkeypatch, results):
    """以 results 依次作为 vla_exec.run 的返回值；记录调用参数。"""
    calls = []

    def run(svc_, cfg, prompt, timeout_s, dry_run=False, step_log_path=None, client=None, on_frame=None, **obs_kw):
        calls.append({"prompt": prompt, "timeout_s": timeout_s, "dry_run": dry_run, **({"obs_kw": obs_kw} if obs_kw else {})})
        svc_.log.append("vla")
        r = dict(results[len(calls) - 1])
        for raw, elapsed in r.pop("_frames", ()):            # 运行期间的采集：按给出的 (raw, elapsed_s) 回调 on_frame
            on_frame(raw, elapsed)
        if isinstance(r.get("_raise"), BaseException):
            raise r["_raise"]
        return r

    monkeypatch.setattr(vla.vla_exec, "run", run)
    return calls


def masks_by_snap(mapping):
    """snap_id → 掩码（None 表示没有分割到）。"""
    def mask_at(svc_, sid, o):
        return mapping.get((sid, o["name"]), mapping.get(sid))
    return mask_at


M = np.zeros((10, 10), bool)
M[2:5, 2:5] = True
M_OTHER = np.zeros((10, 10), bool)
M_OTHER[6:9, 6:9] = True


def test_execute_vla_done_and_moved(svc, monkeypatch):
    calls = fake_run(monkeypatch, [{"result": "done", "reason": "ok", "started": True, "grippers_end": [0.1, 0.1], "seconds": 40.0}])
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M, "s002": None}))
    reg, cfg = vla.registry(), vla.vla_config(vla.registry())
    t = VPLAN["tasks"][0]
    out = vla.execute_vla(svc, t, VPLAN["objects"], reg, cfg)
    assert out["ok"] and out["verified"] == "moved" and not out["stop"]
    assert calls == [{"prompt": "The tablet needs to be put away; place it into the storage box.", "timeout_s": 180.0, "dry_run": False}]
    # 顺序：两臂移到 VLA home → VLA（本服务内执行，不释放机械臂与相机）→ 两臂回 home
    kinds = [x if isinstance(x, str) else x[0] for x in svc.log]
    assert kinds == ["go", "go", "vla", "home", "home"]
    assert Path(out["attempts"][0]["result_file"]).exists()
    go = [x for x in svc.log if isinstance(x, tuple) and x[0] == "go"]
    assert [g[1] for g in go] == ["left", "right"] and all(g[2] == "VLA home" for g in go)
    home = vla.vla_home(cfg)
    assert np.allclose(go[0][3][:7], np.round(home["left"][0], 3))
    assert go[0][3][7] == pytest.approx(round(home["left"][1] / 0.1, 3))       # 夹爪按量程归一化


def test_execute_vla_retry_when_still_there(svc, monkeypatch):
    done = {"result": "done", "reason": "ok", "started": True, "grippers_end": [0.1, 0.1]}
    calls = fake_run(monkeypatch, [done, done])
    # 第一次之后物体仍在原处（掩码相同），重试后移走
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M, "s002": M, "s003": M, "s004": M_OTHER}))
    reg = vla.registry()
    reg["tasks"][VPLAN["tasks"][2]["vla"]]["retries"] = 1          # 重试机制本身（登记表自 2026-12-03 起都为 0）
    out = vla.execute_vla(svc, VPLAN["tasks"][2], VPLAN["objects"], reg, vla.vla_config(reg))
    assert len(calls) == 2 and out["ok"] and [a["iou_after"] for a in out["attempts"]] == [1.0, 0.0]


def test_registry_does_not_retry_any_vla_task(svc, monkeypatch):
    """2026-12-03 用户要求“调用过一次 VLA 后，失败就别调用了”：登记表各任务都不重试，VLA 结束后物体仍在原处即为失败。"""
    prod = json.loads(vla.REGISTRY.read_text(encoding="utf-8"))["tasks"]           # 生产登记表 rb/vla_tasks.json
    assert {k: v.get("retries", 0) for k, v in prod.items()} == {k: 0 for k in prod}
    reg = vla.registry()
    calls = fake_run(monkeypatch, [{"result": "done", "reason": "ok", "started": True, "grippers_end": [0.1, 0.1]}])
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M, "s002": M}))
    out = vla.execute_vla(svc, VPLAN["tasks"][2], VPLAN["objects"], reg, vla.vla_config(reg))
    assert len(calls) == 1 and not out["ok"] and out["verified"] == "still_there"


def test_execute_vla_estop_after_start_stops_without_motion(svc, monkeypatch):
    fake_run(monkeypatch, [{"result": "estopped", "reason": "x", "started": True, "grippers_end": [0.0, 0.1]}])
    monkeypatch.setattr(vla, "release_in_place", lambda *a, **k: pytest.fail("急停状态下不应运动"))
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg))
    assert out["stop"] and not out["ok"] and "急停" in out["error"] and "人工处理" in out["error"]
    assert not any(isinstance(x, tuple) and x[0] == "home" for x in svc.log) and svc.log[-1] == "vla"


@pytest.mark.parametrize("result", ["timeout", "stalled", "error", "aborted"])
def test_execute_vla_abnormal_end_releases_and_does_not_retry(svc, monkeypatch, result):
    """开始下发后异常结束（2026-12-03 起）：与监测接管相同，放下夹持的工具或物体后回 home，不按登记表重试、不停止整个任务
    （实验二据此自动回退为程序抓取）。此前停止整个任务、机械臂停在原处。"""
    grasps = {"right": {"q": [0.1] * 7, "t": 15.0}}
    calls = fake_run(monkeypatch, [{"result": result, "reason": "x", "started": True, "grippers_end": [0.0, 0.1], "grasps": grasps}])
    rel = []
    monkeypatch.setattr(vla, "release_in_place", fake_release(svc, rel))
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][2], VPLAN["objects"], reg, vla.vla_config(reg))      # 登记表的 retries 不为 0 的任务
    assert len(calls) == 1 and rel == [None] and not out["stop"] and not out["ok"]
    assert f"VLA 未正常结束：{result}" in out["error"] and "回 home" in out["error"] and "人工处理" not in out["error"]
    assert ("grasps", grasps) in svc.log and svc.log[-1] == "release" and svc.snaps == 1      # 放下后不再拍摄核对
    assert out["attempts"][0]["release"]["left"]["opened"] and any(k == "vla_abnormal_release" for k, _ in svc.rec.events)


def test_execute_vla_abnormal_end_release_failure_stops_the_task(svc, monkeypatch):
    fake_run(monkeypatch, [{"result": "timeout", "reason": "x", "started": True, "grippers_end": [0.0, 0.1]}])
    monkeypatch.setattr(vla, "release_in_place", fake_release(svc, [], fail=True))
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg))
    assert out["stop"] and "人工处理" in out["error"] and "逆解不收敛" in out["error"] and "timeout" in out["error"]


def takeover_result(action, reason="铲子从平板下滑出"):
    return {"result": "aborted", "reason": "Agent 监测接管（vla_stop 指令）", "started": True, "grippers_end": [0.02, 0.1],
            "takeover": {"action": action, "reason": reason, "run": "120000_tablet_1_obs"},
            "grasps": {"right": {"q": [0.1] * 7, "t": 15.0}}}


def fake_release(svc_, calls, fail=False):
    def release(s, speed=None, grasps=None):
        calls.append(speed)
        s.log.append(("grasps", grasps))
        s.log.append("release")
        if fail:
            raise RuntimeError("逆解不收敛")
        return {"left": {"opened": True, "lift": "后退"}, "right": {"opened": False, "lift": "后退"}}
    return release


def test_execute_vla_agent_stop_releases_in_place_and_does_not_retry(svc, monkeypatch):
    calls = fake_run(monkeypatch, [takeover_result("stop")])
    rel = []
    monkeypatch.setattr(vla, "release_in_place", fake_release(svc, rel))
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][2], VPLAN["objects"], reg, vla.vla_config(reg))      # 登记表的 retries 不为 0 的任务
    assert len(calls) == 1 and rel == [None]                       # 不按登记表重试，恢复由调度器的 Agent 决定
    assert not out["ok"] and not out["stop"] and "铲子从平板下滑出" in out["error"] and "回 home" in out["error"]
    assert out["takeover"]["action"] == "stop" and out["attempts"][0]["release"]["left"]["opened"]
    assert svc.log[-1] == "release" and svc.snaps == 1             # 放下后不再拍摄核对
    assert ("grasps", {"right": {"q": [0.1] * 7, "t": 15.0}}) in svc.log   # 夹持记录原样交给 release_in_place
    assert any(k == "vla_takeover_release" for k, _ in svc.rec.events)


def test_execute_vla_agent_done_releases_then_verifies_once(svc, monkeypatch):
    calls = fake_run(monkeypatch, [takeover_result("done", "平板已在收纳盒中")])
    monkeypatch.setattr(vla, "release_in_place", fake_release(svc, []))
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M, "s002": None}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg))
    assert out["ok"] and out["verified"] == "moved" and not out["stop"] and len(calls) == 1


def test_execute_vla_agent_done_still_there_is_not_retried(svc, monkeypatch):
    calls = fake_run(monkeypatch, [takeover_result("done")])
    monkeypatch.setattr(vla, "release_in_place", fake_release(svc, []))
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M, "s002": M}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][2], VPLAN["objects"], reg, vla.vla_config(reg))
    assert len(calls) == 1 and not out["ok"] and out["verified"] == "still_there" and "仍在原位置" in out["error"]


def test_execute_vla_release_failure_stops_the_task(svc, monkeypatch):
    fake_run(monkeypatch, [takeover_result("stop")])
    monkeypatch.setattr(vla, "release_in_place", fake_release(svc, [], fail=True))
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg))
    assert out["stop"] and "人工处理" in out["error"] and "逆解不收敛" in out["error"]


def test_execute_vla_dry_run_takeover_keeps_dry_run_path(svc, monkeypatch):
    fake_run(monkeypatch, [takeover_result("stop")])
    monkeypatch.setattr(vla, "release_in_place", lambda *a, **k: pytest.fail("dry-run 没有下发动作，不应松开夹爪"))
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg), dry_run=True)
    assert out["verified"] == "dry_run" and not out["stop"]


def test_release_in_place_opens_then_lifts_then_goes_home(monkeypatch):
    """先在原处张开夹持中的夹爪（已张开的不再下发），全部张开后各臂竖直抬高，再回 home。"""
    log = []

    class Backend:
        gripper_max_width_m = 0.1

        def __init__(self, w):
            self.w = w

        def read_gripper_width(self):
            return (self.w,)

    class Arm:
        def __init__(self, w):
            self.backend = Backend(w)

        def get_pose(self):
            return [0.3, 0.0, 0.2, 0.0, 0.0, 0.0]

    class Calib:
        table_n = {"left": np.array([0.0, 0.0, 1.0]), "right": np.array([0.0, 0.0, 1.0])}

        def tcp_of(self, arm, p6):
            return np.array(p6[:3], float)

        def height_of(self, arm, tcp):
            return float(tcp[2])

    class Lim:
        max_tcp_height = 0.25

    class S:
        arms = {"left": Arm(0.02), "right": Arm(0.095)}
        calib, lim = Calib(), Lim()

        def arm(self, side):
            return self.arms[side]

    monkeypatch.setattr(motion, "set_grip", lambda s, arm, w, wait=True: log.append(("open", arm, w)))
    monkeypatch.setattr(pickplace, "retreat", lambda s, arm, back, R, speed=None: log.append(("lift", arm, round(float(back[2]), 3))) or "后退")
    monkeypatch.setattr(motion, "go_home", lambda s, arm, speed=None, wait=True: log.append(("home", arm)))
    out = vla.release_in_place(S())
    assert log == [("open", "left", 0.1), ("lift", "left", 0.25), ("home", "left"), ("lift", "right", 0.25), ("home", "right")]
    assert out["left"]["opened"] and not out["right"]["opened"] and out["left"]["lift"] == "后退"


def put_back_world(monkeypatch, widths, poses, fail_carry=False, fail_lower=False, fail_plan=False, refuse=(), no_ik=None):
    """放回测试的模拟：fk_pose(q) = [q0, q1, q2, 0, 0, 0]（关节角前三个即法兰位置），TCP 与法兰重合，桌面法向 +z、高度即 z。
    记录逆解初值、张开、移动（类型、臂、目标 z、速度、是否夹持）、抬高与回 home；移动后 get_pose 返回目标位姿。
    refuse：路径检查不通过的 (类型, 目标 z) 集合。no_ik(pose)：为 True 的位姿无逆解。"""
    log = []

    class Backend:
        gripper_max_width_m = 0.1

        def __init__(self, w):
            self.w = w

        def read_gripper_width(self):
            return (self.w,)

    class Arm:
        def __init__(self, arm):
            self.name, self.backend, self.pose = arm, Backend(widths[arm]), np.asarray(poses[arm], float)

        def get_pose(self):
            return self.pose.copy()

        def fk_pose(self, q):
            return np.array([q[0], q[1], q[2], 0.0, 0.0, 0.0])

    class Calib:
        table_n = {"left": np.array([0.0, 0.0, 1.0]), "right": np.array([0.0, 0.0, 1.0])}

        def tcp_of(self, arm, p6):
            return np.array(p6[:3], float)

        def height_of(self, arm, tcp):
            return float(tcp[2])

    class Lim:
        max_tcp_height, default_speed = 0.5, 0.1

    class S:
        calib, lim = Calib(), Lim()

        def __init__(self):
            self.arms = {a: Arm(a) for a in ("left", "right")}

        def arm(self, side):
            return self.arms[side]

        def plan(self, arm, pose, seed=None):
            log.append(("plan", arm, round(float(pose[2]), 3), None if seed is None else round(float(seed[2]), 3)))
            if fail_plan or (no_ik is not None and no_ik(np.asarray(pose, float))):
                raise RuntimeError("UnreachablePoseError")
            return {"q_to": np.array([pose[0], pose[1], pose[2], 0, 0, 0, 0], float)}

    svc = S()

    def moved(kind, fail):
        def f(s, arm, pose, speed, *a, **k):
            if fail or (kind, round(float(pose[2]), 3)) in refuse:
                raise motion.PathError("夹爪进入已登记物体的范围")
            log.append((kind, arm, round(float(pose[2]), 3), speed, bool(k.get("holding"))))
            svc.arms[arm].pose = np.asarray(pose, float)
        return f

    monkeypatch.setattr(motion, "checked_move", moved("carry", fail_carry))
    lowers = {"n": 0}

    def line(s, arm, pose, speed, holding=False, below=0.0, width=None):
        lowers["n"] += 1
        if fail_lower and lowers["n"] == 1:
            raise motion.PathError("下放直线不通过")
        log.append(("line", arm, round(float(pose[2]), 3), speed, holding))
        svc.arms[arm].pose = np.asarray(pose, float)
        return {}
    monkeypatch.setattr(motion, "move_line", line)
    monkeypatch.setattr(motion, "set_grip", lambda s, arm, w, wait=True: log.append(("open", arm)))
    monkeypatch.setattr(pickplace, "retreat", lambda s, arm, back, R, speed=None: log.append(("lift", arm, round(float(back[2]), 3))) or "后退")
    monkeypatch.setattr(motion, "go_home", lambda s, arm, speed=None, wait=True: log.append(("home", arm)))
    return svc, log


def test_release_puts_a_table_pick_back_slowly(monkeypatch):
    """2026-12-03 实机：右臂在桌面上方 3.5 cm 处合拢（夹住铲子柄），停止时举在 24 cm 处。左臂（已张开）先抬高回 home；右臂以取起时
    的姿态移到取起位上方（不低于当前高度 24 cm），竖直缓慢下放到取起高度之上 1 cm，张开，沿原直线抬回，回 home。"""
    svc, log = put_back_world(monkeypatch, {"left": 0.0802, "right": 0.005},
                              {"left": [-0.24, 0.3, 0.33, 0, 0, 0], "right": [-0.31, -0.05, 0.24, 0, 0, 0]})
    grasps = {"left": None, "right": {"q": [-0.25, 0.13, 0.035, 0, 0, 0, 0], "t": 15.0}}
    out = vla.release_in_place(svc, 0.2, grasps)
    assert log == [("lift", "left", 0.41), ("home", "left"),
                   ("plan", "right", 0.045, 0.035), ("plan", "right", 0.24, 0.045),          # 先求逆解（以取起时的关节角为初值），再运动
                   ("carry", "right", 0.24, 0.2, True), ("line", "right", 0.045, vla.PUT_BACK_LOWER_SPEED, True),
                   ("open", "right"), ("line", "right", 0.24, 0.2, False), ("home", "right")]
    assert out["right"]["opened"] and out["right"]["placed"] and out["left"]["put_back"] is None
    assert not out["left"]["opened"]
    assert "右臂" in vla._release_note(out) and "放回取起处" in vla._release_note(out)


def test_release_carry_height_is_at_least_the_lift_above_the_pick(monkeypatch):
    """停止时比取起位高不到 TAKEOVER_LIFT_M：先移到取起位上方 TAKEOVER_LIFT_M 再下放（不贴着桌面斜向移动）。"""
    svc, log = put_back_world(monkeypatch, {"left": 0.095, "right": 0.005},
                              {"left": [-0.2, 0.0, 0.3, 0, 0, 0], "right": [-0.3, 0.0, 0.06, 0, 0, 0]})
    vla.release_in_place(svc, None, {"right": {"q": [-0.25, 0.13, 0.03, 0, 0, 0, 0], "t": 15.0}})
    assert ("carry", "right", round(0.03 + vla.TAKEOVER_LIFT_M, 3), 0.1, True) in log


def test_release_opens_in_place_when_closed_in_the_air(monkeypatch):
    """在空中合拢（取起时 TCP 高出桌面 24 cm：从铲子上取物或空夹）：没有可放回的位置，原处张开、抬高、回 home。"""
    svc, log = put_back_world(monkeypatch, {"left": 0.003, "right": 0.095},
                              {"left": [-0.33, 0.18, 0.39, 0, 0, 0], "right": [-0.3, 0.0, 0.3, 0, 0, 0]})
    out = vla.release_in_place(svc, None, {"left": {"q": [-0.3, 0.35, 0.24, 0, 0, 0, 0], "t": 70.7}, "right": None})
    assert log[0] == ("open", "left") and not any(e[0] in ("carry", "line") for e in log)
    assert out["left"]["opened"] and out["left"]["put_back"] is None


def test_release_note_says_when_no_arm_was_holding_anything():
    """2026-12-03 18:32 接管时两臂夹爪都已张开（没有下发张开）：说明写明没有夹持，不再写“已在原处松开夹爪”。"""
    idle = {"left": {"width_before": 0.097, "opened": False, "placed": False},
            "right": {"width_before": 0.0998, "opened": False, "placed": False}}
    assert vla._release_note(idle) == "两臂夹爪原本张开，没有夹持物体"
    one = dict(idle, right={"width_before": 0.02, "opened": True, "placed": True})
    assert vla._release_note(one) == "右臂夹持的工具或物体已放回取起处后松开"


def test_release_does_not_put_back_two_arms_separately(monkeypatch):
    """两臂都夹着从桌面取起的物体（可能共同夹持）：分别搬动会互相拖拽，都原处张开。"""
    svc, log = put_back_world(monkeypatch, {"left": 0.005, "right": 0.005},
                              {"left": [-0.3, 0.1, 0.2, 0, 0, 0], "right": [-0.3, -0.1, 0.2, 0, 0, 0]})
    g = {"q": [-0.3, 0.0, 0.03, 0, 0, 0, 0], "t": 10.0}
    out = vla.release_in_place(svc, None, {"left": g, "right": g})
    assert log[:2] == [("open", "left"), ("open", "right")] and not any(e[0] in ("carry", "line") for e in log)
    assert "不分别放回" in out["left"]["put_back"] and "不分别放回" in out["right"]["put_back"]
    assert vla._release_note(out) == "已在原处松开夹爪"


def test_release_falls_back_to_in_place_when_the_carry_is_refused(monkeypatch):
    """移到取起位上方的路径检查不通过（未下发）：该臂改为原处张开、抬高、回 home。"""
    svc, log = put_back_world(monkeypatch, {"left": 0.095, "right": 0.005},
                              {"left": [-0.2, 0.0, 0.3, 0, 0, 0], "right": [-0.31, -0.05, 0.24, 0, 0, 0]}, fail_carry=True)
    out = vla.release_in_place(svc, None, {"right": {"q": [-0.25, 0.13, 0.035, 0, 0, 0, 0], "t": 15.0}})
    assert log[-3:] == [("open", "right"), ("lift", "right", 0.32), ("home", "right")]
    assert "不可行" in out["right"]["put_back"] and out["right"]["opened"] and not out["right"]["placed"]
    assert vla._release_note(out) == "已在原处松开夹爪"


def test_release_lowers_by_joint_move_when_the_line_is_refused(monkeypatch):
    """下放直线检查不通过：改用关节运动（同样检查路径）缓慢下放到同一位置后张开。"""
    svc, log = put_back_world(monkeypatch, {"left": 0.095, "right": 0.005},
                              {"left": [-0.2, 0.0, 0.3, 0, 0, 0], "right": [-0.31, -0.05, 0.12, 0, 0, 0]}, fail_lower=True)
    out = vla.release_in_place(svc, None, {"right": {"q": [-0.25, 0.13, 0.035, 0, 0, 0, 0], "t": 15.0}})
    i = log.index(("open", "right"))
    assert log[i - 1] == ("carry", "right", 0.045, vla.PUT_BACK_LOWER_SPEED, True) and "改用关节运动" in out["right"]["put_back"]


def test_release_opens_above_the_pick_when_both_descents_are_refused(monkeypatch):
    """直线与关节运动的下放都不通过检查：在上方张开，说明写明原因。"""
    svc, log = put_back_world(monkeypatch, {"left": 0.095, "right": 0.005},
                              {"left": [-0.2, 0.0, 0.3, 0, 0, 0], "right": [-0.31, -0.05, 0.12, 0, 0, 0]}, fail_lower=True,
                              refuse={("carry", 0.045)})
    out = vla.release_in_place(svc, None, {"right": {"q": [-0.25, 0.13, 0.035, 0, 0, 0, 0], "t": 15.0}})
    i = log.index(("open", "right"))
    assert log[i - 1] == ("carry", "right", 0.12, 0.1, True) and "在取起处上方" in out["right"]["put_back"]
    assert "放回取起处" not in vla._release_note(out)


def test_release_falls_back_without_moving_when_the_pick_is_unreachable(monkeypatch):
    """放回位无逆解：机械臂没有运动，改为原处张开、抬高、回 home。"""
    svc, log = put_back_world(monkeypatch, {"left": 0.095, "right": 0.005},
                              {"left": [-0.2, 0.0, 0.3, 0, 0, 0], "right": [-0.31, -0.05, 0.24, 0, 0, 0]}, fail_plan=True)
    out = vla.release_in_place(svc, None, {"right": {"q": [-0.25, 0.13, 0.035, 0, 0, 0, 0], "t": 15.0}})
    assert not any(e[0] in ("carry", "line") for e in log) and log[-3:] == [("open", "right"), ("lift", "right", 0.32), ("home", "right")]
    assert "无逆解" in out["right"]["put_back"]


def test_release_puts_back_nearby_when_the_pick_pose_is_beyond_the_joint_limits(monkeypatch):
    """2026-12-03 21:03 实机：VLA 取起铲子时右臂 j4 为 125.8°（robot_utils 限位 123.0°），取起位及其上方 1~6 cm 都无逆解，此前原处张开，
    铲子连同充电宝从收纳盒上方掉落（离线复现：沿径向外移 2 cm 即有解）。现在沿径向平移另取放回点：外移 2 cm 处竖直缓慢下放后张开。"""
    r_g = float(np.hypot(-0.25, 0.13))
    svc, log = put_back_world(monkeypatch, {"left": 0.095, "right": 0.005},
                              {"left": [-0.2, 0.0, 0.3, 0, 0, 0], "right": [-0.31, -0.05, 0.24, 0, 0, 0]},
                              no_ik=lambda p: float(np.hypot(p[0], p[1])) < r_g + 0.015)
    out = vla.release_in_place(svc, None, {"right": {"q": [-0.25, 0.13, 0.035, 0, 0, 0, 0], "t": 15.0}})
    i = log.index(("open", "right"))
    assert log[i - 1] == ("line", "right", 0.045, vla.PUT_BACK_LOWER_SPEED, True)
    p = svc.arms["right"].pose
    assert np.hypot(p[0], p[1]) == pytest.approx(r_g + 0.02, abs=1e-6)      # 抬回后仍在外移 2 cm 的竖直线上
    assert out["right"]["placed"] and "外移 2 cm" in out["right"]["put_back"]
    assert vla._release_note(out) == "右臂夹持的工具或物体已放回取起处附近后松开"
    assert sum(e[0] == "plan" for e in log) == 1 + 3 + 1     # 取起位、外移 1 cm、内移 1 cm、外移 2 cm（下放位无解即不求上方位）+ 上方位


def test_release_raises_the_put_back_height_when_no_nearby_point_is_reachable(monkeypatch):
    """径向平移也无解：在取起位提高张开高度（取起时高度之上 3 cm）后张开，仍是竖直缓慢下放。"""
    svc, log = put_back_world(monkeypatch, {"left": 0.095, "right": 0.005},
                              {"left": [-0.2, 0.0, 0.3, 0, 0, 0], "right": [-0.31, -0.05, 0.24, 0, 0, 0]},
                              no_ik=lambda p: p[2] < 0.06)
    out = vla.release_in_place(svc, None, {"right": {"q": [-0.25, 0.13, 0.035, 0, 0, 0, 0], "t": 15.0}})
    i = log.index(("open", "right"))
    assert log[i - 1] == ("line", "right", 0.065, vla.PUT_BACK_LOWER_SPEED, True)
    assert out["right"]["placed"] and "取起时高度之上 3 cm" in out["right"]["put_back"]


def test_execute_vla_estop_before_start_does_not_go_home(svc, monkeypatch):
    fake_run(monkeypatch, [{"result": "estopped", "reason": "急停", "started": False, "grippers_end": [0.095, 0.099]}])
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg))
    assert out["stop"] and "急停" in out["error"] and svc.log[-1] == "vla"     # 急停状态下不运动（即使夹爪张开）


def test_execute_vla_not_started_stall_goes_home(svc, monkeypatch):
    fake_run(monkeypatch, [{"result": "stalled", "reason": "没有收到动作", "started": False, "grippers_end": [0.095, 0.099]}])
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg))
    assert not out["stop"] and not out["ok"] and "没有执行" in out["error"]
    assert ("home", "left") in svc.log and ("home", "right") in svc.log


def test_execute_vla_dry_run(svc, monkeypatch):
    calls = fake_run(monkeypatch, [{"result": "timeout", "reason": "x", "started": True, "grippers_end": [0.0, 0.0]}])
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg), dry_run=True)
    assert calls[0]["dry_run"] and out["verified"] == "dry_run" and not out["stop"] and len(out["attempts"]) == 1
    assert ("home", "left") in svc.log                       # 没有下发动作：机械臂在 VLA home，回 home


def run_stub(calls, outputs):
    def run(svc_, objects, tasks, before, speed, execute, instruction=None, kind="do", t_request=None):
        calls.append({"objects": copy.deepcopy(objects), "tasks": copy.deepcopy(tasks), "execute": execute})
        return copy.deepcopy(outputs[len(calls) - 1])
    return run


def test_do_segments_reservation_and_carry_over(svc, monkeypatch):
    calls = []
    run_out = {"order": ["remote"], "completed": ["remote"], "failed": [], "holds": [], "error": None,
               "results": [{"name": "remote", "released": True}],
               "occupancy": {"tray": {"6": {"name": "tablet", "source": "plan", "above_rim_cm": 15.0},
                                      "3": {"name": "remote", "source": "release", "above_rim_cm": 0.0},
                                      "2": {"name": "vla_reserved_tissue", "source": "plan", "above_rim_cm": 0.0}}}}
    monkeypatch.setattr(pickplace, "run", run_stub(calls, [run_out]))
    vcalls = []

    def ex(svc_, task, objs, reg, cfg, speed=None, dry_run=False, observe=False):
        vcalls.append((task["vla"], [o["name"] for o in objs]))
        return {"vla": task["vla"], "name": task["pick"], "ok": True, "verified": "moved", "stop": False, "error": None, "attempts": []}

    monkeypatch.setattr(vla, "execute_vla", ex)
    out = vla.do(svc, copy.deepcopy(VPLAN), execute=True)
    assert out["accepted"] and out["stopped"] is None
    assert [s["kind"] for s in out["segments"]] == ["vla", "run", "vla"]
    assert out["completed"] == ["tablet", "remote", "tissue"]
    objs = {o["name"]: o for o in calls[0]["objects"]}
    # 平板已由 VLA 放进 7 号格：按 inside 登记；纸巾尚未执行：仍在桌面上，另预留 5 号格
    assert objs["tablet"]["inside"] == "tray" and objs["tablet"]["inside_slot"] == 7 and objs["tablet"]["height_cm"] == [3.0, 15.0]
    assert objs["tissue"].get("inside") is None and objs["tissue"]["point"] == [900, 690]
    assert objs["vla_reserved_tissue"] == {"name": "vla_reserved_tissue", "point": [640, 520], "inside": "tray", "inside_slot": 5,
                                           "height_cm": [0, 0]}
    assert "vla_reserved_tablet" not in objs and calls[0]["tasks"] == [{"pick": "remote", "place_in": "tray"}]
    assert [r["kind"] for r in svc.rec.runs] == ["vla", "vla"] and all(r["end"] is not None for r in svc.rec.runs)
    # 普通任务段的托盘占用随结果返回：调度器在后续各次 do 中按格登记 remote（此前不返回，调度器不再登记本次放入的物体）
    assert out["occupancy"] == run_out["occupancy"]


def test_carried_over_inside_entries():
    by_name = {o["name"]: o for o in VPLAN["objects"]}
    run_out = {"completed": ["remote", "bottle"], "results": [{"name": "remote"}, {"name": "bottle"}],
               "occupancy": {"tray": {"3": {"name": "remote", "above_rim_cm": 4.2}}}}
    got = vla.carried_over(run_out, by_name)
    assert got["remote"] == {"name": "remote", "point": [640, 520], "inside": "tray", "inside_slot": 3, "height_cm": [0.0, 4.2]}
    assert got["bottle"] is None                           # 放进没有模型的容器：后续各段不再登记


def test_do_stops_on_unsafe_vla_and_reports_remaining(svc, monkeypatch):
    calls = []
    monkeypatch.setattr(pickplace, "run", run_stub(calls, []))
    monkeypatch.setattr(vla, "execute_vla", lambda *a, **k: {"vla": "tablet", "name": "tablet", "ok": False, "stop": True,
                                                             "error": "VLA 未正常结束：timeout", "attempts": []})
    out = vla.do(svc, copy.deepcopy(VPLAN), execute=True)
    assert calls == [] and out["stopped"]["stage"] == "vla" and out["stopped"]["remaining"] == ["remote", "tissue"]
    assert out["failed"][0]["name"] == "tablet" and out["error"]["vla"]
    assert out["error"]["holding"]          # 机械臂状态不确定（急停或放下失败）：调度器据此安全停止、不再运动


def test_do_continues_after_agent_takeover_and_reports_it(svc, monkeypatch):
    """Agent 监测接管（已在原处放下并回 home）不停止整个任务：后续各段照常执行，失败条目带 takeover。"""
    calls = []
    monkeypatch.setattr(pickplace, "run", run_stub(calls, [{"order": ["remote"], "completed": ["remote"], "failed": [], "holds": [],
                                                            "error": None, "results": [], "occupancy": {}}]))
    tk = {"action": "stop", "reason": "铲子滑落", "run": "120000_tablet_1_obs"}
    outs = {"tablet": {"vla": "tablet", "name": "tablet", "ok": False, "stop": False, "error": "Agent 监测判定偏离并停止 VLA：铲子滑落",
                       "attempts": [], "takeover": tk},
            "tissue": {"vla": "tissue", "name": "tissue", "ok": True, "verified": "moved", "stop": False, "error": None, "attempts": []}}
    monkeypatch.setattr(vla, "execute_vla", lambda svc_, t, *a, **k: outs[t["pick"]])
    out = vla.do(svc, copy.deepcopy(VPLAN), execute=True)
    assert out["stopped"] is None and out["completed"] == ["remote", "tissue"] and len(calls) == 1
    assert out["failed"] == [{"name": "tablet", "kind": "vla", "error": "Agent 监测判定偏离并停止 VLA：铲子滑落", "takeover": tk}]


def test_do_if_clean_held_stops_before_motion(svc, monkeypatch):
    plan = copy.deepcopy(VPLAN)
    plan["tasks"] = [VPLAN["tasks"][1], VPLAN["tasks"][0]]  # 先普通任务再 VLA
    calls = []
    monkeypatch.setattr(pickplace, "run", run_stub(calls, [{"order": ["remote"], "holds": [{"name": "remote"}], "held": True}]))
    monkeypatch.setattr(vla, "execute_vla", lambda *a, **k: pytest.fail("held 时不应执行 VLA"))
    out = vla.do(svc, plan, execute="if_clean")
    assert out["held"] and out["stopped"]["stage"] == "held" and calls[0]["execute"] == "if_clean"
    objs = {o["name"]: o for o in calls[0]["objects"]}
    assert objs["vla_reserved_tablet"]["inside_slot"] == 7


def test_do_plan_only_assumes_vla_done(svc, monkeypatch):
    calls = []
    monkeypatch.setattr(pickplace, "run", run_stub(calls, [{"order": ["remote"], "holds": []}]))
    monkeypatch.setattr(vla, "plan_vla", lambda svc_, t, reg, cfg: {"vla": t["vla"], "planned": True, "errors": []})
    out = vla.do(svc, copy.deepcopy(VPLAN), execute=False)
    assert [s["kind"] for s in out["segments"]] == ["vla", "run", "vla"] and out["completed"] == []
    objs = {o["name"]: o for o in calls[0]["objects"]}
    assert objs["tablet"]["inside_slot"] == 7 and objs["vla_reserved_tissue"]["inside_slot"] == 5


def test_execute_vla_observe_passes_directories_the_monitor_can_find(svc, monkeypatch):
    """vla_observe：观测目录在 <out>/vla/ 下且以 _obs 结尾（调度器的 VLA 监测按 *_obs/latest.json 查找），周期取 0.2 s；
    不启用时调用 vla_exec.run 的参数与原来相同（不传观测参数）。"""
    done = {"result": "done", "reason": "ok", "started": True, "grippers_end": [0.1, 0.1]}
    calls = fake_run(monkeypatch, [done, done])
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M, "s002": None, "s003": M, "s004": None}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg), observe=True)
    kw = calls[0]["obs_kw"]
    assert kw["observation_dir"].parent == svc.out / "vla" and kw["observation_dir"].name.endswith("_tablet_1_obs")
    assert kw["observation_archive_dir"].name.endswith("_tablet_1_archive") and kw["observation_period_s"] == 0.2
    assert list((svc.out / "vla").glob("*_obs")) == []                  # 目录由执行器在开始下发后创建
    assert out["attempts"][0]["observation_dir"] == str(kw["observation_dir"])
    vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg))
    assert "obs_kw" not in calls[1]


def test_do_passes_observe_to_vla_tasks(svc, monkeypatch):
    seen = []
    monkeypatch.setattr(pickplace, "run", run_stub([], [{"order": ["remote"], "completed": ["remote"], "failed": [], "holds": [],
                                                          "error": None, "results": [{"name": "remote"}], "occupancy": {}}]))

    def ex(svc_, task, objs, reg, cfg, speed=None, dry_run=False, observe=False):
        seen.append(observe)
        return {"vla": task["vla"], "name": task["pick"], "ok": True, "verified": "moved", "stop": False, "error": None, "attempts": []}

    monkeypatch.setattr(vla, "execute_vla", ex)
    vla.do(svc, copy.deepcopy(VPLAN), execute=True, observe=True)
    assert seen == [True, True]


def test_do_precheck_rejects_without_motion(tmp_path, monkeypatch):
    s = FakeSvc(tmp_path)
    monkeypatch.setattr(vla, "model_reachable", lambda cfg, timeout=2.0: False)
    out = vla.do(s, copy.deepcopy(VPLAN), execute=True)
    assert out["accepted"] is False and out["stage"] == "precheck" and any("模型服务" in e for e in out["errors"])
    assert s.log == []


def test_registry_and_config_consistent():
    reg = vla.registry()
    assert Path(reg["config"]).exists() and Path(reg["vla_dir"], "done_detect.py").exists()
    cfg = vla.vla_config(reg)
    home = vla.vla_home(cfg)
    assert home["left"][0].shape == (7,) and 0.0 < home["right"][1] <= cfg["gripper_max_width"]
    assert set(reg["tasks"]) == set(tp.vla_registry())


# ---------------------------------------------------------------------------------------------------------------- #
# 任务记录（7091 页面，2026-12-03）

def vla_raw(value):
    head = np.full((6, 8, 3), value, np.uint8)
    return {"state": np.arange(16, dtype=np.float32) * 0.01 + value, "images": {name: head for name, _ in vla.vla_exec.CAMERAS}}


def test_execute_vla_records_one_item_with_head_frames(svc, monkeypatch):
    """每次尝试是任务记录中的一项（kind vla、arm both）：VLA 运行期间的每次采集记为该项的帧（头部图像与 16 维状态），
    结束时按结果记 done；VLA 的事件记在该项下（开始一项先于 vla_start）。"""
    raws = [vla_raw(1), vla_raw(2)]
    fake_run(monkeypatch, [{"result": "done", "reason": "ok", "started": True, "grippers_end": [0.1, 0.1], "seconds": 3.0,
                            "_frames": [(raws[0], 0.2), (raws[1], 0.4)]}])
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M, "s002": None}))
    reg = vla.registry()
    out = vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg))
    assert out["ok"] and len(svc.rec.items) == 1
    it = svc.rec.items[0]
    assert (it["key"], it["arm"], it["kind"]) == (VPLAN["tasks"][0]["pick"], "both", "vla")
    assert it["info"]["vla"] == VPLAN["tasks"][0]["vla"] and it["info"]["attempt"] == 1
    head = next(n for n, c in vla.vla_exec.CAMERAS if c == "head")
    assert [img is raws[k]["images"][head] for k, (img, _) in enumerate(it["frames"])] == [True, True]
    d = it["frames"][1][1]
    assert d["phase"] == "VLA" and d["motion"] and d["elapsed_s"] == 0.4 and len(d["vla_state"]) == 16
    assert d["vla_state"][15] == pytest.approx(2.15)
    result, status = it["end"]
    assert status == "done" and result["ok"] and result["result"] == "done" and result["verified"] == "moved"


def test_execute_vla_retry_records_one_item_per_attempt(svc, monkeypatch):
    done = {"result": "done", "reason": "ok", "started": True, "grippers_end": [0.1, 0.1]}
    fake_run(monkeypatch, [done, done])
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M, "s002": M, "s003": M, "s004": M_OTHER}))
    reg = vla.registry()
    reg["tasks"][VPLAN["tasks"][2]["vla"]]["retries"] = 1
    vla.execute_vla(svc, VPLAN["tasks"][2], VPLAN["objects"], reg, vla.vla_config(reg))
    assert [(it["info"]["attempt"], it["end"][1]) for it in svc.rec.items] == [(1, "failed"), (2, "done")]


def test_execute_vla_exception_still_ends_the_record_item(svc, monkeypatch):
    fake_run(monkeypatch, [{"_raise": RuntimeError("CAN 断开")}])
    monkeypatch.setattr(vla, "_mask_at", masks_by_snap({"s001": M}))
    reg = vla.registry()
    with pytest.raises(RuntimeError):
        vla.execute_vla(svc, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg))
    result, status = svc.rec.items[0]["end"]
    assert status == "failed" and "异常" in result["error"]



# ------------------------------------------------------------------ VLA 先行（run_direct，rb_server 的 vla_run；2026-12-04）
DONE = {"result": "done", "reason": "ok", "started": True, "grippers_end": [0.1, 0.1], "seconds": 40.0}


def test_run_direct_runs_registered_tasks_in_order_without_a_plan(svc, monkeypatch):
    """run_task.sh --vla 的第一阶段：不经 plan，按给出的顺序执行登记表中的 VLA 任务。物体没有 point：不分割，
    VLA 正常结束即 ok、verified 为 unknown；每项为任务记录中的一次运行，目标为登记表的 dest_model。"""
    calls = fake_run(monkeypatch, [DONE, DONE])
    reg = vla.registry()
    out = vla.run_direct(svc, ["tablet", "power_bank"])
    assert [c["prompt"] for c in calls] == [reg["tasks"]["tablet"]["prompt"], reg["tasks"]["power_bank"]["prompt"]]
    assert out["accepted"] and out["completed"] == ["tablet", "power_bank"] and out["failed"] == [] and out["error"] is None
    assert [s_["task"] for s_ in out["segments"]] == [{"pick": v, "place_in": reg["tasks"][v]["dest_model"], "vla": v}
                                                     for v in ("tablet", "power_bank")]
    assert all(s_["result"]["ok"] and s_["result"]["verified"] == "unknown" for s_ in out["segments"])
    assert [r["kind"] for r in svc.rec.runs] == ["vla", "vla"] and all(r["end"] is not None for r in svc.rec.runs)


def test_mask_at_without_a_point_is_none():
    assert vla._mask_at(None, "s001", {"name": "tablet"}) is None


def test_run_direct_stops_after_a_task_that_may_hold_an_object(svc, monkeypatch):
    """急停（机械臂状态不确定、可能夹着物体）：停止，其余 VLA 任务不执行，error 带 holding（调度器据此安全停止、不弹窗）。"""
    calls = fake_run(monkeypatch, [{"result": "estopped", "reason": "x", "started": True, "grippers_end": [0.0, 0.1]}, DONE])
    monkeypatch.setattr(vla, "release_in_place", lambda *a, **k: pytest.fail("急停状态下不应运动"))
    out = vla.run_direct(svc, ["tablet", "power_bank"])
    assert len(calls) == 1 and out["completed"] == [] and [f["name"] for f in out["failed"]] == ["tablet"]
    assert out["error"]["holding"] and out["stopped"]["remaining"] == ["power_bank"]


def test_run_direct_rejects_before_motion_when_preflight_fails(svc, monkeypatch):
    monkeypatch.setattr(vla, "preflight", lambda svc_, reg, cfg, ids: ["VLA 模型服务 ws://localhost:8767 无法连接"])
    calls = fake_run(monkeypatch, [])
    out = vla.run_direct(svc, ["tablet"])
    assert out["accepted"] is False and calls == [] and svc.log == [] and svc.rec.runs == []
    assert out["failed"][0]["name"] == "tablet" and "无法连接" in out["failed"][0]["error"]


# ---------------------------------------------------------------------------------------------------------------- #
# VLA 前后拍摄的容错与目标格核对（2026-12-04 评审后修改）

class SnapFailSvc(FakeSvc):
    """第 fail_at 次拍摄抛出异常（模拟相机超时）。"""
    def __init__(self, tmp, fail_at):
        super().__init__(tmp)
        self.fail_at = fail_at

    def cmd_snap(self):
        if self.snaps + 1 == self.fail_at:
            self.snaps += 1
            raise RuntimeError("相机帧超时")
        return super().cmd_snap()


def test_run_direct_takes_no_snaps_for_objects_without_a_point(svc, monkeypatch):
    """VLA 先行的物体没有 point，无法按原位置核对：VLA 前后都不拍摄（此前每项拍摄两次，各约 1~2 s，结果不使用）。"""
    fake_run(monkeypatch, [DONE, DONE])
    out = vla.run_direct(svc, ["tablet", "power_bank"])
    assert out["completed"] == ["tablet", "power_bank"] and svc.snaps == 0
    assert all(s_["result"]["attempts"][0]["iou_after"] is None for s_ in out["segments"])


@pytest.mark.parametrize("fail_at", [1, 2])
def test_snap_failure_does_not_lose_a_finished_vla_result(tmp_path, monkeypatch, fail_at):
    """VLA 前（第 1 次）或后（第 2 次）的拍摄失败：记录 vla_snap_failed，按无法核对处理；VLA 正常结束的结果保留（ok、unknown），
    此前异常向上抛出，已经完成的 VLA 被记为整个指令失败。"""
    s = SnapFailSvc(tmp_path, fail_at)
    monkeypatch.setattr(motion, "go_joints", lambda *a, **k: None)
    monkeypatch.setattr(motion, "go_home", lambda *a, **k: None)
    calls = fake_run(monkeypatch, [DONE])
    monkeypatch.setattr(vla, "_mask_at", lambda svc_, sid, o: M)
    reg = vla.registry()
    out = vla.execute_vla(s, VPLAN["tasks"][0], VPLAN["objects"], reg, vla.vla_config(reg))
    assert len(calls) == 1 and out["ok"] and out["verified"] == "unknown" and out["error"] is None
    failed = [kw for k, kw in s.rec.events if k == "vla_snap_failed"]
    assert [f["when"] for f in failed] == ["before" if fail_at == 1 else "after"] and "相机帧超时" in failed[0]["error"]
    assert s.snaps == (1 if fail_at == 1 else 2)


class ObliqueCal:
    """斜视投影：桌面法向为 z；u = 640 + 1000·y，v = 480 + 1000·x − 1000·z（高出桌面的点在图像中上移）。"""
    table_n = {"left": np.array([0.0, 0.0, 1.0]), "right": np.array([0.0, 0.0, 1.0])}

    def project_head(self, arm, P, img_size=(1280, 960)):
        P = np.asarray(P, float).reshape(-1, 3)
        return np.column_stack([640 + 1000 * P[:, 1], 480 + 1000 * P[:, 0] - 1000 * P[:, 2]])


def test_slot_region_covers_the_slot_and_extends_above_the_rim():
    """目标格区域：含该格开口中心在格底的投影，不含其他格的；按高出沿口的量向上（图像 v 减小的方向）延伸。"""
    import dest_model
    import dest_pose

    model = dest_model.load("tray7")
    s = type("S", (), {"calib": ObliqueCal()})()
    geom = dest_pose.geometry(model)
    center = {int(sl["id"]): np.r_[geom["slots"][k][:, :2].mean(axis=0), 0.0] for k, sl in enumerate(model["slots"])}

    def px(sid):
        uv = s.calib.project_head("left", dest_pose.to_arm(s.calib, "left", center[sid][None], np.zeros(3), 0.0))[0]
        return int(round(uv[1])), int(round(uv[0]))

    r7 = vla.slot_region(s, "left", model, 7, 0.0, np.zeros(3), 0.0, (960, 1280))
    r2 = vla.slot_region(s, "left", model, 2, 0.0, np.zeros(3), 0.0, (960, 1280))
    assert r7[px(7)] and not r7[px(2)] and r2[px(2)] and not r2[px(7)]
    high = vla.slot_region(s, "left", model, 7, 0.08, np.zeros(3), 0.0, (960, 1280))
    assert (high & ~r7).sum() > 0 and np.argwhere(high)[:, 0].min() < np.argwhere(r7)[:, 0].min() - 60


class SegSvc:
    """verify_in_slot 用的服务对象：segment 按短语返回给定的掩码。"""
    def __init__(self, by_phrase):
        self.by_phrase = by_phrase
        self.segs = []

    def segment(self, sid, cam, text, point):
        self.segs.append(text)
        if isinstance(self.by_phrase.get(text), Exception):
            raise self.by_phrase[text]
        return [{"mask": m} for m in self.by_phrase.get(text, [])]


def _blob(v0, v1, u0, u1, shape=(96, 128)):
    m = np.zeros(shape, bool)
    m[v0:v1, u0:u1] = True
    return m


def test_verify_in_slot_checks_each_task_against_its_slot(monkeypatch):
    """目标格核对：物体掩码落在目标格区域内的比例不低于 SLOT_VERIFY_MIN 且中心在区域内为 True；在桌面上为 False；托盘位姿不确定、
    没有 text 或分割服务出错为 None（无法核对，-y 时不登记）。同一托盘的位姿只求一次。"""
    region = _blob(10, 40, 10, 60)
    located = []
    monkeypatch.setattr(vla, "_locate_container",
                        lambda svc_, sid, model: located.append(model["name"]) or ({"arm": "left", "origin": np.zeros(3), "yaw": 0.0}, None))
    monkeypatch.setattr(vla, "slot_region", lambda svc_, arm, model, slot, above, origin, yaw, shape: region)
    reg = {"tasks": {"tablet": {"dest_model": "tray7", "slot": 7, "text": ["tablet"]},
                     "power_bank": {"dest_model": "tray7", "slot": 2, "text": "power bank"},
                     "tissue": {"dest_model": "tray7", "slot": 5},
                     "cup": {"dest_model": "tray7", "slot": 3, "text": "cup"}}}
    svc_ = SegSvc({"tablet": [_blob(15, 35, 20, 35)], "power bank": [_blob(60, 75, 80, 100)], "cup": RuntimeError("分割服务不可用")})
    out = vla.verify_in_slot(svc_, "s001", ["tablet", "power_bank", "tissue", "cup", "laptop"], reg)
    assert {k: v["in_slot"] for k, v in out.items()} == {"tablet": True, "power_bank": False, "tissue": None, "cup": None,
                                                        "laptop": None}
    assert out["tablet"]["overlap"] == 1.0 and out["power_bank"]["overlap"] == 0.0 and "分割服务不可用" in out["cup"]["why"]
    assert located == ["tray7"]

    monkeypatch.setattr(vla, "_locate_container", lambda svc_, sid, model: (None, "tray7 的朝向不确定"))
    out = vla.verify_in_slot(SegSvc({"tablet": [_blob(15, 35, 20, 35)]}), "s001", ["tablet"], reg)
    assert out["tablet"] == {"in_slot": None, "overlap": None, "why": "tray7 的朝向不确定"}


def test_locate_container_takes_the_orientation_from_the_wrist(monkeypatch):
    """托盘位姿：位置取头部假设，朝向取与腕部对齐最接近的假设；左臂腕部对齐失败时改用右臂；两臂都失败时为 None（不核对）。"""
    import dest_pose
    import target

    hyps = [{"origin": np.array([0.1 * k, 0.0, 0.0]), "yaw": np.radians(90.0 * k), "iou": 0.9} for k in range(4)]
    wrist = {"left": {"ok": False, "why": "边线对不上"}, "right": {"ok": True, "yaw": np.radians(185.0)}}
    monkeypatch.setattr(dest_pose, "fit_head", lambda cal, arm, mask, model: hyps)
    monkeypatch.setattr(dest_pose, "refine_wrist", lambda cal, arm, pose6, img, model, hyps_, ignore: wrist[arm])
    monkeypatch.setattr(target, "gripper_ignore", lambda svc_, arm, lo, hi: None)

    class Svc(SegSvc):
        calib = None
        snaps = {"s001": {"poses": {"left": None, "right": None}, "grippers": {"left": 0.08, "right": 0.08},
                          "files": {"head": "h", "left_wrist": "l", "right_wrist": "r"}}}

        def snap_image(self, sid, cam):
            return None

    model = {"name": "tray7", "text": ["storage box"]}
    pose, why = vla._locate_container(Svc({"storage box": [_blob(10, 40, 10, 60), _blob(0, 2, 0, 2)]}), "s001", model)
    assert why is None and pose["arm"] == "right" and pose["yaw"] == pytest.approx(np.pi) and pose["origin"][0] == pytest.approx(0.2)
    wrist["right"] = {"ok": False, "why": "不在视野内"}
    pose, why = vla._locate_container(Svc({"storage box": [_blob(10, 40, 10, 60)]}), "s001", model)
    assert pose is None and "朝向不确定" in why and "边线对不上" in why
    pose, why = vla._locate_container(Svc({}), "s001", model)
    assert pose is None and "没有分割到" in why


def test_registry_tasks_have_segmentation_text():
    """目标格核对按登记表的 text 分割物体：生产登记表的每项任务都给出 text。"""
    prod = json.loads(vla.REGISTRY.read_text(encoding="utf-8"))
    assert all(tp_ := [bool(v.get("text")) for v in prod["tasks"].values()]) and tp_


def test_rb_server_vla_verify_snaps_when_no_snap_is_given(svc, monkeypatch):
    """rb_server 的 vla_verify：不给 snap_id 时先拍摄，单个任务 id 与列表都接受；返回 snap_id 与各任务的核对结果。"""
    import rb_server

    seen = []
    monkeypatch.setattr(vla, "verify_in_slot", lambda svc_, sid, ids: seen.append((sid, ids)) or {i: {"in_slot": True} for i in ids})
    out = rb_server.Service.cmd_vla_verify(svc, "tablet")
    assert out == {"snap_id": "s001", "results": {"tablet": {"in_slot": True}}} and seen == [("s001", ["tablet"])]
    out = rb_server.Service.cmd_vla_verify(svc, ["tablet", "power_bank"], snap_id="s009")
    assert out["snap_id"] == "s009" and seen[-1] == ("s009", ["tablet", "power_bank"]) and svc.snaps == 1
