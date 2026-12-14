"""rb_server 内 VLA 执行器（vla_exec.py）的离线测试：模拟的机械臂与模型服务；WebSocket 客户端另用真实的 websockets 服务端测试往返。
不需要机械臂、相机与 GPU。

    cd rb && uv run --no-project --python 3.11 --with numpy --with pyyaml --with pillow --with msgpack --with websockets \\
        --with opencv-python-headless --with pytest python -m pytest test_vla_exec.py -q
（观测发布的用例写 JPEG，需要 opencv-python-headless）
"""

from __future__ import annotations

import asyncio
import copy
import enum
import json
import threading
import time

import numpy as np
import pytest

import vla
import vla_exec

# openpi_client/image_tools.py（new_4090:~/ww_ws/openpi_action_prefix/packages/openpi-client/src/openpi_client/，2026-11-27 原样复制，
# 测试中写入临时的 openpi_root，供 vla_exec.image_tools 按路径加载）
UPSTREAM_IMAGE_TOOLS = '''import numpy as np
from PIL import Image


def convert_to_uint8(img: np.ndarray) -> np.ndarray:
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).astype(np.uint8)
    return img


def resize_with_pad(images: np.ndarray, height: int, width: int, method=Image.BILINEAR) -> np.ndarray:
    if images.shape[-3:-1] == (height, width):
        return images

    original_shape = images.shape

    images = images.reshape(-1, *original_shape[-3:])
    resized = np.stack([_resize_with_pad_pil(Image.fromarray(im), height, width, method=method) for im in images])
    return resized.reshape(*original_shape[:-3], *resized.shape[-3:])


def _resize_with_pad_pil(image: Image.Image, height: int, width: int, method: int) -> Image.Image:
    cur_width, cur_height = image.size
    if cur_width == width and cur_height == height:
        return image

    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized_image = image.resize((resized_width, resized_height), resample=method)

    zero_image = Image.new(resized_image.mode, (width, height), 0)
    pad_height = max(0, int((height - resized_height) / 2))
    pad_width = max(0, int((width - resized_width) / 2))
    zero_image.paste(resized_image, (pad_width, pad_height))
    assert zero_image.size == (width, height)
    return zero_image
'''


class EmergencyStoppedError(RuntimeError):
    """与 robot_utils 同名：执行器按类名识别急停。"""


class Cam(str, enum.Enum):
    HEAD = "head"
    LEFT_WRIST = "left_wrist"
    RIGHT_WRIST = "right_wrist"


class Frame:
    def __init__(self, image):
        self.image, self.timestamp = image, time.time()


class FakeBackend:
    gripper_max_width_m = 0.1

    def __init__(self, robot, side):
        self.robot, self.side = robot, side
        self.gripper_force_n = 2.0

    def read_gripper_width(self):
        return self.robot.width[self.side], time.time()


class FakeState:
    def __init__(self, joints):
        self.joints = joints


class FakeArm:
    def __init__(self, robot, side):
        self.robot, self.side = robot, side
        self.backend = FakeBackend(robot, side)

    def get_state(self):
        return FakeState(np.append(self.robot.q[self.side], self.robot.width[self.side] / 0.1))

    @property
    def is_emergency_stopped(self):
        return self.robot.estop


class FakeRobot:
    def __init__(self, q0: dict, width0: dict):
        self.q = {a: np.asarray(v, float).copy() for a, v in q0.items()}
        self.width = dict(width0)
        self.calls = []
        self.estop = False
        self.estop_after = None              # 第 n 次下发之后触发急停
        self.arms = {a: FakeArm(self, a) for a in ("left", "right")}
        self.force_seen = []

    def move_js(self, left=None, right=None, *, check_limits=True, speed=None):
        if self.estop:
            raise EmergencyStoppedError("[left] 急停状态；先调用 clear_emergency_stop()。")
        self.calls.append({"t": time.perf_counter(), "left": np.asarray(left, float), "right": np.asarray(right, float),
                           "check_limits": check_limits, "speed": speed})
        self.force_seen.append(self.arms["left"].backend.gripper_force_n)
        for a, v in (("left", left), ("right", right)):
            self.q[a] = np.asarray(v[:7], float)
            self.width[a] = float(v[7]) * 0.1
        if self.estop_after is not None and len(self.calls) >= self.estop_after:
            self.estop = True

    def get_images(self, cams):
        img = np.zeros((960, 1280, 3), np.uint8)
        img[100:300, 200:600] = (200, 50, 20)
        return {Cam(c): Frame(img) for c in cams}


class FakeSvc:
    def __init__(self, robot):
        self.robot = robot
        self.stop_event = threading.Event()

    def arm(self, side):
        return self.robot.arms[side]


class FakeClient:
    """按调用次数返回动作块；记录每次请求的观测。"""

    def __init__(self, chunk_fn):
        self.chunk_fn, self.obs = chunk_fn, []
        self.uri = "ws://fake"

    def infer(self, obs):
        self.obs.append(copy.deepcopy(obs))
        r = self.chunk_fn(len(self.obs) - 1)
        if isinstance(r, BaseException):
            raise r
        return r


@pytest.fixture
def openpi_root(tmp_path):
    d = tmp_path / "openpi" / "packages" / "openpi-client" / "src" / "openpi_client"
    d.mkdir(parents=True)
    (d / "image_tools.py").write_text(UPSTREAM_IMAGE_TOOLS, encoding="utf-8")
    return tmp_path / "openpi"


@pytest.fixture
def cfg(openpi_root):
    c = vla.vla_config(vla.registry())
    c.update({"openpi_root": str(openpi_root), "fps": 20.0, "inference_check_hz": 50.0, "llm_grasp_done_hold_s": 0.3,
              "llm_grasp_done_rest": None})
    return c


def home_of(cfg):
    h = vla_exec.home16(cfg)
    return {"left": h[0:7], "right": h[8:15]}, {"left": float(h[7]), "right": float(h[15])}


def make(cfg, q_offset=0.0):
    q, w = home_of(cfg)
    robot = FakeRobot({a: v + q_offset for a, v in q.items()}, w)
    return FakeSvc(robot), robot


def chunk(rows: int, joints14: np.ndarray, wl=0.1, wr=0.1) -> np.ndarray:
    a = np.zeros((rows, 16), np.float32)
    a[:, 0:7], a[:, 8:15] = joints14[:7], joints14[7:]
    a[:, 7], a[:, 15] = wl, wr
    return a


def task_chunks(cfg):
    """第 1 段：前 6 步左夹爪闭合（任务开始）、j1 递增，j4 超出 robot_utils 限位；之后夹爪张开静止。之后各段保持静止 → done。"""
    q, _ = home_of(cfg)
    base = np.concatenate([q["left"], q["right"]]).astype(np.float32)
    base[3] = 2.19                                    # 左 j4：超出 robot_utils 的 Nero 限位（2.1468），须原样下发
    first = chunk(24, base)
    for k in range(6):
        first[k, 0] += 0.002 * k
        first[k, 7] = 0.02
    first[6:, 0] += 0.012
    rest = chunk(24, first[-1, list(range(7)) + list(range(8, 15))])

    def fn(i):
        return first if i == 0 else rest
    return fn, first


def test_run_sends_chunk_as_is_and_ends_done(cfg):
    svc, robot = make(cfg)
    fn, first = task_chunks(cfg)
    client = FakeClient(fn)
    out = vla_exec.run(svc, cfg, "put away", 10.0, client=client)
    assert out["result"] == "done" and out["started"] and out["chunks"] >= 2, out
    calls = robot.calls
    assert calls and all(c["check_limits"] is False and c["speed"] == 1.0 for c in calls)
    assert calls[0]["left"][3] == pytest.approx(2.19, abs=1e-6)                 # 超限目标原样下发
    # 下发的每一步都是动作块中的某一行，且行号不减（按时间表取）
    idx = []
    for c in calls[:10]:
        hits = [k for k in range(24) if np.allclose(c["left"][:7], first[k, :7], atol=1e-6)]
        assert hits, c["left"]
        idx.append(hits[0])
    assert idx == sorted(idx) and idx[0] in (0, 1)         # 安装后的第一个下发周期最迟晚一个 dt
    # 夹爪：宽度 / 量程；闭合段 0.02 m → 0.2
    assert calls[0]["left"][7] == pytest.approx(0.2) and calls[0]["right"][7] == pytest.approx(1.0)
    # VLA 期间夹持力 3 N（配置 gripper_force），结束后恢复
    assert set(robot.force_seen) == {3.0} and robot.arms["left"].backend.gripper_force_n == 2.0
    # 观测：16 维状态 + 三路 224×224 图像
    obs = client.obs[0]
    assert obs["state"].shape == (16,) and obs["state"].dtype == np.float32
    assert {k: v.shape for k, v in obs["images"].items()} == {k: (3, 224, 224) for k, _ in vla_exec.CAMERAS}
    assert out["timing"]["cycle_ms"]["n"] == len(calls) and out["joints_end"][3] == pytest.approx(2.19, abs=1e-6)


def test_second_request_carries_action_prefix(cfg):
    svc, robot = make(cfg)
    fn, first = task_chunks(cfg)
    client = FakeClient(fn)
    vla_exec.run(svc, cfg, "put away", 10.0, client=client)
    assert "action_prefix" not in client.obs[0]
    pre = client.obs[1]["action_prefix"]
    assert pre.shape == (3, 16) and pre.dtype == np.float32                     # action_prefix_steps = 3
    k = [i for i in range(24) if np.allclose(first[i], pre[0])]
    assert k and np.allclose(pre, first[k[0]:k[0] + 3])                         # 当前动作块中即将执行的 3 步


def test_gripper_threshold_keeps_previous_target(cfg):
    q, _ = home_of(cfg)
    base = np.concatenate([q["left"], q["right"]]).astype(np.float32)
    a = chunk(24, base)
    a[:, 7] = 0.09 + 0.0004 * np.arange(24)             # 每步 0.4 mm：累计不小于 1 mm 才更新目标
    svc, robot = make(cfg)
    vla_exec.run(svc, cfg, "p", 0.8, client=FakeClient(lambda i: a))           # 夹爪没有闭合过：不会 done，0.8 s 后 timeout
    sent = [round(c["left"][7] * 0.1, 5) for c in robot.calls]
    changes = [w for i, w in enumerate(sent) if i == 0 or w != sent[i - 1]]
    assert all(abs(b - a_) >= 0.001 - 1e-9 for a_, b in zip(changes, changes[1:])) and len(changes) >= 2   # 每次更新相差不小于阈值


def test_estop_stops_sending_and_reports(cfg):
    svc, robot = make(cfg)
    robot.estop_after = 5
    fn, _ = task_chunks(cfg)
    out = vla_exec.run(svc, cfg, "p", 10.0, client=FakeClient(fn))
    assert out["result"] == "estopped" and "急停" in out["reason"] and "EmergencyStoppedError" in out["error"]
    assert len(robot.calls) == 5 and robot.arms["left"].backend.gripper_force_n == 2.0


def test_not_at_home_sends_nothing(cfg):
    svc, robot = make(cfg, q_offset=0.1)
    client = FakeClient(lambda i: pytest.fail("不应请求模型"))
    out = vla_exec.run(svc, cfg, "p", 10.0, client=client)
    assert out["result"] == "not_at_home" and robot.calls == [] and client.obs == []


def test_dry_run_infers_without_sending(cfg):
    svc, robot = make(cfg)
    fn, _ = task_chunks(cfg)
    client = FakeClient(fn)
    out = vla_exec.run(svc, cfg, "p", 10.0, dry_run=True, client=client)
    assert out["result"] == "done" and robot.calls == [] and client.obs and out["dry_run"]
    assert robot.arms["left"].backend.gripper_force_n == 2.0


def test_dry_run_estop_flag_ends_run(cfg):
    svc, robot = make(cfg)
    fn, _ = task_chunks(cfg)
    robot.estop = True
    out = vla_exec.run(svc, cfg, "p", 10.0, dry_run=True, client=FakeClient(fn))
    assert out["result"] == "estopped"


def test_inference_failures_end_as_stalled(cfg, monkeypatch):
    monkeypatch.setattr(vla_exec, "NO_ACTION_S", 0.6)
    svc, robot = make(cfg)
    out = vla_exec.run(svc, cfg, "p", 10.0, client=FakeClient(lambda i: ConnectionRefusedError("refused")))
    assert out["result"] == "stalled" and robot.calls == [] and out["timing"]["infer_errors"] >= 1


def test_service_stop_aborts(cfg):
    svc, robot = make(cfg)
    fn, _ = task_chunks(cfg)
    threading.Timer(0.3, svc.stop_event.set).start()
    out = vla_exec.run(svc, cfg, "p", 10.0, client=FakeClient(lambda i: fn(1)))
    assert out["result"] == "aborted"


# ---------------------------------------------------------------------------------------------------------------- #
# 观测发布（rb_server do 的 vla_observe）与外部结束（rb_server 的 vla_stop）

def test_observe_publishes_latest_during_run(cfg, tmp_path):
    svc, robot = make(cfg)
    fn, _ = task_chunks(cfg)
    vdir = tmp_path / "vla"
    obs_dir, arch = vdir / "120000_tablet_1_obs", vdir / "120000_tablet_1_archive"
    out = vla_exec.run(svc, cfg, "put away", 10.0, client=FakeClient(fn), observation_dir=obs_dir, observation_archive_dir=arch,
                       observation_period_s=0.05)
    assert out["result"] == "done", out
    ob = out["observation"]
    assert ob["published"] >= 2 and ob["errors"] == 0 and ob["error"] is None and ob["dir"] == str(obs_dir)
    assert list(vdir.glob("*_obs/latest.json")) == [obs_dir / "latest.json"]      # 调度器的 VLA 监测按该模式查找
    latest = json.loads((obs_dir / "latest.json").read_text(encoding="utf-8"))
    assert latest["prompt"] == "put away" and latest["seq"] == ob["published"] and latest["runtime_event"]["type"] == "done"
    assert len(latest["state"]) == 16
    q, _ = home_of(cfg)
    assert np.allclose(latest["state"][8:15], q["right"], atol=1e-5)           # 状态的排列：左臂 7 关节、左夹爪、右臂 7 关节、右夹爪
    assert set(latest["images"]) == {"head", "left_wrist", "right_wrist"} and all((obs_dir / f).exists() for f in latest["images"].values())
    assert len(list(obs_dir.glob("*_head.jpg"))) <= 2 and len(list(arch.glob("*_head.jpg"))) == ob["published"]
    assert not list(obs_dir.glob("*.tmp*"))


def test_observe_off_creates_nothing(cfg, monkeypatch, tmp_path):
    """不启用时不加载 observation.py、不创建发布线程，结果中 observation 为 None。"""
    monkeypatch.setattr(vla_exec, "observation", lambda: pytest.fail("不启用观测发布时不应加载 observation.py"))
    monkeypatch.setattr(vla_exec, "ObservationLoop", lambda *a, **k: pytest.fail("不启用观测发布时不应创建发布线程"))
    svc, robot = make(cfg)
    fn, _ = task_chunks(cfg)
    out = vla_exec.run(svc, cfg, "p", 10.0, client=FakeClient(fn))
    assert out["result"] == "done" and out["observation"] is None


def test_on_frame_without_observation_records_frames_only(cfg, monkeypatch, tmp_path):
    """只给 on_frame（V0，不发布观测）：同一周期采集并回调，不加载 observation.py、不发布，结果中 observation 为 None。"""
    monkeypatch.setattr(vla_exec, "observation", lambda: pytest.fail("不发布观测时不应加载 observation.py"))
    svc, robot = make(cfg)
    fn, _ = task_chunks(cfg)
    got = []
    out = vla_exec.run(svc, cfg, "p", 10.0, client=FakeClient(fn), observation_period_s=0.05,
                       on_frame=lambda raw, elapsed: got.append((raw, elapsed)))
    assert out["result"] == "done" and out["observation"] is None and len(got) >= 2
    raw, elapsed = got[-1]
    assert len(raw["state"]) == 16 and set(raw["images"]) == {name for name, _ in vla_exec.CAMERAS} and elapsed > got[0][1]


def test_on_frame_with_observation_and_its_failure_do_not_change_the_run(cfg, tmp_path):
    """发布观测并给 on_frame：每次发布后回调；回调抛出异常只计入 frame_errors，不计入发布失败、不影响执行。"""
    svc, robot = make(cfg)
    fn, _ = task_chunks(cfg)
    n = []

    def on_frame(raw, elapsed):
        n.append(elapsed)
        raise RuntimeError("记录失败")

    out = vla_exec.run(svc, cfg, "p", 10.0, client=FakeClient(fn), observation_dir=tmp_path / "x_obs", observation_period_s=0.05,
                       on_frame=on_frame)
    ob = out["observation"]
    assert out["result"] == "done" and ob["errors"] == 0 and ob["published"] >= 2 and ob["frame_errors"] == len(n) >= 2


def test_observe_failure_does_not_change_the_run(cfg, monkeypatch, tmp_path):
    def broken(self, *a, **k):
        raise OSError("磁盘已满")

    monkeypatch.setattr(vla_exec.observation().ObservationPublisher, "publish", broken)
    svc, robot = make(cfg)
    fn, _ = task_chunks(cfg)
    out = vla_exec.run(svc, cfg, "p", 10.0, client=FakeClient(fn), observation_dir=tmp_path / "x_obs", observation_period_s=0.05)
    assert out["result"] == "done" and robot.calls and out["observation"]["errors"] >= 1 and out["observation"]["published"] == 0


def test_request_stop_ends_run_as_aborted(cfg):
    """rb_server 的 vla_stop：运行中结束为 aborted（停止下发）；运行结束后 svc.vla_runner 复位，再次请求不做任何操作。"""
    svc, robot = make(cfg)
    fn, _ = task_chunks(cfg)
    got = {}

    def stop():
        got["runner"] = svc.vla_runner
        got["ok"] = svc.vla_runner.request_stop("Agent 监测接管（测试）")

    threading.Timer(0.3, stop).start()
    out = vla_exec.run(svc, cfg, "p", 10.0, client=FakeClient(lambda i: fn(1)))
    assert got["ok"] is True and out["result"] == "aborted" and "Agent 监测接管" in out["reason"]
    assert svc.vla_runner is None and got["runner"].request_stop("再次请求") is False
    n = len(robot.calls)
    time.sleep(0.1)
    assert len(robot.calls) == n                                               # 结束后不再下发


def test_request_stop_records_takeover_and_observation_run(cfg, tmp_path):
    """vla_stop 带来的接管信息记入结果的 takeover；运行期间 observation_run 为观测目录名（vla_stop 据此核对判定针对的运行）。"""
    svc, robot = make(cfg)
    fn, _ = task_chunks(cfg)
    got = {}

    def stop():
        got["run"] = svc.vla_runner.observation_run
        got["ok"] = svc.vla_runner.request_stop("Agent 监测接管（测试）", takeover={"action": "stop", "reason": "铲子滑落"})

    threading.Timer(0.3, stop).start()
    out = vla_exec.run(svc, cfg, "p", 10.0, client=FakeClient(lambda i: fn(1)), observation_dir=tmp_path / "120000_tablet_1_obs",
                       observation_period_s=0.05)
    assert got == {"run": "120000_tablet_1_obs", "ok": True}
    assert out["result"] == "aborted" and out["takeover"] == {"action": "stop", "reason": "铲子滑落"}


def test_normal_end_has_no_takeover(cfg):
    svc, robot = make(cfg)
    fn, _ = task_chunks(cfg)
    out = vla_exec.run(svc, cfg, "p", 10.0, client=FakeClient(fn))
    assert out["result"] == "done" and out["takeover"] is None


def test_prepare_observation_uses_openpi_resize(cfg, openpi_root):
    tools = vla_exec.image_tools(str(openpi_root))
    img = (np.random.default_rng(0).integers(0, 255, (960, 1280, 3))).astype(np.uint8)
    raw = {"state": np.zeros(16), "images": {k: img for k, _ in vla_exec.CAMERAS}}
    obs = vla_exec.prepare_observation(raw, "p", tools)
    ref = np.transpose(tools.resize_with_pad(img, 224, 224), (2, 0, 1))
    assert np.array_equal(obs["images"]["cam_high"], ref)
    assert obs["images"]["cam_high"][:, :27].max() == 0 and obs["images"]["cam_high"][:, -27:].max() == 0   # 4:3 → 上下各填 28 行


def test_exec_params_from_config(cfg):
    p = vla_exec.ExecParams.from_cfg(cfg)
    assert (p.port, p.fps, p.trigger_remaining_steps, p.action_prefix_steps, p.gripper_max_width, p.gripper_force, p.speed_percent) == \
        (8767, 20.0, 12, 3, 0.10, 3.0, 100)
    assert p.max_action_delta is None


# ---------------------------------------------------------------------------------------------------------------- #
# WebSocket 客户端 ↔ 真实的 websockets 服务端（消息格式同上游 yzy_websocket_interface.start_server）

def _serve(port_box, ready, stop, got):
    import msgpack
    import websockets

    async def handler(ws):
        async for message in ws:
            data = msgpack.unpackb(message, raw=False)
            raw, meta = data["data"], data["data"]["meta"]
            got["images"] = {k: np.frombuffer(v, dtype=meta["image_dtypes"][k]).reshape(meta["image_shapes"][k]) for k, v in raw["images"].items()}
            got["state"] = np.frombuffer(raw["state"], dtype=meta["state_dtype"]).reshape(meta["state_shape"])
            got["arrays"] = {k: np.frombuffer(v, dtype=meta["array_meta"][k]["dtype"]).reshape(meta["array_meta"][k]["shape"])
                             for k, v in raw["arrays"].items()}
            got["prompt"] = raw["prompt"]
            action = np.arange(24 * 16, dtype=np.float32).reshape(24, 16) + float(got["state"].sum())
            await ws.send(msgpack.packb({"type": "action", "data": action.tobytes(), "meta": {"shape": action.shape, "dtype": str(action.dtype)}},
                                        use_bin_type=True))

    async def main():
        async with websockets.serve(handler, "127.0.0.1", 0, max_size=50 * 1024 * 1024) as server:
            port_box.append(list(server.sockets)[0].getsockname()[1])
            ready.set()
            while not stop.is_set():
                await asyncio.sleep(0.02)

    asyncio.run(main())


def test_model_client_roundtrip_with_websockets_server():
    pytest.importorskip("websockets")
    port_box, ready, stop, got = [], threading.Event(), threading.Event(), {}
    th = threading.Thread(target=_serve, args=(port_box, ready, stop, got), daemon=True)
    th.start()
    assert ready.wait(5.0)
    try:
        rng = np.random.default_rng(1)
        obs = {"images": {k: rng.integers(0, 255, (3, 224, 224)).astype(np.uint8) for k, _ in vla_exec.CAMERAS},
               "state": np.arange(16, dtype=np.float32), "prompt": "Put this pack of tissues into the storage box.",
               "action_prefix": rng.random((3, 16)).astype(np.float32)}
        client = vla_exec.ModelClient("127.0.0.1", port_box[0])
        for _ in range(2):                                # 每次请求新建连接
            act = client.infer(obs)
            assert act.shape == (24, 16) and act.dtype == np.float32
            assert np.array_equal(act, np.arange(24 * 16, dtype=np.float32).reshape(24, 16) + 120.0)
        assert all(np.array_equal(got["images"][k], obs["images"][k]) for k in obs["images"])
        assert np.array_equal(got["arrays"]["action_prefix"], obs["action_prefix"]) and got["prompt"] == obs["prompt"]
    finally:
        stop.set()
        th.join(5.0)


def test_grasps_record_the_closing_pose_and_clear_on_reopen(cfg):
    """task_chunks 的左夹爪前 6 步闭合（0.02 m）、之后张开：结束时没有仍合拢的臂；夹持记录按指令宽度的滞回更新。"""
    svc, robot = make(cfg)
    fn, first = task_chunks(cfg)
    out = vla_exec.run(svc, cfg, "p", 10.0, client=FakeClient(fn))
    assert out["result"] == "done" and out["grasps"] == {"left": None, "right": None}

    runner = vla_exec.VlaRunner(svc, vla_exec.ExecParams.from_cfg(cfg), "p",
                                vla_exec.done_detect().DoneDetector(vla_exec.done_params(cfg, 10.0)), False, None, None)
    a = np.array(first[0], float)
    a[7] = 0.095
    runner.track_grasps(a, 0.0)
    assert runner.grasps["left"] is None
    a[7], a[0] = 0.045, 0.25                          # 越过 close_w：开始记录
    runner.track_grasps(a, 1.0)
    assert runner.grasps["left"]["q"][0] == pytest.approx(0.25) and runner.grasps["right"] is None
    a[7], a[0] = 0.02, 0.3                            # 边下降边合拢：宽度继续减小，记录更新为合拢完成处
    runner.track_grasps(a, 1.1)
    a[7], a[0] = 0.0005, 0.35
    runner.track_grasps(a, 1.2)
    assert runner.grasps["left"]["q"][0] == pytest.approx(0.35) and runner.grasps["left"]["t"] == pytest.approx(1.2)
    a[0] = 0.5                                        # 宽度不再减小（抬起）：不改记录；超过 GRASP_SETTLE_S 后固定
    runner.track_grasps(a, 1.4)
    runner.track_grasps(a, 1.6)
    a[7], a[0] = 0.0001, 0.6                          # 固定之后宽度的微小减小（空中）不改写记录
    runner.track_grasps(a, 1.7)
    assert runner.grasps["left"]["q"][0] == pytest.approx(0.35)
    a[7] = 0.06                                       # 介于 close_w 与 open_w 之间：仍视为合拢
    runner.track_grasps(a, 2.0)
    assert runner.grasps["left"]["q"][0] == pytest.approx(0.35)
    a[7] = 0.09                                       # 张开：清除
    runner.track_grasps(a, 2.1)
    assert runner.grasps["left"] is None
