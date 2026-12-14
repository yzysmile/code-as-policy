"""rb_server 内的 VLA 执行器：经 robot_utils 采集观测、向模型服务请求动作块、按时间表下发，判定结束后返回结果（rb/vla.py 调用）。

机械臂与相机始终由 rb_server 的 robot_utils 持有（不释放、不交给其他进程），VLA 运行期间 7090 网页的急停、状态与相机照常可用：
急停（网页按钮或 rb_server 的 estop 指令）后，下一次下发由 robot_utils 的状态守卫抛出 EmergencyStoppedError，执行器以 estopped 结束。

调度逻辑移植自上游控制端 vla/upstream/yzy_nero_control_process.py（AsyncNeroControlProcess），数值行为与之一致：
  推理线程   当前动作块剩余步数 ≤ trigger_remaining_steps 时采集观测（两臂关节、夹爪宽度、三路图像）→ 图像经 openpi_client 的
             resize_with_pad 缩放到 224×224（从配置的 openpi_root 加载同一文件）→ 附带 action_prefix（当前动作块中即将执行的若干步）
             → WebSocket 请求模型服务（消息格式同 upstream/yzy_websocket_interface.py）→ 以 prefix 的起始时刻安装新动作块
  下发循环   以 fps 频率按时间取当前动作块中的一步（Traj，即上游的 TimedTrajectory）→ 两臂关节经 robot_utils
             move_js(check_limits=False, speed=nero_speed_percent / 100) 原样下发；夹爪宽度截断到 [gripper_min_width, gripper_max_width]，
             与上次下发值相差不小于 gripper_command_threshold 时才更新；VLA 期间夹持力为 gripper_force，结束后恢复
  结束判定   vla/done_detect.py（done / stalled / timeout）；开始后 NO_ACTION_S 内没有动作时为 stalled
  观测发布   可选（run 的 observation_dir，rb_server 的 do 带 vla_observe=true 时由 vla.py 给出）：ObservationLoop 在独立线程中按
             observation_period_s（缺省 0.2 s，同 new_4090 副本的 run_vla.py）采集最新三路图像与 16 维状态，经 vla/observation.py 原子
             发布到 observation_dir/latest.json（只保留最新两组图像；observation_archive_dir 另存全部图像），结束判定写入 runtime_event。
             供调度器的 VLA 监测读取。另给 on_frame 时（vla.py 总是给出，2026-12-03 起）同一线程每次采集后调用 on_frame(raw, elapsed_s)，
             把头部图像与状态记入 7091 任务记录；只给 on_frame（不发布观测）时只采集、不编码发布；两者都不给时不创建线程、不加载 observation.py
  外部结束   rb_server 的 vla_stop 指令（调度器的 VLA 监测接管）经 VlaRunner.request_stop 结束执行：停止下发，结果为 aborted；
             接管信息（Agent 的 action / reason 与所针对的观测目录）记入结果的 takeover，vla.py 据此放下夹持的工具或物体后回 home
  夹持记录   下发循环按指令的夹爪宽度记录各臂最近一次合拢时下发的关节角：宽度降到结束判定的 close_w 以下时开始记录，之后宽度
             每继续减小一次即更新为该步的关节角，宽度 GRASP_SETTLE_S 内不再减小或越过 close_w 已满 GRASP_SETTLE_MAX_S 时固定
             （VLA 边下降边合拢：2026-12-03 实机越过 close_w 时 TCP 高出桌面 8.1 cm，合拢完成时 3 cm）；之后指令又张开（不小于 open_w）
             时清除。结果的 grasps 给出结束时仍合拢的臂的记录，接管后 vla.py 据此把从桌面取起的
             工具或物体放回取起处
与上游的差异：机械臂与相机经 robot_utils（固件档位按实际固件读取；相机为 robot_utils 的 Nori 驱动）；两臂在同一线程依次下发
（move_js 只发送 CAN 帧，两臂相差不到 1 ms），上游每臂一个线程；不另行检测主臂（拖动模式与控制权由 robot_utils 的状态守卫检查）。

结果（run 的返回值）：{"result", "reason", "seconds", "chunks", "started", "t_started", "detector", "joints_start", "joints_end",
"grippers_end", "last_command", "prompt", "dry_run", "error", "timing", "observation", "takeover", "grasps"}；result 为 done / stalled / timeout / not_at_home /
model_unreachable / estopped / aborted / error。observation：观测发布的统计（{"dir", "archive_dir", "period_s", "published", "errors",
"publish_ms", "error"}），不启用时为 None。takeover：vla_stop 结束本次运行时为 {"action", "reason", "run", "wall_s"}，否则为 None。grasps：{臂: {"q": 合拢时下发的 7 个关节角,
"t": 开始后的秒数} 或 None}，None 表示该臂结束时的夹爪指令为张开（或从未合拢）。
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import logging
import math
import os
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

log = logging.getLogger("rb_server")

HERE = Path(__file__).resolve().parent
VLA_DIR = (HERE.parent / "vla").resolve()
ARMS = ("left", "right")
ACTION_DIM = 16                      # [左臂 7 关节, 左夹爪宽度 m, 右臂 7 关节, 右夹爪宽度 m]
JOINT_SLICE = {"left": slice(0, 7), "right": slice(8, 15)}
GRIPPER_INDEX = {"left": 7, "right": 15}
JOINTS14 = np.r_[0:7, 8:15]
IMAGE_SIZE = 224
CAMERAS = (("cam_high", "head"), ("cam_left_wrist", "left_wrist"), ("cam_right_wrist", "right_wrist"))   # 模型输入名 → robot_utils 相机
NO_ACTION_S = 30.0                   # 开始后该时长 s 内没有收到任何动作：stalled（模型服务无响应或推理持续失败）
OBSERVE_PERIOD_S = 0.2               # 观测发布的周期 s（两次发布之间的等待；同 new_4090 副本 run_vla.py 的 --observation-period-s 缺省值）
INFER_TIMEOUT_S = 30.0               # 单次 WebSocket 请求的套接字超时 s
WS_MAX_SIZE = 50 * 1024 * 1024       # 响应上限字节（与上游 WebSocketInterface 相同）
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


# ---------------------------------------------------------------------------------------------------------------- #
# 配置

@dataclass
class ExecParams:
    """执行参数，取自 vla/vla_config.yml（键名同上游；缺省值同上游 parse_args）。"""
    host: str = "localhost"
    port: int = 8765
    fps: float = 30.0
    inference_check_hz: float = 20.0
    trigger_remaining_steps: int = 12
    action_prefix_steps: int = 6
    max_action_delta: Optional[float] = None
    gripper_min_width: float = 0.0
    gripper_max_width: float = 0.07
    gripper_force: float = 1.0
    gripper_command_threshold: float = 0.001
    speed_percent: int = 100
    openpi_root: str = ""
    home_tol: float = 0.05

    @classmethod
    def from_cfg(cls, cfg: dict) -> "ExecParams":
        p = cls()
        keys = {"host": "host", "port": "port", "fps": "fps", "inference_check_hz": "inference_check_hz",
                "trigger_remaining_steps": "trigger_remaining_steps", "action_prefix_steps": "action_prefix_steps",
                "gripper_min_width": "gripper_min_width", "gripper_max_width": "gripper_max_width", "gripper_force": "gripper_force",
                "gripper_command_threshold": "gripper_command_threshold", "speed_percent": "nero_speed_percent",
                "openpi_root": "openpi_root", "home_tol": "llm_grasp_home_tol"}
        for attr, key in keys.items():
            if cfg.get(key) is not None:
                setattr(p, attr, type(getattr(p, attr))(cfg[key]))
        if cfg.get("max_action_delta") is not None:
            p.max_action_delta = float(cfg["max_action_delta"])
        if p.fps <= 0:
            raise ValueError(f"VLA 配置 fps 须为正数，收到 {p.fps}")
        if p.gripper_max_width < p.gripper_min_width:
            raise ValueError("VLA 配置 gripper_max_width 须不小于 gripper_min_width")
        p.gripper_force = float(np.clip(p.gripper_force, 0.0, 3.0))        # 与上游相同的截断
        p.speed_percent = int(np.clip(p.speed_percent, 1, 100))            # robot_utils 的速度比例须在 (0, 1]
        p.gripper_command_threshold = max(0.0, p.gripper_command_threshold)
        return p


def home16(cfg: dict) -> np.ndarray:
    """配置中的 VLA home：16 维 [左臂 7 关节, 左夹爪宽度, 右臂 7 关节, 右夹爪宽度]。"""
    lq, rq = cfg["left_home_joint_positions"], cfg["right_home_joint_positions"]
    return np.array([*lq, cfg["left_home_gripper_width"], *rq, cfg["right_home_gripper_width"]], dtype=float)


def _load_file(path: Path, name: str):
    """按文件路径加载模块（不改动 sys.path）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                  # dataclass 等按 cls.__module__ 在 sys.modules 中查找模块
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


_MODULES: dict = {}


def image_tools(openpi_root: str):
    """openpi_client.image_tools：从 openpi_root 加载与模型服务同一份文件，保证缩放与填充与训练一致。"""
    path = Path(openpi_root) / "packages" / "openpi-client" / "src" / "openpi_client" / "image_tools.py"
    if str(path) not in _MODULES:
        if not path.exists():
            raise FileNotFoundError(f"没有找到 {path}（vla_config.yml 的 openpi_root）")
        _MODULES[str(path)] = _load_file(path, "vla_openpi_image_tools")
    return _MODULES[str(path)]


def done_detect():
    path = VLA_DIR / "done_detect.py"
    if str(path) not in _MODULES:
        _MODULES[str(path)] = _load_file(path, "vla_done_detect")
    return _MODULES[str(path)]


def done_params(cfg: dict, timeout: float):
    """结束判定参数：DoneParams(timeout_s=timeout)，再按配置中的 llm_grasp_done_<字段> 覆盖。"""
    p = done_detect().DoneParams(timeout_s=float(timeout))
    pre = "llm_grasp_done_"
    for k, v in cfg.items():
        if not k.startswith(pre):
            continue
        if not hasattr(p, k[len(pre):]):
            raise ValueError(f"配置项 {k} 不对应 DoneParams 的字段")
        setattr(p, k[len(pre):], v)
    return p


def observation():
    """vla/observation.py（ObservationPublisher）：按路径加载，不改动 sys.path。只在启用观测发布时加载。"""
    path = VLA_DIR / "observation.py"
    if str(path) not in _MODULES:
        _MODULES[str(path)] = _load_file(path, "vla_observation")
    return _MODULES[str(path)]


def model_reachable(host: str, port: int, timeout: float = 2.0) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def supports_unchecked_servo(robot) -> bool:
    """robot_utils 的 move_js 是否支持 check_limits / speed（VLA 原样下发所需）。"""
    import inspect

    try:
        params = inspect.signature(robot.move_js).parameters
    except (TypeError, ValueError):
        return False
    return "check_limits" in params and "speed" in params


def _is_estop(exc: BaseException) -> bool:
    return any(c.__name__ == "EmergencyStoppedError" for c in type(exc).__mro__)


# ---------------------------------------------------------------------------------------------------------------- #
# 观测与动作（同上游 prepare_openpi_observation / validate_action*）

def to_chw_224(image, tools) -> np.ndarray:
    img = np.ascontiguousarray(np.asarray(image)[..., :3]).astype(np.uint8, copy=False)   # robot_utils ColorFrame：(H, W, 3) uint8 RGB
    resized = np.asarray(tools.resize_with_pad(img, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    return np.ascontiguousarray(np.transpose(resized, (2, 0, 1)))


def prepare_observation(raw: dict, prompt: str, tools) -> dict:
    state = np.asarray(raw["state"], dtype=np.float32).reshape(-1)
    if state.size != ACTION_DIM:
        raise ValueError(f"状态须为 {ACTION_DIM} 维，收到 {state.shape}")
    return {"images": {k: to_chw_224(raw["images"][k], tools) for k, _ in CAMERAS}, "state": state, "prompt": prompt}


def validate_action(action) -> np.ndarray:
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    if a.size < ACTION_DIM:
        raise ValueError(f"动作至少 {ACTION_DIM} 维，收到 {a.shape}")
    a = a[:ACTION_DIM]
    if not np.isfinite(a).all():
        raise ValueError(f"动作含 NaN / inf：{a}")
    return a


def validate_action_chunk(actions) -> np.ndarray:
    a = np.asarray(actions, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] < ACTION_DIM:
        raise ValueError(f"动作块须为 [T, ≥{ACTION_DIM}]，收到 {a.shape}")
    a = a[:, :ACTION_DIM]
    if not np.isfinite(a).all():
        raise ValueError("动作块含 NaN / inf")
    return np.ascontiguousarray(a)


def clip_action_delta(action: np.ndarray, anchor: np.ndarray, max_delta: Optional[float]) -> np.ndarray:
    if max_delta is None or max_delta <= 0:
        return action
    anchor = np.asarray(anchor, dtype=np.float32).reshape(-1)[:ACTION_DIM]
    return np.clip(action, anchor - max_delta, anchor + max_delta).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------- #
# 模型服务客户端

def pack_observation(obs: dict) -> bytes:
    """与上游 WebSocketInterface.send_observation 相同的请求消息（msgpack，use_bin_type=True）。"""
    import msgpack

    arrays, array_meta, extras = {}, {}, {}
    for key, value in obs.items():
        if key in {"images", "state", "prompt"} or value is None:
            continue
        if isinstance(value, np.ndarray):
            value = np.ascontiguousarray(value)
            arrays[key] = value.tobytes()
            array_meta[key] = {"shape": tuple(value.shape), "dtype": str(value.dtype)}
        elif isinstance(value, (int, float, str, bool)):
            extras[key] = value
        else:
            arr = np.asarray(value)
            if arr.ndim > 0:
                arr = np.ascontiguousarray(arr)
                arrays[key] = arr.tobytes()
                array_meta[key] = {"shape": tuple(arr.shape), "dtype": str(arr.dtype)}
            else:
                extras[key] = arr.item()
    images = obs["images"]
    return msgpack.packb({
        "type": "observation",
        "data": {
            "images": {k: np.ascontiguousarray(v).tobytes() for k, v in images.items()},
            "state": np.ascontiguousarray(obs["state"]).tobytes(),
            "prompt": obs["prompt"],
            "arrays": arrays,
            "extras": extras,
            "meta": {
                "image_shapes": {k: tuple(v.shape) for k, v in images.items()},
                "image_dtypes": {k: str(v.dtype) for k, v in images.items()},
                "state_shape": tuple(obs["state"].shape),
                "state_dtype": str(obs["state"].dtype),
                "array_meta": array_meta,
            },
        },
    }, use_bin_type=True)


def unpack_action(message: bytes) -> np.ndarray:
    import msgpack

    data = msgpack.unpackb(message, raw=False)
    if data.get("type") != "action":
        raise RuntimeError(f"模型服务没有返回动作（type={data.get('type')!r}）")
    meta = data["meta"]
    return np.frombuffer(data["data"], dtype=meta["dtype"]).reshape(meta["shape"]).copy()


class ModelClient:
    """模型服务（vla/start_model.sh 启动的 WebSocket 服务）的客户端。

    标准库实现的 WebSocket（RFC 6455）最小子集：握手 → 发送一条二进制消息 → 接收一条二进制消息（应答服务端的 ping）→ 关闭；
    每次请求新建连接，与上游 WebSocketInterface.send_observation 相同。不协商压缩扩展。rb_server 的 conda 环境没有 websockets 包。"""

    def __init__(self, host: str, port: int, timeout: float = INFER_TIMEOUT_S, max_size: int = WS_MAX_SIZE):
        self.host, self.port, self.timeout, self.max_size = host, int(port), float(timeout), int(max_size)
        self.uri = f"ws://{host}:{port}"

    def infer(self, obs: dict) -> np.ndarray:
        return unpack_action(self.roundtrip(pack_observation(obs)))

    def roundtrip(self, payload: bytes) -> bytes:
        with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            key = base64.b64encode(os.urandom(16)).decode()
            sock.sendall((f"GET / HTTP/1.1\r\nHost: {self.host}:{self.port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                          f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
            rf = sock.makefile("rb")
            status = rf.readline()
            if len(status.split()) < 2 or status.split()[1] != b"101":
                raise ConnectionError(f"模型服务 {self.uri} 拒绝 WebSocket 握手：{status.strip()!r}")
            headers = {}
            while True:
                line = rf.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                k, _, v = line.decode("latin-1").partition(":")
                headers[k.strip().lower()] = v.strip()
            accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
            if headers.get("sec-websocket-accept") != accept:
                raise ConnectionError(f"模型服务 {self.uri} 的握手应答校验失败")
            self._send_frame(sock, 0x2, payload)
            message = self._recv_message(sock, rf)
            try:
                self._send_frame(sock, 0x8, struct.pack("!H", 1000))
            except OSError:
                pass
            return message

    @staticmethod
    def _send_frame(sock, opcode: int, data: bytes) -> None:
        n = len(data)
        if n < 126:
            header = struct.pack("!BB", 0x80 | opcode, 0x80 | n)
        elif n < 1 << 16:
            header = struct.pack("!BBH", 0x80 | opcode, 0x80 | 126, n)
        else:
            header = struct.pack("!BBQ", 0x80 | opcode, 0x80 | 127, n)
        mask = os.urandom(4)
        if n:
            body = np.frombuffer(data, np.uint8) ^ np.frombuffer(mask * (n // 4 + 1), np.uint8)[:n]
            data = body.tobytes()
        sock.sendall(header + mask + data)

    @staticmethod
    def _read_exact(rf, n: int) -> bytes:
        b = rf.read(n)
        if b is None or len(b) < n:
            raise ConnectionError("模型服务提前关闭了连接")
        return b

    def _recv_message(self, sock, rf) -> bytes:
        parts, total = [], 0
        while True:
            b0, b1 = self._read_exact(rf, 2)
            fin, opcode, n = b0 & 0x80, b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack("!H", self._read_exact(rf, 2))[0]
            elif n == 127:
                n = struct.unpack("!Q", self._read_exact(rf, 8))[0]
            mask = self._read_exact(rf, 4) if b1 & 0x80 else None
            if total + n > self.max_size:
                raise ConnectionError(f"模型服务的响应超过 {self.max_size} 字节")
            data = self._read_exact(rf, n) if n else b""
            if mask is not None and n:
                data = (np.frombuffer(data, np.uint8) ^ np.frombuffer(mask * (n // 4 + 1), np.uint8)[:n]).tobytes()
            if opcode == 0x9:                       # ping → pong
                self._send_frame(sock, 0xA, data)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x8:
                code = struct.unpack("!H", data[:2])[0] if len(data) >= 2 else None
                raise ConnectionError(f"模型服务关闭了连接（code={code}，{data[2:].decode('utf-8', 'replace')}）")
            parts.append(data)
            total += n
            if fin:
                return b"".join(parts)


# ---------------------------------------------------------------------------------------------------------------- #
# 动作块的时间表（同上游 TimedTrajectory / PrefixContext）

@dataclass
class Prefix:
    actions: np.ndarray
    start_index: int
    end_index: int
    start_time: float
    steps: int


@dataclass
class Traj:
    actions: np.ndarray
    start_time: float
    dt: float
    version: int

    def progress_index(self, now: float) -> int:
        if len(self.actions) == 0:
            return 0
        return int(np.clip(np.floor((now - self.start_time) / self.dt), 0, len(self.actions) - 1))

    def remaining_steps(self, now: float) -> int:
        return max(0, len(self.actions) - self.progress_index(now) - 1)

    def sample(self, now: float) -> Optional[np.ndarray]:
        if len(self.actions) == 0:
            return None
        return self.actions[self.progress_index(now)].astype(np.float32)

    def prefix_from(self, now: float, steps: int) -> Optional[Prefix]:
        if steps <= 0 or len(self.actions) == 0:
            return None
        start = self.progress_index(now)
        end = min(start + steps, len(self.actions))
        prefix = self.actions[start:end, :ACTION_DIM]
        if len(prefix) == 0:
            return None
        if len(prefix) < steps:
            prefix = np.concatenate([prefix, np.repeat(prefix[-1:, :], steps - len(prefix), axis=0)], axis=0)
        return Prefix(actions=prefix.astype(np.float32), start_index=start, end_index=end, start_time=self.start_time + start * self.dt,
                      steps=len(prefix))


# ---------------------------------------------------------------------------------------------------------------- #
# 执行

class VlaRunner:
    """一次 VLA 执行：inference_loop 在后台线程运行，control_loop 在调用线程运行；conclude 给出结果后两者都停止。"""

    def __init__(self, svc, p: ExecParams, prompt: str, detector, dry_run: bool, client, tools, step_log=None):
        self.svc, self.p, self.prompt, self.det, self.dry_run = svc, p, prompt, detector, bool(dry_run)
        self.client, self.tools, self.step_log = client, tools, step_log
        self.dt = 1.0 / float(p.fps)
        self.speed = p.speed_percent / 100.0
        self.lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.active: Optional[Traj] = None
        self.version = 0
        self.inference_count = 0
        self.inflight = False
        self.last_prefix_request_steps: Optional[int] = None
        self.previous_command: Optional[np.ndarray] = None
        self.stop = threading.Event()
        self._end_lock = threading.Lock()                         # conclude 可能由下发线程与 rb_server 的 vla_stop（另一线程）同时调用
        self.outcome: Optional[str] = None
        self.reason: Optional[str] = None
        self.error: Optional[str] = None
        self.takeover: Optional[dict] = None                      # vla_stop 结束本次运行时的接管信息（request_stop）
        self.observation_run: Optional[str] = None                # 本次运行的观测目录名（run 设置）：vla_stop 按它核对判定针对的运行
        self.last_width = {a: 0.0 for a in ARMS}                  # 最近一次读到或下发的夹爪宽度 m（读取失败时用于观测）
        self.last_sent_width: dict = {a: None for a in ARMS}      # 最近一次实际更新的夹爪目标宽度 m
        self.gmax_dev = {a: float(svc.arm(a).backend.gripper_max_width_m) for a in ARMS}
        self.grasps: dict = {a: None for a in ARMS}               # 各臂最近一次合拢时下发的关节角（track_grasps；张开后清除）
        self._closed = {a: False for a in ARMS}
        self._settle: dict = {a: None for a in ARMS}              # 合拢中：{"t0": 越过 close_w 的时刻, "t_dec": 最近一次减小的时刻, "w": 宽度}
        self._warned_width: set = set()
        self._last_refused_warn = 0.0
        self.t0 = time.monotonic()
        self.t0_perf = time.perf_counter()
        self.cycle_ms: list = []
        self.send_ms: list = []
        self.infer_s: list = []
        self.infer_errors = 0

    # ---- 结束 ----
    def conclude(self, outcome: str, reason: str, error: Optional[str] = None) -> None:
        with self._end_lock:
            first = self.outcome is None
            if first:
                self.outcome, self.reason, self.error = outcome, reason, error
        if first:
            log.info("VLA 结束判定：%s（%s）", outcome, reason)
            self._log({"ev": "conclude", "result": outcome, "reason": reason, "error": error})
        self.stop.set()

    def request_stop(self, reason: str, takeover: Optional[dict] = None) -> bool:
        """外部结束（rb_server 的 vla_stop）：尚未结束时以 aborted 结束并返回 True；已经结束（或正在结束）时不做任何操作，返回 False。
        takeover：接管信息（Agent 的 action / reason 等），记入结果的 takeover。"""
        with self._end_lock:
            if self.outcome is not None or self.stop.is_set():
                return False
            self.takeover = dict(takeover) if takeover else None
        self.conclude("aborted", reason)
        return True

    def _log(self, rec: dict) -> None:
        if self.step_log is None:
            return
        rec = {"t": round(time.perf_counter() - self.t0_perf, 4), **rec}
        with self.log_lock:
            self.step_log.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- 观测 ----
    def _gripper_width(self, arm: str) -> float:
        try:
            w, _ = self.svc.arm(arm).backend.read_gripper_width()
            w = float(w)
            if not math.isfinite(w):
                raise ValueError(f"夹爪宽度 {w!r}")
            w = float(np.clip(w, self.p.gripper_min_width, self.p.gripper_max_width))
            self.last_width[arm] = w
            self._warned_width.discard(arm)
            return w
        except Exception as e:  # noqa: BLE001 - 与上游相同：读取失败时用最近一次的宽度
            if arm not in self._warned_width:
                log.warning("VLA：%s 夹爪宽度读取失败（%s），使用最近一次的宽度 %.4f m", arm, e, self.last_width[arm])
                self._warned_width.add(arm)
            return self.last_width[arm]

    def capture(self) -> dict:
        svc = self.svc
        q = {a: np.asarray(svc.arm(a).get_state().joints[:7], dtype=np.float32) for a in ARMS}
        w = {a: self._gripper_width(a) for a in ARMS}
        state = np.empty(ACTION_DIM, dtype=np.float32)
        for a in ARMS:
            state[JOINT_SLICE[a]] = q[a]
            state[GRIPPER_INDEX[a]] = w[a]
        frames = svc.robot.get_images([cam for _, cam in CAMERAS])
        frames = {getattr(k, "value", k): f for k, f in frames.items()}
        return {"state": state, "images": {name: frames[cam].image for name, cam in CAMERAS}}

    # ---- 推理与动作块（同上游 AsyncNeroControlProcess） ----
    def estimate_prefix_steps(self) -> int:
        max_steps = max(0, int(self.p.action_prefix_steps))
        if max_steps <= 0:
            return 0
        with self.lock:
            req = self.last_prefix_request_steps
        return max_steps if req is None else int(np.clip(req, 1, max_steps))

    def record_prefix_latency(self, elapsed_s: float) -> int:
        max_steps = max(1, int(self.p.action_prefix_steps))
        req = int(np.clip(math.ceil(max(0.0, elapsed_s) * float(self.p.fps)) + 1, 1, max_steps))
        with self.lock:
            self.last_prefix_request_steps = req
        return req

    def build_prefix(self, now: float):
        steps = self.estimate_prefix_steps()
        if steps <= 0:
            return {}, None
        with self.lock:
            ctx = self.active.prefix_from(now, steps) if self.active is not None else None
        if ctx is None:
            return {}, None
        return {"action_prefix": ctx.actions.astype(np.float32)}, ctx

    def needs_inference(self, now: float) -> bool:
        with self.lock:
            if self.inflight:
                return False
            if self.active is None:
                return True
            return self.active.remaining_steps(now) <= int(self.p.trigger_remaining_steps)

    def install(self, actions: np.ndarray, now: float, ctx: Optional[Prefix]) -> bool:
        actions = validate_action_chunk(actions)
        start = ctx.start_time if ctx is not None else now
        with self.lock:
            if self.stop.is_set():
                return False
            self.version += 1
            self.active = Traj(actions=actions, start_time=start, dt=self.dt, version=self.version)
            self.inference_count += 1
            if self.previous_command is None:
                self.previous_command = actions[0]
            version, idx, remaining = self.version, self.active.progress_index(now), self.active.remaining_steps(now)
        self._log({"ev": "chunk", "version": version, "shape": list(actions.shape), "exec_index": idx, "remaining": remaining,
                   "prefix": None if ctx is None else [ctx.start_index, ctx.end_index, ctx.steps]})
        return True

    def inference_loop(self) -> None:
        period = 1.0 / max(float(self.p.inference_check_hz), 1e-6)
        while not self.stop.is_set():
            if not self.needs_inference(time.perf_counter()):
                self.stop.wait(period)
                continue
            with self.lock:
                self.inflight = True
            try:
                raw = self.capture()
                if self.stop.is_set():
                    break
                obs = prepare_observation(raw, self.prompt, self.tools)
                t_req = time.perf_counter()
                fields, ctx = self.build_prefix(t_req)
                obs.update(fields)
                t1 = time.perf_counter()
                actions = validate_action_chunk(self.client.infer(obs))
                latency = time.perf_counter() - t1
                installed = self.install(actions, time.perf_counter(), ctx)
                if installed:
                    elapsed = time.perf_counter() - t_req
                    nxt = self.record_prefix_latency(elapsed) if ctx is not None else self.estimate_prefix_steps()
                    self.infer_s.append(latency)
                    self._log({"ev": "infer", "latency_s": round(latency, 4), "request_elapsed_s": round(elapsed, 4), "next_prefix_steps": nxt})
            except ConnectionRefusedError as e:
                self.infer_errors += 1
                now = time.monotonic()
                if now - self._last_refused_warn >= 5.0:
                    log.warning("VLA：模型服务 %s 无法连接（%s），重试中", self.client.uri, e)
                    self._last_refused_warn = now
                self.stop.wait(1.0)
            except Exception as e:  # noqa: BLE001 - 与上游相同：记录后重试，持续失败由结束判定（stalled）结束
                self.infer_errors += 1
                log.warning("VLA 推理失败：%s: %s", type(e).__name__, e)
                self._log({"ev": "infer_error", "error": f"{type(e).__name__}: {e}"[:300]})
                self.stop.wait(0.5)
            finally:
                with self.lock:
                    self.inflight = False

    # ---- 下发 ----
    def sample(self, now: float):
        with self.lock:
            active = self.active
        if active is None:
            return None, None, None, None
        return active.sample(now), active.version, active.progress_index(now), len(active.actions)

    def send(self, action: np.ndarray) -> None:
        targets = {}
        for a in ARMS:
            w = float(np.clip(action[GRIPPER_INDEX[a]], self.p.gripper_min_width, self.p.gripper_max_width))
            self.last_width[a] = w
            last = self.last_sent_width[a]
            if last is not None and abs(w - last) < self.p.gripper_command_threshold:
                w = last                                   # 变化小于阈值：保持上次的目标（robot_utils 不重复下发相同的夹爪目标）
            else:
                self.last_sent_width[a] = w
            openness = min(1.0, max(0.0, w / self.gmax_dev[a]))
            targets[a] = np.append(np.asarray(action[JOINT_SLICE[a]], dtype=float), openness)
        self.svc.robot.move_js(left=targets["left"], right=targets["right"], check_limits=False, speed=self.speed)

    def track_grasps(self, action, now: Optional[float] = None) -> None:
        """按指令的夹爪宽度记录各臂的合拢与张开（滞回：低于结束判定的 close_w 为合拢，不小于 open_w 为张开），合拢中按宽度是否继续减小
        更新记录的关节角（见模块说明“夹持记录”）。now：开始后的秒数（缺省取当前时间）。"""
        p = self.det.p
        now = time.monotonic() - self.t0 if now is None else float(now)
        for a in ARMS:
            w = float(action[GRIPPER_INDEX[a]])
            q = [round(float(x), 5) for x in action[JOINT_SLICE[a]]]
            st = self._settle[a]
            if not self._closed[a] and w < p.close_w:
                self._closed[a] = True
                self.grasps[a] = {"q": q, "t": round(now, 2)}
                self._settle[a] = {"t0": now, "t_dec": now, "w": w}
            elif self._closed[a] and w >= p.open_w:
                self._closed[a], self.grasps[a], self._settle[a] = False, None, None
            elif st is not None:
                if w < st["w"] - GRASP_DEC_W:
                    self.grasps[a] = {"q": q, "t": round(now, 2)}
                    st.update(t_dec=now, w=w)
                if now - st["t_dec"] > GRASP_SETTLE_S or now - st["t0"] > GRASP_SETTLE_MAX_S:
                    self._settle[a] = None

    def monitor(self) -> None:
        now = time.monotonic() - self.t0
        cmd = self.previous_command
        p = self.det.p
        if cmd is None:
            if now >= NO_ACTION_S:
                self.conclude("stalled", f"开始后 {NO_ACTION_S:.0f} s 内没有收到动作（模型服务无响应或推理失败，见日志）")
            elif now >= p.timeout_s:
                self.conclude("timeout", f"超过 {p.timeout_s:.0f} s")
            return
        r = self.det.update(now, cmd)
        if r is not None:
            why = {"done": f"夹爪张开且静止 {p.hold_s:g} s", "stalled": f"指令 {p.stall_s:g} s 不变、未满足 done",
                   "timeout": f"超过 {p.timeout_s:.0f} s"}[r]
            self.conclude(r, why)

    def control_loop(self) -> None:
        while not self.stop.is_set():
            t = time.perf_counter()
            if self.svc.stop_event.is_set():
                self.conclude("aborted", "rb_server 正在退出")
                break
            action, version, step_i, n = self.sample(t)
            if action is None:
                self.monitor()
                self.stop.wait(min(self.dt, 0.05))
                continue
            action = validate_action(action)
            anchor = self.previous_command if self.previous_command is not None else action
            action = clip_action_delta(action, anchor, self.p.max_action_delta)
            send_ms = None
            if self.dry_run:
                if any(getattr(self.svc.arm(a), "is_emergency_stopped", False) for a in ARMS):
                    self.conclude("estopped", "dry-run 中触发急停（网页或 estop 指令）")      # dry-run 不下发，由急停标志判断
                    break
            else:
                t_s = time.perf_counter()
                try:
                    self.send(action)
                except Exception as e:  # noqa: BLE001
                    msg = f"{type(e).__name__}: {e}"[:300]
                    if _is_estop(e):
                        self.conclude("estopped", "VLA 运行中触发急停（网页或 estop 指令），已停止下发", error=msg)
                    else:
                        self.conclude("error", f"动作下发失败：{msg}", error=msg)
                    break
                send_ms = (time.perf_counter() - t_s) * 1000.0
                self.send_ms.append(send_ms)
            self.previous_command = action
            self.track_grasps(action)
            self.monitor()
            elapsed = time.perf_counter() - t
            self.cycle_ms.append(elapsed * 1000.0)
            self._log({"ev": "step", "version": version, "i": step_i, "n": n, "send_ms": None if send_ms is None else round(send_ms, 3),
                       "cycle_ms": round(elapsed * 1000.0, 3), "a": np.round(action.astype(float), 5).tolist()})
            self.stop.wait(max(0.0, self.dt - elapsed))

    def timing(self) -> dict:
        def stats(v):
            if not v:
                return None
            a = np.asarray(v, float)
            return {"n": int(a.size), "p50": round(float(np.percentile(a, 50)), 3), "p99": round(float(np.percentile(a, 99)), 3),
                    "max": round(float(a.max()), 3)}
        return {"cycle_ms": stats(self.cycle_ms), "send_ms": stats(self.send_ms), "infer_s": stats(self.infer_s),
                "overruns": int(sum(1 for c in self.cycle_ms if c > self.dt * 1000.0)), "budget_ms": round(self.dt * 1000.0, 3),
                "infer_errors": self.infer_errors}


class ObservationLoop:
    """VLA 运行期间按周期发布观测（vla/observation.py 的 ObservationPublisher），供调度器的 VLA 监测读取。

    实现选择（2026-12-01 移植 new_4090 副本 run_vla.py 的 observation_loop）：独立线程，每次 runner.capture()（与推理线程相同的读取：
    robot_utils 缓存的关节与夹爪反馈、各相机最新一帧，都只在锁内取引用，不等待新帧）→ JPEG 编码与原子替换（OpenCV 的颜色转换与
    编码期间释放 GIL）→ 等待 period_s 后再采集（发布耗时不挤占等待，占空比不超过 发布耗时 /（发布耗时 + period_s））。
    下发循环中不增加任何操作。不复用推理线程的观测：推理只在动作块剩余步数不超过 trigger_remaining_steps 时采集（间隔取决于动作块
    长度，约 1 s），达不到 0.2 s 的周期，且推理线程中增加编码会推迟动作块的请求。发布失败只记日志，不影响 VLA 的执行与结束判定。
    publisher 为 None 时不发布，只在每次采集后调用 on_frame（任务记录的帧）；on_frame 的异常只记日志，不计入发布失败。"""

    def __init__(self, runner: "VlaRunner", publisher, period_s: float = OBSERVE_PERIOD_S,
                 on_frame: Optional[Callable[[dict, float], None]] = None):
        if not period_s > 0:
            raise ValueError(f"观测发布周期须大于 0，收到 {period_s}")
        self.runner, self.pub, self.period, self.on_frame = runner, publisher, float(period_s), on_frame
        # 模型输入名 → 发布格式（上游 capture_observation）的键；不发布时不加载 observation.py
        self.keys = {name: observation().CAMERAS[cam] for name, cam in CAMERAS} if publisher is not None else {}
        self.published = 0
        self.errors = 0
        self.frame_errors = 0
        self.publish_ms: list = []
        self._th = threading.Thread(target=self._run, name="vla-observe", daemon=True)

    def start(self) -> None:
        self._th.start()

    def join(self, timeout: Optional[float] = None) -> None:
        self._th.join(timeout)

    def _run(self) -> None:
        r = self.runner
        while not r.stop.is_set():
            t = time.perf_counter()
            raw = None
            try:
                raw = r.capture()
                elapsed = time.monotonic() - r.t0
                if self.pub is not None:
                    obs = {key: raw["images"][name] for name, key in self.keys.items()}
                    obs["observation.state"] = raw["state"]
                    self.pub.publish(obs, elapsed, r.inference_count, r.det.started)
                    ms = (time.perf_counter() - t) * 1000.0
                    self.published += 1
                    self.publish_ms.append(ms)
                    r._log({"ev": "observe", "seq": self.pub.seq, "ms": round(ms, 2)})
            except Exception as e:  # noqa: BLE001 - 观测发布失败只影响 Agent 监测
                self.errors += 1
                if self.errors == 1 or self.errors % 50 == 0:
                    log.warning("VLA 观测发布失败（第 %d 次，不影响 VLA 执行）：%s: %s", self.errors, type(e).__name__, e)
            if raw is not None and self.on_frame is not None:
                try:
                    self.on_frame(raw, elapsed)
                except Exception as e:  # noqa: BLE001 - 任务记录失败不影响 VLA 执行
                    self.frame_errors += 1
                    if self.frame_errors == 1 or self.frame_errors % 50 == 0:
                        log.warning("VLA 帧记录失败（第 %d 次，不影响 VLA 执行）：%s: %s", self.frame_errors, type(e).__name__, e)
            r.stop.wait(self.period)

    def summary(self) -> dict:
        a = np.asarray(self.publish_ms, float)
        return {"published": self.published, "errors": self.errors, "frame_errors": self.frame_errors,
                "publish_ms": None if not a.size else {"p50": round(float(np.percentile(a, 50)), 2), "max": round(float(a.max()), 2)}}


def _joints14(svc) -> np.ndarray:
    return np.concatenate([np.asarray(svc.arm(a).get_state().joints[:7], float) for a in ARMS])


GRASP_SETTLE_S = 0.3        # 夹持记录：合拢中宽度指令在该时长内不再减小即视为合拢完成，固定记录 s
GRASP_SETTLE_MAX_S = 2.0    # 夹持记录：越过 close_w 之后最多更新该时长 s（此后指令宽度的微小减小不改写记录）
GRASP_DEC_W = 0.0005        # 夹持记录：宽度指令比上次记录时小于该值 m 以上才算继续合拢


def run(svc, cfg: dict, prompt: str, timeout_s: float, dry_run: bool = False, step_log_path: Optional[Path] = None,
        client: Optional[ModelClient] = None, observation_dir: Optional[Path] = None, observation_archive_dir: Optional[Path] = None,
        observation_period_s: float = OBSERVE_PERIOD_S, on_frame: Optional[Callable[[dict, float], None]] = None) -> dict:
    """执行一次 VLA 任务并返回结果（格式见模块说明）。两臂须已在 VLA home（各关节相差不超过 llm_grasp_home_tol）。
    dry_run：采集观测、推理并按时间表生成指令，但不下发（结束判定照常按指令进行）。
    observation_dir：给出时在开始下发后按 observation_period_s 发布观测（ObservationLoop），observation_archive_dir 另存全部图像；
    None（缺省）时不发布。没有开始下发（model_unreachable / not_at_home）时不发布。
    on_frame(raw, elapsed_s)：给出时每次采集（同一周期、同一线程，不论是否发布观测）后调用，raw 为 capture() 的返回值
    （{"state": 16 维, "images": {模型输入名: RGB}}），elapsed_s 为开始执行后的秒数；vla.py 据此把头部图像与状态记入任务记录。
    运行期间 svc.vla_runner 为本次的 VlaRunner（rb_server 的 vla_stop 经它结束执行），返回前复位为 None。"""
    p = ExecParams.from_cfg(cfg)
    det_params = done_params(cfg, timeout_s)
    out: dict[str, Any] = {"result": None, "reason": None, "seconds": None, "chunks": 0, "started": False, "t_started": None,
                           "prompt": prompt, "dry_run": bool(dry_run), "error": None, "detector": {k: v for k, v in vars(det_params).items()},
                           "observation": None}
    t_wall = time.time()

    def finish(outcome: str) -> dict:
        out["result"] = out["result"] or outcome
        out["seconds"] = round(time.time() - t_wall, 2)
        log.info("VLA 结束：%s（%s），用时 %.1f s", out["result"], out["reason"], out["seconds"])
        return out

    if client is None:
        client = ModelClient(p.host, p.port)
        if not model_reachable(p.host, p.port):
            out["reason"] = f"模型服务 ws://{p.host}:{p.port} 无法连接（先运行 vla/start_model.sh）"
            return finish("model_unreachable")
    q0 = _joints14(svc)
    out["joints_start"] = q0
    home = home16(cfg)[JOINTS14]
    dev = float(np.max(np.abs(q0 - home)))
    if dev > p.home_tol:
        out["reason"] = f"起始关节与 VLA home 最大相差 {dev:.3f} rad（上限 {p.home_tol:g}）：两臂不在 VLA home，未下发动作"
        return finish("not_at_home")
    tools = image_tools(p.openpi_root)
    fo = open(step_log_path, "w", encoding="utf-8") if step_log_path is not None else None
    runner = VlaRunner(svc, p, prompt, done_detect().DoneDetector(det_params), dry_run, client, tools, step_log=fo)
    saved_force = {}
    if not dry_run:
        for a in ARMS:                                     # VLA 期间的夹持力（与上游相同），结束后恢复
            be = svc.arm(a).backend
            if hasattr(be, "gripper_force_n"):
                saved_force[a] = be.gripper_force_n
                be.gripper_force_n = p.gripper_force
    obs_loop = None
    if observation_dir is not None:
        out["observation"] = {"dir": str(observation_dir), "archive_dir": None if observation_archive_dir is None else str(observation_archive_dir),
                              "period_s": float(observation_period_s), "published": 0, "errors": 0, "publish_ms": None, "error": None}
        try:
            pub = observation().ObservationPublisher(Path(observation_dir), prompt, observation_archive_dir)
            obs_loop = ObservationLoop(runner, pub, observation_period_s, on_frame=on_frame)
        except Exception as e:  # noqa: BLE001 - 观测发布只供 Agent 监测：无法启用时照常执行 VLA
            out["observation"]["error"] = f"{type(e).__name__}: {e}"[:300]
            log.warning("VLA 观测发布无法启用（照常执行 VLA）：%s", out["observation"]["error"])
    if obs_loop is None and on_frame is not None:      # 不发布观测（或发布无法启用）时只采集并记录帧，周期同观测发布
        obs_loop = ObservationLoop(runner, None, observation_period_s, on_frame=on_frame)
    log.info("开始 VLA：prompt=%r，dry_run=%s，时间上限 %.0f s，%g Hz，模型服务 %s，观测发布 %s", prompt, dry_run, det_params.timeout_s, p.fps,
             client.uri, observation_dir if obs_loop is not None and obs_loop.pub is not None else "关闭")
    runner.observation_run = None if observation_dir is None else Path(observation_dir).name
    svc.vla_runner = runner
    th = threading.Thread(target=runner.inference_loop, name="vla-infer", daemon=True)
    th.start()
    if obs_loop is not None:
        obs_loop.start()
    try:
        runner.control_loop()
    except Exception as e:  # noqa: BLE001
        log.exception("VLA 下发循环出错")
        runner.conclude("error", f"下发循环出错：{type(e).__name__}: {e}"[:300], error=f"{type(e).__name__}: {e}"[:500])
    finally:
        runner.stop.set()
        svc.vla_runner = None
        th.join(timeout=2.0)          # 推理线程若仍在等待模型服务的响应，返回后 install 见到 stop 即丢弃结果并退出（daemon 线程）
        for a, f in saved_force.items():
            svc.arm(a).backend.gripper_force_n = f
        if runner.previous_command is not None:
            out["last_command"] = np.asarray(runner.previous_command, float)
        try:
            out["joints_end"] = _joints14(svc)
            out["grippers_end"] = [float(svc.arm(a).backend.read_gripper_width()[0]) for a in ARMS]
        except Exception as e:  # noqa: BLE001
            log.warning("VLA：读取结束时的关节与夹爪失败：%s", e)
        out["timing"] = runner.timing()
        out["grasps"] = {a: runner.grasps[a] for a in ARMS}
        if obs_loop is not None:      # 发布线程见到 stop 即退出，只等待进行中的一次发布；须在关闭步骤日志之前
            obs_loop.join(timeout=2.0)
        if obs_loop is not None and obs_loop.pub is not None:
            out["observation"].update(obs_loop.summary())
            try:                      # 结束判定写入 latest.json 的 runtime_event（发布线程已停止，之后不再改写）
                obs_loop.pub.event(runner.outcome or "error", runner.reason or "")
            except Exception as e:  # noqa: BLE001
                log.warning("VLA 观测：写入结束事件失败：%s", e)
        if fo is not None:
            fo.close()
    out["chunks"], out["started"], out["t_started"] = runner.inference_count, runner.det.started, runner.det.t_started
    out["reason"], out["error"], out["takeover"] = runner.reason, runner.error, runner.takeover
    return finish(runner.outcome or "error")


def to_json(out: dict) -> str:
    return json.dumps(out, ensure_ascii=False, indent=1, default=lambda x: np.asarray(x).tolist())
