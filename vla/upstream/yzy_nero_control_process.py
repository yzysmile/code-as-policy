#!/usr/bin/env python3
"""Async real Nero control process for OpenPI websocket inference.

This version decouples policy inference from robot action sending:
- the control loop samples and sends the active action trajectory at --fps;
- the inference loop refreshes the next action chunk in the background;
- optional action-prefix fields are sent to the model service for chunk updates.

Action layout is always 16D:
[left 7 joints, left gripper, right 7 joints, right gripper].
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import math
import os
import pathlib
import select
import socket
import struct
import sys
import termios
import threading
import time
import tty
import ast
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


THIS_DIR = pathlib.Path(__file__).resolve().parent
from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config


from yzy_websocket_interface import WebSocketInterface


ACTION_DIM = 16
JOINTS_PER_ARM = 7
TOTAL_JOINT_DIM = 14
LEFT_JOINT_SLICE = slice(0, 7)
LEFT_GRIPPER_INDEX = 7
RIGHT_JOINT_SLICE = slice(8, 15)
RIGHT_GRIPPER_INDEX = 15
IMAGE_SIZE = 224
DEFAULT_ACTION_PREFIX_STEPS = 6
DEFAULT_CONFIG_PATH = THIS_DIR / "async_inference_config.yml"
logger = logging.getLogger("AsyncNeroControl")

# Nero firmware v1.12 uses these joint-control frames for leader-to-follower
# linkage. 0x501..0x507 are kept for compatibility with older Nero firmware.
NERO_LEADER_CAN_IDS = frozenset({0x155, 0x156, 0x157, 0x170, *range(0x501, 0x508)})


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if not value:
        return ""
    if value.startswith("[") and value.endswith("]"):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"Invalid inline list value: {value!r}") from exc
    if value.startswith(("'", '"')) and value.endswith(("'", '"')):
        return value[1:-1]
    lowered = value.lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"null", "none"}:
        return None
    try:
        if any(ch in value for ch in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def load_simple_yaml(path: pathlib.Path) -> dict[str, Any]:
    """Load a small flat YAML file without adding a runtime dependency."""
    if not path.exists():
        return {}
    config: dict[str, Any] = {}
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Invalid config line {lineno} in {path}: {raw_line!r}")
        key, value = line.split(":", 1)
        key = key.strip().replace("-", "_")
        value = value.split(" #", 1)[0].strip()
        config[key] = _parse_scalar(value)
    return config


def _arg_default(config: dict[str, Any], name: str, fallback: Any) -> Any:
    return config.get(name.replace("-", "_"), fallback)


def _parse_float_list(value: Any, name: str, expected_len: int) -> list[float]:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    values = [float(item) for item in value]
    if len(values) != expected_len:
        raise ValueError(f"{name} must have {expected_len} values, got {len(values)}")
    return values


def _parse_optional_float_list(value: Any, name: str, expected_len: int) -> list[float] | None:
    if value is None or (isinstance(value, str) and value.strip().lower() in {"none", "null", ""}):
        return None
    return _parse_float_list(value, name, expected_len)


def pack_dual_action(
    left_joints: Any,
    left_gripper: float,
    right_joints: Any,
    right_gripper: float,
) -> np.ndarray:
    action = np.empty(ACTION_DIM, dtype=np.float32)
    action[LEFT_JOINT_SLICE] = np.asarray(left_joints, dtype=np.float32).reshape(JOINTS_PER_ARM)
    action[LEFT_GRIPPER_INDEX] = float(left_gripper)
    action[RIGHT_JOINT_SLICE] = np.asarray(right_joints, dtype=np.float32).reshape(JOINTS_PER_ARM)
    action[RIGHT_GRIPPER_INDEX] = float(right_gripper)
    return action


def _config_path_from_argv() -> pathlib.Path:
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--config" and i + 2 <= len(sys.argv[1:]):
            return pathlib.Path(sys.argv[i + 2])
        if arg.startswith("--config="):
            return pathlib.Path(arg.split("=", 1)[1])
    return DEFAULT_CONFIG_PATH


def _openpi_root_from_config(path: pathlib.Path) -> pathlib.Path:
    config = load_simple_yaml(path)
    default_root = "/mnt/data/yuzhenyang/pi0_adapt_cobot_magic/roban/model/openpi"
    return pathlib.Path(os.environ.get("OPENPI_ROOT", str(_arg_default(config, "openpi_root", default_root))))


def _robot_collect_root_from_config(path: pathlib.Path) -> pathlib.Path:
    config = load_simple_yaml(path)
    default_root = "/home/roban/yp_ws/src/robot-collect"
    return pathlib.Path(
        os.environ.get(
            "ROBOT_COLLECT_ROOT",
            str(_arg_default(config, "robot_collect_root", default_root)),
        )
    )


_BOOTSTRAP_CONFIG_PATH = _config_path_from_argv()
OPENPI_ROOT = _openpi_root_from_config(_BOOTSTRAP_CONFIG_PATH)
ROBOT_COLLECT_ROOT = _robot_collect_root_from_config(_BOOTSTRAP_CONFIG_PATH)
for import_root in (OPENPI_ROOT / "src", OPENPI_ROOT / "packages" / "openpi-client" / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))
robot_hal_src = ROBOT_COLLECT_ROOT / "packages" / "robot-hal" / "src"
if str(robot_hal_src) not in sys.path:
    sys.path.insert(0, str(robot_hal_src))

from openpi_client import image_tools


@dataclass
class PrefixContext:
    actions: np.ndarray
    start_index: int
    end_index: int
    start_time: float
    steps: int


@dataclass(frozen=True)
class SideSendTiming:
    """Host-side timings for one arm thread; not physical motion durations."""

    arm_started_at: float
    arm_ms: float
    gripper_ms: float
    gripper_sent: bool
    total_ms: float


@dataclass(frozen=True)
class RobotSendTiming:
    """Combined host-side timings for one dual-arm action send."""

    parallel_enabled: bool
    left_arm_start_offset_ms: float
    right_arm_start_offset_ms: float
    right_minus_left_arm_start_ms: float
    left_arm_ms: float
    right_arm_ms: float
    left_gripper_ms: float
    right_gripper_ms: float
    left_gripper_sent: bool
    right_gripper_sent: bool
    left_side_total_ms: float
    right_side_total_ms: float
    total_ms: float


class NeroLeaderArmGuard:
    """Fail closed when a Nero leader arm (or another controller) is active."""

    def __init__(
        self,
        channels: list[str],
        enabled: bool = True,
        startup_window_sec: float = 0.6,
        own_send_grace_sec: float = 0.015,
    ) -> None:
        self.channels = list(dict.fromkeys(str(channel) for channel in channels))
        self.enabled = bool(enabled)
        self.startup_window_sec = max(0.1, float(startup_window_sec))
        self.own_send_grace_sec = max(0.0, float(own_send_grace_sec))
        self._sockets: dict[socket.socket, str] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._own_send_depth = 0
        self._ignore_until = 0.0
        self._unsafe_reason: str | None = None

    def _open_sockets(self) -> None:
        try:
            for channel in self.channels:
                can_socket = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
                can_socket.bind((channel,))
                can_socket.setblocking(False)
                self._sockets[can_socket] = channel
        except Exception:
            self.stop()
            raise

    @staticmethod
    def _read_can_id(can_socket: socket.socket) -> int | None:
        try:
            frame = can_socket.recv(16)
        except BlockingIOError:
            return None
        if len(frame) < 4:
            return None
        return struct.unpack_from("=I", frame)[0] & 0x1FFFFFFF

    def _mark_unsafe(self, channel: str, can_id: int) -> None:
        with self._lock:
            if self._unsafe_reason is None:
                self._unsafe_reason = (
                    f"detected Nero leader/another controller frame 0x{can_id:03X} "
                    f"on {channel}"
                )
                logger.critical(
                    "ROBOT ACTION BLOCKED: %s. Power off/disconnect both leader arms "
                    "before inference.",
                    self._unsafe_reason,
                )

    def _consume_ready(self, ready: list[socket.socket], startup: bool) -> None:
        for can_socket in ready:
            can_id = self._read_can_id(can_socket)
            if can_id not in NERO_LEADER_CAN_IDS:
                continue
            if startup:
                self._mark_unsafe(self._sockets[can_socket], can_id)
                continue
            now = time.monotonic()
            with self._lock:
                ignore = self._own_send_depth > 0 or now <= self._ignore_until
            if not ignore:
                self._mark_unsafe(self._sockets[can_socket], can_id)

    def start_and_check(self) -> None:
        if not self.enabled:
            logger.warning("Nero leader-arm CAN safety guard is DISABLED.")
            return
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._open_sockets()
        logger.info(
            "Checking for leader-arm traffic on %s for %.2fs...",
            ", ".join(self.channels),
            self.startup_window_sec,
        )
        deadline = time.monotonic() + self.startup_window_sec
        while time.monotonic() < deadline:
            timeout = min(0.05, max(0.0, deadline - time.monotonic()))
            ready, _, _ = select.select(list(self._sockets), [], [], timeout)
            self._consume_ready(ready, startup=True)
        self.assert_safe()
        self._thread = threading.Thread(
            target=self._monitor_loop,
            name="nero-leader-arm-guard",
            daemon=True,
        )
        self._thread.start()
        logger.info("Leader-arm safety check passed: only follower feedback detected.")

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                ready, _, _ = select.select(list(self._sockets), [], [], 0.05)
                self._consume_ready(ready, startup=False)
            except (OSError, ValueError):
                if not self._stop_event.is_set():
                    logger.exception("Nero leader-arm CAN guard stopped unexpectedly")
                    with self._lock:
                        self._unsafe_reason = "leader-arm CAN safety monitor failed"
                return

    def assert_safe(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            reason = self._unsafe_reason
        if reason is not None:
            raise RuntimeError(
                f"Unsafe to control follower arms: {reason}. "
                "Power off/disconnect both leader arms, then restart this process."
            )

    def begin_own_send(self) -> None:
        self.assert_safe()
        if not self.enabled:
            return
        with self._lock:
            self._own_send_depth += 1

    def end_own_send(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._own_send_depth = max(0, self._own_send_depth - 1)
            if self._own_send_depth == 0:
                self._ignore_until = time.monotonic() + self.own_send_grace_sec

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._thread = None
        for can_socket in list(self._sockets):
            try:
                can_socket.close()
            except OSError:
                pass
        self._sockets.clear()


@dataclass
class TimedTrajectory:
    actions: np.ndarray
    start_time: float
    dt: float
    version: int

    @property
    def end_time(self) -> float:
        return self.start_time + max(len(self.actions) - 1, 0) * self.dt

    def progress_index(self, now: float) -> int:
        if len(self.actions) == 0:
            return 0
        return int(np.clip(np.floor((now - self.start_time) / self.dt), 0, len(self.actions) - 1))

    def remaining_steps(self, now: float) -> int:
        return max(0, len(self.actions) - self.progress_index(now) - 1)

    def sample(self, now: float) -> np.ndarray | None:
        if len(self.actions) == 0:
            return None
        return self.actions[self.progress_index(now)].astype(np.float32)

    def prefix_context_from(self, now: float, steps: int) -> PrefixContext | None:
        if steps <= 0 or len(self.actions) == 0:
            return None
        start = self.progress_index(now)
        end = min(start + steps, len(self.actions))
        prefix = self.actions[start:end, :ACTION_DIM]
        if len(prefix) == 0:
            return None
        if len(prefix) < steps:
            pad = np.repeat(prefix[-1:, :], steps - len(prefix), axis=0)
            prefix = np.concatenate([prefix, pad], axis=0)
        return PrefixContext(
            actions=prefix.astype(np.float32),
            start_index=start,
            end_index=end,
            start_time=self.start_time + start * self.dt,
            steps=len(prefix),
        )


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG_PATH)
    config_args, remaining = bootstrap.parse_known_args()
    config = load_simple_yaml(config_args.config)

    parser = argparse.ArgumentParser(
        description="Run async OpenPI dual-Nero 16D policy on two real Nero arms.",
        parents=[bootstrap],
    )
    parser.add_argument("--host", default=_arg_default(config, "host", "localhost"))
    parser.add_argument("--port", type=int, default=_arg_default(config, "port", 8765))
    parser.add_argument("--prompt", default=_arg_default(config, "prompt", "Put the bowls and plates on the table onto the shelf."))
    parser.add_argument("--fps", type=float, default=_arg_default(config, "fps", 30.0), help="Action send frequency.")
    parser.add_argument(
        "--inference-check-hz",
        type=float,
        default=_arg_default(config, "inference_check_hz", 20.0),
        help="How often to check whether to refresh actions.",
    )
    parser.add_argument(
        "--trigger-remaining-steps",
        type=int,
        default=_arg_default(config, "trigger_remaining_steps", 12),
        help="Refresh when active chunk has this many steps left.",
    )
    parser.add_argument(
        "--action-prefix-steps",
        "--rtc-overlap-steps",
        dest="action_prefix_steps",
        type=int,
        default=_arg_default(
            config,
            "action_prefix_steps",
            _arg_default(config, "rtc_overlap_steps", DEFAULT_ACTION_PREFIX_STEPS),
        ),
        help="Maximum action-prefix steps sent to the model.",
    )
    parser.add_argument(
        "--num-chunks",
        type=int,
        default=_arg_default(config, "num_chunks", None),
        help="Optional inference chunk limit. Default: run forever.",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "dry_run", False),
        help="Infer and print actions without sending to robot.",
    )
    parser.add_argument(
        "--max-action-delta",
        type=float,
        default=_arg_default(config, "max_action_delta", None),
        help="Optional per-step clipping around current/previous command. Disabled by default.",
    )
    parser.add_argument(
        "--left-nero-can-channel",
        default=_arg_default(config, "left_nero_can_channel", "can_left"),
        help="CAN channel used by the left Nero arm.",
    )
    parser.add_argument(
        "--right-nero-can-channel",
        default=_arg_default(config, "right_nero_can_channel", "can_right"),
        help="CAN channel used by the right Nero arm.",
    )
    parser.add_argument(
        "--leader-arm-guard-enabled",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "leader_arm_guard_enabled", True),
        help="Block follower control while a Nero leader arm/other CAN controller is active.",
    )
    parser.add_argument(
        "--leader-arm-detect-window-sec",
        type=float,
        default=_arg_default(config, "leader_arm_detect_window_sec", 0.6),
        help="Passive CAN observation time used to detect leader arms before robot connection.",
    )
    parser.add_argument(
        "--leader-arm-own-send-grace-sec",
        type=float,
        default=_arg_default(config, "leader_arm_own_send_grace_sec", 0.015),
        help="Ignore this much delayed SocketCAN loopback after this process sends an action.",
    )
    parser.add_argument(
        "--parallel-action-threads-enabled",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "parallel_action_threads_enabled", True),
        help=(
            "Use dedicated left/right action threads. Disable to restore sequential "
            "left-arm, right-arm, left-gripper, right-gripper sending."
        ),
    )
    parser.add_argument(
        "--nero-motion-api",
        choices=("move_j", "move_js"),
        default=_arg_default(config, "nero_motion_api", "move_j"),
        help="pyAgxArm Nero API used to send 7 joint targets.",
    )
    parser.add_argument(
        "--nero-enable-timeout",
        type=float,
        default=_arg_default(config, "nero_enable_timeout", 5.0),
        help="Seconds to wait for Nero enable() during startup.",
    )
    parser.add_argument(
        "--nero-speed-percent",
        type=int,
        default=_arg_default(config, "nero_speed_percent", 100),
        help="Nero speed percentage for move_j-style position control.",
    )
    parser.add_argument(
        "--camera-enabled",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "camera_enabled", True),
        help="Connect the top, left-wrist and right-wrist UVC cameras.",
    )
    parser.add_argument(
        "--camera-backend",
        choices=("norixvision", "opencv"),
        default=_arg_default(config, "camera_backend", "opencv"),
        help="Camera acquisition backend. norixvision uses robot-hal latest-frame threads.",
    )
    parser.add_argument(
        "--camera-pixel-format",
        choices=("mjpg", "yuyv"),
        default=_arg_default(config, "camera_pixel_format", "mjpg"),
        help="Requested Nori/OpenCV UVC pixel format.",
    )
    parser.add_argument(
        "--camera-frame-timeout-sec",
        type=float,
        default=_arg_default(config, "camera_frame_timeout_sec", 1.0),
        help="Maximum age of a cached camera frame before observation capture fails.",
    )
    parser.add_argument(
        "--nori-library-path",
        default=_arg_default(config, "nori_library_path", None),
        help="Optional libNori_Xvision_Std.so path override.",
    )
    parser.add_argument(
        "--top-camera-serial",
        default=_arg_default(config, "top_camera_serial", None),
        help="Nori serial number for observation.images.top.",
    )
    parser.add_argument(
        "--left-wrist-camera-serial",
        default=_arg_default(config, "left_wrist_camera_serial", None),
        help="Nori serial number for observation.images.left_wrist.",
    )
    parser.add_argument(
        "--right-wrist-camera-serial",
        default=_arg_default(config, "right_wrist_camera_serial", None),
        help="Nori serial number for observation.images.right_wrist.",
    )
    parser.add_argument(
        "--top-camera-device",
        type=str,
        default=_arg_default(config, "top_camera_device", "/dev/video0"),
        help="V4L2 device for observation.images.top.",
    )
    parser.add_argument(
        "--left-wrist-camera-device",
        type=str,
        default=_arg_default(config, "left_wrist_camera_device", "/dev/video2"),
        help="V4L2 device for observation.images.left_wrist.",
    )
    parser.add_argument(
        "--right-wrist-camera-device",
        type=str,
        default=_arg_default(config, "right_wrist_camera_device", "/dev/video4"),
        help="V4L2 device for observation.images.right_wrist.",
    )
    parser.add_argument("--camera-fps", type=int, default=_arg_default(config, "camera_fps", 30))
    parser.add_argument("--camera-width", type=int, default=_arg_default(config, "camera_width", 640))
    parser.add_argument("--camera-height", type=int, default=_arg_default(config, "camera_height", 480))
    parser.add_argument(
        "--gripper-enabled",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "gripper_enabled", True),
        help="Initialize and control both AGX grippers (action dims 7 and 15).",
    )
    parser.add_argument(
        "--gripper-min-width",
        type=float,
        default=_arg_default(config, "gripper_min_width", 0.0),
        help="Minimum AGX gripper target width in meters.",
    )
    parser.add_argument(
        "--gripper-max-width",
        type=float,
        default=_arg_default(config, "gripper_max_width", 0.07),
        help="Maximum AGX gripper target width in meters.",
    )
    parser.add_argument(
        "--gripper-force",
        type=float,
        default=_arg_default(config, "gripper_force", 1.0),
        help="AGX gripper target force in newtons.",
    )
    parser.add_argument(
        "--gripper-command-threshold",
        type=float,
        default=_arg_default(config, "gripper_command_threshold", 0.001),
        help="Only send a gripper command when target width changes by at least this many meters.",
    )
    parser.add_argument(
        "--left-home-joint-positions",
        type=lambda value: _parse_optional_float_list(value, "left_home_joint_positions", JOINTS_PER_ARM),
        default=_parse_optional_float_list(
            _arg_default(config, "left_home_joint_positions", None),
            "left_home_joint_positions",
            JOINTS_PER_ARM,
        ),
        help="Optional 7D left-arm target used by keyboard reset/home.",
    )
    parser.add_argument(
        "--right-home-joint-positions",
        type=lambda value: _parse_optional_float_list(value, "right_home_joint_positions", JOINTS_PER_ARM),
        default=_parse_optional_float_list(
            _arg_default(config, "right_home_joint_positions", None),
            "right_home_joint_positions",
            JOINTS_PER_ARM,
        ),
        help="Optional 7D right-arm target used by keyboard reset/home.",
    )
    parser.add_argument(
        "--left-home-gripper-width",
        type=float,
        default=_arg_default(config, "left_home_gripper_width", None),
        help="Optional final left gripper width used by keyboard reset/home.",
    )
    parser.add_argument(
        "--right-home-gripper-width",
        type=float,
        default=_arg_default(config, "right_home_gripper_width", None),
        help="Optional final right gripper width used by keyboard reset/home.",
    )
    parser.add_argument(
        "--reset-open-gripper-width",
        type=float,
        default=_arg_default(config, "reset_open_gripper_width", None),
        help="Gripper width sent immediately when reset starts. None uses --gripper-max-width.",
    )
    parser.add_argument(
        "--home-duration-sec",
        type=float,
        default=_arg_default(config, "home_duration_sec", 3.0),
        help="Seconds used to smoothly interpolate from current pose to the home pose.",
    )
    parser.add_argument(
        "--auto-home-on-start",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "auto_home_on_start", False),
        help="Smoothly return both arms to configured homes after connection.",
    )
    parser.add_argument(
        "--home-state-wait-timeout-sec",
        type=float,
        default=_arg_default(config, "home_state_wait_timeout_sec", 5.0),
        help="Seconds to wait for Nero joint feedback before startup auto-home.",
    )
    parser.add_argument(
        "--home-state-wait-interval-sec",
        type=float,
        default=_arg_default(config, "home_state_wait_interval_sec", 0.05),
        help="Polling interval while waiting for Nero joint feedback before startup auto-home.",
    )
    parser.add_argument(
        "--start-prompt",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "start_prompt", True),
        help="Wait for Enter after connecting the robot before starting inference.",
    )
    parser.add_argument(
        "--debug-save-first-observation",
        action=argparse.BooleanOptionalAction,
        default=_arg_default(config, "debug_save_first_observation", False),
        help="Save the first prepared OpenPI observation images/state for camera alignment checks.",
    )
    parser.add_argument(
        "--debug-observation-dir",
        type=pathlib.Path,
        default=pathlib.Path(_arg_default(config, "debug_observation_dir", str(THIS_DIR / "debug_observations"))),
        help="Directory for --debug-save-first-observation outputs.",
    )
    args = parser.parse_args(remaining)
    args.config = config_args.config
    return args


@dataclass(frozen=True)
class CameraSnapshot:
    image: np.ndarray
    t_mono: float
    device_timestamp_s: float | None = None
    source_period_s: float | None = None


class OpenCVColorCamera:
    """Read a UVC camera through its stable V4L2 by-id device path."""

    backend = "opencv"

    def __init__(
        self,
        device: str,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        pixel_format: str = "mjpg",
    ):
        self.device = str(device)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.pixel_format = str(pixel_format)
        self.capture = None

    def connect(self) -> None:
        import cv2

        capture = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        fourcc = "MJPG" if self.pixel_format == "mjpg" else "YUYV"
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, self.fps)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Failed to open UVC camera {self.device}")
        actual_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if (actual_width, actual_height) != (self.width, self.height):
            capture.release()
            raise RuntimeError(
                f"UVC camera {self.device} negotiated {actual_width}x{actual_height}; "
                f"requested {self.width}x{self.height}"
            )
        if not math.isclose(actual_fps, float(self.fps), rel_tol=0.01, abs_tol=0.5):
            capture.release()
            raise RuntimeError(
                f"UVC camera {self.device} negotiated {actual_fps:.3f} FPS; requested {self.fps}"
            )
        self.capture = capture

    def read_latest(self) -> CameraSnapshot:
        if self.capture is None:
            raise RuntimeError(f"UVC camera {self.device} is not connected")
        started_at = time.perf_counter()
        ok, bgr = self.capture.read()
        if not ok or bgr is None:
            raise RuntimeError(f"UVC camera {self.device} returned no frame")
        import cv2

        t_mono = time.perf_counter()
        image = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return CameraSnapshot(
            image=image,
            t_mono=t_mono,
            source_period_s=t_mono - started_at,
        )

    def async_read(self) -> np.ndarray:
        return self.read_latest().image

    def disconnect(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None


class NoriColorCamera:
    """Use robot-hal's Nori SDK wrapper and return the latest background frame."""

    backend = "norixvision"

    def __init__(
        self,
        serial_number: str,
        width: int,
        height: int,
        fps: int,
        pixel_format: str,
        frame_timeout_s: float,
        library_path: str | None = None,
    ):
        if not serial_number:
            raise ValueError("Nori camera serial number must be configured")
        self.serial_number = str(serial_number)
        self.device = f"serial:{self.serial_number}"
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.pixel_format = str(pixel_format)
        self.frame_timeout_s = float(frame_timeout_s)
        self.library_path = library_path
        self.camera = None

    def connect(self) -> None:
        from robot_hal.devices.cameras.configs import NoriXvisionCameraConfig
        from robot_hal.devices.cameras.norixvision import NoriXvisionCamera

        config = NoriXvisionCameraConfig(
            serial_number=self.serial_number,
            pixel_format=self.pixel_format,
            fps=self.fps,
            width=self.width,
            height=self.height,
            color_mode="rgb",
            trigger_mode="none",
            library_path=self.library_path,
        )
        camera = NoriXvisionCamera(config)
        camera.connect()
        self.camera = camera
        connected_at = time.perf_counter()
        deadline = connected_at + self.frame_timeout_s
        try:
            while True:
                frame = camera.async_read_frame()
                if float(frame.t_mono) > connected_at:
                    break
                remaining_s = deadline - time.perf_counter()
                if remaining_s <= 0:
                    raise TimeoutError(
                        f"Nori camera {self.serial_number} did not produce a post-connect frame "
                        f"within {self.frame_timeout_s:.2f}s"
                    )
                time.sleep(min(0.01, remaining_s))
        except Exception:
            camera.disconnect()
            self.camera = None
            raise

        self.width = int(camera.width)
        self.height = int(camera.height)
        self.fps = int(camera.fps or self.fps)

    def read_latest(self) -> CameraSnapshot:
        if self.camera is None:
            raise RuntimeError(f"Nori camera {self.serial_number} is not connected")
        loop_error = self.camera.read_loop_error
        if loop_error is not None:
            raise RuntimeError(
                f"Nori camera {self.serial_number} background read failed: {loop_error!r}"
            )
        frame = self.camera.async_read_frame()
        now = time.perf_counter()
        age_s = now - float(frame.t_mono)
        if age_s > self.frame_timeout_s:
            raise RuntimeError(
                f"Nori camera {self.serial_number} latest frame age {age_s:.3f}s exceeds "
                f"{self.frame_timeout_s:.3f}s"
            )
        source_period = self.camera.logs.get("delta_timestamp_s")
        return CameraSnapshot(
            image=np.asarray(frame.image),
            t_mono=float(frame.t_mono),
            device_timestamp_s=(
                None if frame.device_timestamp_s is None else float(frame.device_timestamp_s)
            ),
            source_period_s=(None if source_period is None else float(source_period)),
        )

    def async_read(self) -> np.ndarray:
        return self.read_latest().image

    def disconnect(self) -> None:
        if self.camera is not None:
            try:
                if self.camera.is_connected:
                    self.camera.disconnect()
            finally:
                self.camera = None


class NeroRobotAdapter:
    """Expose the small robot API expected by this runtime on top of pyAgxArm."""

    def __init__(
        self,
        left_can_channel: str = "can_left",
        right_can_channel: str = "can_right",
        parallel_action_threads_enabled: bool = True,
        motion_api: str = "move_j",
        enable_timeout: float = 5.0,
        speed_percent: int = 100,
        camera_enabled: bool = True,
        camera_backend: str = "opencv",
        camera_pixel_format: str = "mjpg",
        camera_frame_timeout_sec: float = 1.0,
        nori_library_path: str | None = None,
        top_camera_serial: str | None = None,
        left_wrist_camera_serial: str | None = None,
        right_wrist_camera_serial: str | None = None,
        top_camera_device: str = "/dev/video0",
        left_wrist_camera_device: str = "/dev/video2",
        right_wrist_camera_device: str = "/dev/video4",
        camera_fps: int = 30,
        camera_width: int = 640,
        camera_height: int = 480,
        gripper_enabled: bool = True,
        gripper_min_width: float = 0.0,
        gripper_max_width: float = 0.07,
        gripper_force: float = 1.0,
        gripper_command_threshold: float = 0.001,
        leader_arm_guard_enabled: bool = True,
        leader_arm_detect_window_sec: float = 0.6,
        leader_arm_own_send_grace_sec: float = 0.015,
    ):
        left_cfg = create_agx_arm_config(
            robot=ArmModel.NERO, firmeware_version=NeroFW.V112, channel=left_can_channel
        )
        right_cfg = create_agx_arm_config(
            robot=ArmModel.NERO, firmeware_version=NeroFW.V112, channel=right_can_channel
        )
        self.arms = {
            "left": AgxArmFactory.create_arm(left_cfg),
            "right": AgxArmFactory.create_arm(right_cfg),
        }
        self.leader_arm_guard = NeroLeaderArmGuard(
            channels=[left_can_channel, right_can_channel],
            enabled=leader_arm_guard_enabled,
            startup_window_sec=leader_arm_detect_window_sec,
            own_send_grace_sec=leader_arm_own_send_grace_sec,
        )
        self.parallel_action_threads_enabled = bool(parallel_action_threads_enabled)
        self._action_executors = (
            {
                name: ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"nero-{name}-action")
                for name in ("left", "right")
            }
            if self.parallel_action_threads_enabled
            else {}
        )
        self.grippers = {
            name: arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER) if gripper_enabled else None
            for name, arm in self.arms.items()
        }
        self.motion_api = motion_api
        self.enable_timeout = max(0.0, float(enable_timeout))
        self.speed_percent = int(np.clip(speed_percent, 0, 100))
        self.gripper_min_width = float(gripper_min_width)
        self.gripper_max_width = float(gripper_max_width)
        if self.gripper_max_width < self.gripper_min_width:
            raise ValueError("gripper_max_width must be >= gripper_min_width")
        self.gripper_force = float(np.clip(gripper_force, 0.0, 3.0))
        self.gripper_command_threshold = max(0.0, float(gripper_command_threshold))
        self.camera_enabled = bool(camera_enabled)
        self.camera_backend = str(camera_backend)
        self.camera_frame_timeout_sec = float(camera_frame_timeout_sec)
        self.cameras: dict[str, Any] = {}
        if self.camera_enabled:
            if self.camera_backend == "norixvision":
                serials = {
                    "top": top_camera_serial,
                    "left_wrist": left_wrist_camera_serial,
                    "right_wrist": right_wrist_camera_serial,
                }
                self.cameras = {
                    name: NoriColorCamera(
                        serial_number=serial,
                        width=camera_width,
                        height=camera_height,
                        fps=camera_fps,
                        pixel_format=camera_pixel_format,
                        frame_timeout_s=self.camera_frame_timeout_sec,
                        library_path=nori_library_path,
                    )
                    for name, serial in serials.items()
                }
            elif self.camera_backend == "opencv":
                devices = {
                    "top": top_camera_device,
                    "left_wrist": left_wrist_camera_device,
                    "right_wrist": right_wrist_camera_device,
                }
                self.cameras = {
                    name: OpenCVColorCamera(
                        device,
                        camera_width,
                        camera_height,
                        camera_fps,
                        camera_pixel_format,
                    )
                    for name, device in devices.items()
                }
            else:
                raise ValueError(f"Unsupported camera backend: {self.camera_backend!r}")
        self._last_camera_snapshots: dict[str, CameraSnapshot] = {}
        self._last_observation_started_t: float | None = None
        self.is_connected = False
        self.last_grippers = {"left": 0.0, "right": 0.0}
        self.last_gripper_commands: dict[str, float | None] = {"left": None, "right": None}
        self._warned_gripper_feedback: set[str] = set()
        self._warned_missing_cameras = False

    def connect(self) -> None:
        connected_arms: list[Any] = []
        try:
            self.leader_arm_guard.start_and_check()
            logger.info(
                "Action send mode: %s",
                "parallel-left-right" if self.parallel_action_threads_enabled else "legacy-sequential",
            )
            for name, arm in self.arms.items():
                arm.connect()
                connected_arms.append(arm)
                self._enable_arm(name, arm)
                if hasattr(arm, "set_speed_percent"):
                    arm.set_speed_percent(self.speed_percent)
                gripper = self.grippers[name]
                if gripper is not None:
                    logger.info(
                        "%s AGX gripper initialized ok=%s fps=%.2f",
                        name,
                        gripper.is_ok(),
                        gripper.get_fps(),
                    )
            self.is_connected = True
            for name, camera in self.cameras.items():
                camera.connect()
                logger.info(
                    "Connected camera %s backend=%s source=%s format=%s actual=%sx%s@%s",
                    name,
                    camera.backend,
                    camera.device,
                    camera.pixel_format,
                    camera.width,
                    camera.height,
                    camera.fps,
                )
        except Exception:
            for camera in self.cameras.values():
                try:
                    camera.disconnect()
                except Exception:
                    pass
            for arm in reversed(connected_arms):
                try:
                    arm.disconnect()
                except Exception:
                    pass
            self.leader_arm_guard.stop()
            self.is_connected = False
            raise

    def disconnect(self) -> None:
        self.leader_arm_guard.stop()
        for name, camera in self.cameras.items():
            try:
                camera.disconnect()
            except Exception as exc:
                logger.warning("Failed to disconnect camera %s: %s", name, exc)
        for name, arm in self.arms.items():
            try:
                arm.disconnect()
            except Exception as exc:
                logger.warning("Failed to disconnect %s arm: %s", name, exc)
        for name, executor in self._action_executors.items():
            try:
                executor.shutdown(wait=True, cancel_futures=True)
            except Exception as exc:
                logger.warning("Failed to stop %s action thread: %s", name, exc)
        self.is_connected = False

    def _enable_arm(self, name: str, arm: Any) -> None:
        start_t = time.monotonic()
        while True:
            if arm.enable():
                return
            if time.monotonic() - start_t > self.enable_timeout:
                raise TimeoutError(f"{name} Nero enable() timed out after {self.enable_timeout:.1f}s")
            time.sleep(0.01)

    @staticmethod
    def _message_payload(message: Any, name: str) -> Any:
        if message is None:
            raise RuntimeError(f"Nero {name} returned no feedback")
        return getattr(message, "msg", message)

    def read_joint_positions(self) -> np.ndarray:
        joints_by_arm = []
        for name, arm in self.arms.items():
            joint_msg = arm.get_joint_angles()
            joints = np.asarray(
                self._message_payload(joint_msg, f"{name} get_joint_angles()"), dtype=np.float32
            ).reshape(-1)
            if joints.size != JOINTS_PER_ARM:
                raise ValueError(f"Expected {JOINTS_PER_ARM} {name} Nero joint angles, got {joints.shape}")
            joints_by_arm.append(joints)
        return np.concatenate(joints_by_arm).astype(np.float32)

    def _read_camera_snapshot(
        self,
        name: str,
    ) -> tuple[CameraSnapshot | None, float]:
        camera = self.cameras.get(name)
        if camera is None:
            return None, 0.0
        started_at = time.perf_counter()
        snapshot = camera.read_latest()
        read_ms = (time.perf_counter() - started_at) * 1000.0
        return snapshot, read_ms

    def _read_gripper_width(self, name: str) -> float:
        """Read measured gripper width, falling back to the last known command."""
        fallback = float(self.last_grippers[name])
        gripper = self.grippers.get(name)
        if gripper is None:
            return fallback

        try:
            status = gripper.get_gripper_status()
            payload = self._message_payload(status, f"{name} gripper get_gripper_status()")
            mode = getattr(payload, "mode", "width")
            if mode != "width":
                raise ValueError(f"expected width feedback mode, got {mode!r}")
            width = float(payload.value)
            if not np.isfinite(width):
                raise ValueError(f"non-finite gripper width {width!r}")
            width = self._action_to_gripper_width(width)
            self.last_grippers[name] = width
            self._warned_gripper_feedback.discard(name)
            return width
        except Exception as exc:
            if name not in self._warned_gripper_feedback:
                logger.warning(
                    "%s gripper feedback unavailable (%s); using last known width %.6f m",
                    name,
                    exc,
                    fallback,
                )
                self._warned_gripper_feedback.add(name)
            return fallback

    def capture_observation(self) -> dict[str, Any]:
        capture_started_t = time.perf_counter()
        joints = self.read_joint_positions()
        left_gripper = self._read_gripper_width("left")
        right_gripper = self._read_gripper_width("right")
        state = pack_dual_action(
            joints[:JOINTS_PER_ARM],
            left_gripper,
            joints[JOINTS_PER_ARM:],
            right_gripper,
        )

        snapshots: dict[str, CameraSnapshot | None] = {}
        read_ms: dict[str, float] = {}
        for name in ("top", "left_wrist", "right_wrist"):
            snapshots[name], read_ms[name] = self._read_camera_snapshot(name)

        top_snapshot = snapshots["top"]
        left_snapshot = snapshots["left_wrist"]
        right_snapshot = snapshots["right_wrist"]
        top = None if top_snapshot is None else top_snapshot.image
        left_wrist = None if left_snapshot is None else left_snapshot.image
        right_wrist = None if right_snapshot is None else right_snapshot.image
        if top is None:
            if not self._warned_missing_cameras:
                logger.warning("No top camera frame available; using zero images")
                self._warned_missing_cameras = True
            top = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        if left_wrist is None:
            left_wrist = np.zeros_like(top)
        if right_wrist is None:
            right_wrist = np.zeros_like(top)

        capture_finished_t = time.perf_counter()
        observation_interval_s = (
            None
            if self._last_observation_started_t is None
            else capture_started_t - self._last_observation_started_t
        )
        valid_snapshots = {
            name: snapshot
            for name, snapshot in snapshots.items()
            if snapshot is not None
        }
        if valid_snapshots:
            frame_times = [snapshot.t_mono for snapshot in valid_snapshots.values()]
            frame_skew_ms = (max(frame_times) - min(frame_times)) * 1000.0
            camera_fields = []
            for name, snapshot in valid_snapshots.items():
                previous = self._last_camera_snapshots.get(name)
                selected_interval_s = (
                    None if previous is None else snapshot.t_mono - previous.t_mono
                )
                reused = selected_interval_s is not None and selected_interval_s <= 0.0
                selected_hz = (
                    None
                    if selected_interval_s is None or selected_interval_s <= 0.0
                    else 1.0 / selected_interval_s
                )
                source_hz = (
                    None
                    if snapshot.source_period_s is None or snapshot.source_period_s <= 0.0
                    else 1.0 / snapshot.source_period_s
                )
                camera_fields.append(
                    f"{name}[shape={tuple(np.asarray(snapshot.image).shape)} "
                    f"read_ms={read_ms[name]:.2f} "
                    f"age_ms={(capture_finished_t - snapshot.t_mono) * 1000.0:.2f} "
                    f"selected_hz={-1.0 if selected_hz is None else selected_hz:.2f} "
                    f"source_hz={-1.0 if source_hz is None else source_hz:.2f} "
                    f"reused={reused}]"
                )
            logger.info(
                "相机观测 backend=%s observation_interval_ms=%.2f observation_hz=%.2f "
                "capture_all_ms=%.2f camera_cache_read_ms=%.2f frame_skew_ms=%.2f %s",
                self.camera_backend,
                -1.0 if observation_interval_s is None else observation_interval_s * 1000.0,
                -1.0 if observation_interval_s is None or observation_interval_s <= 0.0 else 1.0 / observation_interval_s,
                (capture_finished_t - capture_started_t) * 1000.0,
                sum(read_ms.values()),
                frame_skew_ms,
                " ".join(camera_fields),
            )
            self._last_camera_snapshots.update(valid_snapshots)
        self._last_observation_started_t = capture_started_t

        return {
            "observation.images.top": top,
            "observation.images.left_wrist": left_wrist,
            "observation.images.right_wrist": right_wrist,
            "observation.state": state,
            "_camera_t_mono": {
                name: snapshot.t_mono
                for name, snapshot in valid_snapshots.items()
            },
        }

    def _send_side_action(
        self,
        name: str,
        arm_target: list[float],
        gripper_width: float,
        start_barrier: threading.Barrier,
    ) -> SideSendTiming:
        start_barrier.wait(timeout=1.0)
        side_start_t = time.perf_counter()

        self._send_arm_target(name, arm_target)
        arm_ms = (time.perf_counter() - side_start_t) * 1000.0

        gripper_start_t = time.perf_counter()
        gripper_sent = self._send_gripper_width(name, gripper_width)
        gripper_ms = (time.perf_counter() - gripper_start_t) * 1000.0
        return SideSendTiming(
            arm_started_at=side_start_t,
            arm_ms=arm_ms,
            gripper_ms=gripper_ms,
            gripper_sent=gripper_sent,
            total_ms=(time.perf_counter() - side_start_t) * 1000.0,
        )

    def _send_arm_target(self, name: str, arm_target: list[float]) -> None:
        if self.motion_api == "move_js":
            self.arms[name].move_js(arm_target)
        else:
            self.arms[name].move_j(arm_target)

    def send_action(self, action: Any) -> RobotSendTiming:
        leader_arm_guard = getattr(self, "leader_arm_guard", None)
        if leader_arm_guard is None:
            return self._send_action_unchecked(action)
        leader_arm_guard.begin_own_send()
        try:
            return self._send_action_unchecked(action)
        finally:
            leader_arm_guard.end_own_send()

    def _send_action_unchecked(self, action: Any) -> RobotSendTiming:
        action = validate_action(action)
        arm_targets = {
            "left": action[LEFT_JOINT_SLICE].astype(float).tolist(),
            "right": action[RIGHT_JOINT_SLICE].astype(float).tolist(),
        }
        gripper_targets = {
            "left": float(action[LEFT_GRIPPER_INDEX]),
            "right": float(action[RIGHT_GRIPPER_INDEX]),
        }
        send_start_t = time.perf_counter()
        if self.parallel_action_threads_enabled:
            start_barrier = threading.Barrier(2)
            futures = {
                name: self._action_executors[name].submit(
                    self._send_side_action,
                    name,
                    arm_targets[name],
                    gripper_targets[name],
                    start_barrier,
                )
                for name in ("left", "right")
            }
            side_timings = {name: future.result() for name, future in futures.items()}
            left = side_timings["left"]
            right = side_timings["right"]
        else:
            arm_started_at: dict[str, float] = {}
            arm_ms: dict[str, float] = {}
            gripper_ms: dict[str, float] = {}
            gripper_sent: dict[str, bool] = {}

            # Preserve the original sending order exactly when parallel mode is disabled.
            for name in ("left", "right"):
                arm_started_at[name] = time.perf_counter()
                self._send_arm_target(name, arm_targets[name])
                arm_ms[name] = (time.perf_counter() - arm_started_at[name]) * 1000.0
            for name in ("left", "right"):
                gripper_start_t = time.perf_counter()
                gripper_sent[name] = self._send_gripper_width(name, gripper_targets[name])
                gripper_ms[name] = (time.perf_counter() - gripper_start_t) * 1000.0

            left = SideSendTiming(
                arm_started_at=arm_started_at["left"],
                arm_ms=arm_ms["left"],
                gripper_ms=gripper_ms["left"],
                gripper_sent=gripper_sent["left"],
                total_ms=arm_ms["left"] + gripper_ms["left"],
            )
            right = SideSendTiming(
                arm_started_at=arm_started_at["right"],
                arm_ms=arm_ms["right"],
                gripper_ms=gripper_ms["right"],
                gripper_sent=gripper_sent["right"],
                total_ms=arm_ms["right"] + gripper_ms["right"],
            )

        return RobotSendTiming(
            parallel_enabled=self.parallel_action_threads_enabled,
            left_arm_start_offset_ms=(left.arm_started_at - send_start_t) * 1000.0,
            right_arm_start_offset_ms=(right.arm_started_at - send_start_t) * 1000.0,
            right_minus_left_arm_start_ms=(right.arm_started_at - left.arm_started_at) * 1000.0,
            left_arm_ms=left.arm_ms,
            right_arm_ms=right.arm_ms,
            left_gripper_ms=left.gripper_ms,
            right_gripper_ms=right.gripper_ms,
            left_gripper_sent=left.gripper_sent,
            right_gripper_sent=right.gripper_sent,
            left_side_total_ms=left.total_ms,
            right_side_total_ms=right.total_ms,
            total_ms=(time.perf_counter() - send_start_t) * 1000.0,
        )

    def _action_to_gripper_width(self, value: float) -> float:
        return float(np.clip(value, self.gripper_min_width, self.gripper_max_width))

    def _send_gripper_width(self, name: str, width: float) -> bool:
        width = self._action_to_gripper_width(width)
        self.last_grippers[name] = width
        gripper = self.grippers[name]
        if gripper is None:
            return False
        if (
            self.last_gripper_commands[name] is not None
            and abs(width - self.last_gripper_commands[name]) < self.gripper_command_threshold
        ):
            return False
        gripper.move_gripper_m(value=width, force=self.gripper_force)
        self.last_gripper_commands[name] = width
        return True

    def open_gripper(self, width: float | None = None) -> None:
        if width is None:
            width = self.gripper_max_width
        for name in self.arms:
            self._send_gripper_width(name, float(width))

    def arms_go_zero(self) -> None:
        self.send_action(
            pack_dual_action(
                [0.0] * JOINTS_PER_ARM,
                self.gripper_min_width,
                [0.0] * JOINTS_PER_ARM,
                self.gripper_min_width,
            )
        )


def make_nero_robot(args: argparse.Namespace | None = None):
    if args is None:
        return NeroRobotAdapter()
    return NeroRobotAdapter(
        left_can_channel=args.left_nero_can_channel,
        right_can_channel=args.right_nero_can_channel,
        parallel_action_threads_enabled=getattr(args, "parallel_action_threads_enabled", True),
        motion_api=args.nero_motion_api,
        enable_timeout=args.nero_enable_timeout,
        speed_percent=args.nero_speed_percent,
        camera_enabled=args.camera_enabled,
        camera_backend=getattr(args, "camera_backend", "opencv"),
        camera_pixel_format=getattr(args, "camera_pixel_format", "mjpg"),
        camera_frame_timeout_sec=getattr(args, "camera_frame_timeout_sec", 1.0),
        nori_library_path=getattr(args, "nori_library_path", None),
        top_camera_serial=getattr(args, "top_camera_serial", None),
        left_wrist_camera_serial=getattr(args, "left_wrist_camera_serial", None),
        right_wrist_camera_serial=getattr(args, "right_wrist_camera_serial", None),
        top_camera_device=args.top_camera_device,
        left_wrist_camera_device=args.left_wrist_camera_device,
        right_wrist_camera_device=args.right_wrist_camera_device,
        camera_fps=args.camera_fps,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        gripper_enabled=args.gripper_enabled,
        gripper_min_width=args.gripper_min_width,
        gripper_max_width=args.gripper_max_width,
        gripper_force=args.gripper_force,
        gripper_command_threshold=args.gripper_command_threshold,
        leader_arm_guard_enabled=getattr(args, "leader_arm_guard_enabled", True),
        leader_arm_detect_window_sec=getattr(args, "leader_arm_detect_window_sec", 0.6),
        leader_arm_own_send_grace_sec=getattr(args, "leader_arm_own_send_grace_sec", 0.015),
    )


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _as_hwc_uint8(image: Any) -> np.ndarray:
    image = _to_numpy(image)
    if image.ndim != 3:
        raise ValueError(f"Expected image shape [H,W,C] or [C,H,W], got {image.shape}")
    if image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
        image = np.transpose(image[:3], (1, 2, 0))
    elif image.shape[-1] == 4:
        image = image[..., :3]

    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255.0 if image.max(initial=0) <= 1.0 else image, 0, 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8, copy=False)
    return np.ascontiguousarray(image)


def resize_with_pad(image: Any, height: int = IMAGE_SIZE, width: int = IMAGE_SIZE) -> np.ndarray:
    image = _as_hwc_uint8(image)
    resized = image_tools.resize_with_pad(image, height, width)
    return np.asarray(resized, dtype=np.uint8)


def to_chw_uint8_224(image: Any) -> np.ndarray:
    image = resize_with_pad(image, IMAGE_SIZE, IMAGE_SIZE)
    return np.ascontiguousarray(np.transpose(image, (2, 0, 1)))


def prepare_openpi_observation(raw_observation: dict[str, Any], prompt: str) -> dict[str, Any]:
    state = _to_numpy(raw_observation["observation.state"]).astype(np.float32).reshape(-1)
    if state.size != ACTION_DIM:
        raise ValueError(f"Expected {ACTION_DIM}D dual-arm state, got {state.shape}")
    top = to_chw_uint8_224(raw_observation["observation.images.top"])

    wrist_images = {}
    for side in ("left", "right"):
        wrist_key = f"observation.images.{side}_wrist"
        if wrist_key in raw_observation:
            wrist_images[side] = to_chw_uint8_224(raw_observation[wrist_key])
        else:
            logger.warning("Missing %s; using a zero wrist image.", wrist_key)
            wrist_images[side] = np.zeros_like(top)

    return {
        "images": {
            "cam_high": top,
            "cam_left_wrist": wrist_images["left"],
            "cam_right_wrist": wrist_images["right"],
        },
        "state": state,
        "prompt": prompt,
    }


def validate_action(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.size < ACTION_DIM:
        raise ValueError(f"Expected at least {ACTION_DIM} action dims, got {action.shape}")
    action = action[:ACTION_DIM]
    if not np.isfinite(action).all():
        raise ValueError(f"Action contains NaN/Inf: {action}")
    return action


def validate_action_chunk(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2:
        raise ValueError(f"Expected action chunk [T,D], got {actions.shape}")
    if actions.shape[1] < ACTION_DIM:
        raise ValueError(f"Expected action chunk dim >= {ACTION_DIM}, got {actions.shape}")
    actions = actions[:, :ACTION_DIM]
    if not np.isfinite(actions).all():
        raise ValueError("Action chunk contains NaN/Inf")
    return np.ascontiguousarray(actions)


def clip_action_delta(action: np.ndarray, anchor: np.ndarray, max_delta: float | None) -> np.ndarray:
    if max_delta is None or max_delta <= 0:
        return action
    anchor = np.asarray(anchor, dtype=np.float32).reshape(-1)[:ACTION_DIM]
    return np.clip(action, anchor - max_delta, anchor + max_delta).astype(np.float32)


async def request_action_chunk(ws_interface: WebSocketInterface, obs: dict[str, Any]) -> np.ndarray:
    actions = await ws_interface.send_observation(obs)
    if actions is None:
        raise RuntimeError("Model service returned no action.")
    return validate_action_chunk(actions)


class AsyncNeroControlProcess:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.robot = make_nero_robot(args)
        self.robot_connected = False
        self.ws_interface = WebSocketInterface(host=args.host, port=args.port)
        self.lock = threading.Lock()
        self.active: TimedTrajectory | None = None
        self.version = 0
        self.inference_count = 0
        self.previous_command: np.ndarray | None = None
        self.inference_inflight = False
        self.pending_prefix_context: PrefixContext | None = None
        self.reset_generation = 0
        self.last_prefix_request_steps: int | None = None
        self.robot_command_lock = threading.Lock()
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.keyboard_thread: threading.Thread | None = None
        # After an operator reset, keep inference paused until Enter confirms
        # that it is safe to resume.
        self.awaiting_resume_enter = False
        self._last_model_connection_warning_t = 0.0
        self._saved_debug_observation = False

    @property
    def action_dt(self) -> float:
        if self.args.fps <= 0:
            raise ValueError("--fps must be positive.")
        return 1.0 / float(self.args.fps)

    def start_keyboard_listener(self) -> None:
        try:
            if not (sys.stdin and os.isatty(sys.stdin.fileno())):
                logger.info("stdin is not a tty -> keyboard reset disabled")
                return
        except Exception as exc:
            logger.warning("Could not inspect stdin; keyboard reset disabled: %s", exc)
            return

        self.keyboard_thread = threading.Thread(target=self._keyboard_listener, daemon=True)
        self.keyboard_thread.start()

    def _keyboard_listener(self) -> None:
        fd = sys.stdin.fileno()
        try:
            old_settings = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        except Exception as exc:
            logger.error("Keyboard listener init failed: %s", exc)
            return

        try:
            while not self.stop_event.is_set():
                rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not rlist:
                    continue
                ch = sys.stdin.read(1)
                if ch == "q":
                    logger.info("Pressed 'q': stopping async control.")
                    self.stop_event.set()
                    break
                if ch in {"\n", "\r"}:
                    if self.awaiting_resume_enter:
                        self.awaiting_resume_enter = False
                        self.pause_event.clear()
                        logger.info("Pressed Enter: resume async inference.")
                    continue
                if ch != "r":
                    continue
                if self.pause_event.is_set():
                    logger.info("Pressed 'r' while reset is already running; ignored.")
                    continue

                reset_request_t = time.perf_counter()
                logger.info("Pressed 'r': pause, open gripper, and smoothly return Nero to home.")
                self.awaiting_resume_enter = False
                try:
                    self._smooth_home(reset_request_t=reset_request_t, wait_for_enter=True)
                    # Ignore Enter characters typed while the home trajectory
                    # was still running; confirmation must happen afterwards.
                    while True:
                        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
                        if not ready:
                            break
                        sys.stdin.read(1)
                    self.awaiting_resume_enter = True
                    logger.info("Nero returned to smooth home; press Enter to resume inference.")
                except Exception as exc:
                    self.awaiting_resume_enter = False
                    logger.error("Return-to-home failed: %s", exc)
        except Exception as exc:
            logger.error("Keyboard listener failed: %s", exc)
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            except Exception:
                pass

    def _clear_runtime_for_reset(self) -> int:
        self.pause_event.set()
        with self.lock:
            self.reset_generation += 1
            cleared_shape = None if self.active is None else self.active.actions.shape
            self.active = None
            self.previous_command = None
            self.inference_inflight = False
            self.pending_prefix_context = None
            self.last_prefix_request_steps = None
            generation = self.reset_generation
        logger.info(
            "R键响应 已暂停控制/推理并清空动作buffer generation=%s cleared_actions_shape=%s",
            generation,
            cleared_shape,
        )
        return generation

    def _send_robot_action_locked(self, action: np.ndarray) -> float:
        lock_wait_start = time.perf_counter()
        with self.robot_command_lock:
            wait_ms = (time.perf_counter() - lock_wait_start) * 1000.0
            self.robot.send_action(action)
        return wait_ms

    def _send_control_action_locked(
        self, action: np.ndarray
    ) -> tuple[bool, float, RobotSendTiming | None]:
        lock_wait_start = time.perf_counter()
        with self.robot_command_lock:
            wait_ms = (time.perf_counter() - lock_wait_start) * 1000.0
            if self.pause_event.is_set():
                return False, wait_ms, None
            send_timing = self.robot.send_action(action)
        return True, wait_ms, send_timing

    def _open_gripper_locked(self, width: float) -> float:
        lock_wait_start = time.perf_counter()
        with self.robot_command_lock:
            wait_ms = (time.perf_counter() - lock_wait_start) * 1000.0
            self.robot.open_gripper(width)
        return wait_ms

    def _hold_current_position_and_open_gripper_locked(self, open_width: float) -> tuple[np.ndarray, float, float]:
        lock_wait_start = time.perf_counter()
        with self.robot_command_lock:
            wait_ms = (time.perf_counter() - lock_wait_start) * 1000.0
            current_joints = self._read_robot_joints_for_home()
            hold_action = pack_dual_action(
                current_joints[:JOINTS_PER_ARM],
                open_width,
                current_joints[JOINTS_PER_ARM:],
                open_width,
            )
            hold_start_t = time.perf_counter()
            if self.args.dry_run:
                logger.info("hold current action_shape=%s [dry-run]", hold_action.shape)
            else:
                self.robot.send_action(hold_action)
            hold_current_ms = (time.perf_counter() - hold_start_t) * 1000.0
        return current_joints, wait_ms, hold_current_ms

    def _read_robot_joints_for_home(self) -> np.ndarray:
        if hasattr(self.robot, "read_joint_positions"):
            joints = self.robot.read_joint_positions()
        else:
            state = np.asarray(self.robot.capture_observation()["observation.state"], dtype=np.float32)
            joints = np.concatenate([state[LEFT_JOINT_SLICE], state[RIGHT_JOINT_SLICE]])
        joints = np.asarray(joints, dtype=np.float32).reshape(-1)
        if joints.size != TOTAL_JOINT_DIM:
            raise ValueError(f"Expected {TOTAL_JOINT_DIM} current joints for home, got {joints.shape}")
        return joints

    def _wait_for_joint_state_ready(self) -> np.ndarray:
        timeout = max(0.0, float(self.args.home_state_wait_timeout_sec))
        interval = max(0.001, float(self.args.home_state_wait_interval_sec))
        start_t = time.perf_counter()
        last_exc: Exception | None = None
        while True:
            try:
                joints = self._read_robot_joints_for_home()
                if np.isfinite(joints).all():
                    logger.info("Nero joint state ready for home: joints_shape=%s", joints.shape)
                    return joints
                last_exc = ValueError("joint state contains NaN/Inf")
            except Exception as exc:
                last_exc = exc
            if time.perf_counter() - start_t >= timeout:
                raise TimeoutError(f"Nero joint state not ready after {timeout:.2f}s: {last_exc}") from last_exc
            time.sleep(interval)

    def _send_home_action(self, action: np.ndarray) -> None:
        action = validate_action(action)
        if self.args.dry_run:
            logger.info("home action_16d=%s [dry-run]", np.array2string(action, precision=4, suppress_small=False))
            return
        self._send_robot_action_locked(action)

    def _smooth_home(
        self,
        reset_request_t: float | None = None,
        *,
        wait_for_enter: bool = False,
    ) -> None:
        home_start_t = time.perf_counter()
        generation = self._clear_runtime_for_reset()
        pause_set_t = time.perf_counter()
        r_pressed_to_pause_ms = None
        if reset_request_t is not None:
            r_pressed_to_pause_ms = (pause_set_t - reset_request_t) * 1000.0
            logger.info("R键响应 r_pressed_to_pause_ms=%.2f", r_pressed_to_pause_ms)
        try:
            if self.args.left_home_joint_positions is None or self.args.right_home_joint_positions is None:
                raise ValueError("Both --left-home-joint-positions and --right-home-joint-positions must be configured")
            if self.args.left_home_gripper_width is None or self.args.right_home_gripper_width is None:
                raise ValueError("Both home gripper widths must be configured")
            home_joints = np.concatenate(
                [
                    np.asarray(self.args.left_home_joint_positions, dtype=np.float32),
                    np.asarray(self.args.right_home_joint_positions, dtype=np.float32),
                ]
            )
            home_grippers = np.asarray(
                [self.args.left_home_gripper_width, self.args.right_home_gripper_width], dtype=np.float32
            )
            home_grippers = np.clip(home_grippers, self.args.gripper_min_width, self.args.gripper_max_width)
            open_width = self.args.reset_open_gripper_width
            if open_width is None:
                open_width = self.args.gripper_max_width
            open_width = float(np.clip(open_width, self.args.gripper_min_width, self.args.gripper_max_width))

            current_joints, wait_current_robot_command_ms, hold_current_position_ms = (
                self._hold_current_position_and_open_gripper_locked(open_width)
            )
            logger.info(
                "R键响应 wait_current_robot_command_ms=%.2f hold_current_position_ms=%.2f",
                wait_current_robot_command_ms,
                hold_current_position_ms,
            )

            duration = max(0.0, float(self.args.home_duration_sec))
            steps = max(2, int(math.ceil(duration / self.action_dt)) + 1)
            logger.info(
                "Smooth home generation=%s steps=%s duration=%.3fs open_gripper=%.6f final_grippers=%s home_joints=%s",
                generation,
                steps,
                duration,
                open_width,
                np.array2string(home_grippers, precision=4),
                np.array2string(home_joints, precision=4, suppress_small=False),
            )

            start_t = time.perf_counter()
            for i in range(steps):
                t = i / float(steps - 1)
                alpha = 3.0 * t**2 - 2.0 * t**3
                joints = ((1.0 - alpha) * current_joints + alpha * home_joints).astype(np.float32)
                grippers = (1.0 - alpha) * open_width + alpha * home_grippers
                action = pack_dual_action(
                    joints[:JOINTS_PER_ARM],
                    float(grippers[0]),
                    joints[JOINTS_PER_ARM:],
                    float(grippers[1]),
                )
                self._send_home_action(action)

                next_t = start_t + (i + 1) * self.action_dt
                if i + 1 < steps:
                    time.sleep(max(0.0, next_t - time.perf_counter()))

            final_action = pack_dual_action(
                home_joints[:JOINTS_PER_ARM],
                float(home_grippers[0]),
                home_joints[JOINTS_PER_ARM:],
                float(home_grippers[1]),
            )
            self._send_home_action(final_action)
            with self.lock:
                if self.reset_generation == generation:
                    self.previous_command = final_action
            smooth_home_ms = (time.perf_counter() - home_start_t) * 1000.0
            logger.info(
                "R键响应 smooth_home_ms=%.2f%s",
                smooth_home_ms,
                "" if r_pressed_to_pause_ms is None else f" total_since_r_ms={(time.perf_counter() - reset_request_t) * 1000.0:.2f}",
            )
        finally:
            # Operator-triggered resets remain paused until the explicit Enter
            # handled by _keyboard_listener. Startup home has no such hold.
            if not wait_for_enter:
                self.pause_event.clear()

    def _save_ppm(self, path: pathlib.Path, image: np.ndarray) -> None:
        image = np.asarray(image, dtype=np.uint8)
        if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
            image = np.transpose(image[:3], (1, 2, 0))
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB image for debug save, got {image.shape}")
        height, width = image.shape[:2]
        with path.open("wb") as f:
            f.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
            f.write(np.ascontiguousarray(image).tobytes())

    def _maybe_save_debug_observation(self, obs: dict[str, Any]) -> None:
        if self._saved_debug_observation or not self.args.debug_save_first_observation:
            return
        out_dir = pathlib.Path(self.args.debug_observation_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for name, image in obs["images"].items():
            self._save_ppm(out_dir / f"{stamp}_{name}.ppm", np.asarray(image))
            np.save(out_dir / f"{stamp}_{name}.npy", np.asarray(image))
        np.save(out_dir / f"{stamp}_state.npy", np.asarray(obs["state"], dtype=np.float32))
        meta_path = out_dir / f"{stamp}_meta.txt"
        meta_lines = [
            f"prompt={obs.get('prompt', '')}",
            f"state_shape={tuple(np.asarray(obs['state']).shape)} state_dtype={np.asarray(obs['state']).dtype}",
        ]
        for name, image in obs["images"].items():
            arr = np.asarray(image)
            meta_lines.append(
                f"{name}: shape={arr.shape} dtype={arr.dtype} min={arr.min(initial=0)} max={arr.max(initial=0)}"
            )
        meta_path.write_text("\n".join(meta_lines) + "\n")
        self._saved_debug_observation = True
        logger.info("观测检查 已保存首帧图像/state到 %s", out_dir)

    def _estimate_prefix_steps(self) -> int:
        max_prefix_steps = max(0, int(self.args.action_prefix_steps))
        if max_prefix_steps <= 0:
            return 0
        with self.lock:
            request_steps = self.last_prefix_request_steps
        if request_steps is None:
            return max_prefix_steps
        return int(np.clip(request_steps, 1, max_prefix_steps))

    def _record_prefix_request_latency(self, elapsed_s: float) -> int:
        max_prefix_steps = max(1, int(self.args.action_prefix_steps))
        request_steps = int(np.clip(math.ceil(max(0.0, elapsed_s) * float(self.args.fps)) + 1, 1, max_prefix_steps))
        with self.lock:
            self.last_prefix_request_steps = request_steps
        return request_steps

    def _build_action_prefix_fields(self, now: float) -> tuple[dict[str, Any], PrefixContext | None]:
        fields: dict[str, Any] = {}
        prefix_steps = self._estimate_prefix_steps()
        if prefix_steps <= 0:
            return fields, None
        with self.lock:
            active = self.active
            context = active.prefix_context_from(now, prefix_steps) if active is not None else None
        if context is None:
            return fields, None

        fields.update(
            {
                "action_prefix": context.actions.astype(np.float32),
            }
        )
        return fields, context

    def _needs_inference(self, now: float) -> bool:
        with self.lock:
            if self.inference_inflight:
                return False
            if self.args.num_chunks is not None and self.inference_count >= self.args.num_chunks:
                return False
            if self.active is None:
                return True
            return self.active.remaining_steps(now) <= int(self.args.trigger_remaining_steps)

    def _install_actions(
        self,
        actions: np.ndarray,
        now: float,
        prefix_context: PrefixContext | None,
        request_generation: int | None = None,
    ) -> bool:
        actions = validate_action_chunk(actions)
        new_start_time = prefix_context.start_time if prefix_context is not None else now
        with self.lock:
            if request_generation is not None and request_generation != self.reset_generation:
                logger.info(
                    "Discarding stale inference result from reset_generation=%s; current=%s",
                    request_generation,
                    self.reset_generation,
                )
                return False
            self.version += 1
            self.active = TimedTrajectory(actions=actions, start_time=new_start_time, dt=self.action_dt, version=self.version)
            self.inference_count += 1
            if self.previous_command is None:
                self.previous_command = actions[0]
            remaining = self.active.remaining_steps(now)
            exec_index = self.active.progress_index(now)
        logger.info(
            "Installed trajectory version=%s actions=%s count=%s start_time=%.6f now=%.6f exec_index=%s remaining=%s prefix=%s",
            self.version,
            actions.shape,
            self.inference_count,
            new_start_time,
            now,
            exec_index,
            remaining,
            None if prefix_context is None else f"{prefix_context.start_index}:{prefix_context.end_index}/{prefix_context.steps}",
        )
        return True

    async def inference_loop(self) -> None:
        period = 1.0 / max(float(self.args.inference_check_hz), 1e-6)
        while not self.stop_event.is_set():
            if self.pause_event.is_set():
                await asyncio.sleep(0.05)
                continue

            now = time.perf_counter()
            if not self._needs_inference(now):
                await asyncio.sleep(period)
                continue

            with self.lock:
                self.inference_inflight = True
                request_generation = self.reset_generation
            try:
                chunk_total = "inf" if self.args.num_chunks is None else str(self.args.num_chunks)
                logger.info("Capturing observation for async inference chunk %s/%s", self.inference_count + 1, chunk_total)
                raw_observation = await asyncio.to_thread(self.robot.capture_observation)
                if self.pause_event.is_set() or request_generation != self.reset_generation:
                    logger.info(
                        "Reset is active after observation capture; discard observation and skip websocket inference. "
                        "request_generation=%s current_generation=%s",
                        request_generation,
                        self.reset_generation,
                    )
                    continue
                obs = prepare_openpi_observation(raw_observation, self.args.prompt)
                self._maybe_save_debug_observation(obs)
                logger.info(
                    "观测检查 state形状=%s top图像形状=%s wrist图像形状=%s",
                    np.asarray(obs["state"]).shape,
                    np.asarray(obs["images"]["cam_high"]).shape,
                    np.asarray(obs["images"]["cam_left_wrist"]).shape,
                )
                prefix_request_start = time.perf_counter()
                prefix_fields, prefix_context = self._build_action_prefix_fields(prefix_request_start)
                obs.update(prefix_fields)
                if self.pause_event.is_set() or request_generation != self.reset_generation:
                    logger.info(
                        "Reset is active before websocket inference; skip request. request_generation=%s current_generation=%s",
                        request_generation,
                        self.reset_generation,
                    )
                    continue
                if "action_prefix" in obs:
                    logger.info(
                        "Action prefix enabled: shape=%s start=%s end=%s steps=%s start_time=%.6f",
                        obs["action_prefix"].shape,
                        prefix_context.start_index if prefix_context else None,
                        prefix_context.end_index if prefix_context else None,
                        prefix_context.steps if prefix_context else None,
                        prefix_context.start_time if prefix_context else -1.0,
                    )
                start = time.perf_counter()
                actions = await request_action_chunk(self.ws_interface, obs)
                latency = time.perf_counter() - start
                if self.pause_event.is_set() or request_generation != self.reset_generation:
                    logger.info(
                        "Reset is active after websocket inference; discard returned actions=%s. "
                        "request_generation=%s current_generation=%s",
                        actions.shape,
                        request_generation,
                        self.reset_generation,
                    )
                    continue
                install_time = time.perf_counter()
                installed = self._install_actions(actions, install_time, prefix_context, request_generation)
                request_elapsed = time.perf_counter() - prefix_request_start
                next_prefix_steps = self._estimate_prefix_steps()
                if installed and prefix_context is not None:
                    next_prefix_steps = self._record_prefix_request_latency(request_elapsed)
                if installed:
                    logger.info(
                        "Async inference latency=%.3fs request_elapsed=%.3fs next_prefix_steps=%s actions=%s",
                        latency,
                        request_elapsed,
                        next_prefix_steps,
                        actions.shape,
                    )
            except ConnectionRefusedError as exc:
                now = time.perf_counter()
                if now - self._last_model_connection_warning_t >= 5.0:
                    logger.warning(
                        "Model websocket is not available at %s: %s. "
                        "Start yzy_model_inference_process.py first; retrying...",
                        self.ws_interface.uri,
                        exc,
                    )
                    self._last_model_connection_warning_t = now
                await asyncio.sleep(1.0)
            except Exception as exc:
                logger.exception("Async inference failed: %s", exc)
                await asyncio.sleep(0.5)
            finally:
                with self.lock:
                    if request_generation == self.reset_generation:
                        self.inference_inflight = False

    def _sample_action(self, now: float) -> tuple[np.ndarray | None, int | None, int | None, int | None]:
        with self.lock:
            active = self.active
        if active is None:
            return None, None, None, None

        action = active.sample(now)
        if action is None:
            return None, active.version, None, len(active.actions)

        return action, active.version, active.progress_index(now), len(active.actions)

    async def control_loop(self) -> None:
        while not self.stop_event.is_set():
            loop_start_t = time.perf_counter()
            wait_ms = 0.0
            send_timing: RobotSendTiming | None = None
            if self.pause_event.is_set():
                await asyncio.sleep(0.05)
                continue

            action, version, step_i, total_steps = self._sample_action(loop_start_t)
            if action is None:
                await asyncio.sleep(min(self.action_dt, 0.05))
                continue

            action = validate_action(action)
            anchor = self.previous_command if self.previous_command is not None else action
            action = clip_action_delta(action, anchor, self.args.max_action_delta)

            logger.info(
                "version=%s step=%s/%s action_shape=%s%s",
                version,
                None if step_i is None else step_i + 1,
                total_steps,
                action.shape,
                " [dry-run]" if self.args.dry_run else "",
            )
            if not self.args.dry_run:
                sent, wait_ms, send_timing = await asyncio.to_thread(self._send_control_action_locked, action)
                if not sent:
                    logger.info("Skipped stale control action after reset pause. wait_robot_command_ms=%.2f", wait_ms)
                    continue

            self.previous_command = action
            if self.args.num_chunks is not None:
                with self.lock:
                    no_more_inference = self.inference_count >= self.args.num_chunks and not self.inference_inflight
                    active = self.active
                if no_more_inference and active is not None and active.remaining_steps(loop_start_t) <= 0:
                    logger.info("Reached --num-chunks=%s and active chunk ended; stopping.", self.args.num_chunks)
                    self.stop_event.set()

            elapsed = time.perf_counter() - loop_start_t
            if send_timing is not None:
                budget_ms = self.action_dt * 1000.0
                control_cycle_ms = elapsed * 1000.0
                overrun_ms = max(0.0, control_cycle_ms - budget_ms)
                timing_logger = logger.warning if overrun_ms > 0.0 else logger.info
                timing_logger(
                    "机械臂发送耗时 version=%s step=%s/%s "
                    "parallel_action_threads_enabled=%s "
                    "left_arm_start_offset_ms=%.3f right_arm_start_offset_ms=%.3f "
                    "right_minus_left_arm_start_ms=%.3f "
                    "left_arm_call_ms=%.2f right_arm_call_ms=%.2f "
                    "left_gripper_call_ms=%.2f left_gripper_sent=%s "
                    "right_gripper_call_ms=%.2f right_gripper_sent=%s "
                    "left_side_total_ms=%.2f right_side_total_ms=%.2f "
                    "robot_send_total_ms=%.2f lock_wait_ms=%.2f "
                    "control_cycle_ms=%.2f budget_ms=%.2f overrun_ms=%.2f",
                    version,
                    None if step_i is None else step_i + 1,
                    total_steps,
                    send_timing.parallel_enabled,
                    send_timing.left_arm_start_offset_ms,
                    send_timing.right_arm_start_offset_ms,
                    send_timing.right_minus_left_arm_start_ms,
                    send_timing.left_arm_ms,
                    send_timing.right_arm_ms,
                    send_timing.left_gripper_ms,
                    send_timing.left_gripper_sent,
                    send_timing.right_gripper_ms,
                    send_timing.right_gripper_sent,
                    send_timing.left_side_total_ms,
                    send_timing.right_side_total_ms,
                    send_timing.total_ms,
                    wait_ms,
                    control_cycle_ms,
                    budget_ms,
                    overrun_ms,
                )
            await asyncio.sleep(max(0.0, self.action_dt - elapsed))

    async def run_async(self) -> None:
        inference_task = asyncio.create_task(self.inference_loop())
        control_task = asyncio.create_task(self.control_loop())
        try:
            await asyncio.gather(inference_task, control_task)
        finally:
            self.stop_event.set()
            for task in (inference_task, control_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(inference_task, control_task, return_exceptions=True)

    def run(self) -> None:
        try:
            if self.args.num_chunks is not None and self.args.num_chunks <= 0:
                raise ValueError("--num-chunks must be positive when provided.")
            if int(self.args.action_prefix_steps) < 0:
                raise ValueError("--action-prefix-steps must be >= 0")
            if self.args.auto_home_on_start:
                for name in ("left", "right"):
                    joints = getattr(self.args, f"{name}_home_joint_positions")
                    gripper = getattr(self.args, f"{name}_home_gripper_width")
                    if joints is None or len(joints) != JOINTS_PER_ARM:
                        raise ValueError(f"--{name}-home-joint-positions must contain {JOINTS_PER_ARM} values")
                    if gripper is None:
                        raise ValueError(f"--{name}-home-gripper-width must be configured")
                    if not self.args.gripper_min_width <= float(gripper) <= self.args.gripper_max_width:
                        raise ValueError(
                            f"--{name}-home-gripper-width must be within "
                            "[--gripper-min-width, --gripper-max-width]"
                        )
            if float(self.args.home_duration_sec) < 0:
                raise ValueError("--home-duration-sec must be >= 0")
            if float(self.args.home_state_wait_timeout_sec) < 0:
                raise ValueError("--home-state-wait-timeout-sec must be >= 0")
            if float(self.args.home_state_wait_interval_sec) <= 0:
                raise ValueError("--home-state-wait-interval-sec must be > 0")
            if self.args.reset_open_gripper_width is not None and not (
                self.args.gripper_min_width <= float(self.args.reset_open_gripper_width) <= self.args.gripper_max_width
            ):
                raise ValueError("--reset-open-gripper-width must be within [--gripper-min-width, --gripper-max-width]")
            logger.info(
                "Connecting dual Nero robot. Action layout: 16D = "
                "[left 7 joints, left gripper, right 7 joints, right gripper]."
            )
            self.robot.connect()
            self.robot_connected = True
            if self.args.auto_home_on_start:
                logger.info("Auto home on start enabled; smoothly returning Nero to configured home.")
                self._wait_for_joint_state_ready()
                self._smooth_home()
                logger.info("Auto home on start completed.")
            if self.args.start_prompt:
                input("Robot connected. Press Enter to start async inference...")
            self.start_keyboard_listener()
            asyncio.run(self.run_async())
        except KeyboardInterrupt:
            logger.warning("Interrupted by user.")
        finally:
            self.stop_event.set()
            if self.robot_connected or getattr(self.robot, "is_connected", False):
                logger.info("Disconnecting Nero robot.")
                self.robot.disconnect()
                self.robot_connected = False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args()
    AsyncNeroControlProcess(args).run()


if __name__ == "__main__":
    main()
