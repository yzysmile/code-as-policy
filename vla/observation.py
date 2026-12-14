"""VLA 观测发布：在线目录原子替换 latest.json 并保留两组图像；可选归档目录完整保存分析图像。

调用方：rb/vla_exec.py 的 ObservationLoop（rb_server 的 do 带 vla_observe=true 时，VLA 运行期间按周期发布）。
消费方：调度器的 VLA 监测（sail/ 的 VlaAgentMonitor），读取 <rb_server 的 out>/vla/*_obs/latest.json 及其中列出的图像。

latest.json：{"seq", "wall_s", "elapsed_s", "prompt", "state"（16 维：左臂 7 关节、左夹爪宽度 m、右臂 7 关节、右夹爪宽度 m）,
"images"（{"head" | "left_wrist" | "right_wrist": 文件名}，同目录下的 JPEG）, "chunks", "started", "runtime_event"
（结束判定：{"type", "reason", "wall_s"}，运行中为 null）, "archive_dir"}。格式与 new_4090 副本（2026-11-30，vla/run_vla.py 的
--observation-dir）相同，消费方按此读取，不要改动。

归档目录（archive_root）：全部图像（<seq>_<相机>.jpg）与 states.jsonl（2026-12-03 起：每次发布一行 {"seq", "wall_s", "elapsed_s",
"state", "chunks", "started"}，即 latest.json 中除图像与运行事件外的逐帧数据；此前状态只在 latest.json 中、随发布被覆盖）。

与 new_4090 副本的差异（2026-12-01 移植）：publish 与 event 由同一进程内的两个线程调用（发布线程与 VLA 下发线程），
二者都改写 latest.json 且临时文件名相同（按进程号），这里用锁串行化；文件格式不变。
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

CAMERAS = {"head": "observation.images.top", "left_wrist": "observation.images.left_wrist",
           "right_wrist": "observation.images.right_wrist"}


class ObservationPublisher:
    def __init__(self, root: Path, prompt: str, archive_root=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.archive_root = Path(archive_root) if archive_root is not None else None
        if self.archive_root is not None:
            self.archive_root.mkdir(parents=True, exist_ok=True)
        self.prompt = prompt
        self.seq = 0
        self.runtime_event = None
        self._lock = threading.Lock()

    def _write_latest(self, manifest: dict) -> None:
        tmp = self.root / f"latest.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.root / "latest.json")

    def publish(self, raw: dict, elapsed_s: float, chunks: int, started: bool) -> dict:
        """raw：上游 capture_observation 的格式（键见 CAMERAS 与 "observation.state"；图像为 RGB uint8）。"""
        with self._lock:
            self.seq += 1
            images = {}
            for name, key in CAMERAS.items():
                image = np.asarray(raw[key])
                filename = f"{self.seq:06d}_{name}.jpg"
                tmp = self.root / (filename + ".tmp.jpg")
                final = self.root / filename
                if not cv2.imwrite(str(tmp), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90]):
                    raise OSError(f"无法写入 VLA 观测图像 {tmp}")
                os.replace(tmp, final)
                if self.archive_root is not None:
                    archived = self.archive_root / filename
                    if not archived.exists():
                        try:
                            os.link(final, archived)
                        except OSError:
                            shutil.copy2(final, archived)
                images[name] = filename
            state = np.asarray(raw["observation.state"], float).reshape(-1)
            manifest = {"seq": self.seq, "wall_s": time.time(), "elapsed_s": round(float(elapsed_s), 3),
                        "prompt": self.prompt, "state": state.tolist(), "images": images, "chunks": int(chunks),
                        "started": bool(started), "runtime_event": self.runtime_event,
                        "archive_dir": None if self.archive_root is None else str(self.archive_root)}
            self._write_latest(manifest)
            if self.archive_root is not None:
                row = {k: manifest[k] for k in ("seq", "wall_s", "elapsed_s", "state", "chunks", "started")}
                with open(self.archive_root / "states.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            for path in self.root.glob("*_head.jpg"):
                seq = int(path.name.split("_", 1)[0])
                if seq < self.seq - 1:
                    for name in CAMERAS:
                        (self.root / f"{seq:06d}_{name}.jpg").unlink(missing_ok=True)
            return manifest

    def event(self, outcome: str, reason: str) -> None:
        """结束判定（done / stalled / timeout / estopped / aborted / error）写入当前的 latest.json；之后的 publish 也带上它。"""
        with self._lock:
            self.runtime_event = {"type": outcome, "reason": reason, "wall_s": time.time()}
            path = self.root / "latest.json"
            if not path.exists():
                return
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return
            manifest["runtime_event"] = self.runtime_event
            self._write_latest(manifest)
