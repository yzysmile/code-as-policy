"""任务记录与网页查看（端口 7091）：把每次任务的模型输入、计划、场景、每一帧的腕部图像 / SAM 掩码 / 位姿 / 立方体估计 /
耗时，以及整段头部相机录像保存下来，供浏览器实时查看、回放和导出。

    记录    Recorder：由 approach.py、pickplace.py 在任务过程中调用；任何记录错误只写日志，不影响机械臂运动
    录像    CameraVideo：任务开始到结束的相机录像（相机原始分辨率，实机为 1280 × 960；10 帧/秒）。头部相机与两路腕部相机
            （left_wrist / right_wrist，2026-12-05 起）各一个录像，同时开始、同时停止。有支持 libx264 的 ffmpeg 时写 H.264 MP4
            （<相机>.mp4，CRF 18，视觉无损；每路在独立的 ffmpeg 进程中编码），否则用 OpenCV 写 VP8 WebM（<相机>.webm）
    存储    <代码目录>/replays/<日期_时分秒_类型>/run.json、head.mp4、left_wrist.mp4、right_wrist.mp4、<物体>/frames.json、
            <物体>/f0000.jpg（640 × 480）。
            回放目录由代码所在位置决定（rb_server 传入），不受 --out 影响；同一台机器上的多份代码拷贝各自保存，互不混合。
            旧版记录（<--out 的上一级>/<会话>/runs/<时分秒_类型>/）只读列出
    网页    VizServer：GET /（页面）、/api/runs、/api/live、/api/source、/api/run/<id>、/api/run/<id>/frames/<物体>?since=k、
            /files/<id>/<路径>（支持 Range）、/api/run/<id>/export（导出为单个自包含 HTML）、/api/capabilities；
            POST /api/command（预留：在网页输入给模型的任务指令，尚未接入，返回 501）

run.json 的 geom：页面三维视图用的几何常数（见 geom_from_calib）；instruction：下发任务时的自然语言指令（可缺省）；
source：记录来源（代码目录、主机名、输出目录）；video：头部录像（文件名、编码、起始时刻 t0、帧率、帧数；没有录像时为 null）；
wrist_video：腕部录像 {"left_wrist": 同 video 的字段, "right_wrist": …}（没有腕部录像时为 null；2026-12-05 起）。导出的单个 HTML
只内嵌头部录像，腕部录像在 7091 页面上单独下载。

同一次实验（SAIL 调度器 sail/ 的 trial_id）续写到同一条记录（2026-11-30 起，Recorder.group / note）：rb_server 在 do 期间设置
group（trial_id）与 exec_label（execution_id），各次 do 的 start_run 续写到该实验的记录；调度事件（rb_server 的 rec_note 指令）
以 src = "sail" 写入 events，run_start 时没有该实验的记录则新建一条（kind = "sail"），run_end 时结束。这类记录另有：
group、executions（各次执行：execution_id / kind / title / t / request）、results（各次 do 的结果）、plans（各次的规划原样，plan 为合并后的）、
condition、layout_id（布局编号，取自 run_start；/api/runs 一并列出）、sail_live（调度是否仍在进行：为 true 时各次 do 结束后记录保持进行中）、
sail_result（run_end 事件；已有 sail_result 时再收到的 run_end 丢弃）；续写中同名物体的
再次尝试以 “名称#n” 记录，info.execution_id 为所属的执行。录像覆盖整条记录（从记录开始到 run_end），上限 GROUP_VIDEO_MAX_S。
实验二 VLA 先行（run_task.sh --vla）的两个调度进程使用同一 trial_id：前一个（VLA 先行）结束时转发 phase_end（不结束记录），
后一个（plan 执行与 Agent）的 run_start 续写到同一条记录，由它的 run_end 结束；后一个没有开始就退出时由 run_task.sh 补发 run_end。

坐标约定：图像坐标一律为原图（1280 × 960）像素；三维量为执行该物体的机械臂的基座系，单位 m。
"""

from __future__ import annotations

import base64
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

log = logging.getLogger("viz")
HERE = Path(__file__).resolve().parent
PAGE = HERE / "viz_page.html"
THUMB = (640, 480)                 # 保存的图像尺寸（原图 1280 × 960 的一半）
#: 页面按该表决定是否启用对应入口。command：在网页输入给模型的任务指令（POST /api/command，尚未接入）
CAPABILITIES = {"command": False}
# 头部录像的尺寸（宽, 高）。None：取头部相机第一帧的实际尺寸（实机为原图 1280 × 960），之后各帧与该尺寸一致时不缩放。
# 2026-12-04 起不再缩小到 640 × 480
VIDEO_SIZE: Optional[tuple] = None
VIDEO_FPS = 10                     # 头部录像的帧率
# libx264 的质量参数：数值越大文件越小、画质越低。18 为视觉无损（输出仍为 yuv420p、High profile）；不用无损编码（-qp 0）：
# 无损编码输出 High 4:4:4 Predictive，浏览器无法解码，7091 页面的播放器不能播放。2026-12-04 起由 28 改为 18
VIDEO_CRF = 18
# 同一次实验的记录（group）的头部录像时长上限 s：这类记录从 run_start 一直进行到 run_end（期间含 LLM 思考与 Agent 决策），
# 调度器异常退出、没有发出 run_end 时，录像只在下一次任务取代该记录时停止；超过上限即停止录制（info.truncated 为 true）。
# 单次 do 的记录不设上限。2026-12-01 移植续写记录时加入
GROUP_VIDEO_MAX_S = 3600.0
#: 腕部录像的相机名（robot_utils 的相机名，同时是录像文件名与 run.json 的 wrist_video 的键）
WRIST_CAMS = ("left_wrist", "right_wrist")
CAM_LABEL = {"head": "头部", "left_wrist": "左腕", "right_wrist": "右腕"}
MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".mp4": "video/mp4", ".webm": "video/webm"}
_X264: dict = {}                   # ffmpeg 路径 → 是否支持 libx264（检查结果缓存）


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return np.round(x.astype(float), 5).tolist()
    if isinstance(x, (np.floating, float)):
        return round(float(x), 5)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def contour(mask, eps: float = 2.0, max_pts: int = 160) -> list:
    """二值掩码最大连通域的外轮廓（简化后的多边形，原图像素坐标）；没有前景时返回 []。"""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return []
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), eps, True).reshape(-1, 2)
    if len(c) > max_pts:
        c = c[:: int(np.ceil(len(c) / max_pts))]
    return c.astype(int).tolist()


def cuboid_corners(centre, axis, length, width, height, n) -> np.ndarray:
    """立方体的 8 个顶点：前 4 个在底面，后 4 个在顶面，顺序一致（i 与 i + 4 为同一条竖棱）。"""
    n = np.asarray(n, float)
    a = np.asarray(axis, float) - (np.asarray(axis, float) @ n) * n
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    c = np.asarray(centre, float)
    base = [c + sa * 0.5 * length * a + sb * 0.5 * width * b for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return np.array(base + [p + float(height) * n for p in base])


def geom_from_calib(cal, gripper: Optional[dict] = None) -> dict:
    """页面三维视图用的几何常数。各臂：cam_p 为腕部相机光心相对 TCP 的位置、cam_R 为相机姿态（均在法兰系下表示，
    页面据此由帧记录中的 tcp / cam / cam_axis 反推夹爪姿态）；fov 为原图半视场角的正切 [水平, 竖直]；
    table_p / table_n 为该臂基座系下的桌面平面。gripper 为夹爪外形尺寸（m，由调用方给出）。"""
    arms = {}
    for arm, T in cal.T_flange_cam.items():
        K = cal.cams[f"{arm}_wrist"].K_for((1280, 960))
        arms[arm] = {"cam_p": T[:3, 3] - cal.tcp[arm], "cam_R": T[:3, :3], "fov": [640.0 / float(K[0, 0]), 480.0 / float(K[1, 1])],
                     "table_p": cal.table_p[arm], "table_n": cal.table_n[arm]}
    return jsonable({"arms": arms, "gripper": gripper or {}})


def ffmpeg_h264() -> Optional[str]:
    """支持 libx264 编码的 ffmpeg 可执行文件路径；没有时为 None。每次调用都重新查找可执行文件（安装 ffmpeg 后，
    下一次任务即改用 H.264，不需要重启服务），同一路径的编码器检查结果缓存。"""
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    if exe not in _X264:
        try:
            out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10).stdout
            _X264[exe] = "libx264" in out
        except Exception:  # noqa: BLE001
            _X264[exe] = False
    return exe if _X264[exe] else None


class CameraVideo:
    """一次任务中一路相机的录像（后台线程）；头部相机与两路腕部相机各用一个实例（2026-12-05 之前只录头部，类名为 HeadVideo）。

    - 文件：以相机名 name 命名（head.mp4、left_wrist.mp4、right_wrist.mp4；编码器日志 <name>_ffmpeg.log）。
    - 尺寸：size 为 None 时，开始编码前先读取一帧，以该帧的实际尺寸作为录像尺寸（ffmpeg 的 rawvideo 输入须预先给出 -s）；
      之后尺寸与之不同的帧缩放到该尺寸后写入，保证写入编码器的每帧尺寸一致。
    - 节拍：每 1 / fps 秒读取一次该相机的最新一帧，写入录像（尺寸与 size 一致时不缩放）。相机没有发布新帧时重复写入上一帧；
      写入落后于节拍时补写，使第 k 帧对应录像起始时刻 info["t0"] 之后 k / fps 秒（页面据此与任务时间线对齐）。
    - 编码：有支持 libx264 的 ffmpeg 时，录制期间写分段 MP4（<name>.part.mp4，服务异常退出时已写入的部分仍可播放），编码在独立的
      ffmpeg 进程中进行并调低优先级；结束后转封装为常规 MP4（<name>.mp4，索引在文件头，便于拖动与下载后播放）。
      没有 ffmpeg 时用 OpenCV 写 VP8 WebM（<name>.webm）。
    - 停止：stop() 只发出停止请求、立即返回；编码收尾完成后以最终的 info 调用 on_done(info)。录满 max_s 秒时自行停止（info.truncated）。
    - 任何错误只写日志并结束录像，不影响机械臂运动。
    """

    def __init__(self, source: Callable, run_dir: Path, on_done: Callable[[dict], None],
                 fps: int = VIDEO_FPS, size: Optional[tuple] = VIDEO_SIZE, encoder: Optional[str] = None,
                 max_s: Optional[float] = None, name: str = "head"):
        """source()：返回带 image（RGB）/ timestamp 的帧对象（robot_utils ColorFrame）或 RGB 数组。
        size：录像尺寸（宽, 高）；None 为该相机第一帧的实际尺寸。name：相机名（文件名与日志用）。
        encoder：None 为自动选择（libx264 优先）；"libx264" / "vp8" 为指定。max_s：录像时长上限 s（None 为不设上限）。"""
        self.source, self.dir, self.on_done = source, Path(run_dir), on_done
        self.name = re.sub(r"[^0-9A-Za-z_]", "_", str(name)) or "head"
        self.label = CAM_LABEL.get(self.name, self.name) + "录像"
        self.fps = int(fps)
        self.size: Optional[tuple] = None if size is None else (int(size[0]), int(size[1]))
        self.max_frames = None if max_s is None else max(1, int(float(max_s) * self.fps))
        self.exe = ffmpeg_h264() if encoder in (None, "libx264") else None
        if encoder == "libx264" and self.exe is None:
            raise RuntimeError("没有支持 libx264 的 ffmpeg")
        # 所有键在此给全：录像线程只改写已有的键，记录线程序列化 run.json 时字典长度不变
        self.info = {"file": f"{self.name}.part.mp4" if self.exe else f"{self.name}.webm", "encoder": "libx264" if self.exe else "vp8",
                     "fps": self.fps, "size": None if self.size is None else list(self.size), "t0": None, "frames": 0,
                     "repeated": 0, "missing": 0, "seconds": None, "recording": True, "error": None, "truncated": False}
        self._stop = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._writer = None
        self._log = None
        self._th = threading.Thread(target=self._run, daemon=True, name=f"{self.name}-video")
        self._th.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: Optional[float] = None) -> None:
        self._th.join(timeout)

    # ---- 内部 ----
    def _open(self) -> None:
        path = self.dir / self.info["file"]
        if self.exe:
            w, h = self.size
            cmd = [self.exe, "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-",
                   "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(VIDEO_CRF), "-pix_fmt", "yuv420p",
                   # 不用 B 帧：B 帧的显示延迟靠 MP4 编辑列表抵消，Chrome 不处理该偏移，画面会比时间线晚 2 帧（0.2 s）
                   "-bf", "0", "-g", str(2 * self.fps), "-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(path)]
            self._log = open(self.dir / f"{self.name}_ffmpeg.log", "wb")
            # 独立会话：终端的 Ctrl+C 不直接终止 ffmpeg；ffmpeg 在标准输入关闭时（录像结束或服务退出）写完文件后退出
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log,
                                          start_new_session=True)
            try:
                os.setpriority(os.PRIO_PROCESS, self._proc.pid, 10)     # 编码让位于控制与规划
            except (AttributeError, OSError):
                pass
        else:
            self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), float(self.fps), self.size)
            if not self._writer.isOpened():
                raise RuntimeError("OpenCV 无法写入 VP8 WebM")

    def _read(self):
        """该相机的最新一帧：(RGB 图像（相机输出的原始尺寸），相机时间戳或 None)。"""
        f = self.source()
        img, ts = (f.image, getattr(f, "timestamp", None)) if hasattr(f, "image") else (f, None)
        return np.ascontiguousarray(np.asarray(img)[..., :3]), ts

    def _to_bgr(self, rgb):
        """RGB 图像转为写入编码器的 BGR 图像；尺寸与 size 不同时先缩放到 size，相同时不缩放。"""
        if (rgb.shape[1], rgb.shape[0]) != self.size:
            rgb = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def _grab(self):
        """该相机的最新一帧：(BGR 图像（尺寸 size），相机时间戳或 None)。"""
        rgb, ts = self._read()
        return self._to_bgr(rgb), ts

    def _probe_size(self):
        """size 为 None 时确定录像尺寸：读取一帧，以其实际尺寸作为录像尺寸（宽、高各向下取偶数：yuv420p 要求宽高为偶数，
        实机 1280 × 960 不受影响），写入 info["size"]，返回该帧的 BGR 图像。读取失败时每隔 1 / fps 秒重试；重试期间收到停止
        请求时抛出 RuntimeError（不启动编码器，不生成录像文件）。"""
        warned = False
        while True:
            try:
                rgb, _ = self._read()
                break
            except Exception:  # noqa: BLE001
                if not warned:
                    log.exception("%s：读取相机失败，无法确定录像尺寸，每 %.1f s 重试", self.label, 1.0 / self.fps)
                    warned = True
                if self._stop.wait(1.0 / self.fps):
                    raise RuntimeError("停止录像前没有读到相机的图像，无法确定录像尺寸") from None
        h, w = rgb.shape[:2]
        self.size = (w - w % 2, h - h % 2)
        self.info["size"] = list(self.size)
        return self._to_bgr(rgb)

    def _write(self, bgr) -> None:
        if self._proc is not None:
            self._proc.stdin.write(bgr.tobytes())
        else:
            self._writer.write(bgr)

    def _run(self) -> None:
        info, k = self.info, 0
        try:
            first = self._probe_size() if self.size is None else None     # 须在启动编码器之前确定尺寸
            self._open()
            # 第 0 帧读取失败时写入的图像：确定尺寸时读到的帧；指定了 size 时为黑帧
            last = first if first is not None else np.zeros((self.size[1], self.size[0], 3), np.uint8)
            last_ts, warned = None, False
            t0 = time.time()
            info["t0"] = round(t0, 3)
            while True:
                due = int((time.time() - t0) * self.fps)               # 截至此刻应已写入的最后一帧的序号
                if k > due:
                    if self._stop.wait(max(0.0, t0 + k / self.fps - time.time())):
                        break
                    continue
                try:
                    cur, ts = self._grab()
                    if ts is not None and ts == last_ts:
                        info["repeated"] += 1                          # 相机没有发布新帧
                    last, last_ts = cur, ts
                except Exception:  # noqa: BLE001
                    info["missing"] += 1                               # 读取失败：重复写入上一帧
                    if not warned:
                        log.exception("%s：读取相机失败，重复写入上一帧", self.label)
                        warned = True
                self._write(last)
                k += 1
                while k <= due and (self.max_frames is None or k < self.max_frames):   # 落后于节拍（例如读取阻塞）：补写，保持时间对齐
                    self._write(last)
                    k += 1
                    info["repeated"] += 1
                info["frames"] = k
                if self._stop.is_set():                                # 至少写入一帧后才结束
                    break
                if self.max_frames is not None and k >= self.max_frames:
                    info["truncated"] = True                           # 达到时长上限（见 GROUP_VIDEO_MAX_S）
                    log.warning("%s达到时长上限 %.1f s，停止录制：%s", self.label, self.max_frames / self.fps, self.dir)
                    break
        except Exception as e:  # noqa: BLE001
            info["error"] = f"{type(e).__name__}: {e}"[:300]
            log.exception("%s中止（不影响任务执行）：%s", self.label, self.dir)
        finally:
            err = self._close()
            if err and not info["error"]:
                info["error"] = err
            info.update(frames=k, seconds=round(k / self.fps, 2), recording=False)
            try:
                self.on_done(dict(info))
            except Exception:  # noqa: BLE001
                log.exception("%s：写入录像信息失败", self.label)

    def _close(self) -> Optional[str]:
        """结束编码；H.264 时把分段 MP4 转封装为常规 MP4。返回错误说明，没有错误时为 None。"""
        err, rc = None, 0
        if self._writer is not None:
            self._writer.release()
        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                rc = self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                rc = self._proc.wait()
        if self._log is not None:
            self._log.close()
            p = self.dir / f"{self.name}_ffmpeg.log"
            text = p.read_text(errors="replace").strip() if p.exists() else ""
            if rc != 0:
                err = f"ffmpeg 退出码 {rc}：{text[-200:]}"
            if not text:
                p.unlink(missing_ok=True)
        part = self.dir / f"{self.name}.part.mp4"
        if self._proc is not None and rc == 0 and part.exists():
            final = self.dir / f"{self.name}.mp4"
            try:
                r = subprocess.run([self.exe, "-hide_banner", "-loglevel", "error", "-y", "-i", str(part), "-c", "copy",
                                    "-movflags", "+faststart", str(final)], capture_output=True, text=True, timeout=120)
                if r.returncode == 0 and final.exists():
                    part.unlink()
                    self.info["file"] = final.name
                else:
                    err = f"转封装失败（保留 {part.name}）：{r.stderr.strip()[-200:]}"
            except Exception as e:  # noqa: BLE001
                err = f"转封装失败（保留 {part.name}）：{type(e).__name__}: {e}"[:300]
        return err


HeadVideo = CameraVideo     # 旧名称（2026-12-05 之前只录头部相机）


class Recorder:
    def __init__(self, root: Path, legacy: Optional[Path] = None, source: Optional[dict] = None):
        """root：本份代码的回放目录（rb_server 传入 <代码目录>/replays），每次任务一个子目录 <日期_时分秒_类型>。
        legacy：旧版记录所在目录（其下 <会话>/runs/<时分秒_类型>/），只读列出与查看。
        source：记录来源（代码目录、主机名、输出目录），写入每次任务的 run.json，页面顶部显示；列表不显示其他代码目录产生的记录。"""
        self.root = Path(root)
        self.legacy = Path(legacy) if legacy is not None else None
        self.source = dict(source or {})
        self.preview_url: Optional[str] = None      # 相机预览网页：进行中的任务在页面上给出链接
        self.head_source: Optional[Callable] = None # 头部相机的最新一帧（见 CameraVideo）；None 时不录头部
        # 腕部相机名（WRIST_CAMS）→ 该相机的最新一帧；空时不录腕部。与头部录像同时开始、同时停止
        self.wrist_sources: dict = {}
        self.video_encoder: Optional[str] = None    # None：自动选择；"libx264" / "vp8"：指定
        self.video: Optional[CameraVideo] = None    # 进行中的头部录像
        self.wrist_videos: dict = {}                # 进行中的腕部录像：相机名 → CameraVideo
        self.geom: Optional[dict] = None            # 三维视图用的几何常数（rb_server 启动时设置，随每次任务写入 run.json）
        self.lock = threading.RLock()
        self.run: Optional[dict] = None             # 进行中（或最近一次）的任务
        self.frames: dict = {}                      # 物体 → 帧列表
        self.cur: Optional[str] = None              # 当前记录的物体
        self.version = 0
        # 同一次实验（SAIL 的 trial_id）的多次 do 与调度事件续写到同一条任务记录：rb_server 在 do 期间设置 group / exec_label
        self.group: Optional[str] = None
        self.exec_label: Optional[str] = None
        self.q: queue.Queue = queue.Queue(maxsize=400)
        threading.Thread(target=self._writer, daemon=True).start()

    # ---- 内部 ----
    def _writer(self):
        while True:
            path, img = self.q.get()
            try:
                small = cv2.resize(np.ascontiguousarray(img[..., :3]), THUMB, interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(path), cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
            except Exception:  # noqa: BLE001
                log.exception("写入图像失败：%s", path)

    def _image(self, rel: str, img) -> Optional[str]:
        if self.run is None or img is None:
            return None
        path = Path(self.run["dir"]) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.q.put_nowait((path, np.asarray(img)))
        except queue.Full:
            return None
        return rel

    def _bump(self):
        self.version += 1
        if self.run is not None:
            self.run["version"] = self.version

    def _save(self, final: bool = False):
        r = self.run
        if r is None:
            return
        d = Path(r["dir"])
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps(jsonable({k: v for k, v in r.items() if k != "dir"}), ensure_ascii=False))
        for name, fr in self.frames.items():
            (d / _safe(name)).mkdir(parents=True, exist_ok=True)
            (d / _safe(name) / "frames.json").write_text(json.dumps(jsonable(fr), ensure_ascii=False))

    def _guard(fn):  # noqa: N805  记录失败不影响运动
        def wrap(self, *a, **k):
            try:
                with self.lock:
                    return fn(self, *a, **k)
            except Exception:  # noqa: BLE001
                log.exception("记录失败：%s", fn.__name__)
                return None
        wrap.__name__ = fn.__name__
        return wrap

    # ---- 接口 ----
    def _grouped(self, group: Optional[str]) -> bool:
        return bool(group) and self.run is not None and self.run.get("group") == group

    def _supersede(self) -> None:
        """进行中的记录被新任务取代：结束它（同一次实验的记录也结束，不因调度仍在进行而保持进行中）。"""
        if self.run is not None and self.run.get("live"):
            self.run["sail_live"] = False
            self._end(None, "被新任务取代")

    @_guard
    def start_run(self, kind: str, title: str, request=None, instruction: Optional[str] = None) -> str:
        if self._grouped(self.group):
            # 同一次实验的后续执行（Agent 介入后的重试等）：续写到同一条记录，插入分隔标记，物体名重复时加后缀（obj_start）。
            # 头部录像不重新开始：录像覆盖整条记录（调度仍在进行时上一次 do 结束后没有停止录像，见 _end）
            r = self.run
            r["live"] = True
            t = round(time.time() - r["t0"], 3)
            r.setdefault("executions", []).append({"execution_id": self.exec_label, "kind": kind, "title": title, "t": t,
                                                   "request": jsonable(request)})
            r["events"].append({"kind": "execution_start", "src": "sail", "execution_id": self.exec_label, "title": title, "t": t})
            if instruction and not r.get("instruction"):
                r["instruction"] = instruction
            if r.get("request") is None:
                r["request"] = request
            self.cur = None
            self._bump()
            self._save()
            return r["id"]
        self._supersede()
        rid = self._new_run(kind, title, request, instruction, grouped=bool(self.group))
        if self.group:
            self.run["group"] = self.group
            self.run["executions"] = [{"execution_id": self.exec_label, "kind": kind, "title": title, "t": 0.0}]
            self._save()
        return rid

    def _new_run(self, kind: str, title: str, request=None, instruction: Optional[str] = None, grouped: bool = False) -> str:
        """新建一条记录（目录、run.json）并开始头部录像；grouped（同一次实验的记录）时录像带时长上限 GROUP_VIDEO_MAX_S。"""
        base = time.strftime("%Y%m%d_%H%M%S") + "_" + re.sub(r"[^0-9A-Za-z_]", "_", str(kind))
        d, n = self.root / base, 2
        while d.exists():                           # 同一秒内的第二个任务：加序号，不覆盖已有记录
            d, n = self.root / f"{base}_{n}", n + 1
        d.mkdir(parents=True)
        self.run = {"id": d.name, "dir": str(d), "kind": kind, "title": title, "t0": time.time(), "live": True, "request": request,
                    "instruction": instruction, "geom": self.geom, "source": self.source or None, "video": None, "wrist_video": None,
                    "plan": None, "scene": None, "objects": {}, "order": [], "events": [], "result": None, "version": 0}
        self.frames, self.cur = {}, None
        self._start_video(GROUP_VIDEO_MAX_S if grouped else None)
        self._bump()
        self._save()
        return d.name

    def _start_video(self, max_s: Optional[float] = None) -> None:
        """开始本次任务的录像：有头部相机来源时录头部（run.video），有腕部相机来源时各录一路（run.wrist_video）；
        某一路启动失败只写日志，不影响其他路与任务执行。max_s：时长上限 s（见 GROUP_VIDEO_MAX_S）。"""
        self.video, self.wrist_videos = None, {}
        rid, d = self.run["id"], Path(self.run["dir"])
        if self.head_source is not None:
            try:
                self.video = CameraVideo(self.head_source, d, lambda info: self._video_done(rid, d, info), encoder=self.video_encoder,
                                         max_s=max_s)
            except Exception:  # noqa: BLE001
                log.exception("头部录像启动失败（不影响任务执行）")
            else:
                self.run["video"] = self.video.info     # 录制期间随录像线程更新（recording 为 true）
        for cam, src in (self.wrist_sources or {}).items():
            try:
                v = CameraVideo(src, d, lambda info, cam=cam: self._video_done(rid, d, info, cam), encoder=self.video_encoder,
                                max_s=max_s, name=cam)
            except Exception:  # noqa: BLE001
                log.exception("%s录像启动失败（不影响任务执行）", CAM_LABEL.get(cam, cam))
                continue
            self.wrist_videos[cam] = v
            if self.run.get("wrist_video") is None:
                self.run["wrist_video"] = {}
            self.run["wrist_video"][cam] = v.info

    def _stop_video(self) -> None:
        """停止本次任务的全部录像（只发出停止请求；各路收尾完成后由 _video_done 写入最终信息）。"""
        if self.video is not None:
            self.video.stop()
            self.video = None
        for v in self.wrist_videos.values():
            v.stop()
        self.wrist_videos = {}

    def _video_done(self, rid: str, d: Path, info: dict, cam: str = "head") -> None:
        """一路录像收尾完成（录像线程调用）：把最终的录像信息写入该任务的记录（头部为 video，腕部为 wrist_video[cam]）；
        该任务可能已经结束或已被新任务取代。"""
        def put(r: dict, value) -> None:
            if cam == "head":
                r["video"] = value
            else:
                r["wrist_video"] = dict(r.get("wrist_video") or {}, **{cam: value})
        try:
            with self.lock:
                if self.run is not None and self.run["id"] == rid:
                    put(self.run, info)
                    self._bump()
                    self._save()
                    return
                p = d / "run.json"
                r = json.loads(p.read_text())
                put(r, jsonable(info))
                p.write_text(json.dumps(r, ensure_ascii=False))
        except Exception:  # noqa: BLE001
            log.exception("写入录像信息失败：%s", d)

    def active(self) -> bool:
        return self.run is not None and bool(self.run.get("live"))

    @_guard
    def scene(self, head_img, items: list):
        """头部图像与登记的物体：items 为 [{"name", "role", "contour", ...}]（原图像素坐标）。"""
        self.run["scene"] = {"image": self._image("head.jpg", head_img), "size": [1280, 960], "items": items, "paths": []}
        self._bump()
        self._save()

    @_guard
    def plan(self, plan: dict):
        old = self.run.get("plan")
        if old and len(self.run.get("executions") or []) > 1:
            # 续写的执行：合并到第一次的规划（顺序、臂、跳过的物体累加），任务开始时的规划时间仍取第一次的；各次原样存入 plans
            self.run.setdefault("plans", [old]).append(plan)
            merged = dict(old)
            merged["order"] = list(old.get("order") or []) + [k for k in plan.get("order") or [] if k not in (old.get("order") or [])]
            merged["arms"] = dict(old.get("arms") or {}, **(plan.get("arms") or {}))
            merged["skipped"] = list(old.get("skipped") or []) + list(plan.get("skipped") or [])
            merged["targets"] = dict(old.get("targets") or {}, **(plan.get("targets") or {}))
            plan = merged
        self.run["plan"] = plan
        for it in (self.run.get("scene") or {}).get("items", []):
            it.update({k: plan.get(k, {}).get(it["name"]) for k in ("arms",) if plan.get(k)})
        self._bump()
        self._save()

    @_guard
    def obj_start(self, key: str, arm: str, kind: str, info: dict):
        if key in self.run["objects"] and self.run["objects"][key].get("status") != "running":
            # 同名物体再次尝试（续写的执行中最常见）：加后缀（与 pickplace 的 “名称#n” 一致），保留之前各次的记录。
            # 此前同一记录中的同名物体覆盖上一次的记录（结果、事件与帧都丢失）
            base, n = key.split("#")[0], 2
            while f"{base}#{n}" in self.run["objects"]:
                n += 1
            key = f"{base}#{n}"
        if self.run.get("executions"):
            info = dict(info or {}, execution_id=self.run["executions"][-1].get("execution_id"))
        self.cur = key
        self.run["objects"][key] = {"key": key, "arm": arm, "kind": kind, "t0": time.time(), "status": "running", "info": info,
                                    "init": None, "events": [], "result": None, "n_frames": 0}
        if key not in self.run["order"]:
            self.run["order"].append(key)
        self.frames[key] = []
        self._bump()
        self._save()

    @_guard
    def obj_info(self, **kw):
        if self.cur:
            self.run["objects"][self.cur]["info"].update(kw)
            self._bump()

    @_guard
    def init(self, img, data: dict):
        """跟踪初始化：所用图像、候选点与得分、选中的掩码轮廓、头部预测投影。"""
        o = self.run["objects"].get(self.cur)
        if o is None:
            return
        k = sum(1 for e in o["events"] if e["kind"] == "init")
        data = dict(data, image=self._image(f"{_safe(self.cur)}/init{k}.jpg", img), t=round(time.time() - o["t0"], 3))
        o["init"] = data
        o["events"].append({"kind": "init", "t": data["t"], "ok": data.get("ok", True), "msg": data.get("msg", "")})
        self._bump()

    @_guard
    def frame(self, img, data: dict):
        fr = self.frames.get(self.cur)
        if fr is None:
            return
        data = dict(data, i=len(fr), image=self._image(f"{_safe(self.cur)}/f{len(fr):04d}.jpg", img))
        fr.append(jsonable(data))
        self.run["objects"][self.cur]["n_frames"] = len(fr)
        self._bump()

    def t_obj(self, ts: Optional[float] = None) -> float:
        """时刻 ts（缺省为当前）相对当前物体开始时刻的秒数（帧与事件共用的时间基准）。"""
        o = self.run["objects"].get(self.cur) if (self.run is not None and self.cur) else None
        t0 = o["t0"] if o else (self.run["t0"] if self.run is not None else time.time())
        return round((time.time() if ts is None else float(ts)) - t0, 3)

    @_guard
    def event(self, kind: str, **data):
        o = self.run["objects"].get(self.cur) if self.cur else None
        e = jsonable(dict(data, kind=kind, t=round(time.time() - (o["t0"] if o else self.run["t0"]), 3)))
        (o["events"] if o else self.run["events"]).append(e)
        self._bump()

    @_guard
    def path(self, uv: list, label: str, over=()):
        """头部图像上的搬运路径（原图像素坐标）。"""
        sc = self.run.get("scene")
        if sc is not None:
            sc["paths"].append({"uv": jsonable(uv), "label": label, "over": list(over), "obj": self.cur})
            self._bump()

    @_guard
    def obj_end(self, result: dict, status: str = "done"):
        o = self.run["objects"].get(self.cur)
        if o is None:
            return
        o.update({"result": jsonable(result), "status": status, "seconds": round(time.time() - o["t0"], 2)})
        self._bump()
        self._save()

    def _end(self, result, error):
        keep = False
        if self.run.get("group"):
            # 同一次实验：保留各次执行的结果；SAIL 调度仍在进行（sail_live）时记录保持“进行中”、头部录像继续，直到 run_end
            self.run.setdefault("results", []).append({"execution_id": (self.run.get("executions") or [{}])[-1].get("execution_id"),
                                                       "result": jsonable(result), "error": error})
            keep = bool(self.run.get("sail_live"))
        if not keep:
            self._stop_video()
        self.run.update({"live": keep, "result": jsonable(result), "error": error, "seconds": round(time.time() - self.run["t0"], 2)})
        for o in self.run["objects"].values():
            if o["status"] == "running":
                o["status"] = "failed" if error else "done"
        self._bump()
        self._save(final=True)

    @_guard
    def end_run(self, result=None, error=None):
        if self.run is not None and self.run.get("live"):
            self._end(result, error)

    @_guard
    def note(self, group: str, kind: str, data: Optional[dict] = None):
        """SAIL 调度事件（Code 执行与返回、Agent 决策与耗时、恢复结果、直控每一步、LLM 规划耗时）写入同一次实验 group 的任务记录
        （rb_server 的 rec_note 指令，不等待正在执行的 do）。run_start 时没有该实验的记录则新建（条件 a 没有 do，也由此产生记录），
        有则续写（VLA 先行之后的 plan 执行）；run_end 时结束记录并停止录像，记录已有 run_end 时丢弃。phase_end（VLA 先行结束）
        与其他事件只写入 events，不结束记录；没有该实验的记录时丢弃。"""
        data = dict(data or {})
        now = time.time()
        if not self._grouped(group):
            if kind != "run_start":
                return
            self._supersede()
            cond = data.get("condition")
            self._new_run("sail", f"条件 {cond}：{data.get('instruction') or ''}" if cond else "SAIL 调度", None, data.get("instruction"),
                          grouped=True)
            self.run.update({"group": group, "executions": [], "condition": cond})
        r = self.run
        if kind == "run_end" and r.get("sail_result") is not None:
            # 已经结束的实验：丢弃再次到达的 run_end（run_task.sh 退出时的补发，见 sail/run_task.sh 的 close_trial_record）
            return
        if kind == "run_start":
            r["sail_live"] = True
            r["live"] = True
            r["layout_id"] = data.get("layout_id")      # 布局编号（run_task.sh --layout-id；未给出时为 None），页面列表与总览显示
        e = jsonable(dict(data, kind=kind, src="sail", t=round(now - r["t0"], 3)))
        r["events"].append(e)
        if kind == "run_end":
            r["sail_live"] = False
            r["live"] = False
            r["seconds"] = round(now - r["t0"], 2)
            r["sail_result"] = e
            self._stop_video()
            for o in r["objects"].values():
                if o["status"] == "running":
                    o["status"] = "failed"
        self._bump()
        self._save(final=kind == "run_end")

    # ---- 读取（网页）----
    def live(self) -> dict:
        with self.lock:
            return {"id": self.run["id"] if self.run else None, "live": bool(self.run and self.run["live"]), "version": self.version}

    def run_json(self, rid: str) -> Optional[dict]:
        with self.lock:
            if self.run is not None and self.run["id"] == rid:
                return self._with_geom(json.loads(json.dumps(jsonable({k: v for k, v in self.run.items() if k != "dir"}))))
        d = self.run_dir(rid)
        if d is None or not (d / "run.json").exists():
            return None
        return self._with_geom(json.loads((d / "run.json").read_text()))

    def _with_geom(self, r: dict) -> dict:
        """没有记录几何常数的任务（2026-11-16 之前）用当前标定的常数显示，并标记 geom_fallback。"""
        if not r.get("geom") and self.geom:
            r["geom"], r["geom_fallback"] = self.geom, True
        return r

    def frames_json(self, rid: str, key: str, since: int = 0) -> list:
        with self.lock:
            if self.run is not None and self.run["id"] == rid and key in self.frames:
                return self.frames[key][since:]
        d = self.run_dir(rid)
        p = None if d is None else d / _safe(key) / "frames.json"
        return json.loads(p.read_text())[since:] if p is not None and p.exists() else []

    def run_dir(self, rid: str) -> Optional[Path]:
        """任务编号 → 记录目录。新编号 <日期_时分秒_类型> 在回放目录下；旧编号 <会话>__<时分秒_类型> 在 legacy/<会话>/runs/ 下。"""
        rid = rid or ""
        if "__" in rid:
            m = re.fullmatch(r"([0-9A-Za-z_.-]+?)__([0-9A-Za-z_]+)", rid)
            if not m or self.legacy is None:
                return None
            base = self.legacy.resolve()
            d = (base / m.group(1) / "runs" / m.group(2)).resolve()
        elif re.fullmatch(r"[0-9A-Za-z_]+", rid):
            base = self.root.resolve()
            d = (base / rid).resolve()
        else:
            return None
        return d if d.is_dir() and base in d.parents else None

    def source_info(self) -> dict:
        """记录来源（页面顶部显示）：代码目录、主机名、输出目录、回放目录、相机预览网页。"""
        return dict(self.source, replay_root=str(self.root), preview_url=self.preview_url)

    def runs(self) -> list:
        paths = list(self.root.glob("*/run.json"))
        if self.legacy is not None:
            paths += list(self.legacy.glob("*/runs/*/run.json"))
        mine = self.source.get("code_root")
        out = []
        for p in sorted(paths, key=_mtime, reverse=True)[:200]:
            try:
                r = json.loads(p.read_text())
            except Exception:  # noqa: BLE001
                continue
            src = (r.get("source") or {}).get("code_root")
            if mine and src and src != mine:        # 由其他代码目录产生（整个目录被拷贝时带过来的记录）：不列出
                continue
            objs = (r.get("objects") or {}).values()
            out.append({"id": r["id"], "title": r.get("title"), "kind": r.get("kind"), "t0": r.get("t0"), "live": r.get("live"),
                        "layout_id": layout_id(r),
                        "n_objects": len(r.get("objects") or {}), "error": r.get("error"), "seconds": r.get("seconds"),
                        "instruction": r.get("instruction"), "video": bool((r.get("video") or {}).get("file")),
                        "n_take": sum(1 for o in objs if o.get("kind") != "observe"),
                        "n_done": sum(1 for o in objs if o.get("kind") != "observe" and o.get("status") == "done")})
        with self.lock:
            if self.run is not None and self.run["live"] and not any(x["id"] == self.run["id"] for x in out):
                out.insert(0, {"id": self.run["id"], "title": self.run["title"], "kind": self.run["kind"], "t0": self.run["t0"], "live": True,
                               "layout_id": layout_id(self.run)})
        return out

    def export(self, rid: str) -> Optional[Path]:
        """把一次任务导出为单个自包含 HTML（图像以 data URI 内嵌）。返回文件路径。"""
        r = self.run_json(rid)
        d = self.run_dir(rid)
        if r is None or d is None:
            return None
        frames = {k: self.frames_json(rid, k) for k in r.get("objects", {})}
        images = {}
        for rel in _image_refs(r, frames):
            p = d / rel
            if p.exists():
                images[rel] = "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()
        v = (r.get("video") or {}).get("file")
        if v and (d / v).is_file():                 # 头部录像同样内嵌（导出文件相应增大）
            mime = MEDIA_TYPES.get(Path(v).suffix.lower(), "application/octet-stream")
            images[v] = f"data:{mime};base64," + base64.b64encode((d / v).read_bytes()).decode()
        page = PAGE.read_text(encoding="utf-8")
        blob = json.dumps({"run": r, "frames": frames, "images": images}, ensure_ascii=False).replace("</", "<\\/")
        page = page.replace("<!--EXPORT-->", f"<script>window.EXPORT = {blob};</script>")
        out = d / f"export_{r['id']}.html"
        out.write_text(page, encoding="utf-8")
        return out


def _safe(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_@.-]", "_", str(name))


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def layout_id(r: dict) -> Optional[str]:
    """一条记录的布局编号（SAIL 调度的 run_start 带来的 layout_id）：记录的 layout_id 字段（2026-12-04 起写入），
    更早的记录取 run_start 事件中的值；没有 run_start 或未给出布局编号时为 None。"""
    if r.get("layout_id") is not None:
        return r["layout_id"]
    return next((e.get("layout_id") for e in r.get("events") or () if e.get("kind") == "run_start"), None)


def _image_refs(r: dict, frames: dict) -> set:
    refs = set()
    if r.get("scene") and r["scene"].get("image"):
        refs.add(r["scene"]["image"])
    for o in (r.get("objects") or {}).values():
        if o.get("init") and o["init"].get("image"):
            refs.add(o["init"]["image"])
    for fr in frames.values():
        refs.update(f["image"] for f in fr if f.get("image"))
    return refs


class VizServer:
    """网页服务（独立线程，ThreadingHTTPServer）。"""

    def __init__(self, rec: Recorder, host: str = "0.0.0.0", port: int = 7091):
        self.rec = rec
        rec_ = rec

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # 不打印每个请求
                pass

            def _send(self, code, body: bytes, ctype: str, extra=None, cache: str = "no-store"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", cache)
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _json(self, obj, code=200):
                self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

            def _file(self, p: Path):
                """记录目录中的文件：按扩展名设置类型；支持单段 Range 请求（拖动录像进度条时浏览器按段读取）。"""
                size = p.stat().st_size
                ctype = MEDIA_TYPES.get(p.suffix.lower(), "application/octet-stream")
                # 已写入的图像不再变化；录像在录制期间仍在增长、结束时转封装
                cache = "no-cache" if ctype.startswith("video/") else "max-age=86400"
                start, end, code = 0, size - 1, 200
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
                if m and (m.group(1) or m.group(2)):
                    if m.group(1):
                        start = int(m.group(1))
                        end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                    else:
                        start = max(0, size - int(m.group(2)))
                    if start >= size or start > end:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    code = 206
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(end - start + 1))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", cache)
                if code == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                with open(p, "rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = f.read(min(1 << 16, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)

            def do_GET(self):  # noqa: N802
                try:
                    u = urlparse(self.path)
                    parts = [unquote(p) for p in u.path.strip("/").split("/") if p]
                    qs = parse_qs(u.query)
                    if not parts:
                        return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                    if parts == ["api", "runs"]:
                        return self._json(rec_.runs())
                    if parts == ["api", "live"]:
                        return self._json(rec_.live())
                    if parts == ["api", "capabilities"]:
                        return self._json(CAPABILITIES)
                    if parts == ["api", "source"]:
                        return self._json(rec_.source_info())
                    if len(parts) == 3 and parts[:2] == ["api", "run"]:
                        r = rec_.run_json(parts[2])
                        return self._json(r) if r is not None else self._json({"error": "没有该任务"}, 404)
                    if len(parts) == 5 and parts[:2] == ["api", "run"] and parts[3] == "frames":
                        since = int((qs.get("since") or ["0"])[0])
                        return self._json(rec_.frames_json(parts[2], parts[4], since))
                    if len(parts) == 4 and parts[:2] == ["api", "run"] and parts[3] == "export":
                        p = rec_.export(parts[2])
                        if p is None:
                            return self._json({"error": "没有该任务"}, 404)
                        return self._send(200, p.read_bytes(), "text/html; charset=utf-8",
                                          {"Content-Disposition": f'attachment; filename="{p.name}"'})
                    if len(parts) >= 3 and parts[0] == "files":
                        d = rec_.run_dir(parts[1])
                        p = None if d is None else (d / "/".join(parts[2:])).resolve()
                        if p is None or d not in p.parents or not p.is_file():
                            return self._json({"error": "没有该文件"}, 404)
                        return self._file(p)
                    return self._json({"error": "未知路径"}, 404)
                except (BrokenPipeError, ConnectionResetError):
                    return                                  # 浏览器中止了请求（拖动录像进度条时常见）
                except Exception as e:  # noqa: BLE001
                    log.exception("网页请求失败：%s", self.path)
                    return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

            def do_POST(self):  # noqa: N802
                u = urlparse(self.path)
                if u.path.strip("/") == "api/command":      # 预留：网页输入的任务指令交给模型决策后执行
                    return self._json({"error": "指令入口尚未接入模型：当前由 Claude Code 会话读图并下发任务"}, 501)
                return self._json({"error": "未知路径"}, 404)

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        log.info("任务查看网页已启动：http://<本机 IP>:%d/", port)
