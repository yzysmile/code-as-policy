"""SAM 3.1 分割服务与客户端。

服务端常驻加载 SAM 3.1（加载约 9 s，单张 1280×960 推理约 0.2 s），经 unix socket 接收请求；
客户端只依赖标准库与 OpenCV，供 rb_server 调用。两者运行在不同的 Python 环境中：
服务端用 ~/yp_ws/sam3/.venv（torch），rb_server 用 nero_calib 的环境。

启动服务（rb 上）：

    ./start_segment.sh                # 后台启动，日志 ../logs/segment_stdout.log
    ~/yp_ws/sam3/.venv/bin/python segment.py serve --help

命令行调用（任意带 OpenCV 的环境）：

    python segment.py query <图像> --text "cup"
    python segment.py query <图像> --point 605 660

请求（一行 JSON）：{"image": 路径, "text": 文本或 null, "points": [[u, v], ...], "neg_points": [[u, v], ...],
"out_dir": 掩码输出目录, "prob_thresh": 0.5}。text 与 points 至少给一个；同时给出时分别执行，结果合并返回。
响应：{"ok": true, "data": {"instances": [{"prompt": "text" | "point", "score", "area_px", "box_xyxy",
"mask_png"}], "seconds"}}。文本提示返回该概念的全部实例，点提示返回 1 个实例。

服务端缺省启用三项低延迟优化（见 Segmenter），结果与关闭时逐像素一致；出现问题时用环境变量 LLM_GRASP_SAM_FAST=0
或 serve --no-fast 关闭（例如 LLM_GRASP_SAM_FAST=0 ./start_segment.sh）。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import socket
import time
from pathlib import Path
from typing import List, Optional, Sequence

SOCK = "/tmp/llm_grasp_sam.sock"
DEFAULT_CKPT = Path.home() / "yp_ws/sam3/checkpoints/sam3.1/sam3.1_multiplex.pt"
POINT_OBJ_ID = 1000
FAST_ENV = "LLM_GRASP_SAM_FAST"     # 设为 0 时关闭 Segmenter 的低延迟优化（与 serve --no-fast 相同）
SESSION_IDLE_S = 60.0               # 复用的单张图像会话空闲超过该时长 s 即关闭，并释放缓存的 ViT 输出


# ---------------------------------------------------------------------- #
# 客户端
# ---------------------------------------------------------------------- #
class SegmentError(RuntimeError):
    pass


def request(image: str, text: Optional[str] = None, points: Optional[Sequence[Sequence[float]]] = None,
            neg_points: Optional[Sequence[Sequence[float]]] = None, out_dir: Optional[str] = None,
            prob_thresh: float = 0.5, sock: str = SOCK, timeout: float = 30.0, each: bool = False) -> dict:
    """向分割服务发送一次请求，返回响应的 data 字段。服务未启动或推理失败时抛出 SegmentError。

    each=True：points 中每个点作为单独的物体（一次图像编码），按点的顺序返回各自的实例（没有掩码的点面积为 0）。"""
    req = {"image": str(image), "text": text, "points": [list(map(float, p)) for p in (points or [])],
           "neg_points": [list(map(float, p)) for p in (neg_points or [])], "out_dir": out_dir,
           "prob_thresh": prob_thresh, "each": bool(each)}
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(sock)
            s.sendall((json.dumps(req) + "\n").encode())
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
    except OSError as e:
        raise SegmentError(f"无法连接分割服务 {sock}（先在 rb 上运行 ./start_segment.sh）：{e}") from e
    resp = json.loads(buf)
    if not resp.get("ok"):
        raise SegmentError(f"分割失败：{resp.get('error')}")
    return resp["data"]


def _call(req: dict, sock: str, timeout: float) -> dict:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(sock)
            s.sendall((json.dumps(req) + "\n").encode())
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
    except OSError as e:
        raise SegmentError(f"无法连接分割服务 {sock}（先在 rb 上运行 ./start_segment.sh）：{e}") from e
    resp = json.loads(buf)
    if not resp.get("ok"):
        raise SegmentError(f"分割失败：{resp.get('error')}")
    return resp["data"]


def track_start(image: str, points: Sequence[Sequence[float]], n_frames: int = 150, out_dir: Optional[str] = None,
                sock: str = SOCK, timeout: float = 60.0) -> dict:
    """开始一个逐帧跟踪会话：image 为第 0 帧，points 中每个元素对应一个被跟踪的物体：一个点 [u, v]，
    或同一物体上的多个点 [[u, v], ...]（联合提示；单个点落在物体表面的局部结构上时只会跟到该局部）。

    返回 {"sid", "masks": [第 0 帧各物体的掩码 png 路径或 None, ...], "seconds"}。会话最多处理 n_frames 帧。
    同一时刻只能有一个跟踪会话；开始新会话会结束上一个。
    """
    return _call({"op": "track_start", "image": str(image),
                  "points": [[list(map(float, q)) for q in p] if isinstance(p[0], (list, tuple)) else list(map(float, p)) for p in points],
                  "n_frames": int(n_frames), "out_dir": out_dir}, sock, timeout)


def track_step(sid: str, image: str, sock: str = SOCK, timeout: float = 10.0) -> dict:
    """送入下一帧，返回 {"index", "masks": [各物体的掩码 png 路径；该帧没有跟到的物体为 None], "seconds"}。"""
    return _call({"op": "track_step", "sid": sid, "image": str(image)}, sock, timeout)


def track_stop(sid: str, sock: str = SOCK, timeout: float = 10.0) -> dict:
    return _call({"op": "track_stop", "sid": sid}, sock, timeout)


def load_masks(data: dict) -> List[dict]:
    """读取响应中各实例的掩码文件，返回带 mask（H×W bool）的实例列表。"""
    import cv2
    import numpy as np

    out = []
    w, h = data.get("size") or (1280, 960)
    for inst in data["instances"]:
        if inst.get("mask_png") is None:                    # each 模式下没有掩码的点
            out.append({**inst, "mask": np.zeros((h, w), bool)})
            continue
        m = cv2.imread(inst["mask_png"], cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise SegmentError(f"无法读取掩码 {inst['mask_png']}")
        out.append({**inst, "mask": m > 0})
    return out


# ---------------------------------------------------------------------- #
# 服务端
# ---------------------------------------------------------------------- #
class _ViTCache:
    """detector.backbone.forward_image 的单条目缓存：输入张量与上一次逐元素相等（torch.equal）时直接返回上一次的输出。

    只在 on=True 时生效（Segmenter 只在单张图像请求执行提示期间打开），逐帧跟踪的调用不经过缓存。
    文本提示的 add_prompt 内部先 reset_state（清空会话的 feature_cache），同一张图像的每个文本提示都会重新运行 ViT；
    同一文件解码、缩放后的输入张量逐元素相同，ViT 前向是确定的，缓存的输出与重新计算的输出相同。"""

    def __init__(self, backbone):
        self.f = backbone.forward_image
        self.on = False
        self.key = self.val = None
        backbone.forward_image = self

    def __call__(self, image, *args, **kwargs):
        import torch

        if not self.on or args or kwargs:
            return self.f(image, *args, **kwargs)
        k = self.key
        if k is not None and k.shape == image.shape and k.dtype == image.dtype and k.device == image.device \
                and torch.equal(k, image):
            return self.val
        self.key = self.val = None                          # 先释放旧条目，显存中最多保留一份
        out = self.f(image)
        self.key, self.val = image.detach().clone(), out
        return out

    def clear(self) -> None:
        self.key = self.val = None


class Segmenter:
    """SAM 3.1 的单张图像封装。官方只发布视频模型权重，这里把一张图像作为 1 帧视频会话处理。

    低延迟模式（fast=True，缺省）：三项优化，均不改变推理输入与结果。依据 2026-11-25 在 rb（RTX 4090）上的实测
    （1280×960 头部图像，现有做法每个请求约 210 ms：init_state 解码 PNG 26 ms、ViT 主干 69 ms、文本编码与检测、分割等其余推理
    约 30 ms、close_session 中的 gc.collect() 65 ms，其余约 20 ms 为取尺寸与写 PNG）：
      ① gc.freeze：模型加载后把已有对象移出分代回收，close_session（含 gc.collect()）从 66.6 ms 降到 0.35 ms；
         会话产生的循环引用仍被回收。
      ② ViT 输出缓存（_ViTCache）：同一张图像的第 2 个及以后的文本提示不再运行 ViT。
      ③ 同一图像复用会话：同一文件（路径、mtime、大小均相同）的单张图像请求共用一个会话，请求结束时删除会话中的全部物体
         （remove_object），不关闭会话；点提示直接复用会话内的主干与检测结果（实测约 6 ms）。必须删除物体：_postprocess_output
         对会话中的全部物体施加互斥约束，残留的物体会改变后续提示的掩码。换图像、开始逐帧跟踪、空闲超过 idle_s 时关闭会话
         并清空 ViT 缓存。
    实测（经 socket，含客户端读回 PNG）：220418 任务头部登记的 20 次请求 4.24 s → 0.73 s；同一图像第 2 个及以后的请求
    文本约 30~55 ms、点约 20 ms，换图像后的第 1 个请求约 150 ms。与关闭优化时逐像素一致（实例数、得分、外接框、掩码均相同）：
    88 个提示（3 张头部图像，含 220418 的原始请求序列与负点提示）、5 个 each 请求、5 轮 × 20 次 220418 请求、
    “复用会话 → track_start → 30 帧 track_step（中途插入一次单帧请求）→ track_stop → 单帧请求”中的单帧结果与 30 帧跟踪掩码。
    额外显存（torch 已分配）：复用会话约 270 MB、ViT 缓存约 120 MB，单个请求的峰值 5782 → 5900 MB；关闭会话后回到原值。
    """

    def __init__(self, checkpoint: str, fast: bool = True, idle_s: float = SESSION_IDLE_S):
        import contextlib
        import io

        import torch
        from sam3.model_builder import build_sam3_multiplex_video_predictor

        self.torch = torch
        with contextlib.redirect_stdout(io.StringIO()):       # 构建时打印很长的权重键名列表
            self.predictor = build_sam3_multiplex_video_predictor(
                checkpoint_path=checkpoint, use_fa3=False, async_loading_frames=False)
        self.fast, self.idle_s = bool(fast), float(idle_s)
        self._reuse = None          # 复用的会话：{"key": (路径, mtime_ns, 大小), "sid", "size": (w, h), "t": 最近使用时刻}
        self._vit = _ViTCache(self.predictor.model.detector.backbone) if self.fast else None
        if self.fast:
            gc.collect()
            gc.freeze()

    def _start_session(self, image_path: str) -> str:
        """创建单帧会话。

        sam3 提交 f1647e8 的两处缺陷在此绕过：Sam3BasePredictor.start_session 向 init_state 传入 multiplex 模型
        不接受的 offload_state_to_cpu；_build_sam2_output 在 cached_frame_outputs 缺少当前帧条目时丢弃首个点提示的掩码。
        """
        import uuid

        with self.torch.inference_mode():
            state = self.predictor.model.init_state(
                resource_path=image_path, offload_video_to_cpu=False, async_loading_frames=False)
        state.setdefault("cached_frame_outputs", {}).setdefault(0, {})
        sid = str(uuid.uuid4())
        now = time.time()
        self.predictor._all_inference_states[sid] = {
            "state": state, "session_id": sid, "start_time": now, "last_use_time": now}
        return sid

    # ---- 低延迟模式：复用的单张图像会话 ----
    @staticmethod
    def _file_key(image_path: str):
        try:
            s = os.stat(image_path)
        except OSError:
            return None
        return image_path, s.st_mtime_ns, s.st_size

    def _cached_session(self, key):
        """fast 时返回该文件的复用会话 (sid, (w, h))；没有或文件不同时关闭旧会话并返回 None。"""
        r = self._reuse
        if r is not None and key is not None and r["key"] == key:
            r["t"] = time.time()
            return r["sid"], r["size"]
        self.release_cached()
        return None

    def release_cached(self) -> bool:
        """关闭复用的会话并清空 ViT 缓存。返回是否关闭了会话。"""
        r, self._reuse = self._reuse, None
        if self._vit is not None:
            self._vit.clear()
        if r is None:
            return False
        self.predictor.handle_request(dict(type="close_session", session_id=r["sid"]))
        return True

    def expire_idle(self) -> bool:
        """复用的会话空闲超过 idle_s 时关闭（由服务主循环在两次请求之间调用）。返回是否关闭了会话。"""
        if self._reuse is not None and time.time() - self._reuse["t"] > self.idle_s:
            return self.release_cached()
        return False

    def _clear_objects(self, sid: str) -> None:
        """删除会话中的全部物体（不生成输出），保留图像与主干、检测结果的缓存，下一个请求的结果与新建会话相同。"""
        import numpy as np

        st = self.predictor._all_inference_states[sid]["state"]
        ids = st["tracker_metadata"].get("obj_ids_all_gpu", None)
        with self.torch.inference_mode():
            for oid in ([] if ids is None else np.asarray(ids).tolist()):
                self.predictor.model.remove_object(st, int(oid), frame_idx=None, is_user_action=False)
        st.setdefault("cached_frame_outputs", {}).setdefault(0, {})    # 见 _start_session

    def _end_request(self, sid: str, ok: bool) -> None:
        """请求结束：复用的会话删除全部物体后保留；其余情况（未启用、请求失败、删除失败）关闭会话。"""
        if self._vit is not None:
            self._vit.on = False
        if ok and self._reuse is not None and self._reuse["sid"] == sid:
            try:
                self._clear_objects(sid)
                return
            except Exception:  # noqa: BLE001  删除失败时关闭会话，下一个请求新建
                pass
        if self._reuse is not None and self._reuse["sid"] == sid:
            self.release_cached()
        else:
            self.predictor.handle_request(dict(type="close_session", session_id=sid))

    def run(self, req: dict) -> dict:
        import cv2
        import numpy as np

        torch = self.torch
        if req.get("op") in ("track_start", "track_step", "track_stop"):
            if req["op"] == "track_start":
                self.release_cached()                       # 跟踪期间不保留单张图像会话与 ViT 缓存（跟踪本身从不经过缓存）
            return getattr(self, req["op"])(req)
        image_path = str(Path(req["image"]).expanduser().resolve())
        key = self._file_key(image_path) if self.fast else None
        cached = self._cached_session(key) if self.fast else None
        if cached is None:
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"无法读取图像 {image_path}")
            h, w = img.shape[:2]
        else:
            w, h = cached[1]                                # 复用会话时不再为取尺寸解码一次 PNG（约 10 ms）
        text, points, neg = req.get("text"), req.get("points") or [], req.get("neg_points") or []
        if not text and not points:
            raise ValueError("text 与 points 至少给一个")
        thresh = float(req.get("prob_thresh") or 0.5)
        out_dir = Path(req.get("out_dir") or Path(image_path).parent)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        t0 = time.perf_counter()
        results = []
        if cached is not None:
            sid = cached[0]
        else:
            sid = self._start_session(image_path)
            if self.fast and key is not None:
                self._reuse = {"key": key, "sid": sid, "size": (w, h), "t": time.time()}
        if self._vit is not None:
            self._vit.on = True
        ok = False
        try:
            if text:
                out = self.predictor.handle_request(dict(
                    type="add_prompt", session_id=sid, frame_index=0, text=text, output_prob_thresh=thresh))["outputs"]
                results.append(("text", out))
            if points and req.get("each"):
                for k, (x, y) in enumerate(points):
                    out = self.predictor.handle_request(dict(
                        type="add_prompt", session_id=sid, frame_index=0, obj_id=POINT_OBJ_ID + k,
                        points=torch.tensor([[x / w, y / h]], dtype=torch.float32), point_labels=torch.tensor([1], dtype=torch.int32),
                        output_prob_thresh=thresh))["outputs"]
                results.append(("each", out))
            elif points:
                rel = [[x / w, y / h] for x, y in list(points) + list(neg)]
                labels = [1] * len(points) + [0] * len(neg)
                out = self.predictor.handle_request(dict(
                    type="add_prompt", session_id=sid, frame_index=0,
                    points=torch.tensor(rel, dtype=torch.float32),
                    point_labels=torch.tensor(labels, dtype=torch.int32),
                    obj_id=POINT_OBJ_ID, output_prob_thresh=thresh))["outputs"]
                results.append(("point", out))
            ok = True
        finally:
            self._end_request(sid, ok)                      # 输出已是 numpy 数组，删除物体或关闭会话不影响 results
        instances = []
        for kind, out in results:
            masks = np.asarray(out["out_binary_masks"]).astype(bool)
            if masks.ndim == 4:
                masks = masks[:, 0]
            ids = np.asarray(out["out_obj_ids"]).tolist()
            probs = np.asarray(out.get("out_probs", np.full(len(ids), np.nan))).tolist()
            keep = list(range(len(ids)))
            if kind == "point":
                keep = [i for i, oid in enumerate(ids) if oid == POINT_OBJ_ID] or keep
            if kind == "each":                                  # 按点的顺序输出；没有掩码的点给出面积 0 的实例
                keep = [ids.index(POINT_OBJ_ID + k) if POINT_OBJ_ID + k in ids else -1 for k in range(len(points))]
            for i in keep:
                if i < 0:
                    instances.append({"prompt": kind, "score": 0.0, "area_px": 0, "box_xyxy": [0, 0, 0, 0], "mask_png": None})
                    continue
                m = masks[i]
                ys, xs = np.nonzero(m)
                if len(xs) == 0:
                    if kind == "each":
                        instances.append({"prompt": kind, "score": 0.0, "area_px": 0, "box_xyxy": [0, 0, 0, 0], "mask_png": None})
                    continue
                path = out_dir / f"{stem}_sam_{kind}_{len(instances)}.png"
                cv2.imwrite(str(path), m.astype(np.uint8) * 255)
                instances.append({"prompt": kind, "score": round(float(probs[i]), 4), "area_px": int(m.sum()),
                                  "box_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                                  "mask_png": str(path)})
        torch.cuda.synchronize()
        return {"instances": instances, "size": [w, h], "seconds": round(time.perf_counter() - t0, 3)}


def _tracking_methods():
    """逐帧跟踪（Segmenter 的方法，定义在类外以保持单张图像部分不变）。

    SAM 3.1 的视频接口要求会话开始时整段视频已存在，并按 16 帧成批输出、预读 15 帧。这里用占位帧初始化会话，
    每一帧在取结果之前才写入图像张量，并在调用期间临时改用以下设置（调用结束后恢复，不影响单张图像请求）：
        postprocess_batch_size = batched_grounding_batch_size = 1      取消成批
        hotstart_delay = 0                                             取消预读
        run_backbone_and_detection 强制走成批分支（批大小 1）           点提示物体不预读下一帧
        每一帧预置 cached_frame_outputs 条目                           点提示物体的掩码不被丢弃
    2026-11-12 实测（RTX 4090）：1 个物体每帧约 106 ms，2 个物体约 123 ms。
    """
    import contextlib

    @contextlib.contextmanager
    def realtime(self):
        m = self.predictor.model
        saved = {k: getattr(m, k) for k in ("postprocess_batch_size", "batched_grounding_batch_size", "hotstart_delay",
                                            "hotstart_unmatch_thresh", "hotstart_dup_thresh")}
        rbd = m.run_backbone_and_detection

        def no_lookahead(*a, **kw):
            kw["use_batched_grounding"] = True
            kw["batched_grounding_batch_size"] = 1
            return rbd(*a, **kw)

        m.postprocess_batch_size = m.batched_grounding_batch_size = 1
        m.hotstart_delay = m.hotstart_unmatch_thresh = m.hotstart_dup_thresh = 0
        m.run_backbone_and_detection = no_lookahead
        try:
            yield
        finally:
            for k, v in saved.items():
                setattr(m, k, v)
            m.run_backbone_and_detection = rbd

    def _write(self, tr, index, image_path):
        import cv2
        import torch

        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图像 {image_path}")
        T = tr["T"]
        size = T.shape[-1]
        x = torch.from_numpy(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (size, size))).to(T.device).permute(2, 0, 1)
        with torch.inference_mode():
            T[index] = ((x.float() / 255.0 - 0.5) / 0.5).to(T.dtype)
        return img.shape[:2]

    def _masks(self, tr, out, index):
        import cv2
        import numpy as np

        mk = np.asarray(out["out_binary_masks"]).astype(bool)
        if mk.ndim == 4:
            mk = mk[:, 0]
        ids = np.asarray(out["out_obj_ids"]).tolist()
        paths = []
        for k in range(tr["n_obj"]):
            oid = POINT_OBJ_ID + k
            if oid in ids and mk[ids.index(oid)].any():
                path = tr["out_dir"] / f"track_{tr['sid'][:8]}_{index:04d}_{k}.png"
                cv2.imwrite(str(path), mk[ids.index(oid)].astype(np.uint8) * 255)
                paths.append(str(path))
            else:
                paths.append(None)
        return paths

    def track_start(self, req):
        import uuid

        import numpy as np
        import torch
        from PIL import Image

        if getattr(self, "_track", None) is not None:
            self.track_stop({"sid": self._track["sid"]})
        t0 = time.perf_counter()
        n = max(2, int(req.get("n_frames") or 150))
        first = Image.open(req["image"]).convert("RGB")
        blank = Image.fromarray(np.zeros((first.height, first.width, 3), np.uint8))
        with torch.inference_mode():
            state = self.predictor.model.init_state(resource_path=[first] + [blank] * (n - 1), offload_video_to_cpu=False,
                                                    async_loading_frames=False)
        for t in range(n):
            state.setdefault("cached_frame_outputs", {}).setdefault(t, {})
        sid = str(uuid.uuid4())
        now = time.time()
        self.predictor._all_inference_states[sid] = {"state": state, "session_id": sid, "start_time": now, "last_use_time": now}
        out_dir = Path(req.get("out_dir") or Path(req["image"]).parent)
        out_dir.mkdir(parents=True, exist_ok=True)
        tr = {"sid": sid, "T": state["input_batch"].img_batch.tensors, "n": n, "index": 0, "n_obj": len(req["points"]),
              "out_dir": out_dir, "size": (first.width, first.height)}
        w, h = tr["size"]
        with realtime(self):
            for k, pk in enumerate(req["points"]):
                pts = pk if isinstance(pk[0], (list, tuple)) else [pk]
                self.predictor.handle_request(dict(
                    type="add_prompt", session_id=sid, frame_index=0, obj_id=POINT_OBJ_ID + k,
                    points=torch.tensor([[u / w, v / h] for u, v in pts], dtype=torch.float32),
                    point_labels=torch.tensor([1] * len(pts), dtype=torch.int32)))
            tr["gen"] = self.predictor.handle_stream_request(dict(
                type="propagate_in_video", session_id=sid, propagation_direction="forward", start_frame_index=0))
            r = next(tr["gen"])
        self._track = tr
        torch.cuda.synchronize()
        return {"sid": sid, "index": 0, "masks": _masks(self, tr, r["outputs"], 0), "seconds": round(time.perf_counter() - t0, 3)}

    def track_step(self, req):
        import torch

        tr = getattr(self, "_track", None)
        if tr is None or tr["sid"] != req["sid"]:
            raise ValueError("没有该跟踪会话（已结束或被新会话取代）")
        if tr["index"] + 1 >= tr["n"]:
            raise ValueError(f"跟踪会话已处理 {tr['n']} 帧，达到上限")
        t0 = time.perf_counter()
        tr["index"] += 1
        _write(self, tr, tr["index"], req["image"])
        with realtime(self):
            r = next(tr["gen"])
        torch.cuda.synchronize()
        return {"index": tr["index"], "masks": _masks(self, tr, r["outputs"], tr["index"]), "seconds": round(time.perf_counter() - t0, 3)}

    def track_stop(self, req):
        tr = getattr(self, "_track", None)
        if tr is not None and tr["sid"] == req["sid"]:
            self._track = None
            tr["gen"].close()
            self.predictor.handle_request(dict(type="close_session", session_id=tr["sid"]))
            return {"frames": tr["index"] + 1}
        return {"frames": 0}

    return track_start, track_step, track_stop


Segmenter.track_start, Segmenter.track_step, Segmenter.track_stop = _tracking_methods()


def serve(args) -> None:
    import logging
    import os
    import signal
    import socketserver
    import traceback

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s segment: %(message)s")
    log = logging.getLogger("segment")
    logging.getLogger("sam3.model.multiplex_utils").setLevel(logging.WARNING)   # 复用会话删除点提示物体时每次打印 3 行 INFO
    t0 = time.time()
    fast =not args.no_fast and os.environ.get(FAST_ENV, "1").strip() != "0"
    seg = Segmenter(args.checkpoint, fast=fast, idle_s=args.idle_close)
    log.info("SAM 3.1 已加载，耗时 %.1f s，权重 %s；低延迟优化%s", time.time() - t0, args.checkpoint,
             f"已启用（复用会话空闲 {args.idle_close:.0f} s 后关闭）" if fast else "已关闭")

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                req = json.loads(self.rfile.readline())
                resp = {"ok": True, "data": seg.run(req)}
                if req.get("op"):
                    if req["op"] != "track_step":
                        log.info("%s %s → %s", req["op"], req.get("image") or req.get("sid"), {k: v for k, v in resp["data"].items() if k != "masks"})
                else:
                    log.info("%s text=%r points=%s → %d 个实例，%.3f s", req.get("image"), req.get("text"),
                             req.get("points"), len(resp["data"]["instances"]), resp["data"]["seconds"])
            except Exception as e:  # noqa: BLE001
                log.warning("请求失败：%s", traceback.format_exc())
                resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            self.wfile.write((json.dumps(resp, ensure_ascii=False) + "\n").encode())

    class Server(socketserver.UnixStreamServer):
        def service_actions(self):                  # serve_forever 每 0.5 s 及每个请求之后调用（与请求同一线程）
            try:
                if seg.expire_idle():
                    log.info("复用的单张图像会话空闲超过 %.0f s，已关闭", seg.idle_s)
            except Exception:  # noqa: BLE001
                log.warning("关闭空闲会话失败：%s", traceback.format_exc())

    if os.path.exists(args.sock):
        os.unlink(args.sock)
    server = Server(args.sock, Handler)                             # 单线程：请求串行执行
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    log.info("监听 %s", args.sock)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            seg.release_cached()
        except Exception:  # noqa: BLE001
            pass
        server.server_close()
        if os.path.exists(args.sock):
            os.unlink(args.sock)
        log.info("服务已退出")


def main() -> None:
    ap = argparse.ArgumentParser(description="SAM 3.1 分割服务与客户端。")
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("serve", help="启动分割服务（需在 ~/yp_ws/sam3/.venv 环境中运行）")
    s.add_argument("--checkpoint", default=str(DEFAULT_CKPT), help="SAM 3.1 权重文件路径")
    s.add_argument("--sock", default=SOCK, help="unix socket 路径")
    s.add_argument("--no-fast", action="store_true",
                   help=f"关闭低延迟优化（gc.freeze、ViT 输出缓存、同一图像复用会话），回退到每个请求新建会话；"
                        f"也可设环境变量 {FAST_ENV}=0")
    s.add_argument("--idle-close", type=float, default=SESSION_IDLE_S,
                   help=f"复用的单张图像会话空闲超过该时长（s）即关闭并释放缓存，缺省 {SESSION_IDLE_S:.0f}")
    q = sub.add_parser("query", help="向已启动的服务发送一次分割请求并打印结果")
    q.add_argument("image", help="图像路径（png / jpg）")
    q.add_argument("--text", help="文本提示（英文短语，例如 \"cup\"）")
    q.add_argument("--point", nargs=2, type=float, action="append", metavar=("U", "V"), help="正样本点像素坐标，可重复")
    q.add_argument("--neg-point", nargs=2, type=float, action="append", metavar=("U", "V"), help="负样本点像素坐标，可重复")
    q.add_argument("--out-dir", default=None, help="掩码输出目录，缺省为图像所在目录")
    q.add_argument("--sock", default=SOCK, help="unix socket 路径")
    args = ap.parse_args()
    if args.mode == "serve":
        serve(args)
    else:
        data = request(args.image, args.text, args.point, args.neg_point, args.out_dir, sock=args.sock)
        print(json.dumps(data, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
