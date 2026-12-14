"""viz.py 的离线测试：回放目录与任务编号、旧版记录的读取、来源过滤、头部与腕部录像（H.264 / VP8）、记录文件的 Range 请求与导出。

运行（rb/ 目录下，约 10 s；不需要机械臂与 robot_utils）：
  uv run --no-project --python 3.11 --with numpy --with opencv-python-headless --with pytest python -m pytest test_viz.py -q
H.264 的用例需要本机有支持 libx264 的 ffmpeg，没有时跳过；录像用例按真实时间计帧数，运行期间临时卸下虚拟时钟（sim_clock.suspended）。
"""

from __future__ import annotations

import http.client
import json
import shutil
import subprocess
import threading
import time

import cv2
import numpy as np
import pytest

import sim_clock
import viz


@pytest.fixture
def real_clock():
    """录像的帧数按真实时间计：用例期间卸下虚拟时钟（conftest 缺省安装），结束后重新安装。"""
    with sim_clock.suspended():
        yield


real_time = pytest.mark.usefixtures("real_clock")


class Frame:
    """与 robot_utils ColorFrame 相同的字段。"""

    def __init__(self, image, timestamp):
        self.image, self.timestamp = image, timestamp


def camera(stall_at=None, stall_s=0.0):
    """合成头部相机：每次读取返回一帧新图像（亮度递增）；第 stall_at 次读取阻塞 stall_s 秒（模拟读取卡顿）。"""
    n = {"i": 0}

    def get():
        n["i"] += 1
        if n["i"] == stall_at:
            time.sleep(stall_s)
        return Frame(np.full((960, 1280, 3), (n["i"] * 9) % 256, np.uint8), time.time())
    return get


def recorder(tmp_path, code_root="/code/a"):
    return viz.Recorder(tmp_path / "replays", legacy=tmp_path / "logs", source={"code_root": code_root, "host": "test"})


def wait_video(rec, rid, timeout=20.0) -> dict:
    t_end = time.time() + timeout
    while time.time() < t_end:
        v = (rec.run_json(rid) or {}).get("video") or {}
        if v.get("recording") is False:
            return v
        time.sleep(0.05)
    raise AssertionError("录像没有在限时内收尾")


def count_frames(path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def vp8_writable(tmp_path) -> bool:
    w = cv2.VideoWriter(str(tmp_path / "probe.webm"), cv2.VideoWriter_fourcc(*"VP80"), 10.0, (64, 48))
    ok = w.isOpened()
    w.release()
    return ok


def need_encoder(encoder, tmp_path) -> None:
    if encoder == "libx264" and viz.ffmpeg_h264() is None:
        pytest.skip("本机没有支持 libx264 的 ffmpeg")
    if encoder == "vp8" and not vp8_writable(tmp_path):
        pytest.skip("本机 OpenCV 不能写 VP8 WebM")


def test_run_ids_are_dated_and_never_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(viz.time, "strftime", lambda fmt, *a: "20261130_120000")     # 三个任务落在同一秒
    rec = recorder(tmp_path)
    ids = []
    for kind in ("do", "grasp-test", "do"):
        ids.append(rec.start_run(kind, kind))
        rec.end_run({})
    assert ids == ["20261130_120000_do", "20261130_120000_grasp_test", "20261130_120000_do_2"]
    for rid in ids:
        assert rec.run_dir(rid) == (tmp_path / "replays" / rid).resolve()
        r = json.loads((tmp_path / "replays" / rid / "run.json").read_text())
        assert r["id"] == rid and r["source"]["code_root"] == "/code/a" and r["video"] is None    # 没有头部相机来源：不录像
    assert {r["id"] for r in rec.runs()} == set(ids)


def test_legacy_runs_are_listed_and_resolved(tmp_path):
    for sess, name in (("20261118_230307", "095041_do"), ("logs_wd", "220951_grasp_test")):     # 缺省会话名与 --out 指定的目录名
        d = tmp_path / "logs" / sess / "runs" / name
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"id": f"{sess}__{name}", "title": name, "kind": "do", "t0": 1.0, "objects": {}}))
    rec = recorder(tmp_path)
    ids = {r["id"] for r in rec.runs()}
    assert ids == {"20261118_230307__095041_do", "logs_wd__220951_grasp_test"}
    for rid in ids:
        assert rec.run_json(rid)["id"] == rid
    for bad in ("..__x", "../x", "a/b", "logs_wd__../x", ""):
        assert rec.run_dir(bad) is None


def test_runs_from_another_code_root_are_not_listed(tmp_path):
    rec = recorder(tmp_path)
    mine = rec.start_run("do", "本代码目录")
    rec.end_run({})
    d = tmp_path / "replays" / "20261101_100000_do"                   # 整个目录被拷贝时带过来的记录
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"id": d.name, "kind": "do", "t0": 1.0, "objects": {}, "source": {"code_root": "/code/b"}}))
    assert [r["id"] for r in rec.runs()] == [mine]


@real_time
@pytest.mark.parametrize("encoder", ["libx264", "vp8"])
def test_head_video_records_whole_run(tmp_path, encoder):
    need_encoder(encoder, tmp_path)
    rec = recorder(tmp_path)
    rec.head_source, rec.video_encoder = camera(), encoder
    rid = rec.start_run("do", "录像")
    time.sleep(1.2)
    t = time.perf_counter()
    rec.end_run({"ok": True})
    assert time.perf_counter() - t < 0.3                               # 结束任务不等待编码收尾
    v = wait_video(rec, rid)
    assert v["error"] is None and v["encoder"] == encoder and v["missing"] == 0
    assert v["size"] == [1280, 960]                                    # 头部相机原始分辨率，不缩放
    assert v["file"] == ("head.mp4" if encoder == "libx264" else "head.webm")
    assert 10 <= v["frames"] <= 15                                     # 1.2 s × 10 帧/秒
    d = tmp_path / "replays" / rid
    assert count_frames(d / v["file"]) == v["frames"]
    assert not (d / "head.part.mp4").exists() and not (d / "head_ffmpeg.log").exists()
    if encoder == "libx264" and shutil.which("ffprobe"):
        # 没有 B 帧：B 帧的显示延迟靠编辑列表抵消，Chrome 不处理，画面会比时间线晚 0.2 s。
        # High profile、yuv420p：浏览器可以解码（无损编码输出的 High 4:4:4 Predictive 浏览器无法解码）
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=has_b_frames,width,height,profile,pix_fmt", "-of", "default=nw=1", str(d / v["file"])],
                             capture_output=True, text=True).stdout
        s = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        assert s == {"has_b_frames": "0", "width": "1280", "height": "960", "profile": "High", "pix_fmt": "yuv420p"}
    r = rec.run_json(rid)
    assert 0 <= v["t0"] - r["t0"] < 0.5 and r["video"]["file"] == v["file"]
    assert [x["video"] for x in rec.runs()] == [True]
    mime = "video/mp4" if encoder == "libx264" else "video/webm"
    assert f"data:{mime};base64," in rec.export(rid).read_text(encoding="utf-8")


def wait_wrist(rec, rid, timeout=20.0) -> dict:
    t_end = time.time() + timeout
    while time.time() < t_end:
        wv = (rec.run_json(rid) or {}).get("wrist_video") or {}
        if set(wv) == set(viz.WRIST_CAMS) and all(w.get("recording") is False for w in wv.values()):
            return wv
        time.sleep(0.05)
    raise AssertionError("腕部录像没有在限时内收尾")


@real_time
@pytest.mark.parametrize("encoder", ["libx264", "vp8"])
def test_wrist_videos_are_recorded_with_the_head_video(tmp_path, encoder):
    """2026-12-05 起两路腕部相机与头部相机同时录制（原始分辨率），各自的文件与 run.json 的 wrist_video；导出不内嵌腕部录像，
    记录文件可经 /files 下载。"""
    need_encoder(encoder, tmp_path)
    rec = recorder(tmp_path)
    rec.head_source, rec.video_encoder = camera(), encoder
    rec.wrist_sources = {c: camera() for c in viz.WRIST_CAMS}
    rid = rec.start_run("do", "三路录像")
    time.sleep(1.2)
    rec.end_run({"ok": True})
    v, wv = wait_video(rec, rid), wait_wrist(rec, rid)
    d = tmp_path / "replays" / rid
    ext = ".mp4" if encoder == "libx264" else ".webm"
    for cam in viz.WRIST_CAMS:
        w = wv[cam]
        assert w["error"] is None and w["encoder"] == encoder and w["size"] == [1280, 960] and w["file"] == cam + ext
        assert 10 <= w["frames"] <= 15 and count_frames(d / w["file"]) == w["frames"]
        assert abs(w["t0"] - v["t0"]) < 0.5                            # 与头部录像同时开始
        assert not (d / f"{cam}.part.mp4").exists() and not (d / f"{cam}_ffmpeg.log").exists()
    assert v["file"] == "head" + ext
    page = rec.export(rid).read_text(encoding="utf-8")
    blob = json.loads(page.split("window.EXPORT = ", 1)[1].split(";</script>", 1)[0])
    assert v["file"] in blob["images"] and not any(k.startswith(("left_wrist", "right_wrist")) for k in blob["images"])
    srv = viz.VizServer(rec, host="127.0.0.1", port=0)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", srv.httpd.server_address[1], timeout=5)
        conn.request("GET", f"/files/{rid}/{wv['left_wrist']['file']}")
        resp = conn.getresponse()
        assert resp.status == 200 and resp.read() == (d / wv["left_wrist"]["file"]).read_bytes()
    finally:
        srv.httpd.shutdown()


@real_time
def test_head_video_keeps_time_alignment_when_reading_stalls(tmp_path):
    encoder = "libx264" if viz.ffmpeg_h264() else "vp8"
    need_encoder(encoder, tmp_path)
    rec = recorder(tmp_path)
    rec.head_source, rec.video_encoder = camera(stall_at=3, stall_s=0.6), encoder
    rid = rec.start_run("do", "读取卡顿")
    time.sleep(1.5)
    rec.end_run({})
    v = wait_video(rec, rid)
    assert abs(v["frames"] - 15) <= 2                                  # 卡顿期间以重复帧补齐，帧数仍与时长一致
    assert v["repeated"] >= 4


@real_time
def test_superseded_run_still_gets_its_video_info(tmp_path):
    encoder = "libx264" if viz.ffmpeg_h264() else "vp8"
    need_encoder(encoder, tmp_path)
    rec = recorder(tmp_path)
    rec.head_source, rec.video_encoder = camera(), encoder
    first = rec.start_run("do", "被取代")
    time.sleep(0.5)
    second = rec.start_run("do", "新任务")                              # 未结束的任务被新任务取代
    time.sleep(0.3)
    rec.end_run({})
    v1, v2 = wait_video(rec, first), wait_video(rec, second)
    assert v1["error"] is None and v2["error"] is None and v1["frames"] >= 4 and v2["frames"] >= 2
    assert json.loads((tmp_path / "replays" / first / "run.json").read_text())["error"] == "被新任务取代"


@real_time
def test_head_video_stops_itself_at_max_duration(tmp_path):
    """时长上限（同一次实验的记录使用 GROUP_VIDEO_MAX_S）：录满 max_s 秒即停止，不等待 stop()，帧数恰为上限。"""
    encoder = "libx264" if viz.ffmpeg_h264() else "vp8"
    need_encoder(encoder, tmp_path)
    done, infos = threading.Event(), []
    v = viz.HeadVideo(camera(), tmp_path, lambda info: (infos.append(info), done.set()), encoder=encoder, max_s=0.3)
    assert done.wait(30.0)
    v.join(5.0)
    info = infos[0]
    assert info["truncated"] is True and info["frames"] == 3 and info["recording"] is False and info["error"] is None


@real_time
def test_head_video_size_follows_first_frame(tmp_path):
    """录像尺寸取第一帧的实际尺寸；之后尺寸不同的帧缩放到该尺寸后写入，编码器收到的每帧尺寸一致，帧数不受影响。"""
    encoder = "libx264" if viz.ffmpeg_h264() else "vp8"
    need_encoder(encoder, tmp_path)
    n, done, infos = {"i": 0}, threading.Event(), []

    def get():                                                         # 第 4 次读取起改为 640 × 480
        n["i"] += 1
        h, w = (960, 1280) if n["i"] <= 3 else (480, 640)
        return Frame(np.full((h, w, 3), (n["i"] * 9) % 256, np.uint8), time.time())
    v = viz.HeadVideo(get, tmp_path, lambda info: (infos.append(info), done.set()), encoder=encoder, max_s=0.8)
    assert done.wait(30.0)
    v.join(5.0)
    info = infos[0]
    assert info["error"] is None and info["size"] == [1280, 960] and info["frames"] == 8
    cap = cv2.VideoCapture(str(tmp_path / info["file"]))
    sizes = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        sizes.append(img.shape[:2])
    cap.release()
    assert sizes == [(960, 1280)] * 8


def test_files_support_range_requests(tmp_path):
    rec = recorder(tmp_path)
    rid = rec.start_run("do", "Range")
    rec.end_run({})
    d = tmp_path / "replays" / rid
    data = bytes(range(256)) * 40
    (d / "head.mp4").write_bytes(data)
    (d / "head.jpg").write_bytes(b"\xff\xd8jpeg")
    srv = viz.VizServer(rec, host="127.0.0.1", port=0)
    port = srv.httpd.server_address[1]

    def get(path, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", path, headers=headers)
        r = c.getresponse()
        return r, r.read()

    try:
        url = f"/files/{rid}/head.mp4"
        r, body = get(url)
        assert (r.status, body, r.getheader("Accept-Ranges"), r.getheader("Content-Type")) == (200, data, "bytes", "video/mp4")
        r, body = get(url, Range="bytes=100-199")
        assert (r.status, body, r.getheader("Content-Range")) == (206, data[100:200], f"bytes 100-199/{len(data)}")
        r, body = get(url, Range="bytes=10000-")
        assert (r.status, body) == (206, data[10000:])
        r, body = get(url, Range="bytes=-50")
        assert (r.status, body) == (206, data[-50:])
        r, _ = get(url, Range=f"bytes={len(data)}-")
        assert (r.status, r.getheader("Content-Range")) == (416, f"bytes */{len(data)}")
        r, body = get(f"/files/{rid}/head.jpg")
        assert (r.status, body, r.getheader("Content-Type")) == (200, b"\xff\xd8jpeg", "image/jpeg")
        (tmp_path / "secret.txt").write_text("x")
        r, _ = get(f"/files/{rid}/../../secret.txt")
        assert r.status == 404                                         # 只提供记录目录内的文件
        r, body = get("/api/source")
        s = json.loads(body)
        assert (s["code_root"], s["host"], s["replay_root"]) == ("/code/a", "test", str(tmp_path / "replays"))
        r, body = get("/api/runs")
        assert [x["id"] for x in json.loads(body)] == [rid]
    finally:
        srv.httpd.shutdown()
        srv.httpd.server_close()
