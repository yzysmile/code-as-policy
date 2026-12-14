"""VLA 观测发布（observation.py）的本地文件测试，不启动机器人或模型。用例移植自 new_4090 副本（2026-11-30），另加两线程并发写入。

    cd vla && uv run --no-project --python 3.11 --with numpy --with pyyaml --with opencv-python-headless --with pytest \\
        python -m pytest test_observation.py -q
"""

import json
import threading

import cv2
import numpy as np

from observation import ObservationPublisher


def raw(value):
    image = np.full((4, 6, 3), value, np.uint8)
    return {"observation.images.top": image, "observation.images.left_wrist": image,
            "observation.images.right_wrist": image, "observation.state": np.arange(16) + value}


def test_publish_latest_is_atomic_and_bounded(tmp_path):
    pub = ObservationPublisher(tmp_path, "put tablet away")
    first = pub.publish(raw(10), 0.1, 1, True)
    assert first["seq"] == 1 and len(first["state"]) == 16
    image = cv2.imread(str(tmp_path / first["images"]["head"]))
    assert image.shape == (4, 6, 3)
    pub.publish(raw(20), 0.2, 2, True)
    latest = pub.publish(raw(30), 0.3, 3, True)
    on_disk = json.loads((tmp_path / "latest.json").read_text())
    assert on_disk["seq"] == 3 and on_disk["elapsed_s"] == 0.3
    assert latest["prompt"] == "put tablet away"
    assert sorted(p.name for p in tmp_path.glob("*_head.jpg")) == ["000002_head.jpg", "000003_head.jpg"]
    assert not list(tmp_path.glob("*.tmp*"))


def test_publish_event_updates_current_manifest(tmp_path):
    pub = ObservationPublisher(tmp_path, "x")
    pub.publish(raw(10), 1.0, 2, True)
    pub.event("timeout", "超过预算")
    out = json.loads((tmp_path / "latest.json").read_text())
    assert out["runtime_event"]["type"] == "timeout"
    assert out["runtime_event"]["reason"] == "超过预算"


def test_archive_retains_all_observations_after_live_directory_is_trimmed(tmp_path):
    live = tmp_path / "live"
    archive = tmp_path / "archive"
    pub = ObservationPublisher(live, "put tablet away", archive)
    for index in range(3):
        manifest = pub.publish(raw(index), index * 0.2, index, True)
    assert manifest["archive_dir"] == str(archive)
    assert sorted(p.name for p in live.glob("*_head.jpg")) == ["000002_head.jpg", "000003_head.jpg"]
    assert sorted(p.name for p in archive.glob("*_head.jpg")) == [
        "000001_head.jpg", "000002_head.jpg", "000003_head.jpg"
    ]
    assert len(list(archive.glob("*_left_wrist.jpg"))) == 3
    assert len(list(archive.glob("*_right_wrist.jpg"))) == 3
    # 逐帧状态（2026-12-03 起）：每次发布一行，latest.json 被覆盖后仍可按 seq 对照图像
    rows = [json.loads(x) for x in (archive / "states.jsonl").read_text().splitlines()]
    assert [r["seq"] for r in rows] == [1, 2, 3] and [r["elapsed_s"] for r in rows] == [0.0, 0.2, 0.4]
    assert rows[2]["state"] == (np.arange(16) + 2).tolist() and rows[1]["chunks"] == 1 and rows[0]["started"] is True
    assert not (live / "states.jsonl").exists()


def test_publish_and_event_from_two_threads_keep_latest_consistent(tmp_path):
    """rb_server 内由发布线程调用 publish、由 VLA 下发线程调用 event：两者并发时 latest.json 始终完整，seq 不回退，事件不丢失。"""
    pub = ObservationPublisher(tmp_path, "x")
    errors = []

    def publisher():
        try:
            for k in range(40):
                pub.publish(raw(k), k * 0.01, k, True)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    th = threading.Thread(target=publisher)
    th.start()
    for _ in range(20):
        pub.event("running_check", "并发写入")
    th.join()
    pub.event("done", "结束")
    out = json.loads((tmp_path / "latest.json").read_text())
    assert not errors and out["seq"] == 40 and out["runtime_event"]["type"] == "done"
    assert not list(tmp_path.glob("*.tmp*"))
