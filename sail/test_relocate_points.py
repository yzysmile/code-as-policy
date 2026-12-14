"""relocate_points（复用 plan 时按当前头部图像校正 point）的测试：合成图像，分割服务以“点所在物体的掩码”代替。

    cd sail && uv run --no-project --python 3.11 --with numpy --with opencv-python-headless --with pytest python -m pytest test_relocate_points.py -q
"""

from __future__ import annotations

import cv2
import numpy as np

import relocate_points as rp

H, W = 960, 1280


def _scene(boxes: dict, seed: int = 0):
    """带纹理的桌布上若干带纹理的矩形物体：返回 (图像, {名称: 掩码})。boxes：名称 → (x0, y0, 宽, 高, 颜色 BGR)。"""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(90, 160, (H, W, 3), dtype=np.uint8), (5, 5), 0)
    img[..., 2] = np.clip(img[..., 2].astype(int) + 60, 0, 255)          # 偏红的桌布
    masks = {}
    for k, (x0, y0, w, h, col) in boxes.items():
        tex = np.random.default_rng(abs(hash(k)) % 2**32).integers(-25, 25, (h, w, 3))
        img[y0:y0 + h, x0:x0 + w] = np.clip(np.asarray(col)[None, None, :] + tex, 0, 255).astype(np.uint8)
        m = np.zeros((H, W), bool)
        m[y0:y0 + h, x0:x0 + w] = True
        masks[k] = m
    return img, masks


def _setup(tmp_path, ref_boxes: dict, cur_boxes: dict):
    """写出两张图像，返回 (参考图像路径, 当前图像路径, 分割函数, 调用记录)。点不在任何物体上时分割服务给出一大块桌布。"""
    ref, mr = _scene(ref_boxes, 0)
    cur, mc = _scene(cur_boxes, 1)
    pr, pc = str(tmp_path / "ref.png"), str(tmp_path / "cur.png")
    cv2.imwrite(pr, ref)
    cv2.imwrite(pc, cur)
    cloth = np.zeros((H, W), bool)
    cloth[300:900, 100:1200] = True
    calls = []

    def seg(image, pts):
        calls.append((image, [list(p) for p in pts]))
        ms = mr if image == pr else mc
        out = []
        for u, v in pts:
            hit = [m for m in ms.values() if m[int(v), int(u)]]
            out.append(min(hit, key=lambda m: m.sum()) if hit else cloth)
        return out
    return pr, pc, seg, calls


BLUE, GREEN = (200, 140, 40), (60, 170, 60)


def test_moved_object_gets_its_point_shifted_and_others_stay(tmp_path):
    """2026-12-04 18:50：眼镜盒摆回时偏移约 46 px，原 point 落在桌布上。移动的物体按模板匹配与分割确认后平移 point，未动的物体不改。"""
    ref_boxes = {"case": (800, 620, 70, 40, BLUE), "pack": (300, 500, 90, 60, GREEN)}
    cur_boxes = {"case": (846, 623, 70, 40, BLUE), "pack": (300, 500, 90, 60, GREEN)}
    pr, pc, seg, calls = _setup(tmp_path, ref_boxes, cur_boxes)
    plan = {"objects": [{"name": "case", "point": [810, 640]}, {"name": "pack", "point": [345, 530]}], "tasks": []}
    res = rp.relocate(pr, pc, plan, seg)
    assert res["pack"]["status"] == "same" and plan["objects"][1]["point"] == [345, 530]
    assert res["case"]["status"] == "moved" and res["case"]["shift"] == [46, 3], res["case"]
    assert plan["objects"][0]["point"] == [856, 643]
    assert len(calls) == 3                                  # 参考、当前各一次，确认一次（各物体合并为一次请求）


def test_removed_object_keeps_its_point(tmp_path):
    """当前图像中没有该物体：找不到相符的外观，point 不变（由 rb 登记时报告、Agent 修正）。"""
    pr, pc, seg, _ = _setup(tmp_path, {"case": (800, 620, 70, 40, BLUE)}, {})
    plan = {"objects": [{"name": "case", "point": [810, 640]}]}
    res = rp.relocate(pr, pc, plan, seg)
    assert res["case"]["status"] in ("unmatched", "lost") and plan["objects"][0]["point"] == [810, 640], res


def test_point_is_not_moved_onto_another_object_that_stayed(tmp_path):
    """外观相同的两件物体：原来的一件被拿走、另一件未动。平移后的 point 落在未动的那件上时不采用。"""
    ref_boxes = {"a": (600, 600, 60, 40, BLUE), "b": (700, 600, 60, 40, BLUE)}
    pr, pc, seg, _ = _setup(tmp_path, ref_boxes, {"b": (700, 600, 60, 40, BLUE)})
    plan = {"objects": [{"name": "a", "point": [630, 620]}, {"name": "b", "point": [730, 620]}]}
    res = rp.relocate(pr, pc, plan, seg)
    assert res["b"]["status"] == "same"
    assert res["a"]["status"] != "moved" and plan["objects"][0]["point"] == [630, 620], res["a"]


def test_items_inside_a_container_follow_its_shift(tmp_path):
    """已在格里的物体（inside）随所属容器平移。容器平移较小、原 point 的掩码与参考掩码重合度仍不低于 SAME_IOU 时两者都不变。"""
    ref_boxes = {"tray": (500, 650, 200, 120, GREEN)}
    cur_boxes = {"tray": (560, 640, 200, 120, GREEN)}
    pr, pc, seg, _ = _setup(tmp_path, ref_boxes, cur_boxes)
    plan = {"objects": [{"name": "tray", "point": [600, 710], "model": "tray7"},
                        {"name": "tablet", "point": [600, 710], "inside": "tray", "inside_slot": 7}]}
    res = rp.relocate(pr, pc, plan, seg)
    assert res["tray"]["status"] == "moved" and plan["objects"][0]["point"] == [660, 700], res["tray"]
    assert res["tablet"]["status"] == "follow" and plan["objects"][1]["point"] == [660, 700]


def test_segmentation_failure_leaves_the_plan_unchanged(tmp_path, monkeypatch, capsys):
    """分割服务不可用时不改动 plan，退出码 0（复用照常进行）。"""
    import json
    import sys

    pr, pc, _, _ = _setup(tmp_path, {"case": (800, 620, 70, 40, BLUE)}, {"case": (846, 623, 70, 40, BLUE)})
    p = tmp_path / "plan.json"
    p.write_text(json.dumps({"objects": [{"name": "case", "point": [810, 640]}]}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["relocate_points.py", pr, pc, str(p), "--seg-sock", str(tmp_path / "none.sock")])
    assert rp.main() == 0
    assert json.loads(p.read_text(encoding="utf-8"))["objects"][0]["point"] == [810, 640]
    assert "point 校正未执行" in capsys.readouterr().out
    assert "error" in json.loads((tmp_path / "plan.relocate.json").read_text(encoding="utf-8"))
