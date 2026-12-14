"""头部图像的场景比较（scene_change.py）：只比较红色桌布区域；检测不到桌布时退回全图（左右两侧不计）。
图像为合成图：上半部分白墙，下半部分酒红色桌布（new_4090 的桌布 BGR 约 (40, 30, 120)）带白色花纹。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import scene_change as sc


def scene(objects=(), person=False, cloth=True):
    """1280×960 的合成头部图像：objects 为 (x, y, w, h, BGR) 的矩形物体；person 在画面左侧、桌布之外（墙前）加一块深色区域。"""
    img = np.full((960, 1280, 3), 225, np.uint8)
    if cloth:
        pts = np.array([[160, 540], [1120, 540], [1280, 960], [0, 960]], np.int32)
        cv2.fillConvexPoly(img, pts, (40, 30, 120))
        for k in range(12):                          # 白色花纹
            cv2.line(img, (100 * k, 600), (100 * k + 60, 900), (230, 230, 230), 6)
    else:
        img[540:] = (120, 120, 120)
    for x, y, w, h, color in objects:
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    if person:
        img[150:530, 0:150] = (40, 40, 40)
    return img


TRAY = (500, 560, 260, 160, (60, 220, 160))
BOTTLE = (300, 600, 50, 120, (200, 200, 190))


def test_cloth_region_is_found_and_excludes_the_wall():
    m = sc.cloth_mask(cv2.resize(scene([TRAY]), sc.SIZE, interpolation=cv2.INTER_AREA))
    assert m[200, 160] == 1                          # 桌布上（含托盘所在处）
    assert m[150, 160] == 1
    assert m[50, 160] == 0                           # 墙面


def test_same_scene_with_a_person_beside_the_table_is_unchanged():
    d = sc.compare(scene([TRAY, BOTTLE]), scene([TRAY, BOTTLE], person=True), "same")
    assert d["region"] == "cloth" and d["changed"] is False and d["blob"] == 0


def test_an_object_placed_on_the_cloth_is_a_change():
    d = sc.compare(scene([TRAY]), scene([TRAY, BOTTLE]), "same")
    assert d["region"] == "cloth" and d["changed"] is True


def test_replaced_tolerates_a_small_shift_but_not_a_different_layout():
    shifted = (TRAY[0] + 12, TRAY[1] + 6) + TRAY[2:]
    assert sc.compare(scene([TRAY, BOTTLE]), scene([shifted, BOTTLE]), "replaced")["changed"] is False
    moved = (150, 800, 260, 160, TRAY[4])
    assert sc.compare(scene([TRAY, BOTTLE]), scene([moved, BOTTLE]), "replaced")["changed"] is True


def test_without_a_red_cloth_the_full_image_is_compared():
    d = sc.compare(scene([TRAY], cloth=False), scene([TRAY], cloth=False, person=True), "same")
    assert d["region"] == "full" and (d["max_ratio"], d["max_blob"]) == sc.THRESHOLDS["full"]["same"]


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        sc.compare(scene(), scene(), "other")


def test_cli_prints_json_and_treats_unreadable_images_as_changed(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    cv2.imwrite(str(a), scene([TRAY]))
    cv2.imwrite(str(b), scene([TRAY]))
    script = Path(sc.__file__)
    out = subprocess.run([sys.executable, str(script), str(a), str(b), "--mode", "replaced"], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout)["changed"] is False
    out = subprocess.run([sys.executable, str(script), str(a), str(tmp_path / "missing.png"), "--mode", "same"],
                         capture_output=True, text=True, check=True)
    assert json.loads(out.stdout)["changed"] is True
