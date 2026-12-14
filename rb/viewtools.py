"""供人工 / 大模型读图的视图：等比例缩小、裁剪放大，叠加以原图像素坐标标注的网格与标记点。

所有输入输出的像素坐标都是原图坐标；视图只改变显示尺寸，网格刻度始终标注原图坐标。
图像约定：输入 RGB（robot_utils ColorFrame），写文件前转为 BGR。

标记点 marks = [[u, v, 标签], ...] 或 [[u, v, 标签, 颜色名], ...]（颜色名见 COLORS）；未给颜色时按顺序循环取色。
折线 polys = [[[[u, v], ...], 颜色名, 标签], ...]，按闭合折线绘制（如投影后的杯口圆）。
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

GRID_COLOR = (0, 255, 255)      # BGR 黄
LABEL_COLOR = (0, 255, 255)
MARK_COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 255), (255, 128, 0), (255, 255, 255)]
COLORS = {"red": (0, 0, 255), "green": (0, 200, 0), "magenta": (255, 0, 255), "blue": (255, 128, 0),
          "white": (255, 255, 255), "orange": (0, 140, 255), "cyan": (255, 255, 0)}


def _draw_grid(view: np.ndarray, x0: float, y0: float, scale: float, step: int, w_raw: float, h_raw: float) -> None:
    font, fs = cv2.FONT_HERSHEY_SIMPLEX, 0.4
    gx = int(np.ceil(x0 / step) * step)
    while gx <= x0 + w_raw:
        x = int(round((gx - x0) * scale))
        cv2.line(view, (x, 0), (x, view.shape[0] - 1), GRID_COLOR, 1)
        cv2.putText(view, str(gx), (x + 2, 12), font, fs, LABEL_COLOR, 1, cv2.LINE_AA)
        gx += step
    gy = int(np.ceil(y0 / step) * step)
    while gy <= y0 + h_raw:
        y = int(round((gy - y0) * scale))
        cv2.line(view, (0, y), (view.shape[1] - 1, y), GRID_COLOR, 1)
        cv2.putText(view, str(gy), (2, y - 2), font, fs, LABEL_COLOR, 1, cv2.LINE_AA)
        gy += step


def _draw_polys(view: np.ndarray, polys, x0: float, y0: float, scale: float) -> None:
    for pts, color, label in polys or []:
        bgr = COLORS.get(color, (255, 255, 255))
        q = np.round((np.asarray(pts, float) - [x0, y0]) * scale).astype(np.int32)
        cv2.polylines(view, [q.reshape(-1, 1, 2)], True, bgr, 2 if scale >= 1.0 else 1, cv2.LINE_AA)
        if label:
            top = q[np.argmin(q[:, 1])]
            cv2.putText(view, str(label), (int(top[0]) + 4, int(top[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 1,
                        cv2.LINE_AA)


def _draw_marks(view: np.ndarray, marks, x0: float, y0: float, scale: float) -> None:
    for i, m in enumerate(marks or []):
        u, v = float(m[0]), float(m[1])
        label = str(m[2]) if len(m) > 2 else str(i)
        color = COLORS.get(m[3], MARK_COLORS[i % len(MARK_COLORS)]) if len(m) > 3 else MARK_COLORS[i % len(MARK_COLORS)]
        p = (int(round((u - x0) * scale)), int(round((v - y0) * scale)))
        cv2.drawMarker(view, p, color, cv2.MARKER_CROSS, 18, 2)
        cv2.circle(view, p, 4, color, 1)
        cv2.putText(view, label, (p[0] + 6, p[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def full_view(img_rgb: np.ndarray, scale: float = 0.5, step: int = 100, marks=None, polys=None) -> np.ndarray:
    """整幅图等比例缩放，叠加网格（每 step 原图像素一条线）、折线与标记点。"""
    h, w = img_rgb.shape[:2]
    view = cv2.resize(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA)
    _draw_grid(view, 0, 0, scale, step, w, h)
    _draw_polys(view, polys, 0, 0, scale)
    _draw_marks(view, marks, 0, 0, scale)
    return view


def crop_view(img_rgb: np.ndarray, x: int, y: int, w: int, h: int, zoom: float = 2.0, step: int = 20,
              marks=None, polys=None) -> np.ndarray:
    """裁剪原图区域 [x, x+w) × [y, y+h) 并放大 zoom 倍，网格与标记点仍按原图坐标标注。"""
    H, W = img_rgb.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(W, int(x + w)), min(H, int(y + h))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"裁剪区域超出图像：{(x, y, w, h)}，图像 {W}×{H}")
    crop = cv2.cvtColor(img_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
    view = cv2.resize(crop, (int((x1 - x0) * zoom), int((y1 - y0) * zoom)), interpolation=cv2.INTER_CUBIC)
    _draw_grid(view, x0, y0, zoom, step, x1 - x0, y1 - y0)
    _draw_polys(view, polys, x0, y0, zoom)
    _draw_marks(view, marks, x0, y0, zoom)
    return view


def fit_crop(points, img_size=(1280, 960), margin: int = 40, max_side: int = 1000, max_zoom: float = 3.0):
    """覆盖全部 points（原图像素）外加 margin 的裁剪区域与放大倍数：放大后长边不超过 max_side。返回 (x, y, w, h, zoom)。"""
    P = np.asarray(points, float).reshape(-1, 2)
    W, H = img_size
    x0, y0 = max(0, int(np.floor(P[:, 0].min())) - margin), max(0, int(np.floor(P[:, 1].min())) - margin)
    x1, y1 = min(W, int(np.ceil(P[:, 0].max())) + margin), min(H, int(np.ceil(P[:, 1].max())) + margin)
    if x1 - x0 < 40 or y1 - y0 < 40:
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        x0, y0, x1, y1 = max(0, cx - 100), max(0, cy - 75), min(W, cx + 100), min(H, cy + 75)
    zoom = min(max_zoom, max_side / max(x1 - x0, y1 - y0))
    return x0, y0, x1 - x0, y1 - y0, round(zoom, 2)


def grid_step(zoom: float) -> int:
    """裁剪视图的网格间距（原图像素）：放大后网格间距约 60~100 px。"""
    return 20 if zoom >= 3 else 50 if zoom >= 1.2 else 100
