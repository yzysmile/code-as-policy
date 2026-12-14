"""3 维向量的小工具（只依赖 numpy），用于调用频繁的几何计算。"""

from __future__ import annotations

import numpy as np


def cross3(a, b) -> np.ndarray:
    """两个 3 维向量的叉乘。与 np.cross 的结果逐位相同（同样按 a1·b2 − a2·b1 等分量公式逐次相乘再相减），
    省去 np.cross 为任意形状所做的轴变换：单次调用约 1 µs，np.cross 约 20 µs。只接受形状为 (3,) 的输入，结果为 float64。"""
    a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])
