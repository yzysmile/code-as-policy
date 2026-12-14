"""VLA 结束判定（done_detect.py）的离线测试，不需要机械臂与模型服务（rb_server 内执行器的测试见 rb/test_vla_exec.py）。

    cd vla && uv run --no-project --python 3.11 --with numpy --with pyyaml --with pytest python -m pytest test_done_detect.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

from done_detect import DoneDetector, DoneParams

HOME = np.array([0.0, -1.74, 0.0, 2.19, 0.0, 0.0, 0.96, 0.095, 0.01, -1.75, 0.02, 2.2, 0.0, 0.01, 1.07, 0.099])
REST = np.array([0.03, -0.43, -0.01, 1.76, -0.05, 0.0, 1.09, 0.1, 0.03, -0.42, 0.05, 1.74, -0.02, -0.03, 1.09, 0.1])


def feed(det, seq, dt=0.05, t0=0.0):
    """seq: [(动作, 步数)]；返回 (结果, 触发时刻)。"""
    t = t0
    for a, n in seq:
        for _ in range(n):
            r = det.update(t, a)
            if r is not None:
                return r, round(t, 2)
            t += dt
    return None, round(t, 2)


def with_grip(a, left=None, right=None):
    a = np.array(a, float)
    if left is not None:
        a[7] = left
    if right is not None:
        a[15] = right
    return a


def test_done_after_grasp_release_and_rest():
    det = DoneDetector(DoneParams(hold_s=2.0, rest=REST.tolist(), rest_tol=0.4))
    moving = [(HOME + 0.01 * k, 1) for k in range(40)]               # 张开夹爪移动：未开始
    r, _ = feed(det, moving + [(with_grip(REST + 0.3, right=0.02), 20)])
    assert r is None and det.started
    r, t = feed(det, [(REST, 100)], t0=3.0)
    assert r == "done" and 4.9 <= t <= 5.1                           # 静止 2 s 后触发


def test_no_done_without_grasp():
    det = DoneDetector(DoneParams(hold_s=1.0, stall_s=5.0))
    r, t = feed(det, [(HOME, 200)])
    assert r == "stalled" and 4.9 <= t <= 5.1                        # 从未夹过：只会判为 stalled


def test_pause_far_from_rest_is_not_done():
    det = DoneDetector(DoneParams(hold_s=1.0, stall_s=30.0, rest=REST.tolist(), rest_tol=0.4))
    far = with_grip(REST + np.r_[0, 0.8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], left=0.01)
    r, _ = feed(det, [(far, 10), (with_grip(far, left=0.1), 200)])  # 放下铲子之后、在远处停顿：不是 done
    assert r is None


def test_gripper_closed_while_still_is_not_done():
    det = DoneDetector(DoneParams(hold_s=1.0, stall_s=4.0))
    r, t = feed(det, [(with_grip(REST, right=0.02), 200)])
    assert r == "stalled" and det.started


def test_timeout():
    det = DoneDetector(DoneParams(timeout_s=3.0, stall_s=100.0))
    seq = [(HOME + 0.05 * np.sin(k) * np.r_[np.ones(7), 0, np.ones(7), 0], 1) for k in range(200)]
    r, t = feed(det, seq)
    assert r == "timeout" and 2.9 <= t <= 3.1


def test_bad_shape():
    with pytest.raises(ValueError):
        DoneDetector().update(0.0, np.zeros(14))
