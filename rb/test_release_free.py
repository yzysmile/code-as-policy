"""改选放置位时的释放可行性检查（pickplace.release_free，run 的 slot_veto 判据 ② / _take 的 vetoed_by 使用）的离线测试
（Mock 机械臂，逆解为真实的 pinocchio 逆解；托盘按回放场景 20261124_220418 的位姿摆放）。

    cd rb && CALIB=<rb 的标定文件> PYTHONPATH=../../robot_utils/src uv run --no-project --python 3.11 \
      --with numpy --with pyyaml --with opencv-python-headless --with pin --with scipy --with pytest python -m pytest test_release_free.py -q
"""

from __future__ import annotations

import numpy as np

import dest as dst
import dest_model
import dest_pose
import pickplace as pp
from test_approach import ARM, svc  # noqa: F401  （fixture：与实机相同的 home 位姿）
from test_hull import foot_point

TRAY_XY, TRAY_YAW_DEG = (-0.3937, 0.203), 99.0           # 回放场景 20261124_220418 的托盘位姿（ARM 基座系）
BLUE = (0.174, 0.0748, 0.040)                            # 浅蓝眼镜盒：任务开始时的头部粗略占地 17.4 × 7.5 cm、厚 4.0 cm（立起放入）


def tray_for(svc, arm: str) -> dict:  # noqa: F811
    """tray7 在 arm 基座系中的带模型放置目标（与 run 相同：dest.from_model，托盘位姿由 ARM 基座系换算）。"""
    cal = svc.calib
    yaw = float(np.radians(TRAY_YAW_DEG))
    origin = foot_point(cal, TRAY_XY)
    xdir = dest_pose.axes(cal, ARM, yaw)[0]
    P = cal.to_arm(ARM, arm, [origin, origin + xdir])
    x0, y0, n = dest_pose.axes(cal, arm, 0.0)
    v = np.asarray(P[1], float) - np.asarray(P[0], float)
    o_ = np.asarray(P[0], float) - cal.height_of(arm, np.asarray(P[0], float)) * n
    return dst.from_model("tray", dest_model.load("tray7"), o_, dest_pose.axes(cal, arm, float(np.arctan2(v @ y0, v @ x0)))[0], n)


def test_release_free_sees_the_slot_blocked_by_tall_objects_on_both_sides(svc):  # noqa: F811
    """回放 20261124_220418（2026-12-01）：浅蓝眼镜盒立起放进 1 号格（右臂）。2 号格里立着灰色眼镜盒（登记 18.1 cm）、5 号格里有纸巾包
    （12.5 cm）时，1 号格上方的释放位抬高到夹爪在两侧物体上方、抬高后松开（下端不高出沿口 REL_DROP_RIM），可达；2 号格的物体登记到
    28 cm 时抬高后下端超出该限制，两个释放朝向都被挡住（release_risk 为 "near"），没有可达的释放姿态。灰色眼镜盒在任务开始时分配的
    4 号格、或不在托盘里时可达。浅蓝眼镜盒改放 2 号格、灰色眼镜盒在 1 号格时可达（FAR_FIRST 预期的布局）。
    格号按用户的编号（2026-12-01 16:03 起；回放记录中为旧编号：旧 0→1、1→2、2→5、5→6）。"""
    d = tray_for(svc, "right")
    n = svc.calib.table_n["right"]
    by_id = {s["id"]: s for s in d["slots"]}
    idx = {s["id"]: i for i, s in enumerate(d["slots"])}
    ob = lambda name, sid, h_up: dst.placed_obstacle(name, by_id[sid], h_up, n)  # noqa: E731
    base = [ob("bottle", 6, 0.1913), ob("tv_remote", 3, 0.2315), ob("tissue", 5, 0.125)]

    def free(sid, near):
        d1 = dict(d, slots=[s if s["id"] == sid else dict(s, occupied=True) for s in d["slots"]])
        ch = dst.choose_slot(d1, BLUE[1], BLUE[2], hint=sid)
        assert ch is not None and ch["alongs"] == ["axis"]
        return pp.release_free(svc, "right", d, idx[sid], ch["alongs"], BLUE, True, near, margins=ch["margins"])

    assert free(1, [])
    assert free(1, base)
    assert free(1, base + [ob("grey_case", 2, 0.1809)])
    assert not free(1, base + [ob("grey_case", 2, 0.28)])
    assert free(1, base + [ob("grey_case", 4, 0.1809)])
    assert free(2, base + [ob("grey_case", 1, 0.1809)])
    # 4 号格（81.5 × 77.5 mm）按执行时的选格判据（每侧至少 FIT_MARGIN_MIN）放不进立起的浅蓝眼镜盒（7.48 cm 宽）：1 号格被挡住后它没有别的格
    d4 = dict(d, slots=[s if s["id"] == 4 else dict(s, occupied=True) for s in d["slots"]])
    assert dst.choose_slot(d4, BLUE[1], BLUE[2], hint=4) is None
