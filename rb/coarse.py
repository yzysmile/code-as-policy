"""选臂：按各臂的可达性与代价为每个物体选一条臂。

可达性由 poses.grasp_reachable 判断（与预抓取位规划使用同一份姿态候选）。此前本模块的 reachable 检查“切向开合、夹爪竖直
或朝基座倾斜 30°”两个固定位姿，与物体长边决定的开合方向无关，2026-11-14 移除。
"""

from __future__ import annotations


def choose_arms(feasible: dict, cost: dict) -> dict:
    """feasible：物体名称 → {臂: 是否可达}；cost：物体名称 → {臂: 代价（例如物体到该臂基座的水平距离）}。

    返回 物体名称 → 臂 或 None（两条臂都不可达）。两条臂都可达时取代价小的一条。
    """
    out = {}
    for name, f in feasible.items():
        arms = [a for a, ok in f.items() if ok]
        out[name] = min(arms, key=lambda a: cost[name][a]) if arms else None
    return out
