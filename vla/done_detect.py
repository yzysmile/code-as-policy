"""VLA 执行结束的判定（rb/vla_exec.py 使用；只依赖 numpy，可离线测试与回放）。

上游控制端（upstream/yzy_nero_control_process.py）没有结束信号：只在按 q、Ctrl+C 或跑满 num_chunks 段后退出。
本模块按控制端每一步下发的 16 维动作指令（[左臂 7 关节, 左夹爪宽度 m, 右臂 7 关节, 右夹爪宽度 m]）判定：

    done      任务已开始（任一夹爪的指令宽度曾低于 close_w），之后两个夹爪的指令宽度都不低于 open_w、
              各关节指令的极差不超过 still_rad，并持续 hold_s；给出 rest（静止位姿）时另要求最新指令的各关节与它相差不超过 rest_tol
              （任务中途也有两个夹爪都张开的停顿，例如放下铲子之后、去夹平板之前）
    stalled   各关节与夹爪的指令持续 stall_s 不变（极差不超过 still_rad / still_w），且不满足 done
    timeout   自第一条指令起超过 timeout_s

判定依据是下发的指令而不是关节读数：dry-run 时机械臂不动，指令仍然可用；两者在静止时一致。
done 只表示 VLA 停在夹爪张开的静止状态，任务是否完成由 rb_server 拍摄图像后核对。

离线回放（训练数据）：python replay_done.py --help
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Deque, Optional, Sequence, Tuple

import numpy as np

JOINTS = np.r_[0:7, 8:15]          # 16 维动作中的关节下标
GRIPPERS = (7, 15)                 # 16 维动作中的夹爪下标（宽度 m）


@dataclass
class DoneParams:
    close_w: float = 0.05          # 任一夹爪的指令宽度低于该值 m：任务已开始（夹住了工具或物体）
    open_w: float = 0.08           # 两个夹爪的指令宽度都不低于该值 m：夹爪张开（home 宽度约 0.095~0.10）
    still_rad: float = 0.03        # 窗口内各关节指令的极差不超过该值 rad：静止
    still_w: float = 0.005         # 窗口内夹爪指令的极差不超过该值 m：夹爪静止（只用于 stalled）
    hold_s: float = 2.0            # done 须持续的时长 s
    stall_s: float = 20.0          # stalled 须持续的时长 s
    timeout_s: float = 180.0       # 自第一条指令起的时间上限 s
    rest: Optional[Sequence[float]] = None   # 静止位姿：16 维（夹爪两项不用）或 14 维关节角 rad；None 时不要求回到静止位姿
    rest_tol: float = 0.4          # done 时各关节指令与静止位姿之差的上限 rad


class DoneDetector:
    """逐步输入 (t 秒, 16 维动作指令)，返回 None（继续）或 "done" / "stalled" / "timeout"。"""

    def __init__(self, params: Optional[DoneParams] = None):
        self.p = params or DoneParams()
        self.t0: Optional[float] = None
        self.started = False
        self.t_started: Optional[float] = None
        self.hist: Deque[Tuple[float, np.ndarray]] = deque()

    def _still_since(self, t: float, need_open: bool) -> float:
        """从最新一步向前，满足静止（need_open 时另要求两个夹爪张开）的最长连续时长 s。"""
        lo = hi = None
        t_first = t
        g_now = self.hist[-1][1][list(GRIPPERS)]
        for t_k, a in reversed(self.hist):
            j = a[JOINTS]
            if need_open and min(a[GRIPPERS[0]], a[GRIPPERS[1]]) < self.p.open_w:
                break
            lo = j.copy() if lo is None else np.minimum(lo, j)
            hi = j.copy() if hi is None else np.maximum(hi, j)
            if float(np.max(hi - lo)) > self.p.still_rad:
                break
            if not need_open and float(np.max(np.abs(a[list(GRIPPERS)] - g_now))) > self.p.still_w:
                break
            t_first = t_k
        return t - t_first

    def near_rest(self, a: np.ndarray) -> bool:
        if self.p.rest is None:
            return True
        r = np.asarray(self.p.rest, dtype=float).reshape(-1)
        r = r[JOINTS] if r.size == 16 else r
        return float(np.max(np.abs(a[JOINTS] - r))) <= self.p.rest_tol

    def update(self, t: float, action) -> Optional[str]:
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.size != 16:
            raise ValueError(f"动作须为 16 维，收到 {a.shape}")
        if self.t0 is None:
            self.t0 = t
        if not self.started and min(a[GRIPPERS[0]], a[GRIPPERS[1]]) < self.p.close_w:
            self.started, self.t_started = True, t
        self.hist.append((t, a))
        keep = max(self.p.hold_s, self.p.stall_s) + 1.0
        while self.hist and t - self.hist[0][0] > keep:
            self.hist.popleft()
        if self.started and self.near_rest(a) and self._still_since(t, need_open=True) >= self.p.hold_s:
            return "done"
        if self._still_since(t, need_open=False) >= self.p.stall_s:
            return "stalled"
        if t - self.t0 >= self.p.timeout_s:
            return "timeout"
        return None

    def params(self) -> dict:
        return asdict(self.p)
