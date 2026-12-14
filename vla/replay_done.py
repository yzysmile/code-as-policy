#!/usr/bin/env python3
"""用训练数据离线检验 VLA 结束判定（done_detect.py）：逐个 episode 按部署时的播放频率回放动作指令，统计判定在何时触发。

关注两点：
  1. 误触发：判定在 episode 结束之前较早触发（done / stalled），说明阈值会在任务中途结束 VLA。
  2. 结束处的状态：episode 末尾是否满足“夹爪张开”。VLA 部署时完成后继续输出静止动作，静止时长由部署决定，
     数据中的结尾静止段通常短于 hold_s，因此“到结尾仍未触发”不算问题。

只读数据集，不连接机械臂。需要 numpy 与 pyarrow（new_4090 上的 conda 环境 nero）：

    ~/miniconda3/envs/nero/bin/python replay_done.py /data/datasets/nero_dual_bowl_to_plate_v2_20261125 --fps 20
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from done_detect import GRIPPERS, DoneDetector, DoneParams  # noqa: E402


def replay(actions: np.ndarray, fps: float, params: DoneParams) -> dict:
    det = DoneDetector(params)
    for k, a in enumerate(actions):
        r = det.update(k / fps, a)
        if r is not None:
            return {"result": r, "t": round(k / fps, 2), "end": round((len(actions) - 1) / fps, 2)}
    return {"result": None, "t": None, "end": round((len(actions) - 1) / fps, 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description="用训练数据离线检验 VLA 结束判定：按部署频率回放每个 episode 的动作指令，统计触发时刻与误触发")
    ap.add_argument("datasets", nargs="+", help="LeRobot 数据集目录（含 data/chunk-*/episode_*.parquet）")
    ap.add_argument("--fps", type=float, default=20.0, help="回放频率 Hz（部署时动作的播放频率，缺省 20；采集为 30）")
    ap.add_argument("--early", type=float, default=1.0, help="在 episode 结束前超过该时长 s 触发即计为误触发（缺省 1.0）")
    ap.add_argument("--hold", type=float, default=None, help="覆盖 DoneParams.hold_s")
    ap.add_argument("--still", type=float, default=None, help="覆盖 DoneParams.still_rad")
    ap.add_argument("--json", action="store_true", help="逐个 episode 输出 JSON 行")
    args = ap.parse_args()

    import pyarrow.parquet as pq

    p = DoneParams()
    if args.hold is not None:
        p.hold_s = args.hold
    if args.still is not None:
        p.still_rad = args.still
    p.timeout_s = 1e9                                   # 回放不检验超时
    total = {"episodes": 0, "early": 0, "end_open": 0, "started": 0}
    for ds in args.datasets:
        files = sorted(glob.glob(os.path.join(ds, "data", "*", "episode_*.parquet")))
        early, end_open, started, n = [], 0, 0, 0
        for f in files:
            acts = np.array(pq.read_table(f, columns=["action"]).column(0).to_pylist(), dtype=float)
            r = replay(acts, args.fps, p)
            n += 1
            closed = bool((acts[:, list(GRIPPERS)].min(axis=1) < p.close_w).any())
            started += int(closed)
            opened = bool(min(acts[-1, GRIPPERS[0]], acts[-1, GRIPPERS[1]]) >= p.open_w)
            end_open += int(opened)
            is_early = r["result"] is not None and r["t"] < r["end"] - args.early
            if is_early:
                early.append((os.path.basename(f), r))
            if args.json:
                print(json.dumps({"dataset": os.path.basename(ds), "episode": os.path.basename(f), **r, "closed": closed,
                                  "end_open": opened, "early": is_early}, ensure_ascii=False))
        print(f"{os.path.basename(ds)}: {n} 个 episode；夹爪闭合过 {started}；结尾两个夹爪张开 {end_open}；"
              f"提前 {args.early:g} s 以上触发 {len(early)}")
        for name, r in early[:10]:
            print(f"   误触发 {name}: {r}")
        total["episodes"] += n
        total["early"] += len(early)
        total["end_open"] += end_open
        total["started"] += started
    print(f"合计：{total}；参数 {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
