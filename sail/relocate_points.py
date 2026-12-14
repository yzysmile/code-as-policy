"""复用 plan 时按当前头部图像校正各物体的 point（run_task.sh 的 --plan 调用）。

b、c 配对实验复用前一次运行生成的 plan，两次运行之间人工复位，物体只能按大致位置摆回。point 只适用于生成 plan 时的图像：
2026-12-04 18:50（20261204_185003_sail）复用 18:41 的 plan，浅蓝眼镜盒摆回时偏移约 46 px，原 point 落在桌布上；该物体的文本
短语分割不到实例，rb 只能按 point 分割，登记失败，任务被拒绝。

做法（每件物体独立判断；只在有确认时改动 point，其余一律保持原值）：
  1. 两张头部图像各做一次逐点分割（同一组 point，每张图像一次请求）。当前图像中该 point 的掩码与参考图像中的掩码重合度
     不低于 SAME_IOU：物体基本未动，point 不变（"same"）。
  2. 否则以参考图像中的掩码为模板（只比较掩码内的像素），在当前图像中该物体周围 SEARCH_PX 范围内做模板匹配，取逐像素
     均方差最小的平移。最小均方差的均方根超过 MATCH_RMS_MAX、或不比原位的均方差小一半以上、或平移小于 MIN_SHIFT_PX：
     不改动（"unmatched" / "unmoved"）。
  3. 平移后的 point 再在当前图像中分割一次（各物体合为一次请求）：其掩码与平移后的参考掩码重合度不低于 CONFIRM_IOU、
     平移后的 point 在该掩码内、且不落在其他判为 "same" 的物体的当前掩码内时，采用平移后的 point（"moved"），否则不改动（"lost"）。
  带 inside / part_of 的条目（已在格里的物体、格）随所属容器平移：容器判为 "moved" 时按同一平移量改动，否则不变。

    python sail/relocate_points.py <参考头部图像> <当前头部图像> <plan.json> [--output 输出] [--report 报告] [--seg-sock SOCK]

不给 --output 时覆盖 plan.json。报告（缺省为 plan 同目录的 plan.relocate.json）记录每件物体的判断与数值。分割服务不可用时
不改动 plan，打印原因后以退出码 0 结束（不影响复用；rb 登记失败时由 Agent 修正 point）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

SAIL_DIR = Path(__file__).resolve().parent
RB_DIR = SAIL_DIR.parent / "rb"
for _p in (str(RB_DIR), str(SAIL_DIR)):          # 与 generate_plan.py 相同：rb/ 的模块按平铺模块导入
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

DEFAULT_SEG_SOCK = "/tmp/llm_grasp_sam.sock"     # 与 rb/segment.py 的 SOCK 相同；环境变量 SAM_SOCK 可覆盖

SAME_IOU = 0.6           # 当前图像中原 point 的掩码与参考掩码的重合度不低于该值：物体基本未动
SEARCH_PX = 120          # 模板匹配的搜索范围（参考掩码外接框向四周扩展的像素数，1280×960 头部图像）
MATCH_RMS_MAX = 25.0     # 掩码内逐像素（BGR 各通道）均方差的均方根上限，超过则视为没有找到
MATCH_GAIN = 2.0         # 原位的均方差须不小于最佳平移处的该倍数（原位明显不如平移后相符）
MIN_SHIFT_PX = 3         # 平移小于该值时视为未动
CONFIRM_IOU = 0.5        # 平移后的 point 的掩码与平移后的参考掩码的重合度下限
AREA_MIN = 200           # 参考掩码面积下限（像素）；更小的掩码不足以做模板
AREA_MAX_FRAC = 0.25     # 参考掩码面积上限（占画面的比例）；更大的多为桌面或背景
# 2026-12-04 18:41 → 18:50 实拍（s198 → s212，掩码取 rb 登记的轮廓与眼镜盒的颜色区域）：眼镜盒平移 (46, 3) px，最佳处均方根 6、
# 原位 53；未移动的物体平移 0~3 px（遥控器、托盘、纸巾包），红色铲子 (-15, -6) px

SegEach = Callable[[str, list], list]            # (图像路径, [[u, v], ...]) → 与点一一对应的 H×W bool 掩码（没有掩码为 None）


def _iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def _shift(m: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(m)
    H, W = m.shape
    xs0, xs1 = max(0, -dx), min(W, W - dx)
    ys0, ys1 = max(0, -dy), min(H, H - dy)
    if xs0 < xs1 and ys0 < ys1:
        out[ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx] = m[ys0:ys1, xs0:xs1]
    return out


def match_shift(ref: np.ndarray, cur: np.ndarray, mask: np.ndarray, search: int = SEARCH_PX) -> dict:
    """以 ref 中 mask 内的像素为模板，在 cur 中 mask 外接框四周 search 像素范围内求逐像素均方差最小的平移。
    返回 {"dx", "dy", "rms": 最佳处的均方根, "rms0": 原位的均方根}。"""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    tpl = ref[y0:y1, x0:x1]
    tm = cv2.merge([(mask[y0:y1, x0:x1] * 255).astype(np.uint8)] * 3)
    sx0, sy0, sx1, sy1 = max(0, x0 - search), max(0, y0 - search), min(W, x1 + search), min(H, y1 + search)
    res = cv2.matchTemplate(cur[sy0:sy1, sx0:sx1], tpl, cv2.TM_SQDIFF, mask=tm)
    res = np.nan_to_num(res, nan=np.inf, posinf=np.inf) / max(1.0, 3.0 * float(mask.sum()))
    j = np.unravel_index(int(np.argmin(res)), res.shape)
    return {"dx": int(sx0 + j[1] - x0), "dy": int(sy0 + j[0] - y0), "rms": float(np.sqrt(res[j])),
            "rms0": float(np.sqrt(res[y0 - sy0, x0 - sx0]))}


def relocate(ref_path: str, cur_path: str, plan: dict, seg_each: SegEach) -> dict:
    """按“做法”逐件判断，就地改动 plan 中的 point。返回 {名称: 判断记录}。"""
    ref, cur = cv2.imread(str(ref_path)), cv2.imread(str(cur_path))
    if ref is None or cur is None or ref.shape != cur.shape:
        raise ValueError(f"无法读取两张同尺寸的头部图像：{ref_path}、{cur_path}")
    H, W = ref.shape[:2]
    objs = plan.get("objects") or []
    by_name = {o["name"]: o for o in objs}
    roots = [o for o in objs if o.get("point") is not None and not o.get("inside") and not o.get("part_of")]
    pts = [[float(o["point"][0]), float(o["point"][1])] for o in roots]
    out: dict = {}
    if not roots:
        return out
    m_ref, m_cur = seg_each(str(ref_path), pts), seg_each(str(cur_path), pts)
    todo = {}
    for o, p, a, b in zip(roots, pts, m_ref, m_cur):
        r = {"status": None, "from": list(o["point"]), "to": list(o["point"])}
        out[o["name"]] = r
        area = 0 if a is None else int(a.sum())
        r["iou_same"] = round(_iou(a, b), 3)
        if not AREA_MIN <= area <= AREA_MAX_FRAC * H * W:
            r.update(status="no_ref", ref_px=area)
            continue
        if r["iou_same"] >= SAME_IOU:
            r["status"] = "same"
            continue
        ms = match_shift(ref, cur, a)
        r.update(shift=[ms["dx"], ms["dy"]], rms=round(ms["rms"], 1), rms0=round(ms["rms0"], 1))
        if ms["rms"] > MATCH_RMS_MAX or ms["rms0"] ** 2 < MATCH_GAIN * ms["rms"] ** 2:
            r["status"] = "unmatched"
        elif max(abs(ms["dx"]), abs(ms["dy"])) < MIN_SHIFT_PX:
            r["status"] = "unmoved"
        else:
            u, v = p[0] + ms["dx"], p[1] + ms["dy"]
            if 0 <= u < W and 0 <= v < H:
                todo[o["name"]] = ([u, v], _shift(a, ms["dx"], ms["dy"]))
            else:
                r["status"] = "lost"
    if todo:
        names = list(todo)
        same = [m_cur[i] for i, o in enumerate(roots) if out[o["name"]]["status"] == "same" and m_cur[i] is not None]
        for k, m in zip(names, seg_each(str(cur_path), [todo[k][0] for k in names])):
            (u, v), m_exp = todo[k]
            r = out[k]
            r["iou_confirm"] = round(_iou(m_exp, m), 3)
            inside = m is not None and bool(m[int(v), int(u)])
            taken = any(s[int(v), int(u)] for s in same)
            if r["iou_confirm"] >= CONFIRM_IOU and inside and not taken:
                r.update(status="moved", to=[int(round(u)), int(round(v))])
                by_name[k]["point"] = r["to"]
            else:
                r["status"] = "lost"
    for o in objs:                                      # 已在格里的物体、格：随所属容器平移
        if o.get("point") is None or o["name"] in out:
            continue
        root, seen = o, set()
        while (root.get("inside") or root.get("part_of")) and root["name"] not in seen:
            seen.add(root["name"])
            root = by_name.get(root.get("inside") or root.get("part_of")) or root
        rr = out.get(root["name"])
        r = {"status": "follow", "parent": root["name"], "from": list(o["point"]), "to": list(o["point"])}
        if rr is not None and rr["status"] == "moved":
            d = (rr["to"][0] - rr["from"][0], rr["to"][1] - rr["from"][1])
            r["to"] = [int(min(W - 1, max(0, o["point"][0] + d[0]))), int(min(H - 1, max(0, o["point"][1] + d[1])))]
            o["point"] = r["to"]
        out[o["name"]] = r
    return out


def sam_each(sock: str, out_dir: str) -> SegEach:
    """分割服务的逐点分割（rb/segment.py，each 模式：一次请求、一次图像编码）。"""
    import segment as sg

    def f(image: str, points: list) -> list:
        insts = sg.load_masks(sg.request(image, points=points, each=True, sock=sock, out_dir=out_dir))
        return [None if it.get("mask") is None or not it["mask"].any() else it["mask"] for it in insts]
    return f


LABEL = {"same": "未动", "moved": "已校正", "unmoved": "未动（掩码不一致）", "unmatched": "当前图像中找不到相符的外观，保持原 point",
         "lost": "平移后分割不相符，保持原 point", "no_ref": "参考图像中没有可用的掩码，保持原 point", "follow": "随所属容器"}


def main() -> int:
    ap = argparse.ArgumentParser(description="复用 plan 时按当前头部图像校正各物体的 point（只在模板匹配与分割都确认时改动）")
    ap.add_argument("ref", type=Path, help="生成该 plan 时的头部图像（1280×960 原图）")
    ap.add_argument("cur", type=Path, help="当前的头部图像（同一相机、同尺寸）")
    ap.add_argument("plan", type=Path, help="待校正的 plan.json")
    ap.add_argument("--output", type=Path, help="校正后的 plan 写到该路径（缺省覆盖输入的 plan.json）")
    ap.add_argument("--report", type=Path, help="各物体的判断记录（缺省为 plan 同目录的 plan.relocate.json）")
    ap.add_argument("--seg-sock", default=os.environ.get("SAM_SOCK") or DEFAULT_SEG_SOCK,
                    help=f"SAM 分割服务的 unix socket（缺省取环境变量 SAM_SOCK，未设置时为 {DEFAULT_SEG_SOCK}）")
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    report = args.report or args.plan.with_name("plan.relocate.json")
    try:
        with tempfile.TemporaryDirectory(prefix="relocate_") as td:
            res = relocate(str(args.ref), str(args.cur), plan, sam_each(args.seg_sock, td))
    except Exception as e:  # noqa: BLE001
        print(f"  point 校正未执行（plan 不变）：{type(e).__name__}: {e}"[:400])
        report.write_text(json.dumps({"error": f"{type(e).__name__}: {e}"[:400]}, ensure_ascii=False, indent=1), encoding="utf-8")
        return 0
    for k, r in res.items():
        extra = f" {r['from']} → {r['to']}" if r["from"] != r["to"] else ""
        print(f"  point 校正：{k} {LABEL.get(r['status'], r['status'])}{extra}")
    (args.output or args.plan).write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report.write_text(json.dumps({"ref": str(args.ref), "cur": str(args.cur), "objects": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
