"""比较两张头部图像的场景变化，判断 plan 是否仍适用于当前桌面（run_task.sh 调用）。

两种用途，阈值不同（--mode）：
  same      同一次运行中，生成 plan 的图像与执行前重新拍摄的图像（rescene）：桌面应完全不变，变化来自有人仍在摆放物体
  replaced  复用缓存的 plan（--plan）：b、c 配对实验在两次运行之间人工复位，物体只能按大致位置摆回

只比较红色桌布区域（2026-12-04 用户要求：桌布以外的变化不计，例如站在桌旁的人、墙面）。桌布区域取两张图像各自的红色区域凸包的并集；
检测不到桌布（面积不足画面的 CLOTH_MIN_FRAC，例如 rb 的格子布）时退回全图比较，只去掉左右两侧 EDGE_PX 宽的竖条（此前的判据）。

    python sail/scene_change.py <参考图像> <当前图像> --mode same|replaced

输出一行 JSON：changed、ratio（变化像素 / 比较区域像素）、blob（最大连通变化区域，320×240 中的像素数）、region（cloth / full）、
region_px 与所用阈值。
"""

from __future__ import annotations

import json
import sys

import cv2
import numpy as np

SIZE = (320, 240)          # 比较前缩放到该尺寸并模糊，抑制噪声与轻微抖动
DIFF_GRAY = 30             # 灰度差超过该值的像素记为变化
EDGE_PX = 40               # 全图比较时左右两侧不计的竖条宽度（桌面之外，站在机器人旁边的人进出画面）
CLOTH_MIN_FRAC = 0.10      # 桌布区域不足画面的该比例时视为没有检测到桌布
# 桌布区域内的判据：变化比例超过 ratio，或最大连通变化区域不小于 blob 像素。2026-12-04 用 new_4090 12-03 20:56 ~ 12-04 11:56 的
# 20 张生成 plan 的头部图像（相邻两张为一对，加 3 对 rescene 前后的图像）标定：
#   场景未变（只有桌旁的人移动）：0 / 0 px、0.004 / 100 px（11:41 原判据按全图 489 px 判为有变化，重新生成了 plan）
#   有人正在放入物体（10:30 纸巾包）：0.027 / 457 px
#   人工复位、物体大致摆回（5 对）：至多 0.091 / 920 px
#   布置明显不同（10 对）：至少 0.117 / 2878 px，比例至少 0.117
#   单件物体被移动（水瓶放进收纳盒）：0.059 / 619 px
# same 沿用此前的灵敏度（全图 0.012 约为桌布区域 0.03，连通区域 350 px）；replaced 在复位样本之上留余量，单件物体的移动会漏判
THRESHOLDS = {
    "cloth": {"same": (0.03, 350), "replaced": (0.11, 1500)},
    # 全图（左右各 EDGE_PX 不计）：same 为 2026-12-02 用 new_4090 的 75 张快照标定的原阈值；replaced 由桌布区域的阈值按面积比
    # （桌布约占画面的 37%）换算，未用复位样本标定
    "full": {"same": (0.012, 350), "replaced": (0.04, 1500)},
}


def _small(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)


def cloth_mask(bgr_small: np.ndarray) -> np.ndarray:
    """红色桌布区域（0 / 1）：红色像素 → 闭运算连接桌布的白色花纹 → 最大连通区域 → 凸包填充（桌布上的物体包含在内）。"""
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (((h <= 10) | (h >= 160)) & (s >= 70) & (v >= 30)).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(red)
    out = np.zeros(red.shape, np.uint8)
    if n <= 1:
        return out
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cv2.fillConvexPoly(out, cv2.convexHull(cv2.findNonZero((lab == k).astype(np.uint8))), 1)
    return out


def compare(ref: np.ndarray, cur: np.ndarray, mode: str) -> dict:
    """ref、cur 为 BGR 图像（尺寸须相同）。返回 changed、ratio、blob、region、region_px 与阈值。"""
    if mode not in THRESHOLDS["cloth"]:
        raise ValueError(f"mode 须为 {sorted(THRESHOLDS['cloth'])}，收到 {mode!r}")
    a, b = _small(ref), _small(cur)
    ga, gb = (cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16) for x in (a, b))
    diff = cv2.morphologyEx((np.abs(ga - gb) > DIFF_GRAY).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    region = cloth_mask(a) | cloth_mask(b)
    kind = "cloth"
    if region.sum() < CLOTH_MIN_FRAC * region.size:
        kind = "full"
        region = np.ones_like(diff)
        region[:, :EDGE_PX] = 0
        region[:, -EDGE_PX:] = 0
    m = diff * region
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    blob = int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    # 全图比较的比例沿用此前的分母（整幅图像），与原阈值一致；桌布区域按区域面积
    region_px = int(region.sum())
    ratio = float(m.sum()) / (m.size if kind == "full" else max(1, region_px))
    max_ratio, max_blob = THRESHOLDS[kind][mode]
    return {"changed": bool(ratio > max_ratio or blob >= max_blob), "ratio": round(ratio, 4), "blob": blob, "region": kind,
            "region_px": region_px, "mode": mode, "max_ratio": max_ratio, "max_blob": max_blob}


def main() -> int:
    import generate_plan as gp          # 只为中文的 --help（与 sail.py 相同）；compare 不依赖它

    ap = gp.zh_parser(__doc__)
    ap._positionals.title = "位置参数"
    ap.add_argument("ref", help="参考图像（生成 plan 时的头部图像）")
    ap.add_argument("cur", help="当前头部图像")
    ap.add_argument("--mode", choices=sorted(THRESHOLDS["cloth"]), required=True,
                    help="same：同一次运行中执行前重新拍摄的比较；replaced：复用缓存 plan、人工复位后的比较（阈值较宽）")
    args = ap.parse_args()
    ref, cur = cv2.imread(args.ref), cv2.imread(args.cur)
    if ref is None or cur is None or ref.shape != cur.shape:
        print(json.dumps({"changed": True, "error": "图像无法读取或尺寸不同", "ref": args.ref, "cur": args.cur}, ensure_ascii=False))
        return 0
    print(json.dumps(compare(ref, cur, args.mode), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
