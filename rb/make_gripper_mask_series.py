"""由同一位姿下、不同两指间距的腕部图像生成各间距的夹爪遮挡掩码（gripper_masks/<arm>_<间距 mm>.png，approach.gripper_ignore 使用）。

拍摄：机械臂停在 home 位姿，夹爪依次开合到各间距，每个间距拍一张腕部图像（rb_server 的 gripper 与 snap 指令），
snap 的 json 中记录了拍摄时的实际间距。

处理（--method gray，缺省，rb 的掩码）：夹爪为黑色，按灰度阈值取暗区域。各间距的图像中都为暗、且不在夹爪本体区域（已有的
张开 / 闭合两张掩码之交）的像素视为背景中的深色物体（例如容器里的人偶），先扣除；再只保留与图像下边界相连的暗区域；
每个手指取凸包，补回与背景深色物体重叠的部分；最后膨胀 14 px。

处理（--method hsv，new_4090 的掩码）：桌面为高饱和度的深色桌布（new_4090 的酒红色桌布灰度 68 ~ 90）时灰度阈值分不开夹爪与桌面。
改取低饱和度且非高亮的像素（黑色本体、浅灰色指垫）与很暗的像素（下沿的蓝色 / 黑色部件），只在参考掩码（--prior-dir 中同一
间距的掩码）外扩 --prior-px 的范围内取（排除墙面、托盘等远处的低饱和度区域）；开运算去掉桌布白色花纹的细线、闭运算填缝，
只保留与图像下沿 40 行相连的区域并填充孔洞，再以 31 px 开运算去掉沿手指边缘连上的花纹，最后膨胀 14 px。

    uv run --no-project --python 3.11 --with numpy --with opencv-python-headless \\
        python make_gripper_mask_series.py --arm left --snaps s004 s005 s006 s007 s008 s009 s010 \\
        --snap-dir <rb 输出目录>/snaps --out gripper_masks
    # new_4090（--outline 另写出最大 / 最小间距的掩码作为 gripper_mask_<arm>.png / _closed.png，供任务记录显示夹爪轮廓）
    ... python make_gripper_mask_series.py --method hsv --outline --arm left --snaps s001 s002 s003 s004 s005 s006 s007 \\
        --snap-dir <new_4090 输出目录>/snaps --out gripper_masks/new_4090
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def dark(img: np.ndarray, thresh: int) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0) < thresh


def bottom_connected(m: np.ndarray, min_area: int) -> np.ndarray:
    num, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    out = np.zeros(m.shape, bool)
    for i in set(lab[-1, :].tolist()) - {0}:
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            out |= lab == i
    return out


def build(imgs: list, open_mask: np.ndarray, closed_mask: np.ndarray, thresh: int = 70, dilate_px: int = 14) -> list:
    """imgs：同一位姿、不同间距的腕部图像（BGR）。返回各图像的遮挡掩码（bool）。"""
    ds = [dark(im, thresh) for im in imgs]
    body_region = open_mask & closed_mask
    bg = np.logical_and.reduce(ds) & ~body_region
    bg = cv2.dilate(bg.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    body = bottom_connected(np.logical_and.reduce(ds) & body_region, 500)
    body_d = cv2.dilate(body.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    k = 2 * dilate_px + 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = []
    for d in ds:
        f = bottom_connected(d & ~bg, 3000)
        fing = f & ~body_d
        add = np.zeros(f.shape, np.uint8)
        w = f.shape[1]
        for half in (slice(0, w // 2), slice(w // 2, w)):
            sub = np.zeros(f.shape, np.uint8)
            sub[:, half] = fing[:, half]
            num, lab, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
            for i in range(1, num):
                if st[i, cv2.CC_STAT_AREA] < 2000:
                    continue
                ys, xs = np.nonzero(lab == i)
                cv2.fillConvexPoly(add, cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32)), 1)
        out.append(cv2.dilate((f | (add > 0)).astype(np.uint8), ker) > 0)
    return out


def build_hsv(imgs: list, priors: list, s_max: int = 90, v_max: int = 205, v_dark: int = 60, prior_px: int = 70,
              open_px: int = 13, smooth_px: int = 31, bottom_rows: int = 40, dilate_px: int = 14) -> list:
    """imgs：同一位姿、不同间距的腕部图像（BGR）；priors：各图像对应的参考掩码（bool，限定取夹爪的范围）。返回各图像的遮挡掩码。"""
    ell = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))  # noqa: E731
    out = []
    for im, prior in zip(imgs, priors):
        hsv = cv2.cvtColor(cv2.GaussianBlur(im, (7, 7), 0), cv2.COLOR_BGR2HSV)
        near = cv2.dilate(prior.astype(np.uint8), ell(2 * prior_px + 1)) > 0
        cand = ((((hsv[..., 1] < s_max) & (hsv[..., 2] < v_max)) | (hsv[..., 2] < v_dark)) & near).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, ell(open_px))
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        num, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        keep = np.zeros(cand.shape, np.uint8)
        for j in set(lab[-bottom_rows:, :].ravel().tolist()) - {0}:
            if st[j, cv2.CC_STAT_AREA] >= 5000:
                keep[lab == j] = 1
        cs, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(keep)
        cv2.drawContours(filled, cs, -1, 1, -1)
        if smooth_px > 0:
            filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, ell(smooth_px))
        out.append(cv2.dilate(filled, ell(2 * dilate_px + 1)) > 0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="由同一位姿、不同两指间距的腕部图像生成各间距的夹爪遮挡掩码。")
    ap.add_argument("--arm", required=True, choices=["left", "right"], help="机械臂")
    ap.add_argument("--snaps", nargs="+", required=True, help="snap 编号（如 s004 s005 ...），每个对应一个间距")
    ap.add_argument("--snap-dir", required=True, help="snap 文件所在目录（含 <编号>_<arm>_wrist.png 与 <编号>.json）")
    ap.add_argument("--out", default=str(HERE / "gripper_masks"), help="输出目录")
    ap.add_argument("--thresh", type=int, default=70, help="灰度阈值，低于该值视为夹爪（--method gray）")
    ap.add_argument("--method", choices=["gray", "hsv"], default="gray",
                    help="gray：按灰度阈值取暗区域（浅色桌面）；hsv：按饱和度与亮度取（高饱和度的深色桌布，如 new_4090）")
    ap.add_argument("--prior-dir", default=str(HERE / "gripper_masks"),
                    help="--method hsv 的参考掩码目录：取其中同一臂、间距最接近的掩码，只在其外扩 --prior-px 的范围内取夹爪")
    ap.add_argument("--prior-px", type=int, default=70, help="参考掩码的外扩距离（px），须大于两台机器夹爪位置之差")
    ap.add_argument("--outline", action="store_true",
                    help="另写出最大 / 最小间距的掩码为 gripper_mask_<arm>.png / gripper_mask_<arm>_closed.png（任务记录中的夹爪轮廓）")
    args = ap.parse_args()
    sd, out = Path(args.snap_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    imgs = [cv2.imread(str(sd / f"{s}_{args.arm}_wrist.png")) for s in args.snaps]
    widths = [float(json.loads((sd / f"{s}.json").read_text())["grippers"][args.arm]) for s in args.snaps]
    if args.method == "gray":
        o = cv2.imread(str(HERE / f"gripper_mask_{args.arm}.png"), cv2.IMREAD_GRAYSCALE) > 0
        c = cv2.imread(str(HERE / f"gripper_mask_{args.arm}_closed.png"), cv2.IMREAD_GRAYSCALE) > 0
        masks = build(imgs, o, c, args.thresh)
    else:
        ref = sorted(Path(args.prior_dir).glob(f"{args.arm}_*.png"))
        if not ref:
            raise SystemExit(f"参考掩码目录 {args.prior_dir} 中没有 {args.arm}_<间距 mm>.png")
        near = lambda w: min(ref, key=lambda f: abs(float(f.stem.split("_")[1]) / 1000.0 - w))  # noqa: E731
        masks = build_hsv(imgs, [cv2.imread(str(near(w)), cv2.IMREAD_GRAYSCALE) > 0 for w in widths], prior_px=args.prior_px)
    for w, m in zip(widths, masks):
        p = out / f"{args.arm}_{int(round(w * 1000)):03d}.png"
        cv2.imwrite(str(p), (m * 255).astype(np.uint8))
        print(f"{p}：间距 {w * 1000:.1f} mm，夹爪区域占图像 {100.0 * m.mean():.1f}%")
    if args.outline:
        for name, k in ((f"gripper_mask_{args.arm}.png", int(np.argmax(widths))), (f"gripper_mask_{args.arm}_closed.png", int(np.argmin(widths)))):
            cv2.imwrite(str(out / name), (masks[k] * 255).astype(np.uint8))
            print(f"{out / name}：间距 {widths[k] * 1000:.1f} mm 的掩码")


if __name__ == "__main__":
    main()
