"""由腕部相机图像生成夹爪遮挡掩码（夹爪本体与两指在腕部图像中占据的区域），供轮廓体计算时忽略。

夹爪为黑色，按灰度阈值分割后膨胀。每条臂两张掩码，按夹爪开度选用（见 rb_server.Service._gripper_mask）：
  gripper_mask_<arm>.png         夹爪完全张开（locate / refine / 接近途中的帧）
  gripper_mask_<arm>_closed.png  夹爪闭合（home 位姿下的开度，建立场景时使用）
拍摄条件：夹爪处于对应的开度。视野内除浅色背景外还有其他物体时加 --bottom-connected，只保留与图像下边界相连的
暗区域（夹爪本体从图像下边界伸入视野），避免把深色物体算作夹爪。

    uv run --no-project --python 3.11 --with numpy --with opencv-python-headless \\
        python make_gripper_mask.py <腕部原图.png> gripper_mask_left.png
    uv run --no-project --python 3.11 --with numpy --with opencv-python-headless \\
        python make_gripper_mask.py --bottom-connected <home 位姿的腕部原图.png> gripper_mask_left_closed.png
"""

import argparse

import cv2
import numpy as np


def make_mask(img_bgr: np.ndarray, thresh: int = 70, dilate_px: int = 14, min_area: int = 3000,
              bottom_connected: bool = False) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dark = (cv2.GaussianBlur(gray, (5, 5), 0) < thresh).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    bottom = set(labels[-1, :].tolist()) - {0}                 # 与图像下边界相连的暗区域
    mask = np.zeros_like(dark)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area and (not bottom_connected or i in bottom):
            mask[labels == i] = 1
    k = 2 * dilate_px + 1
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) * 255


def main() -> None:
    ap = argparse.ArgumentParser(description="由腕部相机图像生成夹爪遮挡掩码（夹爪处于对应开度时拍摄）。")
    ap.add_argument("image", help="腕部相机原图（png / jpg）")
    ap.add_argument("out", help="输出掩码 png（255 为夹爪区域）")
    ap.add_argument("--thresh", type=int, default=70, help="灰度阈值，低于该值视为夹爪")
    ap.add_argument("--dilate", type=int, default=14, help="膨胀像素数")
    ap.add_argument("--bottom-connected", action="store_true", help="只保留与图像下边界相连的暗区域（视野内有其他深色物体时使用）")
    args = ap.parse_args()
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"无法读取图像 {args.image}")
    mask = make_mask(img, args.thresh, args.dilate, bottom_connected=args.bottom_connected)
    cv2.imwrite(args.out, mask)
    print(f"已写入 {args.out}，夹爪区域占图像 {100.0 * (mask > 0).mean():.1f}%")


if __name__ == "__main__":
    main()
