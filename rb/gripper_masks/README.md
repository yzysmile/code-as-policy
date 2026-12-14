# 各两指间距的夹爪遮挡掩码

`<arm>_<间距 mm>.png`：两指内侧面间距为该值时，腕部图像中夹爪（本体与两指）占据的区域（255 为夹爪，已膨胀 14 px）。
`target.gripper_ignore(svc, arm, w_lo, w_hi)` 取覆盖 [w_lo, w_hi] 的相邻间距的掩码之并，再膨胀 9 px。

夹爪与腕部相机的相对位置因机器而异（new_4090 与 rb 相差数十 px），每台机器使用本机拍摄的掩码，由 `rb_server.py --gripper-masks <目录>` 指定：

| 目录 | 机器 | 拍摄 | 生成 |
|---|---|---|---|
| `gripper_masks/`（缺省） | rb | 2026-11-12，snap s004 ~ s010（rb 输出目录 `logs/20261112_214524/snaps`） | `make_gripper_mask_series.py`（`--method gray`：按灰度阈值取暗区域，扣除各间距都为暗的背景深色物体） |
| `gripper_masks/new_4090/` | new_4090（`start_server.sh` 在该机缺省传入） | 2026-12-03 14:12，snap s001 ~ s007（`logs/20261203_141115/snaps`） | `make_gripper_mask_series.py --method hsv --outline`：酒红色桌布灰度 68 ~ 90，灰度阈值分不开夹爪与桌面，改按饱和度与亮度取，限定在 rb 同一间距掩码外扩 70 px 的范围内；另写出 `gripper_mask_<arm>.png` / `_closed.png`（100 / 10 mm，任务记录中的夹爪轮廓，取代 `rb/` 下的同名文件） |

两台机器都在 home 位姿拍摄，夹爪依次开合到 10 / 25 / 40 / 55 / 70 / 85 / 100 mm。用途：接近途中夹爪闭合（10 mm），接近预抓取位时张开到下探宽度；
跟踪、定位与末段修正按每帧时刻的间距选择掩码；跟踪初始化的可见比例（必含区在夹爪区域以外的部分）也由它计算。

new_4090 的掩码用 2026-12-01 / 02 的任务回放帧核对（同一开口宽度的帧逐像素求时间标准差，夹爪静止处标准差低）：夹爪静止区域被覆盖的比例，
左臂 10 mm 由 rb 掩码的 0.81 升到 0.98、右臂 100 mm 由 0.81 升到 0.95，其余间距持平或略高。

重新生成（夹爪或腕部相机安装位置变化后，或在另一台机器上首次使用前）：

```bash
# 机器上（LLM_GRASP_HOST 选择机器，见 mac/host.sh）：两臂在 home、夹爪未夹持物体，依次开合并拍摄（只动夹爪）
for w in 0.01 0.025 0.04 0.055 0.07 0.085 0.1; do
  for a in left right; do ./mac/rb.sh gripper arm=$a width_m=$w execute=true; done
  sleep 1.2; ./mac/rb.sh snap 'cams=["left_wrist","right_wrist"]'
done
# 本机：取回 snap 后生成
uv run --no-project --python 3.11 --with numpy --with opencv-python-headless \
    python make_gripper_mask_series.py --arm left --snaps s004 s005 s006 s007 s008 s009 s010 --snap-dir <snap 目录>
# 深色、高饱和度的桌布（new_4090）：按饱和度与亮度取，写到该机的目录，并写出夹爪轮廓用的两张
uv run --no-project --python 3.11 --with numpy --with opencv-python-headless \
    python make_gripper_mask_series.py --method hsv --outline --arm left --snaps s001 s002 s003 s004 s005 s006 s007 \
    --snap-dir <snap 目录> --out gripper_masks/new_4090
```

生成后把每张掩码叠加在对应的腕部图像上检查：掩码应完整覆盖本体、两指与指垫，边缘不连带桌面花纹。新机器的目录还须在
`start_server.sh` 中按主机名缺省传入 `--gripper-masks`。
