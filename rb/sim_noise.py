"""合成世界的感知误差模型（可选，缺省不安装：不安装时 test_run.World 的行为不变）。

误差按物体给出（spec：{物体名称: {...}}），分三类：

  "dims_scale": [长, 宽, 高] 的比例    闭环估计的尺寸 = 真实尺寸 × 比例；估计的中心、长边方向取真值（另见 centre_shift）。
                                      闭环接近照常运动与跟踪，只替换结束时的估计（与 test_run.true_estimate 相同的替换点）。
  "centre_shift": [沿长边, 沿短边] m   闭环估计的中心相对真值的平移。
  "head_shift": [x, y] m              头部图像中该物体的平移（头部粗定位的误差；腕部图像不变，真实位置以腕部所见为准）。
  "head_merge": 另一件物体的名称       头部图像中该物体的掩码并入相邻物体的掩码（点提示分割到相邻物体）。

来源
----
- recorded(scene)：回放场景文件中各物体当时的闭环估计（recorded.servo_cm、est_height）与实测外形之比，即“真值外形 + 当时的估计误差”。
- sampled(...)：按下表的量级随机取（固定种子）。量级出处为 2026-11-19 / 20 的实机任务记录（testdata/replays/*.json 的 recorded 与
  actual.notes；任务 id 见各场景的 source.run）：

  | 项目 | 量级 | 出处 |
  |---|---|---|
  | 闭环估计的长边 | ±20%（SERVO_LONG） | 浅蓝眼镜盒 19.3 cm / 实测 16.0 cm（+21%，20261119_r1）；电视遥控器 24.5 / 20.0 cm（+22%，20261119_r3）；浅蓝眼镜盒 11.8 / 16.0 cm（−26%，20261119_r3） |
  | 闭环估计的短边 | ±15%（SERVO_SHORT） | 浅蓝眼镜盒 5.0 ~ 6.5 cm / 实测 6.9 cm（−6% ~ −28%）；灰色眼镜盒 5.3 ~ 6.2 / 6.2 cm（0 ~ −15%） |
  | 圆形 / 透明物体的直径 | × 0.72 ~ 0.86（ROUND_DIAMETER） | 水瓶 4.7 ~ 5.6 cm / 实测 6.5 cm（20261119_r1、r3、20261120_r1） |
  | 圆形 / 透明物体的高度 | × 0.80 ~ 0.88（ROUND_HEIGHT） | 水瓶 14.1 ~ 15.6 cm / 实测 17.7 cm |
  | 扁平物体的高度 | × 0.3 ~ 1.0（FLAT_HEIGHT） | 细长遥控器 0.3 ~ 0.8 cm / 实测 1.3 cm；电视遥控器 0.8 / 2.0 cm |
  | 头部粗定位的平移 | 1 ~ 2 cm，方向任意（HEAD_SHIFT） | 任务说明给出的量级；记录中头部粗略占地与闭环估计的中心相差 0.3 ~ 2 cm |
  | 点提示分割到相邻物体 | 不随机取，由调用方用 head_merge 指定 | 纸巾包头部粗略占地 4.8 × 0.6 cm（实际约 9 × 6 cm，20261120_r1）；浅蓝眼镜盒被水瓶遮挡，头部占地 13.1 cm（20261119_r1） |
"""

from __future__ import annotations

import numpy as np

SERVO_LONG = 0.20
SERVO_SHORT = 0.15
ROUND_DIAMETER = (0.72, 0.86)
ROUND_HEIGHT = (0.80, 0.88)
FLAT_HEIGHT = (0.3, 1.0)
FLAT_BELOW = 0.025                  # 高度不超过该值 m 的物体按“扁平”取高度误差
HEAD_SHIFT = (0.01, 0.02)


def recorded(scene: dict) -> dict:
    """回放场景中各物体当时的闭环估计误差（没有闭环估计记录的物体不给误差）。"""
    spec = {}
    for o in scene["objects"]:
        rec = o.get("recorded") or {}
        if not rec.get("servo_cm"):
            continue
        L, W, H = o["size"]
        sl, sw = float(rec["servo_cm"][0]) / 100.0 / L, float(rec["servo_cm"][1]) / 100.0 / W
        sh = float(rec["est_height"]) / H if rec.get("est_height") else 1.0
        spec[o["name"]] = {"dims_scale": [round(sl, 3), round(sw, 3), round(sh, 3)]}
    return spec


def sampled(objects: dict, seed: int) -> dict:
    """按模块说明的量级随机取。objects：{名称: {"size": [长, 宽, 高], "round": 是否圆形 / 透明}}。"""
    rng = np.random.default_rng(seed)
    spec = {}
    for name in sorted(objects):
        o = objects[name]
        H = float(o["size"][2])
        if o.get("round"):
            d = float(rng.uniform(*ROUND_DIAMETER))
            scale = [d, d, float(rng.uniform(*ROUND_HEIGHT))]
        else:
            scale = [1.0 + float(rng.uniform(-SERVO_LONG, SERVO_LONG)), 1.0 + float(rng.uniform(-SERVO_SHORT, SERVO_SHORT)),
                     float(rng.uniform(*FLAT_HEIGHT)) if H <= FLAT_BELOW else 1.0]
        a, r = float(rng.uniform(0.0, 2.0 * np.pi)), float(rng.uniform(*HEAD_SHIFT))
        spec[name] = {"dims_scale": [round(x, 3) for x in scale], "head_shift": [round(r * np.cos(a), 4), round(r * np.sin(a), 4)]}
    return spec


def install(world, monkeypatch, spec: dict) -> None:
    """在合成世界 world（test_run.World 或其子类）上安装误差 spec。头部图像的误差经 world.head_shift / world.head_merge 生效
    （test_replay.ReplayWorld 支持；test_run.World 没有这两个属性时只安装闭环估计的误差）。"""
    import approach as ap
    from test_approach import ARM

    cal = world.cal
    e1 = np.array([1.0, 0.0, 0.0])
    n_w = np.asarray(cal.table_n[ARM], float)
    e1 = e1 - (e1 @ n_w) * n_w
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n_w, e1)
    if hasattr(world, "head_shift"):
        world.head_shift.update({k: v["head_shift"][0] * e1 + v["head_shift"][1] * e2 for k, v in spec.items() if v.get("head_shift")})
        world.head_merge.update({k: v["head_merge"] for k, v in spec.items() if v.get("head_merge")})
    run0 = ap.run

    def run(svc_, arm, t, **k):
        r = run0(svc_, arm, t, **k)
        name = world.tracked
        it = world.items.get(name) if k.get("pregrasp", True) else None
        sp = spec.get(name)
        if it is None or "dims" not in it or sp is None or not (sp.get("dims_scale") or sp.get("centre_shift")):
            return r
        L, W, H = (float(x) * float(s) for x, s in zip(it["dims"], sp.get("dims_scale") or (1.0, 1.0, 1.0)))
        n = np.asarray(cal.table_n[arm], float)
        foot_w, ax_w = np.asarray(it["foot"], float), np.asarray(it["axis"], float)
        if sp.get("centre_shift"):
            foot_w = foot_w + sp["centre_shift"][0] * ax_w + sp["centre_shift"][1] * np.cross(n_w, ax_w)
        P = np.asarray(cal.to_arm(ARM, arm, [foot_w, foot_w + ax_w]), float) if arm != ARM else np.array([foot_w, foot_w + ax_w])
        foot = P[0] - cal.height_of(arm, P[0]) * n
        axis = P[1] - P[0]
        axis = axis - (axis @ n) * n
        axis /= np.linalg.norm(axis)
        if W > L:                                           # 误差使短边超过长边：估计器给出的长边是较长的一条
            L, W, axis = W, L, np.cross(n, axis)
        c_dir = np.cross(n, axis)
        psi = float(np.arctan2(c_dir[1], c_dir[0]))
        if r.get("psi") is not None and np.cos(psi - float(r["psi"])) < 0:      # 开合方向的两个取向等价：取与闭环接近结束时的夹爪朝向接近的
            psi = float(np.arctan2(-c_dir[1], -c_dir[0]))
        e = dict(r["estimate"], centre=foot, axis=axis, length=L, width=W, height=H, height_top=H, height_upper=H + 0.005)
        R = cal.approach_R(arm, foot + H * n, psi, 0.0)
        cf = foot
        if r.get("aim_axis") is not None and abs(float(r.get("aim_off") or 0.0)) > 1e-6:
            cf = cf + float(r["aim_off"]) * (axis if float(axis @ np.asarray(r["aim_axis"], float)) >= 0 else -axis)
        return dict(r, estimate=e, centre_final=cf, R=R, psi=psi, tilt=0.0, mode="top")

    monkeypatch.setattr(ap, "run", run)
