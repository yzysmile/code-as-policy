"""落定模型（settle.py）的离线测试。尺寸取实测物体与 tray7 的格（只用于验证）。
常量名（SLOT0、SLOT1、SLOT3、SLOT4、ROUND5）与说明中的格号为 tray7 的旧编号（2026-12-01 16:03 之前）；用户的编号为
旧 0→1、1→2、2→5、3→3、4→4、5→6、6→7（这些常量是独立的尺寸数据，不按格号读取模型）。

    cd rb && uv run --no-project --python 3.11 --with numpy --with pytest python -m pytest test_settle.py -q
"""
import numpy as np

import settle as st

SLOT0 = {"shape": "rect", "length": 0.123, "width": 0.0775, "rim_h": 0.1018, "rim_lo": 0.0851, "floor_h": 0.0038}
SLOT4 = {"shape": "rect", "length": 0.0815, "width": 0.0775, "rim_h": 0.1129, "rim_lo": 0.101, "floor_h": 0.0038}
ROUND5 = {"shape": "round", "length": 0.087, "width": 0.087, "rim_h": 0.1197, "rim_lo": 0.1077, "floor_h": 0.0038}
CASE = (0.062, 0.033, 0.161)                                # 灰色眼镜盒：宽、厚、长（长轴为第 3 个轴）
REMOTE = (0.048, 0.020, 0.200)                              # 电视遥控器


def pose(size, tilt_deg, phi_deg=0.0, low=0.0138, xy=(0.0, 0.0)):
    """长轴（第 3 个轴）偏离竖直 tilt、偏向方位角 phi，宽沿 x；底面中心在 xy 上方，最低点高 low。返回 (R, centre)。"""
    t, p = np.radians(tilt_deg), np.radians(phi_deg)
    d = np.array([np.cos(p), np.sin(p), 0.0])
    u = np.cos(t) * np.array([0.0, 0.0, 1.0]) + np.sin(t) * d
    R = st._rot_to(np.array([0.0, 0.0, 1.0]), u)
    half = 0.5 * np.asarray(size, float)
    dz = half[0] * abs(R[2, 0]) + half[1] * abs(R[2, 1])
    pb = np.array([xy[0], xy[1], low + dz])
    return R, pb + half[2] * u


def run(slot, size, *a, **k):
    R, c = pose(size, *a, **k)
    return st.settle(slot, size, R, c), R, c


def test_small_tilt_returns_upright_on_the_floor():
    """眼镜盒立着、沿格 0 长边偏 12° 松开（示教的范围）：回正落到内底，顶端 = 内底 + 长边；竖直松开同样。"""
    for tilt in (0.0, 12.0, -12.0):
        r, _, _ = run(SLOT0, CASE, tilt)
        assert r["state"] == "upright" and r["entered"] and abs(r["top"] - (0.0038 + 0.161)) < 1e-6 and r["overhang"] == 0.0, r
        assert st.acceptable(r) and abs(r["drop"] - 0.01) < 1e-6
        assert abs(r["R"][2, 2] - 1.0) < 1e-9 and abs(r["centre"][2] - (0.0038 + 0.0805)) < 1e-6


def test_large_tilt_of_a_thin_object_leans_on_the_wall():
    """电视遥控器（厚 20 mm、长 200 mm）沿厚度方向偏 10° 松开：重心越过支点，斜靠在沿口上；顶端低于直立时，沿口以上伸出开口。
    重心在开口之内（com_out ≤ 0）：可接受（此前因伸出开口而不接受）；顶端不低于直立时。偏 4° 时回正。
    登记的占地不超出开口（2026-11-25 起；此前在倾斜一侧向外延伸伸出量）：伸出量记在 "over" 与倾斜一侧的 "reach" 中。"""
    r, _, _ = run(SLOT4, REMOTE, 10.0, 90.0)
    assert r["state"] == "leaning" and r["entered"] and r["com_out"] <= 0.0 and st.acceptable(r), r
    assert np.radians(10.0) < r["lean_min"] <= r["lean"] < np.radians(40.0) and r["overhang"] > 0.02
    assert 0.0038 + 0.15 < r["top"] < 0.0038 + 0.2011
    reg = st.registered(r, SLOT4)
    assert abs(reg["over"] - r["overhang"]) < 1e-9 and reg["ly"] == SLOT4["width"] and reg["lx"] <= SLOT4["length"]
    assert reg["cy"] == 0.0 and reg["top"] >= 0.0038 + 0.200                                     # 占地在开口以内；顶端不低于直立时
    assert abs(reg["reach"][3] - r["overhang"]) < 1e-9 and reg["reach"][:3] == [0.0, 0.0, 0.0]   # 向 +y 一侧伸出
    r2, _, _ = run(SLOT4, REMOTE, -10.0, 90.0)
    reg2 = st.registered(r2, SLOT4)
    assert abs(reg2["reach"][2] - r2["overhang"]) < 1e-9 and reg2["reach"][3] == 0.0 and reg2["cy"] == 0.0     # 倒向另一侧
    assert run(SLOT4, REMOTE, 4.0, 90.0)[0]["state"] == "upright"


def test_leaning_is_rejected_when_the_centre_of_mass_is_not_inside_the_opening():
    """斜靠的可接受判据是“重心在开口之内”：长 30 cm 的物体斜靠在深 8 cm 的格（格 0 的低沿口一侧）里，重心高出沿口且水平位置越过格壁平面，
    判为翻出或 com_out > 0，不可接受；同一物体长 16 cm 时重心在开口之内，可接受。"""
    slot = dict(SLOT4, rim_h=0.0851, rim_lo=0.0851)
    r, _, _ = run(slot, (0.048, 0.020, 0.300), 12.0, 90.0)
    assert not st.acceptable(r) and (r["state"] == "out" or r["com_out"] > 0.0), r
    r, _, _ = run(slot, (0.048, 0.020, 0.160), 12.0, 90.0)
    assert r["state"] == "leaning" and r["com_out"] <= 0.0 and st.acceptable(r), r


def test_interference_at_release_uses_the_real_shape_and_the_rim_plane():
    """松开时是否与格壁干涉按三维外形与沿口平面判定（settle._wall_excess）。
    ① 沿口为斜面（tray7 格 0：沿长边一端 85 mm、另一端 102 mm）：物体朝低的一侧倾斜时，侧面在该侧沿口以上才越过格壁平面，不算干涉；
       不给 rim_plane（各处按最高沿口 102 mm）时判为干涉。朝高的一侧同样倾斜仍为干涉。
    ② 斜向倾斜（偏向格的对角）：按两个平面各自的投影宽度判定时过严，三维外形实际在开口以内。"""
    g = (0.1018 - 0.0851) / 0.123                           # 沿格长边的沿口坡度
    slot_p = dict(SLOT0, rim_plane=(0.5 * (0.1018 + 0.0851), g, 0.0))
    R, c = pose(CASE, 22.0, 180.0, low=0.0138)              # 朝 −x（低的一侧）偏 22°
    assert st.settle(SLOT0, CASE, R, c)["state"] == "blocked"
    r = st.settle(slot_p, CASE, R, c)
    assert r["state"] != "blocked" and r["wall_excess"] <= 0.0, r
    R, c = pose(CASE, 22.0, 0.0, low=0.0138)                # 朝 +x（高的一侧）
    assert st.settle(slot_p, CASE, R, c)["state"] == "blocked"
    # 三维判定与逐点取样一致：外形表面低于沿口平面的点都在开口以内
    for tilt, phi in ((10.0, 45.0), (15.0, 135.0), (20.0, 225.0), (8.0, 300.0)):
        R, c = pose(CASE, tilt, phi, low=0.0138)
        r = st.settle(slot_p, CASE, R, c)
        half = 0.5 * np.asarray(CASE)
        g_ = np.linspace(-1, 1, 41)
        P = np.array([c + R @ (half * np.array([a_, b_, c_])) for a_ in g_ for b_ in g_ for c_ in g_ if max(abs(a_), abs(b_), abs(c_)) > 0.999])
        below = P[:, 2] < slot_p["rim_plane"][0] + g * P[:, 0]
        ex = max(np.max(np.abs(P[below, 0])) - 0.5 * SLOT0["length"], np.max(np.abs(P[below, 1])) - 0.5 * SLOT0["width"])
        assert abs(ex - r["wall_excess"]) < 1.5e-3 and (r["state"] == "blocked") == (r["wall_excess"] > 1e-6), (tilt, phi, ex, r["wall_excess"])


def test_short_object_leaning_below_the_rim_is_acceptable():
    """矮于格深的物体（积木立着，59 × 29 × 13 mm）倒向格壁：顶端的棱靠在格壁上，全部低于沿口，不伸出开口，可接受。"""
    r, _, _ = run(SLOT4, (0.029, 0.013, 0.059), 20.0, 90.0)
    assert r["state"] in ("leaning", "flat") and r["overhang"] <= 0.0 and st.acceptable(r) and r["top"] < SLOT4["rim_lo"], r


def test_bottom_over_the_rim_is_on_the_rim_or_out():
    """底面的一部分在开口以外：搭在沿口上；重心也在开口以外：翻出。松开时的位姿已进入格壁：blocked。"""
    r, _, _ = run(SLOT4, CASE, 0.0, low=0.14, xy=(0.02, 0.0))
    assert r["state"] == "on_rim" and not r["entered"] and not st.acceptable(r), r
    assert run(SLOT4, CASE, 0.0, low=0.14, xy=(0.06, 0.0))[0]["state"] == "out"
    assert run(SLOT4, CASE, 0.0, low=0.05, xy=(0.02, 0.0))[0]["state"] == "blocked"
    r, _, _ = run(SLOT4, CASE, 25.0, 0.0, low=0.02)           # 插入 9 cm、偏 25°：侧面越过格壁
    assert r["state"] == "blocked", r


def test_shallow_insert_with_tilt_slides_in_when_the_centre_of_mass_is_inside():
    """只插入 2 cm、沿宽度方向偏 12°（格 4 沿该方向每侧余量 9.75 mm）：下落途中侧面碰到沿口，重心在开口以内，绕沿口转回并滑入，回正。
    “悬挂长度项”（假定 TCP 以下整段都在格内）对该构型只允许约 5°。"""
    r, _, _ = run(SLOT4, CASE, 12.0, 0.0, low=SLOT4["rim_h"] - 0.02)
    assert r["state"] == "upright" and abs(r["drop"] - (SLOT4["rim_h"] - 0.02 - 0.0038)) < 1e-6, r


def test_tall_object_above_the_rim_tilted_far_ends_on_the_rim():
    """在沿口上方松开、偏 30° 的长物体：下落途中侧面碰到沿口时重心已越过沿口，搭在沿口上。"""
    r, _, _ = run(SLOT4, REMOTE, 30.0, 0.0, low=SLOT4["rim_h"] + 0.005)
    assert r["state"] in ("on_rim", "out") and not r["entered"], r


def test_round_slot_and_cylinder():
    """水瓶（Ø65、高 177 mm）放进 Ø87 mm 圆格：偏 3° 回正；圆柱在圆格中偏心 15 mm 时底面越出开口。"""
    size = (0.065, 0.065, 0.177)
    R, c = pose(size, 3.0, 40.0)
    r = st.settle(ROUND5, size, R, c, round_body=True)
    assert r["state"] == "upright" and abs(r["top"] - (0.0038 + 0.177)) < 1e-6, r
    R, c = pose(size, 0.0, low=0.14, xy=(0.015, 0.0))
    assert st.settle(ROUND5, size, R, c, round_body=True)["state"] == "on_rim"


def test_unknown_floor_keeps_the_release_height():
    """内底未知：物体按停在松开时的高度计，顶端 = 松开时的最低点 + 长边（上界）。"""
    slot = dict(SLOT4, floor_h=None)
    r, _, _ = run(slot, CASE, 0.0, low=SLOT4["rim_h"] - 0.03)
    assert r["state"] == "upright" and abs(r["top"] - (SLOT4["rim_h"] - 0.03 + 0.161)) < 1e-6 and r["drop"] == 0.0


def test_path_and_finger_hits():
    """落定途中的取样：先竖直下落再转回。物体沿开合方向偏 12° 松开、转回时扫过张开余量 5 mm 的手指；余量 30 mm 时不碰。"""
    r, R, c = run(SLOT0, CASE, 12.0, 0.0)
    P = st.path(r, R, c)
    assert np.allclose(P[0][1], c) and np.allclose(P[-1][1], r["centre"]) and np.allclose(P[-1][0], r["R"]) and len(P) >= 7
    # 手指在物体长轴 0.75 处的两侧（沿 x），相对松开时的物体表面各留 gap
    u = R[:, 2]
    grip = c + 0.25 * 0.161 * u
    for gap, hit in ((0.005, True), (0.030, False)):
        pts = [grip + sg * (0.5 * 0.062 + gap + 0.0045) * R[:, 0] + dz * np.array([0, 0, 1.0]) for sg in (1, -1) for dz in (0.0, 0.01)]
        assert st.hits(pts, 0.0045, CASE, P) == hit, (gap, hit)


def test_registered_extent_is_from_the_floor_and_inside_the_slot():
    """登记范围（settle.registered）：2026-11-20 浅蓝眼镜盒（160 × 69 × 40 mm）立在 tray7 的格 2（165.5 × 87.5 mm，沿口 85~108 mm，
    内底 3.8 mm）。顶端从内底算起：厚度方向站不住（40 / 160 < 0.33），取可能倒向格壁时的最高值 hypot(长, 厚) ≈ 16.5 cm，即约 16.9 cm；
    此前按“沿口 + 长边”约 26 cm。占地：宽沿格长边时，该方向站得住，只占 69 mm + 两侧各 1 cm（格长 165.5 mm 的一半多一点）；
    厚度方向可能倒向任一侧，取该方向的整个开口。占地不超出开口。"""
    slot2 = {"shape": "rect", "length": 0.1655, "width": 0.0875, "rim_h": 0.1079, "rim_lo": 0.0852, "floor_h": 0.0038}
    size = (0.069, 0.040, 0.160)
    R, c = pose(size, 2.5, 90.0, low=0.065)
    r = st.settle(slot2, size, R, c)
    reg = st.registered(r, slot2)
    assert r["state"] == "upright" and abs(reg["top"] - (0.0038 + np.hypot(0.160, 0.040))) < 1e-6 and reg["top"] < 0.17
    assert abs(reg["lx"] - 0.089) < 1e-6 and abs(reg["cx"]) < 1e-6 and reg["ly"] == slot2["width"] and reg["cy"] == 0.0
    # 厚沿格长边：两个方向中厚度方向取整个开口（长边），宽度方向 89 mm 超过开口宽 87.5 mm → 截到开口
    R2 = R @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    reg2 = st.registered(st.settle(slot2, size, R2, c), slot2)
    assert reg2["lx"] == slot2["length"] and reg2["ly"] <= slot2["width"] + 1e-9
    # 截面接近正方的矮物体（积木平放 59 × 29 × 13）：两个方向都站得住，顶端 = 内底 + 厚
    blk = (0.059, 0.029, 0.013)
    Rb, cb = pose(blk, 0.0, low=0.02)
    regb = st.registered(st.settle(slot2, blk, Rb, cb), slot2)
    assert abs(regb["top"] - (0.0038 + 0.013)) < 1e-9 and abs(regb["lx"] - 0.079) < 1e-6 and abs(regb["ly"] - 0.049) < 1e-6


def test_fall_out_measures_the_flattened_footprint_of_objects_released_above_the_rim():
    """settle.fall_out：物体整体在沿口以上、倾斜超过 FREE_TILT 松开时，以最低的角点为支点倒平后的占地超出开口的距离。
    细长遥控器（14.5 × 3.5 × 1.3 cm）在 15.9 × 4.9 cm 的格上方 3 cm、沿长边倾斜 41° 松开：倒平后一端越出开口（2026-11-19 滑进相邻的格）；
    倾斜 8° 不算；最低点低于沿口（已进入格内，由格壁约束）不算；7 × 3 × 4 cm 的小物体在 12.3 × 7.8 cm 的格上方沿格长边倾斜 30° 不超出。"""
    slot = {"shape": "rect", "length": 0.159, "width": 0.049, "rim_h": 0.12}
    size = np.array([0.145, 0.035, 0.013])
    rot_y = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])   # noqa: E731
    c = np.array([0.0, 0.0, 0.12 + 0.03 + 0.06])
    assert st.fall_out(slot, size, rot_y(np.radians(41.0)), c) > 0.004
    assert st.fall_out(slot, size, rot_y(np.radians(8.0)), c) == 0.0
    assert st.fall_out(slot, size, rot_y(np.radians(41.0)), np.array([0.0, 0.0, 0.12])) == 0.0
    big = {"shape": "rect", "length": 0.123, "width": 0.078, "rim_h": 0.10}
    assert st.fall_out(big, np.array([0.07, 0.03, 0.04]), rot_y(np.radians(30.0)), np.array([0.0, 0.0, 0.16])) < 0.0
    rot_x = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])   # noqa: E731
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])                              # 长边沿格的短边（7.8 cm）
    assert st.fall_out(big, np.array([0.07, 0.03, 0.04]), rot_x(np.radians(35.0)) @ Rz, np.array([0.0, 0.0, 0.16])) > 0.0



def test_right_out_flags_tall_objects_whose_bottom_swings_onto_the_rim_when_they_right_themselves():
    """settle.right_out：松开时下端不低于沿口最低处的物体，绕中心转正后截面超出开口的距离（下端搭在沿口上）。电视遥控器
    （2 × 5 × 20 cm，5 cm 沿格宽 7.75 cm）在 SLOT4 上方偏离竖直 9° 松开、下端在格中心附近：转正绕中心，下端横移约 1.6 cm 到
    中心的正下方，越出开口（2026-12-03 离线回放 20261119_r1 中卡在沿口上）；同一下端位置竖直松开不超出；下端低于沿口最低处
    （已被格壁围住）时为 0，walled=False 时照样判断。"""
    size = np.array([0.02, 0.05, 0.20])
    a = np.radians(9.0)
    R9 = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])      # 上端偏向 -y
    dz = 0.5 * (0.20 * np.cos(a) + 0.05 * np.sin(a))
    bottom_y = -0.004
    c9 = np.array([0.0, bottom_y - 0.1 * np.sin(a), SLOT4["rim_h"] + 0.003 + dz])          # 下端中心在 y = -4 mm，最低点高出沿口 3 mm
    assert st.right_out(SLOT4, size, R9, c9) > 0.004
    assert st.right_out(SLOT4, size, np.eye(3), np.array([0.0, bottom_y, SLOT4["rim_h"] + 0.103])) < 0.0
    c_low = c9 - np.array([0.0, 0.0, 0.035])                 # 最低点低于沿口最低处约 2 cm
    assert st.right_out(SLOT4, size, R9, c_low) == 0.0
    assert st.right_out(SLOT4, size, R9, c_low, walled=False) > 0.004


# ---------------------------------------------------------------- 滑倒后斜躺的候选状态与按图像选择（2026-11-25）----
SLOT1 = dict(SLOT0, rim_plane=(0.0944, 0.1326, -0.0005))    # tray7 的 1 号格（与 0 号格同尺寸）：沿口平面沿格长边每米升高 0.13 m（前低后高）
SLOT3 = {"shape": "rect", "length": 0.0815, "width": 0.0775, "rim_h": 0.1129, "rim_lo": 0.101, "floor_h": 0.0038,
         "rim_plane": (0.1083, 0.1337, 0.0007)}             # 3 号格（4 号格尺寸相同）
BAR = (0.035, 0.013, 0.145)                                 # 细长遥控器：宽、厚、长


def test_lying_states_follow_the_slot_and_object_dimensions():
    """斜躺的候选状态（settle.lying）：只按格的内尺寸与物体尺寸计算。2026-11-25 实机的三件：
      细长遥控器 145 × 35 × 13 mm 在 3 号格（81.5 × 77.5 mm，沿口 101~113 mm）：搭在沿口上，顶端 12.2~13.4 cm（原登记 17.1 cm）；
      灰色眼镜盒 161 × 62 × 33 mm 在 1 号格（123 × 77.5 mm，沿口 85~102 mm）：沿格长边斜躺、搭在前沿口上时最低，朝下一面的上端 10.5 cm、
      上端角点 13.1 cm，伸出开口 2.3 cm（实拍：一端搭在前沿口上并伸出托盘）；
      电视遥控器 200 × 48 × 20 mm 在 4 号格：斜躺时顶端也不低于 17.1 cm（不可能低到沿口附近）。
    长度不超过格壁间距的物体平躺在内底上（2026-11-24 灰色眼镜盒在 165.5 mm 长的 2 号格里倒下平躺）；内底未知的格没有候选。"""
    bar = {c["wall"]: c for c in st.lying(SLOT3, 0.145, BAR[:2])}
    assert set(bar) == {"+x", "-x", "+y", "-y"} and all(c["rest"] == "rim" for c in bar.values()), bar
    assert 0.121 < min(c["top_lo"] for c in bar.values()) < 0.124 and 0.132 < max(c["top"] for c in bar.values()) < 0.136, bar
    assert all(0.005 < c["over"] < 0.02 for c in bar.values())                                   # 上端越过所靠的格壁 1~2 cm
    assert bar["-x"]["top_lo"] < bar["+x"]["top_lo"]                                              # 倒向沿口较低的一侧时更低
    case = {c["wall"]: c for c in st.lying(SLOT1, 0.161, CASE[:2])}
    assert abs(case["-x"]["top_lo"] - 0.105) < 0.002 and abs(case["-x"]["top"] - 0.131) < 0.002 and abs(case["-x"]["over"] - 0.023) < 0.002, case["-x"]
    assert case["+y"]["top_lo"] > 0.14                                                           # 沿格短边（77.5 mm）斜躺时高得多
    tv = st.lying(SLOT3, 0.200, REMOTE[:2])
    assert min(c["top_lo"] for c in tv) > 0.17 and min(c["top_lo"] for c in tv) > SLOT3["rim_h"] + 0.05, tv
    slot2 = {"shape": "rect", "length": 0.1655, "width": 0.0875, "rim_h": 0.1079, "rim_lo": 0.0852, "floor_h": 0.0038}
    flat = {c["wall"]: c for c in st.lying(slot2, 0.161, CASE[:2])}
    assert flat["+x"]["rest"] == "floor" and abs(flat["+x"]["top_lo"] - (0.0038 + 0.033)) < 1e-9 and flat["+x"]["top"] < slot2["rim_lo"]
    assert st.lying(dict(SLOT3, floor_h=None), 0.145, BAR[:2]) == []
    # 细杆（笔，Ø 1 cm、长 13 cm）在 3 号格里沿开口对角线能整件躺在沿口以下；截面宽的物体对角线上没有更多空间
    pen = {c["wall"]: c for c in st.lying(SLOT3, 0.13, (0.01, 0.01))}
    assert "diag" in pen and pen["diag"]["top"] < SLOT3["rim_lo"] and pen["diag"]["rest"] == "wall" and pen["diag"]["over"] == 0.0, pen
    assert "diag" not in bar
    # 圆格（Ø 87 mm）里 Ø 65 mm、高 19 cm 的水瓶：只有一项，至多偏约 13°，顶端不低于 18 cm
    rnd = st.lying(ROUND5, 0.19, (0.065, 0.065))
    assert len(rnd) == 1 and rnd[0]["wall"] == "r" and 10.0 < rnd[0]["lean_deg"] < 16.0 and rnd[0]["top_lo"] > 0.18, rnd


def test_candidates_only_add_lying_states_for_objects_that_cannot_stand():
    """候选状态（settle.candidates）：第 0 项为模型判定的状态与 registered 的顶端上界；某个方向上站不住的物体另有斜躺的各项，各方向都
    站得住的物体（深蓝眼镜盒 91 × 51 × 40 mm 立起：40 / 91 > 0.33）没有；未进格的结果为空。length 给出时斜躺按它计（不含抓取点偏差的余量）。"""
    r, _, _ = run(SLOT3, BAR, 2.0, 90.0)
    c = st.candidates(r, SLOT3)
    assert r["state"] == "upright" and c[0] == {"state": "upright", "top": st.registered(r, SLOT3)["top"]} and len(c) == 5, c
    assert all(x["state"] == "slid" for x in c[1:]) and r["sect"] == [0.035, 0.013]
    c_long = st.candidates(r, SLOT3, length=0.155)
    assert min(x["top_lo"] for x in c_long[1:]) > min(x["top_lo"] for x in c[1:])
    blue = (0.051, 0.040, 0.091)
    rb, _, _ = run(SLOT3, blue, 0.0)
    assert rb["state"] == "upright" and len(st.candidates(rb, SLOT3)) == 1
    assert st.candidates({"entered": False}, SLOT3) == []


def test_measured_top_selects_a_lying_state_only_when_it_is_geometrically_possible():
    """按图像测得的顶端在候选状态中选择（settle.choose），用 2026-11-25 三件立起放入的物体的数据（slot_top_check 的沿口最低处 + 测得的
    伸出高度；尺寸取闭环估计，长边不含余量）：
      细长遥控器（估计 153 × 38 × 5.5 mm，3 号格）：测得 10.1 + 1.9 = 12.0 cm，与斜躺（12.5~13.4 cm）相符 → 13.4 cm（原登记 17.1 cm）；
      灰色眼镜盒（估计 153 × 59 × 22.5 mm，1 号格）：测得 8.5 + 2.0 = 10.5 cm，与沿格长边斜躺的两项相符 → 12.3 cm（原登记 16.9 cm），
      伸出只记在格长边的两侧；
      电视遥控器（估计 211 × 52 × 10 mm，4 号格，实际立着、伸出约 9.5 cm）：测得 10.1 + 3.4 = 13.5 cm，比斜躺的下界 17.3 cm 还低 3.8 cm：
      测量低估，与任何候选都不相符 → None（保持原登记 23.0 cm）。
    测得值高于斜躺的上界 2 cm 以上（物体仍立着）同样返回 None，在上界以上、容差以内时登记不低于测得值；没有斜躺候选时 lowest_top 为 None。"""
    bar = st.lying(SLOT3, 0.1534, (0.0382, 0.0055))
    got = st.choose(bar, 0.101 + 0.019)
    assert got is not None and got["state"] == "slid" and abs(got["top"] - 0.134) < 0.002 and sorted(got["walls"]) == ["+x", "+y", "-x", "-y"], got
    assert all(0.01 < v < 0.02 for v in got["reach"]) and abs(st.lowest_top(bar) - 0.125) < 0.002
    case = st.lying(SLOT1, 0.1526, (0.0586, 0.0225))
    got = st.choose(case, 0.085 + 0.020)
    assert got is not None and sorted(got["walls"]) == ["+x", "-x"] and abs(got["top"] - 0.123) < 0.002, got
    assert got["reach"][2:] == [0.0, 0.0] and got["reach"][0] > 0.01 and got["reach"][1] > 0.0     # 只在格长边的两侧伸出
    tv = st.lying(SLOT3, 0.2109, (0.0521, 0.010))
    assert abs(st.lowest_top(tv) - 0.173) < 0.002 and st.choose(tv, 0.101 + 0.034) is None
    assert st.choose(tv, 0.101 + 0.125) is None and st.choose(bar, 0.101 + 0.06) is None           # 高于斜躺的上界 2 cm 以上：仍立着
    assert abs(st.choose(tv, 0.101 + 0.095)["top"] - 0.196) < 1e-9                                 # 上界以上、容差以内：不低于测得值
    assert st.lowest_top([{"state": "upright", "top": 0.2}]) is None and st.choose([{"state": "upright", "top": 0.2}], 0.12) is None

