"""放置目标（dest.py）的离线测试，不需要机械臂与标定文件。

    cd rb && uv run --no-project --python 3.11 --with numpy --with pytest python -m pytest test_dest.py -q

tray7 的格号自 2026-12-01 16:03 起采用用户的编号（旧 → 新：0→1、1→2、2→5、3→3、4→4、5→6、6→7；d["slots"] 的序号 = 格号 − 1）。
本文件的断言与说明（包括对过去实机记录的转述）一律按新编号书写。
"""

from __future__ import annotations

import numpy as np
import pytest

import dest as dst

EST = {"centre": [-0.39, 0.17, 0.0], "axis": [1.0, 0.0, 0.0], "length": 0.28, "width": 0.18, "height": 0.12, "height_upper": 0.135}


def test_container_is_one_slot_with_the_estimate_values():
    """篓子：只含一个放置位的 dest，数值即观察容器得到的估计；沿口高度取估计的高度上界。"""
    d = dst.container("basket", EST)
    assert (d["name"], d["kind"], d["release"], len(d["slots"])) == ("basket", "container", "above_rim", 1)
    s = dst.slot_of(d)
    assert s["rim_h"] == 0.135 and s["floor_h"] is None and s["occupied"] is False
    assert (s["length"], s["width"]) == (0.28, 0.18)
    assert np.allclose(s["centre"], EST["centre"]) and np.allclose(s["axis"], EST["axis"])
    assert s["height"] == 0.12 and s["height_upper"] == 0.135          # 估计中的其余字段保留（任务记录使用）


def test_bad_slot_index_and_unimplemented_kinds_are_rejected():
    d = dst.container("basket", EST)
    with pytest.raises(ValueError, match="没有第 1 个放置位"):
        dst.slot_of(d, 1)
    assert dst.check(d) is d
    with pytest.raises(NotImplementedError, match="类别"):
        dst.check(dict(d, kind="surface"))
    with pytest.raises(NotImplementedError, match="松开方式"):
        dst.check(dict(d, release="insert"))


def _tray():
    import dest_model

    return dst.from_model("tray", dest_model.load("tray7"), np.array([-0.4, 0.2, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))


def test_model_dest_has_one_slot_per_cavity_in_the_arm_frame():
    d = _tray()
    assert (d["kind"], d["release"], len(d["slots"])) == ("container", "lower", 7) and dst.check(d) is d
    assert abs(d["rim_max"] - 0.1199) < 1e-3 and abs(dst.carry_top(d, 0) - d["rim_max"]) < 1e-9
    long_slot, round_slot = d["slots"][6], d["slots"][5]
    assert long_slot["shape"] == "rect" and abs(long_slot["length"] - 0.1585) < 1e-3 and abs(long_slot["width"] - 0.0485) < 1e-3
    assert np.allclose(long_slot["centre"], [-0.4 + 0.0498, 0.2 + 0.1058, 0.0], atol=1e-3) and abs(abs(long_slot["axis"][0]) - 1.0) < 1e-6
    assert round_slot["shape"] == "round" and abs(round_slot["length"] - 0.087) < 1e-3 and abs(round_slot["floor_h"] - 0.0038) < 1e-4
    assert abs(d["length"] - 0.267) < 1e-3 and np.allclose(d["centre"], [-0.4, 0.2, 0.0])     # 整个外形的占地（搬运高度与路径检查用）
    turned = dst.from_model("tray", __import__("dest_model").load("tray7"), [-0.4, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    assert np.allclose(turned["slots"][6]["centre"], [-0.4 - 0.1058, 0.2 + 0.0498, 0.0], atol=1e-3)     # 朝向转 90°


def test_choose_slot_by_fit_then_least_waste():
    d = _tray()
    block = dst.choose_slot(d, 0.07, 0.03)                                # 7 × 3 cm：方格放不下（长边超出），取浪费最小的长条格
    assert block["id"] == 7 and block["along"] == "axis"
    d["slots"][block["slot"]]["occupied"] = True
    assert dst.choose_slot(d, 0.07, 0.03)["id"] in (1, 2)                 # 长条格已占用：下一个是 78 × 123 的矩形格
    bank = dst.choose_slot(d, 0.14, 0.07)                                 # 充电宝 14 × 7 cm：只有 88 × 166 的大矩形格放得进
    assert bank["id"] == 5 and bank["along"] == "axis" and bank["margin"] >= dst.FIT_MARGIN
    bottle = dst.choose_slot(d, 0.065, 0.065, round_obj=True)             # 直径 6.5 cm 的瓶子：留足余量后放不进 77.5 mm 宽的方格，取圆格
    assert bottle["along"] is None and bottle["id"] == 6
    assert dst.choose_slot(d, 0.065, 0.065, hint=5, round_obj=True)["id"] == 5      # 指定大矩形格
    d["slots"][5]["occupied"] = True                                      # 序号 5 = 6 号圆格
    assert dst.choose_slot(d, 0.05, 0.05, round_obj=True)["id"] in (3, 4)           # 圆格已占用，直径 5 cm：方格浪费最小
    assert dst.choose_slot(d, 0.20, 0.05) is None                         # 20 cm 长：平放时没有放得进的格
    for s in d["slots"]:
        s["occupied"] = True
    assert dst.choose_slot(d, 0.03, 0.03) is None


def test_slot_walls_cover_the_tray_except_the_slot_opening():
    """下放时代替整个外形的障碍物：目标格开口以外的部分（至多 4 个矩形），高度为该格的沿口；开口内没有障碍物。"""
    d = _tray()
    s = d["slots"][2]                                                     # 中间的 3 号方格（序号 2）：四周都有
    walls = dst.slot_walls(d, 2)
    assert len(walls) == 4 and all(abs(w["h_up"] - s["rim_h"]) < 1e-9 for w in walls)
    area = sum(w["length"] * w["width"] for w in walls)
    assert abs(area - (d["length"] * d["width"] - s["length"] * s["width"])) < 1e-6

    def inside(w, p):
        v = np.asarray(p, float) - w["foot"]
        return abs(v @ d["axis"]) <= 0.5 * w["length"] and abs(v @ d["yaxis"]) <= 0.5 * w["width"]

    assert not any(inside(w, s["centre"]) for w in walls)
    assert any(inside(w, d["slots"][6]["centre"]) for w in walls)          # 相邻的 7 号格（序号 6）在障碍物内
    assert dst.slot_walls(dst.container("basket", EST), 0) == []


def test_assign_slots_keeps_the_only_fitting_slot_for_the_constrained_object():
    """统一分配：小物体不占掉其他物体唯一放得进的格。2026-11-17 实拍场景：逐件取浪费最小者时积木占了圆格，水瓶没有格可放。
    粗略占地偏大的瓶子（只有不留余量才放得进的格都是 tentative）：此前按浪费面积预留 6 号圆格；2026-12-01 16:03 用户给出格的编号与
    优先级 7 3 1 4 2 5 6 之后，所用格的 order 之和排在浪费面积之前，没有建议时预留 order 最小的 3 号格（tentative），积木放进 7 号格；
    给出建议 6 号格（tray7 的放置规则对瓶子给出）时仍预留 6 号圆格。"""
    d = _tray()
    items = [{"name": "block", "length": 0.059, "width": 0.028, "round": False, "hint": None},
             {"name": "figurine", "length": 0.063, "width": 0.034, "round": False, "hint": None},
             {"name": "power_bank", "length": 0.137, "width": 0.069, "round": False, "hint": None},
             {"name": "bottle", "length": 0.070, "width": 0.069, "round": True, "hint": None}]
    got = dst.assign_slots(d, items)
    assert all(v is not None for v in got.values()), got
    assert got["power_bank"]["id"] == 5 and got["bottle"]["id"] == 6        # 各自唯一放得进的格
    assert len({v["id"] for v in got.values()}) == 4
    hinted = dst.assign_slots(d, [dict(items[0], hint=1), items[1]])        # 指定的格得到满足
    assert hinted["block"]["id"] == 1
    # 头部图像的粗略占地偏大的直立瓶子（7.8 × 6.8 cm，留足余量后只放得进充电宝唯一放得进的 5 号格）：按不留余量预留，积木改用别的格。
    # 没有建议时取 order 最小的 3 号格；建议 6 号格时预留圆格
    coarse = dst.assign_slots(d, items[:3] + [dict(items[3], length=0.078, width=0.068)])
    assert (coarse["bottle"]["id"], coarse["bottle"]["tentative"], coarse["power_bank"]["id"]) == (3, True, 5), coarse
    assert coarse["block"]["id"] not in (3, 5) and not coarse["block"]["tentative"], coarse
    coarse = dst.assign_slots(d, items[:3] + [dict(items[3], length=0.078, width=0.068, hint=6)])
    assert coarse["bottle"] == {"id": 6, "along": None, "alongs": [None], "tentative": True, "mode": "flat"} and coarse["block"]["id"] != 6 and not coarse["block"]["tentative"]
    forced = dst.assign_slots(d, [dict(items[2], hint=7)])                  # 指定的格按粗略占地放不进：仍然预留，执行时按实测确认
    assert forced["power_bank"] == {"id": 7, "along": None, "alongs": None, "tentative": True, "mode": "flat"}
    two_big = dst.assign_slots(d, [items[2], dict(items[2], name="power_bank_2")])   # 只有一个格放得进：放入一件
    assert sorted(v is None for v in two_big.values()) == [False, True]
    # 执行时：优先用分配到的格，不占用留给其他物体的格
    assert dst.choose_slot(d, 0.059, 0.028, hint=got["block"]["id"], avoid={6, 5})["id"] == got["block"]["id"]
    assert dst.choose_slot(d, 0.059, 0.028, avoid={6})["id"] != 6


def test_slot_of_an_object_with_nowhere_else_to_go_is_spared():
    """S2（2026-11-23）：纸巾包（头部占地 15.5 × 6.8 cm，平放只放得进大格）分配到的大格被占用后，其余空格都放不进它：owner_stranded 为 True，
    局部重新决定选格时不占用；其余空格中还有放得进的（小物体）时为 False。立起放得进其他格的细长物体也不算别无去处。"""
    d = _tray()
    big = max(d["slots"], key=lambda s_: float(s_["length"]) * float(s_["width"]))
    tissue = {"length": 0.155, "width": 0.068, "round": False, "upright": None}
    assert dst.owner_stranded(d, big["id"], tissue)
    small = {"length": 0.06, "width": 0.03, "round": False, "upright": None}
    assert not dst.owner_stranded(d, big["id"], small)
    case = {"length": 0.16, "width": 0.07, "round": False, "upright": (0.062, 0.033)}      # 平放只进大格，立起进得了其他格
    assert not dst.owner_stranded(d, big["id"], case)
    others = dict(d, slots=[dict(s_, occupied=s_["id"] != big["id"]) for s_ in d["slots"]])  # 其余格都已占用：小物体也别无去处
    assert dst.owner_stranded(others, big["id"], small)
    # 2026-11-25：其余放得进的空格都已分配给其他尚未放入的物体（reserved）时同样别无去处
    fits_small = [f_["id"] for f_ in dst.slot_fits(dict(d, slots=[dict(s_, occupied=s_["id"] == big["id"]) for s_ in d["slots"]]),
                                                   0.06, 0.03, 0.0)]
    assert fits_small and not dst.owner_stranded(d, big["id"], small, reserved=fits_small[1:])
    assert dst.owner_stranded(d, big["id"], small, reserved=fits_small)


def test_tight_margin_is_used_only_when_no_slot_fits_with_the_preferred_margin():
    """2026-11-18 充电宝：闭环接近估计 151 × 73 mm，按每侧 8 mm 需要 167 mm 长的格（大矩形格 165.5 mm）；按 4 mm 放得进，标为 tight。"""
    d = _tray()
    ch = dst.choose_slot(d, 0.151, 0.073, hint=5)
    assert ch["id"] == 5 and ch["along"] == "axis" and ch["tight"] and dst.FIT_MARGIN_MIN <= ch["margin"] < dst.FIT_MARGIN
    assert dst.choose_slot(d, 0.148, 0.074, hint=5)["tight"] is True       # 实物 148 × 74 mm 也只有按 4 mm 才放得进（短边每侧 6.75 mm）
    assert dst.choose_slot(d, 0.14, 0.07, hint=5)["tight"] is False
    assert dst.choose_slot(d, 0.16, 0.08) is None                          # 每侧不足 4 mm：不放


def test_hint_slot_is_kept_when_it_fits_with_the_minimum_margin():
    """2026-11-19 木块：闭环接近实测 66.3 × 29.3 mm，指定的格 3（81.5 × 77.5 mm）沿长边每侧余量 7.6 mm，比 FIT_MARGIN 少 0.4 mm。此前只在
    “全部格按 8 mm 都放不进”时才放宽到 4 mm，格 3 被排除，木块放进了分配给小遥控器的格 7。指定的格按 FIT_MARGIN_MIN 放得进时优先；
    放不进或已占用时选其他格，并在 hint_why 中写明原因。"""
    d = _tray()
    L, W = 0.06627, 0.0293
    ch = dst.choose_slot(d, L, W, hint=3, avoid={1, 2, 5, 7})
    assert ch["id"] == 3 and ch["tight"] and dst.FIT_MARGIN_MIN <= ch["margin"] < dst.FIT_MARGIN and ch["hint_why"] is None
    assert dst.choose_slot(d, L, W, avoid={1, 2, 5, 7})["id"] == 7                     # 没有指定：仍按余量与浪费面积选
    d["slots"][2]["occupied"] = True                                                    # 序号 2 = 3 号格
    ch = dst.choose_slot(d, L, W, hint=3)
    assert ch["id"] != 3 and "已被占用" in ch["hint_why"]
    ch = dst.choose_slot(_tray(), 0.12, 0.036, hint=3)                                   # 12 cm 长：格 3 放不进
    assert ch["id"] != 3 and "放不进" in ch["hint_why"]


def test_all_fitting_orientations_are_kept_in_preference_order():
    """2026-11-18 积木 6.1 × 3.0 cm 在方格（81.5 × 77.5 mm）里沿长边、沿短边都放得进：两个方向都保留（余量大的在前），释放时由
    求解选可达的；只保留一个时右臂按该方向够不到释放位，没有抓取。"""
    d = _tray()
    ch = dst.choose_slot(d, 0.061, 0.030, hint=3)
    assert ch["id"] == 3 and ch["alongs"] == ["axis", "across"] and ch["along"] == "axis"
    assert dst.choose_slot(d, 0.04, 0.03, hint=3)["alongs"] == [None]       # 对角线放得进：任意朝向
    assert dst.choose_slot(d, 0.151, 0.073, hint=5)["alongs"] == ["axis"]  # 充电宝在大矩形格里只有一个方向


PARENT = {"name": "organizer", "foot": [-0.44, 0.20, 0.0], "axis": [1.0, 0.0, 0.0], "length": 0.26, "width": 0.20, "h_up": 0.15}
N = np.array([0.0, 0.0, 1.0])


def test_cavity_is_one_lowered_slot_inside_the_organizer_outline():
    """没有模型的收纳盒中的格：一个放置位（测得的开口与沿口），松开方式与模型托盘相同；搬运高度取收纳盒整体的最高处；
    下放时不计入格与收纳盒本身，改用收纳盒中该格开口以外的部分（高度为该格沿口）。"""
    est = {"centre": [-0.44, 0.15, 0.0], "axis": [1.0, 0.0, 0.0], "length": 0.20, "width": 0.06, "height": 0.09, "height_upper": 0.10}
    d = dst.cavity("slot", est, PARENT, N)
    s = dst.slot_of(d)
    assert (d["release"], d["parent"], s["shape"], s["floor_h"]) == ("lower", "organizer", "rect", None)
    assert (s["length"], s["width"], s["rim_h"]) == (0.20, 0.06, 0.10)
    assert dst.carry_top(d) == 0.15 and dst.exempt_names(d) == ("slot", "organizer")
    walls = dst.slot_walls(d, 0)
    assert walls and all(w["h_up"] == 0.10 and w["name"].startswith("organizer（slot") for w in walls)
    area = sum(w["length"] * w["width"] for w in walls)
    assert abs(area - (0.26 * 0.20 - 0.20 * 0.06)) < 1e-6                 # 收纳盒的占地减去该格的开口
    ch = dst.choose_slot(d, 0.07, 0.03)                                   # 7 cm 长的物体只能沿格的长边放入
    assert ch is not None and ch["alongs"] == ["axis"]
    assert dst.choose_slot(d, 0.07, 0.06) is None                         # 宽于开口：放不进


def test_cavity_round_opening():
    """长宽接近的开口按圆形放置位处理（直径取短边）。"""
    est = {"centre": [-0.40, 0.25, 0.0], "axis": [0.0, 1.0, 0.0], "length": 0.084, "width": 0.080, "height": 0.11, "height_upper": 0.115}
    d = dst.cavity("cup", est, PARENT, N)
    s = dst.slot_of(d)
    assert s["shape"] == "round" and s["length"] == s["width"] == 0.080 and s["rim_h"] == 0.115
    assert dst.choose_slot(d, 0.065, 0.065, round_obj=True) is not None      # 直径 6.5 cm 的瓶子：两侧各留 7.5 mm
    assert dst.choose_slot(d, 0.075, 0.075, round_obj=True) is None


def test_object_held_in_a_cavity_is_registered_at_the_opening():
    """已在格里、顶端高出沿口的物体：占地取该格测得的开口（圆形开口按圆，直径取短边；其余按矩形），高度上界为给定的顶端高度。"""
    cup = {"centre": [-0.40, 0.25, 0.0], "axis": [0.0, 1.0, 0.0], "length": 0.086, "width": 0.084, "height": 0.125, "height_upper": 0.13}
    o = dst.held_obstacle("bottle", "cup", cup, 0.20)
    assert o["name"] == "bottle（在 cup 内）" and o["h_up"] == 0.20 and "axis" not in o and abs(o["radius"] - 0.042) < 1e-9
    assert np.allclose(o["foot"], cup["centre"])
    slot = {"centre": [-0.44, 0.15, 0.0], "axis": [1.0, 0.0, 0.0], "length": 0.20, "width": 0.06, "height": 0.09, "height_upper": 0.10}
    o = dst.held_obstacle("pen", "slot", slot, 0.14)
    assert (o["length"], o["width"]) == (0.20, 0.06) and np.allclose(o["axis"], [1.0, 0.0, 0.0])
    assert abs(o["radius"] - 0.5 * np.hypot(0.20, 0.06)) < 1e-9                # 外接圆：搬运走廊的判断使用（poses.carry_plan）


def test_rise_above_rim_from_task_start_information():
    """任务开始时预计放入托盘后是否高出沿口（排序规则 3 的 protrude）。2026-11-19 实机：水瓶（高 17~18.5 cm，分配到圆格 6）与立起插入的
    电视遥控器（头部占地 19.9 × 5.0 cm，平放放不进任何格）放入后高出沿口；分配到格 5 平放的眼镜盒（高 3.5~4.5 cm）、分配到格 7 的
    小遥控器不高出；没有分配到、但平放放得进的灰色眼镜盒判断不了（执行时用哪个格、是否立起取决于先放的物体）。"""
    d = _tray()
    r = dst.rise_above_rim(d, 0.066, 0.066, (0.17, 0.185), slot_id=6, round_obj=True)
    assert r["state"] is True and r["pose"] == "flat" and r["slots"] == [6], r
    assert dst.rise_above_rim(d, 0.131, 0.052, (0.035, 0.045), slot_id=5)["state"] is False
    assert dst.rise_above_rim(d, 0.150, 0.034, (0.01, 0.02), slot_id=7)["state"] is False
    r = dst.rise_above_rim(d, 0.199, 0.050, (0.015, 0.025), upright_thick=0.02)
    assert r["state"] is True and r["pose"] == "upright" and len(r["slots"]) >= 3 and r["vert_cm"] == [19.9, 19.9], r
    assert dst.rise_above_rim(d, 0.199, 0.050, (0.015, 0.025))["state"] is None          # 不会立起（捏取、软物体等）：判断不了
    assert dst.rise_above_rim(d, 0.156, 0.050, (0.03, 0.04), upright_thick=0.035)["state"] is None   # 没有分配到、平放放得进
    r = dst.rise_above_rim(d, 0.05, 0.05, (0.08, 0.12), slot_id=3)                       # 竖直尺寸与格深接近：判断不了
    assert r["state"] is None and "接近" in r["why"], r



def test_slot_by_points_finds_the_slot_under_a_line_of_sight():
    """按视线上各高度的交点判断物体在哪个放置位（plan 的 inside 写托盘时）：点多数落在其开口内的放置位；都不在开口内、或两个放置位
    并列时判断不了。"""
    import dest_model

    n = np.array([0.0, 0.0, 1.0])
    d = dst.from_model("tray", dest_model.load("tray7"), np.zeros(3), np.array([1.0, 0.0, 0.0]), n)
    s3 = next(s for s in d["slots"] if s["id"] == 3)
    s7 = next(s for s in d["slots"] if s["id"] == 7)
    k3 = d["slots"].index(s3)
    # 斜视：高度越高，交点越偏向后方（+y）。立在格 3 里的物体，高出沿口的部分的视线交点由格 3 逐渐移到后方的格 7 上方
    pts = [np.asarray(s3["centre"], float) + np.array([0.0, dy, 0.0]) for dy in (-0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05)]
    k, votes = dst.slot_by_points(d, pts, n)
    assert k == k3 and votes[3] == 6 and votes.get(7, 0) <= 1, votes
    assert dst.in_opening(s7, np.asarray(s7["centre"], float) + 0.07 * np.asarray(s7["axis"], float), n)
    assert not dst.in_opening(s7, np.asarray(s7["centre"], float) + 0.03 * np.cross(n, s7["axis"]), n)
    assert dst.slot_by_points(d, [np.array([0.5, 0.5, 0.0])], n) == (None, {})
    k, votes = dst.slot_by_points(d, [np.asarray(s3["centre"], float), np.asarray(s7["centre"], float)], n)
    assert k is None and votes == {3: 1, 7: 1}


def test_assign_slots_decides_upright_mode_and_respects_feasibility():
    """统一决定放置位与放入方式：平放放不进任何空格的细长物体按立起后的占地（宽 × 厚）分配，mode 为 "upright"；feasible 给出的
    必要条件（所用的臂到不了的放置位）把候选排除，指定的放置位也不例外；都被排除时为 None。rise_above_rim 对立起的分配按长边判断。"""
    import dest_model

    d = dst.from_model("tray", dest_model.load("tray7"), np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    case = {"name": "case", "length": 0.20, "width": 0.062, "round": False, "hint": None, "upright": (0.062, 0.033)}
    block = {"name": "block", "length": 0.06, "width": 0.03, "round": False, "hint": 3, "upright": None}
    got = dst.assign_slots(d, [case, block])
    assert got["case"]["mode"] == "upright" and got["block"] == dict(got["block"], id=3, mode="flat")
    slot_i = {s["id"]: i for i, s in enumerate(d["slots"])}
    seen = []

    def feasible(name, k_slot, mode, alongs):
        seen.append((name, k_slot, mode))
        return not (name == "block" and k_slot == slot_i[3]) and not (name == "case" and k_slot == slot_i[got["case"]["id"]])

    got2 = dst.assign_slots(d, [case, block], feasible=feasible)
    assert got2["block"]["id"] != 3 and got2["case"]["id"] != got["case"]["id"] and got2["case"]["mode"] == "upright"
    assert ("case", slot_i[got["case"]["id"]], "upright") in seen
    assert dst.assign_slots(d, [case], feasible=lambda *a: False)["case"] is None
    r = dst.rise_above_rim(d, 0.20, 0.062, (0.03, 0.04), slot_id=got["case"]["id"], upright=True)
    assert r["state"] is True and r["pose"] == "upright" and r["vert_cm"] == [20.0, 20.0]


def test_assign_slots_stands_objects_whose_flat_slot_is_taken():
    """2026-11-20 实机（任务 20261120_121531__124050_do）的头部粗略占地与 plan 的放置位建议：两个眼镜盒与电视遥控器平放都只放得进
    最大的格 5（165.5 × 87.5 mm），该格指定给了纸巾包。此前立起只在“平放放不进任何空格”时才作为候选，三件都没有分配到放置位；
    现在立起是平放之后的候选：六件都分配到放置位，三件为立起（其余格），指定的放置位全部满足；这三件预计放入后高出沿口。
    只有一件长物体（15.9 × 5.8 cm）、格 5 没有被指定时：平放进格 5 只有不留余量才放得进（tentative，执行时按每侧至少 4 mm 也放不进），
    因此立起放进余量足够的格（2026-11-24 起 tentative 排在立起之前，见 dest.assign_slots）。"""
    import dest_model

    d = dst.from_model("tray", dest_model.load("tray7"), np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    items = [{"name": "tissue", "length": 0.143, "width": 0.046, "round": False, "hint": 5, "upright": None},
             {"name": "bottle", "length": 0.064, "width": 0.064, "round": True, "hint": 6, "upright": None},
             {"name": "slim_remote", "length": 0.142, "width": 0.033, "round": False, "hint": 7, "upright": (0.033, 0.02)},
             {"name": "grey_case", "length": 0.159, "width": 0.051, "round": False, "hint": None, "upright": (0.051, 0.035)},
             {"name": "blue_case", "length": 0.159, "width": 0.058, "round": False, "hint": None, "upright": (0.058, 0.04)},
             {"name": "tv_remote", "length": 0.160, "width": 0.045, "round": False, "hint": None, "upright": (0.045, 0.02)}]
    got = dst.assign_slots(d, items)
    assert all(g is not None for g in got.values()), got
    assert (got["tissue"]["id"], got["bottle"]["id"], got["slim_remote"]["id"]) == (5, 6, 7)
    assert all(got[k]["mode"] == "flat" for k in ("tissue", "bottle", "slim_remote"))
    long3 = ("grey_case", "blue_case", "tv_remote")
    assert all(got[k]["mode"] == "upright" for k in long3) and len({got[k]["id"] for k in long3}) == 3
    assert {got[k]["id"] for k in long3} <= {1, 2, 3, 4}
    for it in items[3:]:
        r = dst.rise_above_rim(d, it["length"], it["width"], (0.02, 0.04), slot_id=got[it["name"]]["id"], upright=True)
        assert r["state"] is True and r["pose"] == "upright", r
    alone = dst.assign_slots(d, [items[4]])
    assert alone["blue_case"]["mode"] == "upright" and not alone["blue_case"]["tentative"], alone


def test_assign_slots_prefers_certain_slots_over_fewer_upright():
    """2026-11-24 实机（任务 154013）的头部粗略占地：纸巾包 17.9 × 6.7 cm（plan 中没有标为软物体，可以立起）、灰色眼镜盒 16.2 × 7.0 cm、
    深蓝眼镜盒 9.8 × 5.9 cm。此前“立起件数少”排在“tentative 件数少”之前：灰色眼镜盒 tentative 地平放进格 5，纸巾包只剩 tentative 的
    立起放进小格，执行时按实测放不进。现在 tentative 排在立起之前：三件都分配到余量足够的格，没有 tentative。options_out 列出每件的全部候选。"""
    import dest_model

    d = dst.from_model("tray", dest_model.load("tray7"), np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    items = [{"name": "tissue", "length": 0.179, "width": 0.067, "round": False, "hint": None, "upright": (0.067, 0.045)},
             {"name": "grey_case", "length": 0.162, "width": 0.070, "round": False, "hint": None, "upright": (0.070, 0.033)},
             {"name": "blue_case", "length": 0.098, "width": 0.059, "round": False, "hint": None, "upright": (0.059, 0.048)}]
    opts = {}
    got = dst.assign_slots(d, items, options_out=opts)
    assert all(g is not None and not g["tentative"] for g in got.values()), got
    assert len({g["id"] for g in got.values()}) == 3
    assert got["grey_case"]["mode"] == "upright"                            # 平放进格 5 只是 tentative
    assert {"id": 5, "mode": "flat", "tentative": True} in opts["grey_case"]
    assert all(set(o) == {"id", "mode", "tentative"} for v in opts.values() for o in v)
    assert [o["tentative"] for o in opts["blue_case"]] == sorted(o["tentative"] for o in opts["blue_case"])   # 先列余量足够的候选


def _plain(model: dict) -> dict:
    """去掉各格的 order 与 upright_pref 的模型副本：没有声明放置顺序与立起偏好的托盘。"""
    return dict(model, slots=[{k: v for k, v in s.items() if k not in ("order", "upright_pref")} for s in model["slots"]])


def test_model_slots_carry_the_placement_order_and_upright_preference():
    """托盘模型各格的放置顺序等级（order，小者先放）与“适合立起放入长物体”（upright_pref）由 from_model 写入放置位（2026-11-25 用户确认）。
    tray7（格号与顺序按用户 2026-12-01 16:03 给出的编号与优先级 7 3 1 4 2 5 6）：7 号窄条格 0，中间一列 3 号 1、1 号 2，右侧一列
    4 号 3、2 号 4，左侧的 5 号大格 5，6 号圆格 6；1、2、3、4 号格声明 upright_pref（2026-12-01 用户确定：立起放入用 1~4 号格，按 3 → 1 → 4 → 2；
    此前只有 3、4 号格）。此前（旧编号）：当天上午为后排 6 号 0、5 号圆格 1，
    中间一列 3 号 2、0 号 3，两侧 4 号 4、1 号与 2 号 5（用户当天确认：优先放中间的两个格）；圆格由第 1 级移到最后是用户 16:03 的要求。
    模型没有声明时放置位不带这两项。读取模型时检查类型：order 须为非负整数、upright_pref 须为布尔值。"""
    import dest_model

    mdl = dest_model.load("tray7")
    d = dst.from_model("tray", mdl, np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    assert {s["id"]: s["order"] for s in d["slots"]} == {7: 0, 3: 1, 1: 2, 4: 3, 2: 4, 5: 5, 6: 6}
    assert {s["id"] for s in d["slots"] if s.get("upright_pref")} == {1, 2, 3, 4}
    assert [s["id"] for s in mdl["slots"]] == list(range(1, 8)), "slots 按格号排列：序号 = 格号 − 1"
    # 等级与格的位置一致（机器人在模型的 −y 一侧）：后排 7 → 中间一列 3、1 → 右侧一列 4、2 → 左侧大格 5 → 圆格 6；
    # 中间一列与右侧一列各自从上到下（离机器人由远到近，模型 y 大者先）
    groups = [{7}, {3, 1}, {4, 2}, {5}, {6}]
    y = {s["id"]: s["centre"][1] for s in mdl["slots"]}
    lv = {s["id"]: s["order"] for s in mdl["slots"]}
    assert all(max(lv[a] for a in g0) < min(lv[b] for b in g1) for g0, g1 in zip(groups, groups[1:])), lv
    assert {s["id"] for s in mdl["slots"] if abs(s["centre"][0] - 9.3) < 0.5} == {3, 1}, "中间一列为 3、1 号格"
    assert {s["id"] for s in mdl["slots"] if abs(s["centre"][0] - 90.3) < 0.5} == {4, 2}, "右侧一列为 4、2 号格"
    assert lv[3] < lv[1] and lv[4] < lv[2] and y[3] > y[1] and y[4] > y[2], (lv, y)
    d0 = dst.from_model("tray", _plain(mdl), np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    assert all("order" not in s and "upright_pref" not in s for s in d0["slots"])
    assert dest_model.validate(_plain(mdl))["name"] == "tray7"
    for field, bad in (("order", "0"), ("order", 1.5), ("order", -1), ("order", True), ("upright_pref", 1), ("upright_pref", "yes")):
        broken = dict(mdl, slots=[dict(s, **{field: bad}) if s["id"] == 3 else s for s in mdl["slots"]])
        with pytest.raises(ValueError, match=f"格 3 的 {field}"):
            dest_model.validate(broken)


def test_assign_slots_puts_upright_objects_into_the_preferred_slots():
    """立起放入的长物体在 order 相同时优先分到声明了 upright_pref 的格（tray7 的 3、4 号格），不占前排的 1、2 号格（2026-11-25 用户确认：
    前排离机器人最近，立在其中的高物体挡住后面所有的格）。该项排在“立起件数”之后、“浪费面积”之前（2026-11-25 起）。
    2026-12-01 16:03 用户给出格的编号与优先级 7 3 1 4 2 5 6：所用格的 order 之和排在 upright_pref 之前，结果改为
      电视遥控器（16.0 × 4.5 cm，立起后 4.5 × 2 cm）单独分配：平放进 5 号格只是 tentative，立起放入 3 号格（2026-12-01 用户确定：立起放入
      用声明了 upright_pref 的 1~4 号格，其中按 order 取 3 → 1 → 4 → 2，7 号窄格不是立起放入的格；此前取 order 最小的 7 号格，再之前取
      3 / 4 号格、按浪费面积取圆格）。两个眼镜盒：分到 3 号格与 1 号格（此前为 3 号格与 4 号格）。积木与电视遥控器：积木平放进 7 号格，
      电视遥控器立起放进 3 号格（此前积木按浪费面积取圆格，电视遥控器取 3 / 4 号格）。
    不变的部分：3、4 号格已占用时仍立起放进其余格（放入件数在前）；plan 的 slot 建议仍然优先（指定 1 号格时立起放进 1 号格）；
    平放放得进的物体不因此立起；不改变件数、建议与 tentative 的比较。只去掉 order 的模型：upright_pref 仍起作用（单件取 3 号格、
    两个眼镜盒取 3、4 号格）。两项都不声明的模型：按浪费面积取 6 号圆格，与 2026-11-25 之前相同。"""
    import dest_model

    mdl = dest_model.load("tray7")
    args = (np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    d, d0 = dst.from_model("tray", mdl, *args), dst.from_model("tray", _plain(mdl), *args)
    dn = dst.from_model("tray", dict(mdl, slots=[{k: v for k, v in s.items() if k != "order"} for s in mdl["slots"]]), *args)
    tv = {"name": "tv_remote", "length": 0.160, "width": 0.045, "round": False, "hint": None, "upright": (0.045, 0.02)}
    grey = {"name": "grey_case", "length": 0.159, "width": 0.051, "round": False, "hint": None, "upright": (0.051, 0.035)}
    blue = {"name": "blue_case", "length": 0.159, "width": 0.058, "round": False, "hint": None, "upright": (0.058, 0.04)}
    block = {"name": "block", "length": 0.06, "width": 0.03, "round": False, "hint": None, "upright": None}
    one = dst.assign_slots(d, [tv])["tv_remote"]
    assert one["mode"] == "upright" and one["id"] == 3 and not one["tentative"], one       # upright_pref 的格中 order 最小的 3 号格（2026-12-01 用户确定）
    old = dst.assign_slots(d0, [tv])["tv_remote"]
    assert (old["mode"], old["id"]) == ("upright", 6), old                 # order 与 upright_pref 都没有声明：按浪费面积取圆格
    assert dst.assign_slots(dn, [tv])["tv_remote"]["id"] == 3               # 只声明 upright_pref：取 3 号格
    two = dst.assign_slots(d, [grey, blue])
    assert {two[k]["id"] for k in two} == {3, 1} and all(g["mode"] == "upright" and not g["tentative"] for g in two.values()), two
    assert {g["id"] for g in dst.assign_slots(dn, [grey, blue]).values()} == {3, 4}
    assert {g["id"] for g in dst.assign_slots(d0, [grey, blue]).values()} == {3, 6}
    # 3、4 号格已占用：仍立起放进其余格，不因偏好而少放一件
    full = dict(d, slots=[dict(s, occupied=s["id"] in (3, 4)) for s in d["slots"]])
    rest = dst.assign_slots(full, [tv])["tv_remote"]
    assert rest is not None and rest["mode"] == "upright" and rest["id"] not in (3, 4), rest
    # plan 的 slot 建议优先于偏好
    hinted = dst.assign_slots(d, [dict(tv, hint=1)])["tv_remote"]
    assert (hinted["id"], hinted["mode"]) == (1, "upright"), hinted
    # 平放放得进的物体仍平放（积木 6 × 3 cm 平放进 order 最小的 7 号格）；立起的一件取其余格中 order 最小的 3 号格
    mix = dst.assign_slots(d, [block, tv])
    assert (mix["block"]["mode"], mix["block"]["id"]) == ("flat", 7) and (mix["tv_remote"]["mode"], mix["tv_remote"]["id"]) == ("upright", 3), mix
    # 候选列表（options_out）中同为立起、余量足够的候选，3 / 4 号格列在其余格之前
    opts = {}
    dst.assign_slots(d, [tv], options_out=opts)
    up_ids = [o["id"] for o in opts["tv_remote"] if o["mode"] == "upright" and not o["tentative"]]
    assert set(up_ids[:2]) == {3, 4}, up_ids


def test_placed_obstacle_stays_inside_its_slot():
    """已放入物体的障碍物（placed_obstacle）：缺省占满该放置位的开口；给出落定后的范围时取该范围，并截到开口以内（不影响相邻的放置位）。
    斜靠 / 斜躺、沿口以上伸出开口时占地同样不超出开口（2026-11-25 起），伸出的范围另记在 "reach" 中（开口向各侧外扩伸出的距离）：
    2026-11-25 实机细长遥控器在 3 号格（81.5 × 77.5 mm）的登记 9.9 × 10.2 cm（中心偏 0.9、−1.2 cm，伸出 2.4 cm）盖住了相邻格的边缘。"""
    n = np.array([0.0, 0.0, 1.0])
    s = {"id": 2, "shape": "rect", "centre": np.array([0.1, 0.2, 0.0]), "axis": np.array([0.0, 1.0, 0.0]), "length": 0.1655, "width": 0.0875}
    full = dst.placed_obstacle("x", s, 0.18, n)
    assert full["length"] == 0.1655 and full["width"] == 0.0875 and np.allclose(full["foot"], s["centre"]) and full["h_up"] == 0.18
    assert full["slot"] == 2 and "reach" not in full
    part = dst.placed_obstacle("x", s, 0.18, n, {"cx": 0.06, "cy": 0.0, "lx": 0.089, "ly": 0.20})
    assert abs(part["length"] - 0.089) < 1e-9 and part["width"] == 0.0875 and "reach" not in part
    assert np.allclose(part["foot"], s["centre"] + (0.5 * (0.1655 - 0.089)) * np.array([0.0, 1.0, 0.0]))   # 中心截到使占地不超出开口
    s3 = {"id": 3, "shape": "rect", "centre": np.array([0.0, 0.0, 0.0]), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.0815, "width": 0.0775}
    bar = dst.placed_obstacle("black_bar", s3, 0.18, n, {"cx": 0.0089, "cy": -0.01205, "lx": 0.09931, "ly": 0.10159, "over": 0.02409})
    assert bar["length"] == 0.0815 and bar["width"] == 0.0775 and np.allclose(bar["foot"], s3["centre"])     # 旧的登记数据：占地截到开口以内
    assert abs(bar["reach"]["length"] - (0.0815 + 2 * 0.02409)) < 1e-9 and abs(bar["reach"]["width"] - (0.0775 + 2 * 0.02409)) < 1e-9
    side = dst.placed_obstacle("case", s3, 0.13, n, {"cx": 0.0, "cy": 0.0, "lx": 0.0815, "ly": 0.0775, "over": 0.023, "reach": [0.023, 0.015, 0.0, 0.0]})
    assert side["length"] == 0.0815 and side["width"] == 0.0775 and side["h_up"] == 0.13
    assert abs(side["reach"]["length"] - (0.0815 + 0.038)) < 1e-9 and side["reach"]["width"] == 0.0775       # 只向给出的两侧外扩
    assert np.allclose(side["reach"]["foot"], [-0.004, 0.0, 0.0])


# ---------------------------------------------------------------- 已放入物体的登记范围（审查第 8 项）----
def test_object_in_a_round_slot_is_registered_as_a_circle():
    """已放进圆形放置位的物体按圆登记（半径 = 开口直径 / 2），不按外接正方形（半径 0.707 × 直径）。斜靠伸出开口时占地仍为开口的圆
    （2026-11-25 起；此前半径另加伸出量，矩形放置位的占地向倾斜一侧延伸），伸出的范围记在 "reach" 中。"""
    d = _tray()
    s5 = next(s for s in d["slots"] if s["shape"] == "round")
    n = np.array([0.0, 0.0, 1.0])
    o = dst.placed_obstacle("bottle", s5, 0.21, n)
    assert o.get("axis") is None and abs(o["radius"] - 0.5 * s5["length"]) < 1e-12 and o["h_up"] == 0.21
    o2 = dst.placed_obstacle("case", s5, 0.17, n, {"cx": 0.0, "cy": 0.0, "lx": 0.1, "ly": 0.1, "over": 0.02})
    assert abs(o2["radius"] - 0.5 * s5["length"]) < 1e-12 and abs(o2["reach"]["radius"] - (0.5 * s5["length"] + 0.02)) < 1e-12
    s0 = next(s for s in d["slots"] if s["id"] == 1)                                     # 矩形放置位：斜靠伸出时占地不超出开口，伸出记在 reach
    o3 = dst.placed_obstacle("case", s0, 0.17, n, {"cx": 0.0, "cy": 0.015, "lx": s0["length"], "ly": s0["width"] + 0.03, "over": 0.03,
                                                    "reach": [0.0, 0.0, 0.0, 0.03]})
    assert abs(o3["width"] - s0["width"]) < 1e-12 and np.allclose(o3["foot"], np.asarray(s0["centre"]))
    assert abs(o3["reach"]["width"] - (s0["width"] + 0.03)) < 1e-12 and o3["reach"]["length"] == s0["length"]
    assert np.allclose(o3["reach"]["foot"], np.asarray(s0["centre"]) + 0.015 * np.cross(n, o3["axis"]))


def test_head_only_pose_follows_the_other_arms_wrist_pose_when_the_yaw_disagrees():
    """2026-11-25 tray7 放满之后：左臂的腕部对齐未采用，只凭头部掩码的朝向转了 90°（外形接近正方形）；右臂经腕部对齐。朝向相差
    超过 YAW_AGREE 时左臂改用右臂换算过来的位姿；相差不大或两条臂都只有头部结果时不改动。"""
    import dest_pose
    from types import SimpleNamespace

    n = np.array([0.0, 0.0, 1.0])
    shift = np.array([0.0, 0.5, 0.0])                     # 两臂基座系同朝向；同一点在右臂基座系中的 y 比左臂基座系中小 0.5 m
    cal = SimpleNamespace(table_n={"left": n, "right": n}, height_of=lambda a, p: float(np.asarray(p, float)[2]),
                          to_arm=lambda src, dst, P: np.asarray(P, float).reshape(-1, 3) + (-shift if (src, dst) == ("left", "right") else shift))
    right = {"origin": np.array([-0.40, -0.20, 0.0]), "yaw": np.radians(90.8), "source": "wrist", "iou": 0.62, "warning": None}
    left = {"origin": np.array([-0.39, 0.31, 0.0]), "yaw": np.radians(-178.5), "source": "head", "iou": 0.62, "warning": "left_wrist 对齐未采用"}
    out = dest_pose.reconcile(cal, {"left": left, "right": right})
    assert out["left"]["source"] == "other_arm" and abs(np.degrees(out["left"]["yaw"]) - 90.8) < 1e-6
    assert np.allclose(out["left"]["origin"], [-0.40, 0.30, 0.0]) and "相差" in out["left"]["warning"]
    assert out["right"] is not right and out["right"]["source"] == "wrist" and left["source"] == "head"
    near = dict(left, yaw=np.radians(97.0))
    assert dest_pose.reconcile(cal, {"left": near, "right": right})["left"]["source"] == "head"
    assert dest_pose.reconcile(cal, {"left": left, "right": dict(right, source="head")})["left"]["source"] == "head"


# ---------------- 放置的硬约束（plan 的 slots / upright 与托盘模型的 place_rules） ----------------
def test_assign_slots_honours_allowed_slots_and_upright_only():
    """2026-11-30 用户要求：遥控器、眼镜盒只能立起放进 tray7 中间与右侧的四个格（1、2、3、4）。2 号格已有物体；遥控器 19.8 × 5.1 cm（厚 3.5）、
    眼镜盒 15.6 × 6.6 cm（厚 4）限定 slots 与立起，纸巾包建议 5 号格：两件长物体立起分到 1 / 3 / 4 号格，纸巾包得到 5 号格。
    只允许 5 号格并要求立起、而 5 号格已占用时不分配；要求立起时不给平放的候选。"""
    import dest_model
    d = dst.from_model("tray", dest_model.load("tray7"), np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    d = dict(d, slots=[dict(s, occupied=s["id"] == 2) for s in d["slots"]])
    remote = {"name": "remote", "length": 0.198, "width": 0.051, "round": False, "hint": None, "upright": (0.051, 0.035)}
    case = {"name": "case", "length": 0.156, "width": 0.066, "round": False, "hint": None, "upright": (0.066, 0.04)}
    tissue = {"name": "tissue", "length": 0.129, "width": 0.062, "round": False, "hint": 5, "upright": None}
    rule = {"slots": [1, 2, 3, 4], "mode": "upright"}
    got = dst.assign_slots(d, [dict(remote, **rule), dict(case, **rule), tissue])
    assert {got["remote"]["id"], got["case"]["id"]} <= {1, 3, 4} and got["remote"]["id"] != got["case"]["id"]
    assert got["remote"]["mode"] == got["case"]["mode"] == "upright" and got["tissue"]["id"] == 5
    d2 = dict(d, slots=[dict(s, occupied=s["id"] in (2, 5)) for s in d["slots"]])
    assert dst.assign_slots(d2, [dict(case, slots=[5], mode="upright")])["case"] is None
    opts = {}
    dst.assign_slots(d, [dict(case, mode="upright")], options_out=opts)
    assert opts["case"] and all(o["mode"] == "upright" for o in opts["case"])


def test_tray7_place_rules_match_by_name_or_text():
    import dest_model
    m = dest_model.load("tray7")
    for name, text in (("table_remote", ["remote control"]), ("grey_pouch", ["eyeglass case", "pouch"]), ("glasses_case", None), ("遥控器", None)):
        r = dest_model.place_rule(m, name, text)
        assert r["slots"] == [1, 2, 3, 4] and r["upright"] is True, (name, r)
    assert dest_model.place_rule(m, "tissue_pack", ["pack of tissues"])["prefer"] == 5
    assert dest_model.place_rule(m, "water_bottle", None)["prefer"] == 6
    assert dest_model.place_rule(m, "toy_block", ["wooden block"]) is None


def test_tray_heights_are_raised_by_the_arm_droop_at_each_slot():
    """from_model 的 lift：各格的沿口、内底高度（含沿口平面）按格中心处机械臂的下垂量抬高，按抬高后的高度规划释放与下放
    （2026-12-01 20:06 实机：眼镜盒立起下放时下端撞到沿口，托盘被撞动）。不给 lift 时与此前相同。"""
    import dest_model
    args = ("tray", dest_model.load("tray7"), np.array([-0.4, 0.2, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    d0 = dst.from_model(*args)
    d1 = dst.from_model(*args, lift=lambda p: 0.01)
    for s0, s1 in zip(d0["slots"], d1["slots"]):
        assert s1["rim_h"] == pytest.approx(s0["rim_h"] + 0.01) and s1["floor_h"] == pytest.approx(s0["floor_h"] + 0.01)
        assert s1["rim_lo"] == pytest.approx(s0["rim_lo"] + 0.01)
        if s0.get("rim_plane") is not None:
            assert s1["rim_plane"][0] == pytest.approx(s0["rim_plane"][0] + 0.01)
    assert d1["rim_max"] == pytest.approx(d0["rim_max"] + 0.01)
