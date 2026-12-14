"""2026-12-01 实机释放位拒绝的回归测试：立起放入的偏斜残余（修复 A）、只看到一部分时的悬挂长度、拒绝原因的如实说明（修复 E）、扩展的
释放姿态族（修复 D）。与 rb_server.main() 相同的设置：new_4090 的统一标定（2026-12-01 14:20，标定后运动学）、主机配置、TCP 修正值，
Mock 机械臂，逆解（pinocchio_clik：预筛选、解析初值）与碰撞模型为真实计算。事件输入取自任务记录（testdata/20261201_ik/incidents.json：
规划时的关节角、闭环估计、头部粗略占地、末段测宽、托盘位姿、已放入的物体）；规划用 _take 的 dry 模式（与 pre_carry 相同：不运动、
不记录，预算 PLAN_FIRST_S）。

    cd rb && PYTHONPATH=../../robot_utils/src uv run --no-project --python 3.11 --with numpy --with pyyaml --with opencv-python-headless \
      --with pin --with scipy --with pytest python -m pytest test_release_ik.py -q
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

import dest as dst
import dest_model
import grasp_geom as gg
import pickplace as pp
import poses
import rb_server

DATA = Path(__file__).resolve().parent / "testdata/20261201_ik"
CASES = json.loads((DATA / "incidents.json").read_text(encoding="utf-8"))
# 2026-12-02 晚的事件（同一标定；由回放任务记录重建，字段同上，另带 task / upright / robj）
CASES_1202 = json.loads((DATA.parent / "20261202_drop/incidents.json").read_text(encoding="utf-8"))
# 2026-12-03 的事件（同一标定；由回放任务记录重建，字段同 CASES_1202）
CASES_1203 = json.loads((DATA.parent / "20261203_alt_probe/incidents.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    """与 rb_server.main() 相同的 robot_utils 配置（collision 覆盖、ik.table_z / table_normal / table_margin / prefilter / analytic_seeds），
    机械臂与相机为 Mock。"""
    from robot_utils import collision as ru_collision
    from robot_utils import create_robot_from_dict

    calib_f = DATA / "calibration_robot_calib_20261201_1420.yaml"
    tcp = Path(__file__).resolve().parent / "tcp_override_robot_calib_new4090.json"
    calib = gg.Calib(str(calib_f), json.loads(tcp.read_text()))
    raw = yaml.safe_load((DATA / "host_nero_dual_4090_2.yaml").read_text(encoding="utf-8"))
    raw["settings"] = {"motion_timeout": 10.0, "home_joints": raw["settings"]["home_joints"]}
    raw["preview"] = {"enabled": False}
    raw["cameras"] = {c: {"type": "mock", "width": 1280, "height": 960} for c in ("head", "left_wrist", "right_wrist")}
    if calib.mode == "unified":
        raw["calibration"] = str(calib_f)
    raw["collision"].update(rb_server.collision_overrides(raw.get("collision"), calib.mode == "unified",
                                                          "line_obstacle_margin" in getattr(ru_collision, "_ROOT_KEYS", ())))
    for side in ("left", "right"):
        ik = raw["arms"][side].get("ik")
        ik = {"type": ik} if isinstance(ik, str) else dict(ik or {})
        tp_, tn_ = np.asarray(calib.table_p[side], float), np.asarray(calib.table_n[side], float)
        if rb_server.table_normal_supported():
            ik["table_z"] = round(float(tp_ @ tn_ / tn_[2]), 5)
            ik["table_normal"] = [round(float(v), 6) for v in tn_]
        else:
            ik["table_z"] = round(float(tp_[2]), 4)
        ik["table_margin"] = rb_server.TABLE_MARGIN
        if rb_server.IK_PREFILTER and rb_server.prefilter_supported():
            ik["prefilter"] = True
        if rb_server.IK_ANALYTIC_SEEDS and rb_server.analytic_seeds_supported():
            ik["analytic_seeds"], ik["analytic_fallback"] = True, 0
        if rb_server.IK_TRACK_LIMIT_AVOID and rb_server.track_limit_avoid_supported():
            ik["track_limit_avoid"] = True
        if rb_server.IK_ANALYTIC_DIRECT and rb_server.analytic_direct_supported():
            ik["analytic_direct"] = True
        raw["arms"][side] = {"type": "mock", "ik": ik}
    robot = create_robot_from_dict(raw)
    robot.connect()
    robot.reset()
    s = rb_server.Service(robot, calib, tmp_path_factory.mktemp("state"), rb_server.Limits())
    s.gripper_health = lambda side: {"available": False, "ok": True, "faults": []}
    s.path_obstacles = []
    yield s
    robot.close()


def _arr(d: dict) -> dict:
    return {k: (np.asarray(v, float) if k in ("centre", "axis", "foot") else v) for k, v in d.items()}


def _obstacle(o: dict) -> dict:
    o = _arr(o)
    if isinstance(o.get("reach"), dict):
        o["reach"] = _arr(o["reach"])
    return o


def scene(svc, name: str, cases: dict = None) -> dict:
    """事件 name 在规划时的输入：机械臂停在规划时的关节角，托盘按记录的位姿由当前模型 tray7 还原（已放入的格标为占用）。cases 缺省为 CASES。"""
    c = (CASES if cases is None else cases)[name]
    arm = c["arm"]
    b = svc.arm(arm).backend
    b._q = np.radians(np.asarray(c["q_deg"], float))
    b._q_target = b._q.copy()
    n = svc.calib.table_n[arm]
    dest = dst.from_model("organizer_tray", dest_model.load("tray7"), c["tray"]["centre"], c["tray"]["axis"], n)
    dest = dict(dest, slots=[dict(s, occupied=s["id"] in c["occupied"]) for s in dest["slots"]])
    pose = np.asarray(svc.arm(arm).get_pose(), float)
    tcp = svc.calib.tcp_of(arm, pose)
    t = {"fp": _arr(c["fp"]), "h0": c["h0"], "vlm": tuple(c["vlm"]), "slot_mode": "upright"}
    return {"arm": arm, "dest": dest, "R": gg.pose_to_T(pose)[:3, :3], "c": tcp - svc.calib.height_of(arm, tcp) * n, "e": _arr(c["estimate"]),
            "obstacles": [_obstacle(o) for o in c["obstacles"]], "t": t, "hint": c["hint"], "reserved": tuple(c["reserved"]),
            "w_meas": c["w_meas"], "trusted": c["trusted"]}


def dry_take(svc, x: dict, budget: float = pp.PLAN_FIRST_S) -> dict:
    """_take 的 dry 模式（与 pre_carry 相同的调用）：闭环接近的结果取记录的估计与当前抓取姿态。预定格之外、分配给其余物体的格保留不用。"""
    arm, R, e = x["arm"], x["R"], x["e"]
    a = svc.arm(arm)
    q = np.asarray(a.get_joints(), float)[:7]
    svc.path_obstacles = list(x["obstacles"]) + [{"name": x["dest"]["name"], "foot": x["dest"]["centre"], "axis": x["dest"]["axis"],
                                                   "length": x["dest"]["length"], "width": x["dest"]["width"], "h_up": x["dest"]["rim_max"]}]
    view = pp._PlanView(svc, arm, np.concatenate([q, [0.9]]), np.asarray(a.get_pose(), float), svc.path_obstacles, [])
    best = min(poses.top_poses(svc, arm, x["c"], e), key=lambda c_: float(np.linalg.norm(np.asarray(c_[3], float) - R)))
    r = {"estimate": e, "centre_final": x["c"], "R": R, "mode": "top", "tilt": float(best[1]), "psi": float(best[2]), "frames": 10,
         "trusted": x["trusted"], "seconds": 0.0, "final_rect": {"width": float(x["w_meas"]), "axis": e["axis"]}}
    need = {k: {"planned": True} for k in x["reserved"]}
    t0 = time.time()
    return pp._take(view, arm, x["t"], x["dest"], 0, x["obstacles"], None, t0, "auto", {}, slot=None, hint=x["hint"], avoid=x["reserved"],
                    avoid_need=need, budget=budget, dry={"r": r, "cancel": threading.Event()})


UPRIGHT_DQ_MAX = poses.CARRY_DQ_MAX + np.pi / 2              # 立起放入的搬运序列不排在后面的上限（carry_seq）


# ------------------------------------------------------------------------------------------------------------------ 修复 A
def test_upright_dims_keep_the_measured_footprint_and_return_the_skew_residual():
    """立起放入的选格尺寸不按偏斜夹持外扩，残余转角另行返回（2026-12-01 16:28：14.9 × 5.8 cm，偏斜 +14.6°，±4.9°）。"""
    sk = {"skew": np.radians(14.6), "unc": np.radians(14.6) * pp.SKEW_RESIDUAL}
    L, W, unc = pp.upright_dims(0.149, 0.058, sk)
    assert (L, W) == (0.149, 0.058)
    assert np.degrees(unc) == pytest.approx(4.87, abs=0.01)
    assert pp.upright_dims(0.149, 0.058, {"skew": 0.0, "unc": 0.0})[2] == 0.0


def nominal(svc, x: dict, length: float, width: float) -> dict:
    """偏斜夹持带正后的估计（skew_grasp 的名义长边方向，与 _take 的 place_of 相同）。"""
    e = dict(x["e"], length=length, width=width)
    return dict(e, axis=pp.skew_grasp(e, x["R"], svc.calib.table_n[x["arm"]])["axis"])


def slot_k(dest: dict, sid: int) -> int:
    return next(i for i, s in enumerate(dest["slots"]) if s["id"] == sid)


def test_incident6_skewed_glasses_get_a_release_in_slot3_with_the_recorded_hang(svc):
    """2026-12-01 16:28 实机：空托盘，右臂把偏斜夹持的灰色眼镜盒立起放进 3 号格，“容器上方的释放位（TCP 高 25.4 cm）不可达（18 个候选姿态
    都没有逆解）”。原因：立起后的宽由 5.8 cm 按朝向不确定度外扩为 7.0 cm，across 方向不予考虑、axis 的允许倾角只剩 4.5°。按记录的输入
    （悬挂长度 8.9 cm、当前抓取姿态、只试原有的释放姿态族）：修复后 across 方向可用（残余转角从横滚允许角中扣除，并按物体 ±4.9° 的姿态复核
    落定模型），搬运高度 25.4 cm 处得到不排在后面的序列；修复前（upright_dims 外扩）没有可达的释放姿态。"""
    x = scene(svc, "inc6")
    arm, k = x["arm"], slot_k(x["dest"], 3)
    sk = pp.skew_grasp(x["e"], x["R"], svc.calib.table_n[arm])
    assert np.degrees(sk["skew"]) == pytest.approx(14.6, abs=0.2)
    L, W, unc = pp.upright_dims(0.149, 0.058, sk)
    d3 = dict(x["dest"], slots=[s if s["id"] == 3 else dict(s, occupied=True) for s in x["dest"]["slots"]])
    ch = dst.choose_slot(d3, min(L, W), 0.052, hint=3)
    svc.path_obstacles = list(x["obstacles"]) + [{"name": "organizer_tray", "foot": x["dest"]["centre"], "axis": x["dest"]["axis"],
                                                   "length": x["dest"]["length"], "width": x["dest"]["width"], "h_up": x["dest"]["rim_max"]}]
    pl = pp.slot_place(svc, arm, x["dest"], k, ch["alongs"], nominal(svc, x, L, W), x["R"], 0.01, upright=True, below=0.089,
                       margins=ch["margins"], release_w=0.1, yaw_unc=unc)
    cs = poses.carry_seq(svc, arm, x["c"], x["R"], 0.01, x["dest"], 0, x["obstacles"], width=0.09, extent=0.149, slot=k,
                         place=dict(pl, wide=None), stages=("carry",))
    assert cs["err"] is None, cs["err"]
    assert not cs.get("deferred") and cs["dq_carry"] <= UPRIGHT_DQ_MAX
    assert cs["rel_h"] == pytest.approx(0.254, abs=0.002)


def test_skew_residual_reduces_the_roll_limit_and_is_checked_on_the_object_pose(svc):
    """slot_place 的 yaw_unc：绕水平横轴的允许角扣除残余转角；合成判据按物体 ±残余转角的姿态（TCP 不动，悬挂段末端随之偏离格中心）复核。
    残余转角大到超过允许角时该方向不给候选（不放宽余量）。"""
    x = scene(svc, "inc6")
    arm, n = x["arm"], svc.calib.table_n[x["arm"]]
    k = next(i for i, s in enumerate(x["dest"]["slots"]) if s["id"] == 3)
    ch = dst.choose_slot(dict(x["dest"], slots=[s if s["id"] == 3 else dict(s, occupied=True) for s in x["dest"]["slots"]]), 0.058, 0.052, hint=3)
    assert ch["alongs"] == ["axis", "across"]                # 不外扩：across 方向每侧 9.75 mm（外扩为 7.0 cm 时 3.75 mm，不予考虑）
    e = nominal(svc, x, 0.149, 0.058)
    kw = dict(upright=True, below=0.089, margins=ch["margins"], release_w=0.1)
    p0 = pp.slot_place(svc, arm, x["dest"], k, ch["alongs"], e, x["R"], 0.01, **kw)
    p1 = pp.slot_place(svc, arm, x["dest"], k, ch["alongs"], e, x["R"], 0.01, yaw_unc=np.radians(4.87), **kw)
    for r0, r1 in zip(p0["roll_max"], p1["roll_max"]):
        assert np.degrees(r0 - r1) == pytest.approx(4.87, abs=0.01)
    assert np.degrees(p1["roll_max"][1]) > 3.0               # across：扣除后仍有约 4°
    big = pp.slot_place(svc, arm, x["dest"], k, ch["alongs"], e, x["R"], 0.01, yaw_unc=np.radians(25.0), **kw)
    psi = big["psis"][0][0]
    Rv = poses.keep_R(n, big["hang_u"], psi)
    assert not big["limits"](psi, 0)[2](Rv, Rv)              # 残余转角超过允许角：竖直姿态也不接受


# ------------------------------------------------------------------------------------------------------------------ 悬挂长度
def test_upright_below_includes_the_centre_uncertainty_of_a_partial_view():
    """只看到一部分（12.9 cm）时真实中点在看到的那一段中点两侧 (19.7 − 12.9) / 2 = 3.4 cm 以内：两端离 TCP 的上界含这一项；头部粗略占地
    的中心（± HEAD_CENTRE_TOL）与该区间相容时取交集（2026-12-01 18:02 细遥控器：看到 9.1 cm、头部 15.3 cm，悬挂上界 14.7 → 10.9 cm）。"""
    plus, minus = pp.upright_below(0.197, 0.129, 0.0066)
    assert plus == pytest.approx(0.5 * 0.197 + 0.0066 + 0.034 + pp.UPRIGHT_MARGIN, abs=1e-6)
    assert minus == pytest.approx(0.5 * 0.197 - (0.0066 - 0.034) + pp.UPRIGHT_MARGIN, abs=1e-6)
    assert pp.upright_below(0.161, 0.161, 0.0) == pytest.approx((0.5 * 0.161 + pp.UPRIGHT_MARGIN,) * 2)     # 看全时不变
    plus_h, minus_h = pp.upright_below(0.153, 0.091, 0.0287, s_head=0.0074)
    assert max(plus_h, minus_h) == pytest.approx(0.5 * 0.153 + 0.0074 + pp.HEAD_CENTRE_TOL + pp.UPRIGHT_MARGIN, abs=1e-6)


def test_partial_view_remote_hangs_with_the_full_length_and_clears_the_floor(svc):
    """2026-12-01 17:41 实机：电视遥控器（实物 20 cm）闭环估计只看到 12.9 cm，悬挂长度按其半长计为 8.1 cm，左臂立起放进 3 号格时下端碰到
    托盘。修复后悬挂长度不小于半长 9.85 cm + 中点不确定量 3.4 cm + UPRIGHT_MARGIN，搬运高度与下放高度都按它计算：下放后物体最低点
    （按上界）仍高出内底，搬运高度使其高出托盘最高沿口 CARRY_CLEAR。修复前（离线复现）：悬挂 8.1 cm，释放位 TCP 24.6 cm。"""
    x = scene(svc, "hang9")
    res = dry_take(svc, x)
    assert res["ok"], res["err"]
    assert res["slot_id"] == 3
    assert res["below"] >= 0.5 * 0.197 + 0.034 + pp.UPRIGHT_MARGIN
    s3 = next(s for s in x["dest"]["slots"] if s["id"] == 3)
    assert res["carry"] - res["below"] >= float(x["dest"]["rim_max"]) + poses.CARRY_CLEAR - 1e-6
    low_h = res["low_h"] if res["low_h"] is not None else res["rel_h"]
    # 下放后物体最低点（按悬挂长度的上界，释放姿态偏离竖直不超过 30°）不低于内底 + REL_FLOOR
    assert low_h - res["below"] * np.cos(np.radians(30.0)) >= float(s3["floor_h"]) + pp.REL_FLOOR - 1e-6


# ------------------------------------------------------------------------------------------------------------------ 修复 E
def test_release_refusal_names_the_neighbour_and_the_tilt_limit(svc):
    """释放位为避开相邻物体抬高、抬高后插入深度为 0，落定模型的允许角扣除偏斜夹持的残余转角后不足 0° 时：报错按“超出倾角上限 / 落定
    模型不接受”计数，并写明为避开哪个相邻物体抬高了多少；结构化计数随结果返回（"rejects"，失败信号的 release_rejects）。
    场景：16:28 的抓取，1、2、4 号格各立着一件登记顶端 20 cm 的物体，只试原有的释放姿态族（不含扩展族）。"""
    x = scene(svc, "inc6")
    arm, n = x["arm"], svc.calib.table_n[x["arm"]]
    tall = [dst.placed_obstacle(f"tall_{s['id']}", s, 0.20, n) for s in x["dest"]["slots"] if s["id"] in (1, 2, 4)]
    d2 = dict(x["dest"], slots=[dict(s, occupied=s["id"] in (1, 2, 4)) for s in x["dest"]["slots"]])
    svc.path_obstacles = list(x["obstacles"]) + tall
    k = slot_k(d2, 3)
    e = nominal(svc, x, 0.149, 0.058)
    pl = pp.slot_place(svc, arm, d2, k, ["axis", "across"], e, x["R"], 0.01, upright=True, below=0.089, release_w=0.1, near=tall,
                       yaw_unc=np.radians(4.87))
    cs = poses.carry_seq(svc, arm, x["c"], x["R"], 0.01, d2, 0, x["obstacles"] + tall, width=0.09, extent=0.149, slot=k,
                         place=dict(pl, wide=None), stages=("carry",))
    assert cs["err"] is not None
    assert "释放位为避开相邻物体 tall_1" in cs["err"] and "插入深度 0.0 cm" in cs["err"]
    assert "都没有逆解" not in cs["err"]
    assert cs["rejects"].get("tilt", 0) > 0


def test_ik_refusal_counts_each_cause():
    """ik_fail_kind：check_target 的单次位移上限、工作空间、避障、桌面与运动学无解分别归类（依据 robot_utils 与 check_target 的异常文本）。"""
    k = poses.ik_fail_kind
    assert k(ValueError("TCP 单次位移 0.703 m 超过上限 0.65 m")) == "step"
    assert k(ValueError("TCP [-0.9 0. 0.2] 超出工作空间 x∈(-0.8, -0.15) y∈(-0.6, 0.5)")) == "range"
    assert k(RuntimeError("[right] IK 无可行解（11 个起点，其中解析初值 10 个：未收敛 3 次，目标构型与另一臂或障碍物距离不足 8 次"
                          "（最近一次：head_pillar 26 mm））；目标 [...]")) == "collision"
    assert k(RuntimeError("[right] IK 无可行解（11 个起点：未收敛 9 次，目标或路径距桌面不足 -0.003 m 2 次）；目标 [...]")) == "table"
    assert k(RuntimeError("[right] IK 无可行解（只取连续解；解析预筛选：腕心超出可达距离 31 mm，未迭代）")) == "no_ik"
    assert k(poses.Unqualified("关节解 j6 距限位 0.4°，不足 1.5°")) == "limit_pad"
    st: dict = {}
    for c in ("no_ik", "no_ik", "table"):
        poses.count_into(st, c)
    poses.count_into(st, "near", 2, "remote_left")
    assert poses.reject_text(st) == "运动学无解 2、桌面检查不通过 1、相邻放置位避让剔除 2（remote_left 2）"


def test_grasp_reachable_reports_the_single_step_limit_instead_of_no_ik(svc):
    """选臂预检：右臂在 home，目标离 home 的 TCP 约 0.75 m，各候选都被 check_target 的单次位移上限（0.65 m，自当前位置起算）拒绝：
    报为“TCP 单次位移超过上限”，不再报“各接近姿态的抓取位都没有逆解”。"""
    arm = "right"
    b = svc.arm(arm).backend
    b._q = np.asarray(svc.arm(arm).settings.home_joints, float)[:7].copy()
    b._q_target = b._q.copy()
    n = svc.calib.table_n[arm]
    foot = np.array([-0.70, -0.35, 0.0])
    foot = foot - svc.calib.height_of(arm, foot) * n
    fp = {"centre": foot, "length": 0.15, "width": 0.05, "axis": np.array([0.0, 1.0, 0.0])}
    ok, why = poses.grasp_reachable(svc, arm, {"foot": foot, "h0": 0.03, "h_up": 0.04, "fp": fp})
    assert not ok
    assert "TCP 单次位移超过上限" in why and "都没有逆解" not in why


def test_grasp_reachable_checks_the_single_step_limit_at_the_pregrasp(svc):
    """2026-12-04 14:59 实机：右侧浅蓝眼镜盒的抓取位距右臂 home 0.651~0.657 m（上限 0.65 m），预抓取位约 0.61 m，88 个候选全部按单次
    位移超限被拒绝、两臂都判为不可达。执行时经预抓取位到达抓取位，单次位移改按预抓取位检查（poses.reach_check）：抓取位距 home
    略超上限、预抓取位不超的目标判为可达。"""
    arm = "right"
    b = svc.arm(arm).backend
    b._q = np.asarray(svc.arm(arm).settings.home_joints, float)[:7].copy()
    b._q_target = b._q.copy()
    cal = svc.calib
    n = cal.table_n[arm]
    home = cal.tcp_of(arm, svc.arm(arm).get_pose())
    u = np.array([-0.622, 0.235, 0.0]) / np.linalg.norm([-0.622, 0.235])    # 实机眼镜盒在右臂基座系中的方向
    foot = None
    for s_ in np.arange(0.40, 0.90, 0.001):
        f_ = s_ * u
        f_ = f_ - cal.height_of(arm, f_) * n
        if np.linalg.norm(f_ + 0.02 * n - home) >= 0.655:              # 抓取位 TCP 约在桌面以上 2 cm
            foot = f_
            break
    assert foot is not None
    with pytest.raises(ValueError, match="单次位移"):
        svc.check_target(arm, cal.flange_for_tcp(arm, foot + 0.02 * n, 0.0), None)
    fp = {"centre": foot, "length": 0.077, "width": 0.061, "axis": np.array([1.0, 0.0, 0.0])}
    ok, why = poses.grasp_reachable(svc, arm, {"foot": foot, "h0": 0.033, "h_up": 0.05, "fp": fp})
    assert ok, why


# ------------------------------------------------------------------------------------------------------------------ 修复 D
def test_upright_yaws_offer_the_diagonal_for_the_power_bank():
    """充电宝立起后 73 × 15 mm，在 81.5 × 77.5 mm 的格中：axis 每侧 4.3 mm、across 放不进；对角朝向 θ* ≈ 42° 每侧 8.7 mm（dest.best_yaw），
    扩展族的朝向以 θ* 与其镜像开头，余量都不少于 FIT_MARGIN_MIN、占地在本格开口以内；slot_fits 只在 axis / across 都放不进时才给出转角。"""
    s = {"shape": "rect", "length": 0.0815, "width": 0.0775}
    th, m = dst.best_yaw(s, 0.073, 0.015)
    assert th == pytest.approx(42.0, abs=1.0) and m * 1e3 == pytest.approx(8.7, abs=0.2)
    yaws = dst.upright_yaws(s, 0.073, 0.015, ["axis"])
    assert [round(a) for a, _ in yaws[:2]] == [round(th), round(180 - th)]
    assert all(m_ >= dst.FIT_MARGIN_MIN for _, m_ in yaws)
    d = {"slots": [dict(s, id=3)]}
    assert dst.slot_fits(d, 0.073, 0.015, dst.FIT_MARGIN_MIN, free_yaw=True)[0]["alongs"] == ["axis"]        # axis 放得进：不加转角
    d76 = {"slots": [dict(s, id=3)]}
    f = dst.slot_fits(d76, 0.078, 0.015, dst.FIT_MARGIN_MIN, free_yaw=True)          # 7.8 cm：axis 每侧 1.75 mm、across 放不进
    assert f and all(dst.is_yaw(a) for a in f[0]["alongs"]) and f[0]["margin"] >= dst.FIT_MARGIN_MIN
    assert not dst.slot_fits(d76, 0.078, 0.015, dst.FIT_MARGIN_MIN)


@pytest.mark.parametrize("name, slot, note", [
    ("inc6", 3, "16:28 眼镜盒，空托盘：原有族只有排在后面的 353° 序列（下放位贴限位），预定 3 号格"),
    ("inc7", 1, "17:41 眼镜盒：实机改放 2 号格（下放时腕部相机经过 1 号格以外的托盘），扩展族另一端朝下"),
    ("inc8b", 4, "17:41 右侧遥控器，眼镜盒按预定在 1 号格时"),
    ("inc9", 3, "18:02 细遥控器，空托盘：实机改放 2 号格（释放位 j6 贴限位、立起位不可达），扩展族另一端朝下"),
    ("inc10", 1, "18:02 电视遥控器：实机改放 3 号格（下放时左臂距纸巾包 −28 mm）"),
])
def test_assigned_slot_gets_a_sequence(svc, name, slot, note):
    """修复 D：原有的释放姿态族与阶段都不通过时，扩展族（另一端朝下、其余占地朝向、抬高的释放位、搬运途中立起）在预定的放置位上
    得到可行序列，放入顺序按任务开始时的分配；序列不排在后面（关节变化合计不超过 CARRY_DQ_MAX + 90°），规划时间在每件的预算以内。"""
    x = scene(svc, name)
    # 预算取完整预算（PLAN_BUDGET_S），结果不受测试机负载影响；第一次尝试的预算（PLAN_FIRST_S）下的规划时间由离线复现单独测量
    res = dry_take(svc, x, budget=pp.PLAN_BUDGET_S)
    assert res["ok"], f"{note}：{res['err']}"
    assert res["slot_id"] == slot, note
    assert not res["deferred"] and res["dq_carry"] <= UPRIGHT_DQ_MAX


def test_neighbours_standing_in_slots_2_and_3_leave_slot4_to_a_raised_release(svc):
    """17:41 右侧遥控器的实际场景：眼镜盒改放在 2 号格、3 号格立着电视遥控器（登记顶端 22.8 cm）。右臂在 4 号格上方的释放位抬高到
    夹爪在相邻物体上方，抬高后松开：下端不高出该格沿口最高处 REL_DROP_RIM（原规则要求抬高后仍插入 3 cm，报 4 号格不可达）。"""
    x = scene(svc, "inc8")
    x["reserved"] = tuple(x["reserved"]) + (1,)              # 只看 4 号格（1 号格保留）
    res = dry_take(svc, x)
    assert res["ok"] and res["slot_id"] == 4, res["err"]
    assert "抬高后松开" in res["release"]
    rim = float(next(s_ for s_ in x["dest"]["slots"] if s_["id"] == 4)["rim_h"])
    assert res["low_h"] - res["below"] <= rim + pp.REL_DROP_RIM + 1e-6


def test_lowered_pose_on_a_joint_limit_is_rejected(svc):
    """2026-12-01 18:04 实机：右臂把眼镜盒放进 4 号格，下放位的 j2 = 1.7454 rad（限位 1.7453），松开后的退回直线被复查拒绝。下放位与
    释放位相同，关节解距限位不足 LIMIT_PAD 的不采用（poses.lower_end_bad，carry_seq 的下放段）。"""
    q = np.array([-0.5744, 1.7454, 1.9331, 1.5594, -1.5453, -0.4995, 0.6661])
    why = poses.lower_end_bad(svc, "right", np.vstack([q - 0.01, q]))
    assert why is not None and "j2" in why and "下放位" in why
    q_ok = q.copy()
    q_ok[1] = 1.7453 - poses.LIMIT_PAD - 0.01
    assert poses.lower_end_bad(svc, "right", np.vstack([q - 0.01, q_ok])) is None


def test_incident11_lowering_line_keeps_off_the_joint_limit_and_slot3_fits_in_the_first_budget(svc):
    """2026-12-01 20:45 实机：右臂把灰色眼镜盒立起放进 3 号格（空托盘），原有释放姿态族的下放直线终点 j2 距限位 0.0°（lower_end_bad 拒绝），
    规划用掉 17.5 s 超出第一次的预算（PLAN_FIRST_S），没有抓取。根因是 robot_utils 的直线跟踪让走到限位的关节停在限位上；同一下放位在
    自运动流形上有余量足够的构型。ik.track_limit_avoid（rb_server.IK_TRACK_LIMIT_AVOID）启用后，第一次的预算内得到 3 号格的序列。"""
    assert svc.arm("right")._ik.track_limit_avoid, "rb_server 应在 robot_utils 支持时启用 ik.track_limit_avoid"
    x = scene(svc, "inc11")
    res = dry_take(svc, x)
    assert res["ok"], res["err"]
    assert res["slot_id"] == 3 and not res["deferred"]
    assert res["plan_s"] < pp.PLAN_FIRST_S


def test_side_gripped_bottle_is_lowered_with_the_gripper_body_above_the_round_slot_rim(svc):
    """2026-12-01 23:15 实机：左臂侧抓水瓶（夹爪水平，抓取点在瓶底以上 12.2 cm），空托盘，预定 6 号圆格。下放高度只按指尖与瓶底时 TCP 降到
    13.9 cm，夹爪本体下沿低于 6 号格一带的沿口（10.8~12.0 cm），12 种释放姿态的下放直线都经过托盘被拒绝，改放 2 号格。平放时按释放姿态
    计入本体的最低处（_slot_place 的 low0）后，下放终点 TCP 为沿口 + REL_RIM + BODY_DEPTH + NEAR_MARGIN，放入 6 号格。"""
    x = scene(svc, "side12")
    c = CASES["side12"]
    arm, R, e = x["arm"], x["R"], x["e"]
    a = svc.arm(arm)
    q = np.asarray(a.get_joints(), float)[:7]
    svc.path_obstacles = list(x["obstacles"]) + [{"name": x["dest"]["name"], "foot": x["dest"]["centre"], "axis": x["dest"]["axis"],
                                                   "length": x["dest"]["length"], "width": x["dest"]["width"], "h_up": x["dest"]["rim_max"]}]
    view = pp._PlanView(svc, arm, np.concatenate([q, [0.45]]), np.asarray(a.get_pose(), float), svc.path_obstacles, [])
    r = {"estimate": e, "centre_final": np.asarray(e["centre"], float), "R": R, "mode": "side", "tilt": 90.0, "psi": 0.0, "frames": 25,
         "trusted": True, "seconds": 0.0, "final_rect": None}
    t = {"fp": x["t"]["fp"], "h0": x["t"]["h0"], "vlm": x["t"]["vlm"], "round": True}
    need = {k: {"planned": True} for k in x["reserved"]}
    res = pp._take(view, arm, t, x["dest"], 0, x["obstacles"], None, time.time(), c["mode"], {"round": True}, slot=None, hint=x["hint"],
                   avoid=x["reserved"], avoid_need=need, budget=pp.PLAN_FIRST_S, dry={"r": r, "cancel": threading.Event()})
    assert res["ok"], res["err"]
    assert res["slot_id"] == 6 and not res["deferred"]
    s6 = x["dest"]["slots"][slot_k(x["dest"], 6)]
    assert res["low_h"] - pp.BODY_DEPTH >= s6["rim_h"] + pp.REL_RIM - 1e-6, res["low_h"]


# ------------------------------------------------------------------------------------------------------------------ 落入轮（2026-12-03）
def scene_1202(svc, name: str) -> dict:
    """2026-12-02 晚的事件（CASES_1202）：放入方式按任务（立起放入）。"""
    x = scene(svc, name, CASES_1202)
    c = CASES_1202[name]
    x["t"]["slot_mode"] = (c.get("task") or {}).get("mode") or ("upright" if c.get("upright") else "flat")
    return x


def test_drop_round_releases_above_the_rim_when_neighbours_block_every_inserting_pose(svc, monkeypatch):
    """2026-12-02 17:34 实机：左臂把浅蓝眼镜盒立起放进 2 号格，相邻格里立着灰色眼镜盒与两个遥控器。立起时夹爪水平，本体位于相邻格上方，
    插入 REL_RAISE_INSERT 时释放高度至多抬高约 4 cm、越不过它们：原有族与扩展族的释放姿态都被相邻放置位避让剔除或没有逆解，“释放位不可达”。
    落入轮（slot_place 的 drop）在两者都不通过后才试：抬高不超过 REL_RAISE_MAX_UPRIGHT，物体下端至多高出沿口最高处 REL_DROP_RIM，
    对准格中心竖直落入；取消落入轮（REL_DROP_RIM 置为 −1 m）时规划不通过。"""
    x = scene_1202(svc, "drop34")
    res = dry_take(svc, x)
    assert res["ok"], res["err"]
    assert res["slot_id"] == 2 and "对准后从沿口上方落入" in res["release"], res["release"]
    s2 = x["dest"]["slots"][slot_k(x["dest"], 2)]
    rim_lo = float(s2.get("rim_lo", s2["rim_h"]))
    bottom = float(res["low_h"] if res["low_h"] is not None else res["rel_h"]) - float(res["below"])     # 物体下端（竖直悬挂）
    assert rim_lo - pp.REL_RAISE_INSERT < bottom <= float(s2["rim_h"]) + pp.REL_DROP_RIM + 0.01, (bottom, rim_lo)
    monkeypatch.setattr(pp, "REL_DROP_RIM", -1.0)
    assert not dry_take(svc, scene_1202(svc, "drop34"))["ok"]


def test_drop_round_is_not_used_when_an_inserting_pose_is_feasible(svc):
    """2026-12-02 21:11（离线）：右臂把灰色眼镜盒立起放进 4 号格，原做法（扩展族“另一端朝下”、降低的释放位）插入 3.5 cm 可行。落入轮排在
    原有族、扩展族与抬高的释放位之后，结果不变：仍插入沿口以下 REL_RAISE_INSERT 以上，不改为从沿口上方落入（落入轮与原有族同时
    参与排序时，离线改选了搬运高度上抬高 6.5 cm、下端高出沿口 3 cm 的姿态）。"""
    x = scene_1202(svc, "insert11")
    res = dry_take(svc, x)
    assert res["ok"], res["err"]
    assert res["slot_id"] == 4 and "落入" not in (res["release"] or "")
    s4 = x["dest"]["slots"][slot_k(x["dest"], 4)]
    bottom = float(res["low_h"] if res["low_h"] is not None else res["rel_h"]) - float(res["below"])
    assert bottom <= float(s4.get("rim_lo", s4["rim_h"])) - pp.REL_RAISE_INSERT + 0.005, bottom


# ------------------------------------------------------------------------------------------------------------------ 备选姿态的释放位预筛（2026-12-03）
def test_alt_poses_dropped_by_the_release_probe_still_reach_the_lowered_releases(svc):
    """2026-12-03 12:30 实机：左臂抓浅蓝眼镜盒（离基座约 23 cm，预定 1 号格立起）。闭环接近后在倾角 −15° 的抓取位没有逆解（j4 须弯到约 124°，
    限位 123°）；alt_search 的 21 个备选中只有朝基座倾斜 30° / 45° 的抓取位可达，两者在搬运高度都没有释放姿态。此前释放位预筛在 _top_options
    之前对全部候选进行，这两个姿态被剔除后其余候选抓取位都不可达，失败记为抓取段（“抓取段不通过，另试 0 个倾角”），不再试降低的释放位。
    预筛改在 _top_options 产出之后、失败段记为 "place" 后，more_stages 以降低的释放位 / 倾斜进入再试，倾角 −30° 可行。"""
    x = scene(svc, "alt_probe1230", CASES_1203)
    x["t"]["slot_mode"] = "upright"
    res = dry_take(svc, x, budget=pp.PLAN_BUDGET_S)
    assert res["ok"], res["err"]
    assert res["slot_id"] == 1 and res["pose"] is not None and res["pose"][0] == -30.0, (res["slot_id"], res["pose"])
