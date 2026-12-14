"""影子检查（shadow.py）的离线测试：合成世界（test_run.make_world：Mock 机械臂、按物体真实外形渲染的头部与两张腕部掩码）。

    1. point 落在桌布花纹上（文本提示的实例不包含 point，点提示得到零散的条纹）：头部掩码来自点提示、掩码疑似背景两条警告；
    2. 高度范围明显偏高：圆罐的头部粗略占地被削去（round 物体按短边）；长方体的多视角测得高度与模型范围不一致；
    3. 两个物体共用同一个 point：共用 / 重合警告；
    4. 高度的影子测量对合成长方体的误差统计（腕部掩码不平移 / 平移约 5~8 mm 模拟配准偏差；-s 打印逐件结果）；
    5. 行为不变：同一托盘场景分别关闭 / 开启影子检查，只规划的结果与执行的顺序、所用的臂、选格、抓取位与释放位相同，
       且影子检查不修改其输入。两种设置是同一参数的两个用例（先 False 后 True），第二个用例与第一个的记录比较。

    cd rb && CALIB=/tmp/calib_rb.json PYTHONPATH=../../robot_utils/src uv run --no-project --python 3.11 \\
      --with numpy --with pyyaml --with opencv-python-headless --with pin --with scipy --with pytest python -m pytest test_shadow.py -q -s
"""

from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pytest

import grasp_geom as gg
import shadow
from test_approach import ARM, svc  # noqa: F401  （fixture：与实机相同的 home 位姿）
from test_hull import foot_point, revolve
from test_run import BASKET, make_world, true_estimate

TAG = shadow.WARN_TAG


def _warns(res: dict, name: str) -> list:
    return [w for w in res["warnings"] if w.startswith(f"{name}：{TAG}")]


def test_point_on_a_tablecloth_pattern_is_warned(svc, monkeypatch):  # noqa: F811
    """遥控器的 point 落在它右侧的桌布花纹上（离遥控器的头部掩码 ≥ 15 px）：文本提示只有遥控器一个实例、不包含 point，退回点提示，
    得到由许多短条纹组成的掩码（2026-11-18 20:59 实拍：153 块、最大一块占 45%、面积 / 凸包面积 0.24）。
    期望：head_prompt 为 point；警告“头部掩码来自点提示”（说明最近的实例离 point 多远）与“疑似背景”；正常物体 a 没有警告。"""
    world, objects, containers = make_world(svc, monkeypatch, {"remote": (-0.42, -0.05), "a": (-0.50, -0.18)},
                                            {"basket": ((-0.39, 0.17), BASKET)}, sizes={"remote": (0.10, 0.04, 0.015)})
    sid0 = svc.cmd_snap(["head"])["snap_id"]
    rm = world.masks(sid0, "head")["remote"]
    ys, xs = np.nonzero(rm)
    # 花纹：遥控器右侧 120 × 90 px 的范围内，每 9 px 一条 2 px 宽的横线，每段 10 px、间隔 6 px（一片格子布的条纹）
    pat = np.zeros_like(rm)
    u0, v0 = int(xs.max()) + 15, int(ys.mean()) - 45
    for v in range(v0, v0 + 90, 9):
        for u in range(u0, u0 + 120, 16):
            pat[v:v + 2, u:u + 10] = True
    pat &= ~cv2.dilate(rm.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    pv, pu = np.argwhere(pat)[len(np.argwhere(pat)) // 3]
    seg0, each0 = world.segment, world.segment_each

    def segment(sid, cam, text=None, point=None):
        if cam == "head" and text is None and point is not None and pat[int(round(point[1])), int(round(point[0]))]:
            return [world.inst(pat, "point")]
        return seg0(sid, cam, text, point)

    svc.segment, svc.segment_each = segment, each0
    plan = {"objects": [dict(o, point=[float(pu), float(pv)]) if o["name"] == "remote" else o for o in objects] + containers,
            "tasks": [{"pick": "remote", "place_in": "basket"}, {"pick": "a", "place_in": "basket"}]}
    dry = svc.cmd_do(plan)
    assert dry["accepted"] and dry["head_prompt"]["remote"] == "point", dry.get("head_prompt")
    c = dry["checks"]["remote"]
    print("remote 检查：", c["point"], "\n警告：", _warns(dry, "remote"))
    assert c["point"]["background"] and c["point"]["mask"]["components"] >= 10 and c["point"]["mask"]["largest"] < shadow.BG_LARGEST, c["point"]
    w = _warns(dry, "remote")
    assert any("点提示" in x and "不包含 point" in x for x in w), w
    assert any("疑似背景" in x for x in w), w
    assert not _warns(dry, "a"), _warns(dry, "a")
    assert "checks_s" in dry and dry["checks_s"] >= 0.0


def test_height_range_much_too_high_is_warned(svc, monkeypatch):  # noqa: F811
    """两种偏高的 height_cm，各由一条检查发现：
      圆罐（Ø6.6 cm，高 6.5 cm，round）给 [7, 10]（与 2026-11-19 口香糖罐 [7, 11] 同类）：按中值 8.5 cm 求得的头部粗略占地短边被削去到
      掩码横向宽度的 60% 以下 → “粗略占地被高度削去”，高度上限建议不低于真值（建议值偏低会使障碍物的高度上界偏低）；多视角测得约
      6.5 cm，与下限 7 cm 相差不足 2 cm，不判为不一致。
      长方体 b（高 4 cm）给 [9, 13]：多视角测得约 4 cm，与范围不一致 → “多视角测得高度 … 可能偏高”。范围高到占地被削空时
      hull.footprint_from_mask 改取掩码投影近端的一段（widened），占地不再偏小，占地一条不警告，由多视角高度覆盖。
    同一场景按正确的范围（罐 [5.5, 7.5]、b [3, 5]）没有影子检查的警告。"""
    cal = svc.calib
    world, objects, containers = make_world(svc, monkeypatch, {"jar": (-0.50, 0.15), "b": (-0.42, -0.05)}, {"basket": ((-0.39, 0.30), BASKET)},
                                            sizes={"jar": (0.066, 0.066, 0.065)})
    world.items["jar"]["pts"] = revolve(cal, foot_point(cal, (-0.50, 0.15)), [(0.0, 0.033), (0.065, 0.033)])
    tasks = [{"pick": "jar", "place_in": "basket"}, {"pick": "b", "place_in": "basket"}]

    def plan_with(hj, hb):
        objs = [dict(o, height_cm=hj, round=True) if o["name"] == "jar" else dict(o, height_cm=hb) for o in objects]
        return {"objects": objs + containers, "tasks": tasks}

    dry = svc.cmd_do(plan_with([7, 10], [9, 13]))
    assert dry["accepted"], dry
    cj, cb = dry["checks"]["jar"], dry["checks"]["b"]
    print("jar：", cj["point"].get("footprint"), cj["height"], "\nb：", cb["point"].get("footprint"), cb["height"], "\n警告：", dry["warnings"])
    fp = cj["point"]["footprint"]
    assert fp["cut"] and fp["ratio"] < shadow.FOOT_RATIO and fp["suggest_max_cm"] is not None and 6.5 <= fp["suggest_max_cm"] < 8.5, fp
    assert any("可能偏高（粗略占地被高度削去）" in x for x in _warns(dry, "jar")), _warns(dry, "jar")
    hj, hb = cj["height"], cb["height"]
    assert hj["confidence"] == "high" and abs(hj["est_cm"] - 6.5) <= 1.0 and hj["consistent"] is True, hj
    assert hb["confidence"] == "high" and abs(hb["est_cm"] - 4.0) <= 1.0 and hb["consistent"] is False, hb
    assert any("多视角测得高度" in x and "可能偏高" in x for x in _warns(dry, "b")), _warns(dry, "b")
    assert not any("多视角测得高度" in x for x in _warns(dry, "jar")), _warns(dry, "jar")
    ok = svc.cmd_do(plan_with([5.5, 7.5], [3, 5]))
    assert ok["accepted"] and not [w for w in ok["warnings"] if TAG in w], ok["warnings"]
    assert ok["checks"]["jar"]["height"]["consistent"] is True and ok["checks"]["b"]["height"]["consistent"] is True


def test_two_objects_sharing_one_point_are_warned(svc, monkeypatch):  # noqa: F811
    """plan 中 a 与 a_copy 的 point 相同（模型把同一件物体列了两次）：两者都得到“可能指向同一个实例”的警告；其余物体没有。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {"basket": ((-0.39, 0.17), BASKET)})
    copy = dict(next(o for o in objects if o["name"] == "a"), name="a_copy")
    plan = {"objects": objects + [copy] + containers, "tasks": [{"pick": "a", "place_in": "basket"}, {"pick": "b", "place_in": "basket"}]}
    dry = svc.cmd_do(plan)
    assert dry["accepted"], dry
    for k, other in (("a", "a_copy"), ("a_copy", "a")):
        ov = dry["checks"][k]["point"].get("overlap") or []
        assert [x["with"] for x in ov] == [other] and ov[0]["point_px"] == 0.0 and ov[0]["iou"] > 0.99, (k, ov)
        assert any(f"与 {other} 可能指向同一个实例" in x for x in _warns(dry, k)), _warns(dry, k)
    assert not _warns(dry, "b"), _warns(dry, "b")


def test_two_objects_registered_on_one_instance_do_not_block_each_other(svc, monkeypatch):  # noqa: F811
    """执行：plan 中 a 与 a_copy 的 point 相同（同一件物体列了两次）。影子检查判为同一实例（SAME_INST_IOU）的两件互不作为相邻物体：a 照常抓取
    放入；a 放入后 a_copy 不再接近（实例已被 a 带走），失败信息写明登记在同一实例上，并撤销其相邻物体登记。2026-12-03 13:17 实机：
    纸巾包与浅蓝眼镜盒的 point 相同，纸巾包的顶部下抓都判为“进入 blue_glasses_case”，两件都没有尝试。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {"basket": ((-0.39, 0.17), BASKET)})
    true_estimate(world, monkeypatch)
    copy = dict(next(o for o in objects if o["name"] == "a"), name="a_copy")
    plan = {"objects": objects + [copy] + containers, "tasks": [{"pick": n, "place_in": "basket"} for n in ("a", "a_copy", "b")]}
    res = svc.cmd_do(plan, execute=True)
    assert sorted(res["completed"]) == ["a", "b"], (res["completed"], res["failed"], res["error"])
    fail = {f["name"]: f for f in res["failed"]}
    assert "a_copy" in fail and "与 a 登记在同一个实例上" in str(fail["a_copy"]), fail
    assert not [r for r in res["results"] if r.get("name") == "a_copy"], "a_copy 不应再接近"


# 合成长方体：(长, 宽, 高) m 与位置（左臂基座系 x, y）。两组摆放，同一组物体互不重叠
BOXES = [(0.07, 0.03, 0.04), (0.15, 0.045, 0.02), (0.10, 0.06, 0.035), (0.07, 0.03, 0.009), (0.065, 0.065, 0.065),
         (0.09, 0.05, 0.03), (0.12, 0.04, 0.025), (0.05, 0.05, 0.10)]
SPOTS = [(-0.42, -0.05), (-0.55, -0.20), (-0.33, -0.22), (-0.58, 0.04), (-0.46, 0.15), (-0.36, 0.30), (-0.55, 0.32), (-0.44, 0.47)]
_ERRS: dict = {}


@pytest.mark.parametrize("layout,shift_px", [(0, 0), (1, 0), (0, 8), (1, 8)])
def test_height_error_on_synthetic_boxes(svc, monkeypatch, layout, shift_px):  # noqa: F811
    """8 个合成长方体（高 0.9~10 cm），两组摆放（第二组把尺寸轮换到别的位置）；shift_px > 0 时两张腕部掩码分别平移
    (+shift, −0.6 shift) 与 (−0.8 shift, +shift) px（约 5~8 mm，模拟头部与腕部之间的配准偏差；实拍的平移对齐结果为 2~14 mm）。
    逐件打印测得的高度、置信度、视角与误差；断言置信度为 high 的件误差 ≤ 1 cm、平均绝对误差 ≤ 0.5 cm，且至少一半的件为 high；
    范围正确（真值 ±1 cm）时没有影子检查的警告。最后一个用例打印各设置的合计误差统计。
    合成世界没有分割边界误差、物体为直柱体：只检验方法本身（实拍的误差见 shadow.py 的模块说明与 README）。"""
    sizes = BOXES if layout == 0 else BOXES[3:] + BOXES[:3]
    names = [f"o{i}" for i in range(len(SPOTS))]
    world, objects, containers = make_world(svc, monkeypatch, dict(zip(names, SPOTS)), {"basket": ((-0.28, 0.12), BASKET)},
                                            sizes=dict(zip(names, sizes)))
    if shift_px:
        each0 = world.segment_each
        sh = {"left_wrist": (shift_px, -0.6 * shift_px), "right_wrist": (-0.8 * shift_px, shift_px)}

        def segment_each(sid, cam, points, text=None):
            out = each0(sid, cam, points, text)
            if cam not in sh:
                return out
            M = np.float32([[1, 0, sh[cam][0]], [0, 1, sh[cam][1]]])
            return [dict(it, mask=cv2.warpAffine(np.asarray(it["mask"], np.uint8), M, (1280, 960)) > 0) for it in out]

        svc.segment_each = segment_each
    dry = svc.cmd_do({"objects": objects + containers, "tasks": [{"pick": "o0", "place_in": "basket"}]})
    assert dry["accepted"], dry
    rows, errs = [], []
    for k, (L, W, H) in zip(names, sizes):
        h = dry["checks"][k]["height"]
        e = None if h["est_cm"] is None else h["est_cm"] - H * 100
        rows.append((k, f"{L * 100:.0f}×{W * 100:.1f}×{H * 100:.1f}", h["est_cm"], h["confidence"], "+".join(h["views"]), h.get("score"),
                     h.get("shift_mm"), None if e is None else round(e, 2), h.get("why", "")[:40]))
        if h["confidence"] == "high":
            errs.append(e)
    for r in rows:
        print("  ", r)
    print(f"布局 {layout}、腕部平移 {shift_px} px：high {len(errs)}/{len(names)}，平均绝对误差 {np.mean(np.abs(errs)):.2f} cm，"
          f"最大 {np.max(np.abs(errs)):.2f} cm；影子检查 {dry['checks_s']} s，腕部分割请求 {dry['checks_requests']} 次")
    _ERRS.setdefault(shift_px, []).extend(errs)
    if layout == 1 and shift_px == 8:
        for sp, es in sorted(_ERRS.items()):
            a = np.abs(es)
            print(f"腕部平移 {sp} px 合计：{len(a)} 件，平均绝对误差 {a.mean():.2f} cm，中位数 {np.median(a):.2f} cm，P90 {np.percentile(a, 90):.2f} cm，"
                  f"最大 {a.max():.2f} cm，平均误差（带符号）{np.mean(es):+.2f} cm")
    assert len(errs) >= len(names) // 2, rows
    assert max(abs(x) for x in errs) <= 1.0 and float(np.mean(np.abs(errs))) <= 0.5, rows
    assert not [w for w in dry["warnings"] if TAG in w], dry["warnings"]          # 范围正确（真值 ±1 cm）时没有影子检查的警告


_BEHAVIOUR: dict = {}


def _digest(x) -> str:
    """输入的指纹（掩码与嵌套结构），用于确认影子检查没有修改输入。"""
    h = hashlib.sha1()

    def walk(v):
        if isinstance(v, dict):
            for k in sorted(v, key=str):
                h.update(str(k).encode())
                walk(v[k])
        elif isinstance(v, (list, tuple)):
            for y in v:
                walk(y)
        elif isinstance(v, np.ndarray):
            h.update(np.ascontiguousarray(v).tobytes())
        else:
            h.update(repr(v).encode())
    walk(x)
    return h.hexdigest()


@pytest.mark.scenario
@pytest.mark.parametrize("enabled", [False, True])
def test_shadow_checks_do_not_change_behaviour(svc, monkeypatch, enabled):  # noqa: F811
    """同一托盘场景（两件放进 tray7、一件障碍物；闭环接近结束时的估计换为真值，使抓取位与释放位只取决于规划）分别关闭 / 开启影子检查：
    只规划的结果（顺序、所用的臂、分配的格、头部掩码来源、障碍物、影子检查以外的警告）与执行的结果（完成顺序、所用的臂、所选的格、
    夹紧与松开时的法兰位姿）相同；开启时影子检查不修改其输入（掩码、物体清单、头部掩码来源）。"""
    monkeypatch.setattr(shadow, "ENABLED", enabled)
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18), "c": (-0.33, -0.20)}, {},
                                            tray=((-0.44, 0.22), 0.0))
    true_estimate(world, monkeypatch)
    plan = {"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "tray"}, {"pick": "b", "place_in": "tray"}]}
    seen = []
    run0 = shadow.run_checks

    def run_checks(svc_, sid, by_name, src, masks, roles, diag=None, ref="left"):
        before = _digest([by_name, src, masks, roles])
        out = run0(svc_, sid, by_name, src, masks, roles, diag, ref)
        seen.append(before == _digest([by_name, src, masks, roles]))
        return out

    monkeypatch.setattr(shadow, "run_checks", run_checks)
    dry = svc.cmd_do(plan)
    res = svc.cmd_do(plan, execute=True)
    assert res["error"] is None and sorted(res["completed"]) == ["a", "b"], (res["failed"], res["error"])
    assert ("checks" in dry) is enabled and ("checks" in res) is enabled
    if enabled:
        assert seen == [True, True], seen                                       # 两次调用（只规划、执行）都没有修改输入
        assert not [w for w in dry["warnings"] if TAG in w], dry["warnings"]   # 正确的 plan 没有影子检查的警告
    keep = ("order", "arms", "head_prompt", "obstacles", "dest", "skipped", "reordered")
    rel = [r for r in res["results"] if r.get("released")]
    rec = {"dry": {k: dry[k] for k in keep}, "dry_slots": dry["slots"], "dry_warn": [w for w in dry["warnings"] if TAG not in w],
           "exec": {k: res[k] for k in ("order", "arms", "completed")},
           "taken": [(r["name"], r["arm"], r["slot_id"], r["dest"]) for r in rel],
           "poses": {k: (np.asarray(world.grasp_pose[k], float), np.asarray(world.release_pose[k], float)) for k in ("a", "b")}}
    _BEHAVIOUR[enabled] = rec
    print("记录：", {k: v for k, v in rec.items() if k != "poses"})
    if not enabled:
        return
    if False not in _BEHAVIOUR:
        pytest.skip("缺少关闭影子检查时的记录：两个用例须一起运行（先 False 后 True）")
    base = _BEHAVIOUR[False]
    for k in ("dry", "dry_slots", "dry_warn", "exec", "taken"):
        assert rec[k] == base[k], (k, base[k], rec[k])
    cal = svc.calib
    for k in ("a", "b"):
        for i, what in enumerate(("夹紧", "松开")):
            p0, p1 = base["poses"][k][i], rec["poses"][k][i]
            dp = float(np.linalg.norm(cal.tcp_of(ARM, p0) - cal.tcp_of(ARM, p1)))
            R0, R1 = gg.pose_to_T(p0)[:3, :3], gg.pose_to_T(p1)[:3, :3]
            da = float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(R0.T @ R1) - 1.0), -1.0, 1.0))))
            print(f"{k} {what}时的 TCP 相差 {dp * 1e3:.3f} mm，姿态相差 {da:.3f}°")
            assert dp < 1e-3 and da < 0.1, (k, what, dp, da)


def test_wrist_prediction_skips_heights_near_or_behind_the_wrist_camera(svc):  # noqa: F811
    """机械臂不在 home、腕部相机低于部分预测高度时：这些高度不用于预测区域。此前照样投影，相机后方或紧贴相机的点投影后坐标极大
    （超出 int32、NaN），cv2.fillPoly 在这样的多边形上耗时数十秒（2026-12-04 18:41 new_4090 条件 b 失败后左臂停在桌面上方，
    影子检查用了 77 s）。检查每次投影的点都在相机前方 WRIST_Z_MIN 以外，且仍有预测区域。"""
    from types import SimpleNamespace

    import shadow

    cal = svc.calib
    n = np.asarray(cal.table_n[ARM], float)
    pose = np.asarray(svc.arm(ARM).get_pose(), float).copy()
    h = cal.height_of(ARM, cal.tcp_of(ARM, pose))
    pose[:3] -= (h - 0.12) * n                                                 # TCP 降到桌面以上 12 cm
    cam = np.asarray(cal.wrist_cam_T(ARM, pose), float)
    assert cal.height_of(ARM, cam[:3, 3]) < max(shadow.LAYERS)                 # 相机低于最高的预测高度：本例确实有层在相机附近或后方
    foot = cal.tcp_of(ARM, pose) - 0.12 * n
    e1 = np.cross(n, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    uv = np.asarray(cal.project_head(ARM, [foot + 0.04 * (a * e1 + b * e2) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]))
    m = np.zeros((960, 1280), np.uint8)
    cv2.fillPoly(m, [np.rint(uv).astype(np.int32)], 1)
    depths = []

    def depth(P):
        Ti = np.linalg.inv(np.asarray(cal.wrist_cam_T(ARM, pose), float))
        P = np.asarray(P, float).reshape(-1, 3)
        return (Ti[:3, :3] @ P.T).T[:, 2] + Ti[2, 3]

    class Cal:
        def __getattr__(self, k):
            return getattr(cal, k)

        def project_wrist(self, arm, pose6, P, img_size=(1280, 960)):
            depths.append(float(depth(P).min()))
            return cal.project_wrist(arm, pose6, P, img_size=img_size)

    stub = SimpleNamespace(calib=Cal(), gripper_mask_dir=getattr(svc, "gripper_mask_dir", None), gripper_masks=svc.gripper_masks,
                           gripper_masks_closed=svc.gripper_masks_closed,
                           segment_each=lambda sid, cam_, pts, text=None: [{"mask": None} for _ in pts],
                           snaps={"s1": {"files": {f"{ARM}_wrist": {}}, "poses": {ARM: pose}, "grippers": {ARM: 0.1}}})
    out = shadow._wrist_masks(stub, "s1", {"o": m > 0}, {"o": 0.30}, [0])
    assert depths and min(depths) >= shadow.WRIST_Z_MIN, depths
    assert f"{ARM}_wrist" in out.get("o", {}), out
