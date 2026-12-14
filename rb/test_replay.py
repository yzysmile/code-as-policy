"""实机任务记录的离线回放（回归）：testdata/replays/*.json 的每个场景在合成世界中按“真值外形 + 当时的估计误差”重放一遍，
断言应当达到的结果（expect）与 sim_checks 的耗时 / 合理性检查。场景文件的格式与生成方法见 replay_scene.py，误差模型见 sim_noise.py。

每个场景的结论：
  - 全部检查通过：通过；
  - 有不通过的检查，且都列在场景文件的 known_defects 中（按检查项与物体匹配）：xfail，原因写明各项对应的已知缺陷。缺陷修复后该项
    通过，场景随之变为通过（known_defects 中不再出现的条目在输出中提示可删除）；
  - 有不在 known_defects 中的不通过项：失败（新的问题）。
没有用 pytest.mark.xfail 标在整个场景上：整体标记会把同一场景里新出现的问题一并掩盖。

tray7 的格号：场景文件与真值文件中参与判定的字段（tasks 的 slot、expect 的 slots、objects 的 in_slot）已于 2026-12-01 16:03 换算为
用户的编号（旧 → 新：0→1、1→2、2→5、3→3、4→4、5→6、6→7）；actual、known_defects 的说明文字与 objects 的记录（record）保持录制时的旧编号。

合成世界与实机的差别：物体为刚体长方体 / 圆柱，位置取记录中的估计值；头部图像按真值渲染（头部粗略占地由被测程序自行计算）；
闭环接近照常运动，结束时的估计换为“真值 × 当时的误差比例”；纸巾包按刚体处理。右臂的腕部跟踪由 ReplayWorld 提供
（test_run.World 只渲染左腕）。

    cd rb && LLM_GRASP_VCLOCK=cpu CALIB=/tmp/calib_rb.json PYTHONPATH=../../robot_utils/src uv run --offline --no-project --python 3.11 \
      --with numpy --with pyyaml --with opencv-python-headless --with pin --with scipy --with pytest python -m pytest test_replay.py -q -rxXs
"""

from __future__ import annotations

import numpy as np
import pytest

import dest as dst
import dest_model
import dest_pose
import replay_scene
import sim_checks
import sim_noise
from test_approach import ARM, svc  # noqa: F401  （fixture）

PLACE_RULES_FROM = "20261130"           # tray7 的放置规则自该日起生效（用户 2026-11-30 确定）；此前录制的场景回放时不套用
from test_hull import basis, box, foot_point, revolve
from test_judge import Box, Holed, cylinder
from test_run import World, _judge_summary  # noqa: F401  （autouse fixture：结束时打印判定摘要）

pytestmark = pytest.mark.scenario                         # 端到端场景：快速层（run_tests.sh fast）不运行


def box_points(b: Box, step: float = 0.0015) -> np.ndarray:
    """长方体 b（任意姿态）的体积采样点。"""
    g = [np.arange(-h, h + 1e-9, step) for h in b.half]
    a, c, d = np.meshgrid(*g)
    return b.c + np.column_stack([a.ravel(), c.ravel(), d.ravel()]) @ b.R.T


def _rot(axis, ang: float) -> np.ndarray:
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


class ReplayWorld(World):
    """test_run.World 加上：两条臂的腕部跟踪（按初始化图像所属的相机决定用哪条臂的位姿渲染）；头部图像的感知误差
    （head_shift：物体在头部图像中的平移；head_merge：头部掩码并入另一件物体的掩码，见 sim_noise）。"""

    def __init__(self, svc, monkeypatch, items):  # noqa: F811
        super().__init__(svc, monkeypatch, items)
        svc.robot.right_arm.backend.max_joint_speed = 1.0   # 与左臂相同：运动持续数秒，途中可取得多帧
        self.track_arm = ARM
        self.head_shift: dict = {}
        self.head_merge: dict = {}

    def masks(self, sid, cam) -> dict:
        ms = super().masks(sid, cam)
        if cam == "head" and (self.head_shift or self.head_merge):
            state = self.at_snap.get(sid) or {k: (self.visible[k], self.items[k]["pts"]) for k in self.items}
            for k, d in self.head_shift.items():
                if k in ms and self.items[k].get("kind", "object") == "object" and k not in self.inside:
                    ms[k] = self.head(np.asarray(state[k][1], float) + d)
            for k, other in self.head_merge.items():
                if k in ms and other in ms:
                    ms[k] = ms[k] | ms[other]
        return ms

    def track_start(self, points, image=None):
        arm, pose, state = ARM, None, {k: (self.visible[k], self.items[k]["pts"]) for k in self.items}
        for sid, sn in self.svc.snaps.items():
            cam = next((c for c, f in sn["files"].items() if f.get("raw") == image), None)
            if cam is not None:
                arm = cam.split("_")[0] if cam != "head" else ARM
                pose, state = sn["poses"][arm], self.at_snap.get(sid, state)
                break
        self.track_arm = arm
        if pose is None:
            pose = self.svc.arm(arm).get_pose()
        pts = np.asarray(points, float).reshape(-1, 2)
        score = {}
        for k, (vis, p_) in state.items():
            if vis:
                m = self.wrist(p_, pose, arm)
                score[k] = sum(int(m[int(np.clip(v, 0, 959)), int(np.clip(u, 0, 1279))]) for u, v in pts)
        self.tracked = max(score, key=score.get)
        return {"sid": "t", "index": 0, "masks": self.frame(pose), "seconds": 0.0}

    def frame(self, pose=None):
        arm = self.track_arm
        m = self.wrist(self.items[self.tracked]["pts"], self.svc.arm(arm).get_pose() if pose is None else pose, arm)
        self.n += 1
        if not self.visible[self.tracked] or m.sum() < 200:
            return [None]
        self.store[f"m{self.n}"] = m
        return [f"m{self.n}"]


def build_world(svc, monkeypatch, sc: dict):  # noqa: F811
    """场景 sc → (ReplayWorld, 托盘的真值 dest)。物体与托盘按场景文件摆放；托盘的位姿估计换为真值（与 test_run.make_world 相同）。"""
    cal = svc.calib
    e1, e2, n = basis(cal)
    items = {}
    origin, yaw = foot_point(cal, sc["tray"]["xy"]), float(np.radians(sc["tray"]["yaw_deg"]))
    mdl = dest_model.load(sc["tray"]["model"])
    if str(sc["id"])[:8] < PLACE_RULES_FROM:
        # 录制于托盘模型有放置规则（dest_model 的 place_rules）之前的场景：按录制时的条件回放，不套用规则。规则会改变选格、放入方式与
        # 顺序（20261124_220418 套用后灰色眼镜盒改为立起放进旧编号的 0 号格（现为 1 号格），换臂后的预先规划在到位复核时不通过），而场景的真值与检查项按当时的行为给出
        monkeypatch.setattr(dest_model, "place_rule", lambda *a, **k: None)
    size = [x / 1e3 for x in mdl["size"]]
    xdir = dest_pose.axes(cal, ARM, yaw)[0]
    tray_dest = dst.from_model("tray", mdl, origin, xdir, n)
    rim = np.asarray(mdl["rim"], float)
    top = np.linalg.lstsq(np.column_stack([np.ones(len(rim)), rim[:, 0], rim[:, 1]]), rim[:, 2], rcond=None)[0]
    tray_solid = Holed("tray", "tray", origin, xdir, n, cal.table_p[ARM], size[0], size[1], (top[0] / 1e3, top[1], top[2]),
                       [{"shape": s_["shape"], "c": s_["centre"], "axis": s_["axis"], "length": s_["length"], "width": s_["width"],
                         "floor": s_["floor_h"]} for s_ in tray_dest["slots"]])
    for o in sc["objects"]:
        name, (L, W, H) = o["name"], o["size"]
        if o["role"] == "inside":
            s_ = next(s for s in tray_dest["slots"] if s["id"] == o["in_slot"])
            c = np.asarray(s_["centre"], float)
            foot = c - cal.height_of(ARM, c) * n + float(s_["floor_h"]) * n
            d1 = np.asarray(s_["axis"], float)
        else:
            foot = foot_point(cal, o["xy"])
            a = np.radians(float(o["yaw_deg"] or 0.0))
            d1 = np.cos(a) * e1 + np.sin(a) * e2
        if o["shape"] == "cylinder":
            solid = cylinder(foot, n, L, H, name)
            pts = revolve(cal, foot, [(0.0, 0.5 * L), (H, 0.5 * L)])
        else:
            b = Box.on_table(foot, d1, n, L, W, H, name)
            if o.get("lean_deg"):                           # 斜靠：绕水平横轴转过 lean_deg，最低的角点落在原来的底面高度
                T = np.eye(4)
                T[:3, :3] = _rot(np.cross(n, d1), np.radians(float(o["lean_deg"])))
                T[:3, 3] = b.c - T[:3, :3] @ b.c
                b = b.moved(T)
                low = float(((sim_checks._corners([b]) - foot) @ n).min())
                T2 = np.eye(4)
                T2[:3, 3] = -low * n
                b = b.moved(T2)
            solid, pts = [b], box_points(b)
        items[name] = {"pts": pts, "text": f"obj {name}", "foot": foot, "axis": d1, "kind": "object", "solid": solid, "_solid_of": pts}
        if o["role"] == "inside":
            items[name]["fixed"], items[name]["in_slot"] = True, o["in_slot"]
        else:
            items[name]["dims"] = (L, W, H)
    items["tray"] = {"pts": box(cal, origin, size[0], size[1], size[2], yaw, step=0.004)[0], "text": "tray", "foot": origin,
                     "kind": "tray", "solid": tray_solid}

    def estimate(svc_, arm, snap_id, head_mask, model, ignore=None):
        o_, y = origin, yaw
        if arm != ARM:
            P = cal.to_arm(ARM, arm, [origin, origin + xdir])
            x0, y0, n_ = dest_pose.axes(cal, arm, 0.0)
            v = np.asarray(P[1], float) - np.asarray(P[0], float)
            o_, y = np.asarray(P[0], float) - cal.height_of(arm, np.asarray(P[0], float)) * n_, float(np.arctan2(v @ y0, v @ x0))
        return {"origin": o_, "yaw": y, "source": "wrist", "iou": 1.0, "edge_px": 1.0, "warning": None}

    monkeypatch.setattr(dest_pose, "estimate", estimate)
    world = ReplayWorld(svc, monkeypatch, items)
    world.tray = tray_dest
    world.rims = {"tray": min(float(s_["rim_lo"]) for s_ in tray_dest["slots"])}
    for o in sc["objects"]:
        if o["role"] == "inside":
            world.inside[o["name"]] = "tray"
    return world, tray_dest


def make_plan(world, sc: dict, tray_dest: dict) -> dict:
    """场景 → plan（task_plan 的格式）。point 按合成的头部图像重算（含 head_shift）；height_cm 等取记录中 plan 的原值；
    任务开始时已在托盘里的物体带 inside，height_cm 为真实顶端高出该格沿口的范围 ± 1 cm（不高出时为 [0, 0]）。"""
    cal = world.cal
    _, _, n = basis(cal)
    px = lambda p: [float(x) for x in np.rint(cal.project_head(ARM, [p])[0])]  # noqa: E731
    mdl_h = dest_model.load(sc["tray"]["model"])["size"][2] / 1e3
    objects = [{"name": "tray", "text": "tray", "model": sc["tray"]["model"], "height_cm": [10, 13],
                "point": px(np.asarray(world.items["tray"]["foot"], float) + mdl_h * n)}]
    for o in sc["objects"]:
        name, it, H = o["name"], world.items[o["name"]], float(o["size"][2])
        ent = {"name": name, "text": it["text"]}
        if o["role"] == "inside":
            s_ = next(s for s in tray_dest["slots"] if s["id"] == o["in_slot"])
            P = sim_checks._corners(it["solid"])
            h = (P - cal.table_p[ARM]) @ n
            over = (float(h.max()) - float(s_["rim_h"])) * 100.0
            ent.update(inside="tray", height_cm=[0, 0] if over <= 0 else [round(max(over - 1.0, 0.0), 1), round(over + 1.0, 1)],
                       point=px(P[h >= h.max() - 1e-6].mean(axis=0)))
        else:
            ent.update({k: v for k, v in (o.get("plan") or {}).items()})
            ent.setdefault("height_cm", [round(max(H * 100 - 1, 0.5), 1), round(H * 100 + 1, 1)])
            ent["point"] = px(np.asarray(it["foot"], float) + world.head_shift.get(name, 0.0) + 0.5 * H * n)
        objects.append(ent)
    return {"objects": objects, "tasks": [dict(t) for t in sc["tasks"]]}


def expectations(sc: dict, res: dict) -> list:
    """expect 中“应当达到的结果”逐项的检查：completed（每件一项）、slot（指定了允许的格的物体）、total_time。"""
    out = []
    failed = {f["name"]: f for f in (res.get("failed") or [])}
    rel = {r["name"]: r for r in res.get("results", []) if r.get("released") and r.get("name")}
    for k in sc["expect"].get("completed", []):
        ok = k in (res.get("completed") or [])
        why = "已放入" if ok else ("没有放入：" + str((failed.get(k) or {}).get("error") or "没有失败记录（未执行或放入后的检查不通过）")[:400])
        out.append({"check": "completed", "object": k, "ok": ok, "detail": why})
    for k, allowed in (sc["expect"].get("slots") or {}).items():
        if k in rel:
            out.append({"check": "slot", "object": k, "ok": rel[k].get("slot_id") in allowed,
                        "detail": f"放进格 {rel[k].get('slot_id')}（应为 {allowed} 之一）"})
    if sc["expect"].get("max_seconds") is not None and res.get("seconds") is not None:
        out.append({"check": "total_time", "object": None, "ok": float(res["seconds"]) <= float(sc["expect"]["max_seconds"]),
                    "detail": f"整轮 {float(res['seconds']):.0f} s（上限 {float(sc['expect']['max_seconds']):.0f} s；实机 {(sc.get('source') or {}).get('seconds')} s）"})
    return out


def split_known(findings: list, known: list):
    """不通过的检查按 known_defects 分为（已知, 未知），并给出 known_defects 中已不再出现的条目。"""
    def match(f, d):
        return d["check"] == f["check"] and (d.get("object") in (None, f.get("object")))

    bad = [f for f in findings if not f["ok"]]
    kn = [(f, next(d for d in known if match(f, d))) for f in bad if any(match(f, d) for d in known)]
    unk = [f for f in bad if not any(match(f, d) for d in known)]
    stale = [d for d in known if not any(match(f, d) for f in bad)]
    return kn, unk, stale


@pytest.mark.replay
@pytest.mark.parametrize("path", replay_scene.scenes(), ids=lambda p: p.stem)
def test_replay(svc, monkeypatch, path):  # noqa: F811
    sc = replay_scene.load(path)
    world, tray_dest = build_world(svc, monkeypatch, sc)
    noise = sim_noise.recorded(sc)
    sim_noise.install(world, monkeypatch, noise)
    probe = sim_checks.Probe(world, monkeypatch)
    plan = make_plan(world, sc, tray_dest)
    print(f"场景 {sc['id']}：{sc.get('title')}\n当时的闭环估计误差（尺寸比例）：{ {k: v['dims_scale'] for k, v in noise.items()} }")
    res = svc.cmd_do(plan, execute=True)
    assert res.get("accepted"), f"plan 未被接受：{res.get('stage')} {res.get('errors')}"
    findings = expectations(sc, res) + sim_checks.run_all(world, probe, res)
    rel = {r["name"]: r.get("slot_id") for r in res.get("results", []) if r.get("released") and r.get("name")}
    print(f"结果：放入 {res.get('completed')}，各件的格 {rel}，耗时 {res.get('seconds')} s；实机：{(sc.get('actual') or {}).get('completed')}，"
          f"{(sc.get('source') or {}).get('seconds')} s")
    if res.get("error"):                                     # 任务中途停止（夹着物体的运动出错等）：其后的物体没有失败记录
        print(f"任务中止：{ {k: v for k, v in res['error'].items() if k in ('name', 'arm', 'error', 'holding', 'stage')} }")
    print(sim_checks.describe(findings))
    known, unknown, stale = split_known(findings, sc.get("known_defects") or [])
    for d in stale:
        print(f"known_defects 中的条目已不再出现，可从场景文件（真值文件）中删除：{d['check']}（{d.get('object')}）{d['reason']}")
    assert not unknown, "回放中出现 known_defects 以外的不通过项：\n" + sim_checks.describe(unknown)
    if known:
        pytest.xfail("；".join(f"{f['check']}（{f.get('object')}）：{d['reason']}" for f, d in known))


@pytest.mark.replay
def test_object_after_an_arm_switch_uses_the_plan_made_during_the_previous_carry(svc, monkeypatch):  # noqa: F811
    """PRE_SWITCH：下一件换由另一条臂抓取时，本件搬运期间同样预先规划（起点为该臂的 home，正在搬运的臂按其 home 参与避障检查）；换臂
    归位、重新拍摄后未完成的物体都没有变化才沿用。双臂场景 20261124_220418（左臂 3 件、右臂 3 件）：换臂之后的第一件有 pre_plan（switch
    为 True、起点 home）与可行的 pre_carry，接近路径沿用（plan_reused）；至少一件到位后复核通过（pre_carry_used，不通过的照常在预抓取位
    规划）；6 件全部放入，与不预先规划时相同。"""
    sc = replay_scene.load(replay_scene.REPLAY_DIR / "20261124_220418.json")
    world, tray_dest = build_world(svc, monkeypatch, sc)
    sim_noise.install(world, monkeypatch, sim_noise.recorded(sc))
    res = svc.cmd_do(make_plan(world, sc, tray_dest), execute=True)
    objs = svc.rec.run["objects"]
    switched = {k: o["events"] for k, o in objs.items() if any(e["kind"] == "pre_plan" and e.get("switch") for e in o["events"])}
    refresh = [e for o in [{"events": svc.rec.run["events"]}] + list(objs.values()) for e in o["events"]
               if e["kind"] == "refresh" and e["reason"] == "换臂"]
    print("顺序：", [(k, o["arm"]) for k, o in objs.items() if o["kind"] == "take"], "换臂时的重新拍摄：", refresh,
          "沿用换臂前预先规划的：", {k: [e["kind"] for e in v if e["kind"] in ("pre_plan", "pre_carry", "plan_reused", "pre_carry_used",
                                                                       "pre_carry_rejected", "plan_time")] for k, v in switched.items()},
          "完成：", res.get("completed"))
    assert res.get("accepted") and res["error"] is None, res.get("error")
    # 应当放入的物体扣除已知缺陷中登记为放不进的（known_defects 的 completed 项）；缺陷修复后它们放入也不影响本用例
    want = set(sc["expect"]["completed"]) - {d["object"] for d in sc.get("known_defects") or [] if d["check"] == "completed"}
    assert want <= set(res["completed"]), (res["completed"], res.get("failed"))
    assert refresh and all(not e["updated"] and not e["lost"] for e in refresh) and switched, (refresh, list(switched))
    for k, ev in switched.items():
        pp_ = next(e for e in ev if e["kind"] == "pre_plan")
        pc_ = [e for e in ev if e["kind"] == "pre_carry"]
        assert pp_["ok"] and pp_["start"] == "home", (k, pp_)
        if k.split("#")[0] not in want:                     # 已知放不进的物体：预先规划判为不可行是正确的预言，不要求 ok
            continue
        assert pc_ and pc_[0]["verdict"] == "ok" and any(e["kind"] == "plan_reused" for e in ev), (k, pc_, [e["kind"] for e in ev])
    assert any(any(e["kind"] == "pre_carry_used" for e in ev) for ev in switched.values()), {k: [e["kind"] for e in v] for k, v in switched.items()}


@pytest.mark.replay
@pytest.mark.parametrize("seed", [1, 2])
def test_tray_scene_with_sampled_perception_noise(svc, monkeypatch, seed):  # noqa: F811
    """已有的托盘场景（与 test_run.test_tray_objects_go_to_fitting_slots_and_are_lowered 相同的布局：两件 7 × 3 × 4 cm 的物体放进 tray7）
    的加噪版本：闭环估计的尺寸按实机量级随机偏离真值（sim_noise.sampled，固定种子）。两件都应放入，且通过 sim_checks 的全部检查
    （规划耗时、搬运关节变化、松开时的倾角、落进记录的格、登记高度、无碰撞）。"""
    from test_run import make_world

    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {}, tray=((-0.44, 0.22), 0.0))
    spec = sim_noise.sampled({k: {"size": world.items[k]["dims"]} for k in ("a", "b")}, seed)
    sim_noise.install(world, monkeypatch, spec)
    probe = sim_checks.Probe(world, monkeypatch)
    print(f"感知误差（种子 {seed}）：{ {k: v['dims_scale'] for k, v in spec.items()} }")
    res = svc.cmd_do({"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "tray"}, {"pick": "b", "place_in": "tray"}]},
                     execute=True)
    findings = sim_checks.run_all(world, probe, res)
    print(sim_checks.describe(findings))
    assert res.get("accepted") and res["error"] is None and sorted(res["completed"]) == ["a", "b"], (res.get("failed"), res.get("error"))
    sim_checks.assert_ok(findings)


def test_release_fall_extent_separates_long_and_small_objects():
    """sim_checks.release_fall_extent：长 14.5 cm 的薄物体在 15.9 × 4.9 cm 的格中心上方倾斜 40° 松开，倒平后一端越过格壁；
    7 × 3 × 4 cm 的小物体在 12.3 × 7.8 cm 的格中心上方倾斜 33° 松开，倒平后仍在开口内。不需要标定文件与机械臂。"""
    n = np.array([0.0, 0.0, 1.0])

    def tilted(L, W, H, deg):
        b = Box.on_table(np.zeros(3), np.array([1.0, 0.0, 0.0]), n, L, W, H)
        T = np.eye(4)
        T[:3, :3] = _rot(np.array([0.0, 1.0, 0.0]), np.radians(deg))
        T[:3, 3] = np.array([0.0, 0.0, 0.2]) - T[:3, :3] @ b.c
        return sim_checks._corners([b.moved(T)])

    long_slot = {"shape": "rect", "centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.159, "width": 0.049}
    wide_slot = {"shape": "rect", "centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.123, "width": 0.078}
    slim = sim_checks.release_fall_extent(tilted(0.145, 0.035, 0.013, 40.0), n)
    small = sim_checks.release_fall_extent(tilted(0.07, 0.03, 0.04, 33.0), n)
    assert not sim_checks._in_opening(long_slot, slim, n, sim_checks.SLOT_TOL).all()
    assert sim_checks._in_opening(wide_slot, small, n, sim_checks.SLOT_TOL).all()
    flat = sim_checks.release_fall_extent(tilted(0.145, 0.035, 0.013, 0.0), n)       # 不倾斜：占地即物体本身
    assert sim_checks._in_opening(long_slot, flat, n, sim_checks.SLOT_TOL).all()
