"""闭环接近与抓放（approach.run、pickplace.take）的离线测试：Mock 机械臂（逆解、碰撞模型与运动过程为真实计算），分割与跟踪的
结果按机械臂当前位姿渲染合成物体。覆盖离线仿真（scratch/sim_take.py）中由真值替代的部分：头部掩码 → 腕部跟踪初始化 →
逐帧估计 → 末段修正。夹取与碰撞由独立判定决定（test_judge：手指与物体侧面的接触、Mock 实际执行的运动与物体真实外形的碰撞），
运动过的场景结束时断言没有碰撞（assert_clean）。

    cd rb && CALIB=/tmp/calib_rb.json PYTHONPATH=../../robot_utils/src uv run --no-project --python 3.11 \
      --with numpy --with pyyaml --with opencv-python-headless --with pin --with scipy --with pytest python -m pytest test_approach.py -q
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

import dest as dst
import grasp_geom as gg
import hull as hl
import rb_server
from test_hull import basis, box, foot_point, render
from test_judge import Bodies, Box, Judge, box_from_points, translation

pytestmark = pytest.mark.scenario                         # 端到端场景：快速层（run_tests.sh fast）不运行

CALIB = os.environ.get("CALIB", "/tmp/calib_rb.json")
CONFIG = Path(__file__).resolve().parents[2] / "robot_utils/configs/nero_dual_4090_1.yaml"
ARM = "left"


@pytest.fixture
def svc(tmp_path):
    """与实机相同的 home 位姿与 TCP 修正值；机械臂为 Mock，逆解为 pinocchio_clik（不可达预筛选、解析初值、已标定模式下整臂与固定物的安全距离按 rb_server 的设置）。"""
    if not Path(CALIB).exists():
        pytest.skip(f"缺少标定文件 {CALIB}")
    from robot_utils import ArmSide, create_robot_from_dict
    from robot_utils.ik.pinocchio_clik import PinocchioCLIK

    tcp = Path(__file__).resolve().parent / "tcp_override.json"
    calib = gg.Calib(CALIB, json.loads(tcp.read_text()) if tcp.exists() else None)
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["settings"] = {"motion_timeout": 10.0, "home_rate_hz": 200.0, "home_step_rad_per_speed": 100.0,
                       "home_joints": raw["settings"]["home_joints"]}
    raw["preview"] = {"enabled": False}
    raw["cameras"] = {c: {"type": "mock", "width": 1280, "height": 960} for c in ("head", "left_wrist", "right_wrist")}
    # 整臂与固定物的安全距离按已标定模式覆盖（rb_server.collision_overrides）：实机以统一标定文件运行；Mock 的运动学与逆解相同，
    # 没有名义运动学误差，与已标定模式的前提一致（CALIB 为旧格式文件，不能据其 mode 判断）
    from robot_utils import collision as ru_collision
    raw["collision"].update(rb_server.collision_overrides(raw.get("collision"), True,
                                                          "line_obstacle_margin" in getattr(ru_collision, "_ROOT_KEYS", ())))
    for side in ("left", "right"):
        raw["arms"][side] = {"type": "mock", "ik": {"type": "pinocchio_clik", "table_z": float(calib.table_p[side][2]),
                                                    "table_margin": rb_server.TABLE_MARGIN}}
        if rb_server.IK_PREFILTER and rb_server.prefilter_supported():
            raw["arms"][side]["ik"]["prefilter"] = True
        if rb_server.IK_ANALYTIC_SEEDS and rb_server.analytic_seeds_supported():
            raw["arms"][side]["ik"].update(analytic_seeds=True, analytic_fallback=0)
    robot = create_robot_from_dict(raw)
    robot.connect()
    robot.reset()
    for side in ("left", "right"):
        backend = getattr(robot, f"{side}_arm").backend
        model = PinocchioCLIK(ArmSide(side), table_z=None)
        backend.read_pose = (lambda b=backend, m=model: (gg.T_to_pose(m.fk(b.read_joints()[0]).homogeneous), b._ts()))
    s = rb_server.Service(robot, calib, tmp_path, rb_server.Limits())
    s.gripper_health = lambda side: {"available": False, "ok": True, "faults": []}
    yield s
    robot.close()


def install(svc, pts, shift=None, lose_after=None, solid=None):  # noqa: F811
    """替换分割与跟踪：头部图像按物体渲染；腕部图像（跟踪初始化的候选、跟踪的每一帧）按 snap 时或当前的位姿渲染。
    shift：腕部看到的物体相对头部图像中位置的平移（头部与腕部之间的配准偏差；物体的真实位置以腕部所见为准）。lose_after：该帧数之后
    跟踪丢失。solid：物体的真实外形（test_judge.Box 列表，与 pts 同处；缺省由点云求出外形长方体）。夹取与碰撞的独立判定挂在
    svc.sim（test_judge.Bodies）上。"""
    cal = svc.calib
    svc.robot.left_arm.backend.max_joint_speed = 1.0                         # 运动持续数秒，途中可取得多帧
    moved = pts if shift is None else pts + shift
    if solid is None:
        solid = [box_from_points(pts, cal.table_n[ARM], cal.table_p[ARM], "obj")]
    if shift is not None:
        solid = [b.moved(translation(shift)) for b in solid]
    assert getattr(svc, "sim", None) is None, "install 每个测试只调用一次"
    svc.sim = Bodies(svc, ARM, {"obj": solid})
    blank = np.zeros((960, 1280), np.uint8)
    store, count = {}, {"n": 0}

    def inst(mask, prompt):
        return {"prompt": prompt, "score": 0.9, "area_px": int(mask.sum()), "mask": mask}

    def wrist_at(pose6):
        # 合成世界里夹爪不遮挡物体：返回完整的投影，夹爪区域由 run() 按两指间距的掩码（gripper_ignore）自行排除
        return render(hl.View.wrist(cal, ARM, pose6, blank), moved) > 0

    def segment(sid, cam, text=None, point=None):
        if cam == "head":
            m = render(hl.View.head(cal, ARM, blank), pts) > 0
        else:
            m = wrist_at(svc.snaps[sid]["poses"][ARM])
        return [inst(m, "text" if text else "point")] if m.any() else []

    def segment_each(sid, cam, points, text=None):
        m = wrist_at(svc.snaps[sid]["poses"][ARM])
        hit = [inst(m if m[int(v), int(u)] else np.zeros_like(m), "point") for u, v in points]
        return ([inst(m, "text")] if text and m.any() else []) + hit

    def frame(pose=None):
        m = wrist_at(svc.arm(ARM).get_pose() if pose is None else pose)
        count["n"] += 1
        if (lose_after is not None and count["n"] > lose_after) or m.sum() < 200:
            return [None]
        store[f"m{count['n']}"] = m
        return [f"m{count['n']}"]

    svc.segment, svc.segment_each = segment, segment_each
    def track_start(image, points, out_dir, n_frames=150):
        # 第 0 帧的掩码属于初始化所用的那张图像：按拍摄它时的位姿渲染（见 test_run.World.track_start）
        pose = next((sn["poses"][ARM] for sn in svc.snaps.values() if any(f.get("raw") == image for f in sn["files"].values())), None)
        return {"sid": "t", "index": 0, "masks": frame(pose), "seconds": 0.0}

    svc.track_start = track_start
    svc.track_step = lambda sid, image: {"index": count["n"], "masks": frame(), "seconds": 0.0}
    svc.track_stop = lambda sid: store.setdefault("stopped", True) and {"frames": count["n"]}
    svc.load_mask = lambda key: store[key]
    return store, count


def horiz(cal, v):
    n = cal.table_n[ARM]
    return float(np.linalg.norm(v - (v @ n) * n))


def assert_clean(svc, allow=()):  # noqa: F811
    """运动过的场景结束时：Mock 实际执行的全部运动中没有不允许的碰撞（test_judge.Judge）。"""
    j = svc.sim.judge
    bad = j.collisions(allow)
    print(f"碰撞判定：{j.samples} 个样本，检查耗时 {j.seconds:.1f} s；闭合判定 {[(g['name'], bool(g.get('grasped'))) for g in j.grasps]}")
    assert not bad, "合成世界的碰撞判定：" + "；".join(Judge.describe(e) for e in bad)


def test_plan_only_does_not_move(svc):  # noqa: F811
    cal = svc.calib
    foot = foot_point(cal, (-0.42, -0.05))
    install(svc, box(cal, foot, 0.07, 0.03, 0.04, 0.5)[0])
    sid = svc.cmd_snap()["snap_id"]
    q0 = svc.robot.left_arm.get_joints()
    r = svc.cmd_servo(ARM, sid, list(np.rint(cal.project_head(ARM, [foot])[0])), height_cm=[3, 5])
    assert not r["executed"] and r["mode"] == "top" and r["plan"]["segments"]
    assert all(s["ok"] for s in r["plan"]["segments"])
    assert np.allclose(svc.robot.left_arm.get_joints(), q0)
    assert_clean(svc)


@pytest.mark.parametrize("shift_cm", [0.0, 2.0])
def test_approach_reaches_pregrasp_above_the_object(svc, shift_cm):  # noqa: F811
    """到位后 TCP 在物体中心正上方、高于物体；开合方向垂直于长边。
    shift_cm = 2：腕部看到的物体比头部给出的位置偏 2 cm（配准偏差），由跟踪初始化的配准平移与途中的修正吸收。"""
    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.05))
    pts, d1 = box(cal, foot, 0.07, 0.03, 0.04, 0.5)
    shift = shift_cm / 100.0 * e2
    store, count = install(svc, pts, shift if shift_cm else None)
    sid = svc.cmd_snap()["snap_id"]
    r = svc.cmd_servo(ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.02 * n])[0])), height_cm=[3, 5], execute=True)
    true = foot + shift
    assert r["executed"] and store.get("stopped")
    assert r["aligned"] and r["final_rect"] is not None                      # 末段修正确实执行（跟踪会话用完后须能重启，见 restart_tracking）
    assert r["frames"] > 100                                                 # 超过一个跟踪会话的帧数上限（TRACK_FRAMES = 80）
    assert horiz(cal, np.asarray(r["centre_final"]) - true) < 0.004, horiz(cal, np.asarray(r["centre_final"]) - true)
    assert horiz(cal, np.asarray(r["tcp_after"]) - true) < 0.005, horiz(cal, np.asarray(r["tcp_after"]) - true)
    assert r["tcp_height"] >= 0.04 + 0.02                                    # 高于物体顶面
    cdir = np.asarray(r["R"])[:, 2]
    assert abs(float(cdir @ d1)) < 0.2                                       # 开合方向垂直于长边
    assert r["frames_tracked"] >= 5
    if shift_cm:
        assert abs(r["coarse_to_final_mm"] - 20.0) < 8.0
    assert_clean(svc)


def test_tracking_lost_stops_without_grasping(svc):  # noqa: F811
    """跟踪初始化一直得不到与头部预测相符的目标（腕部看不到物体）：到位后 INIT_TIMEOUT 内停止并报告，跟踪会话不残留。"""
    import approach as ap

    cal = svc.calib
    foot = foot_point(cal, (-0.42, -0.05))
    install(svc, box(cal, foot, 0.07, 0.03, 0.04, 0.5)[0])
    head = svc.segment
    svc.segment = lambda sid, cam, text=None, point=None: head(sid, cam, text, point) if cam == "head" else []
    svc.segment_each = lambda sid, cam, points, text=None: [{"prompt": "point", "score": 0.0, "area_px": 0, "mask": None} for _ in points]
    sid = svc.cmd_snap()["snap_id"]
    old, ap.INIT_TIMEOUT = ap.INIT_TIMEOUT, 1.0
    try:
        with pytest.raises(RuntimeError, match="没有完成跟踪初始化"):
            svc.cmd_servo(ARM, sid, list(np.rint(cal.project_head(ARM, [foot])[0])), height_cm=[3, 5], execute=True)
    finally:
        ap.INIT_TIMEOUT = old
    assert_clean(svc)


@pytest.mark.parametrize("off_mm", [7.0, 4.5])
def test_a_stalled_arm_resends_the_goal_then_accepts_or_stops(svc, monkeypatch, caplog, off_mm):  # noqa: F811
    """机械臂已静止、但距当前运动目标仍超过 ARRIVE_TOL（2026-11-23 香蕉：最新的目标没有被执行，停在 7 mm 外，等到 30 s 超时）：
    STALL_LOG_S 后记录 goal_not_reached（距离、关节角与下发目标之差，并写入 server.log）、重新下发当前目标；重发后仍未到位时，
    偏差不超过 RETARGET（6 mm）按到位处理（arrive_accepted）、接近照常完成，超过时立即停止并写明距离，不等到 TIMEOUT。
    复现方式：位姿读数整体偏移 off_mm，机械臂到达下发的目标后在读数上始终差 off_mm。"""
    import logging

    import approach as ap
    import target as tg

    cal = svc.calib
    n = cal.table_n[ARM]
    foot = foot_point(cal, (-0.42, -0.02))
    install(svc, box(cal, foot, 0.06, 0.05, 0.05, 0.5)[0])
    svc.rec = _Rec()
    sid = svc.cmd_snap()["snap_id"]
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.02 * n])[0])), [4, 6])
    latest = ap.PoseSampler.latest
    off = np.array([off_mm / 1e3, 0, 0, 0, 0, 0])
    monkeypatch.setattr(ap.PoseSampler, "latest", lambda self: np.asarray(latest(self), float) + off)
    with caplog.at_level(logging.INFO, logger="approach"):
        if off_mm > ap.RETARGET * 1e3:
            t0 = time.time()
            with pytest.raises(RuntimeError, match=rf"重新下发后仍距运动目标 {int(off_mm)}\.\d mm"):
                ap.run(svc, ARM, t, execute=True, obstacles=[])
            assert time.time() - t0 < ap.TIMEOUT                              # 不等到 30 s 超时
        else:
            r = ap.run(svc, ARM, t, execute=True, obstacles=[])
            assert r["executed"]
            assert [kw for k, kw in svc.rec.events if k == "arrive_accepted"]
    kinds = [k for k, _ in svc.rec.events]
    ev = [kw for k, kw in svc.rec.events if k == "goal_not_reached"]
    assert ev and abs(ev[0]["dist_mm"] - off_mm) < 0.5 and ev[0]["dq_sent_max_deg"] is not None and ev[0]["dq_sent_max_deg"] < 0.5
    assert "resend" in kinds and kinds.index("goal_not_reached") < kinds.index("resend")
    assert any("已静止" in m and "距当前运动目标" in m for m in caplog.messages)
    assert_clean(svc)


def test_side_approach_tries_other_azimuths_when_the_path_is_rejected(svc, monkeypatch):  # noqa: F811
    """侧向抓取：plan_side 给出的姿态（每个倾角下手腕变化最小的方位）路径检查不通过时，改试其余倾角 / 方位（SIDE_RETRY），不因一个姿态
    不通过就放弃侧抓（2026-11-23 水瓶：选出的方位从 home 过去要大幅翻转、扫过桌面，用户拖动示教的侧抓从桌面外侧接近可行）。
    复现方式：第一次经过后退点的路径检查判为不通过。"""
    import poses as ps

    cal = svc.calib
    n = cal.table_n[ARM]
    p = foot_point(cal, (-0.46, -0.08))
    r = {"centre": p + 0.0885 * n, "axis": np.array([1.0, 0, 0]), "length": 0.065, "width": 0.065, "height": 0.177, "height_top": 0.177,
         "height_upper": 0.19, "vlm": (0.16, 0.19), "round": True}
    orig, first = ps.check_chain, {}

    def chain(svc_, arm, seq, *a, **k):
        if any(x[0] == "后退点" for x in seq) and not first:
            first["R"] = np.asarray(seq[-1][1], float)
            return {"err": "后退点 → 预抓取位：测试中判为不通过", "qs": [], "segs": [], "cost": 0.0, "fail_at": 0}
        return orig(svc_, arm, seq, *a, **k)

    monkeypatch.setattr(ps, "check_chain", chain)
    pg, why = ps.plan_approach(svc, ARM, p, r, [], "side")
    assert first and pg is not None and pg["mode"] == "side", why
    assert not np.allclose(cal.flange_for_R(ARM, pg["grasp_tcp"], pg["R"]), first["R"], atol=1e-6)   # 换了倾角 / 方位


def test_approach_rejects_a_first_leg_whose_direct_path_is_too_close_to_the_fixtures(svc, monkeypatch):  # noqa: F811
    """接近路径的第一段（当前位置 → 后退点 / 过渡点 / 预抓取位）按 robot_utils 检查直接路径与立柱 / 相机外壳 / 另一臂的安全距离
    （check_chain 的 direct_first），不满足时换姿态，不把它留给执行时的随机绕行规划（2026-11-24 实机：侧抓方位 +45° 的后退点，从 home
    出发途中距头部相机 33 mm，绕行规划无结果，未下发）。复现方式：第一次带 path 的逆解抛出 CollisionError。"""
    import poses as ps

    cal = svc.calib
    n = cal.table_n[ARM]
    p = foot_point(cal, (-0.46, -0.08))
    r = {"centre": p + 0.0885 * n, "axis": np.array([1.0, 0, 0]), "length": 0.065, "width": 0.065, "height": 0.177, "height_top": 0.177,
         "height_upper": 0.19, "vlm": (0.16, 0.19), "round": True}

    class CollisionError(RuntimeError):
        pass

    orig, first = svc.plan, {}

    def plan(side, pose6, seed=None, restarts=None, salt=None, path=False):
        if path and not first:
            first["pose"] = np.asarray(pose6, float)
            raise CollisionError("left 臂路径上距 head_camera 33 mm，小于 40 mm（测试）")
        return orig(side, pose6, seed=seed, restarts=restarts, salt=salt, path=path)

    monkeypatch.setattr(svc, "plan", plan)
    pg, why = ps.plan_approach(svc, ARM, p, r, [], "side")
    assert first and pg is not None and pg["mode"] == "side", why
    assert not np.allclose(pg["hi"]["pose"], first["pose"], atol=1e-6)       # 换了倾角 / 方位


def test_side_approach_avoids_an_azimuth_whose_pregrasp_is_next_to_an_object(svc):  # noqa: F811
    """侧向抓取：首选方位的预抓取位旁有已登记物体时，改用其余方位（plan_side 的 obstacles），不整体放弃侧抓
    （2026-11-23 前按选出的方位判断，不满足即放弃：离线两件相邻物体挡住 ±45° 时 144 个格点全部不通过）。"""
    import poses as ps

    cal = svc.calib
    n = cal.table_n[ARM]
    p = foot_point(cal, (-0.58, -0.08))                     # 离线：倾角 90° 方位 −45° 与倾角 60° 方位 +45° 都可行（第一段直接路径满足安全距离）
    r = {"centre": p + 0.0885 * n, "axis": np.array([1.0, 0, 0]), "length": 0.065, "width": 0.065, "height": 0.177, "height_top": 0.177,
         "height_upper": 0.19, "vlm": (0.16, 0.19), "round": True}
    pg0, why0 = ps.plan_approach(svc, ARM, p, r, [], "side")
    assert pg0 is not None and pg0["mode"] == "side", why0
    t0 = np.asarray(pg0["tcp"], float)
    ax = np.array([1.0, 0, 0]) - n[0] * n
    nb = {"name": "nb", "foot": t0 - cal.height_of(ARM, t0) * n, "axis": ax / np.linalg.norm(ax), "length": 0.03, "width": 0.03,
          "h_up": 0.03}                                     # 矮物体：只占住首选方位的预抓取位，不触发“路径上有较高的物体”
    pg, why = ps.plan_approach(svc, ARM, p, r, [nb], "side")
    assert pg is not None and pg["mode"] == "side", why
    assert (pg["tilt"], pg["az"]) != (pg0["tilt"], pg0["az"])
    assert ps.obs_dist(nb, pg["tcp"], n) >= ps.SIDE_PG_CLEAR


def _arc_tube(cal, foot, chord, sag, sec, yaw, step=0.0015):
    """平放在桌面上的弯曲长物体（香蕉的近似）：中心线为水平圆弧（弦长 chord、矢高 sag），截面 sec × sec 的方形。返回 (体积采样点, 弦方向)。"""
    e1, e2, n = basis(cal)
    d1 = np.cos(yaw) * e1 + np.sin(yaw) * e2
    d2 = np.cross(n, d1)
    rc = (chord ** 2 / 4 + sag ** 2) / (2 * sag)
    half = np.arcsin(chord / 2 / rc)
    centre = foot - rc * d2                                 # 弧的中点在 foot（弦的中点在弧内侧的空白处，偏 sag）
    pts = []
    for ang in np.arange(-half, half + 1e-9, step / rc):
        u = np.sin(ang) * d1 + np.cos(ang) * d2              # 圆心指向中心线上该点的方向
        for r_ in np.arange(rc - sec / 2, rc + sec / 2 + 1e-9, step):
            for h in np.arange(0.0, sec + 1e-9, step):
                pts.append(centre + r_ * u + h * n)
    return np.array(pts), d1


def test_curved_long_object_is_gripped_by_its_local_section(svc):  # noqa: F811
    """弯曲的长物体（中心线为圆弧，弦长 20 cm、矢高 3 cm、截面 3.5 cm）：多视角长方体估计按两端连线取长边、宽度被弧撑大；预抓取位上物体
    一端出画面，整个外轮廓被判为截断。夹持宽度按抓取点处的截面（末段局部测宽，或接近途中两侧边缘可见的测宽：F2 / F3），不退回长方体在
    开合方向上的投影（2026-11-23 香蕉：20 × 8.3 cm 斜 25° 投影为 10.4 cm，判为放不进夹爪）。"""
    import approach as ap
    import pickplace as pp
    import target as tg

    cal = svc.calib
    n = cal.table_n[ARM]
    foot = foot_point(cal, (-0.42, -0.02))
    pts, d1 = _arc_tube(cal, foot, 0.20, 0.03, 0.035, 0.9)
    install(svc, pts)
    svc.rec = _Rec()
    sid = svc.cmd_snap()["snap_id"]
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.02 * n])[0])), [3, 5])
    r = ap.run(svc, ARM, t, execute=True, obstacles=[])
    assert r["final_rect"] is not None or r["site_meas"] is not None
    gp = pp.grasp_params(svc, ARM, r)
    ev = [kw for k, kw in svc.rec.events if k == "grip_width"][-1]
    assert "长方体" not in ev["src"], ev
    assert 0.03 <= gp["w_flush"] <= 0.045 and gp["w"] <= 0.065, (gp["w"], gp["w_flush"], ev)   # 截面 3.5 cm；改动前按长方体投影为 5.0 cm
    assert_clean(svc)


def test_take_grasps_and_releases_above_the_container(svc):  # noqa: F811
    """接近 → 下探 → 夹紧 → 抬起 → 移到容器上方释放：释放时 TCP 在容器落点正上方，物体底部高出容器高度上界 CARRY_CLEAR。"""
    import poses as ps

    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.05))
    install(svc, box(cal, foot, 0.07, 0.03, 0.07, 0.5)[0])                  # 夹爪被物体挡住的开度由独立判定给出（svc.sim）
    bc = foot_point(cal, (-0.39, 0.17))
    container = {"centre": bc, "length": 0.28, "width": 0.18, "axis": e1, "height_upper": 0.135}
    svc.path_obstacles = [{"name": "box", "foot": bc, "axis": e1, "length": 0.28, "width": 0.18, "h_up": 0.135}]
    sid = svc.cmd_snap()["snap_id"]
    r = svc.cmd_take(ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.035 * n])[0])), container, height_cm=[6, 8])
    assert r["grasped"] and r["released"], r
    tcp = cal.tcp_of(ARM, svc.arm(ARM).get_pose())
    assert horiz(cal, tcp - bc) < 0.01
    assert abs(cal.height_of(ARM, tcp) - (0.135 + ps.CARRY_CLEAR + r["grasp_height"])) < 0.01
    assert svc.robot.left_arm.get_joints()[7] > 0.5                          # 夹爪已张开
    assert_clean(svc)


def test_plan_next_from_a_given_start_equals_planning_there(svc):  # noqa: F811
    """预先规划（pickplace.plan_next）以 q0 为起点的结果，与机械臂实际位于 q0 时的规划相同（规划过程不再读取当前状态）；
    approach.run(pre=...) 只在当前关节角与 q0 相符时沿用，否则重新规划。"""
    import time

    import approach as ap
    import pickplace as pp
    import poses as ps
    import target as tg

    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.05))
    install(svc, box(cal, foot, 0.07, 0.03, 0.04, 0.5)[0])
    sid = svc.cmd_snap()["snap_id"]
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot])[0])), [3, 5])
    a = svc.arm(ARM)
    q_home = np.asarray(a.get_joints(), float)[:7]
    bc = foot_point(cal, (-0.39, 0.17))                      # 上一件的释放位：容器上方 20 cm
    q_rel = None
    for tilt in (0.0, 15.0, -15.0, 30.0):                   # 起点只需是容器上方一个可达的构型：夹爪严格竖直的姿态在这里只在关节限位上有解，
        R = cal.approach_R(ARM, bc + 0.24 * n, 0.0, float(np.radians(tilt)), about_c=True)     # 逆解留限位边距时不可达，依次改试倾斜的姿态
        try:
            q_rel = np.asarray(svc.plan(ARM, cal.flange_for_R(ARM, bc + 0.20 * n, R))["q_to"], float)
            break
        except Exception:  # noqa: BLE001
            continue
    assert q_rel is not None

    def put(q):
        a.backend._q, a.backend._q_target = np.asarray(q, float).copy(), np.asarray(q, float).copy()
        time.sleep(0.05)

    put(q_rel)
    w = svc._width(ARM)
    there = ps.plan_approach(svc, ARM, t["foot"], tg.coarse_estimate(t), [], "auto")[0]
    put(q_home)
    pre = pp.plan_next(svc, ARM, t, [], "auto", {}, [("释放位", q_rel, w)])
    assert there is not None and pre["pg"] is not None and pre["start"] == "释放位"
    assert (pre["pg"]["mode"], pre["pg"]["tilt"]) == (there["mode"], there["tilt"])
    assert abs(pre["pg"]["psi"] - there["psi"]) < 1e-9 and np.allclose(pre["pg"]["pose"], there["pose"], atol=1e-9)

    events = []

    class Rec:
        def event(self, kind, **kw):
            events.append(kind)

        def __getattr__(self, name):
            return lambda *a_, **k_: None

    svc.rec = Rec()
    pre_home = pp.plan_next(svc, ARM, t, [], "auto", {}, [("释放位", q_rel + 0.3, w), ("home", q_home, svc._width(ARM))])
    assert pre_home["pg"] is None or pre_home["start"] in ("释放位", "home")
    pre_home = pp.plan_next(svc, ARM, t, [], "auto", {}, [("home", q_home, svc._width(ARM))])
    r = ap.run(svc, ARM, t, execute=False, pre=pre_home)                    # 机械臂在 home：沿用
    assert events[-1] == "plan_reused" and r["plan"]["tilt"] == pre_home["pg"]["tilt"]
    ap.run(svc, ARM, t, execute=False, pre=pre)                               # 起点为释放位而机械臂在 home：重新规划
    assert events[-1] == "plan_not_reused"
    assert_clean(svc)


SHAFT_W = 0.008                    # 合成螺丝刀的杆宽 m：足够被分割出来（真实的杆约 3 mm，实机 SAM 掩码包含它，多视角估计的长度为整体的 12.5 cm）


def _screwdriver(cal, foot, yaw, handle_sign=1.0):
    """柄粗杆细的物体：柄 5.5 × 1.8 × 2 cm、杆 7 × 0.8 × 0.8 cm，沿长边首尾相接，整体长 12.5 cm。柄的中点距整体中点 3.5 cm
    （handle_sign 给出柄在长边方向上的哪一侧）。返回 (整体点, 柄的点, 长边方向, 柄中点的垂足, 真实外形（柄、杆两段长方体）)。"""
    e1, e2, n = basis(cal)
    d1 = np.cos(yaw) * e1 + np.sin(yaw) * e2
    hc = foot + handle_sign * 0.035 * d1
    sc = foot - handle_sign * 0.0275 * d1
    handle = box(cal, hc, 0.055, 0.018, 0.02, yaw)[0]
    shaft = box(cal, sc, 0.07, SHAFT_W, SHAFT_W, yaw)[0]
    solid = [Box.on_table(hc, d1, n, 0.055, 0.018, 0.02), Box.on_table(sc, d1, n, 0.07, SHAFT_W, SHAFT_W)]
    return np.vstack([handle, shaft]), handle, d1, hc, solid


class _Rec:
    def __init__(self):
        self.events = []

    def event(self, kind, **kw):
        self.events.append((kind, kw))

    def t_obj(self, *a):
        return 0.0

    def __getattr__(self, name):
        return lambda *a, **k: None


def _approach_screwdriver(svc, yaw, handle_sign, part=False, palm_occludes=False, monkeypatch=None):
    """palm_occludes：TCP 低于 7.5 cm（到位以后）时所有帧的掩码外轮廓都判为紧贴夹爪遮挡（outline_flags 全部为截断，occluded_fraction = 1；
    抓取点处的局部判据 site_edges 同样不通过），复现 2026-11-17 螺丝刀第一次没夹到的情况：到位后柄在夹爪本体下方，每一帧都因“截断”
    被丢弃，末段修正没有可用的帧。"""
    import approach as ap
    import target as tg

    cal = svc.calib
    n = cal.table_n[ARM]
    foot = foot_point(cal, (-0.42, -0.02))
    pts, handle, d1, hc, solid = _screwdriver(cal, foot, yaw, handle_sign)
    install(svc, pts, solid=solid)
    svc.rec = _Rec()
    if palm_occludes:
        orig = hl.View.outline_flags

        def flags(self, max_pts=240, margin_px=3):
            out, bad = orig(self, max_pts, margin_px)
            tcp = cal.tcp_of(ARM, np.asarray(svc.arm(ARM).get_pose(), float))
            return (out, np.ones_like(bad)) if float(cal.height_of(ARM, tcp)) < 0.075 else (out, bad)

        monkeypatch.setattr(hl.View, "outline_flags", flags)
    sid = svc.cmd_snap()["snap_id"]
    blank = np.zeros((960, 1280), np.uint8)
    pm = (render(hl.View.head(cal, ARM, blank), handle) > 0) if part else None
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.01 * n])[0])), [1.5, 3], part_mask=pm, part_name="handle")
    r = ap.run(svc, ARM, t, execute=True, obstacles=[])
    return r, t, svc.rec.events, foot, hc, d1


@pytest.mark.parametrize("palm_occludes", [False, True])
@pytest.mark.parametrize("handle_sign", [1.0, -1.0])
@pytest.mark.parametrize("part", [False, True])
def test_grasp_site_is_the_middle_of_the_thick_end(svc, part, handle_sign, palm_occludes, monkeypatch):  # noqa: F811
    """柄粗杆细的物体：夹点在柄的中段，而不是整体中点（杆上，两指夹不出夹持力；2026-11-17 螺丝刀第一次没夹到）。
    part=False：只靠各帧占地区域的最厚处（approach.frame_site）；part=True：模型指定了抓取部位，头部图像中的部位掩码给出初值与选点范围。
    palm_occludes=True：到位以后没有可用的帧（末段修正不执行），夹点取决于到位之前的帧。"""
    cal = svc.calib
    r, t, events, foot, hc, d1 = _approach_screwdriver(svc, 0.5, handle_sign, part, palm_occludes, monkeypatch)
    if part:
        assert t["part"] is not None and abs(abs(t["part"]["off"]) - 0.035) < 0.012, t["part"]      # 头部图像给出的部位偏移约 3.5 cm
    if palm_occludes:
        assert r["final_corrections"] == 0 and not r["aligned"]                                      # 复现：末段修正没有执行
    c = np.asarray(r["centre_final"], float)
    err_handle = horiz(cal, c - hc)
    along = float((c - foot) @ d1)
    info = [(k, (kw.get("off_mm"), kw.get("length_mm"), kw.get("width_mm")) if k == "site" else kw.get("err_mm") or np.round(np.asarray(kw.get("tcp", [0, 0]))[:2], 3).tolist())
            for k, kw in events if k in ("site", "final_check", "final_shift", "retarget")]
    assert err_handle < 0.012, (err_handle, along, info)                                              # 夹点在柄的中段（柄半长 2.75 cm）
    assert along * handle_sign > 0.02, along                                                         # 且明显偏离整体中点
    assert r["site"] is not None and r["site"]["src"] == ("part" if part else "profile")
    assert_clean(svc)


def test_compact_object_keeps_its_centre_as_the_grasp_site(svc):  # noqa: F811
    """紧凑物体（长宽接近）：不做偏移，行为与此前相同。"""
    import approach as ap
    import target as tg

    cal = svc.calib
    n = cal.table_n[ARM]
    foot = foot_point(cal, (-0.42, -0.02))
    install(svc, box(cal, foot, 0.06, 0.05, 0.05, 0.5)[0])
    svc.rec = _Rec()
    sid = svc.cmd_snap()["snap_id"]
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.02 * n])[0])), [4, 6])
    r = ap.run(svc, ARM, t, execute=True, obstacles=[])
    assert r["site"] is None
    assert horiz(cal, np.asarray(r["centre_final"]) - foot) < 0.012
    assert_clean(svc)


@pytest.mark.parametrize("why", ["path_rejected", "no_pose"])
def test_slender_object_is_not_grasped_along_its_long_side(svc, why, monkeypatch):  # noqa: F811
    """头部估计的长边方向错了 90°，接近时夹爪沿真实的长边张开：末段检查判定须旋转。旋转没有执行成功时不下探，抛出 PlanError，
    机械臂停在预抓取位（2026-11-17 螺丝刀：旋转的绕行路径被拒绝后照原姿态下探，两指夹在柄的两端）。
    path_rejected：在预抓取位原地旋转 90° 的关节插补路径低处偏离直线、被路径检查拒绝（与实机相同）；no_pose：求不出旋转后的姿态。"""
    import approach as ap
    import poses as ps
    import target as tg

    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.02))
    pts, d1 = box(cal, foot, 0.10, 0.015, 0.02, 0.5)
    install(svc, pts)
    svc.rec = _Rec()
    sid = svc.cmd_snap()["snap_id"]
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.01 * n])[0])), [1.5, 3])
    t["fp"] = dict(t["fp"], axis=np.cross(n, d1), length=0.03, width=0.025)       # 头部估计的长边方向错了 90°
    if why == "no_pose":
        monkeypatch.setattr(ap, "plan_pregrasp", lambda *a, **k: None)
    # 只检查到位之后的末段检查：关掉接近途中的转向（turn_to_long_axis，由 test_approach_turns_to_the_long_axis_once_the_estimate_is_elongated
    # 覆盖；它在途中转向成功时，到位后不再需要旋转）
    monkeypatch.setattr(ap, "TURN_MAX", 0)
    if why == "path_rejected":
        # 原地旋转 90° 的路径是否被拒绝取决于逆解给出的构型（旧版逆解下低处偏离直线而被拒绝；逆解沿自运动远离限位之后该路径通过，旋转
        # 成功）。本例检查的是“旋转没有执行成功时不下探”，直接让原地旋转（TCP 位移不超过 3 cm、姿态转过 45° 以上）的路径检查不通过
        move0 = ap.checked_move

        def checked_move(svc_, arm, pose, *a, **k):
            T0, T1 = gg.pose_to_T(np.asarray(svc_.arm(arm).get_pose(), float)), gg.pose_to_T(np.asarray(pose, float))
            ang = np.arccos(np.clip(0.5 * (np.trace(T0[:3, :3].T @ T1[:3, :3]) - 1.0), -1.0, 1.0))
            if np.linalg.norm(cal.tcp_of(arm, pose) - cal.tcp_of(arm, np.asarray(svc_.arm(arm).get_pose(), float))) < 0.03 and ang > np.radians(45.0):
                raise ap.PathError("原地旋转的路径检查不通过（测试设定）；未下发")
            return move0(svc_, arm, pose, *a, **k)

        monkeypatch.setattr(ap, "checked_move", checked_move)
    with pytest.raises(ps.PlanError, match="需要旋转夹爪"):
        ap.run(svc, ARM, t, execute=True, obstacles=[])
    kinds = [k for k, _ in svc.rec.events]
    assert "final_rotate_required" in kinds and ("final_rotate_rejected" in kinds) == (why == "path_rejected")
    tcp = cal.tcp_of(ARM, np.asarray(svc.arm(ARM).get_pose(), float))
    assert cal.height_of(ARM, tcp) > 0.04                                        # 没有下探：停在预抓取位
    assert_clean(svc)


def test_tight_but_fitting_object_is_not_blocked_when_rotation_fails(svc, monkeypatch):  # noqa: F811
    """跨度放得进夹爪、只是两侧余量不足（2026-11-17 橘子 8.4 cm，量程 10 cm）：末段检查希望旋转，旋转求不出姿态时照原姿态继续，
    不抛出“需要旋转夹爪”的 PlanError（必须旋转只限于跨度超过量程、或细长物体沿长边）。"""
    import approach as ap
    import target as tg

    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.02))
    pts, d1 = box(cal, foot, 0.084, 0.078, 0.06, 0.3)
    install(svc, pts)
    svc.rec = _Rec()
    sid = svc.cmd_snap()["snap_id"]
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.03 * n])[0])), [5, 8])
    monkeypatch.setattr(ap, "plan_pregrasp", lambda *a, **k: None)
    r = ap.run(svc, ARM, t, execute=True, obstacles=[])
    kinds = [k for k, _ in svc.rec.events]
    assert "final_rotate_required" not in kinds and r.get("executed", True)
    assert_clean(svc)


def test_final_region_contradicting_an_elongated_head_footprint_does_not_turn_the_gripper(svc, monkeypatch):  # noqa: F811
    """闭环估计不可信、头部占地细长（16.1 × 6.2 × 3.3 cm 的眼镜盒，规划的开合方向垂直于头部长边）时，腕部区域的局部长边被替换为转过
    80° 的结果（区域混入相邻物体或背景：开合方向与其局部长边只差约 10°，跨度超过夹爪量程）。改前末段检查按它要求旋转夹爪：旋转成功则
    开合方向转到真实长边附近，旋转不通过则抛出“需要旋转夹爪”的 PlanError、不下探（2026-12-01 实机灰色眼镜盒：13:51 旋转后开合方向与
    真实长边只差 34°，测宽 9.8 cm 放不进夹爪；14:09 第 3 次旋转不通过）。改后与头部占地长边矛盾的帧不采用（target.head_axis）：
    不旋转、不抛出，开合方向保持垂直于真实长边，没有末段测宽（夹持宽度由 pickplace.grasp_params 按头部占地计算）。"""
    import approach as ap
    import target as tg

    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.02))
    pts, d1 = box(cal, foot, 0.161, 0.062, 0.033, 0.5)
    install(svc, pts)
    svc.rec = _Rec()

    class Untrusted(ap.CuboidEstimator):                       # 实机 9 次尝试的闭环估计都不可信（视线夹角不足、没有俯视精修）
        def result(self, p=None):
            return dict(super().result(p), refined=False)

    monkeypatch.setattr(ap, "CuboidEstimator", Untrusted)
    monkeypatch.setattr(ap, "SPREAD_MIN", 1e9)
    gs0 = tg.grasp_site

    def turned(*a, **k):                                       # 区域的局部长边转过 80°（(e1, e2) 分量，绕桌面法向）
        s = gs0(*a, **k)
        c_, s_ = np.cos(np.radians(80.0)), np.sin(np.radians(80.0))
        ax = np.asarray(s["axis"], float)
        return dict(s, axis=np.array([c_ * ax[0] - s_ * ax[1], s_ * ax[0] + c_ * ax[1]]))

    monkeypatch.setattr(ap, "grasp_site", turned)
    sid = svc.cmd_snap()["snap_id"]
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.015 * n])[0])), [3, 5])
    L_h, W_h = sorted((t["fp"]["length"], t["fp"]["width"]), reverse=True)
    assert L_h >= tg.HEAD_AXIS_RATIO * W_h, t["fp"]
    r = ap.run(svc, ARM, t, execute=True, obstacles=[])
    kinds = [k for k, _ in svc.rec.events]
    exp = [kw for k, kw in svc.rec.events if k == "final_wait_expired"]
    print("事件：", kinds, "末段：", exp)
    assert "final_rotate" not in kinds and "final_rotate_required" not in kinds, kinds
    assert exp and exp[-1]["rejected"].get("final_head_axis", 0) > 0, exp
    assert abs(float(np.asarray(r["R"])[:, 2] @ d1)) < 0.3                       # 开合方向垂直于真实长边
    assert r["final_rect"] is None and not r["trusted"]
    assert_clean(svc)



def test_empty_pinch_goes_deeper_and_retries(svc, monkeypatch):  # noqa: F811
    """捏取空夹（两指之间没有东西：指尖停在捏取点处的表面上方）时原地张开、再下探 PINCH_STEP、重新闭合；夹到后照常搬运。
    2026-11-17 娃娃仰躺：捏取高度按整件的最高点（翘起的四肢与耳朵）计算，两次在脸部上方闭合到 0 mm。第一次的高度不变。"""
    import pickplace as pp

    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.05))
    install(svc, box(cal, foot, 0.07, 0.03, 0.07, 0.5)[0])
    calls = []

    def close_stub(svc_, arm, close_w, force_n=None):
        calls.append(cal.height_of(arm, cal.tcp_of(arm, svc_.arm(arm).get_pose())))
        ok = len(calls) >= 2                                                   # 第一次空夹，第二次夹到
        return {"width": 0.004 if ok else 0.0002, "force": 1.5 if ok else 0.05, "grasped": ok, "seconds": 0.1}
    monkeypatch.setattr(pp, "close_and_check", close_stub)
    width0 = svc._width
    svc._width = lambda arm: max(width0(arm), 0.004)
    bc = foot_point(cal, (-0.39, 0.17))
    container = {"centre": bc, "length": 0.28, "width": 0.18, "axis": e1, "height_upper": 0.135}
    svc.path_obstacles = [{"name": "box", "foot": bc, "axis": e1, "length": 0.28, "width": 0.18, "h_up": 0.135}]
    svc.rec = _Rec()
    sid = svc.cmd_snap()["snap_id"]
    t = pp.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.035 * n])[0])), [6, 8])
    out = pp.take(svc, ARM, t, dst.container("box", container), 0, [], None, "pinch", {"soft": True})
    assert out["grasped"] and len(calls) == 2
    assert abs((calls[0] - calls[1]) - pp.PINCH_STEP) < 0.004, calls
    assert abs(out["grasp_height"] - (calls[0] - pp.PINCH_STEP)) < 0.006
    assert [k for k, _ in svc.rec.events].count("pinch_deeper") == 1
    # 捏取软物体：两指按设计落在顶面上、压入顶面以下（物体标为 soft；合成世界按刚体计算，这一接触是有意的）。close_and_check 被替换，
    # 夹爪没有闭合：物体没有被夹起，留在原处
    assert_clean(svc, allow=[("手指", "obj")])


def _bowl(foot, e1, e2, n, r_out: float, wall: float, h: float, step: float = 0.002):
    """口朝上的碗（近似为竖直圆筒）：渲染用的点云（顶面圆盘 + 外壁，俯视掩码为实心圆）与真实外形（24 段器壁 + 内底，test_judge.Box），
    内部是空的，两指可以跨在器壁两侧。"""
    from test_judge import Box
    a, b = np.meshgrid(np.arange(-r_out, r_out + 1e-9, step), np.arange(-r_out, r_out + 1e-9, step))
    m = a ** 2 + b ** 2 <= r_out ** 2
    top = foot + a[m][:, None] * e1 + b[m][:, None] * e2 + h * n
    th, z = np.meshgrid(np.arange(0.0, 2 * np.pi, step / r_out), np.arange(0.0, h + 1e-9, step))
    side = foot + (r_out * np.cos(th)).reshape(-1, 1) * e1 + (r_out * np.sin(th)).reshape(-1, 1) * e2 + z.reshape(-1, 1) * n
    seg = np.radians(15.0)
    solid = []
    for k in range(24):
        d = np.cos(k * seg) * e1 + np.sin(k * seg) * e2
        solid.append(Box.on_table(foot + (r_out - 0.5 * wall) * d, np.cross(n, d), n, 2 * r_out * np.tan(0.5 * seg) * 1.02, wall, h, "obj"))
    solid.append(Box.on_table(foot, e1, n, 1.4 * (r_out - wall), 1.4 * (r_out - wall), wall, "obj"))
    return np.vstack([top, side]), solid


def test_rim_grasp_straddles_the_bowl_wall(svc, monkeypatch):  # noqa: F811
    """夹沿口（plan 的 grasp = "rim"）：口径 12 cm 的碗超出夹爪量程（10 cm）。闭环接近到碗心上方后，抓取点移到外沿以内 RIM_IN、开合方向
    沿半径方向，先平移到沿口上方再竖直下探，两指跨在器壁两侧（合成世界中两指不碰器壁）；指尖低于沿口 RIM_DEPTH、至少低于高度下限
    RIM_TIP_MIN；以 RIM_FORCE 闭合。2026-12-05 new_4090 木碗（直径约 12 cm）按整体宽度三次被判为放不进夹爪。"""
    import pickplace as pp

    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.05))
    r_out, wall, h = 0.06, 0.006, 0.06
    pts, solid = _bowl(foot, e1, e2, n, r_out, wall, h)
    install(svc, pts, solid=solid)
    at_close = []

    def close_stub(svc_, arm, close_w, force_n=None):
        at_close.append((np.asarray(svc_.arm(arm).get_pose(), float), force_n, close_w))
        return {"width": wall, "force": 3.5, "grasped": True, "seconds": 0.1}
    monkeypatch.setattr(pp, "close_and_check", close_stub)
    width0 = svc._width
    svc._width = lambda arm: max(width0(arm), wall)
    bc = foot_point(cal, (-0.39, 0.17))
    container = {"centre": bc, "length": 0.28, "width": 0.18, "axis": e1, "height_upper": 0.135}
    svc.path_obstacles = [{"name": "box", "foot": bc, "axis": e1, "length": 0.28, "width": 0.18, "h_up": 0.135}]
    svc.rec = _Rec()
    sid = svc.cmd_snap()["snap_id"]
    t = pp.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.03 * n])[0])), [5, 7])
    out = pp.take(svc, ARM, t, dst.container("box", container), 0, [], None, "pinch", {"grasp": "rim", "round": True})
    print("rim", out.get("rim"), "抓取高度", out["grasp_height"])
    assert out["grasped"] and out.get("rim") and len(at_close) == 1
    pose, force_n, close_w = at_close[0]
    T = gg.pose_to_T(pose)
    tcp = cal.tcp_of(ARM, pose)
    d = horiz(cal, tcp - foot)
    assert abs(d - (r_out - pp.RIM_IN)) < 0.008, d                      # 两指中点在器壁附近（外沿以内 RIM_IN）
    u = (tcp - foot) - float((tcp - foot) @ n) * n
    assert abs(float(T[:3, 2] @ (u / np.linalg.norm(u)))) > 0.95         # 开合方向沿半径方向
    h_tcp = float(cal.height_of(ARM, tcp))
    assert 0.03 <= h_tcp <= 0.05 - pp.RIM_TIP_MIN + 0.002, h_tcp        # 低于沿口，且至少低于高度下限 1 cm
    assert force_n == pp.RIM_FORCE and close_w == pp.PINCH_CLOSE
    assert "rim_site" in [k for k, _ in svc.rec.events]
    assert_clean(svc)                                                    # 两指跨在器壁两侧，下探与抬起都不碰碗


def test_approach_turns_to_the_long_axis_once_the_estimate_is_elongated(svc):  # noqa: F811
    """头部只看到物体的一部分（被相邻物体挡住）：粗略占地近似方形、中心偏向一端，按它规划的开合方向沿真实长边（15.5 × 6.6 cm 的物体，
    跨度放不进 10 cm 的夹爪）。接近途中多视角估计给出长条后，在到达预抓取位之前按长边方向重新规划并转向（事件 turn_check 的 turned），
    到位后开合方向垂直于长边，不再因宽度超出量程而放弃。2026-11-18 浅蓝眼镜盒：只有末段检查会旋转，而末段检查没有可用的俯视帧，
    到位后按 15.5 cm 的宽度判为张不开。"""
    import approach as ap
    import target as tg

    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.02))
    pts, d1 = box(cal, foot, 0.155, 0.066, 0.04, 0.5)
    install(svc, pts)
    svc.rec = _Rec()
    sid = svc.cmd_snap()["snap_id"]
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.02 * n])[0])), [3, 5])
    half = foot - 0.04 * d1                                    # 头部只看到靠 −d1 的一部分
    t["fp"] = dict(t["fp"], axis=np.cross(n, d1), length=0.075, width=0.062, centre=half)
    t["foot"] = half
    r = ap.run(svc, ARM, t, execute=True, obstacles=[])
    turns = [kw for k, kw in svc.rec.events if k == "turn_check"]
    print("转向检查", turns)
    assert any(x["turned"] for x in turns), turns
    cdir = np.asarray(r["R"])[:, 2]
    assert abs(float(cdir @ d1)) < 0.3, cdir                   # 开合方向垂直于长边
    assert_clean(svc)


def test_side_approach_tries_other_azimuths_when_a_taller_object_is_in_the_corridor(svc, monkeypatch):  # noqa: F811
    """侧向抓取：起点到该方位预抓取位的路径走廊内有较高的物体时，只排除这一个倾角 / 方位，改试其余的（SIDE_RETRY），不直接放弃侧抓。
    此前直接改用顶部下抓（2026-12-03 实机：plan 指定侧抓的 28 次水瓶抓取中 19 次执行的是顶部下抓，夹在瓶口，4 次抬起后脱落）。
    复现方式：走廊查询在终点为无障碍时所选方位的预抓取位时返回一个较高的物体。"""
    import poses as ps

    cal = svc.calib
    n = cal.table_n[ARM]
    p = foot_point(cal, (-0.46, -0.08))
    r = {"centre": p + 0.0885 * n, "axis": np.array([1.0, 0, 0]), "length": 0.065, "width": 0.065, "height": 0.177, "height_top": 0.177,
         "height_upper": 0.19, "vlm": (0.16, 0.19), "round": True}
    pg0, why0 = ps.plan_approach(svc, ARM, p, r, [], "side")
    assert pg0 is not None and pg0["mode"] == "side", why0
    orig, calls = ps.corridor_over, []

    def corridor(svc_, arm, p0, p1, obstacles, dist):
        if np.allclose(np.asarray(p1, float), np.asarray(pg0["tcp"], float), atol=1e-6):
            calls.append(1)
            return [{"name": "tall", "h_up": 0.5}]
        return orig(svc_, arm, p0, p1, obstacles, dist)

    monkeypatch.setattr(ps, "corridor_over", corridor)
    pg, why = ps.plan_approach(svc, ARM, p, r, [], "side")
    assert calls and pg is not None and pg["mode"] == "side", why
    assert (pg["tilt"], pg["az"]) != (pg0["tilt"], pg0["az"])


def test_check_chain_reports_a_rejected_first_target_with_its_reason(svc, monkeypatch):  # noqa: F811
    """check_chain(direct_first=True)：第一个位姿的 check_target 抛出异常时返回“不可达”及原因。此前 direct 在 check_target 之后赋值，
    except 分支读取它时抛出 UnboundLocalError，原因被掩盖（2026-12-03 17:00~17:11 实机，纸巾包 8 次在 0.2 s 内失败）。"""
    import poses as ps

    pose = np.asarray(svc.arm(ARM).get_pose(), float)

    def check_target(arm, pose_, speed):
        raise ValueError("测试：目标超出工作空间")

    monkeypatch.setattr(svc, "check_target", check_target)
    ch = ps.check_chain(svc, ARM, [("预抓取位", pose)], direct_first=True)
    assert ch["fail_at"] == 0 and "不可达" in ch["err"] and "超出工作空间" in ch["err"], ch


def test_side_not_used_is_recorded_when_a_requested_side_grasp_becomes_top(svc, monkeypatch):  # noqa: F811
    """plan 指定侧抓、侧向各姿态都不通过而改用顶部下抓时记录事件 side_not_used（原因为侧向的失败说明）。此前不记录，原因无从查起。"""
    import approach as ap
    import poses as ps
    import target as tg

    cal = svc.calib
    foot = foot_point(cal, (-0.42, -0.05))
    install(svc, box(cal, foot, 0.07, 0.03, 0.04, 0.5)[0])
    sid = svc.cmd_snap()["snap_id"]
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot])[0])), [3, 5])
    monkeypatch.setattr(ps, "corridor_over", lambda *a_, **k_: [{"name": "tall", "h_up": 0.5}])
    svc.rec = _Rec()
    r = ap.run(svc, ARM, t, execute=False, mode="side")
    ev = [kw for k, kw in svc.rec.events if k == "side_not_used"]
    assert r["mode"] == "top" and len(ev) == 1 and ev[0]["mode"] == "top" and ev[0]["reason"], (r["mode"], ev)
    assert_clean(svc)


def test_tall_object_next_to_a_low_one_is_grasped_higher(svc):  # noqa: F811
    """较高物体旁有较矮的相邻物体、原抓取高度两指会进入它且侧抓不可行时，抬高抓取位（2026-12-04 new_4090 纸巾包旁是遥控器，两次实验都没有抓）：
    规划结果带 grip_floor，接近结果与估计沿用同一高度；没有相邻物体时不抬高。"""
    import approach as ap
    import poses as ps
    import target as tg

    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.02))
    pts, d1 = box(cal, foot, 0.12, 0.065, 0.095, 0.5)
    d2 = np.cross(n, d1)
    install(svc, pts)
    svc.rec = _Rec()
    sid = svc.cmd_snap()["snap_id"]
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.05 * n])[0])), [9, 10])
    r = tg.coarse_estimate(t)
    nb = {"name": "remote", "foot": foot - 0.060 * d2, "axis": d1, "length": 0.16, "width": 0.045, "h_up": 0.045}
    free, why = ps.plan_approach(svc, ARM, t["foot"], r, [], "auto")
    assert free is not None and free.get("grip_floor") is None, why
    pg, why = ps.plan_approach(svc, ARM, t["foot"], r, [nb], "auto")
    assert pg is not None and pg["grip_why"] == "raised", why
    h0 = float(cal.height_of(ARM, np.asarray(free["grasp_tcp"], float)))
    assert pg["grip_floor"] > h0 + 0.005 and cal.height_of(ARM, np.asarray(pg["grasp_tcp"], float)) == pytest.approx(pg["grip_floor"], abs=1e-3)
    res = ap.run(svc, ARM, t, execute=True, obstacles=[nb])
    assert res["grip_floor"] == pytest.approx(pg["grip_floor"]) and "grip_raised" in [k for k, _ in svc.rec.events]
    assert cal.height_of(ARM, np.asarray(res["grasp_tcp"], float)) == pytest.approx(pg["grip_floor"], abs=1e-3)
    assert_clean(svc)


def test_skewed_grasp_of_a_slender_object_does_not_require_rotation(svc, monkeypatch):  # noqa: F811
    """细长物体按偏斜约 17° 的开合方向接近：跨度放得进夹爪、两侧余量不足，旋转求不出姿态时照原姿态下探（两指闭合会把物体带正）。
    旋转只求解一次，之后的末段检查只做平移修正。2026-12-04 18:30 浅蓝眼镜盒（夹角 73°）此前被判为必须旋转，抛出 PlanError；
    其前两次末段检查各求解旋转一次（约 0.85 s）、横向偏差 7.6 mm 没有修正。"""
    import approach as ap
    import target as tg

    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.02))
    pts, d1 = box(cal, foot, 0.18, 0.075, 0.05, 0.3)
    d2 = np.cross(n, d1)
    install(svc, pts)
    svc.rec = _Rec()
    sid = svc.cmd_snap()["snap_id"]
    t = tg.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.04 * n])[0])), [4, 6])
    a = np.radians(17.0)
    t["fp"] = dict(t["fp"], axis=np.cos(a) * d1 + np.sin(a) * d2, length=0.18, width=0.075)
    calls = []
    monkeypatch.setattr(ap, "plan_pregrasp", lambda *a_, **k_: calls.append(1))
    monkeypatch.setattr(ap, "TURN_MAX", 0)
    r = ap.run(svc, ARM, t, execute=True, obstacles=[])
    kinds = [k for k, _ in svc.rec.events]
    print("final_check", [kw for k, kw in svc.rec.events if k == "final_check"][-1:])
    assert "final_rotate_required" not in kinds and r.get("executed", True)
    assert len(calls) == 1 and kinds.count("final_rotate_skipped") == 1
    assert_clean(svc)


def test_take_ignores_a_head_footprint_beside_the_measured_object(svc, monkeypatch):  # noqa: F811
    """头部占地中心偏到物体长边侧面（point 落在旁边的背景上）时，放置按腕部实测：记录事件 head_fp_rejected，结果带同名标记
    （run 登记放入后的高度时不再采用头部占地）。走完整的 take（含释放），覆盖执行路径。"""
    import pickplace as pp

    cal = svc.calib
    e1, e2, n = basis(cal)
    foot = foot_point(cal, (-0.42, -0.05))
    pts, d1 = box(cal, foot, 0.14, 0.05, 0.05, 0.5)
    d2 = np.cross(n, d1)
    install(svc, pts)
    svc.rec = _Rec()
    bc = foot_point(cal, (-0.39, 0.17))
    container = {"centre": bc, "length": 0.28, "width": 0.18, "axis": e1, "height_upper": 0.135}
    svc.path_obstacles = [{"name": "box", "foot": bc, "axis": e1, "length": 0.28, "width": 0.18, "h_up": 0.135}]
    sid = svc.cmd_snap()["snap_id"]
    t = pp.make_target(svc, ARM, sid, list(np.rint(cal.project_head(ARM, [foot + 0.025 * n])[0])), [4, 6])
    t["fp"] = dict(t["fp"], centre=foot + 0.09 * d2, axis=d1, length=0.17, width=0.10)
    fit_fps = []
    fit0 = pp.fit_size
    monkeypatch.setattr(pp, "fit_size", lambda e, fp, *a, **k: (fit_fps.append(fp), fit0(e, fp, *a, **k))[1])
    out = pp.take(svc, ARM, t, dst.container("box", container), 0, [], None, "top")
    assert out["grasped"] and out["released"] and out["head_fp_rejected"] is True, out
    assert fit_fps and all(fp is None for fp in fit_fps)              # 放置尺寸只按腕部实测
    assert "head_fp_rejected" in [k for k, _ in svc.rec.events]

