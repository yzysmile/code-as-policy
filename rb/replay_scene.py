"""实机任务记录 → 离线回放场景文件（testdata/replays/*.json），以及场景文件的读取。

场景文件由两部分合成：
  1. 任务记录（rb 回放网页的 JSON：GET http://<rb>:7091/api/run/<任务 id>）：物体在桌面上的位置与朝向、托盘位姿、当时的头部粗略占地
     与闭环估计、选的格、各件的结果与耗时；
  2. 人工补充的真值文件（testdata/replays/truth/<场景 id>.json）：各物体的实测外形、任务开始时已在托盘里的物体、实机的实际结果、
     应当达到的结果（expect）与当前代码达不到的已知缺陷（known_defects）。

生成（需要标定文件，与离线测试相同）：

    cd rb && CALIB=/tmp/calib_rb.json PYTHONPATH=../../robot_utils/src uv run --offline --no-project --python 3.11 \
      --with numpy --with pyyaml --with opencv-python-headless --with pin --with scipy python replay_scene.py \
      --run <任务记录.json> --truth testdata/replays/truth/<场景 id>.json --out testdata/replays/<场景 id>.json

场景文件格式（format = 1；长度 m，角度 °，坐标为左臂基座系中桌面上的 (x, y)，朝向为绕桌面法线、相对 test_hull.basis 的 e1）
------------------------------------------------------------------------------------------------------------------
{
  "format": 1, "id": 场景 id, "title": 说明,
  "source": {"run": 任务 id, "seconds": 实机总耗时, "calib_note": 位置换算所用的标定},
  "tray": {"model": "tray7", "xy": [x, y], "yaw_deg": 模型 x 轴的朝向},
  "objects": [{
      "name", "text": 分割短语, "role": "task" | "obstacle" | "inside",
      "shape": "box" | "cylinder", "size": [长, 宽, 高]（摆放状态下：长、宽在水平面内，高竖直；圆柱为 [直径, 直径, 高]）,
      "xy": [x, y], "yaw_deg": 长边朝向, "pose_src": 位置的来源（"servo" 闭环估计 / "head" 头部粗略占地 / "obstacle" 其他物体的障碍物登记）,
      "plan": 任务记录中 plan 的其余字段（height_cm、round、soft、force_n；point 在回放时按合成图像重算）,
      "in_slot": 格 id、"lean_deg": 斜靠角（仅 role = "inside"：任务开始时已在托盘里；位置取该格中心，不用 xy）,
      "recorded": {"arm", "status", "seconds", "servo_cm": 闭环估计的 [长, 宽], "head_cm": 头部粗略占地的 [长, 宽],
                   "est_height": 闭环估计的高度, "slot_id": 记录的格, "upright", "error": 失败原因（截断）}
  }],
  "tasks": [{"pick", "place_in", "slot"（可缺省）}],
  "actual": 实机的实际结果（人工记录；真值文件原样带入）,
  "expect": {"completed": [应放入的物体], "slots": {物体: [允许的格 id]}, "max_seconds": 整轮的虚拟耗时上限（可缺省）},
  "known_defects": [{"check": 检查项名称（见 sim_checks / test_replay）, "object": 物体（可缺省 = 任意）, "reason": 对应的已知缺陷}]
}

真值文件格式：{"id", "title", "objects": {名称: {"shape", "size", "role"（可缺省）, "in_slot", "lean_deg", "xy", "yaw_deg"（可缺省：
覆盖由记录求出的位置）, "servo_now_cm"（可缺省：[长, 宽] cm，估计器修复后用当时的跟踪帧离线重放得到的闭环估计，取代记录中的
servo_cm 作为回放注入的估计误差；记录中的原值存为 recorded.servo_cm_recorded。当时的误差来自已修复的估计器缺陷时给出，
数据与重放方法见 testdata/20261120_length 与 test_real.test_length_estimate_on_real_tracking_frames）}}, "actual", "expect",
"known_defects"}。任务记录的 plan 中有、真值文件中没有的物体不进入场景（例如视野边缘
无法辨认的物体），生成时打印提示。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPLAY_DIR = HERE / "testdata" / "replays"
WORLD_ARM = "left"


def load(path) -> dict:
    """读取场景文件并检查必需的字段。"""
    sc = json.loads(Path(path).read_text(encoding="utf-8"))
    if sc.get("format") != 1:
        raise ValueError(f"{path}：不支持的场景文件格式 {sc.get('format')!r}")
    for k in ("id", "tray", "objects", "tasks", "expect"):
        if k not in sc:
            raise ValueError(f"{path}：缺少字段 {k}")
    names = [o["name"] for o in sc["objects"]]
    for t in sc["tasks"]:
        if t["pick"] not in names:
            raise ValueError(f"{path}：任务中的物体 {t['pick']} 不在 objects 中")
    return sc


def scenes() -> list:
    """testdata/replays 下的全部场景文件（按文件名排序）。"""
    return sorted(REPLAY_DIR.glob("*.json"))


# ---------------------------------------------------------------- 由任务记录生成 ----
def _basis(cal):
    n = np.asarray(cal.table_n[WORLD_ARM], float)
    e1 = np.array([1.0, 0.0, 0.0])
    e1 -= (e1 @ n) * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1), n


def _to_world(cal, arm: str, p, axis=None):
    """arm 基座系中的点（与方向）→ 左臂基座系中桌面上的 (x, y) 与朝向 °。"""
    p = np.asarray(p, float)
    P = cal.to_arm(arm, WORLD_ARM, [p] if axis is None else [p, p + np.asarray(axis, float)])
    P = np.asarray(P, float)
    xy = [round(float(P[0][0]), 4), round(float(P[0][1]), 4)]
    if axis is None:
        return xy, None
    e1, e2, _ = _basis(cal)
    v = P[1] - P[0]
    return xy, round(float(np.degrees(np.arctan2(v @ e2, v @ e1))), 1)


TRAY7_RENUMBER_T = 1796113123.0                                # 2026-12-01 16:18:43 (+08:00)：此后启动的 rb_server 的任务记录用用户的 tray7 格号
TRAY7_OLD_TO_USER = {0: 1, 1: 2, 2: 5, 3: 3, 4: 4, 5: 6, 6: 7}    # 此前的任务记录为旧格号（对照表见 dest_model.py）


def tray7_slot_id(sid, t0) -> int:
    """任务记录中的 tray7 格号 → 当前模型的格号：记录的开始时刻 t0 早于 TRAY7_RENUMBER_T（或没有 t0 的旧记录）时按旧格号换算。"""
    sid = int(sid)
    return TRAY7_OLD_TO_USER[sid] if (t0 is None or float(t0) < TRAY7_RENUMBER_T) else sid


def _tray_pose(cal, arm: str, box: dict, t0=None):
    """由记录中某格的位姿（arm 基座系）与托盘模型恢复托盘原点与 x 轴朝向。t0：任务记录的开始时刻（格号换算用，见 tray7_slot_id）。"""
    import dest_model

    mdl = dest_model.load("tray7")
    sid = tray7_slot_id(box["id"], t0)
    ms = next(s for s in mdl["slots"] if int(s["id"]) == sid)
    n = np.asarray(cal.table_n[arm], float)
    a = np.radians(float(ms["angle_deg"]))
    s_ax = np.asarray(box["axis"], float)
    s_ax = s_ax - (s_ax @ n) * n
    s_ax /= np.linalg.norm(s_ax)
    x = np.cos(a) * s_ax - np.sin(a) * np.cross(n, s_ax)
    origin = np.asarray(box["centre"], float) - (ms["centre"][0] * x + ms["centre"][1] * np.cross(n, x)) / 1e3
    return _to_world(cal, arm, origin, x)


def _tasks(run: dict) -> list:
    """任务记录的 tasks，其中 tray7 的格号（slot / slots）换算为当前模型的格号（见 tray7_slot_id）；真值文件中的格号由人按当前编号填写。"""
    out = []
    for t in run["request"]["tasks"]:
        t = dict(t)
        if t.get("slot") is not None:
            t["slot"] = tray7_slot_id(t["slot"], run.get("t0"))
        if t.get("slots") is not None:
            t["slots"] = [tray7_slot_id(x, run.get("t0")) for x in t["slots"]]
        out.append(t)
    return out


def build(run: dict, truth: dict, cal) -> dict:
    """任务记录 run + 真值 truth → 场景（dict）。cal：grasp_geom.Calib（两臂基座系之间的换算与桌面平面）。"""
    req = {o["name"]: o for o in run["request"]["objects"]}
    recs = {k: v for k, v in run["objects"].items() if "#" not in k}        # "名称#2" 为同一件的重试，取第一次
    tray_name = next((t["place_in"] for t in run["request"]["tasks"]), "tray")
    tray = None
    seen: dict = {}                                                         # 名称 → 其他物体登记它时的障碍物条目（arm 基座系）
    for k, o in recs.items():
        info = o.get("info") or {}
        if tray is None and (info.get("box") or {}).get("id") is not None:
            xy, yaw = _tray_pose(cal, o["arm"], info["box"], run.get("t0"))
            tray = {"model": "tray7", "xy": xy, "yaw_deg": yaw}
        for ob in info.get("obstacles") or []:
            seen.setdefault(ob["name"], (o["arm"], ob))
    if tray is None:
        raise ValueError("任务记录中没有任何一件物体带放置位（info.box），无法恢复托盘位姿")
    objects = []
    for name, tr in truth["objects"].items():
        rq, o = req.get(name, {}), recs.get(name)
        info, res = ((o or {}).get("info") or {}), ((o or {}).get("result") or {})
        est, fp = res.get("estimate"), info.get("fp")
        ent = {"name": name, "text": rq.get("text", name), "role": tr.get("role") or ("task" if any(t["pick"] == name for t in run["request"]["tasks"]) else "obstacle"),
               "shape": tr.get("shape", "box"), "size": [round(float(x), 4) for x in tr["size"]]}
        if "in_slot" in tr:
            ent.update(role="inside", in_slot=int(tr["in_slot"]), lean_deg=float(tr.get("lean_deg", 0.0)), xy=None, yaw_deg=None, pose_src="truth")
        elif "xy" in tr:
            ent.update(xy=tr["xy"], yaw_deg=float(tr.get("yaw_deg", 0.0)), pose_src="truth")
        elif est:
            ent["xy"], ent["yaw_deg"] = _to_world(cal, o["arm"], est["centre"], est["axis"])
            ent["pose_src"] = "servo"
        elif fp:
            ent["xy"], ent["yaw_deg"] = _to_world(cal, o["arm"], fp["centre"], fp["axis"])
            ent["pose_src"] = "head"
        elif name in seen:
            arm, ob = seen[name]
            ent["xy"], ent["yaw_deg"] = _to_world(cal, arm, ob["foot"], ob.get("axis") if ob.get("axis") is not None else [1.0, 0.0, 0.0])
            ent["pose_src"] = "obstacle"
        else:
            raise ValueError(f"{name}：任务记录中没有它的位置（闭环估计、头部粗略占地、障碍物登记均无），请在真值文件中给出 xy / yaw_deg")
        if ent["shape"] == "cylinder":
            ent["yaw_deg"] = 0.0 if ent.get("yaw_deg") is not None else None
        ent["plan"] = {k: rq[k] for k in ("height_cm", "round", "soft", "force_n") if k in rq}
        if o is not None:
            slot_ev = [e for e in o.get("events", []) if e.get("kind") == "slot"]
            rec = {"arm": o.get("arm"), "status": o.get("status"), "seconds": o.get("seconds"),
                   "slot_id": None if res.get("slot_id") is None else tray7_slot_id(res["slot_id"], run.get("t0")),
                   "upright": res.get("upright")}
            if slot_ev:
                rec["servo_cm"], rec["head_cm"] = slot_ev[0].get("servo_cm"), slot_ev[0].get("head_cm")
            if tr.get("servo_now_cm"):
                # 估计器修复后，当时的跟踪帧离线重放得到的闭环估计（真值文件给出）：回放按它注入误差，记录中的原值另存
                rec["servo_cm_recorded"], rec["servo_cm"] = rec.get("servo_cm"), [float(x) for x in tr["servo_now_cm"]]
            elif fp:
                rec["head_cm"] = [round(fp["length"] * 100, 1), round(fp["width"] * 100, 1)]
            if est:
                rec["est_height"] = est.get("height_top", est.get("height"))
            if res.get("error"):
                rec["error"] = str(res["error"])[:300]
            ent["recorded"] = rec
        objects.append(ent)
    skipped = sorted(set(req) - set(truth["objects"]) - {tray_name})
    if skipped:
        print(f"[{truth['id']}] plan 中有、真值文件中没有的物体不进入场景：{skipped}")
    return {"format": 1, "id": truth["id"], "title": truth.get("title", run.get("title")),
            "source": {"run": run["id"], "seconds": run.get("seconds"),
                       "calib_note": "位置由记录中各臂基座系的坐标经离线测试的标定（CALIB）换算到左臂基座系"},
            "tray": tray, "objects": objects, "tasks": _tasks(run), "actual": truth.get("actual"),
            "expect": truth["expect"], "known_defects": truth.get("known_defects", [])}


def main():
    ap = argparse.ArgumentParser(description="由实机任务记录与真值文件生成离线回放场景文件")
    ap.add_argument("--run", required=True, help="任务记录 JSON（rb 回放网页 /api/run/<任务 id> 的返回）")
    ap.add_argument("--truth", required=True, help="人工补充的真值文件（testdata/replays/truth/<场景 id>.json）")
    ap.add_argument("--out", default=None, help="输出的场景文件；缺省为 testdata/replays/<场景 id>.json")
    ap.add_argument("--calib", default=os.environ.get("CALIB", "/tmp/calib_rb.json"), help="标定文件；缺省取环境变量 CALIB")
    args = ap.parse_args()
    import grasp_geom as gg

    tcp = HERE / "tcp_override.json"
    cal = gg.Calib(args.calib, json.loads(tcp.read_text()) if tcp.exists() else None)
    run = json.loads(Path(args.run).read_text(encoding="utf-8"))
    run = run.get("data", run) if "objects" not in run else run
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
    sc = build(run, truth, cal)
    out = Path(args.out) if args.out else REPLAY_DIR / f"{truth['id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"已写入 {out}：{len(sc['objects'])} 件物体，{len(sc['tasks'])} 项任务")


if __name__ == "__main__":
    main()
