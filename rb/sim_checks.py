"""合成世界中的耗时与合理性检查（可在回放与任务执行类场景中调用）。全部检查按合成世界的真实外形与 Mock 实际执行的运动独立计算，
不读取被测程序自己的估计与事件（规划耗时除外：取 take 结果的 plan_s，并与本模块自己测得的每件耗时对照）。

用法：
    probe = sim_checks.Probe(world, monkeypatch)        # 在 pickplace.run / cmd_do 之前安装
    res = svc.cmd_do(plan, execute=True)
    findings = sim_checks.run_all(world, probe, res)    # [{"check", "object", "ok", "detail"}]
    sim_checks.assert_ok(findings)                      # 或交给 test_replay 按已知缺陷分流

检查项与阈值
------------
plan_time        每件物体的规划耗时（take 结果的 plan_s）不超过 PLAN_S_MAX = pickplace.PLAN_BUDGET_S + PLAN_OVERRUN_S。
                 依据：程序的每件规划时间预算 PLAN_BUDGET_S；预算只在两次搬运序列检查之间判断，允许超出一次检查的时间（实测单次
                 0.5 ~ 10 s）。2026-11-20 水瓶规划 365 s、灰色眼镜盒 140 s。
take_time        每次 take（含失败的）的耗时（虚拟时钟或真实时钟下 time.time 之差）不超过 TAKE_S_MAX。
                 依据：实机成功的各件 13 ~ 65 s（20261119_r1、r3、20261120_r1 的 recorded.seconds）；上限取规划预算 + 闭环接近与
                 搬运的正常耗时（约 50 s）。
carry_dq         夹持期间（夹到 → 松开）下发的关节目标序列的累计变化（逐段取 7 个关节中的最大变化）不超过 CARRY_DQ_MAX_DEG。
                 依据：poses.CARRY_DQ_MAX（150°，立起放入另加 90°）是程序把组合排到后面的阈值；实机正常的搬运 51 ~ 209°，
                 2026-11-20 电视遥控器 402°（手腕多转一圈）。本检查含下放段，上限取 150° + 90° + 60°。
release_tilt     松开时物体的姿态在目标格的几何允许之内：(1) 低于沿口的部分各角点的水平投影在开口内；(2) 物体整体在沿口以上
                 （没有格壁约束）且任一条棱偏离最近的竖直 / 水平方向超过 RELEASE_TILT_ALIGNED_DEG 时，按“以最低的角点为支点倒向
                 较高一端”的姿态计算倒平后的占地（release_fall_extent），该占地须在开口内。
                 依据：2026-11-19 细长遥控器（长 14.5 cm）在格 6（15.9 × 4.9 cm）沿口以上 3.5 cm、偏离 41° 松开，倒平后一端越过格壁，
                 滑进相邻的格；小物体在大格上方倾斜松开时倒平后仍在开口内，不算问题。RELEASE_TILT_ALIGNED_DEG 取 10°：
                 实机正常放入的各件松开时偏离 0 ~ 10°，落定模型（test_judge.settle）按转正处理。
settled_in_slot  松开并落定后（test_judge.settle），物体各角点的水平投影在记录的格（take 结果的 slot_id）的开口内（放宽 SLOT_TOL）。
slot_unique      带格位的容器中每个格至多放一件（2026-11-19 / 20 的选格冲突）。
registered_top   放入后登记的障碍物（“<物体>（已放入 <容器>）”）的高度 h_up 与物体真实顶端之差在 [REG_UNDER_MAX, REG_OVER_MAX] 内；
                 真实顶端高出沿口 REG_RIM_CLEAR 以上而没有登记：不通过。依据：h_up 含 1 cm 余量；低于真实顶端时下一件的搬运会撞上
                 （2026-11-19 电视遥控器立在格里未登记）；高出过多时相邻格的释放位被判为不可达（2026-11-19 / 20 登记高度把格深计了两遍，
                 高出约 10 cm）。上界取 1 cm 余量 + 立起物体可能倒向格壁的高度差（约 3 cm）。
"""

from __future__ import annotations

import time

import numpy as np

PLAN_OVERRUN_S = 10.0
TAKE_S_MAX = 90.0
CARRY_DQ_MAX_DEG = 300.0
RELEASE_TILT_ALIGNED_DEG = 10.0
SLOT_TOL = 0.003
REG_UNDER_MAX = -0.002
REG_OVER_MAX = 0.045
REG_RIM_CLEAR = 0.01


def _corners(boxes) -> np.ndarray:
    sg = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    return np.vstack([b.c + (sg * b.half) @ b.R.T for b in boxes])


def _in_opening(slot: dict, P, n, tol: float) -> np.ndarray:
    """各点的水平投影是否在格 slot 的开口内（逐点）。"""
    sx = np.asarray(slot["axis"], float)
    sx = sx - (sx @ n) * n
    sx /= np.linalg.norm(sx)
    d = np.asarray(P, float) - np.asarray(slot["centre"], float)
    x, y = d @ sx, d @ np.cross(n, sx)
    if slot.get("shape") == "round":
        return np.hypot(x, y) <= 0.5 * float(slot["length"]) + tol
    return (np.abs(x) <= 0.5 * float(slot["length"]) + tol) & (np.abs(y) <= 0.5 * float(slot["width"]) + tol)


def _target_name(t: dict):
    """take 的目标 t 对应的物体名称：t["name"]，没有时取文本提示（合成世界的文本提示为 "obj <名称>"）。"""
    if t.get("name"):
        return t["name"]
    txt = t.get("text")
    txt = txt[0] if isinstance(txt, (list, tuple)) and txt else txt
    return str(txt).replace("obj ", "") if txt else None


def release_fall_extent(P, n) -> np.ndarray:
    """物体（角点 P）以最低的角点为支点、倒向较高一端并放平后占地的四个角点（水平位置；高度取支点的高度）。
    倒下的方向 u 为支点指向物体中心的水平方向；绕支点转动时各点到支点的距离（在 u 与法线张成的平面内）不变，放平后沿 u 的最大
    延伸取该距离的最大值；垂直于 u 的横向范围不变。"""
    P = np.asarray(P, float)
    n = np.asarray(n, float)
    h = P @ n
    p = P[h <= h.min() + 0.001].mean(axis=0)                # 支点：最低的角点（并列时取其中点，即最低的一条棱 / 一个面的中心）
    d = P.mean(axis=0) - p
    u = d - (d @ n) * n
    if np.linalg.norm(u) < 1e-6:
        return P
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    rel = P - p
    reach = float(np.hypot(rel @ u, rel @ n).max())
    back = float(min((rel @ u).min(), 0.0))
    w0, w1 = float((rel @ v).min()), float((rel @ v).max())
    return np.array([p + a_ * u + b_ * v for a_ in (back, reach) for b_ in (w0, w1)])


class Probe:
    """记录检查所需的独立数据：每次 take 的起止时刻与开始时登记的障碍物、夹持期间下发的关节目标、松开时与落定后物体的真实外形。"""

    def __init__(self, world, monkeypatch):
        import pickplace as pp
        from test_approach import ARM

        self.world, self.cal, self.W = world, world.cal, ARM
        self.n = np.asarray(world.cal.table_n[ARM], float)
        self.p0 = np.asarray(world.cal.table_p[ARM], float)
        self.takes: list = []           # {"name", "arm", "seconds", "obstacles": 开始时的 svc.path_obstacles, "out": take 的返回值或 None}
        self.carries: dict = {}         # 物体 → {"arm", "dq_deg", "release": 松开时的长方体列表（世界系）, "settled": 落定后的长方体列表}
        self._grasp_at: dict = {}       # 臂 → (物体, 夹到时后端指令记录的长度)
        j = world.judge
        grasp0, release0 = j.on_grasp, j.on_release

        def on_grasp(arm, k, Ts, T):
            self._grasp_at[arm] = (k, len(world.svc.arm(arm).backend.log))
            return grasp0(arm, k, Ts, T)

        def on_release(arm, k, Tr, T):
            held = world.held_f.get(arm)
            rel = [b.moved(T) for b in held[1]] if held is not None else []
            out = release0(arm, k, Tr, T)
            k0, i0 = self._grasp_at.pop(arm, (k, None))
            log = world.svc.arm(arm).backend.log
            qs = [np.asarray(e[2], float) for e in (log[i0:] if i0 is not None else []) if e[0] == "joints"]
            dq = float(sum(np.max(np.abs(b - a)) for a, b in zip(qs[:-1], qs[1:]))) if len(qs) > 1 else 0.0
            self.carries[k] = {"arm": arm, "dq_deg": float(np.degrees(dq)), "release": rel,
                               "settled": list(world.items[k]["solid"]) if k in world.items else []}
            return out

        j.on_grasp, j.on_release = on_grasp, on_release
        take0 = pp.take

        def take(svc_, arm, t, dest, *a, **k):
            ent = {"name": _target_name(t), "arm": arm, "obstacles": [dict(o) for o in (svc_.path_obstacles or [])], "out": None}
            self.takes.append(ent)
            t0 = time.time()
            try:
                ent["out"] = take0(svc_, arm, t, dest, *a, **k)
                return ent["out"]
            finally:
                ent["seconds"] = time.time() - t0

        monkeypatch.setattr(pp, "take", take)

    def top_of(self, name: str) -> float:
        """物体当前真实顶端相对桌面的高度 m。"""
        P = _corners(self.world.solid(name).boxes)
        return float(((P - self.p0) @ self.n).max())


def _slot_of(world, slot_id):
    tray = getattr(world, "tray", None)
    return None if tray is None or slot_id is None else next((s for s in tray["slots"] if s["id"] == slot_id), None)


def _released(res: dict) -> dict:
    return {r["name"]: r for r in res.get("results", []) if r.get("released") and r.get("name")}


def check_plan_time(probe: Probe, res: dict) -> list:
    import pickplace as pp

    lim = float(getattr(pp, "PLAN_BUDGET_S", 40.0)) + PLAN_OVERRUN_S
    out = []
    for r in res.get("results", []):
        if r.get("plan_s") is not None and r.get("name"):
            out.append({"check": "plan_time", "object": r["name"], "ok": float(r["plan_s"]) <= lim,
                        "detail": f"规划 {float(r['plan_s']):.1f} s（上限 {lim:.0f} s）"})
    for t in probe.takes:
        out.append({"check": "take_time", "object": t["name"], "ok": t.get("seconds", 0.0) <= TAKE_S_MAX,
                    "detail": f"take 耗时 {t.get('seconds', 0.0):.1f} s（上限 {TAKE_S_MAX:.0f} s，{'已松开' if (t['out'] or {}).get('released') else '未放入'}）"})
    return out


def check_carry_dq(probe: Probe, res: dict) -> list:
    return [{"check": "carry_dq", "object": k, "ok": c["dq_deg"] <= CARRY_DQ_MAX_DEG,
             "detail": f"夹持期间关节目标累计变化 {c['dq_deg']:.0f}°（上限 {CARRY_DQ_MAX_DEG:.0f}°，{c['arm']} 臂）"}
            for k, c in probe.carries.items() if k in _released(res)]


def check_release(world, probe: Probe, res: dict) -> list:
    """release_tilt 与 settled_in_slot（只检查放进带格位容器的物体）。"""
    out, n, p0 = [], probe.n, probe.p0
    for k, r in _released(res).items():
        s, c = _slot_of(world, r.get("slot_id")), probe.carries.get(k)
        if s is None or c is None or not c["release"]:
            continue
        P = _corners(c["release"])
        h = (P - p0) @ n
        rim = float(s["rim_h"])
        b = max(c["release"], key=lambda b_: float(np.prod(b_.half)))
        devs = [float(np.degrees(np.arccos(np.clip(abs(b.R[:, i] @ n), 0.0, 1.0)))) for i in range(3)]     # 三条棱偏离竖直 °
        dev = devs[int(np.argmax(b.half))]                                       # 其中最长的一条（主轴）
        tilt = max(min(d_, 90.0 - d_) for d_ in devs)                            # 各棱偏离最近的竖直 / 水平方向的最大值
        inside = bool(_in_opening(s, P[h < rim], n, SLOT_TOL).all()) if (h < rim).any() else True
        free = float(h.min()) >= rim
        fall = release_fall_extent(P, n) if free and tilt > RELEASE_TILT_ALIGNED_DEG else None
        fits = True if fall is None else bool(_in_opening(s, fall, n, SLOT_TOL).all())
        ok = inside and fits
        out.append({"check": "release_tilt", "object": k, "ok": ok,
                    "detail": f"格 {r['slot_id']}：松开时主轴偏离竖直 {dev:.0f}°（各棱偏离最近的竖直 / 水平方向至多 {tilt:.0f}°），最低点高出沿口 "
                              f"{(float(h.min()) - rim) * 100:+.1f} cm，沿口以下的部分{'在' if inside else '不在'}开口内"
                              + ("" if fall is None else f"；整体在沿口以上倾斜松开，倒平后的占地{'在' if fits else '超出'}开口")})
        Ps = _corners(world.solid(k).boxes)
        hs = (Ps - p0) @ n
        ok_s = bool(_in_opening(s, Ps, n, SLOT_TOL).all()) and float(hs.min()) < rim
        other = [s2["id"] for s2 in world.tray["slots"] if s2["id"] != s["id"] and _in_opening(s2, Ps.mean(axis=0)[None], n, 0.0)[0]]
        out.append({"check": "settled_in_slot", "object": k, "ok": ok_s,
                    "detail": f"记录的格 {r['slot_id']}：落定后各角点{'在' if ok_s else '不全在'}其开口内，最低点距桌面 {float(hs.min()) * 100:.1f} cm"
                              f"（沿口 {rim * 100:.1f} cm）" + (f"；中心在格 {other[0]} 内" if other else "")})
    return out


def check_registered_top(world, probe: Probe, res: dict) -> list:
    """按最后一次登记（之后各次 take 开始时的障碍物清单与结束时的 svc.path_obstacles）检查已放入物体的登记高度。"""
    out = []
    lists = [t["obstacles"] for t in probe.takes] + [[dict(o) for o in (world.svc.path_obstacles or [])]]
    order = [t["name"] for t in probe.takes]
    for k, r in _released(res).items():
        s = _slot_of(world, r.get("slot_id"))
        if s is None or k not in order:
            continue
        i_last = max(i for i, x in enumerate(order) if x == k)
        reg = None
        for obs in lists[i_last + 1:]:
            hit = [o for o in obs if str(o.get("name", "")).startswith(f"{k}（已放入")]
            if hit:
                reg = hit[0]
        top = probe.top_of(k)
        if reg is None and i_last == len(order) - 1 and not world.svc.path_obstacles:
            continue                                        # 最后一次 take 之后没有登记快照（任务结束时清空）：无从检查
        if reg is None:
            ok = top <= float(s["rim_h"]) + REG_RIM_CLEAR
            out.append({"check": "registered_top", "object": k, "ok": ok,
                        "detail": f"没有登记为障碍物；真实顶端 {top * 100:.1f} cm，沿口 {float(s['rim_h']) * 100:.1f} cm"})
            continue
        d = float(reg["h_up"]) - top
        out.append({"check": "registered_top", "object": k, "ok": REG_UNDER_MAX <= d <= REG_OVER_MAX,
                    "detail": f"登记高度 {float(reg['h_up']) * 100:.1f} cm，真实顶端 {top * 100:.1f} cm，差 {d * 100:+.1f} cm"
                              f"（允许 {REG_UNDER_MAX * 100:+.1f} ~ {REG_OVER_MAX * 100:+.1f} cm）"})
    return out


def check_slot_unique(world, res: dict) -> list:
    """slot_unique：带格位的容器中每个格至多放一件（含任务开始时已在格里的物体：world.items 中带 in_slot 的）。"""
    held: dict = {}
    for k, it in world.items.items():
        if it.get("in_slot") is not None:
            held.setdefault(it["in_slot"], []).append(k)
    for k, r in _released(res).items():
        if _slot_of(world, r.get("slot_id")) is not None:
            held.setdefault(r["slot_id"], []).append(k)
    if not held:
        return []
    dup = {i: v for i, v in held.items() if len(v) > 1}
    return [{"check": "slot_unique", "object": None, "ok": not dup,
             "detail": "各格至多一件" if not dup else "；".join(f"格 {i} 放了 {v}" for i, v in sorted(dup.items()))}]


def check_collisions(world, allow=()) -> list:
    from test_judge import Judge

    bad = world.judge.collisions(allow)
    return [{"check": "collision", "object": None, "ok": not bad,
             "detail": "无碰撞" if not bad else "；".join(Judge.describe(e) for e in bad)[:600]}]


def run_all(world, probe: Probe, res: dict, allow=()) -> list:
    return (check_plan_time(probe, res) + check_carry_dq(probe, res) + check_release(world, probe, res)
            + check_registered_top(world, probe, res) + check_slot_unique(world, res) + check_collisions(world, allow))


def describe(findings: list) -> str:
    return "\n".join(f"  [{'通过' if f['ok'] else '不通过'}] {f['check']}" + (f"（{f['object']}）" if f.get("object") else "") + f"：{f['detail']}"
                     for f in findings)


def assert_ok(findings: list) -> None:
    bad = [f for f in findings if not f["ok"]]
    assert not bad, "合理性检查不通过：\n" + describe(bad)
