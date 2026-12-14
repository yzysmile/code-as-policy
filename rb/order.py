"""任务排序：模型给出初始顺序与必须遵守的先后关系，代码在不违反先后关系的前提下，取总代价最小的执行顺序。

硬约束（先后关系）：
    1. before：模型声明的先后关系。
    2. 不可达的任务不执行，列入 skipped；before 中前项被跳过的后项同样跳过。
    3. 手指落点被相邻物体挡住的目标排在搬走该相邻物体的任务之后（任务的 blockers；该相邻物体不在任务中时不处理）；
       直立的高物体排在其周围物体之前（任务的 after_tall，由调用者按距离给出）：高物体最容易被碰倒，也是相邻物体路径上的障碍。
       与 before 成环时放弃环中的这两类先后关系；只由 before 构成的环抛出 ValueError。

代价（2026-12-03 起，取代此前的规则级联：同一容器较矮者先放、高出沿口者排后、托盘模型的放置顺序等级 order、高出沿口者由远到近）：
    总代价 = Σ（先放的 i 对后放的 j 的阻挡代价 B(i, j)）+ SWITCH_COST × 换臂次数（含从 last_arm 换到第一项的臂）。
    在满足先后关系的全部顺序中按状态压缩动态规划（已放入的任务集合 × 当前臂）精确求最小值（任务数不超过 DP_MAX；更多时逐步取
    “本步代价 + 对其余任务的阻挡”最小者）。总代价相同的顺序之间逐步按难度分档（difficulty / DIFF_TIE，先易后难）、再按模型顺序选择。
    没有放置几何（任务不带 "place"）的任务阻挡代价为 0：此时结果为“换臂次数最少 → 先易后难 → 模型顺序”，与此前的规则 5~7 相同。

阻挡代价 B(i, j)（0~1，见 block_cost）：放进同一个带模型托盘的两件，i 先放入后的预计顶端（登记为障碍物的高度上界 top + TOP_MARGIN）
高出 j 搬运与释放时扫过的区域的下沿，且 i 的格与该区域在水平面上相交时，按侵入深度记代价。i 预计不高出所在格的沿口最低处时
不登记为障碍物（与 pickplace.run 的登记规则相同），不阻挡任何任务。j 扫过的区域由 place_geom 按以下近似给出（托盘系水平坐标，
线段加半径的胶囊体，各带下沿高度与满额侵入深度）：
    释放（平放，顶部下抓）：夹爪本体在 TCP 上方 FINGER_LEN 处、半宽 BODY_HALF；释放姿态可朝基座一侧倾斜至多 FLAT_TILT，本体沿
        “格中心 → 该臂基座”伸出 sin(FLAT_TILT) × (FINGER_LEN + BODY_BACK)，下沿 = TCP + cos(FLAT_TILT) × FINGER_LEN；TCP = max(沿口 +
        REL_RIM, 内底 + 抓取高度)。满额 BLOCK_FULL（平放的释放高度至多抬高 REL_RAISE_MAX = 4 cm 避让相邻物体）。
    释放（立起插入，夹爪水平）：手指从格中心朝基座伸出 FINGER_LEN（半径 FINGER_REACH，下沿 TCP − FINGER_W / 2），本体再伸出 BODY_BACK
        （半径 BODY_HALF，下沿 TCP − BODY_DEPTH）；TCP = max(沿口 + REL_RIM + BODY_DEPTH, 内底 + 长边 / 2 + UPRIGHT_MARGIN)。满额 BLOCK_FULL。
    搬运：物体在桌面上的位置 → 格中心，半径 CORRIDOR（与 poses.carry_plan 的走廊相同，i 的格按开口的外接圆），下沿为托盘的最高沿口
        rim_max（走廊内的障碍物高出它时搬运高度随之抬高，释放位 TCP 升高、逆解失败的可能增加）。满额 CARRY_FULL，权重 CARRY_W。
    B(i, j) 取各区域代价的最大值。需求对应：格离该臂基座远、在托盘中间的先放（后放的格的夹爪本体 / 手指在朝基座一侧，不经过它），
    矮小、不高出沿口的先放（它们不阻挡任何任务），左臂的物体放进右侧的格（及相反）先放（搬运走廊与夹爪本体经过其余格），
    都由几何得出，不另设规则。近似的取舍：夹爪尺寸、倾角与释放高度取典型值，不求逆解；i 的占地取整个开口（与只规划时的
    release_conflicts 相同），不按落定模型的登记占地。

难度由调用者计算（见 pickplace.difficulty），放置几何由调用者按任务开始时分配的格给出（pickplace.run 的 rank）；每完成一项后对剩余
任务重新调用本函数（已放入的物体对剩余任务的阻挡与顺序无关，不计入）。
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

from motion import BODY_BACK, BODY_DEPTH, BODY_HALF, FINGER_LEN, FINGER_W, NEAR_MARGIN, TOP_MARGIN
from poses import CORRIDOR

DIFF_TIE = 0.15                    # 难度相差不足该值时视为同档（同档内按模型顺序）
SWITCH_COST = 0.25                 # 一次换臂（当前臂归位、重新拍摄头部图像，约 10~15 s）的代价；一对确定的阻挡（放入多半失败）为 1
BLOCK_FULL = 0.04                  # 释放区域的侵入深度达到该值时阻挡代价记满 1 m（pickplace.REL_RAISE_MAX：平放至多抬高 4 cm 避让相邻物体）
CARRY_FULL = 0.08                  # 搬运高度被抬高该值时代价记满 CARRY_W m（2026-12-02 实机：释放位 TCP 被抬到 28~36 cm 时逆解多数失败）
CARRY_W = 0.5                      # 搬运高度被抬高的代价权重（抬高不一定导致失败，相邻放置位避让剔除才是 12-02 的主要原因）
FLAT_TILT = math.radians(30.0)     # 平放释放时夹爪朝基座一侧的典型倾角（释放姿态的倾角候选至多 ±45°）
FINGER_REACH = 0.035               # 立起插入时两指（含所夹物体）在开合方向上的半宽 m（物体厚 1.5~3 cm + 两侧 OPEN_MARGIN + 指厚）
REL_RIM = 0.01                     # = pickplace.REL_RIM：松开时指尖高出该放置位沿口的距离 m
UPRIGHT_MARGIN = 0.01              # = pickplace.UPRIGHT_MARGIN：立起后物体下端在 TCP 下方的长度 = 半长 + 该值 m
DP_MAX = 12                        # 动态规划的任务数上限（2^n × 臂数 × n 次转移，12 件约 0.1 s）
EPS = 1e-9

REASONS = {"before": "模型声明的先后关系", "blocker": "相邻物体需先搬走", "tall": "周围的高物体先抓", "arm": "同一条臂的任务连续",
           "easy": "先易后难", "block": "减少托盘中的阻挡"}


def _dot2(p, q) -> float:
    return float(p[0]) * float(q[0]) + float(p[1]) * float(q[1]) + float(p[2]) * float(q[2])


def place_geom(dest: dict, slot: int, foot, top: float, upright: bool, long_: float, h_g: float) -> dict:
    """一项放进带模型托盘的任务的放置几何（任务的 "place"，block_cost 使用），坐标为托盘系的水平坐标（m），两条臂的任务可以直接比较。
    dest：该任务所用的臂基座系中的放置目标（dest.from_model：带 centre / axis / yaxis / rim_max）；slot：放置位序号；foot：物体在桌面上的
    位置（该臂基座系）；top：预计放入后的顶端高度（相对桌面）；upright：是否立起插入；long_：物体长边 m（立起后的竖直尺寸）；h_g：平放时
    TCP 在物体底面以上的高度 m。返回 {"tray", "slot", "foot": 格的开口, "top", "rim": 沿口最低处, "sweep": [扫过的区域, ...]}，
    区域的近似见文件开头。"""
    O, X, Y = dest["centre"], dest["axis"], dest["yaxis"]

    def tray(p) -> tuple:
        d = [float(p[i]) - float(O[i]) for i in range(3)]
        return _dot2(d, X), _dot2(d, Y)

    s = dest["slots"][slot]
    c = tray(s["centre"])
    a2 = (_dot2(s["axis"], X), _dot2(s["axis"], Y))
    na = math.hypot(*a2) or 1.0
    base = tray((0.0, 0.0, 0.0))
    u = (base[0] - c[0], base[1] - c[1])
    nu = math.hypot(*u) or 1.0
    u = (u[0] / nu, u[1] / nu)

    def along(d: float) -> tuple:
        return c[0] + d * u[0], c[1] + d * u[1]

    rim_h, floor = float(s["rim_h"]), float(s.get("floor_h") or 0.0)
    if upright:
        tcp = max(rim_h + REL_RIM + BODY_DEPTH, floor + 0.5 * float(long_) + UPRIGHT_MARGIN)
        sweep = [{"part": "fingers", "a": c, "b": along(FINGER_LEN), "r": FINGER_REACH + NEAR_MARGIN, "z": tcp - 0.5 * FINGER_W - NEAR_MARGIN,
                  "full": BLOCK_FULL, "w": 1.0},
                 {"part": "body", "a": along(FINGER_LEN), "b": along(FINGER_LEN + BODY_BACK), "r": BODY_HALF + NEAR_MARGIN,
                  "z": tcp - BODY_DEPTH - NEAR_MARGIN, "full": BLOCK_FULL, "w": 1.0}]
    else:
        tcp = max(rim_h + REL_RIM, floor + float(h_g))
        sweep = [{"part": "body", "a": c, "b": along(math.sin(FLAT_TILT) * (FINGER_LEN + BODY_BACK)), "r": BODY_HALF + NEAR_MARGIN,
                  "z": tcp + math.cos(FLAT_TILT) * FINGER_LEN - NEAR_MARGIN, "full": BLOCK_FULL, "w": 1.0}]
    sweep.append({"part": "carry", "a": tray(foot), "b": c, "r": CORRIDOR, "z": float(dest["rim_max"]), "full": CARRY_FULL, "w": CARRY_W})
    return {"tray": dest["name"], "slot": s.get("id", slot), "top": float(top), "rim": float(s.get("rim_lo", rim_h)), "sweep": sweep,
            "foot": {"c": c, "ax": (a2[0] / na, a2[1] / na), "hl": 0.5 * float(s["length"]), "hw": 0.5 * float(s["width"]),
                     "round": s.get("shape") == "round"}}


def _seg_box_dist(a, b, hl: float, hw: float) -> float:
    """线段 a–b 与以原点为中心、半长 hl × 半宽 hw 的轴对齐矩形之间的距离（相交为 0）。"""
    t0, t1, dx, dy = 0.0, 1.0, b[0] - a[0], b[1] - a[1]
    for p, q in ((-dx, a[0] + hl), (dx, hl - a[0]), (-dy, a[1] + hw), (dy, hw - a[1])):     # Liang–Barsky 裁剪
        if abs(p) < EPS:
            if q < 0:
                t0, t1 = 1.0, 0.0
                break
        else:
            t = q / p
            t0, t1 = (max(t0, t), t1) if p < 0 else (t0, min(t1, t))
    if t0 <= t1:
        return 0.0

    def pt_box(p) -> float:
        return math.hypot(max(abs(p[0]) - hl, 0.0), max(abs(p[1]) - hw, 0.0))

    def pt_seg(p) -> float:
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 < EPS else min(max(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2, 0.0), 1.0)
        return math.hypot(a[0] + t * dx - p[0], a[1] + t * dy - p[1])

    return min([pt_box(a), pt_box(b)] + [pt_seg((sx * hl, sy * hw)) for sx in (-1, 1) for sy in (-1, 1)])


def _seg_foot_dist(a, b, f: dict) -> float:
    """线段 a–b 与格的开口 f（place_geom 的 "foot"）之间的水平距离。"""
    c, ax = f["c"], f["ax"]

    def loc(p) -> tuple:
        d = (p[0] - c[0], p[1] - c[1])
        return d[0] * ax[0] + d[1] * ax[1], -d[0] * ax[1] + d[1] * ax[0]

    if f["round"]:
        return max(_seg_box_dist(loc(a), loc(b), 0.0, 0.0) - f["hl"], 0.0)
    return _seg_box_dist(loc(a), loc(b), f["hl"], f["hw"])


def block_cost(pi: Optional[dict], pj: Optional[dict]) -> float:
    """任务 i 先放入后对任务 j 的阻挡代价（0~1；pi / pj 为 place_geom 的结果，缺省为 0），判据见文件开头。"""
    if pi is None or pj is None or pi["tray"] != pj["tray"] or pi["slot"] == pj["slot"] or pi["top"] <= pi["rim"]:
        return 0.0
    h, worst = pi["top"] + TOP_MARGIN, 0.0
    for p in pj["sweep"]:
        if h > p["z"] and _seg_foot_dist(p["a"], p["b"], pi["foot"]) < p["r"]:
            worst = max(worst, p["w"] * min(1.0, (h - p["z"]) / p["full"]))
    return worst


def order_tasks(tasks: Sequence[dict], before: Sequence[Sequence[str]] = (), last_arm: Optional[str] = None) -> dict:
    """tasks：按模型顺序排列，每项 {"pick": 名称, "arm": 执行该项的臂或 None（不可达）, "blockers": [挡住手指落点的物体名称, ...],
    "after_tall": [须先抓的周围高物体名称, ...]（可选）, "difficulty": 难度（可选，0 起，越大越难）, "place": 放置几何（可选，place_geom）}。
    before：[[先, 后], ...]，元素为被抓物体的名称。last_arm：排序开始前刚使用过的臂（换臂代价从它算起）。

    返回 {"order": [任务下标, ...], "skipped": [{"task", "reason"}], "reordered": [{"task", "from", "to", "reason"}],
    "cost": {"total": 总代价, "switches": 换臂次数, "blocked": [{"first", "then", "cost"}]（该顺序中 B > 0 的各对，任务下标）}}；
    before 互相矛盾（成环）时抛出 ValueError，说明涉及的任务。"""
    names = [t["pick"] for t in tasks]
    idx = {n: i for i, n in enumerate(names)}
    live = [i for i, t in enumerate(tasks) if t.get("arm")]
    skipped = [{"task": i, "reason": "两条臂都不可达"} for i, t in enumerate(tasks) if not t.get("arm")]
    pre: dict = {i: {} for i in live}                      # 任务 → {前置任务: 规则}
    for a, b in before:
        if a in idx and b in idx and idx[a] in pre and idx[b] in pre:
            pre[idx[b]][idx[a]] = "before"
    # 前置任务被跳过的硬约束：后项同样不能执行
    changed = True
    while changed:
        changed = False
        for a, b in before:
            if a in idx and b in idx and idx[b] in pre and idx[a] not in pre:
                skipped.append({"task": idx[b], "reason": f"前置任务 {a} 不可执行"})
                del pre[idx[b]]
                for d in pre.values():
                    d.pop(idx[b], None)
                changed = True
    live = [i for i in live if i in pre]
    for i in live:
        for key in ("blockers", "after_tall"):
            for name in tasks[i].get(key) or ():
                j = idx.get(name)
                if j is not None and j in pre and j != i:
                    pre[i].setdefault(j, "blocker" if key == "blockers" else "tall")
    _break_cycles(pre, live, names)
    pos = {i: k for k, i in enumerate(live)}              # 任务下标 → 在 live 中的位置（即模型顺序中的名次）
    n = len(live)
    arm = [tasks[i]["arm"] for i in live]
    tier = [int(float(tasks[i].get("difficulty") or 0.0) / DIFF_TIE + 1e-9) for i in live]
    need = [sum(1 << pos[j] for j in pre[i]) for i in live]
    B = [[block_cost(tasks[i].get("place"), tasks[j].get("place")) for j in live] for i in live]
    step, rest = _plan(n, arm, need, B, last_arm)

    order, why, S, cur, switches, blocked = [], {}, 0, last_arm, 0, []
    while len(order) < n:
        ready = [j for j in range(n) if not S >> j & 1 and not need[j] & ~S]
        val = {j: step(S, cur, j) + rest(S | 1 << j, arm[j]) for j in ready}
        best = min(val.values())
        pick = min((j for j in ready if val[j] <= best + EPS), key=lambda j: (tier[j], j))
        first = min(j for j in range(n) if not S >> j & 1)  # 模型顺序中下一个未执行的任务
        if pick != first:
            if first not in val:
                why[live[first]] = REASONS[next(r for j, r in pre[live[first]].items() if not S >> pos[j] & 1)]
            elif val[first] > best + EPS:
                why[live[first]] = REASONS["arm" if cur is not None and arm[first] != cur and arm[pick] == cur else "block"]
            else:
                why[live[first]] = REASONS["easy"]
        blocked += [{"first": live[k], "then": live[pick], "cost": round(B[k][pick], 3)} for k in range(n) if S >> k & 1 and B[k][pick] > 0]
        switches += cur is not None and arm[pick] != cur
        order.append(live[pick])
        S, cur = S | 1 << pick, arm[pick]
    total = sum(x["cost"] for x in blocked) + SWITCH_COST * switches
    reordered = [{"task": i, "from": pos[i], "to": k, "reason": why.get(i, "其他任务调整后顺延")}
                 for k, i in enumerate(order) if pos[i] != k]
    return {"order": order, "skipped": skipped, "reordered": reordered,
            "cost": {"total": round(total, 3), "switches": switches, "blocked": blocked}}


def _plan(n: int, arm: list, need: list, B: list, last_arm: Optional[str]) -> tuple:
    """返回 (step, rest)：step(S, 当前臂, j) 为已放入集合 S（位掩码）之后接着做 j 的代价（S 中各项对 j 的阻挡 + 换臂）；rest(S, 当前臂) 为
    从状态 (S, 当前臂) 做完其余任务的最小代价，n ≤ DP_MAX 时按动态规划精确求出。n > DP_MAX 时 rest 为 0，step 另加 j 对其余未放入任务的
    阻挡之和（逐步贪心的前瞻项）。"""
    def sw(cur: Optional[str], j: int) -> float:
        return SWITCH_COST if cur is not None and cur != arm[j] else 0.0

    if n > DP_MAX:
        def greedy(S: int, cur: Optional[str], j: int) -> float:
            return sum(B[k][j] for k in range(n) if S >> k & 1) + sw(cur, j) + \
                sum(B[j][k] for k in range(n) if k != j and not S >> k & 1)
        return greedy, lambda S, a: 0.0
    arms = sorted(set(arm))
    ai = [arms.index(a) for a in arm]
    full = (1 << n) - 1
    inc = [[0.0] * n]                                       # inc[S][j] = Σ_{k∈S} B[k][j]
    for S in range(1, full + 1):
        low = S & -S
        k, prev = low.bit_length() - 1, inc[S ^ low]
        inc.append([prev[j] + B[k][j] for j in range(n)])

    def step(S: int, cur: Optional[str], j: int) -> float:
        return inc[S][j] + sw(cur, j)

    INF = float("inf")
    f = [None] * (full + 1)
    f[full] = [0.0] * len(arms)
    for S in range(full - 1, 0, -1):
        row = []
        for a in range(len(arms)):
            best = INF
            for j in range(n):
                if S >> j & 1 or need[j] & ~S:
                    continue
                nxt = f[S | 1 << j]
                v = inc[S][j] + (SWITCH_COST if ai[j] != a else 0.0) + nxt[ai[j]]
                if v < best:
                    best = v
            row.append(best)
        f[S] = row

    def rest(S: int, a: str) -> float:
        return f[S][arms.index(a)]

    return step, rest


def _break_cycles(pre: dict, live: list, names: list) -> None:
    """先后关系成环时逐个放弃环中的阻挡物 / 周围的高物体两类先后关系（原地修改 pre），直到无环；环中只有 before 时抛出 ValueError。"""
    while True:
        done, grew = set(), True
        while grew:
            grew = False
            for i in live:
                if i not in done and all(j in done for j in pre[i]):
                    done.add(i)
                    grew = True
        if len(done) == len(live):
            return
        cyc = _cycle(pre, min(i for i in live if i not in done), done)
        soft = next(((i, j) for i, j in cyc if pre[i][j] != "before"), None)
        if soft is None:
            raise ValueError(f"先后关系互相矛盾，涉及任务：{[names[i] for i in live if i not in done]}")
        del pre[soft[0]][soft[1]]


def _cycle(pre: dict, start: int, done: set) -> list:
    """没有可选任务时（每个未完成的任务都有未完成的前置任务），从 start 沿“未完成的前置任务”走到重复为止，返回途经的环
    [(任务, 其前置任务), ...]。"""
    seen, path, x = {}, [], start
    while x not in seen:
        seen[x] = len(path)
        y = next(j for j in pre[x] if j not in done)
        path.append((x, y))
        x = y
    return path[seen[x]:]
