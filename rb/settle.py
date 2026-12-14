"""落定模型：物体在格的上方或格内被松开之后的最终姿态（准静态刚体近似）。只做几何计算，不依赖机械臂与标定，可单独测试：

    cd rb && uv run --no-project --python 3.11 --with numpy --with pytest python -m pytest test_settle.py -q

坐标系（格系）：原点为格开口中心在桌面上的垂足，x 沿格的长边、y 沿短边、z 为桌面法向（向上）；高度均相对桌面。

    settle(slot, size, R, centre, round_body=False) → 结果字典

| 输入 | 含义 |
|---|---|
| slot | 格：{"shape": "rect" / "round", "length", "width"（圆格取 length 为直径）, "rim_h": 沿口高度, "rim_lo": 沿口最低处（可缺省）, "floor_h": 内底高度（None：未知）, "rim_plane": 沿口所在的平面 (r0, gx, gy)（可缺省：沿口各处的高度 = r0 + gx × x + gy × y，x、y 为格系水平坐标 m；dest.from_model 由模型的开口边线拟合）}，即 dest.py 的放置位 |
| size | 物体外形沿自身三个轴的尺寸 m（长方体）；round_body 为 True 时按圆柱计：最接近竖直的轴为圆柱轴线，直径取其余两个尺寸中较大者。圆格中的长方体按截面的外接圆计 |
| R, centre | 松开瞬间物体的姿态（3 × 3，各列为物体三个轴在格系中的方向）与外形中心的位置（格系） |

| 结果的 state | 含义 | entered |
|---|---|---|
| "upright" | 回正：以最先着地的棱为支点转回，底面落在内底上 | True |
| "leaning" / "flat" | 斜靠在格壁（或沿口）上，倾角 lean（上界）~ lean_min；倾角 ≥ 80° 记为倒在格内（flat）。"com_out" ≤ 0 时重心在开口之内（可接受，见 acceptable） | True |
| "on_rim" | 搭在沿口上：底面的一部分在开口以外，或下落途中侧面先碰到沿口且重心已越过沿口 | False |
| "out" | 翻出：重心在开口以外，或斜靠在沿口上时重心越过沿口 | False |
| "blocked" | 松开时的位姿已与格壁干涉（输入不可实现） | False |

结果另含："top" 落定后顶端高度的上界；"overhang" 落定后物体在沿口以上伸出开口的水平距离（≤ 0 时物体全部在开口的竖直柱体内）；
"com_out" 斜靠时重心（外形中心）的水平位置越出开口的距离（已含 COM_MARGIN；≤ 0：重心在开口之内。回正为 −inf）；
"lean" / "lean_min" 落定后长轴偏离竖直的角度范围 rad；"drop" 松开后竖直下落的距离；"R" / "centre" 落定后的位姿（未进格时为松开时的位姿）；
"planes" 各竖直平面内的分析；"sect" 垂直于长轴的截面的两个尺寸 m；"why" 说明。

落定后的登记（run 的 placed_entry / top_check）：registered(res, slot) 给出登记为障碍物时的范围（顶端取各可能姿态中的最高者，占地不超出该格
的开口）；candidates(res, slot) 列出各候选状态及其顶端（模型判定的状态，以及站不住的细长件滑倒后沿格壁斜躺的各状态，见 lying）；
choose(cands, top_meas) 按放入后图像测得的顶端在候选状态中选择。

假设（准静态，不模拟弹跳与惯性）：
  1. 松开后物体保持姿态竖直下落，直到最低的棱碰到内底，或倾斜一侧的侧面碰到沿口。
  2. 物体的“长轴”取最接近竖直的一个轴；倾斜分解到竖直平面内分析：矩形格按沿长边、沿短边两个平面分别分析（各自的倾斜分量、物体截面在该
     方向上的跨度），圆格按倾斜方向所在的一个平面分析（平面内的半开口按物体垂直于该平面的半宽缩减）。两个平面互不影响。
  3. 重心在外形中心。着地后以最低的棱为支点：重心的水平位置在支承面以内（H × sinθ ≤ RIGHT_FRAC × w × cosθ，H 为长轴尺寸、w 为截面在该
     平面内的宽度）时转回直立，支点不滑动；否则继续朝倾斜一侧倒，直到侧面碰到沿口（物体高于格深）或顶端的棱碰到格壁（物体矮于格深）。
  4. 斜靠时支点是否沿内底滑动取决于摩擦，不作假设：倾角的下界按支点不滑动计，上界按支点滑到对侧底棱碰到对侧格壁计；顶端高度取该范围内的
     最大值。
  5. 下落途中侧面先碰到沿口：重心仍在开口以内时物体沿沿口滑入格内（倾角因沿口的推动而减小的量不作假设，回正判据仍按松开时的倾角，
     偏严）；重心已越过沿口时搭在沿口上。
  6. 内底未知（floor_h 为 None）时按“物体停在松开时的高度（不高于沿口）”计：顶端高度为上界，倾角不随继续下落而更新。

  7. 松开时是否已与格壁干涉（blocked）按三维外形判定（_wall_excess）：物体外形（长方体；圆柱按外接长方体）低于沿口平面的部分须全部在开口
     以内。沿口各处的高度按 rim_plane（没有时为 rim_h）。此前按两个竖直平面分别用“截面在该方向上的投影宽度”与最高沿口 rim_h 判定：
     2026-11-19 穷举基准的 387 个构型中 244 个被判为干涉，其中 110 个确实越过格壁平面 2 mm 以上（基准自身的缺陷：格间壁厚 3.5 mm，
     独立判定的“进入深度”至多为壁厚的一半，不超过它的 2 mm 容差）；其余 134 个中 85 个是因为把倾斜一侧的格壁按最高沿口计（tray7 的顶面
     是斜面，同一格的沿口相差 12~22 mm）、12 个来自平面分解的投影宽度、37 个只差开口每侧扣除的 2 mm 安全余量（调用方的余量，保留）。

合成世界的独立判定（test_judge.settle）用另一条规则（一律转正后竖直下落到支撑面，不模拟斜靠与翻出），与本模型互不引用。
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from vec3 import cross3

RIGHT_FRAC = 0.8                  # 回正判据中支承半宽的折减：重心的水平位置须在支点以内 (1 − RIGHT_FRAC) × 半宽以上才判为回正。尺寸估计误差
                                  # （手工实测 ±3 mm，闭环估计约 ±5 mm，相对 3~7 cm 的截面宽度约 10%）与重心偏离外形中心（约 10%）各占一半
COM_MARGIN_MIN = 0.003            # 斜靠时重心距开口边界（格壁平面）至少该距离 m，或至少为“重心因倾斜产生的水平偏移”的 (1 − RIGHT_FRAC) 倍（取较大者）：
                                  # 与回正判据相同的尺寸与重心位置误差
FLAT_ANGLE = np.radians(80.0)     # 斜靠的倾角上界不小于该值时记为倒在格内（flat）
_EPS = 1e-6
_ORDER = ("upright", "leaning", "flat", "on_rim", "out", "blocked")     # 两个平面的结果合并时取靠后者


def _rot_to(u, v) -> np.ndarray:
    """把单位向量 u 转到单位向量 v 的最小转动。"""
    u, v = np.asarray(u, float), np.asarray(v, float)
    ax, c = cross3(u, v), float(u @ v)
    s = float(np.linalg.norm(ax))
    if s < 1e-12:
        return np.eye(3)
    k = ax / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def _plane(a: float, rim: float, rim_lo: float, floor: float, w: float, H: float, xb: float, zb: float, th: float, exact: bool = False) -> dict:
    """一个竖直平面内的分析。格壁在 x = ±a，沿口高 rim（斜靠时的格深按 rim_lo），内底高 floor；物体截面为 w × H 的矩形，底边中点在 (xb, zb)，
    长轴偏离竖直 th（带符号，正值为顶端偏向 +x）。exact：松开时是否与格壁干涉已由三维外形判定为否（settle 的 _wall_excess），本平面内
    按投影宽度的同类判定不再作为依据。返回 {"state", "lean", "lean_min"（带符号）, "x"（落定后底边中点）, "top", "overhang", "com_out",
    "drop", "w", "why"}。"""
    sg = 1.0 if th >= 0 else -1.0
    th, xb = abs(float(th)), sg * float(xb)                  # 镜像到“顶端偏向 +x”
    c, s, t = np.cos(th), np.sin(th), np.tan(th)
    xp, zp = xb + 0.5 * w * c, zb - 0.5 * w * s              # 倾斜一侧的底棱（最低）
    xm, zm = xb - 0.5 * w * c, zb + 0.5 * w * s              # 另一侧的底棱
    xcom = xb + 0.5 * H * s
    out = {"state": "blocked", "lean": sg * th, "lean_min": sg * th, "x": sg * xb, "top": max(zp + H * c + w * s, zm + H * c), "overhang": 0.0,
           "com_out": -np.inf, "drop": 0.0, "w": float(w), "why": ""}

    def done(state: str, why: str, **kw) -> dict:
        out.update(state=state, why=why, **kw)
        return out

    if w > 2 * a + _EPS and not (exact and zp < rim):         # exact：投影宽度大于开口而三维外形在开口以内（斜向放入）时继续分析
        return done("blocked" if zp < rim else "on_rim", f"截面宽 {w * 1e3:.0f} mm 大于开口 {2 * a * 1e3:.0f} mm")
    for x_, z_, side in ((xp, zp, 1.0), (xm, zm, -1.0)):     # 底面须整体在开口以内
        if side * x_ > a + _EPS:
            if z_ < rim - _EPS:
                if exact:
                    continue
                return done("blocked", "松开时底棱已在格壁以内（低于沿口、在开口以外）")
            return done("out" if abs(xcom) > a else "on_rim", "底面的一部分在开口以外" + ("，重心在开口以外" if abs(xcom) > a else ""))
    if not exact and zp < rim and xp + min(rim - zp, H * c) * t > a + _EPS:
        return done("blocked", "松开时倾斜一侧的侧面已越过格壁")
    floor = min(float(floor), zp)
    depth, depth_lo = max(rim - floor, 0.0), max(min(rim_lo, rim) - floor, 0.0)
    out["drop"] = zp - floor
    th1 = th                                                 # 着地时的倾角
    if xp + min(depth, H * c) * t > a + _EPS:                # 下落途中侧面先碰到沿口
        if xcom > a - _EPS:
            return done("on_rim", "下落途中侧面碰到沿口时重心已越过沿口", top=max(out["top"], rim + H * c))
        # 重心在开口以内：物体沿沿口滑入格内。沿口的推动会使倾角减小，减小多少取决于支点是否滑动，不作假设：回正判据仍按松开时的倾角

    def lean_at(xpiv: float) -> float:
        """支点在 xpiv 时斜靠的倾角：侧面靠沿口（物体高于格深），否则顶端的棱靠格壁。"""
        room = max(a - xpiv, 0.0)
        tl = float(np.arctan2(room, depth_lo)) if depth_lo > _EPS else 0.5 * np.pi
        if H * np.cos(tl) < depth_lo:
            tl = float(np.arcsin(min(room / H, 1.0)))
        return tl

    if H * np.sin(th1) <= RIGHT_FRAC * w * np.cos(th1):      # 重心在支承面以内：转回直立
        xf = float(np.clip(xp - 0.5 * w, -a + 0.5 * w, a - 0.5 * w))
        return done("upright", "回正落到内底", lean=0.0, lean_min=0.0, x=sg * xf, top=floor + H)
    t_a = max(lean_at(xp), th1)                              # 支点不滑动
    t_b = t_a
    for _ in range(30):                                      # 支点滑到对侧底棱碰到对侧格壁
        t_b = max(lean_at(min(xp, -a + w * np.cos(t_b))), t_a)
    xp_b = min(xp, -a + w * np.cos(t_b))
    if xp + 0.5 * H * np.sin(t_a) - 0.5 * w * np.cos(t_a) > a and floor + 0.5 * H * np.cos(t_a) > rim_lo:
        return done("out", "斜靠在沿口上时重心越过沿口", lean=sg * t_b, lean_min=sg * t_a, top=max(out["top"], rim + H))
    grid = np.linspace(t_a, t_b, 16)
    top = floor + float(np.max(H * np.cos(grid) + w * np.sin(grid)))
    over, com = 0.0, -np.inf
    for tl, xv in ((t_a, xp), (t_b, xp_b)):
        if floor + H * np.cos(tl) > rim_lo:
            over = max(over, xv + H * np.sin(tl) - a)
        # 重心（外形中心）的水平位置相对倾斜一侧格壁平面的越出量，含余量（见 COM_MARGIN_MIN）
        lever = 0.5 * H * np.sin(tl)
        com = max(com, xv + lever - 0.5 * w * np.cos(tl) + max(COM_MARGIN_MIN, (1.0 - RIGHT_FRAC) * lever) - a)
    state = "flat" if t_b >= FLAT_ANGLE else "leaning"
    return done(state, f"斜靠在格壁上，倾角 {np.degrees(t_a):.0f}°~{np.degrees(t_b):.0f}°", lean=sg * t_b, lean_min=sg * t_a,
                x=sg * (xp_b - 0.5 * w * np.cos(t_b)), top=top, overhang=float(over), com_out=float(com))


def _rim_plane(slot: dict) -> tuple:
    """格的沿口平面 (r0, gx, gy)：slot["rim_plane"]，没有时为水平面 rim_h。"""
    p = slot.get("rim_plane")
    return (float(slot["rim_h"]), 0.0, 0.0) if p is None else (float(p[0]), float(p[1]), float(p[2]))


def _wall_excess(slot: dict, ends: np.ndarray) -> float:
    """物体外形低于沿口平面的部分在水平方向上越出开口的最大距离 m（≤ 0：全部在开口以内）。ends：(k, 2, 3)，外形沿长轴方向的各条棱
    （长方体 4 条；圆柱取圆周上均匀分布的母线）的下端与上端（格系）。外形与“沿口平面以下”的半空间都是凸的：交集的极点在各条棱的端点
    （低于平面者）或棱与平面的交点上，只检查这些点。"""
    r0, gx, gy = _rim_plane(slot)
    pts = []
    for p_lo, p_hi in ends:
        f_lo, f_hi = (float(p[2] - (r0 + gx * p[0] + gy * p[1])) for p in (p_lo, p_hi))     # 相对沿口平面的高度
        pts += [p for p, f_ in ((p_lo, f_lo), (p_hi, f_hi)) if f_ < 0]
        if f_lo * f_hi < 0:
            pts.append(p_lo + (f_lo / (f_lo - f_hi)) * (p_hi - p_lo))
    if not pts:
        return -np.inf
    P = np.array(pts)
    if slot.get("shape") == "round":
        return float(np.max(np.hypot(P[:, 0], P[:, 1])) - 0.5 * float(slot["length"]))
    return float(max(np.max(np.abs(P[:, 0])) - 0.5 * float(slot["length"]), np.max(np.abs(P[:, 1])) - 0.5 * float(slot["width"])))


def settle(slot: dict, size, R, centre, round_body: bool = False) -> dict:
    """物体松开后的落定结果，见模块说明。"""
    size = np.asarray(size, float)
    R, centre = np.asarray(R, float), np.asarray(centre, float)
    z = np.array([0.0, 0.0, 1.0])
    k = int(np.argmax(np.abs(R[2])))
    u = R[:, k] * (1.0 if R[2, k] >= 0 else -1.0)            # 长轴（指向上端）
    H = float(size[k])
    i, j = [m for m in range(3) if m != k]
    Rm = _rot_to(u, z)
    ei, ej = Rm @ R[:, i], Rm @ R[:, j]                      # 转正后截面的两个方向（水平）
    dia = float(max(size[i], size[j]))

    def ext(d) -> float:
        return dia if round_body else float(size[i] * abs(ei @ d) + size[j] * abs(ej @ d))

    pb = centre - 0.5 * H * u                                # 底面中心
    rim = float(slot["rim_h"])
    rim_lo = float(slot.get("rim_lo", rim))
    corners = np.array([centre + R @ (0.5 * size * np.array(sg)) for sg in ((sa, sb, sc) for sa in (-1, 1) for sb in (-1, 1) for sc in (-1, 1))])
    r0, gx, gy = _rim_plane(slot)
    if round_body:                                          # 圆柱：圆周上 32 条母线
        ring = [0.5 * dia * (np.cos(t_) * R[:, i] + np.sin(t_) * R[:, j]) for t_ in np.linspace(0.0, 2 * np.pi, 32, endpoint=False)]
    else:
        ring = [0.5 * (sa * size[i] * R[:, i] + sb * size[j] * R[:, j]) for sa in (-1, 1) for sb in (-1, 1)]
    excess = _wall_excess(slot, np.array([[pb + v, pb + H * u + v] for v in ring]))
    low0 = float(pb[2] - 0.5 * dia * np.hypot(u[0], u[1])) if round_body else float(corners[:, 2].min())     # 松开时的最低点
    floor = float(slot["floor_h"]) if slot.get("floor_h") is not None else min(low0, rim)
    planes = []                                             # (平面的水平方向, 半开口, 倾斜分量, 物体截面在该方向上的宽度)
    if slot.get("shape") == "round":
        # 圆格：长方体按截面的外接圆计（与选格判据相同：对角线放得进圆形开口），平面取倾斜方向；物体中线偏离该平面时半开口相应缩小
        hz = np.array([u[0], u[1], 0.0])
        d = hz / np.linalg.norm(hz) if np.linalg.norm(hz) > 1e-9 else np.array([1.0, 0.0, 0.0])
        a = max(0.5 * float(slot["length"]) - abs(float(pb @ cross3(z, d))), 0.0)
        planes.append((d, a, float(np.arctan2(float(u @ d), float(u[2]))), dia if round_body else float(np.hypot(size[i], size[j]))))
    else:
        for d, a in ((np.array([1.0, 0.0, 0.0]), 0.5 * float(slot["length"])), (np.array([0.0, 1.0, 0.0]), 0.5 * float(slot["width"]))):
            planes.append((d, a, float(np.arctan2(float(u @ d), float(u[2]))), ext(d)))
    res = []
    for d, a, th, w in planes:
        zb = float(pb[2]) - 0.5 * sum(w2 * abs(float(np.sin(t2))) for q, _, t2, w2 in planes if q is not d)   # 另一平面的倾斜使底面中心高于最低棱
        # 该平面内倾斜一侧的格壁：沿口高度取该壁上的最高处（下落途中侧面是否先碰到沿口），斜靠时的格深取该壁上的最低处
        if slot.get("rim_plane") is not None:
            sg_ = 1.0 if th >= 0 else -1.0
            perp = cross3(z, d)
            g_d, g_p = gx * d[0] + gy * d[1], gx * perp[0] + gy * perp[1]
            b_half = 0.0 if slot.get("shape") == "round" else 0.5 * float(slot["width"] if abs(d[0]) > 0.5 else slot["length"])
            mid = r0 + sg_ * a * g_d
            rim_p, lo_p = mid + abs(g_p) * b_half, min(mid - abs(g_p) * b_half, rim_lo if slot.get("shape") == "round" else np.inf)
        else:
            rim_p, lo_p = rim, rim_lo
        res.append(dict(_plane(a, rim_p, lo_p, floor, w, H, float(pb @ d), zb, th, exact=True), dir=d))
    state = "blocked" if excess > _EPS else max((r["state"] for r in res), key=_ORDER.index)
    entered = state in ("upright", "leaning", "flat")
    out = {"state": state, "entered": entered, "planes": [{k_: (v.tolist() if isinstance(v, np.ndarray) else v) for k_, v in r.items()} for r in res],
           "why": "；".join(r["why"] for r in res if r["state"] == state), "floor": floor, "H": H, "com_out": -np.inf,
           "wall_excess": float(excess), "sect": [dia, dia] if round_body else [float(size[i]), float(size[j])]}
    if excess > _EPS:
        out["why"] = f"松开时物体低于沿口的部分越出开口 {excess * 1e3:.1f} mm（与格壁干涉）"
    if not entered:
        out.update(R=R, centre=centre, top=max([float(corners[:, 2].max())] + [float(r["top"]) for r in res if r["state"] == state]),
                   lean=float(np.arccos(np.clip(u[2], -1, 1))), lean_min=float(np.arccos(np.clip(u[2], -1, 1))), overhang=0.0, drop=0.0)
        return out
    uf = z.copy()
    lean_lo = 0.0
    for r in res:
        uf = uf + np.tan(r["lean"]) * r["dir"]
        lean_lo = float(np.hypot(lean_lo, abs(r["lean_min"])))
    uf /= np.linalg.norm(uf)
    Rf = _rot_to(u, uf) @ R
    lift = sum(0.5 * r["w"] * abs(float(np.sin(r["lean"]))) for r in res)
    pbf = np.array([0.0, 0.0, floor + lift])
    if slot.get("shape") == "round":
        d = res[0]["dir"]
        pbf += res[0]["x"] * d + float(pb @ cross3(z, d)) * cross3(z, d)
    else:
        pbf += res[0]["x"] * res[0]["dir"] + res[1]["x"] * res[1]["dir"]
    out.update(R=Rf, centre=pbf + 0.5 * H * uf, top=max(float(r["top"]) for r in res), lean=float(np.arccos(np.clip(uf[2], -1, 1))),
               lean_min=lean_lo, overhang=max(float(r["overhang"]) for r in res), drop=max(low0 - floor, 0.0),
               com_out=max(float(r["com_out"]) for r in res))
    return out


STAND_ANGLE = np.radians(15.0)    # 落定后直立的物体在某个方向上“站得住”的判据：朝该方向偏 STAND_ANGLE 仍满足回正判据（H × sin ≤ RIGHT_FRAC × w × cos，
                                  # 即截面宽 / 长 ≥ 约 0.33）。不满足时（薄而高，松开时的余速、之后的轻微碰动即可使它倒向格壁）按“可能斜靠”登记


def _steady(r: dict, H: float) -> bool:
    """registered / candidates 共用：该竖直平面内回正且站得住（见 STAND_ANGLE）。"""
    return r["state"] == "upright" and H * np.sin(STAND_ANGLE) <= RIGHT_FRAC * float(r["w"]) * np.cos(STAND_ANGLE)


def registered(res: dict, slot: dict, margin: float = 0.01) -> dict:
    """落定后的物体登记为障碍物时的范围（格系）：{"top": 顶端高度上界, "cx", "cy": 占地中心, "lx", "ly": 占地沿格长边 / 短边的尺寸,
    "over": 沿口以上伸出该格开口的最大距离 m, "reach": [−x, +x, −y, +y] 各侧沿口以上伸出开口的距离 m}。只用于已进格的结果（res["entered"]）。
    按 res 的各竖直平面分别确定：
      该方向上回正且站得住（见 STAND_ANGLE）：占地取落定后截面在该方向上的范围，两侧各加 margin，不超出开口；顶端不因该方向增加。
      该方向上斜靠 / 倒在格内，或回正但站不住：占地取该方向的整个开口；顶端取该方向上各可能倾角中的最高者（H × cosθ + w × sinθ 的最大值，
      不超过 hypot(H, w)，不低于直立时的 H：斜靠的倾角下界按支点不滑动计，实际可能更直）。
    占地一律不超出该格的开口（2026-11-25 起）。斜靠且上端越过倾斜一侧格壁的沿口（_plane 的 overhang > 0：上端高于该侧格壁的沿口最低处）时，
    伸出的距离记在 "over" / "reach"（倾斜一侧）中，不再并入占地：障碍物是“占地 + 高度上界”的柱体，没有高度下界，并入占地后伸出的部分一直
    延伸到桌面，相邻格的整个边缘地带在任何高度都被占用。2026-11-25 实机：细长遥控器（145 × 35 × 13 mm）立起放进 3 号格（81.5 × 77.5 mm）
    判为斜靠，占地登记 9.9 × 10.2 cm，盖住相邻的 0 号格与 4 号格的边缘，而它实际已滑倒斜躺。伸出的部分只在沿口以上存在：由释放高度处理
    （pickplace.slot_place 的 near_lift：夹爪在这一范围上方时须高出该物体的登记顶端），见 dest.placed_obstacle 的 "reach"。
    圆格取整个开口。顶端 = 内底 + 各方向中的最高者，不另加余量（调用方按统一的余量登记）。"""
    A, B = float(slot["length"]), float(slot["width"] if slot.get("shape") != "round" else slot["length"])
    H, floor = float(res["H"]), float(res["floor"])
    out = {"top": floor + H, "cx": 0.0, "cy": 0.0, "lx": A, "ly": B, "over": 0.0, "reach": [0.0, 0.0, 0.0, 0.0]}
    for r in res["planes"]:
        w = float(r["w"])
        steady = _steady(r, H)
        if not steady:
            out["top"] = max(out["top"], floor + float(np.hypot(H, w)) if r["state"] == "upright" else float(r["top"]))
        k, full = ("x", A) if abs(float(r["dir"][0])) > 0.5 else ("y", B)
        over = max(float(r.get("overhang", 0.0)), 0.0) if r["state"] in ("leaning", "flat") else 0.0
        out["over"] = max(out["over"], over)
        if slot.get("shape") == "round":
            out["reach"] = [max(v, over) for v in out["reach"]]
            continue
        if over > 0:                                        # 倾斜一侧沿口以上伸出开口
            i_ = (0 if k == "x" else 2) + (1 if float(r["lean"]) >= 0 else 0)
            out["reach"][i_] = max(out["reach"][i_], over)
        if steady:
            lo, hi = max(float(r["x"]) - 0.5 * w - margin, -0.5 * full), min(float(r["x"]) + 0.5 * w + margin, 0.5 * full)
        else:
            lo, hi = -0.5 * full, 0.5 * full
        out["c" + k], out["l" + k] = 0.5 * (lo + hi), hi - lo
    return out


LIE_COM_MARGIN = 0.0              # 斜躺时重心（外形中心）越过所靠格壁的沿口不超过该值 m 才是格内的稳定状态（否则物体翻出格外，由 slot_check 核对所在的格）


def _lie(H: float, p: float, run: float, depth: float) -> Optional[dict]:
    """一个竖直平面内的斜躺：长 H、平面内厚 p 的矩形截面，下端面的一条棱抵在一侧格壁的底角，物体倒向对侧。run：两侧格壁的间距；depth：
    对侧格壁的沿口相对内底的高度。返回 {"lean": 长轴偏离竖直的角度 rad, "end": 朝下一面的上端相对内底的高度（物体任何部分的顶端都不低于它）,
    "top": 外形最高角点相对内底的高度, "over": 沿口以上伸出对侧格壁的距离（≤ 0：没有伸出）, "rest": "floor" / "wall" / "rim"}；重心越过
    沿口（会翻出格外）时返回 None。
      H ≤ run：平躺在内底上（"floor"），end = top = p。
      否则先按上端的棱抵在对侧格壁上求倾角（H × sinθ + p × cosθ = run，"wall"）；该处高于沿口（H × cosθ > depth）时改为朝下一面搭在
      沿口上（depth × tanθ + p × cosθ = run，"rim"），上端越过格壁伸出 H × sinθ + p × cosθ − run。"""
    if H <= run:
        return {"lean": 0.5 * np.pi, "end": float(p), "top": float(p), "over": float(H - run), "rest": "floor"}

    def solve(f) -> float:                                   # f 在 (0, 90°) 上单调增：二分求 f(θ) = run
        lo, hi = 0.0, 0.5 * np.pi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < run else (lo, mid)
        return 0.5 * (lo + hi)

    if p >= run:
        return None
    th = solve(lambda t: H * np.sin(t) + p * np.cos(t)) if H > p else 0.0
    rest = "wall"
    if H * np.cos(th) > depth:
        th, rest = solve(lambda t: depth * np.tan(t) + p * np.cos(t)), "rim"
        if 0.5 * (H * np.sin(th) + p * np.cos(th)) > run + LIE_COM_MARGIN:
            return None
    return {"lean": float(th), "end": float(H * np.cos(th)), "top": float(H * np.cos(th) + p * np.sin(th)),
            "over": float(H * np.sin(th) + p * np.cos(th) - run), "rest": rest}


def lying(slot: dict, H: float, sect, tol: float = 0.0) -> list:
    """细长件滑倒后沿格壁斜躺的各候选状态（立起放入、站不住的物体除“回正 / 斜靠格壁”之外的结果）：下端沿内底滑到一侧格壁的底角，物体倒向
    对侧，上端抵在对侧格壁上（整件在沿口以下），或朝下一面搭在对侧格壁的沿口上（上端越过沿口伸出）。只按格的内尺寸（开口长、宽，各侧格壁
    的沿口高度，内底）与物体尺寸计算，与松开时的位姿无关（滑倒过程中物体绕竖直轴转到沿格壁的方向）。

    H：物体长边 m；sect：截面的两个尺寸 m。物体以较宽的一面朝下（平面内厚 p 取截面中较小者，另一个尺寸 q 须放得进垂直方向的开口；放不进
    时两者互换）。矩形格按倒向 +x、−x、+y、−y 四侧格壁各给一项；截面较窄、沿开口对角线能躺得更低（对角线 − q 大于开口长边）时另给一项
    "diag"；圆格只有一项 "r"（两侧格壁的间距：下界按直径，上界按 q 宽的两条弦之间的距离）。内底未知的格返回空列表。每项：
      {"state": "slid", "wall": 所靠的格壁, "rest": "floor" 平躺在内底上（顶端上界取截面中较大的尺寸）/ "wall" 上端抵在格壁上 / "rim" 搭在沿口上, "lean_deg",
       "top_lo": 顶端高度的下界（相对桌面）= 内底 + 朝下一面的上端高度，按该侧格壁沿口的最低处计（物体的端部无论是否倒圆，顶端都不低于它）,
       "top": 顶端高度的上界 = 内底 + 外形最高角点的高度，按该侧格壁沿口的最高处计, "over": 沿口以上伸出该侧格壁的距离 m（没有伸出为 0）}。
    各侧格壁的沿口高度范围取 rim_plane 在该格壁上的最低、最高处（限制在 rim_lo ~ rim_h 以内）；没有 rim_plane 时各侧都取 rim_lo ~ rim_h。
    2026-11-25 实机：细长遥控器（145 × 35 × 13 mm）立起放进 3 号格（81.5 × 77.5 mm，沿口 101~113 mm，内底 3.8 mm）后滑倒，搭在一侧沿口上：
    本模型的顶端 12.2~13.4 cm（图像测得 12.0 cm），登记值为按“斜靠”计的 17.1 cm；灰色眼镜盒（161 × 62 × 33 mm）在 1 号格
    （123 × 77.5 mm，沿口 85~102 mm）沿长边斜躺、一端搭在前沿口上并伸出托盘：顶端 10.5~14.0 cm（测得 10.5 cm），登记值 16.9 cm。
    电视遥控器（200 × 48 × 20 mm）在 4 号格（81.5 × 77.5 mm）里斜躺时顶端也不低于 17 cm：不可能低到沿口附近。"""
    if slot.get("floor_h") is None:
        return []
    floor = float(slot["floor_h"])
    rim_h = float(slot["rim_h"])
    rim_lo = float(slot.get("rim_lo", rim_h))
    p0, q0 = sorted(float(v) for v in sect)
    H = float(H)
    walls = []                                               # (名称, 两侧格壁的间距, 垂直方向的开口, 沿口最低处, 沿口最高处)
    if slot.get("shape") == "round":
        D = float(slot["length"])
        walls.append(("r", None, D, rim_lo, rim_h))
    else:
        A, B = float(slot["length"]), float(slot["width"])
        pl = _rim_plane(slot) if slot.get("rim_plane") is not None else None
        for name, run, cross, sg, kx in (("+x", A, B, 1.0, True), ("-x", A, B, -1.0, True), ("+y", B, A, 1.0, False), ("-y", B, A, -1.0, False)):
            if pl is None:
                lo, hi = rim_lo, rim_h
            else:
                r0, gx, gy = pl
                mid = r0 + sg * 0.5 * run * (gx if kx else gy)
                dv = 0.5 * cross * abs(gy if kx else gx)
                lo, hi = float(np.clip(mid - dv, rim_lo, rim_h)), float(np.clip(mid + dv, rim_lo, rim_h))
            walls.append((name, run, cross, lo, hi))
        walls.append(("diag", None, None, rim_lo, rim_h))
    out = []
    for name, run, cross, lo, hi in walls:
        run_hi = None                                        # 求顶端上界时所用的格壁间距（缺省与 run 相同）
        if name == "r":
            # 圆格：下界按直径计（圆柱形的物体在过轴线的竖直平面内与格壁接触）；上界按 q 宽的弦之间的距离计（扁平的物体以宽面的两条棱
            # 接触格壁），该距离放不下厚度 p 时仍按直径
            p, q = (p0, q0) if q0 < cross - tol else (q0, p0)
            if q >= cross - tol:
                continue
            run = cross
            chord = float(np.sqrt(cross * cross - q * q))
            run_hi = chord if p < chord else cross
        elif name == "diag":
            A, B = float(slot["length"]), float(slot["width"])
            p, q = p0, q0
            run = float(np.hypot(A, B)) - q                  # q 宽的条带沿对角线放置时可用的长度（偏长：只用于给出更低的下界）
            if run <= max(A, B) + 1e-9:
                continue
        else:
            p, q = (p0, q0) if q0 <= cross - tol else (q0, p0)
            if q > cross - tol:
                continue
        g_lo, g_hi = _lie(H, p, run, max(lo - floor, 0.0)), _lie(H, p, run if run_hi is None else run_hi, max(hi - floor, 0.0))
        if g_lo is None or g_hi is None:
            continue
        top = max(g_lo["top"], g_hi["top"]) if g_lo["rest"] != "floor" else max(p, q)     # 平躺：可能以任一面朝下
        out.append({"state": "slid", "wall": name, "rest": g_lo["rest"], "lean_deg": round(float(np.degrees(g_lo["lean"])), 1),
                    "top_lo": floor + min(g_lo["end"], g_hi["end"]), "top": floor + top, "over": max(g_lo["over"], g_hi["over"], 0.0)})
    return out


def candidates(res: dict, slot: dict, length: Optional[float] = None) -> list:
    """落定后的各候选状态及其顶端（相对桌面）。第 0 项为模型判定的状态（res["state"]："upright" / "leaning" / "flat"），"top" 为 registered 的
    顶端上界（各可能姿态中的最高者，即保守的登记值）；物体在某个方向上站不住（斜靠 / 倒在格内，或回正但不满足 STAND_ANGLE 的判据）时，
    其后为滑倒后斜躺的各状态（lying）。各方向都站得住的物体没有斜躺的候选。length：斜躺时物体长边的尺寸 m（缺省 res["H"]；立起放入时
    res["H"] 含抓取点沿长边的偏差余量，调用方给出不含余量的估计）。未进格的结果返回空列表。
    用途：放入后的图像核对在候选状态中选择（choose），不直接采用测得的高度。"""
    if not res.get("entered"):
        return []
    H = float(res["H"])
    out = [{"state": res["state"], "top": float(registered(res, slot)["top"])}]
    if all(_steady(r, H) for r in res["planes"]):
        return out
    return out + lying(slot, H if length is None else float(length), res.get("sect") or [0.0, 0.0])


CHOOSE_TOL = 0.02                 # 图像测得的顶端与候选状态的顶端范围相符的容差 m：测量的搜索步长 5 mm、多视角配准误差约 1 cm，另含端部倒圆的物体
                                  # 与长方体外形的差别。2026-11-25 四件的数据：细长遥控器测得值在斜躺范围的下界以下 0.5 cm、灰色眼镜盒在范围以内；
                                  # 立着的电视遥控器测得 13.5 cm，在其斜躺下界 17.3 cm 以下 3.8 cm（测量低估，不采用）


def lowest_top(cands: list) -> Optional[float]:
    """候选状态中顶端高度下界的最小值（相对桌面）：物体在该格内几何上能达到的最低顶端。没有斜躺的候选时为 None（不作判断）。"""
    lo = [float(c["top_lo"]) for c in cands if c.get("state") == "slid"]
    return min(lo) if lo else None


def choose(cands: list, top_meas: float, tol: float = CHOOSE_TOL) -> Optional[dict]:
    """按放入后图像测得的顶端 top_meas（相对桌面）在候选状态（candidates）中选择。返回选中的斜躺状态的合并结果
    {"state": "slid", "top": 与测量相符的各项中顶端上界的最大值（不低于测得值）, "walls": 这些项所靠的格壁, "reach": [−x, +x, −y, +y] 各侧沿口以上
    伸出开口的距离, "top_lo": 这些项中顶端下界的最小值}，或 None（保持原登记：模型判定的状态的顶端上界）。规则：
      与某一项相符：top_lo − tol ≤ top_meas ≤ top + tol。相符的各项合并（倒向哪一侧由图像分辨不出时取其中最高者）。
      测得值低于全部斜躺状态的下界 tol 以上：测量低估（物体在该格内几何上不可能这么低），不采用，返回 None。竖直方向较长的物体，多视角
      足迹的重合处在其可见部分的中段，测得的“表面最高处”偏低：2026-11-24 / 25 电视遥控器伸出沿口约 8~10 cm，测得 1.9 / 3.4 cm。
      测得值高于全部斜躺状态的上界 tol 以上：物体比斜躺时高（仍立着或斜靠），返回 None。
    登记值取候选状态自身的顶端上界，不直接取测得值：测得的是看得到的表面，低于外形的最高角点（灰色眼镜盒测得 10.5 cm，与朝下一面的上端
    10.5 cm 相符，而朝上一面的上端角点约高 2.6 cm）。测得值在上界以上、容差以内时取测得值（长物体在小格里斜躺与立着的顶端相差不到容差：
    电视遥控器在 4 号格斜躺的上界 18.7 cm、立着约 20 cm，不因判为斜躺而低于测得值）。"""
    ok = [c for c in cands if c.get("state") == "slid" and float(c["top_lo"]) - tol <= float(top_meas) <= float(c["top"]) + tol]
    if not ok:
        return None
    reach = [0.0, 0.0, 0.0, 0.0]
    side = {"-x": 0, "+x": 1, "-y": 2, "+y": 3}
    for c in ok:
        over = max(float(c.get("over", 0.0)), 0.0)
        for i_ in ([side[c["wall"]]] if c["wall"] in side else range(4)):
            reach[i_] = max(reach[i_], over)
    return {"state": "slid", "top": max([float(top_meas)] + [float(c["top"]) for c in ok]), "top_lo": min(float(c["top_lo"]) for c in ok),
            "walls": [c["wall"] for c in ok], "reach": reach}


def acceptable(res: dict) -> bool:
    """落定结果是否可接受（决定允许的释放倾斜）：进格，且回正落到内底；或斜靠 / 倒在格内而重心在开口之内（com_out ≤ 0：重心的水平位置距
    倾斜一侧的格壁平面不少于 COM_MARGIN_MIN 与重心水平偏移的 (1 − RIGHT_FRAC) 倍，物体靠在格壁或沿口上不会翻出）。搭在沿口上（on_rim：
    底面的一部分在开口以外，或下落途中侧面碰到沿口时重心已越过沿口）、翻出、松开时已与格壁干涉都不可接受。
    此前斜靠只在“沿口以上不伸出开口”（overhang ≤ 0）时接受：高于格深的物体（眼镜盒 16 cm、格深 8~12 cm）立起放入后的稳定状态就是斜靠
    并伸出开口，2026-11-19 穷举基准中 87 个斜靠的构型无一满足，示教证明可行的放入被拒绝。伸出开口的部分由 registered 计入登记范围。"""
    return bool(res["entered"]) and (res["state"] == "upright" or float(res.get("com_out", np.inf)) <= 1e-6)


FREE_TILT = np.radians(10.0)      # 整体在沿口以上松开时，任一条棱偏离最近的竖直 / 水平方向超过该值才按“会倒平”处理 rad（实机正常放入的各件松开时偏离 0~10°）


def fall_out(slot: dict, size, R, centre) -> float:
    """物体（外形 size、姿态 R、中心 centre，格系）松开时整体在沿口以上（最低点不低于沿口：没有格壁约束）且任一条棱偏离最近的竖直 / 水平方向
    超过 FREE_TILT 的，以最低的角点为支点倒向物体中心一侧并放平后，占地超出开口的最大距离 m（正值为超出）；其余情形返回 0。
    放平后沿倒下方向的延伸取“各角点到支点的距离（在倒下方向与竖直方向张成的平面内）的最大值”，是倒下途中横向扫过范围的上界；横向范围不变。
    settle 按各竖直平面分别判断回正，不含这种“在沿口以上自由倒平”的横向延伸：2026-11-19 细长遥控器（长 14.5 cm）在格 6（15.9 × 4.9 cm）
    沿口以上 3.5 cm、偏离 41° 松开，倒平后一端越过格壁，滑进相邻的格。poses.keep_cands 不采用这类释放姿态。"""
    size, R, centre = np.asarray(size, float), np.asarray(R, float), np.asarray(centre, float)
    corners = np.array([centre + R @ (0.5 * size * np.array(sg)) for sg in ((sa, sb, sc) for sa in (-1, 1) for sb in (-1, 1) for sc in (-1, 1))])
    z = corners[:, 2]
    if float(z.min()) < float(slot["rim_h"]):
        return 0.0
    devs = [float(np.arccos(np.clip(abs(R[2, i]), 0.0, 1.0))) for i in range(3)]
    if max(min(d, 0.5 * np.pi - d) for d in devs) <= FREE_TILT:
        return 0.0
    p = corners[z <= z.min() + 0.001].mean(axis=0)           # 支点：最低的角点（并列时取其中点）
    u = np.array([centre[0] - p[0], centre[1] - p[1], 0.0])
    if np.linalg.norm(u) < 1e-6:
        return 0.0
    u /= np.linalg.norm(u)
    v = np.array([-u[1], u[0], 0.0])
    rel = corners - p
    reach, back = float(np.hypot(rel @ u, rel[:, 2]).max()), float(min((rel @ u).min(), 0.0))
    foot = np.array([p + a_ * u + b_ * v for a_ in (back, reach) for b_ in (float((rel @ v).min()), float((rel @ v).max()))])
    if slot.get("shape") == "round":
        return float(np.linalg.norm(foot[:, :2], axis=1).max() - 0.5 * float(slot["length"]))
    return float(max(np.abs(foot[:, 0]).max() - 0.5 * float(slot["length"]), np.abs(foot[:, 1]).max() - 0.5 * float(slot["width"])))


def right_out(slot: dict, size, R, centre, walled: bool = True) -> float:
    """物体（外形 size、姿态 R、中心 centre，格系）松开时最低点不低于沿口最低处（rim_lo；下端没有被格壁围住）的，绕中心转正（最接近竖直的
    棱转到竖直）后截面占地超出开口的最大距离 m（正值为超出：下端落在沿口上）；其余情形返回 0。转正使下端横移“半长 × sin 倾角”：
    settle 按松开时的下端位置判断各平面，不含这一横移；FREE_TILT 以内的倾斜也会使高而窄的物体搭在沿口上。2026-12-03 离线回放
    20261119_r1：电视遥控器（长约 20 cm）偏离竖直 9°、下端高出沿口 0.3 cm 松开（抬高后松开），独立判定（test_judge.settle 的同一模型）中
    卡在 4 号格沿口上，最低点 10.8 cm、顶端 30.8 cm，登记为落到内底的 23.8 cm。walled 为 False 时不论最低点高低都判断（抬高后松开的物体：
    下端在沿口附近，尺寸估计误差 ±1 cm 即可使“下端在格内”的判断反转；该次规划按估计尺寸算出的下端低于沿口，未拦住）。"""
    size, R, centre = np.asarray(size, float), np.asarray(R, float), np.asarray(centre, float)
    corners = np.array([centre + R @ (0.5 * size * np.array(sg)) for sg in ((sa, sb, sc) for sa in (-1, 1) for sb in (-1, 1) for sc in (-1, 1))])
    if walled and float(corners[:, 2].min()) < float(slot.get("rim_lo", slot["rim_h"])):
        return 0.0
    k = int(np.argmax(np.abs(R[2])))
    u = R[:, k] * (1.0 if R[2, k] >= 0 else -1.0)
    i, j = [m for m in range(3) if m != k]
    Rm = _rot_to(u, np.array([0.0, 0.0, 1.0]))
    ei, ej = Rm @ R[:, i], Rm @ R[:, j]
    if slot.get("shape") == "round":
        return float(np.hypot(centre[0], centre[1]) + 0.5 * float(np.hypot(size[i], size[j])) - 0.5 * float(slot["length"]))
    ex = float(size[i] * abs(ei[0]) + size[j] * abs(ej[0]))
    ey = float(size[i] * abs(ei[1]) + size[j] * abs(ej[1]))
    return float(max(abs(centre[0]) + 0.5 * ex - 0.5 * float(slot["length"]), abs(centre[1]) + 0.5 * ey - 0.5 * float(slot["width"])))


def path(res: dict, R0, c0, step: float = 0.01, n_rot: int = 6) -> list:
    """松开时的位姿 (R0, c0) → 落定位姿之间的取样 [(R, centre)]：先保持姿态竖直下落 res["drop"]（每 step 一个样本），再转到落定姿态
    （姿态与中心各自线性过渡，n_rot 个样本）。未进格时只有松开时的位姿。用于检查张开的手指是否在物体落定途中被碰到（hits）。"""
    R0, c0 = np.asarray(R0, float), np.asarray(c0, float)
    if not res["entered"]:
        return [(R0, c0)]
    z = np.array([0.0, 0.0, 1.0])
    n_f = max(1, int(np.ceil(float(res["drop"]) / step)))
    out = [(R0, c0 - f * float(res["drop"]) * z) for f in np.linspace(0.0, 1.0, n_f + 1)]
    c1 = out[-1][1]
    k = int(np.argmax(np.abs(R0[2])))
    u0 = R0[:, k] * (1.0 if R0[2, k] >= 0 else -1.0)
    u1 = np.asarray(res["R"], float)[:, k] * (1.0 if res["R"][2, k] >= 0 else -1.0)
    for f in np.linspace(0.0, 1.0, n_rot + 1)[1:]:
        uf = (1 - f) * u0 + f * u1
        out.append((_rot_to(u0, uf / np.linalg.norm(uf)) @ R0, (1 - f) * c1 + f * np.asarray(res["centre"], float)))
    return out


def inside(points, radii, size, pose, margin: float = 0.002) -> np.ndarray:
    """points（格系中的点，夹爪碰撞模型的采样点）各自是否落在位姿 pose = (R, centre) 的物体外形内：外形每侧外扩“该点的半径 + margin”。
    圆柱按外接长方体计（偏严）。"""
    P = np.asarray(points, float).reshape(-1, 3)
    rad = np.broadcast_to(np.asarray(radii, float).reshape(-1), (len(P),))
    loc = (P - np.asarray(pose[1], float)) @ np.asarray(pose[0], float)
    return np.all(np.abs(loc) <= 0.5 * np.asarray(size, float) + rad[:, None] + margin, axis=1)


def hits(points, radii, size, poses, margin: float = 0.002) -> bool:
    """points 中是否有点落在物体外形内：物体依次取 poses 中的各位姿（path 的输出），判据见 inside。"""
    return any(bool(inside(points, radii, size, pose, margin).any()) for pose in poses)
