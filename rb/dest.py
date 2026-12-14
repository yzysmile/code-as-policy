"""放置目标（dest）：任务中“放到哪里”的统一描述，供抓放执行（pickplace.take / deliver）与搬运规划（poses.carry_plan）使用。

    dest = {"name": 名称, "kind": 类别, "release": 松开方式, "slots": [放置位, ...]}
    放置位 = {"centre": 开口中心（该臂基座系）, "axis": 长边方向（单位向量）, "length": 开口长 m, "width": 开口宽 m,
              "rim_h": 沿口相对桌面的高度上界 m, "floor_h": 内底相对桌面的高度 m（未知为 None）, "occupied": 是否已被占用}

坐标属于某一条臂的基座系：同一个放置目标在两条臂上各有一份。

| 来源 | 例 | release | 放置位 |
|---|---|---|---|
| container(名称, 估计) | 篓子、盒子 | "above_rim"：物体底部高出沿口后松开 | 一个（整个开口） |
| from_model(名称, 模型, 位姿) | 带格位的托盘、收纳盒（dest_model.py） | "lower"：到放置位正上方后竖直下放，再松开 | 模型中的每个格一个 |
| cavity(名称, 测量, 收纳盒) | 没有模型的收纳盒中的一个格（孔、筒、槽；plan 中容器的 part_of） | "lower"，同上 | 一个（opening.measure 测得的开口） |

一次放置由 (dest, slot, drop) 指定：slot 为放置位的序号；drop 为同一个放置位内的第几次落点（容器内各次落点沿长边错开，
见 poses.SLOTS）。只有一个大开口的容器（篓子）是只含一个放置位的 dest，其数值即观察容器得到的估计（approach.run(pregrasp=False)
的 "estimate"）。

本模块不依赖机械臂，可单独测试：

    cd rb && uv run --no-project --python 3.11 --with numpy --with pytest python -m pytest test_dest.py -q
"""

from __future__ import annotations

from typing import Optional

import numpy as np

KINDS = ("container",)
RELEASES = ("above_rim", "lower")
FIT_MARGIN = 0.008                # 选放置位时物体与开口之间每侧优先留出的距离 m（位姿估计与尺寸估计的误差）
FIT_MARGIN_MIN = 0.004            # 按 FIT_MARGIN 没有放得进的放置位时，每侧至少留出的距离 m。2026-11-18 充电宝实物 148 × 74 mm、
                                  # 闭环接近估计 151 × 73 mm，按 8 mm 需要 167 mm 长的格，大矩形格 165.5 mm，差 1.5 mm 而没有抓取


def slot_from_box(est: dict) -> dict:
    """观察容器得到的估计（或手工给出的 {"centre", "axis", "length", "width", "height_upper"}）→ 放置位。
    估计中的其余字段原样保留（任务记录使用）。"""
    return dict(est, centre=np.asarray(est["centre"], float), axis=np.asarray(est["axis"], float), length=float(est["length"]),
                width=float(est["width"]), rim_h=float(est["height_upper"]), floor_h=None, occupied=False)


def container(name: str, est: dict) -> dict:
    """只有一个开口的容器：一个放置位，物体底部高出沿口后松开。"""
    return {"name": str(name), "kind": "container", "release": "above_rim", "slots": [slot_from_box(est)]}


def slot_of(dest: dict, slot: int = 0) -> dict:
    """dest 的第 slot 个放置位；序号越界时抛出 ValueError。"""
    slots = dest.get("slots") or []
    if not 0 <= int(slot) < len(slots):
        raise ValueError(f"放置目标 {dest.get('name')!r} 没有第 {slot} 个放置位（共 {len(slots)} 个）")
    return slots[int(slot)]


def check(dest: dict) -> dict:
    """检查 dest 的类别与松开方式是否已实现，返回 dest；否则抛出 NotImplementedError（由任务层在运动之前报告）。"""
    if dest.get("kind") not in KINDS:
        raise NotImplementedError(f"放置目标 {dest.get('name')!r} 的类别 {dest.get('kind')!r} 尚未实现（已实现：{KINDS}）")
    if dest.get("release", "above_rim") not in RELEASES:
        raise NotImplementedError(f"放置目标 {dest.get('name')!r} 的松开方式 {dest.get('release')!r} 尚未实现（已实现：{RELEASES}）")
    return dest


def from_model(name: str, model: dict, origin, xdir, n, lift=None) -> dict:
    """带模型的放置目标（dest_model.py 的模型）在某条臂基座系中的 dest。origin：模型原点在桌面上的位置；xdir：模型 x 轴的方向
    （水平）；n：桌面法向。每个格一个放置位（"id" 为模型中的编号）；松开方式为 "lower"。dest 另带整个外形的占地与最高沿口
    （centre / axis / length / width / rim_max），供搬运高度与障碍物使用。
    模型的格声明了放置顺序等级（"order"，小者先放）、适合立起放入长物体（"upright_pref"）时，放置位带同名的项（含义见 dest_model.py
    文件开头；任务排序 order.py 规则 3 与 assign_slots 使用）；模型没有声明时放置位不带这两项，排序与分配不受影响。
    lift：函数 p → 该臂在桌面上 p 处实际接触桌面的高度比标定桌面高出的距离 m（grasp_geom.Calib.table_lift）。给出时各格的沿口、内底高度
    （含沿口平面）与 rim_max 按格中心处的值抬高：机械臂在该处按编码器计算的 TCP 比实际高出同样的距离，按抬高后的高度规划释放与下放，
    物体与夹爪的实际位置与沿口、内底的间距同规划一致。2026-12-01 20:06 实机：眼镜盒立起下放时下端撞到沿口，托盘被撞动（当时托盘上方的
    下垂约 1 cm 没有计入，沿口余量只有 1 cm）。"""
    n = np.asarray(n, float)
    xdir = np.asarray(xdir, float) - (np.asarray(xdir, float) @ n) * n
    xdir /= np.linalg.norm(xdir)
    ydir = np.cross(n, xdir)
    origin = np.asarray(origin, float)
    slots = []
    for s in model["slots"]:
        a = np.radians(float(s["angle_deg"]))
        slots.append({"id": int(s["id"]), "shape": s["shape"], "centre": origin + (s["centre"][0] * xdir + s["centre"][1] * ydir) / 1e3,
                      "axis": np.cos(a) * xdir + np.sin(a) * ydir, "length": s["size"][0] / 1e3, "width": s["size"][1] / 1e3,
                      "rim_h": s["rim"][1] / 1e3, "rim_lo": s["rim"][0] / 1e3, "floor_h": s["floor"] / 1e3, "occupied": False})
        plane = rim_plane(s)
        if plane is not None:
            slots[-1]["rim_plane"] = plane
        dz = float(lift(slots[-1]["centre"])) if lift is not None else 0.0
        if dz:
            slots[-1].update(rim_h=slots[-1]["rim_h"] + dz, rim_lo=slots[-1]["rim_lo"] + dz, floor_h=slots[-1]["floor_h"] + dz, lift=dz)
            if plane is not None:
                slots[-1]["rim_plane"] = (plane[0] + dz, plane[1], plane[2])
        if s.get("order") is not None:
            slots[-1]["order"] = int(s["order"])
        if s.get("upright_pref"):
            slots[-1]["upright_pref"] = True
    return {"name": str(name), "kind": "container", "release": "lower", "model": model["name"], "slots": slots, "centre": origin,
            "axis": xdir, "yaxis": ydir, "length": model["size"][0] / 1e3, "width": model["size"][1] / 1e3,
            "rim_max": model["size"][2] / 1e3 + max([float(s_.get("lift", 0.0)) for s_ in slots] + [0.0])}


def rim_plane(ms: dict):
    """模型中的格 ms（dest_model 的 slots 项）的沿口平面 (r0, gx, gy)：沿口高度 = r0 + gx × x + gy × y（m；x、y 为格系水平坐标，原点在开口
    中心，x 沿开口长边）。由开口边线上各点的沿口高度（ms["contour"]）按最小二乘拟合，再整体抬高到不低于 95% 的边线点（偏高：按它判断
    “松开时物体是否与格壁干涉”时偏严）。落定模型（settle.py）用它代替“各处都按最高沿口”：托盘顶面为斜面时，同一格两端的沿口相差
    1~2 cm（tray7 的 1 号格：85~102 mm）。边线点不足 3 个时返回 None。"""
    pts = np.asarray(ms.get("contour") or [], float)
    if pts.ndim != 2 or len(pts) < 3:
        return None
    a = np.radians(float(ms["angle_deg"]))
    d = (pts[:, :2] - np.asarray(ms["centre"], float)) / 1e3
    x, y = d[:, 0] * np.cos(a) + d[:, 1] * np.sin(a), -d[:, 0] * np.sin(a) + d[:, 1] * np.cos(a)
    A_ = np.column_stack([np.ones(len(x)), x, y])
    coef = np.linalg.lstsq(A_, pts[:, 2] / 1e3, rcond=None)[0]
    res = pts[:, 2] / 1e3 - A_ @ coef
    return (float(coef[0] + max(float(np.percentile(res, 95)), 0.0)), float(coef[1]), float(coef[2]))


ROUND_RATIO = 1.15                # 观察测得的格开口长宽比小于该值时按圆形放置位处理（筒、杯），直径取短边


def cavity(name: str, est: dict, parent: dict, n) -> dict:
    """没有模型的收纳盒中的一个格（孔、筒、槽）在某条臂基座系中的 dest，与带模型的放置目标同样对齐、下放后松开（"lower"）。

    est：该格开口的测量（opening.measure 的 "est"：开口中心 centre、长边方向 axis、开口 length × width、沿口高度上界 height_upper）。parent：收纳盒整体（{"name", "foot", "axis", "length", "width", "h_up"}，头部图像的粗定位）。
    一个放置位（id 0）；内底未知（floor_h 为 None，下放深度见 pickplace.slot_place）。dest 另带收纳盒整体的占地与最高处
    （centre / axis / yaxis / length / width / rim_max），供搬运高度与 slot_walls 使用；"parent" 为收纳盒的名称（下放时路径检查不计入它）。"""
    n = np.asarray(n, float)
    L, W = float(est["length"]), float(est["width"])
    rim = float(est["height_upper"])
    shape = "round" if max(L, W) < ROUND_RATIO * min(L, W) else "rect"
    if shape == "round":
        L = W = min(L, W)
    slot = {"id": 0, "shape": shape, "centre": np.asarray(est["centre"], float), "axis": np.asarray(est["axis"], float),
            "length": L, "width": W, "rim_h": rim, "rim_lo": rim, "floor_h": None, "occupied": False}
    ax = np.asarray(parent["axis"], float) - (np.asarray(parent["axis"], float) @ n) * n
    ax /= np.linalg.norm(ax)
    return {"name": str(name), "kind": "container", "release": "lower", "parent": str(parent["name"]), "slots": [slot],
            "centre": np.asarray(parent["foot"], float), "axis": ax, "yaxis": np.cross(n, ax), "length": float(parent["length"]),
            "width": float(parent["width"]), "rim_max": max(float(parent["h_up"]), rim)}


def held_obstacle(name: str, cavity_name: str, est: dict, top: float) -> dict:
    """已在格里、顶端高出沿口的物体，作为路径检查中的障碍物：占地取该格测得的开口（est，opening.measure 的 "est"；圆形开口按圆、
    直径取短边，其余按矩形），高度上界为 top（相对桌面）。物体的位置由格决定，不按头部图像的粗定位（斜视的单个掩码把高出沿口的
    部分投影到后方，占地偏移、偏大：2026-11-18 前圆筒里的水瓶按头部图像登记后盖住了后圆筒，遥控器的下放被拒绝）。"""
    L, W = float(est["length"]), float(est["width"])
    out = {"name": f"{name}（在 {cavity_name} 内）", "foot": np.asarray(est["centre"], float), "h_up": float(top), "soft": False,
           "radius": 0.5 * float(np.hypot(L, W))}
    if max(L, W) < ROUND_RATIO * min(L, W):
        out["radius"] = 0.5 * min(L, W)
    else:
        out.update(axis=np.asarray(est["axis"], float), length=L, width=W)
    return out


def in_opening(s: dict, p, n) -> bool:
    """点 p（基座系，只用水平位置）是否在放置位 s 的开口内。圆形放置位按圆，其余按矩形。"""
    n = np.asarray(n, float)
    d = np.asarray(p, float) - np.asarray(s["centre"], float)
    d = d - (d @ n) * n
    if s.get("shape") == "round":
        return bool(float(np.linalg.norm(d)) <= 0.5 * float(s["length"]))
    ax = np.asarray(s["axis"], float) - (np.asarray(s["axis"], float) @ n) * n
    ax /= np.linalg.norm(ax)
    return bool(abs(float(d @ ax)) <= 0.5 * float(s["length"]) and abs(float(d @ np.cross(n, ax))) <= 0.5 * float(s["width"]))


def slot_by_points(dest: dict, pts, n) -> tuple:
    """一组点（基座系；同一条视线与不同高度水平面的交点）落在哪个放置位的开口内最多：返回 (放置位序号, {放置位 id: 落在其开口内的点数})。
    没有点落在任何开口内、或点数最多的放置位不止一个时序号为 None（判断不了）。用于按图像上的一点判断已在托盘里的物体在哪个格
    （pickplace.run 的 inside）：物体高出沿口的部分在斜视图像中投影到后方的格上方，视线上各高度的交点多数仍在物体所在的格内。"""
    votes = {}
    for i, s in enumerate(dest.get("slots") or []):
        k = sum(1 for p in pts if in_opening(s, p, n))
        if k:
            votes[i] = k
    out = {dest["slots"][i].get("id", i): k for i, k in votes.items()}
    if not votes:
        return None, out
    best = max(votes.values())
    top = [i for i, k in votes.items() if k == best]
    return (top[0] if len(top) == 1 else None), out


def placed_obstacle(name: str, s: dict, top: float, n, foot=None) -> dict:
    """已放进带模型的放置位 s、顶端高出沿口的物体，作为路径检查中的障碍物：高度上界 top（相对桌面），占地在该放置位的开口以内。
    foot：{"cx", "cy", "lx", "ly", "over", "reach"}（settle.registered：占地中心相对开口中心沿放置位长边 / 短边的偏移与两个方向的尺寸；
    "reach" 为 [−x, +x, −y, +y] 各侧沿口以上伸出开口的距离）；缺省取整个开口。
    占地一律不超出开口（矩形截到开口以内，圆形取开口的圆）：不影响相邻的放置位与放置目标的其余部分。结果另带 "slot"（放置位的 id）。
    物体斜靠 / 斜躺、上端越过格壁伸到开口以外时（foot 的 "reach" 中有正值，或只有 "over" > 0：各侧都按 over 计），伸出的范围不并入占地，
    另记在 "reach" 中（{"foot", "axis", "length", "width"} 或圆形的 {"foot", "radius"}：开口向各侧外扩伸出的距离）。障碍物是“占地 +
    高度上界”的柱体，没有高度下界：伸出的部分只在沿口以上存在，并入占地后却一直延伸到桌面，相邻放置位的边缘地带在任何高度都被占用
    （2026-11-25：细长遥控器在 3 号格登记 9.9 × 10.2 cm，盖住相邻格的边缘）；分成高度段也不改变“从上方下放”的检查结果（下放的物体必然穿过
    沿口以上的高度段）。"reach" 只由释放高度使用（pickplace.slot_place 的 near_lift：夹爪在该范围上方时须高出 top）；路径检查不使用它，
    即被夹持物体在相邻放置位下放时不避让伸出的部分（取舍：伸出的是斜躺物体的端部，宽 1~3 cm；倒向哪一侧也无法由图像确定）。
    此前（2026-11-25 之前）伸出时占地按 foot 给出的范围向倾斜的一侧延伸到开口以外（圆形放置位直径加 2 × over）。"""
    n = np.asarray(n, float)
    ax = np.asarray(s["axis"], float) - (np.asarray(s["axis"], float) @ n) * n
    ax /= np.linalg.norm(ax)
    ay = np.cross(n, ax)
    L, W = float(s["length"]), float(s["width"])
    c = np.asarray(s["centre"], float)
    over = max(float(foot.get("over", 0.0)), 0.0) if foot is not None else 0.0
    rch = [max(float(v), 0.0) for v in foot["reach"]] if foot is not None and foot.get("reach") is not None else [over] * 4
    if s.get("shape") == "round":
        # 圆形放置位按圆登记（半径 = 直径 / 2），与 held_obstacle 相同。此前按外接正方形（半径 0.707 × 直径），
        # 四角超出开口约 18 mm（Ø87 mm），与“占地不超出开口”不符
        out = {"name": name, "foot": c, "h_up": float(top), "radius": 0.5 * min(L, W), "soft": False, "slot": s.get("id")}
        if max(rch) > 0:
            out["reach"] = {"foot": c, "radius": 0.5 * min(L, W) + max(rch)}
        return out
    c0, L0, W0 = c, L, W
    if foot is not None:
        lx, ly = min(float(foot["lx"]), L), min(float(foot["ly"]), W)
        cx = float(np.clip(float(foot["cx"]), -0.5 * (L - lx), 0.5 * (L - lx)))
        cy = float(np.clip(float(foot["cy"]), -0.5 * (W - ly), 0.5 * (W - ly)))
        c, L, W = c + cx * ax + cy * ay, lx, ly
    out = {"name": name, "foot": c, "h_up": float(top), "radius": 0.5 * float(np.hypot(L, W)), "axis": ax, "length": L, "width": W, "soft": False,
           "slot": s.get("id")}
    if max(rch) > 0:                                        # 开口向各侧外扩伸出的距离
        out["reach"] = {"foot": c0 + 0.5 * (rch[1] - rch[0]) * ax + 0.5 * (rch[3] - rch[2]) * ay, "axis": ax,
                        "length": L0 + rch[0] + rch[1], "width": W0 + rch[2] + rch[3]}
    return out


def exempt_names(dest: dict) -> tuple:
    """下放与退回两段的路径检查中不计入的已登记物体：放置目标本身，以及格所属的收纳盒（cavity 的 "parent"）。
    它们由 slot_walls（该放置位开口以外的部分）代替。"""
    return tuple(x for x in (dest.get("name"), dest.get("parent")) if x)


def slot_walls(dest: dict, slot: int) -> list:
    """带模型的放置目标（或 cavity）中，第 slot 个放置位开口以外的部分，按至多 4 个矩形给出（路径检查的障碍物项，高度取该放置位的沿口）。
    下放到放置位内、以及松开后退回时，用它们代替整个外形：物体与指尖从开口进出；夹爪本体与腕部相机低于沿口时不得位于开口以外的
    区域上方（夹爪水平夹着高物体时本体比指尖低）。圆形放置位的开口按外接正方形计。没有模型的放置目标返回空列表。
    各项带 "body": False：被夹持物体的外形采样点不与它们比较（motion.body_pens）；物体进入格时与格壁的关系由 pickplace.slot_place 的
    落定模型按每侧余量判定，悬挂段（物体的中轴线）仍与它们比较。"""
    if "rim_max" not in dest:
        return []
    s = slot_of(dest, slot)
    x, y, c0 = np.asarray(dest["axis"], float), np.asarray(dest["yaxis"], float), np.asarray(dest["centre"], float)
    lx, ly = 0.5 * float(dest["length"]), 0.5 * float(dest["width"])
    d = np.asarray(s["centre"], float) - c0
    sx, sy = float(d @ x), float(d @ y)
    ca, sa = abs(float(np.asarray(s["axis"], float) @ x)), abs(float(np.asarray(s["axis"], float) @ y))
    hx, hy = 0.5 * (ca * s["length"] + sa * s["width"]), 0.5 * (sa * s["length"] + ca * s["width"])
    out = []
    for x0, x1, y0, y1 in ((-lx, sx - hx, -ly, ly), (sx + hx, lx, -ly, ly), (sx - hx, sx + hx, -ly, sy - hy), (sx - hx, sx + hx, sy + hy, ly)):
        if x1 - x0 > 1e-3 and y1 - y0 > 1e-3:
            label = f"{dest['parent']}（{dest['name']} 以外）" if dest.get("parent") else f"{dest['name']}（格 {s.get('id', slot)} 以外）"
            out.append({"name": label, "foot": c0 + 0.5 * (x0 + x1) * x + 0.5 * (y0 + y1) * y,
                        "axis": x, "length": x1 - x0, "width": y1 - y0, "h_up": float(s["rim_h"]), "body": False})
    return out


def carry_top(dest: dict, slot: int = 0) -> float:
    """搬运与到达放置位上方时，物体底部须高出的高度：带模型的放置目标取整个外形的最高沿口，否则取该放置位的沿口。"""
    return float(dest["rim_max"]) if "rim_max" in dest else float(slot_of(dest, slot)["rim_h"])


def is_yaw(along) -> bool:
    """along 是否为占地转角（数值 °：占地较长的一维相对放置位长边转过的角度，见 slot_fits 的 free_yaw）。"""
    return isinstance(along, (int, float, np.floating, np.integer)) and not isinstance(along, bool)


def yaw_margins(s: dict, length: float, width: float, yaw_deg: float) -> tuple:
    """矩形放置位 s 中占地 length × width（较长的一维相对放置位长边转 yaw_deg°）沿放置位长边、短边的每侧余量 (m, m)。"""
    L, W = max(float(length), float(width)), min(float(length), float(width))
    a = np.radians(float(yaw_deg))
    ex = L * abs(np.cos(a)) + W * abs(np.sin(a))
    ey = L * abs(np.sin(a)) + W * abs(np.cos(a))
    return 0.5 * (float(s["length"]) - ex), 0.5 * (float(s["width"]) - ey)


def along_margin(s: dict, length: float, width: float, along=None, round_obj: bool = False) -> float:
    """放置位 s 中占地 length × width 的物体按方向 along（None：任意朝向；"axis" / "across"，见 choose_slot；数值：占地转角 °，见 is_yaw）
    放入时每侧的余量 m，负值表示放不进。与 slot_fits 的判据相同：圆形放置位与 None 按对角线（round_obj 时按长边）计。"""
    L, W = max(float(length), float(width)), min(float(length), float(width))
    diag = L if round_obj else float(np.hypot(L, W))
    A, B = float(s["length"]), float(s["width"])
    if s.get("shape") == "round":
        return 0.5 * (A - diag)
    if along is None:
        return 0.5 * (B - diag)
    if is_yaw(along):
        return float(min(yaw_margins(s, L, W, float(along))))
    return 0.5 * min(A - L, B - W) if along == "axis" else 0.5 * min(B - L, A - W)


def best_yaw(s: dict, length: float, width: float) -> tuple:
    """矩形放置位 s 中占地 length × width 的每侧余量（两个方向中较小者）最大的占地转角 θ*（°，0~90，0.5° 一级）与该余量 m。
    2026-12-01 充电宝（立起后 73 × 15 mm）在 81.5 × 77.5 mm 的格中：axis 4.3 mm，θ* = 42° 时 8.7 mm。"""
    ths = np.arange(0.0, 90.01, 0.5)
    m = [min(yaw_margins(s, length, width, t)) for t in ths]
    k = int(np.argmax(m))
    return float(ths[k]), float(m[k])


YAW_NEAR = 7.5                    # 占地转角与已有方向（axis = 0°、across = 90°、任意朝向的 45° 网格）相差该值（°）以内时视为同一方向


def upright_yaws(s: dict, length: float, width: float, alongs, step: float = 30.0, margin: float = FIT_MARGIN_MIN) -> list:
    """立起放入的扩展占地朝向（pickplace.upright_families）：放置位 s 中占地 length × width（宽 × 厚）每侧余量不少于 margin 的占地转角
    [(θ°, 余量 m)]：θ*（best_yaw）与其镜像 180° − θ*，以及 [0°, 180°) 中每 step 一个的转角；与 alongs 中已有的方向相差 YAW_NEAR 以内者
    不列出。θ* 与镜像在前，其余按余量由大到小。圆形放置位返回 []（任意朝向已在原有方向中）。占地始终在本放置位的开口以内（余量为正）。"""
    if s.get("shape") == "round":
        return []
    have = []
    for a_ in alongs:
        if a_ is None:
            have += [0.0, 45.0, 90.0, 135.0]
        elif is_yaw(a_):
            have.append(float(a_) % 180.0)
        else:
            have.append(0.0 if a_ == "axis" else 90.0)

    def near(t):
        return any(abs((t - h + 90.0) % 180.0 - 90.0) < YAW_NEAR for h in have)

    th, m = best_yaw(s, length, width)
    out, seen = [], []
    for t in [th, (180.0 - th) % 180.0] + list(np.arange(0.0, 180.0, float(step))):
        t = round(float(t) % 180.0, 1)
        if near(t) or any(abs((t - u + 90.0) % 180.0 - 90.0) < YAW_NEAR for u in seen):
            continue
        m_ = float(min(yaw_margins(s, length, width, t)))
        if m_ < margin:
            continue
        seen.append(t)
        out.append((t, round(m_, 4)))
    head = [x for x in out[:2] if abs(x[0] - th) < 1e-6 or abs(x[0] - (180.0 - th) % 180.0) < 1e-6]
    return head + sorted([x for x in out if x not in head], key=lambda x: -x[1])


def slot_fits(dest: dict, length: float, width: float, margin: float = FIT_MARGIN, round_obj: bool = False, free_yaw: bool = False) -> list:
    """占地 length × width 的物体放得进的全部空放置位：[{"slot": 序号, "id", "along", "alongs", "margin", "margins", "waste": 放置位面积 − 物体占地}]。
    判据见 choose_slot。alongs：放得进的全部方向，按余量从大到小（[None] 表示任意朝向都放得进）；along 为其中第一个；margins：alongs 各方向的
    每侧余量 m（margin 为其中第一个）。
    free_yaw（立起放入，pickplace._take）：矩形放置位中 axis、across 都放不进时，另试每侧余量最大的占地转角 θ* 及其镜像（best_yaw；
    方向记为数值 °，见 is_yaw）。axis 或 across 放得进时不加：原有方向的选择与顺序不变，其余转角由释放规划的扩展族
    （pickplace.upright_families）在原有方向都不通过时再试。"""
    L, W = max(float(length), float(width)), min(float(length), float(width))
    diag = L if round_obj else float(np.hypot(L, W))
    out = []
    for i, s in enumerate(dest.get("slots") or []):
        if s.get("occupied"):
            continue
        A, B = float(s["length"]), float(s["width"])
        opts = []
        if s.get("shape") == "round":
            if diag + 2 * margin <= A:
                opts.append((None, 0.5 * (A - diag)))
        else:
            if diag + 2 * margin <= B:
                opts.append((None, 0.5 * (B - diag)))
            if L + 2 * margin <= A and W + 2 * margin <= B:
                opts.append(("axis", 0.5 * min(A - L, B - W)))
            if L + 2 * margin <= B and W + 2 * margin <= A:
                opts.append(("across", 0.5 * min(B - L, A - W)))
            if free_yaw and not opts:
                th, m_ = best_yaw(s, L, W)
                if m_ >= margin:
                    opts += [(round(th, 1), m_), (round((180.0 - th) % 180.0, 1), m_)]
        if not opts:
            continue
        opts = [opts[0]] if opts[0][0] is None else sorted(opts, key=lambda o: -o[1])
        area = (np.pi * 0.25 * A * A if s.get("shape") == "round" else A * B) - L * W
        out.append({"slot": i, "id": s.get("id", i), "along": opts[0][0], "alongs": [o[0] for o in opts], "margin": round(float(opts[0][1]), 4),
                    "margins": [round(float(o[1]), 4) for o in opts], "waste": float(area)})
    return out


def owner_stranded(dest: dict, slot_id, item: dict, reserved=()) -> bool:
    """放置位 slot_id 被占用后，原本分配到它的物体 item（assign_slots 的 items 项：length / width / round / upright）在其余空放置位中
    平放、立起都放不进（余量按 0，与分配时 tentative 的判据相同）时为 True：局部重新决定选格时不占用这样的放置位（pickplace._take 的
    select_slot）。2026-11-23 水瓶的预定格以当前抓取姿态不通过，改用了分配给纸巾包的大格 2，纸巾包随后没有放得进的空格。
    reserved：分配给其他尚未放入的物体的放置位 id，同样视为已占用（item 不能指望去占它们）。此前只看各格当前是否空着：2026-11-25
    记号笔改占纸巾包的大格 2 时，纸巾包“还放得进”的格 0、1 已分配给绿色小盒与眼镜盒，判为有去处而放行，纸巾包最终没有格可放。"""
    taken = {slot_id} | set(reserved)
    d2 = dict(dest, slots=[dict(s_, occupied=True) if s_.get("id") in taken else s_ for s_ in dest["slots"]])
    if slot_fits(d2, float(item["length"]), float(item["width"]), 0.0, bool(item.get("round"))):
        return False
    up = item.get("upright")
    return not (up is not None and slot_fits(d2, float(up[0]), float(up[1]), 0.0))


def choose_slot(dest: dict, length: float, width: float, hint=None, margin: float = FIT_MARGIN, round_obj: bool = False, avoid=(),
                free_yaw: bool = False):
    """为占地 length × width（m，被夹持时的水平尺寸）的物体选一个空的放置位。返回 {"slot": 序号, "id", "along", "alongs", "margin",
    "margins", "tight"}，没有放得进的空位时返回 None。margins 为 alongs 各方向的每侧余量（释放时允许的物体倾斜由它决定，见
    pickplace.slot_place）。

    along：物体长边在放置位中的方向。"axis" 沿放置位长边，"across" 沿短边，None 表示任意朝向都放得进（释放姿态不受约束）。
    alongs：放得进的全部方向，按余量从大到小；释放时由求解在其中选可达的（2026-11-18 积木在方格里两个方向都放得进，只保留余量
    较大的一个时，右臂按该方向够不到释放位，没有抓取）。
    矩形放置位（长 A、宽 B）：对角线 + 2 × margin ≤ B 时任意朝向；否则长边沿 A（length + 2m ≤ A 且 width + 2m ≤ B）或沿 B。
    圆形放置位（直径 D）：对角线（round_obj 为 True 时取 length）+ 2m ≤ D。
    多个放置位放得进时：hint（放置位的 id：用户指定，或 assign_slots 分配给这件物体的）优先；其次是不在 avoid 中的（avoid：分配给
    其他尚未放入的物体的放置位 id，尽量不占用）；同一档内取“放置位面积 − 物体占地”最小者（大的留给大的物体）。
    按 margin 没有放得进的放置位时，改按 FIT_MARGIN_MIN 再选一次，结果的 "tight" 为 True。
    hint 指定的放置位按 margin 放不进、按 FIT_MARGIN_MIN 放得进时仍选它（tight 为 True）：此前只在“全部放置位按 margin 都放不进”时
    才放宽余量，2026-11-19 木块（实测 6.6 × 2.9 cm）在指定的格 3（81.5 × 77.5 mm）中每侧余量 7.6 mm，差 0.4 mm 被排除，放进了
    分配给小遥控器的格 6。没有用 hint 时结果的 "hint_why" 给出原因（已占用 / 按 FIT_MARGIN_MIN 也放不进 / 没有该放置位），否则为 None。"""
    tight = False
    fits = slot_fits(dest, length, width, margin, round_obj, free_yaw)
    if hint is not None and margin > FIT_MARGIN_MIN and all(f_["id"] != hint for f_ in fits):
        h_fit = [f_ for f_ in slot_fits(dest, length, width, FIT_MARGIN_MIN, round_obj, free_yaw) if f_["id"] == hint]
        if h_fit:
            return dict({k: h_fit[0][k] for k in ("slot", "id", "along", "alongs", "margin", "margins")}, tight=True, hint_why=None)
    if not fits and margin > FIT_MARGIN_MIN:
        fits, tight = slot_fits(dest, length, width, FIT_MARGIN_MIN, round_obj, free_yaw), True
    if not fits:
        return None
    avoid = set(avoid)
    f = min(fits, key=lambda x: (0 if hint is not None and x["id"] == hint else 2 if x["id"] in avoid else 1, x["waste"]))
    return dict({k: f[k] for k in ("slot", "id", "along", "alongs", "margin", "margins")}, tight=tight,
                hint_why=None if hint is None or f["id"] == hint else hint_reason(dest, hint, length, width, round_obj))


def hint_reason(dest: dict, hint, length: float, width: float, round_obj: bool = False) -> str:
    """指定的放置位 hint 没有被选用的原因（choose_slot 的 "hint_why"）。"""
    s = next((s_ for i, s_ in enumerate(dest.get("slots") or []) if s_.get("id", i) == hint), None)
    if s is None:
        return f"{dest.get('name')} 中没有放置位 {hint}"
    if s.get("occupied"):
        return f"放置位 {hint} 已被占用"
    alongs = [None] if s.get("shape") == "round" else [None, "axis", "across"]
    m = max(along_margin(s, length, width, a_, round_obj) for a_ in alongs)
    return (f"放置位 {hint}（{float(s['length']) * 1e3:.1f} × {float(s['width']) * 1e3:.1f} mm）放不进占地 {float(length) * 100:.1f} × "
            f"{float(width) * 100:.1f} cm 的物体：各方向每侧余量至多 {m * 1e3:.1f} mm，少于 {FIT_MARGIN_MIN * 1e3:.0f} mm")


RISE_MIN = 0.01                   # 预计放入后物体顶端高出该格沿口最高处不少于该值，才判为“高出沿口”m（rise_above_rim）


def rise_above_rim(dest: dict, length: float, width: float, height, slot_id=None, round_obj: bool = False,
                   upright_thick: Optional[float] = None, upright: bool = False) -> dict:
    """任务开始时预计一件物体放进带模型的放置目标 dest 之后是否高出沿口（任务排序 order.py 的 protrude 规则）。只用任务开始时已有的
    信息：头部粗略占地 length × width（m）、竖直尺寸范围 height = (下限, 上限)（m，plan 的 height_cm）、是否按圆形计（round_obj）、
    任务开始时分配到的放置位 id（slot_id，assign_slots 的结果），以及模型中各格的内底与沿口。

    放入后的姿态与竖直尺寸：
      分配到放置位：平放放进该格（保持桌面上的摆放姿态，立着的瓶子仍立着），竖直尺寸为 height；统一决定为立起放进该格时
      （upright 为 True，assign_slots 的 "mode"）竖直尺寸为头部占地的长边。
      没有分配到、不留余量平放也放不进任何空格、且可以立起放入（upright_thick 为立起后占地中的厚度；None 表示不会立起：捏取、软物体、
      不够细长，判据见 pickplace._take）：立起放进立起后放得进的空格之一，竖直尺寸为头部占地的长边。
      其余情况（没有分配到但平放放得进：执行时用哪个格、是否立起取决于先放的物体）判断不了。
    判定（候选格为上述一个或多个格）：每个候选格中“内底 + 竖直尺寸下限”都高出沿口最高处 RISE_MIN 以上为高出（True）；“内底 + 竖直
    尺寸上限”都不高于沿口最低处为不高出（False；与 pickplace.run 把已放入的物体登记为障碍物的判据一致：顶端高于沿口最低处才登记）；
    否则判断不了（None）。没有内底高度的放置位（没有模型的格）判断不了。
    返回 {"state": True / False / None, "pose": "flat" / "upright" / None, "slots": [候选格 id], "vert_cm": [下限, 上限],
    "depth_cm": [候选格中沿口最低处、最高处相对内底的高度], "why": 说明}。"""
    slots = dest.get("slots") or []
    lo, hi = float(height[0]), float(height[1])
    out = {"state": None, "pose": None, "slots": [], "vert_cm": [round(lo * 100, 1), round(hi * 100, 1)], "depth_cm": None}
    if slot_id is not None:
        cand = [(i, s) for i, s in enumerate(slots) if s.get("id", i) == slot_id]
        pose = "upright" if upright else "flat"
        if upright:
            lo = hi = max(float(length), float(width))
            out["vert_cm"] = [round(lo * 100, 1), round(hi * 100, 1)]
    elif not slot_fits(dest, length, width, 0.0, round_obj) and upright_thick is not None:
        cand = [(f["slot"], slots[f["slot"]]) for f in slot_fits(dest, min(float(length), float(width)), float(upright_thick), 0.0)]
        pose = "upright"
        lo = hi = max(float(length), float(width))
        out["vert_cm"] = [round(lo * 100, 1), round(hi * 100, 1)]
    else:
        out["why"] = ("没有分配到格，平放放得进：执行时用哪个格、是否立起取决于先放的物体" if slot_fits(dest, length, width, 0.0, round_obj)
                      else "平放、立起都放不进空格")
        return out
    if not cand or any(s.get("floor_h") is None for _, s in cand):
        out["why"] = "候选格没有内底高度（不是带模型的放置目标）" if cand else "立起后也放不进空格"
        return out
    ids = [s.get("id", i) for i, s in cand]
    d_lo = min(float(s.get("rim_lo", s["rim_h"])) - float(s["floor_h"]) for _, s in cand)
    d_hi = max(float(s["rim_h"]) - float(s["floor_h"]) for _, s in cand)
    out.update(pose=pose, slots=ids, depth_cm=[round(d_lo * 100, 1), round(d_hi * 100, 1)])
    what = "立起后的长边" if pose == "upright" else "竖直尺寸"
    if all(float(s["floor_h"]) + lo > float(s["rim_h"]) + RISE_MIN for _, s in cand):
        out.update(state=True, why=f"{what} {lo * 100:.1f} cm，高出格 {ids} 的沿口（内底以上 {d_lo * 100:.1f}~{d_hi * 100:.1f} cm）")
    elif all(float(s["floor_h"]) + hi <= float(s.get("rim_lo", s["rim_h"])) for _, s in cand):
        out.update(state=False, why=f"{what}至多 {hi * 100:.1f} cm，不高于格 {ids} 的沿口最低处（内底以上 {d_lo * 100:.1f} cm）")
    else:
        out["why"] = f"{what} {lo * 100:.1f}~{hi * 100:.1f} cm 与格 {ids} 的沿口（内底以上 {d_lo * 100:.1f}~{d_hi * 100:.1f} cm）接近"
    return out


def assign_slots(dest: dict, items: list, margin: float = FIT_MARGIN, feasible=None, options_out: Optional[dict] = None) -> dict:
    """为一组物体统一分配放置位与放入方式：items 为 [{"name", "length", "width", "round": 是否按圆形计, "hint": 指定的放置位 id 或 None,
    "upright": 立起后的占地 (宽, 厚) 或 None（不能立起：捏取、不够细长）, "slots": 允许的格号列表或 None, "mode": "upright"（必须立起）或 None}]。
    返回 {名称: {"id", "along", "alongs", "tentative", "mode": "flat" / "upright"} 或 None}。
    options_out：给出时填入各件的全部候选 {名称: [{"id", "mode", "tentative"}, ...]}（按下方单件的优先顺序），供只规划的结果列出
    “每件物体能放哪些格”。
    立起放入（能立起的物体）是平放之后的候选：平放放不进的空放置位中，立起后的占地放得进的都列为候选。执行时的规则与此一致
    （pickplace._take 的 select_slot：轮到这件物体时平放放不进任何还空着的放置位才立起）。此前立起只在“平放不留余量放不进任何
    空放置位”时才作为候选：2026-11-20 两个眼镜盒与电视遥控器（约 16 × 5 cm）平放都只放得进最大的格 2，该格指定给了纸巾包，三件
    都没有分配到放置位（slots 为 None），执行时才逐件决定立起，“放入后高出沿口者排后”的排序规则对它们不起作用。
    feasible(名称, 放置位序号, mode, alongs) → bool：候选的附加必要条件（pickplace.run 给出：所用的臂在该放置位的各候选释放高度 /
    倾角下有逆解）；不满足的候选不参与分配，指定的放置位也不例外。逐件“取浪费最小者”会让小物体占掉大物体唯一放得进的放置位（2026-11-17：
    积木占了圆格，水瓶没有格可放），因此按整体分配：放入的件数最多，其次指定的放置位得到满足的件数最多，再次 tentative 的件数最少，
    再次立起放入的件数最少（立起的物体高出沿口，挡住相邻格的下放），再次立起放入而不在“适合立起放入长物体”的放置位（模型的
    upright_pref，见 dest_model.py）中的件数最少，再次所用放置位的放置顺序等级（模型的 order）之和最小，最后总的浪费面积最小。物体与放置位都很少（不超过十来个），按可选放置位由少到多的
    顺序回溯搜索。
    upright_pref（2026-11-25 用户确认）：立起放入的长物体（遥控器等）优先分到声明了它的放置位（tray7 自 2026-12-01 起为 1、2、3、4 号格，
    此前只有中间的 3、4 号格）。该项排在“立起件数”之后：不因此多立起一件，也不改变放入件数、
    建议（hint）的满足与 tentative；没有任何放置位声明 upright_pref 时该项恒为 0，结果与此前相同。
    放置顺序等级（order，2026-12-01 用户确定）：各格的 order 同时是占用的优先级，所用格的 order 之和最小者优先，排在“立起件数”与
    upright_pref 之后（2026-12-01 用户确定：7 号窄格宽 48.5 mm，立起的物体在其中没有侧向支撑，立起放入先用声明了 upright_pref 的
    1、2、3、4 号格，其中按 order 取 3 → 1 → 4 → 2；回放 20261120_r1 中没有放置规则的眼镜盒按 order 立起放进 7 号格后越出开口）。此前分配不看 order：2026-12-01 15:43 实机（旧格号，见 dest_model.py），眼镜盒分到 3 号格之后，电视遥控器按 upright_pref 与浪费面积分到右侧的
    4 号格（左臂在其上方的释放位没有逆解，执行时改放 1 号格），而用户给出的顺序是 3 号格之后占它正前方的 0 号格。没有任何放置位声明
    order 时该项恒为 0，结果与此前相同。
    tentative 排在立起之前（2026-11-24 起）：此前立起排在前面，2026-11-24 实机（任务 154013）深蓝眼镜盒（头部占地 9.8 × 5.9 cm）可以立起放进
    3 号格，却平放占了 1 号格，纸巾包只剩“tentative 的立起放进 3 号格”，执行时按实测放不进；灰色眼镜盒平放进 2 号格也是 tentative，执行时改为
    立起。tentative 的候选执行时可能放不进，立起的候选尺寸确定，只是高出沿口（之后的避障按落定后的实际姿态核对，见 pickplace.run 的 slot_check）。

    tentative：分配时的尺寸来自头部图像的粗略占地，直立的瓶子等会偏大（2026-11-17 实拍：直径约 6.5 cm 的水瓶估为 7.8 × 6.8 cm，
    留足余量后只放得进大矩形格，而它是充电宝唯一放得进的格）。因此除了按 margin 放得进的放置位，“不留余量才放得进”的放置位
    也作为候选，分配到这类放置位时标为 tentative：先为它预留，执行时按闭环接近的实测尺寸确认。指定的放置位（hint）即使按
    粗略占地放不进也作为 tentative 候选。"""
    opts = {}
    slots_ = dest.get("slots") or []
    pref_any = any(s_.get("upright_pref") for s_ in slots_)

    def off_pref(f: dict) -> bool:
        """候选 f 为立起放入、而放置位没有声明 upright_pref（有放置位声明时才计）。"""
        return bool(pref_any and f["mode"] == "upright" and not slots_[f["slot"]].get("upright_pref"))

    for it in items:
        # 硬约束（plan 的 slots / upright 或托盘模型的 place_rules，pickplace.run 给出）：it["mode"] == "upright" 时只列立起的候选，
        # it["slots"] 给出时只列其中的格；没有候选即不分配，不改用别的格或平放
        only_up = it.get("mode") == "upright"
        fits = [] if only_up else [dict(f, tentative=False, mode="flat") for f in slot_fits(dest, it["length"], it["width"], margin, bool(it.get("round")))]
        if not only_up:
            fits += [dict(f, tentative=True, mode="flat") for f in slot_fits(dest, it["length"], it["width"], 0.0, bool(it.get("round")))
                     if all(f["id"] != g["id"] for g in fits)]
        flat_any = bool(fits)
        if it.get("upright") is not None:                   # 平放放不进的空放置位：立起后的占地（宽 × 厚）放得进时作为候选
            w_, t_ = float(it["upright"][0]), float(it["upright"][1])
            up = [dict(f, tentative=False, mode="upright") for f in slot_fits(dest, w_, t_, margin)]
            up += [dict(f, tentative=True, mode="upright") for f in slot_fits(dest, w_, t_, 0.0) if all(f["id"] != g["id"] for g in up)]
            fits += [f for f in up if all(f["id"] != g["id"] for g in fits)]
        if not only_up and (flat_any or it.get("upright") is None) and it.get("hint") is not None and all(f["id"] != it["hint"] for f in fits):
            for i, s in enumerate(dest.get("slots") or []):
                if s.get("id", i) == it["hint"] and not s.get("occupied"):
                    fits.append({"slot": i, "id": it["hint"], "along": None, "margin": 0.0, "waste": 0.0, "tentative": True, "mode": "flat"})
        if it.get("slots") is not None:
            fits = [f for f in fits if f["id"] in it["slots"]]
        if feasible is not None:
            fits = [f for f in fits if feasible(it["name"], f["slot"], f["mode"], f.get("alongs") or [f.get("along")])]
        opts[it["name"]] = sorted(fits, key=lambda x: (0 if it.get("hint") is not None and x["id"] == it["hint"] else 1, x["tentative"],
                                                       x["mode"] == "upright", off_pref(x), x["waste"]))
    if options_out is not None:
        options_out.update({k: [{"id": f["id"], "mode": f["mode"], "tentative": bool(f["tentative"])} for f in v] for k, v in opts.items()})
    order = sorted(opts, key=lambda k: len(opts[k]))
    hint = {it["name"]: it.get("hint") for it in items}
    best = {"key": None, "pick": {}}

    def search(i, used, pick, n_put, n_tent, n_hint, waste, n_up=0, n_off=0, n_ord=0):
        if i == len(order):
            key = (-n_put, -n_hint, n_tent, n_up, n_off, n_ord, waste)
            if best["key"] is None or key < best["key"]:
                best["key"], best["pick"] = key, dict(pick)
            return
        if best["key"] is not None and -(n_put + len(order) - i) > best["key"][0]:
            return                                          # 剩下的全部放入也不如已有的结果
        k = order[i]
        for f in opts[k]:
            if f["id"] in used:
                continue
            pick[k] = f
            search(i + 1, used | {f["id"]}, pick, n_put + 1, n_tent + bool(f["tentative"]),
                   n_hint + (hint[k] is not None and f["id"] == hint[k]), waste + f["waste"], n_up + (f["mode"] == "upright"),
                   n_off + off_pref(f), n_ord + int(slots_[f["slot"]].get("order") or 0))
            del pick[k]
        search(i + 1, used, pick, n_put, n_tent, n_hint, waste, n_up, n_off, n_ord)

    search(0, frozenset(), {}, 0, 0, 0, 0.0)
    return {it["name"]: (None if it["name"] not in best["pick"] else
                         {k: best["pick"][it["name"]].get(k) for k in ("id", "along", "alongs", "tentative", "mode")}) for it in items}
