"""带模型的放置目标：由三维模型（STL）生成各放置位的几何，供任务执行时使用（见 dest.py 的 from_model 与 dest_pose.py）。

模型文件 rb/dest_models/<名称>.json（单位 mm，模型系原点在外形包围盒中心的底面上，z 向上）：

    {"name", "description", "size": [x, y, z],
     "outline": [[x, y], ...]              外形在底面上的轮廓（多边形）
     "rim": [[x, y, z], ...]               外形轮廓上各点处的顶面高度（沿口可以是倾斜的）
     "slots": [{"id", "shape": "rect" | "round", "centre": [x, y], "size": [沿 x, 沿 y], "angle_deg": 开口矩形长边相对 x 轴的角度,
                "rim": [最低, 最高], "floor": 底面高度, "contour": [[x, y, z], ...] 开口边线上的点（z 为该处的沿口高度）,
                "order": 放置顺序等级（可选）, "upright_pref": 是否适合立起放入长物体（可选）}, ...]}

放置位按“自上而下看到的高度低于整体高度一半的连通区域”提取：适用于格位自上而下开口、格壁高于格底的托盘与收纳盒。

tray7 的格号（2026-12-01 16:03 起）：格号改用用户的编号（1–7），slots 按格号排列（序号 = 格号 − 1）；此前注释、日志、任务记录与回放
记录中的格号为旧编号（0–6，序号 = 格号）。对照（机器人在模型的 −y 一侧）：
    旧 0 → 1   前排中间 123 × 77.5 mm            旧 4 → 4   中排右侧 81.5 × 77.5 mm
    旧 1 → 2   前排右侧 123 × 77.5 mm            旧 5 → 6   圆格 Ø87 mm
    旧 2 → 5   左侧大格 165.5 × 87.5 mm          旧 6 → 7   后排窄长格 158.5 × 48.5 mm
    旧 3 → 3   中排中间 81.5 × 77.5 mm

格的 order 与 upright_pref 由人按托盘相对机器人的摆放方式填写（build 不生成；重新 build 覆盖同名文件之后须重新填写），换一种托盘只改
模型文件、不改代码；两项都缺省时任务的排序与分配不受影响：
    order         非负整数，小者优先：既是放入的先后（放进同一个托盘的两件物体，分配到的格都声明了 order 时，等级小者先放，order.py 规则 3），
                  也是占用的优先级（dest.assign_slots：所用格的 order 之和最小者优先）。tray7（机器人在 −y 一侧）按用户 2026-12-01 16:03 给出的
                  编号与优先级 7 3 1 4 2 5 6：7 号窄条格 0，中间一列 3 号 1、1 号 2，右侧一列 4 号 3、2 号 4，左侧的 5 号大格 5，6 号圆格 6。
                  此前（当天上午，旧编号）为 6 号 0、5 号圆格 1、3 号 2、0 号 3、4 号 4、1 号与 2 号 5，且分配不看 order
    upright_pref  true 表示立起放入的长物体（遥控器等）优先分到该格（dest.assign_slots）。tray7 为 1、2、3、4 号格（2026-12-01 用户确定；
                  此前只有 3、4 号格）：7 号窄格宽 48.5 mm，立起的物体在其中没有侧向支撑，不作为立起放入的优先格。该项排在 order 之和
                  之前（dest.assign_slots）：立起的物体先在这四个格中按 order 取 3 → 1 → 4 → 2

模型的放置规则 place_rules（可选，由人填写；build 不生成）：[{"keywords": [...], "slots": [格号, ...], "upright": true / false,
"prefer": 格号, "why": 说明}]。物体的 name 或 text 含某条规则的任一关键词（不分大小写）时（place_rule；pickplace.run 执行）：
    slots / upright  硬约束：只能放进 slots 中的格；upright 为 true 时必须立起放入，为 false 时不得立起（按桌面上的姿态放入），不写时
                     由程序决定；plan 的任务里写了 slots / upright 时以 plan 为准
    prefer           建议：plan 的任务没有写 slot 时，作为它的 slot（放不进或到不了时程序仍可改用别的格）
tray7（用户 2026-11-30）：遥控器、眼镜盒立起放进中间与右侧的 1、2、3、4 号格，不进 5 号大格（纸巾包）与 6 号圆格（瓶子）；纸巾包
优先 5 号格，瓶子优先 6 号圆格。纸巾包不得立起（用户 2026-12-01：立起的纸巾包高出沿口，放不进去）。

模型的分割短语 text（可选，由人填写；build 不生成）：英文名词短语列表，经实拍核对能稳定分割出整件目标。plan 中带该模型的物体在头部
图像上分割时，这些短语接在 plan 的 text 之后依次尝试（seg_text；pickplace.run 的登记与 sail/generate_plan.py 的 point 吸附）：plan 的
短语分割不到时仍能找到实例，不退回到点提示。tray7 为 ["organizer", "desk organizer"]：2026-12-04 11:30 之后 new_4090 的头部图像上
“organizer tray” 在 75 张快照中只有 54 张分割得到托盘（11:48 实机因此退回点提示，point 落在桌布上，分到桌布），两者都是 75 / 75；
12-01 ~ 12-03 每 4 张取一张共 299 张，“organizer” 297 张恰好一个实例、1 张两个，与 “organizer tray” 相同。

    cd rb && uv run --no-project --python 3.11 --with numpy --with opencv-python-headless python dest_model.py build <模型.stl> --name tray7
    cd rb && uv run --no-project --python 3.11 --with numpy --with opencv-python-headless python dest_model.py show tray7
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

MODELS = Path(__file__).resolve().parent / "dest_models"
RES = 0.5                          # 俯视高度图的分辨率 mm
MIN_SLOT_AREA = 400.0              # 放置位开口面积的下限 mm²
RING = 6.0                         # 取沿口高度时，开口边线向外扩的宽度 mm
ROUND_MIN = 0.88                   # 开口轮廓的圆度（4π·面积 / 周长²）不低于该值时记为圆形


def read_stl(path) -> np.ndarray:
    """读取 STL（二进制或 ASCII），返回三角形顶点 (N, 3, 3)。"""
    raw = Path(path).read_bytes()
    n = int(np.frombuffer(raw[80:84], "<u4")[0]) if len(raw) >= 84 else -1
    if n >= 0 and 84 + 50 * n == len(raw):                  # 二进制：80 字节文件头 + 三角形数 + 每个三角形 50 字节
        rec = np.frombuffer(raw[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        return rec["v"].astype(float)
    v = [l.split()[1:4] for l in raw.decode(errors="ignore").splitlines() if l.lstrip().startswith("vertex")]
    if not v or len(v) % 3:
        raise ValueError(f"{path} 不是可识别的 STL 文件")
    return np.array(v, float).reshape(-1, 3, 3)


def height_map(tri: np.ndarray, res: float = RES) -> tuple:
    """自上而下的高度图：(zm (H, W)，没有表面的格为 -1；包围盒最小点 lo；最大点 hi)。按面积在三角形上均匀取点后取每格的最大 z。"""
    import cv2

    v = tri.reshape(-1, 3)
    lo, hi = v.min(0), v.max(0)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    cnt = np.maximum(1, np.ceil(area * (10.0 / max(res * res * 4, 1e-9)))).astype(int)
    idx = np.repeat(np.arange(len(tri)), cnt)
    rng = np.random.default_rng(0)
    r1, r2 = rng.random(len(idx)), rng.random(len(idx))
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    pts = np.vstack([tri[idx, 0] + r1[:, None] * e1[idx] + r2[:, None] * e2[idx], v])
    w, h = int(np.ceil((hi[0] - lo[0]) / res)) + 1, int(np.ceil((hi[1] - lo[1]) / res)) + 1
    gx, gy = np.floor((pts[:, 0] - lo[0]) / res).astype(int), np.floor((pts[:, 1] - lo[1]) / res).astype(int)
    zm = np.full((h, w), -1.0)
    np.maximum.at(zm, (gy, gx), pts[:, 2] - lo[2])
    return cv2.medianBlur(zm.astype(np.float32), 3).astype(float), lo, hi


def build(stl_path, name: str, description: str = "", res: float = RES) -> dict:
    """由 STL 生成放置目标模型（字典，见模块说明）。"""
    import cv2

    zm, lo, hi = height_map(read_stl(stl_path), res)
    size = hi - lo
    org = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])])       # 模型系原点（外形包围盒中心）在 STL 坐标中的位置

    def xy(px):                                             # 高度图像素 (列, 行) → 模型系 mm
        return np.asarray(px, float) * res + lo[:2] - org

    solid = (zm >= 0).astype(np.uint8)
    top = cv2.dilate(zm.astype(np.float32), np.ones((int(2 * RING / res) + 1,) * 2, np.uint8))   # 邻域内的最高处：边线点处的沿口高度
    cs, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outer = max(cs, key=cv2.contourArea)
    poly = cv2.approxPolyDP(outer, 1.0 / res, True).reshape(-1, 2)
    step = max(1, len(outer) // 120)
    rim = [[*xy(p), float(top[p[1], p[0]])] for p in outer.reshape(-1, 2)[::step]]
    cav = ((zm >= 0) & (zm < 0.5 * size[2])).astype(np.uint8)
    cav = cv2.morphologyEx(cav, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(cav, connectivity=4)
    slots = []
    for k in range(1, nlab):
        if stats[k, cv2.CC_STAT_AREA] * res * res < MIN_SLOT_AREA:
            continue
        m = (lab == k).astype(np.uint8)
        c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
        if rw < rh:                                         # 约定 size[0] 为长边，angle 为长边相对 x 轴的角度
            rw, rh, ang = rh, rw, ang + 90.0
        circ = 4 * np.pi * cv2.contourArea(c) / max(cv2.arcLength(c, True) ** 2, 1e-9)
        ring = (cv2.dilate(m, np.ones((int(2 * RING / res) + 1,) * 2, np.uint8)) > 0) & (cav == 0) & (zm > 0.5 * size[2])
        st = max(1, len(c) // 60)
        contour = [[*xy(p), float(top[p[1], p[0]])] for p in c.reshape(-1, 2)[::st]]
        slots.append({"shape": "round" if circ >= ROUND_MIN else "rect", "centre": [round(float(x), 1) for x in xy((cx, cy))],
                      "size": [round(float(rw * res), 1), round(float(rh * res), 1)], "angle_deg": round(float(ang) % 180.0, 1),
                      "rim": [round(float(np.percentile(zm[ring], 5)), 1), round(float(np.percentile(zm[ring], 95)), 1)],
                      "floor": round(float(np.median(zm[lab == k])), 1),
                      "contour": [[round(float(x), 1) for x in p] for p in contour]})
    slots.sort(key=lambda s: (round(s["centre"][1] / 20.0), s["centre"][0]))
    for i, s in enumerate(slots):
        s["id"] = i
    return {"name": name, "description": description, "units": "mm", "size": [round(float(x), 1) for x in size],
            "outline": [[round(float(x), 1) for x in xy(p)] for p in poly],
            "rim": [[round(float(x), 1) for x in p] for p in rim], "slots": slots}


def load(name: str) -> dict:
    """读取 rb/dest_models/<name>.json。找不到时抛出 FileNotFoundError（列出已有的模型）。"""
    path = MODELS / f"{name}.json"
    if not path.exists():
        have = sorted(p.stem for p in MODELS.glob("*.json")) if MODELS.exists() else []
        raise FileNotFoundError(f"没有放置目标模型 {name!r}（已有：{have}）；用 dest_model.py build 生成")
    return validate(json.loads(path.read_text(encoding="utf-8")))


def validate(model: dict) -> dict:
    """检查模型中由人填写的可选字段（各格的 order、upright_pref，含义见文件开头），返回 model；类型不符时抛出 ValueError（说明模型、
    格的编号与字段）。order 须为非负整数、upright_pref 须为布尔值：写成字符串或小数时比较结果与填写者的意图不符，在读取模型时即拒绝。"""
    for s in model.get("slots") or []:
        o = s.get("order")
        if o is not None and (isinstance(o, bool) or not isinstance(o, int) or o < 0):
            raise ValueError(f"放置目标模型 {model.get('name')!r} 的格 {s.get('id')} 的 order 须为非负整数（小者先放），现为 {o!r}")
        u = s.get("upright_pref")
        if u is not None and not isinstance(u, bool):
            raise ValueError(f"放置目标模型 {model.get('name')!r} 的格 {s.get('id')} 的 upright_pref 须为 true / false，现为 {u!r}")
    ids = {s.get("id") for s in model.get("slots") or []}
    for i, r in enumerate(model.get("place_rules") or []):
        kw, sl = r.get("keywords"), r.get("slots")
        if not (isinstance(kw, list) and kw and all(isinstance(k, str) and k for k in kw)):
            raise ValueError(f"放置目标模型 {model.get('name')!r} 的 place_rules[{i}].keywords 须为非空的字符串列表，现为 {kw!r}")
        if sl is not None and not (isinstance(sl, list) and sl and set(sl) <= ids):
            raise ValueError(f"放置目标模型 {model.get('name')!r} 的 place_rules[{i}].slots 须为格号列表（{sorted(ids)} 的子集），现为 {sl!r}")
        if r.get("prefer") is not None and r["prefer"] not in ids:
            raise ValueError(f"放置目标模型 {model.get('name')!r} 的 place_rules[{i}].prefer 须为格号（{sorted(ids)} 之一），现为 {r['prefer']!r}")
        if not isinstance(r.get("upright", False), bool):
            raise ValueError(f"放置目标模型 {model.get('name')!r} 的 place_rules[{i}].upright 须为 true / false，现为 {r.get('upright')!r}")
    tx = model.get("text")
    if tx is not None and not (isinstance(tx, list) and tx and all(isinstance(k, str) and k for k in tx)):
        raise ValueError(f"放置目标模型 {model.get('name')!r} 的 text 须为非空的字符串列表，现为 {tx!r}")
    return model


def seg_text(model: dict, text=None) -> Optional[list]:
    """带该模型的物体在头部图像上分割时依次尝试的短语：plan 的 text（字符串或列表）在前，模型的 text 中不重复的短语接在后面（见文件开头）。
    两者都没有时为 None（只用点提示）。"""
    own = [text] if isinstance(text, str) else list(text or [])
    out = own + [p for p in model.get("text") or [] if p not in own]
    return out or None


def place_rule(model: dict, name: str, text=None) -> Optional[dict]:
    """模型的放置规则（place_rules）中第一条“关键词出现在物体的 name 或 text 中”的规则：{"slots": 允许的格号列表或 None, "upright": True
    必须立起 / False 不得立起 / None 不限, "prefer": 建议的格号或 None, "why"}；没有规则或都不匹配时为 None。比较不分大小写，name 中的下划线按空格计。"""
    texts = text if isinstance(text, (list, tuple)) else ([] if text is None else [text])
    words = " ".join(str(x) for x in [name, *texts]).lower().replace("_", " ")
    for r in model.get("place_rules") or []:
        if any(k.lower() in words for k in r["keywords"]):
            return {"slots": None if r.get("slots") is None else list(r["slots"]), "upright": r.get("upright"), "prefer": r.get("prefer"),
                    "why": r.get("why")}
    return None


def names() -> list:
    return sorted(p.stem for p in MODELS.glob("*.json")) if MODELS.exists() else []


def describe(model: dict) -> str:
    rows = [f"{model['name']}：{model.get('description') or ''} 外形 {model['size'][0]:.0f} × {model['size'][1]:.0f} × {model['size'][2]:.0f} mm，"
            f"{len(model['slots'])} 个放置位"]
    for s in model["slots"]:
        rows.append(f"  #{s['id']} {'圆' if s['shape'] == 'round' else '矩形'}  中心 ({s['centre'][0]:7.1f}, {s['centre'][1]:7.1f})  "
                    f"开口 {s['size'][0]:6.1f} × {s['size'][1]:5.1f}  长边方向 {s['angle_deg']:5.1f}°  沿口 {s['rim'][0]:.0f}~{s['rim'][1]:.0f}  "
                    f"底面 {s['floor']:.1f}  净深 {s['rim'][0] - s['floor']:.0f}~{s['rim'][1] - s['floor']:.0f}"
                    + ("" if s.get("order") is None else f"  放置顺序 {s['order']}") + ("  立起放入优先" if s.get("upright_pref") else ""))
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="放置目标模型：由 STL 生成各放置位（格）的中心、开口、沿口与底面高度，保存为 rb/dest_models/<名称>.json。")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="由 STL 生成模型文件")
    b.add_argument("stl", help="STL 文件路径（二进制或 ASCII，单位 mm，开口朝 +z）")
    b.add_argument("--name", required=True, help="模型名称（plan 中容器的 model 字段）")
    b.add_argument("--description", default="", help="一句话说明（写入模型文件，供模型决策时参考）")
    b.add_argument("--out", default=None, help="输出路径；缺省 rb/dest_models/<名称>.json")
    s = sub.add_parser("show", help="打印已有模型的放置位列表")
    s.add_argument("name", help="模型名称")
    sub.add_parser("list", help="列出已有的模型名称")
    args = ap.parse_args()
    if args.cmd == "list":
        print("\n".join(names()))
        return 0
    if args.cmd == "show":
        print(describe(load(args.name)))
        return 0
    model = build(args.stl, args.name, args.description)
    out = Path(args.out) if args.out else MODELS / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, ensure_ascii=False, indent=1), encoding="utf-8")
    print(describe(model))
    print(f"已写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
