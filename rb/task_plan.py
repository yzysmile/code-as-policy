"""模型输出的任务序列（plan）：格式定义、校验、能力检查、到执行器（pickplace.run）参数的转换。

模型（VLM）只看一张头部相机图像与用户指令，输出一个 JSON：

    {
      "instruction": "把水瓶和毛绒玩具放进白色篓子",
      "objects": [
        {"name": "basket", "text": "white basket", "point": [230, 636], "height_cm": [10, 14]},
        {"name": "bottle", "text": ["water bottle", "bottle"], "point": [280, 820], "height_cm": [14, 22], "force_n": 3},
        {"name": "plush",  "text": "plush toy", "point": [461, 700], "height_cm": [5, 12], "soft": true}
      ],
      "tasks": [
        {"pick": "bottle", "place_in": "basket"},
        {"pick": "plush",  "place_in": "basket"}
      ],
      "before": [["bottle", "plush"]],
      "unable": [{"instruction": "把书立起来", "reason": "不支持改变物体朝向"}]
    }

objects：任务涉及的全部物体（被搬运的物体与放置目标）。没有出现在 tasks 中的物体不搬运，只作为障碍物登记（程序只避让列出的物体）。
  name        模型自取的唯一名称，tasks 中引用。
  point       必填。该物体在头部图像（1280×960）中可见部分中心附近、落在物体表面上的像素 [u, v]。
  text        英文名词短语，或按顺序尝试的短语列表（分割模型的文本提示）。可缺省，缺省时只按 point 分割。
  height_cm   [下限, 上限]：按常识估计的该物体在当前摆放姿态下的高度范围（厘米，从支撑面量到最高点）。建议每个物体都给。
  model       只用于容器：带格位的托盘、收纳盒在 rb/dest_models/ 中登记的模型名称（dest_model.py）。给出时程序按模型确定各格的位置，
              每件物体放进一个放得进的空格。
  part_of     只用于容器：没有模型的收纳盒中的一个格（孔、筒、槽）作为容器时，给出收纳盒本身的 name（收纳盒也列在 objects 中，
              不写进 tasks）。程序按图像测得该格的开口与沿口，与模型托盘的格一样对齐、直线下放、松开、直线退回；收纳盒整体在搬运时
              避让，下放时只避让该格开口以外的部分。一个格只放一件物体。格本身不单独登记为障碍物（已包含在收纳盒的占地里）。
  inside      只用于不搬运的物体：该物体已经在某个格或篓子里（以前放进去的）。没有模型的收纳盒：给出该格的 name（格须列在 objects 中并带
              part_of，不必出现在 tasks 中），程序以该格测得的开口作为它的占地登记障碍物。带模型的托盘：给出托盘的 name（带 model 的
              物体，不必是本次的放置目标），程序按 point 判断它在哪个格，以该格的开口作为它的占地。这两种情况都不按头部图像粗定位，
              所在的格视为已占用。只有一个大开口的普通容器（篓子、盒子：不带 model、不带 part_of，也不是格所属的收纳盒）：给出该容器的
              name，可以有多件物体写同一个容器；程序不单独登记这些物体、不限制再放入的件数，高出沿口的部分并入容器的高度（搬运与松开
              时物体底部高出它）。此时 height_cm 必填，含义改为“物体顶端高出所在格（容器）沿口的高度范围”，不高出沿口写 [0, 0]
              （只标记占用，不登记障碍物）。
  抓取提示（只对被搬运的物体有意义，全部可缺省）：
    soft             true：软物体（纸巾包、毛绒玩具、布料）。不必整件位于两指之间，宽于夹爪量程时捏取其一部分。
    grasp_part       抓取部位的英文名词，或按顺序尝试的列表，例如 "handle" / ["handle", "grip"]（粗细不均的物体）。
    force_n          夹持力 N（1~5，缺省 2）：易变形的空瓶、软包装用小值，装水的瓶子等重物用大值。
    grasp            "auto"（缺省）、"pinch"（捏取表面的塑料膜、布料）或 "rim"（夹沿口：开口的圆形容器，如碗、宽口杯，直径超出夹爪
                     量程时一指伸进容器、一指在外，沿半径方向闭合夹住器壁；不与 pinch_width_cm / pinch_depth_cm 一起给出）。不表示抓取方向。
    approach         抓取方向："auto"（缺省，由程序选择）、"top"（顶部下抓）或 "side"（侧向抓取）。指定时优先采用，不可行时按原有
                     规则回退（顶抓的搬运不通过时改侧抓，侧抓的跟踪不可信时检查顶抓）；捏取与夹沿口（grasp = "pinch" / "rim"）时不适用。
    pinch_width_cm / pinch_depth_cm   捏取时两指的张开宽度、指尖压入顶面以下的深度（厘米）。
    round            true：俯视为圆形的物体（瓶、罐、杯、球）。选格时占地按圆计（直径取实测的长边），不按实测的长宽比判断：
                     透明、反光的物体俯视测得的宽度偏小（2026-11-18 水瓶 Ø6.5 cm 测为 6.3 × 5.0 cm，按矩形放不进 Ø8.6 cm 的圆筒）。
tasks：每项把一件物体移到一个目标处。pick 为被搬运物体的 name，放置目标三选一：
  place_in  放进一个开口容器（篓子、盒、碗）；容器带 model 时可另给 "slot"（格的 id）指定放进哪一格，缺省由程序按尺寸选择；
            "slots"（格的 id 列表）限定只能放进这些格、"upright": true 要求立起放入（false 不得立起），两项都是硬约束（不满足时不放入，
            不改用别的格或放入方式）；
            不写时按容器模型的放置规则（dest_model 的 place_rules，例如 tray7 的遥控器、眼镜盒）；
  place_on  放在一个扁平物体（盘子、垫子、托盘）的上表面；
  place_at  放在桌面上的一个像素 [u, v] 处（头部图像）。
  执行顺序由程序决定（周围的高物体先抓、同一条臂做完再换臂、先易后难）；tasks 的顺序只在其余条件相同时起作用。
  vla（可选）：该任务交给 VLA 模型完成，值为 rb/vla_tasks.json 中登记的任务 id（例如 "tablet"、"tissue"）。必须与 place_in 一起给出，
        place_in 的容器须带登记的 model，目标格由登记表决定（slot 可缺省，给出时须相同）；该格在 VLA 任务完成之前对其余任务预留。
        带 vla 的任务把 tasks 分成若干段：段与段之间按 tasks 的顺序执行（模型决定 VLA 任务与其余任务的先后），同一段内的普通任务
        仍由程序排序；before 中跨段的先后关系须与 tasks 的顺序一致。执行见 vla.py。
before（可选）：[[先, 后], ...]，必须遵守的先后关系，两项都是被搬运物体的 name。
unable（可选）：模型判断无法用上述任务表达的指令及原因，只记录，不执行。
instruction（可选）：用户指令原文，写入任务记录。

校验分两层：validate 检查格式与引用关系；unsupported 列出格式合法、但闭环执行流程尚未实现的部分（目前只实现 place_in）。

本模块不依赖 numpy / 机械臂，可单独测试：

    cd rb && uv run --no-project --python 3.11 --with pytest python -m pytest test_task_plan.py -q
    python task_plan.py --help
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

GRASPS = ("auto", "pinch", "rim")
APPROACHES = ("auto", "top", "side")
PLACE_KEYS = ("place_in", "place_on", "place_at")
SUPPORTED_PLACE = ("place_in",)                           # 闭环执行流程已实现的放置方式
HINT_KEYS = ("soft", "grasp_part", "force_n", "grasp", "approach", "pinch_width_cm", "pinch_depth_cm", "round")
OBJECT_KEYS = {"name", "text", "point", "height_cm", "model", "part_of", "inside", "inside_slot", *HINT_KEYS}
MAX_HEIGHT_CM = 60.0
FORCE_RANGE_N = (1.0, 5.0)
TASK_KEYS = {"pick", "slot", "slots", "upright", "vla", *PLACE_KEYS}
MODELS = Path(__file__).resolve().parent / "dest_models"
VLA_TASKS = Path(__file__).resolve().parent / "vla_tasks.json"   # VLA 任务登记表（vla.py）
PLAN_KEYS = {"objects", "tasks", "before", "unable", "instruction"}

_PIXEL = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
_PHRASES = {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}, "minItems": 1}]}

# JSON Schema：供调用模型 API 时约束输出格式；结构之外的约束（名称引用、先后关系）由 validate 检查
PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["objects", "tasks"],
    "properties": {
        "instruction": {"type": "string", "description": "用户指令原文"},
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "point"],
                "properties": {
                    "name": {"type": "string", "description": "唯一名称，tasks 中引用"},
                    "text": {**_PHRASES, "description": "英文名词短语或按顺序尝试的短语列表，分割模型的文本提示，例如 \"cup\""},
                    "point": {**_PIXEL, "description": "物体可见部分中心附近、落在物体表面上的头部图像像素 [u, v]"},
                    "height_cm": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                                  "description": "物体在当前摆放姿态下的高度范围 [下限, 上限]，厘米，按常识估计"},
                    "model": {"type": "string", "description": "容器在 rb/dest_models/ 中登记的模型名称（带格位的托盘、收纳盒）"},
                    "part_of": {"type": "string", "description": "容器是没有模型的收纳盒中的一个格时，收纳盒本身的 name"},
                    "inside": {"type": "string", "description": "不搬运的物体已经在某个格或篓子里时：没有模型的格的 name（带 part_of），带模型托盘的 name（带 model，由程序按 point 判断格），"
                                                                 "或普通容器（篓子、盒子，不带 model / part_of）的 name（可多件，不限件数）；此时 height_cm 为顶端高出所在格（容器）沿口的高度范围"},
                    "inside_slot": {"type": "integer", "description": "inside 写带模型托盘的 name 时可选：物体所在的格号。知道格号时（上一次任务的执行结果、dest_pose 的叠加图）写明，程序以它为准；立着、高出沿口的物体按 point 判断不可靠"},
                    "soft": {"type": "boolean", "description": "软物体（纸巾包、毛绒玩具、布料）"},
                    "grasp_part": {**_PHRASES, "description": "抓取部位的英文名词或列表，例如 [\"handle\", \"grip\"]"},
                    "force_n": {"type": "number", "minimum": FORCE_RANGE_N[0], "maximum": FORCE_RANGE_N[1], "description": "夹持力 N"},
                    "grasp": {"type": "string", "enum": list(GRASPS)},
                    "approach": {"type": "string", "enum": list(APPROACHES), "description": "抓取方向：auto 由程序选择，top 顶部下抓，side 侧向抓取"},
                    "pinch_width_cm": {"type": "number", "exclusiveMinimum": 0},
                    "pinch_depth_cm": {"type": "number", "exclusiveMinimum": 0},
                    "round": {"type": "boolean", "description": "俯视为圆形的物体（瓶、罐、杯、球）"},
                },
            },
        },
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["pick"],
                "properties": {
                    "pick": {"type": "string", "description": "被搬运物体的 name"},
                    "place_in": {"type": "string", "description": "放进该开口容器"},
                    "place_on": {"type": "string", "description": "放在该扁平物体的上表面"},
                    "place_at": {**_PIXEL, "description": "放在桌面上的头部图像像素 [u, v] 处"},
                    "slot": {"type": "integer", "minimum": 0, "description": "place_in 的容器带 model 时，指定放进哪一格（格的 id）"},
                    "slots": {"type": "array", "minItems": 1, "items": {"type": "integer", "minimum": 0},
                              "description": "place_in 的容器带 model 时，只允许放进这些格（格的 id 列表，硬约束）"},
                    "upright": {"type": "boolean", "description": "true：必须立起放入带 model 的容器；false：不得立起（按桌面上的姿态放入）；"
                                                                  "两者都是硬约束；不写由程序决定"},
                    "vla": {"type": "string", "description": "交给 VLA 模型完成的任务 id（rb/vla_tasks.json 中登记的，例如 \"tablet\"、\"tissue\"）；"
                                                             "须与 place_in 一起给出，目标格由登记表决定"},
                },
            },
        },
        "before": {"type": "array", "items": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
                   "description": "必须遵守的先后关系 [[先, 后], ...]，均为被搬运物体的 name"},
        "unable": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["instruction", "reason"],
                "properties": {"instruction": {"type": "string"}, "reason": {"type": "string"}},
            },
        },
    },
}


def vla_registry(path: Path = VLA_TASKS) -> dict:
    """VLA 任务登记表中的任务：{任务 id: {"prompt", "dest_model", "slot", ...}}。没有登记表时为空。"""
    if not path.exists():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")).get("tasks") or {})


def vla_monitor_notes(path: Path = VLA_TASKS) -> dict:
    """Agent 周期监测的场景与过程说明：{VLA prompt: 登记表的 monitor_scene + 该任务的 monitor}。没有登记表或两项都没有时为空。"""
    if not path.exists():
        return {}
    reg = json.loads(path.read_text(encoding="utf-8"))
    scene = reg.get("monitor_scene") or ""
    out = {}
    for spec in (reg.get("tasks") or {}).values():
        text = "".join(x for x in (scene, spec.get("monitor") or "") if x)
        if spec.get("prompt") and text:
            out[spec["prompt"]] = text
    return out


def has_vla(plan: dict) -> bool:
    return any(isinstance(t, dict) and t.get("vla") is not None for t in plan.get("tasks") or [])


def segments(plan: dict) -> list:
    """plan（已通过 validate）按带 vla 的任务分段，保持 tasks 的顺序：[{"kind": "run", "tasks": [...], "before": [...]} |
    {"kind": "vla", "task": {...}}, ...]。run 段的 tasks 为 pickplace.run 的任务格式（pick / place_in / slot），before 只保留段内的先后关系。"""
    out: list = []
    for t in plan["tasks"]:
        if t.get("vla") is not None:
            out.append({"kind": "vla", "task": dict(t)})
            continue
        if not out or out[-1]["kind"] != "run":
            out.append({"kind": "run", "tasks": [], "before": []})
        out[-1]["tasks"].append(dict({"pick": t["pick"], "place_in": t["place_in"]}, **{k: t[k] for k in ("slot", "slots", "upright") if t.get(k) is not None}))
    for seg in out:
        if seg["kind"] == "run":
            names = {t["pick"] for t in seg["tasks"]}
            seg["before"] = [list(b) for b in (plan.get("before") or []) if b[0] in names and b[1] in names]
    return out


def _vla_errors(plan: dict, by_name: dict) -> List[str]:
    """带 vla 的任务的检查（validate 调用；其余格式错误已由 validate 报告时不重复）。"""
    errs: List[str] = []
    tasks = [t for t in plan.get("tasks") or [] if isinstance(t, dict)]
    if not any(t.get("vla") is not None for t in tasks):
        return errs
    reg = vla_registry()
    reserved: dict = {}                                   # (容器, 格) → VLA 任务 id
    for i, t in enumerate(tasks):
        v = t.get("vla")
        if v is None:
            continue
        where = f"tasks[{i}]（{t.get('pick')}）"
        if not isinstance(v, str) or v not in reg:
            errs.append(f"{where}.vla {v!r} 不是登记的 VLA 任务（rb/vla_tasks.json：{sorted(reg)}）")
            continue
        spec = reg[v]
        c = t.get("place_in")
        if c is None:
            errs.append(f"{where} 的 vla 必须与 place_in 一起给出（放进 {spec['dest_model']} 的 {spec['slot']} 号格）")
            continue
        if c in by_name and by_name[c].get("model") != spec["dest_model"]:
            errs.append(f"{where} 的 VLA 任务 {v} 只能放进 model 为 {spec['dest_model']!r} 的容器，{c} 的 model 为 {by_name[c].get('model')!r}")
        if t.get("slot") is not None and t["slot"] != spec["slot"]:
            errs.append(f"{where} 的 slot {t['slot']} 与 VLA 任务 {v} 的目标格 {spec['slot']} 不同（VLA 任务的目标格由登记表决定，可缺省）")
        o = by_name.get(t.get("pick")) or {}
        if o.get("inside") or o.get("model") or o.get("part_of"):
            errs.append(f"{where} 的物体 {t.get('pick')} 带 inside / model / part_of，不能交给 VLA")
        key = (c, spec["slot"])
        if key in reserved:
            errs.append(f"{where} 与 VLA 任务 {reserved[key]} 的目标格相同（{c} 的 {spec['slot']} 号格）")
        reserved.setdefault(key, v)
    for name, o in by_name.items():                       # 已在托盘里的物体（inside + inside_slot）占着 VLA 的目标格
        if (o.get("inside"), o.get("inside_slot")) in reserved:
            errs.append(f"{name} 已在 {o['inside']} 的 {o['inside_slot']} 号格（inside_slot），该格是 VLA 任务 "
                        f"{reserved[(o['inside'], o['inside_slot'])]} 的目标格：先取出该物体，或不执行这项 VLA 任务")
    for i, t in enumerate(tasks):
        if t.get("vla") is None and t.get("place_in") is not None and (t["place_in"], t.get("slot")) in reserved:
            errs.append(f"tasks[{i}]（{t.get('pick')}）指定的 {t['place_in']} {t['slot']} 号格预留给 VLA 任务 {reserved[(t['place_in'], t['slot'])]}")
    seg_of, k = {}, -1                                    # 跨段的 before 须与 tasks 的顺序一致
    prev_vla = True
    for t in tasks:
        if t.get("vla") is not None or prev_vla:
            k += 1
        prev_vla = t.get("vla") is not None
        seg_of[t.get("pick")] = k
    for b in plan.get("before") or []:
        if isinstance(b, (list, tuple)) and len(b) == 2 and b[0] in seg_of and b[1] in seg_of and seg_of[b[0]] > seg_of[b[1]]:
            errs.append(f"before {list(b)} 与 tasks 的顺序矛盾：带 vla 的任务按 tasks 的顺序分段执行，{b[0]} 排在 {b[1]} 所在的段之后")
    return errs


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_pixel(v, size: Optional[Tuple[int, int]]) -> bool:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        return False
    if not all(_is_number(x) for x in v):
        return False
    return size is None or (0 <= v[0] < size[0] and 0 <= v[1] < size[1])


def _is_phrases(v) -> bool:
    """非空字符串，或非空的非空字符串列表。"""
    if isinstance(v, str):
        return bool(v.strip())
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(isinstance(s, str) and s.strip() for s in v)


def is_plain_container(o: dict) -> bool:
    """o 作为 inside 的目标时是否为只有一个大开口的普通容器（篓子、盒子）：不带 model、不带 part_of，本身也不在别的容器里。
    格所属的收纳盒（被其他物体的 part_of 指向）不是普通容器，由调用方另行排除。"""
    return o.get("model") is None and o.get("part_of") is None and o.get("inside") is None


def validate(plan, image_size: Optional[Tuple[int, int]] = (1280, 960)) -> List[str]:
    """检查 plan 的格式与引用关系，返回错误说明列表（空列表表示通过）。不检查可达性，也不检查是否已实现（见 unsupported）。

    顺序约束：一个物体被放上 / 放进了其他物体之后，承载它的物体不能再被抓取（否则上面的物体会掉落或一起移动，
    结果不确定）；需要先移走上面的物体。
    """
    errs: List[str] = []
    if not isinstance(plan, dict):
        return ["plan 必须是 JSON 对象，包含 objects 与 tasks"]
    for k in sorted(set(plan) - PLAN_KEYS):
        errs.append(f"plan 含未定义的字段 {k!r}（允许：{sorted(PLAN_KEYS)}）")
    objects, tasks = plan.get("objects"), plan.get("tasks")
    if not isinstance(objects, list) or not objects:
        errs.append("objects 必须是非空列表")
        objects = []
    if not isinstance(tasks, list) or not tasks:
        errs.append("tasks 必须是非空列表")
        tasks = []
    if plan.get("instruction") is not None and not isinstance(plan["instruction"], str):
        errs.append("instruction 必须是字符串")
    names: dict = {}
    for i, o in enumerate(objects):
        where = f"objects[{i}]"
        if not isinstance(o, dict):
            errs.append(f"{where} 必须是对象")
            continue
        for k in sorted(set(o) - OBJECT_KEYS):
            errs.append(f"{where} 含未定义的字段 {k!r}（允许：{sorted(OBJECT_KEYS)}）")
        name = o.get("name")
        if not isinstance(name, str) or not name.strip():
            errs.append(f"{where}.name 必须是非空字符串")
            continue
        if name in names:
            errs.append(f"{where}.name {name!r} 与 objects[{names[name]}] 重复")
        names.setdefault(name, i)
        where = f"{where}（{name}）"
        if not _is_pixel(o.get("point"), image_size):
            errs.append(f"{where}.point 必须给出，且是图像范围内的 [u, v]"
                        + (f"（图像 {image_size[0]}×{image_size[1]}）" if image_size else ""))
        if o.get("text") is not None and not _is_phrases(o["text"]):
            errs.append(f"{where}.text 必须是非空的英文短语，或非空的短语列表")
        hc = o.get("height_cm")
        if o.get("inside_slot") is not None and o.get("inside") is None:
            errs.append(f"{where}.inside_slot 只能与 inside 一起给出（已在带模型托盘里的物体所在的格号）")
        if o.get("inside") is not None:
            # 已在格里的物体：height_cm 为顶端高出该格沿口的高度范围，必填，可以为 0（不高出沿口）
            if not isinstance(o["inside"], str) or not o["inside"].strip():
                errs.append(f"{where}.inside 必须是非空字符串（物体所在的格的 name，或带模型托盘的 name）")
            if o.get("model") is not None or o.get("part_of") is not None:
                errs.append(f"{where} 不能同时给出 inside 与 model / part_of：inside 只用于放在格里的物体")
            if o.get("inside_slot") is not None and (isinstance(o["inside_slot"], bool) or not isinstance(o["inside_slot"], int)):
                errs.append(f"{where}.inside_slot 必须是整数（物体所在的带模型托盘的格号）")
            if not (_is_pixel(hc, None) and 0 <= hc[0] <= hc[1] <= MAX_HEIGHT_CM):
                errs.append(f"{where}.height_cm 必须给出：已在格里的物体写顶端高出该格沿口的高度范围 [下限, 上限]，"
                            f"0 ≤ 下限 ≤ 上限 ≤ {MAX_HEIGHT_CM:.0f}（厘米），不高出沿口写 [0, 0]")
        elif hc is not None and not (_is_pixel(hc, None) and 0 < hc[0] <= hc[1] <= MAX_HEIGHT_CM):
            errs.append(f"{where}.height_cm 必须是 [下限, 上限]，0 < 下限 ≤ 上限 ≤ {MAX_HEIGHT_CM:.0f}（厘米）")
        if o.get("model") is not None and not (isinstance(o["model"], str) and o["model"].strip()):
            errs.append(f"{where}.model 必须是非空字符串（rb/dest_models/ 中的模型名称）")
        if o.get("part_of") is not None:
            if not isinstance(o["part_of"], str) or not o["part_of"].strip():
                errs.append(f"{where}.part_of 必须是非空字符串（收纳盒本身的 name）")
            elif o.get("model") is not None:
                errs.append(f"{where} 不能同时给出 model 与 part_of：带模型的托盘按模型确定各格，不需要单独列出格")
        if o.get("soft") is not None and not isinstance(o["soft"], bool):
            errs.append(f"{where}.soft 必须是 true / false")
        if o.get("round") is not None and not isinstance(o["round"], bool):
            errs.append(f"{where}.round 必须是 true / false")
        if o.get("grasp_part") is not None and not _is_phrases(o["grasp_part"]):
            errs.append(f"{where}.grasp_part 必须是非空的英文名词，或非空的名词列表")
        fn = o.get("force_n")
        if fn is not None and not (_is_number(fn) and FORCE_RANGE_N[0] <= fn <= FORCE_RANGE_N[1]):
            errs.append(f"{where}.force_n 必须是 {FORCE_RANGE_N[0]:g}~{FORCE_RANGE_N[1]:g} 之间的数（N）")
        if o.get("grasp") is not None and o["grasp"] not in GRASPS:
            errs.append(f"{where}.grasp 需为 {' / '.join(GRASPS)}，收到 {o['grasp']!r}（抓取方向用 approach）")
        if o.get("approach") is not None and o["approach"] not in APPROACHES:
            errs.append(f"{where}.approach 需为 {' / '.join(APPROACHES)}，收到 {o['approach']!r}")
        for k in ("pinch_width_cm", "pinch_depth_cm"):
            if o.get(k) is not None and not (_is_number(o[k]) and o[k] > 0):
                errs.append(f"{where}.{k} 必须是正数（厘米）")
            elif o.get(k) is not None and o.get("grasp") == "rim":
                errs.append(f"{where}.{k} 只用于 grasp = \"pinch\"；夹沿口（grasp = \"rim\"）的张开宽度与深度由程序确定")
    by_name = {o["name"]: o for o in objects if isinstance(o, dict) and isinstance(o.get("name"), str)}
    for name, o in by_name.items():                       # part_of 的引用关系：须指向另一个物体，且该物体本身不是格
        parent = o.get("part_of")
        if not isinstance(parent, str) or not parent.strip():
            continue
        if parent == name:
            errs.append(f"{name}.part_of 不能指向自身")
        elif parent not in by_name:
            errs.append(f"{name}.part_of {parent!r} 不在 objects 的 name 中")
        elif by_name[parent].get("part_of") is not None:
            errs.append(f"{name}.part_of 指向的 {parent} 本身也是一个格（part_of 只能有一层）")
    organizers = {o.get("part_of") for o in by_name.values() if isinstance(o.get("part_of"), str)}
    for name, o in by_name.items():                       # inside 的引用关系：格（带 part_of）、带模型的托盘（带 model）或普通容器
        cav = o.get("inside")
        if not isinstance(cav, str) or not cav.strip():
            continue
        if cav == name:
            errs.append(f"{name}.inside 不能指向自身")
        elif cav not in by_name:
            errs.append(f"{name}.inside {cav!r} 不在 objects 的 name 中")
        elif cav in organizers:
            errs.append(f"{name}.inside 指向的 {cav} 是格所属的收纳盒：写所在格的 name（该格单独列在 objects 中并带 part_of）")
        elif by_name[cav].get("inside") is not None:
            errs.append(f"{name}.inside 指向的 {cav} 本身也带 inside：inside 只能指向格、带模型的托盘或普通容器")
        elif is_plain_container(by_name[cav]) and o.get("inside_slot") is not None:
            errs.append(f"{name}.inside_slot 只用于带模型的托盘：{cav} 是没有格的普通容器，不写 inside_slot")
    picked: set = set()
    carrying: dict = {}                                   # 物体 name → 已放在其上 / 其内的物体
    for i, t in enumerate(tasks):
        where = f"tasks[{i}]"
        if not isinstance(t, dict):
            errs.append(f"{where} 必须是对象")
            continue
        for k in sorted(set(t) - TASK_KEYS):
            errs.append(f"{where} 含未定义的字段 {k!r}（允许：{sorted(TASK_KEYS)}）")
        pick = t.get("pick")
        if not isinstance(pick, str) or pick not in names:
            errs.append(f"{where}.pick {pick!r} 不在 objects 的 name 中")
            pick = None
        given = [k for k in PLACE_KEYS if t.get(k) is not None]
        if len(given) != 1:
            errs.append(f"{where} 必须且只能给出 place_in / place_on / place_at 中的一个，收到 {given}")
            continue
        key = given[0]
        dest = t[key]
        if key == "place_at":
            if not _is_pixel(dest, image_size):
                errs.append(f"{where}.place_at 必须是图像范围内的 [u, v]")
            dest = None
        elif not isinstance(dest, str) or dest not in names:
            errs.append(f"{where}.{key} {dest!r} 不在 objects 的 name 中")
            dest = None
        elif dest == pick:
            errs.append(f"{where} 的放置目标与被抓物体相同（{pick}）")
            dest = None
        if t.get("slot") is not None and not (key == "place_in" and isinstance(t["slot"], int) and not isinstance(t["slot"], bool) and t["slot"] >= 0):
            errs.append(f"{where}.slot 必须是非负整数，且只能与 place_in 一起使用")
        sl = t.get("slots")
        if sl is not None and not (key == "place_in" and isinstance(sl, list) and sl and len(set(map(repr, sl))) == len(sl)
                                   and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in sl)):
            errs.append(f"{where}.slots 必须是不重复的非负整数列表（允许的格号），且只能与 place_in 一起使用")
        if t.get("upright") is not None and not (key == "place_in" and isinstance(t["upright"], bool)):
            errs.append(f"{where}.upright 必须是 true / false，且只能与 place_in 一起使用")
        if pick is not None and carrying.get(pick):
            errs.append(f"{where} 要抓取 {pick}，但前面的任务已把 {carrying[pick]} 放在其上或其内；需要先移走这些物体")
        if pick is not None:
            picked.add(pick)
            for held in carrying.values():                # pick 被拿走后不再由原来的物体承载
                if pick in held:
                    held.remove(pick)
            if dest is not None:
                carrying.setdefault(dest, []).append(pick)
    before = plan.get("before")
    if before is not None:
        if not isinstance(before, list):
            errs.append("before 必须是 [[先, 后], ...]")
        else:
            for i, b in enumerate(before):
                if not (isinstance(b, (list, tuple)) and len(b) == 2 and all(isinstance(x, str) for x in b)):
                    errs.append(f"before[{i}] 必须是 [先, 后] 两个名称")
                elif b[0] == b[1] or b[0] not in picked or b[1] not in picked:
                    errs.append(f"before[{i}] {list(b)} 的两项须是不同的、在 tasks 中被搬运的物体")
    errs.extend(_vla_errors(plan, by_name))
    unable = plan.get("unable")
    if unable is not None and not (isinstance(unable, list) and all(
            isinstance(u, dict) and isinstance(u.get("instruction"), str) and isinstance(u.get("reason"), str) for u in unable)):
        errs.append("unable 必须是 [{\"instruction\": 字符串, \"reason\": 字符串}, ...]")
    return errs


def unsupported(plan: dict) -> List[str]:
    """plan 已通过 validate，但闭环执行流程（pickplace.run）尚未实现的部分，返回说明列表（空列表表示都能执行）。

    目前只实现 place_in（放进开口容器，物体底部高出容器沿口后松开；带 model 或 part_of 的格对齐后下放）；每件物体只能被搬运一次；
    容器本身与格所属的收纳盒不能被搬运；没有模型的格（part_of）一格只放一件，已在格或容器里的物体（inside）不能被抓取，装有物体的
    容器不能被搬运。普通容器（篓子，见 is_plain_container）不限件数：其中已有的物体（inside）不影响再放入。"""
    errs: List[str] = []
    picks, dests = [], set()
    for i, t in enumerate(plan["tasks"]):
        key = next(k for k in PLACE_KEYS if t.get(k) is not None)
        if key not in SUPPORTED_PLACE:
            errs.append(f"tasks[{i}]（{t['pick']}）的 {key} 尚未实现：目前只支持 {' / '.join(SUPPORTED_PLACE)}（放进开口容器）")
        else:
            dests.add(t[key])
        picks.append(t["pick"])
    objs = {o["name"]: o for o in plan["objects"]}
    have = sorted(p.stem for p in MODELS.glob("*.json")) if MODELS.exists() else []
    slots_of = {}
    for name, o in objs.items():
        if o.get("model") is None:
            continue
        if o["model"] not in have:
            errs.append(f"{name} 的 model {o['model']!r} 没有登记（已有：{have}）")
        else:
            slots_of[name] = [s["id"] for s in json.loads((MODELS / f"{o['model']}.json").read_text(encoding="utf-8"))["slots"]]
    for i, t in enumerate(plan["tasks"]):
        if t.get("place_in") is None or (t.get("slot") is None and t.get("slots") is None and t.get("upright") is None):
            continue
        given = [k for k in ("slot", "slots", "upright") if t.get(k) is not None]
        if objs[t["place_in"]].get("model") is None:
            errs.append(f"tasks[{i}]（{t['pick']}）给了 {' / '.join(given)}，但容器 {t['place_in']} 没有 model")
            continue
        have_ = slots_of.get(t["place_in"])
        if have_ is not None and t.get("slot") is not None and t["slot"] not in have_:
            errs.append(f"tasks[{i}]（{t['pick']}）的 slot {t['slot']} 不在 {t['place_in']} 的放置位 {have_} 中")
        if have_ is not None and t.get("slots") is not None and not set(t["slots"]) <= set(have_):
            errs.append(f"tasks[{i}]（{t['pick']}）的 slots {t['slots']} 不全在 {t['place_in']} 的放置位 {have_} 中")
        if t.get("slot") is not None and t.get("slots") is not None and t["slot"] not in t["slots"]:
            errs.append(f"tasks[{i}]（{t['pick']}）的 slot {t['slot']} 不在它自己的 slots {t['slots']} 中")
    for name in sorted({p for p in picks if picks.count(p) > 1}):
        errs.append(f"{name} 出现在多项任务中：每件物体目前只能被搬运一次")
    for name in sorted(set(picks) & dests):
        errs.append(f"{name} 既被搬运又作为放置目标：目前容器不能被搬运")
    parents = {o["part_of"] for o in objs.values() if o.get("part_of")}
    for name in sorted(set(picks) & parents):
        errs.append(f"{name} 是格所属的收纳盒，不能被搬运")
    for name in sorted(parents & dests):
        errs.append(f"{name} 是收纳盒本身：放进其中某一格时，把该格单独列为容器（part_of: {name!r}），place_in 写该格")
    # 没有模型的格：内底未知，放过东西之后再放第二件会压在前一件上；与带模型的托盘一样一格一件
    held = {}                                             # 格 → 已在其中的物体（inside）
    for name, o in objs.items():
        if o.get("inside") is not None:
            held.setdefault(o["inside"], []).append(name)
    for name in sorted(n_ for n_ in set(picks) if objs[n_].get("inside") is not None):
        errs.append(f"{name} 已在 {objs[name]['inside']} 里（inside）：从格或容器里取出物体尚未实现")
    for name in sorted(set(picks) & set(held)):
        errs.append(f"{name} 里有物体 {held[name]}（inside）：装有物体的容器不能被搬运")
    into = {}
    for t in plan["tasks"]:
        c = t.get("place_in")
        if c is not None and objs[c].get("part_of") is not None:
            into.setdefault(c, []).append(t["pick"])
    for c in sorted(into):
        if held.get(c):
            errs.append(f"格 {c} 里已有 {held[c]}（inside），不能再放入 {into[c]}：一个格只放一件，请换一个空格")
        elif len(into[c]) > 1:
            errs.append(f"{into[c]} 都要放进格 {c}：一个格只放一件，请分到不同的格")
    return errs


def to_run(plan: dict) -> tuple:
    """plan（已通过 validate 与 unsupported，且不含 vla 任务，见 segments）→ pickplace.run 的参数 (objects, tasks, before)。
    objects 原样传递（字段名与 run 一致）。"""
    if has_vla(plan):
        raise ValueError("plan 含 vla 任务：按 segments 分段执行（vla.do）")
    tasks = [dict({"pick": t["pick"], "place_in": t["place_in"]}, **{k: t[k] for k in ("slot", "slots", "upright") if t.get(k) is not None})
             for t in plan["tasks"]]
    return list(plan["objects"]), tasks, [list(b) for b in (plan.get("before") or [])]


def main() -> int:
    ap = argparse.ArgumentParser(description="校验模型输出的任务序列（plan）JSON：格式与引用关系，以及是否含尚未实现的放置方式。不连接机械臂。")
    ap.add_argument("plan", nargs="?", help="plan 的 JSON 文件路径；缺省从标准输入读取")
    ap.add_argument("--schema", action="store_true", help="打印 plan 的 JSON Schema 后退出")
    args = ap.parse_args()
    if args.schema:
        print(json.dumps(PLAN_SCHEMA, ensure_ascii=False, indent=1))
        return 0
    raw = open(args.plan, encoding="utf-8").read() if args.plan else sys.stdin.read()
    try:
        plan = json.loads(raw)
    except json.JSONDecodeError as e:
        print(json.dumps({"accepted": False, "stage": "format", "errors": [f"不是合法的 JSON：{e}"]}, ensure_ascii=False, indent=1))
        return 1
    errs, stage = validate(plan), "format"
    if not errs:
        errs, stage = unsupported(plan), "capability"
    print(json.dumps({"accepted": not errs, **({"stage": stage} if errs else {}), "errors": errs}, ensure_ascii=False, indent=1))
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
