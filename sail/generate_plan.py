#!/usr/bin/env python3
"""用 OpenAI 兼容网关（Chat Completions）生成并校验 llm_grasp 的 task plan。

三张相机图 + sail/plan_prompt_vlm.md + 用户指令 → VLM → plan.json（经 rb/task_plan.py 校验）。
头部图像缩放为 1000×1000 发送，模型输出的 point 为 0–1000 坐标，保存前换算回头部原图像素（1280×960）。

模型与网关默认读取 sail/agent_config.json，命令行参数优先；API key 只从配置指定的环境变量获取。
  --list-models            列出网关可用模型后退出（需要 API key）
  --model <ID>             直接指定模型
  模型为空                 先列出模型，在终端用序号交互选择
  --no-vla                 不使用 VLA（实验一，以及实验二 VLA 先行之后）：模型仍写出 vla 任务时移入 unable 并打印警告
成功后保存 plan.json 与 plan.timing.json（初始规划耗时，不含 token 统计）。
交给模型的输入与模型的最终输出另存在 --output 旁（无论 plan 是否通过校验）：<output>.request.json、<output>.response.txt。
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# rb/ 的模块（task_plan、segment）按平铺模块导入（rb/ 不是包，rb 内部也这样互相导入）。sail/ 与 rb/ 同级：
# 把 rb/ 加入 sys.path（排在 sail/ 之后、site-packages 之前），使本目录的脚本可从任意工作目录运行，且不复制、不改动 rb/ 的代码。
SAIL_DIR = Path(__file__).resolve().parent
RB_DIR = SAIL_DIR.parent / "rb"
for _p in (str(RB_DIR), str(SAIL_DIR)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import task_plan  # noqa: E402

ROOT = SAIL_DIR.parent
PROMPT_PATH = SAIL_DIR / "plan_prompt_vlm.md"   # VLM 用的精炼提示词；Claude Code 会话读的完整说明是 docs/plan_prompt.md
DEFAULT_OUTPUT = ROOT / "plan.json"
DEFAULT_BASE_URL = "https://hub.roban-ai.com/v1"
DEFAULT_AGENT_CONFIG = SAIL_DIR / "agent_config.json"
DEFAULT_SEG_SOCK = "/tmp/llm_grasp_sam.sock"    # 与 rb/segment.py 的 SOCK 相同；环境变量 SAM_SOCK 可覆盖
HEAD_SIZE = (1280, 960)        # 头部图像像素尺寸：plan.json 的 point 坐标系
NORM_SCALE = 1000.0            # 模型输出的 point 为 0–1000 坐标（豆包原生 grounding 格式），由 norm_to_pixels 换算为像素
MODEL_HEAD_SIZE = (1000, 1000)  # 头部图像缩放到该尺寸再发送：模型按像素或按 0–1000 归一化作答，数值都相同
LAST_MAX_AGE_H = 12.0          # 上一次执行结果的时效（小时）：更早的不提供给模型（托盘可能已被重新布置）


class _ZhHelpFormatter(argparse.RawDescriptionHelpFormatter):
    def add_usage(self, usage, actions, groups, prefix=None):
        return super().add_usage(usage, actions, groups, "用法：" if prefix is None else prefix)


def zh_parser(description: str) -> argparse.ArgumentParser:
    """--help 全部为中文的命令行解析器：argparse 自带的 usage、options 与 -h 的说明改为中文（sail.py 共用）。"""
    ap = argparse.ArgumentParser(description=description, formatter_class=_ZhHelpFormatter, add_help=False)
    ap._optionals.title = "选项"
    ap.add_argument("-h", "--help", action="help", help="显示本帮助后退出")
    return ap


def load_agent_config(path: Path) -> dict:
    config = {"provider": "openai", "model": "", "base_url": os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
              "api_key_env": "LLM_API_KEY", "thinking": None}
    path = Path(path)
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(stored, dict):
            raise ValueError(f"Agent 配置必须是 JSON 对象：{path}")
        config.update({key: stored[key] for key in config if key in stored})
    if not isinstance(config["provider"], str) or not config["provider"]:
        raise ValueError(f"Agent 配置的 provider 不能为空：{path}")
    if not isinstance(config["model"], str) or not isinstance(config["base_url"], str) or not config["base_url"]:
        raise ValueError(f"Agent 配置的 model/base_url 格式错误：{path}")
    if not isinstance(config["api_key_env"], str) or not config["api_key_env"]:
        raise ValueError(f"Agent 配置的 api_key_env 不能为空：{path}")
    if config["thinking"] is not None and not isinstance(config["thinking"], dict):
        raise ValueError(f"Agent 配置的 thinking 必须是对象或 null：{path}")
    return config


def image_url(path: Path, quality: int = 85, size=None) -> str:
    """转 JPEG 后 base64。size=None 时像素尺寸不变；给出 (宽, 高) 时先缩放到该尺寸（头部图像用 MODEL_HEAD_SIZE，见 norm_to_pixels）。"""
    try:
        import cv2

        img = cv2.imread(str(path))
        if img is not None:
            if size is not None:
                img = cv2.resize(img, tuple(int(v) for v in size), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
            if ok:
                return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:  # noqa: BLE001  cv2 不可用时退回原始字节
        if size is not None:
            raise
        pass
    if size is not None:
        raise ValueError(f"无法读取或缩放图像：{path}")
    mime = mimetypes.guess_type(path.name)[0]
    if mime not in {"image/png", "image/jpeg", "image/webp"}:
        raise ValueError(f"不支持的图像格式：{path}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _request_json(url: str, api_key: str, timeout: float, body: dict | None = None) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def list_models(base_url: str, api_key: str, timeout: float) -> list[str]:
    """GET <base_url>/models，返回模型 ID 列表（保持网关返回顺序）。"""
    payload = _request_json(base_url.rstrip("/") + "/models", api_key, timeout)
    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ValueError(f"模型列表响应不符合 OpenAI 格式：{str(payload)[:500]}")
    ids: list[str] = []
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            ids.append(item["id"])
        elif isinstance(item, str):
            ids.append(item)
    if not ids:
        raise ValueError("模型列表为空：网关没有返回可用的模型 ID")
    return ids


def choose_model_interactive(models: list[str]) -> str:
    """在终端按序号选择模型。输入为空或非法时要求重新输入。"""
    print("网关可用模型：", file=sys.stderr)
    for i, model_id in enumerate(models, 1):
        print(f"  [{i}] {model_id}", file=sys.stderr)
    while True:
        try:
            raw = input(f"选择模型序号 [1-{len(models)}]（直接回车=1，输入 q 退出）：").strip()
        except EOFError:
            raise SystemExit("没有可交互的终端，请改用 --model <ID> 或 --list-models。")
        if raw.lower() in {"q", "quit", "exit"}:
            raise SystemExit("已取消。")
        if raw == "":
            return models[0]
        if raw.isdigit() and 1 <= int(raw) <= len(models):
            return models[int(raw) - 1]
        print("输入无效，请重新输入序号。", file=sys.stderr)


def loggable_messages(messages: list) -> list:
    """messages 的可保存副本（交给模型的输入落盘用）：image_url 中的 base64 图像数据换成占位文字，其余内容原样保留。
    图像的来源文件与发送尺寸由调用方另记（请求文件的 images 字段）。"""
    out = []
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list):
            parts = []
            for p in content:
                url = (p.get("image_url") or {}).get("url") if isinstance(p, dict) and p.get("type") == "image_url" else None
                if isinstance(url, str) and url.startswith("data:"):
                    p = dict(p, image_url=dict(p["image_url"], url="<base64 图像数据已省略，来源见 images>"))
                parts.append(p)
            m = dict(m, content=parts)
        out.append(m)
    return out


def write_request(path: Path, body: dict, images: dict) -> None:
    """请求体另存为 JSON（不含 API key）：messages 经 loggable_messages 去掉 base64 图像数据，images 为图像来源。"""
    data = {k: v for k, v in body.items() if k != "messages"}
    data.update(messages=loggable_messages(body["messages"]), images=images)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def payload_text(payload: dict) -> str:
    """模型输出的原文；响应中没有 content 时返回整个响应的 JSON。"""
    try:
        return response_text(payload)
    except ValueError:
        return json.dumps(payload, ensure_ascii=False)


def response_text(payload: dict) -> str:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"VLM 响应缺少 choices[0].message.content：{payload}") from exc
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(item.get("text", "") for item in content if isinstance(item, dict))
    raise ValueError("VLM 返回的 content 不是文本")


def norm_to_pixels(plan: dict, size=HEAD_SIZE) -> dict:
    """把模型输出的 0–1000 归一化坐标（objects[].point、tasks[].place_at）就地换算为头部图像像素，返回 {物体名: (原值, 像素)}。
    2026-11-30：发送 1280×960 原图时，doubao-seed-evolving 时而输出像素坐标、时而输出 0–1000 归一化坐标（平板、遥控器的 point
    按 1.28 / 0.96 的比例偏移，平板被判到 VLA 预留的 2 号格，plan 被拒绝），在提示词中给出换算公式后又出现重复换算。
    现把头部图像缩放为 MODEL_HEAD_SIZE（1000×1000）再发送，两种解读的数值一致，程序统一按 0–1000 换算回原图像素。
    超出 [0, 1000] 的值按同一比例换算后不截断，由 task_plan.validate 报告越界；格式错误的值原样保留，同样交给校验。"""
    w, h = size

    def conv(p):
        if not (isinstance(p, (list, tuple)) and len(p) == 2
                and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in p)):
            return p
        x, y = float(p[0]), float(p[1])
        u, v = int(round(x * w / NORM_SCALE)), int(round(y * h / NORM_SCALE))
        return [min(u, w - 1) if 0 <= x <= NORM_SCALE else u, min(v, h - 1) if 0 <= y <= NORM_SCALE else v]

    changed = {}
    for o in plan.get("objects") or []:
        if isinstance(o, dict) and "point" in o:
            new = conv(o["point"])
            changed[o.get("name")] = (o["point"], new)
            o["point"] = new
    for t in plan.get("tasks") or []:
        if isinstance(t, dict) and isinstance(t.get("place_at"), (list, tuple)):
            t["place_at"] = conv(t["place_at"])
    return changed


SAME_POINT_PX = 12.0            # 两件被抓物体的 point 相距不足该值（头部原图像素）时判为同一个点


def same_point_errors(plan: dict) -> list:
    """tasks 中两件被抓物体的 point 相同（相距不足 SAME_POINT_PX）时的说明列表。2026-12-01 16:28 实机：VLM 把白色遥控器的 point 写成与
    旁边细长黑遥控器相同的 [990, 692]，两件登记在同一位置，互相判为“抓取位进入相邻物体”，都没有抓取。"""
    picks = {t.get("pick") for t in plan.get("tasks") or [] if isinstance(t, dict)}
    objs = [o for o in plan.get("objects") or [] if isinstance(o, dict) and o.get("name") in picks
            and isinstance(o.get("point"), (list, tuple)) and len(o["point"]) == 2]
    errs = []
    for i, a in enumerate(objs):
        for b in objs[i + 1:]:
            if ((a["point"][0] - b["point"][0]) ** 2 + (a["point"][1] - b["point"][1]) ** 2) ** 0.5 < SAME_POINT_PX:
                errs.append(f"{a['name']} 与 {b['name']} 的 point 相同（{a['point']} 与 {b['point']}）：每件物体的 point 须取在它自己的表面上；"
                            "同一件物体不要列两次")
    return errs


def parse_plan(text: str, image_size=HEAD_SIZE) -> dict:
    cleaned = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1)
    try:
        plan = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"VLM 输出不是纯 JSON：{exc}\n输出开头：{text[:500]}") from exc
    if not isinstance(plan, dict):
        raise ValueError("VLM 输出的 JSON 顶层必须是对象")
    changed = norm_to_pixels(plan, image_size)
    if changed:
        print("已把 0–1000 归一化 point 换算为头部图像像素：", file=sys.stderr)
        for name, (old, new) in changed.items():
            print(f"  {name}: {old} -> {new}", file=sys.stderr)
    errors = task_plan.validate(plan, image_size)
    if errors:
        raise ValueError("plan 格式校验失败：\n- " + "\n- ".join(errors))
    unsupported = task_plan.unsupported(plan)
    if unsupported:
        raise ValueError("plan 包含当前尚不支持的任务：\n- " + "\n- ".join(unsupported))
    same = same_point_errors(plan)
    if same:
        raise ValueError("plan 的物体定位有误：\n- " + "\n- ".join(same))
    return plan


NO_VLA_NOTE = ("本次运行不使用 VLA（操作模型）：tasks 中不要写 \"vla\" 字段，任务提示词规则 8（VLA 任务）本次不适用，其中的目标格也不预留。"
               "已在收纳盒格内的物体（包括此前由 VLA 放入的）一律按规则 6 列为格内物体（写 inside），不写进 tasks、不写入 unable。"
               "桌面上的纸巾包、充电宝用几何抓放完成；桌面上的平板电脑只能由 VLA 完成：照常列入 objects（不写进 tasks，程序只避让），"
               "并写入 unable（黑色细长条是遥控器，不是平板）。"
               "VLA 使用的工具（铲子：红色撮箕，内衬透明气泡膜）只作为障碍物列入 objects，不写进 tasks、不写入 unable。\n")


def vla_placed_specs(ids) -> list[tuple[str, dict]]:
    """--vla-placed 的任务 id → [(任务 id, 登记表条目)]；没有登记的 id 抛出 ValueError。"""
    reg = task_plan.vla_registry()
    unknown = [i for i in ids if i not in reg]
    if unknown:
        raise ValueError(f"VLA 任务 {unknown} 没有登记（登记的任务：{sorted(reg)}）")
    return [(i, reg[i]) for i in ids]


def _vla_object_label(vid: str, spec: dict) -> str:
    """登记表 object 字段中冒号之前的物体名（例如“平板电脑”），没有时为任务 id。"""
    return str(spec.get("object") or vid).split("：", 1)[0] or vid


def vla_placed_note(placed: list[tuple[str, dict]]) -> str:
    """VLA 先行（run_task.sh --vla）后操作员确认已放好的物体 → 给模型的说明：这些物体由程序登记在目标格，plan 中不再出现。"""
    rows = []
    for vid, spec in placed:
        lo, hi = (spec.get("height_above_rim_cm") or [0, 0])[:2]
        rows.append(f"  {spec.get('dest_model') or 'tray'} 的 {spec['slot']} 号格：{_vla_object_label(vid, spec)}（{vid}），顶端高出沿口约 {lo}~{hi} cm")
    return ("本次任务开始时 VLA（操作模型）已把以下物体放进收纳盒，操作员已确认放好：\n" + "\n".join(rows) + "\n"
            "程序按上面的格号登记这些物体（视为已占用的格）：objects、tasks、unable 中都不要写这些物体（不按上面关于 VLA 物体与格内物体的说明处理），"
            "也不要把这些格分配给其他物体（tasks 的 slot / slots 不写这些格号）。\n")


def inject_vla_placed(plan: dict, placed: list[tuple[str, dict]]) -> list[str]:
    """把 VLA 先行后操作员确认已放好的物体按登记表登记进 plan（与 rb/vla.py 的 inside_entry、sail.SailRunner._vla_inside 相同：
    point 取托盘的 point，inside / inside_slot 为目标格，height_cm 为登记表的 height_above_rim_cm）。托盘为 model 等于登记表
    dest_model（没有时 name 等于它）的物体；plan 中没有该托盘时不登记。模型仍写出的同名物体、登记在同一格的物体及以它们为 pick 的
    任务、before 中的先后关系一并删除；tasks 的 slot / slots 去掉这些格号。返回改动说明（逐条打印）。"""
    notes: list[str] = []
    objs = plan.setdefault("objects", [])
    for vid, spec in placed:
        dest = spec.get("dest_model") or "tray"
        cont = next((o for o in objs if o.get("model") == dest), None) or next((o for o in objs if o.get("name") == dest), None)
        if cont is None or cont.get("point") is None:
            notes.append(f"{vid}：plan 中没有托盘 {dest}，不登记")
            continue
        slot = int(spec["slot"])
        drop = {o["name"] for o in objs if o.get("name") == vid
                or (o.get("inside") == cont["name"] and o.get("inside_slot") is not None and int(o["inside_slot"]) == slot)}
        if drop:
            notes.append(f"{vid}：删除 plan 中的 {sorted(drop)}（同名或登记在 {slot} 号格）")
        objs[:] = [o for o in objs if o["name"] not in drop]
        removed = [t["pick"] for t in plan.get("tasks") or [] if t.get("pick") in drop]
        if removed:
            notes.append(f"{vid}：删除以这些物体为 pick 的任务 {removed}")
        plan["tasks"] = [t for t in plan.get("tasks") or [] if t.get("pick") not in drop]
        if plan.get("before"):
            plan["before"] = [b for b in plan["before"] if b[0] not in drop and b[1] not in drop]
        for t in plan["tasks"]:
            if t.get("place_in") != cont["name"]:
                continue
            if t.get("slot") is not None and int(t["slot"]) == slot:
                t.pop("slot")
                notes.append(f"{t['pick']}：去掉指定的 {slot} 号格（已由 {vid} 占用）")
            if t.get("slots") and slot in [int(x) for x in t["slots"]]:
                rest = [x for x in t["slots"] if int(x) != slot]
                if rest:
                    t["slots"] = rest
                else:
                    t.pop("slots")
                notes.append(f"{t['pick']}：slots 去掉 {slot} 号格（已由 {vid} 占用）")
        lo, hi = (float(v) for v in (spec.get("height_above_rim_cm") or [0.0, 0.0])[:2])
        objs.append({"name": vid, "point": list(cont["point"]), "inside": cont["name"], "inside_slot": slot,
                     "height_cm": [max(0.0, lo), max(0.0, hi, lo)]})
        notes.append(f"{vid}：登记在 {cont['name']} 的 {slot} 号格，顶端高出沿口 [{max(0.0, lo):g}, {max(0.0, hi, lo):g}] cm")
    return notes


def plan_vla_placed(plan_path: Path) -> list[str]:
    """生成 plan_path 时按登记表登记在目标格的 VLA 任务（plan 旁 .timing.json 的 vla_placed，按任务 id 排序）；没有记录时为空列表。
    run_task.sh 复用 plan（--plan）前与本次的登记集合比较，不同时重新生成（复用的 plan 只含生成时的登记，桌面上的物体与任务无法按本次
    的结果增删；2026-12-04 18:48 复用了不带 VLA 的 18:40 的 plan）。"""
    try:
        timing = json.loads(Path(plan_path).with_suffix(".timing.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return sorted({str(v) for v in timing.get("vla_placed") or [] if v})


def strip_vla_tasks(plan: dict) -> list[str]:
    """--no-vla 时模型仍写出的 VLA 任务：从 tasks 移入 unable（物体留在 objects 中，程序只避让），before 中涉及它们的先后关系一并删除。
    返回被移出的物体名。此前整个 plan 被拒绝、run_task.sh 随之结束（VLA 先行之后其余物体都不再执行）。"""
    names = [t.get("pick") for t in plan.get("tasks") or [] if isinstance(t, dict) and t.get("vla") is not None]
    if not names:
        return []
    plan["tasks"] = [t for t in plan["tasks"] if not (isinstance(t, dict) and t.get("vla") is not None)]
    if plan.get("before"):
        plan["before"] = [b for b in plan["before"] if b[0] not in names and b[1] not in names]
        if not plan["before"]:
            plan.pop("before")
    plan.setdefault("unable", []).extend(
        {"instruction": f"收纳 {n}", "reason": "本次运行不使用 VLA，模型给出的 VLA 任务已由程序移入 unable（只避让该物体）"} for n in names)
    return names


def last_occupancy(logs_root: Path, max_age_h: float = LAST_MAX_AGE_H, now: float | None = None) -> dict | None:
    """logs_root（各次 rb_server 输出目录的上一级，即 logs/）下最近一次真机执行结束时带模型托盘各格的登记：
    {"task": 任务目录名, "age_min": 距今分钟数, "slots": {托盘: {格号: {"name", "text", "above_rim_cm"}}}}；没有、或超过 max_age_h 时为 None。
    取该任务最后一次 do 的结果（exec/results/exec_NNNN_result.json）中的 occupancy：每次 do 都按 plan 的 inside 重新登记，最后一次即任务
    结束时的状态；该次放入但没有完成的物体（source 为 release、不在 completed 中，例如松开后不在格里）不计入。只规划的任务没有 exec 结果，
    跳过。只列出目录名、不递归遍历（logs 下的拍摄目录很大）：按 rb_server 输出目录名（时间）由新到旧，取第一个有执行结果的任务。
    实验二 VLA 失败后确认重新规划的任务（run_task.sh）：重新规划后的执行在 <任务>/replan/ 下，在原执行之后，有结果时取它。"""
    found = None
    for sess in sorted((p for p in Path(logs_root).glob("2*") if p.is_dir()), key=lambda p: p.name, reverse=True):
        for task in sorted(sess.glob("task_*"), key=lambda p: p.name, reverse=True):
            for base in (task / "replan", task):
                res = sorted(base.glob("exec/results/exec_*_result.json"))
                if res:
                    found = (task, base, res[-1])
                    break
            if found:
                break
        if found:
            break
    if found is None:
        return None
    task, base, f = found
    age_min = ((time.time() if now is None else now) - f.stat().st_mtime) / 60.0
    if age_min > max_age_h * 60.0:
        return None
    try:
        r = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:                                    # 物体的分割短语（帮助模型对照外观）：取自该任务的 plan.json，缺少时只给 name
        texts = {o.get("name"): o.get("text") for o in json.loads((base / "plan.json").read_text(encoding="utf-8")).get("objects") or []}
    except (OSError, json.JSONDecodeError, AttributeError):
        texts = {}
    done = set(r.get("completed") or [])
    slots: dict = {}
    for c, occ in (r.get("occupancy") or {}).items():
        for sid, v in occ.items():
            if v.get("source") == "release" and v.get("name") not in done:
                continue
            t = texts.get(v.get("name"))
            slots.setdefault(c, {})[int(sid)] = {"name": v.get("name"), "text": " / ".join(t) if isinstance(t, list) else t,
                                                 "above_rim_cm": v.get("above_rim_cm")}
    return {"task": task.name, "age_min": round(age_min, 1), "slots": slots} if slots else None


def last_occupancy_note(last: dict) -> str:
    """last_occupancy 的结果 → 给模型的说明（规则 6 的 inside_slot 只取自这里）。"""
    rows = []
    for c, slots in last["slots"].items():
        items = "；".join(f"{sid} 号格：{v['name']}" + (f"（{v['text']}）" if v.get("text") else "")
                         + (f"，顶端高出沿口约 {v['above_rim_cm']} cm" if v.get("above_rim_cm") else "") for sid, v in sorted(slots.items()))
        rows.append(f"  {c}：{items}")
    return (f"上一次任务（{last['task']}，约 {round(last['age_min'])} 分钟前结束）结束时程序登记的托盘各格中的物体（来自执行结果；之后可能被人"
            "取出、放入或移动）：\n" + "\n".join(rows) + "\n"
            "图像中已在格里的物体与某条登记的外观、所在位置相符时，inside_slot 写该条登记的格号；对不上的不写 inside_slot（规则 6）。\n")


def build_messages(head: Path, left_wrist: Path, right_wrist: Path, instruction: str, quality: int = 85,
                   no_vla: bool = False, last: dict | None = None, vla_placed: list | None = None) -> list[dict]:
    """no_vla=True：不使用 VLA（实验一，以及实验二 VLA 先行之后），在提示中追加 NO_VLA_NOTE；生成后另由 main 把仍写出的 VLA 任务移入 unable。
    last：last_occupancy 的结果（上一次任务结束时的托盘登记），给出时追加 last_occupancy_note。
    vla_placed：VLA 先行后操作员确认已放好的物体（vla_placed_specs 的结果），给出时追加 vla_placed_note。"""
    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    user_text = (
        f"任务指令：\n{instruction}\n\n"
        "请依据随附三张图片和下方 llm_grasp 任务提示词生成 plan。\n"
        "必须只输出一个 JSON 对象，不输出 Markdown、代码围栏或解释。\n"
        "JSON 必须符合 rb/task_plan.py 的 plan 格式。所有 point 必须是头部图像（1000×1000）上的坐标 [x,y]，"
        "取值 0–1000，原点在左上角，x 向右、y 向下；程序收到后换算为原图像素。\n"
        "图像顺序为：头部（唯一坐标来源）、左腕、右腕。\n"
        + (NO_VLA_NOTE if no_vla else "")
        + (vla_placed_note(vla_placed) if vla_placed else "")
        + (last_occupancy_note(last) if last else "没有上一次任务的托盘登记：已在格里的物体一律不写 inside_slot（规则 6）。\n") + "\n"
        f"llm_grasp 任务提示词与规则：\n{prompt}"
    )
    content: list[dict] = [{"type": "text", "text": user_text}]
    for name, path, size in (("头部", head, MODEL_HEAD_SIZE), ("左腕", left_wrist, None), ("右腕", right_wrist, None)):
        content.append({"type": "text", "text": f"{name}相机图像：{path.name}"})
        content.append({"type": "image_url", "image_url": {"url": image_url(path, quality, size), "detail": "high"}})
    return [
        {"role": "system", "content": "你是 llm_grasp 的任务计划生成器。严格遵守用户提供的任务提示词和输出约束。"},
        {"role": "user", "content": content},
    ]


SNAP_SAME_IOU = 0.8             # 吸附后两件被抓物体所用的掩码重合度不低于该值时，判为吸附到了同一个实例
SNAP_MAX_PX = 60.0              # 吸附采用的文本实例离 VLM point 的最大距离（头部原图像素；point 在掩码内为 0，否则为到掩码最近像素的距离）
#                                 2026-12-03 new_4090 当天 42 个 point：被抓物体吸附位移至多 37 px（托盘的 point 在掩码内，移到质心至多 145 px）。
#                                 同日 13:17 “light blue case / blue case” 只分割出蓝色的纸巾包，浅蓝眼镜盒的 point（正确）被移到 703 px 外的纸巾包上，
#                                 两件物体登记在同一实例：纸巾包被“自己”挡住，眼镜盒判为找不到，两件都没有尝试


def snap_points_to_masks(head: Path, plan: dict, seg_sock: str, out_dir: Path) -> dict:
    """把每个物体的 point 吸附到头部图上的 SAM 掩码内，避免 VLM 像素坐标不准导致 resolve 失败。

    对每个物体：按 text 短语逐段做文本分割（带模型的托盘另接模型登记的短语，rb/dest_model.seg_text），在离 point 不超过 SNAP_MAX_PX
    （point 在掩码内为 0）的实例中选掩码质心最接近 VLM point、且优先包含该 point 者；新 point 取掩码内部点（质心若在掩码内，否则取
    掩码上离原点最近的像素）。文本没有这样的实例（没有实例，或实例都离 point 太远：文本短语匹配到了别的物体）时，回退到在原点及四周
    尝试点提示；疑似背景的点提示掩码（桌布花纹等，rb/shadow.background）不采用，只有这类掩码的物体记入返回字典的 "background"
    （调用方据此请模型改正 point）。若仍无实例，保留原 point 并记录到返回字典，由调用方决定是否写入。
    2026-12-04 11:48 new_4090：tray7 的 point 落在托盘左壁外的桌布上，“organizer tray” 没有实例，点提示分到桌布（68 块），point
    被吸附到桌布上；rb 按该掩码估计的托盘位姿把 6 号格算到托盘外，水瓶放在桌面上。
    吸附之后再查一次 tasks 中两件被抓物体的 point 是否相同（same_point_errors 的判据，或吸附所用的掩码重合度 ≥ SNAP_SAME_IOU）：原始 point
    不同、吸附后相同时，吸附位移较大者退回原始 point（返回字典的 "reverted"）。
    """
    import cv2
    import numpy as np

    import dest_model                           # rb/dest_model.py、rb/shadow.py（同上）
    import segment as seg                        # rb/segment.py（rb/ 已在 sys.path 中，见文件开头）
    import shadow

    out_dir.mkdir(parents=True, exist_ok=True)
    head = Path(head).resolve()
    changed: dict[str, tuple[list[int], list[int]]] = {}
    failed: list[str] = []
    far_all: dict[str, list[str]] = {}          # 物体 → 离 point 太远而不采用的文本实例
    used: dict[str, object] = {}                # 物体 → 吸附所用的掩码
    background: dict[str, str] = {}             # 点提示只分到疑似背景的物体 → 说明（point 很可能没有落在物体上）

    def _load_mask(path: str):
        if not path or not os.path.exists(path):
            return None
        m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        return (m > 127).astype(np.uint8) if m is not None else None

    def _centroid(m):
        ys, xs = np.nonzero(m)
        return float(xs.mean()), float(ys.mean())

    def _nearest(m, pt):
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return None
        d = (xs - pt[0]) ** 2 + (ys - pt[1]) ** 2
        i = int(np.argmin(d))
        return float(xs[i]), float(ys[i])

    def _inside(m, pt):
        x, y = int(round(pt[0])), int(round(pt[1]))
        if x < 0 or x >= m.shape[1] or y < 0 or y >= m.shape[0]:
            return False
        return bool(m[y, x] > 0)

    def _interior(m, pt):
        cx, cy = _centroid(m)
        if _inside(m, (cx, cy)):
            return cx, cy
        return _nearest(m, pt) or (cx, cy)

    def _dist(m, pt) -> float:
        """point 到掩码的距离：在掩码内为 0，否则为到最近像素的距离。"""
        if _inside(m, pt):
            return 0.0
        q = _nearest(m, pt)
        return float("inf") if q is None else float(np.hypot(q[0] - pt[0], q[1] - pt[1]))

    def _instances(text: str | None, points: list[list[float]] | None):
        try:
            data = seg.request(str(head), text=text, points=points, out_dir=str(out_dir), sock=seg_sock)
        except Exception as exc:  # noqa: BLE001  分割服务不可用：保留原点，外层会报错
            raise RuntimeError(f"SAM 服务不可用（{seg_sock}）：{exc}") from exc
        out = []
        for it in data.get("instances", []):
            m = _load_mask(it.get("mask_png"))
            if m is None or int(m.sum()) == 0:
                continue
            out.append((it, m))
        return out

    for obj in plan.get("objects", []):
        pt = obj.get("point")
        if not pt or len(pt) != 2:
            continue
        pt = [float(pt[0]), float(pt[1])]
        phrases = obj.get("text")
        if obj.get("model"):
            try:
                phrases = dest_model.seg_text(dest_model.load(obj["model"]), phrases)
            except (FileNotFoundError, ValueError):   # 模型没有登记：parse_plan 已报告，这里只用 plan 的短语
                pass
        if isinstance(phrases, str):
            phrases = [phrases]
        elif not phrases:
            phrases = [None]

        best: tuple[tuple, np.ndarray] | None = None
        far: list[str] = []                     # 离 point 太远而不采用的文本实例（写入返回字典的 "far"）
        for ph in phrases:
            try:
                cand = _instances(ph, None)
            except RuntimeError:
                raise
            for _it, m in cand:
                d_m = _dist(m, pt)
                cx, cy = _centroid(m)
                if d_m > SNAP_MAX_PX:
                    far.append(f"'{ph}' 的实例（质心 [{round(cx)}, {round(cy)}]）离 point {d_m:.0f} px")
                    continue
                key = ((0 if d_m == 0.0 else 1), (cx - pt[0]) ** 2 + (cy - pt[1]) ** 2)
                if best is None or key < best[0]:
                    best = (key, m)
        if far and best is None:
            far_all[obj["name"]] = far

        bg_shape = None
        if best is None:
            # 回退：对原点及四周做点提示；疑似背景的掩码不采用
            for du, dv in ((0, 0), (30, 0), (-30, 0), (0, 30), (0, -30), (45, 45), (-45, -45)):
                cand = _instances(None, [[pt[0] + du, pt[1] + dv]])
                for _it, m in cand:
                    is_bg, sh = shadow.background(m)
                    if is_bg:
                        bg_shape = bg_shape or sh
                        continue
                    cx, cy = _centroid(m)
                    key = ((cx - pt[0]) ** 2 + (cy - pt[1]) ** 2,)
                    if best is None or key < best[0]:
                        best = (key, m)

        if best is None:
            failed.append(obj["name"])
            if bg_shape is not None:
                tried = "、".join(repr(p_) for p_ in phrases if p_)
                background[obj["name"]] = ((f"文本短语 {tried} 在 point 附近没有实例，" if tried else "")
                                           + f"point 处的点提示分到疑似背景的区域（{shadow.background_text(bg_shape)}）")
            continue

        m = best[1]
        nx, ny = _interior(m, pt)
        obj["point"] = [int(round(nx)), int(round(ny))]
        changed[obj["name"]] = ([int(p) for p in pt], obj["point"])
        used[obj["name"]] = m

    # 吸附之后复查两件被抓物体是否落到同一个点 / 实例（parse_plan 的 same_point_errors 只查了吸附之前的原始 point）
    picks = {t.get("pick") for t in plan.get("tasks") or [] if isinstance(t, dict)}
    objs = [o for o in plan.get("objects", []) if o.get("name") in picks and isinstance(o.get("point"), (list, tuple)) and len(o["point"]) == 2]

    def _d(p, q) -> float:
        return float(np.hypot(p[0] - q[0], p[1] - q[1]))

    def _same(a, b) -> bool:
        if _d(a["point"], b["point"]) < SAME_POINT_PX:
            return True
        ma, mb = used.get(a["name"]), used.get(b["name"])
        if ma is None or mb is None or ma.shape != mb.shape:
            return False
        return float((ma & mb).sum()) / max(float((ma | mb).sum()), 1.0) >= SNAP_SAME_IOU

    reverted: dict[str, str] = {}
    again = True
    while again:
        again = False
        for i, a in enumerate(objs):
            for b in objs[i + 1:]:
                if a["name"] not in changed and b["name"] not in changed:
                    continue
                orig = {o["name"]: (changed[o["name"]][0] if o["name"] in changed else o["point"]) for o in (a, b)}
                if _d(orig[a["name"]], orig[b["name"]]) < SAME_POINT_PX or not _same(a, b):
                    continue
                shift = {o["name"]: (_d(*changed[o["name"]]) if o["name"] in changed else -1.0) for o in (a, b)}
                x, y = (a, b) if shift[a["name"]] > shift[b["name"]] else (b, a)      # 吸附位移较大者退回原始 point
                x["point"] = list(changed.pop(x["name"])[0])
                used.pop(x["name"], None)
                reverted[x["name"]] = (f"吸附后与 {y['name']} 落在同一个实例（{y['point']}），退回原始 point {x['point']}"
                                       f"（吸附位移 {shift[x['name']]:.0f} px）")
                again = True
                break
            if again:
                break

    plan["_snap"] = {"changed": changed, "unchanged_or_failed": failed, "far": far_all, "reverted": reverted, "background": background}
    return plan["_snap"]


def main() -> int:
    parser = zh_parser(__doc__)
    parser.add_argument("--head", type=Path, help="头部相机原图（1280×960），plan 的 point 以此图为坐标系")
    parser.add_argument("--left-wrist", type=Path, help="左腕相机原图")
    parser.add_argument("--right-wrist", type=Path, help="右腕相机原图")
    parser.add_argument("--instruction", help="用户的抓放指令")
    parser.add_argument("--config", type=Path, default=DEFAULT_AGENT_CONFIG,
                        help=f"Agent 配置文件（不含 key，只写 api_key_env；缺省 {DEFAULT_AGENT_CONFIG}）")
    parser.add_argument("--model", help="网关支持视觉输入的精确模型 ID；缺省取 Agent 配置，空值时交互选择")
    parser.add_argument("--list-models", action="store_true", help="只列出网关可用模型后退出")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"输出路径（缺省 {DEFAULT_OUTPUT}）")
    parser.add_argument("--base-url", help="OpenAI 兼容网关地址；缺省取 Agent 配置")
    parser.add_argument("--api-key-env", help="保存 API key 的环境变量名，不接受明文 key 参数")
    parser.add_argument("--timeout", type=float, default=300.0, help="单次请求超时秒数（缺省 300）")
    parser.add_argument("--retries", type=int, default=2, help="超时后重试次数（缺省 2）")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="发送前转 JPEG 的质量（缺省 85；头部图像另缩放为 1000×1000）")
    parser.add_argument("--no-snap", action="store_true", help="不把 point 吸附到 SAM 掩码（调试用）")
    parser.add_argument("--no-vla", action="store_true",
                        help="不使用 VLA（实验一，以及实验二 VLA 先行之后）：提示模型全部用几何抓放；模型仍写出 vla 任务时移入 unable、"
                             "打印警告，plan 照常保存")
    parser.add_argument("--vla-placed", metavar="IDS",
                        help="VLA 先行（run_task.sh --vla）后操作员确认已放好的 VLA 任务（逗号分隔，例如 tablet,power_bank）："
                             "提示模型不再写这些物体，生成后按登记表把它们登记在目标格（inside / inside_slot）")
    parser.add_argument("--seg-sock", default=os.environ.get("SAM_SOCK") or DEFAULT_SEG_SOCK,
                        help=f"SAM 分割服务的 unix socket（缺省取环境变量 SAM_SOCK，未设置时为 {DEFAULT_SEG_SOCK}）")
    parser.add_argument("--last-run-from", type=Path, metavar="LOGS",
                        help="rb_server 各次输出目录的上一级（logs/）：从中取最近一次真机执行结束时的托盘登记（"
                             f"{LAST_MAX_AGE_H:g} 小时以内），提供给模型填写已在格里的物体的 inside_slot；不给时模型不写 inside_slot")
    parser.add_argument("--trial-id", help="实验编号，写入 plan.timing.json")
    parser.add_argument("--layout-id", help="布局编号，写入 plan.timing.json")
    args = parser.parse_args()
    config = load_agent_config(args.config)
    args.model = args.model or config["model"] or None
    args.base_url = args.base_url or config["base_url"]
    args.api_key_env = args.api_key_env or config["api_key_env"]

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        parser.error(f"请先设置环境变量 {args.api_key_env}，不要把 key 写入命令参数或文件")

    if args.list_models:
        try:
            models = list_models(args.base_url, api_key, args.timeout)
        except (urllib.error.URLError, urllib.error.HTTPError, ValueError, json.JSONDecodeError) as exc:
            print(f"获取模型列表失败：{exc}", file=sys.stderr)
            return 2
        print(json.dumps({"models": models,
                          "warning": "列出模型 ID 不等于证明其支持视觉或工具调用能力"}, ensure_ascii=False, indent=2))
        return 0

    missing = [name for name, val in (("--head", args.head), ("--left-wrist", args.left_wrist),
                                       ("--right-wrist", args.right_wrist), ("--instruction", args.instruction))
               if not val]
    if missing:
        parser.error(f"生成 plan 需要这些参数：{', '.join(missing)}")
    for name, path in (("头部", args.head), ("左腕", args.left_wrist), ("右腕", args.right_wrist)):
        if not path.is_file():
            parser.error(f"{name}图像不存在：{path}")

    if args.model:
        model = args.model
    else:
        try:
            models = list_models(args.base_url, api_key, args.timeout)
        except (urllib.error.URLError, urllib.error.HTTPError, ValueError, json.JSONDecodeError) as exc:
            print(f"获取模型列表失败：{exc}；请改用 --model <ID> 指定模型", file=sys.stderr)
            return 2
        model = choose_model_interactive(models)
    print(f"使用模型：{model}", file=sys.stderr)
    try:
        vla_placed = vla_placed_specs([i.strip() for i in args.vla_placed.split(",") if i.strip()]) if args.vla_placed else []
    except ValueError as exc:
        parser.error(str(exc))
    if vla_placed:
        print("VLA 先行后已放好（按登记表登记）：" + "、".join(f"{v} → {s.get('dest_model')} {s['slot']} 号格" for v, s in vla_placed),
              file=sys.stderr)
    last = last_occupancy(args.last_run_from) if args.last_run_from else None
    if last:
        print(f"上一次任务的托盘登记（{last['task']}，约 {round(last['age_min'])} 分钟前）："
              + "；".join(f"{c} " + "、".join(f"{s}={v['name']}" for s, v in sorted(sl.items())) for c, sl in last["slots"].items()),
              file=sys.stderr)
    elif args.last_run_from:
        print(f"{args.last_run_from} 中没有 {LAST_MAX_AGE_H:g} 小时以内的托盘登记：已在格里的物体不写 inside_slot", file=sys.stderr)

    body = {
        "model": model,
        "temperature": 0,
        "messages": build_messages(args.head, args.left_wrist, args.right_wrist, args.instruction, args.jpeg_quality,
                                   no_vla=args.no_vla, last=last, vla_placed=vla_placed),
    }
    if config["thinking"] is not None:
        body["thinking"] = config["thinking"]
    # 交给模型的输入与模型的最终输出：<output>.request.json（请求模型改正时含原输出与纠正消息）、<output>.response.txt
    # （最后一次输出的原文：未经校验、未换算坐标、未吸附掩码）。sent_size 为 null 时按原图尺寸发送
    io_request, io_response = args.output.with_suffix(".request.json"), args.output.with_suffix(".response.txt")
    io_images = {cam: {"path": str(path), "sent_size": list(size) if size else None, "jpeg_quality": args.jpeg_quality}
                 for cam, path, size in (("head", args.head, MODEL_HEAD_SIZE), ("left_wrist", args.left_wrist, None),
                                         ("right_wrist", args.right_wrist, None))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    io_response.unlink(missing_ok=True)          # 同一 --output 重新生成（run_task.sh 的 rescene）时不留上一次的输出
    payload = None
    t_request = time.time()
    attempt = 0
    corrected = False
    repoint: dict = {}                           # 请模型改正过 point 的物体 → 改正前的说明（点提示只分到疑似背景，见 snap_points_to_masks）
    vla_stripped: list = []                      # --no-vla 时由 tasks 移入 unable 的 VLA 任务（strip_vla_tasks）
    while True:                                  # 外层：吸附发现 point 落在背景上时，把原输出与说明交还模型改正一次
        snap_summary = None
        while True:
            attempt += 1
            try:
                write_request(io_request, body, io_images)
                payload = _request_json(args.base_url.rstrip("/") + "/chat/completions", api_key, args.timeout, body)
                io_response.write_text(payload_text(payload), encoding="utf-8")
                if not corrected:
                    # 输出不合法（格式校验失败、两件物体的 point 相同等）：把原输出与错误交还模型改正一次；第二次的结果由下方照常校验
                    try:
                        parse_plan(response_text(payload))
                    except (ValueError, TypeError) as exc:
                        corrected = True
                        attempt -= 1
                        print(f"plan 校验未通过，请求模型改正一次：{str(exc)[:600]}", file=sys.stderr)
                        body = dict(body, messages=list(body["messages"]) + [
                            {"role": "assistant", "content": response_text(payload)},
                            {"role": "user", "content": f"上面的 plan 没有通过校验：\n{str(exc)[:1500]}\n请对照图像改正后重新输出完整的 plan"
                                                        "（point 仍为头部图像 1000×1000 上的 0–1000 坐标），只输出一个 JSON 对象。"}])
                        continue
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:2000]
                print(f"VLM API HTTP {exc.code}: {detail}", file=sys.stderr)
                return 2
            except (TimeoutError, urllib.error.URLError) as exc:
                reason = getattr(exc, "reason", exc)
                if attempt <= args.retries:
                    print(f"请求超时/网络错误（第 {attempt} 次）：{reason}；重试中…", file=sys.stderr)
                    continue
                print(f"VLM API 请求失败：{reason}", file=sys.stderr)
                return 2
            except json.JSONDecodeError as exc:
                print(f"VLM API 返回不是 JSON：{exc}", file=sys.stderr)
                return 2

        t_response = time.time()
        try:
            plan = parse_plan(response_text(payload))
        except (ValueError, TypeError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if args.no_vla:
            stripped = strip_vla_tasks(plan)
            if stripped:
                vla_stripped = stripped
                print(f"警告：--no-vla，模型仍给出了 VLA 任务 {stripped}：已移入 unable（物体保留为障碍物），plan 照常保存", file=sys.stderr)

        if not args.no_snap:
            try:
                snap_summary = snap_points_to_masks(args.head, plan, args.seg_sock, args.output.parent / ".snap_masks")
                changed = snap_summary.get("changed", {})
                if changed:
                    print("已把 point 吸附到 SAM 掩码：", file=sys.stderr)
                    for name, (old, new) in changed.items():
                        print(f"  {name}: {old} -> {new}", file=sys.stderr)
                if snap_summary.get("unchanged_or_failed"):
                    print("未吸附（保留原 point）："
                          + ", ".join(snap_summary["unchanged_or_failed"]), file=sys.stderr)
                for name, far in (snap_summary.get("far") or {}).items():
                    print(f"  {name}：文本实例离 point 超过 {SNAP_MAX_PX:.0f} px，未采用、改用点提示：" + "；".join(far), file=sys.stderr)
                for name, why in (snap_summary.get("reverted") or {}).items():
                    print(f"  {name}：{why}", file=sys.stderr)
                plan.pop("_snap", None)
            except RuntimeError as exc:
                print(f"警告：point 吸附失败，保留 VLM 原始 point：{exc}", file=sys.stderr)
        bg = (snap_summary or {}).get("background") or {}
        if not bg or repoint:
            if bg:
                print("警告：改正后仍有物体的 point 处只分到疑似背景，保留模型给出的 point（rb 登记时按 point 分割，带模型的托盘位姿不可信时拒绝）："
                      + "、".join(bg), file=sys.stderr)
            break
        repoint = dict(bg)
        attempt -= 1                             # 与格式改正相同：改正请求不占用网络错误的重试次数
        w_, h_ = HEAD_SIZE
        pts_ = {o["name"]: o.get("point") for o in plan.get("objects", [])}
        rows = [f"- {k}：point {[round(pts_[k][0] * NORM_SCALE / w_), round(pts_[k][1] * NORM_SCALE / h_)] if pts_.get(k) else None}；{why}"
                for k, why in bg.items()]
        print("以下物体的 point 处只分到疑似背景，请求模型改正一次：\n" + "\n".join(rows), file=sys.stderr)
        body = dict(body, messages=list(body["messages"]) + [
            {"role": "assistant", "content": response_text(payload)},
            {"role": "user", "content": "上面的 plan 中以下物体的 point 没有落在物体上（按 point 分割到的是桌布等背景）：\n" + "\n".join(rows)
                                        + "\n请对照头部图像改正这些物体的 point：落在该物体可见的表面上，不取在边缘、阴影或相邻的桌面上。"
                                          "其余内容不变，重新输出完整的 plan（point 仍为头部图像 1000×1000 上的 0–1000 坐标），只输出一个 JSON 对象。"}])

    if vla_placed:
        for line in inject_vla_placed(plan, vla_placed):
            print(f"  VLA 先行登记：{line}", file=sys.stderr)
        errors = task_plan.validate(plan)
        if errors:
            print("登记 VLA 已放好的物体后 plan 校验未通过，未保存：" + "；".join(errors), file=sys.stderr)
            return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.output)
    timing = {"t_request": round(t_request, 3), "t_response": round(t_response, 3),
              "seconds": round(t_response - t_request, 3), "attempts": attempt, "model": model,
              "trial_id": args.trial_id, "layout_id": args.layout_id, "plan": str(args.output), "last_occupancy": last,
              "repoint": repoint or None, "vla_placed": [v for v, _ in vla_placed] or None, "vla_stripped": vla_stripped or None}
    timing_path = args.output.with_suffix(".timing.json")
    timing_path.write_text(json.dumps(timing, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"saved": str(args.output), "timing": str(timing_path),
                      "seconds": timing["seconds"], "model": model, "objects": len(plan["objects"]),
                      "tasks": len(plan["tasks"]), "instruction": plan.get("instruction", args.instruction)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
