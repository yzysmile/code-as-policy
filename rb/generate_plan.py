#!/usr/bin/env python3
"""用 OpenAI 兼容网关（Chat Completions）生成并校验 llm_grasp 的 task plan。

三张相机图 + docs/plan_prompt.md + 用户指令 → VLM → plan.json（经 task_plan 校验）。

模型选择：
  --list-models            列出网关可用模型后退出（需要 API key）
  --model <ID>             直接指定模型
  都不给                   先列出模型，在终端用序号交互选择
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import task_plan

ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "docs" / "plan_prompt.md"
DEFAULT_OUTPUT = ROOT / "plan.json"
DEFAULT_BASE_URL = "https://hub.roban-ai.com/v1"


def image_url(path: Path, quality: int = 85) -> str:
    """原分辨率转 JPEG 后 base64：像素尺寸不变，point 坐标仍与 1280×960 一致，请求体大幅缩小。"""
    try:
        import cv2

        img = cv2.imread(str(path))
        if img is not None:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
            if ok:
                return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:  # noqa: BLE001  cv2 不可用时退回原始字节
        pass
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


def parse_plan(text: str) -> dict:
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
    errors = task_plan.validate(plan)
    if errors:
        raise ValueError("plan 格式校验失败：\n- " + "\n- ".join(errors))
    unsupported = task_plan.unsupported(plan)
    if unsupported:
        raise ValueError("plan 包含当前尚不支持的任务：\n- " + "\n- ".join(unsupported))
    return plan


def build_messages(head: Path, left_wrist: Path, right_wrist: Path, instruction: str, quality: int = 85) -> list[dict]:
    prompt = PROMPT_PATH.read_text(encoding="utf-8")
    user_text = (
        f"任务指令：\n{instruction}\n\n"
        "请依据随附三张图片和下方 llm_grasp 任务提示词生成 plan。\n"
        "必须只输出一个 JSON 对象，不输出 Markdown、代码围栏或解释。\n"
        "JSON 必须符合 rb/task_plan.py 的 plan 格式。所有 point 必须是头部图像 1280×960 中的 [u,v] 像素坐标。\n"
        "图像顺序为：头部（唯一坐标来源）、左腕、右腕。\n\n"
        f"llm_grasp 任务提示词与规则：\n{prompt}"
    )
    content: list[dict] = [{"type": "text", "text": user_text}]
    for name, path in (("头部", head), ("左腕", left_wrist), ("右腕", right_wrist)):
        content.append({"type": "text", "text": f"{name}相机图像：{path.name}"})
        content.append({"type": "image_url", "image_url": {"url": image_url(path, quality), "detail": "high"}})
    return [
        {"role": "system", "content": "你是 llm_grasp 的任务计划生成器。严格遵守用户提供的任务提示词和输出约束。"},
        {"role": "user", "content": content},
    ]


def snap_points_to_masks(head: Path, plan: dict, seg_sock: str, out_dir: Path) -> dict:
    """把每个物体的 point 吸附到头部图上的 SAM 掩码内，避免 VLM 像素坐标不准导致 resolve 失败。

    对每个物体：按 text 短语逐段做文本分割，选掩码质心最接近 VLM point、且优先包含该 point 的实例；
    新 point 取掩码内部点（质心若在掩码内，否则取掩码上离原点最近的像素）。如文本无实例，回退到在原点
   及四周尝试点提示。若仍无实例，保留原 point 并记录到返回字典，由调用方决定是否写入。
    """
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    import cv2
    import numpy as np

    import segment as seg

    out_dir.mkdir(parents=True, exist_ok=True)
    head = Path(head).resolve()
    changed: dict[str, tuple[list[int], list[int]]] = {}
    failed: list[str] = []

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
        if isinstance(phrases, str):
            phrases = [phrases]
        elif not phrases:
            phrases = [None]

        best: tuple[tuple, np.ndarray] | None = None
        for ph in phrases:
            try:
                cand = _instances(ph, None)
            except RuntimeError:
                raise
            for _it, m in cand:
                contains = _inside(m, pt)
                cx, cy = _centroid(m)
                key = ((0 if contains else 1), (cx - pt[0]) ** 2 + (cy - pt[1]) ** 2)
                if best is None or key < best[0]:
                    best = (key, m)

        if best is None:
            # 回退：对原点及四周做点提示
            for du, dv in ((0, 0), (30, 0), (-30, 0), (0, 30), (0, -30), (45, 45), (-45, -45)):
                cand = _instances(None, [[pt[0] + du, pt[1] + dv]])
                for _it, m in cand:
                    cx, cy = _centroid(m)
                    key = ((cx - pt[0]) ** 2 + (cy - pt[1]) ** 2,)
                    if best is None or key < best[0]:
                        best = (key, m)

        if best is None:
            failed.append(obj["name"])
            continue

        m = best[1]
        nx, ny = _interior(m, pt)
        obj["point"] = [int(round(nx)), int(round(ny))]
        changed[obj["name"]] = ([int(p) for p in pt], obj["point"])

    plan["_snap"] = {"changed": changed, "unchanged_or_failed": failed}
    return plan["_snap"]


def main() -> int:
    parser = argparse.ArgumentParser(description="将三路照片和 llm_grasp 提示词发送给 VLM，生成并校验 plan.json。")
    parser.add_argument("--head", type=Path, help="头部相机原图（1280×960），plan 的 point 以此图为坐标系")
    parser.add_argument("--left-wrist", type=Path, help="左腕相机原图")
    parser.add_argument("--right-wrist", type=Path, help="右腕相机原图")
    parser.add_argument("--instruction", help="用户的抓放指令")
    parser.add_argument("--model", help="网关支持视觉输入的精确模型 ID；省略时在终端交互选择")
    parser.add_argument("--list-models", action="store_true", help="只列出网关可用模型后退出")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"输出路径（默认 {DEFAULT_OUTPUT}）")
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--api-key-env", default="LLM_API_KEY", help="保存 API key 的环境变量名，不接受明文 key 参数")
    parser.add_argument("--timeout", type=float, default=300.0, help="单次请求超时秒数（默认 300）")
    parser.add_argument("--retries", type=int, default=2, help="超时后重试次数（默认 2）")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="发送前转 JPEG 的质量，尺寸不变（默认 85）")
    parser.add_argument("--no-snap", action="store_true", help="不把 point 吸附到 SAM 掩码（调试用）")
    parser.add_argument("--seg-sock", default="/tmp/llm_grasp_sam.sock", help="本地 SAM 分割服务的 unix socket")
    args = parser.parse_args()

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

    body = {
        "model": model,
        "temperature": 0,
        "messages": build_messages(args.head, args.left_wrist, args.right_wrist, args.instruction, args.jpeg_quality),
    }
    payload = None
    attempt = 0
    while True:
        attempt += 1
        try:
            payload = _request_json(args.base_url.rstrip("/") + "/chat/completions", api_key, args.timeout, body)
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

    try:
        plan = parse_plan(response_text(payload))
    except (ValueError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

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
            plan.pop("_snap", None)
        except RuntimeError as exc:
            print(f"警告：point 吸附失败，保留 VLM 原始 point：{exc}", file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.output)
    print(json.dumps({"saved": str(args.output), "model": model, "objects": len(plan["objects"]),
                      "tasks": len(plan["tasks"]), "instruction": plan.get("instruction", args.instruction)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
