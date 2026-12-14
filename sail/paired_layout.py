"""同一 layout 下固定任务与初始场景。纯脚本共用计划，VLA 后每次按现场独立规划。调用者持有布局锁。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import cv2

import generate_plan as gp
import scene_change
import sail


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def compare_scene(ref, current):
    a, b = cv2.imread(str(ref)), cv2.imread(str(current))
    if a is None or b is None or a.shape != b.shape:
        raise ValueError("参考图或当前图像缺失、尺寸不一致")
    return scene_change.compare(a, b, "same")


def check_scene(layout, run, phase, head):
    ref = layout / (phase + ".png")
    comparison = compare_scene(ref, head)
    write_json(run / (phase + ".comparison.json"), dict(comparison, reference=str(ref), current=str(head)))
    if comparison["changed"]:
        raise ValueError(f"{phase} 布局偏差超出阈值，参考 {ref} 复位后重试")


def settings(instruction, options):
    files = [gp.DEFAULT_AGENT_CONFIG, gp.PROMPT_PATH, gp.RB_DIR / "vla_tasks.json",
             gp.ROOT / "vla" / "vla_config.yml"]
    return {"instruction": instruction, "scheme": sail.CONDITION_SCHEME, "options": options,
            "planning": "post_vla" if options[0] == "1" else "shared",
            "config_sha256": {p.name: digest(p) for p in files}}


def check_settings(layout, config):
    recorded = json.loads((layout / "layout.json").read_text())
    if recorded["config"] != config:
        raise ValueError("指令、模型、速度、技能或监测参数与本布局首次运行不一致")
    for filename, expected in recorded["sha256"].items():
        if digest(layout / filename) != expected:
            raise ValueError(f"布局文件 {filename} 校验失败")
    return recorded


def register(layout, run, initial, head, config, skills):
    shared = config["planning"] == "shared"
    if not layout.exists():
        with tempfile.TemporaryDirectory(dir=layout.parent) as tmp:
            target = Path(tmp) / "layout"
            target.mkdir()
            images = [(initial, "initial.png")]
            if shared:
                shutil.copyfile(run / "plan.json", target / "shared_plan.json")
                images.append((head, "script.png"))
            for source, name in images:
                image = cv2.imread(str(source))
                if image is None or not cv2.imwrite(str(target / name), image):
                    raise ValueError("保存参考图像失败")
            if (run / "skills.response.json").is_file():
                shutil.copyfile(run / "skills.response.json", target / "skills.response.json")
            checksums = {p.name: digest(p) for p in target.iterdir()}
            write_json(target / "layout.json", {"config": config, "source": str(run), "skills": skills,
                                               "sha256": checksums})
            os.rename(target, layout)
    record = check_settings(layout, config)
    if record["skills"] != skills:
        raise ValueError("分配的技能与该布局固定任务不符")
    return record


def freeze(layout, run, initial, head, config, skills, placed):
    plan = run / "plan.json"
    data = json.loads(plan.read_text())
    errors = sail.tp.validate(data) or sail.tp.unsupported(data)
    if errors or not data.get("tasks") or sail.tp.has_vla(data) or data.get("instruction") != config["instruction"]:
        raise ValueError(f"脚本计划无效或与任务指令不符 {errors}")
    record = register(layout, run, initial, head, config, skills)
    if config["planning"] == "shared" and digest(plan) != record["sha256"]["shared_plan.json"]:
        raise ValueError("执行 plan 与共享 plan 的 SHA-256 不一致")
    write_json(run / "pair.json", {"layout": str(layout), **record, "placed": placed, "plan_sha256": digest(plan),
                                   "script_head": str(head), "plan": str(plan)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["initial", "register", "script", "freeze"])
    parser.add_argument("layout", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("skills")
    parser.add_argument("placed")
    parser.add_argument("instruction")
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    config = settings(args.instruction, args.options)
    if args.phase == "register":
        register(args.layout, args.run, args.initial, args.head, config, args.skills)
        return
    if args.phase == "freeze":
        freeze(args.layout, args.run, args.initial, args.head, config, args.skills, args.placed)
        return
    record = check_settings(args.layout, config)
    check_scene(args.layout, args.run, args.phase, args.head)
    if args.phase == "initial":
        print(record["skills"])


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
