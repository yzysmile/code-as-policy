"""从实拍场景和当前登记表选择先行的收纳技能。只输出任务 ID，不发送运动指令。"""
import argparse
import json
import time
from pathlib import Path

import generate_plan as gp
import sail


def select(agent, instruction, images, allowed, out):
    registry = sail.tp.vla_registry()
    if not allowed:
        allowed = list(registry)
    if not set(allowed) <= registry.keys() or len(set(allowed)) != len(allowed):
        raise ValueError("VLA 候选技能未登记或重复")
    cards = {}
    for name in allowed:
        spec = registry[name]
        cards[name] = {key: spec.get(key) for key in ("object", "prompt", "dest_model", "slot", "timeout_s", "monitor")}
    prompt = (
        "你负责收纳任务分配。根据指令和三路当前图像，优先选择 Skill Card 能完成且符合指令的所有操作模型技能，"
        "其余物体在技能结束后由脚本另行规划。只选看得见、可明确辨认、尚未收纳的目标，"
        "须有对应托盘、空闲目标格、可用铲子和操作空间。不能替换目标、容器或格位。"
        "不确定或不满足条件的技能跳过。按执行顺序输出且不可重复。只输出 JSON "
        '{"action":"select_skills","params":{"skills":["技能ID"]},"reason":"依据"}，无适用项时 skills 为空列表。'
    )
    content = [{"type": "text", "text": json.dumps({"instruction": instruction, "skill_cards": cards}, ensure_ascii=False)}]
    for camera, path in images.items():
        content.append({"type": "text", "text": camera})
        content.append({"type": "image_url", "image_url": {"url": gp.image_url(path), "detail": "high"}})
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
    gp.write_request(out / "skills.request.json", {"messages": messages, "model": agent.model},
                     {key: str(path) for key, path in images.items()})
    start = time.monotonic()
    action, meta = agent.decide(messages)
    record = {"response": action, "meta": meta, "seconds": time.monotonic() - start}
    (out / "skills.response.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    skills = action.get("params", {}).get("skills")
    if (action.get("action") != "select_skills" or not isinstance(skills, list)
            or any(not isinstance(name, str) or name not in cards for name in skills)
            or len(set(skills)) != len(skills)):
        raise ValueError("Agent 返回了无效或重复的技能，已暂停")
    return skills


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction")
    parser.add_argument("out", type=Path)
    parser.add_argument("images", nargs=3, type=Path)
    parser.add_argument("--allowed", default="")
    parser.add_argument("--model")
    parser.add_argument("--timeout", type=float, default=sail.AGENT_TIMEOUT_S)
    args = parser.parse_args()
    config = gp.load_agent_config(gp.DEFAULT_AGENT_CONFIG)
    agent = sail.OpenAIAgent(args.model or config["model"], config["base_url"], config["api_key_env"],
                             timeout=args.timeout, thinking=config["thinking"])
    images = dict(zip(sail.CAMERAS, args.images))
    allowed = args.allowed.split(",") if args.allowed else []
    print(",".join(select(agent, args.instruction, images, allowed, args.out)))


if __name__ == "__main__":
    main()
