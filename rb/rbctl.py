"""rb_server 的命令行客户端：发送一条指令并打印 JSON 应答。

    python rbctl.py <指令> [键=值 ...]          # 值按 JSON 解析，失败时作为字符串
    python rbctl.py snap
    python rbctl.py head_point arm=right uv=[640,520] h=0
    python rbctl.py move_tcp arm=right p=[-0.45,-0.2,0.15] psi=0.0 execute=true
    python rbctl.py grasp rim_uv=[652,488]                # 只规划，返回下降路径与核对图
    python rbctl.py grasp rim_uv=[652,488] execute=true

指令一览见 rb_server.Service 中的 cmd_* 方法。运动指令不带 execute=true 时只规划、不下发。
"""

from __future__ import annotations

import argparse
import json
import socket
import sys

from rb_server import SOCK


def send(req: dict, sock_path: str = SOCK, timeout: float = 120.0) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(sock_path)
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf)


def parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main() -> int:
    ap = argparse.ArgumentParser(description="向 rb_server 发送一条指令（运动指令须带 execute=true 才会下发）。")
    ap.add_argument("cmd", help="指令名，如 ping / state / snap / do / clear / servo / take / move_tcp / move_rel / gripper / reset / estop")
    ap.add_argument("kv", nargs="*", help="参数，格式 键=值，值按 JSON 解析")
    ap.add_argument("--sock", default=SOCK, help="unix socket 路径")
    ap.add_argument("--timeout", type=float, default=None,
                    help="等待应答的时间上限 s；缺省 120，do / clear / take / servo（闭环抓放）为 1800")
    args = ap.parse_args()
    req = {"cmd": args.cmd}
    for item in args.kv:
        if "=" not in item:
            ap.error(f"参数需为 键=值：{item!r}")
        k, v = item.split("=", 1)
        req[k] = parse_value(v)
    try:
        timeout = args.timeout if args.timeout is not None else (1800.0 if args.cmd in ("do", "clear", "take", "servo") else 120.0)
        resp = send(req, args.sock, timeout)
    except (FileNotFoundError, ConnectionRefusedError):
        print(json.dumps({"ok": False, "error": f"无法连接 {args.sock}：rb_server 未运行"}, ensure_ascii=False))
        return 2
    print(json.dumps(resp, ensure_ascii=False, indent=1))
    return 0 if resp.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
