#!/usr/bin/env bash
# 在机械臂上位机（new_4090）上后台启动 / 停止 / 查看 VLA 模型服务（openpi pi0.5，WebSocket；端口与 checkpoint 见 vla_config.yml）。
# 加载 checkpoint 与 warmup 约 1~2 分钟，日志中出现 "WebSocket server started" 后可用；显存按 vla_config.yml 的 xla_mem_fraction 预分配。
#
#   ./start_model.sh          启动（已在运行时不重复启动）
#   ./start_model.sh status   查看进程与端口
#   ./start_model.sh stop     停止
#
# 环境变量：VLA_MODEL_PY（缺省 ~/miniconda3/envs/roban/bin/python）、VLA_CONFIG（缺省本目录 vla_config.yml）
set -e
cd "$(dirname "$0")"
HERE=$PWD
PY=${VLA_MODEL_PY:-$HOME/miniconda3/envs/roban/bin/python}
CFG=${VLA_CONFIG:-$HERE/vla_config.yml}
PORT=$(sed -n 's/^port:[[:space:]]*\([0-9]*\).*/\1/p' "$CFG")
PAT="yzy_model_inference_process.py --config $CFG"
LOG=$HERE/../logs/vla_model.log

port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; }

case "${1:-start}" in
  status)
    pgrep -af "$PAT" || echo "VLA 模型服务没有运行"
    if port_open; then echo "端口 $PORT 可连接"; else echo "端口 $PORT 不可连接"; fi
    exit 0 ;;
  stop)
    if pkill -TERM -f "$PAT"; then echo "已停止 VLA 模型服务"; else echo "VLA 模型服务没有运行"; fi
    exit 0 ;;
  start) ;;
  *) echo "用法：$0 [start|status|stop]" >&2; exit 2 ;;
esac

if pgrep -f "$PAT" >/dev/null; then
  echo "VLA 模型服务已在运行（端口 $PORT）"
  exit 0
fi
if port_open; then
  echo "端口 $PORT 已被其他进程占用：改 vla_config.yml 的 port，或停止占用的进程" >&2
  exit 1
fi
mkdir -p "$(dirname "$LOG")"
cd upstream
nohup "$PY" yzy_model_inference_process.py --config "$CFG" > "$LOG" 2>&1 &
echo "已启动 VLA 模型服务，pid $!，端口 $PORT；日志 $LOG（出现 \"WebSocket server started\" 后可用）"
