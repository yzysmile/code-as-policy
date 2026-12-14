#!/usr/bin/env bash
# 在 rb 上后台启动 SAM 3.1 分割服务（加载模型约 9 s，占用显存约 6.7 GB）。额外参数透传给 segment.py serve。
set -e
cd "$(dirname "$0")"
PY=${SAM_PY:-$HOME/yp_ws/sam3/.venv/bin/python}
if [ -S /tmp/llm_grasp_sam.sock ] && pgrep -f "segment.py serve" >/dev/null; then
  echo "分割服务已在运行"
  exit 0
fi
mkdir -p ../logs
nohup "$PY" segment.py serve "$@" > ../logs/segment_stdout.log 2>&1 &
echo "已启动分割服务，pid $!；输出 ../logs/segment_stdout.log"
