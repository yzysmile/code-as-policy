#!/usr/bin/env bash
# rb 离线测试的统一入口：分层运行（快速层 / 全量）、多进程并行（pytest-xdist）。
# 虚拟时钟与单线程数值库由 conftest.py 缺省设置，直接运行 pytest 时同样生效。
set -euo pipefail

usage() {
  cat <<'EOF'
用法：./run_tests.sh [层级] [pytest 参数...]

层级：
  fast   快速层（缺省）：不含 scenario 标记的用例。日常改动后运行。
  full   全量回归：全部用例。部署或提交前运行。

其余参数原样传给 pytest（指定文件、-k 筛选、-x、--lf 等），例如：
  ./run_tests.sh                                  # 快速层
  ./run_tests.sh full                             # 全量回归
  ./run_tests.sh full test_run.py -k registered   # 指定文件与用例（含 scenario 用例）
  JOBS=1 ./run_tests.sh full test_settle.py       # 串行运行

环境变量：
  JOBS=N             并行进程数，缺省 6；1 为串行（不启动 xdist）
  CALIB=路径          标定文件，缺省 /tmp/calib_rb.json；不存在时依赖标定的用例跳过
  UV_OFFLINE=0       允许 uv 联网解析依赖（缺省 1：只用本机缓存）
  LLM_GRASP_VCLOCK   虚拟时钟基准：缺省 cpu；wall；0 为真实时钟（见 conftest.py）
EOF
}

tier=fast
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  fast|full) tier=$1; shift ;;
esac

cd "$(dirname "$0")"
args=(-q)
[[ $tier == fast ]] && args+=(-m "not scenario")
jobs=${JOBS:-6}
# --dist load --maxschedchunk 1：各进程只预排 1 个用例，其余按完成情况逐个补发；conftest 把长用例排在前面，最长的用例最先开始
(( jobs > 1 )) && args+=(-n "$jobs" --dist load --maxschedchunk 1)

export CALIB=${CALIB:-/tmp/calib_rb.json}
export PYTHONPATH="../../robot_utils/src${PYTHONPATH:+:$PYTHONPATH}"
export UV_OFFLINE=${UV_OFFLINE:-1}

# pillow / msgpack / websockets：test_vla_exec.py（VLA 推理客户端）
exec uv run --no-project --python 3.11 --with numpy --with pyyaml --with opencv-python-headless --with pin --with scipy \
  --with pillow --with msgpack --with websockets --with pytest --with pytest-xdist python -m pytest "${args[@]}" "$@"
