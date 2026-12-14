#!/usr/bin/env bash
# 20261212：a/b/c 固定初始布局和任务，VLA 后按实拍重新规划。direct 为独立直控。
# 按主机名区分 Python、robot_utils 与标定（与 rb/start_server.sh 相同：主机名 ubun 为 new_4090，其余按 rb），环境变量可覆盖。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"      # sail/
ROOT="$(dirname "$HERE")"
RB="$ROOT/rb"
RU="${RU:-$HOME/yp_ws/src/robot_utils}"                       # 与 rb/start_server.sh 的缺省一致
if [[ "$(hostname)" == "ubun" ]]; then
  HOST_TAG=new_4090
  PY="${PY:-$HOME/miniconda3/envs/nero/bin/python}"
  PY_PATH="$RU/src:$RU/thrid_party/pyAgxArm"
  CALIB_DEFAULT="$ROOT/calib/calibration_robot_calib_20261201_1420.yaml"   # start_server.sh 在本机缺省传入的 --calib
else
  HOST_TAG=rb
  PY="${PY:-$HOME/nero_calib/.venv/bin/python}"
  PY_PATH="$RU/src"
  CALIB_DEFAULT=""                                            # rb_server.py 的缺省（grasp_geom.DEFAULT_CALIB），检查 Python 后读取
fi
CALIB_ENV="${CALIB:-}"                                        # 显式给出时传给 start_server.sh 的 --calib，并据此核对已运行的 rb_server
KEY_TOML="${ARK_BACKUP_TOML:-$HOME/yp_ws/ark_backup.toml}"
SAM_SOCK="${SAM_SOCK:-/tmp/llm_grasp_sam.sock}"
RB_SOCK="/tmp/llm_grasp.sock"                                 # rb/rb_server.py 的 SOCK
SERVER_LOG="$ROOT/logs/server_stdout.log"                     # start_server.sh 的输出（rb/../logs）

MAX_SPEED="0.2"      # rb_server 速度上限（空载段：接近、回 home、后撤）
SPEED="0.2"          # sail 速度（带载段：搬运、下放）
CONDITION=""
YES=0
PLAN_ONLY=0
RESTART=0
LAYOUT_ID=""
MODEL=""
ALLOW_VLA=0          # 0 = 实验一（不使用 VLA，缺省）；1 = 实验二（--vla：VLA 先行，结束后确认再生成 plan）
VLA_IDS=""           # --vla 给出的 VLA 任务 id（逗号分隔，按顺序调用；缺省 tablet）
VLA_PLACED=""        # VLA 先行后确认已放好的任务 id（generate_plan.py --vla-placed：按登记表登记在目标格）
VLA_CHOICE=""        # VLA 结束后的确认：y / r / n；-y 时为 auto
BG_PID=""            # 确认期间在后台生成 plan 的进程号（start_bg_plan）；BG_PLACED 为其假定登记的任务，BG_USE=1 时 gen_plan 采用其结果
BG_PLACED=""
BG_USE=0
REUSE_WHY=""         # --plan 指定的 plan 未复用的原因（gen_plan 打印）
VLA_MONITOR=0        # 0 = V0（无周期 Agent 监测），1 = V1（定频监测）；仅 --vla 时有效
VLA_INTERVAL="5"
VLA_HISTORY=""       # V1 监测的历史轮数 / 图像长边 / 图像精细度：空 = 取 sail.py 的缺省（8 / 640 / low）
VLA_IMAGE_SIDE=""
VLA_DETAIL=""
VLA_INFLIGHT=""      # V1 判定请求同时在途的上限 / 判定请求的思考强度 / 判定请求间隔：空 = 取 sail.py 的缺省（3 / low / 15 s）
VLA_EFFORT=""
VLA_JUDGE=""
VLA_PERCEIVE=""      # 空 = 取 sail.py 的缺省（感知 + 判定）；0 = 只做判定请求（--no-vla-monitor-perceive）
MAX_CALLS=""
AGENT_SCOPE=""
DIRECT_STEPS=""
DIRECT_BUDGET=""
AGENT_TIMEOUT=""      # 单次 Agent 请求的读超时 s；空 = sail.py 的缺省（300）
INSTRUCTION=""
PLAN_FILE=""         # --plan：复用已有 plan，跳过 VLM 生成（与当前桌面差别过大时仍重新生成）
PLAN_REF=""          # --plan 的 plan 生成时的头部图像（取自 plan.request.json 或 last_plan.json），与当前图像比较
LAST_PLAN="$ROOT/logs/last_plan.json"   # 最近一次由 VLM 生成的初始 plan（--plan last 读取）
# 1：--plan 复用前按场景比较的阈值判断，差别过大时重新生成；0：只比较并记录，一律复用。
# 2026-12-04 16:0x 用户要求临时关闭（“限制复用 last plan 的阈值太低了”），恢复时改回 1
REUSE_SCENE_GATE=0
CACHE_PLAN=1         # 1：VLM 生成 plan 后写入 LAST_PLAN（实验二为 VLA 先行之后生成的 plan，记录 VLA 任务与确认结果）

usage() {
  cat <<HELP
用法：
  $0 a --layout-id tray01 --vla "整理桌面"
  $0 b --layout-id tray01 --vla "整理桌面"
  $0 c --layout-id tray01 --vla "整理桌面"
  $0 <default|direct> [选项] "<指令>"

a 首次失败后立即决策，执行仍失败时允许一次内部恢复。b 最多内部恢复一次，首轮后逐件决策。c 同 b 的内部恢复，失败后立即逐件决策。
每件最多一次 Agent 恢复。三组最后均做一次 final_check，已请求恢复的物体不补抓。default 仅脚本，direct 全程直控。旧日志按 condition_scheme 解释。
每个布局使用独立 --layout-id。三组可任意顺序启动，指令与选项相同。每次启动前复位到相同布局。
参考图与技能任务保存在 logs/paired_20261212/<布局>/。使用 --vla 时每次按本轮现场重新规划。
纯脚本实验共用该布局的 shared_plan.json，复用时校验 SHA-256。
布局有变化会暂停该次运行，请按照参考图复位再启动。更换物品或指令须使用新编号。
--vla             Agent 根据 Skill Card 与三路图像优先分配操作技能，自动开启双路监测。
--vla=tablet      将候选技能限制为 tablet。多个 ID 用逗号分隔。省略 --vla 即纯脚本。
--plan-only       只核对 Script plan，仍会让双臂回 home。不能同时使用 --vla。
--restart-server  已有服务版本或配置不匹配时允许重启。
-y / --yes        跳过执行确认。配对实验自动登记经过核对的 VLA 结果。
--speed / --max-speed  带载速度和速度上限，缺省 0.2。
--model / --agent-timeout  模型和请求超时，缺省取配置及 300 秒。
--plan FILE|last  default / direct 的手动计划入口。配对实验自动按布局加载。

每次正常执行后生成 metrics.json 和人工复核模板 review.json。a/b/c 每件最多三次尝试。
从仓库根目录执行 python3 sail/trial_metrics.py logs --csv summary.csv 汇总。
填完 review.json 的布尔值后，可加 --reviewed 单独汇总人工结果。

HELP
}

die() { DIE_MSG="$*"; echo "[$(date +%H:%M:%S)] 错误：$*" >&2; exit 1; }
step() { echo; echo "== $(date +%H:%M:%S) $* =="; }
log() { echo "[$(date +%H:%M:%S)] $*"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    -y|--yes) YES=1; shift ;;
    --plan-only) PLAN_ONLY=1; shift ;;
    --plan) PLAN_FILE="${2:?--plan 需要 plan.json 路径或 last}"; shift 2 ;;
    --layout-id) LAYOUT_ID="${2:?--layout-id 需要编号}"; shift 2 ;;
    --vla)
      # 可选的任务 id 列表（逗号分隔）：只取由字母、数字、下划线组成的下一个参数；第一个参数尚未给出条件时不把条件编号当作任务 id
      ALLOW_VLA=1
      if [[ $# -ge 2 && "$2" =~ ^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$ ]] && ! [[ -z "$CONDITION" && "$2" =~ ^(default|direct|a|b|c)$ ]]; then
        VLA_IDS="$2"; shift 2
      else shift; fi ;;
    --vla=*) ALLOW_VLA=1; VLA_IDS="${1#--vla=}"; shift ;;
    --v1) VLA_MONITOR=1; shift ;;
    --vla-monitor-interval-s) VLA_INTERVAL="${2:?需要秒数}"; shift 2 ;;
    --vla-monitor-history) VLA_HISTORY="${2:?需要轮数}"; shift 2 ;;
    --vla-monitor-image-side) VLA_IMAGE_SIDE="${2:?需要像素}"; shift 2 ;;
    --vla-monitor-detail) VLA_DETAIL="${2:?需要 low 或 high}"; shift 2 ;;
    --vla-monitor-max-inflight) VLA_INFLIGHT="${2:?需要请求数}"; shift 2 ;;
    --vla-monitor-judge-interval-s) VLA_JUDGE="${2:?需要秒数}"; shift 2 ;;
    --no-vla-monitor-perceive) VLA_PERCEIVE=0; shift ;;
    --vla-monitor-reasoning-effort) VLA_EFFORT="${2:?需要思考强度}"; shift 2 ;;
    --model) MODEL="${2:?--model 需要模型 ID}"; shift 2 ;;
    --max-calls-per-item) MAX_CALLS="${2:?需要次数}"; shift 2 ;;
    --agent-scope) AGENT_SCOPE="${2:?需要 batch 或 item}"; shift 2 ;;
    --direct-max-steps) DIRECT_STEPS="${2:?需要步数}"; shift 2 ;;
    --direct-time-budget-s) DIRECT_BUDGET="${2:?需要秒数}"; shift 2 ;;
    --agent-timeout) AGENT_TIMEOUT="${2:?需要秒数}"; shift 2 ;;
    --speed) SPEED="${2:?--speed 需要数值}"; shift 2 ;;
    --max-speed) MAX_SPEED="${2:?--max-speed 需要数值}"; shift 2 ;;
    --restart-server) RESTART=1; shift ;;
    --) shift; INSTRUCTION="${INSTRUCTION:+$INSTRUCTION }$*"; break ;;
    -*) die "未知选项 $1（见 --help）" ;;
    *)
      if [[ -z "$CONDITION" && -z "$INSTRUCTION" && "$1" =~ ^(default|direct|a|b|c)$ ]]; then CONDITION="$1"
      else INSTRUCTION="${INSTRUCTION:+$INSTRUCTION }$1"; fi
      shift ;;
  esac
done
[[ -n "$CONDITION" ]] || { usage; echo; die "第一个参数须为实验条件 default|direct|a|b|c"; }
PAIRED=0
if [[ "$CONDITION" =~ ^[abc]$ ]]; then
  PAIRED=1
  PAIR_VLA="$ALLOW_VLA"
  [[ "$LAYOUT_ID" =~ ^[a-zA-Z0-9_-]+$ ]] || die "请指定 --layout-id，使用英文、数字、下划线或横线"
  [[ -z "$PLAN_FILE" ]] || die "配对实验自动管理计划，请省略 --plan"
  [[ -z "$MAX_CALLS" || "$MAX_CALLS" == 1 ]] || die "每件最多一次 Agent 决策"
  [[ -z "$AGENT_SCOPE" || "$AGENT_SCOPE" == item ]] || die "配对实验统一逐件决策"
  CACHE_PLAN=0
  PAIR_ROOT="$ROOT/logs/paired_20261212"
  PAIR_DIR="$PAIR_ROOT/$LAYOUT_ID"
  mkdir -p "$PAIR_ROOT"
  exec 9>"$PAIR_ROOT/.run.lock"
  flock -n 9 || die "已有配对实验正在运行"
  if [[ "$ALLOW_VLA" == 1 ]]; then
    VLA_MONITOR=1
    [[ "$VLA_PERCEIVE" != 0 ]] || die "配对实验要求双路监测"
    "$PY" -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 else 1)' "${VLA_JUDGE:-15}" || die "判定间隔须大于零"
  fi
fi
if [[ "$ALLOW_VLA" == 1 ]]; then
  [[ "$PLAN_ONLY" == 0 ]] || die "--vla 不能与 --plan-only 同时给出：VLA 先行须真机调用 VLA"
  if [[ "$PAIRED" == 0 ]]; then VLA_IDS="${VLA_IDS:-tablet}"; fi
fi
[[ -x "$PY" ]] || die "找不到 Python：${PY}（主机 ${HOST_TAG}；可用环境变量 PY 指定）"
if [[ -n "$PLAN_FILE" ]]; then
  GIVEN_INSTRUCTION="$INSTRUCTION"     # --plan 时指令取自 plan；同时给出的指令须与之相同
  if [[ "$PLAN_FILE" == last ]]; then
    [[ -f "$LAST_PLAN" ]] || die "没有缓存的 plan（${LAST_PLAN} 不存在）：先运行一次生成 plan 的任务"
    read -r PLAN_FILE PLAN_REF LAST_DESC < <("$PY" -c '
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(d["plan"], d.get("head") or "-", "{}，条件 {}，trial_id {}{}".format(d.get("time"), d.get("condition"), d.get("trial_id"),
      "，VLA 先行 {} 之后（确认 {}）".format(d["vla"], d.get("vla_choice")) if d.get("vla") else ""))' "$LAST_PLAN") \
      || die "无法读取 $LAST_PLAN"
    LAST_VLA="$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("vla") or "")' "$LAST_PLAN")"
    if [[ "$ALLOW_VLA" == 1 && "$LAST_VLA" != "$VLA_IDS" ]]; then
      log "警告：last_plan 的 plan 生成于 VLA 先行 ${LAST_VLA:-（无）} 之后，与本次的 ${VLA_IDS} 不同"
    fi
    [[ "$PLAN_REF" == "-" ]] && PLAN_REF=""
    log "--plan last：${PLAN_FILE}（生成于 ${LAST_DESC}）"
  fi
  PLAN_FILE="$(realpath "$PLAN_FILE" 2>/dev/null || true)"
  [[ -f "$PLAN_FILE" ]] || die "找不到 --plan 指定的文件"
  # 生成该 plan 时的头部图像：plan.request.json 的 images.head；该 plan 本身是复用来的时取 plan.source.json 的 ref_head
  [[ -n "$PLAN_REF" ]] || PLAN_REF="$("$PY" - "$(dirname "$PLAN_FILE")" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
try:
    print(json.loads((d / "plan.request.json").read_text(encoding="utf-8"))["images"]["head"]["path"])
except (OSError, KeyError, TypeError, ValueError):
    try:
        print(json.loads((d / "plan.source.json").read_text(encoding="utf-8")).get("ref_head") or "")
    except (OSError, ValueError):
        print("")
PY
)"
  INSTRUCTION="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("instruction", ""))' "$PLAN_FILE")"
  [[ -z "$GIVEN_INSTRUCTION" || "$GIVEN_INSTRUCTION" == "$INSTRUCTION" ]] \
    || die "--plan 的指令为“${INSTRUCTION}”，与给出的“${GIVEN_INSTRUCTION}”不同（--plan 时指令取自 plan，可不给出）"
fi
[[ -n "$INSTRUCTION" ]] || { usage; echo; die "缺少自然语言指令"; }
[[ "$VLA_MONITOR" == 0 || "$ALLOW_VLA" == 1 ]] || die "--v1 是实验二的 VLA 监测设置，须同时给出 --vla"
[[ "$ALLOW_VLA" == 0 || "$CONDITION" != direct ]] || die "direct 不使用 VLA"
[[ "$VLA_MONITOR" == 0 || "$CONDITION" != default ]] || die "--v1：条件 default 不调用 Agent，只能用 V0（sail.SailRunner 同样拒绝）"
[[ "$ALLOW_VLA" == 0 || "$HOST_TAG" == new_4090 ]] || die "--vla：VLA 任务只能在 new_4090 上执行（本机按 $HOST_TAG 处理）"
"$PY" -c "import sys; s,m=float(sys.argv[1]),float(sys.argv[2]); sys.exit(0 if 0<s<=m<=1 else 1)" "$SPEED" "$MAX_SPEED" \
  || die "要求 0 < --speed($SPEED) ≤ --max-speed($MAX_SPEED) ≤ 1"
[[ -d "$RU/src/robot_utils" ]] || die "找不到 robot_utils：$RU"
[[ -d "$RB" && -f "$RB/rb_server.py" ]] || die "找不到执行层目录 $RB"
export PYTHONPATH="$PY_PATH"
cd "$RB"                 # rbctl.py、start_server.sh 在 rb/；sail.py、generate_plan.py 以绝对路径调用（自行把 rb/ 加入 sys.path）
if [[ "$ALLOW_VLA" == 1 ]]; then
  "$PY" -c '
import sys, task_plan as tp
reg = tp.vla_registry()
ids = sys.argv[1].split(",") if sys.argv[1] else []
bad = [i for i in ids if i not in reg]
if bad or len(set(ids)) != len(ids):
    sys.exit("--vla：VLA 任务 %s 没有登记或重复（登记的任务：%s）" % (sys.argv[1], "、".join(sorted(reg))))' "$VLA_IDS" || exit 1
fi
CALIB_WANT="${CALIB_ENV:-$CALIB_DEFAULT}"
if [[ -z "$CALIB_WANT" ]]; then
  CALIB_WANT="$("$PY" -c 'import grasp_geom as gg; print(gg.DEFAULT_CALIB)')" || die "无法读取 rb_server 的缺省标定（grasp_geom.DEFAULT_CALIB）"
fi

# sail.py 的公共参数（只规划与执行共用）
SAIL_ARGS=(--condition "$CONDITION" --speed "$SPEED")
[[ -n "$LAYOUT_ID" ]] && SAIL_ARGS+=(--layout-id "$LAYOUT_ID")
[[ -n "$MODEL" ]] && SAIL_ARGS+=(--model "$MODEL")
[[ -n "$MAX_CALLS" ]] && SAIL_ARGS+=(--max-calls-per-item "$MAX_CALLS")
[[ -n "$AGENT_SCOPE" ]] && SAIL_ARGS+=(--agent-scope "$AGENT_SCOPE")
[[ -n "$DIRECT_STEPS" ]] && SAIL_ARGS+=(--direct-max-steps "$DIRECT_STEPS")
[[ -n "$DIRECT_BUDGET" ]] && SAIL_ARGS+=(--direct-time-budget-s "$DIRECT_BUDGET")
[[ -n "$AGENT_TIMEOUT" ]] && SAIL_ARGS+=(--agent-timeout "$AGENT_TIMEOUT")
# VLA 相关参数。plan 的只规划与执行（实验一，以及实验二 VLA 先行之后）不使用 VLA：Agent 的恢复动作也不能选 VLA 技能（operation_skill）。
# 实验二 VLA 先行（sail.py --vla-first）的监测参数为 VLA_MON_ARGS
SAIL_VLA_ARGS=(--no-allow-vla --no-vla-monitor)
VLA_MON_ARGS=()
if [[ "$VLA_MONITOR" == 1 ]]; then
  VLA_MON_ARGS+=(--vla-monitor --vla-monitor-interval-s "$VLA_INTERVAL")
  [[ -n "$VLA_HISTORY" ]] && VLA_MON_ARGS+=(--vla-monitor-history "$VLA_HISTORY")
  [[ -n "$VLA_IMAGE_SIDE" ]] && VLA_MON_ARGS+=(--vla-monitor-image-side "$VLA_IMAGE_SIDE")
  [[ -n "$VLA_DETAIL" ]] && VLA_MON_ARGS+=(--vla-monitor-detail "$VLA_DETAIL")
  [[ -n "$VLA_INFLIGHT" ]] && VLA_MON_ARGS+=(--vla-monitor-max-inflight "$VLA_INFLIGHT")
  [[ -n "$VLA_EFFORT" ]] && VLA_MON_ARGS+=(--vla-monitor-reasoning-effort "$VLA_EFFORT")
  [[ -n "$VLA_JUDGE" ]] && VLA_MON_ARGS+=(--vla-monitor-judge-interval-s "$VLA_JUDGE")
  [[ "$VLA_PERCEIVE" == 0 ]] && VLA_MON_ARGS+=(--no-vla-monitor-perceive)
else
  VLA_MON_ARGS+=(--no-vla-monitor)
fi
case "$CONDITION" in
  default) COND_DESC="default：只规划一次、仅内部恢复，不调用 Agent" ;;
  direct) COND_DESC="direct：全程 Agent 直控" ;;
  a) COND_DESC="a：首次失败立即介入，随后最多内部恢复一次" ;;
  b) COND_DESC="b：内部恢复一次，首轮结束后逐件介入" ;;
  c) COND_DESC="c：内部恢复一次，失败后立即介入" ;;
esac
if [[ "$ALLOW_VLA" == 1 ]]; then
  if [[ "$VLA_MONITOR" != 1 ]]; then V1_DESC=V0
  elif [[ "$VLA_PERCEIVE" == 0 ]]; then V1_DESC="V1（思考判定，间隔 ${VLA_INTERVAL} s）"
  else V1_DESC="V1（单帧感知间隔 ${VLA_INTERVAL} s，思考判定间隔 ${VLA_JUDGE:-15} s）"; fi
  VLA_DESC="实验二：VLA 先行（${VLA_IDS:-按技能卡选择}），结束后核对结果，再生成或复用 plan（不使用 VLA）并按本条件执行其余物体，监测 $V1_DESC"
else
  VLA_DESC="实验一：不使用 VLA（全部几何抓放）"
fi
echo "实验条件 ${COND_DESC}；$VLA_DESC${LAYOUT_ID:+；布局 $LAYOUT_ID}；主机 $HOST_TAG"

# ---------- 安全检查 ----------
can_control_frames() {   # 1 s 内该通道上的 Nero 控制帧数量（主臂 / 其他控制端；本机 SDK 发出的帧不回环，不计入）
  timeout 1 candump -n 5000 "$1" 2>/dev/null | awk '{print $2}' | grep -cE '^(151|155|156|157|159|170|15[A-F]|160)$' || true
}
safety_check() {
  command -v candump >/dev/null || die "未安装 candump（can-utils）"
  if pgrep -af "robot_collect|nero_sdk_bridge" | grep -v pgrep >/dev/null; then
    pgrep -af "robot_collect|nero_sdk_bridge" | grep -v pgrep >&2
    die "数采程序仍在运行，占用机械臂与相机；请先停止数采"
  fi
  local c n d pids=()
  for c in can_left can_right; do
    ip link show "$c" 2>/dev/null | grep -q "state UP\|,UP" || die "$c 未启用"
  done
  d="$(mktemp -d)"
  for c in can_left can_right; do       # 两路各监听 1 s，并行进行（此前依次进行，共 2 s）
    can_control_frames "$c" > "$d/$c" &
    pids+=($!)
  done
  wait "${pids[@]}" || true
  for c in can_left can_right; do
    n="$(cat "$d/$c" 2>/dev/null || echo "?")"
    [[ "$n" == "0" ]] || { rm -rf "$d"; die "$c 上 1 s 内有 $n 帧控制帧：主臂或其他控制端在线，请先给主臂断电"; }
  done
  rm -rf "$d"
  echo "安全检查通过：无数采进程，两路 CAN 上无其他控制端"
}

ping_json() { "$PY" rbctl.py ping 2>/dev/null; }

server_matches() {       # 已运行的 rb_server：标定、速度上限与要求一致
  ping_json | "$PY" -c '
import json, os, sys
d = json.load(sys.stdin)
if not d.get("ok"):
    sys.exit(1)
d = d["data"]
want_calib, want_max = os.path.realpath(sys.argv[1]), float(sys.argv[2])
calib = os.path.realpath(d.get("calib", ""))
mx = float(d.get("limits", {}).get("max_speed", -1))
bad = []
if sys.argv[3] == "1" and not {"abc_first", "abc_once"}.issubset(d.get("recovery_modes", [])):
    bad.append("执行器未加载新调度版本")
if calib != want_calib:
    bad.append(f"标定 {calib}（要求 {want_calib}）")
if abs(mx - want_max) > 1e-9:
    bad.append(f"速度上限 {mx}（要求 {want_max}）")
print("；".join(bad))
sys.exit(2 if bad else 0)' "$CALIB_WANT" "$MAX_SPEED" "$PAIRED"
}

server_pid() {           # 从 rb/ 启动的 rb_server 进程号（start_server.sh 在 rb/ 中启动）
  local p
  for p in $(pgrep -f "python[0-9.]* rb_server\.py" || true); do   # 只匹配 python 进程，避免匹配到命令行含该字样的 shell
    [[ "$(readlink "/proc/$p/cwd" 2>/dev/null)" == "$RB" ]] && grep -qa "rb_server.py" "/proc/$p/cmdline" && echo "$p"
  done
}

ensure_server() {
  local why pid
  local start_args=(--max-speed "$MAX_SPEED")
  [[ -n "$CALIB_ENV" ]] && start_args+=(--calib "$CALIB_ENV")
  if [[ -S "$RB_SOCK" ]] && ping_json >/dev/null; then
    pid="$(server_pid | head -n 1)"
    [[ -n "$pid" ]] || die "rb_server 正在运行，但不是从 $RB 启动的；请先停止该进程"
    if why="$(server_matches)"; then
      echo "复用已运行的 rb_server（pid ${pid}）"
      return
    fi
    [[ "$RESTART" == 1 ]] || die "已运行的 rb_server 与要求不一致：${why}；加 --restart-server 重启（停止时只断开连接，不移动、不失能）"
    echo "停止 rb_server（pid ${pid}）：$why"
    kill -TERM "$pid"
    for _ in $(seq 1 40); do kill -0 "$pid" 2>/dev/null || break; sleep 0.25; done
    kill -0 "$pid" 2>/dev/null && die "rb_server（pid ${pid}）未能停止"
  fi
  PY="$PY" RU="$RU" ./start_server.sh "${start_args[@]}" 9>&-
  for _ in $(seq 1 60); do
    [[ -S "$RB_SOCK" ]] && ping_json >/dev/null && break
    sleep 1
  done
  ping_json >/dev/null || { tail -n 20 "$SERVER_LOG" >&2; die "rb_server 启动失败，见 $SERVER_LOG"; }
  why="$(server_matches)" || die "rb_server 已启动但配置不符：$why"
  echo "rb_server 已启动：只连接并使能，未运动"
}

agent_config() {         # 读取 sail/agent_config.json 的一项（不含 key）
  "$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import generate_plan as gp; print(gp.load_agent_config(gp.DEFAULT_AGENT_CONFIG)[sys.argv[2]])' \
    "$HERE" "$1"
}

load_key() {             # VLM 规划与 a/b/c/d 的 Agent 共用 agent_config.json 的 api_key_env；key 只进入本进程环境，不打印、不写文件
  local env_name key
  env_name="$(agent_config api_key_env)" || die "无法读取 $HERE/agent_config.json"
  if [[ -z "${!env_name:-}" ]]; then
    [[ -f "$KEY_TOML" ]] || die "环境变量 $env_name 未设置，且找不到 $KEY_TOML"
    key="$("$PY" -c '
import sys
try:
    import tomllib
except ModuleNotFoundError:          # Python < 3.11
    import tomli as tomllib
print(tomllib.load(open(sys.argv[1], "rb"))["ark"]["api_key"])' "$KEY_TOML" 2>/dev/null)" \
      || die "无法从 $KEY_TOML 读取 [ark].api_key（需 Python ≥ 3.11 或 tomli）；也可直接设置环境变量 $env_name"
    [[ -n "$key" ]] || die "$KEY_TOML 的 [ark].api_key 为空"
    export "$env_name=$key"
    unset key
  fi
}

# ---------- 流程 ----------
step "1/6 安全检查"
safety_check

step "2/6 分割服务与 rb_server"
[[ -S "$SAM_SOCK" ]] && pgrep -f "segment.py serve" >/dev/null \
  || die "SAM 分割服务未运行（${SAM_SOCK}）；请先启动分割服务（rb/start_segment.sh）"
echo "SAM 分割服务在线"
ensure_server
ping_json | "$PY" -c 'import json,sys; d=json.load(sys.stdin)["data"]; print("标定：", d.get("calib"), "（", d.get("calib_version"), "）；速度上限：", d["limits"]["max_speed"])'

home_and_snap() {     # 两臂空载逐臂回 home 后拍摄三路图像，设置 HEAD / LW / RW（第 3 步）
home_arms
snap_three
}

home_arms() {         # 两臂空载逐臂回 home（第 3 步；实验二 VLA 先行之后 sail 没有让两臂都回 home 时再调用一次）
log "两臂空载回 home（速度上限 ${MAX_SPEED}，先左后右；请确认两臂均未夹持物体）"
"$PY" rbctl.py home | "$PY" -c '
import json, math, sys
d = json.load(sys.stdin)
if not d.get("ok"):
    sys.exit("查询 home 失败：" + str(d.get("error")))
g = d["data"]["max_dq_rad"]
print("  当前与 home 的最大关节差：左臂 %.1f°，右臂 %.1f°" % (math.degrees(g["left"]), math.degrees(g["right"])))' \
  || die "查询两臂与 home 的关节差失败"
for arm in left right; do
  arm_cn="$([[ "$arm" == left ]] && echo 左臂 || echo 右臂)"
  log "${arm_cn}开始回 home"
  "$PY" rbctl.py home arms="\"$arm\"" execute=true | "$PY" -c '
import json, math, sys
d = json.load(sys.stdin)
arm = sys.argv[1]
if not d.get("ok"):
    sys.exit("回 home 失败：" + str(d.get("error")))
r = d["data"]
print("  已到位：用时 %.2f s；到位前最大关节差 %.1f°，到位后 %.2f°"
      % (float(r.get("seconds") or 0), math.degrees(r["max_dq_rad_before"][arm]), math.degrees(r["max_dq_rad_after"][arm])))' "$arm" \
    || die "${arm_cn}未能回到 home，不拍摄"
done
}

snap_three() {        # 拍摄三路图像，设置 HEAD / LW / RW
log "拍摄三路图像"
SNAP="$("$PY" rbctl.py snap)"
read -r HEAD LW RW < <(echo "$SNAP" | "$PY" -c '
import json, sys
d = json.load(sys.stdin)
if not d.get("ok"):
    sys.exit("snap 失败：" + str(d.get("error")))
f = d["data"]["files"]
print(f["head"]["raw"], f["left_wrist"]["raw"], f["right_wrist"]["raw"])')
[[ -n "${HEAD:-}" && -n "${RW:-}" ]] || die "未取得三路图像：$SNAP"
echo "  头部：$HEAD"
echo "  左腕：$LW"
echo "  右腕：$RW"
}

step "3/6 两臂回 home 后拍摄三路图像"
home_and_snap
OUT="$(dirname "$(dirname "$HEAD")")"
TRIAL="t$(date +%Y%m%d_%H%M%S)_$CONDITION"
RUN="$OUT/task_${TRIAL#t}"
mkdir -p "$RUN"
PDIR="$RUN"              # plan 与执行的产物目录（实验二 VLA 先行的产物在 $RUN/vla）
CUR_TRIAL="$TRIAL"       # plan 执行的 trial_id（实验二的 VLA 先行使用同一 trial_id，7091 页面为一条记录）
log "产物目录：${RUN}（trial_id ${TRIAL}）"

load_key                 # direct / a / b / c 的 Agent 同样需要 key

# 头部图像的场景比较（sail/scene_change.py，只比较红色桌布区域）：$1 参考图像，$2 当前图像，$3 same | replaced。
# 打印比较结果，JSON 存入 SCENE_JSON；有变化（或比较失败）返回 0，没有变化返回 1
scene_changed() {
  SCENE_JSON="$("$PY" "$HERE/scene_change.py" "$1" "$2" --mode "$3")" || SCENE_JSON='{"changed": true, "error": "scene_change.py 运行失败"}'
  "$PY" - "$SCENE_JSON" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
if d.get("error"):
    print("  头部图像比较失败：%s，按有变化处理" % d["error"])
else:
    where = "红色桌布区域" if d["region"] == "cloth" else "全图（未检测到桌布，左右两侧各 40 px 不计）"
    print("  头部图像变化（%s，%s）：变化比例 %s（阈值 %s），最大连通变化区域 %s px（阈值 %s）"
          % (where, d["mode"], d["ratio"], d["max_ratio"], d["blob"], d["max_blob"]))
sys.exit(0 if d.get("changed") else 1)
PY
}

# --plan：复用前比较生成该 plan 时的头部图像（PLAN_REF）与当前图像（HEAD），阈值容许人工复位的偏差（replaced）。
# 返回 0 为复用；差别过大返回 1（由调用方用当前图像生成 plan）。比较结果与来源写入 plan.source.json
reuse_plan() {
  local verdict=reuse
  SCENE_JSON='null'
  if [[ -z "$PLAN_REF" || ! -f "$PLAN_REF" ]]; then
    log "找不到生成该 plan 时的头部图像（${PLAN_REF:-plan.request.json 中没有记录}），不比较场景，直接复用"
  elif scene_changed "$PLAN_REF" "$HEAD" replaced; then
    if [[ "$REUSE_SCENE_GATE" == 1 ]]; then
      verdict=regenerate
    else
      log "场景比较超过阈值，但阈值判断已临时关闭（REUSE_SCENE_GATE=0）：仍复用该 plan"
    fi
  fi
  [[ "$verdict" == reuse ]] || REUSE_WHY="与生成该 plan 时的桌面差别过大"
  "$PY" - "$PDIR/plan.source.json" "$PLAN_FILE" "$PLAN_REF" "$HEAD" "$verdict" "$SCENE_JSON" <<'PY'
import json, sys, time
out, plan, ref, head, verdict, scene = sys.argv[1:7]
json.dump({"plan": plan, "ref_head": ref or None, "head": head, "reused": verdict == "reuse", "scene": json.loads(scene),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
PY
  [[ "$verdict" == reuse ]]
}

norm_ids() { "$PY" -c 'import sys; print(",".join(sorted({i for i in sys.argv[1].split(",") if i})))' "$1"; }

# --plan：本次登记的 VLA 任务（VLA_PLACED）与生成该 plan 时登记的（plan.timing.json 的 vla_placed，generate_plan.plan_vla_placed）
# 相同时返回 0；不同时写 plan.source.json 并返回 1（由调用方重新生成）。复用的 plan 只含生成时的登记，桌面上的物体与任务无法按本次的
# 结果增删（2026-12-04 18:48 复用了不带 VLA 的 18:40 的 plan）
vla_set_matches() {
  local was now
  was="$("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import generate_plan as gp; print(",".join(gp.plan_vla_placed(sys.argv[2])))'     "$HERE" "$PLAN_FILE")" || was="?"
  now="$(norm_ids "$VLA_PLACED")"
  [[ "$was" != "$now" ]] || return 0
  REUSE_WHY="生成该 plan 时登记的 VLA 任务为 ${was:-无}，本次为 ${now:-无}"
  "$PY" -c 'import json, sys, time; json.dump({"plan": sys.argv[1], "reused": False, "why": sys.argv[2], "time": time.strftime("%Y-%m-%d %H:%M:%S")},
           open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)' "$PLAN_FILE" "$REUSE_WHY" "$PDIR/plan.source.json" || true
  return 1
}

plan_args() {         # generate_plan.py 的参数 GP_ARGS：$1 登记的 VLA 任务（逗号分隔，可为空），$2 输出的 plan.json
  GP_ARGS=(--head "$HEAD" --left-wrist "$LW" --right-wrist "$RW" --instruction "$INSTRUCTION"
           --output "$2" --trial-id "$CUR_TRIAL" --seg-sock "$SAM_SOCK"
           )
  if [[ "$PAIRED" == 0 ]]; then GP_ARGS+=(--last-run-from "$(dirname "$OUT")"); fi
  if [[ -n "$MODEL" ]]; then GP_ARGS+=(--model "$MODEL"); fi
  [[ -n "$LAYOUT_ID" ]] && GP_ARGS+=(--layout-id "$LAYOUT_ID")
  GP_ARGS+=(--no-vla)    # plan 一律不含 VLA 任务（实验二的 VLA 在生成 plan 之前调用，见 --vla）
  if [[ -n "$1" ]]; then GP_ARGS+=(--vla-placed "$1"); fi
}

# 实验二：VLA 结束、等待确认期间在后台生成 plan（2026-12-04 评审后加入）。假定选 y、登记 VLA 报告完成的任务（$1），输入为 VLA 之后
# 拍摄的图像（与确认之后再拍摄相同的阶段），输出到 $PDIR/plan_bg/。确认结果的登记与之相同时由 gen_plan 采用（resolve_bg_plan），
# 不同时（r、逐项确认改变了登记、n）停止后台生成，按原流程用确认之后的图像重新生成。plan 的语义不变，只把 VLM 的等待与确认重叠
start_bg_plan() {
  BG_PLACED="$(norm_ids "$1")"
  mkdir -p "$PDIR/plan_bg"
  plan_args "$BG_PLACED" "$PDIR/plan_bg/plan.json"
  "$PY" "$HERE/generate_plan.py" "${GP_ARGS[@]}" > "$PDIR/plan_bg/generate.log" 2>&1 &
  BG_PID=$!                # 退出时由 on_exit 停止
  log "确认期间在后台生成 plan（假定选 y、登记 ${BG_PLACED:-无}；与确认结果不同时丢弃并重新生成）：$PDIR/plan_bg/"
}

stop_bg_plan() {
  if [[ -n "$BG_PID" ]]; then
    kill -TERM "$BG_PID" 2>/dev/null || true
    wait "$BG_PID" 2>/dev/null || true
    BG_PID=""
  fi
}

# 实验二：VLA 先行与其后的 plan 执行、Agent 在 7091 页面合为一条记录（2026-12-05 用户要求）。两次 sail 使用同一 trial_id；VLA 先行的
# sail 带 --keep-record，结束时不结束记录（转发 phase_end），记录与录像由 plan 执行的 sail 的 run_end 结束。VLA 先行结束后、plan 执行的
# sail 开始之前退出（选 n、出错、安全停止、Ctrl+C）时，由这里补发 run_end（带退出原因），记录与录像随之结束；rb_server 对已有 run_end 的
# 记录丢弃再次到达的 run_end。TRIAL_RECORD_OPEN：1 为记录尚待本脚本结束
TRIAL_RECORD_OPEN=0
TRIAL_RECORD_REASON=""
close_trial_record() {   # $1：退出码
  [[ "${TRIAL_RECORD_OPEN:-0}" == 1 ]] || return 0
  TRIAL_RECORD_OPEN=0
  local reason="${TRIAL_RECORD_REASON:-}" interrupted=0 data
  if [[ -z "$reason" ]]; then
    # 此区间内正常退出的位置（选 n、plan 中没有可执行的任务）都设置了 TRIAL_RECORD_REASON，die 设置 DIE_MSG；
    # 其余退出码为 0 的情况为信号中断（Ctrl+C 时 EXIT trap 中的 $? 为 0）
    if [[ -n "${DIE_MSG:-}" ]]; then reason="run_task.sh 出错退出：$DIE_MSG"
    elif [[ "$1" == 0 ]]; then reason="run_task.sh 在执行 plan 之前被中断（Ctrl+C 或终止信号）"; interrupted=1
    else reason="run_task.sh 在执行 plan 之前退出（退出码 $1）"; fi
  fi
  data="$("$PY" -c 'import json, sys; print(json.dumps({"reason": sys.argv[1], "exit_code": int(sys.argv[2]), "interrupted": sys.argv[3] == "1",
                                                    "source": "run_task.sh"}, ensure_ascii=False))' "$reason" "$1" "$interrupted")" || return 0
  "$PY" rbctl.py rec_note trial_id="\"$TRIAL\"" kind='"run_end"' data="$data" >/dev/null 2>&1 \
    || echo "[$(date +%H:%M:%S)] 无法结束 7091 任务记录（不影响本次任务）" >&2
}
on_exit() {              # 退出时：停止后台生成的 plan，补发 7091 记录的 run_end（见上）
  local rc=$?
  stop_bg_plan
  close_trial_record "$rc"
}
trap on_exit EXIT

resolve_bg_plan() {   # 确认之后：登记的任务与后台假定的相同时 BG_USE=1（gen_plan 采用），否则停止后台生成
  [[ -n "$BG_PID" ]] || return 0
  if [[ "$VLA_CHOICE" != n && "$(norm_ids "$VLA_PLACED")" == "$BG_PLACED" ]]; then
    BG_USE=1
    log "确认结果的登记与后台生成时假定的相同（${BG_PLACED:-无}）：采用后台生成的 plan"
  else
    stop_bg_plan
    [[ "$VLA_CHOICE" == n ]] || log "确认结果的登记（${VLA_PLACED:-无}）与后台生成时假定的（${BG_PLACED:-无}）不同：丢弃后台的 plan（保留在 plan_bg/），重新生成"
  fi
  "$PY" -c 'import json, sys, time; json.dump({"assumed_placed": [i for i in sys.argv[1].split(",") if i], "used": sys.argv[2] == "1",
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)'     "$BG_PLACED" "$BG_USE" "$PDIR/plan_bg/used.json" || true
}

finish_bg_plan() {    # 等待后台生成结束，打印其输出，把 plan 及其模型输入、输出与耗时记录复制到 $PDIR；生成失败返回 1
  local rc=0 t0
  t0=$(date +%s)
  log "等待后台生成的 plan"
  wait "$BG_PID" || rc=$?
  BG_PID=""
  cat "$PDIR/plan_bg/generate.log"
  [[ "$rc" == 0 && -f "$PDIR/plan_bg/plan.json" ]] || return 1
  for f in plan.json plan.timing.json plan.request.json plan.response.txt; do
    if [[ -f "$PDIR/plan_bg/$f" ]]; then cp "$PDIR/plan_bg/$f" "$PDIR/$f"; fi
  done
  log "后台生成的 plan 已复制到 ${PDIR}/plan.json（确认之后等待 $(( $(date +%s) - t0 )) s）"
}

save_last_plan() {    # VLM 生成的初始 plan 记入 LAST_PLAN（--plan last 读取）；写入失败不影响本次任务
  "$PY" - "$LAST_PLAN" "$PDIR/plan.json" "$HEAD" "$INSTRUCTION" "$CONDITION" "$CUR_TRIAL" "$ALLOW_VLA" "$VLA_IDS" "$VLA_CHOICE" <<'PY' \
    || log "写入 $LAST_PLAN 失败（不影响本次任务）"
import json, os, sys, time
out, plan, head, instruction, condition, trial, vla, vla_ids, vla_choice = sys.argv[1:10]
tmp = out + ".tmp"
json.dump({"plan": plan, "head": head, "instruction": instruction, "condition": condition, "trial_id": trial,
           "allow_vla": vla == "1", "vla": vla_ids if vla == "1" else None, "vla_choice": vla_choice or None,
           "time": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
os.replace(tmp, out)
PY
}

confirm_start() {     # 开始运动前的人工确认（-y 跳过）：$1 提示语，$2 取消时附加的说明；未确认时退出
  local ans ans_norm
  [[ "$YES" != 1 ]] || return 0
  [[ -t 0 ]] || die "标准输入不是终端，无法交互确认；确认现场安全后加 -y 运行"
  # 清空前几步（VLM 生成约 2~4 分钟）期间误按的按键：否则缓冲中的回车会被当作空输入，不等输入就取消
  while read -r -t 0.1 -n 10000 _ 2>/dev/null; do :; done
  if ! read -r -p "$1 [y/N] " ans; then
    echo; die "读取确认输入失败（EOF）；未执行。$2"
  fi
  # 规范化：去掉回车符与首尾空白、全角字母转半角、转小写（中文输入法全角 ｙ、粘贴带 \r 的 y 都按 y 处理）
  ans_norm="$("$PY" -c 'import sys, unicodedata; print(unicodedata.normalize("NFKC", sys.argv[1]).strip().lower())' "$ans")"
  case "$ans_norm" in
    y|yes|是) ;;
    *) echo "已取消，未执行（收到 $(printf %q "$ans")，字节：$(printf %s "$ans" | od -An -tx1 | tr -s " ")）。$2"
       exit 0 ;;
  esac
}

gen_plan() {          # 第 4 步：生成 / 复用 plan 并检查任务（执行前重新拍摄发现现场变化时再调用一次，见 rescene）
REUSE_WHY=""
if [[ "$CONDITION" == "direct" ]]; then
  # 实验文档条件 direct：全程直控，无执行器、无初始 plan；plan.json 只记录指令
  step "4/6 条件 direct：无初始 plan，跳过 VLM 生成"
  [[ -z "$PLAN_FILE" ]] || log "条件 direct 不使用 --plan 指定的 plan（只取其中的指令）"
  "$PY" -c 'import json, sys; json.dump({"instruction": sys.argv[1], "objects": [], "tasks": []}, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=2)' \
    "$INSTRUCTION" "$PDIR/plan.json"
  log "已写入只含指令的 $PDIR/plan.json"
elif [[ "$PAIRED" == 1 && "${PAIR_VLA:-0}" == 0 && -d "$PAIR_DIR" ]]; then
  step "4/6 校验并复用布局 $LAYOUT_ID 的共享脚本计划"
  pair_stage script || die "Script 起始状态不匹配，保留本次记录。请按参考图复位"
  cp "$PAIR_DIR/shared_plan.json" "$PDIR/plan.json"
elif [[ -n "$PLAN_FILE" ]] && { step "4/6 复用已有 plan：$INSTRUCTION"; vla_set_matches && reuse_plan; }; then
  cp "$PLAN_FILE" "$PDIR/plan.json"
  # 规划耗时随 plan 一并复制：配对的两次运行记录相同的规划耗时（来源见 plan.source.json）
  if [[ -f "${PLAN_FILE%.json}.timing.json" ]]; then cp "${PLAN_FILE%.json}.timing.json" "$PDIR/plan.timing.json"; fi
  if [[ -n "$PLAN_REF" && -f "$PLAN_REF" ]]; then
    # 人工复位后物体只按大致位置摆回：按当前图像校正各物体的 point（模板匹配与分割都确认时才改动，其余保持原值；
    # 记录见 plan.relocate.json）。2026-12-04 18:50 眼镜盒偏移约 46 px，原 point 落在桌布上，登记失败
    "$PY" "$HERE/relocate_points.py" "$PLAN_REF" "$HEAD" "$PDIR/plan.json" --seg-sock "$SAM_SOCK" \
      || log "point 校正出错，沿用原 point（见上方输出）"
  fi
  echo "来源：${PLAN_FILE}（已复制到 $PDIR/plan.json；未调用 VLM；比较结果见 plan.source.json）"
else
  [[ -z "$PLAN_FILE" ]] || log "${REUSE_WHY:-该 plan 不能复用}：用当前图像重新生成 plan（--plan 指定的 plan 未使用，见 plan.source.json）"
  if [[ "$BG_USE" == 1 ]]; then
    BG_USE=0
    step "4/6 VLM 生成 plan：$INSTRUCTION（确认期间已在后台开始）"
    finish_bg_plan || die "后台的 plan 生成失败（见上方输出与 $PDIR/plan_bg/generate.log）"
  else
    step "4/6 VLM 生成 plan：$INSTRUCTION"
    plan_args "$VLA_PLACED" "$PDIR/plan.json"
    log "请求 VLM（$(agent_config model)），通常需要 2~4 分钟"
    "$PY" "$HERE/generate_plan.py" "${GP_ARGS[@]}" || die "plan 生成失败（见上方输出）"
  fi
  log "plan 已生成"
  if [[ "$CACHE_PLAN" == 1 ]]; then save_last_plan && log "已记入 ${LAST_PLAN}（之后可用 --plan last 复用）"; fi
fi
if [[ "$CONDITION" != "direct" ]]; then
read -r NTASKS NVLA < <("$PY" - "$PDIR/plan.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
tasks = p.get("tasks", [])
print("物体：", file=sys.stderr)
for o in p.get("objects", []):
    extra = "，".join(f"{k}={o[k]}" for k in ("model", "inside", "inside_slot", "round", "soft", "approach") if k in o)
    print(f"  - {o.get('name')}：point {o.get('point')}，高 {o.get('height_cm')} cm{('，' + extra) if extra else ''}", file=sys.stderr)
print("任务：", file=sys.stderr)
for t in tasks:
    print("  - " + json.dumps(t, ensure_ascii=False), file=sys.stderr)
for u in p.get("unable", []):
    print("  无法执行：" + json.dumps(u, ensure_ascii=False), file=sys.stderr)
print(len(tasks), sum(1 for t in tasks if t.get("vla")))
PY
)
[[ "${NTASKS:-0}" -gt 0 ]] || { echo "plan 中没有可执行的任务，结束"; TRIAL_RECORD_REASON="plan 中没有可执行的任务，结束"; exit 0; }
[[ "${NVLA:-0}" == 0 ]] \
  || die "plan 含 $NVLA 个 VLA 任务：plan 中不使用 VLA（实验二用 --vla 在生成 plan 之前调用 VLA）；重新生成 plan"
fi                       # 条件 direct 无初始 plan，不做任务检查
}

check_plan() {        # 第 5 步：只规划核对
step "5/6 只规划（不运动）"
if [[ "$CONDITION" == "direct" ]]; then
  echo "条件 direct 全程由 Agent 直接控制，没有初始规划，跳过本步"
elif [[ "$ALLOW_VLA" == 1 ]]; then
  # 实验二 VLA 先行之后：执行时 rb_server 的 do 在运动前同样做登记与规划，不通过即拒绝、不运动（结果见 exec.json）；
  # 只规划约 8~12 s，且 VLA 之后不再询问开始执行，核对结果没有人工查看的环节
  echo "实验二：跳过只规划（执行时 do 在运动前登记与规划，不通过即拒绝、不运动）"
else
  "$PY" "$HERE/sail.py" --plan "$PDIR/plan.json" "${SAIL_ARGS[@]}" "${SAIL_VLA_ARGS[@]}" \
    --out "$PDIR/plan_only" --trial-id "${CUR_TRIAL}_plan" > "$PDIR/plan_only.json" \
    || { cat "$PDIR/plan_only.json" >&2; die "只规划失败"; }
  "$PY" - "$PDIR/plan_only.json" <<'PY' || die "规划未通过，不执行"
import json, sys

def show_run(r):          # 几何抓放的规划结果（pickplace.run）；返回该段有无错误
    print("  顺序：", r.get("order"), "；机械臂：", json.dumps(r.get("arms"), ensure_ascii=False))
    for name, s in (r.get("slots") or {}).items():
        print(f"  格位：{name} → {s.get('id')}（{s.get('mode')}{'，试探性' if s.get('tentative') else ''}）")
    for name, pr in (r.get("place_rules") or {}).items():
        up = {True: "必须立起", False: "不得立起"}.get(pr.get("upright"), "不限")
        print(f"  放置约束：{name} → 允许 {pr.get('slots') or '不限'}，{up}（{pr.get('source')}）")
    for k in ("skipped", "unable"):
        if r.get(k):
            print(f"  {k}：", json.dumps(r[k], ensure_ascii=False))
    for w in r.get("warnings") or []:
        print("  警告：", w)
    for h in r.get("holds") or []:
        print("  须先处理（holds）：", h)
    if r.get("error"):
        print("  错误：", r["error"])
    return not r.get("error")

d = json.load(open(sys.argv[1], encoding="utf-8"))
if d.get("ok") is False:
    sys.exit("规划失败：" + str(d.get("error")))
i = d.get("initial") or {}
ok = bool(i.get("accepted"))
if not ok:                # 执行前被拒绝：rb_server 的返回值带 stage、errors 与 failed（<stage>_rejected）
    print(f"plan 被拒绝（{i.get('stage')}）：")
    for e in i.get("errors") or []:
        print("  -", e)
if "segments" in i:       # 含 VLA 任务时按段规划（vla.do）
    for s in i["segments"]:
        if s.get("kind") == "vla":
            t, r = s.get("task") or {}, s.get("result") or {}
            print(f"VLA 段：{t.get('pick')} → VLA 任务 {t.get('vla')}")
            if isinstance(r, dict) and r.get("error"):
                print("  错误：", r["error"]); ok = False
        else:
            print("几何抓放段：", [t.get("pick") for t in s.get("tasks", [])])
            ok = show_run(s.get("result") or {}) and ok
    st = i.get("stopped")
    if st:
        ok = False
        print(f"规划中止（{st.get('stage')}）：")
        for e in st.get("errors") or [st.get("why")]:
            print("  -", e)
        print("  未规划的任务：", st.get("remaining"))
    if i.get("error"):
        ok = False
        print("错误：", i["error"])
elif ok:
    ok = show_run(i) and ok
if not ok:
    sys.exit("规划未通过")
PY
fi
}

# 执行期间实时打印：sail 事件日志（Code 执行与返回、Agent 决策、重新介入、直控每一步）与 rb_server 日志的新增行
cat > "$RUN/.follow.py" <<'PY'
import datetime, json, os, sys, time

ev_path, srv_path = sys.argv[1], sys.argv[2]


def ts(t=None):
    return datetime.datetime.fromtimestamp(t or time.time()).strftime("%H:%M:%S")


def text(x):            # 完整打印，不截断（2026-12-04 用户要求）
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str)


def fmt(e):
    k, n = e.get("event"), e.get("name") or "、".join(e.get("names") or [])
    if k == "run_start":
        return f"开始调度（条件 {e.get('condition')}，Agent 模型 {e.get('agent_model')}）"
    if k == "code_request":
        tasks = [t.get("pick") for t in (e.get("plan") or {}).get("tasks") or []]
        return f"Code 执行 {e.get('execution_id')}：任务 {tasks}（恢复方式 {e.get('recovery_mode')}）"
    if k == "code_result":
        fails = [f"{f.get('name')}（{f.get('failure_type') or f.get('kind')}）：{text(f.get('error'))}" for f in e.get("failed") or []]
        head = "被拒绝（未运动）" if e.get("accepted") is False else "返回"
        return f"Code {head} {e.get('execution_id')}：完成 {e.get('completed')}；失败 {fails or '无'}"
    if k == "observation":
        return f"拍摄观测 {e.get('snap_id')}（供 Agent 决策）"
    if k == "agent_action":
        a = e.get("action") or {}
        return f"Agent 决策（{n}，用时 {e.get('seconds')} s）：{a.get('action')} {text(a.get('params'))}；理由：{text(a.get('reason'))}"
    if k == "agent_unavailable":
        return f"Agent 不可用：{e.get('error')}"
    # Agent 请求过程：发出请求、等待中的进度（流式响应，每 30 s 一行）、连接失败重试、输出无法解析
    if k == "agent_request":
        how = ("要求模型重新输出" if e.get("reparse") else
               f"第 {e.get('attempt')} 次连接" if (e.get("attempt") or 1) > 1 else "发出请求")
        return f"Agent {how}{'（流式）' if e.get('stream') else ''}，等待模型响应"
    if k == "agent_progress":
        return f"  模型响应中：已用 {e.get('elapsed_s')} s，思考 {e.get('reasoning_chars')} 字，输出 {e.get('content_chars')} 字"
    if k == "agent_retry":
        return f"Agent 连接失败（第 {e.get('attempt')} 次）：{e.get('error')}；重新连接"
    if k == "agent_unparsable":
        return f"模型输出无法解析（已用 {e.get('elapsed_s')} s）：{e.get('error')}\n    原输出：{e.get('output')}"
    if k == "recovery_action_result":
        err = e.get("error") or (e.get("failure") or {}).get("error")
        return f"恢复动作结果（{n}）：{e.get('action')} {'成功' if e.get('ok') else '未成功：' + text(err)}"
    if k == "recovery_reintervene":
        return f"Agent 重新介入（{n}）：已用 {e.get('calls')}/{e.get('max_calls')} 次，上一动作未成功（{e.get('failure_type')}），再次请求 Agent"
    if k == "recovery_end":
        return f"恢复结束（{n}）：{'成功' if e.get('ok') else '未成功：' + text(e.get('reason'))}"
    # 直控（条件 a）的动作、理由、notes、工具结果与报错完整打印，不截断
    if k == "direct_action":
        a = e.get("action") or {}
        think = f"，思考 {e['reasoning_chars']} 字（{e.get('reasoning_file')}）" if e.get("reasoning_chars") else ""
        s = (f"直控第 {e.get('step')} 步（模型决策 {e.get('seconds')} s{think}）：{a.get('action')} {text(a.get('params'))}"
             f"\n    理由：{a.get('reason')}")
        if a.get("notes") is not None:
            s += f"\n    notes：{text(a.get('notes'))}"
        return s
    if k == "direct_tool_result":
        if "agent_result" in e:          # 条件 direct：打印 Agent 实际收到的内容（日志 result 字段另有控制器的完整返回）
            return f"直控第 {e.get('step')} 步工具结果（Agent 收到）：{text(e.get('agent_result'))}"
        return f"直控第 {e.get('step')} 步工具结果：{text(e.get('result'))}"
    if k == "direct_tool_error":
        return f"直控第 {e.get('step')} 步工具报错（已反馈给 Agent）：{e.get('error')}"
    if k == "direct_reference_files":
        return f"直控参考文件：{', '.join(e.get('files') or [])}（全文：{e.get('saved')}）"
    if k in ("direct_safety_stop", "safety_stop"):
        return f"安全停止：{text(e.get('error'))}"
    if k == "vla_phase":
        return f"VLA 先行（不写 plan）：依次调用 VLA 任务 {e.get('tasks')}"
    if k == "vla_replan_requested":
        return f"VLA 失败（{n}）：{text(e.get('error'))}；本次执行停止，两臂回 home 后等待确认重新规划（不使用 VLA）"
    # VLA 监测的每次请求：模型输出的全部字段完整打印；token 用量与请求文件只记在事件日志中
    if k == "vla_monitor_call":
        a = e.get("action") or {}
        p = a.get("params") if isinstance(a.get("params"), dict) else {}
        head = (f"VLA 监测 {e.get('channel')}（观测 seq {e.get('seq')}，用时 {e.get('seconds')} s，观测距今 {e.get('obs_age_s')} s"
                + (f"，历史 {e.get('history')} 轮" if e.get("channel") == "judge" else "") + "）")
        if e.get("channel") == "judge":
            return f"{head}：{a.get('action')}；理由：{a.get('reason')}" + (f"；params：{text(p)}" if p else "")
        fields = "，".join(f"{x} {v}" for x, v in p.items() if x not in ("evidence", "reason"))
        summary = list(dict.fromkeys(r for r in (p.get("reason"), a.get("reason")) if r))    # params 内外的 reason 不同时都打印
        return f"{head}：{fields}\n    依据：{p.get('evidence')}\n    概括：{' / '.join(summary) or None}"
    skip =("plan", "t", "event", "event_id", "trial_id", "layout_id", "condition", "state", "files", "item_id", "object_name")
    return f"{k}：{text({x: v for x, v in e.items() if x not in skip})}"


ev_f = None
srv_f = open(srv_path, encoding="utf-8", errors="replace") if os.path.exists(srv_path) else None
if srv_f:
    srv_f.seek(0, os.SEEK_END)
while True:
    if ev_f is None and os.path.exists(ev_path):
        ev_f = open(ev_path, encoding="utf-8")
    busy = False
    if ev_f:
        for line in iter(ev_f.readline, ""):
            busy = True
            try:
                e = json.loads(line)
                print(f"[{ts(e.get('t'))}] {fmt(e)}", flush=True)
            except Exception:  # noqa: BLE001  半行等：跳过
                pass
    if srv_f:
        for line in iter(srv_f.readline, ""):
            busy = True
            if "Created a socket" in line or not line.strip():
                continue
            parts = line.rstrip().split(" ", 2)
            msg = parts[2] if len(parts) == 3 else line.rstrip()
            print(f"  [rb {parts[1][:8] if len(parts) > 1 else ''}] {text(msg)}", flush=True)
    if not busy:
        time.sleep(0.3)
PY
# ---------- 实验二：VLA 先行 ----------
# 2026-12-04 用户要求：“关于 vla 模式，不用写 plan，直接调用 vla，vla 结束后，人工 yes 后，再写 plan 再计划”。
# 确认结果的三个选项（同日用户选定）：y 已放好 → 按登记表登记到目标格，再写 plan 执行其余物体；r 没有放好但继续 → 不登记，
# VLM 按图像处理；n 结束
check_vla_service() {    # VLA 在 rb_server 内执行（rb/vla_exec.py），需要 VLA 模型服务（vla/start_model.sh）
  local cfg="$ROOT/vla/vla_config.yml" port
  port="$(sed -n 's/^port:[[:space:]]*\([0-9]*\).*/\1/p' "$cfg")"
  [[ -n "$port" ]] || die "无法从 $cfg 读取 VLA 模型服务的端口"
  (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null \
    || die "VLA 模型服务（端口 ${port}）不可连接；请先运行 $ROOT/vla/start_model.sh（加载约 1~2 分钟）"
  echo "VLA 模型服务在线（端口 ${port}）"
}

# zenity 在无法连接显示时同样返回 1（与点击“否”相同）：先用 xset 确认显示可连接
have_display() { [[ -n "${DISPLAY:-}" ]] && command -v zenity >/dev/null && command -v xset >/dev/null && xset q >/dev/null 2>&1; }

ask_vla_result() {    # VLA 结束后的确认，设置 VLA_CHOICE 为 y / r / n：-y 不询问（auto）；有可连接的桌面显示时弹出窗口，否则在终端询问
  local msg="$1" out rc ans ans_norm
  if [[ "$YES" == 1 ]]; then VLA_CHOICE=auto; return 0; fi
  printf '\a'
  # 附加按钮被点击时 zenity 输出其文字、返回 1
  if have_display; then
    log "已在桌面（DISPLAY=${DISPLAY}）弹出确认窗口，等待点击"
    rc=0
    out="$(zenity --question --no-markup --title "VLA 已结束：确认结果" --text "$msg" --ok-label "y：已放好，登记并继续" \
      --extra-button "r：没有放好，继续" --cancel-label "n：结束" --width 600 2>/dev/null)" || rc=$?
    if [[ "$rc" == 0 ]]; then VLA_CHOICE=y
    elif [[ "$out" == r* ]]; then VLA_CHOICE=r
    else VLA_CHOICE=n; fi
    return 0
  fi
  if [[ ! -t 0 ]]; then log "没有可连接的桌面显示，标准输入也不是终端，无法确认：按 n 结束"; VLA_CHOICE=n; return 0; fi
  while read -r -t 0.1 -n 10000 _ 2>/dev/null; do :; done      # 清空 VLA 运行期间误按的按键
  if ! read -r -p "VLA 结果：y 已放好（登记并继续）/ r 没有放好、继续（不登记）/ n 结束 [y/r/N] " ans; then
    echo; VLA_CHOICE=n; return 0
  fi
  ans_norm="$("$PY" -c 'import sys, unicodedata; print(unicodedata.normalize("NFKC", sys.argv[1]).strip().lower())' "$ans")"
  case "$ans_norm" in
    y|yes|是) VLA_CHOICE=y ;;
    r) VLA_CHOICE=r ;;
    *) VLA_CHOICE=n ;;
  esac
}

ask_item_placed() {   # 选 y 之后逐项确认 VLA 报告未完成的任务（$1 为提示）：返回 0 为已放好（登记），其余（否、无法询问）为不登记
  local ans
  if have_display; then
    zenity --question --no-markup --title "VLA 报告未完成：逐项确认" --text "$1" --ok-label "已放好，登记" \
      --cancel-label "没有放好，不登记" --width 600 2>/dev/null
    return
  fi
  [[ -t 0 ]] || return 1
  if ! read -r -p "$1 [y/N] " ans; then echo; return 1; fi
  [[ "$("$PY" -c 'import sys, unicodedata; print(unicodedata.normalize("NFKC", sys.argv[1]).strip().lower())' "$ans")" =~ ^(y|yes|是)$ ]]
}

INITIAL_HEAD="$HEAD"
pair_stage() {
  "$PY" "$HERE/paired_layout.py" "$1" "$PAIR_DIR" "$RUN" "$INITIAL_HEAD" "$HEAD" "$VLA_IDS" "$VLA_PLACED" \
    "$INSTRUCTION" "${PAIR_OPTIONS[@]}"
}

if [[ "$PAIRED" == 1 ]]; then
  PAIR_OPTIONS=("$ALLOW_VLA" "$VLA_IDS" "$MODEL" "$AGENT_TIMEOUT" "$SPEED" "$MAX_SPEED" "$CALIB_WANT" "${VLA_MON_ARGS[@]}")
  if [[ -d "$PAIR_DIR" ]]; then
    VLA_IDS="$(pair_stage initial)" || die "配对布局不匹配，请核对设置和初始参考图"
  elif [[ "$ALLOW_VLA" == 1 ]]; then
    step "根据 Skill Card 和三路图像选择 VLA 任务"
    VLA_IDS="$("$PY" "$HERE/select_skills.py" "$INSTRUCTION" "$RUN" "$HEAD" "$LW" "$RW" \
      --allowed "$VLA_IDS" --model "$MODEL" --timeout "${AGENT_TIMEOUT:-300}")" || die "技能分配失败"
  fi
  if [[ "$PAIR_VLA" == 1 ]]; then
    pair_stage register || die "初始布局与技能登记失败"
  fi
  if [[ -z "$VLA_IDS" ]]; then ALLOW_VLA=0; fi
  log "当前布局的 VLA 技能：${VLA_IDS:-无，进入脚本规划}"
fi

if [[ "$ALLOW_VLA" == 1 ]]; then
  VDIR="$RUN/vla"
  # 与其后的 plan 执行同一 trial_id：7091 页面为一条记录（2026-12-05 之前为 ${TRIAL}_vla，单独一条记录）。
  # sail 带 --keep-record（结束时不结束记录）与 --execution-prefix vla（执行编号 vla_0001，与 plan 执行的 exec_0001 区分）
  VLA_TRIAL="$TRIAL"
  mkdir -p "$VDIR"
  step "VLA 先行：调用 ${VLA_IDS}（不写 plan；监测 ${V1_DESC}）"
  check_vla_service
  confirm_start "确认现场有人看护、急停可用，开始调用 VLA（${VLA_IDS}）？" "VLA 没有调用"
  if [[ "$PAIRED" == 1 ]]; then
    snap_three
    if scene_changed "$INITIAL_HEAD" "$HEAD" same; then die "技能选择期间场景变化，请复位再启动"; fi
    if [[ -d "$PAIR_DIR" ]]; then pair_stage initial >/dev/null || die "VLA 起始场景偏离参考图"; fi
  fi
  safety_check
  VLA_FIRST_ARGS=(--vla-first "$VLA_IDS")
  # -y 时只自动登记经过核对的任务：两臂回 home 后，对 VLA 报告完成而没有其他核对的任务按登记表的 text 做一次目标格核对
  [[ "$YES" == 1 || "$PAIRED" == 1 ]] && VLA_FIRST_ARGS+=(--vla-verify)
  log "开始调用 VLA：sail.py ${VLA_FIRST_ARGS[*]} --condition $CONDITION --execute；下面实时打印调度事件与 rb_server 日志（[rb] 前缀）"
  "$PY" -u "$RUN/.follow.py" "$VDIR/exec/$VLA_TRIAL.jsonl" "$SERVER_LOG" &
  FOLLOW_PID=$!
  set +e
  "$PY" "$HERE/sail.py" "${VLA_FIRST_ARGS[@]}" --instruction "$INSTRUCTION" "${SAIL_ARGS[@]}" "${VLA_MON_ARGS[@]}" --execute \
    --out "$VDIR/exec" --trial-id "$VLA_TRIAL" --keep-record --execution-prefix vla > "$VDIR/exec.json"
  RC=$?
  set -e
  TRIAL_RECORD_OPEN=1      # 7091 记录保持进行中：此后在 plan 执行开始之前退出时由 on_exit 结束
  sleep 1                  # 让实时打印读完最后几行
  kill "$FOLLOW_PID" 2>/dev/null || true
  wait "$FOLLOW_PID" 2>/dev/null || true
  log "VLA 先行结束（sail 退出码 ${RC}）"
  [[ "$RC" == 0 ]] || { cat "$VDIR/exec.json" >&2; die "VLA 先行出错（见上方输出与 $VDIR/exec.json）"; }
  # 第 1 行：1 = 安全停止（机械臂可能夹着物体）；第 2 行：1 = sail 已让两臂回 home；第 3、4 行：VLA 报告完成 / 执行了但未完成的任务 id；
  # 第 5 行：报告完成且经过核对的任务 id（-y 时登记）；其余为确认窗口的说明（各行的 id 以逗号分隔）
  VLA_SUMMARY="$("$PY" - "$VDIR/exec.json" "$CONDITION" "$VLA_IDS" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
if d.get("ok") is False:
    sys.exit("VLA 先行出错：" + str(d.get("error")))
items = d.get("vla_first") or []
print(1 if d.get("safety_stop") else 0)
print(1 if d.get("homed") else 0)
print(",".join(i["vla"] for i in items if i.get("ok")))
print(",".join(i["vla"] for i in items if i.get("attempted") and not i.get("ok")))
print(",".join(d.get("vla_verified") or []))
by_cn = {"agent": "Agent 监测判定完成", "mask": "原位置已没有该物体", "slot": "目标格内分割到该物体"}
for i in items:
    if not i.get("attempted"):
        state = "没有调用"
    elif i.get("ok"):
        by = by_cn.get(i.get("verified_by"))
        state = "VLA 报告完成" + (f"（核对：{by}）" if by else "")
    else:
        state = "VLA 报告未完成：" + str(i.get("error") or i.get("reason") or i.get("result") or "未知")
    print(f"{i['vla']}（{i['name']}）：{state}")
for e in d.get("rejected") or []:
    print("  VLA 被拒绝：" + str(e))
multi = len(sys.argv[3].split(",")) > 1
print(("\n两臂已回 home。" if d.get("homed") else "\n") + "整理好现场（铲子、掉落的物体等）后选择：\n"
      "  y：已放好，按登记表登记到目标格，再生成 plan 执行其余物体"
      + ("（VLA 报告完成的直接登记，报告未完成的逐项确认）" if multi else "") + "\n"
      f"  r：没有放好、仍继续：不登记，生成 plan 时由 VLM 按图像处理（条件 {sys.argv[2]}）\n"
      "  n：结束本次任务")
PY
)" || die "无法读取 VLA 先行的结果 $VDIR/exec.json"
  VLA_HOMED="$(sed -n 2p <<<"$VLA_SUMMARY")"
  VLA_OK_IDS="$(sed -n 3p <<<"$VLA_SUMMARY")"
  VLA_FAIL_IDS="$(sed -n 4p <<<"$VLA_SUMMARY")"
  VLA_VERIFIED="$(sed -n 5p <<<"$VLA_SUMMARY")"
  VLA_MSG="$(sed -n '6,$p' <<<"$VLA_SUMMARY")"
  if [[ "$(sed -n 1p <<<"$VLA_SUMMARY")" == 1 ]]; then
    echo "$VLA_MSG" | sed '/^$/,$d'
    die "VLA 急停或放下失败：机械臂可能夹着物体，两臂没有回 home；安全停止，不再生成 plan（产物目录：$RUN）"
  fi
  step "VLA 先行：确认结果"
  if [[ "$PAIRED" == 1 ]]; then
    echo "$VLA_MSG" | sed '/^$/,$d'
  else
    echo "$VLA_MSG"
  fi
  if [[ "$PAIRED" == 0 && "$YES" != 1 && -z "$PLAN_FILE" && "$VLA_HOMED" == 1 ]]; then
    # 两臂已由 sail 回 home：先拍摄，确认期间在后台生成 plan（假定选 y、登记 VLA 报告完成的任务）
    log "拍摄 VLA 之后的三路图像（两臂已回 home），确认期间在后台生成 plan"
    snap_three
    start_bg_plan "$VLA_OK_IDS"
  fi
  if [[ "$PAIRED" == 1 ]]; then
    VLA_CHOICE=auto
  else
    ask_vla_result "$VLA_MSG"
  fi
  case "$VLA_CHOICE" in
    y)
      VLA_PLACED="$VLA_OK_IDS"
      if [[ "$VLA_IDS" != *,* ]]; then
        VLA_PLACED="$(norm_ids "$VLA_OK_IDS,$VLA_FAIL_IDS")"   # 只调用一项 VLA：y 即确认该项已放好，不再询问（没有执行到的不登记）
      else
        for id in ${VLA_FAIL_IDS//,/ }; do
          if ask_item_placed "VLA 报告 ${id} 未完成。${id} 是否已在目标格内放好？（是：登记；否：不登记，由 VLM 按图像处理）"; then
            VLA_PLACED="${VLA_PLACED:+$VLA_PLACED,}$id"
          fi
        done
      fi
      log "y：按登记表登记 ${VLA_PLACED:-无}，再生成 plan" ;;
    r) VLA_PLACED=""; log "r：没有放好，继续（不登记，由 VLM 按图像处理）" ;;
    auto) VLA_PLACED="$VLA_VERIFIED"
          log "自动登记：只登记 VLA 报告完成且经过核对的任务：${VLA_PLACED:-无}（报告完成：${VLA_OK_IDS:-无}）" ;;
    *) VLA_PLACED="" ;;
  esac
  "$PY" -c 'import json, sys, time
ids = lambda x: [i for i in x.split(",") if i]
json.dump({"choice": sys.argv[1], "vla": ids(sys.argv[2]), "placed": ids(sys.argv[3]), "reported_ok": ids(sys.argv[4]),
           "reported_failed": ids(sys.argv[5]), "verified": ids(sys.argv[6]), "time": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(sys.argv[7], "w", encoding="utf-8"), ensure_ascii=False, indent=1)' \
    "$VLA_CHOICE" "$VLA_IDS" "$VLA_PLACED" "$VLA_OK_IDS" "$VLA_FAIL_IDS" "$VLA_VERIFIED" "$VDIR/decision.json" \
    || log "写入 $VDIR/decision.json 失败（不影响本次任务）"
  # 确认的结果写入 7091 记录（事件 vla_decision，内容同 decision.json）
  if [[ -f "$VDIR/decision.json" ]]; then
    "$PY" rbctl.py rec_note trial_id="\"$TRIAL\"" kind='"vla_decision"' data="$(cat "$VDIR/decision.json")" >/dev/null 2>&1 \
      || log "确认结果没有写入 7091 记录（不影响本次任务）"
  fi
  resolve_bg_plan
  if [[ "$VLA_CHOICE" == n ]]; then
    log "n：结束本次任务，没有生成 plan；产物目录：$RUN"
    TRIAL_RECORD_REASON="操作员选择 n：结束本次任务，没有生成 plan"
    exit 0
  fi
  if [[ "$BG_USE" != 1 ]]; then
    if [[ "$VLA_HOMED" == 1 ]]; then
      step "VLA 之后：重新拍摄三路图像（两臂已由 sail 回 home，不再回 home）"
      snap_three
    else
      step "VLA 之后：安全检查"
      safety_check
      step "VLA 之后：两臂回 home 后重新拍摄三路图像"
      home_and_snap
    fi
  fi
fi

gen_plan
check_plan

if [[ "$PLAN_ONLY" == 1 ]]; then
  echo; echo "--plan-only：未执行。plan：$PDIR/plan.json"
  exit 0
fi

step "6/6 执行（${COND_DESC}${VLA_CHOICE:+；VLA 先行之后，不使用 VLA}）"
safety_check
# 实验二：调用 VLA 之前已确认，VLA 结束后的 y / r 即确认继续，不再询问
if [[ "$ALLOW_VLA" != 1 || "$PAIRED" == 1 ]]; then confirm_start "确认现场有人看护、急停可用，开始执行？" "plan：$PDIR/plan.json"; fi
# 执行前重新拍摄：与第 3 步的头部图像（生成 plan 或核对复用 plan 时所用）比较，现场有明显变化（有人在摆放物体、物体被移动或新放上）时
# 用新图像重做第 4、5 步（复用 plan 时重新与该 plan 的头部图像比较）。2026-12-01 21:07 new_4090：拍 plan 图像时操作员的手还在摆放水瓶，
# 细长遥控器被纸巾包挡住而没有进入 plan，3.5 分钟后按旧 plan 执行。2026-12-04 起只比较红色桌布区域（scene_change.py --mode same）：
# 11:41 只有站在桌旁的人移动，原判据（全图、左右各 40 px 不计）判为有变化并重新生成了 plan
rescene() {
  [[ "$CONDITION" != "direct" ]] || return 0
  log "执行前重新拍摄，核对现场与第 3 步拍摄时是否一致"
  local snap2 h2 l2 r2
  snap2="$("$PY" rbctl.py snap)"
  read -r h2 l2 r2 < <(echo "$snap2" | "$PY" -c '
import json, sys
d = json.load(sys.stdin)
if not d.get("ok"):
    sys.exit("snap 失败：" + str(d.get("error")))
f = d["data"]["files"]
print(f["head"]["raw"], f["left_wrist"]["raw"], f["right_wrist"]["raw"])') || die "重新拍摄失败，暂停执行"
  if [[ "$PAIRED" == 1 && "${PAIR_VLA:-0}" == 0 && -d "$PAIR_DIR" ]]; then
    HEAD="$h2" pair_stage script || die "执行前布局偏离 Script 参考图"
  fi
  if scene_changed "$HEAD" "$h2" same; then
    [[ "$PAIRED" == 0 ]] || die "规划后物品位置变化，请复位并重新启动"
    log "现场与第 3 步拍摄时不同，用新图像重做第 4、5 步（原 plan 保存为 plan_before_rescene.json）"
    cp "$PDIR/plan.json" "$PDIR/plan_before_rescene.json"
    for f in request.json response.txt source.json; do      # 原 plan 的模型输入与输出、复用来源（重做时覆盖）
      if [[ -f "$PDIR/plan.$f" ]]; then cp "$PDIR/plan.$f" "$PDIR/plan_before_rescene.$f"; fi
    done
    HEAD="$h2"; LW="$l2"; RW="$r2"
    gen_plan
    check_plan
  else
    log "现场与第 3 步拍摄时一致"
  fi
}
rescene
if [[ "$PAIRED" == 1 ]]; then
  pair_stage freeze || die "本轮计划校验或记录失败"
fi
run_exec() {          # 第 6 步：执行本轮的 plan（$PDIR/plan.json，trial_id $CUR_TRIAL），实时打印并汇总；退出码记入 RC
TRIAL_RECORD_OPEN=0      # 实验二：7091 记录（VLA 先行开始的那条）由本次 sail 续写，并由它的 run_end 结束
log "开始执行：sail.py --condition $CONDITION --speed $SPEED --execute；下面实时打印调度事件与 rb_server 日志（[rb] 前缀）"
"$PY" -u "$RUN/.follow.py" "$PDIR/exec/$CUR_TRIAL.jsonl" "$SERVER_LOG" &
FOLLOW_PID=$!
set +e
"$PY" "$HERE/sail.py" --plan "$PDIR/plan.json" "${SAIL_ARGS[@]}" "${SAIL_VLA_ARGS[@]}" --execute \
  --out "$PDIR/exec" --trial-id "$CUR_TRIAL" > "$PDIR/exec.json"
RC=$?
set -e
sleep 1                  # 让实时打印读完最后几行
kill "$FOLLOW_PID" 2>/dev/null || true
wait "$FOLLOW_PID" 2>/dev/null || true
log "执行结束（sail 退出码 ${RC}）"
"$PY" - "$PDIR/exec.json" <<'PY' || true
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    sys.exit(f"无法读取执行结果：{exc}")
if d.get("ok") is False:
    sys.exit("执行出错：" + str(d.get("error")))
print("完成：", d.get("completed"))
print("剩余：", d.get("remaining"))
for f in d.get("failed") or []:
    if isinstance(f, dict):
        print(f"失败：{f.get('name')}（{f.get('arm')}）：{f.get('error')}")
    else:
        print("失败：", f)
if d.get("direct") is not None:          # 条件 direct：全程直控的结果
    dr = d["direct"]
    print("直控：", "完成" if dr.get("ok") else f"未完成（{dr.get('error') or ('Agent 放弃' if dr.get('gave_up') else '')}）",
          f"；共 {len(dr.get('steps') or [])} 步；用时 {dr.get('elapsed_s')} s，其中模型决策 {dr.get('decide_s')} s")
print("Script 恢复请求：", d.get("recovery_requests"), "；每件请求：", json.dumps(d.get("item_requests", d.get("agent_calls")), ensure_ascii=False),
      "；VLA 周期监测调用：", d.get("vla_monitor_calls"), "；VLA 结束判定调用：", d.get("vla_final_calls"))
if d.get("final_check") is not None:
    print("结束检查：", json.dumps(d["final_check"], ensure_ascii=False))
print("事件日志：", d.get("log"))
PY
}
run_exec

if [[ "$ALLOW_VLA" == 1 ]]; then        # 实验二：VLA 先行与其后 plan 执行的合计
  "$PY" - "$VDIR/exec.json" "$PDIR/exec.json" "$VLA_CHOICE" <<'PY' || true
import json, sys
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
vla = "；".join(f"{i['vla']} {'正常结束' if i.get('ok') else '未完成'}" for i in a.get("vla_first") or [])
print("VLA 监测请求：", a.get("vla_monitor_calls"), "；接管：", a.get("vla_monitor_takeovers"), "；Script 恢复请求：", b.get("recovery_requests"))
print(f"本次任务合计：VLA 先行 {vla}（确认 {sys.argv[3]}）；plan 执行完成 {b.get('completed')}，失败 {b.get('failed')}，剩余 {b.get('remaining')}")
PY
fi
if [[ "$PAIRED" == 1 && "$RC" == 0 ]]; then
  "$PY" "$HERE/trial_metrics.py" --record "$RUN" || die "收纳已执行，指标生成失败。请保留本次目录，勿重复下发动作"
fi
echo "产物目录：$RUN"
exit "$RC"
