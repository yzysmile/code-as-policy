#!/usr/bin/env bash
# 在机械臂上位机上后台启动 rb_server（启动时只连接并使能机械臂，不移动）。额外参数透传给 rb_server.py。
# 按主机名取缺省的 Python 与 robot_utils（环境变量 PY、RU 可覆盖）：
#   rb（roban-Precision-3680）  ~/nero_calib/.venv，robot_utils ~/yp_ws/src/robot_utils，其余参数用 rb_server.py 的缺省值
#   new_4090（ubun）           conda 环境 nero，robot_utils ~/yp_ws/src/robot_utils（另加 thrid_party/pyAgxArm）；未给出时补上
#                               --config nero_dual_4090_2.yaml（相机序列号与本机一致）、
#                               --calib ../calib/calibration_robot_calib_20261201_1420.yaml（robot_calib 统一标定，含标定后运动学；
#                               同名 .contact.json 记录两臂接触桌面的实测平面，随标定自动加载）、
#                               --tcp tcp_override_robot_calib_new4090.json（该标定不含 TCP，由此文件给出）、
#                               --gripper-masks gripper_masks/new_4090（本机拍摄的夹爪掩码；rb 的掩码与本机夹爪位置相差数十 px）。
#                               旧格式标定 ../calib/calibration.json（mhy_recalib_2026-11-24）与本机实际位置不符（左臂头部→腕部
#                               配准偏移超出 100 px 搜索范围，2026-11-27 下午抓取持续偏差），仅在显式传入
#                               --calib ../calib/calibration.json --tcp tcp_override_new4090.json 时使用
set -e
cd "$(dirname "$0")"
RU=${RU:-$HOME/yp_ws/src/robot_utils}
EXTRA=()
if [ "$(hostname)" = "ubun" ]; then
  PY=${PY:-$HOME/miniconda3/envs/nero/bin/python}
  export PYTHONPATH=$RU/src:$RU/thrid_party/pyAgxArm
  case " $* " in *" --config "*) ;; *) EXTRA+=(--config "$RU/configs/nero_dual_4090_2.yaml") ;; esac
  case " $* " in *" --calib "*) ;; *) EXTRA+=(--calib "$PWD/../calib/calibration_robot_calib_20261201_1420.yaml") ;; esac
  case " $* " in *" --tcp "*) ;; *) EXTRA+=(--tcp "$PWD/tcp_override_robot_calib_new4090.json") ;; esac
  case " $* " in *" --gripper-masks "*) ;; *) EXTRA+=(--gripper-masks "$PWD/gripper_masks/new_4090") ;; esac
else
  PY=${PY:-$HOME/nero_calib/.venv/bin/python}
  export PYTHONPATH=$RU/src
fi
if [ -S /tmp/llm_grasp.sock ] && $PY rbctl.py ping >/dev/null 2>&1; then
  echo "rb_server 已在运行"
  exit 0
fi
mkdir -p ../logs
nohup "$PY" rb_server.py "${EXTRA[@]}" "$@" > ../logs/server_stdout.log 2>&1 &
echo "已启动 rb_server，pid $!；输出 ../logs/server_stdout.log"
