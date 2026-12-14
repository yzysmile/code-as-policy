"""SAIL 20261212：a 首次失败立即决策后可内部恢复一次，b 首轮结束后逐件决策，c 内部恢复结束后立即决策。三组均做一次 final_check。
default 仅脚本，direct 全程直控。正式配对实验从 run_task.sh 启动。

调度器通过 rb_server 的 Unix socket 工作，不把模型请求放入机器人常驻服务。默认只规划；只有显式
--execute 才下发运动。message_mode=typed 是论文与默认配置；untyped 仅供另行开展的真机消融，没有离线回放入口。

    python sail/sail.py --plan plan.json --condition default --execute
    python sail/sail.py --plan plan.json --condition a --model <视觉模型> --execute
    python sail/sail.py --plan plan.json --condition b --model <视觉模型> --execute
    python sail/sail.py --plan plan.json --condition c --model <视觉模型> --execute

API key 只从配置 api_key_env 指定的环境变量读取；模型与网关取自 sail/agent_config.json，命令行参数优先。
每次运行的事件写入输出目录的 JSONL；每次 Code 执行的完整 plan 与 result（含 timing）分别保存到
plans/ 与 results/。trial_id、layout_id、event_id 和物体名用于关联这些产物。
失败类型以 rb/signals.py 为准：执行器的失败（含执行前被拒绝的 <stage>_rejected）由 rb_server 在 do 的返回值 failed[] 中给出，
调度器原样使用；调度器自身只产生 Agent 一侧的失败类型（AGENT_FAILURE_TYPES）。
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

# rb/ 的模块（rbctl、task_plan、signals、dest_model）按平铺模块导入（rb/ 不是包，rb 内部也这样互相导入）。sail/ 与 rb/ 同级：
# 把 rb/ 加入 sys.path（排在 sail/ 之后、site-packages 之前），使本目录的脚本可从任意工作目录运行，且不复制、不改动 rb/ 的代码。
SAIL_DIR = Path(__file__).resolve().parent
RB_DIR = SAIL_DIR.parent / "rb"
for _p in (str(RB_DIR), str(SAIL_DIR)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import dest_model  # noqa: E402
import generate_plan as gp  # noqa: E402
import rbctl  # noqa: E402
import signals  # noqa: E402
import task_plan as tp  # noqa: E402
import trial_metrics  # noqa: E402
from vla_monitor import VlaAgentMonitor  # noqa: E402

# 实验条件（2026-12-04 用户按实验文档重新定义；此前 2026-12-03 的编号：a = 现 default、c = 现 a、d = 现 c，b 不变）。
# 事件日志与 summary.json 的 condition_scheme 标明所用编号；此前的记录没有该字段，按 2026-12-03 的编号解读，不改写
LEGACY_SCHEME = "20261204"
LEGACY_CONDITIONS = ("default", "a", "b", "c", "d")
NO_AGENT, LEGACY_DIRECT, LEGACY_IMMEDIATE, LEGACY_SAILOR, LEGACY_ONCE = LEGACY_CONDITIONS
MESSAGE_MODES = ("typed", "untyped")
AGENT_SCOPES = ("batch", "item")
LEGACY_MODES = {NO_AGENT: "internal", LEGACY_IMMEDIATE: "immediate", LEGACY_SAILOR: "internal", LEGACY_ONCE: "once"}

CONDITION_SCHEME = "20261212"
CONDITIONS = ("default", "direct", "a", "b", "c")
_, DIRECT, IMMEDIATE, SAILOR, ONCE = CONDITIONS
RECOVERY_MODE = {NO_AGENT: "internal", IMMEDIATE: "abc_first", SAILOR: "abc_once", ONCE: "abc_once"}

# 逐件交给 Agent 的条件（_recover）。条件 d（2026-12-04 用户定义）：在 b 的基础上打开执行器内部恢复，但每件只当场恢复一次
# （rb do 的 recovery_mode=once：没有夹到 / 脱落、搬运被拒已放回时原臂重试，规划不通过且另一条臂可达时换臂；不排到队尾、不延后重排），
# 恢复后再失败（trigger internal_recovery_once_failed）或没有可用的恢复（first_typed_failure）即停下，交给 Agent 一次
LEGACY_PER_ITEM = (LEGACY_IMMEDIATE, LEGACY_SAILOR, LEGACY_ONCE)
# Agent 的恢复动作（replan / change_slot / move_blocker 等）引起的执行：执行器不做内部重试、换臂与抓取方式切换，第一次失败即返回，
# 每次 Agent 调用只对应一次实际尝试（每件至多 max_calls_per_item 次）。此前按条件取 internal：2026-12-01 21:12 new_4090，Agent 两次
# 介入的大遥控器各自又被执行器内部重试 / 换臂，桌面上共尝试 5 次，现场看是“无限重试”
AGENT_RECOVERY_MODE = "immediate"
# 条件 c 的整体重新规划（--agent-scope batch，_recover_all，2026-12-01 用户定义；2026-12-04 起不是缺省）：整个任务只介入
# BATCH_INTERVENTIONS 次。时机是初次执行（内部恢复开启）把桌面上的物体都处理完、仍有物体没有放入时；Agent 依据全部物体的状态与失败原因
# 整体重新规划剩余物体，按新计划以 BATCH_RECOVERY_MODE 再执行一次（每件只再抓一次，不重试、不换臂），再失败即为任务失败。
# 2026-12-01 之前逐件介入、每件 2 次决策，选择直控时每一步又是一次模型调用（22:06~22:10 new_4090：眼镜盒 2 次决策 + 6 步直控，22:10 人工中止）
BATCH_INTERVENTIONS = 1
# 条件 b 与 c 的逐件介入（2026-12-04 用户定义）：b 某件物体第一次失败即停下（recovery_mode immediate）；c 首轮执行（内部恢复开启）返回后
# 逐件处理终止失败。两者都交给 Agent 决策一次，按其动作再执行一次（AGENT_RECOVERY_MODE），再失败即该件失败，其余物体照常继续。
# 两者的消息、动作表（不含直控：直控每一步都是一次模型调用）与调用预算相同，只差调用 Agent 的时机。此前 c（当时编号 d）每件 2 次、含直控。
# 条件 d 同样逐件介入（见 PER_ITEM_CONDITIONS），只有 code_policy.recovery 的说明按其恢复方式改写（CODE_RECOVERY_ONCE）
CALLS_PER_ITEM = 1
BATCH_RECOVERY_MODE = "single"
BATCH_ACTION_MENU = {
    "replan_all": {"tasks": ("剩余物体的新任务列表（按执行顺序；每项含 pick，可改 place_in、slot、slots、upright）；没有列出的剩余物体按原任务再执行。"
                             "继续交给 VLA 的物体须写 vla（技能 id），不写 vla 即改由程序抓取"),
                   "objects": ("可选：物体感知与抓取提示的修改列表（每项含 name，其余字段见 action_fields.replan.object）。也可改不搬运的物体"
                               "（容器、障碍物）的 point / text：失败原因点名它们时（例如“<托盘>：位姿不可信，不登记”）按本次头部图像改正"),
                   "skip": "可选：不再尝试的剩余物体名列表（确认无法放入时）"},
    "give_up": {"reason": "放弃原因（剩余物体都不再尝试）"},
}
# 条件 d 的结束检查（_final_check，2026-12-04 用户定义：“做总体的检测，看是否有东西没放成功，有的话看情况如果可以再试一次，如果是之前
# 就重试过还是没成功的就不重试，主要是找寻遗漏项兜底”）：逐件恢复结束后调用 Agent 一次（不占每件一次的预算），逐件判定任务物体是否已在
# 目标容器内；此前没有调用过 Agent 恢复的物体（retry_allowed）判为不在时可再试一次，以 FINAL_RETRY_MODE 执行（每件实际抓取一次、失败
# 不中止其余物体）。completed / failed 只按执行器的结果：Agent 的判定只记录（summary 的 final_check），执行器判为已放入的物体再试失败仍记完成
FINAL_CHECK_CONDITIONS = (LEGACY_ONCE,)
FINAL_RETRY_MODE = "single"
FINAL_ACTION_MENU = {
    "final_check": {
        "verdicts": ("全部任务物体（tasks 的 pick）各一项 {name, placed, why}：placed 为 true（在目标容器内）/ false（不在，例如仍在桌面上、"
                     "掉在容器外）/ null（图像中看不清）；why 写图像中的依据"),
        "retry": ("可选：再试一次的物体的任务列表（每项含 pick，可改 place_in、slot、slots、upright）；只能是 retry_allowed 中、placed 判为 false "
                  "的物体；物体已不在登记的位置时，同时在 objects 中给出它在当前头部图像上的 point"),
        "objects": "可选：物体感知与抓取提示的修改列表（每项含 name，其余字段见 action_fields.replan.object）",
        "unlisted": "可选：桌面上按指令应收纳、但不在 objects 中的物体，每项 {text: 外观描述, point: [x, y]}；只记录，不执行",
    },
}
# VLA 周期监测（V1）的缺省：每次请求附带的此前监测轮数、发送图像的长边像素、方舟图像精细度（见 vla_monitor.py 的模块说明）。
# 8 轮在 Δv=5 s 时覆盖约 40 s；方舟 low 模式单图约 180 tokens（high 约 740），与发送尺寸无关，640 px 只为减少重复上传的请求体
VLA_MONITOR_HISTORY = 8
VLA_MONITOR_IMAGE_SIDE = 640
VLA_MONITOR_DETAIL = "low"
# 同时在途的监测请求上限与监测请求的思考强度（方舟 reasoning_effort；None 为模型缺省）。2026-12-03 离线回放 4 次实机运行（实时节奏、
# 各 2 遍）：串行请求在关键一帧思考 15~47 s 期间没有任何判定；允许 3 个请求同时在途后，18:31 铲取失败（约 25 s 出现）的 stop 由
# 61.9 s 提前到 32~38 s，18:12 铲取成功的运行没有误停止；low 与缺省思考强度的判定一致，low 的单次请求多为 2~5 s
VLA_MONITOR_MAX_INFLIGHT = 3
VLA_MONITOR_REASONING_EFFORT = "low"
# 感知请求（单帧、关闭思考、程序判定，每 Δv 一次）与带历史的思考判定请求（每 VLA_MONITOR_JUDGE_INTERVAL_S 一次，兜底规则之外的偏离）
# 同时进行（2026-12-03 用户同意；离线回放的依据见 vla_monitor.py 的模块说明）。上面两项只用于判定请求
VLA_MONITOR_PERCEIVE = True
VLA_MONITOR_JUDGE_INTERVAL_S = 15.0
REASONING_EFFORTS = ("minimal", "low", "medium", "high")
HOLDING_FORCE_N = 0.8              # 回 home 前（_home_if_free）夹持力不低于该值的臂视为夹着物体，不回 home（同 pickplace.GRASP_FORCE_MIN）
# 能否两指整体夹住（与执行器 poses.soft_fits 相同）：水平占地的短边 + 两侧各 OPEN_MARGIN 不超过夹爪最大张开
GRIP_MAX_OPEN_CM = 10.0
GRIP_OPEN_MARGIN_CM = 1.5          # poses.OPEN_MARGIN
# 这些失败与夹持方式有关，Agent 改为捏取（grasp = pinch）可能有效；其余失败（放置 / 搬运规划等）对整体夹得住的物体改捏取时，
# 去掉捏取（_dispatch）。2026-12-02 10:59：纸巾包（13.9 × 6.4 cm，整体夹得住）因放置规划失败，Agent 把长边 13.9 cm 当成宽、
# 按“宽于夹爪改为捏取”改为捏取 4 cm，只捏住塑料膜，搬运中滑脱，放入后核对才发现
PINCH_FAILURES = ("missed_grasp", "gripper_width_overflow", "placement_unverified")
CAMERAS = ("head", "left_wrist", "right_wrist")
# 调度器自身产生的失败类型（Agent 一侧，不是执行器的失败）：不得与 rb/signals.py 的 FAILURE_TYPES 重名
AGENT_FAILURE_TYPES = ("agent_action_invalid", "direct_control_incomplete")
AGENT_SEMANTIC_INCOMPLETE = "agent_semantic_incomplete"     # VLA 结束后 Agent 没有判定技能完成（该失败的 trigger）
AGENT_MONITOR_STOP = "agent_monitor_stop"                   # VLA 运行中 Agent 监测判定偏离并停止 VLA（该失败的 trigger）
VLA_DISABLED = "vla_disabled"     # 本次实验已有 VLA 任务失败，其后的 VLA 任务不再调用（该失败的 trigger，见 _run_phased）

ACTION_MENU = {
    "replan": {"task": "可选：place_in、slot、slots、upright、vla 的修改", "object": "可选：物体感知与抓取提示的修改",
               "other_objects": "可选：不搬运的物体（容器、障碍物）的 point / text 修改列表，每项含 name"},
    "change_slot": {"place_in": "可选的新容器", "slot": "可选的新格号"},
    "move_blocker": {"blocker": "阻挡物体名", "place_in": "阻挡物的目标容器", "slot": "可选格号"},
    "operation_skill": {"skill": "rb/vla_tasks.json 中登记的技能 id", "place_in": "可选目标容器"},
    "direct_control": {"goal": "直控目标", "max_steps": "可选步数上限", "time_budget_s": "可选时间上限"},
    "give_up": {"reason": "放弃原因"},
}
# replan.other_objects 允许的字段：只改找到该物体所用的 point 与 text（高度等改动会改变路径检查，不由恢复动作改写不搬运的物体）
OTHER_OBJECT_KEYS = {"name", "point", "text"}
# replan 的 task / object 允许的字段（与 task_plan 一致），随 action_menu 一并发给 Agent
ACTION_FIELDS = {"replan.task": sorted(tp.TASK_KEYS), "replan.object": sorted(tp.OBJECT_KEYS),
                 "replan.other_objects": sorted(OTHER_OBJECT_KEYS)}
# 各字段的取值与含义（随 action_fields 发给 Agent）：2026-11-30 Agent 把 grasp 当作抓取方向写了 "top"，被判为无效动作
FIELD_GUIDE = {
    "replan.task": {
        "place_in": "目标容器的 name（须是已登记的物体）",
        "slot": ("带模型托盘的格号（整数，见 containers 的 slots[].id；occupied_by 不为 null 的格已有物体，不能选），不写由程序分配。slot 只是建议：物体按实测尺寸放得进该格、且规划通过时"
                 "优先采用，否则程序改用其他空格（纸巾包放不进 1 号格时仍回到 5 号格）；要限定格位用 slots。失败原因是搬运 / 释放姿态不可达时，"
                 "改 slot 通常无效，应改 approach 或抓取提示"),
        "slots": "只允许放进这些格（格号列表，硬约束）；tray7 的遥控器、眼镜盒已由程序限定为 [1, 2, 3, 4]，不能改放 5、6、7 号格",
        "upright": "true：必须立起放入（立起只指把平躺的扁长物体转成长边竖直；本来就立着的瓶子、罐子不写，写了判为无效动作；纸巾包侧放不算立起），false：不得立起（硬约束）；tray7 的遥控器、眼镜盒已由程序限定为立起，纸巾包限定为不得立起，"
                   "与托盘放置规则相反的改写判为无效动作",
        "vla": "VLA 技能 id（见 skill_cards.vla）；实验一（不使用 VLA）时不要写",
        "place_on / place_at": "格式已定义、执行未实现，不要使用",
    },
    "replan.object": {
        "point": ("本次头部图像（1000×1000）上的 0–1000 坐标 [x, y]，须落在物体表面上。只在按本次图像重新定位后给出，"
                  "不照抄 current_object.point 或失败说明中的坐标；不改位置时省略。point 只用于找到物体：抓取点由程序按分割出的整件物体确定，"
                  "把 point 移到物体的某一端不会改变抓取位置；失败原因是两条臂都不可达（工作空间之外、没有逆解）时改 point 无效"),
        "text": ("英文名词短语或短语列表（分割提示）。托盘的格用途按物体 name 与 text 中的关键词（remote、eyeglass / glasses、tissue、"
                 "bottle 等）套用；眼镜盒的 text 用颜色加 case（例如 \"light blue case\"），含 glasses 的短语几乎分割不到"),
        "height_cm": ("[下限, 上限] 厘米：当前摆放姿态下从桌面到最高点的高度（平放、侧放、立起各不相同）。下限被程序当作物体的最小厚度"
                      "（判断指尖能否夹住侧面），矮物体写真实厚度、不压低；上限决定抓取高度。纸巾包侧放（13 × 5 cm 的面贴桌面）高约 9.5 cm，"
                      "写 [9, 10]；不要为了通过放置检查而改写与图像不符的高度"),
        "approach": f"抓取方向：{' / '.join(tp.APPROACHES)}（auto 由程序选择；top 顶部下抓；side 侧向抓取）。"
                    "side 是两指水平夹住物体：物体在开合方向上的整件水平投影须不超过 9.6 cm（夹爪张开 10 cm），只适合直立的瓶、罐、杯；"
                    "平放的扁长物体（遥控器、眼镜盒，长 14~20 cm）不要写 side，超宽时程序以 gripper_width_overflow 失败、不回退到 top。"
                    "程序的回退只有两种：top 的搬运规划不通过时改试 side，side 的跟踪不可信时改试 top",
        "grasp": (f"{' / '.join(tp.GRASPS)}：pinch 只用于捏取表面一层（塑料膜、布料），不是抓取方向。current_object.gripper_fit.fits_whole "
                  "为 true（短边放得进夹爪）时只在夹持失败（没夹到、夹爪宽度不够）后才考虑 pinch；放置、搬运规划失败时改 pinch 会被程序去掉。"
                  "rim 用于口朝上、口径超过约 9 cm 的开口圆形容器（碗、宽口杯）：夹住沿口（一指在内、一指在外），不按整体宽度夹持；"
                  "这类容器因夹爪宽度不够（gripper_width_overflow）失败时改 rim，不改 pinch（捏取落在容器中心，夹不到东西）"),
        "grasp_part": ("抓取部位的英文名词或列表，例如 [\"handle\", \"grip\"]。只用于平放的、粗细不均的物体（螺丝刀、锤子的柄）；直立的瓶、罐、杯不要写"
                       "（例如 \"cap\"）：部位的位置由头部图像投影得到，直立物体顶部的部位会被定位到物体后方约 10 cm 处"
                       "（2026-12-01 水瓶写 cap 后三次抓到瓶子的左前方）"),
        "force_n": f"夹持力 N，{tp.FORCE_RANGE_N[0]:g}~{tp.FORCE_RANGE_N[1]:g}",
        "soft": ("true：两指夹持时整体明显变形的物体（纸巾包、毛绒玩具、布料）；外表包布或绒面的硬壳（眼镜盒）不是。"
                 "soft 物体不改用侧抓，宽于夹爪（水平占地的短边加两侧余量超过夹爪最大张开，见 current_object.gripper_fit；长边不算）时"
                 "程序自动改为捏取"),
        "round": "true：俯视轮廓为圆形（直立的瓶、罐、杯，球）",
        "pinch_width_cm / pinch_depth_cm": "仅 grasp = pinch 时：张开宽度、压入深度（厘米）",
    },
    "replan.other_objects": {
        "name": "other_objects 中的物体名（不在 tasks 中搬运的物体：容器、障碍物）；当前物体用 replan.object",
        "point": ("本次头部图像（1000×1000）上的 0–1000 坐标 [x, y]，须落在该物体可见的表面上（不取边缘、阴影或相邻的桌面）。"
                  "失败原因点名的是这类物体时使用，例如“<托盘>：位姿不可信，不登记”（托盘的 point 落在桌面上，分到的是桌布）、"
                  "“<物体>：头部图像 … 的 point … 处没有分割到物体”。修改对之后的各件物体都有效"),
        "text": "英文名词短语或短语列表（分割提示），point 正确而仍分割不到时补充",
    },
}
# 直控工具报错中出现这些字样时视为安全停止，立即终止（不作为反馈继续）
SAFETY_WORDS = ("急停", "EmergencyStopped", "emergency")
DIRECT_FEEDBACK_STEPS = 6       # 直控每一步向 Agent 反馈的最近步数
# 单次 Agent 请求的读超时 s（OpenAIAgent、--agent-timeout 的缺省）。思考模式下的响应时长：2026-12-02 11:18 同一模型生成 plan 93.5 s，
# 全程直控的第一步（依据标定与 URDF 自行推算位置）更长；原 60 s 使 11:56 的直控运行在 3 次请求（3 × 60 s）都读超时后以 Agent 不可用结束，0 步运动
AGENT_TIMEOUT_S = 300.0
# 恢复动作 direct_control 的缺省时间预算 s（2026-12-04 起 b、c 的动作表都不含直控）。条件 a（全程直控）缺省不限时（2026-12-02 用户要求，
# 用于测量直控完成任务实际需要的时间）：14:07 的直控运行在 900 s 内只走了 7 步（模型决策 935 s，单步 14~322 s），左臂停在纸巾上方未下降
DIRECT_TIME_BUDGET_S = 900.0

# 条件 a（全程直控）的工具说明：Agent 独立完成，只依据图像、关节角、夹爪状态与参考文件（标定文件、URDF、碰撞模型、TCP 偏移）自行计算，
# 通过 robot_utils 的机械臂接口直接控制（2026-12-02 起）：位姿为法兰位姿 [x, y, z, roll, pitch, yaw]、关节角；同时保留以 TCP 为对象的
# move_tcp（psi / tilt 定姿态）/ move_rel / gripper（原有工具，用户 2026-12-02 要求一并提供）。不提供程序算好的 TCP 位姿、
# 物体位置或任何抓取代码，也不告知执行指令的服务与仓库名（见 scrub_for_agent）。
# 逆解、限位、桌面与避障由 robot_utils 完成；速度、工作空间、TCP 高度、单次位移的限制在控制器侧，Agent 只在违反时收到报错。
# 不提供 get_images：每一步的请求本来就附带动作完成后重新拍摄的三路图像，14:07 的直控运行有 2 / 7 步用于重复取图
DIRECT_CARD_C = {
    "goal": "独立完成用户指令中的抓取与放置：自行从图像与标定计算物体位置，决定抓取位姿与动作顺序",
    "interface": ("你通过 tools 直接控制双臂：plan_p / plan_l / move_p / move_l / move_j / set_gripper 是 robot_utils 的机械臂接口"
                  "（法兰位姿、关节角）；move_tcp / move_rel / gripper 直接以 TCP 为对象。除此之外没有现成的感知、抓取或规划程序可用，"
                  "也看不到任何其他代码"),
    "frames": ("两条臂各有自己的基座坐标系（单位 m）；两臂基座之间的变换 T_leftbase_rightbase、各相机的内参与外参"
               "（头部相机到基座、腕部相机到 link7 的手眼）、桌面平面等见 reference_files 中的标定文件；URDF 给出运动学（各关节轴、"
               "连杆变换）；collision_model 给出 robot_utils 的碰撞模型（世界系 = 左臂基座系）；TCP 为两指指尖中点，相对 link7 的偏移见 "
               "tcp_link7。接口的位姿是法兰（link7）位姿 [x,y,z,roll,pitch,yaw]，在该臂自身基座系下，单位 m / rad，姿态为固定轴 X→Y→Z "
               "旋转（R = Rz·Ry·Rx）；要让 TCP 到某点，须自行换算成法兰位姿。图像像素坐标 u 向右、v 向下，原点在左上角，尺寸见 images"),
    "observation": ("每一步的请求都附带三路相机的当前图像（上一步动作完成后拍摄）与两臂关节角、夹爪状态，不需要专门获取图像；"
                    "recent_steps 为最近几步的动作、理由与工具结果；notes 为你此前写下的记录；time 为本次直控已用时间 elapsed_s 与"
                    "剩余时间 remaining_s（null 表示不限时）；remaining_steps 为剩余步数"),
    "tools": {
        "plan_p": {"arm": "left/right", "pose": "法兰位姿 [x,y,z,roll,pitch,yaw]",
                   "说明": "只求解不运动：逆解并检查关节限位、桌面、避障；通过时返回目标关节角 joints，不通过时报错"},
        "plan_l": {"arm": "left/right", "pose": "法兰位姿 [x,y,z,roll,pitch,yaw]",
                   "说明": "只规划不运动：TCP 沿直线到 pose 的整条路径逐点检查；通过时返回路径点数 waypoints 与终点关节角 end_joints"},
        "move_p": {"arm": "left/right", "pose": "法兰位姿 [x,y,z,roll,pitch,yaw]", "gripper": "可选：同时设置夹爪开合度 0~1",
                   "speed": "可选：速度比例，缺省 0.1，不超过 robot_params.max_speed",
                   "说明": "末端位姿运动：逆解后关节空间运动到目标构型（途中不保证 TCP 走直线）"},
        "move_l": {"arm": "left/right", "pose": "法兰位姿 [x,y,z,roll,pitch,yaw]", "gripper": "可选", "speed": "可选",
                   "说明": "TCP 沿直线运动到 pose（姿态按球面插值）；整条路径在下发前检查"},
        "move_j": {"arm": "left/right", "joints": "7 个关节角 rad，或再加夹爪开合度共 8 个", "speed": "可选",
                   "说明": "关节空间运动"},
        "set_gripper": {"arm": "left/right", "openness": "开合度 0~1（0 闭合，1 张开 gripper_max_width_m）；夹持时略大于 0，不要设为 0"},
        "move_tcp": {"arm": "left/right", "p": "TCP 目标位置 [x,y,z]，该臂基座坐标系，m",
                     "psi": "手指开合方向在水平面内与该臂基座 x 轴的夹角 rad",
                     "tilt": "可选：接近方向相对竖直向下（−桌面法向）的倾角 rad，缺省 0", "gripper": "可选：同时设置夹爪开合度 0~1",
                     "speed": "可选：速度比例",
                     "说明": "TCP 移到 p，姿态由 psi 与 tilt 确定，不必自行换算法兰位姿"},
        "move_rel": {"arm": "left/right", "d": "保持姿态，TCP 在该臂基座坐标系中平移 [dx,dy,dz] m", "speed": "可选：速度比例"},
        "gripper": {"arm": "left/right", "open": "开合度 0~1（1 为张开约 10 cm）", "width_m": "或目标宽度 m，二选一；夹持时略小于物体宽度，不要设为 0"},
        "done": {"reason": "目标已达成"},
        "give_up": {"reason": "无法继续"},
    },
    "constraints": ("robot_utils 在下发前检查关节限位、桌面、与另一臂和固定障碍物（立柱、相机外壳，见 collision_model）的安全距离；"
                    "控制器另限制速度、工作空间、TCP 高度（不超过 0.5 m）与单次运动的 TCP 位移；违反时该步报错并反馈给你。"
                    "桌面上的物体不在碰撞模型中，需自行避开"),
}
# 条件 a（全程直控）的 Agent 动作 → 控制器指令（Agent 看不到指令名）；带运动的动作按 execute 下发
DIRECT_C_COMMANDS = {"plan_p": "ru_plan_p", "plan_l": "ru_plan_l", "move_p": "ru_move_p", "move_l": "ru_move_l", "move_j": "ru_move_j", "set_gripper": "ru_set_gripper", "move_tcp": "move_tcp", "move_rel": "move_rel",
                     "gripper": "gripper"}
DIRECT_C_MOTIONS = ("move_p", "move_l", "move_j", "set_gripper", "move_tcp", "move_rel", "gripper")
# 条件 a 的工具结果只回传这些字段（不回传程序算出的位姿）；joints / end_joints 是 robot_utils 逆解与路径规划的输出
DIRECT_C_RESULT_KEYS = ("executed", "target_open", "target_width_m", "open_after", "width_after_m", "joints", "waypoints",
                        "end_joints", "error")
# 给 Agent 的碰撞模型说明（robot_utils 的 collision 模块）；模型本身的数值（右臂基座位姿、立柱 / 相机外壳盒子、安全距离）由 ru_info 给出
COLLISION_NOTE = (
    "robot_utils 的碰撞模型：世界系 = 左臂基座系；right_base 为右臂基座在世界系中的位姿；obstacles 为固定盒子（立柱、增高垫、相机外壳），"
    "box = 三边长 m，xyz / rpy 为盒子中心的位姿。检查对象：本臂 joint1~joint7 的碰撞凸包加 tool_attachments（固定在 link7 上的附加几何，如"
    "腕部相机支架）；与另一臂的距离不小于 arm_margin，与固定障碍物和另一臂底座的距离不小于 obstacle_margin（直线运动用 "
    "line_obstacle_margin）；桌面按标定的桌面平面检查；不检查同一臂的自碰撞，桌面上的物体与夹持的物体不在模型中。move_j 的路径按 "
    "trajectory（per_joint：各关节各自以速度上限运动，变化小的关节先到位先停）采样检查。")
_LEAK = re.compile(r"rb_server|llm_grasp|rbctl|\bcmd_\w+(?:\(\))?", re.IGNORECASE)


def scrub_for_agent(text, action: str | None = None) -> str:
    """条件 a（全程直控）交给 Agent 的报错文字：去掉执行指令的服务名、仓库名与内部指令名（Agent 只知道 robot_utils 的接口）。
    cmd_xxx（缺参数 / 多参数时的 Python 报错带函数名）换成动作名，其余换成“控制器”。"""
    return _LEAK.sub(lambda m: (action or "该动作") if m.group(0).lower().startswith("cmd_") else "控制器", str(text))


CODE_CARD = {
    "goal": "把已登记物体放入开口容器或带格位的收纳盒",
    "inputs": "物体像素点、英文分割提示、高度先验、抓取提示、容器与格位",
    "slot_assignment": "按尺寸与容器模型的格用途为全部物体统一分配空格；细长物体平放放不进任何空格时自动立起（长边竖直）放入（捏取的除外）",
    "non_capabilities": ["任意 place_at/place_on", "通用推动", "搬动容器", "从格中取出物体"],
    "recovery": "internal 模式自动换臂、顶/侧抓切换、重试和重排序；终止失败交给 Agent",
}
# 条件 d 的 code_policy.recovery（_skill_cards 按条件替换；b、c 仍用 CODE_CARD 的原文）
CODE_RECOVERY_ONCE = ("once 模式：某件物体第一次失败后当场恢复一次——没有夹到 / 脱落、搬运被拒已放回时原臂重试，规划不通过且另一条臂可达时"
                      "换臂重试；不排到队尾、不重排序。一次尝试之内的回 home 再规划、顶/侧抓切换照常。恢复后再失败"
                      "（trigger internal_recovery_once_failed）或没有可用的恢复（first_typed_failure）即交给 Agent")
DIRECT_CARD = {
    "goal": "用受限运动工具完成当前目标",
    "tools": {
        "snap": {},
        "move_tcp": {"arm": "left/right", "p": "目标 TCP [x,y,z]", "psi": "开合方向角 rad", "tilt": "可选倾角 rad", "gripper": "可选 0~1"},
        "move_rel": {"arm": "left/right", "d": "TCP 相对位移 [dx,dy,dz] m"},
        "gripper": {"arm": "left/right", "open": "0~1，与 width_m 二选一", "width_m": "目标宽度 m"},
        "done": {"reason": "目标已达成"},
        "give_up": {"reason": "无法继续"},
    },
    "constraints": "由 rb_server 检查工作空间、TCP 高度、单次位移、速度、关节限位与目标碰撞；已登记物体允许接触",
}


class SailError(RuntimeError):
    pass


def parse_action(text: str) -> dict:
    cleaned = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1)
    try:
        out = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise SailError(f"Agent 输出不是 JSON：{exc}；{text[:300]}") from exc
    if not isinstance(out, dict) or not isinstance(out.get("action"), str):
        raise SailError("Agent 输出须为包含 action 字符串的 JSON 对象")
    out.setdefault("params", {})
    if not isinstance(out["params"], dict):
        raise SailError("Agent 输出的 params 必须是对象")
    return out


AGENT_PROGRESS_S = 30.0        # 流式响应期间每隔多少秒记录一次 agent_progress（已用时间、已收到的思考与输出字数）


def stream_chat(url: str, api_key: str, timeout: float, body: dict, on_chunk=None) -> dict:
    """以流式（SSE）请求 OpenAI 兼容的 chat/completions，拼回与非流式响应相同结构的
    {"choices": [{"message": {"content", "reasoning_content"}}], "usage"}。
    模型思考期间网关持续发送 reasoning_content 片段，timeout 只在 timeout 秒内收不到任何数据时触发（非流式请求在响应生成完之前
    没有任何数据，2026-12-02 14:47 的 c 第 2 步思考约 580 s，第一次请求在 300 s 时读超时）。
    on_chunk(reasoning_chars, content_chars) 在每个片段后调用。"""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Accept": "text/event-stream"}
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    content, reasoning, usage = [], [], {}
    n_content = n_reasoning = 0
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if not isinstance(chunk, dict):
                continue
            if chunk.get("error"):
                raise ValueError(f"网关在流式响应中返回错误：{chunk['error']}")
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = (choice or {}).get("delta") or {}
                if isinstance(delta.get("reasoning_content"), str):
                    reasoning.append(delta["reasoning_content"])
                    n_reasoning += len(delta["reasoning_content"])
                if isinstance(delta.get("content"), str):
                    content.append(delta["content"])
                    n_content += len(delta["content"])
            if on_chunk is not None:
                on_chunk(n_reasoning, n_content)
    return {"choices": [{"message": {"content": "".join(content), "reasoning_content": "".join(reasoning) or None}}],
            "usage": usage}


class OpenAIAgent:
    def __init__(self, model: str, base_url: str = gp.DEFAULT_BASE_URL, api_key_env: str = "LLM_API_KEY",
                 timeout: float = AGENT_TIMEOUT_S, retries: int = 2, thinking: dict | None = None, stream: bool = True):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env)
        if not self.api_key:
            raise SailError(f"请设置环境变量 {api_key_env}")
        self.timeout = float(timeout)
        self.retries = int(retries)     # 只用于连接失败（请求没有送达）；读超时不重发（见 decide）
        self.thinking = thinking
        self.stream = bool(stream)
        # last_reasoning / last_output 按线程分别保存：VLA 周期监测的多个请求在不同线程中同时调用 decide（见 vla_monitor.py）
        self._local = threading.local()
        self.on_event = None            # 调度器设置：on_event(event, data) 记录请求过程（agent_request / agent_progress / agent_retry / agent_unparsable）

    @property
    def last_reasoning(self):
        """本线程最近一次决策的思考内容（网关返回 reasoning_content 时；含无法解析而重新输出的那一次）。"""
        return getattr(self._local, "reasoning", None)

    @last_reasoning.setter
    def last_reasoning(self, value) -> None:
        self._local.reasoning = value

    @property
    def last_output(self):
        """本线程最近一次决策的最终输出原文（无法解析而重新输出时为重新输出的那一次；前一次见事件 agent_unparsable）。"""
        return getattr(self._local, "output", None)

    @last_output.setter
    def last_output(self, value) -> None:
        self._local.output = value

    def _emit(self, event: str, **data) -> None:
        if self.on_event is not None:
            self.on_event(event, data)

    def _request(self, body: dict, t0: float) -> dict:
        url = self.base_url + "/chat/completions"
        if not self.stream:
            return gp._request_json(url, self.api_key, self.timeout, body)
        last = [time.time()]

        def progress(n_reasoning: int, n_content: int) -> None:
            now = time.time()
            if now - last[0] >= AGENT_PROGRESS_S:
                last[0] = now
                self._emit("agent_progress", elapsed_s=round(now - t0), reasoning_chars=n_reasoning, content_chars=n_content)

        return stream_chat(url, self.api_key, self.timeout, body, progress)

    def decide(self, messages: list, cache_key: str | None = None, reasoning_effort: str | None = None,
               thinking: dict | None = None) -> tuple[dict, dict]:
        """cache_key：方舟隐式缓存的 prompt_cache_key（上下文连续的请求用同一取值，提升相同前缀的路由亲和；不改变缓存是否启用）。
        reasoning_effort：本次请求的思考强度（方舟 reasoning_effort）；thinking 为 disabled 时方舟只接受 minimal，此时不发送。
        thinking：只用于本次请求的思考设置（VLA 监测的感知请求关闭思考），None 为构造时的设置。"""
        thinking = self.thinking if thinking is None else thinking
        body = {"model": self.model, "temperature": 0, "messages": messages}
        if thinking is not None:
            body["thinking"] = thinking
        if cache_key:
            body["prompt_cache_key"] = cache_key
        if reasoning_effort and (thinking or {}).get("type") != "disabled":
            body["reasoning_effort"] = reasoning_effort
        attempt = 0
        reparsed = False
        reasonings, usages = [], []
        self.last_reasoning = None
        self.last_output = None
        t0 = time.time()
        while True:
            attempt += 1
            self._emit("agent_request", attempt=attempt, reparse=reparsed, stream=self.stream)
            try:
                payload = self._request(body, t0)
                text = gp.response_text(payload)
                self.last_output = text
                try:
                    reasoning = payload["choices"][0]["message"].get("reasoning_content")
                except (KeyError, IndexError, TypeError, AttributeError):
                    reasoning = None
                if isinstance(reasoning, str) and reasoning:
                    reasonings.append(reasoning)
                self.last_reasoning = "\n\n===== 上一次输出无法解析，以下为重新输出时的思考 =====\n\n".join(reasonings) or None
                usages.append(payload.get("usage") or {})
                try:
                    meta = {"model": self.model, "usage": usages[-1]}
                    if len(usages) > 1:
                        meta["usage_all"] = usages
                    return parse_action(text), meta
                except SailError as exc:
                    # 输出不是合法的动作 JSON（2026-12-01 15:05：引号、冒号全部是全角字符）：把原输出与解析错误交还模型重新输出一次。
                    # temperature 为 0，原样重发会得到相同的输出，因此追加纠正消息；第二次仍不合法时抛出（调度器按 Agent 不可用处理）
                    self._emit("agent_unparsable", output=text, error=str(exc)[:300], elapsed_s=round(time.time() - t0, 1))
                    if reparsed:
                        raise
                    reparsed = True
                    attempt -= 1
                    body = dict(body, messages=list(messages) + [
                        {"role": "assistant", "content": text},
                        {"role": "user", "content": f"上一条输出无法解析：{str(exc)[:200]}。重新输出同一个决策：只输出一个 JSON 对象 "
                                                    "{action, params, reason}（原输出中的 notes 等其他字段一并保留），"
                                                    "引号、冒号、逗号、括号一律用半角 ASCII 字符，不加任何其他文字。"}])
            except urllib.error.HTTPError as exc:
                raise SailError(f"Agent 请求失败：HTTP {exc.code}") from exc
            except TimeoutError as exc:
                # 读超时：请求已送达、模型可能仍在生成，原样重发只会重新开始同样长的生成（2026-12-02 14:52 的 c 第 2 步重发后又等了 281 s），
                # 因此不重发，按 Agent 不可用结束
                raise SailError(f"Agent 响应超时：{self.timeout:g} s 内没有收到任何数据（本次决策已等待 {time.time() - t0:.0f} s），"
                                "不重发同一请求") from exc
            except urllib.error.URLError as exc:
                # 连接失败（含建立连接超时）：请求没有送达，可以重试
                if attempt > self.retries:
                    raise SailError(f"Agent 网关不可用：{exc.reason}") from exc
                self._emit("agent_retry", attempt=attempt, error=str(exc.reason))
            except (ValueError, json.JSONDecodeError) as exc:
                raise SailError(f"Agent 请求失败：{exc}") from exc


class SocketTransport:
    def __init__(self, sock: str = rbctl.SOCK, timeout: float = 1800.0):
        self.sock = sock
        self.timeout = float(timeout)

    def __call__(self, request: dict) -> dict:
        try:
            resp = rbctl.send(request, self.sock, self.timeout)
        except (FileNotFoundError, ConnectionRefusedError, TimeoutError) as exc:
            raise SailError(f"无法连接 rb_server {self.sock}：{exc}") from exc
        if not resp.get("ok"):
            raise SailError(f"{request.get('cmd')} 失败：{resp.get('error')}")
        return resp.get("data")


class LegacyRunner:
    """20261204 版调度逻辑，供旧实验回归。运动、观测、日志和动作校验由新版复用。"""
    scheme = LEGACY_SCHEME
    conditions = LEGACY_CONDITIONS
    direct_condition = LEGACY_DIRECT
    modes = LEGACY_MODES

    def __init__(self, plan: dict, condition: str, agent=None, transport=None, out=None, execute: bool = False,
                 message_mode: str = "typed", speed=None, max_calls_per_item: int | None = None,
                 direct_max_steps: int = 30, direct_time_budget_s: float | None = None,
                 vla_monitor: bool = False, vla_monitor_interval_s: float = 5.0, vla_monitor_history: int = VLA_MONITOR_HISTORY,
                 vla_monitor_image_side: int | None = VLA_MONITOR_IMAGE_SIDE, vla_monitor_detail: str = VLA_MONITOR_DETAIL,
                 vla_monitor_max_inflight: int = VLA_MONITOR_MAX_INFLIGHT,
                 vla_monitor_reasoning_effort: str | None = VLA_MONITOR_REASONING_EFFORT,
                 vla_monitor_perceive: bool = VLA_MONITOR_PERCEIVE, vla_monitor_judge_interval_s: float = VLA_MONITOR_JUDGE_INTERVAL_S,
                 trial_id: str | None = None,
                 layout_id: str | None = None, direct_urdfs=None, plan_timing: dict | None = None, allow_vla: bool = True,
                 agent_scope: str | None = None, vla_replan: bool = False, vla_first=None, vla_verify: bool = False,
                 keep_record: bool = False, execution_prefix: str = "exec"):
        """vla_first：VLA 先行（run_task.sh --vla，2026-12-04 用户要求）的 VLA 任务 id 列表。给出时不使用 plan 中的物体与任务：
        按登记表构造只含这些 VLA 任务的 plan（物体没有 point），run 只执行它们（_run_vla_first）。
        vla_verify：VLA 先行结束、两臂回 home 后，对 VLA 报告完成而监测没有判定完成的任务做一次目标格核对（rb_server 的 vla_verify），
        summary 的 vla_verified 列出经过核对的任务（run_task.sh -y 只自动登记这些任务）。
        keep_record：结束时向 7091 任务记录转发 phase_end 而不是 run_end（事件日志中仍为 run_end），记录保持进行中、录像继续，
        由同一 trial_id 的下一个调度进程续写并结束（2026-12-05 用户要求 VLA 先行与其后的程序、Agent 合为一条记录）。
        execution_prefix：执行编号的前缀（<前缀>_0001）；同一 trial_id 的两个调度进程用不同前缀，7091 页面按编号配对请求与结果。"""
        if not re.fullmatch(r"[A-Za-z0-9]+", str(execution_prefix)):
            raise ValueError(f"execution_prefix 只能含字母与数字，收到 {execution_prefix!r}")
        if condition not in self.conditions:
            raise ValueError(f"condition 须为 {self.conditions}，收到 {condition!r}")
        if agent_scope is None:
            agent_scope = "item"
        if agent_scope not in AGENT_SCOPES:
            raise ValueError(f"agent_scope 须为 {AGENT_SCOPES}，收到 {agent_scope!r}")
        if message_mode not in MESSAGE_MODES:
            raise ValueError(f"message_mode 须为 {MESSAGE_MODES}，收到 {message_mode!r}")
        if vla_monitor_interval_s <= 0:
            raise ValueError("vla_monitor_interval_s 必须大于 0")
        if vla_monitor_history < 0:
            raise ValueError("vla_monitor_history 不能小于 0")
        if vla_monitor_image_side is not None and vla_monitor_image_side < 32:
            raise ValueError("vla_monitor_image_side 至少 32 像素（None 为原尺寸）")
        if vla_monitor_detail not in ("low", "high"):
            raise ValueError("vla_monitor_detail 只能是 low 或 high")
        if vla_monitor_max_inflight < 1:
            raise ValueError("vla_monitor_max_inflight 至少为 1")
        if vla_monitor_reasoning_effort is not None and vla_monitor_reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"vla_monitor_reasoning_effort 只能是 {' / '.join(REASONING_EFFORTS)} 或 None")
        if vla_monitor_judge_interval_s < 0:
            raise ValueError("vla_monitor_judge_interval_s 不能小于 0（0 为不做判定请求）")
        if condition == NO_AGENT and vla_monitor:
            raise ValueError("条件 default 不包含运行时 Agent；请使用含 Agent 的非直控条件开启 VLA 监测")
        if condition != NO_AGENT and execute and agent is None:
            raise ValueError("执行所选条件需要 Agent")
        self.vla_first = [str(i) for i in vla_first] if vla_first else None
        self.vla_verify = bool(vla_verify)
        if self.vla_first:
            if condition == self.direct_condition:
                raise ValueError("全程直控不支持 VLA 先行")
            if not allow_vla:
                raise ValueError("VLA 先行须允许 VLA（不能与 --no-allow-vla 同时给出）")
            reg = tp.vla_registry()
            unknown = [i for i in self.vla_first if i not in reg]
            if unknown:
                raise ValueError(f"VLA 任务 {unknown} 没有登记（登记的任务：{sorted(reg)}）")
            # 只含 VLA 任务、没有物体的 plan：rb_server 的 vla_run 不需要 plan；任务的 place_in 为登记表的 dest_model
            plan = {"instruction": plan.get("instruction") or "", "objects": [],
                    "tasks": [{"pick": i, "place_in": reg[i].get("dest_model") or "tray", "vla": i} for i in self.vla_first]}
            errors = []
        elif condition == self.direct_condition and not plan.get("tasks"):
            # 条件 a（全程直控）没有初始 plan：只需要用户指令，物体与动作全部由 Agent 决定
            if not plan.get("instruction"):
                raise ValueError("直控需要 instruction")
            plan = {"instruction": plan["instruction"], "objects": list(plan.get("objects") or []), "tasks": []}
            errors = []
        else:
            errors = tp.validate(plan)
        if errors:
            raise ValueError("plan 格式错误：" + "；".join(errors))
        self.plan = copy.deepcopy(plan)
        self.condition = condition
        self.agent = agent
        self.transport = transport or SocketTransport()
        self.execute = bool(execute)
        self.message_mode = message_mode
        self.speed = speed
        # 每件物体的 Agent 调用上限：缺省 CALLS_PER_ITEM（b、c、d 相同），显式给出时照用
        if max_calls_per_item is None:
            max_calls_per_item = CALLS_PER_ITEM
        self.max_calls_per_item = int(max_calls_per_item)
        # 条件 c 的介入方式：item（缺省）首轮执行返回后逐件交给 Agent（_recover，每件 max_calls_per_item 次）；batch 为 2026-12-01 ~ 12-04
        # 的整体重新规划一次（_recover_all）
        self.agent_scope = agent_scope
        self.direct_max_steps = int(direct_max_steps)
        # 直控的时间预算：未给出时条件 a 不限时，恢复动作 direct_control 为 DIRECT_TIME_BUDGET_S
        if direct_time_budget_s is None:
            direct_time_budget_s = math.inf if condition == self.direct_condition else DIRECT_TIME_BUDGET_S
        self.direct_time_budget_s = float(direct_time_budget_s)
        self.vla_monitor = bool(vla_monitor)
        # False（实验一）：Agent 的动作表与技能卡片不含 VLA，选择 operation_skill 或在 replan.task 中写 vla 判为无效动作。
        # 2026-11-30 实验一条件 SAILOR 中 Agent 对纸巾包选择了 operation_skill（tissue）：此前只限制了 plan 生成，没有限制 Agent 的动作
        self.allow_vla = bool(allow_vla)
        self.vla_monitor_interval_s = float(vla_monitor_interval_s)
        self.vla_monitor_history = int(vla_monitor_history)
        self.vla_monitor_image_side = None if vla_monitor_image_side is None else int(vla_monitor_image_side)
        self.vla_monitor_detail = vla_monitor_detail
        self.vla_monitor_max_inflight = int(vla_monitor_max_inflight)
        self.vla_monitor_reasoning_effort = vla_monitor_reasoning_effort
        self.vla_monitor_perceive = bool(vla_monitor_perceive)
        self.vla_monitor_judge_interval_s = float(vla_monitor_judge_interval_s)
        self.vla_monitor_calls = 0
        self.vla_final_calls = 0
        self.final_check: dict | None = None          # 条件 d 的结束检查（_final_check）的记录，写入 summary
        self.vla_monitor_takeovers = 0
        self.trial_id = trial_id or time.strftime("%Y%m%d_%H%M%S") + "_" + condition
        self.keep_record = bool(keep_record)
        self.execution_prefix = str(execution_prefix)
        self.layout_id = layout_id
        self.out = Path(out) if out is not None else SAIL_DIR.parent / "logs" / "sail" / self.trial_id
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out / (self.trial_id + ".jsonl")
        self._log_lock = threading.Lock()
        self._event_seq = 0
        self._execution_seq = 0
        self.moved: dict = {}
        self.footprints: dict = {}         # 物体名 → 执行器选格时的水平占地 [长边, 短边] cm（do 返回的 slots.size_cm，见 _gripper_fit）
        self.completed: set = set()
        self.agent_verified: set = set()
        self.terminal_failed: set = set()
        self.call_counts: dict = {}
        self.current_tasks: dict = {}
        # Agent 经 replan.other_objects 改正、且改正后的 do 通过了登记（resolve）阶段的不搬运的物体（容器、障碍物）。
        # 同一轮中因这些物体被拒绝的其余物体不再逐件询问 Agent，留到下一轮按改正后的 plan 再执行（run）
        self.fixed_others: set = set()
        self.history: list = []
        # 实验二的自动回退（_run_phased）：物体名 → {"vla", "failure", "ok", "called"}（每件物体至多回退一次；called 为 False：
        # VLA 已停用、没有调用即回退）
        self.vla_fallbacks: dict = {}
        # 第一次失败的 VLA 任务（{"name", "vla", "execution_id", "error"}）；不为 None 时本次实验不再调用 VLA
        # （2026-12-03 用户要求“调用过一次 VLA 后，失败就别调用了”：此前充电宝的 VLA 失败后仍按 plan 调用了平板的 VLA）
        self.vla_disabled: dict | None = None
        # True：plan 分配给 VLA 的任务失败后本次执行即停止（不回退、不执行其余任务、不进入本条件的恢复），vla_replan_stop 记录失败与剩余物体，
        # 由 run_task.sh 弹窗确认后重新拍摄、生成不含 VLA 的 plan，按本条件执行（2026-12-03 用户要求“VLA 失败后弹窗，确认后重新规划，
        # 按原有的条件执行、不再调用 VLA”）。False 为此前的自动回退（_vla_fallback_task）
        self.vla_replan = bool(vla_replan)
        self.vla_replan_stop: dict | None = None
        self.direct_observation = None
        # 条件 a（全程直控）的 URDF 参考文件（相对 robot_utils 仓库根目录，或绝对路径）
        self.direct_urdfs = list(direct_urdfs) if direct_urdfs is not None else [
            "src/robot_utils/ik/assets/nero_description.urdf",
            "thrid_party/agx_arm_urdf/agx_gripper/urdf/agx_gripper_description.urdf"]
        self._refs = None
        # 同一次实验中各物体的完整失败上下文：每轮 Code 返回的失败（含内部尝试）与 Agent 每次的动作和结果，Agent 每次介入时全部给出
        self.failure_history: dict = {}
        self.plan_timing = plan_timing           # VLM 生成 plan 的耗时（generate_plan 的 plan.timing.json），写入网页的 LLM 思考耗时
        # 调度事件转发到 rb_server 的任务记录（7091 页面）：只在真机执行且连接真实 rb_server 时，后台线程发送，失败不影响调度
        self.rec_notes = bool(self.execute) and isinstance(self.transport, SocketTransport)
        self._note_q = None
        # Agent 请求过程（发出、等待中的进度、连接重试、输出无法解析）写入事件日志：等待模型响应期间日志也有更新
        if agent is not None and hasattr(agent, "on_event"):
            agent.on_event = lambda event, data: self._log(event, **data)

    # ---- 转发到 rb_server 任务记录（7091）----
    NOTE_EVENTS = {"run_start", "plan_generation", "code_request", "code_result", "observation", "agent_action", "agent_unavailable",
                   "recovery_action_result", "recovery_reintervene", "recovery_end", "direct_action", "direct_tool_result",
                   "direct_tool_error", "direct_safety_stop", "safety_stop", "vla_agent_verified", "vla_agent_not_complete",
                   "vla_monitor_stop_merged", "pinch_dropped", "vla_replan_requested", "final_check_start", "final_check_end", "run_end"}

    @staticmethod
    def _note_data(event: str, item: dict) -> dict:
        """网页用的精简事件：去掉 plan 全文、机器人状态、图像路径与长结果，失败只保留名称、类型、错误与细节。"""
        skip = {"plan", "state", "files", "event", "event_id", "trial_id", "item_id", "object_name"}
        d = {k: v for k, v in item.items() if k not in skip}
        if event == "code_request":
            d["tasks"] = [t.get("pick") for t in (item.get("plan") or {}).get("tasks") or []]
        if "failed" in d:
            d["failed"] = [{k: f.get(k) for k in ("name", "arm", "failure_type", "trigger", "error", "details") if k in f}
                           if isinstance(f, dict) else f for f in d.get("failed") or []]
        if "result" in d:
            d["result"] = str(d["result"])[:400]
        return d

    def _forward(self, event: str, item: dict) -> None:
        if not self.rec_notes or event not in self.NOTE_EVENTS:
            return
        if event == "run_end" and self.keep_record:
            event = "phase_end"              # 本进程只是这次实验的一个阶段（VLA 先行）：不结束 7091 记录，由下一阶段的 run_end 结束
        if self._note_q is None:
            import queue

            self._note_q = queue.Queue()

            def worker():
                while True:
                    req = self._note_q.get()
                    try:
                        self.transport(req)
                    except Exception:  # noqa: BLE001  网页记录失败不影响调度
                        pass
                    finally:
                        self._note_q.task_done()

            threading.Thread(target=worker, name="sail-rec-note", daemon=True).start()
        self._note_q.put({"cmd": "rec_note", "trial_id": self.trial_id, "kind": event,
                          "data": json.loads(json.dumps(self._note_data(event, item), ensure_ascii=False, default=str))})

    def _flush_notes(self, timeout: float = 5.0) -> None:
        q = self._note_q
        if q is None:
            return
        t_end = time.time() + timeout
        while q.unfinished_tasks and time.time() < t_end:
            time.sleep(0.05)

    def _write_json(self, directory: str, name: str, payload) -> str:
        path = self.out / directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
        return str(path)

    def _log(self, event: str, **data) -> None:
        with self._log_lock:
            self._event_seq += 1
            # 同一 trial_id 的另一阶段（execution_prefix 不是 exec，例如 VLA 先行）的事件编号带前缀，与下一阶段的编号不重复
            stem = self.trial_id if self.execution_prefix == "exec" else f"{self.trial_id}_{self.execution_prefix}"
            item = {"event_id": f"{stem}_evt{self._event_seq:06d}", "t": round(time.time(), 3),
                    "trial_id": self.trial_id, "layout_id": self.layout_id, "condition": self.condition,
                    "condition_scheme": self.scheme, "event": event, **data}
            if "name" in item:
                item.setdefault("item_id", item["name"])
                item.setdefault("object_name", item["name"])
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
        self._forward(event, item)

    def _observe(self) -> dict:
        snap = self.transport({"cmd": "snap"})
        state = self.transport({"cmd": "state"})
        obs = {"snap_id": snap["snap_id"], "files": snap["files"], "state": state}
        self._log("observation", snap_id=snap["snap_id"], files=snap["files"], state=state)
        return obs

    def _containers(self) -> dict:
        """plan 中带模型容器的格位说明（编号、形状、开口 mm），供 Agent 选择 slot；模型读取失败时省略。"""
        out = {}
        for o in self.plan.get("objects") or []:
            if not o.get("model"):
                continue
            try:
                import dest_model
                mdl = dest_model.load(o["model"])
            except Exception:  # noqa: BLE001  说明性信息，缺失不影响恢复
                continue
            # 各格当前的占用（本次实验中已放入的物体与 plan 中登记为已在格里的物体）：Agent 选 slot / slots 时只能选空格。
            # 2026-12-01 16:28 实机：Agent 把白色遥控器改到 1 号格，而 1 号格已放入眼镜盒，程序仍只试了空着的 3、4 号格，白用一次调用
            taken = {}
            for q in list(self.plan.get("objects") or []) + [m for m in self.moved.values() if m]:
                if q.get("inside") == o["name"] and q.get("inside_slot") is not None:
                    taken[int(q["inside_slot"])] = q.get("name")
            out[o["name"]] = {"model": o["model"], "slots": [
                {"id": s_.get("id"), "shape": s_.get("shape"), "size_mm": s_.get("size"), "occupied_by": taken.get(s_.get("id"))}
                for s_ in mdl.get("slots") or []]}
        return out

    @staticmethod
    def _to_norm(pt) -> list:
        """头部图像像素 → 0–1000 坐标（Agent 看到的头部图像为 1000×1000，与 generate_plan 相同的约定）。"""
        w, h = gp.HEAD_SIZE
        return [round(float(pt[0]) * gp.NORM_SCALE / w), round(float(pt[1]) * gp.NORM_SCALE / h)]

    def _gripper_fit(self, name: str) -> dict | None:
        """物体能否被两指整体夹住（与执行器 poses.soft_fits 相同的判据）；执行器还没有给出该物体的占地时为 None。"""
        size = self.footprints.get(name)
        if size is None:
            return None
        short = float(size[1])
        return {"footprint_cm": [round(float(size[0]), 1), round(short, 1)], "max_open_cm": GRIP_MAX_OPEN_CM,
                "fits_whole": short + 2 * GRIP_OPEN_MARGIN_CM <= GRIP_MAX_OPEN_CM,
                "note": (f"两指跨过的是水平占地的短边（{short:.1f} cm），长边不影响能否夹住；fits_whole 为 true 时整体夹得住，"
                         "不要因为放置或搬运失败改为捏取（grasp = pinch 只捏住表面一层，搬运中容易滑脱）")}

    def _messages(self, obs: dict, name: str, failure: dict, task: dict, attempts: list | None = None) -> list:
        obj = copy.deepcopy(next((o for o in self.plan["objects"] if o["name"] == name), {"name": name}))
        if isinstance(obj.get("point"), (list, tuple)) and len(obj["point"]) == 2:
            obj["point"] = self._to_norm(obj["point"])           # 最近一次登记的位置（物体被移动后已按重新拍摄更新）
        fit = self._gripper_fit(name)
        if fit is not None:
            obj["gripper_fit"] = fit
        payload = {
            "instruction": self.plan.get("instruction"), "current_object": obj, "current_task": task,
            "robot_state": obs["state"], "motion_state": "stopped", "skill_cards": self._skill_cards(), "action_menu": self._action_menu(),
            "action_fields": ACTION_FIELDS, "action_field_guide": FIELD_GUIDE, "containers": self._containers(),
            "other_objects": self._other_objects(),
            "coordinates": ("头部图像以 1000×1000 发送；current_object.point、other_objects[].point 与 replan.object.point、"
                            "replan.other_objects[].point 都是该图上的 0–1000 坐标 [x, y]（原点左上，x 向右、y 向下）。current_object.point "
                            "是最近一次登记的位置，物体可能已被移动：给出 point 时按当前头部图像重新确定。失败说明文字中的 point 与"
                            "“头部图像像素”指 1280×960 原图"),
            "previous_attempts": attempts or [],
            # 全部任务物体的状态：Agent 每次只处理 current_object，但需要知道其余物体是否已放入、失败或尚未执行
            # （2026-12-01 21:12 new_4090：水瓶已失败，Agent 两次介入的消息里只有大遥控器）
            "task_status": self._task_status(name),
            # _decide 在生成消息之前已把本次调用计入 call_counts：只给 used / max 时，Agent 在最后一次可用调用上看到 2/2，
            # 把它读成“预算已用尽”而直接 give_up（2026-12-01 12:41 眼镜盒、15:05 remote_right）。这里明确给出本次调用的序号与此后剩余的次数
            "agent_call_budget": {"this_call": self.call_counts.get(name, 0), "max": self.max_calls_per_item,
                                  "remaining_after_this_call": max(self.max_calls_per_item - self.call_counts.get(name, 0), 0),
                                  "note": "本次调用有效，给出的动作会被执行；remaining_after_this_call 为 0 只表示本次动作失败后不再询问"},
        }
        history = self.failure_history.get(name, [])
        if self.message_mode == "typed":
            payload["failure"] = {"type": failure.get("failure_type", signals.UNKNOWN), "error": failure.get("error"),
                                  "details": failure.get("details") or {}, "arm": failure.get("arm"), "trigger": failure.get("trigger")}
            # 同一次实验中该物体此前的全部失败：每轮 Code 执行的终止失败（details 含 internal_attempts / takes）与 Agent 每次的动作和结果
            payload["failure_history"] = history
        else:
            payload["failure"] = {"stopped": True}
            # untyped 消融：只给此前的动作与是否成功，不给失败类型与细节
            payload["failure_history"] = [{"source": h.get("source"), "action": h.get("action"), "ok": h.get("ok")} for h in history]
            payload["previous_attempts"] = [{"action": a.get("action"), "ok": a.get("ok")} for a in attempts or []]
        text = json.dumps(payload, ensure_ascii=False, default=str)
        content = [{"type": "text", "text": "只输出一个 JSON：{action, params, reason}。从 action_menu 中选择一个动作。\n" + text}]
        for cam in CAMERAS:
            raw = (obs["files"].get(cam) or {}).get("raw")
            if raw:
                content.append({"type": "text", "text": cam + ("（1000×1000，坐标 0–1000）" if cam == "head" else "")})
                size = gp.MODEL_HEAD_SIZE if cam == "head" else None
                content.append({"type": "image_url", "image_url": {"url": gp.image_url(Path(raw), size=size), "detail": "high"}})
        return [{"role": "system", "content": ("你是 SAIL 的恢复决策器。优先满足安全约束和 skill_cards，只输出 JSON，不输出 Markdown。"
                                               "params 只用 action_menu 与 action_fields 列出的字段，取值按 action_field_guide。"
                                               "只有在 skill_cards 所列能力无法完成当前物体时才选 give_up；agent_call_budget 不是 give_up 的理由"
                                               "（本次调用给出的动作一定会被执行）。JSON 的引号、冒号、逗号一律用半角 ASCII 字符。")},
                {"role": "user", "content": content}]

    def _other_objects(self) -> list:
        """不搬运的物体（容器、障碍物；不在 tasks 中，也没有被移走）的 name / point（0–1000）/ text / model：Agent 据此核对失败原因
        点名的这类物体，用 replan.other_objects 改正（2026-12-04 11:48：托盘的 point 落在桌面上，此前 Agent 看不到也改不了它）。"""
        picks = {t["pick"] for t in self.plan.get("tasks") or []}
        out = []
        for o in self.plan.get("objects") or []:
            if o["name"] in picks or o["name"] in self.moved:
                continue
            item = {"name": o["name"]}
            if isinstance(o.get("point"), (list, tuple)) and len(o["point"]) == 2:
                item["point"] = self._to_norm(o["point"])
            item.update({k: o[k] for k in ("text", "model", "part_of") if o.get(k) is not None})
            out.append(item)
        return out

    def _patch_others(self, name: str, patches) -> tuple:
        """replan.other_objects → ({物体名: 换算为头部图像像素后的修改}, None)；无效时 (None, 原因)。只允许不搬运、没有被移走的物体与
        OTHER_OBJECT_KEYS 中的字段；全部有效才返回（调用方随后一次写入 plan）。"""
        if not isinstance(patches, list):
            return None, f"replan.other_objects 须为列表（每项含 name），收到 {patches!r}"
        allowed = {o["name"] for o in self._other_objects()}
        out: dict = {}
        for patch in patches:
            if not isinstance(patch, dict) or patch.get("name") not in allowed or patch["name"] == name:
                return None, (f"replan.other_objects 中的条目 {patch!r} 无效：name 须为 other_objects 中的物体（{sorted(allowed)}），"
                              "当前物体用 replan.object")
            bad = set(patch) - OTHER_OBJECT_KEYS
            if bad:
                return None, f"replan.other_objects 中 {patch['name']} 含不能修改的字段 {sorted(bad)}（只能改 point、text）"
            p2 = {k: v for k, v in patch.items() if k != "name"}
            if not p2:
                return None, f"replan.other_objects 中 {patch['name']} 没有给出要修改的 point 或 text"
            if "point" in p2:
                pt = p2["point"]
                if not (isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(v, (int, float)) and 0 <= v <= gp.NORM_SCALE for v in pt)):
                    return None, f"replan.other_objects 中 {patch['name']} 的 point 须为当前头部图像（1000×1000）上的 0–1000 坐标 [x, y]，收到 {pt!r}"
                w, h = gp.HEAD_SIZE
                p2["point"] = [min(round(pt[0] * w / gp.NORM_SCALE), w - 1), min(round(pt[1] * h / gp.NORM_SCALE), h - 1)]
            if "text" in p2:
                tx = p2["text"]
                if not (isinstance(tx, str) and tx.strip() or isinstance(tx, list) and tx and all(isinstance(k, str) and k.strip() for k in tx)):
                    return None, f"replan.other_objects 中 {patch['name']} 的 text 须为非空的英文短语或短语列表，收到 {tx!r}"
            out[patch["name"]] = p2
        return out, None

    def _task_status(self, current: str) -> list:
        """各任务物体的状态（Agent 消息的 task_status）：completed / failed（恢复已结束）/ current / failed_pending（本轮执行失败、
        排在当前物体之后处理）/ pending（尚未执行），失败的另给最近一次的失败类型与错误。"""
        out = []
        for t in self.plan.get("tasks") or []:
            n = t["pick"]
            hist = [h for h in self.failure_history.get(n, []) if h.get("failure_type")]
            if n in self.completed:
                st = "completed"
            elif n == current:
                st = "current"
            elif n in self.terminal_failed:
                st = "failed"
            elif hist:
                st = "failed_pending"
            else:
                st = "pending"
            item = {"name": n, "status": st}
            if hist and st != "completed" and self.message_mode == "typed":     # untyped 消融：只给状态，不给失败类型与错误
                item.update(last_failure_type=hist[-1].get("failure_type"), last_error=str(hist[-1].get("error") or "")[:200])
            out.append(item)
        return out

    def _home_if_free(self, reason: str) -> bool:
        """两臂回 home（rb_server 的 home 指令，空载、先左后右），只在真机执行时。夹持力不低于 HOLDING_FORCE_N 的臂视为夹着物体，
        不回 home（记事件 home_skipped）。失败只记录，不中止调度。2026-12-01 21:13 new_4090：执行器回 home 失败、Agent 直控结束后，
        右臂一直停在托盘 / 水瓶旁，任务结束时也没有回 home。
        返回 True：两臂都已回 home（没有夹持中被跳过的臂、home 指令成功）。"""
        if not self.execute:
            return False
        try:
            state = self.transport({"cmd": "state"})
        except (SailError, OSError) as exc:
            self._log("home_error", reason=reason, error=f"读取状态失败：{exc}")
            return False
        arms, held = [], []
        for arm in ("left", "right"):
            st = state.get(arm) if isinstance(state, dict) else None
            if not isinstance(st, dict):
                continue
            force = abs(float(((st.get("gripper") or {}).get("force_n")) or 0.0))
            (held if force >= HOLDING_FORCE_N else arms).append(arm)
        if held:
            self._log("home_skipped", reason=reason, arms=held, why=f"夹持力不低于 {HOLDING_FORCE_N} N，可能夹着物体")
        if not arms:
            return False
        try:
            res = self.transport({"cmd": "home", "arms": arms, "execute": True})
            self._log("home", reason=reason, arms=arms, result=res)
        except (SailError, OSError) as exc:
            self._log("home_error", reason=reason, arms=arms, error=str(exc))
            return False
        return not held and len(arms) == 2

    def _vla_usable(self) -> bool:
        """本次实验还能调用 VLA：允许 VLA（实验二）且还没有 VLA 任务失败（vla_disabled）。"""
        return self.allow_vla and self.vla_disabled is None

    def _no_vla(self) -> str:
        """不能调用 VLA 的原因（Agent 选择 VLA 时的无效动作说明）。"""
        if not self.allow_vla:
            return "本次实验不使用 VLA"
        return f"本次实验中 {self.vla_disabled['name']} 的 VLA 已失败，不再调用 VLA"

    # 恢复（b、c、d 的逐件介入）的动作表与技能卡片：各条件相同，都不含直控（2026-12-04 用户要求 b、c 的消息、动作表与调用预算相同）；
    # d 的 code_policy.recovery 按其恢复方式改写
    def _action_menu(self) -> dict:
        drop = ({"operation_skill"} if not self._vla_usable() else set()) | {"direct_control"}
        return {k: v for k, v in ACTION_MENU.items() if k not in drop}

    def _skill_cards(self) -> dict:
        cards = self.skill_cards()
        if self.condition == LEGACY_ONCE:
            cards["code_policy"] = dict(cards["code_policy"], recovery=CODE_RECOVERY_ONCE)
        drop = ({"vla"} if not self._vla_usable() else set()) | {"direct_control"}
        return {k: v for k, v in cards.items() if k not in drop}

    @staticmethod
    def skill_cards() -> dict:
        vlas = {}
        for name, spec in tp.vla_registry().items():         # rb/vla_tasks.json（执行层的 VLA 登记表）；没有登记表时为空
            vlas[name] = {"goal": spec.get("object"), "prompt": spec.get("prompt"), "destination_model": spec.get("dest_model"),
                          "slot": spec.get("slot"), "timeout_s": spec.get("timeout_s"),
                          "on_failure": ("自动回退为程序抓取一次（code_policy，目标格由程序重新分配）" if spec.get("fallback") == "code"
                                         else "不回退，记为失败"),
                          "non_capabilities": ["任意物体通用抓放", "语义目标选择", "失败原因内省"]}
        return {"code_policy": CODE_CARD, "vla": vlas, "direct_control": DIRECT_CARD}

    def _decide(self, obs: dict, name: str, failure: dict, task: dict, attempts: list | None = None) -> dict | None:
        self.call_counts[name] = self.call_counts.get(name, 0) + 1
        t0 = time.time()
        io = {}
        try:
            action, meta = self._ask_agent(f"recover_{self._io_name(name)}_{self.call_counts[name]:02d}",
                                           self._messages(obs, name, failure, task, attempts), io,
                                           images=self._image_sources(obs, gp.MODEL_HEAD_SIZE))
        except (SailError, OSError) as exc:
            self._log("agent_unavailable", name=name, error=str(exc), seconds=round(time.time() - t0, 3), **io)
            return None
        self._log("agent_action", name=name, action=action, message_mode=self.message_mode,
                  seconds=round(time.time() - t0, 3), **io, **meta)
        return action

    def _update_state(self, result: dict) -> None:
        done = set(result.get("completed") or [])
        self.completed.update(done)
        for oname, s_ in (result.get("slots") or {}).items():
            size = s_.get("size_cm") if isinstance(s_, dict) else None
            if isinstance(size, (list, tuple)) and len(size) == 2:
                self.footprints[oname] = sorted((float(v) for v in size), reverse=True)
        # 执行器重新拍摄后被移动的物体（do 返回的 relocated：物体名 → 头部图像原图像素 [u, v]）：用新的像素点更新 plan
        # （之后给 Agent 的 current_object 与重试的 plan 都用新位置）。
        # 2026-11-30：水瓶第一次侧抓被推开，Agent 照抄 plan 中的旧 point，重试时登记阶段“该点没有分割到物体”
        reloc = result.get("relocated") or {}
        for o in self.plan["objects"]:
            pt = reloc.get(o["name"])
            if pt is not None and o["name"] not in done and isinstance(pt, (list, tuple)) and len(pt) == 2:
                o["point"] = [float(pt[0]), float(pt[1])]
        if reloc:
            self._log("relocated", points=reloc)
        by_name = {o["name"]: o for o in self.plan["objects"]}
        for name in done:
            self.moved[name] = None
        for cname, slots in (result.get("occupancy") or {}).items():
            container = by_name.get(cname)
            if container is None:
                continue
            for sid, info in slots.items():
                name = info.get("name")
                if name not in done:
                    continue
                above = info.get("above_rim_cm") or 0.0
                self.moved[name] = {"name": name, "point": list(container["point"]), "inside": cname,
                                    "inside_slot": int(sid), "height_cm": [0.0, max(0.0, float(above))]}

    def _monitor_task(self, plan: dict, result: dict, decision: dict, exclude=frozenset()) -> dict | None:
        """监测判定所针对的 VLA 任务：按 rb 返回的各 VLA 段中各次尝试的观测目录（attempts[].observation_dir）与判定的 run 匹配；
        rb 没有给出时按目录名（<时分秒>_<技能>_<k>_obs）中的技能 id 匹配，仍不能确定时取 plan 中第一个尚未核实的 VLA 任务。
        此前固定取第一个尚未核实的 VLA 任务：同一次 do 中有两项 VLA 任务、第二项被判定 done 时，完成会记到第一项上。"""
        run = decision.get("run")
        if run:
            for seg in result.get("segments") or []:
                if seg.get("kind") != "vla" or not isinstance(seg.get("task"), dict):
                    continue
                for att in (seg.get("result") or {}).get("attempts") or []:
                    if Path(str(att.get("observation_dir") or "")).name == run:
                        return seg["task"]
        cands = [t for t in plan["tasks"] if t.get("vla") and t["pick"] not in self.agent_verified and t["pick"] not in exclude]
        by_id = [t for t in cands if run and f"_{t['vla']}_" in run]
        return (by_id or cands or [None])[0]

    def _merge_monitor_stop(self, result: dict, task: dict, decision: dict) -> None:
        """Agent 监测判定偏离（stop）的理由并入该物体的失败事件：error 写明理由，details.agent_monitor 记判定（action、reason、观测
        目录、seq、VLA 已运行秒数），trigger 为 AGENT_MONITOR_STOP。恢复时的 Agent 与失败历史据此得知 VLA 为何被停止。"""
        name, reason = task["pick"], decision.get("reason")
        for f in result.get("failed") or []:
            if f.get("name") != name:
                continue
            err = str(f.get("error") or "")
            if reason and reason not in err:
                f["error"] = f"Agent 监测判定偏离并停止 VLA：{reason}。{err}"
            f.setdefault("details", {})["agent_monitor"] = decision
            f["trigger"] = AGENT_MONITOR_STOP
            self._log("vla_monitor_stop_merged", name=name, vla=task.get("vla"), reason=reason, run=decision.get("run"))
            return

    def _verify_vla(self, result: dict, plan: dict, monitor, decided=frozenset()) -> None:
        """V0 在结束后判一次，V1 已判 done 或 stop 的任务（decided）不重复；语义完成不依赖原位置掩码。
        此前 V1 判定 stop 的任务结束后仍作一次结束判定，未判完成时失败事件被改写为“Agent 未判定 VLA 技能完成”，停止的理由随之丢失。"""
        tasks = [t for t in plan["tasks"] if t.get("vla")]
        if not tasks or not self.execute or self.condition not in LEGACY_PER_ITEM or self.vla_first:
            return                               # VLA 先行：VLA 结束后由操作员在 run_task.sh 的弹窗中确认，不另作 Agent 结束判定
        attempted = {s["task"]["pick"] for s in result.get("segments") or []
                     if s.get("kind") == "vla" and isinstance(s.get("task"), dict)}
        for task in tasks:
            name = task["pick"]
            if name in self.agent_verified or name in decided or (name not in attempted and name not in (result.get("completed") or [])):
                continue
            obs = self._observe()
            images = {cam: Path(info["raw"]).name for cam, info in obs["files"].items() if info.get("raw")}
            first = next((info["raw"] for info in obs["files"].values() if info.get("raw")), None)
            root = Path(first).parent if first else self.out
            prompt = self.skill_cards()["vla"].get(task["vla"], {}).get("prompt") or task["vla"]
            manifest = {"seq": 1, "wall_s": time.time(), "elapsed_s": result.get("seconds"), "prompt": prompt,
                        "state": obs["state"], "images": images, "chunks": 0, "started": True,
                        "runtime_event": result.get("error")}
            judge = VlaAgentMonitor(self.agent, self.transport, root, self.vla_monitor_interval_s, self._log,
                                    ask=self._ask_agent, io_prefix=f"vla_final{self.vla_final_calls + 1:02d}_{self._io_name(name)}",
                                    stop_vla=False, notes=tp.vla_monitor_notes())   # VLA 已经结束：结束判定不发送 vla_stop
            judge.process(root / "latest.json", manifest)
            self.vla_final_calls += judge.calls
            if judge.completed:
                self.completed.add(name)
                self.agent_verified.add(name)
                self.moved[name] = self._vla_inside(task)
                if name not in result.setdefault("completed", []):
                    result["completed"].append(name)
                self._log("vla_agent_verified", name=name, vla=task["vla"], phase="final")
            else:
                self.completed.discard(name)
                self.moved.pop(name, None)
                if name in result.setdefault("completed", []):
                    result["completed"].remove(name)
                event = {"name": name, "kind": "vla", "failure_type": signals.UNKNOWN, "terminal": True,
                         "trigger": AGENT_SEMANTIC_INCOMPLETE, "error": "Agent 未判定 VLA 技能完成",
                         "details": {"vla": task["vla"]}}
                result["failed"] = [x for x in result.get("failed") or [] if x.get("name") != name] + [event]
                self._log("vla_agent_not_complete", name=name, vla=task["vla"])

    def _execute(self, plan: dict, recovery_mode: str | None = None) -> dict:
        """recovery_mode：执行器内部恢复的开关（缺省按条件取 RECOVERY_MODE）。Agent 的恢复动作引起的执行传 AGENT_RECOVERY_MODE。"""
        observe = bool(self.execute and self.vla_monitor and tp.has_vla(plan))
        if self.vla_first:
            # VLA 先行：rb_server 的 vla_run 按顺序执行 plan 中的 VLA 任务（不经 plan 的校验与登记，没有执行器内部恢复）
            req = {"cmd": "vla_run", "vla": [t["vla"] for t in plan["tasks"]], "vla_observe": observe}
        else:
            req = {"cmd": "do", "plan": plan, "execute": self.execute,
                   "recovery_mode": recovery_mode or self.modes.get(self.condition, "internal"), "vla_observe": observe}
        if self.speed is not None:
            req["speed"] = self.speed
        self._execution_seq += 1
        execution_id = f"{self.execution_prefix}_{self._execution_seq:04d}"
        # 同一次实验的各次 do 在 7091 页面续写到同一条任务记录
        req.update(trial_id=self.trial_id, execution_id=execution_id)
        plan_path = self._write_json("plans", f"{execution_id}_plan.json", plan)
        self._log("code_request", execution_id=execution_id, plan=plan, plan_path=plan_path,
                  execute=self.execute, recovery_mode=req.get("recovery_mode"), vla_observe=observe)
        monitor = None
        if observe:
            # VLA 在 rb_server 进程内运行（rb/vla_exec.py）；vla_observe=true 时观测发布到 <ping 返回的 out>/vla
            server = self.transport({"cmd": "ping"})
            root = Path(server["out"]) / "vla"
            monitor = VlaAgentMonitor(self.agent, self.transport, root, self.vla_monitor_interval_s, self._log,
                                      ask=self._ask_agent, io_prefix=f"{execution_id}_vla_monitor",
                                      history_calls=self.vla_monitor_history, image_side=self.vla_monitor_image_side,
                                      detail=self.vla_monitor_detail, notes=tp.vla_monitor_notes(),
                                      max_inflight=self.vla_monitor_max_inflight, reasoning_effort=self.vla_monitor_reasoning_effort,
                                      perceive=self.vla_monitor_perceive, judge_interval_s=self.vla_monitor_judge_interval_s)
            monitor.start()
        try:
            result = self.transport(req)
        finally:
            if monitor is not None:
                monitor.stop()
                self.vla_monitor_calls += monitor.calls
                self.vla_monitor_takeovers += int(getattr(monitor, "takeovers", int(monitor.triggered)))
        # 执行前被拒绝（format / capability / resolve / precheck，机械臂没有运动）时，rb_server 的返回值自带 failed
        # （signals.rejected：类型 <stage>_rejected，trigger rejected），与执行中的失败一样进入失败历史与恢复，调度器不另行合成
        self.history.append(result)
        self._update_state(result)
        for t in plan.get("tasks") or []:            # rb 核对已移走的 VLA 物体：按登记表的目标格登记（_update_state 只登记普通任务）
            if t.get("vla") and t["pick"] in (result.get("completed") or []):
                self.moved[t["pick"]] = self._vla_inside(t)
        if result.get("home_error"):
            # 执行器回 home 失败（已重试一次，见 pickplace.run 的 home_error）：已放入的物体照常记为完成，这里再让两臂回 home
            self._log("code_home_error", execution_id=execution_id, home_error=result["home_error"])
            self._home_if_free("code_home_error")
        # 本次 do 中监测作出的各个判定（每次 VLA 运行至多一个）：done 把对应任务记为 Agent 判定完成（VLA 没有被停止，照常结束）；
        # 停止了 VLA 的 stop 把理由并入该物体的失败事件。已判定的任务不再作结束判定
        decisions = list(getattr(monitor, "decisions", None) or []) if monitor is not None else []
        if not decisions and monitor is not None and getattr(monitor, "completed", False):
            decisions = [{"action": "done"}]
        decided = set()
        for decision in decisions:
            task = self._monitor_task(plan, result, decision, exclude=decided)
            if task is None:
                continue
            name = task["pick"]
            decided.add(name)
            if decision["action"] == "done":
                self.completed.add(name)
                self.agent_verified.add(name)
                self.moved[name] = self._vla_inside(task)
                if name not in result.setdefault("completed", []):
                    result["completed"].append(name)
                self._log("vla_agent_verified", name=name, vla=task["vla"], phase="monitor", run=decision.get("run"))
            elif decision.get("vla_stopped", True):
                self._merge_monitor_stop(result, task, decision)
        self._verify_vla(result, plan, monitor, decided=decided)
        self._check_vla_failed(plan, result, execution_id)
        result_path = self._write_json("results", f"{execution_id}_result.json", result)
        for f in self._events(result):              # 本轮 Code 的终止失败记入失败历史（details 含本轮的内部尝试）
            if f.get("name"):
                self.failure_history.setdefault(f["name"], []).append({
                    "source": "code", "execution_id": execution_id, "recovery_mode": req.get("recovery_mode"),
                    "tasks": [t.get("pick") for t in plan.get("tasks") or []], "arm": f.get("arm"),
                    "failure_type": f.get("failure_type"), "trigger": f.get("trigger"), "error": f.get("error"),
                    "details": f.get("details") or {}})
        self._log("code_result", execution_id=execution_id, plan_path=plan_path, result_path=result_path,
                  accepted=result.get("accepted"), completed=result.get("completed") or [],
                  failed=result.get("failed") or [], error=result.get("error"), seconds=result.get("seconds"),
                  timing=result.get("timing"), recovery_mode=req.get("recovery_mode"), vla_observe=observe)
        return result

    def _vla_inside(self, task: dict) -> dict | None:
        """VLA 放入的物体在后续各次 do 中的登记：已在登记表的目标格、顶端高出沿口按登记表的 height_above_rim_cm（与 rb/vla.py 的
        inside_entry 相同，执行器视该格为已占用并按高度登记障碍物）。此前记为 None（不再登记），其后的 do 不知道该格已有物体。"""
        spec = tp.vla_registry().get(task.get("vla")) or {}
        container = next((o for o in self.plan["objects"] if o["name"] == task.get("place_in")), None)
        if container is None or spec.get("slot") is None:
            return None
        lo, hi = (float(v) for v in (spec.get("height_above_rim_cm") or [0.0, 0.0]))
        return {"name": task["pick"], "point": list(container["point"]), "inside": container["name"], "inside_slot": int(spec["slot"]),
                "height_cm": [max(0.0, lo), max(0.0, hi, lo)]}

    def _check_vla_failed(self, plan: dict, result: dict, execution_id: str) -> None:
        """本次 do 中调用过的 VLA 任务（有 VLA 段）没有完成，或 do 因 VLA 不可用被拒绝：记为第一次 VLA 失败（vla_disabled），本次实验
        此后不再调用 VLA（Agent 的动作表与技能卡片也不再含 VLA）。没有执行到的 VLA 任务（do 在之前的段停止）不算失败。"""
        if not (self.execute and self.allow_vla) or self.vla_disabled is not None:
            return
        attempted = {s["task"]["pick"] for s in result.get("segments") or [] if s.get("kind") == "vla" and isinstance(s.get("task"), dict)}
        attempted |= {f.get("name") for f in result.get("failed") or [] if f.get("kind") == "vla"}
        refused = result.get("accepted") is False and "VLA" in json.dumps(result.get("errors") or [], ensure_ascii=False)
        for t in plan.get("tasks") or []:
            name = t["pick"]
            if t.get("vla") and name not in self.completed and (name in attempted or refused):
                self.vla_disabled = {"name": name, "vla": t["vla"], "execution_id": execution_id,
                                     "error": str(self._event(name, result).get("error") or "")[:300]}
                self._log("vla_disabled", **self.vla_disabled)
                return

    def _plan_for(self, tasks: list, reserve=()) -> dict:
        """一次 do 的 plan：当前的物体登记（_objects：已放入的物体按所在格登记）、tasks，before 只保留 tasks 之内的先后关系。
        reserve：本次 do 之后才执行的 VLA 任务，以“已占用、不高出沿口”的物体预留其目标格（同 rb/vla.py 的 reservation）。"""
        plan = copy.deepcopy(self.plan)
        plan["objects"] = self._objects()
        plan["tasks"] = [copy.deepcopy(t) for t in tasks]
        names = {t["pick"] for t in tasks}
        if plan.get("before"):
            plan["before"] = [list(b) for b in plan["before"] if b[0] in names and b[1] in names]
        reg = tp.vla_registry()
        by_name = {o["name"]: o for o in self.plan["objects"]}
        for t in reserve:
            spec = reg.get(t["vla"]) or {}
            if spec.get("slot") is not None and t["place_in"] in by_name:
                plan["objects"].append({"name": f"vla_reserved_{t['vla']}", "point": list(by_name[t["place_in"]]["point"]),
                                        "inside": t["place_in"], "inside_slot": int(spec["slot"]), "height_cm": [0, 0]})
        return plan

    @staticmethod
    def _predecessors(name: str, before: list, rest: list, ran: set) -> list:
        """before 要求排在 name 之前、尚未执行的普通任务（含间接的先后关系），按 tasks 的顺序。"""
        need, stack = set(), [name]
        rest_names = {t["pick"] for t in rest}
        while stack:
            cur = stack.pop()
            for a, b in before:
                if b == cur and a in rest_names and a not in ran and a not in need:
                    need.add(a)
                    stack.append(a)
        return [t for t in rest if t["pick"] in need]

    def _vla_fallback_task(self, task: dict, failed: list, called: bool) -> dict | None:
        """失败或未调用（VLA 已停用）的 VLA 任务按登记表的 fallback 处理："code" 返回去掉 vla 与目标格的程序抓取任务（目标格由程序
        重新分配，与实验一相同；之后该物体的当前任务即为它）；其余（平板）记为终止失败、不进入 Agent 恢复，返回 None。
        未调用的物体在 failed 中补一条失败（trigger VLA_DISABLED），并记入失败历史。"""
        name, vid = task["pick"], task["vla"]
        if called:
            ev = next((f for f in failed if f.get("name") == name), {})
            failure = {"failure_type": ev.get("failure_type"), "trigger": ev.get("trigger"), "error": str(ev.get("error") or "")[:300]}
        else:
            failure = {"failure_type": signals.UNKNOWN, "trigger": VLA_DISABLED,
                       "error": f"本次实验中 {self.vla_disabled['name']} 的 VLA 已失败，不再调用 VLA（{name} 的 VLA 没有执行）"}
            self.failure_history.setdefault(name, []).append({"source": "scheduler", **failure, "details": {"vla": vid}})
        if (tp.vla_registry().get(vid) or {}).get("fallback") != "code":
            self.terminal_failed.add(name)
            if not called:
                failed.append({"name": name, "kind": "vla", "terminal": True, **failure, "details": {"vla": vid}})
            self._log("vla_failed_no_fallback", name=name, vla=vid, failure=failure, called=called)
            return None
        fb = {k: v for k, v in task.items() if k not in ("vla", "slot", "slots")}
        self.current_tasks[name] = copy.deepcopy(fb)
        self.vla_fallbacks[name] = {"vla": vid, "failure": failure, "ok": None, "called": called}
        return fb

    def _run_phased(self, tasks: list, recovery_mode: str | None = None, fallback: bool = True) -> dict:
        """执行 tasks。实验二（允许 VLA、实际执行）中 tasks 含 VLA 任务时分两个阶段（2026-12-03 用户要求“先把 VLA 的物品跑完，再进行
        其它”与“调用过一次 VLA 后，失败就别调用了”）：
          阶段 1：VLA 任务按 tasks 的顺序逐项执行，每项一次 do（V0 / V1 的完成判定在该次 do 内完成）。before 要求先于某项 VLA 任务
                  搬走的普通任务（例如压在平板上的物体）放进该次 do、排在它之前，其后的 VLA 任务的目标格在该次 do 中预留。
                  某项 VLA 任务失败（_check_vla_failed）后停用 VLA：其后的 VLA 任务不再调用。
          失败或未调用的 VLA 任务（fallback=True，即 plan 分配给 VLA 的任务）按登记表的 fallback 处理（_vla_fallback_task）：
                  "code" 转为程序抓取、并入阶段 2（每件至多回退一次）；平板记为终止失败。fallback=False（Agent 选择的 VLA）不回退，
                  失败照常交给本条件的恢复。
          阶段 2：其余普通任务与回退任务一次 do（目标格由程序统一分配、执行顺序由程序决定），恢复方式同 recovery_mode。
          vla_replan（run_task.sh --vla 的缺省）：plan 分配给 VLA 的任务（fallback=True）失败即返回，不回退、不执行阶段 2，
                  vla_replan_stop 记录失败的物体（run 随即结束，剩余物体由 run_task.sh 确认后重新规划）。
        已放入的物体（含 VLA 放入的）在后续各次 do 中按所在格登记（_objects）。某次 do 带执行错误（含安全停止：error 带 holding）时
        不再继续，未执行的任务留给本条件的恢复。不含 VLA 任务、不允许 VLA 或只规划时为一次 do（与此前相同）。
        返回合并后的结果：completed、failed / skipped（每件物体只保留最近一次 do 的失败）、error（最近一次 do 的）、executions。"""
        vla_tasks = [t for t in tasks if t.get("vla")]
        if not (self.execute and self.allow_vla and vla_tasks):
            return self._execute(self._plan_for(tasks), recovery_mode)
        names = {t["pick"] for t in tasks}
        before = [tuple(b) for b in self.plan.get("before") or [] if b[0] in names and b[1] in names]
        rest = [t for t in tasks if not t.get("vla")]
        merged = {"accepted": True, "completed": [], "failed": [], "skipped": [], "error": None, "executions": [],
                  "recovery_mode": recovery_mode or self.modes.get(self.condition, "internal")}

        def absorb(res: dict, run: list) -> None:
            done = list(res.get("completed") or [])
            seen = {f.get("name") for f in self._events(res)} | set(done)
            merged["completed"] += [n for n in done if n not in merged["completed"]]
            merged["failed"] = [f for f in merged["failed"] if f.get("name") not in seen] + list(res.get("failed") or [])
            merged["skipped"] = [f for f in merged["skipped"] if f.get("name") not in seen] + list(res.get("skipped") or [])
            merged["error"] = res.get("error")
            merged["executions"].append({"tasks": [t["pick"] for t in run], "accepted": res.get("accepted"), "completed": done,
                                         "failed": [f.get("name") for f in self._events(res)], "error": res.get("error")})

        ran, fb_tasks = set(), {}
        for i, t in enumerate(vla_tasks):
            name = t["pick"]
            called = False
            if self.vla_disabled is None:
                pre = self._predecessors(name, before, rest, ran)
                ran.update(p["pick"] for p in pre)
                later = vla_tasks[i + 1:] if pre else []
                self._log("vla_phase", phase=1, tasks=[p["pick"] for p in pre] + [name])
                res = self._execute(self._plan_for(pre + [t], reserve=later), recovery_mode)
                absorb(res, pre + [t])
                if res.get("error"):
                    self._log("vla_phase_stopped", phase=1, name=name, error=res.get("error"))
                    return merged
                if name in self.completed:
                    continue
                if self.vla_disabled is None:     # 没有执行到该 VLA 任务（do 在之前的段停止）：不是 VLA 失败，留给本条件的恢复
                    continue
                called = True
                if fallback and self.vla_replan:
                    self.vla_replan_stop = dict(self.vla_disabled)
                    self._log("vla_replan_requested", **self.vla_replan_stop, completed=sorted(self.completed),
                              not_run=[x["pick"] for x in tasks if x["pick"] not in self.completed and x["pick"] != name])
                    return merged
            if fallback and name not in self.vla_fallbacks and name not in self.terminal_failed:
                fb = self._vla_fallback_task(t, merged["failed"], called)
                if fb is not None:
                    fb_tasks[name] = fb
        p2 = [fb_tasks[t["pick"]] if t.get("vla") else t for t in tasks
              if (t["pick"] in fb_tasks) or (not t.get("vla") and t["pick"] not in ran)]
        if not p2:
            return merged
        fb_names = [n for n in (t["pick"] for t in p2) if n in fb_tasks]
        if fb_names:
            self._log("vla_fallback_start", names=fb_names, recovery_mode=merged["recovery_mode"],
                      vla={n: self.vla_fallbacks[n]["vla"] for n in fb_names}, called={n: self.vla_fallbacks[n]["called"] for n in fb_names})
        self._log("vla_phase", phase=2, tasks=[t["pick"] for t in p2])
        try:
            res = self._execute(self._plan_for(p2), recovery_mode)
        except SailError as exc:
            if fb_names:
                self._log("vla_fallback_end", names=fb_names, ok=False, error=str(exc))
            raise
        absorb(res, p2)
        for n in fb_names:
            self.vla_fallbacks[n]["ok"] = n in self.completed
        if fb_names:
            self._log("vla_fallback_end", names=fb_names, completed=[n for n in fb_names if n in self.completed],
                      failed=[n for n in fb_names if n not in self.completed], error=res.get("error"))
        return merged

    def _objects(self) -> list:
        out = []
        for obj in self.plan["objects"]:
            name = obj["name"]
            if name in self.moved:
                if self.moved[name] is not None:
                    out.append(copy.deepcopy(self.moved[name]))
            else:
                out.append(copy.deepcopy(obj))
        return out

    def _single_plan(self, task: dict) -> dict:
        plan = {"objects": self._objects(), "tasks": [copy.deepcopy(task)]}
        if self.plan.get("instruction") is not None:
            plan["instruction"] = self.plan["instruction"]
        errors = tp.validate(plan) + tp.unsupported(plan)
        if errors:
            raise SailError("恢复动作生成了不支持的 plan：" + "；".join(errors))
        return plan

    def _task(self, name: str) -> dict:
        if name in self.current_tasks:
            return copy.deepcopy(self.current_tasks[name])
        for task in self.plan["tasks"]:
            if task.get("pick") == name:
                return copy.deepcopy(task)
        raise SailError(f"找不到物体 {name} 对应的任务")

    @staticmethod
    def _event(name: str, result: dict) -> dict:
        candidates = [x for x in result.get("failed") or [] if x.get("name") == name]
        if candidates:
            return candidates[-1]
        err = result.get("error")
        if isinstance(err, dict) and err.get("name") == name:
            return err
        errors = result.get("errors") or ["执行器未放入该物体"]
        return {"name": name, "error": str(errors), "failure_type": "predispatch_recheck_failed", "kind": "other",
                "terminal": True, "trigger": "internal_recovery_exhausted", "details": {}}

    @staticmethod
    def _events(result: dict) -> list:
        out = {}
        for item in result.get("failed") or []:
            if item.get("name"):
                out[item["name"]] = item
        # 两条臂都够不到而跳过的物体（skipped，执行器没有为它们给出 failed）：按原因归为带类型失败。rb_server 已给出 failed 的物体
        # （例如 precheck 被拒绝时 skipped 与 failed 列出同一批物体，failed 为 precheck_rejected）以执行器的为准，不覆盖
        for item in result.get("skipped") or []:
            name = item.get("name")
            if not name or name in out:
                continue
            reason = item.get("reason") or item.get("error") or "执行前检查未通过"
            # 选臂预检（poses.grasp_reachable）的原因自 2026-12-01 起按类别计数（“各接近姿态的抓取位都不可行（N 个候选：运动学无解 …、
            # TCP 单次位移超过上限 …）”），不再含“逆解”二字：按“接近姿态”同样归为接近不可行
            out[name] = {"name": name, "error": reason, "kind": "plan", "terminal": True,
                         # once（条件 d）：两条臂都够不到，没有可用的当场恢复
                         "trigger": ("first_typed_failure" if result.get("recovery_mode") in ("immediate", "once", "abc_first", "abc_once")
                                     else "internal_recovery_exhausted"),
                         "failure_type": "approach_path_infeasible" if any(x in reason for x in ("工作空间", "逆解", "可达", "接近姿态"))
                         else "grasp_segment_infeasible",
                         "details": {"arms": item.get("arms"), "stage": result.get("stage") or "precheck"}}
        err = result.get("error")
        if isinstance(err, dict) and err.get("name"):
            out.setdefault(err["name"], err)
        return list(out.values())

    def _upright_against_rule(self, name: str, task: dict, task_patch: dict) -> Optional[str]:
        """Agent 的 replan.task 写的 upright 与目标托盘模型的放置规则（rb/dest_models/<模型>.json 的 place_rules，dest_model.place_rule）
        相反时返回说明，否则 None。plan 的 upright 在 rb 中优先于放置规则（用户可以据此改变规则），Agent 的恢复动作不能这样做：
        2026-12-01 14:35 实机，纸巾包按偏低的高度算得过宽、规则又不许立起而没有放入，Agent 的 replan 写了 "upright": true，
        纸巾包被立起放进 2 号格（抬起倾角 45°、搬运关节合计 385°，落定后顶端 17 cm），正是规则禁止的结果。"""
        up = task_patch.get("upright")
        if up is None:
            return None
        obj0 = next((o for o in self.plan.get("objects") or [] if o.get("name") == name), {})
        if up is True and obj0.get("round"):
            # 2026-12-01 20:17 实机：直立的水瓶被写了 "upright": true，rb 只在立起放入的格中选，两次调用都没有抓取
            return (f"{name} 是圆形物体（round），按桌面上的姿态放入；upright 只用于把平躺的扁长物体转成长边竖直，不要写 upright: true")
        box = next((o for o in self.plan.get("objects") or [] if o.get("name") == task.get("place_in")), None)
        obj = next((o for o in self.plan.get("objects") or [] if o.get("name") == name), {})
        if not box or not box.get("model"):
            return None
        try:
            rule = dest_model.place_rule(dest_model.load(box["model"]), name, obj.get("text"))
        except Exception:  # noqa: BLE001  （模型文件读不到：不据此拒绝）
            return None
        if rule is None or rule.get("upright") is None or bool(up) == rule["upright"]:
            return None
        return (f"{box['model']} 的放置规则限定 {name} {'必须立起' if rule['upright'] else '不得立起'}（{rule.get('why') or ''}），"
                f"replan.task 不能把 upright 改成 {str(bool(up)).lower()}；可改格（slot）、改抓取提示，或放弃")

    def _invalid(self, name: str, msg: str, **details) -> dict:
        """Agent 的动作本身无效：不执行，作为带类型失败（agent_action_invalid）反馈给 Agent，在调用预算内重新决策。"""
        return {"ok": False, "terminal": False, "error": msg,
                "failure": {"name": name, "kind": "agent", "failure_type": "agent_action_invalid", "terminal": False,
                            "error": msg, "details": {"error": msg, **details}}}

    def _retry(self, name: str, task: dict) -> dict:
        try:
            plan = self._single_plan(task)
        except SailError as exc:
            return self._invalid(name, str(exc))
        try:
            result = self._execute(plan, AGENT_RECOVERY_MODE)
        except SailError as exc:
            return {"ok": False, "terminal": True, "error": str(exc)}
        if name in (result.get("completed") or []):
            return {"ok": True, "result": result}
        failure = self._event(name, result)
        holding = isinstance(result.get("error"), dict) and result["error"].get("holding")
        return {"ok": False, "terminal": bool(holding), "failure": failure, "result": result}

    def _move_blocker(self, name: str, task: dict, params: dict) -> dict:
        blocker = params.get("blocker")
        dest = params.get("place_in")
        if blocker not in {o["name"] for o in self.plan["objects"]} or dest not in {o["name"] for o in self.plan["objects"]}:
            return self._invalid(name, "move_blocker 需要已登记的 blocker 与 place_in",
                                 registered=[o["name"] for o in self.plan["objects"]])
        move = {"pick": blocker, "place_in": dest}
        if params.get("slot") is not None:
            move["slot"] = params["slot"]
        try:
            plan = self._single_plan(move)
        except SailError as exc:
            return self._invalid(name, str(exc))
        try:
            result = self._execute(plan, AGENT_RECOVERY_MODE)
        except SailError as exc:
            return {"ok": False, "terminal": True, "error": str(exc)}
        if blocker not in (result.get("completed") or []):
            return {"ok": False, "terminal": True, "failure": self._event(blocker, result)}
        return self._retry(name, task)

    def _reference_files(self) -> dict:
        """条件 a（全程直控）的参考文件：rb_server 当前加载的标定文件全文、TCP 偏移、Nero 与夹爪 URDF 全文（读取失败的项省略）。只读一次。"""
        if getattr(self, "_refs", None) is not None:
            return self._refs
        refs: dict = {}
        try:
            info = self.transport({"cmd": "ping"}) or {}
        except SailError:
            info = {}
        calib = info.get("calib") if isinstance(info, dict) else None
        if calib and Path(calib).is_file():
            refs[Path(calib).name] = Path(calib).read_text(encoding="utf-8")
        if isinstance(info, dict) and info.get("tcp_link7"):
            refs["tcp_link7"] = {"tcp_link7_m": info["tcp_link7"], "source": info.get("tcp_source")}
        try:
            import importlib.util
            spec = importlib.util.find_spec("robot_utils")
            root = Path(spec.origin).resolve().parents[2] if spec and spec.origin else None
        except Exception:  # noqa: BLE001
            root = None
        for rel in self.direct_urdfs:
            f = Path(rel) if Path(rel).is_absolute() or root is None else root / rel
            if f.is_file():
                refs[f.name] = f.read_text(encoding="utf-8")
        try:                                    # robot_utils 的碰撞模型与基本参数（条件 a 的 Agent 据此自行避障）
            ri = self.transport({"cmd": "ru_info"}) or {}
        except SailError:
            ri = {}
        if isinstance(ri, dict):
            if ri.get("collision"):
                refs["collision_model"] = {"说明": COLLISION_NOTE, "collision": ri["collision"]}
            refs["robot_params"] = {k: ri[k] for k in ("max_speed", "default_speed", "gripper_max_width_m") if k in ri}
        self._refs = refs
        self._log("direct_reference_files", files=sorted(refs), saved=self._write_io("direct_reference_files.json", refs))
        return refs

    def _write_io(self, name: str, data) -> str:
        """交给 Agent 的输入、Agent 的最终输出（条件 a 另有思考内容）另存到 <out>/agent_io/（事件日志只记文件名）；返回相对 out 的路径。"""
        d = self.out / "agent_io"
        d.mkdir(exist_ok=True)
        f = d / name
        f.write_text(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        return str(f.relative_to(self.out))

    def _ask_agent(self, stem: str, messages: list, io: dict, images: dict | None = None, request: dict | None = None,
                   **decide_kw) -> tuple[dict, dict]:
        """调用 Agent 的唯一入口：交给 Agent 的输入存为 agent_io/<stem>_request.json（缺省为 messages 全文，base64 图像换成占位、
        来源见 images；request 给出时改存 request），最终输出原文存为 <stem>_response.txt。两个文件的路径写入 io（Agent 不可用而
        抛出异常时请求文件也已写入），由调用方记入事件日志。decide_kw：原样传给 agent.decide（VLA 周期监测的 cache_key、reasoning_effort、thinking）。"""
        if request is None:
            request = {"messages": gp.loggable_messages(messages), "images": images}
        io["request_file"] = self._write_io(f"{stem}_request.json", request)
        try:
            return self.agent.decide(messages, **decide_kw)
        finally:
            output = getattr(self.agent, "last_output", None)
            if isinstance(output, str):
                io["response_file"] = self._write_io(f"{stem}_response.txt", output)

    @staticmethod
    def _image_sources(obs: dict, head_size=None) -> dict:
        """消息中各相机图像的来源（请求文件的 images）：原图路径与发送尺寸（head_size 给出时头部图像按它缩放，其余按原尺寸）。"""
        out = {}
        for cam in CAMERAS:
            f = obs["files"].get(cam) or {}
            if f.get("raw"):
                size = head_size if cam == "head" and head_size is not None else f.get("size")
                out[cam] = {"path": f["raw"], "sent_size": list(size) if size else None}
        return out

    @staticmethod
    def _io_name(name: str) -> str:
        return re.sub(r"[^0-9A-Za-z_.-]+", "_", str(name))

    @staticmethod
    def _joint_state(state: dict) -> dict:
        """条件 a 的状态：只保留各臂关节角、夹爪开合与读数、急停状态，去掉程序算出的位姿与 TCP。"""
        out = {}
        for arm, st in (state or {}).items():
            if not isinstance(st, dict):
                continue
            g = st.get("gripper") if isinstance(st.get("gripper"), dict) else {}
            out[arm] = {k: v for k, v in {"joints_rad": st.get("joints"), "gripper_open": st.get("gripper_open"),
                                          "gripper_width_m": st.get("gripper_width_m"), "gripper_force_n": g.get("force_n"),
                                          "estop": st.get("estop")}.items() if v is not None}
        return out

    def _direct(self, goal: str, max_steps: int | None = None, time_budget_s: float | None = None,
                independent: bool = False) -> dict:
        """受限直控。independent=True（条件 a）：Agent 独立完成，只给图像、关节角、夹爪与参考文件（标定、URDF），
        工具结果不回传程序算出的位姿；每一步另给已用 / 剩余时间、最近几步的理由与 Agent 自己写的 notes，思考内容另存到 agent_io/。
        independent=False（恢复动作 direct_control；2026-12-04 起 b、c 的动作表不含）维持原有信息。两种方式每一步的输入与最终输出都存到 agent_io/（见 _ask_agent）。
        返回值带本次直控的总用时 elapsed_s 与其中模型决策的用时 decide_s。"""
        steps = self.direct_max_steps if max_steps is None else min(self.direct_max_steps, int(max_steps))
        budget = self.direct_time_budget_s if time_budget_s is None else min(self.direct_time_budget_s, float(time_budget_s))
        t0 = time.time()
        history = []
        notes = None                # 条件 a：Agent 上一次写下的 notes（物体位置、尺寸等估计），下一步原样传回
        decide_s = 0.0

        def finish(**out) -> dict:
            return dict(out, elapsed_s=round(time.time() - t0, 1), decide_s=round(decide_s, 1))

        for step in range(steps):
            if time.time() - t0 >= budget:
                return finish(ok=False, terminal=True, error=f"直控时间预算用完（{budget:g} s）", steps=history)
            obs = self._observe()
            # 持续观察和工具反馈（实验文档条件 a）：最近几步的动作与工具结果 / 报错一并交给 Agent
            recent = [{"step": h_.get("step"), "action": (h_.get("action") or {}).get("action"),
                       "params": (h_.get("action") or {}).get("params"), "ok": h_.get("ok", True),
                       "error": h_.get("error"), "result": None if h_.get("error") else str(h_.get("result"))[:300]}
                      for h_ in history[-DIRECT_FEEDBACK_STEPS:]]
            if independent:
                # 带上各步的理由（其中有 Agent 当时算出的物体位置与朝向）：14:07 的 c 不带理由，Agent 每一步都从图像重新推算
                # （思考 15k~48k token），纸巾中心的估计在 ±2 cm 内来回变化
                for r_, h_ in zip(recent, history[-DIRECT_FEEDBACK_STEPS:]):
                    r_["reason"] = (h_.get("action") or {}).get("reason")
                elapsed = time.time() - t0
                images = {cam: (obs["files"].get(cam) or {}).get("size") for cam in CAMERAS if (obs["files"].get(cam) or {}).get("raw")}
                payload = {"goal": goal, "robot_state": self._joint_state(obs["state"]), "skill_card": DIRECT_CARD_C,
                           "images": images,
                           "time": {"elapsed_s": round(elapsed),
                                    "remaining_s": None if math.isinf(budget) else round(max(0.0, budget - elapsed))},
                           "remaining_steps": steps - step, "recent_steps": recent, "notes": notes,
                           "reference_files": self._reference_files()}
                system = ("你独立控制一台桌面双臂机器人完成任务，只能通过 robot_utils 的机械臂接口（skill_card.tools）直接控制。"
                          "没有任何现成的感知或抓取程序可用，也看不到任何其他代码：物体位置、抓取位姿都要你依据图像、"
                          "关节角与 reference_files 中的标定文件、URDF 和碰撞模型自行计算。每一步只输出 {action, params, reason, notes}；"
                          f"action 为 {'/'.join(DIRECT_CARD_C['tools'])}。notes 可选：需要跨步保留的信息（物体位置、尺寸与朝向的估计、"
                          "后续计划），下一步在 notes 字段原样传回；不输出 notes 时保留上一次的内容。")
            else:
                payload = {"goal": goal, "robot_state": obs["state"], "skill_card": DIRECT_CARD, "remaining_steps": steps - step,
                           "recent_steps": recent}
                system = "每一步只输出 {action, params, reason}；action 为 snap/move_tcp/move_rel/gripper/done/give_up。"
            content = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, default=str)}]
            for cam in CAMERAS:
                raw = (obs["files"].get(cam) or {}).get("raw")
                if raw:
                    if independent:
                        content.append({"type": "text", "text": f"{cam} 相机图像（原始分辨率 {images.get(cam)}）"})
                    content.append({"type": "image_url", "image_url": {"url": gp.image_url(Path(raw)), "detail": "high"}})
            messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
            self.call_counts["direct"] = self.call_counts.get("direct", 0) + 1
            stem = f"direct{self.call_counts['direct']:02d}"
            io = {}
            request = None
            if independent:          # 交给 Agent 的完整文本（参考文件全文只在 direct_reference_files.json 保存一次）
                request = {"system": system, "payload": dict(payload, reference_files=sorted(payload["reference_files"])),
                           "images": {cam: (obs["files"].get(cam) or {}).get("raw") for cam in CAMERAS}}
            t_decide = time.time()
            try:
                action, meta = self._ask_agent(stem, messages, io, images=self._image_sources(obs), request=request)
            except (SailError, OSError) as exc:
                decide_s += time.time() - t_decide
                self._log("agent_unavailable", goal=goal, error=str(exc), **io)
                return finish(ok=False, terminal=True, error=str(exc), steps=history)
            decide_s += time.time() - t_decide
            reasoning = getattr(self.agent, "last_reasoning", None) if independent else None
            if reasoning:
                io.update(reasoning_file=self._write_io(f"{stem}_reasoning.txt", reasoning), reasoning_chars=len(reasoning))
            self._log("direct_action", step=step + 1, action=action, seconds=round(time.time() - t_decide, 3), **io, **meta)
            name, params = action["action"], action["params"]
            if independent and action.get("notes") is not None:
                notes = action["notes"]
            if name == "done":
                return finish(ok=True, steps=history + [action])
            if name == "give_up":
                return finish(ok=False, terminal=True, gave_up=True, steps=history + [action])
            tools = (DIRECT_CARD_C if independent else DIRECT_CARD)["tools"]
            if name not in tools or name in ("done", "give_up"):
                msg = f"非法直控动作 {name}；可用：{sorted(tools)}"
                history.append({"step": step + 1, "action": action, "ok": False, "error": msg})
                self._log("direct_tool_error", step=step + 1, action=name, error=msg)
                continue
            if independent:
                bad = sorted(set(params) - set(k for k in tools[name] if k != "说明"))
                if bad:                                         # 未知参数：不下发，避免控制器的 Python 报错带出内部函数名
                    msg = f"{name} 没有参数 {bad}；可用：{sorted(k for k in tools[name] if k != '说明')}"
                    history.append({"step": step + 1, "action": action, "ok": False, "error": msg})
                    self._log("direct_tool_error", step=step + 1, action=name, error=msg)
                    continue
                req = {"cmd": DIRECT_C_COMMANDS[name], **params}
                if name in DIRECT_C_MOTIONS:
                    req["execute"] = self.execute
            else:
                req = {"cmd": name, **params}
                if name.startswith("move_") or name == "gripper":
                    req["execute"] = self.execute
            try:
                result = self.transport(req)
            except SailError as exc:
                msg = str(exc)
                if any(w in msg for w in SAFETY_WORDS):
                    self._log("direct_safety_stop", step=step + 1, action=name, error=msg)
                    return finish(ok=False, terminal=True, safety=True, error=msg, steps=history)
                # 工具报错（越界、不可达等）不终止直控：作为反馈交给 Agent 调整（条件 a：去掉服务名 / 仓库名 / 内部指令名）
                history.append({"step": step + 1, "action": action, "ok": False,
                                "error": scrub_for_agent(msg, name) if independent else msg})
                self._log("direct_tool_error", step=step + 1, action=name, error=msg)
                continue
            if independent and isinstance(result, dict):     # 条件 a：Agent 只收到白名单字段，日志另记 agent_result
                seen = {k: result[k] for k in DIRECT_C_RESULT_KEYS if k in result}
                self._log("direct_tool_result", step=step + 1, action=name, result=result, agent_result=seen)
                result = seen
            else:
                self._log("direct_tool_result", step=step + 1, action=name, result=result)
            history.append({"step": step + 1, "action": action, "ok": True, "result": result})
        return finish(ok=False, terminal=True, error=f"直控步数用完（{steps} 步）", steps=history)

    def _dispatch(self, name: str, action: dict, task: dict, failure: dict | None = None) -> dict:
        kind, params = action["action"], action["params"]
        if kind == "give_up":
            return {"ok": False, "terminal": True, "reason": params.get("reason") or action.get("reason")}
        if kind == "direct_control" and "direct_control" not in self._action_menu():
            return self._invalid(name, "恢复不使用直控：direct_control 不可用", allowed=sorted(self._action_menu()))
        if kind == "direct_control":
            goal = params.get("goal") or f"{self.plan.get('instruction') or '完成当前任务'}；当前物体：{name}"
            outcome = self._direct(goal, params.get("max_steps"), params.get("time_budget_s"))
            if not outcome.get("safety"):
                self._home_if_free("after_direct_control")     # 直控结束后机械臂停在 Agent 最后移到的位置：空载时回 home
            if outcome.get("ok") or outcome.get("safety") or outcome.get("gave_up"):
                return outcome
            # 直控没有完成（步数 / 时间用完）：作为带类型失败反馈给 Agent，在调用预算内重新决策
            msg = outcome.get("error") or "直控没有完成"
            return dict(outcome, terminal=False, failure={
                "name": name, "kind": "agent", "failure_type": "direct_control_incomplete", "terminal": False, "error": msg,
                "details": {"error": msg, "steps": [{"action": (h_.get("action") or {}).get("action"), "ok": h_.get("ok", True),
                                                     "error": h_.get("error")} for h_ in (outcome.get("steps") or [])[-DIRECT_FEEDBACK_STEPS:]]}})
        current = copy.deepcopy(task)
        others: dict = {}                                   # replan.other_objects：不搬运的物体 → 修改（见 _patch_others）
        if kind == "change_slot":
            if params.get("place_in") is not None:
                current["place_in"] = params["place_in"]
                if params.get("slot") is None:
                    current.pop("slot", None)
            if params.get("slot") is not None:
                current["slot"] = params["slot"]
            current.pop("vla", None)
        elif kind in ("operation_skill", "vla_skill"):
            if not self._vla_usable():
                return self._invalid(name, f"{self._no_vla()}：operation_skill 不可用", allowed=sorted(self._action_menu()))
            current["vla"] = params.get("skill") or params.get("vla")
            current.pop("slot", None)
            if params.get("place_in") is not None:
                current["place_in"] = params["place_in"]
        elif kind == "replan":
            task_patch = params.get("task") or {}
            if set(task_patch) - tp.TASK_KEYS:
                return self._invalid(name, f"replan.task 含未知字段 {sorted(set(task_patch) - tp.TASK_KEYS)}",
                                     allowed=ACTION_FIELDS["replan.task"])
            if task_patch.get("vla") and not self._vla_usable():
                return self._invalid(name, f"{self._no_vla()}：replan.task 不能写 vla", allowed=sorted(self._action_menu()))
            why_up = self._upright_against_rule(name, dict(current, **task_patch), task_patch)
            if why_up:
                return self._invalid(name, why_up)
            current.update(task_patch)
            obj_patch = params.get("object") or {}
            if set(obj_patch) - tp.OBJECT_KEYS:
                return self._invalid(name, f"replan.object 含未知字段 {sorted(set(obj_patch) - tp.OBJECT_KEYS)}",
                                     allowed=ACTION_FIELDS["replan.object"])
            if "point" in obj_patch:
                pt = obj_patch["point"]
                if not (isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(v, (int, float)) and 0 <= v <= gp.NORM_SCALE for v in pt)):
                    return self._invalid(name, f"replan.object.point 须为当前头部图像（1000×1000）上的 0–1000 坐标 [x, y]，收到 {pt!r}")
                w, h = gp.HEAD_SIZE
                obj_patch = dict(obj_patch, point=[min(round(pt[0] * w / gp.NORM_SCALE), w - 1), min(round(pt[1] * h / gp.NORM_SCALE), h - 1)])
            if params.get("other_objects") is not None:
                others, why_o = self._patch_others(name, params["other_objects"])
                if why_o:
                    return self._invalid(name, why_o, allowed=ACTION_FIELDS["replan.other_objects"])
            fit = self._gripper_fit(name)
            ftype = (failure or {}).get("failure_type")
            cur = next((o for o in self.plan["objects"] if o["name"] == name), {})
            if obj_patch.get("grasp") == "pinch" and cur.get("grasp") != "pinch" and fit is not None and fit["fits_whole"] \
                    and ftype not in PINCH_FAILURES:
                # 整体夹得住的物体因放置 / 搬运等与夹持无关的失败改为捏取：去掉捏取（其余修改照常执行），见 PINCH_FAILURES
                obj_patch = {k: v for k, v in obj_patch.items() if k not in ("grasp", "pinch_width_cm", "pinch_depth_cm")}
                self._log("pinch_dropped", name=name, failure_type=ftype, footprint_cm=fit["footprint_cm"],
                          reason="物体整体夹得住，失败与夹持方式无关：不改为捏取")
            for obj in self.plan["objects"]:
                if obj["name"] == name:
                    obj.update(obj_patch)
                elif obj["name"] in others:
                    self._log("other_object_patched", name=name, object=obj["name"], old={k: obj.get(k) for k in others[obj["name"]]},
                              new=others[obj["name"]])
                    obj.update(others[obj["name"]])
        elif kind == "move_blocker":
            return self._move_blocker(name, current, params)
        else:
            return self._invalid(name, f"未知恢复动作 {kind}", allowed=sorted(self._action_menu()))
        self.current_tasks[name] = copy.deepcopy(current)
        out = self._retry(name, current)
        res = out.get("result") or {}
        if others and res and (res.get("accepted", True) or res.get("stage") == "precheck"):
            # 改正后的 do 通过了登记阶段（resolve 之后才有 precheck）：这些物体已按新的 point / text 登记，见 fixed_others
            self.fixed_others.update(others)
        return out

    @staticmethod
    def _fixed_cause(name: str, failure: dict, fixed: set) -> list:
        """failure 是运动之前的拒绝（trigger rejected），各条错误都点名 fixed 中的物体、没有点名 name 本身时，返回这些物体（拒绝的原因
        都已改正，见 fixed_others）；否则返回空列表。2026-12-04：托盘位姿不可信时 do 被拒绝，全部任务物体各得到一条同样的失败。"""
        if failure.get("trigger") != "rejected" or not fixed:
            return []
        errs = [str(e) for e in (failure.get("details") or {}).get("errors") or [failure.get("error") or ""]]
        if any(e.startswith(f"{name}：") for e in errs):
            return []
        hit = [[n for n in fixed if e.startswith(f"{n}：")] for e in errs]
        return sorted({n for h in hit for n in h}) if all(hit) else []

    def _recover(self, name: str, failure: dict) -> bool:
        """终止失败逐件交给 Agent（b：首次带类型失败；c：首轮 Code 返回后）。Agent 的动作未成功时（含动作本身无效），把结果作为新的
        带类型失败反馈给 Agent、在调用预算内再次决策；give_up、安全停止、Agent 不可用时终止。"""
        task = self._task(name)
        attempts: list = []
        while self.call_counts.get(name, 0) < self.max_calls_per_item:
            # 拍摄观察图像之前让空爪的臂回 home（夹着物体的臂不移动）：b 的首次失败即停（immediate）与 c 的首轮执行之后，
            # 机械臂可能停在物体上方。2026-12-04 18:30 右臂停在眼镜盒上方遮挡头部相机，之后的 do 全部在登记阶段被拒绝
            self._home_if_free("before_observe")
            obs = self._observe()
            action = self._decide(obs, name, failure, task, attempts)
            if action is None:
                self._log("recovery_end", name=name, ok=False, reason="agent_unavailable")
                return False
            # Agent 的决策先记入失败历史（排在它引起的 Code 执行之前），执行后补上结果
            entry = {"source": "agent", "call": self.call_counts.get(name, 0), "action": action.get("action"),
                     "params": action.get("params"), "reason": action.get("reason")}
            self.failure_history.setdefault(name, []).append(entry)
            outcome = self._dispatch(name, action, task, failure)
            entry.update(ok=bool(outcome.get("ok")), error=outcome.get("error") or (outcome.get("failure") or {}).get("error"),
                         failure_type=(outcome.get("failure") or {}).get("failure_type"))
            self._log("recovery_action_result", name=name, action=action["action"], ok=outcome.get("ok"),
                      error=outcome.get("error"), failure=outcome.get("failure"))
            if outcome.get("ok"):
                self.completed.add(name)
                if action["action"] == "direct_control":
                    self.moved[name] = None
                self._log("recovery_end", name=name, ok=True)
                return True
            if outcome.get("terminal"):
                self._log("recovery_end", name=name, ok=False, reason=outcome.get("error") or outcome.get("reason"))
                return False
            failure = outcome.get("failure") or failure
            attempts.append({"call": self.call_counts.get(name, 0), "action": action.get("action"), "params": action.get("params"),
                             "reason": action.get("reason"), "ok": False, "error": outcome.get("error") or failure.get("error"),
                             "failure_type": failure.get("failure_type")})
            if self.call_counts.get(name, 0) < self.max_calls_per_item:
                self._log("recovery_reintervene", name=name, calls=self.call_counts.get(name, 0), max_calls=self.max_calls_per_item,
                          failure_type=failure.get("failure_type"), error=outcome.get("error") or failure.get("error"))
            task = self._task(name)
        self._log("recovery_end", name=name, ok=False, reason="agent_call_budget_exhausted")
        return False

    def _batch_messages(self, obs: dict, remaining: list, failures: dict) -> list:
        """条件 c 的整体重新规划（--agent-scope batch，_recover_all）的消息：全部物体与任务的状态、各剩余物体的失败原因与此前的内部尝试、容器格位的占用、
        机器人状态与三路图像。"""
        objs = []
        for o in self.plan["objects"]:
            o2 = copy.deepcopy(o)
            if isinstance(o2.get("point"), (list, tuple)) and len(o2["point"]) == 2:
                o2["point"] = self._to_norm(o2["point"])
            objs.append(o2)
        tasks = [copy.deepcopy(self.current_tasks.get(t["pick"], t)) for t in self.plan["tasks"]]
        payload = {
            "instruction": self.plan.get("instruction"), "objects": objs, "tasks": tasks, "remaining": remaining,
            "task_status": self._task_status(None), "robot_state": obs["state"], "containers": self._containers(),
            "skill_cards": {"code_policy": CODE_CARD, **({"vla": self._skill_cards().get("vla")} if self._vla_usable() else {})},
            "action_menu": BATCH_ACTION_MENU, "action_fields": ACTION_FIELDS, "action_field_guide": FIELD_GUIDE,
            "coordinates": ("头部图像以 1000×1000 发送；objects[].point 与 replan_all.objects[].point 都是该图上的 0–1000 坐标 [x, y]（原点左上，"
                            "x 向右、y 向下）。objects[].point 是最近一次登记的位置，物体可能已被移动：给出 point 时按当前头部图像重新确定。"
                            "失败说明文字中的“头部图像像素”指 1280×960 原图"),
            "intervention": {"this_call": 1, "max": BATCH_INTERVENTIONS,
                             "note": ("这是本次任务唯一一次介入：程序已按原计划（含内部的重试、换臂、顶 / 侧抓切换）处理完桌面上的全部物体，"
                                      "remaining 中的物体仍没有放入。请依据图像与失败原因整体重新规划这些物体；程序按你的计划对每件物体再抓取一次"
                                      "（不再重试、不换臂），再失败即为任务失败，不再询问")},
        }
        if self.message_mode == "typed":
            payload["failures"] = {n: {"failure": failures.get(n), "failure_history": self.failure_history.get(n, [])} for n in remaining}
        else:
            payload["failures"] = {n: {"failure": {"stopped": True}} for n in remaining}
        text = json.dumps(payload, ensure_ascii=False, default=str)
        content = [{"type": "text", "text": "只输出一个 JSON：{action, params, reason}。action 为 replan_all 或 give_up。\n" + text}]
        for cam in CAMERAS:
            raw = (obs["files"].get(cam) or {}).get("raw")
            if raw:
                content.append({"type": "text", "text": cam + ("（1000×1000，坐标 0–1000）" if cam == "head" else "")})
                size = gp.MODEL_HEAD_SIZE if cam == "head" else None
                content.append({"type": "image_url", "image_url": {"url": gp.image_url(Path(raw), size=size), "detail": "high"}})
        return [{"role": "system", "content": ("你是 SAIL 的整体重新规划器。程序已按原计划执行完毕，部分物体没有放入。依据图像、各物体的失败原因与容器占用，"
                                               "为剩余物体给出新的整体计划（顺序、目标格、立起与否、感知与抓取提示），只输出 JSON，不输出 Markdown。"
                                               "params 只用 action_menu 与 action_fields 列出的字段，取值按 action_field_guide；只有确认剩余物体都无法放入时"
                                               "才选 give_up。JSON 的引号、冒号、逗号一律用半角 ASCII 字符。")},
                {"role": "user", "content": content}]

    def _batch_plan(self, params: dict, remaining: list) -> tuple:
        """replan_all 的参数 → (新的 tasks 列表, 放弃的物体, 被忽略的字段说明)。无效的条目不执行、记入说明，其余照常采用（唯一的一次介入
        不因个别字段无效而作废）。没有列出的剩余物体按原任务再执行。"""
        notes, rem = [], set(remaining)
        names = {o["name"] for o in self.plan["objects"]}
        for patch in params.get("objects") or []:
            if not isinstance(patch, dict) or patch.get("name") not in names:
                notes.append(f"objects 中无效的条目 {patch!r}")
                continue
            bad = set(patch) - tp.OBJECT_KEYS
            p2 = {k: v for k, v in patch.items() if k in tp.OBJECT_KEYS and k != "name"}
            if bad:
                notes.append(f"{patch['name']}：忽略未知字段 {sorted(bad)}")
            if "point" in p2:
                pt = p2["point"]
                if isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(v, (int, float)) and 0 <= v <= gp.NORM_SCALE for v in pt):
                    w, h = gp.HEAD_SIZE
                    p2["point"] = [min(round(pt[0] * w / gp.NORM_SCALE), w - 1), min(round(pt[1] * h / gp.NORM_SCALE), h - 1)]
                else:
                    notes.append(f"{patch['name']}：忽略无效的 point {pt!r}")
                    p2.pop("point")
            for obj in self.plan["objects"]:
                if obj["name"] == patch["name"]:
                    obj.update(p2)
        skip = [n for n in (params.get("skip") or []) if n in rem]
        new_tasks, seen = [], set()
        for t in params.get("tasks") or []:
            if not isinstance(t, dict) or t.get("pick") not in rem or t["pick"] in seen or t["pick"] in skip:
                notes.append(f"tasks 中无效或重复的条目 {t!r}（只能规划 remaining 中的物体）")
                continue
            base = copy.deepcopy(self._task(t["pick"]))
            # 列出的任务不写 vla 即改由程序抓取（2026-12-03 18:13、18:33 Agent 说明“本轮不再用 VLA”并省略 vla，此前按补丁合并保留了原任务的 vla，
            # VLA 又执行了一次）
            base.pop("vla", None)
            patch = {k: v for k, v in t.items() if k in tp.TASK_KEYS and k != "pick"}
            if set(t) - tp.TASK_KEYS:
                notes.append(f"{t['pick']}：忽略未知字段 {sorted(set(t) - tp.TASK_KEYS)}")
            if patch.get("vla") and not self._vla_usable():
                notes.append(f"{t['pick']}：{self._no_vla()}，忽略 vla")
                patch.pop("vla")
            if patch.get("place_in") is not None and patch.get("slot") is None:
                base.pop("slot", None)
            why_up = self._upright_against_rule(t["pick"], dict(base, **patch), patch)
            if why_up:
                notes.append(f"{t['pick']}：{why_up}，忽略 upright")
                patch.pop("upright", None)
            base.update(patch)
            new_tasks.append(base)
            seen.add(t["pick"])
        for n in remaining:                                  # 没有列出、也没有放弃的剩余物体：按原任务再执行
            if n not in seen and n not in skip:
                new_tasks.append(copy.deepcopy(self._task(n)))
        return new_tasks, skip, notes

    def _recover_all(self, events: list) -> None:
        """条件 c 的 --agent-scope batch：初次执行后整体重新规划一次（见 BATCH_INTERVENTIONS），按新计划以 BATCH_RECOVERY_MODE 再执行一次；之后仍没有放入的
        物体记为终止失败。Agent 不可用、give_up 或计划无效时剩余物体都记为终止失败。"""
        names = [t["pick"] for t in self.plan["tasks"]]
        # 已记为终止失败的物体不再介入：实验二中 VLA 失败且登记为不回退的物体（平板，见 _vla_fallback_task）
        remaining = [n for n in names if n not in self.completed and n not in self.terminal_failed]
        if not remaining:
            return
        failures = {f["name"]: f for f in events if f.get("name")}
        self.call_counts["replan_all"] = self.call_counts.get("replan_all", 0) + 1
        self._home_if_free("before_observe")       # 同 _recover：拍摄前让空爪的臂回 home，避免机械臂遮挡头部相机
        obs = self._observe()
        self._log("recovery_batch_start", remaining=remaining)
        t0 = time.time()
        io = {}
        try:
            action, meta = self._ask_agent(f"replan_all_{self.call_counts['replan_all']:02d}", self._batch_messages(obs, remaining, failures),
                                           io, images=self._image_sources(obs, gp.MODEL_HEAD_SIZE))
        except (SailError, OSError) as exc:
            self._log("agent_unavailable", name="replan_all", error=str(exc), seconds=round(time.time() - t0, 3), **io)
            self.terminal_failed.update(remaining)
            self._log("recovery_end", name="replan_all", ok=False, reason="agent_unavailable")
            return
        self._log("agent_action", name="replan_all", action=action, message_mode=self.message_mode,
                  seconds=round(time.time() - t0, 3), **io, **meta)
        for n in remaining:
            self.failure_history.setdefault(n, []).append({"source": "agent", "call": 1, "action": action.get("action"),
                                                           "params": action.get("params"), "reason": action.get("reason")})
        if action.get("action") != "replan_all":
            self.terminal_failed.update(remaining)
            self._log("recovery_end", name="replan_all", ok=False,
                      reason=action.get("reason") if action.get("action") == "give_up" else f"无效的动作 {action.get('action')!r}")
            return
        tasks, skip, notes = self._batch_plan(action.get("params") or {}, remaining)
        for t in tasks:
            self.current_tasks[t["pick"]] = copy.deepcopy(t)
        self.terminal_failed.update(skip)
        if notes:
            self._log("recovery_batch_notes", notes=notes)
        if not tasks:
            self._log("recovery_end", name="replan_all", ok=False, reason="新计划中没有要执行的物体", skipped=skip)
            return
        plan = copy.deepcopy(self.plan)
        plan["objects"] = self._objects()
        plan["tasks"] = tasks
        errors = tp.validate(plan) + tp.unsupported(plan)
        if errors:
            self.terminal_failed.update(t["pick"] for t in tasks)
            self._log("recovery_end", name="replan_all", ok=False, reason="新计划格式错误：" + "；".join(errors))
            return
        try:
            # 新计划中写了 vla 的物体同样先执行（Agent 选择的 VLA 失败后不回退）
            result = self._run_phased(tasks, BATCH_RECOVERY_MODE, fallback=False)
        except SailError as exc:
            self.terminal_failed.update(t["pick"] for t in tasks)
            self._log("recovery_end", name="replan_all", ok=False, reason=str(exc))
            return
        left = [t["pick"] for t in tasks if t["pick"] not in self.completed]
        self.terminal_failed.update(left)
        for n in names:
            if n in self.completed:
                self.terminal_failed.discard(n)
        self._log("recovery_end", name="replan_all", ok=not left, completed=[t["pick"] for t in tasks if t["pick"] in self.completed],
                  failed=left, skipped=skip, error=result.get("error"))

    def _final_messages(self, obs: dict, allowed: list, not_allowed: dict) -> list:
        """条件 d 的结束检查（_final_check）的消息：全部物体与任务、执行器给出的各件状态、各件的失败历史、容器占用、可以 / 不能再试的物体
        与三路图像。"""
        objs = []
        for o in self._objects():
            o2 = copy.deepcopy(o)
            if isinstance(o2.get("point"), (list, tuple)) and len(o2["point"]) == 2:
                o2["point"] = self._to_norm(o2["point"])
            objs.append(o2)
        names = [t["pick"] for t in self.plan["tasks"]]
        payload = {
            "instruction": self.plan.get("instruction"), "objects": objs,
            "tasks": [copy.deepcopy(self.current_tasks.get(n, t)) for n, t in zip(names, self.plan["tasks"])],
            "task_status": self._task_status(None), "robot_state": obs["state"], "containers": self._containers(),
            "skill_cards": {"code_policy": self._skill_cards()["code_policy"]},
            "action_menu": FINAL_ACTION_MENU, "action_fields": ACTION_FIELDS, "action_field_guide": FIELD_GUIDE,
            "coordinates": ("头部图像以 1000×1000 发送；objects[].point、objects 修改与 unlisted 的 point 都是该图上的 0–1000 坐标 [x, y]（原点左上，"
                            "x 向右、y 向下）。已放入的物体按所在容器登记（inside / inside_slot），point 为容器的 point；其余为最近一次登记的位置，"
                            "物体可能已被移动"),
            "retry_allowed": allowed, "retry_not_allowed": not_allowed,
            "check": ("本次任务的逐件执行与恢复已经结束。这是结束前唯一一次总体检查：依据三路图像逐件判定任务物体是否已在目标容器内，找出遗漏"
                      "（执行器判为已放入、实际不在容器内的，或没有处理到的物体）。retry_allowed 中判为不在的物体可以再试一次：程序对每件实际抓取"
                      "一次（不重试、不换臂），再失败不再询问。retry_not_allowed 中的物体此前已由 Agent 恢复过，不再尝试。task_status 是执行器的"
                      "结果，你的判定只作记录，不改变它"),
        }
        if self.message_mode == "typed":
            payload["failures"] = {n: self.failure_history[n] for n in names if self.failure_history.get(n)}
        text = json.dumps(payload, ensure_ascii=False, default=str)
        content = [{"type": "text", "text": "只输出一个 JSON：{action, params, reason}。action 为 final_check。\n" + text}]
        for cam in CAMERAS:
            raw = (obs["files"].get(cam) or {}).get("raw")
            if raw:
                content.append({"type": "text", "text": cam + ("（1000×1000，坐标 0–1000）" if cam == "head" else "")})
                size = gp.MODEL_HEAD_SIZE if cam == "head" else None
                content.append({"type": "image_url", "image_url": {"url": gp.image_url(Path(raw), size=size), "detail": "high"}})
        return [{"role": "system", "content": ("你是 SAIL 的结束检查器。依据图像逐件判定任务物体是否已放入目标容器，找出遗漏的物体；只输出 JSON，"
                                               "不输出 Markdown。params 只用 action_menu 与 action_fields 列出的字段，取值按 action_field_guide。"
                                               "看不清时 placed 写 null，不要猜测。JSON 的引号、冒号、逗号一律用半角 ASCII 字符。")},
                {"role": "user", "content": content}]

    def _final_check(self) -> None:
        """新版 a/b/c 和旧版 d 共用的结束检查。两臂都回到 home 后拍摄三路图像，调用 Agent 一次（agent_calls 的 final_check），
        逐件判定任务物体是否已在目标容器内；retry_allowed（此前没有调用过 Agent 恢复的任务物体）中判为不在、Agent 列入 retry 的物体以
        对应的单次执行模式再执行一次。completed / failed 只按执行器的结果：再试成功的物体记为完成；执行器此前判为已放入的物体再试失败
        仍记完成（恢复其登记）；其余再试失败的记为终止失败。记录写入 self.final_check。有臂夹着物体、Agent 不可用或输出无效时不再试。"""
        names = [t["pick"] for t in self.plan["tasks"]]
        rec: dict = {"called": False}
        self.final_check = rec
        if not self._home_if_free("before_final_check"):
            rec["skipped"] = "两臂没有都回到 home（可能夹着物体），不做结束检查"
            self._log("final_check_end", **rec)
            return
        allowed = [n for n in names if not self.call_counts.get(n)]
        not_allowed = {}
        for n in names:
            if not self.call_counts.get(n):
                continue
            last = next((h for h in reversed(self.failure_history.get(n, [])) if h.get("source") == "agent"), {})
            not_allowed[n] = ("Agent 已判定放弃（give_up）" if last.get("action") == "give_up"
                              else "已由 Agent 恢复过一次" + ("" if n in self.completed else "，仍未成功"))
        obs = self._observe()
        self.call_counts["final_check"] = self.call_counts.get("final_check", 0) + 1
        self._log("final_check_start", retry_allowed=allowed, retry_not_allowed=not_allowed)
        t0, io = time.time(), {}
        try:
            action, meta = self._ask_agent(f"final_check_{self.call_counts['final_check']:02d}", self._final_messages(obs, allowed, not_allowed),
                                           io, images=self._image_sources(obs, gp.MODEL_HEAD_SIZE))
        except (SailError, OSError) as exc:
            self._log("agent_unavailable", name="final_check", error=str(exc), seconds=round(time.time() - t0, 3), **io)
            rec["skipped"] = f"Agent 不可用：{exc}"[:300]
            self._log("final_check_end", **rec)
            return
        rec["called"] = True
        self._log("agent_action", name="final_check", action=action, message_mode=self.message_mode,
                  seconds=round(time.time() - t0, 3), **io, **meta)
        params = action.get("params") if isinstance(action.get("params"), dict) else {}
        if action.get("action") != "final_check":
            rec["skipped"] = f"无效的动作 {action.get('action')!r}，不再试"
            self._log("final_check_end", **rec)
            return
        verdicts, raw = {}, params.get("verdicts") or []
        if isinstance(raw, dict):                   # 也接受 {物体名: {placed, why}} 的写法
            raw = [dict(v, name=k) if isinstance(v, dict) else {"name": k, "placed": v} for k, v in raw.items()]
        for v in raw if isinstance(raw, list) else []:
            if isinstance(v, dict) and v.get("name") in names:
                verdicts[v["name"]] = {"placed": v.get("placed") if v.get("placed") in (True, False) else None,
                                       "why": str(v.get("why") or "")[:300]}
        # 与执行器的结果不一致的物体（只记录，不改 completed / failed）
        rec.update(verdicts=verdicts, unlisted=[u for u in params.get("unlisted") or [] if isinstance(u, dict)],
                   mismatch={"executor_done_agent_not_placed": [n for n in names if n in self.completed and verdicts.get(n, {}).get("placed") is False],
                             "agent_placed_executor_not_done": [n for n in names if n not in self.completed
                                                                and verdicts.get(n, {}).get("placed") is True]},
                   retry_allowed=allowed, retry_not_allowed=not_allowed, reason=action.get("reason"))
        notes, listed = [], []
        for t in params.get("retry") or []:
            pick = t.get("pick") if isinstance(t, dict) else None
            if pick not in allowed:
                notes.append(f"retry 中不能再试的物体 {pick!r}" + (f"（{not_allowed[pick]}）" if pick in not_allowed else ""))
            elif verdicts.get(pick, {}).get("placed") is not False:
                notes.append(f"{pick}：没有明确判为未放入，不再试")
            elif pick not in listed:
                listed.append(pick)
        retry = [t for t in params.get("retry") or [] if isinstance(t, dict) and t.get("pick") in listed]
        tasks, _, notes2 = self._batch_plan({"objects": params.get("objects"), "tasks": retry}, listed)
        for t in tasks:
            t.pop("vla", None)                      # 结束检查的再试一律由程序抓取
        notes += notes2
        rec.update(retry=[t["pick"] for t in tasks], notes=notes)
        if not tasks:
            self._log("final_check_end", **rec)
            return
        self._final_retries(tasks, rec)
        self._log("final_check_end", **rec)

    def _final_retries(self, tasks, rec):
        was_done = {t["pick"] for t in tasks if t["pick"] in self.completed}
        saved = {n: self.moved.pop(n) for n in was_done if n in self.moved}
        for t in tasks:
            self.current_tasks[t["pick"]] = copy.deepcopy(t)
            self.completed.discard(t["pick"])       # 执行器判为已放入、Agent 判为不在：按原物体登记（新的 point）再试
        error = None
        try:
            result = self._run_phased(tasks, FINAL_RETRY_MODE, fallback=False)
            error = result.get("error")
        except SailError as exc:
            error = str(exc)
        outcome = {}
        for t in tasks:
            n = t["pick"]
            if n in self.completed:
                outcome[n] = "completed"
                self.terminal_failed.discard(n)
            elif n in was_done:                     # 不改结果：仍记为执行器此前的完成
                outcome[n] = "failed_kept_completed"
                self.completed.add(n)
                if n in saved:
                    self.moved[n] = saved[n]
            else:
                outcome[n] = "failed"
                self.terminal_failed.add(n)
        rec.update(retry_result=outcome, error=error)

    def _finish(self, **extra) -> dict:
        names = [t["pick"] for t in self.plan.get("tasks") or []]
        out = {"trial_id": self.trial_id, "layout_id": self.layout_id, "condition": self.condition, "condition_scheme": self.scheme,
               "message_mode": self.message_mode, "agent_scope": self.agent_scope, "max_calls_per_item": self.max_calls_per_item,
               "experiment": 2 if self.allow_vla else 1, "vla_fallbacks": self.vla_fallbacks, "vla_disabled": self.vla_disabled,
               "vla_replan": self.vla_replan_stop,
               "vla_monitor": self.vla_monitor, "vla_monitor_interval_s": self.vla_monitor_interval_s,
               "vla_monitor_history": self.vla_monitor_history, "vla_monitor_image_side": self.vla_monitor_image_side,
               "vla_monitor_detail": self.vla_monitor_detail, "vla_monitor_max_inflight": self.vla_monitor_max_inflight,
               "vla_monitor_reasoning_effort": self.vla_monitor_reasoning_effort, "vla_monitor_perceive": self.vla_monitor_perceive,
               "vla_monitor_judge_interval_s": self.vla_monitor_judge_interval_s, "vla_monitor_calls": self.vla_monitor_calls, "vla_final_calls": self.vla_final_calls,
               "vla_monitor_takeovers": self.vla_monitor_takeovers,
               "completed": [n for n in names if n in self.completed], "failed": sorted(self.terminal_failed),
               "remaining": [n for n in names if n not in self.completed and n not in self.terminal_failed],
               "agent_calls": dict(self.call_counts), "log": str(self.log_path), **extra}
        (self.out / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        self._log("run_end", completed=out["completed"], failed=out["failed"], remaining=out["remaining"],
                  agent_calls=out["agent_calls"])
        self._flush_notes()
        return out

    def _run_vla_first(self) -> dict:
        """VLA 先行（run_task.sh --vla，2026-12-04 用户要求：VLA 模式不先写 plan，直接调用 VLA，VLA 结束、人工确认后再写 plan 规划其余物体）：
        在一次 vla_run 中按顺序执行各项 VLA 任务，V1 时周期监测与 do 中相同。失败不回退、不进入本条件的恢复。summary 的 vla_first
        列出各项结果（ok：rb 判定 VLA 正常结束，或监测判定完成；attempted：是否执行到；verified_by：完成经过哪种核对，"agent" 为监测
        判定完成，"mask" 为 rb 按原位置掩码核对已移走，"slot" 为目标格核对（vla_verify 时），没有核对为 None）；vla_verified 为 ok 且
        经过核对的任务（run_task.sh -y 只自动登记这些任务）；homed 为两臂已回 home（run_task.sh 据此不再重复回 home）。
        safety_stop 为 True 时机械臂可能夹着物体，两臂不回 home。"""
        if not self.execute:
            return self._finish(note="VLA 先行需要 --execute；未调用机械臂", vla_first=[], safety_stop=False, vla_verified=[], homed=False)
        self._log("vla_phase", phase="first", tasks=list(self.vla_first))
        result = self._execute(self.plan)
        segs = {s_["task"]["pick"]: s_.get("result") or {} for s_ in result.get("segments") or []
                if s_.get("kind") == "vla" and isinstance(s_.get("task"), dict)}
        errs = {f_.get("name"): f_.get("error") for f_ in result.get("failed") or [] if isinstance(f_, dict)}
        items = []
        for t in self.plan["tasks"]:
            name = t["pick"]
            r = segs.get(name) or {}
            ok = name in self.completed
            attempted = name in segs
            if attempted and not ok:
                self.terminal_failed.add(name)
            att = (r.get("attempts") or [{}])[-1]
            by = None
            if ok:
                by = "agent" if name in self.agent_verified else ("mask" if r.get("verified") == "moved" else None)
            items.append({"vla": t["vla"], "name": name, "ok": ok, "attempted": attempted, "verified": r.get("verified"),
                          "agent_verified": name in self.agent_verified, "verified_by": by, "slot_check": None,
                          "result": att.get("result"), "reason": att.get("reason"),
                          "error": None if ok else (r.get("error") or errs.get(name)), "takeover": r.get("takeover")})
        err = result.get("error")
        holding = bool(isinstance(err, dict) and err.get("holding"))
        homed = False
        if holding:
            self._log("safety_stop", error=err)
        else:
            homed = self._home_if_free("vla_first")
            if self.vla_verify:
                self._verify_vla_first(items)
        return self._finish(vla_first=items, safety_stop=holding, homed=homed,
                            phase_seconds=time.monotonic() - self.started_at,
                            vla_verified=[i["vla"] for i in items if i["ok"] and i["verified_by"]],
                            rejected=(result.get("errors") if result.get("accepted") is False else None))

    def _verify_vla_first(self, items: list) -> None:
        """VLA 先行结束、两臂回 home 后，对 VLA 报告完成而没有经过其他核对的任务做一次目标格核对（rb_server 的 vla_verify：按登记表的
        text 分割物体，看是否落在目标格内；一次拍摄，约 2~3 s）。核对通过的 verified_by 记为 "slot"；不通过或无法核对的不改，
        run_task.sh -y 不自动登记它们（交给 VLM 按图像处理）。rb_server 出错时同样按无法核对处理。"""
        todo = [i for i in items if i["ok"] and not i["verified_by"]]
        if not todo:
            return
        try:
            res = self.transport({"cmd": "vla_verify", "vla": [i["vla"] for i in todo]})
        except (SailError, OSError) as exc:
            self._log("vla_slot_check", error=str(exc), tasks=[i["vla"] for i in todo])
            return
        checks = (res or {}).get("results") or {}
        for i in todo:
            c = checks.get(i["vla"])
            i["slot_check"] = c
            if isinstance(c, dict) and c.get("in_slot") is True:
                i["verified_by"] = "slot"
        self._log("vla_slot_check", snap_id=(res or {}).get("snap_id"), results=checks)

    def run(self) -> dict:
        self.started_at = time.monotonic()
        self._log("run_start", instruction=self.plan.get("instruction"), plan=self.plan, experiment=2 if self.allow_vla else 1,
                  agent_model=getattr(self.agent, "model", None), message_mode=self.message_mode, execute=self.execute,
                  vla_monitor=self.vla_monitor, vla_monitor_interval_s=self.vla_monitor_interval_s,
                  vla_monitor_history=self.vla_monitor_history, vla_monitor_image_side=self.vla_monitor_image_side,
                  vla_monitor_detail=self.vla_monitor_detail, vla_monitor_max_inflight=self.vla_monitor_max_inflight,
                  vla_monitor_reasoning_effort=self.vla_monitor_reasoning_effort, vla_monitor_perceive=self.vla_monitor_perceive,
                  vla_monitor_judge_interval_s=self.vla_monitor_judge_interval_s)
        if self.plan_timing:                     # VLM 生成 plan 的耗时（运行前完成），网页计入 LLM 思考耗时
            # t_request / t_response：请求与响应的时刻（本机时钟，与 rb_server 同机）。VLA 先行之后生成的 plan 在合并的 7091 记录开始之后，
            # 页面据此把它画在时间线内，而不是记录开始之前
            self._log("plan_generation", seconds=self.plan_timing.get("seconds"), model=self.plan_timing.get("model"),
                      attempts=self.plan_timing.get("attempts"), t_request=self.plan_timing.get("t_request"),
                      t_response=self.plan_timing.get("t_response"))
        if self.vla_first:
            return self._run_vla_first()
        if self.condition == self.direct_condition:
            if not self.execute:
                return self._finish(note="全程直控需要 --execute；未调用模型或机械臂")
            outcome = self._direct(self.plan.get("instruction") or "完成用户指令", independent=True)
            if outcome.get("ok"):
                self.completed.update(t["pick"] for t in self.plan["tasks"])
            else:
                self.terminal_failed.update(t["pick"] for t in self.plan["tasks"])
            return self._finish(direct=outcome)
        return self._run_script()

    def _run_script(self):
        initial = self._run_phased(self.plan["tasks"])
        if self.vla_replan_stop is not None:      # VLA 失败：本次执行到此结束，剩余物体（remaining）由 run_task.sh 确认后重新规划
            self._home_if_free("vla_replan")
            return self._finish(initial=initial)
        if self.condition == NO_AGENT:
            self.terminal_failed.update(f["name"] for f in self._events(initial) if f.get("name"))
            return self._finish(initial=initial)
        if not self.execute:
            return self._finish(initial=initial)
        if self.condition == LEGACY_SAILOR and self.agent_scope == "batch":
            # 条件 c 的 batch：整体重新规划一次（_recover_all）。夹着物体停下时（安全停止）不介入
            runtime_error = initial.get("error")
            if isinstance(runtime_error, dict) and runtime_error.get("holding"):
                name = runtime_error.get("name")
                if name in {t["pick"] for t in self.plan["tasks"]} and name not in self.completed:
                    self.terminal_failed.add(name)
                self._log("safety_stop", error=runtime_error)
            else:
                self._recover_all(self._events(initial))
            self._home_if_free("run_end")
            return self._finish()
        rounds, stopped = 0, False
        result = initial          # 本轮执行的结果（含自动回退）；此前取 self.history[-1]，回退执行之后它只含回退的物体
        while rounds <= len(self.plan["tasks"]):
            rounds += 1
            events = self._events(result)
            if not events:
                break
            runtime_error = result.get("error")
            if isinstance(runtime_error, dict) and runtime_error.get("holding"):
                name = runtime_error.get("name")
                if name in {t["pick"] for t in self.plan["tasks"]} and name not in self.completed:
                    self.terminal_failed.add(name)
                self._log("safety_stop", error=runtime_error)
                stopped = True
                break
            task_names = {t["pick"] for t in self.plan["tasks"]}
            if any(failure.get("name") not in task_names for failure in events):
                self._log("executor_error_without_task", events=events)
                break
            fixed0 = set(self.fixed_others)
            for failure in events:
                name = failure["name"]
                if name in self.completed or name in self.terminal_failed:
                    continue
                cause = self._fixed_cause(name, failure, self.fixed_others - fixed0)
                if cause:
                    # 本轮被拒绝的原因（不搬运的物体的 point / text）已由 Agent 在前一件物体的恢复中改正：不再询问 Agent，
                    # 留在 remaining 中、下一轮按改正后的 plan 再执行
                    self._log("recovery_deferred", name=name, fixed=cause, failure_type=failure.get("failure_type"),
                              reason="拒绝的原因已由 Agent 改正，下一轮再执行")
                    continue
                if not self._recover(name, failure):
                    self.terminal_failed.add(name)
            names = [t["pick"] for t in self.plan["tasks"]]
            remaining = [n for n in names if n not in self.completed and n not in self.terminal_failed]
            if not remaining:
                break
            # 剩余物体的当前任务（回退后的为程序抓取任务）；before 只保留剩余物体之间的（此前保留全部，含已完成的物体，不能通过校验）
            result = self._run_phased([self._task(t["pick"]) for t in self.plan["tasks"] if t["pick"] in remaining])
            if not self._events(result) and not result.get("completed"):
                break
        if self.condition in FINAL_CHECK_CONDITIONS and not stopped:
            self._final_check()
        self._home_if_free("run_end")
        return self._finish(**({"final_check": self.final_check} if self.final_check is not None else {}))


class SailRunner(LegacyRunner):
    """同一执行器与决策格式。b 先收集整轮失败，a/c 遇到终止失败即决策。"""
    scheme = CONDITION_SCHEME
    conditions = CONDITIONS
    direct_condition = DIRECT
    modes = RECOVERY_MODE

    def __init__(self, plan, condition, *args, **kwargs):
        super().__init__(plan, condition, *args, **kwargs)
        self.recovery_requests = 0
        self.attempts = {}
        if condition not in (IMMEDIATE, SAILOR, ONCE):
            return
        scope = "item"
        if self.agent_scope != scope or self.max_calls_per_item != 1 or self.message_mode != "typed":
            raise ValueError(f"{condition} 要求 typed、{scope}、每件一次决策")
        if self.vla_first:
            if self.execute and not (self.vla_monitor and self.vla_monitor_perceive and self.vla_monitor_judge_interval_s > 0):
                raise ValueError("配对实验必须开启 VLA 监测")
        else:
            if tp.has_vla(self.plan):
                raise ValueError("请从 run_task.sh 启动 VLA 先行阶段，脚本 plan 只允许几何收纳")
            self.allow_vla = False

    def _action_menu(self):
        return {key: ACTION_MENU[key] for key in ("replan", "change_slot", "give_up")}

    def _skill_cards(self):
        return {"code_policy": dict(CODE_CARD, recovery="每件一次 Agent 决策和至多一次脚本内部恢复，合计最多三次尝试。已发生的尝试见 failures。")}

    def _dispatch(self, name, action, task, failure=None):
        kind = action.get("action")
        params = action.get("params", {})
        if not isinstance(kind, str) or kind not in self._action_menu() or not isinstance(params, dict):
            return self._invalid(name, "恢复动作不在实验菜单内")
        if set(params) - self._action_menu()[kind].keys():
            return self._invalid(name, "动作参数不在菜单内")
        if kind == "replan":
            for key in ("object", "task"):
                patch = params.get(key, {})
                if not isinstance(patch, dict) or {"pick", "name", "vla", "place_at", "place_on"}.intersection(patch):
                    return self._invalid(name, "不允许改写目标身份或切换执行通道")
        if kind == "change_slot" and params.get("slot") is None and not params.get("place_in"):
            return self._invalid(name, "change_slot 需要指定格位或目标容器")
        return super()._dispatch(name, dict(action, params=params), task, failure)

    def _failure_report(self, event):
        details = dict(event.get("details") or {})
        attempts = details.pop("internal_attempts", None)
        # 执行器的 internal_attempts 已包括最后一次失败。拒绝、预检等可没有该数组。
        if attempts and len(attempts) > 1 and attempts[-1].get("kind") == "missing":
            # 复拍时已无法定位，不存在第二次实际尝试。
            details["once_recovery"] = attempts[-1].get("error") or "复拍时目标不可达"
            attempts = attempts[:-1]
        if not attempts:
            attempts = [{key: event.get(key) for key in ("event_id", "arm", "kind", "failure_type", "error")}]
        report = {"type": event.get("failure_type", signals.UNKNOWN), "trigger": event.get("trigger"),
                  "arm": event.get("arm"), "error": event.get("error"), "details": details,
                  "attempts": attempts, "attempt_count": len(attempts)}
        if len(attempts) == 1:
            if self.condition == IMMEDIATE:
                report["no_retry_reason"] = "首次失败即上报，内部恢复机会保留至 Agent 指令执行失败后"
            else:
                report["no_retry_reason"] = details.get("once_recovery") or (
                    "执行前检查未通过，无法内部重试" if event.get("trigger") == "rejected"
                    else "无可执行的内部恢复方案") + "：" + str(event.get("error") or report["type"])
        return report

    def _decision_messages(self, obs, name, event):
        objects = copy.deepcopy(self._objects())
        for obj in objects:
            if obj.get("point") is not None:
                obj["point"] = self._to_norm(obj["point"])
            fit = self._gripper_fit(obj["name"])
            if fit:
                obj["gripper_fit"] = fit
        fields = copy.deepcopy(ACTION_FIELDS)
        guide = copy.deepcopy(FIELD_GUIDE)
        for key, blocked in (("replan.task", ("pick", "vla", "place_at", "place_on", "place_on / place_at")),
                             ("replan.object", ("name",))):
            fields[key] = [field for field in fields[key] if field not in blocked]
            for field in blocked:
                guide[key].pop(field, None)
        guide["replan.object"]["approach"] = guide["replan.object"]["approach"].split("程序的回退")[0]
        payload = {
            "instruction": self.plan.get("instruction"), "objects": objects, "tasks": [self._task(name)],
            "task_status": self._task_status(name), "containers": self._containers(), "robot_state": obs["state"],
            "motion_state": "stopped", "failures": {name: self._failure_report(event)},
            "action_menu": self._action_menu(), "skill_cards": self._skill_cards(), "action_fields": fields,
            "action_field_guide": guide, "agent_call_budget": {"per_item": 1, "remaining_after_this_call": 0},
            "coordinates": "头部图像与 point 坐标 0–1000，原点左上，x 向右、y 向下。按新图核对位置。",
        }
        content = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, default=str)}]
        for camera in CAMERAS:
            path = (obs["files"].get(camera) or {}).get("raw")
            if path:
                size = gp.MODEL_HEAD_SIZE if camera == "head" else None
                content.append({"type": "text", "text": camera})
                content.append({"type": "image_url", "image_url": {"url": gp.image_url(Path(path), size=size), "detail": "high"}})
        system = (
            "你是收纳恢复决策器。只为 tasks 中的当前物体决策一次。根据 failures 中的实际尝试和当前图像，"
            "从 action_menu 中选择一个动作，遵循技能限制、空格和安全约束。只输出 JSON，格式为 "
            '{"action":"replan","params":{},"reason":"依据"}'
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": content}]

    @staticmethod
    def _check_result(result):
        error = result.get("error")
        if error and (not isinstance(error, dict) or error.get("holding") or not error.get("terminal")
                      or error.get("trigger") == "exit_failed"):
            raise SailError(f"执行器异常，停止本轮：{error}")
        if any(f.get("trigger") == "exit_failed" for f in result.get("failed") or []):
            raise SailError("失败后撤离异常，停止本轮")

    def _retry(self, name, task, *, final=False):
        try:
            plan = self._single_plan(task)
        except SailError as exc:
            return self._invalid(name, str(exc))
        # a 的第二次尝试由 Agent 指定，失败后允许一次脚本恢复。结束检查一律单次执行。
        mode = "abc_once" if self.condition == IMMEDIATE and not final else "abc_first"
        result = self._execute(plan, mode)
        self._check_result(result)
        trial_metrics.record(self.attempts, result, [name], "final" if final else "agent")
        if name in self.completed:
            return {"ok": True, "result": result}
        return {"ok": False, "result": result, "failure": self._event(name, result)}

    def _decide_item(self, name, event):
        if not self._home_if_free("before_observe"):
            raise SailError("无法确认双臂已空载归位，停止恢复")
        obs = self._observe()
        messages = self._decision_messages(obs, name, event)
        self.recovery_requests += 1
        self.call_counts[name] = 1
        io = {}
        start = time.monotonic()
        try:
            action, meta = self._ask_agent(f"recovery_{self.recovery_requests:02d}", messages, io,
                                           images=self._image_sources(obs, gp.MODEL_HEAD_SIZE))
        except (SailError, OSError) as exc:
            self.terminal_failed.add(name)
            self._log("agent_unavailable", name=name, error=str(exc), **io)
            return
        self._log("agent_action", name=name, action=action, seconds=round(time.monotonic() - start, 3), **io, **meta)
        self.failure_history.setdefault(name, []).append({"source": "agent", "call": 1, "action": action.get("action"),
                                                         "params": action.get("params"), "reason": action.get("reason")})
        outcome = self._dispatch(name, action, self._task(name), event)
        if not outcome.get("ok"):
            self.terminal_failed.add(name)
        self._log("recovery_action_result", name=name, action=action.get("action"), ok=outcome.get("ok"),
                  failure=outcome.get("failure"), error=outcome.get("error") or outcome.get("reason"))

    def _final_retries(self, tasks, rec):
        # 按物体执行，每件至多一次。先前已经成功的登记仅在该件补抓期间临时移除。
        rec["retry_result"] = {}
        for task in tasks:
            name = task["pick"]
            was_done = name in self.completed
            saved = self.moved.pop(name, None)
            self.completed.discard(name)
            self.current_tasks[name] = copy.deepcopy(task)
            outcome = self._retry(name, task, final=True)
            if outcome.get("ok"):
                self.terminal_failed.discard(name)
                status = "completed"
            elif was_done:
                self.completed.add(name)
                self.moved[name] = saved
                status = "failed_kept_completed"
            else:
                self.terminal_failed.add(name)
                status = "failed"
            rec["retry_result"][name] = status
            self._log("final_retry", name=name, status=status, failure=outcome.get("failure"), error=outcome.get("error"))

    def _run_script(self):
        if self.condition == NO_AGENT or not self.execute:
            return super()._run_script()
        pending = [t["pick"] for t in self.plan["tasks"]]
        self.attempts = {name: [] for name in pending}
        deferred = {}
        while pending:
            result = self._execute(self._plan_for([self._task(n) for n in pending]))
            self._check_result(result)
            events = {f["name"]: f for f in self._events(result) if f.get("name") not in self.completed}
            trial_metrics.record(self.attempts, result, [n for n in pending if n in self.completed or n in events], "first")
            if not events.keys() <= set(pending):
                raise SailError("执行器报告的失败无法归属当前任务")
            rest = [n for n in pending if n not in self.completed and n not in events]
            if len(rest) == len(pending):
                raise SailError("执行器没有返回可归属的完成或失败记录")
            if self.condition == SAILOR:
                deferred.update(events)
            else:
                for name, event in events.items():
                    self._decide_item(name, event)
            pending = rest
        for name, event in deferred.items():
            self._decide_item(name, event)
        items = dict(self.call_counts)
        self._final_check()
        self._home_if_free("run_end")
        seconds = time.monotonic() - self.started_at
        metrics = trial_metrics.script_metrics(self.attempts, self.completed, self.final_check, self.recovery_requests, seconds)
        return self._finish(recovery_requests=self.recovery_requests, item_requests=items,
                            phase_seconds=seconds, metrics=metrics, attempts_by_item=self.attempts,
                            final_check=self.final_check, first_pass_mode=self.modes[self.condition])


def main() -> int:
    ap = gp.zh_parser(__doc__)
    ap.add_argument("--plan", type=Path, help="plan.json 路径（direct 只需含 instruction；--vla-first 时不需要）")
    ap.add_argument("--vla-first", metavar="IDS",
                    help="VLA 先行：不使用 plan，按顺序执行登记表中的这些 VLA 任务（逗号分隔，例如 tablet,power_bank），"
                         "结束后两臂回 home，run_task.sh 根据当前场景生成或校验 plan。须同时给 --execute")
    ap.add_argument("--vla-verify", action="store_true",
                    help="与 --vla-first 同时给出：VLA 结束、两臂回 home 后，对 VLA 报告完成而监测没有判定完成的任务按登记表的 text "
                         "做一次目标格分割核对；summary 的 vla_verified 列出经过核对的任务（run_task.sh -y 只自动登记这些任务）")
    ap.add_argument("--instruction", help="用户指令（--vla-first 时写入事件日志；其余情况取自 plan）")
    ap.add_argument("--condition", choices=CONDITIONS, required=True,
                    help=f"编号 {CONDITION_SCHEME}：default 仅脚本，direct 直控，a 首次失败介入，"
                         "b 首轮后逐件介入，c 当场恢复后介入")
    ap.add_argument("--config", type=Path, default=gp.DEFAULT_AGENT_CONFIG,
                    help=f"Agent 配置文件（不含 key，只写 api_key_env；缺省 {gp.DEFAULT_AGENT_CONFIG}）")
    ap.add_argument("--model", help="视觉模型 ID；缺省取 Agent 配置，条件 direct/a/b/c 且 --execute 时必须有")
    ap.add_argument("--message-mode", choices=MESSAGE_MODES, default="typed",
                    help="失败消息格式：typed（缺省，带失败类型与结构化细节）；untyped 仅用于显式的真机消融")
    ap.add_argument("--execute", action="store_true", help="实际下发运动；缺省只规划，不调用恢复 Agent")
    ap.add_argument("--sock", default=rbctl.SOCK, help=f"rb_server 的 unix socket（缺省 {rbctl.SOCK}）")
    ap.add_argument("--timeout", type=float, default=1800.0, help="单条 rb_server 指令的应答等待上限 s（缺省 1800）")
    ap.add_argument("--out", type=Path, help="事件日志与产物目录（缺省 <仓库>/logs/sail/<trial_id>）")
    ap.add_argument("--speed", type=float, help="带载段速度比例（传给 do 的 speed；缺省由 rb_server 决定）")
    ap.add_argument("--max-calls-per-item", type=int, default=None,
                    help="a/b/c 固定每件一次决策")
    ap.add_argument("--agent-scope", choices=AGENT_SCOPES, help="a/b/c 固定 item")
    ap.add_argument("--direct-max-steps", type=int, default=30, help="直控的最大步数（缺省 30）")
    ap.add_argument("--direct-time-budget-s", type=float, default=None,
                    help=f"直控的时间预算 s（缺省：direct 不限时，恢复动作 direct_control 为 {DIRECT_TIME_BUDGET_S:g}）")
    ap.add_argument("--vla-monitor", dest="vla_monitor", action="store_true", default=False,
                    help="VLA 激活期间开启周期 Agent 图像监测（实验二 V1）")
    ap.add_argument("--no-vla-monitor", dest="vla_monitor", action="store_false",
                    help="不做周期监测（实验二 V0，缺省）：VLA 结束后由 Agent 作一次完成判定")
    ap.add_argument("--vla-monitor-interval-s", type=float, default=5.0, help="周期监测的触发间隔 Δv s：感知请求的间隔；--no-vla-monitor-perceive 时为思考判定请求的间隔（缺省 5）")
    ap.add_argument("--vla-monitor-history", type=int, default=VLA_MONITOR_HISTORY,
                    help=f"思考判定请求附带的此前判定轮数上限（同一次 VLA 运行内；0 为只发当前观测；感知请求不带历史；缺省 {VLA_MONITOR_HISTORY}）")
    ap.add_argument("--vla-monitor-image-side", type=int, default=VLA_MONITOR_IMAGE_SIDE,
                    help=f"周期监测发送图像的长边像素（0 为原尺寸；缺省 {VLA_MONITOR_IMAGE_SIDE}）")
    ap.add_argument("--vla-monitor-detail", choices=("low", "high"), default=VLA_MONITOR_DETAIL,
                    help=f"周期监测的方舟图像精细度：low 单图约 180 tokens，high 约 740 tokens（缺省 {VLA_MONITOR_DETAIL}）")
    ap.add_argument("--vla-monitor-perceive", dest="vla_monitor_perceive", action="store_true", default=VLA_MONITOR_PERCEIVE,
                    help="周期监测每 Δv 做一次单帧感知请求（关闭思考、程序判定、规则满足时复核），另每隔 --vla-monitor-judge-interval-s "
                         "做一次带历史的思考判定（缺省）")
    ap.add_argument("--no-vla-monitor-perceive", dest="vla_monitor_perceive", action="store_false",
                    help="周期监测只做带历史的思考判定请求，间隔为 Δv（2026-12-03 晚之前的方式）")
    ap.add_argument("--vla-monitor-judge-interval-s", type=float, default=VLA_MONITOR_JUDGE_INTERVAL_S,
                    help=f"感知方式下带历史的思考判定请求的间隔 s（0 为不做；缺省 {VLA_MONITOR_JUDGE_INTERVAL_S:g}）")
    ap.add_argument("--vla-monitor-max-inflight", type=int, default=VLA_MONITOR_MAX_INFLIGHT,
                    help=f"判定请求同时在途的数量上限（1 为串行：上一请求返回后才发起下一请求；缺省 {VLA_MONITOR_MAX_INFLIGHT}）")
    ap.add_argument("--vla-monitor-reasoning-effort", choices=REASONING_EFFORTS + ("default",), default=VLA_MONITOR_REASONING_EFFORT,
                    help=f"判定请求的思考强度（方舟 reasoning_effort；default 为模型缺省；缺省 {VLA_MONITOR_REASONING_EFFORT}）")
    ap.add_argument("--allow-vla", dest="allow_vla", action="store_true", default=True,
                    help="允许 VLA 先行。a/b/c 的脚本恢复始终禁用 VLA")
    ap.add_argument("--no-allow-vla", dest="allow_vla", action="store_false",
                    help="实验一（不使用 VLA）：动作表与技能卡片不含 VLA，Agent 选择 VLA 判为无效动作")
    ap.add_argument("--vla-replan", action="store_true",
                    help="实验二：plan 分配给 VLA 的任务失败后本次执行即停止（不回退为程序抓取、不执行其余物体、不进入本条件的恢复），"
                         "两臂空载回 home，结果的 vla_replan 写明失败的物体、remaining 为剩余物体；由 run_task.sh 确认后重新规划"
                         "（不使用 VLA）。缺省为自动回退")
    ap.add_argument("--trial-id", help="实验编号（缺省 <时间>_<条件>）；同一编号的各次 do 续写到同一条任务记录")
    ap.add_argument("--keep-record", action="store_true",
                    help="本进程只是这次实验的一个阶段（run_task.sh --vla 的 VLA 先行）：结束时 7091 任务记录不结束、录像继续，"
                         "由同一 --trial-id 的下一个调度进程续写并结束（事件日志中仍记 run_end，转发到 7091 时为 phase_end）")
    ap.add_argument("--execution-prefix", default="exec",
                    help="执行编号的前缀（<前缀>_0001，只含字母与数字；缺省 exec）；同一 --trial-id 的两个调度进程须用不同前缀")
    ap.add_argument("--layout-id", help="布局编号，写入事件日志")
    ap.add_argument("--base-url", help="OpenAI 兼容网关地址；缺省取 Agent 配置")
    ap.add_argument("--api-key-env", help="保存 API key 的环境变量名；缺省取 Agent 配置（不接受明文 key）")
    ap.add_argument("--agent-timeout", type=float, default=AGENT_TIMEOUT_S,
                    help=f"单次 Agent 请求的读超时 s（缺省 {AGENT_TIMEOUT_S:g}；思考模式下的直控响应可超过 1 分钟）")
    args = ap.parse_args()
    config = gp.load_agent_config(args.config)
    args.model = args.model or config["model"] or None
    args.base_url = args.base_url or config["base_url"]
    args.api_key_env = args.api_key_env or config["api_key_env"]
    vla_first = [i.strip() for i in args.vla_first.split(",") if i.strip()] if args.vla_first else None
    if vla_first:
        plan, plan_timing = {"instruction": args.instruction or ""}, None
    else:
        if args.plan is None:
            ap.error("需要 --plan（VLA 先行时用 --vla-first）")
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        # generate_plan 写在 plan 旁边的耗时记录（plan.timing.json）：VLM 生成 plan 的 LLM 思考耗时
        timing_path = args.plan.with_suffix(".timing.json")
        try:
            plan_timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.is_file() else None
        except (OSError, json.JSONDecodeError):
            plan_timing = None
    agent = None
    if args.condition != NO_AGENT and args.execute:
        if not args.model:
            ap.error("执行所选条件需要 --model")
        agent = OpenAIAgent(args.model, args.base_url, args.api_key_env, timeout=args.agent_timeout, thinking=config["thinking"])
    runner = SailRunner(plan, args.condition, agent=agent, transport=SocketTransport(args.sock, args.timeout),
                        out=args.out, execute=args.execute, message_mode=args.message_mode, speed=args.speed,
                        max_calls_per_item=args.max_calls_per_item, agent_scope=args.agent_scope, direct_max_steps=args.direct_max_steps,
                        direct_time_budget_s=args.direct_time_budget_s, vla_monitor=args.vla_monitor,
                        vla_monitor_interval_s=args.vla_monitor_interval_s, vla_monitor_history=args.vla_monitor_history,
                        vla_monitor_image_side=args.vla_monitor_image_side or None, vla_monitor_detail=args.vla_monitor_detail,
                        vla_monitor_max_inflight=args.vla_monitor_max_inflight, vla_monitor_perceive=args.vla_monitor_perceive,
                        vla_monitor_judge_interval_s=args.vla_monitor_judge_interval_s,
                        vla_monitor_reasoning_effort=None if args.vla_monitor_reasoning_effort == "default" else args.vla_monitor_reasoning_effort,
                        trial_id=args.trial_id,
                        layout_id=args.layout_id, plan_timing=plan_timing, allow_vla=args.allow_vla, vla_replan=args.vla_replan,
                        vla_first=vla_first, vla_verify=args.vla_verify, keep_record=args.keep_record,
                        execution_prefix=args.execution_prefix)
    try:
        out = runner.run()
    except (SailError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
