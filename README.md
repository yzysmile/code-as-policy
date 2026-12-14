# llm_grasp

面向双臂机器人的视觉语言模型 / Agent 抓放实验代码。系统根据自然语言指令和相机图像生成任务计划，完成闭环抓取、搬运与放置，并支持失败后的 Agent 介入、VLA 技能和实验记录回放。

> 本项目用于受控环境下的机器人实验。实机运行前，请确认标定、工作空间和急停措施有效。运动接口默认只规划；只有显式传入 `execute=true` 才会下发运动。

## 工作流程

```text
自然语言指令 + 头部 / 左右腕部图像
                  │
                  ▼
       VLM / Agent：规划、恢复、监测
                  │
                  ▼
          sail/：实验条件与调度
                  │
                  ▼
  rb/rb_server.py：感知、抓放执行、安全检查、记录
                  │
                  ▼
            双臂机器人 / VLA 技能
```

## 目录结构

| 目录 | 内容 |
|---|---|
| `rb/` | 机器人服务、闭环抓放、运动检查、命令行客户端和回放页面 |
| `sail/` | SAILOR 实验调度、Agent 介入、VLA 监测和指标统计 |
| `vla/` | VLA 观测、结束判定和模型服务启动脚本 |
| `calib/` | 相机与机器人标定文件 |
| `docs/` | 任务格式、物体信息和实验设计文档 |
| `rb/testdata/` | 离线测试使用的图像、掩码和历史任务记录 |

## 环境准备

- 在机械臂上位机上运行，依赖外部仓库 `robot_utils`；默认路径为 `~/yp_ws/src/robot_utils`，可通过 `RU` 环境变量修改。
- 准备头部与左右腕部相机、SAM 3.1 分割服务及对应标定文件。
- Agent 默认使用 `sail/agent_config.json` 中的模型配置，API key 从 `ARK_API_KEY` 环境变量读取，不要写入仓库。
- VLA 任务只能在 `new_4090` 主机上运行，配置见 `vla/vla_config.yml`。
- 各主机的 Python 环境、标定和夹爪掩码默认值见 `rb/start_server.sh`。

## 启动服务

在仓库实际部署目录执行：

```bash
cd ~/yp_ws/src/llm_grasp

# 启动 SAM 分割服务
./rb/start_segment.sh

# 启动机器人服务；只连接并使能机械臂，不主动开始任务
./rb/start_server.sh

# 检查服务、读取状态、采集三路图像
python3 rb/rbctl.py ping
python3 rb/rbctl.py state
python3 rb/rbctl.py snap
```

服务日志位于 `logs/server_stdout.log` 和 `logs/segment_stdout.log`。

需要 VLA 时，在 `new_4090` 上额外启动：

```bash
./vla/start_model.sh
```

## 运行实验

```bash
# a / b / c 配对实验：使用相同的布局编号与任务指令
./sail/run_task.sh a --layout-id L1 "整理桌面"
./sail/run_task.sh b --layout-id L1 "整理桌面"
./sail/run_task.sh c --layout-id L1 "整理桌面"

# 允许 Agent 分配 VLA 技能，并开启双路监测
./sail/run_task.sh a --layout-id L1 --vla "整理桌面"

# 仅脚本执行，不调用 Agent
./sail/run_task.sh default "整理桌面"

# 全程由 Agent 直控
./sail/run_task.sh direct "整理桌面"
```

配对实验的 a、b、c 条件采用不同的失败恢复与 Agent 介入时机，具体定义见：

```bash
./sail/run_task.sh --help
```

每次配对实验前须按参考图复位到相同布局；布局、物品或任务指令变化时应使用新的 `--layout-id`。默认执行前需要人工确认。

只核对 Script plan 时可使用 `--plan-only`。该模式仍会让双臂回 home，并非完全无运动：

```bash
./sail/run_task.sh default --plan-only "把遥控器放进托盘"
```

## 日志与结果

- 单次实验：`logs/sail/<trial_id>/`
- 配对实验的参考图与共享数据：`logs/paired_20261212/<layout_id>/`
- 任务回放：`http://<上位机IP>:7091/`
- 主要结果：`summary.json`、`metrics.json`；人工复核模板为 `review.json`

汇总实验指标：

```bash
python3 sail/trial_metrics.py logs --csv summary.csv

# 填写各次实验的 review.json 后，汇总人工复核结果
python3 sail/trial_metrics.py logs --csv summary.csv --reviewed
```

## 测试

测试为离线运行，不会主动控制机械臂。需要 Python 3.11、`uv` 和 `robot_utils`：

```bash
cd rb

# 快速测试
./run_tests.sh

# 全量回归
./run_tests.sh full

# 串行运行指定测试
JOBS=1 ./run_tests.sh full test_task_plan.py
```

更多参数见 `./rb/run_tests.sh --help`。

## 文档

- `docs/plan_prompt.md`：任务计划格式、模型提示词与执行接口
- `docs/objects.md`：实验物体尺寸与托盘格号
- `docs/p2_tray_plan.md`：托盘任务设计
- `docs/trial_20261118_organizer.md`：历史实机试验记录

具体实现以源码为准，历史修改可通过 Git 提交记录查看。
