"""VLA 激活期间的周期 Agent 图像监测。监测在独立线程中进行，VLA 运动不被推理阻塞。

两种请求（2026-12-03 晚起，perceive=True，V1 缺省）：
  感知（perceive）：每隔 interval_s 取最新一帧，关闭思考、不带历史，模型只回答单帧的感知问题（目标物体是否在桌面 / 铲子里 /
    收纳盒内、铲子的状态），由程序按规则判定（_perception_rule）；规则首次满足时立即对更新的一帧再问一次（复核，recheck），
    两次判定相同才生效。同一时刻至多一个感知请求在途。
    松开铲子而目标物体仍在桌面（2026-12-04 起）按感知字段与归档的夹爪张开事件共同判定（见 _perception_rule）。
    停住不动不由监测判定（2026-12-04 起，原因见 GRIP_INDEX 上方的说明），由 rb 的结束判定在指令 60 s 不变时结束（stalled，vla_config.yml 的 llm_grasp_done_stall_s）。
  判定（judge）：每隔 judge_interval_s（0 / None 为不做），带观测历史与思考，模型直接给出 continue / stop / done，兜底规则之外的
    偏离（反复做同一个动作、越来越偏离等）；同时在途的请求不超过 max_inflight 个。
任一请求判定 stop / done 即生效，之后返回的判定作废。perceive=False 时只做判定请求，间隔为 interval_s（此前的方式）。
依据（2026-12-03 实机归档帧的离线实时回放，4 次运行各 2 遍）：带历史的思考判定在关键一帧思考 15~47 s；关闭思考并带历史时模型照抄
上一轮的描述（18:13 的“铲口贴在充电宝旁”从 15 s 重复到 80 s），且不按自己的观察套用规则；单帧感知 + 程序判定时 18:31 铲取失败
32.3 s 判定 stop（思考判定 34~38 s，实机 61.9 s），18:13 约 32 s，18:12 铲取成功的运行没有误停止，单次请求 p50 1.9 s、最长 2.7 s。
单帧感知偶有误判（18:31、18:13 各有一帧），因此规则满足后复核一次。

观测由 rb_server 发布：do 带 vla_observe=true 时（VLA 在 rb_server 进程内运行），最新观测写到 <ping 返回的 out>/vla/*_obs/latest.json，
字段与 yzy 副本 vla/observation.py 的相同（seq、wall_s、elapsed_s、prompt、state、images、chunks、started、runtime_event，images 为
同目录下的图像文件名）。

判定（2026-12-03 用户选择方案 B）：stop 时向 rb_server 发送 vla_stop（rb 放下夹持的工具或物体后回 home）；done（目标物体已放入收纳盒）只把该技能
记为完成、不停止 VLA，VLA 继续执行到自行结束（放回铲子、回位，由 rb 的结束判定结束）。判定 stop 或 done 后不再监测该次运行，
同一次 do 中之后的 VLA 运行照常监测（接管后 rb 继续执行后续各段）。

观测历史（history_calls > 0，2026-12-03）：同一次 VLA 运行（同一个 *_obs 目录）的各次监测组成一段只在末尾追加的多轮对话
[system, 观测 1, 判定 1, 观测 2, 判定 2, …, 当前观测]，Agent 据前后观测判断是否“越来越偏离”。消息只在末尾追加，前缀不变，
方舟隐式缓存可复用此前各轮（实测第 2~4 轮 cached_tokens 为 640 / 1280 / 1792，见 README）；请求带 prompt_cache_key
（每次运行一个取值）提升路由亲和。超过 history_calls 轮时一次性丢弃较早的一半，此后重新累积（每丢弃一次，缓存只在该次失效）。
已编码的图像随消息保留在内存中，不再读取文件（latest.json 所在目录只保留最新两组图像）。
图像：image_side 给出时按长边缩放后发送，detail 指定方舟的图像精细度（low：单图约 180 tokens，high：约 740 tokens，与发送尺寸无关；
缩小尺寸减少的是请求体，历史各轮的图像每次请求都会重新上传）。
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import generate_plan as gp

# 完成条件（正常停止条件）：2026-12-03 用户给出，各 VLA 技能相同——目标物体被放入收纳盒。
# 立即 stop 的情形（①②③）：2026-12-03 18:31 铲子抬起移向收纳盒时充电宝仍在桌面，监测到 61.9 s 才按“没有进展”判定 stop，因此写明
SYSTEM = ("你是 VLA 外部语义监测器。只输出 {action, params, reason}；action 只能是 continue、stop 或 done。"
          "技能的完成条件（正常停止条件）只有一个：skill_goal 中的目标物体已被放入收纳盒（storage box）。"
          "满足时即判定 done，不需要等待机械臂回位或放回铲子：done 把该技能记为完成并结束本次运行的监测，VLA 不停止，继续执行到"
          "自行结束（放回铲子、回位）。目标物体尚未放入收纳盒时不要 done。"
          "目标物体尚未放入收纳盒、任务正常推进时 continue；越来越偏离技能目标或出现需要接管的异常时 stop。"
          "出现以下情形时立即 stop，不等待后续动作：① 取物失败——铲子或夹爪已到过目标物体旁，随后抬起离开取物处或移向收纳盒，"
          "而目标物体仍留在桌面上（不在铲子上，也不在夹爪中）；② 目标物体掉落在收纳盒以外；③ 目标物体放入收纳盒之前，铲子掉落或被松开。"
          "拿起铲子、把铲子移到目标物体旁的过程中目标物体本来就在桌面上，不属于①。"
          "图像有观测与推理延迟，不确定时不要 done。")
SYSTEM_HISTORY = ("本次运行此前各次的观测（按时间顺序，elapsed_s 为 VLA 已运行的秒数）与你当时的判定列在当前观测之前："
                  "对照前后观测判断进展。物体或工具相对前几次没有向技能目标推进、反复做同一个动作、或离目标越来越远时，"
                  "视为越来越偏离；VLA 在两个步骤之间可能停顿十几秒（例如铲子抬起后等另一只夹爪来夹），停顿本身不算偏离，长时间不动由程序结束，不需要你判定 stop。reason 用一句话写明当前所处的阶段、目标物体与铲子的位置、夹爪状态，供下一次判定对照。")
DETAILS = ("low", "high")

# 感知请求（单帧、关闭思考）：只回答感知问题，判定由程序完成（见模块说明）。字段与取值与 2026-12-03 离线回放所用的相同。
# 2026-12-04 试过把“在铲子里”与“被夹爪夹着”拆成两项、要求两个腕部图像都看：离线回放 18:31（铲取失败、充电宝留在桌面）时模型
# 把空铲子答成“铲内有充电宝”、又答“被左夹爪夹着”，取物失败没有判出（原字段 12-03 回放两遍均约 34 s 判出），因此保持原字段；
# 10:46 那类误停止（夹爪已夹起目标物体）由取物失败规则的夹持前提（_holding，按夹爪宽度）排除
PERCEIVE_SYSTEM = (
    "你是 VLA 运行画面的感知器：只依据当前这一组图像回答下列问题，不推测技能接下来会做什么；看不清写 \"unknown\"。"
    "判定由程序完成，action 固定写 \"continue\"。只输出一个 JSON 对象，键的顺序固定：\n"
    '{"params": {"target_on_table": ..., "target_in_tool": ..., "target_in_box": ..., "tool": ..., "evidence": "..."}, '
    '"action": "continue", "reason": "..."}\n'
    "- target_on_table：head 图像中，目标物体是否在桌面上（不在铲子上，也不在收纳盒内）：yes / no / unknown\n"
    "- target_in_tool：能否看到目标物体在铲子里或被夹爪夹着（先看夹着铲子那条臂的腕部图像）：yes / no / unknown\n"
    "- target_in_box：目标物体是否已在收纳盒的格内：yes / no / unknown\n"
    "- tool：铲子的状态。on_table：在桌面上、未被夹起；held_near_target：被夹着、铲口在目标物体旁的桌面上；"
    "held_away：被夹着、不在目标物体旁（抬起、在收纳盒旁或上方、或在别处）；dropped：掉落；none：本技能不用铲子\n"
    "- evidence：一句话写依据（哪个相机看到了什么）；reason：一句话概括当前画面\n")
PERCEIVE_THINKING = {"type": "disabled"}
# 观测 state 的布局与 rb/vla_exec.py 相同：左臂关节 0:7、左夹爪 7、右臂关节 8:15、右夹爪 15。
# 停住不动（2026-12-03 晚起按关节角累计静止 10 s 判定 stop）于 2026-12-04 取消：12-04 11:09 实机右臂把装着充电宝的铲子停在收纳盒上方、
# 两臂静止约 17 s（28~45 s）时被该规则停止，用户判断不应介入。12-03 以来各次运行中这一步（铲子抬起后、左夹爪去夹之前）的停顿
# 4~10 s 后都恢复了运动（18:33 停 10 s 后于 20 s 恢复，而该规则正是按这次加的）。用户确定停顿至多等 1 分钟：停滞由 rb 的结束判定处理，
# 指令 60 s 不变即 stalled（vla_config.yml 的 llm_grasp_done_stall_s），之后的放下与回位同监测接管。
RECHECK_WAIT_S = 2.0  # 复核时等待更新一帧的上限（VLA 约每 0.2 s 发布一帧）
# 用夹爪宽度识别松开铲子和稳定夹持，避免误报取物失败。
GRIP_INDEX = {"left": 7, "right": 15}
ARM_NAME = {"left": "左", "right": "右"}
GRIP_STROKE_M = 0.03
# 夹爪夹着物体（取物失败规则的前提条件，不依赖图像）：夹爪宽度在 GRIP_HOLD_M 范围内、且在 GRIP_HOLD_TOL_M 内保持不少于 GRIP_HOLD_S。
# 下限大于夹着铲柄时的宽度（实测约 0.5 cm，全闭 0.3 cm），只夹着铲子不算；上限低于张开宽度（约 8~10 cm）。
# 2026-12-04 10:46 实机左夹爪夹着充电宝（厚约 1.5 cm）时为 1.7 cm，保持约 6 s 直到停止
GRIP_HOLD_M = (0.008, 0.07)
GRIP_HOLD_TOL_M = 0.002
GRIP_HOLD_S = 1.0
# 松开铲子而目标物体仍在桌面（取物失败的另一种情形，_perception_rule）：铲子到过目标物体旁之后，有夹爪张开（宽度从低点回升不少于
# GRIP_STROKE_M，按归档的逐帧宽度），且感知答“铲子在桌面上、未被夹起，目标物体在桌面上、不在铲子里、不在收纳盒内”。
# 依据（2026-12-04 11:43 实机平板）：右臂夹着铲子到平板旁、没有铲起，约 40 s 松开铲子放在桌上，45~54 s 右夹爪在收纳盒隔板上合拢，
# 77 s VLA 自行结束（done）时平板一直在桌面。原有规则不覆盖：取物失败要求铲子“被夹着离开”，铲子放回桌面时不满足；思考判定
# 3 次都是 continue（75 s 时答“处于取铲子阶段”）。要求先有夹爪张开：拿起铲子、铲取的过程中感知也会把被夹着、贴在桌面上的铲子
# 答成在桌面上（该次 16.8 s、21.7 s），只按感知字段会误停止。离线核对（12-03 18:12 以来 15 次运行，实际记录的感知结果 + 下发的
# 夹爪指令）：只有该次平板运行满足，最早于 39.9 s；包括 12-04 11:35 充电宝完整放入在内的其余各次不满足


class VlaAgentMonitor:
    def __init__(self, agent, transport, root: Path, interval_s: float, log, ask=None, io_prefix: str = "vla_monitor",
                 history_calls: int = 0, image_side: int | None = None, detail: str = "high", stop_vla: bool = True,
                 notes: dict | None = None, max_inflight: int = 1, reasoning_effort: str | None = None,
                 perceive: bool = False, judge_interval_s: float | None = None):
        """ask：调度器的 Agent 调用入口 ask(stem, messages, io, images=..., request=..., cache_key=...) → (action, meta)，同时把输入与
        最终输出存到 agent_io/（SailRunner._ask_agent，文件名 <io_prefix>_<第几次>）；为 None 时直接调用 agent.decide，不存文件。
        history_calls：每次请求附带的此前监测轮数上限（0 = 只发当前观测，即 2026-12-03 之前的行为）；image_side：发送图像的长边像素
        （None = 原尺寸）；detail：方舟图像精细度 low / high。缺省值即原有行为，供 V0 的结束判定使用；V1 的周期监测由调度器传入。
        stop_vla：判定 stop 时是否向 rb_server 发送 vla_stop（V0 的结束判定在 VLA 结束之后进行，传 False）。
        notes：{VLA prompt: 场景与过程说明}（登记表的 monitor_scene 与各任务的 monitor，见 task_plan.vla_monitor_notes），按观测的 prompt
        附在 system 消息末尾；没有对应说明时只发通用规则。max_inflight：同时在途的请求数上限（见模块说明）。
        reasoning_effort：判定请求的思考强度（方舟 reasoning_effort，None 为模型缺省），原样传给 agent.decide。
        perceive：True 时每隔 interval_s 做感知请求、每隔 judge_interval_s 做判定请求（0 / None 为不做）；False 时只做判定请求，
        间隔为 interval_s（见模块说明）。max_inflight、reasoning_effort、history_calls 只用于判定请求。"""
        if interval_s <= 0:
            raise ValueError("VLA Agent 监测间隔必须大于 0")
        if history_calls < 0:
            raise ValueError("VLA Agent 监测的历史轮数不能小于 0")
        if image_side is not None and image_side < 32:
            raise ValueError("VLA Agent 监测的图像长边至少 32 像素")
        if detail not in DETAILS:
            raise ValueError(f"VLA Agent 监测的图像精细度只能是 {' / '.join(DETAILS)}")
        if max_inflight < 1:
            raise ValueError("VLA Agent 监测同时在途的请求数至少为 1")
        if judge_interval_s is not None and judge_interval_s < 0:
            raise ValueError("VLA Agent 判定请求的间隔不能小于 0")
        self.agent = agent
        self.transport = transport
        self.root = Path(root)
        self.interval_s = float(interval_s)
        self.log = log
        self.ask = ask
        self.io_prefix = io_prefix
        self.history_calls = int(history_calls)
        self.image_side = None if image_side is None else int(image_side)
        self.detail = detail
        self.stop_vla = bool(stop_vla)
        self.notes = dict(notes or {})
        self.max_inflight = int(max_inflight)
        self.reasoning_effort = reasoning_effort
        self.perceive = bool(perceive)
        self.judge_interval_s = float(judge_interval_s) if judge_interval_s else None
        self.calls = 0
        self.triggered = False    # 是否有 stop 判定停止了 VLA
        self.completed = False    # 是否有 done 判定
        self.decisions = []       # 生效的判定（每次运行至多一个）：{"action", "reason", "source", "run", "seq", "elapsed_s", "wall_s", "vla_stopped"}
        self._decided = set()     # 已作出判定的运行（观测目录名）：不再监测
        self.start_wall = None
        self._closing = threading.Event()
        self._seen = {"judge": set(), "perceive": set()}     # 各种请求已经取用的观测 (latest.json 路径, seq)
        self._thread = None
        self._workers = []        # 发起请求的线程（每个请求一个）：(请求种类, 线程)
        # 各次运行（观测目录名）的感知状态：{"near": 铲子到过目标物体旁,
        # "states_at": 已读到的 states.jsonl 字节位置, "grip": {臂: {"closing", "ref", "closes", "anchor", "since", "t", "w"}}
        # （见 _ingest_states）}
        self._perception = {}
        self._lock = threading.Lock()   # 保护计数、观测历史与判定（多个请求同时在途时由不同线程更新）
        self._run_dir = None      # 当前对话所属的观测目录（一次 VLA 运行）；换目录时清空历史
        self._turns = []          # 本次运行此前各轮，按观测序号排列：{"seq", "user": 消息, "assistant": 消息, "images": 图像来源}

    def start(self) -> None:
        if self._thread is not None:
            return
        self.start_wall = time.time()
        self.log("vla_monitor_start", root=str(self.root), interval_s=self.interval_s, perceive=self.perceive,
                 judge_interval_s=self.judge_interval_s if self.perceive else self.interval_s)
        self._thread = threading.Thread(target=self._run, name="sail-vla-monitor", daemon=True)
        self._thread.start()

    @property
    def decision(self):
        """最近一次生效的判定（没有时为 None）。"""
        return self.decisions[-1] if self.decisions else None

    @property
    def takeovers(self) -> int:
        """停止了 VLA 的 stop 判定次数。"""
        return sum(d["action"] == "stop" and d["vla_stopped"] for d in self.decisions)

    def stop(self) -> None:
        self._closing.set()
        if self._thread is not None:
            self._thread.join()
        for _, worker in self._workers:   # 等待在途的请求返回（返回的判定作废，只记录）
            worker.join()
        self.log("vla_monitor_stop", calls=self.calls, triggered=self.triggered, completed=self.completed)

    def _latest(self, channel: str = "judge"):
        """最新的、该种请求尚未取用、所属运行尚未判定的观测：(latest.json 路径, manifest, key)；没有时为 None。"""
        seen = self._seen[channel]
        candidates = []
        for path in self.root.glob("*_obs/latest.json"):
            try:
                candidates.append((path.stat().st_mtime, path))
            except OSError:
                continue
        for _, path in sorted(candidates, reverse=True):
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            key = (str(path), int(manifest.get("seq", 0)))
            if key in seen or path.parent.name in self._decided:
                continue
            if self.start_wall is not None and float(manifest.get("wall_s", 0.0)) < self.start_wall:
                seen.add(key)
                continue
            return path, manifest, key
        return None

    def _system(self, prompt) -> dict:
        """system 消息：通用规则 + 观测历史说明 + 该技能的场景与过程说明（同一次运行的 prompt 不变，消息前缀不变，不影响缓存）。"""
        note = self.notes.get(prompt)
        return {"role": "system", "content": SYSTEM + (SYSTEM_HISTORY if self.history_calls > 0 else "")
                + (f"本技能的场景与过程：{note}" if note else "")}

    def _sent_size(self, file: Path):
        """按 image_side 缩放后的 (宽, 高)；image_side 为 None 或图像已不大于它时为 None（按原尺寸发送）。"""
        if self.image_side is None:
            return None
        import cv2

        img = cv2.imread(str(file))
        if img is None:
            raise OSError(f"无法读取 VLA 观测图像 {file}")
        h, w = img.shape[:2]
        scale = self.image_side / max(w, h)
        return None if scale >= 1.0 else (max(1, round(w * scale)), max(1, round(h * scale)))

    def _observation(self, path: Path, manifest: dict) -> tuple[dict, dict]:
        """当前观测的 user 消息与各图像的来源（请求文件的 images：latest.json 同目录的文件只保留最新两组，archive 为另存全部图像的
        目录中的同名文件，sent_size 为发送尺寸，None 表示原尺寸）。"""
        payload = {"skill_goal": manifest.get("prompt"), "robot_state": manifest.get("state"),
                   "elapsed_s": manifest.get("elapsed_s"), "runtime_event": manifest.get("runtime_event"),
                   "chunks": manifest.get("chunks"), "started": manifest.get("started")}
        content = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]
        archive = manifest.get("archive_dir")
        sources = {}
        for name, filename in (manifest.get("images") or {}).items():
            file = path.parent / filename
            size = self._sent_size(file)
            content.append({"type": "text", "text": name})
            content.append({"type": "image_url", "image_url": {"url": gp.image_url(file, size=size), "detail": self.detail}})
            sources[name] = {"path": str(file), "archive": str(Path(archive) / filename) if archive else None,
                             "sent_size": list(size) if size else None, "detail": self.detail}
        return {"role": "user", "content": content}, sources

    def _history(self, run_dir: Path) -> list:
        """本次运行此前保留的各轮。换了观测目录（下一次 VLA 运行）时清空；超过 history_calls 轮时丢弃较早的一半（见模块说明）。"""
        if self.history_calls <= 0:
            return []
        if run_dir != self._run_dir:
            self._run_dir, self._turns = run_dir, []
        if len(self._turns) > self.history_calls:
            self._turns = self._turns[len(self._turns) - (self.history_calls + 1) // 2:]
        return self._turns

    def _cache_key(self, run_dir: Path) -> str | None:
        """方舟 prompt_cache_key：每次运行一个不含路径原文的取值（只在有历史时使用，单轮请求之间没有公共的长前缀）。"""
        if self.history_calls <= 0:
            return None
        return "vla_monitor_" + hashlib.sha1(f"{self.io_prefix}|{run_dir}".encode("utf-8")).hexdigest()[:20]

    def process(self, path: Path, manifest: dict) -> None:
        t0 = time.time()
        io = {}
        run_dir = Path(path).parent
        with self._lock:
            self.calls += 1
            call = self.calls
            history = list(self._history(run_dir))     # 副本：本轮的判定随后插入 self._turns，不计入本次请求
        try:
            user, sources = self._observation(path, manifest)
            messages = [self._system(manifest.get("prompt"))] + [m for t in history for m in (t["user"], t["assistant"])] + [user]
            key = self._cache_key(run_dir)
            kw = {k: v for k, v in (("cache_key", key), ("reasoning_effort", self.reasoning_effort)) if v}
            if self.ask is None:
                action, meta = self.agent.decide(messages, **kw)
            else:
                request = {"messages": gp.loggable_messages(messages), "images": sources,
                           "history_images": [t["images"] for t in history], "cache_key": key}
                action, meta = self.ask(f"{self.io_prefix}_{call:03d}", messages, io, images=sources, request=request, **kw)
        except Exception as exc:  # 单次监测失败不改变 VLA 运行；记录后等待下一个周期（该轮不计入历史）
            self.log("vla_monitor_error", error=str(exc), seconds=round(time.time() - t0, 3), **io)
            return
        if self.history_calls > 0:
            reply = {k: action.get(k) for k in ("action", "params", "reason") if k in action}
            turn = {"seq": int(manifest.get("seq") or 0), "user": user, "images": sources,
                    "assistant": {"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)}}
            with self._lock:
                if run_dir == self._run_dir:          # 请求在途期间换了运行：该轮不计入新运行的历史
                    # 同时在途的请求可能晚于更新的观测返回：按观测序号插入，保持历史的时间顺序
                    at = len(self._turns)
                    while at > 0 and self._turns[at - 1]["seq"] > turn["seq"]:
                        at -= 1
                    self._turns.insert(at, turn)
        # obs_age_s：观测拍摄（latest.json 的 wall_s）到 Agent 给出判定的时长，含发布周期内的等待与请求在途时间
        obs_age = round(time.time() - float(manifest["wall_s"]), 3) if manifest.get("wall_s") else None
        self.log("vla_monitor_call", channel="judge", action=action, seconds=round(time.time() - t0, 3), history=len(history),
                 obs_age_s=obs_age, run=run_dir.name, seq=manifest.get("seq"), **io, **meta)
        with self._lock:      # 同时返回的两个判定不重复发送 vla_stop；先返回的 stop / done 生效
            self._decide(action, run_dir, manifest)

    # ---- 感知请求与程序判定 -------------------------------------------------------------------------------------- #

    def _perceive_system(self, prompt) -> dict:
        note = self.notes.get(prompt)
        return {"role": "system", "content": PERCEIVE_SYSTEM + (f"本技能的场景与过程：{note}" if note else "")}

    def _perceive_once(self, path: Path, manifest: dict, channel: str):
        """一次单帧感知请求（关闭思考、不带历史）；返回观察字段（params），请求失败时为 None。"""
        t0 = time.time()
        io = {}
        run_dir = Path(path).parent
        with self._lock:
            self.calls += 1
            call = self.calls
        try:
            user, sources = self._observation(path, manifest)
            messages = [self._perceive_system(manifest.get("prompt")), user]
            if self.ask is None:
                action, meta = self.agent.decide(messages, thinking=PERCEIVE_THINKING)
            else:
                request = {"messages": gp.loggable_messages(messages), "images": sources, "channel": channel}
                action, meta = self.ask(f"{self.io_prefix}_{call:03d}_{channel}", messages, io, images=sources, request=request,
                                        thinking=PERCEIVE_THINKING)
        except Exception as exc:  # 单次感知失败不改变 VLA 运行；记录后等待下一个周期
            self.log("vla_monitor_error", channel=channel, error=str(exc), seconds=round(time.time() - t0, 3), **io)
            return None
        obs_age = round(time.time() - float(manifest["wall_s"]), 3) if manifest.get("wall_s") else None
        self.log("vla_monitor_call", channel=channel, action=action, seconds=round(time.time() - t0, 3), history=0, obs_age_s=obs_age,
                 run=run_dir.name, seq=manifest.get("seq"), **io, **meta)
        params = action.get("params")
        return params if isinstance(params, dict) else {}

    def _state(self, run: str) -> dict:
        return self._perception.setdefault(run, {"near": False, "near_t": 0.0, "states_at": 0, "grip": {}})

    def _ingest_states(self, run: str, manifest: dict) -> None:
        """读取归档目录 states.jsonl 中此前未读的各帧（观测约每 0.2 s 一帧，感知周期之间的变化也计入），按各夹爪宽度更新：
        记录张开事件与夹持状态。缺少归档时跳过，写到一半的行留到下一次读取。"""
        archive = manifest.get("archive_dir")
        if not archive:
            return
        st = self._state(run)
        try:
            with open(Path(archive) / "states.jsonl", "rb") as f:
                f.seek(st["states_at"])
                data = f.read()
        except OSError:
            return
        end = data.rfind(b"\n") + 1
        st["states_at"] += end
        for line in data[:end].splitlines():
            try:
                row = json.loads(line)
                t, state = float(row["elapsed_s"]), row["state"]
                widths = {arm: float(state[i]) for arm, i in GRIP_INDEX.items()}
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            for arm, w in widths.items():
                g = st["grip"].setdefault(arm, {"closing": False, "ref": w, "opens": [], "anchor": None,
                                                "since": None})
                g["t"], g["w"] = t, w
                if not g["closing"]:          # 张开或保持中：跟踪高点，从高点下降 GRIP_STROKE_M 记一次合拢
                    if w > g["ref"]:
                        g["ref"] = w
                    elif w <= g["ref"] - GRIP_STROKE_M:
                        g["closing"], g["ref"] = True, w
                elif w < g["ref"]:            # 合拢中：跟踪低点，从低点回升 GRIP_STROKE_M 才算张开
                    g["ref"] = w
                elif w >= g["ref"] + GRIP_STROKE_M:
                    g["closing"], g["ref"] = False, w
                    g["opens"].append(t)
                # 夹持：宽度在范围内、且与这一段开始时的宽度相差不超过 GRIP_HOLD_TOL_M；离开范围或变化超过容差时重新开始计时
                if not GRIP_HOLD_M[0] <= w <= GRIP_HOLD_M[1]:
                    g["anchor"] = g["since"] = None
                elif g["anchor"] is None or abs(w - g["anchor"]) > GRIP_HOLD_TOL_M:
                    g["anchor"], g["since"] = w, t

    def _holding(self, run: str) -> dict:
        """当前夹着物体的夹爪：{臂: (宽度 m, 已保持 s)}（按 _ingest_states 已读到的最新一帧）。"""
        out = {}
        for arm, g in self._state(run)["grip"].items():
            if g.get("since") is not None and g["t"] - g["since"] >= GRIP_HOLD_S:
                out[arm] = (g["w"], g["t"] - g["since"])
        return out

    def _skip_for_holding(self, run: str, rule: str, evidence: str) -> bool:
        """有夹爪处于夹持状态（_holding，按夹爪宽度、不依赖图像）时记 vla_monitor_rule_skipped 并返回 True：目标物体可能已被夹起
        （2026-12-04 起：正常过程中夹爪从铲中夹起目标物体后，空铲子被放回桌面；感知可能把桌上外观相近的物体认作目标物体）。"""
        holding = self._holding(run)
        if not holding:
            return False
        desc = "，".join(f"{ARM_NAME[arm]}夹爪宽度 {w * 100:.1f} cm、已保持 {s:.1f} s" for arm, (w, s) in holding.items())
        self.log("vla_monitor_rule_skipped", rule=rule, run=run, holding=desc, evidence=evidence,
                 reason=f"感知字段满足判定条件，但夹爪夹着物体（{desc}），目标物体可能已被夹起，不判定")
        return True

    def _perception_rule(self, run: str, fields: dict):
        """按单帧观察字段与本次运行此前的观察判定：返回 (action, 理由) 或 None。tool 为 held_near_target 时记下“铲子到过目标物体旁”
        及其时刻（已读到的最新一帧）。取物失败的两种情形：铲子被夹着离开（pick_failure）；铲子到过目标物体旁之后有夹爪张开、
        铲子在桌面上（tool_released，见 GRIP_HOLD_S 之后的说明）。两者都要求没有夹爪处于夹持状态（_skip_for_holding）。"""
        st = self._state(run)
        if fields.get("tool") == "held_near_target" and not st["near"]:
            st["near"] = True
            st["near_t"] = max((g["t"] for g in st["grip"].values()), default=0.0)
        evidence = str(fields.get("evidence") or "").strip()
        if fields.get("target_in_box") == "yes":
            return "done", f"目标物体已在收纳盒内（{evidence}）"
        left_on_table = (st["near"] and fields.get("target_in_tool") == "no" and fields.get("target_on_table") == "yes")
        if left_on_table and fields.get("tool") == "held_away":
            if self._skip_for_holding(run, "pick_failure", evidence):
                return None
            return "stop", f"取物失败：铲子到过目标物体旁后已离开，目标物体仍在桌面上、不在铲子里（{evidence}）"
        if left_on_table and fields.get("tool") == "on_table" and fields.get("target_in_box") == "no":
            opened = sorted((t, arm) for arm, g in st["grip"].items() for t in g["opens"] if t >= st["near_t"])
            if opened:
                if self._skip_for_holding(run, "tool_released", evidence):
                    return None
                t, arm = opened[0]
                return "stop", (f"取物失败：铲子到过目标物体旁，{ARM_NAME[arm]}夹爪在 {t:.0f} s 张开后铲子在桌面上，目标物体仍在桌面上、"
                                f"不在铲子里也不在收纳盒内（{evidence}）")
        if fields.get("tool") == "dropped":
            return "stop", f"目标物体放入收纳盒之前铲子掉落（{evidence}）"
        return None

    def _newer(self, path: Path, manifest: dict):
        """同一次运行中比 manifest 更新的一帧（复核用）；RECHECK_WAIT_S 内没有更新的一帧（VLA 已结束）或正在关闭时为 None。"""
        deadline = time.monotonic() + RECHECK_WAIT_S
        while not self._closing.is_set():
            try:
                newer = json.loads(Path(path).read_text(encoding="utf-8"))
                if int(newer.get("seq", 0)) > int(manifest.get("seq", 0)):
                    return newer
            except (OSError, json.JSONDecodeError, ValueError):
                pass
            if time.monotonic() >= deadline:
                return None
            self._closing.wait(0.05)
        return None

    def perceive_tick(self, path: Path, manifest: dict) -> None:
        """单帧感知，规则命中时用更新的一帧复核，两次判定相同才生效。"""
        run_dir = Path(path).parent
        with self._lock:
            self._ingest_states(run_dir.name, manifest)
        fields = self._perceive_once(path, manifest, "perceive")
        if fields is None:
            return
        with self._lock:
            hit = self._perception_rule(run_dir.name, fields)
        if hit is None:
            return
        newer = self._newer(path, manifest)
        if newer is None:
            self.log("vla_monitor_recheck", run=run_dir.name, seq=manifest.get("seq"), rule=hit[0], confirmed=False,
                     note="没有更新的观测（VLA 可能已结束）")
            return
        self._seen["perceive"].add((str(path), int(newer.get("seq", 0))))
        fields2 = self._perceive_once(path, newer, "recheck")
        with self._lock:
            self._ingest_states(run_dir.name, newer)        # 复核时按更新的夹爪状态判定
            hit2 = self._perception_rule(run_dir.name, fields2) if fields2 is not None else None
        confirmed = hit2 is not None and hit2[0] == hit[0]
        self.log("vla_monitor_recheck", run=run_dir.name, seq=manifest.get("seq"), recheck_seq=newer.get("seq"), rule=hit[0],
                 confirmed=confirmed, reason=hit[1])
        if confirmed:
            reason = f"{hit2[1]}；感知 seq {manifest.get('seq')} 与复核 seq {newer.get('seq')} 一致"
            with self._lock:
                self._decide({"action": hit2[0], "reason": reason}, run_dir, newer, source="perceive")

    def _decide(self, action: dict, run_dir: Path, manifest: dict, source: str = "judge") -> None:
        """判定来源为 judge（带历史推理）或 perceive（单帧感知和复核）。"""
        if self._closing.is_set() or run_dir.name in self._decided:
            self.log("vla_monitor_discard_after_stop", action=action)
            return
        kind = action.get("action")
        if kind in ("stop", "done"):
            reason = action.get("reason") or (action.get("params") or {}).get("reason")
            result = None
            if kind == "stop" and self.stop_vla:
                # run：判定所针对的观测目录名。rb_server 只停止该次运行；判定期间该次运行已经结束（VLA 自行判定结束，或下一次
                # VLA 已经开始）时回复 vla_stopped: false，这一判定作废，不停止其他运行、不把旧观测的判定记到别的任务上
                try:
                    result = self.transport({"cmd": "vla_stop", "run": run_dir.name, "action": kind, "reason": reason})
                except Exception as exc:  # noqa: BLE001
                    # 发送失败（rb_server 不可达、拒绝该指令等）：VLA 没有被停止，这一判定不生效，下一个周期照常监测（可再次判定 stop）。
                    # 不让监测线程因异常退出，不改用硬件急停
                    self.log("vla_monitor_error", error=f"vla_stop 失败：{exc}", run=run_dir.name)
                    return
                if not (result or {}).get("vla_stopped"):
                    self._decided.add(run_dir.name)
                    self.log("vla_monitor_discard_stale", action=action, reason=reason, run=run_dir.name, result=result)
                    return
            stopped = bool((result or {}).get("vla_stopped"))
            self.triggered = self.triggered or stopped
            self.completed = self.completed or kind == "done"
            self._decided.add(run_dir.name)
            self.decisions.append({"action": kind, "reason": reason, "source": source, "run": run_dir.name, "seq": manifest.get("seq"),
                                   "elapsed_s": manifest.get("elapsed_s"), "wall_s": round(time.time(), 3), "vla_stopped": stopped})
            self.log("vla_monitor_complete" if kind == "done" else "vla_monitor_takeover", reason=reason, source=source,
                     run=run_dir.name, seq=manifest.get("seq"), elapsed_s=manifest.get("elapsed_s"), result=result)
        elif kind != "continue":
            self.log("vla_monitor_error", error=f"未知监测动作 {kind!r}")

    def _channels(self) -> dict:
        """各种请求的 (间隔 s, 同时在途上限, 处理函数)。"""
        if not self.perceive:
            return {"judge": (self.interval_s, self.max_inflight, self.process)}
        out = {"perceive": (self.interval_s, 1, self.perceive_tick)}
        if self.judge_interval_s:
            out["judge"] = (self.judge_interval_s, self.max_inflight, self.process)
        return out

    def _run(self) -> None:
        """各种请求按各自的间隔对最新观测发起（每个请求一个线程）；在途请求达到该种的上限时等到有请求返回再发起。"""
        channels = self._channels()
        next_at = {name: time.monotonic() for name in channels}
        while not self._closing.is_set():
            now = time.monotonic()
            self._workers = [(n, w) for n, w in self._workers if w.is_alive()]
            started = False
            for name, (interval, limit, target) in channels.items():
                if now < next_at[name] or sum(n == name for n, _ in self._workers) >= limit:
                    continue
                latest = self._latest(name)
                if latest is None:
                    continue
                path, manifest, key = latest
                self._seen[name].add(key)
                worker = threading.Thread(target=target, args=(path, manifest), name=f"sail-vla-monitor-{name}", daemon=True)
                self._workers.append((name, worker))
                worker.start()
                next_at[name] = now + interval
                started = True
            if not started:
                self._closing.wait(0.05)
