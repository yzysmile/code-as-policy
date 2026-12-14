"""执行器信号：带类型的失败、内部恢复的开关（RecoveryPolicy）。pickplace.py 发出，调度器（sail/）读取；只依赖标准库。

信号的三个类别（cls）：
  intermediate    内部恢复还会处理的失败：只记录，不交给 Agent；
  terminal        这一件不再由执行器继续处理：交给 Agent 的唯一触发（trigger 说明原因）；
  low_confidence  执行继续、估计降级：只作诊断。

失败类型的来源（source）按可信程度排列：
  explicit  抛出异常处用 tag() 标注（确定）；
  class     按异常类型判断（例如 target.InitError）；
  kind      按执行器已有的失败类别（"miss"）；
  text      按错误文本匹配（兼容尚未标注的异常；文本改动会使它失效，统计时须单独列出）；
  none      没有匹配到，类型为 unknown，原文保留在 error 中。
"""

from __future__ import annotations

import itertools
import time
from dataclasses import asdict, dataclass
from typing import Optional

REJECT_STAGES = ("format", "capability", "resolve", "precheck")    # do 在运动之前的各检查阶段（rb_server._do）
FAILURE_TYPES = (
    "transfer_path_infeasible", "no_free_placement_slot", "approach_path_infeasible", "planning_budget_exhausted",
    "missed_grasp", "grasp_segment_infeasible", "tracking_init_failed", "gripper_width_overflow",
    "terminal_check_failed", "post_grasp_transfer_failed", "predispatch_recheck_failed", "approach_timeout",
    "placement_unverified",                                # 执行器认为已放入，放入后的检查发现物体不在容器中（夹空误判、脱落等）
    *(f"{s}_rejected" for s in REJECT_STAGES),             # do 在运动之前被拒绝（见 rejected）
)
UNKNOWN = "unknown"
CLASSES = ("intermediate", "terminal", "low_confidence")
TRIGGERS = ("internal_recovery_exhausted", "first_typed_failure", "internal_recovery_once_failed", "unverified", "exit_failed", "rejected")
MODES = ("internal", "immediate", "single", "once", "abc_first", "abc_once")

_seq = itertools.count(1)


@dataclass(frozen=True)
class RecoveryPolicy:
    """执行器内部恢复（固定规则）的开关。internal：全部开启（缺省行为）；immediate：全部关闭，当前这一件第一次可恢复的失败即成为
    终止失败、本次任务到此返回（SAIL 的条件 b）；single：每件物体只实际尝试一次（不立即重试、不排到队尾重试 / 换臂，第一次即用完整的
    规划预算），某件失败不中止其余物体；不运动的规划层回退（回 home 后再规划、顶抓 ↔ 侧抓）照常。SAIL 条件 c 的 --agent-scope batch 中 Agent
    整体重新规划之后的执行使用（每件至多再抓一次，失败即为任务失败）。once：第一次失败后当场按固定规则恢复一次（没有夹到 / 脱落、
    搬运被拒已放回时原臂重试，规划不通过且另一条臂可达时换臂重试；不排到队尾、不延后重排，第一次即用完整的规划预算），恢复后再失败
    （trigger internal_recovery_once_failed）或规则不给出恢复（first_typed_failure）即为终止失败、本次任务到此返回；一次尝试之内的
    规划层回退（回 home 后再规划、顶抓 ↔ 侧抓）照常（SAIL 的条件 d，2026-12-04 用户定义）。

    retry_now           没有夹到 / 脱落、搬运被拒已放回：立即重试一次
    retry_later         队列末尾按 retry_list 重试（含换臂、阻挡物搬走后重排）
    replan_from_home    从当前位置规划不通过、机械臂没有动：回 home 后再规划一次
    grasp_mode_switch   顶抓 ↔ 侧抓的切换（side_fallback、to_top）
    reorder             预先规划判定不可行时先做其余物体（pre_skip）
    short_first_budget  第一次尝试用较短的规划预算（PLAN_FIRST_S），用完后排到队尾用完整预算重试；关闭时第一次即用完整预算
    """

    mode: str = "internal"
    retry_now: bool = True
    retry_later: bool = True
    replan_from_home: bool = True
    grasp_mode_switch: bool = True
    reorder: bool = True
    short_first_budget: bool = True

    @classmethod
    def of(cls, mode: str) -> "RecoveryPolicy":
        if mode == "internal":
            return cls()
        # 配对实验：每次尝试共享完整规划预算。重试只由 skip 统一发起并计数。
        if mode in ("immediate", "abc_first", "abc_once"):
            return cls(mode=mode, retry_now=False, retry_later=False, replan_from_home=False, grasp_mode_switch=False,
                       reorder=False, short_first_budget=False)
        if mode == "single":
            # reorder 关闭：pre_skip 推迟的物体靠队尾重试（retry_later）再做，single 不做队尾重试
            return cls(mode="single", retry_now=False, retry_later=False, reorder=False, short_first_budget=False)
        if mode == "once":
            # 当场恢复由 recover_once 处理（pickplace.run 的 skip），不用 retry_now / retry_later 的排队
            return cls(mode="once", retry_now=False, retry_later=False, reorder=False, short_first_budget=False)
        raise ValueError(f"recovery_mode 须为 {' / '.join(MODES)}，收到 {mode!r}")

    @property
    def stop_on_first_failure(self) -> bool:
        return self.mode in ("immediate", "abc_first")

    @property
    def recover_once(self) -> bool:
        """第一次失败后当场恢复一次、再失败即终止（once）。"""
        return self.mode in ("once", "abc_once")

    def to_dict(self) -> dict:
        return asdict(self)


def policy_of(svc) -> RecoveryPolicy:
    """svc.recovery（rb_server 的 do 按 recovery_mode 设置）；没有时为缺省（全部开启）。"""
    p = getattr(svc, "recovery", None)
    return p if isinstance(p, RecoveryPolicy) else RecoveryPolicy()


def tag(exc: BaseException, failure_type: str, **details) -> BaseException:
    """在抛出异常处标注失败类型与结构化细节（数值用 SI 以外的单位时在键名中写明，如 width_cm）。已有的细节保留，同名键以新值为准。"""
    if failure_type not in FAILURE_TYPES:
        raise ValueError(f"未登记的失败类型 {failure_type!r}")
    exc.failure_type = failure_type
    exc.failure_details = {**getattr(exc, "failure_details", {}), **{k: v for k, v in details.items() if v is not None}}
    return exc


def _from_text(text: str) -> Optional[str]:
    """按错误文本归类（顺序有意义：先匹配特征更明确的）。"""
    if "没有夹到" in text or "夹紧后物体脱落" in text:
        return "missed_grasp"
    if "物体已放回原处" in text or ("搬运" in text and "夹起后" in text):
        return "post_grasp_transfer_failed"                # 先于“下发前”：夹起后的搬运被下发前复查拒绝，属于夹起后的失败
    if "没有放得进的空放置位" in text or "没有空放置位" in text or "一个格只放一件" in text:
        return "no_free_placement_slot"
    if "规划预算" in text or "规划时间" in text or "规划超时" in text:
        return "planning_budget_exhausted"
    if "跟踪初始化" in text or "InitError" in text:
        return "tracking_init_failed"
    if "放不进夹爪" in text or ("夹爪" in text and ("宽度" in text or "量程" in text)):
        return "gripper_width_overflow"
    if "下发前" in text or "预备检查" in text:
        return "predispatch_recheck_failed"
    if "s 内未完成" in text or ("接近" in text and "超时" in text):
        return "approach_timeout"
    if "末段" in text or "终止检查" in text:
        return "terminal_check_failed"
    if "抓取段" in text:
        return "grasp_segment_infeasible"
    if "搬运" in text or "转移路径" in text or "释放位" in text:
        return "transfer_path_infeasible"
    if "接近" in text or "预抓取" in text:
        return "approach_path_infeasible"
    if "抓取" in text:
        return "grasp_segment_infeasible"
    return None


def classify(msg: str = "", kind: str = "other", exc: Optional[BaseException] = None, explicit: Optional[str] = None) -> tuple[str, str]:
    """返回 (失败类型, 来源)。优先级：explicit（参数或异常上的 failure_type）→ 异常类型 → kind → 文本 → unknown。"""
    ft = explicit or getattr(exc, "failure_type", None)
    if ft in FAILURE_TYPES:
        return ft, "explicit"
    e = exc
    while e is not None:                                   # 沿 __cause__ 查找：包装后的异常保留原因的类型
        if getattr(e, "failure_type", None) in FAILURE_TYPES:
            return e.failure_type, "explicit"
        if type(e).__name__ == "InitError":
            return "tracking_init_failed", "class"
        e = e.__cause__
    if kind == "miss":
        return "missed_grasp", "kind"
    if kind == "unverified":
        return "placement_unverified", "kind"
    ft = _from_text(str(msg or ""))
    return (ft, "text") if ft else (UNKNOWN, "none")


def details_of(exc: Optional[BaseException]) -> dict:
    out: dict = {}
    chain = []
    e = exc
    while e is not None:
        chain.append(e)
        e = e.__cause__
    for e in reversed(chain):                              # 外层异常的细节覆盖原因的
        out.update(getattr(e, "failure_details", {}) or {})
    return out


def failure(name: str, arm: Optional[str], msg: str, kind: str = "other", exc: Optional[BaseException] = None,
            explicit: Optional[str] = None, **details) -> dict:
    """一次失败的记录（中间事件）。之后由 terminal() 升为终止失败。"""
    ft, src = classify(msg, kind, exc, explicit)
    return {"event_id": f"f{next(_seq):04d}", "t": round(time.time(), 3), "name": name, "arm": arm, "error": msg, "kind": kind,
            "cls": "intermediate", "failure_type": ft, "type_source": src, "terminal": False, "trigger": None,
            "details": {**details_of(exc), **{k: v for k, v in details.items() if v is not None}}}


def terminal(entry: dict, trigger: Optional[str] = None) -> dict:
    """把一次失败的记录转换为终止失败（副本；原记录不变）。没有类型的旧记录在此补上。"""
    out = dict(entry)
    if out.get("failure_type") not in FAILURE_TYPES:
        out["failure_type"], out["type_source"] = classify(out.get("error") or "", out.get("kind", "other"))
    out.setdefault("event_id", f"f{next(_seq):04d}")
    out.setdefault("t", round(time.time(), 3))
    out.setdefault("details", {})
    out["cls"], out["terminal"] = "terminal", True
    out["trigger"] = trigger or out.get("trigger") or "internal_recovery_exhausted"
    return out


def rejected(plan, stage: str, errors) -> list:
    """do 在运动之前被拒绝（stage 见 REJECT_STAGES）时的终止失败：错误信息点名（“<物体>：”）的任务物体各一条，没有点名时 plan 的
    全部任务物体各一条；类型为 <stage>_rejected，trigger 为 rejected。plan 格式不合法、读不出任务物体时为一条 name 为 None 的记录。
    2026-11-30 实机：Agent 重试时 point 处没有分割到物体（resolve 阶段），返回值没有 failed，调度器显示为“失败 无”、不再介入。"""
    if stage not in REJECT_STAGES:
        raise ValueError(f"stage 须为 {' / '.join(REJECT_STAGES)}，收到 {stage!r}")
    errs = [str(x) for x in errors or []] or ["执行前的检查不通过"]
    tasks = plan.get("tasks") if isinstance(plan, dict) else None
    names = list(dict.fromkeys(t["pick"] for t in tasks or [] if isinstance(t, dict) and isinstance(t.get("pick"), str)))
    hit = [n for n in names if any(f"{n}：" in e for e in errs)] or names or [None]
    msg = "；".join(errs)[:600]
    return [terminal(failure(n, None, msg, "plan", explicit=f"{stage}_rejected", stage=stage, errors=errs), "rejected") for n in hit]
