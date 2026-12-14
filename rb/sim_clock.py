"""离线测试用的虚拟时钟：进程内的 time.time / time.monotonic / time.perf_counter / time.sleep 与带超时的
threading.Event.wait / threading.Thread.join 改由虚拟时钟提供，等待不再占用真实时间。

由 conftest.py 在每次 pytest 进程内缺省安装（基准 cpu；环境变量 LLM_GRASP_VCLOCK=0 时不安装，见 install）；不修改 robot_utils 与被测模块。

模型
----
    虚拟时间 = 基准时间的流逝 + 已跳过的等待时间（skew）

- 基准时间（base）：
    "cpu"  本进程的 CPU 时间（time.process_time）。计算耗时照常计入（规划时间预算、路径规划的截止时刻与实机含义相同），
           而本进程被其他进程挤占、得不到 CPU 的时间不计入：机器负载高时，按时间计的超时不再误报。
    "wall" 真实的单调时钟。计算耗时按墙钟计入（与不启用虚拟时钟时相同），只跳过等待。
- 等待（sleep、带超时的 Event.wait / Thread.join）登记“唤醒时刻”，线程挂在同一个条件变量上。
- 跳过：某个线程进入等待或复查时，若全部线程都处于空闲（见下），把 skew 加到最早的唤醒时刻并唤醒全部等待者。
  有线程在计算、或有等待者已到唤醒时刻（或其等待的事件已置位）尚未运行时不跳过：Mock 机械臂在一次轮询间隔内前进的量
  与真实时钟下相同，不会因为另一个线程空转而多走。

线程是否空闲
------------
- 在本时钟上等待、唤醒时刻未到且等待的条件未满足：空闲。
- 其余线程按其最内层的 Python 栈帧判断（_blocked），只有确认仍阻塞在标准库调用里的才算空闲：
    threading.Condition.wait（Event.wait 不带超时、Future.result、queue.Queue.get、Thread.start 都落在这里）：
        该线程的 waiter 仍在条件变量的等待队列中（notify 会把它移出：已被唤醒、尚未取得 GIL 的线程不算空闲）；
    threading.Thread.join（_wait_for_tstate_lock，阻塞方式）：被等待的线程仍在运行；
    线程池工作线程取任务（concurrent.futures.thread._worker）：任务队列为空；
    selectors.select、socket.accept / readinto、socketserver.serve_forever：一律视为空闲（HTTP 服务线程）；
    execnet 的 gateway_base.read：一律视为空闲（pytest-xdist 工作进程中与主进程通信的线程）。
  其余（在执行 Python 代码、在 C 扩展里计算、等待一把普通的锁）视为在计算。
  判断偏保守：误判为在计算时不跳过，由下面的保底规则推进；只有线程恰好在上述函数的头几条字节码处被切换出去时才会误判为空闲，
  这时虚拟时间提前到最早的唤醒时刻（相当于那段计算多用了至多一个轮询间隔）。

保底规则推进。

保底规则（不会死锁）
--------------------
每个等待者按真实时间每隔 _POLL_MIN ~ _POLL_MAX 复查一次。一次等待所用的真实时间达到其虚拟时长后：
- "wall"：基准时间本身已经流逝到唤醒时刻，必定返回；
- "cpu"：仅当本进程在最近 _IDLE_WINDOW 真实时间内的 CPU 占用低于 _IDLE_BUSY（全部线程实际都在等待，只是未能判定为空闲，
  例如阻塞在 C 扩展或普通锁里）时，强制把虚拟时间推到该等待者的唤醒时刻，计入 stats["forced"]。本进程仍在计算时不推进：
  虚拟时间随计算的 CPU 时间到达唤醒时刻。此前按“真实耗时达到虚拟时长”无条件推进：机器负载高、本进程得不到完整的核时，
  CPU 时间的增长慢于真实时间，虚拟时间被一次次推到计算进度之前，规划时间预算相对计算量缩小，结论随负载变化。

确定性
------
多线程下不是逐位确定的：线程切换的时刻与计算耗时仍来自真实运行。保证的是：(1) 任何等待的真实耗时不超过其虚拟时长；
(2) 没有线程在计算时，虚拟时间恰好推进到最早的唤醒时刻（轮询步长与真实时钟下相同）；(3) 计算期间虚拟时间按基准时间流逝。
"""

from __future__ import annotations

import concurrent.futures.thread as _cf_thread
import contextlib
import selectors as _selectors
import socket as _socket
import socketserver as _socketserver
import sys
import threading
import time

_POLL_MIN, _POLL_MAX = 0.0002, 0.005        # 等待者复查的真实时间间隔 s（逐次加倍）
_IDLE_WINDOW = 0.01                         # "cpu" 保底推进：判断本进程是否空闲的真实时间窗口 s
_IDLE_BUSY = 0.25                           # 窗口内本进程 CPU 时间 / 真实时间低于该值视为空闲（等待者自身复查的开销约 1%）

_COND_WAIT = (threading.__file__, "wait")
_JOIN_WAIT = (threading.__file__, "_wait_for_tstate_lock")
_POOL_WORKER = (_cf_thread.__file__, "_worker")
# 最内层栈帧停在这些（文件, 函数）时一律视为阻塞（服务线程等待网络事件）
_IO_FRAMES = {(_selectors.__file__, "select"), (_socket.__file__, "accept"), (_socket.__file__, "readinto"),
              (_socketserver.__file__, "serve_forever")}
# pytest-xdist 工作进程与主进程通信的线程阻塞在 execnet 读取管道处（按文件名匹配，不导入 execnet）。不识别时该线程被当作在计算，
# 工作进程中的等待一律不跳过、按真实时间流逝（2026-12-03 实测：30 s 的虚拟等待用了 30 s 真实时间）
_EXECNET_READ = ("execnet/gateway_base.py", "read")


def _blocked(frame, frames) -> bool:
    """最内层栈帧为 frame 的线程是否确认阻塞在标准库调用中（见模块说明）。frames：sys._current_frames() 的结果。"""
    code = frame.f_code
    key = (code.co_filename, code.co_name)
    try:
        if key == _COND_WAIT:
            loc = frame.f_locals
            waiter, cond = loc.get("waiter"), loc.get("self")
            return waiter is not None and waiter in getattr(cond, "_waiters", ())
        if key == _JOIN_WAIT:
            loc = frame.f_locals
            target = loc.get("self")
            return bool(loc.get("block", True)) and getattr(target, "ident", None) in frames
        if key == _POOL_WORKER:
            q = frame.f_locals.get("work_queue")
            return q is not None and q.qsize() == 0
    except Exception:  # noqa: BLE001  读取另一个线程的局部变量失败：按在计算处理
        return False
    if code.co_name == _EXECNET_READ[1] and code.co_filename.replace("\\", "/").endswith(_EXECNET_READ[0]):
        return True
    return key in _IO_FRAMES


_REAL = {"time": time.time, "monotonic": time.monotonic, "perf_counter": time.perf_counter, "sleep": time.sleep,
         "process_time": time.process_time, "event_wait": threading.Event.wait, "event_set": threading.Event.set,
         "join": threading.Thread.join}

_active: "VClock | None" = None


class VClock:
    """虚拟时钟（见模块说明）。base："cpu" 或 "wall"。"""

    def __init__(self, base: str = "cpu"):
        if base not in ("cpu", "wall"):
            raise ValueError(f"base 需为 cpu 或 wall，收到 {base!r}")
        self.base = base
        self._base_fn = _REAL["process_time"] if base == "cpu" else _REAL["monotonic"]
        self._base0 = self._base_fn()
        self._skew = 0.0
        self._cv = threading.Condition(threading.Lock())
        self._sleepers: dict = {}                       # 线程标识 → (唤醒时刻, 条件或 None)
        self._epoch0, self._mono0, self._perf0 = _REAL["time"](), _REAL["monotonic"](), _REAL["perf_counter"]()
        self._real0 = _REAL["monotonic"]()
        self.stats = {"sleeps": 0, "jumps": 0, "skipped_s": 0.0, "forced": 0, "forced_s": 0.0}

    # ---- 读取 ----
    def now(self) -> float:
        """虚拟时间 s（自创建起）。"""
        return self._base_fn() - self._base0 + self._skew

    def time(self) -> float:
        return self._epoch0 + self.now()

    def monotonic(self) -> float:
        return self._mono0 + self.now()

    def perf_counter(self) -> float:
        return self._perf0 + self.now()

    def real_elapsed(self) -> float:
        return _REAL["monotonic"]() - self._real0

    # ---- 等待 ----
    def sleep(self, seconds: float) -> None:
        seconds = float(seconds)
        if seconds <= 0:
            _REAL["sleep"](0)                           # 让出 GIL，与 time.sleep(0) 相同
            return
        self.wait_until(self.now() + seconds)

    def wait_until(self, deadline: float, pred=None) -> bool:
        """等待到虚拟时刻 deadline，或 pred() 为真（pred 须为无副作用、可由任意线程调用的快速判断）。返回 pred 是否为真
        （没有 pred 时返回 False）。"""
        me = threading.get_ident()
        real_start, virt0 = _REAL["monotonic"](), self.now()
        mark = (real_start, _REAL["process_time"]())          # 空闲判断窗口的起点（真实时间, 本进程 CPU 时间）
        poll = _POLL_MIN
        with self._cv:
            self.stats["sleeps"] += 1
            try:
                while True:
                    if pred is not None and pred():
                        return True
                    now = self.now()
                    if now >= deadline:
                        return False
                    self._sleepers[me] = (deadline, pred)
                    target = self._next_wake(now)
                    if target is not None:              # 全部线程空闲：跳到最早的唤醒时刻
                        self._skew += target - now
                        self.stats["jumps"] += 1
                        self.stats["skipped_s"] += target - now
                        self._cv.notify_all()
                        continue
                    real_now = _REAL["monotonic"]()
                    real_left = (deadline - virt0) - (real_now - real_start)
                    if real_left <= 0:
                        if self.base == "cpu" and real_now - mark[0] >= _IDLE_WINDOW:
                            # 保底：这次等待的真实耗时已达其虚拟时长，且本进程在最近的窗口内基本没有计算
                            cpu_now = _REAL["process_time"]()
                            busy = (cpu_now - mark[1]) / (real_now - mark[0])
                            mark = (real_now, cpu_now)
                            if busy < _IDLE_BUSY:
                                self._skew += deadline - now
                                self.stats["forced"] += 1
                                self.stats["forced_s"] += deadline - now
                                self._cv.notify_all()
                                continue
                        real_left = _POLL_MIN           # wall：下一次复查即到时；cpu：本进程仍在计算，虚拟时间随之推进
                    self._cv.wait(min(poll, real_left))
                    poll = min(poll * 2.0, _POLL_MAX)
            finally:
                self._sleepers.pop(me, None)

    def poke(self) -> None:
        """某个等待条件可能已满足（Event.set）：唤醒等待者复查。"""
        with self._cv:
            if self._sleepers:
                self._cv.notify_all()

    def _next_wake(self, now: float):
        """全部线程空闲时返回最早的唤醒时刻，否则返回 None。调用方持有 self._cv。"""
        earliest = None
        for d, pred in self._sleepers.values():
            if d <= now or (pred is not None and pred()):
                return None                             # 已到唤醒时刻 / 条件已满足的等待者尚未运行
            earliest = d if earliest is None else min(earliest, d)
        frames = sys._current_frames()
        for tid, frame in frames.items():
            if tid in self._sleepers:
                continue
            if not _blocked(frame, frames):
                return None                             # 该线程在计算（或已被唤醒、尚未运行）
        return earliest


# ---------------------------------------------------------------- 安装 / 卸载 ----
def _sleep(seconds):
    c = _active
    return _REAL["sleep"](seconds) if c is None else c.sleep(seconds)


def _event_wait(self, timeout=None):
    c = _active
    if c is None or timeout is None:
        return _REAL["event_wait"](self, timeout)
    if timeout > 0 and not self.is_set():
        c.wait_until(c.now() + float(timeout), self.is_set)
    return self.is_set()


def _event_set(self):
    _REAL["event_set"](self)
    c = _active
    if c is not None:
        c.poke()


def _join(self, timeout=None):
    c = _active
    if c is None or timeout is None or self is threading.current_thread() or not self.is_alive():
        return _REAL["join"](self, timeout)
    if timeout > 0:
        c.wait_until(c.now() + float(timeout), lambda: not self.is_alive())
    return _REAL["join"](self, 0)


def active() -> "VClock | None":
    return _active


def install(base: str = "cpu") -> VClock:
    """安装虚拟时钟（进程内全局生效，直到 uninstall）。已安装时抛出异常。

    替换的是模块属性 time.time / monotonic / perf_counter / sleep 与 threading.Event.wait / set、threading.Thread.join：
    以 time.xxx() 形式调用的代码（本库、robot_utils）全部改用虚拟时间；标准库内部在导入时绑定的引用（threading 的
    Condition.wait 超时、pytest 的计时）不受影响，仍按真实时间。"""
    if _active is not None:
        raise RuntimeError("虚拟时钟已安装")
    return _install(VClock(base))


def _install(c: VClock) -> VClock:
    global _active
    _active = c
    time.time, time.monotonic, time.perf_counter, time.sleep = c.time, c.monotonic, c.perf_counter, _sleep
    threading.Event.wait, threading.Event.set, threading.Thread.join = _event_wait, _event_set, _join
    return c


@contextlib.contextmanager
def suspended():
    """在 with 块内恢复真实时钟（按真实时间计量的用例，如录像的帧数），结束后重新安装同一个虚拟时钟；未安装时不做任何事。"""
    c = _active
    if c is None:
        yield
        return
    uninstall()
    try:
        yield
    finally:
        _install(c)


def uninstall() -> None:
    """恢复真实时钟。仍在虚拟时钟上等待的线程（未结束的后台线程）继续按保底规则返回。"""
    global _active
    time.time, time.monotonic, time.perf_counter, time.sleep = (_REAL[k] for k in ("time", "monotonic", "perf_counter", "sleep"))
    threading.Event.wait, threading.Event.set, threading.Thread.join = _REAL["event_wait"], _REAL["event_set"], _REAL["join"]
    _active = None
