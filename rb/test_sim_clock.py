"""虚拟时钟（sim_clock）的单元测试：等待不占用真实时间、多线程下的推进顺序、带超时的 Event.wait / Thread.join、
有线程在计算时不跳过。不依赖标定文件与机械臂。

    cd rb && uv run --offline --no-project --python 3.11 --with pytest python -m pytest test_sim_clock.py -q
"""

from __future__ import annotations

import threading
import time

import pytest

import sim_clock


@pytest.fixture(params=["cpu", "wall"])
def clock(request):
    """安装基准为参数值的虚拟时钟；本次 pytest 已由 conftest 安装同一基准的时钟时沿用，基准不同时暂时卸下它、用例结束后恢复。"""
    c = sim_clock.active()
    if c is not None and c.base == request.param:
        yield c
        return
    with sim_clock.suspended():
        c = sim_clock.install(request.param)
        try:
            yield c
        finally:
            sim_clock.uninstall()


def test_sleep_advances_virtual_time_without_waiting(clock):
    r0, t0, m0 = sim_clock._REAL["monotonic"](), time.time(), time.monotonic()
    time.sleep(30.0)
    real = sim_clock._REAL["monotonic"]() - r0
    assert real < 1.0, real
    assert 30.0 <= time.time() - t0 < 30.5 and 30.0 <= time.monotonic() - m0 < 30.5


def test_two_sleeping_threads_interleave_in_time_order(clock):
    """周期 10 ms 的后台线程与主线程的 1 s 等待：后台线程在主线程醒来前运行约 100 次（不因主线程的等待被一次跳过）。"""
    ticks, stop = [], threading.Event()

    def ticker():
        while not stop.is_set():
            ticks.append(time.monotonic())
            time.sleep(0.01)

    th = threading.Thread(target=ticker, daemon=True)
    th.start()
    t0 = time.monotonic()
    time.sleep(1.0)
    n = len([t for t in ticks if t <= t0 + 1.0])
    stop.set()
    th.join(timeout=1.0)
    assert not th.is_alive()
    assert 80 <= n <= 102, n
    gaps = [b - a for a, b in zip(ticks[:-1], ticks[1:])]
    assert min(gaps) >= 0.01 - 1e-9 and max(gaps) < 0.05, (min(gaps), max(gaps))


def test_event_wait_with_timeout_uses_virtual_time(clock):
    ev = threading.Event()
    r0, t0 = sim_clock._REAL["monotonic"](), time.monotonic()
    assert ev.wait(5.0) is False                            # 超时：虚拟时间过去 5 s，真实时间不到 1 s
    assert 5.0 <= time.monotonic() - t0 < 5.5 and sim_clock._REAL["monotonic"]() - r0 < 1.0

    def setter():
        time.sleep(0.5)
        ev.set()

    th = threading.Thread(target=setter, daemon=True)
    t1 = time.monotonic()
    th.start()
    assert ev.wait(60.0) is True                            # 置位后立即返回，不等到超时
    assert 0.5 <= time.monotonic() - t1 < 1.0, time.monotonic() - t1
    th.join(timeout=5.0)
    assert not th.is_alive()


def test_time_is_not_skipped_while_another_thread_computes(clock):
    """另一个线程在计算（不在等待）时，主线程的 sleep 不跳过：计算线程看到的虚拟时间流逝不超过它实际的计算时间加一次轮询的量。"""
    seen = {}

    def work():
        v0, r0 = time.monotonic(), sim_clock._REAL["monotonic"]()
        x = 0
        while sim_clock._REAL["monotonic"]() - r0 < 0.15:   # 纯计算 0.15 s（真实时间）
            x += 1
        seen["virtual"], seen["real"] = time.monotonic() - v0, sim_clock._REAL["monotonic"]() - r0

    th = threading.Thread(target=work, daemon=True)
    th.start()
    for _ in range(20):                                     # 主线程以 0.5 s 为周期轮询（虚拟时间共 10 s）
        time.sleep(0.5)
    th.join(timeout=5.0)
    assert not th.is_alive()
    # 计算线程运行期间主线程的等待按真实进度流逝（cpu 基准下至多与真实时间相同），没有被一次次跳到 0.5 s 之后
    assert seen["virtual"] <= seen["real"] + 0.5 + 0.05, seen


def test_time_follows_cpu_progress_when_the_computing_thread_gets_part_of_a_core(clock):
    """计算线程只得到部分 CPU（这里每计算 1 ms 让出 1 ms 真实时间，模拟机器负载高时与其他进程分享核）时，cpu 基准下主线程的等待
    不把虚拟时间推到计算进度之前：计算线程看到的虚拟时间流逝接近本进程实际消耗的 CPU 时间，而不是真实时间（约为 CPU 时间的 2 倍）。
    此前的保底规则按“真实耗时达到虚拟时长”无条件推进，虚拟时间随真实时间流逝，规划时间预算相对计算量缩小一半。"""
    if clock.base != "cpu":
        pytest.skip("wall 基准下虚拟时间本就随真实时间流逝")
    seen = {}

    def work():
        v0, c0 = time.monotonic(), sim_clock._REAL["process_time"]()
        busy = 0.0
        while busy < 0.15:                                  # 共计算 0.15 s（本线程的 CPU 时间）
            t0 = time.thread_time()
            while time.thread_time() - t0 < 0.001:
                pass
            busy += time.thread_time() - t0
            sim_clock._REAL["sleep"](0.001)                 # 让出 1 ms 真实时间（不经过虚拟时钟：相当于得不到 CPU）
        seen["virtual"], seen["cpu"] = time.monotonic() - v0, sim_clock._REAL["process_time"]() - c0

    th = threading.Thread(target=work, daemon=True)
    th.start()
    while th.is_alive():
        time.sleep(0.005)
    th.join(timeout=5.0)
    assert seen["virtual"] <= 1.4 * seen["cpu"] + 0.01, seen


def test_wait_is_forced_when_a_thread_blocks_outside_the_clock(clock):
    """有线程阻塞在虚拟时钟识别不了的调用里（普通锁）时它被当作在计算，不能跳过；本进程实际没有计算，保底规则仍推进虚拟时间，
    等待在与虚拟时长相当的真实时间内返回（不会死锁）。"""
    lock = threading.Lock()
    lock.acquire()
    th = threading.Thread(target=lock.acquire, daemon=True)
    th.start()
    r0, t0 = sim_clock._REAL["monotonic"](), time.monotonic()
    time.sleep(0.2)
    real = sim_clock._REAL["monotonic"]() - r0
    lock.release()
    th.join(timeout=1.0)
    assert 0.2 <= time.monotonic() - t0 < 0.3 and real < 2.0, (time.monotonic() - t0, real)


def test_mock_arm_motion_takes_virtual_time_only(clock):
    """robot_utils 的 Mock 后端按 time.monotonic 惰性积分：虚拟时钟下 1 rad 的运动在虚拟时间 1 s 内完成，真实时间不到 0.5 s。"""
    np = pytest.importorskip("numpy")
    mock = pytest.importorskip("robot_utils.arms.mock")
    be = mock.MockBackend(max_joint_speed=1.0)
    be.connect()
    be.enable()
    be.send_joints(np.ones(7), "j")
    r0 = sim_clock._REAL["monotonic"]()
    time.sleep(0.5)
    q, _ = be.read_joints()
    assert 0.5 <= float(q[0]) < 0.6, q
    time.sleep(0.6)
    q, _ = be.read_joints()
    assert float(q[0]) == pytest.approx(1.0) and sim_clock._REAL["monotonic"]() - r0 < 0.5
