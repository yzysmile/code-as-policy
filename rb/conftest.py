"""pytest 夹具层的全局选项。

虚拟时钟（sim_clock）：缺省在本次 pytest 进程内安装（基准为 CPU 时间）；环境变量 LLM_GRASP_VCLOCK 可改变：
    未设置 / cpu / 1    基准为本进程的 CPU 时间：等待不占用真实时间，机器负载不影响按时间计的超时（缺省）
    wall                基准为真实时钟：只跳过等待
    0                   不安装（真实时钟）

数值库线程数：缺省为 1（OpenCV、BLAS / Accelerate、OpenMP）。虚拟时钟的 CPU 时间基准统计本进程全部线程，多线程库在争用中的
CPU 消耗会使虚拟时间快于计算进度、规划时间预算提前耗尽；并行运行（pytest-xdist）时各进程也不再互相争用核。
已在环境中给出的线程数（如 OMP_NUM_THREADS=4）不覆盖。

VLA 登记表：各用例读取固定的测试登记表 testdata/vla_tasks_test.json（tablet、tissue、power_bank），不读取生产登记表
rb/vla_tasks.json，验证 VLA 机制的用例不随生产登记表启用哪些技能而变（2026-12-04 生产登记表停用 tissue）。检查生产登记表内容的
用例标记 real_vla_registry。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# 须在导入 numpy / cv2 之前设置（本文件先于各测试模块导入）
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
    os.environ.setdefault(_k, "1")

_MODES = {"": "cpu", "1": "cpu", "cpu": "cpu", "wall": "wall"}


def _mode():
    v = os.environ.get("LLM_GRASP_VCLOCK", "").strip().lower()
    if v == "0":
        return None
    if v not in _MODES:
        raise SystemExit(f"LLM_GRASP_VCLOCK 需为 cpu / wall / 1 / 0，收到 {v!r}")
    return _MODES[v]


VLA_TEST_REGISTRY = Path(__file__).resolve().parent / "testdata" / "vla_tasks_test.json"


@pytest.fixture(autouse=True)
def vla_test_registry(request, monkeypatch):
    """task_plan.vla_registry / vla_monitor_notes 与 vla.registry 缺省读取测试登记表（调用处按名字取函数，替换后即生效）。"""
    if request.node.get_closest_marker("real_vla_registry") is not None:
        return
    import task_plan
    import vla

    for mod, name in ((task_plan, "vla_registry"), (task_plan, "vla_monitor_notes"), (vla, "registry")):
        f = getattr(mod, name)
        monkeypatch.setattr(mod, name, lambda path=VLA_TEST_REGISTRY, f=f: f(path))

def pytest_configure(config):
    config.addinivalue_line("markers", "replay: 实机任务记录的离线回放（test_replay.py）")
    config.addinivalue_line("markers", "scenario: 端到端场景（整个任务的执行或回放，单个用例数秒以上）；快速层（run_tests.sh fast）不运行")
    config.addinivalue_line("markers", "real_vla_registry: 读取生产 VLA 登记表 rb/vla_tasks.json（缺省读取测试登记表）")
    try:
        import cv2

        cv2.setNumThreads(int(os.environ.get("OPENCV_FOR_THREADS_NUM", "1")))
    except ImportError:
        pass
    mode = _mode()
    if mode is not None:
        import sim_clock

        config._llm_grasp_vclock = sim_clock.install(mode)


def pytest_collection_modifyitems(session, config, items):
    """并行运行（pytest-xdist，-n > 1）时耗时长的用例排在前面：回放（单个 1~2 分钟）、test_run.py（单个 10~90 s）、其余 scenario
    用例、其他。配合 run_tests.sh 的 --dist load --maxschedchunk 1（各进程只预排 1 个用例，其余按完成情况逐个补发），最长的用例最先
    开始并分散到各进程，总时长不被最后才开始的长用例拉长。串行运行时顺序不变。"""
    if (getattr(config.option, "numprocesses", None) or 0) <= 1 and not os.environ.get("PYTEST_XDIST_WORKER"):
        return

    def rank(item) -> int:
        if item.get_closest_marker("replay") is not None:
            return 0
        if item.nodeid.startswith("test_run.py::"):
            return 1
        return 2 if item.get_closest_marker("scenario") is not None else 3

    items.sort(key=rank)                                    # 稳定排序：同一档内保持原顺序


def pytest_unconfigure(config):
    if getattr(config, "_llm_grasp_vclock", None) is not None:
        import sim_clock

        sim_clock.uninstall()


def pytest_report_header(config):
    c = getattr(config, "_llm_grasp_vclock", None)
    return f"虚拟时钟：{'未启用（真实时钟）' if c is None else '已启用，基准 ' + c.base}"


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    c = getattr(config, "_llm_grasp_vclock", None)
    if c is None:
        return
    s = c.stats
    terminalreporter.write_line(
        f"虚拟时钟（{c.base}）：虚拟时间 {c.now():.1f} s，真实时间 {c.real_elapsed():.1f} s；等待 {s['sleeps']} 次，"
        f"跳过 {s['jumps']} 次共 {s['skipped_s']:.1f} s，保底推进 {s['forced']} 次共 {s['forced_s']:.1f} s")
