"""sail 测试的夹具。

VLA 登记表：各用例读取固定的测试登记表 rb/testdata/vla_tasks_test.json（tablet、tissue、power_bank），不读取生产登记表
rb/vla_tasks.json，与 rb/conftest.py 相同（2026-12-04 生产登记表停用 tissue）。检查生产登记表内容的用例标记 real_vla_registry。
"""

from __future__ import annotations

from pathlib import Path

import pytest

VLA_TEST_REGISTRY = Path(__file__).resolve().parent.parent / "rb" / "testdata" / "vla_tasks_test.json"


def pytest_configure(config):
    config.addinivalue_line("markers", "real_vla_registry: 读取生产 VLA 登记表 rb/vla_tasks.json（缺省读取测试登记表）")


@pytest.fixture(autouse=True)
def vla_test_registry(request, monkeypatch):
    """sail 经 task_plan（import sail 时已把 rb/ 加入 sys.path）读取登记表：vla_registry / vla_monitor_notes 缺省读取测试登记表。"""
    if request.node.get_closest_marker("real_vla_registry") is not None:
        return
    import sail  # noqa: F401  把 rb/ 加入 sys.path
    import task_plan

    for name in ("vla_registry", "vla_monitor_notes"):
        f = getattr(task_plan, name)
        monkeypatch.setattr(task_plan, name, lambda path=VLA_TEST_REGISTRY, f=f: f(path))
