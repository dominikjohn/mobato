"""Executors: identical semantics across backends, failures as values."""

from __future__ import annotations

import pytest

from mobato.execution import SerialExecutor, TaskResult, get_executor


# Module-level so the process pool can pickle them.

def double(item, *, offset=0):
    return item * 2 + offset


def explode(item):
    if item == 2:
        raise ValueError("boom")
    return item


def needs_shared(item, *, flats):
    return item + len(flats)


ALL = ["serial", "process"]


@pytest.mark.parametrize("name", ALL)
def test_map_returns_one_result_per_item(name):
    executor = get_executor(name)
    results = list(executor.map(double, [1, 2, 3]))
    assert sorted(r.item for r in results) == [1, 2, 3]
    assert {r.item: r.value for r in results} == {1: 2, 2: 4, 3: 6}


@pytest.mark.parametrize("name", ALL)
def test_shared_is_passed_as_keywords(name):
    executor = get_executor(name)
    results = list(executor.map(needs_shared, [1, 2], shared={"flats": [0, 0, 0]}))
    assert {r.value for r in results} == {4, 5}


@pytest.mark.parametrize("name", ALL)
def test_failure_is_a_value_not_an_exception(name):
    # One bad projection must not abandon a job queued for hours.
    executor = get_executor(name)
    results = {r.item: r for r in executor.map(explode, [1, 2, 3])}
    assert results[2].ok is False
    assert results[2].error_type == "ValueError"
    assert "boom" in results[2].error
    assert results[1].ok and results[3].ok


@pytest.mark.parametrize("name", ALL)
def test_failed_result_keeps_a_traceback(name):
    executor = get_executor(name)
    failed = [r for r in executor.map(explode, [2]) if not r.ok]
    assert "ValueError" in failed[0].traceback


@pytest.mark.parametrize("name", ALL)
def test_empty_items(name):
    assert list(get_executor(name).map(double, [])) == []


def test_serial_preserves_order():
    # Relied on by the golden regression tests.
    results = list(SerialExecutor().map(double, [5, 1, 3]))
    assert [r.item for r in results] == [5, 1, 3]


def test_results_are_timed():
    result = list(SerialExecutor().map(double, [1]))[0]
    assert result.duration_s >= 0


def test_raise_if_failed():
    ok = TaskResult(item=1, value=2)
    ok.raise_if_failed()
    with pytest.raises(RuntimeError, match="failed"):
        TaskResult(item=1, error="boom", error_type="ValueError").raise_if_failed()


def test_unknown_executor_names_the_valid_ones():
    with pytest.raises(ValueError, match="serial, process, ray"):
        get_executor("slurmy")


def test_optional_backends_are_not_imported_eagerly():
    # Importing mobato must not require ray to be installed.
    import sys
    assert "ray" not in sys.modules


# --------------------------------------------------------------------------- #
# the executors the config offers
# --------------------------------------------------------------------------- #

def test_every_executor_name_the_config_accepts_resolves():
    """Every executor name `ExecutionConfig` accepts either works or raises
    a clear error; none fails on a missing module."""
    import pytest

    from mobato.execution import get_executor

    assert get_executor("serial").name == "serial"
    assert get_executor("process").name == "process"
    assert get_executor("ray").name == "ray"        # importable without ray


def test_the_ray_executor_imports_without_ray_installed():
    """Asking for it must not require it: `get_executor` is called while
    building a context, long before any work is mapped."""
    from mobato.execution.ray_executor import RayExecutor

    executor = RayExecutor(workers=2)
    assert executor.name == "ray"
    # Nothing was connected to, so nothing is this executor's to shut down.
    executor.close()


def test_ray_says_how_to_install_itself(monkeypatch):
    import builtins

    import pytest

    from mobato.execution.ray_executor import RayExecutor

    real_import = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == "ray":
            raise ImportError("No module named 'ray'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(ImportError, match="mobato\\[ray\\]"):
        list(RayExecutor().map(len, ["ab"], shared={}))


def test_an_empty_batch_does_not_connect_to_anything():
    """Mapping nothing should not start a cluster."""
    from mobato.execution.ray_executor import RayExecutor

    assert list(RayExecutor().map(len, [], shared={})) == []


def test_a_long_stage_reports_where_it_has_got_to(caplog):
    """A stage that logs only when it starts and when it finishes makes a
    slow one and a stuck one look identical until it ends."""
    import logging

    from mobato.pipeline.retrieve import _Progress

    progress = _Progress("retrieval", total=100, every=0.0)
    with caplog.at_level(logging.INFO, logger="mobato.pipeline.retrieve"):
        for _ in range(3):
            progress.tick()

    assert "retrieval: 1/100" in caplog.text
    assert "left" in caplog.text


def test_it_stays_quiet_between_reports(caplog):
    import logging

    from mobato.pipeline.retrieve import _Progress

    progress = _Progress("retrieval", total=100, every=3600.0)
    with caplog.at_level(logging.INFO, logger="mobato.pipeline.retrieve"):
        for _ in range(10):
            progress.tick()

    assert "retrieval:" not in caplog.text


def test_durations_read_as_durations():
    from mobato.pipeline.retrieve import _duration

    assert _duration(45) == "45s"
    assert _duration(600) == "10 min"
    assert _duration(7200) == "2.0 h"


def test_a_shared_stage_reports_its_own_rate_not_the_scans(caplog):
    """Twenty array tasks divide 200 projections through the task database,
    so this one will do about ten. An estimate built from the whole scan
    would report hours left for a task finishing in minutes."""
    import logging

    from mobato.pipeline.retrieve import _Progress

    progress = _Progress("retrieval", None, every=0.0)
    with caplog.at_level(logging.INFO, logger="mobato.pipeline.retrieve"):
        progress.tick()
        progress.tick()

    assert "done here" in caplog.text
    assert "left" not in caplog.text
