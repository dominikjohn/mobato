"""The beamtime watcher's decisions, with sacct replaced by a table."""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "beamtime_watch.py"


@pytest.fixture
def watch():
    spec = importlib.util.spec_from_file_location("beamtime_watch", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sacct(monkeypatch):
    table = {}
    import mobato.execution.slurm as slurm
    monkeypatch.setattr(slurm, "states", lambda job: table.get(str(job), {}))
    return table


CHAIN = {"prepare": "1", "background": "2", "retrieve": "3", "focus": "4",
         "reconstruct": "5"}


def test_a_chain_in_progress_reports_its_current_stage(watch, sacct):
    sacct.update({"1": {"COMPLETED": 16}, "2": {"COMPLETED": 1},
                  "3": {"RUNNING": 20, "PENDING": 20}})
    assert watch._follow({"jobs": CHAIN}) == ("running retrieve", None)


def test_a_failed_task_fails_its_stage(watch, sacct):
    sacct.update({"1": {"COMPLETED": 16}, "2": {"COMPLETED": 1},
                  "3": {"COMPLETED": 39, "FAILED": 1}})
    assert watch._follow({"jobs": CHAIN}) == ("failed", "retrieve")


def test_a_declined_focus_fails_the_focus_stage(watch, sacct):
    sacct.update({"1": {"COMPLETED": 16}, "2": {"COMPLETED": 1},
                  "3": {"COMPLETED": 40}, "4": {"FAILED": 1}})
    assert watch._follow({"jobs": CHAIN}) == ("failed", "focus")


def test_a_finished_chain_is_done(watch, sacct):
    sacct.update({job: {"COMPLETED": 1} for job in CHAIN.values()})
    assert watch._follow({"jobs": CHAIN}) == ("done", None)


def test_a_job_too_new_for_sacct_is_still_submitted(watch, sacct):
    assert watch._follow({"jobs": CHAIN}) == ("submitted", None)


def test_only_the_stages_after_the_failure_are_cancelled(watch, monkeypatch):
    cancelled = []
    monkeypatch.setattr(watch, "_run",
                        lambda command, dry_run, cwd=None: cancelled.append(command[1]))
    watch._cancel_after({"jobs": CHAIN}, "retrieve", dry_run=False)
    assert cancelled == ["4", "5"]


def _age(path, minutes):
    old = time.time() - 60 * minutes
    os.utime(path, (old, old))


def test_activity_includes_new_frames_and_nexus_files_written_in_place(watch, tmp_path):
    folder = tmp_path / "s_dpc_000"
    (folder / "tiff0000").mkdir(parents=True)
    nexus = folder / "s_dpc_000_nexus.h5"
    nexus.write_bytes(b"")
    for path in (folder / "tiff0000", folder):
        _age(path, 30)
    assert time.time() - watch._last_activity([folder]) < 60      # the NeXus file
    _age(nexus, 30)
    assert time.time() - watch._last_activity([folder]) > 25 * 60
    assert watch._last_activity([]) is None


def test_a_scan_is_finished_when_idle_or_when_a_later_scan_started(watch):
    now = 100_000.0
    minute = 60.0
    # The newest scan, written to 5 minutes ago: a step may still be running.
    assert not watch._finished("b", {"a": now - 30 * minute, "b": now - 5 * minute},
                               20, now)
    # The scan before it is finished, though only 10 minutes idle.
    assert watch._finished("a", {"a": now - 10 * minute, "b": now - 5 * minute},
                           20, now)
    # The newest scan, idle longer than a step takes.
    assert watch._finished("b", {"a": now - 60 * minute, "b": now - 25 * minute},
                           20, now)
    assert not watch._finished("c", {"c": None}, 20, now)


def test_desy_scan_paths_are_its_step_folders_only(tmp_path):
    from mobato.loaders.builtin.desy import DesyDpcLoader

    for name in ("s_dpc_000", "s_dpc_001", "s_b_dpc_000", "s"):
        (tmp_path / name).mkdir()
    assert [p.name for p in DesyDpcLoader.scan_paths(tmp_path, "s")] == \
        ["s_dpc_000", "s_dpc_001"]


def test_monash_scan_paths_are_its_files_only(tmp_path):
    from mobato.loaders.builtin.monash import MonashMctLoader

    for name in ("s_0.h5", "s_1.h5", "s_b_0.h5"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in MonashMctLoader.scan_paths(tmp_path, "s")] == \
        ["s_0.h5", "s_1.h5"]


class _Args:
    loader = "fake"
    loader_options = {}
    steps = [9, 16]


def test_a_cancelled_scan_is_held_as_incomplete(watch, monkeypatch, tmp_path):
    import mobato.loaders as loaders

    class Loader:
        n_steps = 4
    monkeypatch.setattr(loaders, "create_loader", lambda *a, **k: Loader())
    assert watch._check_complete(tmp_path, "s", _Args) == \
        "incomplete (4 steps, not 9 or 16)"
    Loader.n_steps = 12
    assert watch._check_complete(tmp_path, "s", _Args).startswith("incomplete")
    for n in (9, 16):
        Loader.n_steps = n
        assert watch._check_complete(tmp_path, "s", _Args) is None


def test_a_scan_the_loader_refuses_is_held_as_unreadable(watch, monkeypatch, tmp_path):
    import mobato.loaders as loaders

    def refuse(*args, **kwargs):
        raise ValueError("modulator steps disagree on projection count")
    monkeypatch.setattr(loaders, "create_loader", refuse)
    held = watch._check_complete(tmp_path, "s", _Args)
    assert held.startswith("unreadable") and "disagree" in held
    assert held.startswith(watch.HELD)


def test_the_latest_chain_submission_is_read_from_its_record(watch, tmp_path):
    config = tmp_path / "mobato.yaml"
    (tmp_path / "chain_s.json").write_text(json.dumps({"jobs": {"retrieve": "9"}}))
    assert watch._chain_jobs(config, "s") == {"retrieve": "9"}
    assert watch._chain_jobs(config, "missing") == {}


def test_a_run_submits_finished_scans_and_holds_cancelled_ones(watch, monkeypatch,
                                                               tmp_path):
    import mobato.loaders as loaders
    from mobato.config import RunConfig, ScanConfig, save_config

    raw = tmp_path / "raw"
    steps = {"first": 9, "cancelled": 4, "current": 2}
    for scan, n in steps.items():
        for step in range(n):
            (raw / f"{scan}_dpc_{step:03d}").mkdir(parents=True)
    for minutes, scan in ((50, "first"), (40, "cancelled"), (1, "current")):
        for folder in raw.glob(f"{scan}_dpc_*"):
            _age(folder, minutes)

    class Loader:
        def __init__(self, loader, path, scan, **options):
            self.n_steps = steps[scan]
    monkeypatch.setattr(loaders, "create_loader", Loader)
    template = save_config(RunConfig(scan=ScanConfig(loader="desy_dpc", path=raw,
                                                     name="first")),
                           tmp_path / "processed" / "first" / "mobato.yaml")
    started = []
    monkeypatch.setattr(watch, "_start", lambda beamtime, scan, args, record:
                        (started.append(scan), record.update(status="submitted")))

    watch.main([str(tmp_path), "--loader", "desy_dpc", "--template", str(template),
                "--steps", "9", "16"])

    state = json.loads((tmp_path / "processed" / "mobato_watch.json").read_text())
    assert started == ["first"]
    assert state["scans"]["cancelled"]["status"] == "incomplete (4 steps, not 9 or 16)"
    assert state["scans"]["current"]["status"] == "new"      # still being written
