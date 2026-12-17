"""Whose turn it is on a scan: the user's, the jobs', or nobody's; and which
controls have their inputs."""

from __future__ import annotations

import dataclasses

from mobato.config import (BackgroundAreas, PrepConfig, ReconConfig,
                           RetrievalConfig, RunConfig, ScanConfig)
from mobato.gui import workflow
from mobato.gui.workflow import (JobRecord, ScanFacts, ScanGeometry, assess,
                                 attention)

GEOMETRY = ScanGeometry(n_projections=10, n_flat_groups=4,
                        frame_shape=(200, 300))


def _config(tmp_path, background=True, **recon) -> RunConfig:
    areas = (BackgroundAreas(fov_mode="single", y=(10, -10), left_x=(20, 300),
                             right_x=(-300, -20))
             if background else BackgroundAreas())
    return RunConfig(
        scan=ScanConfig(loader="desy_dpc", path=tmp_path / "raw", name="s"),
        prep=PrepConfig(background=areas),
        retrieval=RetrievalConfig(backend="umpa", window=3),
        recon=ReconConfig(enabled=True, **recon))


def _facts(tmp_path, *, config=True, counts=None, groups=4, jobs=None,
           background=True, **extra) -> ScanFacts:
    recon = {k: extra.pop(k) for k in list(extra) if k == "axis_shift_px"}
    return ScanFacts(
        name="s", loader="desy_dpc", beamtime=tmp_path,
        config_path=workflow.config_path(tmp_path, "s"),
        config=_config(tmp_path, background, **recon) if config else None,
        geometry=GEOMETRY, counts=counts or {}, eigenflat_groups=groups,
        jobs=jobs or {}, **extra)


def _turn(facts):
    return attention(assess(facts))


def test_a_scan_without_config_is_new(tmp_path):
    turn = _turn(_facts(tmp_path, config=False, groups=0))
    assert turn.kind == "new" and turn.step == "config"
    assert not turn.needs_input


def test_a_scan_being_written_runs_on_its_own(tmp_path):
    turn = _turn(_facts(tmp_path, config=False, groups=0, acquiring=True))
    assert turn.kind == "running"


def test_an_unreadable_config_needs_input(tmp_path):
    facts = dataclasses.replace(_facts(tmp_path), config=None,
                                config_error="bad yaml")
    turn = _turn(facts)
    assert turn.kind == "input" and turn.step == "config"
    assert "bad yaml" in turn.reason


def test_a_step_to_submit_needs_input(tmp_path):
    turn = _turn(_facts(tmp_path, counts={"dx": 10}))
    assert turn.kind == "input"
    assert turn.step == "integrate"
    assert turn.action == "Integrate"


def test_missing_background_areas_need_input(tmp_path):
    turn = _turn(_facts(tmp_path, background=False))
    assert turn.kind == "input"
    assert turn.action == "Choose background areas"


def test_a_running_job_needs_nothing(tmp_path):
    jobs = {"retrieve": JobRecord("200", {"RUNNING": 10, "PENDING": 90})}
    turn = _turn(_facts(tmp_path, jobs=jobs))
    assert turn.kind == "running"
    assert turn.step == "retrieve"
    assert turn.action == "Retrieval running"


def test_a_pending_job_is_queued(tmp_path):
    jobs = {"retrieve": JobRecord("200", {"PENDING": 100})}
    turn = _turn(_facts(tmp_path, jobs=jobs))
    assert turn.kind == "running" and turn.action == "Retrieval queued"


def test_a_job_off_the_step_list_counts_as_running(tmp_path):
    jobs = {"reconstruct_attenuation": JobRecord("400", {"RUNNING": 1})}
    turn = _turn(_facts(tmp_path, axis_shift_px=2.0,
                        counts={"dx": 10, "Int_q": 10, "reco": 200},
                        jobs=jobs))
    assert turn.kind == "running"


def test_a_failed_step_needs_input_even_while_another_runs(tmp_path):
    jobs = {"retrieve": JobRecord("200", {"FAILED": 3, "COMPLETED": 97})}
    turn = _turn(_facts(tmp_path, jobs=jobs))
    assert turn.kind == "input" and turn.step == "retrieve"
    assert turn.action.startswith("Resubmit")


def test_dead_tasks_of_a_running_step_need_input(tmp_path):
    jobs = {"retrieve": JobRecord("200", {"RUNNING": 5, "FAILED": 2})}
    turn = _turn(_facts(tmp_path, jobs=jobs))
    assert turn.kind == "input"
    assert "2 task(s)" in turn.reason


def test_an_axis_search_without_a_shift_needs_input(tmp_path):
    jobs = {"focus": JobRecord("300", {"COMPLETED": 1})}
    turn = _turn(_facts(tmp_path, counts={"dx": 10, "Int_q": 10}, jobs=jobs))
    assert turn.kind == "input" and turn.step == "focus"
    assert turn.action == "Check the axis shift"


def test_an_applied_axis_shift_goes_on_to_reconstruct(tmp_path):
    jobs = {"focus": JobRecord("300", {"COMPLETED": 1})}
    turn = _turn(_facts(tmp_path, counts={"dx": 10, "Int_q": 10}, jobs=jobs,
                        axis_shift_px=-3.0))
    assert turn.step == "reconstruct" and turn.action == "Reconstruct"


def test_a_finished_scan_is_done(tmp_path):
    turn = _turn(_facts(tmp_path, counts={"dx": 10, "Int_q": 10, "reco": 200}))
    assert turn.kind == "done" and turn.step is None


# --------------------------------------------------------------------------- #
# what the controls may open
# --------------------------------------------------------------------------- #

def test_nothing_is_previewable_before_output(tmp_path):
    assert workflow.previewable(assess(_facts(tmp_path, groups=0))) == []


def test_steps_with_output_are_previewable(tmp_path):
    a = assess(_facts(tmp_path, counts={"dx": 4}))
    assert workflow.previewable(a) == ["prepare", "retrieve"]


def test_failures_only_with_failed_tasks(tmp_path):
    running = {"retrieve": JobRecord("200", {"RUNNING": 10})}
    assert not workflow.has_failures(_facts(tmp_path, jobs=running))
    broken = {"retrieve": JobRecord("200", {"RUNNING": 9, "FAILED": 1})}
    assert workflow.has_failures(_facts(tmp_path, jobs=broken))
