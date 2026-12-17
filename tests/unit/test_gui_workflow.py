"""The beamtime GUI's logic: step states, the next step, and submission."""

from __future__ import annotations

import dataclasses

import json
from pathlib import Path

import numpy as np
import pytest

from mobato.config import (BackgroundAreas, PrepConfig, ReconConfig,
                           RetrievalConfig, RunConfig, ScanConfig, save_config)
from mobato.gui import workflow
from mobato.gui.workflow import (ClusterSettings, JobRecord, ScanFacts,
                                 ScanGeometry, assess)
from mobato.io import Layout, TiffWriter

SUBDIR = "umpa_w3"
GEOMETRY = ScanGeometry(n_projections=10, n_flat_groups=4,
                        frame_shape=(200, 300))


def _config(tmp_path, **recon) -> RunConfig:
    return RunConfig(
        scan=ScanConfig(loader="desy_dpc", path=tmp_path / "raw", name="s"),
        prep=PrepConfig(background=BackgroundAreas(
            fov_mode="single", y=(10, -10), left_x=(20, 300),
            right_x=(-300, -20))),
        retrieval=RetrievalConfig(backend="umpa", window=3),
        recon=ReconConfig(enabled=True, **recon))


def _facts(tmp_path, *, config=True, counts=None, groups=0, jobs=None,
           geometry=GEOMETRY, **recon) -> ScanFacts:
    return ScanFacts(
        name="s", loader="desy_dpc", beamtime=tmp_path,
        config_path=workflow.config_path(tmp_path, "s"),
        config=_config(tmp_path, **recon) if config else None,
        geometry=geometry, counts=counts or {}, eigenflat_groups=groups,
        jobs=jobs or {})


def _states(assessment):
    return {state.step: state.state for state in assessment.steps}


# --------------------------------------------------------------------------- #
# step states
# --------------------------------------------------------------------------- #

def test_a_scan_without_config_is_raw_and_wants_one(tmp_path):
    a = assess(_facts(tmp_path, config=False))
    assert a.headline == "raw only"
    assert a.next_step == "config"
    assert a.next_label == "Create config"


def test_a_step_waits_for_its_unset_config_fields(tmp_path):
    facts = _facts(tmp_path, groups=4)
    config = facts.config.replace(prep=facts.config.prep.replace(
        background=BackgroundAreas()))
    a = assess(workflow.dataclasses.replace(facts, config=config))
    assert a.next_step == "retrieve"
    assert "prep.background.left_x" in a.blocked
    assert a.remaining() == []


def test_a_config_alone_leads_to_prepare(tmp_path):
    a = assess(_facts(tmp_path))
    assert a.headline == "config written"
    assert a.tone == "config"
    assert a.next_step == "prepare"
    assert _states(a)["stitch"] == "skipped"


def test_all_flat_groups_mark_the_eigenflats_prepared(tmp_path):
    a = assess(_facts(tmp_path, groups=4))
    assert _states(a)["prepare"] == "done"
    assert a.headline == "eigenflats prepared"
    assert a.next_step == "retrieve"


def test_some_flat_groups_are_partial(tmp_path):
    a = assess(_facts(tmp_path, groups=2))
    assert _states(a)["prepare"] == "partial"
    assert a.next_label == "Resume: prepare eigenflats"


def test_retrieval_is_done_when_every_projection_is_written(tmp_path):
    a = assess(_facts(tmp_path, groups=4, counts={"dx": 10}))
    assert _states(a)["retrieve"] == "done"
    assert a.headline == "retrieved"
    assert a.next_step == "integrate"


def test_mist_output_counts_as_retrieval(tmp_path):
    a = assess(_facts(tmp_path, groups=4, counts={"df_pos": 10}))
    assert _states(a)["retrieve"] == "done"


def test_an_integrated_scan_waits_for_the_axis(tmp_path):
    a = assess(_facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 10}))
    assert a.headline == "integrated"
    assert a.next_step == "focus"
    assert a.next_label == "Find axis"


def test_an_axis_shift_in_the_config_means_the_axis_is_found(tmp_path):
    a = assess(_facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 10},
                      axis_shift_px=-6.0))
    assert _states(a)["focus"] == "done"
    assert a.next_step == "reconstruct"


def test_a_volume_finishes_the_scan(tmp_path):
    a = assess(_facts(tmp_path, groups=4,
                      counts={"dx": 10, "Int_q": 10, "reco": 200}))
    assert a.headline == "reconstructed"
    assert a.tone == "done"
    assert a.next_step is None
    # A volume implies the axis was settled, even at shift 0.
    assert _states(a)["focus"] == "done"
    assert a.progress == 1.0


def test_disabled_steps_are_skipped(tmp_path):
    facts = _facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 10})
    facts = workflow.dataclasses.replace(
        facts, config=facts.config.replace(
            recon=facts.config.recon.replace(enabled=False)))
    a = assess(facts)
    assert _states(a)["focus"] == "skipped"
    assert _states(a)["reconstruct"] == "skipped"
    assert a.next_step is None
    assert a.headline == "integrated"


def test_an_invalid_config_is_reported(tmp_path):
    facts = workflow.dataclasses.replace(
        _facts(tmp_path, config=False), config_error="bad key")
    a = assess(facts)
    assert a.tone == "invalid"
    assert a.next_step is None


# --------------------------------------------------------------------------- #
# jobs
# --------------------------------------------------------------------------- #

def test_a_running_job_marks_its_step_and_the_next_waits_for_it(tmp_path):
    jobs = {"retrieve": JobRecord("200", {"RUNNING": 10, "PENDING": 90})}
    a = assess(_facts(tmp_path, groups=4, counts={"dx": 3}, jobs=jobs))
    assert _states(a)["retrieve"] == "running"
    assert a.tone == "running"
    assert a.headline == "retrieval running"
    assert a.next_step == "integrate"
    assert a.after == "200"
    assert a.next_label == "Queue: integrate"
    assert a.waits_for.step == "retrieve"


def test_progress_counts_the_output_of_the_running_step(tmp_path):
    jobs = {"integrate": JobRecord("201", {"RUNNING": 20, "PENDING": 80})}
    a = assess(_facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 4},
                      jobs=jobs))
    current = a.current
    assert current.step == "integrate"
    assert (current.present, current.expected) == (4, 10)
    assert current.fraction == pytest.approx(0.4)
    assert a.step("retrieve").fraction == 1.0
    # The axis search has nothing to count.
    assert a.step("focus").fraction is None


def test_a_failed_job_without_the_output_is_a_failure(tmp_path):
    jobs = {"retrieve": JobRecord("200", {"FAILED": 3, "COMPLETED": 97})}
    a = assess(_facts(tmp_path, groups=4, counts={"dx": 7}, jobs=jobs))
    assert _states(a)["retrieve"] == "failed"
    assert a.headline == "retrieval failed"
    assert a.next_step == "retrieve"
    assert a.next_label == "Resubmit: retrieve"
    assert a.after is None


def test_output_on_disk_outweighs_a_failed_task(tmp_path):
    jobs = {"retrieve": JobRecord("200", {"FAILED": 1, "COMPLETED": 99})}
    a = assess(_facts(tmp_path, groups=4, counts={"dx": 10}, jobs=jobs))
    assert _states(a)["retrieve"] == "done"


def test_a_declined_axis_search_is_a_failure(tmp_path):
    # `mobato focus` exits non-zero when it applies no value.
    jobs = {"focus": JobRecord("300", {"FAILED": 1})}
    a = assess(_facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 10},
                      jobs=jobs))
    assert _states(a)["focus"] == "failed"
    assert a.next_step == "focus"


def test_queued_steps_chain_the_next_after_the_last(tmp_path):
    jobs = {"retrieve": JobRecord("200", {"RUNNING": 1}),
            "integrate": JobRecord("201", {"PENDING": 100})}
    a = assess(_facts(tmp_path, groups=4, jobs=jobs))
    assert a.next_step == "focus"
    assert a.after == "201"
    assert "queued" in a.headline


def test_remaining_lists_the_steps_still_to_do(tmp_path):
    a = assess(_facts(tmp_path, groups=4))
    assert a.remaining() == ["retrieve", "integrate", "focus", "reconstruct"]


def test_a_job_too_new_for_sacct_counts_as_submitted(tmp_path):
    now = workflow.dt.datetime(2026, 10, 30, 12, 0)
    jobs = {"prepare": JobRecord("9", submitted="2026-10-30T11:58:00"),
            "retrieve": JobRecord("8", submitted="2026-10-29T11:58:00")}
    facts = workflow.with_states(_facts(tmp_path, jobs=jobs), {}, now=now)
    assert facts.jobs["prepare"].active
    assert not facts.jobs["retrieve"].active
    a = assess(facts)
    assert a.step("prepare").state == "running"
    assert a.next_step == "retrieve" and a.after == "9"


def test_parse_sacct_counts_array_tasks_per_job():
    lines = ["200_1|COMPLETED", "200_2|FAILED", "200_[3-10%4]|PENDING",
             "201|CANCELLED by 123", "", "garbage"]
    assert workflow.parse_sacct(lines) == {
        "200": {"COMPLETED": 1, "FAILED": 1, "PENDING": 8},
        "201": {"CANCELLED": 1},
    }


def test_query_states_asks_sacct_once():
    calls = []

    def shell(command):
        calls.append(command)
        return ["5_1|RUNNING", "7|COMPLETED"]

    states = workflow.query_states(["5", "7", "5"], shell=shell)
    assert len(calls) == 1 and "-j 5,7" in calls[0]
    assert states["5"] == {"RUNNING": 1}


def test_query_states_without_sacct_is_empty():
    def shell(command):
        raise RuntimeError("sacct: command not found")
    assert workflow.query_states(["5"], shell=shell) == {}


def test_job_records_take_the_newest_job_per_step(tmp_path):
    directory = tmp_path / "processed" / "s"
    directory.mkdir(parents=True)
    (directory / "chain_s.json").write_text(json.dumps(
        {"jobs": {"retrieve": "100", "integrate": "101", "focus": None}}))
    workflow.record_job(directory, "retrieve", "150", array="1-100")
    records = workflow.read_job_records(directory, "s")
    assert records["retrieve"].job == "150"
    assert records["retrieve"].array == "1-100"
    assert records["integrate"].job == "101"
    assert "focus" not in records


# --------------------------------------------------------------------------- #
# reading a beamtime
# --------------------------------------------------------------------------- #

def _write(root, scan, channel, count):
    writer = TiffWriter(Layout(root=root, scan=scan, subdir=SUBDIR), clip={})
    for index in range(count):
        writer.write(channel, index, np.ones((4, 4), dtype=np.float32))


def _scan(beamtime, name):
    for step in range(2):
        (beamtime / "raw" / f"{name}_dpc_{step:03d}").mkdir(parents=True)


def test_eigenflat_groups_are_counted_by_marker(tmp_path):
    directory = tmp_path / "scratch_cc" / "s" / "eigenflats" / "abc123"
    directory.mkdir(parents=True)
    for group in range(3):
        (directory / f"group_{group:03d}.json").write_text("{}")
    (directory / "group_003.components.npy").write_text("")
    assert workflow.count_eigenflat_groups(tmp_path, "s") == 3
    assert workflow.count_eigenflat_groups(tmp_path, "other") == 0


def test_gather_beamtime_reads_configs_outputs_and_jobs(tmp_path):
    _scan(tmp_path, "alpha")
    _scan(tmp_path, "beta")
    config = RunConfig(
        scan=ScanConfig(loader="desy_dpc", path=tmp_path / "raw", name="alpha"),
        retrieval=RetrievalConfig(backend="umpa", window=3),
        recon=ReconConfig(enabled=True))
    save_config(config, workflow.config_path(tmp_path, "alpha"))
    _write(tmp_path, "alpha", "dx", 4)
    workflow.record_job(tmp_path / "processed" / "alpha", "retrieve", "42")

    def shell(command):
        return ["42_1|RUNNING"]

    geometries = {"alpha": GEOMETRY, "beta": GEOMETRY}
    found = {a.name: a for a in workflow.gather_beamtime(
        tmp_path, geometries=geometries, shell=shell)}
    assert set(found) == {"alpha", "beta"}
    assert found["beta"].next_step == "config"
    alpha = found["alpha"]
    assert alpha.facts.counts["dx"] == 4
    assert alpha.step("retrieve").state == "running"
    assert alpha.headline == "retrieval running"


def test_a_scan_that_cannot_be_opened_is_listed_with_the_error(tmp_path):
    _scan(tmp_path, "partial")
    [a] = workflow.gather_beamtime(tmp_path, shell=lambda c: [])
    assert a.facts.geometry.error
    assert a.next_step == "config"


def test_gather_without_opening_leaves_the_geometry_unknown(tmp_path):
    _scan(tmp_path, "alpha")
    [a] = workflow.gather_beamtime(tmp_path, open_scans=False,
                                   shell=lambda c: [])
    assert a.facts.geometry == ScanGeometry()


# --------------------------------------------------------------------------- #
# submission
# --------------------------------------------------------------------------- #

def test_stage_jobs_follow_the_notebook():
    prepare = workflow.stage_job("prepare", GEOMETRY)
    assert prepare.array == "1-4" and not prepare.gpu
    retrieve = workflow.stage_job("retrieve", ScanGeometry(n_projections=1200))
    assert retrieve.array == "1-100" and retrieve.memory == "64GB"
    assert workflow.stage_job("integrate", GEOMETRY).array == "1-10"
    focus = workflow.stage_job("focus", GEOMETRY)
    assert focus.command == "focus" and focus.gpu
    assert "--rows 100:104" in focus.extra_args and "--apply" in focus.extra_args
    reconstruct = workflow.stage_job("reconstruct", GEOMETRY)
    assert reconstruct.gpu and reconstruct.memory == "128GB"


def test_prepare_needs_the_flat_group_count():
    with pytest.raises(ValueError, match="flat groups"):
        workflow.stage_job("prepare", ScanGeometry(error="no nexus"))


def test_gpu_steps_go_to_the_gpu_partition():
    settings = ClusterSettings(environment="/env")
    gpu = workflow.resources_for(workflow.stage_job("focus", GEOMETRY), "s",
                                 settings)
    assert gpu.partition == "allgpu" and gpu.constraint == "A100|H100"
    cpu = workflow.resources_for(workflow.stage_job("retrieve", GEOMETRY), "s",
                                 settings)
    assert cpu.partition == "allcpu" and cpu.constraint is None
    assert cpu.job_name == "retrieve-s"


def _assessment(tmp_path, **kwargs):
    facts = _facts(tmp_path, **kwargs)
    save_config(facts.config, facts.config_path)
    return assess(facts)


def test_submit_step_writes_the_script_and_records_the_job(tmp_path):
    a = _assessment(tmp_path)
    seen = {}

    def submit(path, dependency=None):
        seen.update(path=Path(path), dependency=dependency)
        return "777"

    job = workflow.submit_step(a, "prepare",
                               ClusterSettings(environment="/env"),
                               submit=submit)
    assert job == "777"
    script = seen["path"].read_text()
    assert "#SBATCH --array    1-4" in script
    assert "--stage prepare" in script
    assert "mamba activate /env" in script
    records = workflow.read_job_records(a.facts.config_path.parent, "s")
    assert records["prepare"].job == "777"


def test_submit_remaining_chains_every_step(tmp_path):
    a = _assessment(tmp_path, groups=4)
    calls = []

    def submit(path, dependency=None):
        calls.append((Path(path).name, dependency))
        return str(500 + len(calls))

    submitted = workflow.submit_remaining(
        a, ClusterSettings(environment="/env"), submit=submit)
    assert [step for step, _ in submitted] == [
        "retrieve", "integrate", "focus", "reconstruct"]
    assert [dependency for _, dependency in calls] == [None, "501", "502", "503"]


def test_config_init_command_uses_the_template(tmp_path):
    facts = _facts(tmp_path, config=False)
    command = workflow.config_init_command(facts, like=tmp_path / "old.yaml",
                                           python="python")
    assert command[:4] == ["python", "-m", "mobato.cli", "config-init"]
    assert command[-2:] == ["--like", str(tmp_path / "old.yaml")]
    assert str(facts.config_path) in command


def test_log_files_match_the_job_name(tmp_path):
    jobs = {"retrieve": JobRecord("200")}
    a = assess(_facts(tmp_path, jobs=jobs))
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "retrieve-s-200_1.out").write_text("x")
    (tmp_path / "logs" / "retrieve-s-199_1.out").write_text("x")
    found = workflow.log_files(a, "retrieve",
                               ClusterSettings(log_dir=str(tmp_path / "logs")))
    assert [path.name for path in found] == ["retrieve-s-200_1.out"]


# --------------------------------------------------------------------------- #
# scan types
# --------------------------------------------------------------------------- #

HALF_TURN = tuple(float(a) for a in np.linspace(0, 180, 10, endpoint=False))
FULL_TURN = tuple(float(a) for a in np.linspace(0, 360, 10, endpoint=False))


def test_the_type_is_detected_from_the_loader_and_the_rotation():
    assert workflow.detect_scan_type("desy_dpc", ScanGeometry()) == "single"
    assert workflow.detect_scan_type(
        "desy_dpc", ScanGeometry(angles=HALF_TURN)) == "single"
    assert workflow.detect_scan_type(
        "desy_dpc", ScanGeometry(angles=FULL_TURN)) == "double"
    assert workflow.detect_scan_type(
        "desy_interlaced", ScanGeometry(angles=FULL_TURN)) == "interlaced"


def test_a_rotation_wrapping_at_180_degrees_counts_in_full():
    wrapped = tuple(((a + 180) % 360) - 180 for a in np.arange(0, 360, 1.0))
    geometry = ScanGeometry(angles=wrapped)
    assert geometry.angular_range == pytest.approx(359)
    assert workflow.detect_scan_type("desy_dpc", geometry) == "double"


def test_a_config_decides_the_type(tmp_path):
    config = _config(tmp_path)
    assert workflow.config_scan_type(config) == "single"
    assert workflow.config_scan_type(
        workflow.apply_scan_type(config, "double")) == "double"
    interlaced = config.replace(scan=config.scan.replace(loader="desy_interlaced"))
    assert workflow.config_scan_type(interlaced) == "interlaced"


def test_the_type_is_unknown_until_the_rotation_is_read(tmp_path):
    unopened = _facts(tmp_path, config=False, geometry=ScanGeometry())
    assert unopened.scan_type == "single" and not unopened.type_known
    opened = _facts(tmp_path, config=False, geometry=ScanGeometry(angles=FULL_TURN))
    assert opened.scan_type == "double" and opened.type_known
    assert _facts(tmp_path, geometry=ScanGeometry()).type_known  # the config


def test_a_config_contradicting_the_rotation_is_flagged(tmp_path):
    single = _facts(tmp_path, geometry=ScanGeometry(angles=FULL_TURN))
    assert "turns 324" in single.type_mismatch
    assert _facts(tmp_path, geometry=ScanGeometry(angles=HALF_TURN)).type_mismatch is None
    assert _facts(tmp_path, geometry=ScanGeometry()).type_mismatch is None
    double = dataclasses.replace(
        single, config=workflow.apply_scan_type(single.config, "double"))
    assert double.type_mismatch is None


def test_double_fov_keeps_the_free_side_and_enables_stitching(tmp_path):
    config = _config(tmp_path)
    config = config.replace(recon=config.recon.replace(enabled=False))
    double = workflow.apply_scan_type(config, "double", free_side="left")
    assert double.stitch.enabled and double.recon.enabled
    background = double.prep.background
    assert background.fov_mode == "double" and background.free_side == "left"
    assert background.left_x == (20, 300) and background.right_x is None
    background.validate()
    single = workflow.apply_scan_type(double, "single")
    assert not single.stitch.enabled
    assert single.prep.background.fov_mode == "single"


def test_double_fov_stitches_instead_of_searching_the_axis(tmp_path):
    facts = _facts(tmp_path, groups=4, counts={"dx": 10})
    facts = workflow.dataclasses.replace(
        facts, config=workflow.apply_scan_type(facts.config, "double"))
    a = assess(facts)
    assert _states(a)["focus"] == "skipped"
    assert a.next_step == "stitch"
    # The offset is found by eye, so the step waits for it.
    assert "stitch.offset_px" in a.blocked


def test_submitting_the_rest_stops_before_an_unset_stitch_offset(tmp_path):
    facts = _facts(tmp_path, groups=4)
    a = assess(workflow.dataclasses.replace(
        facts, config=workflow.apply_scan_type(facts.config, "double")))
    assert a.next_step == "retrieve" and a.blocked is None
    assert a.remaining() == ["retrieve"]


def test_double_fov_with_an_offset_can_stitch(tmp_path):
    facts = _facts(tmp_path, groups=4, counts={"dx": 10})
    config = workflow.apply_scan_type(facts.config, "double")
    config = config.replace(stitch=config.stitch.replace(offset_px=2500.0))
    a = assess(workflow.dataclasses.replace(facts, config=config))
    assert a.next_step == "stitch" and a.blocked is None
    assert a.remaining() == ["stitch", "integrate", "reconstruct"]


def test_a_scan_without_config_shows_the_steps_of_its_type(tmp_path):
    a = assess(_facts(tmp_path, config=False,
                      geometry=ScanGeometry(angles=FULL_TURN)))
    assert _states(a)["stitch"] == "todo"
    assert _states(a)["focus"] == "skipped"


def test_time_steps_are_full_half_turns():
    angles = np.arange(0, 560, 10.0)            # 3 half-turns and a bit
    assert workflow.time_steps(angles) == [(0, 17), (18, 35), (36, 53)]


def _interlaced(tmp_path, **kwargs):
    facts = _facts(tmp_path, geometry=ScanGeometry(
        n_projections=54, n_flat_groups=4, frame_shape=(200, 300),
        angles=tuple(np.arange(0, 540, 10.0))), **kwargs)
    config = facts.config.replace(scan=facts.config.scan.replace(
        loader="desy_interlaced", options={"period": 10, "flat_cycle": 2}))
    return workflow.dataclasses.replace(facts, config=config)


def test_interlaced_reconstruction_counts_time_steps(tmp_path):
    counts = {"dx": 54, "Int_q": 54}
    facts = _interlaced(tmp_path, groups=4, counts=counts, axis_shift_px=2.0)
    a = assess(workflow.dataclasses.replace(facts, time_step_volumes=1))
    assert a.step("reconstruct").state == "partial"
    assert a.step("reconstruct").detail == "1/3 time steps"
    a = assess(workflow.dataclasses.replace(facts, time_step_volumes=3))
    assert a.headline == "reconstructed"


def test_interlaced_jobs_follow_the_notebook():
    geometry = ScanGeometry(frame_shape=(200, 300),
                            angles=tuple(np.arange(0, 540, 10.0)))
    focus = workflow.stage_job("focus", geometry, "interlaced")
    assert "--projections 0-17" in focus.extra_args
    assert workflow.stage_job("reconstruct", geometry, "interlaced").array == "1-3"
    assert workflow.stage_job("reconstruct", geometry).array == "1-5"
    with pytest.raises(ValueError, match="angles"):
        workflow.stage_job("reconstruct", ScanGeometry(), "interlaced")


def test_interlaced_reconstruction_is_one_array_over_the_time_steps(tmp_path):
    facts = _interlaced(tmp_path, groups=4, counts={"dx": 54, "Int_q": 54},
                        axis_shift_px=2.0)
    save_config(facts.config, facts.config_path)
    seen = {}

    def submit(path, dependency=None):
        seen["script"] = Path(path).read_text()
        return "9"

    workflow.submit_step(assess(facts), "reconstruct",
                         ClusterSettings(environment="/env"), submit=submit)
    script = seen["script"]
    assert "#SBATCH --array    1-3" in script
    assert "ranges=(0-17 18-35 36-53)" in script
    assert "--subdir umpa_w3/t$(printf %03d $step)" in script
    assert "--projections ${ranges[$step]}" in script


def test_time_step_volumes_are_counted(tmp_path):
    for step in range(2):
        directory = tmp_path / "processed" / "s" / SUBDIR / f"t{step:03d}" / "reco"
        directory.mkdir(parents=True)
        if step == 0:
            (directory / "reco_0000.tif").write_text("")
    assert workflow.count_time_step_volumes(tmp_path, "s", SUBDIR) == 1


def test_config_init_for_an_interlaced_scan(tmp_path):
    facts = _facts(tmp_path, config=False)
    command = workflow.config_init_command(
        facts, scan_type="interlaced", options={"period": 10, "flat_cycle": 2},
        python="python")
    assert command[4] == "desy_interlaced"
    assert "period=10" in command and "flat_cycle=2" in command


# --------------------------------------------------------------------------- #
# scans being written
# --------------------------------------------------------------------------- #

def test_a_scan_still_written_to_is_acquiring():
    now = 10_000.0
    activity = {"a": now - 3600, "b": now - 60}
    assert workflow.still_acquiring("b", activity, now=now)
    assert not workflow.still_acquiring("a", activity, now=now)


def test_a_scan_idle_for_the_settle_time_is_finished():
    now = 10_000.0
    assert workflow.still_acquiring("b", {"b": now - 9 * 60}, now=now)
    assert not workflow.still_acquiring("b", {"b": now - 11 * 60}, now=now)
    assert workflow.still_acquiring("b", {"b": now - 11 * 60}, now=now,
                                    settle_min=20)


def test_a_later_scan_finishes_the_earlier_one():
    now = 10_000.0
    activity = {"a": now - 120, "b": now - 60}
    assert not workflow.still_acquiring("a", activity, now=now)


def test_no_config_while_the_scan_is_acquiring(tmp_path):
    facts = workflow.dataclasses.replace(_facts(tmp_path, config=False),
                                         acquiring=True)
    a = assess(facts)
    assert a.headline == "acquiring" and a.tone == "acquiring"
    assert a.next_step == "config" and "still being written" in a.blocked


def test_no_config_for_a_scan_that_cannot_be_opened(tmp_path):
    a = assess(_facts(tmp_path, config=False, geometry=ScanGeometry(
        error="FileNotFoundError: step_010_nexus.h5")))
    assert a.headline == "unreadable" and a.tone == "unreadable"
    assert "FileNotFoundError" in a.blocked


def test_gather_marks_the_newest_scan_acquiring(tmp_path):
    import os
    import time
    _scan(tmp_path, "old")
    _scan(tmp_path, "new")
    past = time.time() - 3600
    for path in (tmp_path / "raw").glob("old_*"):
        os.utime(path, (past, past))
    found = {a.name: a for a in workflow.gather_beamtime(
        tmp_path, open_scans=False, shell=lambda c: [])}
    assert found["new"].facts.acquiring
    assert not found["old"].facts.acquiring


# --------------------------------------------------------------------------- #
# reset
# --------------------------------------------------------------------------- #

def _age(beamtime):
    import os
    import time
    past = time.time() - 3600
    for path in (beamtime / "raw").iterdir():
        os.utime(path, (past, past))


def _processed(tmp_path):
    a = _assessment(tmp_path, groups=4)
    _write(tmp_path, "s", "dx", 3)          # scratch_cc
    _write(tmp_path, "s", "Int_q", 3)       # processed
    _scan(tmp_path, "s")
    return a


def test_reset_lists_both_trees(tmp_path):
    a = _processed(tmp_path)
    paths = {t.path for t in workflow.reset_targets(a.facts)}
    assert paths == {tmp_path / "processed" / "s", tmp_path / "scratch_cc" / "s"}


def test_reset_removes_everything_and_the_scan_is_raw_again(tmp_path):
    a = _processed(tmp_path)
    workflow.reset_scan(a, shell=lambda c: [])
    _age(tmp_path)
    assert not (tmp_path / "processed" / "s").exists()
    assert not (tmp_path / "scratch_cc" / "s").exists()
    assert (tmp_path / "raw" / "s_dpc_000").is_dir()
    [again] = workflow.gather_beamtime(tmp_path, open_scans=False,
                                       shell=lambda c: [])
    assert again.headline == "raw only"


def test_reset_can_keep_the_config(tmp_path):
    a = _processed(tmp_path)
    text = a.facts.config_path.read_text()
    workflow.reset_scan(a, keep_config=True, shell=lambda c: [])
    assert a.facts.config_path.read_text() == text
    assert not (tmp_path / "processed" / "s" / SUBDIR).exists()


def test_reset_cancels_active_jobs_first(tmp_path):
    a = _processed(tmp_path)
    facts = workflow.dataclasses.replace(a.facts, jobs={
        "retrieve": JobRecord("70", {"RUNNING": 3}),
        "prepare": JobRecord("69", {"COMPLETED": 4})})
    calls = []
    workflow.reset_scan(assess(facts), shell=lambda c: calls.append(c) or [])
    assert calls == ["scancel 70"]


def test_reset_refuses_an_unsafe_scan_name(tmp_path):
    from mobato.io.cleanup import UnsafeTarget
    facts = workflow.dataclasses.replace(_facts(tmp_path, config=False),
                                         name="..")
    with pytest.raises(UnsafeTarget):
        workflow.reset_targets(facts)


# --------------------------------------------------------------------------- #
# parallelism and speed
# --------------------------------------------------------------------------- #

def test_integration_runs_process_workers_when_the_config_is_serial():
    job = workflow.stage_job("integrate", GEOMETRY, "single", "serial")
    assert "--executor process" in job.extra_args
    assert f"--workers {workflow.STAGE_WORKERS}" in job.extra_args
    assert job.memory == "64GB"
    # A config that chose its executor keeps it.
    assert workflow.stage_job("integrate", GEOMETRY, "single",
                              "process").extra_args == ""
    # Retrieval is left to the config.
    assert workflow.stage_job("retrieve", GEOMETRY).extra_args == ""


def test_the_integration_script_carries_the_executor(tmp_path):
    a = _assessment(tmp_path, groups=4, counts={"dx": 10})
    seen = {}

    def submit(path, dependency=None):
        seen["script"] = Path(path).read_text()
        return "1"

    workflow.submit_step(a, "integrate", ClusterSettings(environment="/env"),
                         submit=submit)
    assert "--stage integrate --executor process --workers 16" in seen["script"]


def test_write_rate_from_file_times(tmp_path):
    import os
    now = 100_000.0
    for index in range(11):
        path = tmp_path / f"Int_q_{index:04d}.tif"
        path.write_text("")
        os.utime(path, (now - 600 + 60 * index,) * 2)    # one a minute
    old = tmp_path / "Int_q_9999.tif"
    old.write_text("")
    os.utime(old, (now - 7200,) * 2)
    assert workflow.write_rate(tmp_path, now=now) == pytest.approx(1 / 60)
    assert workflow.write_rate(tmp_path, now=now + 3600) is None


def test_a_running_step_reports_speed_and_time_left(tmp_path):
    jobs = {"integrate": JobRecord("201", {"RUNNING": 10})}
    facts = workflow.dataclasses.replace(
        _facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 4}, jobs=jobs),
        rates={"integrate": 0.1})
    state = assess(facts).step("integrate")
    assert state.rate == 0.1
    assert state.remaining_s == pytest.approx(60)
    assert state.speed() == "6.0/min, one per 100.0 s in each of 10 task(s)"
    now = workflow.dt.datetime(2026, 11, 2, 15, 15)
    assert state.eta(now) == "60 s left, done ≈ 15:16"


def test_the_finish_time_names_the_day_when_it_is_not_today():
    now = workflow.dt.datetime(2026, 11, 2, 22, 30)      # a Monday
    assert workflow.finish_time(44 * 60, now) == "23:14"
    assert workflow.finish_time(10 * 3600, now) == "Tue 08:30"


def test_measure_rates_reads_the_running_step(tmp_path):
    import os
    import time
    a = _assessment(tmp_path, groups=4)
    _write(tmp_path, "s", "Int_q", 5)
    now = time.time()
    for index, path in enumerate(sorted(
            (tmp_path / "processed" / "s" / SUBDIR / "Int_q").glob("*.tif"))):
        os.utime(path, (now - 50 + 10 * index,) * 2)
    facts = workflow.dataclasses.replace(
        a.facts, counts={"Int_q": 5},
        jobs={"integrate": JobRecord("9", {"RUNNING": 1})})
    rates = workflow.measure_rates(facts, now=now).rates
    assert rates["integrate"] == pytest.approx(0.1)


def test_durations_read_naturally():
    assert workflow.format_duration(42) == "42 s"
    assert workflow.format_duration(720) == "12 min"
    assert workflow.format_duration(3 * 3600 + 600) == "3 h 10 min"


# --------------------------------------------------------------------------- #
# resubmitting failed tasks
# --------------------------------------------------------------------------- #

def test_a_running_step_with_dead_tasks_can_be_resubmitted(tmp_path):
    jobs = {"integrate": JobRecord("300", {"RUNNING": 8, "PREEMPTED": 60,
                                           "FAILED": 32})}
    a = assess(_facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 4},
                      jobs=jobs))
    assert a.step("integrate").state == "running"
    assert a.resubmittable.step == "integrate"
    assert a.resubmittable.job.failed_tasks == 92
    assert a.headline == "integration running, 92 task(s) died"


def test_a_healthy_running_step_is_not_offered_for_resubmission(tmp_path):
    jobs = {"integrate": JobRecord("300", {"RUNNING": 8, "COMPLETED": 92})}
    a = assess(_facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 4},
                      jobs=jobs))
    assert a.resubmittable is None


def test_resubmitting_cancels_steps_queued_on_the_old_job(tmp_path):
    jobs = {"integrate": JobRecord("300", {"RUNNING": 8, "PREEMPTED": 2}),
            "focus": JobRecord("301", {"PENDING": 1}),
            "reconstruct": JobRecord("302", {"PENDING": 1})}
    facts = _facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 4},
                   jobs=jobs)
    save_config(facts.config, facts.config_path)
    a = assess(facts)
    cancelled, scripts = [], []

    def submit(path, dependency=None):
        scripts.append((Path(path).read_text(), dependency))
        return "400"

    lines = workflow.resubmit_step(
        a, "integrate", ClusterSettings(environment="/env"), submit=submit,
        shell=lambda command: cancelled.append(command) or [])
    assert cancelled == ["scancel 301 302"]
    [(script, dependency)] = scripts
    assert dependency is None
    assert "#SBATCH --array    1-2" in script
    assert workflow.read_job_records(facts.config_path.parent,
                                     "s")["integrate"].job == "400"
    assert lines[-1] == "integration resubmitted as job 400 (2 task(s))"


# --------------------------------------------------------------------------- #
# the axis search's result
# --------------------------------------------------------------------------- #

FOCUS_LOG = """\
host              max-wn001
gradient: best -2.50 px, 85% survives smoothing
    -40.00       1.2e+03
    +0.00         2000
gradient: best -6.12 px, 91% survives smoothing
    -10.00         2100
     -6.00         2500  <-
     -2.00         2300
  WARNING: the best value is at the edge of the range

Wrote recon.axis_shift_px = -6.12 to /x/mobato.yaml
"""


def test_the_focus_log_gives_the_last_refinement():
    summary = workflow.parse_focus_log(FOCUS_LOG)
    assert summary.best == -6.12
    assert summary.scores == {-10.0: 2100.0, -6.0: 2500.0, -2.0: 2300.0}
    assert summary.warnings == ("the best value is at the edge of the range",)
    assert summary.applied


def test_an_empty_log_gives_nothing():
    summary = workflow.parse_focus_log("")
    assert summary.best is None and not summary.scores


def test_axis_previews_are_found_by_shift(tmp_path):
    facts = _facts(tmp_path)
    directory = tmp_path / "processed" / "s" / SUBDIR / "sweep_axis_shift"
    directory.mkdir(parents=True)
    for value in (2.5, -10.0, 0.0):
        (directory / f"axis_shift_{value:+08.2f}.tif").write_text("")
    (directory / "notes.txt").write_text("")
    assert [v for v, _ in workflow.axis_previews(facts)] == [-10.0, 0.0, 2.5]


def test_an_axis_shift_can_be_set_by_hand(tmp_path):
    from mobato.config import load_config
    facts = _facts(tmp_path)
    save_config(facts.config, facts.config_path)
    workflow.set_axis_shift(facts.config_path, -4.5)
    assert load_config(facts.config_path).recon.axis_shift_px == -4.5


def test_a_scan_marked_finished_is_not_acquiring(tmp_path):
    _scan(tmp_path, "new")
    [a] = workflow.gather_beamtime(tmp_path, open_scans=False,
                                   shell=lambda c: [])
    assert a.facts.acquiring
    workflow.mark_finished(tmp_path, "new")
    workflow.mark_finished(tmp_path, "new")
    assert workflow.marked_finished(tmp_path) == {"new"}
    [a] = workflow.gather_beamtime(tmp_path, open_scans=False,
                                   shell=lambda c: [])
    assert not a.facts.acquiring


def test_the_settle_time_is_passed_through(tmp_path):
    import os
    import time
    _scan(tmp_path, "new")
    past = time.time() - 5 * 60
    for path in (tmp_path / "raw").iterdir():
        os.utime(path, (past, past))
    [a] = workflow.gather_beamtime(tmp_path, open_scans=False,
                                   shell=lambda c: [], settle_min=2)
    assert not a.facts.acquiring


# --------------------------------------------------------------------------- #
# reconstruction progress
# --------------------------------------------------------------------------- #

def _projection(beamtime, height=40, width=8):
    writer = TiffWriter(Layout(root=beamtime, scan="s", subdir=SUBDIR), clip={})
    writer.write("Int_q", 0, np.ones((height, width), dtype=np.float32))


def test_the_slice_count_follows_the_projections(tmp_path):
    _projection(tmp_path)
    config = _config(tmp_path)
    assert workflow.expected_slices(config, tmp_path, "s", SUBDIR) == 40
    binned = config.replace(recon=config.recon.replace(binning=4))
    assert workflow.expected_slices(binned, tmp_path, "s", SUBDIR) == 10
    rows = config.replace(recon=config.recon.replace(rows=(10, -10)))
    assert workflow.expected_slices(rows, tmp_path, "s", SUBDIR) == 20


def test_no_projections_no_slice_count(tmp_path):
    assert workflow.expected_slices(_config(tmp_path), tmp_path, "s",
                                    SUBDIR) is None


def test_reconstruction_progress_counts_slices(tmp_path):
    jobs = {"reconstruct": JobRecord("9", {"RUNNING": 1})}
    facts = workflow.dataclasses.replace(
        _facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 10, "reco": 10},
               jobs=jobs, axis_shift_px=-2.0), reco_slices=40)
    state = assess(facts).step("reconstruct")
    assert state.state == "running"
    assert (state.present, state.expected) == (10, 40)
    assert state.fraction == pytest.approx(0.25)
    assert state.detail.startswith("10/40 slices")


def test_a_full_volume_is_done(tmp_path):
    facts = workflow.dataclasses.replace(
        _facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 10, "reco": 40},
               axis_shift_px=-2.0), reco_slices=40)
    assert assess(facts).headline == "reconstructed"


def test_gather_reads_the_slice_count(tmp_path):
    a = _assessment(tmp_path, groups=4)
    _projection(tmp_path, height=24)
    _scan(tmp_path, "s")
    [found] = workflow.gather_beamtime(tmp_path, open_scans=False,
                                       shell=lambda c: [])
    assert found.facts.reco_slices == 24


# --------------------------------------------------------------------------- #
# the free side of a double field of view
# --------------------------------------------------------------------------- #

def _detection(sample_x=(1000, 3000)):
    from types import SimpleNamespace
    return SimpleNamespace(illuminated_x=(100, 3600), illuminated_y=(50, 1650),
                           sample_x=sample_x, margin_px=40)


def test_side_strips_lie_between_the_beam_edge_and_the_sample():
    strips = workflow.side_strips(_detection())
    assert strips == {"left": (100, 960), "right": (3040, 3600)}


def test_a_side_without_room_has_no_strip():
    strips = workflow.side_strips(_detection(sample_x=(120, 3000)))
    assert strips["left"] is None and strips["right"] == (3040, 3600)
    assert workflow.side_strips(_detection(sample_x=None)) == {
        "left": None, "right": None}


def test_background_changes_make_a_valid_double_config(tmp_path):
    from mobato.gui import settings
    changes = workflow.background_changes(_detection(), "left")
    config = settings.apply(_config(tmp_path), changes)
    background = config.prep.background
    assert background.fov_mode == "double" and background.free_side == "left"
    assert tuple(background.left_x) == (100, 960)
    assert background.right_x is None
    assert tuple(background.y) == (50, 1650)
    background.validate()
    with pytest.raises(ValueError):
        workflow.background_changes(_detection(sample_x=(120, 3000)), "left")


def test_area_changes_for_a_single_field_of_view(tmp_path):
    from mobato.gui import settings
    changes = workflow.area_changes("single", (50, 1650), (100, 900),
                                    (3100, 3600))
    background = settings.apply(_config(tmp_path), changes).prep.background
    assert background.fov_mode == "single"
    assert tuple(background.left_x) == (100, 900)
    assert tuple(background.right_x) == (3100, 3600)
    with pytest.raises(ValueError):
        workflow.area_changes("single", (50, 1650), (100, 900), None)
    with pytest.raises(ValueError):
        workflow.area_changes("double", (50, 1650), (100, 900), None, "right")


# --------------------------------------------------------------------------- #
# background checked on the preview
# --------------------------------------------------------------------------- #

def test_background_checks_are_remembered_beside_the_finished_marks(tmp_path):
    workflow.mark_finished(tmp_path, "a")
    workflow.mark_background_checked(tmp_path, "b")
    assert workflow.background_checked(tmp_path) == {"b"}
    assert workflow.marked_finished(tmp_path) == {"a"}


def test_config_bounds_resolve_to_pixels():
    assert workflow.resolve_bound((20, 300), 1000) == (20, 300)
    assert workflow.resolve_bound((-300, -20), 1000) == (700, 980)
    assert workflow.resolve_bound((None, None), 1000) == (0, 1000)
    assert workflow.resolve_bound(None, 1000) is None


def test_display_limits_follow_the_image():
    image = np.linspace(0.5, 0.8, 1001).reshape(7, 143)
    lo, hi = workflow.display_limits(image)
    assert 0.5 < lo < 0.51 and 0.79 < hi < 0.8
    assert workflow.display_limits(np.full((3, 3), np.nan)) == (0.0, 1.0)


def test_the_brighter_side_is_the_likelier_free_side():
    preview = np.full((10, 100), 0.5)
    preview[:, :8] = 0.95                      # air on the left
    assert workflow.brighter_side(preview, (0, 400), 4) == "left"
    assert workflow.brighter_side(preview[:, ::-1], (0, 400), 4) == "right"


def test_guessed_areas_match_config_init():
    assert workflow.guessed_areas((1600, 4000)) == {
        "rows": (200, 1400), "left": (20, 400), "right": (3600, 3980)}


def test_the_nearest_edge_is_picked():
    edges = {"l1": ("x", 400), "r0": ("x", 3600), "y0": ("y", 200)}
    assert workflow.nearest_edge(450, 800, edges) == "l1"
    assert workflow.nearest_edge(2000, 210, edges) == "y0"


# --------------------------------------------------------------------------- #
# batch: one scan's config for others
# --------------------------------------------------------------------------- #

def _raw(tmp_path, name, geometry=GEOMETRY, **changes):
    facts = workflow.dataclasses.replace(
        _facts(tmp_path, config=False, geometry=geometry), name=name,
        config_path=workflow.config_path(tmp_path, name), **changes)
    return assess(facts)


def test_batch_targets_are_the_scans_without_config(tmp_path):
    source = assess(_facts(tmp_path, axis_shift_px=-6.0))
    other = assess(workflow.dataclasses.replace(
        _facts(tmp_path), name="done", config_path=workflow.config_path(tmp_path, "done")))
    same = _raw(tmp_path, "same")
    acquiring = _raw(tmp_path, "acquiring", acquiring=True)
    wider = _raw(tmp_path, "wider", geometry=ScanGeometry(
        n_projections=10, n_flat_groups=4, frame_shape=(200, 400)))
    turned = _raw(tmp_path, "turned", geometry=ScanGeometry(
        n_projections=10, n_flat_groups=4, frame_shape=(200, 300),
        angles=(0.0, 180.0, 360.0)))
    targets = {t.name: t for t in workflow.batch_targets(
        source, [source, other, same, acquiring, wider, turned])}
    assert set(targets) == {"same", "wider", "turned"}
    assert targets["same"].matches
    assert targets["wider"].differences == ("frame 400×200, not 300×200",)
    assert targets["turned"].differences[0].startswith("Double FOV")


def test_config_like_changes_only_the_scan(tmp_path):
    source = _config(tmp_path, axis_shift_px=-6.0)
    facts = _raw(tmp_path, "other").facts
    config = workflow.config_like(source, facts)
    assert config.scan.name == "other"
    assert config.scan.loader == source.scan.loader
    assert config.prep.background == source.prep.background
    assert config.retrieval == source.retrieval
    assert config.recon.axis_shift_px == 0.0
    kept = workflow.config_like(source, facts, keep_axis=True)
    assert kept.recon.axis_shift_px == -6.0


def test_apply_config_to_writes_configs_and_counts_areas_checked(tmp_path):
    from mobato.config import load_config
    source = _config(tmp_path)
    targets = [_raw(tmp_path, name).facts for name in ("a", "b")]
    written = workflow.apply_config_to(source, targets)
    assert written == [workflow.config_path(tmp_path, n) for n in ("a", "b")]
    assert load_config(written[1]).scan.name == "b"
    assert workflow.background_checked(tmp_path) >= {"a", "b"}
    with pytest.raises(FileExistsError):
        workflow.apply_config_to(source, targets[:1])


def test_a_batch_scan_gets_every_step_submitted(tmp_path):
    facts = _raw(tmp_path, "a").facts
    workflow.apply_config_to(_config(tmp_path), [facts])
    calls = []

    def submit(path, dependency=None):
        calls.append(dependency)
        return str(700 + len(calls))

    submitted = workflow.submit_configured(
        facts, ClusterSettings(environment="/env"), submit=submit)
    assert [step for step, _ in submitted] == [
        "prepare", "retrieve", "integrate", "focus", "reconstruct"]
    assert calls == [None, "701", "702", "703", "704"]


# --------------------------------------------------------------------------- #
# why tasks ended
# --------------------------------------------------------------------------- #

SACCT_ENDS = [
    "900_1|COMPLETED|0:0|max-wn01|00:40:00|1-00:00:00|64G|",
    "900_1.batch|COMPLETED|0:0|max-wn01|00:40:00||64G|30.1G",
    "900_2|PREEMPTED|0:0|max-wn02|00:12:00|1-00:00:00|64G|",
    "900_2.batch|CANCELLED|0:15|max-wn02|00:12:00||64G|20G",
    "900_3|OUT_OF_MEMORY|0:125|max-wn03|00:30:00|1-00:00:00|64G|",
    "900_3.batch|OUT_OF_MEMORY|0:125|max-wn03|00:30:00||64G|65011712K",
    "900_4|FAILED|1:0|max-wn03|00:01:00|1-00:00:00|64G|",
    "900_4.extern|COMPLETED|0:0|max-wn03|00:01:00||64G|1M",
    "900_5|TIMEOUT|0:0|max-wn03|1-00:00:00|1-00:00:00|64G|",
    "900_6|CANCELLED by 4242|0:0|max-wn04|00:02:00|1-00:00:00|64G|",
    "900_[7-9]|PENDING|0:0|None assigned|00:00:00|1-00:00:00|64G|",
]

#: An integration queued on a stitching job that was cancelled: the whole
#: array was cancelled while pending.
SACCT_NEVER_STARTED = [
    "26182733_[1-100]|CANCELLED|0:0|None assigned|00:00:00|02:00:00|64G|",
]


def test_an_array_cancelled_while_pending_is_one_entry_of_all_its_tasks():
    (end,) = workflow.parse_task_ends(SACCT_NEVER_STARTED)
    assert end.label == "26182733_[1-100]"
    assert end.count == 100 and not end.started
    assert end.cause == "cancelled before it started"
    assert workflow.summarize_ends([end]) == ["100 cancelled before it started"]


def test_a_task_that_never_started_is_not_looked_up_in_the_logs(tmp_path):
    facts = _facts(tmp_path)
    workflow.record_job(facts.config_path.parent, "integrate", "26182733")
    facts = workflow.dataclasses.replace(
        facts, jobs=workflow.read_job_records(facts.config_path.parent, "s"))
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "integrate-s-26182733_1.out").write_text("unrelated\n")
    (end,) = workflow.task_ends(facts, "integrate",
                                ClusterSettings(log_dir=str(logs)),
                                shell=lambda command: SACCT_NEVER_STARTED)
    assert end.log is None and end.tail == ()


def test_task_ends_are_the_tasks_that_did_not_complete():
    ends = {end.task: end for end in workflow.parse_task_ends(SACCT_ENDS)}
    assert set(ends) == {"2", "3", "4", "5", "6"}
    assert ends["2"].cause == "preempted by a higher-priority job"
    assert ends["3"].cause == "out of memory: 62.0G of 64G"
    assert ends["4"].cause == "exit code 1"
    assert ends["5"].cause == "time limit reached (1-00:00:00)"
    assert ends["6"].cause == "cancelled (by 4242)"


def test_a_task_log_names_the_failure():
    log = ["Reading projections", "Traceback (most recent call last):",
           '  File "x.py", line 3, in f',
           "numpy.core._exceptions._ArrayMemoryError: Unable to allocate 12 GiB"]
    assert workflow.read_log_cause(log) == (
        "out of memory",
        "numpy.core._exceptions._ArrayMemoryError: Unable to allocate 12 GiB")
    assert workflow.read_log_cause(
        ["slurmstepd: error: *** JOB 900 ON max-wn02 CANCELLED AT 2026 "
         "DUE TO PREEMPTION ***"])[0] == "preempted"
    assert workflow.read_log_cause(["all fine"]) == ("", "")


def test_task_ends_read_every_job_of_the_step_and_its_logs(tmp_path):
    facts = _facts(tmp_path)
    directory = facts.config_path.parent
    workflow.record_job(directory, "retrieve", "800")
    workflow.record_job(directory, "retrieve", "900")
    facts = workflow.dataclasses.replace(
        facts, jobs=workflow.read_job_records(directory, "s"))
    assert workflow.step_jobs(facts, "retrieve") == ["800", "900"]

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "retrieve-s-900_4.out").write_text(
        "start\nValueError: the eigenflat cache is missing group 3\n")
    commands = []

    def shell(command):
        commands.append(command)
        return SACCT_ENDS

    ends = workflow.task_ends(facts, "retrieve",
                              ClusterSettings(log_dir=str(logs)), shell=shell)
    assert commands[0].startswith("sacct -j 800,900 ")
    four = next(end for end in ends if end.task == "4")
    assert four.cause == "ValueError: the eigenflat cache is missing group 3"
    assert four.log == logs / "retrieve-s-900_4.out"
    assert four.tail[-1].startswith("ValueError")


def test_the_summary_counts_causes_and_crowded_nodes():
    ends = workflow.parse_task_ends(SACCT_ENDS)
    lines = workflow.summarize_ends(ends)
    assert "on the same node: max-wn03 (3)" in lines
    assert sum(int(line.split()[0]) for line in lines[:-1]) == len(ends)


# --------------------------------------------------------------------------- #
# stitch offset search
# --------------------------------------------------------------------------- #

def _double(tmp_path, **stitch):
    from mobato.config import StitchConfig
    facts = _facts(tmp_path, counts={"dx": 10}, groups=4)
    config = facts.config.replace(
        stitch=StitchConfig(enabled=True, **stitch),
        prep=facts.config.prep.replace(background=BackgroundAreas(
            fov_mode="double", free_side="left", y=(10, -10), left_x=(20, 300))))
    return workflow.dataclasses.replace(facts, config=config)


def test_a_double_fov_scan_without_offset_offers_to_find_it(tmp_path):
    a = assess(_double(tmp_path))
    assert a.next_step == "stitch"
    assert "stitch.offset_px" in a.blocked and "Find stitch offset" in a.blocked
    assert workflow.needs_stitch_offset(a)
    assert not workflow.needs_stitch_offset(assess(_double(tmp_path, offset_px=90.0)))


def test_the_stitch_offset_is_searched_only_once_retrieval_is_done(tmp_path):
    a = assess(_double(tmp_path))
    assert a.step("retrieve").state == "done"
    assert workflow.stitch_offset_searchable(a)
    for state in ("running", "partial"):
        steps = tuple(dataclasses.replace(s, state=state) if s.step == "retrieve"
                      else s for s in a.steps)
        retrieving = dataclasses.replace(a, steps=steps)
        assert workflow.needs_stitch_offset(retrieving)
        assert not workflow.stitch_offset_searchable(retrieving)


def test_the_search_job_runs_on_the_gpu_around_the_guess():
    job = workflow.stitch_search_job(around=4123.456, axis_side="right",
                                     half_range=20, steps=9, row=800,
                                     channel="Int_q")
    assert job.gpu and job.command == "stitch-offset"
    assert job.extra_args.split() == [
        "--range", "20", "--steps", "9", "--channel", "Int_q", "--binning", "4",
        "--around", "4123.46", "--axis-side", "right", "--row", "800"]
    assert "--around" not in workflow.stitch_search_job().extra_args


def test_the_search_is_submitted_and_recorded_apart_from_the_steps(tmp_path):
    from mobato.config import save_config
    facts = _double(tmp_path)
    facts.config_path.parent.mkdir(parents=True)
    save_config(facts.config, facts.config_path)
    calls = []
    job_id = workflow.submit_stitch_search(
        facts, workflow.stitch_search_job(around=90.0),
        ClusterSettings(environment="/env"),
        submit=lambda path, dependency=None: calls.append(path) or "4242")
    assert job_id == "4242"
    script = Path(calls[0]).read_text()
    assert "mobato stitch-offset" in script and "--around 90.00" in script
    records = workflow.read_job_records(facts.config_path.parent, "s")
    assert records[workflow.STITCH_SEARCH].job == "4242"
    assert "stitch" not in records


def test_the_chosen_offset_and_side_are_written(tmp_path):
    from mobato.config import load_config, save_config
    facts = _double(tmp_path)
    facts.config_path.parent.mkdir(parents=True)
    save_config(facts.config, facts.config_path)
    workflow.set_stitch_offset(facts.config_path, 4123.5, "right")
    stitch = load_config(facts.config_path).stitch
    assert (stitch.offset_px, stitch.axis_side) == (4123.5, "right")


def test_failures_of_a_step_done_since_are_not_counted(tmp_path):
    jobs = {"retrieve": JobRecord("700", states={"COMPLETED": 54, "PREEMPTED": 46})}
    running = assess(_facts(tmp_path, groups=4, counts={"dx": 4}, jobs=jobs))
    assert [s.step for s in running.unresolved_failures] == ["retrieve"]
    # Resubmitted tasks wrote the rest: retrieval is done, its failures moot.
    done = assess(_facts(tmp_path, groups=4, counts={"dx": 10}, jobs=jobs))
    assert done.step("retrieve").state == "done"
    assert done.unresolved_failures == []


def test_a_scan_being_reset_shows_resetting_not_its_half_deleted_state(tmp_path):
    jobs = {"integrate": JobRecord("800", states={"CANCELLED": 100})}
    facts = _facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 3}, jobs=jobs)
    assert assess(facts).headline == "integration failed"
    a = assess(workflow.dataclasses.replace(facts, resetting=True))
    assert (a.headline, a.next_step) == ("resetting", None)
    assert a.blocked and {s.state for s in a.steps} == {"todo"}


def test_the_reset_mark_is_cleared_when_the_reset_ends(tmp_path, monkeypatch):
    facts = _facts(tmp_path)
    seen = []

    def fake_reset(facts, **kwargs):
        seen.append(facts.name in workflow._marks(tmp_path, "resetting"))
        raise RuntimeError("disk gone")

    monkeypatch.setattr(workflow, "_reset", fake_reset)
    with pytest.raises(RuntimeError):
        workflow.reset_scan(assess(facts))
    assert seen == [True]
    assert "s" not in workflow._marks(tmp_path, "resetting")


def test_mean_flats_skip_the_eigenflats_step(tmp_path):
    facts = _facts(tmp_path)
    config = facts.config.replace(prep=facts.config.prep.replace(use_eigenflats=False))
    a = assess(workflow.dataclasses.replace(facts, config=config))
    assert a.step("prepare").state == "skipped"
    assert "use_eigenflats" in a.step("prepare").detail
    assert a.next_step == "retrieve"
    assert a.remaining()[0] == "retrieve"


def test_cancel_stops_a_step_and_the_steps_queued_on_it(tmp_path):
    jobs = {"retrieve": JobRecord("900", states={"RUNNING": 40, "PENDING": 60}),
            "integrate": JobRecord("901", states={"PENDING": 100}),
            "focus": JobRecord("902", states={"PENDING": 1})}
    a = assess(_facts(tmp_path, groups=4, counts={"dx": 3}, jobs=jobs))
    assert [s.step for s in workflow.to_cancel(a, "integrate")] == ["integrate", "focus"]
    assert [s.step for s in workflow.to_cancel(a, "prepare")] == [
        "retrieve", "integrate", "focus"]
    assert [s.step for s in workflow.to_cancel(a)] == ["retrieve", "integrate", "focus"]
    commands = []
    lines = workflow.cancel_jobs(workflow.to_cancel(a, "integrate"),
                                 shell=lambda c: commands.append(c) or [])
    assert commands == ["scancel 901 902"]
    assert lines[0] == "cancelled integration (job 901)"
    assert workflow.cancel_jobs([], shell=lambda c: commands.append(c)) == []
    assert len(commands) == 1


def test_a_step_waiting_only_for_background_areas_is_recognised(tmp_path):
    from mobato.config import save_config
    facts = _facts(tmp_path, groups=4)
    incomplete = facts.config.replace(prep=facts.config.prep.replace(
        background=BackgroundAreas(fov_mode="single", y=(10, -10), left_x=(20, 300))))
    a = assess(workflow.dataclasses.replace(facts, config=incomplete))
    assert a.next_step == "retrieve" and "right_x" in a.blocked
    assert workflow.needs_background(a)
    assert not workflow.needs_background(assess(facts))
    # The dialog writes the areas; read back, the step is free.
    facts.config_path.parent.mkdir(parents=True)
    save_config(facts.config, facts.config_path)
    fresh = workflow.with_config(a)
    assert fresh.blocked is None and fresh.next_step == "retrieve"


def test_area_changes_write_rows_per_strip_only_when_asked():
    shared = workflow.area_changes("single", (10, 90), (0, 20), (80, 100))
    assert shared["prep.background.left_y"] is None
    assert shared["prep.background.right_y"] is None
    own = workflow.area_changes("single", (10, 90), (0, 20), (80, 100),
                                left_rows=(30, 90), right_rows=(10, 60))
    assert own["prep.background.left_y"] == [30, 90]
    assert own["prep.background.right_y"] == [10, 60]
    double = workflow.area_changes("double", (10, 90), (0, 20), None, "left",
                                   left_rows=(30, 90))
    assert double["prep.background.y"] == [30, 90]
    with pytest.raises(ValueError, match="left rows"):
        workflow.area_changes("single", (10, 90), (0, 20), (80, 100),
                              left_rows=(50, 50), right_rows=(10, 60))


def test_steps_finished_since_the_last_look_are_announced(tmp_path):
    running = {"integrate": JobRecord("9", {"RUNNING": 10})}
    before = assess(_facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 4},
                           jobs=running))
    assert before.step("integrate").state == "running"
    done = assess(_facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 10},
                         jobs={"integrate": JobRecord("9", {"COMPLETED": 10})}))
    failed = assess(_facts(tmp_path, groups=4, counts={"dx": 10, "Int_q": 4},
                           jobs={"integrate": JobRecord("9", {"FAILED": 10})}))
    assert workflow.step_changes({"s": before}, [done]) == ([("s", "Integration")], [])
    assert workflow.step_changes({"s": before}, [failed]) == ([], [("s", "Integration")])
    # Done before already, or a scan not seen before: nothing to announce.
    assert workflow.step_changes({"s": done}, [done]) == ([], [])
    assert workflow.step_changes({}, [done]) == ([], [])


def test_resuming_a_step_frees_the_claims_of_its_dead_tasks(tmp_path):
    from mobato.execution.taskdb import PROCESSING, TaskDatabase
    from mobato.io import Layout
    facts = _facts(tmp_path, groups=4)
    path = Layout(root=facts.root, scan="s", subdir=facts.subdir).run_dir() \
        / "tasks" / "reconstruct.db"
    database = TaskDatabase(path, range(4))
    database.claim_many(3)
    assert workflow.release_claims(facts, "reconstruct") == 3
    assert database.counts()[PROCESSING] == 0
    assert workflow.release_claims(facts, "integrate") == 0      # no database


# --------------------------------------------------------------------------- #
# attenuation and dark field, on request
# --------------------------------------------------------------------------- #

RETRIEVED = {"dx": 10, "dy": 10, "T": 10}


def test_the_attenuation_waits_for_a_click_and_the_retrieval(tmp_path):
    a = assess(_facts(tmp_path, groups=4))
    assert [v.step for v in a.volumes] == ["reconstruct_attenuation"]
    assert a.volumes[0].state == "todo"
    assert workflow.volume_blocked(a, "attenuation") == "after the retrieval"
    done = assess(_facts(tmp_path, groups=4, counts={**RETRIEVED, "df": 10}))
    assert [v.label for v in done.volumes] == ["Attenuation", "Dark field"]
    assert workflow.volume_blocked(done, "attenuation") is None
    # Not a step: the next one stays the integration.
    assert done.next_step == "integrate"


def test_a_volume_is_reconstructed_into_its_own_directory(tmp_path):
    facts = _facts(tmp_path, groups=4, counts=RETRIEVED)
    save_config(facts.config, facts.config_path)
    scripts = []

    def submit(path, dependency=None):
        scripts.append((Path(path).read_text(), dependency))
        return str(900 + len(scripts))

    submitted = workflow.submit_volume(assess(facts), "attenuation",
                                       ClusterSettings(environment="/env"),
                                       submit=submit)
    assert submitted == [("reconstruct_attenuation", "901")]
    text, dependency = scripts[0]
    assert "--stage reconstruct --signal attenuation" in text
    assert "--array    1-5" in text and dependency is None
    records = workflow.read_job_records(facts.config_path.parent, "s")
    running = workflow.with_states(
        workflow.dataclasses.replace(facts, jobs=records),
        {"901": {"RUNNING": 5}})
    assert assess(running).volumes[0].state == "running"


def test_a_double_fov_volume_stitches_its_channel_first(tmp_path):
    from mobato.config import StitchConfig
    facts = _facts(tmp_path, groups=4, counts=RETRIEVED)
    config = facts.config.replace(stitch=StitchConfig(
        enabled=True, offset_px=100, angle_step_deg=36.0))
    facts = workflow.dataclasses.replace(facts, config=config)
    save_config(config, facts.config_path)
    scripts = []

    def submit(path, dependency=None):
        scripts.append((Path(path).read_text(), dependency))
        return str(900 + len(scripts))

    submitted = workflow.submit_volume(assess(facts), "attenuation",
                                       ClusterSettings(environment="/env"),
                                       submit=submit)
    assert submitted == [("stitch_attenuation", "901"),
                         ("reconstruct_attenuation", "902")]
    assert "--stage stitch --channel T" in scripts[0][0]
    assert scripts[1][1] == "901"
    records = workflow.read_job_records(facts.config_path.parent, "s")
    stitching = workflow.with_states(
        workflow.dataclasses.replace(facts, jobs=records),
        {"901": {"RUNNING": 10}, "902": {"PENDING": 5}})
    a = assess(stitching)
    assert a.volumes[0].state == "running"
    assert a.volumes[0].detail.startswith("stitching T")
    # Cancelling the scan's jobs stops both.
    assert {s.job.job for s in workflow.to_cancel(a)} == {"901", "902"}


def test_a_written_volume_is_done(tmp_path):
    facts = workflow.dataclasses.replace(
        _facts(tmp_path, groups=4, counts={**RETRIEVED, "reco_T": 200}),
        reco_slices=200)
    assert assess(facts).volumes[0].state == "done"


def test_the_axis_search_can_be_rerun_over_another_range(tmp_path):
    a = _assessment(tmp_path, groups=4)
    first = workflow.job_for("focus", a.facts).extra_args
    assert "--low -40 --high 40 --steps 11 --metric entropy --apply" in first
    scripts = []

    def submit(path, dependency=None):
        scripts.append(Path(path).read_text())
        return "321"

    search = workflow.FocusSearch(-10, 25.5, 15, "entropy")
    job = workflow.submit_focus(a, search, ClusterSettings(environment="/env"),
                                submit=submit)
    assert job == "321"
    assert ("mobato focus" in scripts[0] and "--low -10 --high 25.5 --steps 15 "
            "--metric entropy" in scripts[0] and "--apply" in scripts[0])
    assert workflow.last_focus_search(a.facts) == search
    records = workflow.read_job_records(a.facts.config_path.parent, "s")
    running = workflow.with_states(
        workflow.dataclasses.replace(a.facts, jobs=records), {"321": {"RUNNING": 1}})
    with pytest.raises(ValueError, match="still running"):
        workflow.submit_focus(assess(running), search, ClusterSettings(),
                              submit=submit)
    with pytest.raises(ValueError, match="high above low"):
        workflow.submit_focus(a, workflow.FocusSearch(5, 5, 11),
                              ClusterSettings(), submit=submit)


def test_the_axis_window_offers_a_new_search(tmp_path):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication
    from mobato.gui.axis_dialog import AxisPreviewDialog
    global _APP
    _APP = QApplication.instance() or QApplication([])
    dialog = AxisPreviewDialog([], workflow.FocusSummary(), 0.0, title="t",
                               search=workflow.FOCUS_SEARCH["single"])
    assert (dialog.low.value(), dialog.high.value(), dialog.steps.value(),
            dialog.metric.currentText()) == (-40, 40, 11, "entropy")
    dialog.metric.setCurrentText("gradient")
    dialog.low.setValue(-5)
    dialog._again()
    assert dialog.rerun == workflow.FocusSearch(-5, 40, 11, "gradient")
    running = AxisPreviewDialog([], workflow.FocusSummary(), 0.0, title="t",
                                running=True)
    assert not running.search_again.isEnabled()


_APP = None


def test_the_axis_slices_zoom_and_keep_it_between_candidates(tmp_path):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import tifffile
    from qtpy.QtWidgets import QApplication
    from mobato.gui.axis_dialog import AxisPreviewDialog
    global _APP
    _APP = QApplication.instance() or QApplication([])
    previews = []
    for value in (-4.0, 0.0, 4.0):
        path = tmp_path / f"axis_shift_{value:+.2f}.tif"
        tifffile.imwrite(path, np.random.rand(64, 64).astype(np.float32))
        previews.append((value, path))
    dialog = AxisPreviewDialog(previews, workflow.FocusSummary(), 0.0, title="t")
    dialog.resize(900, 700)
    dialog.show()
    _APP.processEvents()
    panel = dialog.image
    panel.zoom_at(panel.view.width() / 2, panel.view.height() / 2, 4.0)
    assert panel.zoom == 4.0
    dialog.list.setCurrentRow(2)
    assert panel.zoom == 4.0 and panel.title.text().startswith("shift +4.00 px")
    dialog.close()


def test_resetting_a_step_deletes_its_output_and_forgets_its_jobs(tmp_path):
    facts = _facts(tmp_path, groups=4)
    save_config(facts.config, facts.config_path)
    layout = Layout(root=facts.root, scan="s", subdir=facts.subdir)
    for channel in ("dx", "Int_q", "reco", "reco_b2", "reco_T"):
        directory = layout.channel_dir(channel)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "x_0000.tif").write_bytes(b"0" * 10)
    run = layout.run_dir()
    (run / "tasks").mkdir(parents=True, exist_ok=True)
    for name in ("reconstruct.db", "reconstruct.db-wal", "reconstruct-reco_b2.db",
                 "reconstruct-reco_T.db", "integrate.db"):
        (run / "tasks" / name).write_text("")
    (run / "provenance").mkdir(exist_ok=True)
    for name in ("reconstruct-abc123.json", "reconstruct-reco_T-def456.json",
                 "integrate-0a1b.json"):
        (run / "provenance" / name).write_text("{}")
    workflow.record_job(facts.config_path.parent, "reconstruct", "41")
    workflow.record_job(facts.config_path.parent, "integrate", "40")
    a = assess(facts)

    assert {t.path.name for t in workflow.step_targets(facts, "reconstruct")} \
        == {"reco", "reco_b2"}
    assert workflow.later_steps(a, "integrate") == [
        "reconstruct", "reconstruct_attenuation"]

    commands = []
    done = workflow.reset_step(a, ["reconstruct"], shell=commands.append)
    assert not layout.channel_dir("reco").exists()
    assert not layout.channel_dir("reco_b2").exists()
    # The other volumes and steps stay.
    assert layout.channel_dir("reco_T").exists()
    assert layout.channel_dir("Int_q").exists()
    assert sorted(p.name for p in (run / "tasks").iterdir()) == [
        "integrate.db", "reconstruct-reco_T.db"]
    assert sorted(p.name for p in (run / "provenance").iterdir()) == [
        "integrate-0a1b.json", "reconstruct-reco_T-def456.json"]
    records = workflow.read_job_records(facts.config_path.parent, "s")
    assert "reconstruct" not in records and "integrate" in records
    assert commands == [] and any("forgot" in line for line in done)


def test_resetting_the_axis_search_sets_the_shift_back(tmp_path):
    from mobato.config import load_config
    facts = _facts(tmp_path, groups=4, axis_shift_px=12.5)
    save_config(facts.config, facts.config_path)
    previews = Layout(root=facts.root, scan="s", subdir=facts.subdir
                      ).run_dir() / "sweep_axis_shift"
    previews.mkdir(parents=True)
    workflow.record_job(facts.config_path.parent, "focus", "50")
    running = workflow.with_states(
        workflow.dataclasses.replace(
            facts, jobs=workflow.read_job_records(facts.config_path.parent, "s")),
        {"50": {"RUNNING": 1}})
    commands = []
    workflow.reset_step(assess(running), ["focus"], shell=commands.append)
    assert commands == ["scancel 50"]
    assert not previews.exists()
    assert load_config(facts.config_path).recon.axis_shift_px == 0.0


# --------------------------------------------------------------------------- #
# filtered attenuations
# --------------------------------------------------------------------------- #

def test_a_filter_is_a_run_of_its_own_with_its_own_jobs(tmp_path):
    facts = _facts(tmp_path, groups=4, counts={**RETRIEVED, "attenuation": 10})
    save_config(facts.config, facts.config_path)
    variant = workflow.create_filter(facts, 43.2, stain="Ag", bulk="water")
    assert variant.name == "tie_Ag-water_db43p2"
    assert variant.config.paganin.source == "umpa_w3"
    assert variant.config.results_subdir == variant.name
    assert variant.config_path.parent.name == variant.name
    found = workflow.read_filters(facts.root, "s", 10)
    assert [v.name for v in found] == [variant.name]
    facts = workflow.dataclasses.replace(facts, filters=found)
    a = assess(facts)
    rows = [v for v in a.volumes if v.step.startswith("filter:")]
    assert [(r.state, r.label) for r in rows] == [
        ("todo", "Ag in water, δ/β 43.2")]

    scripts = []

    def submit(path, dependency=None):
        scripts.append((Path(path).read_text(), dependency))
        return str(700 + len(scripts))

    submitted = workflow.submit_filter(a, variant.name,
                                       ClusterSettings(environment="/env"),
                                       submit=submit)
    # Single FOV: filter, then reconstruct, waiting for it.
    assert [k for k, _ in submitted] == [
        f"filter:{variant.name}:paganin", f"filter:{variant.name}:reconstruct"]
    assert "--stage paganin" in scripts[0][0]
    assert str(variant.config_path) in scripts[0][0]
    assert "--stage reconstruct --signal attenuation" in scripts[1][0]
    assert scripts[1][1] == "701"
    records = workflow.read_job_records(facts.config_path.parent, "s")
    running = workflow.with_states(
        workflow.dataclasses.replace(facts, jobs=records), {"701": {"RUNNING": 10}})
    a = assess(running)
    row = next(v for v in a.volumes if v.step.startswith("filter:"))
    assert row.state == "running" and row.detail.startswith("filtering")
    # The reconstruction, just submitted, counts as queued: both stop.
    assert {s.job.job for s in workflow.to_cancel(a)} == {"701", "702"}

    commands = []
    workflow.remove_filter(a, row.step, shell=commands.append)
    assert commands == ["scancel 701 702"]
    assert not variant.config_path.parent.exists()
    assert workflow.read_filters(facts.root, "s") == ()


def test_the_paganin_sweep_job(tmp_path):
    job = workflow.paganin_sweep_job([62.5, 250], row=1000)
    assert job.gpu and job.command == "paganin-sweep"
    assert job.extra_args == "--values 62.5 250 --binning 4 --row 1000"


def test_scan_angles_are_read_when_the_scan_was_not_opened(tmp_path,
                                                            monkeypatch):
    calls = []

    def fake_read(loader, raw, scan, options=None):
        calls.append((loader, raw, scan))
        return dataclasses.replace(GEOMETRY, angles=(0.0, 180.0, 360.0))

    monkeypatch.setattr(workflow, "read_geometry", fake_read)
    unopened = _facts(tmp_path, geometry=ScanGeometry())
    assert workflow.scan_angles(unopened) == (0.0, 180.0, 360.0)
    assert calls == [("desy_dpc", workflow.raw_dir(tmp_path), "s")]

    calls.clear()
    opened = _facts(tmp_path, geometry=dataclasses.replace(
        GEOMETRY, angles=(1.0, 2.0)))
    assert workflow.scan_angles(opened) == (1.0, 2.0)
    assert calls == []


# --------------------------------------------------------------------------- #
# steps in the user's own allocation
# --------------------------------------------------------------------------- #

def test_parse_sacct_keeps_numbered_steps_apart():
    lines = ["300|RUNNING", "300.extern|RUNNING", "300.batch|RUNNING",
             "300.4|COMPLETED"]
    assert workflow.parse_sacct(lines) == {
        "300": {"RUNNING": 3}, "300.4": {"COMPLETED": 1}}


def test_query_states_asks_for_steps_without_x():
    calls = []

    def shell(command):
        calls.append(command)
        return ["300.4|RUNNING"] if "300.4" in command else ["5|PENDING"]

    states = workflow.query_states(["5", "300.4"], shell=shell)
    assert states == {"5": {"PENDING": 1}, "300.4": {"RUNNING": 1}}
    assert "-X" in calls[0] and "-j 5 " in calls[0]
    assert "-X" not in calls[1] and "-j 300.4 " in calls[1]


def test_own_gpu_allocations_are_interactive_jobs_on_gpu_nodes():
    answers = {
        "squeue": ["41|gpu1|1-02:00:00|1", "42|cpu1|3:00:00|1",
                   "43_1|gpu2|1:00:00|1", "44|gpu3|1:00:00|1",
                   "45|gpu4,gpu5|1:00:00|2"],
        "job -o 41": ["JobId=41 BatchFlag=0 Partition=hzg"],
        "job -o 42": ["JobId=42 BatchFlag=0"],
        "job -o 44": ["JobId=44 BatchFlag=1"],
        "node -o gpu1": ["NodeName=gpu1 AvailableFeatures=EPYC,GPU,GPUx4 x=1"],
        "node -o cpu1": ["NodeName=cpu1 AvailableFeatures=EPYC,512G x=1"],
    }

    def shell(command):
        for key, value in answers.items():
            if key in command:
                return value
        raise AssertionError(command)

    found = workflow.own_gpu_allocations(shell=shell)
    assert found == [workflow.Allocation("41", "gpu1", "1-02:00:00")]
    assert "job 41 on gpu1" in found[0].describe()


def test_own_gpu_allocations_without_slurm_is_empty():
    def shell(command):
        raise RuntimeError("squeue: command not found")
    assert workflow.own_gpu_allocations(shell=shell) == []


def test_start_in_allocation_returns_the_new_step(tmp_path):
    steps = [["300", "300.extern", "300.0"],
             ["300", "300.extern", "300.0"],
             ["300", "300.extern", "300.0", "300.1"]]
    launched = []

    def shell(command):
        assert command.startswith("sacct -j 300 ")
        return steps.pop(0) if len(steps) > 1 else steps[0]

    job = workflow.start_in_allocation(
        tmp_path / "run.sh", "300", name="stitch_offset-s",
        log_dir=tmp_path / "logs", shell=shell, launch=launched.append,
        poll_s=0)
    assert job == "300.1"
    command = launched[0]
    assert command[:3] == ["srun", "--jobid=300", "--overlap"]
    assert command[-2:] == ["bash", str(tmp_path / "run.sh")]
    assert f"--output={tmp_path / 'logs'}/stitch_offset-s-%J_1.out" in command
    assert f"--chdir={tmp_path}" in command
    assert (tmp_path / "logs").is_dir()


def test_start_in_allocation_gives_up_without_a_step(tmp_path):
    with pytest.raises(RuntimeError, match="no step started"):
        workflow.start_in_allocation(
            tmp_path / "run.sh", "300", name="n", log_dir=tmp_path,
            shell=lambda command: ["300", "300.0"], launch=lambda c: None,
            timeout_s=0, poll_s=0)


def test_stitch_search_in_an_allocation_is_started_not_queued(tmp_path):
    facts = _facts(tmp_path)
    save_config(facts.config, facts.config_path)
    started = []

    def start(path, allocation, *, name, log_dir):
        started.append((allocation, name))
        return f"{allocation}.3"

    def submit(path):
        raise AssertionError("queued")

    job = workflow.submit_stitch_search(
        facts, workflow.stitch_search_job(), ClusterSettings(),
        allocation="300", submit=submit, start=start)
    assert job == "300.3"
    assert started == [("300", "stitch_offset-s")]
    records = workflow.read_job_records(facts.config_path.parent, "s")
    assert records[workflow.STITCH_SEARCH].job == "300.3"
