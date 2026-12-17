"""What produced a results directory, and noticing when two things did."""

from __future__ import annotations

import json

import pytest

from mobato import provenance
from mobato.config import (
    ExecutionConfig,
    RetrievalConfig,
    RunConfig,
    ScanConfig,
)


def _config(**retrieval) -> RunConfig:
    return RunConfig(
        scan=ScanConfig(loader="desy_dpc", path="/beamtime/raw", name="scan_a"),
        retrieval=RetrievalConfig(**retrieval))


class Geometry:
    energy_ev = 37500.0
    pixel_size_m = 1.35e-6
    propagation_distance_m = 0.7
    max_angle_deg = 180.0
    source = "nexus:p05p07-current"


class Report:
    attempted, succeeded, skipped, duration_s = 10, 8, 2, 12.34
    failed = [(3, "boom")]


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #

def test_a_record_is_written_beside_the_output(tmp_path):
    path = provenance.record(tmp_path, "retrieve", _config())
    assert path is not None and path.exists()
    assert path.parent.name == "provenance"


def test_the_record_holds_the_whole_config(tmp_path):
    provenance.record(tmp_path, "retrieve",
                      _config(backend="mist_evolving", params={"gamma": 2335}))
    entry = provenance.read(tmp_path)[0]
    assert entry["config"]["retrieval"]["backend"] == "mist_evolving"
    assert entry["config"]["retrieval"]["params"]["gamma"] == 2335
    assert entry["config"]["scan"]["name"] == "scan_a"


def test_the_geometry_actually_used_is_recorded(tmp_path):
    """The config may leave a field for the scan's metadata to supply.

    Recording only the config would then not say what the run computed with.
    """
    provenance.record(tmp_path, "retrieve", _config(), geometry=Geometry)
    geometry = provenance.read(tmp_path)[0]["geometry"]
    assert geometry["energy_ev"] == 37500.0
    assert geometry["source"] == "nexus:p05p07-current"


def test_the_software_version_is_recorded(tmp_path):
    provenance.record(tmp_path, "retrieve", _config())
    versions = provenance.read(tmp_path)[0]["mobato"]
    assert versions["version"]
    assert versions["python"]


def test_the_environment_is_recorded(tmp_path):
    provenance.record(tmp_path, "retrieve", _config())
    environment = provenance.read(tmp_path)[0]["environment"]
    assert environment["host"] and environment["user"]


def test_slurm_identifiers_are_recorded_when_present(tmp_path, monkeypatch):
    # What ties a record back to a cluster log after the fact.
    monkeypatch.setenv("SLURM_JOB_ID", "4711")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "17")
    provenance.record(tmp_path, "retrieve", _config())
    environment = provenance.read(tmp_path)[0]["environment"]
    assert environment["slurm_job_id"] == "4711"
    assert environment["slurm_array_task_id"] == "17"


def test_the_record_is_valid_json(tmp_path):
    path = provenance.record(tmp_path, "retrieve", _config())
    json.loads(path.read_text())


def test_paths_survive_serialisation(tmp_path):
    # ScanConfig.path is a Path; json would refuse it untouched.
    provenance.record(tmp_path, "retrieve", _config())
    assert provenance.read(tmp_path)[0]["config"]["scan"]["path"] \
        == "/beamtime/raw"


# --------------------------------------------------------------------------- #
# one record per configuration
# --------------------------------------------------------------------------- #

def test_rerunning_the_same_config_leaves_one_record(tmp_path):
    for _ in range(3):
        provenance.record(tmp_path, "retrieve", _config())
    assert len(provenance.read(tmp_path)) == 1


def test_a_different_config_adds_a_second_record(tmp_path):
    """Two records in a directory means two configurations wrote into it."""
    provenance.record(tmp_path, "retrieve", _config(params={"gamma": 1500}))
    provenance.record(tmp_path, "retrieve", _config(params={"gamma": 2335}))
    assert len(provenance.read(tmp_path)) == 2


def test_each_stage_keeps_its_own_record(tmp_path):
    provenance.record(tmp_path, "retrieve", _config())
    provenance.record(tmp_path, "integrate", _config())
    assert {entry["stage"] for entry in provenance.read(tmp_path)} == {
        "retrieve", "integrate"}


def test_the_hash_ignores_the_order_sections_were_built(tmp_path):
    first = _config(backend="umpa", window=3)
    second = RunConfig(retrieval=RetrievalConfig(window=3, backend="umpa"),
                       scan=ScanConfig(loader="desy_dpc", path="/beamtime/raw",
                                       name="scan_a"))
    assert provenance.config_hash(first) == provenance.config_hash(second)


# --------------------------------------------------------------------------- #
# the invocation log
# --------------------------------------------------------------------------- #

def test_every_invocation_is_logged(tmp_path):
    for _ in range(3):
        provenance.record(tmp_path, "retrieve", _config(), report=Report)
    assert len(provenance.read_runs(tmp_path)) == 3


def test_the_log_records_what_the_stage_did(tmp_path):
    provenance.record(tmp_path, "retrieve", _config(), report=Report)
    entry = provenance.read_runs(tmp_path)[-1]
    assert entry["succeeded"] == 8 and entry["skipped"] == 2
    assert entry["failed"] == 1
    assert entry["duration_s"] == 12.3


def test_a_malformed_line_does_not_lose_the_log(tmp_path):
    """A concurrent append on a network filesystem can interleave."""
    provenance.record(tmp_path, "retrieve", _config(), report=Report)
    log = tmp_path / provenance.PROVENANCE_DIR / provenance.RUN_LOG
    with open(log, "a") as handle:
        handle.write('{"stage": "retrie\n')
    provenance.record(tmp_path, "retrieve", _config(), report=Report)
    assert len(provenance.read_runs(tmp_path)) == 2


def test_reading_an_empty_directory_is_not_an_error(tmp_path):
    assert provenance.read(tmp_path) == []
    assert provenance.read_runs(tmp_path) == []


# --------------------------------------------------------------------------- #
# noticing a mixed directory
# --------------------------------------------------------------------------- #

def test_a_fresh_directory_has_no_conflict(tmp_path):
    assert provenance.conflicts(tmp_path, "retrieve", _config()) == {}


def test_rerunning_the_same_config_is_no_conflict(tmp_path):
    provenance.record(tmp_path, "retrieve", _config())
    assert provenance.conflicts(tmp_path, "retrieve", _config()) == {}


def test_a_changed_parameter_is_a_conflict(tmp_path):
    """The case that motivates all of this.

    The resume check reads filenames, so output made with one gamma looks
    complete to a run using another, which then writes nothing at all.
    """
    provenance.record(tmp_path, "retrieve", _config(params={"gamma": 1500}))
    changed = provenance.conflicts(tmp_path, "retrieve",
                                   _config(params={"gamma": 2335}))
    assert changed["retrieval.params.gamma"][:2] == [2335, 1500]


def test_a_different_executor_is_not_a_conflict(tmp_path):
    """Differences in `execution` settings are not reported as conflicts."""
    provenance.record(tmp_path, "retrieve", _config())
    other = _config().replace(execution=ExecutionConfig(executor="process",
                                                        workers=8))
    assert provenance.conflicts(tmp_path, "retrieve", other) == {}


def test_another_stages_record_is_not_a_conflict(tmp_path):
    provenance.record(tmp_path, "integrate", _config(params={"gamma": 1500}))
    assert provenance.conflicts(tmp_path, "retrieve",
                                _config(params={"gamma": 2335})) == {}


def test_differences_reports_every_changed_field():
    records = [{"config": {"retrieval": {"backend": "umpa", "window": 3}}},
               {"config": {"retrieval": {"backend": "umpa", "window": 5}}}]
    assert provenance.differences(records) == {"retrieval.window": [3, 5]}


def test_differences_of_a_single_record_is_empty():
    assert provenance.differences([{"config": {"a": 1}}]) == {}


# --------------------------------------------------------------------------- #
# it must never break a run
# --------------------------------------------------------------------------- #

def test_a_failure_to_record_does_not_raise(tmp_path, caplog):
    """A finished stage's results must not be lost to a provenance error."""
    unwritable = tmp_path / "file"
    unwritable.write_text("not a directory")
    assert provenance.record(unwritable, "retrieve", _config()) is None
    assert "provenance" in caplog.text


def test_a_conflict_check_on_a_broken_record_is_survivable(tmp_path):
    directory = tmp_path / provenance.PROVENANCE_DIR
    directory.mkdir()
    (directory / "retrieve-deadbeef.json").write_text("{not json")
    assert provenance.conflicts(tmp_path, "retrieve", _config()) == {}


# --------------------------------------------------------------------------- #
# the stages write it
# --------------------------------------------------------------------------- #

def test_a_stage_writes_its_provenance(tmp_path, monkeypatch):
    from mobato.io.layout import Layout
    from mobato.pipeline.retrieve import _record_provenance

    layout = Layout(root=tmp_path, scan="scan_a", subdir="mist_evolving")
    _record_provenance(_config(backend="mist_evolving"), layout, "retrieve",
                       Report)
    assert provenance.read(layout.run_dir())[0]["stage"] == "retrieve"


def test_a_stage_warns_about_a_mixed_directory(tmp_path, caplog):
    import logging

    from mobato.io.layout import Layout
    from mobato.pipeline.retrieve import _check_provenance, _record_provenance

    caplog.set_level(logging.WARNING)
    layout = Layout(root=tmp_path, scan="scan_a", subdir="mist_evolving")
    _record_provenance(_config(params={"gamma": 1500}), layout, "retrieve", None)
    _check_provenance(_config(params={"gamma": 2335}), layout, "retrieve")

    assert "different settings" in caplog.text
    assert "retrieval.subdir" in caplog.text
