"""Building and submitting sbatch scripts."""

from __future__ import annotations

import dataclasses

import pytest

from mobato.execution import slurm
from mobato.execution.slurm import SlurmResources, build_script, submit, write_script


@pytest.fixture
def resources(tmp_path) -> SlurmResources:
    return SlurmResources(job_name="tumour", array="1-8", log_dir=tmp_path / "logs",
                          environment="/asap3/.../phase_2024/")


def test_script_carries_the_resource_requests(resources):
    script = build_script("scan.yaml", resources)
    assert "#SBATCH --job-name tumour" in script
    assert "#SBATCH --array    1-8" in script
    assert "#SBATCH --partition allcpu" in script


def test_each_array_task_gets_its_own_log(resources):
    # A shared log file has every task writing to it, which makes a failure
    # impossible to attribute.
    script = build_script("scan.yaml", resources)
    assert "%A_%a" in script


def _commands(script: str) -> list[str]:
    """The script's actual commands, without comments or #SBATCH directives.

    Ordering assertions have to look at these rather than at offsets into the
    raw text: the comments explain the very things being asserted, so they
    contain the same words and a substring search finds the explanation
    instead of the command.
    """
    lines = [line.strip() for line in script.splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def test_the_display_nodes_graphics_shim_is_dropped(resources):
    """A job submitted from a DESY display node inherits VirtualGL's
    LD_PRELOAD. The libraries are absent on a compute node, so every command
    warns on stderr, and the mamba modulefile's Tcl `exec` reads any stderr as
    failure - which under `set -e` kills every array task before mobato
    runs at all."""
    commands = _commands(build_script("scan.yaml", resources))
    module_load = next(i for i, line in enumerate(commands)
                       if line.startswith("module load"))
    assert commands.index("unset LD_PRELOAD") < module_load


def test_the_environment_is_not_undercut_from_outside(resources):
    """PYTHONPATH and ~/.local both sit ahead of, or alongside, the activated
    environment's packages - which is how a job ends up importing an old
    editable install instead of what was deliberately installed for it."""
    commands = _commands(build_script("scan.yaml", resources))
    assert "unset PYTHONPATH" in commands
    assert "export PYTHONNOUSERSITE=1" in commands


def test_script_runs_the_same_command_a_person_would(resources):
    script = build_script("scan.yaml", resources)
    assert "mobato run scan.yaml --stage all" in script


def test_stage_is_passed_through(resources):
    assert "--stage integrate" in build_script("s.yaml", resources, stage="integrate")


def test_paths_with_spaces_are_quoted(resources):
    script = build_script("/beam time/scan.yaml", resources)
    assert "'/beam time/scan.yaml'" in script


def test_environment_is_activated_when_given(resources):
    assert "mamba activate" in build_script("s.yaml", resources)


def test_no_activation_without_an_environment(tmp_path):
    bare = SlurmResources(log_dir=tmp_path)
    assert "mamba activate" not in build_script("s.yaml", bare)


def test_extra_environment_variables_are_exported(resources):
    script = build_script("s.yaml", resources,
                          environment_variables={"MOBATO_LOADER_PATH": "/my/loaders"})
    assert "export MOBATO_LOADER_PATH=/my/loaders" in script


def test_script_fails_fast_on_error(resources):
    # Without this a failed activation still runs mobato, against the wrong
    # environment, and the job "succeeds".
    assert "set -euo pipefail" in build_script("s.yaml", resources)


def test_default_log_dir_is_under_home():
    assert SlurmResources().resolved_log_dir().name == "slurm_logs"


def test_write_script_is_executable(tmp_path, resources):
    path = write_script(build_script("s.yaml", resources), tmp_path)
    assert path.exists() and path.stat().st_mode & 0o111


def test_submit_returns_the_job_id(tmp_path, resources, monkeypatch):
    path = write_script(build_script("s.yaml", resources), tmp_path)
    monkeypatch.setattr(slurm, "_shell",
                        lambda cmd: ["Submitted batch job 12345"])
    assert submit(path) == "12345"


def test_submit_creates_the_log_directory(tmp_path, resources, monkeypatch):
    # sbatch does not create it, and a missing log directory makes the job
    # fail with no log at all.
    path = write_script(build_script("s.yaml", resources), tmp_path)
    monkeypatch.setattr(slurm, "_shell", lambda cmd: ["Submitted batch job 1"])
    submit(path)
    assert resources.resolved_log_dir().is_dir()


def test_submit_passes_a_dependency(tmp_path, resources, monkeypatch):
    seen = {}
    path = write_script(build_script("s.yaml", resources), tmp_path)

    def fake(cmd):
        seen["cmd"] = cmd
        return ["Submitted batch job 7"]

    monkeypatch.setattr(slurm, "_shell", fake)
    submit(path, dependency="6")
    assert "--dependency=afterok:6" in seen["cmd"]


def test_submit_reports_unparseable_output(tmp_path, resources, monkeypatch):
    path = write_script(build_script("s.yaml", resources), tmp_path)
    monkeypatch.setattr(slurm, "_shell", lambda cmd: ["sbatch: error: nope"])
    with pytest.raises(RuntimeError, match="returned no job id"):
        submit(path)


def test_a_dependency_expression_is_not_prefixed_again(tmp_path, resources,
                                                       monkeypatch):
    """"afterok:6" and "6" are both natural things to pass. Prefixing the
    first gives --dependency=afterok:afterok:6, which sbatch rejects with a
    message about dependencies rather than about syntax - so it reads as the
    job having gone wrong rather than the command."""
    seen = {}
    path = write_script(build_script("s.yaml", resources), tmp_path)

    def fake(cmd):
        seen["cmd"] = cmd
        return ["Submitted batch job 7"]

    monkeypatch.setattr(slurm, "_shell", fake)
    submit(path, dependency="afterok:6")
    assert "--dependency=afterok:6" in seen["cmd"]
    assert "afterok:afterok" not in seen["cmd"]


def test_another_dependency_kind_survives(tmp_path, resources, monkeypatch):
    seen = {}
    path = write_script(build_script("s.yaml", resources), tmp_path)
    monkeypatch.setattr(slurm, "_shell",
                        lambda cmd: (seen.__setitem__("cmd", cmd),
                                     ["Submitted batch job 7"])[1])
    submit(path, dependency="afterany:6")
    assert "--dependency=afterany:6" in seen["cmd"]


def test_a_refused_dependency_says_what_to_check(tmp_path, resources, monkeypatch):
    import pytest

    path = write_script(build_script("s.yaml", resources), tmp_path)
    monkeypatch.setattr(slurm, "_shell", lambda cmd: [
        "sbatch: error: Batch job submission failed: Job dependency problem"])

    with pytest.raises(RuntimeError, match="sacct -j 6"):
        submit(path, dependency="6")


def test_a_gpu_can_be_asked_for(resources):
    """Reconstruction is GPU-only, and a script that cannot request one means
    the only way to reconstruct is by hand."""
    script = build_script("scan.yaml", dataclasses.replace(resources, gpus=1))
    # --gres rather than --gpus: the latter needs SLURM 19.05 and older
    # schedulers refuse it outright.
    assert "#SBATCH --gres      gpu:1" in script

    assert "--gres" not in build_script("scan.yaml", resources)


def test_a_site_specific_gres_is_passed_through(resources):
    """`sinfo` may say gpu:a100:1, which a plain count cannot express."""
    script = build_script("scan.yaml",
                          dataclasses.replace(resources, gres="gpu:a100:1"))
    assert "#SBATCH --gres      gpu:a100:1" in script


def test_a_refused_gres_says_where_to_look(tmp_path, resources, monkeypatch):
    import pytest

    path = write_script(
        build_script("s.yaml", dataclasses.replace(resources, gpus=1)), tmp_path)
    monkeypatch.setattr(slurm, "_shell", lambda cmd: [
        "sbatch: error: Invalid generic resource (gres) specification"])

    with pytest.raises(RuntimeError, match="sinfo"):
        submit(path)


def test_another_command_can_be_submitted(resources):
    """`mobato focus` has to run where there is a GPU too, and writing an
    sbatch script by hand to do it is the thing this exists to avoid."""
    script = build_script("scan.yaml", resources, command="focus",
                          extra_args="--rows 600:604 --apply")
    assert "mobato focus scan.yaml --rows 600:604 --apply" in script
    assert "--stage" not in script.split("mobato focus")[1]


def test_run_is_still_the_default_command(resources):
    assert "mobato run scan.yaml --stage all" in build_script("scan.yaml", resources)


# --------------------------------------------------------------------------- #
# is it done
# --------------------------------------------------------------------------- #

def test_states_counts_an_arrays_tasks(monkeypatch):
    """An array job is many tasks under one id, so a single state would be a
    lie about most of them."""
    monkeypatch.setattr(slurm, "_shell", lambda cmd: [
        "COMPLETED", "COMPLETED", "RUNNING", "PENDING"])

    assert slurm.states(42) == {"COMPLETED": 2, "RUNNING": 1, "PENDING": 1}


def test_a_job_with_anything_left_is_not_finished(monkeypatch):
    monkeypatch.setattr(slurm, "_shell", lambda cmd: ["COMPLETED", "RUNNING"])
    assert slurm.finished(42) is False


def test_a_job_whose_tasks_have_all_stopped_is_finished(monkeypatch):
    """Including the ones that stopped badly - 'finished' is not 'worked'."""
    monkeypatch.setattr(slurm, "_shell", lambda cmd: ["COMPLETED", "FAILED"])
    assert slurm.finished(42) is True


def test_a_cancelled_task_carries_a_comment(monkeypatch):
    monkeypatch.setattr(slurm, "_shell", lambda cmd: ["CANCELLED by 1234"])
    assert slurm.states(42) == {"CANCELLED": 1}
    assert slurm.finished(42) is True


def test_a_job_sacct_has_never_heard_of(monkeypatch):
    monkeypatch.setattr(slurm, "_shell", lambda cmd: [])
    assert slurm.finished(42) is False
    assert "no record" in slurm.describe(42)


def test_describe_says_what_is_where(monkeypatch):
    monkeypatch.setattr(slurm, "_shell", lambda cmd: [
        "COMPLETED", "COMPLETED", "RUNNING"])
    assert slurm.describe(42) == "42: 2 completed, 1 running"


def test_jobs_may_be_requeued_after_preemption(tmp_path, resources):
    script = build_script(tmp_path / "run.yaml", resources)
    assert "#SBATCH --requeue" in script
