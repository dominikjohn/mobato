"""Submitting mobato to a SLURM cluster.

`build_script` writes an sbatch script that activates an environment and runs
a mobato command on a config file. Every task of an array runs the same
command and the tasks divide the work through the shared task database, so a
task that starts late or is requeued takes whatever is left.

From a notebook, commands run through IPython's `getoutput`, so that
`ipyslurm`'s `%slogin` can redirect them to a remote submit node.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import shlex
import subprocess
from pathlib import Path
from typing import Mapping

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class SlurmResources:
    """What to ask the scheduler for."""

    job_name: str = "mobato"
    time: str = "0-05:00:00"
    partition: str = "allcpu"
    nodes: int = 1
    memory: str = "250GB"
    #: Array specification: `1-100` runs 100 tasks, `1-100%10` at most 10 at
    #: a time.
    array: str = "1-20"
    #: GPUs per task, requested as `--gres=gpu:N`. Leave unset where the
    #: cluster defines no GPU gres and GPUs are chosen by partition and
    #: `constraint` instead; `sinfo -o "%P %G"` lists the gres.
    gpus: int | None = None
    #: A gres string verbatim, e.g. "gpu:a100:1". Overrides `gpus`.
    gres: str | None = None
    #: Node features to require, as `--constraint`, e.g. "A100|H100". Where
    #: GPUs are node features, this selects the GPU type.
    constraint: str | None = None
    log_dir: Path | None = None
    modules: str = "maxwell mamba gcc/12.2"
    #: Environment to activate. A mamba/conda prefix or name.
    environment: str | None = None

    def resolved_log_dir(self) -> Path:
        return Path(self.log_dir) if self.log_dir else Path.home() / "slurm_logs"


def build_script(config_path: str | Path, resources: SlurmResources, *,
                 stage: str = "all", command: str = "run",
                 extra_args: str = "",
                 environment_variables: Mapping[str, str] | None = None,
                 command_line: str | None = None) -> str:
    """Assemble an sbatch script that runs a mobato command on `config_path`.

    `command` is the subcommand: "run" for a pipeline stage, or "focus".
    `command_line` replaces the mobato invocation and keeps the environment
    setup.
    """
    log_dir = resources.resolved_log_dir()
    # One log file per array task.
    output = log_dir / "%x-%A_%a.out"

    # `--gres=gpu:N` rather than `--gpus N`, which needs SLURM 19.05 or later.
    requested = resources.gres or (f"gpu:{resources.gpus}" if resources.gpus
                                   else None)
    gpus = f"#SBATCH --gres      {requested}\n" if requested else ""
    if resources.constraint:
        gpus += f"#SBATCH --constraint {resources.constraint}\n"

    exports = "".join(f"export {key}={shlex.quote(str(value))}\n"
                      for key, value in (environment_variables or {}).items())

    activate = ""
    if resources.environment:
        activate = (f". mamba-init\n"
                    f"mamba activate {shlex.quote(resources.environment)}\n")

    quoted = shlex.quote(str(config_path))
    if command_line is not None:
        # The caller supplied the whole command.
        pass
    elif command == "run":
        command_line = f"mobato run {quoted} --stage {stage}"
    else:
        command_line = f"mobato {command} {quoted}"
    if extra_args:
        command_line += f" {extra_args}"

    return f"""#!/bin/bash
#SBATCH --job-name {resources.job_name}
#SBATCH --time     {resources.time}
#SBATCH --nodes    {resources.nodes}
#SBATCH --partition {resources.partition}
#SBATCH --mem      {resources.memory}
#SBATCH --array    {resources.array}
#SBATCH --requeue
{gpus}#SBATCH --output={output}

set -euo pipefail

echo "host              $(hostname)"
echo "SLURM_JOB_ID      ${{SLURM_JOB_ID:-}}"
echo "SLURM_ARRAY_TASK  ${{SLURM_ARRAY_TASK_ID:-}}"

# sbatch exports the submitting environment, so whatever the submitting shell
# was carrying follows the job to the node. Three pieces of it are dropped:
#
#   LD_PRELOAD - a job submitted from a display node can carry VirtualGL's
#     shim. Those libraries do not exist on a compute node, so every command
#     writes an ld.so warning to stderr, and the mamba modulefile's Tcl
#     `exec mkdir` treats any stderr as failure. The `module load` below
#     then fails and `set -e` ends the task before mobato starts.
#   PYTHONPATH - would put another interpreter's site-packages ahead of the
#     environment activated below.
#   user site-packages - ~/.local is on the import path of every Python of
#     that version, and an `easy-install.pth` there injects more directories
#     still. A stale editable install there would be imported in place of
#     the one in the environment.
unset LD_PRELOAD
unset PYTHONPATH
export PYTHONNOUSERSITE=1

source /etc/profile.d/modules.sh
module load {resources.modules}
{activate}{exports}
# Every array task runs the same command. They divide the projections
# between them through the shared task database, so none needs to be told
# which ones to take, and a requeued task picks up what is left. A task
# preempted on a shared partition is therefore requeued (--requeue above)
# rather than lost.
{command_line}
"""


def write_script(script: str, directory: str | Path,
                 name: str = "mobato_submit.sh") -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(script.replace("\r\n", "\n"))
    path.chmod(0o755)
    return path


def _shell(command: str) -> list[str]:
    """Run a shell command, through IPython's `getoutput` in a notebook so
    that `ipyslurm`'s `%slogin` can redirect it to a submit node."""
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except ImportError:
        shell = None

    if shell is not None:
        return list(shell.getoutput(command))

    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"`{command}` failed with status {result.returncode}: "
            f"{result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.splitlines()


def submit(script_path: str | Path, *, dependency: str | None = None) -> str:
    """Submit an sbatch script and return its job id.

    `dependency` is a job id, which waits for it with `afterok`, or a full
    expression such as `afterany:<id>`.
    """
    script_path = Path(script_path)

    # sbatch does not create the log directory, and fails without a log if it
    # is missing.
    match = re.search(r"^#SBATCH --output=(.+)$", script_path.read_text(),
                      re.MULTILINE)
    if match:
        log_dir = Path(match.group(1)).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        logger.info("SLURM logs: %s", log_dir)

    gres_match = re.search(r"^#SBATCH --gres\s+(\S+)$", script_path.read_text(),
                           re.MULTILINE)
    requested_gres = gres_match.group(1) if gres_match else None

    command = "sbatch "
    specification = None
    if dependency:
        # A bare job id or a full dependency expression.
        specification = (str(dependency) if ":" in str(dependency)
                         else f"afterok:{dependency}")
        command += f"--dependency={specification} "
    command += str(script_path)

    lines = _shell(command)
    for line in lines:
        logger.info("%s", line)

    output = "\n".join(lines)
    match = re.search(r"Submitted batch job (\d+)", output)
    if not match:
        if specification and "dependency" in output.lower():
            raise RuntimeError(
                f"sbatch refused --dependency={specification}: {output}\n"
                f"  Either the job it names failed, or it finished and was "
                f"purged from the queue - SLURM will not wait for a job it no "
                f"longer has. `sacct -j {specification.split(':')[-1]}` says "
                f"which. If it completed, submit without a dependency.")
        if requested_gres and "gres" in output.lower():
            raise RuntimeError(
                f"sbatch refused --gres={requested_gres}: {output}\n"
                f"  Either the partition has no GPUs or it names them "
                f"differently. `sinfo -o \"%20P %10G %N\" | grep -v '(null)'` "
                f"lists which partitions offer what; set the partition from "
                f"the first column and, if the spec differs, pass it verbatim "
                f"as SlurmResources(gres=...).")
        raise RuntimeError(f"sbatch returned no job id: {output}")
    return match.group(1)


#: States sacct reports for a task that is over, one way or another.
FINAL_STATES = frozenset({
    "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
    "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED",
})


def states(job_id: str | int) -> dict[str, int]:
    """The number of a job's tasks in each state, from `sacct -X`."""
    lines = _shell(f"sacct -j {job_id} -X -n -P -o State")
    counts: dict[str, int] = {}
    for line in lines:
        # "CANCELLED by 12345" is one state with a comment attached.
        state = line.strip().split()[0] if line.strip() else ""
        if state:
            counts[state] = counts.get(state, 0) + 1
    return counts


def finished(job_id: str | int) -> bool:
    """Whether every task of a job has stopped, successfully or not.

    False while any task is pending or running, and for a job sacct has no
    record of.
    """
    counts = states(job_id)
    return bool(counts) and all(state in FINAL_STATES for state in counts)


def describe(job_id: str | int) -> str:
    """One line saying where a job has got to."""
    counts = states(job_id)
    if not counts:
        return f"{job_id}: no record - too old for sacct, or never submitted"
    summary = ", ".join(f"{count} {state.lower()}"
                        for state, count in sorted(counts.items()))
    return f"{job_id}: {summary}"


def queue(user: str | None = None) -> list[str]:
    """The current queue, as `squeue -u $USER` would show it."""
    if user is None:
        import getpass
        user = getpass.getuser()
    return _shell(f"squeue -u {shlex.quote(user)}")
