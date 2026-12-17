"""A scan's processing steps, where it stands in them, and how to start the
next one. No Qt here, so it can be tested and scripted.

Steps follow the notebooks: config, prepare, retrieve, stitch, integrate,
focus (the axis search), reconstruct. Which apply depends on the scan type:

- single FOV (`single_fov.ipynb`): no stitching.
- double FOV, off-axis 360 degrees (`offaxis_360.ipynb`): stitching, and no
  axis search; the stitch offset places the axis.
- interlaced (`interlaced_time_resolved.ipynb`): no stitching; the axis is
  searched on the first half-turn and each half-turn is reconstructed into
  `<run>/tNNN/`, one array task each.

A step's state is read from the disk first and from SLURM second: output on
disk counts as done whatever the job reported.

Jobs submitted from here are recorded in `processed/<scan>/mobato_jobs.json`.
Jobs from `mobato chain` (`chain_<scan>.json`) are read too; for each step the
newest job id wins.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import logging
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Mapping

from mobato.io.layout import Layout
from mobato.status import discover_scans, last_activity, scan_status

logger = logging.getLogger(__name__)

#: Steps in order.
STEPS = ("config", "prepare", "retrieve", "stitch", "integrate", "focus",
         "reconstruct")

STEP_LABELS = {
    "config": "Config",
    "prepare": "Eigenflats",
    "retrieve": "Retrieval",
    "stitch": "Stitching",
    "integrate": "Integration",
    "focus": "Axis search",
    "reconstruct": "Reconstruction",
    # Jobs of the volumes reconstructed on request; not steps.
    "reconstruct_attenuation": "Attenuation",
    "reconstruct_darkfield": "Dark field",
    "stitch_attenuation": "Stitching T",
    "stitch_darkfield": "Stitching dark field",
}

#: Verb for the button that starts a step.
STEP_ACTIONS = {
    "config": "Create config",
    "prepare": "Prepare eigenflats",
    "retrieve": "Retrieve",
    "stitch": "Stitch",
    "integrate": "Integrate",
    "focus": "Find axis",
    "reconstruct": "Reconstruct",
}

#: Headline once a step is done and nothing later is.
DONE_HEADLINES = {
    "config": "config written",
    "prepare": "eigenflats prepared",
    "retrieve": "retrieved",
    "stitch": "stitched",
    "integrate": "integrated",
    "focus": "axis found",
    "reconstruct": "reconstructed",
}

#: The channels whose files show a step's output.
STEP_CHANNELS = {
    # UMPA writes dx, MIST df or df_pos.
    "retrieve": ("dx", "df", "df_pos"),
    "stitch": ("dx_stitched",),
    "integrate": ("Int_q",),
    "reconstruct": ("reco",),
}

#: Scan types and their labels.
SCAN_TYPES = {
    "single": "Single FOV",
    "double": "Double FOV (off-axis 360°)",
    "interlaced": "Interlaced, time resolved",
}
INTERLACED_LOADER = "desy_interlaced"
#: Rotation, in degrees, from which a stepped scan counts as off-axis 360.
DOUBLE_FOV_MIN_DEG = 270.0
#: Rotation per volume of an interlaced scan; parallel beam.
TURN_DEG = 180.0

#: Minutes without changes after which a scan counts as finished, unless a
#: later scan has been written to since.
SETTLE_MIN = 10.0
#: Per beamtime, under processed/: scans marked finished by hand.
MARKS_NAME = "mobato_gui.json"

CONFIG_NAME = "mobato.yaml"
JOBS_NAME = "mobato_jobs.json"
DEFAULT_SUBDIR = "umpa_w3"

#: SLURM states of a task that has not finished.
ACTIVE_STATES = frozenset({"PENDING", "RUNNING", "REQUEUED", "CONFIGURING",
                           "COMPLETING", "SUSPENDED", "RESIZING",
                           "REQUEUE_HOLD", "REQUEUE_FED", "SIGNALING",
                           "STAGE_OUT", "SUBMITTED"})

#: Seconds after submission during which a job sacct does not know yet
#: counts as submitted rather than lost.
FRESH_S = 15 * 60


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #

def raw_dir(beamtime: Path) -> Path:
    beamtime = Path(beamtime)
    return beamtime / "raw" if (beamtime / "raw").is_dir() else beamtime


def config_path(beamtime: Path, scan: str) -> Path:
    return Path(beamtime) / "processed" / scan / CONFIG_NAME


def is_beamtime(path: Path) -> bool:
    """Whether `path` looks like a beamtime: it holds `raw/`."""
    return (Path(path) / "raw").is_dir()


# --------------------------------------------------------------------------- #
# what is known about a scan
# --------------------------------------------------------------------------- #

@dataclasses.dataclass(frozen=True)
class ScanGeometry:
    """What the loader reports, needed to size the jobs."""

    n_projections: int | None = None
    n_flat_groups: int | None = None
    frame_shape: tuple[int, int] | None = None
    #: Projection angles in degrees, when the metadata records them.
    angles: tuple[float, ...] | None = None
    error: str | None = None

    @property
    def angular_range(self) -> float | None:
        """Degrees the sample turned: the range of the angles, unwrapped so
        that a stage reporting -180..180 or 0..360 modulo counts in full."""
        if not self.angles:
            return None
        import numpy as np
        turned = np.degrees(np.unwrap(np.radians(self.angles)))
        return float(turned.max() - turned.min())


def detect_scan_type(loader: str, geometry: ScanGeometry) -> str:
    """The type a scan without a config most likely is: interlaced by its
    loader, double FOV when it rotates through 360 degrees, else single."""
    if loader == INTERLACED_LOADER:
        return "interlaced"
    span = geometry.angular_range
    if span is not None and span >= DOUBLE_FOV_MIN_DEG:
        return "double"
    return "single"


def config_scan_type(config) -> str:
    """The type a config describes."""
    if config.scan.loader == INTERLACED_LOADER:
        return "interlaced"
    if config.stitch.enabled or config.prep.background.fov_mode == "double":
        return "double"
    return "single"


def time_steps(angles, turn_deg: float = TURN_DEG) -> list[tuple[int, int]]:
    """(first, last) projection index of each full half-turn of an interlaced
    scan. A trailing partial turn is dropped."""
    import numpy as np

    angles = np.asarray(angles, dtype=float)
    if angles.size == 0:
        return []
    turn = np.floor((angles - angles[0]) / turn_deg).astype(int)
    steps = [np.flatnonzero(turn == t) for t in range(turn.max() + 1)]
    steps = [step for step in steps if step.size]
    full = float(np.median([step.size for step in steps]))
    return [(int(step[0]), int(step[-1])) for step in steps
            if step.size >= 0.9 * full]


@dataclasses.dataclass(frozen=True)
class JobRecord:
    """A submitted job and what SLURM says of its tasks."""

    job: str
    #: Tasks per state, from sacct. Empty when sacct has no record yet.
    states: Mapping[str, int] = dataclasses.field(default_factory=dict)
    array: str | None = None
    submitted: str | None = None

    @property
    def active(self) -> bool:
        return any(state in ACTIVE_STATES for state in self.states)

    @property
    def failed(self) -> bool:
        from mobato.execution.slurm import FINAL_STATES
        return (not self.active
                and any(state in FINAL_STATES and state != "COMPLETED"
                        for state in self.states))

    @property
    def completed(self) -> bool:
        return bool(self.states) and set(self.states) == {"COMPLETED"}

    @property
    def failed_tasks(self) -> int:
        """Tasks that ended without completing: failed, preempted, timed
        out, cancelled."""
        from mobato.execution.slurm import FINAL_STATES
        return sum(count for state, count in self.states.items()
                   if state in FINAL_STATES and state != "COMPLETED")

    def describe(self) -> str:
        if not self.states:
            return f"job {self.job}"
        summary = ", ".join(f"{count} {state.lower()}"
                            for state, count in sorted(self.states.items()))
        return f"job {self.job}: {summary}"


@dataclasses.dataclass(frozen=True)
class ScanFacts:
    """Everything the assessment needs, read from disk and SLURM."""

    name: str
    loader: str
    beamtime: Path
    config_path: Path
    config: object | None = None            # RunConfig
    config_error: str | None = None
    geometry: ScanGeometry = ScanGeometry()
    counts: Mapping[str, int] = dataclasses.field(default_factory=dict)
    eigenflat_groups: int = 0
    jobs: Mapping[str, JobRecord] = dataclasses.field(default_factory=dict)
    subdir: str = DEFAULT_SUBDIR
    #: Interlaced: time steps with slices in `<run>/tNNN/reco`.
    time_step_volumes: int = 0
    #: The raw data is still being written.
    acquiring: bool = False
    #: A reset is deleting the scan's output.
    resetting: bool = False
    #: Items written per second by each running step, from file times.
    rates: Mapping[str, float] = dataclasses.field(default_factory=dict)
    #: Slices the reconstruction will write; None until projections exist.
    reco_slices: int | None = None
    #: Paganin-filtered attenuations, each a run of its own.
    filters: tuple = ()
    #: Volumes binned after the fact in the run, from binned_volumes.json.
    binned: Mapping[str, dict] = dataclasses.field(default_factory=dict)

    @property
    def executor(self) -> str:
        return (self.config.execution.executor if self.config is not None
                else "serial")

    @property
    def backend(self) -> str | None:
        """The retrieval backend of the config."""
        return self.config.retrieval.backend if self.config is not None else None

    @property
    def root(self) -> Path:
        """The results root, holding processed/ and scratch_cc/."""
        if self.config is not None:
            return Path(self.config.output.root or self.config.scan.path.parent)
        return Path(self.beamtime)

    @property
    def scan_type(self) -> str:
        if self.config is not None:
            return config_scan_type(self.config)
        return detect_scan_type(self.loader, self.geometry)

    @property
    def type_known(self) -> bool:
        """Whether `scan_type` rests on something: a config, the interlaced
        loader, or the rotation read from the scan. Before the scan is
        opened, `scan_type` falls back to single."""
        return (self.config is not None or self.loader == INTERLACED_LOADER
                or self.geometry.angular_range is not None)

    @property
    def type_mismatch(self) -> str | None:
        """How the config's scan type disagrees with the rotation, if it
        does: e.g. a single FOV config for a scan that turns 360 degrees."""
        if self.config is None or self.loader == INTERLACED_LOADER:
            return None
        span = self.geometry.angular_range
        if span is None:
            return None
        configured = config_scan_type(self.config)
        measured = detect_scan_type(self.loader, self.geometry)
        if configured == measured or "interlaced" in (configured, measured):
            return None
        return (f"config is {SCAN_TYPES[configured]}, "
                f"but the scan turns {span:.0f}°")

    @property
    def time_steps(self) -> list[tuple[int, int]]:
        return time_steps(self.geometry.angles) if self.geometry.angles else []


@dataclasses.dataclass(frozen=True)
class StepState:
    step: str
    #: done, running, failed, partial, todo or skipped.
    state: str
    detail: str = ""
    job: JobRecord | None = None
    #: Output items on disk, and how many there will be when known.
    present: int = 0
    expected: int | None = None

    #: Items written per second, while running.
    rate: float | None = None
    #: The row's name where it is not a step's, e.g. a filtered attenuation.
    title: str = ""

    @property
    def label(self) -> str:
        return self.title or STEP_LABELS[self.step]

    @property
    def remaining_s(self) -> float | None:
        """Seconds left at the current rate."""
        if not self.rate or not self.expected:
            return None
        return max(0, self.expected - self.present) / self.rate

    def speed(self) -> str:
        """e.g. "46/min, 12 min left"; empty without a rate."""
        if not self.rate:
            return ""
        per_minute = self.rate * 60
        text = (f"{per_minute:.0f}/min" if per_minute >= 10
                else f"{per_minute:.1f}/min")
        tasks = (self.job.states.get("RUNNING", 0)
                 if self.job is not None else 0)
        if tasks:
            text += (f", one per {tasks / self.rate:.1f} s in each of "
                     f"{tasks} task(s)")
        return text

    def eta(self, now: dt.datetime | None = None) -> str:
        """e.g. "44 min left, done ≈ 15:59", the time local to this
        computer; empty without a rate."""
        left = self.remaining_s
        if left is None:
            return ""
        return (f"{format_duration(left)} left, done ≈ "
                f"{finish_time(left, now)}")

    @property
    def fraction(self) -> float | None:
        """Output written, 0 to 1; None where the total is unknown."""
        if self.state == "done":
            return 1.0
        if not self.expected:
            return None
        return min(1.0, self.present / self.expected)


@dataclasses.dataclass(frozen=True)
class ScanAssessment:
    """Where a scan stands, and what to do next."""

    facts: ScanFacts
    steps: tuple[StepState, ...]
    headline: str
    #: raw, config, progress, done, running, acquiring, failed, invalid or
    #: unreadable; the colour.
    tone: str
    next_step: str | None = None
    #: Job the next step waits for, `afterok`.
    after: str | None = None
    #: Why the next step cannot be submitted yet, e.g. a config field unset.
    blocked: str | None = None

    @property
    def name(self) -> str:
        return self.facts.name

    @property
    def volumes(self) -> tuple[StepState, ...]:
        """The reconstructions on request besides the phase's, the filtered
        attenuations last."""
        return (volume_states(self.facts) + filter_states(self.facts)
                + binned_states(self.facts))

    def step(self, name: str) -> StepState:
        return next(state for state in self.steps if state.step == name)

    @property
    def next_label(self) -> str | None:
        if self.next_step is None:
            return None
        state = self.step(self.next_step).state
        action = STEP_ACTIONS[self.next_step]
        if state == "failed":
            return f"Resubmit: {action.lower()}"
        if state == "partial":
            return f"Resume: {action.lower()}"
        if self.after:
            return f"Queue: {action.lower()}"
        return action

    @property
    def waits_for(self) -> StepState | None:
        """The running step the next one is queued behind."""
        if self.after is None:
            return None
        return next((s for s in self.steps
                     if s.job is not None and s.job.job == self.after), None)

    @property
    def current(self) -> StepState | None:
        """The step in hand: the first running, else failed or partial."""
        for states in (("running",), ("failed", "partial")):
            for state in self.steps:
                if state.state in states:
                    return state
        return None

    @property
    def resubmittable(self) -> StepState | None:
        """A running step some of whose tasks ended without completing, e.g.
        preempted: new tasks can take over their projections now."""
        for state in self.steps:
            if (state.state == "running" and state.job is not None
                    and state.job.failed_tasks and state.step != "config"):
                return state
        return None

    @property
    def unresolved_failures(self) -> list[StepState]:
        """Steps not yet done whose current job has tasks that ended without
        completing. A step done since, e.g. after a resubmission, is left
        out: its output is complete."""
        return [state for state in self.steps
                if state.job is not None and state.state != "done"
                and (state.job.failed_tasks or state.job.failed)]

    def queued_after(self, step: str) -> list[StepState]:
        """Later steps with jobs still pending or running."""
        start = STEPS.index(step) + 1
        return [state for state in self.steps[start:]
                if state.job is not None and state.job.active]

    def remaining(self) -> list[str]:
        """The next step and every one after it still to do, up to the first
        whose config fields are unset."""
        if self.next_step is None or self.blocked:
            return []
        start = STEPS.index(self.next_step)
        steps = []
        for state in self.steps[start:]:
            if state.state not in ("todo", "partial", "failed"):
                continue
            if steps and missing_fields(self.facts.config, state.step):
                break
            steps.append(state.step)
        return steps

    @property
    def progress(self) -> float:
        """Fraction of the non-skipped steps done."""
        counted = [s for s in self.steps if s.state != "skipped"]
        if not counted:
            return 0.0
        return sum(s.state == "done" for s in counted) / len(counted)


# --------------------------------------------------------------------------- #
# reading the disk
# --------------------------------------------------------------------------- #

def count_eigenflat_groups(root: Path, scan: str) -> int:
    """Complete groups in the newest eigenflat cache of `scan`.

    Each cache directory is keyed by the decomposition settings; a group is
    complete once its `group_NNN.json` marker is written.
    """
    base = Path(root) / "scratch_cc" / scan / "eigenflats"
    if not base.is_dir():
        return 0
    best = (0.0, 0)
    for directory in base.iterdir():
        if not directory.is_dir():
            continue
        groups = sum(1 for _ in directory.glob("group_[0-9][0-9][0-9].json"))
        if groups:
            best = max(best, (directory.stat().st_mtime, groups))
    return best[1]


def count_time_step_volumes(root: Path, scan: str, subdir: str) -> int:
    """Time-step directories `<run>/tNNN/reco` holding slices."""
    run = Path(root) / "processed" / scan / subdir
    if not run.is_dir():
        return 0
    return sum(1 for reco in run.glob("t[0-9][0-9][0-9]/reco")
               if next(reco.glob("*.tif"), None) is not None)


def tiff_height(path: Path) -> int:
    """Rows of a TIFF, from its header where tifffile is installed."""
    try:
        import tifffile
    except ImportError:
        from mobato.io.writers import read_tiff
        return int(read_tiff(path).shape[-2])
    with tifffile.TiffFile(path) as handle:
        return int(handle.pages[0].shape[0])


def expected_slices(config, root: Path, scan: str, subdir: str) -> int | None:
    """Slices a reconstruction writes: the rows of its projections, within
    `recon.rows`, over `recon.binning`. None while no projection exists."""
    layout = Layout(root=root, scan=scan, subdir=subdir)
    try:
        first = next(layout.channel_dir(config.recon.channel).glob("*.tif"),
                     None)
        if first is None:
            return None
        height = tiff_height(first)
    except Exception as exc:  # noqa: BLE001 - unreadable header
        logger.debug("no slice count for %s: %s", scan, exc)
        return None
    if config.recon.rows is not None:
        start, stop = config.recon.rows
        height = len(range(height)[slice(start, stop)])
    return max(0, height // max(1, config.recon.binning)) or None


def read_job_records(directory: Path, scan: str) -> dict[str, JobRecord]:
    """Recorded jobs per step, newest job id first wins."""
    found: dict[str, JobRecord] = {}

    def offer(step: str, record: JobRecord) -> None:
        current = found.get(step)
        if current is None or _job_number(record.job) > _job_number(current.job):
            found[step] = record

    chain = directory / f"chain_{scan}.json"
    if chain.is_file():
        try:
            for step, job in json.loads(chain.read_text()).get("jobs", {}).items():
                if job:
                    offer(step, JobRecord(job=str(job)))
        except (OSError, ValueError) as exc:
            logger.debug("could not read %s: %s", chain, exc)

    own = directory / JOBS_NAME
    if own.is_file():
        try:
            for step, entry in json.loads(own.read_text()).get("jobs", {}).items():
                offer(step, JobRecord(job=str(entry["job"]),
                                      array=entry.get("array"),
                                      submitted=entry.get("submitted")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.debug("could not read %s: %s", own, exc)
    return found


def record_job(directory: Path, step: str, job: str, *, array: str | None = None,
               script: Path | None = None) -> None:
    """Add a submitted job to `mobato_jobs.json`."""
    path = Path(directory) / JOBS_NAME
    data = {"jobs": {}}
    if path.is_file():
        try:
            data = json.loads(path.read_text())
            data.setdefault("jobs", {})
        except ValueError:
            pass
    history = data.setdefault("history", {}).setdefault(step, [])
    if str(job) not in history:
        history.append(str(job))
    data["jobs"][step] = {
        "job": str(job), "array": array,
        "submitted": dt.datetime.now().isoformat(timespec="seconds"),
        "script": str(script) if script else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(data, indent=1))
    temporary.replace(path)


def _job_number(job: str) -> int:
    try:
        return int(str(job).split("_")[0])
    except ValueError:
        return -1


def parse_sacct(lines: Iterable[str]) -> dict[str, dict[str, int]]:
    """`sacct -X -n -P -o JobID,State` output as tasks per state, per job.

    Array tasks (`123_4`, `123_[5-9]`) count towards their job `123`.
    """
    jobs: dict[str, dict[str, int]] = {}
    for line in lines:
        parts = line.strip().split("|")
        if len(parts) < 2 or not parts[0]:
            continue
        job = parts[0].split("_")[0].split("+")[0]
        base, _, step = job.partition(".")
        # A numbered step keeps its number; batch and extern steps count
        # towards their job.
        job = job if step.isdigit() else base
        state = parts[1].split()[0] if parts[1].strip() else ""
        if not state:
            continue
        # A pending range `123_[5-9%4]` is several tasks.
        tasks = _range_size(parts[0])
        counts = jobs.setdefault(job, {})
        counts[state] = counts.get(state, 0) + tasks
    return jobs


def _range_size(job_id: str) -> int:
    if "_[" not in job_id:
        return 1
    spec = job_id.split("_[", 1)[1].rstrip("]").split("%")[0]
    total = 0
    for part in spec.split(","):
        if "-" in part:
            low, high = part.split("-", 1)
            try:
                total += int(high) - int(low) + 1
            except ValueError:
                total += 1
        elif part:
            total += 1
    return max(total, 1)


def query_states(jobs: Iterable[str],
                 shell: Callable[[str], list[str]] | None = None
                 ) -> dict[str, dict[str, int]]:
    """Tasks per state for each job, in one sacct call. Empty without sacct."""
    jobs = sorted({str(job).split("_")[0] for job in jobs if job})
    if not jobs:
        return {}
    if shell is None:
        from mobato.execution.slurm import _shell as shell
    # Steps in an allocation (`123.4`) are not listed with -X.
    plain = [job for job in jobs if "." not in job]
    steps = [job for job in jobs if "." in job]
    lines: list[str] = []
    try:
        if plain:
            lines += shell(f"sacct -j {','.join(plain)} -X -n -P -o JobID,State")
        if steps:
            lines += shell(f"sacct -j {','.join(steps)} -n -P -o JobID,State")
    except Exception as exc:  # noqa: BLE001 - no sacct here, or it failed
        logger.debug("sacct failed: %s", exc)
        return {}
    return parse_sacct(lines)


def read_geometry(loader_name: str, raw: Path, scan: str,
                  options: Mapping | None = None) -> ScanGeometry:
    """Open the scan for its projection and flat group counts."""
    try:
        from mobato.loaders import create_loader
        loader = create_loader(loader_name, raw, scan, **dict(options or {}))
        geometry = ScanGeometry(n_projections=loader.n_projections,
                                n_flat_groups=loader.n_flat_groups,
                                frame_shape=tuple(loader.frame_shape))
    except Exception as exc:  # noqa: BLE001 - e.g. a scan still being written
        return ScanGeometry(error=f"{type(exc).__name__}: {exc}")
    try:
        angles = loader.metadata().angles
        if angles is not None and len(angles):
            geometry = dataclasses.replace(
                geometry, angles=tuple(float(a) for a in angles))
    except Exception as exc:  # noqa: BLE001 - angles are optional
        logger.debug("no angles for %s: %s", scan, exc)
    return geometry


def scan_angles(facts: ScanFacts) -> tuple[float, ...] | None:
    """The scan's projection angles: from `facts`, else read from the scan
    with the loader and options of its config."""
    if facts.geometry.angles:
        return facts.geometry.angles
    loader, options = facts.loader, {}
    if facts.config is not None:
        loader = facts.config.scan.loader or loader
        options = facts.config.scan.options
    return read_geometry(loader, raw_dir(facts.beamtime), facts.name,
                         options).angles


def gather(beamtime: Path, scan: str, loader: str, *,
           geometry: ScanGeometry | None = None,
           open_scan: bool = True) -> ScanFacts:
    """Read a scan's config, outputs and job records. SLURM states are added
    by `gather_beamtime`."""
    beamtime = Path(beamtime)
    path = config_path(beamtime, scan)
    config, error = None, None
    if path.is_file():
        try:
            from mobato.config import load_config
            config = load_config(path)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            error = str(exc)

    root, subdir, options = beamtime, DEFAULT_SUBDIR, {}
    if config is not None:
        root = Path(config.output.root or config.scan.path.parent)
        subdir = config.results_subdir
        options = config.scan.options
        loader = config.scan.loader or loader

    if geometry is None:
        geometry = (read_geometry(loader, raw_dir(beamtime), scan, options)
                    if open_scan else ScanGeometry())

    status = scan_status(root, scan, subdir, loader=loader,
                         n_projections=geometry.n_projections)
    counts = {count.channel: count.present for count in status.counts}

    return ScanFacts(
        name=scan, loader=loader, beamtime=beamtime, config_path=path,
        config=config, config_error=error, geometry=geometry, counts=counts,
        eigenflat_groups=count_eigenflat_groups(root, scan),
        jobs=read_job_records(path.parent, scan), subdir=subdir,
        time_step_volumes=count_time_step_volumes(root, scan, subdir),
        reco_slices=(expected_slices(config, root, scan, subdir)
                     if config is not None else None),
        filters=(read_filters(root, scan, geometry.n_projections)
                 if config is not None else ()),
        binned=_read_binned(Layout(root=root, scan=scan,
                                   subdir=subdir).run_dir()))


def _read_binned(run_dir: Path) -> dict[str, dict]:
    from mobato.pipeline.binning import read_binned
    return read_binned(run_dir)


def deleted_slices(binned: Mapping[str, dict], channel: str) -> int:
    """Slices `channel` had before a binning deleted it; 0 if it was not."""
    return max((int(entry.get("source_slices", 0)) for entry in binned.values()
                if entry.get("source") == channel
                and entry.get("source_deleted")), default=0)


def with_states(facts: ScanFacts, states: Mapping[str, Mapping[str, int]],
                now: dt.datetime | None = None) -> ScanFacts:
    """`facts` with each job's SLURM states filled in. A job sacct has no
    record of yet, submitted within `FRESH_S`, is `SUBMITTED`."""
    now = dt.datetime.now() if now is None else now
    jobs = {}
    for step, record in facts.jobs.items():
        found = dict(states.get(record.job, {}))
        if not found and record.submitted:
            try:
                age = (now - dt.datetime.fromisoformat(record.submitted))
            except ValueError:
                age = None
            if age is not None and age.total_seconds() < FRESH_S:
                found = {"SUBMITTED": 1}
        jobs[step] = dataclasses.replace(record, states=found)
    return dataclasses.replace(facts, jobs=jobs)


def still_acquiring(scan: str, activity: Mapping[str, float | None], *,
                    now: float | None = None,
                    settle_min: float = SETTLE_MIN) -> bool:
    """Whether `scan` is still being written: changed within `settle_min`
    and no other scan written to since."""
    last = activity.get(scan)
    if last is None:
        return False
    now = time.time() if now is None else now
    if now - last > 60 * settle_min:
        return False
    return not any(other is not None and other > last
                   for name, other in activity.items() if name != scan)


def _activity(raw: Path, scans: list[tuple[str, str]]) -> dict[str, float | None]:
    from mobato.loaders import ScanLoaderBase, get_loader_class

    activity = {}
    for scan, loader in scans:
        try:
            paths = getattr(get_loader_class(loader), "scan_paths",
                            ScanLoaderBase.scan_paths)(raw, scan)
        except Exception:  # noqa: BLE001 - an unknown loader
            paths = []
        activity[scan] = last_activity(paths)
    return activity


#: Output written within this many seconds sets the rate.
RATE_WINDOW_S = 15 * 60


def write_rate(directory: Path, *, pattern: str = "*.tif",
               now: float | None = None,
               window_s: float = RATE_WINDOW_S) -> float | None:
    """Files written per second in `directory`, from the modification times
    of those written in the last `window_s`. None with fewer than three."""
    now = time.time() if now is None else now
    try:
        times = sorted(path.stat().st_mtime for path in directory.glob(pattern))
    except OSError:
        return None
    recent = [t for t in times if t >= now - window_s]
    if len(recent) < 3 or recent[-1] <= recent[0]:
        return None
    return (len(recent) - 1) / (recent[-1] - recent[0])


def finish_time(seconds: float, now: dt.datetime | None = None) -> str:
    """The local clock time `seconds` from `now`: "15:59", or with the
    weekday when it is not today, "Tue 09:12"."""
    now = dt.datetime.now() if now is None else now
    done = now + dt.timedelta(seconds=float(seconds))
    return done.strftime("%H:%M" if done.date() == now.date() else "%a %H:%M")


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 90:
        return f"{seconds} s"
    if seconds < 90 * 60:
        return f"{round(seconds / 60)} min"
    return f"{seconds // 3600} h {round(seconds % 3600 / 60)} min"


def step_output_dir(facts: ScanFacts, step: str) -> tuple[Path, str] | None:
    """(directory, glob) of the files a step writes one per item."""
    if step == "prepare":
        base = facts.root / "scratch_cc" / facts.name / "eigenflats"
        if not base.is_dir():
            return None
        directories = [d for d in base.iterdir() if d.is_dir()]
        if not directories:
            return None
        newest = max(directories, key=lambda d: d.stat().st_mtime)
        return newest, "group_[0-9][0-9][0-9].json"
    channels = STEP_CHANNELS.get(step)
    if not channels or (step == "reconstruct"
                        and facts.scan_type == "interlaced"):
        return None
    channel = max(channels, key=lambda c: facts.counts.get(c, 0))
    layout = Layout(root=facts.root, scan=facts.name, subdir=facts.subdir)
    return layout.channel_dir(channel), "*.tif"


def measure_rates(facts: ScanFacts, *, now: float | None = None) -> ScanFacts:
    """`facts` with the write rate of each step whose job is active."""
    rates = {}
    for step, record in facts.jobs.items():
        if not record.active:
            continue
        found = step_output_dir(facts, step)
        if found is None:
            continue
        rate = write_rate(found[0], pattern=found[1], now=now)
        if rate:
            rates[step] = rate
    return dataclasses.replace(facts, rates=rates)


def _marks(beamtime: Path, key: str) -> set[str]:
    path = Path(beamtime) / "processed" / MARKS_NAME
    try:
        return set(json.loads(path.read_text()).get(key, []))
    except (OSError, ValueError, AttributeError):
        return set()


def _mark(beamtime: Path, key: str, scan: str) -> None:
    path = Path(beamtime) / "processed" / MARKS_NAME
    data = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text())
        except ValueError:
            data = {}
    data[key] = sorted(set(data.get(key, [])) | {scan})
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(data, indent=1))
    temporary.replace(path)


def _unmark(beamtime: Path, key: str, scan: str) -> None:
    path = Path(beamtime) / "processed" / MARKS_NAME
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return
    if scan not in data.get(key, []):
        return
    data[key] = sorted(set(data[key]) - {scan})
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(data, indent=1))
    temporary.replace(path)


def mark_resetting(beamtime: Path, scan: str) -> None:
    """Show `scan` as being reset; `reset_scan` clears it when it ends."""
    _mark(beamtime, "resetting", scan)


def marked_finished(beamtime: Path) -> set[str]:
    """Scans marked finished by hand."""
    return _marks(beamtime, "finished")


def mark_finished(beamtime: Path, scan: str) -> None:
    """Mark `scan` finished, so it is no longer treated as acquiring."""
    _mark(beamtime, "finished", scan)


def background_checked(beamtime: Path) -> set[str]:
    """Scans whose background areas were accepted on the preview."""
    return _marks(beamtime, "background_checked")


def mark_background_checked(beamtime: Path, scan: str) -> None:
    _mark(beamtime, "background_checked", scan)


def resolve_bound(bound, size: int) -> tuple[int, int] | None:
    """A config bound (start, stop; negative from the end, None open) in
    absolute pixels."""
    if bound is None:
        return None
    span = range(size)[slice(*bound)]
    return (span.start, span.stop) if len(span) else (0, 0)


def gather_beamtime(beamtime: Path, *, open_scans: bool = True,
                    geometries: dict[str, ScanGeometry] | None = None,
                    shell: Callable[[str], list[str]] | None = None,
                    settle_min: float = SETTLE_MIN
                    ) -> list[ScanAssessment]:
    """Assess every scan of a beamtime.

    `geometries` caches what the loaders reported, by scan, across calls;
    scans whose loader failed are retried.
    """
    beamtime = Path(beamtime)
    geometries = {} if geometries is None else geometries
    facts = []
    scans = discover_scans(raw_dir(beamtime))
    activity = _activity(raw_dir(beamtime), scans)
    finished = marked_finished(beamtime)
    resetting = _marks(beamtime, "resetting")
    for scan, loader in scans:
        acquiring = (scan not in finished
                     and still_acquiring(scan, activity,
                                         settle_min=settle_min))
        known = geometries.get(scan)
        if known is not None and (known.error or acquiring):
            known = None
        item = gather(beamtime, scan, loader, geometry=known,
                      open_scan=open_scans)
        if open_scans:
            geometries[scan] = item.geometry
        facts.append(dataclasses.replace(item, acquiring=acquiring,
                                         resetting=scan in resetting))

    states = query_states([record.job for item in facts
                           for record in item.jobs.values()], shell=shell)
    return [assess(measure_rates(with_states(item, states))) for item in facts]


# --------------------------------------------------------------------------- #
# judging it
# --------------------------------------------------------------------------- #

def _skip_reason(config, step: str) -> str | None:
    if step == "config":
        return None
    if step == "focus":
        if config_scan_type(config) == "double":
            return "double FOV: the stitch offset places the axis"
        return None if config.recon.enabled else "recon.enabled is false"
    from mobato.cli.__main__ import _skip_reason as reason
    return reason(config, step)


def _present(facts: ScanFacts, step: str) -> int:
    return max((facts.counts.get(channel, 0)
                for channel in STEP_CHANNELS.get(step, ())), default=0)


def _output(facts: ScanFacts, step: str) -> tuple[int, int | None]:
    """(present, expected) for a step's output."""
    if step == "prepare":
        return facts.eigenflat_groups, facts.geometry.n_flat_groups
    if step in ("stitch", "integrate") and facts.config is not None \
            and facts.config.stitch.enabled:
        # Stitching writes one projection per opposing pair, and integration
        # integrates those.
        return _present(facts, step), stitched_total(facts)
    if step in ("retrieve", "stitch", "integrate"):
        return _present(facts, step), facts.geometry.n_projections
    if step == "reconstruct":
        if facts.scan_type == "interlaced":
            return facts.time_step_volumes, len(facts.time_steps) or None
        return (_present(facts, step) or deleted_slices(facts.binned, "reco"),
                facts.reco_slices)
    return 0, None


def stitched_total(facts: ScanFacts) -> int | None:
    """Projections with an opposing partner, as the stitching stage counts
    them; None while the scan's angles are unknown."""
    n = facts.geometry.n_projections
    if not n:
        return None
    try:
        from mobato.pipeline.stitch import stitchable_count
        return stitchable_count(facts.config, n, facts.geometry.angles) or None
    except ValueError:
        return None


def _step_state(facts: ScanFacts, step: str, later_done: bool) -> StepState:
    job = facts.jobs.get(step)

    if step == "config":
        if facts.config_error:
            return StepState(step, "failed", facts.config_error)
        if facts.config is not None:
            return StepState(step, "done", facts.config_path.name)
        return StepState(step, "todo", "no mobato.yaml")

    if facts.config is not None:
        reason = _skip_reason(facts.config, step)
        if reason:
            return StepState(step, "skipped", reason, job)
    elif step == "stitch" and facts.scan_type != "double" \
            and not _present(facts, step):
        return StepState(step, "skipped", SCAN_TYPES[facts.scan_type], job)
    elif step == "focus" and facts.scan_type == "double":
        return StepState(step, "skipped",
                         "double FOV: the stitch offset places the axis", job)

    present, expected = _output(facts, step)
    detail = (f"{present}/{expected}" if expected else
              (str(present) if present else ""))
    if step == "prepare" and detail:
        detail += " groups"
    elif step == "reconstruct" and detail:
        detail += (" time steps" if facts.scan_type == "interlaced"
                   else " slices")

    if step == "focus":
        shift = getattr(getattr(facts.config, "recon", None), "axis_shift_px", 0)
        done = bool(shift) or (job is not None and job.completed) or later_done
        detail = f"axis shift {shift:g} px" if shift else ""
    elif expected:
        done = present >= expected
    else:
        # Count unknown: anything on disk, with no job still writing.
        done = present > 0 and not (job is not None and job.active)

    if done:
        return StepState(step, "done", detail, job, present, expected)
    if job is not None and job.active:
        return StepState(step, "running", _join(detail, job.describe()), job,
                         present, expected, facts.rates.get(step))
    if job is not None and job.failed:
        return StepState(step, "failed", _join(detail, job.describe()), job,
                         present, expected)
    if present:
        return StepState(step, "partial", detail, job, present, expected)
    return StepState(step, "todo", detail, job, present, expected)


def _join(*parts: str) -> str:
    return ", ".join(part for part in parts if part)


def missing_fields(config, step: str) -> list[str]:
    """Config fields `step` needs that are unset."""
    if config is None or step not in config.STAGE_REQUIREMENTS:
        return []
    return config.missing_for(step)


def step_changes(before: Mapping[str, ScanAssessment],
                 after: Iterable[ScanAssessment]) -> tuple[list, list]:
    """Steps that were running at the last look and have since finished:
    (done, failed), each a list of (scan, step label)."""
    done, failed = [], []
    for a in after:
        old = before.get(a.name)
        if old is None:
            continue
        before_states = {s.step: s for s in old.steps + old.volumes}
        for state in a.steps + a.volumes:
            was = getattr(before_states.get(state.step), "state", None)
            if was != "running":
                continue
            if state.state == "done":
                done.append((a.name, state.label))
            elif state.state == "failed":
                failed.append((a.name, state.label))
    return done, failed


def needs_background(assessment: ScanAssessment) -> bool:
    """Whether the next step waits only for background areas, which the
    background dialog sets."""
    step = assessment.next_step
    if step in (None, "config") or assessment.facts.config is None:
        return False
    missing = missing_fields(assessment.facts.config, step)
    return bool(missing) and all(field.startswith("prep.background.")
                                 for field in missing)


def with_config(assessment: ScanAssessment) -> ScanAssessment:
    """`assessment` again, with the config read back from disk."""
    from mobato.config import load_config
    facts = assessment.facts
    return assess(dataclasses.replace(facts, config=load_config(facts.config_path)))


def assess(facts: ScanFacts) -> ScanAssessment:
    """Each step's state, a headline and the next step."""
    states: list[StepState] = []
    later_done = False
    # Backwards, so the axis search counts as done once a volume exists.
    for step in reversed(STEPS):
        state = _step_state(facts, step, later_done)
        later_done = later_done or (state.state == "done"
                                    and step == "reconstruct")
        states.append(state)
    steps = tuple(reversed(states))

    if facts.resetting:
        # Half-deleted output and cancelled jobs say nothing yet.
        steps = tuple(StepState(state.step, "todo", "being reset")
                      for state in steps)
        return ScanAssessment(facts, steps, "resetting", "running",
                              blocked="the scan is being reset")
    if facts.config_error:
        return ScanAssessment(facts, steps, "config invalid", "invalid")
    if facts.config is None and facts.acquiring:
        return ScanAssessment(facts, steps, "acquiring", "acquiring", "config",
                              blocked="the scan is still being written")
    if facts.config is None and facts.geometry.error:
        return ScanAssessment(
            facts, steps, "unreadable", "unreadable", "config",
            blocked=f"the scan cannot be opened: {facts.geometry.error}")

    failed = [s for s in steps if s.state == "failed"]
    running = [s for s in steps if s.state == "running"]
    next_step, after = None, None
    for state in steps:
        if state.state == "running":
            after = state.job.job if state.job else after
        elif state.state in ("todo", "partial", "failed"):
            next_step = state.step
            break
    if next_step is not None and after is not None:
        # Waits only for the step right before it.
        previous = [s for s in steps[:STEPS.index(next_step)]
                    if s.state != "skipped"]
        if not previous or previous[-1].state != "running":
            after = None
    elif next_step is None:
        after = None

    blocked = None
    if next_step not in (None, "config"):
        missing = missing_fields(facts.config, next_step)
        if missing:
            blocked = f"set {', '.join(missing)} in {CONFIG_NAME}"
            if "stitch.offset_px" in missing:
                blocked += " (find it with Find stitch offset)"

    if failed:
        headline, tone = f"{failed[0].label.lower()} failed", "failed"
    elif running:
        waiting = (running[0].job is not None and running[0].job.states
                   and set(running[0].job.states) <= {"PENDING", "SUBMITTED"})
        headline = (f"{running[0].label.lower()} "
                    f"{'queued' if waiting else 'running'}")
        if running[0].job is not None and running[0].job.failed_tasks:
            headline += f", {running[0].job.failed_tasks} task(s) died"
        if len(running) > 1:
            headline += f" (+{len(running) - 1} queued)"
        tone = "running"
    else:
        done = [s for s in steps if s.state == "done"]
        partial = [s for s in steps if s.state == "partial"]
        if partial:
            headline = (f"{partial[0].label.lower()} incomplete "
                        f"({partial[0].detail})")
            tone = "progress"
        elif not done:
            headline, tone = "raw only", "raw"
        elif next_step is None:
            headline, tone = DONE_HEADLINES[done[-1].step], "done"
        else:
            headline = DONE_HEADLINES[done[-1].step]
            tone = "config" if done[-1].step == "config" else "progress"

    return ScanAssessment(facts, steps, headline, tone, next_step, after,
                          blocked)


# --------------------------------------------------------------------------- #
# starting a step
# --------------------------------------------------------------------------- #

@dataclasses.dataclass(frozen=True)
class ClusterSettings:
    """Where jobs go and what they activate."""

    #: Environment prefix activated on the nodes; the running one by default.
    environment: str = dataclasses.field(default_factory=lambda: sys.prefix)
    cpu_partition: str = "allcpu"
    gpu_partition: str = "allgpu"
    gpu_constraint: str = "A100|H100"
    log_dir: str | None = None


@dataclasses.dataclass(frozen=True)
class StageJob:
    """What one step asks of the scheduler (`single_fov.ipynb`)."""

    step: str
    command: str = "run"
    array: str = "1-1"
    memory: str = "32GB"
    time: str = "0-02:00:00"
    gpu: bool = False
    extra_args: str = ""


#: Process workers per task for integration and stitching, when the config
#: leaves the executor serial. Bounds the memory a task needs.
STAGE_WORKERS = 16

#: Array tasks, each a GPU node, reconstructing one volume; they share its
#: blocks of rows.
RECONSTRUCT_TASKS = 5

#: Array tasks, each a GPU node, for retrieval with a GPU backend (umpa3).
#: A GPU retrieves a projection in seconds, so reading and writing set the
#: pace; a few nodes are enough, and the GPU partition is shared.
GPU_RETRIEVAL_TASKS = 8


def gpu_retrieval(backend: str | None) -> bool:
    """Whether a retrieval backend runs on a GPU (`gpu` on its class)."""
    if not backend:
        return False
    try:
        from mobato.retrieval import get_backend_class
        return bool(getattr(get_backend_class(backend), "gpu", False))
    except Exception:  # noqa: BLE001 - an unknown backend fails at run time
        return False


def backend_missing(backend: str | None, environment: str | None) -> str | None:
    """What a retrieval backend needs that `environment` lacks, or None."""
    if not backend:
        return None
    try:
        from mobato.retrieval import get_backend_class
        cls = get_backend_class(backend)
    except Exception:  # noqa: BLE001 - an unknown backend fails at run time
        return None
    check = getattr(cls, "missing", None)
    return check(environment) if check is not None else None


def submit_install(backend: str, settings: ClusterSettings, *,
                   submit: Callable[..., str] | None = None) -> tuple[str, Path]:
    """Submit the backend's install steps as a job into the job environment,
    on a GPU node where its build needs one. Returns the job id and the log
    it will write."""
    from mobato.execution import slurm
    from mobato.retrieval import get_backend_class

    cls = get_backend_class(backend)
    body = cls.install_script(settings.environment)
    if body is None:
        raise ValueError(f"{backend} has nothing to install")
    job = StageJob(f"install_{backend}", command="install", memory="32GB",
                   time="0-01:00:00", gpu=getattr(cls, "install_on_gpu", False))
    resources = resources_for(job, "mobato", settings)
    directory = resources.resolved_log_dir()
    directory.mkdir(parents=True, exist_ok=True)
    script = slurm.build_script(".", resources, command_line=body)
    path = slurm.write_script(script, directory, name=f"install_{backend}.sh")
    job_id = (submit or slurm.submit)(path)
    return job_id, directory / f"{resources.job_name}-{job_id}_1.out"


def missing_program(facts: ScanFacts, settings: ClusterSettings) -> str | None:
    """Why retrieval cannot run, when its backend needs a program the job
    environment does not have (umpa3); None if nothing is missing."""
    if facts.backend == "umpa3":
        from mobato.retrieval.builtin.umpa3 import find_binary
        try:
            find_binary(facts.config.retrieval.params.get("binary"),
                        environment=settings.environment)
        except FileNotFoundError as exc:
            return f"{exc}. Settings > Retrieval > Install… builds it."
        return None
    problem = backend_missing(facts.backend, settings.environment)
    return (f"{problem}. Settings > Retrieval > Install… installs it."
            if problem else None)


@dataclasses.dataclass(frozen=True)
class FocusSearch:
    """The axis search's candidates, `mobato focus --low --high --steps`, and
    the score judging them (`mobato.pipeline.autofocus.METRICS`)."""

    low: float
    high: float
    steps: int
    metric: str = "entropy"


#: The axis search by scan type, judged by the negative entropy.
FOCUS_SEARCH = {"single": FocusSearch(-40, 40, 11, "entropy"),
                "interlaced": FocusSearch(-30, 30, 13, "entropy")}

#: What each score is, for the axis search's window.
FOCUS_METRIC_LABELS = {
    "entropy": "negative entropy of the slice's histogram",
    "l2": "L2 norm (root mean square) of the slice",
    "iso-gradient": "mean gradient magnitude (isotropic)",
    "gradient": "mean squared gradient (Tenengrad)",
    "laplacian": "variance of the Laplacian",
    "variance": "normalised variance",
}


def last_focus_search(facts: ScanFacts) -> FocusSearch | None:
    """The range and metric of the scan's last axis search, from its sbatch
    script; None without one."""
    script = facts.config_path.parent / f"submit_focus_{facts.name}.sh"
    try:
        text = script.read_text()
    except OSError:
        return None

    def value(flag: str, default):
        match = re.search(rf"{flag} (\S+)", text)
        return type(default)(match.group(1)) if match else default

    return FocusSearch(value("--low", -50.0), value("--high", 50.0),
                       value("--steps", 11), value("--metric", "entropy"))


def submit_focus(assessment: ScanAssessment, search: FocusSearch,
                 settings: ClusterSettings, *,
                 submit: Callable[..., str] | None = None) -> str:
    """Submit the axis search again over `search`; it applies its best shift
    like the first. Returns the job id."""
    facts = assessment.facts
    record = facts.jobs.get("focus")
    if record is not None and record.active:
        raise ValueError(f"the axis search of {facts.name} is still running "
                         f"(job {record.job})")
    if not search.high > search.low or search.steps < 3:
        raise ValueError("the range needs high above low and at least 3 steps")
    job = stage_job("focus", facts.geometry, facts.scan_type, facts.executor,
                    backend=facts.backend, focus=search)
    return _submit_job(facts, job, settings, stage="focus", submit=submit)


def job_for(step: str, facts: ScanFacts) -> StageJob:
    """`stage_job` for a scan, from its geometry, type and config."""
    return stage_job(step, facts.geometry, facts.scan_type, facts.executor,
                     backend=facts.backend)


def stage_job(step: str, geometry: ScanGeometry,
              scan_type: str = "single", executor: str = "serial", *,
              backend: str | None = None,
              focus: FocusSearch | None = None) -> StageJob:
    """The job for `step`. Raises ValueError when the scan's geometry is
    needed and unknown. Retrieval with a GPU backend (umpa3) goes to the GPU
    partition. `focus` replaces the axis search's default range and metric.

    Integration and stitching run `STAGE_WORKERS` processes per task when the
    config's executor is serial. Retrieval is left to the config: every
    process worker holds its own copy of the eigenflat bases.
    """
    parallel = (f"--executor process --workers {STAGE_WORKERS}"
                if executor == "serial" else "")
    if step == "prepare":
        if not geometry.n_flat_groups:
            raise ValueError("the number of flat groups is unknown; the scan "
                             f"could not be opened ({geometry.error})")
        return StageJob(step, array=f"1-{geometry.n_flat_groups}")
    tasks = min(100, geometry.n_projections or 100)
    if step == "retrieve":
        if gpu_retrieval(backend):
            return StageJob(step, array=f"1-{min(tasks, GPU_RETRIEVAL_TASKS)}",
                            memory="64GB", time="0-08:00:00", gpu=True)
        return StageJob(step, array=f"1-{tasks}", memory="64GB")
    if step == "stitch":
        return StageJob(step, array=f"1-{tasks}",
                        memory="64GB" if parallel else "32GB",
                        extra_args=parallel)
    if step == "integrate":
        return StageJob(step, array=f"1-{tasks}",
                        memory="64GB" if parallel else "16GB",
                        extra_args=parallel)
    if step == "focus":
        if not geometry.frame_shape:
            raise ValueError("the frame height is unknown; the scan could not "
                             f"be opened ({geometry.error})")
        middle = geometry.frame_shape[0] // 2
        rows = f"--rows {middle}:{middle + 4} --binning 4"
        kind = "interlaced" if scan_type == "interlaced" else "single"
        search = focus or FOCUS_SEARCH[kind]
        args = (f"{rows} --low {search.low:g} --high {search.high:g} "
                f"--steps {int(search.steps)} --metric {search.metric}")
        if kind == "interlaced":
            first, last = _time_steps_of(geometry)[0]
            args += f" --projections {first}-{last}"
        return StageJob(step, command="focus", memory="64GB", gpu=True,
                        extra_args=f"{args} --apply")
    if step == "reconstruct":
        # Tasks share the blocks of rows through the task database.
        array = f"1-{RECONSTRUCT_TASKS}"
        if scan_type == "interlaced":
            array = f"1-{len(_time_steps_of(geometry))}"
        return StageJob(step, array=array, memory="128GB", time="0-08:00:00",
                        gpu=True)
    raise ValueError(f"{step} is not submitted to SLURM")


def _time_steps_of(geometry: ScanGeometry) -> list[tuple[int, int]]:
    steps = time_steps(geometry.angles) if geometry.angles else []
    if not steps:
        raise ValueError("the projection angles are unknown, so the scan "
                         "cannot be split into time steps")
    return steps


def time_step_command(config_path: Path, subdir: str,
                      steps: list[tuple[int, int]]) -> str:
    """The reconstruction of an interlaced scan as one array job: task i
    reconstructs time step i-1 into `<subdir>/tNNN`."""
    ranges = " ".join(f"{first}-{last}" for first, last in steps)
    return (f"ranges=({ranges})\n"
            f"step=$((SLURM_ARRAY_TASK_ID - 1))\n"
            f"mobato run {shlex.quote(str(config_path))} --stage reconstruct "
            f"--subdir {shlex.quote(subdir)}/t$(printf %03d $step) "
            f"--projections ${{ranges[$step]}}")


def resources_for(job: StageJob, scan: str, settings: ClusterSettings):
    from mobato.execution.slurm import SlurmResources
    return SlurmResources(
        # Named as `mobato chain` names them, so the logs are found alike.
        job_name=f"{job.step}-{scan[:16]}", array=job.array,
        memory=job.memory, time=job.time, environment=settings.environment,
        partition=settings.gpu_partition if job.gpu else settings.cpu_partition,
        constraint=settings.gpu_constraint if job.gpu else None,
        log_dir=Path(settings.log_dir) if settings.log_dir else None)


def submit_step(assessment: ScanAssessment, step: str,
                settings: ClusterSettings, *, after: str | None = None,
                submit: Callable[..., str] | None = None,
                array: str | None = None) -> str:
    """Write the step's sbatch script beside the config, submit it and record
    the job. Returns the job id."""
    facts = assessment.facts
    if facts.config is None:
        raise ValueError(f"{facts.name} has no config yet")
    scan_type = facts.scan_type
    job = job_for(step, facts)
    if array is not None:
        job = dataclasses.replace(job, array=array)
    record = facts.jobs.get(step)
    if record is None or not record.active:
        release_claims(facts, step)
    command_line = None
    if step == "reconstruct" and scan_type == "interlaced":
        command_line = time_step_command(facts.config_path.resolve(),
                                         facts.subdir, facts.time_steps)
    return _submit_job(facts, job, settings, stage=step, after=after,
                       submit=submit, command_line=command_line)


def release_claims(facts: ScanFacts, step: str, *,
                   database: str | None = None) -> int:
    """Free the claims left in a step's task database (`<database>.db`, by
    default the step's). Only while no job of the step runs: then every
    claim is a dead task's, and would otherwise hold its work until the
    lease runs out."""
    from mobato.execution.taskdb import PROCESSING, TaskDatabase
    path = (Layout(root=facts.root, scan=facts.name, subdir=facts.subdir)
            .run_dir() / "tasks" / f"{database or step}.db")
    if not path.is_file():
        return 0
    try:
        return TaskDatabase(path).reset((PROCESSING,))
    except Exception as exc:  # noqa: BLE001 - the job sorts it out by lease
        logger.warning("could not free the claims in %s: %s", path, exc)
        return 0


#: Volumes reconstructed on request besides the phase, by signal (see
#: `mobato.pipeline.reconstruct.VOLUMES`).
EXTRA_VOLUMES = {"attenuation": "Attenuation", "darkfield": "Dark field"}


def volume_key(signal: str) -> str:
    """Job key of a volume's reconstruction in mobato_jobs.json."""
    return f"reconstruct_{signal}"


def stitch_key(signal: str) -> str:
    """Job key of the stitching a volume of a double FOV scan needs first."""
    return f"stitch_{signal}"


def volume_sources(facts: ScanFacts, signal: str) -> tuple[str, str] | None:
    """(retrieved channel, channel reconstructed from) of a volume, or None
    when the retrieval writes no such channel."""
    from mobato.pipeline.reconstruct import signal_source
    from mobato.pipeline.stitch import STITCHED
    channel, _ = signal_source(facts.config, signal)
    retrieved = channel.removesuffix(STITCHED)
    if signal == "darkfield" and not facts.counts.get(retrieved):
        return None
    return retrieved, channel


def volume_states(facts: ScanFacts) -> tuple[StepState, ...]:
    """Where the attenuation and dark-field volumes stand. Not part of the
    steps: submitted by hand, after the retrieval (and, for a double FOV
    scan, with their channel stitched in a job before)."""
    config = facts.config
    if (config is None or not config.recon.enabled or facts.resetting
            or facts.scan_type == "interlaced"):
        return ()
    from mobato.pipeline.reconstruct import VOLUMES
    states = []
    for signal in EXTRA_VOLUMES:
        sources = volume_sources(facts, signal)
        if sources is None:
            continue
        retrieved, channel = sources
        key = volume_key(signal)
        job, stitching = facts.jobs.get(key), facts.jobs.get(stitch_key(signal))
        present = (facts.counts.get(VOLUMES[signal], 0)
                   or deleted_slices(facts.binned, VOLUMES[signal]))
        expected = facts.reco_slices
        detail = f"{present}/{expected} slices" if expected and present else ""
        if expected and present >= expected:
            states.append(StepState(key, "done", detail, job, present, expected))
        elif stitching is not None and stitching.active:
            states.append(StepState(
                key, "running", _join(f"stitching {retrieved}",
                                      stitching.describe()),
                stitching, facts.counts.get(channel, 0), stitched_total(facts)))
        elif job is not None and job.active:
            states.append(StepState(key, "running", _join(detail, job.describe()),
                                    job, present, expected))
        elif stitching is not None and stitching.failed:
            states.append(StepState(key, "failed", _join(
                f"stitching {retrieved}", stitching.describe()), stitching))
        elif job is not None and job.failed:
            states.append(StepState(key, "failed", _join(detail, job.describe()),
                                    job, present, expected))
        elif present:
            states.append(StepState(key, "partial", detail, job, present,
                                    expected))
        else:
            states.append(StepState(key, "todo", "on request", job, 0, expected))
    return tuple(states)


def volume_blocked(assessment: ScanAssessment, signal: str) -> str | None:
    """Why a volume cannot be submitted yet, or None."""
    retrieval = assessment.step("retrieve")
    if retrieval.state not in ("done", "skipped"):
        return "after the retrieval"
    if assessment.facts.config.stitch.enabled:
        missing = missing_fields(assessment.facts.config, "stitch")
        if missing:
            return f"set {', '.join(missing)} first"
    return None


def submit_volume(assessment: ScanAssessment, signal: str,
                  settings: ClusterSettings, *,
                  submit: Callable[..., str] | None = None
                  ) -> list[tuple[str, str]]:
    """Submit the reconstruction of the attenuation or the dark field. A
    double FOV scan's channel is stitched first, in a job of its own the
    reconstruction waits for (afterok), unless it already is. Returns (job
    key, job id) pairs."""
    from mobato.pipeline.reconstruct import VOLUMES
    facts = assessment.facts
    blocked = volume_blocked(assessment, signal)
    if blocked:
        raise ValueError(f"{EXTRA_VOLUMES[signal].lower()}: {blocked}")
    sources = volume_sources(facts, signal)
    if sources is None:
        raise ValueError(f"{facts.name} has no dark field: the retrieval "
                         f"wrote none")
    retrieved, channel = sources
    submitted, after = [], None
    if facts.config.stitch.enabled:
        total = stitched_total(facts)
        if not total or facts.counts.get(channel, 0) < total:
            stitching = job_for("stitch", facts)
            stitching = dataclasses.replace(
                stitching, step=stitch_key(signal),
                extra_args=_join_args(f"--channel {retrieved}",
                                      stitching.extra_args))
            release_claims(facts, stitch_key(signal),
                           database=f"stitch-{retrieved}")
            after = _submit_job(facts, stitching, settings, stage="stitch",
                                submit=submit)
            submitted.append((stitching.step, after))
    job = dataclasses.replace(job_for("reconstruct", facts),
                              step=volume_key(signal),
                              extra_args=f"--signal {signal}")
    release_claims(facts, job.step,
                   database=f"reconstruct-{VOLUMES[signal]}")
    submitted.append((job.step, _submit_job(facts, job, settings,
                                            stage="reconstruct", after=after,
                                            submit=submit)))
    return submitted


def _join_args(*parts: str) -> str:
    return " ".join(part for part in parts if part)


def _submit_job(facts: ScanFacts, job: StageJob, settings: ClusterSettings, *,
                stage: str, after: str | None = None,
                submit: Callable[..., str] | None = None,
                command_line: str | None = None,
                config_path: Path | None = None) -> str:
    """Write `job`'s sbatch script beside the scan's config, submit it on
    `config_path` (the scan's config by default) and record it under
    `job.step`. Returns the job id."""
    from mobato.execution import slurm
    resources = resources_for(job, facts.name, settings)
    config = Path(config_path or facts.config_path).resolve()
    if config_path is not None:
        # Scripts and records stay beside the scan's own config.
        resources = dataclasses.replace(
            resources, job_name=f"{job.step.split(':')[0]}-{facts.name[:16]}")
    script = slurm.build_script(config, resources, stage=stage,
                                command=job.command, extra_args=job.extra_args,
                                command_line=command_line)
    home = facts.config_path.parent
    path = slurm.write_script(
        script, home, name=f"submit_{job.step.replace(':', '_')}_{facts.name}.sh")
    job_id = (submit or slurm.submit)(path, dependency=after)
    record_job(home, job.step, job_id, array=job.array, script=path)
    return job_id


#: Directory names of Paganin-filtered attenuations, each a run of its own.
FILTER_PREFIX = "tie_"


@dataclasses.dataclass(frozen=True)
class FilterVariant:
    """A Paganin-filtered attenuation: its run directory's name, its config
    (in that directory) and what it holds."""

    name: str
    config_path: Path
    config: object
    counts: Mapping[str, int] = dataclasses.field(default_factory=dict)
    binned: Mapping[str, dict] = dataclasses.field(default_factory=dict)

    @property
    def title(self) -> str:
        """Its row's name under "Filtered attenuation": `δ/β 250`, or
        `Ag in water, δ/β 42.7`."""
        paganin = self.config.paganin
        value = f"δ/β {paganin.delta_beta:.4g}"
        if paganin.stain:
            return f"{paganin.stain} in {paganin.bulk or 'water'}, {value}"
        return value


def filter_name(delta_beta: float, stain: str | None = None,
                bulk: str | None = None) -> str:
    """The run directory of a filter: `tie_db250`, or `tie_Ag-water_db43`."""
    value = f"db{delta_beta:.4g}".replace(".", "p").replace("+", "")
    if stain:
        return f"{FILTER_PREFIX}{stain}-{(bulk or 'water').replace(' ', '')}_{value}"
    return f"{FILTER_PREFIX}{value}"


def read_filters(root: Path, scan: str, n_projections: int | None = None
                 ) -> tuple[FilterVariant, ...]:
    """The filtered attenuations found under processed/<scan>/tie_*."""
    from mobato.config import load_config
    base = Path(root) / "processed" / scan
    try:
        directories = sorted(d for d in base.iterdir()
                             if d.is_dir() and d.name.startswith(FILTER_PREFIX))
    except OSError:
        return ()
    found = []
    for directory in directories:
        path = directory / CONFIG_NAME
        if not path.is_file():
            continue
        try:
            config = load_config(path)
        except Exception as exc:  # noqa: BLE001 - shown as missing
            logger.warning("cannot read %s: %s", path, exc)
            continue
        status = scan_status(root, scan, directory.name,
                             n_projections=n_projections,
                             channels=("T", "T_stitched", "reco_T"))
        found.append(FilterVariant(
            directory.name, path, config,
            {count.channel: count.present for count in status.counts},
            _read_binned(directory)))
    return tuple(found)


def create_filter(facts: ScanFacts, delta_beta: float, *,
                  stain: str | None = None, bulk: str | None = None) -> FilterVariant:
    """Write the config of a filtered attenuation of the scan's retrieval:
    the scan's own, filtering its step-mean transmission into a directory of
    its own, from which T is stitched (double FOV) and reconstructed."""
    from mobato.config import PaganinConfig, save_config
    config = facts.config
    name = filter_name(delta_beta, stain, bulk)
    variant = config.replace(
        retrieval=config.retrieval.replace(subdir=name),
        paganin=PaganinConfig(enabled=True, source=facts.subdir,
                              delta_beta=float(delta_beta), stain=stain,
                              bulk=bulk if stain else None),
        stitch=config.stitch.replace(channels=("T",)))
    path = Layout(root=facts.root, scan=facts.name, subdir=name).run_dir() / CONFIG_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    save_config(variant, path)
    return FilterVariant(name, path, variant)


def filter_key(name: str, stage: str = "") -> str:
    """Job key of a filter's stage in mobato_jobs.json; `filter:<name>`
    names its row."""
    return f"filter:{name}" + (f":{stage}" if stage else "")


#: A filter's stages, in order, and the channel each writes.
FILTER_STAGES = (("paganin", "T"), ("stitch", "T_stitched"),
                 ("reconstruct", "reco_T"))


def _filter_expected(facts: ScanFacts, stage: str) -> int | None:
    if stage == "paganin":
        return facts.geometry.n_projections
    if stage == "stitch":
        return stitched_total(facts)
    return facts.reco_slices


def filter_states(facts: ScanFacts) -> tuple[StepState, ...]:
    """Where each filtered attenuation stands, as a row under the
    reconstruction."""
    states = []
    for variant in facts.filters:
        key = filter_key(variant.name)
        stages = [(stage, channel) for stage, channel in FILTER_STAGES
                  if stage != "stitch" or variant.config.stitch.enabled]
        jobs = {stage: facts.jobs.get(filter_key(variant.name, stage))
                for stage, _ in stages}
        present = (variant.counts.get("reco_T", 0)
                   or deleted_slices(variant.binned, "reco_T"))
        expected = facts.reco_slices
        detail = f"{present}/{expected} slices" if expected and present else ""
        active = [(stage, job) for stage, job in jobs.items()
                  if job is not None and job.active]
        failed = [(stage, job) for stage, job in jobs.items()
                  if job is not None and job.failed]
        if expected and present >= expected:
            state = StepState(key, "done", detail, jobs["reconstruct"],
                              present, expected)
        elif active:
            stage, job = active[0]
            channel = dict(stages)[stage]
            written = variant.counts.get(channel, 0)
            total = _filter_expected(facts, stage)
            state = StepState(key, "running", _join(
                {"paganin": "filtering", "stitch": "stitching T",
                 "reconstruct": "reconstructing"}[stage],
                f"{written}/{total}" if total else "", job.describe()),
                job, written, total)
        elif failed:
            stage, job = failed[-1]
            state = StepState(key, "failed", _join(stage, job.describe()), job)
        elif present or variant.counts.get("T"):
            state = StepState(key, "partial", detail or "filtered", None,
                              present, expected)
        else:
            state = StepState(key, "todo", "not started", None, 0, expected)
        states.append(dataclasses.replace(state, title=variant.title))
    return tuple(states)


def filter_of(facts: ScanFacts, key: str) -> FilterVariant | None:
    name = key.split(":")[1] if key.startswith("filter:") else None
    return next((v for v in facts.filters if v.name == name), None)


def submit_filter(assessment: ScanAssessment, name: str,
                  settings: ClusterSettings, *,
                  submit: Callable[..., str] | None = None
                  ) -> list[tuple[str, str]]:
    """Submit what a filtered attenuation lacks: the filter, stitching T for
    a double FOV scan, the reconstruction; each waiting for the one before
    (afterok). Returns (job key, job id) pairs."""
    facts = assessment.facts
    variant = filter_of(facts, filter_key(name))
    if variant is None:
        raise ValueError(f"no filtered attenuation {name} for {facts.name}")
    if not facts.counts.get("attenuation"):
        raise ValueError("the retrieval has written no step-mean transmission "
                         "(attenuation) to filter yet")
    submitted, after = [], None
    for stage, channel in FILTER_STAGES:
        if stage == "stitch" and not variant.config.stitch.enabled:
            continue
        expected = _filter_expected(facts, stage)
        if expected and variant.counts.get(channel, 0) >= expected:
            continue
        key = filter_key(name, stage)
        if stage == "paganin":
            job = dataclasses.replace(job_for("integrate", facts), step=key)
            database = "paganin"
        elif stage == "stitch":
            job = dataclasses.replace(job_for("stitch", facts), step=key)
            database = "stitch"
        else:
            job = dataclasses.replace(job_for("reconstruct", facts), step=key,
                                      extra_args="--signal attenuation")
            database = "reconstruct-reco_T"
        _release_filter_claims(facts, variant, database)
        after = _submit_job(facts, job, settings, stage=stage, after=after,
                            submit=submit, config_path=variant.config_path)
        submitted.append((key, after))
    return submitted


def _release_filter_claims(facts: ScanFacts, variant: FilterVariant,
                           database: str) -> None:
    from mobato.execution.taskdb import PROCESSING, TaskDatabase
    path = (Layout(root=facts.root, scan=facts.name, subdir=variant.name)
            .run_dir() / "tasks" / f"{database}.db")
    if path.is_file():
        try:
            TaskDatabase(path).reset((PROCESSING,))
        except Exception as exc:  # noqa: BLE001 - the job sorts it out by lease
            logger.warning("could not free the claims in %s: %s", path, exc)


def remove_filter(assessment: ScanAssessment, key: str, *,
                  shell: Callable[[str], list[str]] | None = None) -> list[str]:
    """Cancel a filtered attenuation's jobs and delete its run directories,
    in processed/ and scratch_cc/."""
    from mobato.io.cleanup import check_within, measure, remove

    facts = assessment.facts
    variant = filter_of(facts, key)
    if variant is None:
        return []
    done = []
    keys = [filter_key(variant.name, stage) for stage, _ in FILTER_STAGES]
    active = [StepState(k, "running", job=facts.jobs[k], title=variant.title)
              for k in keys if k in facts.jobs and facts.jobs[k].active]
    if active:
        done += cancel_jobs(active, shell=shell)
    layout = Layout(root=facts.root, scan=facts.name, subdir=variant.name)
    targets = []
    for directory in layout.run_dirs():
        check_within(directory, [directory.parent])
        if directory.is_dir():
            targets.append(measure(directory, variant.name))
    remove(targets)
    done += [f"removed {t.path} ({t.files} files, {t.bytes / 1e9:.2f} GB)"
             for t in targets]
    forget_jobs(facts.config_path.parent, facts.name, keys)
    return done


#: Job key of the Paganin preview sweep; not a step.
PAGANIN_SWEEP = "paganin_sweep"


def paganin_sweep_job(values, *, row: int | None = None,
                      binning: int = 4) -> StageJob:
    """The GPU job reconstructing preview slices at each delta/beta,
    `mobato paganin-sweep`."""
    args = ["--values " + " ".join(f"{float(v):g}" for v in values),
            f"--binning {int(binning)}"]
    if row is not None:
        args.append(f"--row {int(row)}")
    return StageJob(PAGANIN_SWEEP, command="paganin-sweep", memory="128GB",
                    time="0-02:00:00", gpu=True, extra_args=" ".join(args))


def submit_paganin_sweep(facts: ScanFacts, settings: ClusterSettings, values, *,
                         row: int | None = None, binning: int = 4,
                         submit: Callable[..., str] | None = None) -> str:
    return _submit_job(facts, paganin_sweep_job(values, row=row,
                                                binning=binning),
                       settings, stage="paganin-sweep", submit=submit)


#: Job keys and row keys of volumes binned after the fact:
#: `bin:<run>:<binned channel>`.
BIN_PREFIX = "bin:"

#: Binning factors offered.
BIN_FACTORS = (2, 4, 8)


def bin_key(run: str, channel: str) -> str:
    return f"{BIN_PREFIX}{run}:{channel}"


@dataclasses.dataclass(frozen=True)
class BinSource:
    """A finished volume that can be binned: its label, run, config, signal
    and slice count."""

    label: str
    run: str
    config_path: Path
    signal: str
    slices: int

    @property
    def channel(self) -> str:
        from mobato.pipeline.reconstruct import VOLUMES
        return VOLUMES[self.signal]

    def directory(self, facts: ScanFacts) -> Path:
        return Layout(root=facts.root, scan=facts.name,
                      subdir=self.run).channel_dir(self.channel)


def _volume_label(facts: ScanFacts, run: str, signal: str) -> str:
    if run != facts.subdir:
        variant = next((v for v in facts.filters if v.name == run), None)
        return variant.title if variant is not None else run
    return {"phase": "Phase", **EXTRA_VOLUMES}[signal]


def bin_sources(facts: ScanFacts) -> list[BinSource]:
    """The volumes that are reconstructed, still at full resolution and not
    being written: the phase, attenuation, dark field and filtered
    attenuations."""
    if facts.config is None or facts.scan_type == "interlaced":
        return []
    from mobato.pipeline.reconstruct import VOLUMES
    expected = facts.reco_slices
    found = []
    runs = [(facts.subdir, facts.config_path, facts.counts,
             ("phase", *EXTRA_VOLUMES),
             ["reconstruct"] + [volume_key(s) for s in EXTRA_VOLUMES])]
    for variant in facts.filters:
        runs.append((variant.name, variant.config_path, variant.counts,
                     ("attenuation",),
                     [filter_key(variant.name, "reconstruct")]))
    for run, config_path, counts, signals, keys in runs:
        for signal, key in zip(signals, keys):
            present = counts.get(VOLUMES[signal], 0)
            job = facts.jobs.get(key)
            if not present or (expected and present < expected) or (
                    job is not None and job.active):
                continue
            found.append(BinSource(_volume_label(facts, run, signal), run,
                                   config_path, signal, present))
    return found


def binned_states(facts: ScanFacts) -> tuple[StepState, ...]:
    """Volumes binned after the fact, done or in a job, as rows under the
    reconstruction."""
    from mobato.pipeline.reconstruct import VOLUMES
    signals = {channel: signal for signal, channel in VOLUMES.items()}
    found: dict[str, tuple] = {}
    records = [(facts.subdir, facts.binned)] + [
        (v.name, v.binned) for v in facts.filters]
    for run, binned in records:
        for channel, entry in binned.items():
            found[bin_key(run, channel)] = (run, channel, entry)
    for key in facts.jobs:
        if key.startswith(BIN_PREFIX) and key not in found:
            _, run, channel = key.split(":", 2)
            found[key] = (run, channel, None)
    states = []
    for key, (run, channel, entry) in sorted(found.items()):
        source, _, factor = channel.rpartition("_b")
        label = _volume_label(facts, run, signals.get(source, "phase"))
        title = f"{label}, binned {factor}×"
        job = facts.jobs.get(key)
        if job is not None and job.active:
            state = StepState(key, "running", job.describe(), job)
        elif entry is not None and entry.get("complete"):
            detail = f"{entry.get('slices', '?')} slices"
            if entry.get("source_deleted"):
                detail += ", full resolution deleted"
            state = StepState(key, "done", detail, job)
        elif job is not None and job.failed:
            state = StepState(key, "failed", job.describe(), job)
        elif entry is not None:
            state = StepState(key, "partial", "incomplete", job)
        else:
            continue
        states.append(dataclasses.replace(state, title=title))
    return tuple(states)


def remove_binned(assessment: ScanAssessment, key: str, *,
                  shell: Callable[[str], list[str]] | None = None) -> list[str]:
    """Cancel a binning's job, delete the binned volume and its entry in
    binned_volumes.json."""
    from mobato.io.cleanup import check_within, measure, remove
    from mobato.pipeline.binning import forget_binned

    facts = assessment.facts
    _, run, channel = key.split(":", 2)
    done = []
    record = facts.jobs.get(key)
    if record is not None and record.active:
        done += cancel_jobs([StepState(key, "running", job=record,
                                       title=job_label(facts, key))],
                            shell=shell)
    layout = Layout(root=facts.root, scan=facts.name, subdir=run)
    directory = layout.channel_dir(channel)
    check_within(directory, [layout.run_dir()])
    if directory.is_dir():
        target = measure(directory, channel)
        remove([target])
        done.append(f"removed {target.path} ({target.files} files, "
                    f"{target.bytes / 1e9:.2f} GB)")
    forget_binned(layout.run_dir(), channel)
    forget_jobs(facts.config_path.parent, facts.name, [key])
    return done


def bin_job(source: BinSource, factor: int, *, delete_source: bool = False
            ) -> StageJob:
    """The CPU job binning `source`, `mobato bin-volume`."""
    from mobato.pipeline.reconstruct import binned_volume_channel
    args = f"--signal {source.signal} --factor {int(factor)}"
    if delete_source:
        args += " --delete-source"
    return StageJob(bin_key(source.run,
                            binned_volume_channel(factor, source.signal)),
                    command="bin-volume", memory="64GB", time="0-04:00:00",
                    extra_args=args)


def submit_bin(facts: ScanFacts, source: BinSource, factor: int,
               settings: ClusterSettings, *, delete_source: bool = False,
               submit: Callable[..., str] | None = None) -> str:
    """Submit the binning of `source` by `factor`. Returns the job id."""
    if factor < 2:
        raise ValueError("the binning factor must be 2 or more")
    return _submit_job(facts, bin_job(source, factor,
                                      delete_source=delete_source),
                       settings, stage="bin-volume", submit=submit,
                       config_path=source.config_path)


def resubmit_step(assessment: ScanAssessment, step: str,
                  settings: ClusterSettings, *,
                  submit: Callable[..., str] | None = None,
                  shell: Callable[[str], list[str]] | None = None
                  ) -> list[str]:
    """Submit `step` again while its job still runs, to take over the work of
    tasks that died.

    Each new task returns every projection without output to the task
    database, so the dead tasks' claims are taken over at once; projections
    the surviving tasks are working on may be done twice. Later steps queued
    on the old job (afterok) would never start, so they are cancelled.
    Returns what was done, one line per item.
    """
    done = []
    dependents = assessment.queued_after(step)
    if dependents:
        if shell is None:
            from mobato.execution.slurm import _shell as shell
        jobs = [state.job.job for state in dependents]
        shell(f"scancel {' '.join(jobs)}")
        done.append("cancelled " + ", ".join(
            f"{state.label.lower()} (job {state.job.job})"
            for state in dependents) + ", queued on the old job")
    record = assessment.step(step).job
    job = job_for(step, assessment.facts)
    tasks = int(job.array.split("-")[-1])
    if record is not None and record.failed_tasks:
        tasks = min(tasks, record.failed_tasks)
    job_id = submit_step(assessment, step, settings, submit=submit,
                         array=f"1-{tasks}")
    done.append(f"{STEP_LABELS[step].lower()} resubmitted as job {job_id} "
                f"({tasks} task(s))")
    return done


def to_cancel(assessment: ScanAssessment, step: str | None = None
              ) -> list[StepState]:
    """The steps whose jobs a cancel stops: `step`'s, with the later steps
    queued on it (they would never start); every active one when `step` has
    no active job or is None."""
    active = [s for s in assessment.steps if s.job is not None and s.job.active]
    # The volumes on request, with the stitching each may wait for.
    facts = assessment.facts
    active += [StepState(key, "running", job=facts.jobs[key])
               for signal in EXTRA_VOLUMES
               for key in (stitch_key(signal), volume_key(signal))
               if key in facts.jobs and facts.jobs[key].active]
    active += [StepState(key, "running", job=record,
                         title=f"{key.split(':')[1]} {key.split(':')[2]}")
               for key, record in facts.jobs.items()
               if key.startswith("filter:") and key.count(":") == 2
               and record.active]
    active += [s for s in binned_states(facts) if s.state == "running"]
    chosen = [s for s in active if s.step == step]
    if not chosen:
        return active
    queued = [s for s in assessment.queued_after(step) if s not in chosen]
    return chosen + queued


def cancel_jobs(states: list[StepState],
                shell: Callable[[str], list[str]] | None = None) -> list[str]:
    """scancel the jobs of `states`. Returns what was done, one line each."""
    jobs = sorted({state.job.job for state in states}, key=_job_number)
    if not jobs:
        return []
    if shell is None:
        from mobato.execution.slurm import _shell as shell
    shell(f"scancel {' '.join(jobs)}")
    return [f"cancelled {state.label.lower()} (job {state.job.job})"
            for state in states]


def submit_remaining(assessment: ScanAssessment, settings: ClusterSettings, *,
                     submit: Callable[..., str] | None = None
                     ) -> list[tuple[str, str]]:
    """Submit the next step and every later one, each waiting for the last.
    Returns (step, job id) pairs."""
    after = assessment.after
    submitted = []
    for step in assessment.remaining():
        if step == "config":
            break
        after = submit_step(assessment, step, settings, after=after,
                            submit=submit)
        submitted.append((step, after))
    return submitted


@dataclasses.dataclass(frozen=True)
class BatchTarget:
    """A scan that can take another scan's config."""

    assessment: ScanAssessment
    #: Why the scan may not be processed like the source; empty if it matches.
    differences: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return self.assessment.name

    @property
    def matches(self) -> bool:
        return not self.differences


def batch_targets(source: ScanAssessment,
                  assessments: Iterable[ScanAssessment]) -> list[BatchTarget]:
    """The scans `source`'s config can be applied to: those still without a
    config, not acquiring or unreadable. Each lists how it differs from the
    source in scan type, frame size and rotation."""
    kind = source.facts.scan_type
    shape = source.facts.geometry.frame_shape
    span = source.facts.geometry.angular_range
    targets = []
    for a in assessments:
        if a.name == source.name or a.next_step != "config" or a.blocked:
            continue
        differences = []
        if a.facts.scan_type != kind:
            differences.append(f"{SCAN_TYPES[a.facts.scan_type]}, not "
                               f"{SCAN_TYPES[kind]}")
        other = a.facts.geometry.frame_shape
        if shape and other and tuple(other) != tuple(shape):
            differences.append(f"frame {other[1]}×{other[0]}, not "
                               f"{shape[1]}×{shape[0]}")
        turned = a.facts.geometry.angular_range
        if span is not None and turned is not None and abs(turned - span) > 5:
            differences.append(f"{turned:.0f}°, not {span:.0f}°")
        targets.append(BatchTarget(a, tuple(differences)))
    return targets


def config_like(source, facts: ScanFacts, *, keep_axis: bool = False):
    """`source` (a RunConfig) for another scan of the same setup, as
    `mobato config-init --like` writes it: only the scan changes. The axis
    shift is reset, so the scan gets its own axis search, unless
    `keep_axis`."""
    config = source.replace(scan=source.scan.replace(
        path=raw_dir(facts.beamtime), name=facts.name))
    if not keep_axis:
        config = config.replace(recon=config.recon.replace(axis_shift_px=0.0))
    return config


def apply_config_to(source, targets: Iterable[ScanFacts], *,
                    keep_axis: bool = False) -> list[Path]:
    """Write `config_like(source, …)` for each scan; its background areas are
    the source's and count as checked. Returns the configs written."""
    from mobato.config import save_config

    written = []
    for facts in targets:
        path = config_path(facts.beamtime, facts.name)
        if path.exists():
            raise FileExistsError(f"{facts.name} already has {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        save_config(config_like(source, facts, keep_axis=keep_axis), path)
        mark_background_checked(facts.beamtime, facts.name)
        written.append(path)
    return written


def submit_configured(facts: ScanFacts, settings: ClusterSettings, *,
                      submit: Callable[..., str] | None = None
                      ) -> list[tuple[str, str]]:
    """Every step of a scan whose config was just written, each waiting for
    the last, up to the first blocked one; as `submit_remaining`."""
    fresh = assess(gather(facts.beamtime, facts.name, facts.loader,
                          geometry=facts.geometry))
    return submit_remaining(fresh, settings, submit=submit)


def reset_targets(facts: ScanFacts):
    """Everything processed for the scan: `processed/<scan>` and
    `scratch_cc/<scan>`, under the beamtime and under the config's results
    root if that differs. Measured, as `mobato.io.cleanup` targets."""
    from mobato.io.cleanup import UnsafeTarget, check_within, measure

    name = facts.name
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise UnsafeTarget(f"refusing to reset a scan named {name!r}")
    roots = [Path(facts.beamtime)]
    if facts.config is not None:
        root = Path(facts.config.output.root or facts.config.scan.path.parent)
        if root.resolve() != roots[0].resolve():
            roots.append(root)
    raw = raw_dir(facts.beamtime).resolve()

    targets = []
    for root in roots:
        for tree in ("processed", "scratch_cc"):
            parent = root / tree
            path = parent / name
            check_within(path, [parent])
            resolved = path.resolve()
            if resolved == raw or raw.is_relative_to(resolved):
                raise UnsafeTarget(f"{path} holds the raw data; refusing")
            if path.exists():
                targets.append(measure(path, tree))
    return targets


def reset_scan(assessment: ScanAssessment, *, keep_config: bool = False,
               shell: Callable[[str], list[str]] | None = None) -> list[str]:
    """Cancel the scan's active jobs and delete everything processed for it.

    With `keep_config` the config is written back afterwards, so the scan
    starts again from "config written". Returns what was done, one line per
    item. The scan is marked as resetting until it is done.
    """
    facts = assessment.facts
    # Shown as resetting meanwhile, in every window on this beamtime.
    mark_resetting(facts.beamtime, facts.name)
    try:
        return _reset(facts, keep_config=keep_config, shell=shell)
    finally:
        _unmark(facts.beamtime, "resetting", facts.name)


def _reset(facts: ScanFacts, *, keep_config: bool,
           shell: Callable[[str], list[str]] | None) -> list[str]:
    from mobato.io.cleanup import remove

    done = []
    active = sorted({record.job for record in facts.jobs.values()
                     if record.active})
    if active:
        if shell is None:
            from mobato.execution.slurm import _shell as shell
        shell(f"scancel {' '.join(active)}")
        done.append(f"cancelled job(s) {', '.join(active)}")

    config_text = None
    if keep_config and facts.config_path.is_file():
        config_text = facts.config_path.read_text()

    targets = reset_targets(facts)
    remove(targets)
    for target in targets:
        done.append(f"removed {target.path} ({target.files} files, "
                    f"{target.bytes / 1e9:.2f} GB)")

    if config_text is not None:
        facts.config_path.parent.mkdir(parents=True, exist_ok=True)
        facts.config_path.write_text(config_text)
        done.append(f"kept {facts.config_path}")
    return done


#: What a step wrote, by directory name in the run's directories: channels
#: under `processed/<scan>/<subdir>` and `scratch_cc/<scan>/<subdir>`, and
#: the stage names of its task databases and provenance records. The
#: eigenflats are the scan's `eigenflats/` cache.
STEP_OUTPUTS = {
    "retrieve": (r"dx|dy|T|df|f|df_pos|df_neg|phase", r"retrieve"),
    "stitch": (r".+_stitched", r"stitch(-.+)?"),
    "integrate": (r"Int_q", r"integrate"),
    "focus": (r"sweep_axis_shift", r"focus"),
    "reconstruct": (r"reco(_b\d+)?|t\d{3}", r"reconstruct(-reco_b\d+)?"),
    "reconstruct_attenuation": (r"reco_T(_b\d+)?", r"reconstruct-reco_T(_b\d+)?"),
    "reconstruct_darkfield": (r"reco_df(_b\d+)?", r"reconstruct-reco_df(_b\d+)?"),
}

#: Steps a step's reset can take along, those using its output.
RESETTABLE = ("prepare",) + tuple(STEP_OUTPUTS)


def step_targets(facts: ScanFacts, step: str):
    """The directories holding a step's output, measured. Raises
    UnsafeTarget for anything outside the scan's results."""
    from mobato.io.cleanup import check_within, measure

    layout = Layout(root=facts.root, scan=facts.name, subdir=facts.subdir)
    if step == "prepare":
        path = layout.scan_dir("eigenflats")
        check_within(path, [path.parent])
        return [measure(path, "eigenflats")] if path.is_dir() else []
    channels = re.compile(STEP_OUTPUTS[step][0])
    targets = []
    for run in layout.run_dirs():
        try:
            entries = sorted(run.iterdir())
        except OSError:
            continue
        for entry in entries:
            if (entry.is_dir() and not entry.is_symlink()
                    and channels.fullmatch(entry.name)):
                check_within(entry, [run])
                targets.append(measure(entry, entry.name))
    return targets


def later_steps(assessment: ScanAssessment, step: str) -> list[str]:
    """The steps after `step` that have output or a job to reset with it:
    the later steps, and with the phase's reconstruction or an earlier step
    the volumes on request."""
    if step not in STEPS:
        return []
    facts = assessment.facts
    later = [s for s in STEPS[STEPS.index(step) + 1:] if s in STEP_OUTPUTS]
    later += [volume_key(signal) for signal in EXTRA_VOLUMES]
    return [s for s in later
            if s in facts.jobs or any(True for _ in _outputs_present(facts, s))]


def _outputs_present(facts: ScanFacts, step: str):
    layout = Layout(root=facts.root, scan=facts.name, subdir=facts.subdir)
    channels = re.compile(STEP_OUTPUTS[step][0])
    for run in layout.run_dirs():
        try:
            yield from (e for e in run.iterdir()
                        if e.is_dir() and channels.fullmatch(e.name))
        except OSError:
            continue


def reset_step(assessment: ScanAssessment, steps: list[str], *,
               shell: Callable[[str], list[str]] | None = None) -> list[str]:
    """Undo `steps`: cancel their jobs and those queued on them, delete
    their output, task databases and provenance records, and forget their
    jobs. Resetting the axis search also sets `recon.axis_shift_px` to 0.
    The raw data and the config are kept. Returns what was done, a line each."""
    from mobato.io.cleanup import remove

    facts = assessment.facts
    keys = set(steps)
    for step in steps:
        if step.startswith("reconstruct_"):
            keys.add(stitch_key(step.removeprefix("reconstruct_")))
    done = []
    cancelling = [s for s in to_cancel(assessment)
                  if s.step in keys or any(s in assessment.queued_after(k)
                                           for k in keys if k in STEPS)]
    if cancelling:
        done += cancel_jobs(cancelling, shell=shell)

    for step in steps:
        targets = step_targets(facts, step)
        remove(targets)
        done += [f"removed {t.path} ({t.files} files, {t.bytes / 1e9:.2f} GB)"
                 for t in targets]
        if step == "prepare":
            continue
        stages = re.compile(STEP_OUTPUTS[step][1])
        run = Layout(root=facts.root, scan=facts.name,
                     subdir=facts.subdir).run_dir()
        records = []
        for directory, suffix in ((run / "tasks", ".db"),
                                  (run / "provenance", ".json")):
            try:
                entries = list(directory.iterdir())
            except OSError:
                continue
            for entry in entries:
                name = entry.name
                if suffix == ".db":
                    stage = name.split(".db")[0] if ".db" in name else None
                else:
                    stage = (name[:-len(suffix)].rsplit("-", 1)[0]
                             if name.endswith(suffix) else None)
                if stage is not None and stages.fullmatch(stage):
                    entry.unlink(missing_ok=True)
                    records.append(name)
        if records:
            done.append(f"removed {len(records)} task database and "
                        f"provenance file(s) of {STEP_LABELS[step].lower()}")
        if step == "focus" and facts.config_path.is_file():
            set_axis_shift(facts.config_path, 0.0)
            done.append("recon.axis_shift_px = 0")
    forgotten = forget_jobs(facts.config_path.parent, facts.name, keys)
    if forgotten:
        done.append(f"forgot the job(s) of {', '.join(sorted(forgotten))}")
    return done


def forget_jobs(directory: Path, scan: str, steps: Iterable[str]) -> list[str]:
    """Drop `steps` from `mobato_jobs.json` and `chain_<scan>.json`; the
    history stays. Returns the steps dropped."""
    steps = set(steps)
    dropped = set()
    for path in (Path(directory) / JOBS_NAME,
                 Path(directory) / f"chain_{scan}.json"):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        jobs = data.get("jobs", {})
        here = steps & set(jobs)
        if not here:
            continue
        for step in here:
            del jobs[step]
        dropped |= here
        temporary = path.with_name(path.name + ".partial")
        temporary.write_text(json.dumps(data, indent=1))
        temporary.replace(path)
    return sorted(dropped)


@dataclasses.dataclass(frozen=True)
class FocusSummary:
    """What `mobato focus` printed: the best shift, every score, warnings."""

    best: float | None = None
    scores: Mapping[float, float] = dataclasses.field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    applied: bool = False


_FOCUS_BEST = re.compile(r"best ([+-]?\d+(?:\.\d+)?) px")
_FOCUS_SCORE = re.compile(r"^\s+([+-]\d+\.\d+)\s+(\S+)(\s+<-)?\s*$")


def parse_focus_log(text: str) -> FocusSummary:
    """The axis search's result from its job log (`FocusResult.describe`)."""
    best, scores, warnings = None, {}, []
    for line in text.splitlines():
        match = _FOCUS_BEST.search(line)
        if match:
            # Each refinement prints its own block; the last one counts.
            best, scores, warnings = float(match.group(1)), {}, []
            continue
        match = _FOCUS_SCORE.match(line)
        if match:
            try:
                scores[float(match.group(1))] = float(match.group(2))
            except ValueError:
                pass
            continue
        if "WARNING:" in line:
            warnings.append(line.split("WARNING:", 1)[1].strip())
    return FocusSummary(best, scores, tuple(warnings),
                        "Wrote recon.axis_shift_px" in text)


def axis_previews(facts: ScanFacts) -> list[tuple[float, Path]]:
    """The axis search's preview slices, (shift, path), by shift."""
    directory = Layout(root=facts.root, scan=facts.name,
                       subdir=f"{facts.subdir}/sweep_axis_shift").run_dir()
    found = []
    try:
        paths = list(directory.glob("axis_shift_*.tif"))
    except OSError:
        return []
    for path in paths:
        try:
            found.append((float(path.stem[len("axis_shift_"):]), path))
        except ValueError:
            continue
    return sorted(found)


#: Job key of the stitch-offset search in mobato_jobs.json; not a step.
STITCH_SEARCH = "stitch_offset"


def needs_stitch_offset(assessment: ScanAssessment) -> bool:
    """Whether the scan waits for its stitch offset: double FOV, retrieved
    or retrieving, offset unset."""
    config = assessment.facts.config
    return (config is not None and assessment.facts.scan_type == "double"
            and config.stitch.offset_px is None
            and assessment.step("retrieve").state in ("done", "running", "partial"))


def stitch_offset_searchable(assessment: ScanAssessment) -> bool:
    """Whether the stitch offset can be searched now: it is needed and the
    retrieval is done. The search reconstructs rows of the retrieved
    projections over all angles, so a running retrieval is not enough."""
    return (needs_stitch_offset(assessment)
            and assessment.step("retrieve").state == "done")


# --------------------------------------------------------------------------- #
# whose turn it is
# --------------------------------------------------------------------------- #

#: Kinds of `Attention`: the user has to act; jobs run or queue (or the scan
#: is still being written) and nothing is needed meanwhile; nothing left to
#: do; not started, no config yet.
ATTENTION_KINDS = ("input", "running", "done", "new")


@dataclasses.dataclass(frozen=True)
class Attention:
    """Whose turn it is on a scan. `action` is the short instruction shown in
    the scan list, `reason` the sentence behind it, `step` the step row it
    concerns, if any."""

    kind: str
    action: str = ""
    reason: str = ""
    step: str | None = None

    @property
    def needs_input(self) -> bool:
        return self.kind == "input"


#: Steps whose output the preview window shows (`mobato.gui.preview.PANELS`).
PREVIEW_STEPS = ("prepare", "retrieve", "stitch", "integrate", "reconstruct")


def has_output(state: StepState) -> bool:
    """Whether a step or volume row has anything on disk to look at."""
    if state.state == "skipped":
        return False
    return state.state in ("done", "partial") or state.present > 0


def previewable(assessment: ScanAssessment) -> list[str]:
    """Steps and volume rows with output to preview, in list order."""
    steps = [s.step for s in assessment.steps
             if s.step in PREVIEW_STEPS and has_output(s)]
    return steps + [v.step for v in assessment.volumes if has_output(v)]


def has_failures(facts: ScanFacts) -> bool:
    """Whether any recorded job has tasks that ended without completing."""
    return any(record.failed_tasks or record.failed
               for record in facts.jobs.values())


def active_jobs(assessment: ScanAssessment) -> list[str]:
    """Job keys of the scan with a job pending or running: steps, volumes,
    filters, binnings and sweeps."""
    return [key for key, record in assessment.facts.jobs.items()
            if record.active]


def attention(assessment: ScanAssessment) -> Attention:
    """Whether the scan waits for the user, runs on its own, is done, or has
    not been started. Input the pipeline cannot go on without comes first;
    a job still running otherwise means nothing is needed yet."""
    a, facts = assessment, assessment.facts
    if facts.resetting:
        return Attention("running", "Being reset",
                         "the scan's output is being deleted")
    if facts.config_error:
        return Attention("input", "Fix the config",
                         f"{CONFIG_NAME} cannot be read: {facts.config_error}",
                         "config")
    if facts.config is None:
        if facts.acquiring:
            return Attention("running", "Acquiring",
                             "the scan is still being written")
        if facts.geometry.error:
            return Attention("input", "Check the raw data",
                             f"the scan cannot be opened: {facts.geometry.error}",
                             "config")
        return Attention("new", "Create config", "not started: no config yet",
                         "config")
    if facts.type_mismatch:
        return Attention("input", "Check the scan type", facts.type_mismatch,
                         "config")

    # Tasks that ended without completing need a resubmission.
    broken = a.resubmittable
    if broken is not None:
        return Attention("input", f"Resubmit {broken.label.lower()}",
                         f"{broken.job.failed_tasks} task(s) of "
                         f"{broken.label.lower()} ended without completing; "
                         f"resubmit them", broken.step)
    failed = [s for s in a.steps if s.state == "failed"]
    if failed:
        return Attention("input", f"Resubmit {failed[0].label.lower()}",
                         f"{failed[0].label.lower()} failed; see Failures, "
                         f"then resubmit", failed[0].step)

    stopped = [v for v in a.volumes if v.state == "failed"]
    if stopped:
        return Attention("input", f"Resubmit {stopped[0].label.lower()}",
                         f"{stopped[0].label.lower()} failed; see Failures, "
                         f"then resubmit", stopped[0].step)

    running = active_jobs(a)
    if needs_background(a):
        return Attention("input", "Choose background areas",
                         "the next step needs the background areas of the "
                         "projections", a.next_step)
    if needs_stitch_offset(a) and a.step("retrieve").state == "done":
        record = facts.jobs.get(STITCH_SEARCH)
        if record is not None and record.active:
            return Attention("running", "Offset sweep running",
                             "slices at candidate stitch offsets are being "
                             "reconstructed; then pick one", "stitch")
        return Attention("input", "Pick the stitch offset",
                         "choose the stitch offset from the guess and the "
                         "slices at candidate offsets", "stitch")
    focus = a.step("focus")
    reconstruct = a.step("reconstruct")
    if (focus.state == "done" and focus.job is not None
            and focus.job.completed
            and not facts.config.recon.axis_shift_px
            and reconstruct.state in ("todo", "partial", "failed")
            and not (reconstruct.job is not None and reconstruct.job.active)):
        return Attention("input", "Check the axis shift",
                         "the axis search wrote no shift: its peak was not "
                         "convincing. Choose one in Axis", "focus")

    if running:
        steps = [s for s in a.steps if s.state == "running"]
        label = (steps[0].label if steps else job_label(facts, running[0]))
        queued = (steps[0].job is not None
                  and set(steps[0].job.states) <= {"PENDING", "SUBMITTED"}
                  if steps else False)
        reason = (f"{label.lower()} {'queued' if queued else 'running'}; "
                  f"nothing needed until it ends")
        if a.blocked and a.next_step is not None:
            reason += f". Then: {a.blocked}"
        return Attention("running", f"{label} {'queued' if queued else 'running'}",
                         reason, steps[0].step if steps else None)
    if facts.acquiring:
        return Attention("running", "Acquiring",
                         "the scan is still being written")

    if a.next_step is not None:
        if a.blocked:
            return Attention("input", "Set the config",
                             a.blocked[0].upper() + a.blocked[1:], a.next_step)
        return Attention("input", a.next_label or STEP_ACTIONS[a.next_step],
                         f"submit {STEP_LABELS[a.next_step].lower()} to go on",
                         a.next_step)
    return Attention("done", "", "every step is done")


def stitch_search_job(*, around: float | None = None, axis_side: str | None = None,
                      half_range: float = 40.0, steps: int = 17,
                      row: int | None = None, channel: str = "T",
                      binning: int = 4) -> StageJob:
    """The GPU job reconstructing preview slices at candidate offsets,
    `mobato stitch-offset`; the guess first when `around` is given."""
    args = [f"--range {half_range:g}", f"--steps {int(steps)}",
            f"--channel {channel}", f"--binning {int(binning)}"]
    if around is not None:
        args.append(f"--around {around:.2f}")
    if axis_side:
        args.append(f"--axis-side {axis_side}")
    if row is not None:
        args.append(f"--row {int(row)}")
    return StageJob(STITCH_SEARCH, command="stitch-offset", memory="64GB",
                    time="0-02:00:00", gpu=True, extra_args=" ".join(args))


def submit_stitch_search(facts: ScanFacts, job: StageJob,
                         settings: ClusterSettings, *,
                         allocation: str | None = None,
                         submit: Callable[..., str] | None = None,
                         start: Callable[..., str] | None = None) -> str:
    """Submit the search and record it beside the config. Returns the job id.

    With `allocation`, a running job of the user's, the search runs as a step
    in it (`123.4`) and starts at once; otherwise it is queued."""
    from mobato.execution import slurm

    resources = resources_for(job, facts.name, settings)
    config = facts.config_path.resolve()
    script = slurm.build_script(config, resources, command=job.command,
                                extra_args=job.extra_args)
    path = slurm.write_script(script, config.parent,
                              name=f"submit_{STITCH_SEARCH}_{facts.name}.sh")
    if allocation:
        job_id = (start or start_in_allocation)(
            path, allocation, name=resources.job_name,
            log_dir=resources.resolved_log_dir())
    else:
        job_id = (submit or slurm.submit)(path)
    record_job(config.parent, STITCH_SEARCH, job_id, script=path)
    return job_id


@dataclasses.dataclass(frozen=True)
class Allocation:
    """A running interactive job of the user's on one GPU node."""

    job: str
    node: str
    time_left: str

    def describe(self) -> str:
        return (f"now, in job {self.job} on {self.node} "
                f"({self.time_left} left)")


def own_gpu_allocations(shell: Callable[[str], list[str]] | None = None
                        ) -> list[Allocation]:
    """The user's running interactive allocations (salloc, BatchFlag=0) of
    one GPU node. A step started in one runs at once, on its GPUs."""
    if shell is None:
        from mobato.execution.slurm import _shell as shell
    found = []
    try:
        lines = shell('squeue -u "$USER" -t RUNNING -h -o "%i|%N|%L|%D"')
        for line in lines:
            parts = line.strip().split("|")
            if len(parts) < 4 or "_" in parts[0] or parts[3] != "1":
                continue
            job, node, left = parts[:3]
            if "BatchFlag=0" not in " ".join(
                    shell(f"scontrol show job -o {job}")):
                continue
            match = re.search(r"AvailableFeatures=(\S+)",
                              " ".join(shell(f"scontrol show node -o {node}")))
            if match and "GPU" in match.group(1).split(","):
                found.append(Allocation(job, node, left))
    except Exception as exc:  # noqa: BLE001 - no SLURM here
        logger.debug("no allocations: %s", exc)
    return found


def _steps_of(allocation: str, shell: Callable[[str], list[str]]) -> set[int]:
    steps = set()
    for line in shell(f"sacct -j {allocation} -n -P -o JobID"):
        _, _, step = line.strip().partition(".")
        if step.isdigit():
            steps.add(int(step))
    return steps


def _detach(command: list[str]) -> None:
    import subprocess
    subprocess.Popen(command, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)


def start_in_allocation(script: Path, allocation: str, *, name: str,
                        log_dir: Path,
                        shell: Callable[[str], list[str]] | None = None,
                        launch: Callable[[list[str]], None] = _detach,
                        timeout_s: float = 30.0, poll_s: float = 0.5) -> str:
    """Run `script` as a step of `allocation` with srun, detached so that it
    outlives the GUI. Returns the step's id, `job.step`."""
    if shell is None:
        from mobato.execution.slurm import _shell as shell
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    before = _steps_of(allocation, shell)
    # The node may not see the GUI's working directory (e.g. a local /tmp).
    launch(["srun", f"--jobid={allocation}", "--overlap", "--ntasks=1",
            "--job-name", name, f"--chdir={Path(script).parent}",
            f"--output={log_dir / f'{name}-%J_1.out'}", "bash", str(script)])
    deadline = time.monotonic() + timeout_s
    while True:
        new = _steps_of(allocation, shell) - before
        if new:
            return f"{allocation}.{max(new)}"
        if time.monotonic() > deadline:
            raise RuntimeError(f"no step started in job {allocation} within "
                               f"{timeout_s:.0f} s")
        time.sleep(poll_s)


def job_details(job: str, shell: Callable[[str], list[str]] | None = None
                ) -> dict[str, str]:
    """State, node, partition and run time of a job, from sacct; empty if
    sacct does not know it."""
    if shell is None:
        from mobato.execution.slurm import _shell as shell
    try:
        allocation = "" if "." in str(job) else "-X "
        lines = shell(f"sacct -j {job} {allocation}-n -P "
                      f"-o State,NodeList,Partition,Elapsed")
    except Exception:  # noqa: BLE001 - no sacct here
        return {}
    for line in lines:
        parts = line.strip().split("|")
        if len(parts) >= 4 and parts[0]:
            return {"state": parts[0].split()[0], "node": parts[1],
                    "partition": parts[2], "elapsed": parts[3]}
    return {}


def last_log_line(job: str, settings: ClusterSettings) -> str:
    """The last line of a job's newest SLURM log, or ''."""
    directory = (Path(settings.log_dir) if settings.log_dir
                 else Path.home() / "slurm_logs")
    try:
        logs = sorted(directory.glob(f"*-{job}_*.out"),
                      key=lambda path: path.stat().st_mtime)
        if not logs:
            return ""
        with open(logs[-1], "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - 4096))
            lines = handle.read().decode(errors="replace").strip().splitlines()
    except OSError:
        return ""
    return lines[-1].strip() if lines else ""


def set_stitch_offset(config_path: Path, offset: float, axis_side: str) -> None:
    """Write `stitch.offset_px` and `stitch.axis_side` into the config."""
    from mobato.config import load_config, save_config
    config = load_config(config_path)
    save_config(config.replace(stitch=config.stitch.replace(
        offset_px=float(offset), axis_side=axis_side)), config_path)


def set_axis_shift(config_path: Path, value: float) -> None:
    """Write `recon.axis_shift_px` into the config."""
    from mobato.config import load_config, save_config
    config = load_config(config_path)
    save_config(config.replace(recon=config.recon.replace(
        axis_shift_px=float(value))), config_path)


def detect_areas(config, mode: str, progress=None):
    """`mobato background`'s detection on the raw scan: the illuminated
    field, the columns the sample passes through, the areas (for a double
    field of view, on the wider free side) and a preview, the minimum
    transmission over the sampled projections. Reads the flats of group 0
    and a few projections."""
    from mobato.loaders import create_loader
    from mobato.prep.background import detect_background

    loader = create_loader(config.scan.loader, config.scan.path,
                           config.scan.name, **config.scan.options)
    return detect_background(loader, config, fov_mode=mode,
                             progress=progress)


def side_strips(detection) -> dict[str, tuple[int, int] | None]:
    """The empty columns on each side of the sample, after the margin, as
    (start, stop); None for a side narrower than the minimum width."""
    from mobato.prep.background import MIN_WIDTH_PX

    x0, x1 = detection.illuminated_x
    if detection.sample_x is None:
        return {"left": None, "right": None}
    start, stop = detection.sample_x
    strips = {"left": (int(x0), int(start - detection.margin_px)),
              "right": (int(stop + detection.margin_px), int(x1))}
    return {side: strip if strip[1] - strip[0] >= MIN_WIDTH_PX else None
            for side, strip in strips.items()}


def area_changes(mode: str, rows: tuple[int, int],
                 left: tuple[int, int] | None, right: tuple[int, int] | None,
                 side: str | None = None, *,
                 left_rows: tuple[int, int] | None = None,
                 right_rows: tuple[int, int] | None = None) -> dict[str, object]:
    """Config changes (dotted keys) for background areas: both strips for a
    single field of view, the one on `side` for a double one. `left_rows`
    and `right_rows` give each strip its own rows; without them both have
    `rows`."""
    def bound(values):
        return [int(v) for v in values]

    for name, span in (("rows", rows), ("left rows", left_rows),
                       ("right rows", right_rows)):
        if span is not None and span[1] <= span[0]:
            raise ValueError(f"the {name} are empty")
    if mode == "double":
        if side not in ("left", "right"):
            raise ValueError("a double field of view needs a free side")
        strip = left if side == "left" else right
        if strip is None or strip[1] <= strip[0]:
            raise ValueError(f"the {side} strip is empty")
        other = "right" if side == "left" else "left"
        own = left_rows if side == "left" else right_rows
        return {"prep.background.fov_mode": "double",
                "prep.background.free_side": side,
                "prep.background.y": bound(own or rows),
                f"prep.background.{side}_x": bound(strip),
                f"prep.background.{other}_x": None,
                "prep.background.left_y": None,
                "prep.background.right_y": None}
    for name, strip in (("left", left), ("right", right)):
        if strip is None or strip[1] <= strip[0]:
            raise ValueError(f"the {name} strip is empty")
    return {"prep.background.fov_mode": "single",
            "prep.background.free_side": None,
            "prep.background.y": bound(rows),
            "prep.background.left_x": bound(left),
            "prep.background.right_x": bound(right),
            "prep.background.left_y": bound(left_rows) if left_rows else None,
            "prep.background.right_y": bound(right_rows) if right_rows else None}


def display_limits(image, low: float = 1, high: float = 99
                   ) -> tuple[float, float]:
    """Grey levels for black and white: percentiles of the finite pixels."""
    import numpy as np
    finite = np.asarray(image, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(finite, (low, high))
    return (float(lo), float(hi)) if hi > lo else (float(lo), float(lo) + 1)


def brighter_side(preview, columns: tuple[int, int], bin_factor: int,
                  share: float = 0.1) -> str:
    """The side whose outer `share` of `columns` transmits more: the likelier
    free side of an off-axis scan. `preview` is binned from column 0."""
    import numpy as np
    start, stop = (int(c) // bin_factor for c in columns)
    width = max(1, int((stop - start) * share))
    image = np.asarray(preview, dtype=float)
    left = np.nanmedian(image[:, start:start + width])
    right = np.nanmedian(image[:, max(start, stop - width):stop])
    return "left" if left >= right else "right"


def guessed_areas(frame_shape: tuple[int, int]
                  ) -> dict[str, tuple[int, int]]:
    """config-init's areas for a frame: (start, stop) of rows, left, right."""
    height, width = frame_shape
    return {"rows": (height // 8, height - height // 8),
            "left": (20, width // 10),
            "right": (width - width // 10, width - 20)}


def nearest_edge(x: float, y: float, edges: Mapping[str, tuple[str, int]]
                 ) -> str | None:
    """The edge nearest to the point (x, y): `edges` maps a name to its axis
    ("x" or "y") and position."""
    best, distance = None, float("inf")
    for name, (axis, position) in edges.items():
        d = abs((x if axis == "x" else y) - position)
        if d < distance:
            best, distance = name, d
    return best


def background_changes(detection, side: str) -> dict[str, object]:
    """Config changes for the detected strip on `side`, double FOV."""
    strip = side_strips(detection)[side]
    if strip is None:
        raise ValueError(f"the {side} side has too little empty beam")
    return area_changes("double", detection.illuminated_y,
                        strip if side == "left" else None,
                        strip if side == "right" else None, side)


def config_init_command(facts: ScanFacts, *, like: Path | None = None,
                        scan_type: str | None = None,
                        options: Mapping[str, object] | None = None,
                        python: str = sys.executable) -> list[str]:
    """`mobato config-init` writing the scan's config, from `like` if given.
    An interlaced scan is read with the interlaced loader; its `options`
    (period, flat_cycle) are passed on."""
    loader = facts.loader
    if scan_type == "interlaced":
        loader = INTERLACED_LOADER
    command = [python, "-m", "mobato.cli", "config-init", loader,
               str(raw_dir(facts.beamtime)), facts.name,
               "-o", str(facts.config_path)]
    for key, value in (options or {}).items():
        command += ["--option", f"{key}={value}"]
    if like is not None:
        command += ["--like", str(like)]
    return command


def apply_scan_type(config, scan_type: str, *, free_side: str = "right"):
    """`config` set up for `scan_type`, with reconstruction on.

    Double FOV enables stitching and keeps only the background area on
    `free_side`, the side free of sample; the stitch offset stays unset.
    """
    if scan_type not in SCAN_TYPES:
        raise ValueError(f"unknown scan type {scan_type!r}")
    background = config.prep.background
    stitch = config.stitch
    if scan_type == "double":
        stitch = stitch.replace(enabled=True)
        if background.fov_mode != "double":
            keep = {"left_x": background.left_x if free_side == "left" else None,
                    "right_x": background.right_x if free_side == "right"
                    else None}
            background = background.replace(fov_mode="double",
                                            free_side=free_side, **keep)
    else:
        stitch = stitch.replace(enabled=False)
        if background.fov_mode == "double":
            background = background.replace(fov_mode="single", free_side=None)
    return config.replace(
        prep=config.prep.replace(background=background), stitch=stitch,
        recon=config.recon.replace(enabled=True))


def config_templates(assessments: Iterable[ScanAssessment]) -> list[Path]:
    """Configs in the beamtime to start a new one from, newest first."""
    paths = [a.facts.config_path for a in assessments
             if a.facts.config is not None]
    return sorted(paths, key=lambda path: path.stat().st_mtime, reverse=True)


def log_files(assessment: ScanAssessment, step: str,
              settings: ClusterSettings) -> list[Path]:
    """The step's SLURM logs for its recorded job, newest first."""
    record = assessment.facts.jobs.get(step)
    if record is None:
        return []
    directory = (Path(settings.log_dir) if settings.log_dir
                 else Path.home() / "slurm_logs")
    # A filter's jobs are named after their first part, `filter`.
    pattern = f"{step.split(':')[0]}-{assessment.name[:16]}-{record.job}_*.out"
    try:
        found = list(directory.glob(pattern))
    except OSError:
        return []
    return sorted(found, key=lambda path: path.stat().st_mtime, reverse=True)


# --------------------------------------------------------------------------- #
# why tasks ended
# --------------------------------------------------------------------------- #

#: sacct columns read for tasks that ended without completing.
TASK_END_COLUMNS = "JobID,State,ExitCode,NodeList,Elapsed,Timelimit,ReqMem,MaxRSS"

#: Lines of a task's log kept for review.
TAIL_LINES = 40

#: Log lines that name the cause of a failure, most specific first.
_LOG_CAUSES = (
    (re.compile(r"CUDA out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation"),
     "GPU out of memory"),
    (re.compile(r"oom[-_ ]kill|Out Of Memory|MemoryError|Unable to allocate"),
     "out of memory"),
    (re.compile(r"No space left on device|Disk quota exceeded"), "disk full"),
    (re.compile(r"DUE TO TIME LIMIT"), "time limit"),
    (re.compile(r"DUE TO PREEMPTION"), "preempted"),
    (re.compile(r"Segmentation fault|Bus error|core dumped"), "crashed"),
)

_EXCEPTION = re.compile(r"^(?:[\w.]+\.)?\w*(?:Error|Exception|Interrupt)\b.*")


@dataclasses.dataclass(frozen=True)
class TaskEnd:
    """An array task that ended without completing, and why."""

    job: str
    task: str
    state: str
    exit_code: str = ""
    node: str = ""
    elapsed: str = ""
    time_limit: str = ""
    requested: str = ""
    #: Largest resident memory of the task's steps, as sacct reports it.
    max_rss: str = ""
    #: From the log: a recognised cause, and the last exception line.
    log_cause: str = ""
    error: str = ""
    log: Path | None = None
    tail: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return f"{self.job}_{self.task}"

    @property
    def count(self) -> int:
        """Tasks this entry stands for: sacct reports an array range that
        never started (`123_[1-100]`) as one line."""
        return _range_size(self.label)

    @property
    def started(self) -> bool:
        return (self.node not in ("", "None assigned")
                or self.elapsed not in ("", "00:00:00"))

    @property
    def memory(self) -> str:
        used, asked = _gigabytes(self.max_rss), _gigabytes(self.requested)
        if used is None:
            return f"{asked:g}G requested" if asked else ""
        return (f"{used:.1f}G of {asked:g}G" if asked
                else f"{used:.1f}G used")

    @property
    def cause(self) -> str:
        """In words: the state, sharpened by the log and the exit code."""
        state = self.state
        if state == "PREEMPTED" or self.log_cause == "preempted":
            return "preempted by a higher-priority job"
        if state == "TIMEOUT" or self.log_cause == "time limit":
            return f"time limit reached ({self.time_limit or 'limit unknown'})"
        if state == "OUT_OF_MEMORY" or self.log_cause == "out of memory":
            return "out of memory" + (f": {self.memory}" if self.memory else "")
        if state in ("NODE_FAIL", "BOOT_FAIL"):
            return f"node {self.node or '?'} failed"
        if state == "CANCELLED" and not self.started:
            return ("cancelled before it started"
                    + (f" ({self.error})" if self.error else ""))
        if state == "CANCELLED":
            return "cancelled" + (f" ({self.error})" if self.error else "")
        if self.log_cause:
            return self.log_cause + (f": {self.error}" if self.error else "")
        if self.error:
            return self.error
        code, _, signal = self.exit_code.partition(":")
        if signal not in ("", "0"):
            return f"killed by signal {signal}"
        return f"exit code {code}" if code else state.lower()

    @property
    def kind(self) -> str:
        """The cause without its details, for grouping."""
        return self.cause.split(":")[0].split(" (")[0]


def _gigabytes(text: str) -> float | None:
    """sacct memory (`63.8G`, `4000Mc`, `123456K`) in SLURM's G (GiB)."""
    match = re.match(r"^\s*([\d.]+)\s*([KMGT]?)", text or "")
    if not match:
        return None
    value = float(match.group(1))
    return value * {"": 2 ** -30, "K": 2 ** -20, "M": 2 ** -10, "G": 1.0,
                    "T": 2 ** 10}[match.group(2)]


def parse_task_ends(lines: Iterable[str]) -> list[TaskEnd]:
    """`sacct -n -P -o TASK_END_COLUMNS` output (with job steps) as the
    tasks that ended without completing. A task's memory is the largest of
    its steps'. An array range that never started (`123_[1-100]`, e.g.
    cancelled while pending) is one entry."""
    from mobato.execution.slurm import FINAL_STATES

    tasks: dict[str, dict[str, str]] = {}
    rss: dict[str, float] = {}
    for line in lines:
        parts = line.strip().split("|")
        if len(parts) < 8 or not parts[0]:
            continue
        task_id, _, step = parts[0].partition(".")
        if "_[" in task_id and step:
            continue
        used = _gigabytes(parts[7])
        if used is not None and used > rss.get(task_id, -1.0):
            rss[task_id] = used
            tasks.setdefault(task_id, {})["max_rss"] = parts[7]
        if step:
            continue
        entry = tasks.setdefault(task_id, {})
        words = parts[1].split()
        entry.update(state=words[0] if words else "", exit_code=parts[2],
                     node=parts[3], elapsed=parts[4], time_limit=parts[5],
                     requested=parts[6],
                     error=" ".join(words[1:]) if len(words) > 1 else "")
    ends = []
    for task_id, entry in tasks.items():
        state = entry.get("state", "")
        if state not in FINAL_STATES or state == "COMPLETED":
            continue
        job, _, task = task_id.partition("_")
        ends.append(TaskEnd(job=job, task=task or "0", state=state,
                            exit_code=entry.get("exit_code", ""),
                            node=entry.get("node", ""),
                            elapsed=entry.get("elapsed", ""),
                            time_limit=entry.get("time_limit", ""),
                            requested=entry.get("requested", ""),
                            max_rss=entry.get("max_rss", ""),
                            error=entry.get("error", "")))
    return sorted(ends, key=lambda end: (_job_number(end.job),
                                         int(end.task) if end.task.isdigit() else 0))


def read_log_cause(lines: Iterable[str]) -> tuple[str, str]:
    """A recognised cause in a task log, and its last exception line."""
    cause, error = "", ""
    for line in lines:
        text = line.strip()
        for pattern, name in _LOG_CAUSES:
            if not cause and pattern.search(text):
                cause = name
        if _EXCEPTION.match(text):
            error = text[:200]
    return cause, error


def _tail(path: Path, lines: int) -> list[str]:
    with open(path, "rb") as handle:
        handle.seek(0, 2)
        handle.seek(max(0, handle.tell() - 64 * 1024))
        return handle.read().decode(errors="replace").splitlines()[-lines:]


def step_jobs(facts: ScanFacts, step: str) -> list[str]:
    """Every job recorded for a step, oldest first: earlier submissions and
    resubmissions, and the current one."""
    jobs: list[str] = []
    path = facts.config_path.parent / JOBS_NAME
    if path.is_file():
        try:
            jobs = [str(job) for job in
                    json.loads(path.read_text()).get("history", {}).get(step, [])]
        except (OSError, ValueError, AttributeError) as exc:
            logger.debug("could not read %s: %s", path, exc)
    record = facts.jobs.get(step)
    if record is not None and record.job not in jobs:
        jobs.append(record.job)
    return sorted(set(jobs), key=_job_number)


#: Labels of jobs that are neither steps nor volumes.
JOB_LABELS = {STITCH_SEARCH: "Stitch-offset sweep",
              PAGANIN_SWEEP: "Paganin slices"}


def job_label(facts: ScanFacts, key: str) -> str:
    """A job key of mobato_jobs.json in words."""
    if key.startswith(BIN_PREFIX):
        state = next((s for s in binned_states(facts) if s.step == key), None)
        return state.label if state is not None else key
    if key.startswith("filter:"):
        variant = filter_of(facts, key)
        stage = key.split(":")[2] if key.count(":") >= 2 else ""
        title = variant.title if variant is not None else key.split(":")[1]
        return f"{title}, {STEP_LABELS.get(stage, stage).lower()}"
    return STEP_LABELS.get(key) or JOB_LABELS.get(key) or key


@dataclasses.dataclass(frozen=True)
class StepTiming:
    """The newest job of one step and how long it waited and ran."""

    step: str
    label: str
    job: str
    timing: object = None          # mobato.execution.timing.JobTiming


def step_timings(facts: ScanFacts, *,
                 shell: Callable[[str], list[str]] | None = None
                 ) -> list[StepTiming]:
    """Each recorded job's timing from sacct, steps in pipeline order, then
    the rest by job id. A job sacct no longer knows has no timing."""
    from mobato.execution.timing import query_timings

    timings = query_timings([r.job for r in facts.jobs.values()], shell)
    keys = sorted(facts.jobs, key=lambda key: (
        STEPS.index(key) if key in STEPS else len(STEPS),
        _job_number(facts.jobs[key].job)))
    return [StepTiming(key, job_label(facts, key), facts.jobs[key].job,
                       timings.get(facts.jobs[key].job.split("_")[0]))
            for key in keys]


def task_ends(facts: ScanFacts, step: str, settings: ClusterSettings, *,
              shell: Callable[[str], list[str]] | None = None,
              tail_lines: int = TAIL_LINES) -> list[TaskEnd]:
    """The step's tasks that ended without completing, over all its jobs,
    with what sacct and each task's log say about why."""
    jobs = step_jobs(facts, step)
    if not jobs:
        return []
    if shell is None:
        from mobato.execution.slurm import _shell as shell
    ends = parse_task_ends(shell(
        f"sacct -j {','.join(jobs)} -n -P -o {TASK_END_COLUMNS}"))
    directory = (Path(settings.log_dir) if settings.log_dir
                 else Path.home() / "slurm_logs")
    found = []
    for end in ends:
        if not end.started:
            found.append(end)
            continue
        try:
            logs = sorted(directory.glob(f"*-{end.job}_{end.task}.out"))
        except OSError:
            logs = []
        if not logs:
            found.append(end)
            continue
        try:
            tail = _tail(logs[-1], tail_lines)
        except OSError:
            found.append(dataclasses.replace(end, log=logs[-1]))
            continue
        cause, error = read_log_cause(tail)
        found.append(dataclasses.replace(
            end, log=logs[-1], tail=tuple(tail), log_cause=cause,
            error=error or end.error))
    return found


def summarize_ends(ends: Iterable[TaskEnd], *, node_minimum: int = 3) -> list[str]:
    """Counts per cause, most frequent first, and the nodes where at least
    `node_minimum` tasks ended."""
    ends = list(ends)
    kinds: dict[str, int] = {}
    nodes: dict[str, int] = {}
    for end in ends:
        kinds[end.kind] = kinds.get(end.kind, 0) + end.count
        if end.node and end.node not in ("None", "None assigned"):
            nodes[end.node] = nodes.get(end.node, 0) + end.count
    lines = [f"{count} {kind}" for kind, count in
             sorted(kinds.items(), key=lambda item: -item[1])]
    crowded = [f"{node} ({count})" for node, count in
               sorted(nodes.items(), key=lambda item: -item[1])
               if count >= node_minimum]
    if crowded and len(nodes) > 1:
        lines.append("on the same node: " + ", ".join(crowded))
    return lines


def shell_line(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


__all__ = [
    "STEPS", "STEP_LABELS", "STEP_ACTIONS", "ScanGeometry", "JobRecord",
    "ScanFacts", "StepState", "ScanAssessment", "ClusterSettings", "StageJob",
    "assess", "gather", "gather_beamtime", "stage_job", "submit_step",
    "submit_remaining", "config_init_command", "config_templates",
    "parse_sacct", "query_states", "read_job_records", "record_job",
    "count_eigenflat_groups", "log_files", "StepTiming", "step_timings",
    "job_label", "BinSource", "bin_sources", "binned_states", "submit_bin",
    "Attention", "attention", "ATTENTION_KINDS", "previewable", "has_output",
    "has_failures"
]
