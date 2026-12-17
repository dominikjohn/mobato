"""How long a scan's SLURM jobs waited and ran, from sacct.

Per job: when it was submitted, when its first task started and its last
ended, and how long each task ran. Waiting for a dependency counts as queued.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import logging
import statistics
from typing import Callable, Iterable

logger = logging.getLogger(__name__)

COLUMNS = "JobID,State,Submit,Start,End,ElapsedRaw"

#: States of a task that has not started.
WAITING = frozenset({"PENDING", "REQUEUED", "CONFIGURING"})


def _time(text: str) -> dt.datetime | None:
    text = text.strip()
    if not text or text in ("Unknown", "None", "N/A"):
        return None
    try:
        return dt.datetime.fromisoformat(text)
    except ValueError:
        return None


@dataclasses.dataclass(frozen=True)
class JobTiming:
    """One job's tasks: counts, first start, last end, run time per task."""

    job: str
    tasks: int = 0
    states: dict = dataclasses.field(default_factory=dict)
    submitted: dt.datetime | None = None
    started: dt.datetime | None = None
    #: Last task's end; None while a task waits or runs.
    ended: dt.datetime | None = None
    #: Seconds each started task ran, or has run so far.
    task_seconds: tuple[float, ...] = ()

    @property
    def finished(self) -> bool:
        return self.ended is not None

    @property
    def queued_s(self) -> float | None:
        """Submission to the first task's start."""
        if self.submitted is None or self.started is None:
            return None
        return max((self.started - self.submitted).total_seconds(), 0.0)

    def wall_s(self, now: dt.datetime | None = None) -> float | None:
        """First task's start to the last one's end, or to now while it
        runs."""
        if self.started is None:
            return None
        end = self.ended or now or dt.datetime.now()
        return max((end - self.started).total_seconds(), 0.0)

    @property
    def median_task_s(self) -> float | None:
        return statistics.median(self.task_seconds) if self.task_seconds else None

    @property
    def max_task_s(self) -> float | None:
        return max(self.task_seconds) if self.task_seconds else None

    @property
    def total_task_s(self) -> float:
        """Run time summed over the tasks, i.e. allocation time per task slot."""
        return float(sum(self.task_seconds))


def _range_size(job_id: str) -> int:
    if "_[" not in job_id:
        return 1
    spec = job_id.split("_[", 1)[1].rstrip("]").split("%")[0]
    total = 0
    for part in spec.split(","):
        if "-" in part:
            first, _, last = part.partition("-")
            try:
                total += int(last) - int(first) + 1
            except ValueError:
                total += 1
        elif part:
            total += 1
    return max(total, 1)


def parse_timings(lines: Iterable[str]) -> dict[str, JobTiming]:
    """`sacct -X -n -P -o JobID,State,Submit,Start,End,ElapsedRaw` output,
    per job; array tasks count towards their job."""
    rows: dict[str, list] = {}
    for line in lines:
        parts = line.strip().split("|")
        if len(parts) < 6 or not parts[0]:
            continue
        job = parts[0].split("_")[0].split("+")[0].split(".")[0]
        rows.setdefault(job, []).append(parts)

    found = {}
    for job, entries in rows.items():
        states: dict[str, int] = {}
        submitted, starts, ends, seconds = [], [], [], []
        open_tasks = False
        tasks = 0
        for job_id, state, submit, start, end, elapsed in entries[:]:
            state = state.split()[0] if state.strip() else "UNKNOWN"
            count = _range_size(job_id)
            tasks += count
            states[state] = states.get(state, 0) + count
            if (moment := _time(submit)) is not None:
                submitted.append(moment)
            began, finished = _time(start), _time(end)
            if state in WAITING or began is None:
                open_tasks = True
                continue
            starts.append(began)
            if finished is None:
                open_tasks = True
            else:
                ends.append(finished)
            try:
                seconds.append(float(elapsed))
            except ValueError:
                pass
        found[job] = JobTiming(
            job=job, tasks=tasks, states=states,
            submitted=min(submitted) if submitted else None,
            started=min(starts) if starts else None,
            ended=None if open_tasks or not ends else max(ends),
            task_seconds=tuple(seconds))
    return found


def query_timings(jobs: Iterable[str],
                  shell: Callable[[str], list[str]] | None = None
                  ) -> dict[str, JobTiming]:
    """Timing of each job, in one sacct call. Empty without sacct."""
    jobs = sorted({str(job).split("_")[0] for job in jobs if job})
    if not jobs:
        return {}
    if shell is None:
        from mobato.execution.slurm import _shell as shell
    try:
        lines = shell(f"sacct -j {','.join(jobs)} -X -n -P -o {COLUMNS}")
    except Exception as exc:  # noqa: BLE001 - no sacct here, or it failed
        logger.debug("sacct failed: %s", exc)
        return {}
    return parse_timings(lines)


def duration(seconds: float | None) -> str:
    """"2 h 05 min", "4 min 12 s", "38 s"; "" for None."""
    if seconds is None:
        return ""
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{secs} s"


__all__ = ["JobTiming", "parse_timings", "query_timings", "duration", "COLUMNS"]
