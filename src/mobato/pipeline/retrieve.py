"""The retrieval stage: raw projections in, signal channels on disk."""

from __future__ import annotations

import dataclasses
import logging
import os
import time

from mobato.config import RunConfig
from mobato.execution import get_executor
from mobato.execution.taskdb import TaskDatabase
from mobato.io.layout import Layout
from mobato.io.writers import get_writer
from mobato.loaders import create_loader
from mobato.prep import Preparer
from mobato.prep.cache import cache_for
from mobato.retrieval import create_backend

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class StageReport:
    """What a stage did, for logging and for the provenance record."""

    stage: str
    attempted: int = 0
    succeeded: int = 0
    skipped: int = 0
    failed: list[tuple[int, str]] = dataclasses.field(default_factory=list)
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        parts = [f"{self.stage}: {self.succeeded} done"]
        if self.skipped:
            parts.append(f"{self.skipped} already present")
        if self.failed:
            parts.append(f"{len(self.failed)} failed")
        parts.append(f"in {self.duration_s:.1f}s")
        return ", ".join(parts)


def _process_one(index: int, *, preparer: Preparer, backend, writer,
                 config: RunConfig, geometry=None) -> dict:
    """Prepare one projection, retrieve its signals and write them.

    Module-level so that a process pool can pickle it.
    """
    stack = preparer.prepare(index)

    # Written first, so a bad flat match shows before retrieval finishes.
    writer.write("attenuation", index, stack.transmission)

    extra = {}
    if getattr(backend, "needs_geometry", False):
        # Only backends that ask for it get the geometry.
        extra["geometry"] = geometry

    signals = backend(
        stack.sample, stack.reference,
        window=config.retrieval.window,
        darkfield=config.retrieval.darkfield,
        **extra,
        **config.retrieval.params)

    written = []
    for channel in _channels_to_write(backend, signals):
        writer.write(channel, index, signals[channel])
        written.append(channel)
    return {"index": index, "channels": sorted(written)}


def _channels_to_write(backend, signals: dict) -> list[str]:
    """The channels a backend declared in `signals`, checked against its output.

    Undeclared extra outputs are dropped. A missing declared channel raises,
    since the resume check would otherwise redo the projection on every run.
    """
    declared = tuple(getattr(backend, "signals", ()) or ())
    if not declared:
        return sorted(signals)

    absent = [channel for channel in declared if channel not in signals]
    if absent:
        raise KeyError(
            f"the {getattr(backend, 'name', backend)!r} backend declares "
            f"signals {list(declared)} but returned {sorted(signals)}; "
            f"{absent} are missing, and the resume check looks for them")

    extra = [channel for channel in signals if channel not in declared]
    if extra:
        logger.debug("%s also returned %s; not written, as it does not declare "
                     "them", getattr(backend, "name", backend), sorted(extra))
    return list(declared)


def build_context(config: RunConfig):
    """Loader, preparer, backend, layout, writer and geometry for a run."""
    config.check_complete_for("retrieve")

    loader = create_loader(config.scan.loader, config.scan.path, config.scan.name,
                           **config.scan.options)
    logger.info("loader: %s", loader.describe())

    metadata = loader.metadata().overridden_by(config.geometry)
    missing = metadata.missing()
    if missing:
        raise ValueError(
            f"geometry incomplete: {', '.join(missing)} is not recorded by the "
            f"scan and not set in the config. Set geometry.{missing[0]} in the "
            f"config.")
    logger.info("geometry: %s", metadata.describe())

    backend = create_backend(config.retrieval.backend)
    logger.info("backend: %s -> %s", backend.name, ", ".join(backend.signals))
    if hasattr(backend, "check"):
        # What it needs besides Python (a program, a GPU), before the first
        # projection is prepared rather than after every one.
        backend.check(**config.retrieval.params)

    root = config.output.root or config.scan.path.parent
    layout = Layout(root=root, scan=config.scan.name, subdir=config.results_subdir)
    _check_provenance(config, layout, "retrieve")
    writer = get_writer(config.output.writer, layout,
                        clip=_clip_for(config, backend),
                        min_valid_bytes=config.output.min_valid_bytes)

    # Eigenflat bases already in the cache are read; missing ones are built.
    cache = cache_for(config, loader)
    if cache is not None:
        logger.info("eigenflats: %s", cache.describe(loader.n_flat_groups))
    preparer = Preparer.build(loader, config.prep, cache=cache)
    return loader, preparer, backend, layout, writer, metadata


def _clip_for(config: RunConfig, backend) -> dict | None:
    """Per-channel output ranges: the defaults, overridden by the backend's,
    overridden by `output.clip`."""
    from mobato.io.writers import DEFAULT_CLIP

    recommended = getattr(backend, "clip", None)
    if not recommended and not config.output.clip:
        return None
    merged = dict(DEFAULT_CLIP)
    merged.update(recommended or {})
    merged.update(config.output.clip or {})
    return merged


def run_retrieval(config: RunConfig, indices=None) -> StageReport:
    """Run retrieval over `indices` (default: every projection).

    Projections already complete on disk are skipped and failures are retried
    `execution.retries` times. With `execution.use_task_db`, projections are
    claimed from a shared database, so any number of processes can run this
    call concurrently and cover the scan once between them.
    """
    started = time.monotonic()
    loader, preparer, backend, layout, writer, geometry = build_context(config)

    if indices is None:
        indices = list(range(loader.n_projections))
    indices = list(indices)

    report = StageReport(stage="retrieve", attempted=len(indices))
    channels = list(backend.signals)
    layout.ensure(channels + ["attenuation"])

    todo = writer.missing(channels, indices)
    report.skipped = len(indices) - len(todo)
    if report.skipped:
        logger.info("%d of %d projections already complete", report.skipped, len(indices))
    if not todo:
        report.duration_s = time.monotonic() - started
        _record_provenance(config, layout, "retrieve", report, geometry)
        return report

    executor = get_executor(config.execution.executor, config.execution.workers)
    shared = {"preparer": preparer, "backend": backend, "writer": writer,
              "config": config, "geometry": geometry}

    database = _open_task_db(config, layout, "retrieve", todo)
    _run_passes(config, executor, _process_one, shared, todo, report, database,
                "retrieval")

    executor.close()
    report.duration_s = time.monotonic() - started
    _record_provenance(config, layout, "retrieve", report, geometry)
    logger.info("%s", report.summary())
    return report


def _check_provenance(config: RunConfig, layout, stage: str) -> None:
    """Warn when this directory holds output written with other settings.

    The resume check compares filenames only.
    """
    from mobato import provenance

    try:
        changed = provenance.conflicts(layout.run_dir(), stage, config)
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not check provenance: %s", exc)
        return
    if not changed:
        return
    logger.warning(
        "%s has already been run here with different settings (%s). Existing "
        "output will be kept, not redone, so the directory would end up "
        "holding both. Set retrieval.subdir to give this run its own "
        "directory.",
        stage, "; ".join(f"{key}: {values[0]} vs {values[1]}"
                         for key, values in list(changed.items())[:4]))


def _record_provenance(config: RunConfig, layout, stage: str, report,
                       geometry=None) -> None:
    """Write the provenance record beside a stage's output."""
    from mobato import provenance
    provenance.record(layout.run_dir(), stage, config,
                      geometry=geometry, report=report)


def _active_slurm_tasks(jobs: set[str]) -> set[str] | None:
    """The tasks of `jobs` SLURM still has (pending, running, ...), as
    `<job>_<task>` and `<job>`; None if squeue cannot be asked."""
    from mobato.execution.slurm import _shell
    try:
        lines = _shell(f"squeue -h -r -o %i -j {','.join(sorted(jobs))}")
    except Exception:  # noqa: BLE001 - no squeue here, or it failed
        return None
    active = set()
    for line in lines:
        name = line.strip()
        if name:
            active.add(name)
            active.add(name.split("_")[0])
    return active


def release_dead_claims(database: TaskDatabase, active=None) -> int:
    """Release claims whose SLURM task has ended, or that this task made in
    an earlier run (before a requeue). `active` lists the SLURM tasks still
    there; by default squeue is asked. Claims that name no SLURM task are
    left to their lease."""
    from mobato.execution.taskdb import slurm_task_of, worker_id

    me = worker_id()
    mine = slurm_task_of(me)
    claims = [(task, owner, slurm_task_of(owner))
              for task, owner in database.claims()]
    named = {slurm for _, _, slurm in claims if slurm}
    if not named:
        return 0
    if active is None:
        active = _active_slurm_tasks({slurm.split("_")[0] for slurm in named})
        if active is None:
            return 0
    dead = [task for task, owner, slurm in claims
            if slurm and owner != me
            and (slurm == mine or slurm not in active)]
    return database.release_claims(dead)


def _open_task_db(config: RunConfig, layout, stage: str,
                  tasks, *, take_over: bool | None = None) -> TaskDatabase | None:
    """The shared claim list for this stage, or None when running alone.

    With `take_over`, tasks other processes hold are claimable again at once
    (a rerun takes over from dead processes, at the price of repeating what
    live ones are doing); without, only those of SLURM tasks that have ended,
    and the rest when their lease runs out. By default a SLURM task does not
    take over (its array siblings may still be working on their claims) and
    a process outside SLURM does."""
    if take_over is None:
        take_over = "SLURM_JOB_ID" not in os.environ
    if not config.execution.use_task_db:
        return None
    path = layout.run_dir() / "tasks" / f"{stage}.db"
    database = TaskDatabase(path, tasks)
    # The on-disk resume check decides what needs doing; requeue anything in
    # `tasks` the database records as finished.
    requeued = database.requeue(tasks, claimed=take_over)
    if not take_over:
        released = release_dead_claims(database)
        if released:
            logger.info("%d task(s) claimed by SLURM tasks that have ended are "
                        "free again", released)
    if requeued:
        logger.info("%d task(s) marked done in the database are missing on disk; "
                    "requeued", requeued)
    counts = database.counts()
    logger.info("task database %s: %s", path.name,
                ", ".join(f"{state} {count}" for state, count in counts.items()
                          if count))
    return database


#: How often a long stage says where it has got to.
PROGRESS_EVERY_S = 30.0


class _Progress:
    """Periodic progress logging for a long stage."""

    def __init__(self, label: str, total: int | None,
                 every: float = PROGRESS_EVERY_S):
        self.label = label
        self.total = total
        self.every = every
        self.done = 0
        self.started = time.monotonic()
        self.last = self.started

    def tick(self) -> None:
        self.done += 1
        now = time.monotonic()
        if now - self.last < self.every:
            return
        if self.total is not None and self.done >= self.total:
            return
        self.last = now
        rate = (now - self.started) / self.done
        if self.total is None:
            # With a shared task database, this process's share is unknown.
            logger.info("%s: %d done here, %.1fs each",
                        self.label, self.done, rate)
            return
        remaining = rate * max(self.total - self.done, 0)
        logger.info("%s: %d/%d, %.1fs each, about %s left",
                    self.label, self.done, self.total, rate,
                    _duration(remaining))


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _batches(config: RunConfig, database: TaskDatabase | None, todo):
    """The items this process should work on, one batch at a time.

    With a shared database, claims one batch per local worker at a time so
    that processes divide the work; otherwise yields the whole list.
    """
    if database is None:
        if todo:
            yield list(todo)
        return
    yield from database.claim_batches(max(1, config.execution.workers or 1))


def _run_passes(config: RunConfig, executor, worker, shared, todo,
                report: StageReport, database: TaskDatabase | None,
                label: str) -> None:
    """Run `worker` over `todo`, retrying failures and recording outcomes.

    Used by the retrieval and integration stages.
    """
    for attempt in range(config.execution.retries + 1):
        if attempt:
            logger.info("retry %d: %d item(s) left", attempt, len(todo))

        failures: dict[int, str] = {}
        attempted = 0
        # With a shared database this process does not know its own share.
        progress = _Progress(label, None if database is not None else len(todo))
        for batch in _batches(config, database, todo):
            attempted += len(batch)
            for result in executor.map(worker, batch, shared=shared,
                                       desc=f"{label} pass {attempt}"):
                progress.tick()
                if result.ok:
                    report.succeeded += 1
                    if database is not None:
                        database.complete(result.item)
                else:
                    message = f"{result.error_type}: {result.error}"
                    failures[result.item] = message
                    if database is not None:
                        database.fail(result.item, message)
                    logger.warning("projection %s failed: %s",
                                   result.item, result.error)
                    if result.traceback:
                        logger.debug("%s", result.traceback)

        if not attempted:
            # Nothing left to claim: the other processes have the rest.
            break

        todo = sorted(failures)
        report.failed = sorted(failures.items())
        if not todo:
            break
        if database is not None:
            # Release them so that a retry, here or elsewhere, can claim them.
            for index in todo:
                database.release(index)
