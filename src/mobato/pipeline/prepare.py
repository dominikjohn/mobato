"""The prepare stage: decompose the flats once, for every later stage.

Each flat group is one unit of work, spread over local workers by the
executor and over processes by the task database, so the groups of a scan can
be decomposed by as many jobs as there are groups. The results go to the
eigenflat cache.

The stage is optional: without it, retrieval decomposes whatever the cache is
missing in-process. At the end each process waits until every group is on
disk, since retrieval matches each projection against all of them.
"""

from __future__ import annotations

import logging
import time

from mobato.config import RunConfig
from mobato.execution import get_executor
from mobato.execution.taskdb import TaskDatabase
from mobato.loaders import create_loader
from mobato.prep import Preparer
from mobato.prep.cache import EigenflatCache, cache_for
from mobato.prep.frames import average_darks
from mobato.prep.stack import PREVIEW_GROUP
from mobato.pipeline.retrieve import StageReport, _batches

logger = logging.getLogger(__name__)

#: How often to log while waiting for other processes, in seconds.
WAIT_REPORT_S = 60.0

#: How often to look at the cache while waiting.
WAIT_POLL_S = 5.0


def _decompose_one(group: int, *, loader, config: RunConfig, dark,
                   cache: EigenflatCache) -> dict:
    """Decompose one flat group and cache it. Module-level so a pool can
    pickle it."""
    basis = Preparer.decompose_group(loader, config.prep, dark, group)
    cache.write(group, basis)
    if group == PREVIEW_GROUP:
        cache.write_preview(group, basis)
    return {"group": group, "n_components": basis.n_components}


def run_preparation(config: RunConfig, indices=None) -> StageReport:
    """Decompose every flat group the cache is missing, or the groups in
    `indices`."""
    config.check_complete_for("prepare")
    started = time.monotonic()

    if not config.prep.use_eigenflats:
        raise ValueError(
            "prep.use_eigenflats is false, so there are no eigenflats to "
            "build; retrieval will use plain mean flats and needs no prepare "
            "stage")

    loader = create_loader(config.scan.loader, config.scan.path,
                           config.scan.name, **config.scan.options)
    logger.info("loader: %s", loader.describe())

    cache = cache_for(config, loader)
    if cache is None:
        raise ValueError(
            "prep.cache_eigenflats is false, so a prepare stage would "
            "decompose the flats and then discard them. Either turn it on, or "
            "drop this stage and let each run build its own bases")

    groups = list(range(loader.n_flat_groups)) if indices is None else list(indices)
    report = StageReport(stage="prepare", attempted=len(groups))

    todo = cache.missing(groups)
    report.skipped = len(groups) - len(todo)
    if report.skipped:
        logger.info("%d of %d flat group(s) already decomposed",
                    report.skipped, len(groups))

    database = _open_task_db(config, cache, todo)

    if todo:
        # Read once and shared with every worker.
        dark = average_darks(Preparer._clip(config.prep, loader.read_darks()))
        logger.info("dark: mean %.1f over %s", dark.mean(), dark.shape)

        executor = get_executor(config.execution.executor, config.execution.workers)
        shared = {"loader": loader, "config": config, "dark": dark, "cache": cache}

        from mobato.pipeline.retrieve import _Progress
        progress = _Progress("prepare", None if database is not None else len(todo))
        for batch in _batches(config, database, todo):
            logger.info("decomposing flat group(s) %s of %d",
                        ", ".join(str(group) for group in batch), len(todo))
            for result in executor.map(_decompose_one, batch, shared=shared,
                                       desc="eigenflats"):
                progress.tick()
                if result.ok:
                    report.succeeded += 1
                    if database is not None:
                        database.complete(result.item)
                else:
                    message = f"{result.error_type}: {result.error}"
                    report.failed.append((result.item, message))
                    if database is not None:
                        database.fail(result.item, message)
                    logger.warning("flat group %s failed: %s",
                                   result.item, result.error)
                    if result.traceback:
                        logger.debug("%s", result.traceback)
        executor.close()

    _wait_for_peers(config, cache, groups)

    report.duration_s = time.monotonic() - started
    _record(config, cache, report)
    logger.info("%s", report.summary())
    return report


def _open_task_db(config: RunConfig, cache: EigenflatCache,
                  todo) -> TaskDatabase | None:
    """The shared claim list, or None when running alone.

    Kept in the cache directory, so it is shared by every config with the
    same cache key.
    """
    if not config.execution.use_task_db:
        return None
    cache.directory.mkdir(parents=True, exist_ok=True)
    database = TaskDatabase(cache.directory / "tasks.db", todo)
    # Requeue groups the database records as done but which are not on disk.
    requeued = database.requeue(todo)
    if requeued:
        logger.info("%d group(s) marked done in the database are missing on "
                    "disk; requeued", requeued)
    return database


def _wait_for_peers(config: RunConfig, cache: EigenflatCache, groups) -> None:
    """Wait until every group is on disk, or raise naming those that are not.

    Waits only when processes share the work through the task database.
    """
    missing = cache.missing(groups)
    if not missing:
        return
    if not config.execution.use_task_db or not config.execution.wait_for_peers_s:
        logger.warning("%d flat group(s) still missing: %s",
                       len(missing), ", ".join(str(group) for group in missing))
        return

    deadline = time.monotonic() + config.execution.wait_for_peers_s
    logger.info("waiting up to %ds for %d group(s) being decomposed elsewhere",
                config.execution.wait_for_peers_s, len(missing))
    last_report = time.monotonic()

    while time.monotonic() < deadline:
        missing = cache.missing(groups)
        if not missing:
            logger.info("every flat group is now on disk")
            return
        if time.monotonic() - last_report >= WAIT_REPORT_S:
            logger.info("still waiting on %d group(s): %s", len(missing),
                        ", ".join(str(group) for group in missing))
            last_report = time.monotonic()
        time.sleep(WAIT_POLL_S)

    raise TimeoutError(
        f"{len(missing)} flat group(s) were not decomposed within "
        f"{config.execution.wait_for_peers_s}s: "
        f"{', '.join(str(group) for group in missing)}. Either a peer task "
        f"died - check the other array tasks' logs and requeue them - or "
        f"execution.wait_for_peers_s is too short for this frame size.")


def _record(config: RunConfig, cache: EigenflatCache, report) -> None:
    """Write the provenance record beside the cached bases."""
    from mobato import provenance
    provenance.record(cache.directory, "prepare", config, report=report)
