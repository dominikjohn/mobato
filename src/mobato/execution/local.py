"""Executors that need only the standard library.

`SerialExecutor` runs in order in the calling process, with real tracebacks.
`ProcessExecutor` uses a process pool.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
from typing import Any, Callable, Iterable, Iterator, Mapping

from mobato.execution.base import Executor, TaskResult, run_one

logger = logging.getLogger(__name__)


class SerialExecutor:
    """A plain loop, in submission order; the default."""

    name = "serial"

    def map(
        self,
        fn: Callable[..., Any],
        items: Iterable[Any],
        *,
        shared: Mapping[str, Any] | None = None,
        desc: str = "",
    ) -> Iterator[TaskResult]:
        shared = shared or {}
        items = list(items)
        if desc:
            logger.info("%s: %d item(s), serial", desc, len(items))
        for item in items:
            yield run_one(fn, item, shared)

    def close(self) -> None:
        pass


# Each pool worker receives `shared` once, through the initialiser.
_SHARED: dict[str, Any] = {}


def _init_worker(shared: Mapping[str, Any]) -> None:
    global _SHARED
    _SHARED = dict(shared)


def _call_worker(payload: tuple[Callable[..., Any], Any]) -> TaskResult:
    fn, item = payload
    return run_one(fn, item, _SHARED)


def usable_cores() -> int:
    """The cores this process may run on: the SLURM allocation on a cluster
    node, rather than every core the node has."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1


class ProcessExecutor:
    """A process pool over one machine's cores.

    `fn` must be a module-level function, so that it can be pickled.
    """

    name = "process"

    def __init__(self, workers: int | None = None, start_method: str | None = None):
        self.workers = workers or usable_cores()
        # "fork" is unsafe with threaded libraries; the platform default is used
        # unless one is given.
        self.start_method = start_method

    def map(
        self,
        fn: Callable[..., Any],
        items: Iterable[Any],
        *,
        shared: Mapping[str, Any] | None = None,
        desc: str = "",
    ) -> Iterator[TaskResult]:
        shared = dict(shared or {})
        items = list(items)
        if not items:
            return

        workers = min(self.workers, len(items))
        if desc:
            logger.info("%s: %d item(s), %d process worker(s)", desc, len(items), workers)

        ctx = mp.get_context(self.start_method) if self.start_method else mp.get_context()
        with ctx.Pool(workers, initializer=_init_worker, initargs=(shared,)) as pool:
            payloads = [(fn, item) for item in items]
            # Unordered; each result carries its item.
            yield from pool.imap_unordered(_call_worker, payloads)

    def close(self) -> None:
        pass


def get_executor(name: str = "serial", workers: int | None = None) -> Executor:
    """Build an executor by name; Ray is imported only when chosen."""
    if name == "serial":
        return SerialExecutor()
    if name == "process":
        return ProcessExecutor(workers=workers)
    if name == "ray":
        from mobato.execution.ray_executor import RayExecutor
        return RayExecutor(workers=workers)
    raise ValueError(
        f"unknown executor {name!r}; expected one of: serial, process, ray")
