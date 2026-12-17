"""Running work over a Ray cluster.

`shared` is placed in Ray's object store once per batch and passed to each
task by reference. Results are yielded as they complete, not in order. A Ray
instance this process did not start is left running when it closes.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Iterable, Iterator, Mapping

from mobato.execution.base import TaskResult, run_one

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "the 'ray' executor needs Ray, which is not installed in this "
    "environment.\n  Install it with `pip install 'mobato[ray]'`, or use "
    "execution.executor 'process' to use the cores of one machine."
)


def _payload(fn: Callable[..., Any], item: Any, shared: Mapping[str, Any]):
    """Module-level so that Ray serialises it by reference."""
    return run_one(fn, item, shared)


class RayExecutor:
    """Spread work over a Ray cluster, or over one machine's cores.

    Parameters
    ----------
    workers
        CPUs for a local Ray instance started by this executor. Ignored when
        connecting to an existing cluster.
    address
        Cluster to connect to. None uses `RAY_ADDRESS` if set, and otherwise
        starts a local instance.
    """

    name = "ray"

    def __init__(self, workers: int | None = None, address: str | None = None):
        self.workers = workers
        self.address = address
        self._started_it = False

    def _connect(self):
        try:
            import ray
        except ImportError as exc:
            raise ImportError(f"{exc}.\n  {INSTALL_HINT}") from exc

        if ray.is_initialized():
            return ray

        address = self.address or os.environ.get("RAY_ADDRESS")
        options: dict[str, Any] = {"ignore_reinit_error": True}
        if address:
            options["address"] = address
        elif self.workers:
            options["num_cpus"] = self.workers

        ray.init(**options)
        # Shut down on close only if this process started it.
        self._started_it = True
        resources = ray.cluster_resources()
        logger.info("ray: %s, %.0f CPU(s)", address or "local instance",
                    resources.get("CPU", 0))
        return ray

    def map(
        self,
        fn: Callable[..., Any],
        items: Iterable[Any],
        *,
        shared: Mapping[str, Any] | None = None,
        desc: str = "",
    ) -> Iterator[TaskResult]:
        items = list(items)
        if not items:
            return

        ray = self._connect()

        # Once per batch.
        handle = ray.put(dict(shared or {}))
        remote = ray.remote(_payload)

        if desc:
            logger.info("%s: %d item(s) over ray", desc, len(items))

        pending = [remote.remote(fn, item, handle) for item in items]
        while pending:
            done, pending = ray.wait(pending, num_returns=1)
            try:
                yield ray.get(done[0])
            except Exception as exc:  # noqa: BLE001
                # A worker that died (out of memory, node lost) rather than a
                # task that raised.
                logger.warning("a ray task was lost: %s: %s",
                               type(exc).__name__, exc)
                yield TaskResult(item=None, error=str(exc),
                                 error_type=type(exc).__name__)

    def close(self) -> None:
        if not self._started_it:
            return
        import ray

        if ray.is_initialized():
            ray.shutdown()
        self._started_it = False
