"""The executor abstraction: run a function over many items, maybe in parallel.

    for result in executor.map(process_one, indices, shared={"flats": flats}):
        ...

`shared` holds large read-only data every call needs, such as the eigenflat
bases; each executor passes it to its workers once rather than per item.
"""

from __future__ import annotations

import dataclasses
import time
import traceback
from typing import Any, Callable, Iterable, Iterator, Mapping, Protocol, runtime_checkable


@dataclasses.dataclass(frozen=True)
class TaskResult:
    """Outcome of one item, successful or not.

    A failed item is returned rather than raised, so the rest of the batch
    continues. The error is stored as text so that it can be returned from a
    worker process.
    """

    item: Any
    value: Any = None
    error: str | None = None
    error_type: str | None = None
    traceback: str | None = None
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise RuntimeError(f"task {self.item!r} failed: {self.error_type}: {self.error}")


def run_one(fn: Callable[..., Any], item: Any, shared: Mapping[str, Any]) -> TaskResult:
    """Call `fn(item, **shared)`, timing it and returning failure as a result."""
    started = time.monotonic()
    try:
        value = fn(item, **shared)
    except Exception as exc:  # noqa: BLE001 - every failure becomes a result
        return TaskResult(
            item=item,
            error=str(exc),
            error_type=type(exc).__name__,
            traceback=traceback.format_exc(),
            duration_s=time.monotonic() - started,
        )
    return TaskResult(item=item, value=value, duration_s=time.monotonic() - started)


@runtime_checkable
class Executor(Protocol):
    """Runs a function over items, possibly in parallel.

    Implementations must:

    * call `fn(item, **shared)` for each item;
    * yield one `TaskResult` per item, never raising for a per-item failure;
    * broadcast `shared` once rather than per item.

    Only `SerialExecutor` yields in order; identify results by `item`.
    """

    name: str

    def map(
        self,
        fn: Callable[..., Any],
        items: Iterable[Any],
        *,
        shared: Mapping[str, Any] | None = None,
        desc: str = "",
    ) -> Iterator[TaskResult]:
        ...

    def close(self) -> None:
        ...
