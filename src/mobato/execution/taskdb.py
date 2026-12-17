"""A shared task list, so that many processes can divide one job.

Every SLURM array task opens the same SQLite file and claims tasks from it.
Claims are atomic, so no two processes get the same task. A claim is a lease:
a task claimed more than `lease_seconds` ago can be claimed again, so the
work of a process that died is picked up by the others.

The database keeps SQLite's default rollback journal, because WAL mode needs
shared memory, which network filesystems do not provide. Every write is one
transaction, so a hundred tasks starting at once take the lock a hundred
times, not once per row. An operation that finds the database locked beyond
`timeout`, or meets a disk I/O error of the shared filesystem, is retried,
with growing waits, for up to `patience` seconds.
"""

from __future__ import annotations

import contextlib
import logging
import os
import random
import socket
import sqlite3
import time
from pathlib import Path
from typing import Iterable, Iterator

logger = logging.getLogger(__name__)

UNPROCESSED = "unprocessed"
PROCESSING = "processing"
FINISHED = "finished"
FAILED = "failed"
STATES = (UNPROCESSED, PROCESSING, FINISHED, FAILED)

#: How long a claim is honoured before another process may take the task over.
DEFAULT_LEASE_SECONDS = 3600.0

#: How long an operation keeps retrying while the database is locked.
DEFAULT_PATIENCE_SECONDS = 900.0

#: Rows per statement in `requeue`, below SQLite's limit on parameters.
CHUNK = 500


#: Messages of errors that pass: lock contention, and the shared filesystem
#: failing a read or write under load.
TRANSIENT = ("locked", "busy", "disk i/o error")


def _is_transient(error: sqlite3.OperationalError) -> bool:
    message = str(error).lower()
    return any(word in message for word in TRANSIENT)


def worker_id() -> str:
    """Identifies the claiming process: host, pid and SLURM task, as
    `<job>_<array task>` or `<job>`, so a claim can be checked against what
    SLURM still runs."""
    array_job = os.environ.get("SLURM_ARRAY_JOB_ID")
    if array_job:
        slurm = f"{array_job}_{os.environ.get('SLURM_ARRAY_TASK_ID', '')}"
    else:
        slurm = os.environ.get("SLURM_JOB_ID")
    return f"{socket.gethostname()}:{os.getpid()}" + (f":{slurm}" if slurm else "")


def slurm_task_of(owner: str | None) -> str | None:
    """The SLURM task in a claim's owner (`<job>_<task>` or `<job>`), or
    None when it records none, or only an array index as older claims do."""
    if not owner:
        return None
    last = owner.rsplit(":", 1)[-1]
    if "_" in last and all(part.isdigit() for part in last.split("_", 1)):
        return last
    return last if last.isdigit() and len(last) >= 5 else None


class TaskDatabase:
    """A durable, shared to-do list of projection indices."""

    def __init__(self, path: str | Path, tasks: Iterable[int] | None = None, *,
                 timeout: float = 60.0,
                 lease_seconds: float = DEFAULT_LEASE_SECONDS,
                 patience: float = DEFAULT_PATIENCE_SECONDS):
        self.path = Path(path)
        self.timeout = timeout
        self.lease_seconds = lease_seconds
        self.patience = patience
        self.owner = worker_id()

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._create()
        if tasks is not None:
            self.add(tasks)

    # -- connection -------------------------------------------------------- #

    @contextlib.contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=self.timeout,
                                     isolation_level=None)
        try:
            yield connection
        finally:
            connection.close()

    def _run(self, operation, *, write: bool = False):
        """`operation(connection)`, in one transaction when `write`, retried
        while the database is locked."""
        deadline = time.monotonic() + self.patience
        attempt = 0
        while True:
            try:
                with self._connect() as connection:
                    if not write:
                        return operation(connection)
                    connection.execute("BEGIN IMMEDIATE")
                    try:
                        result = operation(connection)
                    except BaseException:
                        # SQLite may already have rolled back, e.g. after
                        # an I/O error.
                        if connection.in_transaction:
                            connection.execute("ROLLBACK")
                        raise
                    connection.execute("COMMIT")
                    return result
            except sqlite3.OperationalError as error:
                if not _is_transient(error) or time.monotonic() >= deadline:
                    raise
                attempt += 1
                wait = min(30.0, 0.5 * 2 ** attempt) * random.uniform(0.5, 1.5)
                wait = max(0.0, min(wait, deadline - time.monotonic()))
                log = logger.warning if attempt in (1, 5) or attempt % 10 == 0 else logger.debug
                log("task database %s: %s; retry %d in %.1f s",
                    self.path.name, error, attempt, wait)
                time.sleep(wait)

    def _create(self) -> None:
        def create(connection):
            connection.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id    INTEGER PRIMARY KEY,
                    state      TEXT NOT NULL,
                    owner      TEXT,
                    claimed_at REAL,
                    error      TEXT
                )
            """)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS tasks_state ON tasks (state, task_id)")

        self._run(create)

    # -- population -------------------------------------------------------- #

    def add(self, tasks: Iterable[int]) -> int:
        """Add tasks as unprocessed; existing tasks keep their state.

        Returns the number of tasks newly added.
        """
        rows = [(int(task), UNPROCESSED) for task in tasks]
        if not rows:
            return 0

        def add(connection):
            before = connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
            connection.executemany(
                "INSERT OR IGNORE INTO tasks (task_id, state) VALUES (?, ?)", rows)
            after = connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
            return after - before

        return self._run(add, write=True)

    # -- claiming ---------------------------------------------------------- #

    def claim(self) -> int | None:
        """Take the lowest-numbered available task, or None if there are none.

        Atomic: two workers calling this simultaneously get different tasks.
        """
        claimed = self.claim_many(1)
        return claimed[0] if claimed else None

    def claim_many(self, count: int) -> list[int]:
        """Take up to `count` available tasks in one transaction."""
        if count < 1:
            raise ValueError(f"count must be at least 1, got {count}")

        deadline = time.time() - self.lease_seconds

        def claim(connection):
            rows = connection.execute(
                """
                SELECT task_id, state, owner FROM tasks
                 WHERE state = ?
                    OR (state = ? AND (claimed_at IS NULL OR claimed_at < ?))
                 ORDER BY task_id ASC
                 LIMIT ?
                """,
                (UNPROCESSED, PROCESSING, deadline, count)).fetchall()
            if rows:
                placeholders = ",".join("?" * len(rows))
                connection.execute(
                    f"""UPDATE tasks
                           SET state = ?, owner = ?, claimed_at = ?
                         WHERE task_id IN ({placeholders})""",
                    [PROCESSING, self.owner, time.time(), *(row[0] for row in rows)])
            return rows

        rows = self._run(claim, write=True)
        tasks = [row[0] for row in rows]
        # A task still 'processing' here had an expired lease: its owner most
        # likely died.
        reclaimed = [(row[0], row[2]) for row in rows if row[1] == PROCESSING]

        if reclaimed:
            logger.warning(
                "reclaimed %d task(s) whose lease expired: %s",
                len(reclaimed),
                ", ".join(f"{task} (was {owner or 'unknown'})"
                          for task, owner in reclaimed))
        return tasks

    def claim_batches(self, count: int) -> "Iterator[list[int]]":
        """Claim `count` tasks at a time until none are left.

        Bounded batches spread the work across processes: N processes over M
        tasks take about M/N each, and a process that starts late still finds
        work. Choose `count` as the number of tasks the caller processes
        concurrently.
        """
        while True:
            batch = self.claim_many(count)
            if not batch:
                return
            yield batch

    # -- completion -------------------------------------------------------- #

    def complete(self, task_id: int) -> None:
        self._set_state(task_id, FINISHED)

    def fail(self, task_id: int, error: str | None = None) -> None:
        """Mark a task failed, keeping the error for the run report."""
        self._set_state(task_id, FAILED, error=error)

    def release(self, task_id: int) -> None:
        """Put a claimed task back, for another worker or a later pass."""
        self._set_state(task_id, UNPROCESSED)

    def _set_state(self, task_id: int, state: str, error: str | None = None) -> None:
        if state not in STATES:
            raise ValueError(f"state must be one of {STATES}, got {state!r}")
        row = (int(task_id), state, self.owner, time.time(), error)
        self._run(lambda connection: connection.execute(
            """INSERT INTO tasks (task_id, state, owner, claimed_at, error)
                    VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(task_id) DO UPDATE
                    SET state = excluded.state,
                        owner = excluded.owner,
                        error = excluded.error""", row), write=True)

    # -- inspection -------------------------------------------------------- #

    def state(self, task_id: int) -> str | None:
        row = self._run(lambda connection: connection.execute(
            "SELECT state FROM tasks WHERE task_id = ?", (int(task_id),)).fetchone())
        return row[0] if row else None

    def by_state(self, state: str) -> list[int]:
        if state not in STATES:
            raise ValueError(f"state must be one of {STATES}, got {state!r}")
        rows = self._run(lambda connection: connection.execute(
            "SELECT task_id FROM tasks WHERE state = ? ORDER BY task_id",
            (state,)).fetchall())
        return [row[0] for row in rows]

    def counts(self) -> dict[str, int]:
        """The number of tasks in each state."""
        rows = self._run(lambda connection: connection.execute(
            "SELECT state, COUNT(*) FROM tasks GROUP BY state").fetchall())
        counts = {state: 0 for state in STATES}
        counts.update({state: count for state, count in rows})
        return counts

    def claims(self) -> list[tuple[int, str | None]]:
        """(task, owner) of the tasks being processed."""
        rows = self._run(lambda connection: connection.execute(
            "SELECT task_id, owner FROM tasks WHERE state = ? ORDER BY task_id",
            (PROCESSING,)).fetchall())
        return [(row[0], row[1]) for row in rows]

    def release_claims(self, tasks: Iterable[int]) -> int:
        """Return the given tasks to unprocessed if they are still being
        processed. Returns how many were."""
        tasks = [int(task) for task in tasks]
        if not tasks:
            return 0

        def release(connection):
            changed = 0
            for start in range(0, len(tasks), CHUNK):
                chunk = tasks[start:start + CHUNK]
                placeholders = ",".join("?" * len(chunk))
                changed += connection.execute(
                    f"""UPDATE tasks SET state = ?, owner = NULL, claimed_at = NULL
                         WHERE task_id IN ({placeholders}) AND state = ?""",
                    [UNPROCESSED, *chunk, PROCESSING]).rowcount
            return changed

        return self._run(release, write=True)

    def stale(self) -> list[int]:
        """Tasks whose lease has expired."""
        deadline = time.time() - self.lease_seconds
        rows = self._run(lambda connection: connection.execute(
            """SELECT task_id FROM tasks
                WHERE state = ? AND (claimed_at IS NULL OR claimed_at < ?)
                ORDER BY task_id""", (PROCESSING, deadline)).fetchall())
        return [row[0] for row in rows]

    def errors(self) -> dict[int, str]:
        rows = self._run(lambda connection: connection.execute(
            "SELECT task_id, error FROM tasks WHERE state = ? AND error IS NOT NULL",
            (FAILED,)).fetchall())
        return dict(rows)

    def remaining(self) -> int:
        counts = self.counts()
        return counts[UNPROCESSED] + counts[PROCESSING]

    def requeue(self, tasks: Iterable[int], *,
                claimed: bool = True) -> int:
        """Return the given tasks to unprocessed: those finished or failed,
        and with `claimed` those another process holds too, which a new
        process thereby takes over at once.

        For tasks whose output is missing on disk. Returns the number of
        tasks that changed state.
        """
        tasks = [int(task) for task in tasks]
        if not tasks:
            return 0
        states = [FINISHED, FAILED] + ([PROCESSING] if claimed else [])
        marks = ",".join("?" * len(states))

        def requeue(connection):
            changed = 0
            for start in range(0, len(tasks), CHUNK):
                chunk = tasks[start:start + CHUNK]
                placeholders = ",".join("?" * len(chunk))
                changed += connection.execute(
                    f"""UPDATE tasks SET state = ?, owner = NULL, claimed_at = NULL,
                                         error = NULL
                         WHERE task_id IN ({placeholders}) AND state IN ({marks})""",
                    [UNPROCESSED, *chunk, *states]).rowcount
            return changed

        return self._run(requeue, write=True)

    def reset(self, states: Iterable[str] = (PROCESSING, FAILED)) -> int:
        """Return tasks in `states` to unprocessed. Returns how many."""
        states = list(states)
        placeholders = ",".join("?" * len(states))
        return self._run(lambda connection: connection.execute(
            f"""UPDATE tasks SET state = ?, owner = NULL, claimed_at = NULL,
                                 error = NULL
                 WHERE state IN ({placeholders})""",
            [UNPROCESSED, *states]).rowcount, write=True)

    def __iter__(self):
        """Claim tasks until none are left:

            for index in database:
                ...
        """
        while (task := self.claim()) is not None:
            yield task

    def __repr__(self) -> str:
        counts = self.counts()
        summary = ", ".join(f"{state}={counts[state]}" for state in STATES)
        return f"TaskDatabase({self.path.name}: {summary})"
