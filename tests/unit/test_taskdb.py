"""The shared task list: atomic claiming, leases, and disk as the truth."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from mobato.execution.taskdb import (
    FAILED,
    FINISHED,
    PROCESSING,
    UNPROCESSED,
    TaskDatabase,
)


@pytest.fixture
def database(tmp_path) -> TaskDatabase:
    return TaskDatabase(tmp_path / "tasks.db", range(10))


# --------------------------------------------------------------------------- #
# basics
# --------------------------------------------------------------------------- #

def test_new_tasks_start_unprocessed(database):
    assert database.counts()[UNPROCESSED] == 10


def test_claim_takes_the_lowest_first(database):
    assert database.claim() == 0
    assert database.claim() == 1


def test_claiming_marks_it_processing(database):
    task = database.claim()
    assert database.state(task) == PROCESSING


def test_claim_many(database):
    assert database.claim_many(4) == [0, 1, 2, 3]


def test_claim_returns_none_when_empty(tmp_path):
    empty = TaskDatabase(tmp_path / "e.db", [])
    assert empty.claim() is None
    assert empty.claim_many(5) == []


def test_claim_rejects_a_non_positive_count(database):
    with pytest.raises(ValueError, match="at least 1"):
        database.claim_many(0)


def test_iterating_drains_the_database(database):
    assert list(database) == list(range(10))
    assert database.claim() is None


def test_complete_and_fail(database):
    database.claim()
    database.complete(0)
    database.claim()
    database.fail(1, "boom")
    assert database.state(0) == FINISHED
    assert database.state(1) == FAILED
    assert database.errors() == {1: "boom"}


def test_release_puts_a_task_back(database):
    database.claim()
    database.release(0)
    assert database.state(0) == UNPROCESSED
    assert database.claim() == 0


def test_counts_and_remaining(database):
    database.claim_many(3)
    database.complete(0)
    counts = database.counts()
    assert counts[FINISHED] == 1 and counts[PROCESSING] == 2
    assert database.remaining() == 9


def test_by_state_rejects_an_unknown_state(database):
    with pytest.raises(ValueError, match="state must be one of"):
        database.by_state("nonsense")


def test_add_reports_how_many_were_new(database):
    assert database.add(range(10)) == 0        # all already present
    assert database.add(range(8, 14)) == 4     # 10..13


def test_add_does_not_reset_existing_state(database):
    database.claim()
    database.complete(0)
    database.add(range(10))
    assert database.state(0) == FINISHED


# --------------------------------------------------------------------------- #
# the guarantee that matters
# --------------------------------------------------------------------------- #

def test_concurrent_workers_never_get_the_same_task(tmp_path):
    """Two workers claiming at once must not both get the same projection.

    This is the whole reason the database exists: a hundred SLURM array tasks
    start whenever the scheduler feels like it, with no coordinator between
    them.
    """
    path = tmp_path / "race.db"
    TaskDatabase(path, range(200))

    def drain() -> list[int]:
        worker = TaskDatabase(path)
        claimed = []
        while (task := worker.claim()) is not None:
            claimed.append(task)
        return claimed

    with ThreadPoolExecutor(max_workers=8) as pool:
        batches = list(pool.map(lambda _: drain(), range(8)))

    everything = [task for batch in batches for task in batch]
    assert sorted(everything) == list(range(200))    # each exactly once
    assert len(everything) == len(set(everything))   # no duplicates


def test_a_second_database_object_sees_the_same_state(tmp_path):
    # Separate processes open their own connections to one file.
    path = tmp_path / "shared.db"
    first = TaskDatabase(path, range(5))
    first.claim()
    assert TaskDatabase(path).state(0) == PROCESSING


# --------------------------------------------------------------------------- #
# leases
# --------------------------------------------------------------------------- #

def test_a_claim_is_not_reissued_within_its_lease(tmp_path):
    database = TaskDatabase(tmp_path / "l.db", range(2), lease_seconds=3600)
    assert database.claim() == 0
    assert database.claim() == 1      # not 0 again


def test_an_expired_claim_is_reissued(tmp_path):
    """A node that dies mid-projection must not strand it forever.

    The legacy database had no way back from 'processing'; its workaround was
    to re-scan the output directory afterwards.
    """
    database = TaskDatabase(tmp_path / "l.db", range(2), lease_seconds=0.05)
    assert database.claim() == 0
    time.sleep(0.1)
    assert database.claim() == 0      # reclaimed


def test_reclaiming_is_logged_with_the_previous_owner(tmp_path, caplog):
    database = TaskDatabase(tmp_path / "l.db", range(1), lease_seconds=0.05)
    database.claim()
    time.sleep(0.1)
    database.claim()
    assert "reclaimed" in caplog.text


def test_stale_lists_expired_claims(tmp_path):
    database = TaskDatabase(tmp_path / "l.db", range(3), lease_seconds=0.05)
    database.claim_many(2)
    assert database.stale() == []
    time.sleep(0.1)
    assert database.stale() == [0, 1]


def test_finished_tasks_are_never_reclaimed(tmp_path):
    database = TaskDatabase(tmp_path / "l.db", range(2), lease_seconds=0.05)
    database.claim()
    database.complete(0)
    time.sleep(0.1)
    assert database.claim() == 1
    assert database.claim() is None


# --------------------------------------------------------------------------- #
# disk is the source of truth
# --------------------------------------------------------------------------- #

def test_requeue_undoes_a_finished_task(database):
    """A result deleted on disk must regenerate, not stay 'done' forever."""
    database.claim()
    database.complete(0)
    assert database.requeue([0]) == 1
    assert database.state(0) == UNPROCESSED


def test_requeue_leaves_already_unprocessed_tasks_alone(database):
    assert database.requeue([5]) == 0


def test_requeue_recovers_a_failed_task(database):
    database.claim()
    database.fail(0, "boom")
    database.requeue([0])
    assert database.state(0) == UNPROCESSED
    assert database.errors() == {}


def test_reset_returns_stuck_and_failed_tasks(database):
    database.claim_many(3)
    database.fail(0, "boom")
    assert database.reset() == 3          # one failed, two still processing
    assert database.counts()[UNPROCESSED] == 10


def test_repr_summarises_progress(database):
    database.claim()
    database.complete(0)
    assert "finished=1" in repr(database)


def test_claim_batches_divides_instead_of_taking_everything(tmp_path):
    """The defect this exists to prevent: `claim_many` hands over everything
    it is offered, so a task asking for the whole outstanding list would get
    every projection and the other array tasks would find nothing left."""
    from mobato.execution.taskdb import TaskDatabase

    database = TaskDatabase(tmp_path / "t.db", range(10))
    first = next(iter(database.claim_batches(3)))
    assert len(first) == 3

    # A second process, arriving while the first still holds its claim.
    other = TaskDatabase(tmp_path / "t.db")
    second = next(iter(other.claim_batches(3)))
    assert len(second) == 3
    assert not set(first) & set(second)


def test_claim_batches_stops_when_there_is_nothing_left(tmp_path):
    from mobato.execution.taskdb import TaskDatabase

    database = TaskDatabase(tmp_path / "t.db", range(5))
    claimed = []
    for batch in database.claim_batches(2):
        claimed.extend(batch)
        for task in batch:
            database.complete(task)

    assert sorted(claimed) == list(range(5))
    assert database.remaining() == 0


# --------------------------------------------------------------------------- #
# a locked database is waited for, not fatal
# --------------------------------------------------------------------------- #

def _hold_lock(path, seconds):
    """Hold the database's write lock from another connection for a while."""
    import sqlite3
    import threading

    locked = threading.Event()

    def hold():
        connection = sqlite3.connect(path, isolation_level=None)
        connection.execute("BEGIN EXCLUSIVE")
        locked.set()
        time.sleep(seconds)
        connection.execute("COMMIT")
        connection.close()

    thread = threading.Thread(target=hold)
    thread.start()
    locked.wait()
    return thread


def test_a_lock_held_beyond_the_timeout_is_waited_out(tmp_path, caplog):
    database = TaskDatabase(tmp_path / "t.db", range(5), timeout=0.05)
    thread = _hold_lock(database.path, 0.6)
    assert database.claim() == 0
    database.complete(0)
    thread.join()
    assert database.state(0) == FINISHED
    assert "is locked" in caplog.text


def test_a_lock_held_beyond_the_patience_is_an_error(tmp_path):
    import sqlite3
    database = TaskDatabase(tmp_path / "t.db", range(5), timeout=0.05,
                            patience=0.3)
    thread = _hold_lock(database.path, 1.0)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        database.claim()
    thread.join()


def test_many_tasks_opening_at_once_all_get_their_work(tmp_path):
    # Each opens the database with the whole list and requeues it, as every
    # array task of a stage does, with a short lock timeout.
    path = tmp_path / "t.db"
    tasks = list(range(3000))

    def worker(_):
        database = TaskDatabase(path, tasks, timeout=0.05)
        database.requeue([])
        claimed = []
        for batch in database.claim_batches(50):
            claimed.extend(batch)
            for task in batch:
                database.complete(task)
        return claimed

    with ThreadPoolExecutor(12) as pool:
        results = list(pool.map(worker, range(12)))
    claimed = [task for result in results for task in result]
    assert sorted(claimed) == tasks
    assert TaskDatabase(path).counts()[FINISHED] == len(tasks)


def test_requeue_takes_more_tasks_than_sqlite_takes_parameters(tmp_path):
    database = TaskDatabase(tmp_path / "t.db", range(40000))
    for task in database.claim_many(40000):
        database.complete(task) if task % 2 else None
    assert database.requeue(range(40000)) == 40000
    assert database.counts()[UNPROCESSED] == 40000


# --------------------------------------------------------------------------- #
# claims of tasks that have ended
# --------------------------------------------------------------------------- #

def test_owners_name_their_slurm_task(monkeypatch):
    from mobato.execution.taskdb import slurm_task_of, worker_id
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "25568597")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    assert worker_id().endswith(":25568597_3")
    assert slurm_task_of("max-wng1:123:25568597_3") == "25568597_3"
    assert slurm_task_of("max-wng1:123:25568597") == "25568597"
    assert slurm_task_of("max-wng1:123:5") is None          # no SLURM task id
    assert slurm_task_of("laptop:123") is None


def test_claims_of_ended_tasks_and_of_an_earlier_run_are_released(tmp_path, monkeypatch):
    from mobato.pipeline.retrieve import release_dead_claims
    database = TaskDatabase(tmp_path / "t.db", range(6))
    for task, owner in ((0, "a:1:900_1"), (1, "a:2:900_2"), (2, "a:3:5"),
                        (3, "a:4:901_1"), (4, "a:5:900_3")):
        database.owner = owner
        assert database.claim_many(1) == [task]
    # This process: SLURM task 900_3, requeued since its claim of task 4.
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "900")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    released = release_dead_claims(database, active={"900", "900_1", "900_3"})
    assert released == 3          # 900_2 and 901_1 ended; task 4 was ours
    held = dict(database.claims())
    assert set(held) == {0, 2}          # 900_1 runs; no task id: waits
    assert database.state(1) == database.state(3) == database.state(4) == UNPROCESSED


def test_an_io_error_inside_a_write_is_retried_not_masked(tmp_path):
    """SQLite rolls a transaction back itself after an I/O error; the retry
    must not trip over a second ROLLBACK, and the operation runs again."""
    import sqlite3
    database = TaskDatabase(tmp_path / "t.db", range(3), patience=5.0)
    calls = []

    def operation(connection):
        calls.append(1)
        if len(calls) == 1:
            connection.execute("ROLLBACK")
            raise sqlite3.OperationalError("disk I/O error")
        return connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]

    assert database._run(operation, write=True) == 3
    assert len(calls) == 2


def test_a_permanent_error_is_raised_as_it_is(tmp_path):
    import sqlite3
    database = TaskDatabase(tmp_path / "t.db", range(3), patience=5.0)

    def operation(connection):
        connection.execute("SELECT * FROM no_such_table")

    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        database._run(operation, write=True)


def test_a_slurm_task_does_not_take_over_its_siblings_claims(tmp_path, monkeypatch):
    """A late-starting array task must leave the projections running
    siblings hold; outside SLURM a rerun takes them over at once."""
    from types import SimpleNamespace
    from mobato.pipeline import retrieve

    layout = SimpleNamespace(run_dir=lambda: tmp_path)
    config = SimpleNamespace(execution=SimpleNamespace(use_task_db=True))
    first = retrieve._open_task_db(config, layout, "stitch", range(4), take_over=False)
    held = first.claim()
    monkeypatch.setattr(retrieve, "release_dead_claims", lambda database: 0)

    monkeypatch.setenv("SLURM_JOB_ID", "123")
    retrieve._open_task_db(config, layout, "stitch", range(4))
    assert first.state(held) == PROCESSING

    monkeypatch.delenv("SLURM_JOB_ID")
    retrieve._open_task_db(config, layout, "stitch", range(4))
    assert first.state(held) == UNPROCESSED
