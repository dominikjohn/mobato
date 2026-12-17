"""Parallelism, and the shared task list that sits above it.

    from mobato.execution import get_executor

    executor = get_executor("serial")
    for result in executor.map(process_one, indices, shared={"flats": flats}):
        ...

`Executor` sets the parallelism within one process; `TaskDatabase` divides one
job between processes, such as SLURM array tasks. Each process runs an executor
over the tasks it claims.
"""

from mobato.execution.base import Executor, TaskResult, run_one
from mobato.execution.local import ProcessExecutor, SerialExecutor, get_executor
from mobato.execution.ray_executor import RayExecutor
from mobato.execution.taskdb import TaskDatabase

__all__ = [
    "Executor",
    "ProcessExecutor",
    "RayExecutor",
    "SerialExecutor",
    "TaskDatabase",
    "TaskResult",
    "get_executor",
    "run_one",
]
