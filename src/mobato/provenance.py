"""Records of what produced a results directory.

Every stage writes, in `<results>/provenance/`:

`<stage>-<hash>.json`
    The full config, the geometry used and the software versions, named by a
    hash of the config. A rerun with the same settings overwrites its record;
    one with different settings adds another, so two records in a directory
    mean that two configurations wrote to it.

`runs.jsonl`
    One line per invocation: stage, host, time and counts. Appended without a
    lock by concurrent array tasks; malformed lines are skipped when read.

`mobato provenance` reads them.
"""

from __future__ import annotations

import dataclasses
import getpass
import hashlib
import json
import logging
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Subdirectory of the run directory holding the records.
PROVENANCE_DIR = "provenance"

#: The per-invocation log.
RUN_LOG = "runs.jsonl"

#: Length of the config hash in record filenames.
HASH_LENGTH = 8


def config_hash(config: Any) -> str:
    """A short hash of a config's contents, independent of key order."""
    data = json.dumps(_plain(config.to_dict()), sort_keys=True, default=str)
    return hashlib.sha256(data.encode()).hexdigest()[:HASH_LENGTH]


def record(run_dir: str | Path, stage: str, config: Any, *,
           geometry: Any = None, report: Any = None,
           extra: dict[str, Any] | None = None) -> Path | None:
    """Write the record for one stage invocation and return it.

    Never raises: a failure is logged, and the stage's results stand.
    """
    try:
        return _record(Path(run_dir), stage, config, geometry, report, extra)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        logger.warning("could not write the provenance record: %s: %s",
                       type(exc).__name__, exc)
        return None


def _record(run_dir: Path, stage: str, config: Any, geometry, report,
            extra) -> Path:
    directory = run_dir / PROVENANCE_DIR
    directory.mkdir(parents=True, exist_ok=True)

    digest = config_hash(config)
    path = directory / f"{stage}-{digest}.json"

    entry = {
        "stage": stage,
        "config_hash": digest,
        "written": _now(),
        "mobato": _versions(),
        "environment": _environment(),
        "config": _plain(config.to_dict()),
    }
    if geometry is not None:
        entry["geometry"] = _geometry(geometry)
    if extra:
        entry["extra"] = _plain(extra)

    _write_atomic(path, json.dumps(entry, indent=2, default=str))
    _append_run(directory / RUN_LOG, stage, digest, report)
    logger.debug("provenance: %s", path)
    return path


def read(run_dir: str | Path) -> list[dict]:
    """Every config record in a results directory, newest first."""
    directory = Path(run_dir) / PROVENANCE_DIR
    records = []
    for path in sorted(directory.glob("*.json")):
        try:
            records.append(json.loads(path.read_text()))
        except (OSError, ValueError) as exc:
            logger.warning("skipping unreadable record %s: %s", path.name, exc)
    return sorted(records, key=lambda entry: entry.get("written", ""),
                  reverse=True)


def read_runs(run_dir: str | Path, limit: int | None = None) -> list[dict]:
    """The invocation log, newest last. Malformed lines are skipped."""
    path = Path(run_dir) / PROVENANCE_DIR / RUN_LOG
    if not path.exists():
        return []
    entries = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except ValueError:
            # Concurrent appends on a network filesystem can interleave.
            continue
    return entries[-limit:] if limit else entries


#: Config sections that change how a run executes but not what it computes.
BENIGN_SECTIONS = ("execution",)


def conflicts(run_dir: str | Path, stage: str, config: Any) -> dict[str, list]:
    """Settings in which earlier runs in this directory differ from `config`.

    The resume check compares filenames only; this catches output written
    with different settings.
    """
    digest = config_hash(config)
    earlier = [entry for entry in read(run_dir)
               if entry.get("stage") == stage
               and entry.get("config_hash") != digest]
    if not earlier:
        return {}

    mine = {"config": _plain(config.to_dict())}
    changed = differences([mine, *earlier])
    return {key: values for key, values in changed.items()
            if not key.startswith(BENIGN_SECTIONS)}


def differences(records: list[dict]) -> dict[str, list]:
    """Config fields that differ between records, as {path: [values]}."""
    if len(records) < 2:
        return {}
    flattened = [_flatten(entry.get("config", {})) for entry in records]
    keys = sorted(set().union(*(set(flat) for flat in flattened)))
    changed = {}
    for key in keys:
        values = [flat.get(key) for flat in flattened]
        if any(value != values[0] for value in values[1:]):
            changed[key] = values
    return changed


# --------------------------------------------------------------------------- #
# the pieces
# --------------------------------------------------------------------------- #

def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": platform.python_version()}
    try:
        from mobato import __version__
        versions["version"] = __version__
    except Exception:  # noqa: BLE001
        versions["version"] = "unknown"
    versions["commit"] = _git_commit()
    for name in ("numpy", "scipy", "h5py", "tifffile", "UMPA"):
        module = sys.modules.get(name)
        if module is not None:
            versions[name] = getattr(module, "__version__", "unknown")
    return versions


def _git_commit() -> str | None:
    """The git commit of the running mobato, when it is a git checkout."""
    root = Path(__file__).resolve().parent.parent.parent
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "describe", "--always", "--dirty"],
            capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _environment() -> dict[str, Any]:
    environment = {
        "host": socket.gethostname(),
        "user": _user(),
        "platform": platform.platform(),
        "cwd": os.getcwd(),
    }
    # SLURM identifiers, to match a record to its cluster log.
    for variable in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID",
                     "SLURM_ARRAY_TASK_ID"):
        value = os.environ.get(variable)
        if value:
            environment[variable.lower()] = value
    return environment


def _user() -> str:
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001 - no password entry in some containers
        return "unknown"


def _geometry(geometry: Any) -> dict[str, Any]:
    """The geometry used: the config's values, completed from the scan."""
    fields = ("energy_ev", "pixel_size_m", "propagation_distance_m",
              "max_angle_deg", "source")
    return {name: _plain(getattr(geometry, name, None)) for name in fields}


def _append_run(path: Path, stage: str, digest: str, report: Any) -> None:
    entry = {
        "stage": stage,
        "config_hash": digest,
        "time": _now(),
        "host": socket.gethostname(),
    }
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task:
        entry["task"] = task
    if report is not None:
        for name in ("attempted", "succeeded", "skipped", "duration_s"):
            value = getattr(report, name, None)
            if value is not None:
                entry[name] = round(value, 1) if name == "duration_s" else value
        failed = getattr(report, "failed", None)
        if failed:
            entry["failed"] = len(failed)

    # Short lines appended with O_APPEND need no lock between array tasks.
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


def _write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file, so an interrupted write leaves no record."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.partial")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _plain(value: Any) -> Any:
    """Anything JSON can hold, recursively."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "tolist"):        # numpy scalars and arrays
        return _plain(value.tolist())
    return str(value)


def _flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    """Nested config to `section.field` keys, for comparing two records."""
    flat: dict[str, Any] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            flat.update(_flatten(value, name))
    else:
        flat[prefix] = data
    return flat
