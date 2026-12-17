#!/usr/bin/env python3
"""Process a beamtime's scans as they finish.

Run periodically, e.g. every ten minutes from scrontab or cron:

    python3 tools/beamtime_watch.py <beamtime> --loader desy_dpc \
        --template <beamtime>/processed/<earlier scan>/mobato.yaml

Each run:

1. finds scans that have finished: a scan is finished when another scan has
   been written to since, or when nothing in its raw data has changed for
   `--settle` minutes. Scans with results already, such as the template's,
   are left alone unless named with `--only`. A finished scan the loader
   cannot open, typically one stopped during a step, is reported as
   unreadable; one whose number of modulator steps is not among `--steps`
   as incomplete. Neither is processed; `--retry` looks at such scans again;
2. for each other finished scan, writes `processed/<scan>/mobato.yaml` from
   the template with `mobato config-init --like`, and submits `mobato chain`,
   which detects the background areas, retrieves, finds the axis and
   reconstructs;
3. follows the submitted jobs. When a stage fails, or `focus` declines a
   doubtful axis, it cancels the rest of that scan's chain and escalates:
   it runs `--agent` with a prompt describing the problem, if given, and
   `--notify` in any case.

State is kept in `processed/mobato_watch.json` and a status page in
`processed/mobato_watch.html`. Runs hold a lock, so overlapping runs do not
interfere. `--dry-run` reports what would be done.

`--agent` is a command run in the scan's processed directory with `{prompt}`
replaced by the path of a prompt file, for example

    --agent 'claude -p "$(cat {prompt})" --max-turns 30'

The agent's last output line must start with `RESULT:` (see
templates/beamtime/CLAUDE.md).

See docs/automation.md for the agent's setup.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import html
import json
import logging
import shlex
import subprocess
import sys
import time
from pathlib import Path

logger = logging.getLogger("beamtime_watch")

FAILED_STATES = {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
                 "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}

#: Agent runs per scan before only notifying.
MAX_AGENT_RUNS = 2


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


@contextlib.contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another run holds {path}; exiting") from None
        yield


def _load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"scans": {}}


def _save_state(path: Path, state: dict) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(state, indent=1))
    temporary.replace(path)


#: Statuses of scans that are not processed until `--retry`.
HELD = ("unreadable", "incomplete")


def _last_activity(paths: list[Path]) -> float | None:
    """When the scan's raw data last changed (mobato.status.last_activity)."""
    from mobato.status import last_activity
    return last_activity(paths)


def _finished(scan: str, activity: dict[str, float | None], minutes: float,
              now: float | None = None) -> bool:
    """Whether `scan` has stopped being written: idle for `minutes`, or
    another scan written to since."""
    last = activity.get(scan)
    if last is None:
        return False
    now = time.time() if now is None else now
    return (now - last > 60 * minutes
            or any(other is not None and other > last
                   for name, other in activity.items() if name != scan))


def _check_complete(beamtime: Path, scan: str, args) -> str | None:
    """None if the scan can be processed, else the reason it is held."""
    from mobato.loaders import create_loader

    try:
        loader = create_loader(args.loader, beamtime / "raw", scan, **args.loader_options)
    except Exception as exc:  # noqa: BLE001
        return f"unreadable: {type(exc).__name__}: {exc}"
    if args.steps and loader.n_steps not in args.steps:
        allowed = " or ".join(str(n) for n in sorted(args.steps))
        return f"incomplete ({loader.n_steps} steps, not {allowed})"
    return None


def _run(command: list[str], dry_run: bool, cwd: Path | None = None) -> str:
    logger.info("%s %s", "would run" if dry_run else "running",
                " ".join(shlex.quote(c) for c in command))
    if dry_run:
        return ""
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{command[0]} {command[1]} failed:\n"
                           f"{result.stdout}\n{result.stderr}")
    return result.stdout


def _start(beamtime: Path, scan: str, args, record: dict) -> None:
    """Write the scan's config and submit its chain."""
    config = beamtime / "processed" / scan / "mobato.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    if not config.exists():
        _run(["mobato", "config-init", args.loader, str(beamtime / "raw"), scan,
              "--like", str(args.template), "-o", str(config)], args.dry_run)
    chain = ["mobato", "chain", str(config)]
    if args.redetect_background:
        chain.append("--redetect-background")
    chain.extend(args.chain_args)
    _run(chain, args.dry_run)
    record.update(status="submitted", config=str(config),
                  jobs=_chain_jobs(config, scan), submitted=_now())


def _chain_jobs(config: Path, scan: str) -> dict:
    """The jobs of the scan's latest `mobato chain` submission."""
    path = config.parent / f"chain_{scan}.json"
    return json.loads(path.read_text())["jobs"] if path.exists() else {}


def _follow(record: dict) -> tuple[str, str | None]:
    """(status, failed stage) of a submitted chain, from sacct."""
    from mobato.execution.slurm import states

    for stage, job in record.get("jobs", {}).items():
        if job is None:
            continue
        counts = states(job)
        if not counts:
            return "submitted", None            # too new for sacct
        if set(counts) <= {"COMPLETED"}:
            continue
        if set(counts) & FAILED_STATES:
            return "failed", stage
        return f"running {stage}", None
    return "done", None


def _cancel_after(record: dict, stage: str, dry_run: bool) -> None:
    """Cancel the chain's jobs after `stage`, which can no longer start."""
    stages = list(record["jobs"])
    for later in stages[stages.index(stage) + 1:]:
        job = record["jobs"][later]
        if job:
            try:
                _run(["scancel", str(job)], dry_run)
            except RuntimeError as exc:
                logger.warning("%s", exc)


def _prompt(beamtime: Path, scan: str, record: dict, stage: str) -> str:
    job = record["jobs"][stage]
    name = f"{stage}-{scan[:16]}"
    return f"""A stage of mobato's automatic processing failed and needs a decision.

Beamtime: {beamtime}
Scan:     {scan}
Config:   {record['config']}
Stage:    {stage} (job {job}); the later stages were cancelled.
Logs:     ~/slurm_logs/{name}-{job}_*.out
Chain:    {json.dumps(record['jobs'])}

Follow CLAUDE.md in this directory. Find the cause from the logs and the
config. If it is fixable within those instructions, fix the config and
resubmit from the failed stage with `mobato chain <config> --stages ...`, and
report the new job ids. Otherwise explain what a person needs to decide.
End with one line starting RESULT: resubmitted, needs-human, or gave-up.
"""


def _escalate(beamtime: Path, scan: str, record: dict, stage: str, args) -> None:
    message = (f"mobato: {scan} failed at {stage} (job {record['jobs'][stage]})")
    record.setdefault("agent_runs", 0)
    if args.agent and record["agent_runs"] < MAX_AGENT_RUNS:
        directory = beamtime / "processed" / scan
        prompt = directory / f"agent_prompt_{stage}.md"
        prompt.write_text(_prompt(beamtime, scan, record, stage))
        log = directory / f"agent_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
        command = args.agent.replace("{prompt}", shlex.quote(str(prompt)))
        logger.info("running the agent for %s: %s", scan, command)
        record["agent_runs"] += 1
        if not args.dry_run:
            result = subprocess.run(command, shell=True, cwd=beamtime / "processed",
                                    capture_output=True, text=True,
                                    timeout=args.agent_timeout * 60)
            log.write_text(result.stdout + "\n" + result.stderr)
            outcome = next((line for line in reversed(result.stdout.splitlines())
                            if "RESULT:" in line), "RESULT: unknown")
            record["agent"] = {"log": str(log), "outcome": outcome.strip()}
            message += f"; agent: {outcome.strip()}"
            if "resubmitted" in outcome:
                record["status"] = "resubmitted by agent"
                record["jobs"] = _chain_jobs(Path(record["config"]), scan)
    if args.notify:
        subprocess.run(args.notify.replace("{message}", shlex.quote(message)),
                       shell=True)
    logger.warning("%s", message)


def _page(path: Path, state: dict) -> None:
    rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{html.escape(r.get('status', ''))}</td>"
        f"<td>{html.escape(r.get('failed_stage') or '')}</td>"
        f"<td>{html.escape(r.get('submitted', ''))}</td>"
        f"<td>{html.escape((r.get('agent') or {}).get('outcome', ''))}</td></tr>"
        for name, r in sorted(state["scans"].items()))
    path.write_text(f"""<!doctype html><meta charset="utf-8"><title>beamtime watch</title>
<style>body{{font:14px system-ui,sans-serif;margin:16px}}td,th{{padding:4px 10px;
border-bottom:1px solid #ddd;text-align:left}}</style>
<h1>beamtime watch</h1><p>updated {_now()}</p>
<table><tr><th>scan</th><th>status</th><th>failed stage</th><th>submitted</th>
<th>agent</th></tr>{rows}</table>""")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("beamtime", type=Path)
    parser.add_argument("--loader", required=True)
    parser.add_argument("--template", type=Path, required=True,
                        help="config of an earlier scan with the same setup")
    parser.add_argument("--subdir", default=None,
                        help="results directory for `mobato scans`; default "
                             "the template's")
    parser.add_argument("--settle", type=float, default=20.0,
                        help="minutes without changes after which the newest "
                             "scan counts as finished; longer than one "
                             "modulator step takes (default 20)")
    parser.add_argument("--steps", type=int, nargs="+", default=None,
                        help="the step counts of complete scans, e.g. 9 16; "
                             "scans with any other count are held")
    parser.add_argument("--retry", nargs="*", default=[],
                        help="look again at these unreadable or incomplete scans")
    parser.add_argument("--only", nargs="*", default=None,
                        help="process only these scans")
    parser.add_argument("--keep-background", dest="redetect_background",
                        action="store_false",
                        help="use the template's background areas instead of "
                             "detecting them per scan")
    parser.add_argument("--chain-args", default="",
                        help="extra arguments for `mobato chain`, quoted")
    parser.add_argument("--agent", default=None,
                        help="command run on failures; {prompt} is the prompt file")
    parser.add_argument("--agent-timeout", type=float, default=30,
                        help="minutes (default 30)")
    parser.add_argument("--notify", default=None,
                        help="command run on failures; {message} is the message")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.chain_args = shlex.split(args.chain_args)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")

    from mobato.config import load_config
    from mobato.loaders import ScanLoaderBase, get_loader_class
    from mobato.status import beamtime_status

    processed = args.beamtime / "processed"
    state_path = processed / "mobato_watch.json"
    with _locked(processed / ".mobato_watch.lock"):
        state = _load_state(state_path)
        template = load_config(args.template)
        subdir = args.subdir or template.results_subdir
        args.loader_options = dict(template.scan.options)

        raw = args.beamtime / "raw"
        # A loader not derived from ScanLoaderBase gets the default.
        scan_paths = getattr(get_loader_class(args.loader), "scan_paths",
                             ScanLoaderBase.scan_paths)
        statuses = beamtime_status(args.beamtime, subdir=subdir)
        activity = {s.name: _last_activity(scan_paths(raw, s.name))
                    for s in statuses}

        for status in statuses:
            name = status.name
            if args.only is not None and name not in args.only:
                continue
            record = state["scans"].setdefault(name, {"status": "new"})
            if name in args.retry and record["status"].startswith(HELD):
                record["status"] = "new"

            if record["status"] == "new" and status.stage != "raw" \
                    and args.only is None:
                # Results exist already, e.g. the template scan's.
                record["status"] = f"already {status.stage}"
                continue

            if record["status"] == "new":
                if not _finished(name, activity, args.settle):
                    continue                        # still being written
                held = _check_complete(args.beamtime, name, args)
                if held:
                    record.update(status=held, checked=_now())
                    message = f"mobato: {name} not processed, {held}"
                    logger.warning("%s", message)
                    if args.notify and not args.dry_run:
                        subprocess.run(args.notify.replace("{message}",
                                                           shlex.quote(message)),
                                       shell=True)
                    continue
                try:
                    _start(args.beamtime, name, args, record)
                except RuntimeError as exc:
                    record.update(status="failed to submit", error=str(exc))
                    logger.error("%s: %s", name, exc)
                continue

            if record["status"] in ("submitted", "resubmitted by agent") \
                    or record["status"].startswith("running"):
                if args.dry_run:
                    continue
                current, stage = _follow(record)
                record["status"] = current
                if current == "failed":
                    record["failed_stage"] = stage
                    _cancel_after(record, stage, args.dry_run)
                    _escalate(args.beamtime, name, record, stage, args)

        if not args.dry_run:
            _save_state(state_path, state)
            _page(processed / "mobato_watch.html", state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
