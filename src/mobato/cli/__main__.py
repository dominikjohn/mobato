"""The mobato command line.

Each command works on a config file. The steps that need judgement, such as
choosing background areas, are done interactively and saved to the config;
the CLI runs everything else from it, locally or as SLURM jobs.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from mobato import __version__
from mobato.logging import NOISY_LIBRARIES, setup_logging

logger = logging.getLogger("mobato")


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

def cmd_loaders(args) -> int:
    from mobato.loaders import available, get_loader_class
    names = available()
    if not names:
        print("No loaders registered.")
        return 1
    print(f"{len(names)} loader(s):")
    for name in names:
        summary = (get_loader_class(name).__doc__ or "").strip().splitlines()
        print(f"  {name:<16} {summary[0] if summary else ''}")
    return 0


def cmd_provenance(args) -> int:
    """What produced a results directory."""
    from mobato import provenance

    directory = Path(args.directory)
    records = provenance.read(directory)
    runs = provenance.read_runs(directory)

    if not records:
        print(f"No provenance record in {directory}.")
        print("  Either nothing was run here, or it was run by a version of "
              "mobato that did not write one.")
        return 1

    print(f"{len(records)} configuration(s) wrote into {directory}:")
    for entry in records:
        versions = entry.get("versions") or entry.get("mobato", {})
        environment = entry.get("environment", {})
        print(f"\n  {entry['stage']} [{entry['config_hash']}] {entry.get('written', '')}")
        commit = versions.get("commit")
        print(f"    mobato {versions.get('version', '?')}"
              f"{f' ({commit})' if commit else ''}"
              f" on {environment.get('host', '?')} as {environment.get('user', '?')}")
        retrieval = entry.get("config", {}).get("retrieval", {})
        if retrieval:
            params = retrieval.get("params") or {}
            print(f"    backend {retrieval.get('backend')}"
                  + (f", {_format_params(params)}" if params else ""))
        geometry = entry.get("geometry") or {}
        if geometry.get("energy_ev"):
            print(f"    geometry {geometry['energy_ev']:g} eV, "
                  f"{geometry.get('pixel_size_m')} m pixel, "
                  f"{geometry.get('propagation_distance_m')} m")

    changed = provenance.differences(records)
    if changed:
        print(f"\n  These runs differ in {len(changed)} setting(s):")
        for key, values in changed.items():
            print(f"    {key}: {' -> '.join(str(value) for value in values)}")

    if runs and args.runs:
        print(f"\n  {len(runs)} invocation(s), most recent last:")
        for entry in runs[-args.runs:]:
            counts = " ".join(f"{name} {entry[name]}" for name in
                              ("succeeded", "skipped", "failed") if entry.get(name))
            print(f"    {entry.get('time', '')} {entry['stage']:<12} "
                  f"{entry.get('host', ''):<16} {counts}")
    return 0


def _format_params(params: dict) -> str:
    return ", ".join(f"{key}={value}" for key, value in sorted(params.items()))


def cmd_clean(args) -> int:
    """Remove what a run wrote. Lists by default; --yes deletes."""
    from mobato.config import ConfigError, load_config
    from mobato.io.cleanup import UnsafeTarget, remove, targets_for
    from mobato.io.layout import Layout
    from mobato.prep.cache import cache_for

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2

    root = config.output.root or config.scan.path.parent
    layout = Layout(root=root, scan=config.scan.name,
                    subdir=config.results_subdir)

    eigenflats = None
    if args.eigenflats:
        # The cache key depends on the flats' shape, so the scan must be open.
        try:
            from mobato.loaders import create_loader
            loader = create_loader(config.scan.loader, config.scan.path,
                                   config.scan.name, **config.scan.options)
            cache = cache_for(config, loader)
            eigenflats = None if cache is None else cache.directory
        except Exception as exc:  # noqa: BLE001
            print(f"could not resolve the eigenflat cache ({exc}); "
                  f"leaving it alone", file=sys.stderr)

    try:
        targets = targets_for(layout, raw=config.scan.path,
                              attenuation=args.attenuation,
                              eigenflats=eigenflats)
    except UnsafeTarget as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    present = [target for target in targets if target.exists]
    print(f"{config.scan.name} / {config.results_subdir}")
    for target in targets:
        print(target.describe())

    if not present:
        print("\nNothing to remove.")
        return 0

    total = sum(target.bytes for target in present)
    if not args.yes:
        print(f"\nWould remove {len(present)} directory(ies), "
              f"{total / 1e9:.2f} GB. Nothing has been deleted.")
        print("Re-run with --yes to actually remove them.")
        return 0

    removed = remove(present)
    print(f"\nRemoved {removed} directory(ies), {total / 1e9:.2f} GB.")
    return 0


def cmd_backends(args) -> int:
    from mobato.retrieval import available, get_backend_class
    names = available()
    if not names:
        print("No retrieval backends registered.")
        return 1
    print(f"{len(names)} backend(s):")
    for name in names:
        cls = get_backend_class(name)
        summary = (cls.__doc__ or "").strip().splitlines()
        signals = ", ".join(getattr(cls, "signals", ()))
        print(f"  {name:<22} [{signals}] {summary[0] if summary else ''}")
    return 0


def cmd_scans(args) -> int:
    """List a beamtime's scans and how far each has been processed."""
    from mobato.status import beamtime_status, format_table

    statuses = beamtime_status(args.beamtime, subdir=args.subdir,
                               open_scans=not args.fast)
    if args.json:
        import json
        print(json.dumps([status.to_dict() for status in statuses], indent=1))
    else:
        print(format_table(statuses))
    return 0 if statuses else 1


def cmd_info(args) -> int:
    """Inspect a scan without processing it."""
    from mobato.loaders import create_loader

    options = _parse_options(args.option)
    loader = create_loader(args.loader, args.path, args.scan, **options)
    print(loader.describe())

    metadata = loader.metadata()
    print(f"  geometry   {metadata.describe()}")
    if metadata.exposure is not None:
        print(f"  exposure   {metadata.exposure} (unit as recorded)")
    if metadata.angles is not None and metadata.angles.size:
        print(f"  angles     {metadata.angles[0]:.3f} .. "
              f"{metadata.angles[-1]:.3f} deg")
    missing = metadata.missing()
    if missing:
        print(f"  MISSING    {', '.join(missing)} - set these under 'geometry:' "
              f"in the config")
    return 0


def cmd_config_init(args) -> int:
    """Write a starting config for a scan, filled in as far as possible."""
    from mobato.config import (
        BackgroundAreas, PrepConfig, RunConfig, ScanConfig, dumps_config)
    from mobato.loaders import create_loader

    if args.like:
        # Every setting from an earlier scan of the same setup; only the scan
        # changes. Options given here are merged over the earlier ones.
        from mobato.config import load_config
        previous = load_config(args.like)
        options = {**previous.scan.options, **_parse_options(args.option)}
        config = previous.replace(scan=previous.scan.replace(
            loader=args.loader, path=args.path, name=args.scan, options=options))
        text = dumps_config(config)
        if args.output:
            Path(args.output).write_text(text)
            print(f"Wrote {args.output} (settings from {args.like})", file=sys.stderr)
        else:
            sys.stdout.write(text)
        return 0

    scan = ScanConfig(loader=args.loader, path=args.path, name=args.scan,
                      options=_parse_options(args.option))
    config = RunConfig(scan=scan)

    # Background areas sized to the actual frame, as a starting point.
    try:
        loader = create_loader(args.loader, args.path, args.scan, **scan.options)
        height, width = loader.frame_shape
        config = config.replace(prep=PrepConfig(
            background=BackgroundAreas(
                fov_mode="single",
                y=(height // 8, -height // 8),
                left_x=(20, width // 10),
                right_x=(-width // 10, -20))))
        print(f"# frame {width}x{height}; adjust the background areas to real "
              f"sample-free columns", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001
        print(f"# could not open the scan ({exc}); background areas left blank",
              file=sys.stderr)

    text = dumps_config(config)
    if args.output:
        Path(args.output).write_text(text)
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0



def cmd_background(args) -> int:
    """Detect the sample-free background areas; --apply writes them."""
    from mobato.config import ConfigError, load_config, save_config
    from mobato.loaders import create_loader
    from mobato.prep.background import detect_background

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    loader = create_loader(config.scan.loader, config.scan.path,
                           config.scan.name, **config.scan.options)
    detection = detect_background(
        loader, config, n_projections=args.projections,
        min_beam_fraction=args.min_beam, margin_px=args.margin,
        min_flat_over_dark=args.min_flat_over_dark,
        noise_factor=args.noise_factor, fov_mode=args.fov_mode,
        step=args.step, n_flats=args.flats or None)
    print(detection.describe())

    if args.plot:
        from mobato import viz
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        viz.save_background_detection(detection, args.plot)
        print(f"plot written to {args.plot}")
    if not detection.ok:
        return 1
    if args.apply:
        save_config(config.replace(prep=config.prep.replace(
            background=detection.areas)), args.config)
        print(f"areas written to {args.config}")
    return 0

def cmd_focus(args) -> int:
    """Find the rotation-axis shift by reconstructing and scoring previews."""
    from mobato.config import ConfigError, load_config, save_config
    from mobato.pipeline import find_axis_shift

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2

    rows = None
    if args.rows:
        start, _, stop = args.rows.partition(":")
        rows = (int(start), int(stop))

    result = find_axis_shift(
        config, search=(args.low, args.high), steps=args.steps,
        refinements=args.refinements, rows=rows, binning=args.binning,
        indices=_parse_indices(args.projections), metric=args.metric)
    print(result.describe())

    if result.warnings and not args.force:
        # Leave the config unchanged when the result carries warnings.
        print("\nNot applied: the peak is not convincing. Look at the "
              "previews under sweep_axis_shift/, widen the range, or pass "
              "--force to use it anyway.", file=sys.stderr)
        return 1

    if args.apply:
        updated = config.replace(
            recon=config.recon.replace(axis_shift_px=float(result.value)))
        save_config(updated, Path(args.config))
        print(f"\nWrote recon.axis_shift_px = {result.value:+.2f} to {args.config}")
    else:
        print(f"\nrecon.axis_shift_px = {result.value:+.2f} "
              f"(pass --apply to write it)")
    return 0


def cmd_paganin_sweep(args) -> int:
    """Reconstruct preview slices of the attenuation, Paganin-filtered at
    several delta/beta."""
    from mobato.config import ConfigError, load_config
    from mobato.pipeline.paganin import run_paganin_sweep

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    results = run_paganin_sweep(config, args.values, row=args.row,
                                binning=args.binning)
    for entry in results:
        print(f"  delta/beta {entry['delta_beta']:10g}  {entry['preview']}")
    return 0


def cmd_bin_volume(args) -> int:
    """Bin a reconstructed volume after the fact, optionally deleting the
    full-resolution slices."""
    from mobato.config import ConfigError, load_config
    from mobato.pipeline.binning import bin_reconstruction

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    report = bin_reconstruction(config, signal=args.signal, factor=args.factor,
                                method=args.method,
                                delete_source=args.delete_source,
                                workers=args.workers)
    print(report.summary())
    for index, error in report.failed[:10]:
        print(f"  slice {index}: {error}", file=sys.stderr)
    return 1 if report.failed else 0


def cmd_stitch_offset(args) -> int:
    """Guess the stitch offset of an off-axis scan, and reconstruct preview
    slices at candidate offsets around it."""
    from mobato.config import ConfigError, load_config, save_config
    from mobato.loaders import create_loader
    from mobato.pipeline import stitch_search

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2

    centre, side = args.around, args.axis_side
    if centre is None or side is None:
        loader = create_loader(config.scan.loader, config.scan.path,
                               config.scan.name, **config.scan.options)
        angles = loader.metadata().overridden_by(config.geometry).angles
        guess = stitch_search.guess_offset(config, angles)
        print(f"guess: {guess.describe()}")
        centre = guess.offset_px if centre is None else centre
        side = side or guess.axis_side
    config = config.replace(stitch=config.stitch.replace(enabled=True,
                                                         axis_side=side))
    values = (list(args.values) if args.values else
              stitch_search.candidates_around(centre, args.range, args.steps))
    results = stitch_search.run_stitch_sweep(
        config, values, row=args.row, channel=args.channel,
        binning=args.binning, guess=centre, max_pairs=args.max_pairs)
    scored = [r for r in results if "score" in r]
    for entry in sorted(results, key=lambda r: r["offset"]):
        print(f"  {entry['offset']:10.2f}  "
              + (f"{entry['score']:.5g}" if "score" in entry else entry["error"]))
    if not scored:
        return 1
    best = max(scored, key=lambda r: r["score"])
    print(f"best: {best['offset']:.2f} px (axis on the {side})")
    if args.apply:
        save_config(config.replace(stitch=config.stitch.replace(
            offset_px=float(best["offset"]))), Path(args.config))
        print(f"Wrote stitch.offset_px = {best['offset']:.2f} and "
              f"stitch.axis_side = {side} to {args.config}")
    return 0


def cmd_config_set(args) -> int:
    """Set values in a config file by dotted key.

    The config is rebuilt from the edited values, so invalid values are
    refused before anything is written.
    """
    from mobato.config import ConfigError, RunConfig, load_config, save_config

    path = Path(args.config)
    try:
        data = load_config(path).to_dict()
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2

    changes = []
    for assignment in args.assignment:
        if "=" not in assignment:
            print(f"expected KEY=VALUE, got {assignment!r}", file=sys.stderr)
            return 2
        key, _, raw = assignment.partition("=")
        key, value = key.strip(), _config_value(raw.strip())
        try:
            before = _get_in(data, key)
            _set_in(data, key, value)
        except (TypeError, AttributeError):
            print(f"{key} is not a section that can hold a value",
                  file=sys.stderr)
            return 2
        changes.append((key, before, value))

    try:
        updated = RunConfig.from_dict(data)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2

    for key, before, after in changes:
        print(f"  {key}: {before!r} -> {after!r}")

    if args.dry_run:
        print("--dry-run: nothing written.")
        return 0

    save_config(updated, path)
    print(f"Wrote {path}")
    return 0


def _config_value(text: str):
    """Parse a value; `start:stop` is a bound pair, with either end open."""
    if ":" in text and not text.startswith(("[", "{")):
        start, _, stop = text.partition(":")
        if _is_bound(start) and _is_bound(stop):
            return [_bound(start), _bound(stop)]

    # JSON for values a bare word cannot express, such as `{}`.
    stripped = text.strip()
    if stripped[:1] in "[{\"'":
        import json
        try:
            return json.loads(stripped)
        except ValueError:
            pass
    return _literal(text)


def _is_bound(text: str) -> bool:
    text = text.strip()
    if not text:
        return True                      # open end
    try:
        int(text)
    except ValueError:
        return False
    return True


def _bound(text: str):
    text = text.strip()
    return None if not text else int(text)


def _get_in(data: dict, dotted: str):
    node = data
    for key in dotted.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def _set_in(data: dict, dotted: str, value) -> None:
    """Set a dotted key, creating sections that are unset (e.g. `prep.clip`).

    Unknown keys are reported by `from_dict`.
    """
    keys = dotted.split(".")
    node = data
    for key in keys[:-1]:
        current = node.get(key)
        if current is None:
            current = {}
            node[key] = current
        node = current
    node[keys[-1]] = value


def _retrieval_detail(config) -> str:
    """The retrieval settings that apply to the configured backend."""
    from mobato.config.run import _backend_uses_window

    if _backend_uses_window(config.retrieval.backend):
        return (f", {config.retrieval.window}x{config.retrieval.window} window"
                f"{', darkfield' if config.retrieval.darkfield else ''}")
    if config.retrieval.params:
        return ", " + ", ".join(f"{key}={value}"
                                for key, value in sorted(config.retrieval.params.items()))
    return ""


def cmd_timing(args) -> int:
    """How long each of the scan's recorded jobs waited and ran."""
    from mobato.config import ConfigError, load_config
    from mobato.execution.timing import duration, query_timings
    from mobato.gui.workflow import read_job_records

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    jobs = read_job_records(Path(args.config).resolve().parent,
                            config.scan.name)
    if not jobs:
        print("no jobs recorded beside the config")
        return 1
    timings = query_timings([record.job for record in jobs.values()])
    header = (f"{'job key':<34} {'job':>9} {'tasks':>6} {'queued':>12} "
              f"{'ran':>14} {'per task':>12} {'longest':>12}")
    print(header)
    for key, record in sorted(jobs.items(),
                              key=lambda item: int(item[1].job.split("_")[0])
                              if item[1].job.split("_")[0].isdigit() else 0):
        t = timings.get(record.job.split("_")[0])
        if t is None:
            print(f"{key:<34} {record.job:>9}  no record in sacct")
            continue
        ran = ("waiting" if t.started is None else duration(t.wall_s())
               + ("" if t.finished else "+"))
        print(f"{key:<34} {record.job:>9} {t.tasks:>6} "
              f"{duration(t.queued_s):>12} {ran:>14} "
              f"{duration(t.median_task_s):>12} {duration(t.max_task_s):>12}")
    return 0


def cmd_validate(args) -> int:
    """Check a config before anything is submitted."""
    from mobato.config import ConfigError, load_config

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"INVALID: {exc}")
        return 1

    missing = config.missing()
    if missing:
        print(f"INCOMPLETE: set {', '.join(missing)}")
        return 1

    print(f"OK: {args.config}")
    print(f"  loader     {config.scan.loader} -> {config.scan.name}")
    print(f"  crop       {config.prep.clip or 'none'}")
    print(f"  background {config.prep.background}")
    if config.prep.clip is not None:
        # Background areas index the cropped frame.
        print(f"  {'':<10} (rows and columns of the *cropped* frame)")
    if not config.prep.use_eigenflats:
        print("  eigenflats off; plain mean flats")
    else:
        # `n_components` is per flat block; split flats make two blocks.
        blocks = 2 if config.prep.split_flats else 1
        print(f"  eigenflats {config.prep.n_components} per block x {blocks} "
              f"= {config.prep.n_components * blocks} components per step")
    print(f"  retrieval  {config.retrieval.backend}{_retrieval_detail(config)}")
    print(f"  post       {config.post.integration or 'no integration'}"
          f"{f', ramp order {config.post.ramp_order}' if config.post.integration else ''}")
    if config.stitch.enabled:
        print(f"  stitch     offset {config.stitch.offset_px:g} px "
              f"(axis shift {config.stitch.offset_px / 2:g} px), "
              f"channels {', '.join(config.stitch.channels)}")
    if config.recon.enabled:
        print(f"  recon      {config.recon.backend} on {config.recon.channel}"
              f"{f', binned {config.recon.binning}x' if config.recon.binning > 1 else ''}")
    if config.bin.enabled:
        parts = []
        if config.bin.projections > 1:
            parts.append(f"projections {config.bin.projections}x")
        if config.bin.volume > 1:
            parts.append(f"volume {config.bin.volume}x (3D)")
        print(f"  bin        {', '.join(parts)} by {config.bin.method}")
    print(f"  output     {config.results_subdir} via {config.output.writer}")
    print(f"  execution  {config.execution.executor}"
          f"{'' if config.execution.workers is None else f', {config.execution.workers} workers'}")

    if args.check_data:
        from mobato.pipeline import build_context
        try:
            build_context(config)
        except Exception as exc:  # noqa: BLE001
            print(f"  DATA CHECK FAILED: {type(exc).__name__}: {exc}")
            return 1
        print("  data check passed")
    return 0


def cmd_submit(args) -> int:
    """Submit the config to SLURM as an array job."""
    from mobato.config import ConfigError, load_config
    from mobato.execution.slurm import SlurmResources, build_script, submit, write_script

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    missing = (config.missing() if args.stage == "all" or args.command != "run"
               else config.missing_for(args.stage))
    if missing:
        print(f"INCOMPLETE: set {', '.join(missing)}", file=sys.stderr)
        return 2

    resources = SlurmResources(
        # The job name also names the log file.
        job_name=args.job_name or f"{_job_label(args)}-{config.scan.name[:16]}",
        array=args.array, partition=args.partition, time=args.time,
        memory=args.memory, gpus=args.gpus, constraint=args.constraint,
        environment=args.environment,
        log_dir=Path(args.log_dir) if args.log_dir else None)

    script = build_script(Path(args.config).resolve(), resources,
                          stage=args.stage, command=args.command,
                          extra_args=args.extra or "")
    path = write_script(script, Path(args.config).resolve().parent)
    print(f"Wrote {path}")

    if args.dry_run:
        print("--dry-run: not submitting. The script above is what would run.")
        return 0

    job_id = submit(path)
    print(f"Submitted job {job_id} ({resources.array} tasks).")
    if args.command != "run":
        # `focus` is a single job.
        return 0
    # `prepare` divides flat groups, not projections.
    items = "flat groups" if args.stage == "prepare" else "projections"
    print(f"They divide the {items} through the shared task database, so "
          f"any that die can simply be requeued.")
    return 0



#: The stages `mobato chain` can submit, in order. `background` runs
#: `mobato background --apply`, `focus` runs `mobato focus --apply`.
CHAIN_STAGES = ("prepare", "background", "retrieve", "stitch", "integrate",
                "focus", "reconstruct")


def cmd_chain(args) -> int:
    """Submit the stages of a run as SLURM jobs, each waiting for the last.

    Each job starts only if the previous one succeeded (`afterok`). `focus`
    exits non-zero when it does not apply a value, so a doubtful axis shift
    holds the reconstruction back.
    """
    import json
    import os
    import shlex

    import numpy as np

    from mobato.config import ConfigError, load_config
    from mobato.execution.slurm import SlurmResources, build_script, submit, write_script
    from mobato.io import Layout
    from mobato.loaders import create_loader

    config_path = Path(args.config).resolve()
    try:
        config = load_config(config_path)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    loader = create_loader(config.scan.loader, config.scan.path,
                           config.scan.name, **config.scan.options)
    height = (config.prep.clip.apply(np.empty(loader.frame_shape)).shape[0]
              if config.prep.clip is not None else loader.frame_shape[0])
    n_projections = loader.n_projections

    stages = args.stages.split(",") if args.stages else list(CHAIN_STAGES)
    unknown = [stage for stage in stages if stage not in CHAIN_STAGES]
    if unknown:
        print(f"unknown stage(s) {', '.join(unknown)}; expected "
              f"{', '.join(CHAIN_STAGES)}", file=sys.stderr)
        return 2

    plan = []
    for stage in stages:
        if stage == "background":
            reason = (None if args.redetect_background
                      or config.prep.background.missing()
                      else "background areas are already set")
        elif stage == "focus":
            reason = None if config.recon.enabled else "recon.enabled is false"
        else:
            reason = _skip_reason(config, stage)
        if reason:
            print(f"  {stage:12s} skipped: {reason}")
        else:
            plan.append(stage)

    environment = args.environment or os.environ.get("CONDA_PREFIX")
    if not environment:
        print("no environment to activate on the nodes: activate it first, or "
              "pass --environment", file=sys.stderr)
        return 2

    root = config.output.root or config.scan.path.parent
    run_dir = Layout(root=root, scan=config.scan.name,
                     subdir=config.results_subdir).run_dir()
    middle = height // 2
    focus_args = f"--rows {middle}:{middle + 4} --apply"
    if args.focus_projections:
        focus_args += f" --projections {args.focus_projections}"
    tasks = max(1, min(100, n_projections // 10))
    specs = {
        "prepare": ("run", f"1-{min(loader.n_flat_groups, 64)}", "64GB",
                    "0-04:00:00", False, ""),
        "background": ("background", "1-1", "64GB", "0-01:00:00", False,
                       f"--apply --plot {shlex.quote(str(run_dir / 'background.png'))}"),
        "retrieve": ("run", f"1-{tasks}", args.retrieve_memory, "0-08:00:00",
                     False, ""),
        "stitch": ("run", f"1-{tasks}", "32GB", "0-04:00:00", False, ""),
        "integrate": ("run", f"1-{tasks}", "32GB", "0-04:00:00", False, ""),
        "focus": ("focus", "1-1", "64GB", "0-02:00:00", True, focus_args),
        "reconstruct": ("run", "1-1", "128GB", "0-08:00:00", True, ""),
    }

    jobs = {}
    after = args.after
    for stage in plan:
        command, array, memory, time, gpu, extra = specs[stage]
        resources = SlurmResources(
            job_name=f"{stage}-{config.scan.name[:16]}", array=array,
            memory=memory, time=time, environment=environment,
            partition=args.gpu_partition if gpu else args.cpu_partition,
            constraint=args.gpu_constraint if gpu else None)
        script = build_script(config_path, resources, stage=stage,
                              command=command, extra_args=extra)
        path = write_script(script, config_path.parent,
                            name=f"chain_{stage}_{config.scan.name}.sh")
        if args.dry_run:
            jobs[stage] = None
            print(f"  {stage:12s} {path}")
            continue
        job = submit(path, dependency=after)
        jobs[stage] = job
        after = job
        print(f"  {stage:12s} {job}  ({array} task(s))")

    record = {"scan": config.scan.name, "config": str(config_path),
              "jobs": jobs}
    if not args.dry_run:
        # The latest submission, for tools that follow the chain.
        (config_path.parent / f"chain_{config.scan.name}.json").write_text(
            json.dumps(record, indent=1))
    if args.json:
        print(json.dumps(record))
    return 0

def _job_label(args) -> str:
    """What to call the job, and therefore its log file."""
    return args.stage if args.command == "run" else args.command


def _skip_reason(config, stage: str) -> str | None:
    """Why `stage` cannot or should not run, or None if it can."""
    if stage == "prepare" and not config.prep.use_eigenflats:
        return "prep.use_eigenflats is false; there are no eigenflats to build"
    if stage == "prepare" and not config.prep.cache_eigenflats:
        # Without the cache, a separate prepare stage would discard its result.
        return ("prep.cache_eigenflats is false; the bases would be discarded "
                "rather than reused")
    if stage == "stitch" and not config.stitch.enabled:
        return "stitch.enabled is false"
    if stage == "integrate" and config.post.integration is None:
        return "post.integration is null"
    if stage == "integrate" and not _produces_displacements(config):
        # A backend that retrieves the phase directly writes no dx to integrate.
        return (f"{config.retrieval.backend} retrieves the phase directly; "
                f"there is nothing to integrate")
    if stage == "reconstruct" and not config.recon.enabled:
        return "recon.enabled is false"
    if stage == "paganin" and not config.paganin.enabled:
        return "paganin.enabled is false"
    if stage == "bin" and not config.bin.enabled:
        return "bin.projections and bin.volume are both 1"
    return None


def _produces_displacements(config) -> bool:
    """Whether the configured backend writes the dx/dy integration consumes."""
    from mobato.retrieval import get_backend_class
    try:
        signals = getattr(get_backend_class(config.retrieval.backend), "signals", ())
    except Exception:  # noqa: BLE001 - unknown backends are reported by validate
        return True
    return "dx" in signals if signals else True


def cmd_run(args) -> int:
    from mobato.config import ConfigError, load_config
    from mobato.pipeline import STAGES

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2

    if args.executor:
        config = config.replace(
            execution=config.execution.replace(executor=args.executor))
    if args.workers:
        config = config.replace(
            execution=config.execution.replace(workers=args.workers))

    indices = _parse_indices(args.projections)
    stages = list(STAGES) if args.stage == "all" else [args.stage]

    status = 0
    for stage in stages:
        skip = _skip_reason(config, stage)
        if skip:
            # Skip disabled stages silently only when running "all".
            if args.stage == "all":
                print(f"{stage}: skipped ({skip})")
                continue
            print(f"{stage}: {skip}", file=sys.stderr)
            return 2
        # Projection subsets apply to retrieval, stitching and integration, and
        # select the projections a reconstruction uses; `prepare` works on flat
        # groups and ignores them.
        item = "flat group" if stage == "prepare" else "projection"
        extra = {}
        if args.subdir:
            if stage != "reconstruct":
                print(f"--subdir applies to reconstruct, not {stage}",
                      file=sys.stderr)
                return 2
            # Reconstruction can write to another directory, e.g. one per
            # time step.
            extra["subdir"] = args.subdir
        if args.channel:
            if stage == "stitch":
                # Only these channels, as a stage of their own.
                extra["channels"] = tuple(c.strip() for c in
                                          args.channel.split(",") if c.strip())
            elif stage != "reconstruct":
                print(f"--channel applies to reconstruct and stitch, not "
                      f"{stage}", file=sys.stderr)
                return 2
            else:
                config = config.replace(
                    recon=config.recon.replace(channel=args.channel))
        if args.signal:
            if stage != "reconstruct":
                print(f"--signal applies to reconstruct, not {stage}",
                      file=sys.stderr)
                return 2
            extra["signal"] = args.signal

        # One run per binning; with --binning each goes to its own reco_bN.
        runs = [(config, extra)]
        if args.binning:
            if stage != "reconstruct":
                print(f"--binning applies to reconstruct, not {stage}",
                      file=sys.stderr)
                return 2
            try:
                factors = [int(f) for f in args.binning.split(",") if f.strip()]
            except ValueError:
                print(f"--binning takes factors like 2 or 2,4, got "
                      f"{args.binning!r}", file=sys.stderr)
                return 2
            from mobato.pipeline.reconstruct import binned_volume_channel
            signal = extra.get("signal", "phase")
            runs = [(config.replace(recon=config.recon.replace(binning=factor)),
                     {**extra, "volume_channel": binned_volume_channel(factor,
                                                                       signal)})
                    for factor in factors]

        for run_config, run_extra in runs:
            report = STAGES[stage](run_config,
                                   indices=None if stage == "prepare" else indices,
                                   **run_extra)
            print(report.summary())
            if report.failed:
                for index, error in report.failed[:10]:
                    print(f"  {item} {index}: {error}", file=sys.stderr)
                if len(report.failed) > 10:
                    print(f"  ... and {len(report.failed) - 10} more",
                          file=sys.stderr)
                # Stop at the first failed stage.
                return 1
    return status


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _parse_options(pairs: list[str] | None) -> dict:
    """`--option key=value` pairs, with light literal parsing."""
    options: dict = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--option needs key=value, got {pair!r}")
        key, _, raw = pair.partition("=")
        options[key.strip()] = _literal(raw.strip())
    return options


def _literal(text: str):
    lowered = text.lower()
    if lowered in ("true", "yes"):
        return True
    if lowered in ("false", "no"):
        return False
    if lowered in ("none", "null"):
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _parse_indices(spec: str | None) -> list[int] | None:
    """`--projections 0,5,10-20` -> a list, or None for every projection."""
    if not spec:
        return None
    indices: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part.lstrip("-"):
            start, _, stop = part.partition("-")
            indices.extend(range(int(start), int(stop) + 1))
        else:
            indices.append(int(part))
    return indices


# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    # Verbosity flags on a shared parent, so they are accepted before and after
    # the subcommand.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbose", action="count", default=0,
                        help="More logging: -v for mobato's own debug output, "
                             "-vv to include chatty libraries (h5py, "
                             "matplotlib) as well.")
    common.add_argument("-q", "--quiet", action="store_true",
                        help="Warnings and errors only.")

    parser = argparse.ArgumentParser(
        prog="mobato", description="Modulation-based X-ray tomography toolbox.",
        parents=[common])
    parser.add_argument("--version", action="version", version=f"mobato {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("loaders", parents=[common],
                          help="List available beamline loaders.").set_defaults(
        func=cmd_loaders)
    subparsers.add_parser("backends", parents=[common],
                          help="List available retrieval backends.").set_defaults(
        func=cmd_backends)

    prov = subparsers.add_parser(
        "provenance", parents=[common],
        help="Show what produced a results directory.")
    prov.add_argument("directory", help="A results directory, e.g. "
                                        "processed/<scan>/mist_evolving")
    prov.add_argument("--runs", type=int, default=10, metavar="N",
                      help="Show the last N invocations (default 10, 0 for none).")
    prov.set_defaults(func=cmd_provenance)

    scans = subparsers.add_parser(
        "scans", parents=[common],
        help="List a beamtime's scans and their processing status.")
    scans.add_argument("beamtime", type=Path)
    scans.add_argument("--subdir", default="umpa_w3",
                       help="Results directory to look in (default umpa_w3).")
    scans.add_argument("--fast", action="store_true",
                       help="Skip opening each scan; counts lose their total.")
    scans.add_argument("--json", action="store_true",
                       help="Print the listing as JSON.")
    scans.set_defaults(func=cmd_scans)

    info = subparsers.add_parser("info", parents=[common],
                                 help="Inspect a scan without processing it.")
    info.add_argument("loader")
    info.add_argument("path", type=Path)
    info.add_argument("scan")
    info.add_argument("--option", action="append", metavar="KEY=VALUE",
                      help="Loader option; repeatable.")
    info.set_defaults(func=cmd_info)

    init = subparsers.add_parser("config-init", parents=[common],
                                 help="Write a starting config.")
    init.add_argument("loader")
    init.add_argument("path", type=Path)
    init.add_argument("scan")
    init.add_argument("-o", "--output", help="Write here instead of stdout.")
    init.add_argument("--option", action="append", metavar="KEY=VALUE")
    init.add_argument("--like", metavar="CONFIG",
                      help="Copy every setting from this config, changing only "
                           "the scan.")
    init.set_defaults(func=cmd_config_init)

    clean = subparsers.add_parser(
        "clean", parents=[common],
        help="Remove what a run wrote. Lists it; --yes deletes.")
    clean.add_argument("config", type=Path)
    clean.add_argument("--yes", action="store_true",
                       help="Actually delete. Without it nothing is removed.")
    clean.add_argument("--attenuation", action="store_true",
                       help="Also remove a scan-level attenuation directory "
                            "left beside the run directories by an older "
                            "version or by the legacy pipeline.")
    clean.add_argument("--eigenflats", action="store_true",
                       help="Also remove this config's cached eigenflat "
                            "bases. They are shared by every backend run on "
                            "the scan and cost real time to rebuild.")
    clean.set_defaults(func=cmd_clean)

    config_set = subparsers.add_parser(
        "config-set", parents=[common],
        help="Set values in a config file by dotted key.")
    config_set.add_argument("config", type=Path)
    config_set.add_argument(
        "assignment", nargs="+", metavar="KEY=VALUE",
        help="Dotted key and value, e.g. prep.clip.y=350:1600 or "
             "retrieval.window=5. A start:stop pair becomes a range; null "
             "clears a section; JSON is accepted, so post.params={} empties "
             "a parameter set when changing method.")
    config_set.add_argument("--dry-run", action="store_true",
                            help="Show the changes without writing them.")
    config_set.set_defaults(func=cmd_config_set)

    background = subparsers.add_parser(
        "background", parents=[common],
        help="Detect the sample-free background areas.")
    background.add_argument("config", type=Path)
    background.add_argument("--apply", action="store_true",
                            help="Write the detected areas into the config.")
    background.add_argument("--plot", metavar="FILE",
                            help="Save a plot of the detection.")
    background.add_argument("--projections", type=int, default=16,
                            help="Projections to sample, spread over all "
                                 "angles (default 16).")
    background.add_argument("--step", type=int, default=0,
                            help="Modulator step read from each projection "
                                 "(default 0).")
    background.add_argument("--flats", type=int, default=5,
                            help="Flats averaged per group not in the "
                                 "eigenflat cache (default 5; 0 for all).")
    background.add_argument("--min-beam", type=float, default=0.1,
                            help="Exclude columns and rows below this fraction "
                                 "of the beam's centre (default 0.1).")
    background.add_argument("--min-flat-over-dark", type=float,
                            help="Exclude columns and rows whose flat is less "
                                 "than this many times the dark (default "
                                 "prep.background_min_flat_over_dark, 2).")
    background.add_argument("--margin", type=int, default=40,
                            help="Pixels kept between the areas and the sample "
                                 "(default 40).")
    background.add_argument("--noise-factor", type=float, default=2.0,
                            help="A column is empty below this multiple of the "
                                 "noise floor (default 2).")
    background.add_argument("--fov-mode", choices=("single", "double"),
                            help="Default: the config's prep.background.fov_mode.")
    background.set_defaults(func=cmd_background)

    focus = subparsers.add_parser(
        "focus", parents=[common],
        help="Find the rotation-axis shift automatically.")
    focus.add_argument("config", type=Path)
    focus.add_argument("--low", type=float, default=-50.0,
                       help="Lowest shift to try, in pixels (default -50).")
    focus.add_argument("--high", type=float, default=50.0,
                       help="Highest shift to try (default 50).")
    focus.add_argument("--steps", type=int, default=11,
                       help="Candidates per pass (default 11).")
    focus.add_argument("--refinements", type=int, default=2,
                       help="Narrower passes around the best value (default 2).")
    focus.add_argument("--rows", metavar="START:STOP",
                       help="Detector rows to reconstruct. A few through the "
                            "sample is enough and keeps each candidate quick.")
    focus.add_argument("--binning", type=int, default=4,
                       help="Bin the previews (default 4). The last pass is "
                            "worth repeating at 1 to choose sub-pixel.")
    focus.add_argument("--projections", metavar="SPEC",
                       help="Projections to reconstruct from, e.g. '0,5,10-20'. "
                            "One turn of a continuous multi-turn scan, rather "
                            "than all of them.")
    focus.add_argument("--metric", default="entropy",
                       choices=("entropy", "l2", "iso-gradient", "gradient",
                                "laplacian", "variance"),
                       help="How a candidate is judged. 'entropy' is the "
                            "criterion for a rotation axis: a misplaced one "
                            "streaks the slice rather than blurring it, and "
                            "the sharpness measures reward streaks. Every "
                            "metric is recorded in metrics.jsonl beside the "
                            "previews either way.")
    focus.add_argument("--apply", action="store_true",
                       help="Write the result to recon.axis_shift_px.")
    focus.add_argument("--force", action="store_true",
                       help="Apply even when the peak is unconvincing.")
    focus.set_defaults(func=cmd_focus)

    stitch = subparsers.add_parser(
        "stitch-offset", parents=[common],
        help="Find the stitch offset of an off-axis 360 degree scan.")
    stitch.add_argument("config", type=Path)
    stitch.add_argument("--around", type=float,
                        help="Centre of the candidates, in pixels. Default: "
                             "the guess from opposing projections.")
    stitch.add_argument("--range", type=float, default=40.0,
                        help="Candidates within this many pixels of the "
                             "centre (default 40).")
    stitch.add_argument("--steps", type=int, default=17,
                        help="Candidates over the range (default 17).")
    stitch.add_argument("--values", type=float, nargs="+",
                        help="Exactly these offsets, in this order.")
    stitch.add_argument("--axis-side", choices=("left", "right"),
                        help="Side of the frame the axis is near. Default: "
                             "from the guess.")
    stitch.add_argument("--row", type=int,
                        help="First detector row reconstructed (default: "
                             "the middle).")
    stitch.add_argument("--channel", choices=("T", "Int_q"), default="T",
                        help="Preview the transmission (default), or the "
                             "phase integrated from the stitched dx and dy.")
    stitch.add_argument("--binning", type=int, default=4,
                        help="Bin the previews (default 4).")
    stitch.add_argument("--max-pairs", type=int,
                        help="Reconstruct from at most this many opposing "
                             "pairs, evenly spread.")
    stitch.add_argument("--apply", action="store_true",
                        help="Write the best offset and the axis side.")
    stitch.set_defaults(func=cmd_stitch_offset)

    paganin = subparsers.add_parser(
        "paganin-sweep", parents=[common],
        help="Preview slices of the attenuation, Paganin-filtered at several "
             "delta/beta.")
    paganin.add_argument("config", type=Path)
    paganin.add_argument("--values", type=float, nargs="+", required=True,
                         help="delta/beta values, in this order.")
    paganin.add_argument("--row", type=int,
                         help="First detector row reconstructed (default: "
                              "the middle).")
    paganin.add_argument("--binning", type=int, default=4,
                         help="Bin the previews (default 4).")
    paganin.set_defaults(func=cmd_paganin_sweep)

    bin_volume = subparsers.add_parser(
        "bin-volume", parents=[common],
        help="Bin a reconstructed volume by 2, 4, ... along all three axes, "
             "into reco_b<N> beside it.")
    bin_volume.add_argument("config", type=Path)
    bin_volume.add_argument("--signal", default="phase",
                            choices=("phase", "attenuation", "darkfield"))
    bin_volume.add_argument("--factor", type=int, default=2)
    bin_volume.add_argument("--method", default="mean", choices=("mean", "sum"))
    bin_volume.add_argument("--delete-source", action="store_true",
                            help="Delete the full-resolution slices once every "
                                 "binned slice is written.")
    bin_volume.add_argument("--workers", type=int,
                            help="Threads reading and writing (default: the "
                                 "cores, at most 16).")
    bin_volume.set_defaults(func=cmd_bin_volume)

    validate = subparsers.add_parser("validate", parents=[common],
                                     help="Check a config file.")
    validate.add_argument("config", type=Path)
    validate.add_argument("--check-data", action="store_true",
                          help="Also open the scan and build the eigenflats.")
    validate.set_defaults(func=cmd_validate)

    timing = subparsers.add_parser(
        "timing", parents=[common],
        help="How long each recorded job of the scan waited and ran (sacct).")
    timing.add_argument("config", type=Path)
    timing.set_defaults(func=cmd_timing)

    chain = subparsers.add_parser(
        "chain", parents=[common],
        help="Submit a run's stages as SLURM jobs that wait for each other.")
    chain.add_argument("config", type=Path)
    chain.add_argument("--stages", metavar="LIST",
                       help="Comma-separated subset, in order; default "
                            + ",".join(CHAIN_STAGES) + ". Stages that do not "
                            "apply to the config are skipped.")
    chain.add_argument("--after", metavar="JOBID",
                       help="Make the first stage wait for this job.")
    chain.add_argument("--redetect-background", action="store_true",
                       help="Detect the background areas even if set.")
    chain.add_argument("--focus-projections", metavar="SPEC",
                       help="Projections for the axis search, e.g. one turn "
                            "of a multi-turn scan.")
    chain.add_argument("--retrieve-memory", default="64GB")
    chain.add_argument("--environment", help="Environment to activate on the nodes.")
    chain.add_argument("--cpu-partition", default="allcpu")
    chain.add_argument("--gpu-partition", default="allgpu")
    chain.add_argument("--gpu-constraint", default="A100|H100")
    chain.add_argument("--json", action="store_true",
                       help="Also print the job ids as JSON.")
    chain.add_argument("--dry-run", action="store_true",
                       help="Write the scripts without submitting them.")
    chain.set_defaults(func=cmd_chain)

    submit_parser = subparsers.add_parser(
        "submit", parents=[common],
        help="Submit a config to SLURM as an array job.")
    submit_parser.add_argument("config", type=Path)
    submit_parser.add_argument(
        "--stage",
        choices=("all", "prepare", "retrieve", "stitch", "integrate",
                 "reconstruct", "paganin", "bin"),
        default="all")
    submit_parser.add_argument("--array", default="1-20",
                               help="Array spec, e.g. '1-100' or '1-100%%10' to "
                                    "cap concurrency. Default 1-20. For "
                                    "--stage prepare there is one task per "
                                    "flat group, so more tasks than modulator "
                                    "steps simply idle.")
    submit_parser.add_argument("--partition", default="allcpu")
    submit_parser.add_argument("--command", default="run",
                               choices=("run", "focus"),
                               help="Which mobato command to submit. 'focus' "
                                    "searches for the rotation axis, which "
                                    "reconstructs and so needs a GPU like any "
                                    "other reconstruction.")
    submit_parser.add_argument("--constraint", metavar="FEATURES",
                               help="Node features to require, e.g. 'A100' or "
                                    "'A100|V100'. Where GPUs are node features "
                                    "rather than a gres this is how one is "
                                    "chosen; `scontrol show node <n>` lists "
                                    "them.")
    submit_parser.add_argument("--gpus", type=int,
                               help="GPUs per task. Reconstruction needs one; "
                                    "retrieval and integration need none.")
    submit_parser.add_argument("--time", default="0-05:00:00")
    submit_parser.add_argument("--memory", default="250GB")
    submit_parser.add_argument("--environment",
                               help="Environment to activate on the node.")
    submit_parser.add_argument("--log-dir")
    submit_parser.add_argument("--job-name")
    submit_parser.add_argument("--extra", metavar="ARGS",
                               help="Extra arguments for the stage, e.g. "
                                    "\"--subdir umpa_w5/t000 --projections "
                                    "0-199\".")
    submit_parser.add_argument("--dry-run", action="store_true",
                               help="Write the script but do not submit it.")
    submit_parser.set_defaults(func=cmd_submit)

    run = subparsers.add_parser("run", parents=[common],
                                help="Run pipeline stages for a config.")
    run.add_argument("config", type=Path)
    run.add_argument(
        "--stage",
        choices=("all", "prepare", "retrieve", "stitch", "integrate",
                 "reconstruct", "paganin", "bin"),
        default="all",
        help="Which stage(s) to run. Default: all enabled ones, in order.")
    run.add_argument("--projections", metavar="SPEC",
                     help="Subset, e.g. '0,5,10-20'. Default: all.")
    run.add_argument("--subdir", metavar="NAME",
                     help="Write the reconstruction here instead of the run's "
                          "own directory, e.g. 'umpa_w5/t000'. One volume per "
                          "time step of a continuous scan.")
    run.add_argument("--channel", metavar="NAME",
                     help="Reconstruct this channel instead of recon.channel. "
                          "A MIST run writes df, df_pos, df_neg, T and phase, "
                          "and each is a separate volume. With --stage stitch: "
                          "stitch only these channels, e.g. 'T' or 'T,df'.")
    run.add_argument("--signal", choices=("phase", "attenuation", "darkfield"),
                     help="Reconstruct this signal: the phase (recon.channel) "
                          "into reco/, the attenuation (-ln T) into reco_T/, "
                          "the dark field into reco_df/. A stitched scan's "
                          "from its stitched channels.")
    run.add_argument("--binning", metavar="FACTORS",
                     help="Reconstruct at these binnings instead of "
                          "recon.binning, e.g. '2' or '2,4'. Each goes to "
                          "reco_b<N>/ beside reco/.")
    run.add_argument("--executor", choices=("serial", "process", "ray"))
    run.add_argument("--workers", type=int)
    run.set_defaults(func=cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(-1 if args.quiet else args.verbose)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        if args.verbose:
            raise
        # The full traceback only with -v.
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
