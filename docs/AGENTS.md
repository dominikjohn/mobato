# Using mobato as an agent

For AI agents (Claude Code, Codex, ...) asked to process scans with mobato.
Every step is a command line call; `mobato <command> --help` describes each
one. A person decides the scientific settings and anything that deletes data;
the agent runs, checks and reports.

The unattended watcher with its own agent is described in
[automation.md](automation.md); its instructions are in
`templates/beamtime/CLAUDE.md`.

## Rules

- **Raw data is read only.** Nothing is written under a beamtime's `raw/`.
- **Results go where mobato puts them**: `processed/<scan>/<run>/` and
  `scratch_cc/<scan>/` of the scan's beamtime, from `scan.path` and
  `output.root` in the config. Tests and experiments go to a folder of their
  own, never into another scan's results.
- **Nothing is deleted without the person's yes** to the exact list.
  `mobato clean <config>` only lists what a run wrote; `--yes` deletes it.
- **Scientific settings are the person's decision**: `retrieval.backend`,
  `retrieval.window`, `retrieval.params`, `post.*`, `prep.n_components`,
  `stitch.*`. Propose changes; do not make them silently.
- **No duplicate jobs.** Before submitting, check `mobato scans <beamtime>`
  and `squeue -u $USER`. A step that still runs is left alone.
- **The config is the record.** Change settings with `mobato config-set`, so
  the next run and the GUI see them; do not pass one-off values around it.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | done |
| 1 | ran, but the result failed or is doubtful: projections failed, `focus` did not apply a shift, a sweep found no clear optimum. Read the output before going on. |
| 2 | could not run: config incomplete or invalid, input missing, wrong arguments |

## Finding out what is there

```bash
mobato loaders                                 # how facilities store raw data
mobato backends                                # retrieval methods available here
mobato scans <beamtime> --json                 # every scan: type, progress, next step
mobato info <loader> <beamtime>/raw <scan>     # what one scan records
mobato provenance processed/<scan>/<run>       # what produced a results directory
mobato timing <config>                         # how long its jobs waited and ran
```

`<loader>` is `desy_dpc` (P05/P07, one folder per modulator step),
`desy_interlaced` (P05/P07, modulator moving during the rotation), `p10`
(P10 GINIX) or `monash_mct` (Australian Synchrotron MCT).

`mobato scans --json` is the status to act on. `--fast` skips opening each
scan, when only the counts matter.

## Writing a config

```bash
mobato config-init <loader> <beamtime>/raw <scan> -o <config>
mobato config-init <loader> <beamtime>/raw <scan> --like <earlier config> -o <config>
mobato config-set <config> retrieval.window=3 --dry-run     # shows the change
mobato config-set <config> retrieval.window=3
mobato validate <config>                                    # --check-data also opens the scan
```

`--like` copies every setting of an earlier scan of the same setup and changes
only the scan; this is the normal way for a series. Keys are dotted paths of
the YAML (`prep.background.left_x=0:300`); `start:stop` becomes a range,
`null` clears a section.

Settings the data decides, each with a command that writes its result into
the config with `--apply`:

| Setting | Command | When |
|---|---|---|
| background areas | `mobato background <config> --apply` | after `prepare`; `--fov-mode double` for off-axis scans |
| stitch offset | `mobato stitch-offset <config> --apply` | off-axis 360° scans, after retrieval |
| rotation axis | `mobato focus <config> --rows <a>:<b> --apply` | before the reconstruction; a few rows through the sample |

Each prints what it found and why. Exit code 1 means it wrote nothing: read
the output (best value at the edge of the range, no clear optimum, no empty
columns) and report rather than forcing a value.

## Running

On a SLURM cluster, submit the whole chain; each stage waits for the last:

```bash
mobato chain <config> --dry-run        # writes the job scripts, submits nothing
mobato chain <config> --json           # submits; prints and records the job ids
mobato chain <config> --stages integrate,reconstruct   # from a stage on
```

Stages: `prepare`, `background`, `retrieve`, `stitch`, `integrate`, `focus`,
`reconstruct`; those that do not apply to the config are skipped. The job ids
are recorded in `chain_<scan>.json` beside the config, where the GUI finds
them.

One stage, as a SLURM array or on the current machine:

```bash
mobato submit <config> --stage retrieve --array 1-40
mobato run <config> --stage integrate --executor process --workers 16
```

Array tasks share the work through a task database in the run directory.
Every stage skips projections whose output exists, so rerunning a stage
completes it rather than starting over; to recompute existing output, it must
be deleted first, with the person's yes.

## Following and recovering

- **Status:** `mobato scans <beamtime> --json`; `squeue -u $USER`;
  `sacct -j <job> -X -o JobID,State,ExitCode,Elapsed,MaxRSS`.
- **Logs:** `~/slurm_logs/<stage>-<scan>-<job>_<task>.out`, the scan name cut
  to 16 characters (`--log-dir` of `mobato submit` sets the directory). The
  last exception line names the cause.
- **A stage failed:** find the cause first. Out of memory, a time limit or a
  node failure: resubmit that stage and the later ones with
  `mobato chain <config> --stages <failed>,<later>`, with more memory if it
  ran out. Anything in the data or the config: report.
- **Cancelled before it started:** a job it waited on failed or was
  cancelled. Resubmit from the first stage whose output is incomplete.

## Reporting

After each piece of work, a few lines for the person: which scans, which
stages ran or were submitted (job ids), what was found (`background`, `focus`,
`stitch-offset` results), what failed and why, and what is left for them to
decide.

## From Python

```python
from mobato.config import load_config
from mobato.pipeline import (run_integration, run_preparation,
                             run_reconstruction, run_retrieval, run_stitching)

config = load_config("<config>")
run_preparation(config)
run_retrieval(config)
if config.stitch.enabled:
    run_stitching(config)
run_integration(config)
run_reconstruction(config)
```

Each returns a `StageReport`: `attempted`, `succeeded`, `skipped`, and
`failed` as (projection, error) pairs.
