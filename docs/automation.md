# Processing a beamtime automatically

`tools/beamtime_watch.py` processes scans as they finish. Run periodically, it
finds scans that have finished, writes each one's config from an earlier
scan's, and submits the whole chain of stages to SLURM. When a stage
fails it cancels the rest of that scan's chain, notifies you, and optionally
calls a Claude agent to diagnose and resubmit.

Repeat scans of one setup need no agent: background detection, retrieval, the
axis search and the reconstruction all run unattended. The agent handles the
failures, within limits set in `templates/beamtime/CLAUDE.md`.

## Pieces

| | |
|---|---|
| `mobato background <config> --apply` | detects the sample-free background areas and writes them into the config |
| `mobato chain <config>` | submits prepare, background, retrieve, (stitch, integrate), focus and reconstruct as jobs that each wait for the last |
| `mobato config-init ... --like <config>` | a new scan's config, with every setting from an earlier one |
| `mobato scans <beamtime> --json` | the beamtime's processing status, for scripts |
| `tools/beamtime_watch.py` | the watcher |
| `templates/beamtime/` | the agent's instructions and permissions |

### Background detection

The usable field is where the mean flat reaches `--min-beam` (default 0.1) of
the beam's central level, and is at least `--min-flat-over-dark` (default
`prep.background_min_flat_over_dark`, 2) times the dark, in columns. Rows stop
at 30 %, where vertical beam motion is largest. A run of columns at its end
that departs from empty beam, lies mostly below 30 % of the centre and is
apart from the sample is a beam edge that moved between flats and projection;
the field ends 40 px before it.

Within the field, each column is scored by the largest deviation of the
transmission from 1 over 16 projections spread across the scan. Columns above
twice the noise floor (at least 0.03) count as sample. Beam drift is taken
from each projection's brightest 32 px of columns, once for the whole frame
and once row by row (vertical beam motion shows at the beam's top and
bottom); the smaller deviation counts. The noise floor is that of the
emptiest 32 px, so 32 px of empty beam anywhere in the field is enough, for
example beside a sample that fills most of an off-axis scan's field.

Each projection is read at one modulator step (`--step`, default 0) and
divided by the mean of `--flats` (default 5) flats of its group, or by the
eigenflat cache's mean flat. The areas are the empty columns outside the
sample, `--margin` (default 40 px) away from it. The margin covers the faint
edge of a rounded sample and the angles between the sampled projections.

`--plot` saves a figure: minimum transmission with the areas, beam profile,
and column scores against the threshold. When no valid areas are found the
command proposes none and says why. For an off-axis scan use
`--fov-mode double`. Detection reads mean flats from the eigenflat cache, so
it runs after `prepare`, which does not need background areas.

Inside the areas, the flat fit itself leaves out pixels whose flat, in any
flat group, is less than `prep.background_min_flat_over_dark` times the
dark. The log says how many, and warns when that is more than half of the
areas.

### The chain

Each stage is a separate job with `afterok` on the previous one. `focus` runs
on the middle four rows and exits non-zero when its result is doubtful, which
stops the chain before reconstruction. Stages that do not apply are skipped:
integration for MIST, background detection when the areas are set (unless
`--redetect-background`). The submitted job ids are written to
`chain_<scan>.json` beside the config.

The chain reconstructs all projections as one volume. For time-resolved scans,
use the interlaced notebook
(`notebooks/interlaced_time_resolved.ipynb`) for the per-turn volumes.

### When a scan counts as finished

A scan is finished when another scan has been written to since, or when its
raw data has not changed for `--settle` minutes (default 20). The second rule
is only needed for the last scan of a session, so `--settle` must exceed the
time one modulator step takes. Changes are read from the modification times
of the scan's folders or files, their immediate subdirectories and their HDF5
files; each loader says which paths belong to a scan.

Scans that have results when the watcher first sees them, such as the
template scan, are left alone unless named with `--only`.

A finished scan is then opened with the loader. It is held, not processed,
when

- the loader refuses it: `unreadable: ...`. A scan stopped during a step
  leaves that step with fewer projections than the others, or a NeXus file
  without a complete frame table, and the DESY loader refuses both;
- its number of modulator steps is not one of `--steps`, e.g.
  `--steps 9 16`: `incomplete (4 steps, not 9 or 16)`. This catches a scan
  stopped between two steps, which otherwise looks like a complete scan with
  fewer steps. A 16-step scan stopped after step 008 has 9 steps and is not
  caught.

Both are notified once. To process a held scan after all, for example with
the complete steps only, set `scan.options.steps` in its config and run
`mobato chain` by hand. `--retry <scan>` makes the watcher check it again.

## Setting up

### 1. Check with DESY IT

- whether `scrontab` (SLURM's cron) can be used on Maxwell, or a crontab on a
  login node;
- for the agent only: whether Maxwell nodes may reach `api.anthropic.com` over
  HTTPS, and whether running an automated agent under your account is
  acceptable. The agent must run inside DESY: the bastion needs an OTP, so no
  outside machine can drive Maxwell unattended.

### 2. Make a template

Process the first scan of a setup interactively, with the notebook or the CLI,
until it reconstructs well. Its `processed/<scan>/mobato.yaml` is the
template for the rest of the beamtime.

### 3. Try it

```bash
SRC=/asap3/petra3/gpfs/common/p05/micro_phase/mobato-src
BT=/asap3/petra3/gpfs/p05/2025/data/<beamtime>
python3 $SRC/tools/beamtime_watch.py $BT --loader desy_dpc \
    --template $BT/processed/<first scan>/mobato.yaml --steps 9 16 --dry-run
```

`--dry-run` lists the commands it would run. Then run it without, for one scan
(`--only <scan>`), and follow the jobs with `squeue -u $USER`. State is kept
in `processed/mobato_watch.json`; `processed/mobato_watch.html` is a status
page.

### 4. Schedule it

With scrontab (`scrontab -e`), every ten minutes:

```
#SCRON --partition=allcpu --time=00:20:00
*/10 * * * * PATH=/asap3/petra3/gpfs/common/p05/micro_phase/mobato/bin:$PATH python3 /asap3/petra3/gpfs/common/p05/micro_phase/mobato-src/tools/beamtime_watch.py /asap3/petra3/gpfs/p05/2025/data/<beamtime> --loader desy_dpc --template /asap3/.../processed/<first scan>/mobato.yaml --steps 9 16 --notify '<command>'
```

Runs hold a lock, so one that overlaps the previous exits at once.

### 5. Notifications

`--notify` is a command with `{message}` replaced, e.g. for a Mattermost
incoming webhook:

```
--notify 'curl -s -X POST -H "Content-Type: application/json" -d "{\"text\": \"$(echo {message})\"}" https://<mattermost>/hooks/<id>'
```

or `mail -s mobato you@desy.de <<< {message}`.

### 6. The agent (optional)

1. Install Claude Code in your home directory (see Anthropic's documentation)
   and authenticate it on Maxwell. Keep any API key in a file readable only by
   you.
2. Copy the agent's instructions and permissions into the beamtime's
   `processed/` directory:

   ```bash
   cp $SRC/templates/beamtime/CLAUDE.md $BT/processed/
   cp -r $SRC/templates/beamtime/.claude $BT/processed/
   ```

   `CLAUDE.md` says which failures the agent may fix and how; edit it for the
   beamtime. `.claude/settings.json` allows only mobato's commands, `squeue`,
   `sacct` and reading files, and denies deleting, cancelling and editing.
   Check the permission syntax against your Claude Code version.
3. Add `--agent` to the watcher:

   ```
   --agent 'claude -p "$(cat {prompt})" --max-turns 30'
   ```

On a failure the watcher writes `processed/<scan>/agent_prompt_<stage>.md`,
runs the agent in `processed/`, saves its output to
`processed/<scan>/agent_<time>.log`, and reads the final `RESULT:` line. After
`RESULT: resubmitted` it follows the new jobs. The agent runs at most twice
per scan; after that you are notified only.

Scientific choices (the backend and its parameters, the integration method)
stay with you: the agent's instructions forbid changing them.
