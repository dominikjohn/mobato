# The beamtime GUI

Lists a beamtime's scans with their processing status and starts each scan's
next step with one click. It follows the notebooks' steps and SLURM
resources, for each of the three scan types.

## Starting it

From the repository root:

```bash
./mobato                                   # the last beamtime opened
./mobato /asap3/petra3/gpfs/p07/2026/data/<beamtime>
./mobato --help                            # the available GUIs
```

On Maxwell, run it on a display node (FastX). `./mobato` uses the shared
environment's interpreter, `/asap3/petra3/gpfs/common/p05/micro_phase/mobato`,
and this checkout's `src/`, so no activation is needed. Elsewhere it uses
`python3` on `PATH`; `MOBATO_PYTHON=/path/to/python ./mobato` picks another.

`python -m mobato.gui` does the same from an activated environment.

It needs the `gui` extra (qtpy, PyQt5, qtawesome):

```bash
python -m pip install -e '.[gui]'
```

The windows use IBM Plex Sans and Plex Mono, bundled in
`src/mobato/gui/fonts/` under the SIL Open Font License, so they look the
same on any display node.

| Option | |
|---|---|
| `--environment PREFIX` | Environment activated on the compute nodes. Default: the one running the GUI. |
| `--fast` | Do not open the scans. Quicker on a large beamtime; progress then has no totals and `prepare` cannot be sized. |

## Scan types

| Type | Notebook | Steps |
|---|---|---|
| Single FOV | [`single_fov.ipynb`](../notebooks/single_fov.ipynb) | eigenflats, retrieval, integration, axis search, reconstruction |
| Double FOV (off-axis 360°) | [`offaxis_360.ipynb`](../notebooks/offaxis_360.ipynb) | eigenflats, retrieval, stitching, integration, reconstruction; no axis search, the stitch offset places the axis |
| Interlaced, time resolved | [`interlaced_time_resolved.ipynb`](../notebooks/interlaced_time_resolved.ipynb) | eigenflats, retrieval, integration, axis search on the first half-turn, one reconstruction per half-turn |

Once a scan has a config, its type is read from it: `scan.loader:
desy_interlaced` is interlaced; `stitch.enabled` or
`prep.background.fov_mode: double` is double FOV; anything else single FOV.
Change the config to change the type.

Before that, the type is detected (the scan-type switch shows it as "Auto"):
interlaced if the scan was found by the `desy_interlaced` loader, double FOV
if it rotates through 270° or more, else single FOV. The rotation is read
from step 000's NeXus scan log (`s_rot` of the projection frames) and shown
in the scan's info line. The switch overrides the detected type when the
config is created; it starts at Auto for each selected scan, and the
background dialog follows it:

- **Double FOV** enables stitching, sets `fov_mode: double` and keeps only the
  background area on the free side. "Create config" first opens the
  background dialog (below), so the side is chosen on the scan's preview.
  `stitch.offset_px` stays unset until "Find stitch offset" (below) sets it;
  stitching waits for it.
- **Interlaced** writes the config with the `desy_interlaced` loader and the
  given `period` (modulator positions per projection, not recorded in the
  files) and `flat_cycle` (2 when the modulator sweeps forward and back).
  Its reconstruction is one array job, task *i* reconstructing half-turn
  *i*−1 into `<run>/tNNN/`, from the projection angles.

"Background…" runs the detection of `mobato background` on the raw scan:
the illuminated field, the columns the sample passes through, and the empty
strips beside it, shown on the minimum transmission over 16 projections
spread over all angles. Each projection is read at modulator step 0 only
and divided by the mean of 5 flats of its group (the eigenflat cache's mean
flat once the eigenflats are prepared). A bar counts what has been read;
cancelling stops the detection at the next file.

The detected areas are filled in. Rows, strips and, for double FOV, the free
side can be changed in the fields or by dragging an edge on the image.
"Same rows for both strips" (on by default) keeps one row range; unticked,
each strip has its own rows (`prep.background.left_y`, `right_y`), and
dragging a strip's top or bottom edge moves only that strip. "Accept" takes
what is shown into the new config.

The image is the whole frame, beam edges included, by default in `jet` on
transmission 0.3–1.1 (as `viz.show_background_areas` draws it). The areas
are darkened and framed in white, so anything reaching into them stays
visible. "View" switches to grey on the image's own 1st to 99th percentile,
with the areas in green, or to the mean flat over the dark current (1 to 6).
Pixels of the areas whose flat is less than
`prep.background_min_flat_over_dark` (2) times the dark are hatched: their
counts are mostly dark current, and the flat fit leaves them out. Under the
fields, each area shows its flat over dark (least, most, median) and the
share of its pixels used.

When no areas are found, the dialog gives the reasons, and the strips start
from config-init's guess from the frame size, drawn as yellow dashes, on the
brighter side for a double field of view. If detection fails, the areas
start from config-init's guess and are set by hand. For single FOV the
dialog is optional; config-init's guess is used otherwise.

For a scan with a config, "Background" in the Files row opens the same
dialog with the config's current areas listed beside the detection; "Load
these" puts them in the fields. A scan that rotates through 270° or more
with a single-FOV config is first offered conversion to double FOV
(stitching on, one free side), written with the accepted areas. Accepting
writes the areas to `mobato.yaml`.

Retrieval is the first step to use the areas. Submitting it for a scan whose
areas were never accepted on the preview, or are incomplete (e.g. single FOV
with one strip unset), opens the dialog first, and retrieval is submitted
only once they are accepted. While the areas are incomplete the button stays
usable and its hint says so; "Submit all remaining" does the same before
submitting the chain. Accepted scans are listed in
`processed/mobato_gui.json`. Changing the areas after retrieval does not
change what was retrieved: reset the scan, keeping `mobato.yaml`, to
retrieve again.

Every type sets `recon.enabled: true`. A config started from another scan's
("Start from") keeps that scan's settings and is converted to the chosen type.

## What it shows

Each scan's steps, and the state of each:

| Step | Done when | Job |
|---|---|---|
| Config | `processed/<scan>/mobato.yaml` exists | `mobato config-init`, locally |
| Eigenflats | every flat group's basis is in `scratch_cc/<scan>/eigenflats/` | `prepare`, one array task per flat group, `allcpu` |
| Retrieval | `dx` (UMPA, UMPA3) or `df`/`df_pos` (MIST) for every projection | `retrieve`, 100 tasks, 64 GB, `allcpu`; UMPA3: 8 tasks, one GPU node each, 8 h, `allgpu` |
| Stitching | `dx_stitched` for every projection with an opposing partner, the first half-turn (2500 of 5000 for a full turn); double FOV only | `stitch`, 100 tasks, `allcpu` |
| Integration | `Int_q` for every projection; double FOV: for every stitched one, from `dx_stitched`/`dy_stitched`, with the free strips at both outer edges as background | `integrate`, 100 tasks, 16 GB, `allcpu` |
| Axis search | `recon.axis_shift_px` set, or the focus job completed | `mobato focus --apply`, `allgpu`, A100/H100 |
| Reconstruction | every slice in `reco/`: the rows of the projections reconstructed (`recon.channel`), within `recon.rows`, over `recon.binning`; interlaced: every `tNNN/reco/` | `reconstruct`, 5 tasks sharing the blocks of rows, 128 GB, `allgpu`, A100/H100; interlaced: one task per half-turn |

### Whose turn it is

Each scan in the list carries a mark (`workflow.attention`):

| Mark | Meaning | When |
|---|---|---|
| ● (blue, filled) | needs manual input | the config cannot be read or its scan type does not match the rotation; a step or a volume failed, or tasks of a running step died; background areas missing; the stitch offset to pick (retrieval done, no offset sweep running); the axis search ended without writing a shift; a config field unset; or nothing runs and the next step is to be submitted |
| ○ (amber, hollow) | running | a job of the scan is pending or running (steps, volumes, filters, binnings, sweeps), the scan is still being written, or it is being reset; nothing is needed until it ends |
| none | done, or not started | every step done; or no config yet ("Create config" in Next) |

Input the pipeline cannot go on without is shown even while other jobs
run. The Next column names what to do, in blue where it needs you, muted
otherwise; its tooltip gives the reason. The step it concerns shows "your
input" with the dot in place of its state (a failed step keeps "failed"),
and the line under the Next button starts with "● Your input:" or
"○ Running on its own:". The header counts the scans needing input. A step
whose job is only pending shows as queued rather than running.

### Controls and their inputs

Each tool is enabled only once what it opens exists; disabled, its
tooltip ends with what it waits for.

| Control | Enabled when |
|---|---|
| Preview | a step or volume has output on disk; it opens the selected row if that has output, else the running, partial or last done one |
| Background | the scan has a config and can be opened |
| Axis | single FOV: the axis search has written slices. Double FOV (Offset): the retrieval is done or the offset is set |
| Settings, Apply to other scans…, Config, Copy config path, Reset step… | the scan has a config |
| Bin volume… | a reconstruction is complete |
| Job log, Timing | a job has been submitted |
| Failures | a task of a recorded job ended without completing |
| Filtered attenuation: Add… | the retrieval wrote the step-mean transmission |

Preview lists only volumes whose directory exists.

Each step with a known total has a progress bar, e.g. integrated
projections of all projections or eigenflat groups of all groups; the scan
list shows that of the step in hand. With auto-refresh on, the listing is
re-read every 60 s, every 20 s while a job runs.

A scan still being written ("acquiring": its raw data changed within the
settle time, 10 minutes by default and set with the cog button, and no later
scan has been written to since) gets no config, nor does one whose files cannot
be opened ("unreadable", e.g. a NeXus file missing for a step). The newest
scan of a beamtime has no later scan to end it, so it is acquiring until the
settle time has passed; "Mark as finished" ends it at once and is remembered
in `processed/mobato_gui.json`.

States: done, running (pending, running, or submitted within the last
15 minutes and not yet known to `sacct`), failed, partial (some output, no
job), todo, skipped (the config disables the step; the reason is shown).

Output on disk decides "done". Job states come from `sacct` for the jobs
recorded in `processed/<scan>/mobato_jobs.json` (written by the GUI) and
`chain_<scan>.json` (written by `mobato chain`); the newest job per step is
used.

Under Reconstruction its volumes are listed: the phase, which is the step
itself, then the attenuation and the dark field, which are made on request.
Each has its own button ("Reconstruct", "Resume", "Resubmit") once the
retrieval is done, and is not part of "Next step" or "Submit all remaining".

| Volume | Reconstructed from | Written to | Unit |
|---|---|---|---|
| Phase | `recon.channel` (`Int_q`) | `reco/` | electron density, 1/nm³ (`recon.electron_density`), else 1/m |
| Attenuation | −ln `T` | `reco_T/` | linear attenuation coefficient, 1/cm |
| Dark field | −ln `df` (UMPA); `df_pos` as it is (MIST); listed only when the retrieval wrote it | `reco_df/` | arbitrary units, not calibrated |

Each is a `reconstruct --signal attenuation` (or `darkfield`) job like the
phase's, with its own task database. A double FOV scan's volume is made from
the stitched channel: when `T_stitched` (or `df_stitched`, `df_pos_stitched`)
is incomplete, a `stitch --channel T` job is submitted first and the
reconstruction waits for it (afterok). "Cancel jobs…" includes both.

A step whose config fields are unset (`config.missing_for`), such as the
background areas or the stitch offset, is blocked: the hint under the button
names the fields to set.

Integration and stitching jobs run 16 process workers per array task
(`--executor process --workers 16`, 64 GB) when the config's
`execution.executor` is `serial`, the default; a config that sets another
executor keeps it. Retrieval follows the config: each process worker holds
its own copy of the eigenflat bases, so its memory grows with the workers.

While a step runs, the time left and when it should be done, in this
computer's local time ("50 min left · done ≈ 16:09", with the weekday if not
today), are shown highlighted under the steps, and the finish time in the
scan list; below them the speed: items per minute and the time per item in
each running task. Both come from the modification times of the files
written in the last 15 minutes.

"Reset step…" undoes the step selected in the list: it cancels the step's
running or queued jobs (and those queued on them), deletes its output (the
eigenflat cache; the retrieved, stitched or integrated channels; the axis
search's slices; the slices of `reco/` and `reco_bN/`, or of one volume on
request), its task databases and provenance records, and forgets its jobs.
Resetting the axis search sets `recon.axis_shift_px` back to 0. "Also the
later steps" takes the steps made from it along, e.g. the reconstructions
with the integration. The raw data and the config are kept.

## Starting a step

The primary button starts the scan's next step: the first one that is not
done, running or skipped. A failed step is offered again ("Resubmit"), a
partial one resumed. While the step before is still running, the button
reads "Queue: …": the job is submitted with `--dependency=afterok:<job>` and
SLURM starts it only once that step has finished successfully. "Submit all
remaining" submits every remaining step at once, each waiting for the last,
up to the first blocked step.

"Preview" opens a window beside the main one that follows what a step
writes, for the step selected in the list, else the running one, else the
last done:

| Step | Shown |
|---|---|
| Eigenflats | a flat group's mean flat and first two components, from the cache |
| Retrieval | dx, dy and T of one projection (MIST: the channels it writes) |
| Stitching | the stitched channels of one projection |
| Integration | Int_q of one projection |
| Reconstruction | one slice of `reco/`, `reco_T/` or `reco_df/`, chosen above it; interlaced, of every `tNNN/reco/` |

The eigenflats are browsed, not followed: the window lists the prepared
flat groups (one per modulator step) once, starts at the first, and the
slider goes through them. For the other steps it looks every 3 s for the
most recently written item and shows it. "Freeze" holds the one shown, and
the slider then steps through all items, in index order. "Newest" goes back to live. Several windows can be open.
Selecting the attenuation or the dark field in the steps opens on that
volume. Slices are followed live only while a reconstruction, filter or
binning job of the scan runs; otherwise they are browsed from the first.
Changing the volume while browsing or frozen shows the slice at the same
height: the same fraction through the volume, so slice 10 or 11 of the full
resolution is slice 5 of a volume binned by 2. Unfrozen and live, it
follows the newest slice of the other volume. The grey-level window and the
zoom stay as they are.

A slice has a grey-level bar on its right, from the window's black to its
white value, in the volume's unit, with what the values are along its side
(table above).

Each image there and in the stitch offset window has its grey-level window
above it: from percentiles of the image (1–99 % by default, 0.1–99.9 %,
5–95 %, or its full range), or typed in as the values shown black and white.
Typing one switches the choice to "custom", which holds the typed values for
every image until a percentile is chosen again. "Keep" holds the window when
the image changes, e.g. while stepping the offset or following a live step. The mouse wheel zooms around the cursor
(up to 64 times the fitted size), dragging pans, and a double-click or
"Fit" shows the whole image; beyond 1:1 the pixels are drawn as blocks. The
zoom is kept for the next image, at the same scale and the same point
relative to its centre, so stepping through the sweep's offsets (whose
slices differ in size) stays on the same spot around the axis.

"Axis" shows the axis search's preview slices, one per candidate shift
(`<run>/sweep_axis_shift/`), with the grey-level window and zoom of the
preview (kept from candidate to candidate), and each candidate's score from
the focus job's log, the best one marked. The search refines between
candidates, so the best value may have no preview of its own. "Use this shift" writes the
selected candidate to `recon.axis_shift_px`, "Use best" the refined value.
This also sets the shift when the search declined to apply a doubtful one.

The score is the negative entropy of the slice's histogram (larger is
better): a misplaced axis streaks the slice and spreads its histogram. The
search runs from −40 to +40 px in 11 steps (interlaced: −30 to +30 px in 13),
on 4 rows from the middle at binning 4, with two narrower passes around the
best. "Search again" below the slices submits it over another range, number
of steps or score; like the first it writes its best shift to the config,
and its slices join the others.

Every candidate is scored by every metric, written to
`sweep_axis_shift/metrics.jsonl`; the chosen one decides the best shift.
Below the slices the curves are plotted over the shift, each scaled to its
own range, larger is better, with a triangle at each metric's peak (refined
between candidates as for the best value). The metrics:

| Metric | Score |
| --- | --- |
| `entropy` | negative entropy of the slice's histogram (0.5–99.5 % range) |
| `l2` | root mean square of the slice |
| `iso-gradient` | mean gradient magnitude |
| `gradient` | mean squared gradient (Tenengrad) |
| `laplacian` | variance of the Laplacian |
| `variance` | variance over mean squared |

Clicking a legend entry hides that curve; clicking a point shows its slice;
hovering lists every score of the nearest candidate. The stitch-offset
window plots the same curves over the offset, from the `scores` of each line
in its `scores.jsonl`. Searches without recorded metrics show the job log's
single score.

When some tasks of a running step have ended without completing (failed,
preempted, timed out), "Resubmit N failed task(s)" submits a new array of
that many tasks while the rest still run. Each new task returns every
projection without output to the task database, so the dead tasks' work is
taken over at once; projections the surviving tasks are on may be done
twice. Later steps queued on the old job (`afterok`) would never start, so
they are cancelled; queue them again afterwards.

"Failures" lists the tasks of a step that ended without completing, over
all of the step's jobs, resubmissions included: the state, exit code, node,
run time against the time limit, and memory used against requested (sacct's
`MaxRSS`, `ReqMem`), with a cause in words. The cause is sharpened from the
end of each task's log (`~/slurm_logs/<step>-<scan>-<job>_<task>.out`):
out of memory (`MemoryError`, `Unable to allocate`, the OOM killer), GPU out
of memory, disk full, preemption, time limit, crashes, otherwise the last
exception line. Above the list, the causes are counted, and nodes where three
or more tasks ended are named. Selecting a task shows its log's last 40 lines.
The button counts the failed tasks of the scan's current jobs. It reads the
selected step, else the first with failed tasks.

"Cancel jobs (N)…", shown while the scan has running or queued jobs,
cancels the selected step's job and the later steps queued on it, or, with
no such step selected, every running or queued job of the scan, after a
confirmation listing each job and its task states. Output already written
is kept; the steps show as failed and can be resubmitted or resumed.

Every job asks SLURM to requeue it (`--requeue`): a task preempted on a
shared partition such as `allgpu` is put back in the queue under the same
job id, later steps queued on it keep waiting, and the requeued task does
only what is missing on disk.

Every submission is confirmed with the array size, memory and partition. The
sbatch script is written beside the config as `submit_<step>_<scan>.sh`; job
names are `<step>-<scan>`, as `mobato chain` names them, so logs are
`~/slurm_logs/<step>-<scan>-<job>_<task>.out`. "Job log" shows the newest log
of the selected step, or of the step that failed or runs.

When a refresh finds a step done that was running at the previous one, the
log says so ("✓ <scan>: integration done"), the window is flashed in the
taskbar and the X bell rings; a step that failed is logged in red and
flashed, without the bell. Over FastX the bell sounds on your computer only
if FastX passes it on. The cog turns the bell off.

The cog button sets the environment, partitions, GPU constraint and log
directory. They are kept between sessions, as are the recent beamtimes.

Ctrl+C in the terminal, or closing the window, ends the GUI at once, also
while it is reading in the background. Submitted jobs are not affected.

## Settings

"Settings…" under "Create config" chooses settings for the new config:
retrieval backend and window, eigenflats on or off, eigenflat components,
beam-current correction, background areas, integration method (Fourier, or
the experimental least squares), geometry overrides, stitch offset and
reconstruction options.

- A backend the job environment lacks, such as UMPA without its package or
  UMPA3 without its program, is listed as not installed and cannot be
  chosen. "Install…" shows its install steps, to copy or to run as a job on
  a CPU or GPU node as needed, and checks again afterwards. A retrieval with
  a missing backend is not submitted.
- With eigenflats off, each projection is divided by its flat group's mean
  flat and the eigenflats step is skipped. Retrieval writes to the same run
  directory either way, so reset a retrieved scan, or set
  `retrieval.subdir`, before switching.
- Beam-current correction scales projections and flats alike by the
  recorded ring current; off leaves both unscaled.

The settings are applied after `config-init` writes the config. Only the
fields changed in the dialog are written, so the rest comes from the
template or `config-init`. "Settings" under Tools edits an existing config
the same way. "Config" edits `mobato.yaml` as text in the window; it is
saved only if it parses as a config. "Open folder" opens `processed/<scan>`
in the desktop's file manager, or, on a display node without one, in the
app's own file window ("Copy path" copies the selected file's path). "Copy
config path" copies the path of `mobato.yaml`.

Tools lists the most used first and larger: Preview, Background, Axis
(Offset for a double FOV scan) and Settings. Below them are "Apply to other
scans…", "Open folder" and "Bin volume…", then, smaller, Job log, Failures,
Timing, Config and Copy config path.

"Timing" lists, from sacct, the newest job of each step, volume and sweep:
tasks, submission time, queued (submission to the first task's start,
including waiting for the step before), ran (first task's start to the last
one's end, "so far" while running), the median and longest task, and task
time summed over the tasks. Above the table: first submission to the last
end over all jobs. "Copy as text" copies it tab-separated. The same from a
shell: `mobato timing <config>`.

Values are checked by rebuilding the config before it is saved, as
`mobato config-set` does. Fields are listed in `mobato.gui.settings.SETTINGS`;
adding a `Setting` there adds it to the dialog.

## Finding the stitch offset

For a double field of view, once retrieval has written T, the primary button
reads "Find stitch offset…" ("Offset" in the Files row opens the same
window, beside the main one).

1. **Guess**, computed in the GUI on the display node, in about a second
   after reading: near the axis, the projection at θ and the mirrored one at
   θ+180° show the same columns. Their correlation is measured for every
   overlap width on both sides of the frame (one FFT convolution per pair
   gives all widths), over the central half of the rows, averaged in fours
   (container walls and the field's top and bottom match at wrong widths
   too), summed over 8 pairs spread over the half-turn. Only those rows are
   read. The best width gives the offset and the side of the axis, shown
   with the correlation on each side. The status line names the host and
   the pair being read.
2. **Sweep**, a GPU job (`mobato stitch-offset`, `allgpu`), submitted as
   soon as the guess is in, unless a sweep of the same row and channel
   already has previews or still runs. The chosen rows of every half-turn
   pair are read once, stitched in memory at each offset of the range
   (default ± 40 px, 17 offsets), and reconstructed with `recon.backend`;
   the guess comes first, the others by distance from it. The preview is
   the transmission T from every pair, or the phase integrated from the
   stitched dx and dy over 64 rows around them, from at most 1000 evenly
   spread pairs, integrated pair by pair across the node's cores (about half
   a minute per offset on 15 cores). Each slice is scored as the axis search
   scores its candidates (`entropy`) and listed as it arrives, the best
   marked. "Refine around this" sweeps ± two steps of the selected offset
   in 9 steps.

While the job runs, the status line shows its state, node, partition and
run time, the previews done of those asked for, and the last line of its
log.

"Use the guess" or "Use this offset" writes `stitch.offset_px` and
`stitch.axis_side` to `mobato.yaml` and cancels the sweep if it still runs.
The previews are kept per channel and row under
`<run>/sweep_stitch_offset/<channel>_row<row>/`, with `scores.jsonl`.

`stitch.axis_side` is the side of the frame the rotation axis is near: the
side where the sample runs off the frame, opposite the free side. A config
without it is stitched with the axis on the left.

## Filtered attenuation

"Filtered attenuation" under Reconstruction adds the attenuation of the
step-mean transmission through Paganin's single-material filter, as a run of
its own beside the retrieval's, e.g. `tie_db250/` or `tie_Ag-water_db42p7/`
in `processed/<scan>/` with its own `mobato.yaml`. Each is a row under it,
with its own button and "Reset step", which removes it.

The source is `attenuation/` of the retrieval run, which every retrieval
writes beside its signals: mean sample over mean reference over all
modulator steps. Each projection is divided by its mean over the background
areas, filtered with

    T' = F⁻¹[ F[T] / (1 + z λ (δ/β) k² / 4π) ]

(z the propagation distance, k the angular spatial frequency; the same
filter as `silver_paganin_filter_desy_multiproc.py`, written with δ/β), and
written as `T` of the new run. "Reconstruct" submits the filter (`mobato run
--stage paganin`, 100 tasks on `allcpu`), for a double FOV scan the
stitching of `T`, and the reconstruction of −ln T in 1/cm, each waiting for
the one before.

"Add…" opens a window to choose δ/β:

- by hand, with a slider (1 to 20 000, logarithmic) or typed in;
- from a stain and the bulk material at the scan's energy, water by
  default: the contrast (δ_bulk − δ_stain)/(β_bulk − β_stain), from
  xraylib. Stains: silver, iodine, tungsten (PTA), osmium, gold, lead,
  uranium; bulk: water, soft tissue (ICRP), ethanol, paraffin, PMMA. Without
  a stain it is the bulk material's own δ/β. Both δ and β scale with the
  density, so the stain's density matters little.

One projection's step-mean transmission is shown filtered as the value
changes (binned 2), or unfiltered, or as −ln T. "Reconstruct slices" submits
`mobato paganin-sweep` on a GPU node: 4 binned rows from the chosen row at
each value listed (by default a quarter to four times the chosen one),
reconstructed in 1/cm into `<run>/sweep_paganin/row<NNNN>/`; they appear in
the list as they are done.

xraylib gives silver 193 1/cm at 20 keV, below its K edge at 25.5 keV; the
DESY script's 271.459 1/cm is silver's tabulated value near 18 keV.

## Binning a volume

"Bin volume…" bins a finished reconstruction (phase, attenuation, dark field
or a filtered attenuation; the selected row's by default) by 2, 4 or 8 along
all three axes, into `reco_b<N>` (`reco_T_b<N>`, `reco_df_b<N>`) beside it,
the channel a reconstruction at binning N writes. Consecutive slices are
averaged `N` at a time; a short last block is kept. It runs as
`mobato bin-volume <config> --signal <signal> --factor <N>` in a CPU job, and
a rerun keeps the slices already written.

"Delete the full-resolution slices…" adds `--delete-source`: once every
binned slice is written, the full-resolution directory is deleted. If any
slice fails, nothing is deleted. The dialog shows the size before and after.

Each binned volume is recorded in `<run>/binned_volumes.json`, with its
source and whether that was deleted; a reconstruction whose slices were
deleted this way still counts as done. Binned volumes are listed under the
reconstruction ("Phase, binned 2×") and in Preview's volume list. "Reset
step…" on such a row deletes the binned volume only.

## Applying a config to other scans

"Apply to other scans…" under Tools writes the selected scan's config for other
scans of the same setup, as `mobato config-init --like` does: only the scan
changes. It lists the scans without a config that are not acquiring or
unreadable; those of the same scan type, frame size and rotation are ticked,
the others show how they differ. The background areas are taken as they are
and count as checked. The axis shift is reset, so each scan gets its own
axis search, unless "Keep the axis shift" is ticked. With "Submit every
step", each scan's steps are submitted as "Submit all remaining" does, up to
the first that needs a config field set, without a confirmation per scan.

## Resetting a scan

"Reset scan" cancels the scan's running and queued jobs and deletes
`processed/<scan>` and `scratch_cc/<scan>` (under the config's
`output.root` too, if that differs), after a confirmation listing each
directory with its size. While it deletes, the scan shows "resetting"
(marked in `processed/mobato_gui.json`, so every window on the beamtime
shows it), not the state of its half-deleted output; the mark is cleared
when the reset ends, also when it fails. The scan is then "raw only". "Keep
mobato.yaml" writes the config back, so the scan starts again from "config written" with
the same settings. The raw data is never touched: the targets are checked
with `mobato.io.cleanup` and a target holding the raw data is refused.

## Adding a GUI

`mobato.gui.APPS` lists the Qt windows by name. A module providing
`add_arguments(parser)` and a factory returning a QWidget is added there and
started with `./mobato <name>`. `mobato.gui.style` (palette, stylesheet,
icons, logo) and `mobato.gui.widgets` (background calls, panels, chips,
buttons) are shared. Logic that does not need Qt goes in a module of its own,
as `mobato.gui.workflow` does for this window, so it can be tested without a
display.
