# mobato at P05 and P07: quickstart

mobato, UMPA, CIL and their dependencies are installed in a shared environment
on the beamline filesystem. There is nothing to install.

| | |
|---|---|
| environment | `/asap3/petra3/gpfs/common/p05/micro_phase/mobato` |
| source | `/asap3/petra3/gpfs/common/p05/micro_phase/mobato-src` |

The source is an editable install: the environment imports mobato directly
from `mobato-src`. To update to the latest version:

```bash
cd /asap3/petra3/gpfs/common/p05/micro_phase/mobato-src
git pull
```

This updates mobato for **every user of the environment** at once. Command-line
runs and newly submitted jobs pick it up immediately. A running Jupyter kernel
keeps the code it started with until you restart it (Kernel → Restart Kernel).

For the same reason, do not edit files in `mobato-src` directly. Copy notebooks
out of it before working in them (see [Notebooks](#notebooks)).

To build an environment somewhere else (another cluster, a laptop, a new
beamtime), see [INSTALL.md](INSTALL.md).

---

## 1. Activate the environment

From any terminal, including the one inside JupyterLab:

```bash
module load maxwell mamba gcc/12.2
. mamba-init
mamba activate /asap3/petra3/gpfs/common/p05/micro_phase/mobato
```

Check that it took:

```bash
which python && python -c "import mobato, UMPA; print(mobato.__version__, UMPA.__file__)"
```

Both paths must be under `.../micro_phase/mobato`. If `UMPA.__file__` points at
your own `~/.local`, see [Troubleshooting](#a-package-comes-from-the-home-directory).

### Activating it by name

Optional, once per user:

```bash
conda config --append envs_dirs /asap3/petra3/gpfs/common/p05/micro_phase
```

Then `mamba activate mobato` works instead of the full path.

---

## 2. Register a Jupyter kernel

Once per user. Run it from the activated environment:

```bash
python -m ipykernel install --user --name mobato --display-name "mobato (p05/p07)"
```

Then add two environment variables to the kernel. A kernel is started by its
interpreter path rather than by activating the environment, so none of the
environment's own setup runs:

```bash
python - <<'EOF'
import json, pathlib
p = pathlib.Path.home() / ".local/share/jupyter/kernels/mobato/kernel.json"
spec = json.loads(p.read_text())
spec.setdefault("env", {}).update({
    "PYTHONNOUSERSITE": "1",
    "CONDA_PKGS_DIRS": "/asap3/petra3/gpfs/common/p05/micro_phase/conda-pkgs",
})
p.write_text(json.dumps(spec, indent=1))
print(p.read_text())
EOF
```

`PYTHONNOUSERSITE` is the important one. Without it, anything in your
`~/.local/lib/python3.11/site-packages` shadows the shared environment, and an
old editable install of UMPA or a legacy package there is imported instead of
the one everybody else is running, in notebooks only.

Restart the kernel and confirm:

```python
import sys, UMPA, mobato
print(sys.prefix)        # .../micro_phase/mobato
print(UMPA.__file__)     # .../micro_phase/mobato/lib/...
```

---

## 3. Running mobato

There are two ways in: Jupyter notebooks, and the `mobato` command line. Both
drive the same pipeline through the same config file, so a config saved from a
notebook runs from the command line and the other way round.

The command line can do everything. The sample-free background areas can be
detected automatically with `mobato background`, picked by eye on a preview
in a notebook, or set as column and row ranges with `config-set`.

### The pipeline

Processing runs in stages. Each writes its results to disk and the next reads
them, so stages can be run separately, rerun, or spread over cluster jobs:

| stage | what it does |
|---|---|
| `prepare` | Decomposes the flat fields of each modulator position into eigenflats. Cached on disk and reused by every later run on the scan, whatever the backend. The first step's mean flat and components are also written as TIFFs, `group_000_mean.tif` and the stack `group_000_components.tif`, in `scratch_cc/<scan>/eigenflats/<key>/`. |
| `retrieve` | For each projection, builds a matching flat from the eigenflats using the background areas, then runs the retrieval backend. UMPA writes the displacements `dx`, `dy`, transmission and dark-field; MIST writes phase and dark-field directly. |
| `stitch` | Off-axis 360° scans only: combines each projection with its partner 180° away into one double-width field of view. |
| `integrate` | UMPA only: integrates `dx`, `dy` into phase. Fourier integration by default, as in the DESY scripts. `post.integration: least_squares` uses the sample-free background as a constraint; its quantitative scale has not been validated. MIST needs no integration. |
| `reconstruct` | Filtered backprojection on a GPU, one TIFF per slice. Phase (`Int_q`, MIST `phase`) is written as electron density in 1/nm³, relative to the background. |
| `bin` | Writes binned copies of projections or volumes for browsing and sharing. The full-resolution data stays as it is. |

Results land in `<beamtime>/processed/<scan>/<run>/`, where `<run>` is named
after the retrieval settings, e.g. `umpa_w5` or `mist_devolving_g2000_r2e-05`.
Different settings never overwrite each other.

### Notebooks

Copy the one you need into your home directory and work there:

```bash
cp /asap3/petra3/gpfs/common/p05/micro_phase/mobato-src/notebooks/single_fov.ipynb ~/
```

| notebook | for |
|---|---|
| `single_fov.ipynb` | One field of view, raw data to volume. The place to start. |
| `offaxis_360.ipynb` | Off-axis 360° scans, stitched to a double field of view. |
| `interlaced_time_resolved.ipynb` | Continuous multi-turn scans, reconstructed as one volume per time step. Includes the MIST section. |
| `slice_across_time.ipynb` | One slice across the time steps of such a scan, on a common scale. |

The notebooks submit their heavy stages to the cluster and need nothing set
up beyond sections 1 and 2.

### The command line

`mobato <command> --help` describes every option, and `-v` on any command
shows what it is doing.

**Getting started on a scan**

| command | what it does |
|---|---|
| `mobato loaders`, `mobato backends` | List the scan types mobato can read and the retrieval and reconstruction methods installed. |
| `mobato info <loader> <beamtime>/raw <scan>` | Reads a scan without processing it: frame count, flat groups, energy, pixel size, propagation distance, angles. Anything the scan does not record is listed as `MISSING`, to be set under `geometry:` in the config. |
| `mobato config-init <loader> <beamtime>/raw <scan> -o run.yaml` | Writes a starting config with everything the scan records already filled in. `--like <config>` copies every setting from an earlier scan's config instead. |
| `mobato config-set run.yaml key=value ...` | Edits the config by dotted key, checking each value as it goes. Saves hand-editing YAML. |
| `mobato background run.yaml --apply --plot bg.png` | Detects the sample-free background areas and writes them into the config. Needs the eigenflats from `prepare`, or reads the flats itself. |
| `mobato validate run.yaml` | Checks the config is complete and consistent, and prints what it will do: crop, background areas, eigenflats, retrieval backend, integration, reconstruction. |

**Processing**

| command | what it does |
|---|---|
| `mobato run run.yaml --stage <stage>` | Runs one stage, or `all`, on the machine you are on. |
| `mobato submit run.yaml --stage <stage>` | The same as a SLURM array job. The tasks share the projections through a task database, so more tasks means more parallelism, and a resubmitted array only does what is missing. |
| `mobato chain run.yaml` | Submits every stage, from `prepare` through background detection, retrieval and the axis search to the reconstruction, as jobs that each wait for the previous one. |
| `mobato focus run.yaml` | Finds the rotation axis automatically ([below](#autofocus)). |

**Keeping track**

| command | what it does |
|---|---|
| `mobato scans <beamtime>` | Overview of every scan in a beamtime ([below](#what-has-been-processed)); `--json` for scripts. |
| `mobato provenance <results directory>` | Which settings produced a directory of output: the question to ask when two runs disagree. |
| `mobato clean run.yaml` | Lists everything a run wrote; `--yes` deletes it. Only that run's directory, never the eigenflat cache unless `--eigenflats` is given. |

**A whole scan from the command line**

```bash
mobato info desy_dpc <beamtime>/raw <scan>
mobato config-init desy_dpc <beamtime>/raw <scan> -o run.yaml

mobato run run.yaml --stage prepare -v                        # once per scan
mobato background run.yaml --apply --plot bg.png              # or config-set the areas
mobato validate run.yaml

mobato run run.yaml --stage retrieve --projections 0-4 -v     # a quick check
mobato submit run.yaml --stage retrieve --array 1-40%20 --memory 64GB \
    --environment /asap3/petra3/gpfs/common/p05/micro_phase/mobato
```

Then, once retrieval has finished, find the axis and reconstruct, both on a
GPU (see [the cluster](#running-on-the-cluster)). Or submit everything after
the config at once with `mobato chain run.yaml`.

To process a whole beamtime as scans arrive, see
[automation.md](automation.md).

### Autofocus

The rotation axis is rarely exactly at the detector centre, and the offset has
to be found before a reconstruction is sharp. mobato finds it automatically.
`mobato focus` reconstructs a few rows at a range of axis shifts, scores each
by the entropy of its histogram, and narrows in around the best one. A
misplaced axis streaks a slice and spreads its histogram, so the correct shift
is where entropy is lowest.
Every candidate is also scored by the L2 norm, the mean gradient magnitude,
Tenengrad, the variance of the Laplacian and the normalised variance, in
`sweep_axis_shift/metrics.jsonl`; `--metric` picks the one that decides.
The log ends with each metric's peak.

```bash
mobato focus run.yaml --rows 1000:1004 --apply
```

`--apply` writes the result into the config as `recon.axis_shift_px`. The
result carries warnings when it should not be trusted: a best value at the
edge of the searched range (widen `--low`/`--high`), a flat or noisy score
curve, or more than one peak. Without `--force`, a doubtful result is reported
but not applied. Every candidate's preview is written to disk, so the choice
can be checked by eye.

In a notebook the same search is `find_axis_shift`.

### Running on the cluster

Retrieval runs on CPU nodes. Reconstruction and autofocus need a GPU, and not
just any: the installed ASTRA is built on CUDA 13, which needs an A100 or H100.
Older cards fail with `CUDA error 209` and produce a volume of zeros.

```bash
mobato submit run.yaml --stage reconstruct --array 1-1 --partition allgpu \
    --constraint "A100|H100" --memory 128GB \
    --environment /asap3/petra3/gpfs/common/p05/micro_phase/mobato

mobato submit run.yaml --command focus --array 1-1 --partition allgpu \
    --constraint "A100|H100" --memory 64GB \
    --environment /asap3/petra3/gpfs/common/p05/micro_phase/mobato \
    --extra "--rows 1000:1004 --apply"
```

`--extra "--binning 2,4"` reconstructs at each binning in one job, into
`reco_b2/` and `reco_b4/` beside `reco/`, in place of `recon.binning`.

Two ring filters can be set in the config, each on its own or both:
`recon.ring_removal` is CIL's `RingRemover` on the sinograms (wavelet-Fourier,
Münch et al. 2009); `recon.ring_filter_jm` is the Moosmann ring filter on
the projections, as `ring_filter_jm` in the DESY scripts. It takes the
stationary pattern of the mean projection from median filters
(`recon.ring_filter_kernels`, default 3, 5, 13) and leaves out corrections
above `recon.ring_filter_max` (3 %). It acts on T before −ln as a factor, on
phase and dark field as an offset, and filters each block of rows on its own.
Unlike the DESY function, it applies each kernel's correction once. The DESY
function multiplies the mean by the whole mask so far on every pass, so with
three kernels the third largely undoes the first.

`--extra "--signal attenuation"` reconstructs −ln T into `reco_T/`, as the
linear attenuation coefficient in 1/cm, and `--signal darkfield` the dark field into `reco_df/` (−ln df for UMPA, df_pos
for MIST). A double FOV scan needs the channel stitched first:
`mobato run run.yaml --stage stitch --channel T`.

On Maxwell GPUs are chosen by `--constraint`. Do not pass `--gpus`: the
cluster defines no GPU resource and refuses the job.

Cap concurrency with `%N` in `--array`. An interactive session and a
JupyterHub notebook each need a slot of their own, and an uncapped array can
leave you unable to start either.

Logs go to `~/slurm_logs/`, one file per array task, named
`<job name>-<job id>_<task>.out`:

```bash
squeue -u $USER                                   # what is queued and running
sacct -j <job id> --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -f ~/slurm_logs/<job name>-<job id>_1.out    # follow one task
```

### What has been processed

On a display node, the beamtime GUI shows it per scan and submits the next
step ([gui.md](gui.md)):

```bash
cd /asap3/petra3/gpfs/common/p05/micro_phase/mobato-src
./mobato <beamtime>
```

From a shell:

```bash
mobato scans <beamtime> --subdir umpa_w5
```

Lists every scan in the beamtime with the furthest stage reached (retrieved,
stitched, integrated, reconstructed) and how many projections of each channel
exist out of how many the scan has. It reads what is on disk rather than any
record of submitted jobs, so it stays right when a job died halfway.
`--subdir` names the run to look at; `--fast` skips opening each scan, which
is quicker but loses the totals.

How long each recorded job of a scan waited in the queue and ran, from sacct:

```bash
mobato timing <beamtime>/processed/<scan>/mobato.yaml
```

### MIST

MIST retrieves phase and dark-field directly and needs `gamma`, the sample's
δ/β, in `retrieval.params`. Use `mist_devolving`: it separates the dark-field
into unresolved microstructure (positive) and sharp edges (negative), which
`mist_evolving` does not. On P05 data at 1.28 µm, `regkr2: 2e-5` gave the best
phase.

---

## Troubleshooting

### A package comes from the home directory

`~/.local/lib/pythonX.Y/site-packages` is on the import path of every Python of
that version, and an `easy-install.pth` there adds more directories still. Set
`PYTHONNOUSERSITE=1`. The shared environment does this on activation, and the
kernel needs it added as above.

### `which python` shows `/software/mamba/...`

The modules were loaded after activating, which puts the module's Python ahead
of the environment's. `mamba deactivate`, then run the three commands in
section 1 again in that order. When in doubt, call the interpreter by its
absolute path, which `PATH` cannot redirect.

### A notebook still runs old code after `git pull`

Restart the kernel. A running kernel keeps the modules it imported.

### A notebook will not spawn on max-jhub

There are two common causes. Check whether your own jobs hold every slot you
are allowed:

```bash
squeue -u $USER
```

Or whether your home directory is full; JupyterHub writes runtime files there
before it can start:

```bash
df -h ~; du -sh ~/.cache ~/.conda ~/slurm_logs 2>/dev/null
```

`~/.conda/pkgs` and `~/.cache/pip` are caches and safe to delete. Old
`~/slurm_logs` accumulate quickly across array jobs.

### `scan log is inconsistent: N filenames, M image keys`

The NeXus file lists more frames than the scan wrote: an aborted scan, or one
still being written. mobato cannot work around it, because which frames the
extra entries describe is not recorded.

### A reconstruction is all zeros, or dies with `CUDA error 209`

The job landed on a GPU older than the installed ASTRA supports. Submit with
`--constraint "A100|H100"`.

### Something else

`mobato <command> --help`, and `-v` on any command to show what it is
doing. `mobato provenance <results directory>` says which settings produced a
directory of output.
