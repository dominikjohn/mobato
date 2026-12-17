# Installing mobato

Tested on the DESY Maxwell cluster with Python 3.11 and NumPy 2. Several
steps work around dependencies that do not install the obvious way; each says
why, so that it is not simplified into a version that fails.

**Already have an environment?** If one has been built for your beamtime,
as on DESY P05, you need none of this; see
[QUICKSTART-p05-p07.md](QUICKSTART-p05-p07.md) for the few commands that get
you from a terminal to a notebook. This file is for building one.

There are three tiers; install only the ones you need:

| Tier | What it gets you | Difficulty |
|---|---|---|
| **1. Core** | Config, loaders, prep, I/O, the `umpa_reference`, LCS and MIST backends, the test suite | `pip install`, works anywhere |
| **2. UMPA** | The real (compiled) `umpa` backend — what you want for production retrieval; `umpa3` on a GPU | Needs a compiler and two non-obvious pip flags; CUDA for `umpa3` |
| **3. CIL** | `--stage reconstruct` | conda only, heavy, worth a separate environment |

Tier 1 works on macOS and Windows. **Tiers 2 and 3 are Linux in practice** —
UMPA's own README records the macOS build as failing, and CIL is not
distributed for macOS ARM. Development on a laptop is fine; processing happens
on a Linux box.

---

## 1. Core install

### Get the source

The test suite is not in the wheel, so clone rather than installing from a URL
if you intend to run the tests:

```bash
git clone git@github.com:dominikjohn/mobato.git
cd mobato
```

### Make an environment

Any Python ≥ 3.10. On a cluster with environment modules, load them first:

```bash
module load maxwell mamba gcc/12.2
```

Keep the environment and the clone in **separate directories**; an
environment created on top of the source tree makes `pip install -e .`
ambiguous:

```bash
mamba create -p /path/to/envs/mobato python=3.11 -y
mamba activate /path/to/envs/mobato
```

**Load the modules before activating.** `module load mamba` prepends its own
`bin` to `PATH`, so loading it after activating runs the module's Python while
the prompt still shows the environment. The same happens in a shell that
inherited an activation (e.g. `srun --pty bash`) and then loads modules.

Exclude user site-packages too. `~/.local/lib/pythonX.Y/site-packages` is on
the import path of every Python of that version, so a package there, such as
an old editable install, takes precedence over the environment's:

```bash
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
echo 'export PYTHONNOUSERSITE=1' > "$CONDA_PREFIX/etc/conda/activate.d/no-user-site.sh"
```

That takes effect on the next `mamba activate`, for every user of a shared
environment.

Verify the prefix before installing anything into it — and verify it *again*
after anything that might have touched `PATH`:

```bash
which python; which pip; python -V; head -1 $(which pip)
```

All four should agree and point inside the environment you just activated. Two
failure modes to recognise:

- `which python` names `/software/...` — modules were loaded after activating.
  `mamba deactivate && mamba activate <prefix>` fixes it. When in doubt, call
  the interpreter by absolute path (`<prefix>/bin/python -m pip ...`), which
  `PATH` cannot redirect.
- `pip`'s shebang names a *different* path than `which pip` — the environment
  has been moved; see [Troubleshooting](#the-environment-was-moved).

### Install the package

```bash
python -m pip install -e '.[tiff,hdf5,ray,mist,viz,dev]'
```

Use `python -m pip` rather than bare `pip` throughout; it does not depend on
the `bin/pip` launcher's shebang (see [Troubleshooting](#the-environment-was-moved)).

**Do not use the `desy` extra.** It includes `UMPA`, which pip cannot resolve
from PyPI, so the whole install fails. UMPA is installed separately (tier 2).

The extras are mobato's own, defined in `[project.optional-dependencies]` in
`pyproject.toml`:

| Extra | Pulls in | For |
|---|---|---|
| `tiff` | tifffile | Reading and writing TIFF frames |
| `hdf5` | h5py | NeXus metadata, Monash MCT, P10 |
| `p10` | h5py, hdf5plugin | P10 Eiger frames are bitshuffle/LZ4 compressed |
| `mist` | scipy, Pillow | What the vendored MIST script imports |
| `ray` | ray | The cluster executor |
| `viz` | matplotlib | Plotting helpers |
| `notebook` | matplotlib, jupyterlab, ipywidgets | The notebooks |
| `gui` | qtpy, PyQt5, qtawesome | The Qt windows, `./mobato` ([gui.md](gui.md)) |
| `optics` | xraylib | delta/beta of stains and bulk materials for the Paganin filter, in the GUI; the jobs need only the number |
| `dev` | pytest, pytest-cov | The test suite |

MIST itself is vendored at `src/mobato/retrieval/vendor/`; the `mist` extra
covers what that script imports.

### Check it

```bash
mobato loaders
mobato backends
pytest tests/unit -q
```

You should see the loaders (`desy_dpc`, `desy_interlaced`, `monash_mct`,
`p10`, plus aliases), six retrieval backends, and a passing suite. `umpa` is
listed but raises on use until the compiled package is installed (tier 2).

---

## 2. UMPA — the compiled backend

UMPA (https://github.com/optimato/UMPA) is the C++/Cython implementation from
De Marco et al., Opt. Express 31, 635–650 (2023). `umpa_reference` is a much
slower pure-Python implementation for machines where UMPA cannot be built.

It needs a compiler on `PATH`. On a cluster, that is the `gcc` module from the
step above — re-load it if this is a fresh login shell.

Three commands, and **all three details matter**:

```bash
python -m pip install Cython==0.29.37 --force-reinstall
python -m pip install --no-build-isolation git+https://github.com/optimato/UMPA
python -m pip install joblib
```

Why each one:

1. **`Cython==0.29.37`, pinned.** UMPA does not build against Cython 3.x.
   `--force-reinstall` because another dependency may already have installed
   a 3.x.

2. **`--no-build-isolation`.** UMPA's `setup.py` imports Cython and numpy but
   does not declare them as build requirements, so an isolated build fails
   with `ModuleNotFoundError: No module named 'Cython'`. Without isolation it
   builds against the active environment, which has both.

3. **`joblib`.** UMPA declares no runtime requirements; `UMPA/align.py`
   imports joblib. Install any other missing module the same way.

Confirm that the extension imports, and from where:

```bash
python -c "import UMPA; print(UMPA.__file__); print(UMPA.match_unbiased)"
mobato backends
```

`UMPA.__file__` must be inside your environment. If it points at `~/.local` or
a source checkout, see `PYTHONNOUSERSITE` above.

### Build it where you will run it

UMPA compiles to native code, and a binary built for a newer instruction set
than the CPU running it fails with `Illegal instruction (core dumped)` at the
first call. A build on a login or display node can therefore fail on a compute
node, and vice versa.

Either build on the node type you will run on, or pin a portable target so one
install serves every node:

```bash
CFLAGS="-march=x86-64-v2 -O2" CXXFLAGS="-march=x86-64-v2 -O2" \
  python -m pip install --no-build-isolation --force-reinstall --no-cache-dir \
  git+https://github.com/optimato/UMPA
```

`x86-64-v2` is conservative; `x86-64-v3` adds AVX2 and is faster where every
node supports it. Compare candidates with:

```bash
grep -m1 ^flags /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx|avx2|avx512|fma|sse4)' | sort | tr '\n' ' '
```

Test the result on more than one node type before trusting it:

```bash
python -c "
import numpy as np, UMPA
s = np.random.rand(4, 32, 32) + 1
r = np.random.rand(4, 32, 32) + 1
print(UMPA.match_unbiased(s, r, 1, df=True).keys())
"
```

### umpa3 — UMPA on the GPU

umpa3 (https://codeberg.org/fdm/umpa3, F. De Marco) is a CUDA program, not a
Python package. The `umpa3` backend writes each projection's prepared frames
as 16-bit TIFFs to a temporary directory, runs the program and reads back
dx, dy and T. It writes no dark field; the GUI's settings switch
`retrieval.darkfield` off for it and do not let it be switched on. Retrieval
with `retrieval.backend: umpa3` is submitted to the GPU partition as 8 array
tasks, one GPU node each.

Build it on a GPU node, into the mobato environment, so its `bin/` holds the
program and the jobs find it on `PATH`. The beamtime GUI does this: Settings,
Retrieval, "Install…" shows these steps filled in for the job environment, to
paste into a shell on a GPU node or to run as a job there. They:

1. read the CUDA version the node's driver supports from `nvidia-smi` (or
   take `CUDA=12.4` from the shell) and stop on a node without a GPU;
2. install `cmake libtiff libconfig cuda-nvcc cuda-cudart-dev libcufft-dev`
   from conda-forge, pinned with `cuda-version=$CUDA`, through a private
   package cache (`CONDA_PKGS_DIRS`), as the full `cuda-toolkit` pulls in
   GUI tools and a shared cache can be inconsistent;
3. clone umpa3, retrying while Codeberg answers 503;
4. build for the A100 and H100 nodes (`CMAKE_CUDA_ARCHITECTURES="80;90"`),
   linking cuFFT, libtiff and libconfig from the environment with an rpath;
5. copy `umpa3` into `$PREFIX/bin`.

Pasted, they run in a child `bash -euo pipefail`, which stops at the first
error and leaves the shell open. Elsewhere, `MOBATO_UMPA3` or
`retrieval.params.binary` names the program.

Parameters go under `retrieval.params`: `max_shift` (2), `interp_sam`
(true), `lm_maxiter` (20), `lm_tol` (1e-4), `lm_ndone` (4), `ddc` (false,
diffuser drift correction), `device` (0), `tmpdir`. `retrieval.window` sets
`Nw`; `step` must be 1.

---

## 3. CIL — reconstruction

Only needed for `mobato run --stage reconstruct`. CIL is conda-only, not
pip-installable, and pulls ASTRA in as its projector backend.

```bash
mamba install -c conda-forge -c https://software.repos.intel.com/python/conda -c ccpi cil astra-toolbox -y
```

**`astra-toolbox` is required.** CIL provides no projector of its own, so
`cil` alone installs and imports, then fails at the first `FBP` call.

mobato uses ASTRA by default; `recon.params.engine=tigre` selects TIGRE and
the data ordering it needs.

**Reconstruction needs a GPU**, since both projectors run in CUDA. On a node
without one, ASTRA aborts the process; mobato checks first and reports it.
Allocate a GPU node or submit the stage.

**The GPU must match the projector's CUDA version.** `libastra` built on CUDA
13 needs compute capability 7.5 or above, so P100 (6.0) and V100 (7.0) fail
with `CUDA error 209` and return a volume of zeros. `conda list | grep -i
astra` shows the build. Where GPUs are node features, request a suitable one
with `--constraint "A100|H100"`.

Check both before running a reconstruction:

```bash
python -c "import astra; from cil.recon import FBP; print('projector ready')"
```

**Give the Intel channel as that URL.** The `intel` channel on anaconda.org
was retired and answers HTTP 403 (`Multi-download failed ... status: 403`).

CIL is a large dependency set; consider a separate environment with mobato
for reconstruction, and install CIL after the retrieval path works.

---

## Verifying against real data

The golden suite checks the loader against a real scan - geometry, frame
identity, scan-log counts, beam-current scaling, camera flips - and is skipped
when the data is absent:

```bash
MOBATO_GOLDEN_DIR=/path/to/mobato_golden_small pytest tests/golden -q -rs
```

`-rs` reports skipped tests.

Then a real scan, serially, on a handful of projections:

```bash
mobato info desy_dpc <beamtime>/raw <scan>
mobato config-init desy_dpc <beamtime>/raw <scan> -o run.yaml
# edit run.yaml: real sample-free background columns, and anything
# `info` reported as MISSING goes under `geometry:`
mobato validate run.yaml
mobato run run.yaml --stage prepare -v
mobato run run.yaml --stage retrieve --projections 0-4 --executor serial -v
```

`validate --check-data` also builds the eigenflat bases, which is heavy; do
not run it on a login or display node. `--stage prepare` does the same work and
caches the result.

The loader takes the beamtime's `raw` directory; results go to `processed/`.
Try `--executor process --workers N` before SLURM; errors are easier to read
in-process.

On the cluster, `prepare` wants one task per modulator step and much memory
per task, `retrieve` many tasks and less memory:

```bash
mobato submit run.yaml --stage prepare --array 1-16 --environment <env>
mobato submit run.yaml --stage retrieve --array 1-40 --environment <env>
```

`--stage all` under one array also works: each task decomposes the groups it
claims and waits for the rest before retrieving.

---

## Troubleshooting

### `git clone` asks for a username

The HTTPS URL does not use SSH keys. Clone with
`git@github.com:dominikjohn/mobato.git` instead. Check the key with `ssh -T
git@github.com`: `Hi <user>! You've successfully authenticated` means it
works, and the "does not provide shell access" that follows is normal.

If that command hangs rather than failing, outbound port 22 is firewalled
(common on institutional clusters). GitHub serves SSH on 443:

```bash
printf 'Host github.com\n  Hostname ssh.github.com\n  Port 443\n  User git\n' >> ~/.ssh/config
```

### The environment was moved

```
bash: .../bin/pip: .../bin/python3.11: bad interpreter: No such file or directory
```

conda/mamba environments are not relocatable: every console script in `bin/`
has the original prefix in its `#!` line. `python -m pip` still works, but
recreate the environment at its final location.

### `ModuleNotFoundError: No module named 'Cython'` when installing UMPA

Build isolation. Use `--no-build-isolation`, as in tier 2 above.

### `Multi-download failed. Reason: ... status: 403` when installing CIL

The retired `intel` channel. Use the `https://software.repos.intel.com/python/conda`
URL, as in tier 3 above.

### `Illegal instruction (core dumped)` during retrieval

Usually UMPA built for a different node type; see
[Build it where you will run it](#build-it-where-you-will-run-it). Check
`UMPA.__file__` too, in case an old install is imported.

### `CompileError: UMPA/model.pyx` when building UMPA

Cython 3.x; UMPA needs 0.29.37. If it is pinned and this persists, check
which Cython runs: `python -c "import Cython; print(Cython.__version__,
Cython.__file__)"`, and see the `PATH` notes under "Make an environment".

### `Defaulting to user installation because normal site-packages is not writeable`

The interpreter belongs to a read-only prefix, so you are not in your
environment. Fix `PATH` first; packages installed to `~/.local` shadow the
environment.

### SLURM tasks die in seconds with a module error about `libdlfaker.so`

A job submitted from a display node inherits VirtualGL's `LD_PRELOAD`, whose
libraries are absent on compute nodes; the resulting warnings make `module
load` fail. mobato's generated scripts unset it; when submitting by hand,
`unset LD_PRELOAD` first.

### `AttributeError: 'numpy.ndarray' object has no attribute 'ptp'`

NumPy 2.0 removed the `ndarray.ptp()` method; use `np.ptp(a)`.

### Tests fail on a `DeprecationWarning`

`pyproject.toml` turns DeprecationWarnings into errors, including those
raised inside third-party libraries. Check the traceback for where it comes
from.
