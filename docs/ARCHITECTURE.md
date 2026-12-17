# mobato — architecture

This document describes how the package is organised:
the module layout, the places to add new loaders, the pipeline stages,
and the conventions for configuration and output.

---

## 1. Package layout

```
src/mobato/
├── config/       configuration objects: the description of a run
├── loaders/      reading scans from each beamline (plugins)
├── prep/         dark and beam-current correction, eigenflats, flat matching
├── retrieval/    signal retrieval backends (plugins): UMPA, MIST
├── post/         phase integration
├── recon/        stitching and tomographic reconstruction (plugins): CIL
├── io/           results layout, writers, cleanup
├── execution/    executors, the shared task database, SLURM submission
├── pipeline/     the stages that tie the above together
├── cli/          the `mobato` command
├── status.py     what a beamtime holds and how far each scan has got
├── provenance.py records of what produced each results directory
├── viz.py, gui.py notebook plots and widgets
└── logging.py
tools/            standalone scripts: beamtime watcher, test data
notebooks/        worked examples
tests/unit/       unit tests; tests/golden/ regression tests on a real scan
```

Dependencies run one way:

```
config ──▶ pipeline ──▶ { loaders, prep, retrieval, post, recon, io }
                            │
                            └──▶ execution
```

`prep`, `retrieval` and `post` take arrays and return arrays; they import
neither each other nor `loaders`, so they are testable without beamline data.

---

## 2. Interfaces

### 2.1 Loaders — `mobato.loaders.base`

A loader does the I/O for one scan: given a projection index, it returns the
raw frames for every modulator step. It does no correction, caching or output.

```python
class ScanLoader(Protocol):
    name: ClassVar[str]                      # "desy_dpc", "monash_mct", ...

    n_projections: int
    n_steps: int                             # modulator positions
    frame_shape: tuple[int, int]

    def read_projection(self, index) -> NDArray: ...      # (n_steps, Y, X) raw counts
    def read_flats(self, step=None) -> NDArray: ...       # one group, or all
    def read_darks(self) -> NDArray: ...
    def metadata(self) -> ScanMetadata: ...               # energy, pixel size, distance, angles
    def corrections(self, index) -> LoaderCorrections: ...  # ring-current scaling, flips
```

`ScanLoaderBase` supplies defaults for the optional parts:

- `n_flat_groups` and `flat_steps_for(index)` describe scans whose flats come
  in more groups than there are steps, such as interlaced scans whose
  modulator sweeps forward and back.
- `flat_split_index()` says where the before-scan flats end, so eigenflats
  can be decomposed per block.
- `discover(path)` lists the scans under a directory, for `mobato scans`.
- `scan_paths(path, scan)` lists the files and directories holding a scan, for
  telling when it has stopped being written.

Every field of `ScanMetadata` is optional. A loader supplies what its format
records, and `GeometryConfig` fills in or overrides the rest.

Built-in loaders: `desy_dpc` (P05/P07, modulator-stepped), `desy_interlaced`
(P05/P07, modulator cycling during a continuous rotation), `p10`,
`monash_mct`.

### 2.2 Retrieval backends — `mobato.retrieval.base`

```python
class RetrievalBackend(Protocol):
    name: ClassVar[str]                      # "umpa", "mist_devolving", ...
    signals: ClassVar[tuple[str, ...]]       # the channels it returns

    def __call__(self, sample, reference, **params) -> dict[str, NDArray]: ...
```

`sample` and `reference` are `(n_steps, Y, X)` stacks with the same
corrections applied. A backend declares:

- `signals`, the channels the pipeline creates directories for and checks
  when resuming;
- `needs_geometry`, which makes the pipeline pass `geometry=`;
- `uses_window`, whether the output directory name includes the window;
- `clip`, its own output ranges.

Built-in backends: `umpa` (the compiled UMPA package), `umpa_reference`
(pure Python), `umpa3` (the umpa3 CUDA program), `lcs` (pure NumPy), and
`mist_evolving`, `mist_devolving`, `mist_single_evolving` and
`mist_single_devolving`.

`darkfield_channel` and `darkfield_log` say which channel a dark-field volume
is reconstructed from and whether `-ln` is taken: UMPA's `df` is a ratio of
visibilities, the diffusion coefficients of MIST (`df_pos`) and LCS (`df`)
are line integrals already.

### 2.3 Reconstruction backends — `mobato.recon.base`

A reconstruction backend takes an `(n_angles, rows, cols)` stack and a
`ReconGeometry` and returns a volume. The built-in `cil_fbp` runs CIL's
filtered backprojection with ASTRA (default) or TIGRE as the projector,
selected by `recon.params.engine`; both need a GPU.

### 2.4 Phase integrators — `mobato.post.integrate`

An integrator turns `dx, dy` into phase. `fourier` integrates in Fourier space
with anti-symmetric mirroring, after masking failed pixels and removing a
ramp. `least_squares` solves for the phase whose gradients best match the
data, with the sample-free background pinned to zero; it suppresses the
low-frequency gradients noise produces in Fourier integration, at the cost of
an iterative solve. `post.integration` selects one.

### 2.5 Plugin registration — `mobato.plugins`

Loaders and retrieval backends are found by three routes: built in, package
entry points (`mobato.loaders`, `mobato.retrieval`), and `.py` files in the
directories named by `MOBATO_LOADER_PATH` or `MOBATO_BACKEND_PATH`, which
register themselves on import with `@register`.

### 2.6 Executors and the task database — `mobato.execution`

Parallelism has two layers:

- An **executor** runs a function over items within one process: serially, in
  a process pool, or on a Ray cluster. `shared` passes large read-only data,
  such as the eigenflat bases, to the workers once:

  ```python
  for result in executor.map(process_one, indices, shared={"bases": bases}):
      ...
  ```

  A failed item comes back as a `TaskResult` with its error, and the batch
  continues.

- The **task database** divides a job between processes. Every task of a
  SLURM array runs the same command and claims work from a shared SQLite
  file. Claims are leases, so work held by a process that died is taken over.
  Each write is one transaction, and an operation that finds the file locked
  beyond its 60 s timeout is retried with growing waits for up to 15 minutes,
  so many tasks starting together queue for the lock instead of failing.

`mobato.execution.slurm` writes and submits the sbatch scripts.

### 2.7 Output — `mobato.io`

`Layout` maps a channel and projection index to a path:

```
<root>/processed/<scan>/<run>/<channel>/<channel>_<index:04d>.tif
```

`<run>` names the backend and, where it has one, the full window: `umpa_w3`,
`mist_devolving`. `retrieval.subdir` overrides it. The bulky intermediates
`dx`, `dy` and `f` go to the `scratch_cc` tree.

`TiffWriter` writes one float32 TIFF per projection per channel, atomically,
by writing to a temporary name and renaming. Its `exists` is the resume
check. `mobato.io.cleanup` lists and removes what a run wrote.

---

## 3. Configuration — `mobato.config`

A run is described by `RunConfig`, a set of frozen dataclasses that round-trip
to YAML and JSON:

```python
RunConfig(
    scan=ScanConfig(...),            # loader, path, scan name, loader options
    geometry=GeometryConfig(...),    # overrides for the scan's metadata
    prep=PrepConfig(...),            # crop, background areas, eigenflats
    retrieval=RetrievalConfig(...),  # backend, window, backend parameters
    post=PostConfig(...),            # integration method and parameters
    stitch=StitchConfig(...),        # off-axis 360 degree scans
    recon=ReconConfig(...),          # backend, channel, axis shift, binning
    bin=BinConfig(...),              # binned copies
    output=OutputConfig(...),        # root, writer, clipping
    execution=ExecutionConfig(...),  # executor, workers, task database
)
```

`validate()` checks consistency at construction. `check_complete()` checks
that the fields a stage needs are set, before the stage runs. A config can be
built up section by section, in a notebook or with `mobato config-set`.
`cfg.replace(...)` returns a modified, validated copy.

---

## 4. Pipeline stages — `mobato.pipeline`

| stage | input | output |
|---|---|---|
| `prepare` | flats | eigenflat bases, in the cache |
| `retrieve` | raw projections | signal channels |
| `stitch` | half-field channels (off-axis 360 degree) | full-field channels |
| `integrate` | `dx`, `dy`; with stitching, `dx_stitched`, `dy_stitched` | `Int_q` (phase) |
| `reconstruct` | one channel's projections | `reco` slices |
| `bin` | channels or slices | binned copies |

Each stage skips work already on disk, claims the rest through the task
database when one is in use, runs it on the executor with retries, and writes
a provenance record. Each stage reads what the previous one wrote, so any of
them can be run on its own. `mobato run <config> --stage <stage>` runs one
locally; `mobato submit` runs it as a SLURM array.

### Preparation and the eigenflat cache

The flats of each group (normally one group per modulator step) are
decomposed into a mean plus principal components, separately for the flats
taken before and after the scan. For each projection, the components are
fitted to its sample-free background areas to build a matching reference.

Decomposition is per scan, so the bases are cached in
`scratch_cc/<scan>/eigenflats/<key>/`, one file set per group. The key covers
the settings that change the result (component count, block split, crop) and
the shape of the flats, but not the backend, so every backend over a scan
shares one cache. Groups are read and decomposed one at a time to bound
memory, and the `prepare` stage spreads them over array tasks. Without it,
retrieval builds whatever bases are missing.

### Autofocus

`mobato focus` finds the rotation-axis shift: it reconstructs a few rows at a
range of shifts, scores each preview, and narrows the range around the best.
The default score is histogram entropy, which a misplaced axis raises by
streaking the slice. The result keeps every score, and is not applied when it
carries warnings (best value at the edge of the range, a noisy score curve,
several maxima).

### Stitching

For an off-axis 360 degree scan, the projections at theta and theta+180 are
joined into one double-width projection. `stitch.offset_px` is the
displacement between the two halves, twice the rotation-axis shift, and
`stitch.axis_side` the side of the frame the axis is near. `dx` changes sign
when mirrored; the other channels do not. Only the first half-turn has
partners, so a full turn of N projections gives about N/2 stitched ones.
With stitching on, integration reads the stitched dx and dy and writes
`Int_q` for those; its background mask is the half-frame mask stitched the
same way, so each half's free strip lies at an outer edge.

---

## 5. MIST

MIST runs the published MIST script (Alloo et al., Opt. Express
2025), vendored in `src/mobato/retrieval/vendor/`, with one patch that turns
three tuning constants into keyword arguments; `vendor/README.md` describes it.
A test checks that the patched script reproduces the original at the
published values. `retrieval/_alloo.py` loads the script without running its
driver code, and calls are serialised because the script uses module globals
and the working directory.

---

## 6. Provenance

Every stage writes `<results>/provenance/<stage>-<hash>.json`, holding the
config, the geometry used and the software versions, and appends a line to
`runs.jsonl`. Records are named by a hash of the config, so two records in a
directory mean two configurations wrote to it; the stages warn about that
before running. `mobato provenance <dir>` shows the records and what differs
between them.

---

## 7. Tests

`tests/unit/` covers the components on synthetic data. Where mobato wraps
external code, the tests run both on the same input: the vendored MIST script
and its split, and the reference UMPA. `tests/golden/` checks the DESY loader
against a small extract of a real scan, and is skipped when the extract is
absent.
