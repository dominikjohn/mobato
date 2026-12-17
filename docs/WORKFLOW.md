# How mobato processes a scan

A modulator (sandpaper, a grid, a stochastic structure) puts a pattern into
the beam. The sample shifts, dims and blurs that pattern. mobato measures
these changes in every projection and reconstructs them as three volumes:
phase, attenuation and dark-field.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/workflow-dark.svg">
    <img alt="Workflow: load data, reference correction, signal retrieval, stitching (off-axis 360° only), phase integration, reconstruction, analysis" src="assets/workflow-light.svg" width="820">
  </picture>
</p>

Every step reads what the previous one wrote to disk, so any step can be
rerun on its own. All settings of a scan live in one YAML config:

```bash
mobato config-init <loader> <beamtime>/raw <scan> -o run.yaml
mobato run run.yaml --stage <stage>                 # on this machine
mobato submit run.yaml --stage <stage> --array 1-40 # as a SLURM array
mobato chain run.yaml                               # all stages on SLURM, each waiting for the last
```

The table at the end lists each step with its command, config section and
output.

## 1. Load data

A **loader** knows how one facility stores its data: where the projections,
flats (references without sample) and darks are, how many modulator positions
there are, and the energy, pixel size, distance and angles. For each
projection it returns one raw frame per modulator position.

`mobato loaders` lists the loaders; `mobato info <loader> <path> <scan>` shows
what a scan records. A new beamline needs only a new loader
([ARCHITECTURE.md](ARCHITECTURE.md), section 2.1).

## 2. Reference correction

Each frame has the dark subtracted and is normalised by the ring current.
The reference for a projection is built from the flats with **eigenflats**.
The flats of each modulator position are decomposed into a mean and a few
principal components. Per projection, the components are fitted to the
sample-free **background areas** at the sides of the frame. The result
follows beam drift and modulator jitter better than a mean flat.

- `mobato background run.yaml --apply` finds the background areas.
- The `prepare` stage computes the eigenflats once per scan and caches them.

## 3. Signal retrieval

A **retrieval backend** compares sample and reference frames pixel by pixel
and returns the signals:

| Signal | Meaning |
|---|---|
| `dx`, `dy` | displacement of the pattern: refraction, the phase gradient |
| `T` | transmission: attenuation |
| `df` | loss of pattern visibility: dark-field (small-angle scattering) |

UMPA (`umpa`, GPU `umpa3`) finds `dx`, `dy` by matching small windows
(`retrieval.window`). LCS (`lcs`) fits every pixel as a linear combination of
the reference and its derivatives over the neighbourhood the window sets; its
`df` is a diffusion coefficient rather than a visibility ratio. The MIST backends solve the X-ray Fokker-Planck
equation and return the phase directly, so they need no integration step.
`mobato backends` lists them all.

## 4. Stitching (off-axis 360° scans only)

With the rotation axis near one edge of the detector, the projections at θ
and θ + 180° are joined into one projection twice as wide.
`mobato stitch-offset run.yaml --apply` finds the overlap.

## 5. Phase integration

`dx` and `dy` are gradients; integrating them gives the phase (`Int_q`).
`fourier` integrates in Fourier space. `least_squares` fits the phase to the
gradients with the background held at zero, which suppresses low-frequency
artefacts.

## 6. Reconstruction

Filtered backprojection with CIL, through ASTRA or TIGRE, on a GPU. Each
signal (phase, attenuation, dark-field) becomes its own volume of slices.
Before that, `mobato focus run.yaml --rows 1000:1004 --apply` finds the
rotation axis. It reconstructs a few rows at a range of axis positions and
keeps the one with the least streaking (lowest histogram entropy). Ring
artefacts can be suppressed on the projections (`recon.ring_filter_jm`).

## 7. Analysis

- **Paganin-filtered attenuation**: the transmission, filtered for one
  material's δ/β, gives a smoother attenuation volume.
  `mobato paganin-sweep` previews several δ/β; the `paganin` stage writes the
  chosen one.
- **Binning**: `mobato bin-volume` writes 2×, 4×, … binned volumes beside
  the full one, for quick viewing and smaller files.
- **Checking**: `mobato scans <beamtime>` shows each scan's progress, and the
  GUI ([gui.md](gui.md)) does the same with previews.
  `mobato provenance <dir>` says which config and software versions produced
  a results directory.

Analysis of the volumes themselves (segmentation, quantification) is done
outside mobato, on the TIFF slices it writes.

## Where things are

| Step | Command / stage | Config | Code | Output |
|---|---|---|---|---|
| Load data | `info`, `config-init` | `scan`, `geometry` | `loaders/` | — |
| Reference correction | `background`, `prepare` | `prep` | `prep/` | eigenflat cache in `scratch_cc/` |
| Signal retrieval | `retrieve` | `retrieval` | `retrieval/` | `dx`, `dy`, `T`, `df` |
| Stitching | `stitch-offset`, `stitch` | `stitch` | `recon/stitch.py` | `*_stitched` |
| Phase integration | `integrate` | `post` | `post/` | `Int_q` |
| Reconstruction | `focus`, `reconstruct` | `recon` | `recon/` | `reco`, `reco_T`, `reco_df` |
| Analysis | `paganin-sweep`, `paganin`, `bin-volume` | `paganin`, `bin` | `pipeline/` | filtered and binned copies |

Results go to `processed/<scan>/<run>/<channel>/` of the beamtime, one
float32 TIFF per projection or slice. The notebooks in
[`notebooks/`](../notebooks/) run the whole chain on example scans.
