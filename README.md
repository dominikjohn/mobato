<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mobato-logo-dark.svg">
    <img alt="mobato" src="docs/assets/mobato-logo-light.svg" width="420">
  </picture>
</p>

<p align="center">
  <b>mobato</b> is an open-source toolkit for <b>modulation-based X-ray tomography</b>. It covers all steps required to convert the recorded detector frames to final reconstructed volumes of phase, attenuation and dark-field. The toolbox also features different options for correcting data and follow-up analyses such as material decomposition.
</p>

---

In modulation-based imaging, a modulator is placed in the beam path, and the sample distorts its pattern. The modulator can be a piece of paper or sandpaper, a 1D or 2D grid, or another stochastic modulator. Several signals can be recovered from the distortions, typically refraction (or phase), attenuation and small-angle scattering (dark-field). Retrieving them takes several processing steps: the raw data is dark- and flat-corrected, an algorithm compares the sample and reference images, and finally the volumes are reconstructed.

Many established algorithms exist for signal retrieval (e.g. UMPA, LCS, MIST), corrections (e.g. for beam stability), integration (Fourier-based, least-squares) and reconstruction (FBP, SIR). mobato makes it easy to switch between methods and works with a wide range of beamlines and laboratory setups.

*mobato has been tested on data from the Hereon beamlines P05 and P07 and the GINIX setup at P10 (all PETRA III, DESY, Hamburg), and from the MCT beamline (Australian Synchrotron). To use it on data from another beamline or a lab setup, contact [mail@dominikjohn.com](mailto:mail@dominikjohn.com) for help with the setup.*

<p align="center">
  <b>Works with data from</b><br><br>
  <img src="docs/assets/partners/hereon.svg" alt="Helmholtz-Zentrum Hereon" height="56">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/assets/partners/desy.svg" alt="DESY" height="56">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/assets/partners/ansto.svg" alt="ANSTO, Australian Synchrotron" height="56">
</p>

## How it works

- **Loaders read each facility's raw data into a unified layout for further processing.** Both fly scans (one rotation per modulator position) and interlaced stepping (the modulator moves during the rotation) are supported, with a single field of view or as off-axis 360° scans, which are stitched to a double field of view. A new beamline or setup is added with a small class in `mobato.loaders` that describes how its data is stored.
- **Reference correction with mean flats or eigenflats.** Besides mean reference images, the reference images can be decomposed by principal component analysis (PCA) to build a synthetic reference for each projection. With beam drift or modulator jitter, this has been shown to improve the signal retrieval significantly.
- **Finds the sample-free background areas automatically** from the beam profile and the
  projections, excluding the beam's falling edges and keeping a margin from
  the sample.
- **Multimodal signals are retrieved with an algorithm of choice.**
  [UMPA](https://github.com/optimato/UMPA) retrieves displacements, transmission
  and dark-field; [umpa3](https://codeberg.org/fdm/umpa3), a CUDA implementation
  of UMPA, displacements and transmission on a GPU. LCS fits each pixel as a
  linear combination of the reference and its derivatives, which gives
  displacements, transmission and a diffusion-type dark-field without a search.
  The MIST family solves the X-ray Fokker-Planck equation for phase and
  dark-field.
- **Phase integration** by Fourier integration, or by a least-squares solver
  that uses the sample-free background as a constraint.
- **The rotation axis is found automatically.** It reconstructs a few rows at a
  range of axis shifts and picks the one with the lowest histogram entropy,
  since a misplaced axis streaks a slice and spreads its histogram.
- **Reconstruction** with [CIL](https://github.com/TomographicImaging/CIL) on a
  GPU, through ASTRA or TIGRE.
- **Runs on laptops and computing clusters.** The same command runs a processing step locally or as a SLURM array. Array tasks share the work through a task database.
- **Provides an overview of all scans.** Scan settings are recorded in a YAML config per scan. `mobato scans` shows the progress of every scan in the beamtime.
- **Works with AI agents.** Every step is available from the command line, so an AI agent can process scans on the user's behalf. The agent is notified when a job fails or needs a decision from the user. Instructions for agents: [docs/AGENTS.md](docs/AGENTS.md).


## Overview

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workflow-dark.svg">
    <img alt="Workflow: load data, reference correction, signal retrieval, stitching (off-axis 360° only), phase integration, reconstruction, analysis" src="docs/assets/workflow-light.svg" width="820">
  </picture>
</p>

The steps, explained for newcomers: [docs/WORKFLOW.md](docs/WORKFLOW.md).

```bash
mobato info <loader> <beamtime>/raw <scan>               # what the scan records
mobato config-init <loader> <beamtime>/raw <scan> -o run.yaml
mobato config-set run.yaml prep.background.left_x=0:300 prep.background.right_x=4800:5120
mobato validate run.yaml

mobato run run.yaml --stage prepare                      # eigenflats, once per scan
mobato submit run.yaml --stage retrieve --array 1-40     # retrieval as a SLURM array
mobato run run.yaml --stage stitch                       # off-axis 360° scans only
mobato run run.yaml --stage integrate                    # phase from the displacements
mobato focus run.yaml --rows 1000:1004 --apply           # find the rotation axis
mobato run run.yaml --stage reconstruct

mobato scans <beamtime>                                  # every scan's progress
```

`<loader>` defines how the facility stores its raw data. `mobato loaders` lists the available loaders:

| Loader | Data |
|---|---|
| `desy_dpc` | PETRA III P05 / P07 (Hereon), fly scans / one folder per modulator step |
| `desy_interlaced` | PETRA III P05 / P07 (Hereon), modulator moving during the rotation |
| `p10` | PETRA III P10 (GINIX), Eiger detector |
| `monash_mct` | Australian Synchrotron, MCT |

Or from Python:

```python
from mobato.config import load_config
from mobato.pipeline import (run_integration, run_preparation,
                             run_reconstruction, run_retrieval, run_stitching)

config = load_config("run.yaml")
run_preparation(config)
run_retrieval(config)
if config.stitch.enabled:
    run_stitching(config)
run_integration(config)
run_reconstruction(config)
```

The notebooks in [`notebooks/`](notebooks/) show different types of complete scans: a
single field of view, an off-axis 360° scan, and a continuous time-resolved
scan reconstructed as one volume per time step.

There is also a beamtime GUI, which lists every scan's status and submits its next
step with a click ([docs/gui.md](docs/gui.md)):

```bash
./mobato <beamtime>                                      # from the repository root
```

<p align="center">
  <img src="docs/assets/gui-beamtime.png" alt="The beamtime GUI: scans with their status and next step, and the steps of the selected scan" width="820">
</p>

## Installation

| | |
|---|---|
| An installation guide can be found here | [docs/INSTALL.md](docs/INSTALL.md) |
| Specific instructions for P05 / P07 | [docs/QUICKSTART-p05-p07.md](docs/QUICKSTART-p05-p07.md) |

The core package needs only NumPy, SciPy and PyYAML.
UMPA, MIST, CIL, HDF5 and SLURM support are optional extras.

`main` holds the releases; development happens on `develop`, which is merged
into `main` for a release. For the newest changes, check out `develop`.

## Documentation

| | |
|---|---|
| [WORKFLOW.md](docs/WORKFLOW.md) | New to mobato: the processing steps, from raw frames to volumes |
| [INSTALL.md](docs/INSTALL.md) | Building an environment, including UMPA and CIL |
| [gui.md](docs/gui.md) | The beamtime GUI: scan status and the next step by click |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the package is put together |
| [QUICKSTART-p05-p07.md](docs/QUICKSTART-p05-p07.md) | Getting started on Maxwell, every command explained |
| [AGENTS.md](docs/AGENTS.md) | For AI agents: processing scans with the command line |

## Citing the methods

If you publish results processed with mobato, please cite the methods you
used:

- **UMPA:** M.-C. Zdora et al., *X-ray phase-contrast imaging and metrology
  through unified modulated pattern analysis*, Phys. Rev. Lett. **118**,
  203903 (2017); and F. De Marco et al., *High-speed processing of X-ray
  wavefront marking data with the Unified Modulated Pattern Analysis (UMPA)
  model*, Opt. Express **31**, 635–650 (2023),
  doi:[10.1364/OE.474794](https://doi.org/10.1364/OE.474794).
- **LCS:** L. Quénot, H. Rougé-Labriet, S. Bohic, S. Bérujon and E. Brun,
  *Implicit tracking approach for X-ray phase-contrast imaging with a random
  mask and a conventional system*, Optica **8**, 1412 (2021),
  doi:[10.1364/OPTICA.434954](https://doi.org/10.1364/OPTICA.434954).
- **umpa3** (F. De Marco; CUDA implementation of UMPA): repository
  [codeberg.org/fdm/umpa3](https://codeberg.org/fdm/umpa3); a publication is
  in preparation.
- **Double field of view** (offset rotation axis, opposing projections
  stitched): D. John et al., *Quantitative stain mapping in X-ray virtual
  histology*, Adv. Sci. **13**, e19783 (2026),
  doi:[10.1002/advs.202519783](https://doi.org/10.1002/advs.202519783).
- **Multiple fields of view** (tomograms at several positions, stitched):
  D. John et al., *Extending the field of view in modulation-based X-ray phase
  microtomography*, IEEE Trans. Image Process. **35**, 3411–3420 (2026),
  doi:[10.1109/TIP.2026.3676631](https://doi.org/10.1109/TIP.2026.3676631).
- **MIST, multiple exposure:** S. J. Alloo, K. S. Morgan, D. M. Paganin and
  K. M. Pavlov, *Multimodal intrinsic speckle-tracking (MIST) to extract images
  of rapidly-varying diffuse X-ray dark-field*, Sci. Rep. **13**, 5424 (2023).
- **MIST, evolving and devolving:** S. J. Alloo et al., *Separating edges from
  microstructure in X-ray dark-field imaging: evolving and devolving
  perspectives via the X-ray Fokker-Planck equation*, Opt. Express **33**,
  3577 (2025).
- **CIL:** J. S. Jørgensen et al., *Core Imaging Library – Part I: a versatile
  Python framework for tomographic imaging*, Phil. Trans. R. Soc. A **379**,
  20200192 (2021).
- **ASTRA:** W. van Aarle et al., *Fast and flexible X-ray tomography using
  the ASTRA toolbox*, Opt. Express **24**, 25129 (2016).
- **TIGRE:** A. Biguri, M. Dosanjh, S. Hancock and M. Soleimani, *TIGRE: a
  MATLAB-GPU toolbox for CBCT image reconstruction*, Biomed. Phys. Eng.
  Express **2**, 055010 (2016),
  doi:[10.1088/2057-1976/2/5/055010](https://doi.org/10.1088/2057-1976/2/5/055010).

## Third-party code

mobato builds on the following projects. Code that is included in this
repository keeps its own licence; everything else is an optional dependency
that is installed separately and only called.

| Project | Repository | Licence | How mobato uses it |
|---|---|---|---|
| UMPA | [optimato/UMPA](https://github.com/optimato/UMPA) | GPL-3.0 | Optional dependency of the `umpa` backend; not included |
| UMPA, original implementation (P. Thibault) | [pierrethibault/UMPA](https://github.com/pierrethibault/UMPA) | Apache-2.0 | Ported to NumPy in `src/mobato/retrieval/_reference.py` (`umpa_reference` backend); that file is under Apache-2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)) |
| umpa3 | [fdm/umpa3](https://codeberg.org/fdm/umpa3) | see repository | External program run by the `umpa3` backend; not included |
| MIST, evolving and devolving (S. J. Alloo et al.) | [samanthaalloo/EvVSDev_SBXIFokkerPlanck](https://github.com/samanthaalloo/EvVSDev_SBXIFokkerPlanck) | MIT | The authors' script, included with a small documented patch in `src/mobato/retrieval/vendor/`, with its licence |
| Ring filter of the P05 reconstruction pipeline (J. Moosmann) | [moosmann/matlab](https://github.com/moosmann/matlab) | GPL-2.0 | Reimplemented in Python in `src/mobato/recon/rings.py` |
| CIL | [TomographicImaging/CIL](https://github.com/TomographicImaging/CIL) | Apache-2.0 | Optional dependency for reconstruction |
| ASTRA Toolbox | [astra-toolbox/astra-toolbox](https://github.com/astra-toolbox/astra-toolbox) | GPL-3.0 | Optional projector backend of CIL |
| TIGRE | [CERN/TIGRE](https://github.com/CERN/TIGRE) | BSD-3-Clause | Optional projector backend of CIL |
| xraylib | [tschoonj/xraylib](https://github.com/tschoonj/xraylib) | see repository | Optional, material constants for the Paganin filter |
| Ray | [ray-project/ray](https://github.com/ray-project/ray) | Apache-2.0 | Optional executor |
| QtAwesome | [spyder-ide/qtawesome](https://github.com/spyder-ide/qtawesome) | MIT | Icons in the GUI |
| IBM Plex | [IBM/plex](https://github.com/IBM/plex) | OFL-1.1 | Fonts of the GUI, included in `src/mobato/gui/fonts/` with their licence |

## License

MIT. © Dominik John. Files from other projects keep their own licence, as
listed under [Third-party code](#third-party-code).
