"""The pipeline stages.

They run in the order of `STAGES`, each reading what the previous one wrote,
so any stage can be run on its own.
"""

from mobato.pipeline.autofocus import (
    METRICS,
    FocusResult,
    find_axis_shift,
    pick_peak,
    sharpness,
)
from mobato.pipeline.binning import bin_image, bin_volume, run_binning
from mobato.pipeline.integrate import run_integration
from mobato.pipeline.paganin import run_paganin
from mobato.pipeline.prepare import run_preparation
from mobato.pipeline.reconstruct import run_reconstruction
from mobato.pipeline.retrieve import StageReport, build_context, run_retrieval
from mobato.pipeline.stitch import run_stitching
from mobato.pipeline.sweep import (
    SweepResult,
    load_previews,
    preview_dir,
    preview_path,
    run_sweep,
    sweep_subdir,
)

#: Stage order, and the function that runs each.
STAGES = {
    # Optional: retrieval builds whatever eigenflat bases are missing.
    "prepare": run_preparation,
    "retrieve": run_retrieval,
    "stitch": run_stitching,
    "integrate": run_integration,
    "reconstruct": run_reconstruction,
    # A run of its own, from another run's step-mean transmission.
    "paganin": run_paganin,
    "bin": run_binning,
}

__all__ = [
    "STAGES",
    "FocusResult",
    "METRICS",
    "SweepResult",
    "load_previews",
    "preview_dir",
    "preview_path",
    "run_sweep",
    "sweep_subdir",
    "StageReport",
    "build_context",
    "bin_image",
    "find_axis_shift",
    "pick_peak",
    "sharpness",
    "bin_volume",
    "run_binning",
    "run_integration",
    "run_preparation",
    "run_reconstruction",
    "run_retrieval",
    "run_stitching",
]
