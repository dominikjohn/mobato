"""Reconstruction through CIL (the Core Imaging Library).

Filtered backprojection with `cil.recon.FBP`, using ASTRA or TIGRE as the
projector. CIL is imported only when a reconstruction runs.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mobato.recon.base import ReconBackendBase, register
from mobato.recon.geometry import ReconGeometry

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "CIL is distributed through conda-forge:\n"
    "    conda install -c conda-forge "
    "-c https://software.repos.intel.com/python/conda -c ccpi cil astra-toolbox\n"
    "  (see https://tomographicimaging.github.io/CIL/). It is not pip-installable.\n"
    "  Note `astra-toolbox` on that line: CIL provides the framework, not the "
    "projector, so FBP needs one of astra-toolbox or tigre installed beside "
    "it. Choose with recon.params.engine; the default is astra.\n"
    "  Note the Intel channel is given as a URL: the 'intel' channel on "
    "anaconda.org is retired and answers 403, so installs following older "
    "CIL instructions fail."
)


def gpu_available(engine: str = "astra") -> bool | None:
    """Whether `engine` can reach a CUDA device; None if that cannot be told.

    Both projectors need a GPU for 3-D work, and ASTRA aborts the process
    without one.
    """
    if engine == "astra":
        try:
            import astra
            return bool(astra.use_cuda())
        except Exception:  # noqa: BLE001 - absent or too old to ask
            return None
    # TIGRE has no equivalent check; look for a device at all.
    import shutil
    import subprocess

    if shutil.which("nvidia-smi") is None:
        return None
    try:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                                text=True, timeout=10)
    except Exception:  # noqa: BLE001
        return None
    return bool(listed.returncode == 0 and listed.stdout.strip())


#: The lowest compute capability each CUDA major version still supports.
CUDA_MIN_CAPABILITY = {11: (3, 5), 12: (5, 0), 13: (7, 5)}


def _cuda_major() -> int | None:
    """The CUDA major version of the environment's runtime library, from the
    `libcudart.so.N` beside the interpreter; None if there is none."""
    import re
    import sys
    from pathlib import Path

    majors = {int(match.group(1))
              for library in (Path(sys.prefix) / "lib").glob("libcudart.so.*")
              if (match := re.match(r"libcudart\.so\.(\d+)", library.name))}
    return max(majors, default=None)


def _gpus() -> list[tuple[str, tuple[int, int]]]:
    """(name, compute capability) of each GPU nvidia-smi lists."""
    import shutil
    import subprocess

    if shutil.which("nvidia-smi") is None:
        return []
    try:
        listed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
    except Exception:  # noqa: BLE001
        return []
    gpus = []
    for line in listed.stdout.splitlines():
        name, _, capability = line.rpartition(",")
        try:
            major, minor = capability.strip().split(".")
            gpus.append((name.strip(), (int(major), int(minor))))
        except ValueError:
            continue
    return gpus


def gpu_too_old() -> str | None:
    """Why the GPUs here cannot run this environment's CUDA, or None if they
    can or it cannot be told."""
    cuda = _cuda_major()
    minimum = CUDA_MIN_CAPABILITY.get(cuda)
    gpus = _gpus()
    if minimum is None or not gpus or any(cap >= minimum for _, cap in gpus):
        return None
    names = ", ".join(f"{name} ({cap[0]}.{cap[1]})" for name, cap in gpus)
    return (f"{names}: compute capability below {minimum[0]}.{minimum[1]}, the "
            f"lowest this environment's CUDA {cuda} supports")


def gpu_status(engine: str = "astra") -> tuple[bool | None, str]:
    """Whether reconstruction can run here, and a line saying why."""
    available = gpu_available(engine)
    if available is False:
        return False, "no CUDA device"
    too_old = gpu_too_old()
    if too_old:
        return False, too_old
    names = ", ".join(name for name, _ in _gpus())
    return available, names or ("CUDA device" if available else "could not tell")


def _require_gpu(engine: str) -> None:
    available = gpu_available(engine)
    if available is None:
        return
    if available is False:
        raise RuntimeError(
            f"the {engine} projector needs a CUDA device and this machine has "
            f"none. CIL's 3-D FBP is GPU-only whichever engine is chosen, and "
            f"ASTRA aborts the process rather than raising - in a notebook that "
            f"is a dead kernel with no traceback.\n"
            f"  Get an allocation on a GPU partition (`sinfo -s` lists them), or "
            f"submit the stage: `mobato submit <config> --stage reconstruct`.")
    too_old = gpu_too_old()
    if too_old:
        raise RuntimeError(
            f"this GPU is too old for the installed {engine}: {too_old}. It "
            f"would return volumes of zeros (CUDA error 209). Run on a newer "
            f"card - on Maxwell, submit with `--constraint \"A100|H100\"`.")


def _load_cil():
    """Import CIL, or explain what is missing."""
    try:
        from cil.framework import AcquisitionData, AcquisitionGeometry
        from cil.recon import FBP
    except ImportError as exc:
        raise ImportError(
            f"the 'cil_fbp' backend needs CIL, which is not installed in this "
            f"environment ({exc}).\n  {INSTALL_HINT}") from exc
    return AcquisitionGeometry, AcquisitionData, FBP


@register
class CilFbpBackend(ReconBackendBase):
    """Filtered back projection over a parallel-beam geometry, via CIL."""

    name = "cil_fbp"

    #: Projector engines for FBP; each must be installed separately. ASTRA is
    #: the default.
    ENGINES = ("astra", "tigre")

    def __call__(self, projections: NDArray, geometry: ReconGeometry,
                 *, ring_removal: bool = False, ring_width: int | None = None,
                 engine: str = "astra", **params: Any) -> NDArray:
        self.check_inputs(projections, geometry)
        if engine not in self.ENGINES:
            raise ValueError(
                f"unknown projector engine {engine!r}; expected one of "
                f"{', '.join(self.ENGINES)}")
        _require_gpu(engine)
        AcquisitionGeometry, AcquisitionData, FBP = _load_cil()

        n_rows, n_cols = projections.shape[1], projections.shape[2]

        # Panel and rotation axis both in metres.
        acquisition = (
            AcquisitionGeometry.create_Parallel3D(
                detector_position=[0, geometry.detector_distance_m, 0],
                rotation_axis_position=[geometry.rotation_axis_offset_m, 0, 0])
            .set_panel(num_pixels=[n_cols, n_rows],
                       pixel_size=(geometry.pixel_size_m, geometry.pixel_size_m))
            .set_angles(angles=geometry.angles_deg))
        logger.info("reconstructing: %s", geometry.describe())

        data = AcquisitionData(
            np.ascontiguousarray(projections, dtype=np.float32),
            geometry=acquisition)
        # Each engine expects its own axis order.
        data.reorder(order=engine)

        if ring_removal:
            from cil.processors import RingRemover
            data = RingRemover(**({} if ring_width is None
                                  else {"decNum": ring_width}))(data)

        volume = np.asarray(
            FBP(data, backend=engine, **params).run(verbose=0).as_array())

        # ASTRA reports a CUDA failure (e.g. "CUDA error 209", a build that
        # does not support the card) on stderr and returns zeros.
        if volume.size and not np.any(volume) and np.any(projections):
            raise RuntimeError(
                f"the {engine} projector returned an empty volume from "
                f"projections that are not empty. Look above this for a CUDA "
                f"error: 209 means the build carries no kernels for this "
                f"card's architecture, which happens at both ends - a card "
                f"newer than the package, or old enough that the package has "
                f"dropped it. `scontrol show node <node>` names the model. A "
                f"different GPU, a different {engine} build, or the other "
                f"engine are the ways out. `conda list | grep -i {engine}` "
                f"names the CUDA the build was made against, and that decides "
                f"which cards work: CUDA 13 dropped everything below compute "
                f"capability 7.5, so Pascal and Volta fail this way on a "
                f"working GPU.")
        return volume
