"""umpa3: the CUDA implementation of UMPA (codeberg.org/fdm/umpa3).

umpa3 is a program, not a library: it reads 16-bit TIFFs named by a pattern
in a libconfig file and writes ux, uy and T as 32-bit TIFFs. For each
projection this backend writes the prepared sample and reference stacks to
a temporary directory, scaled by one common factor into 16 bits (T and the
shifts depend only on ratios), runs the program, and reads the result.

It needs a GPU and the `umpa3` binary: on PATH, in `MOBATO_UMPA3`, or as
`retrieval.params.binary`. It writes no dark-field signal.

Parameters (`retrieval.params`), with umpa3's defaults:

    binary       path to the umpa3 executable
    max_shift    2       largest shift between sample and reference, px
    interp_sam   true    interpolate the sample (true) or the reference
    lm_maxiter   20      Levenberg-Marquardt iterations
    lm_tol       1e-4    its convergence threshold
    lm_ndone     4       iterations below the threshold before stopping
    ddc          false   diffuser drift correction between steps
    device       0       CUDA device
    tmpdir       $TMPDIR where the frames are written per projection
"""

from __future__ import annotations

import logging
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mobato.retrieval.base import RetrievalBackendBase
from mobato.retrieval.registry import register

logger = logging.getLogger(__name__)

BINARY_ENV = "MOBATO_UMPA3"

#: Largest value the frames are scaled to, below the 16-bit limit.
FULL_SCALE = 60000.0

#: Builds umpa3 into an environment, best on a GPU node: the CUDA compiler,
#: runtime and cuFFT pinned to what the node's driver supports (`CUDA` set
#: by hand elsewhere), the code compiled for the A100 and H100 nodes, the
#: program copied into the environment's bin/. A private package cache keeps
#: a shared one from getting in the way.
INSTALL_SCRIPT = r"""PREFIX={prefix}
module load maxwell mamba gcc/12.2 2>/dev/null || true
CUDA=${{CUDA:-$( (nvidia-smi 2>/dev/null || true) | sed -n 's/.*CUDA Version: *\([0-9]*\.[0-9]*\).*/\1/p' | head -1)}}
if [ -z "$CUDA" ]; then
    echo "no GPU here: run this on a GPU node, or set CUDA to the version" \
         "nvidia-smi shows on one, e.g. CUDA=12.4" >&2
    exit 1
fi
echo "building for CUDA $CUDA into $PREFIX"
export CONDA_PKGS_DIRS="${{TMPDIR:-/tmp}}/mobato-pkgs-$(id -un)"
mamba install -y -p "$PREFIX" -c conda-forge cmake libtiff libconfig \
    "cuda-version=$CUDA" cuda-nvcc cuda-cudart-dev libcufft-dev
export PATH="$PREFIX/bin:$PATH" CUDACXX="$PREFIX/bin/nvcc"
WORK=$(mktemp -d)
for attempt in 1 2 3 4 5; do
    git clone --depth 1 https://codeberg.org/fdm/umpa3.git "$WORK/umpa3" && break
    echo "clone failed (attempt $attempt), retrying in 30 s" >&2
    rm -rf "$WORK/umpa3"; sleep 30
done
test -f "$WORK/umpa3/src/CMakeLists.txt"
mkdir "$WORK/umpa3/src/build" && cd "$WORK/umpa3/src/build"
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="80;90" \
    -DCMAKE_PREFIX_PATH="$PREFIX" -DCUDAToolkit_ROOT="$PREFIX" \
    -DCMAKE_EXE_LINKER_FLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib" ..
cmake --build . -j 8
cp umpa3 "$PREFIX/bin/umpa3"
"$PREFIX/bin/umpa3" || true    # prints its usage
echo "installed $PREFIX/bin/umpa3"
"""


_DEFAULTS = {"max_shift": 2, "interp_sam": True, "lm_maxiter": 20,
             "lm_tol": 1e-4, "lm_ndone": 4, "ddc": False, "device": 0}


def find_binary(binary: str | None = None, *, environment: str | None = None) -> str:
    """The umpa3 executable, or an error saying where it was looked for:
    `binary`, `MOBATO_UMPA3`, or `umpa3` in `environment`'s bin/ and on PATH."""
    candidate = binary or os.environ.get(BINARY_ENV) or "umpa3"
    path = os.environ.get("PATH", "")
    if environment:
        path = os.pathsep.join([str(Path(environment) / "bin"), path])
    found = shutil.which(candidate, path=path)
    if found is None:
        raise FileNotFoundError(
            f"the umpa3 executable was not found (looked for {candidate!r}"
            + (f" in {environment}/bin and on PATH" if environment else " on PATH")
            + f"). Build it on a GPU node as in docs/INSTALL.md, 'umpa3 - UMPA "
            f"on the GPU', and copy it into the environment's bin/; or set "
            f"{BINARY_ENV} or retrieval.params.binary")
    return found


def to_uint16(sample: NDArray, reference: NDArray) -> tuple[NDArray, NDArray]:
    """Both stacks scaled by the same factor into 16 bits."""
    peak = max(float(np.nanmax(sample)), float(np.nanmax(reference)))
    scale = FULL_SCALE / peak if peak > 0 else 1.0

    def convert(stack):
        scaled = np.nan_to_num(np.asarray(stack, dtype=np.float64) * scale)
        return np.clip(np.rint(scaled), 0, 65535).astype(np.uint16)

    return convert(sample), convert(reference)


def config_text(*, steps: int, height: int, width: int, nw: int,
                options: dict, work: Path) -> str:
    """A umpa3 config for one projection: references `ref_<k>.tiff`, sample
    frames `sam_<k>_0000.tiff`, k the modulator step, output `out/img`."""
    ddc = "true" if options["ddc"] else "false"
    # umpa3 reads the drift-correction ROIs even when it does not use them.
    top, left = height // 4, width // 4
    roi = (f"roi : {{ top = {top}; left = {left}; height = {height // 2}; "
           f"width = {width // 2}; }};")
    return f"""\
Nw = {nw};
Nw_width = {float(nw):.1f};
max_shift = {int(options['max_shift'])};
steps_window_calc = 5;
interp_sam = {'true' if options['interp_sam'] else 'false'};
lm_maxiter = {int(options['lm_maxiter'])};
lm_tol = {float(options['lm_tol']):g};
lm_ndone = {int(options['lm_ndone'])};
single_frame = false;
debug_save = false;
debug_print = false;
save_cc = false;
sdc : {{ do_sdc = false; block_size = 512; {roi} }};
ddc : {{ do_ddc = {ddc}; block_size = 512; {roi} }};
in_path = "{work}";
out_path = "{work / 'out'}";
out_fname = "img";
ref : {{ pattern = "ref_%03d.tiff"; idx_diffx = 0; diffx = [0, {steps - 1}]; }};
sam : {{ pattern = "sam_%03d_%04d.tiff"; idx_diffx = 0; diffx = [0, {steps - 1}];
        idx_angle = 1; angles = [0, 0, 1]; }};
sampledrift_angle_interval = 1;
cudaDeviceID = {int(options['device'])};
"""


@register
class Umpa3Backend(RetrievalBackendBase):
    """UMPA on the GPU (umpa3, C++/CUDA), run as a program per projection."""

    name = "umpa3"
    signals = ("dx", "dy", "T")
    #: Submitted to the GPU partition.
    gpu = True

    install_on_gpu = True

    @classmethod
    def missing(cls, environment: str | None = None) -> str | None:
        try:
            find_binary(environment=environment)
        except FileNotFoundError:
            where = f"{environment}/bin" if environment else "PATH"
            return f"the umpa3 program is not in {where}"
        return None

    @classmethod
    def install_script(cls, environment: str) -> str:
        return INSTALL_SCRIPT.format(prefix=shlex.quote(environment))

    def check(self, **params: Any) -> None:
        """Raise before any projection is prepared if the program is missing."""
        find_binary(params.get("binary"))

    def __call__(self, sample: NDArray, reference: NDArray, *, window: int = 3,
                 darkfield: bool = False, step: int = 1,
                 **params: Any) -> dict[str, NDArray]:
        import tifffile

        self.check_inputs(sample, reference)
        if darkfield and not getattr(self, "_warned_darkfield", False):
            logger.warning("umpa3 has no dark-field signal; "
                           "retrieval.darkfield is ignored")
            self._warned_darkfield = True
        if step != 1:
            raise ValueError("umpa3 analyses every pixel; step must be 1")
        unknown = set(params) - set(_DEFAULTS) - {"binary", "tmpdir"}
        if unknown:
            raise ValueError(f"unknown umpa3 parameter(s): {', '.join(sorted(unknown))}; "
                             f"expected {', '.join(sorted(_DEFAULTS))}, binary, tmpdir")
        options = {**_DEFAULTS, **{k: v for k, v in params.items() if k in _DEFAULTS}}
        binary = find_binary(params.get("binary"))
        nw = max(0, int(window) // 2)

        steps, height, width = sample.shape
        sam16, ref16 = to_uint16(sample, reference)
        with tempfile.TemporaryDirectory(prefix="umpa3_",
                                         dir=params.get("tmpdir")) as directory:
            work = Path(directory)
            (work / "out").mkdir()
            for k in range(steps):
                tifffile.imwrite(work / f"sam_{k:03d}_0000.tiff", sam16[k])
                tifffile.imwrite(work / f"ref_{k:03d}.tiff", ref16[k])
            config = work / "umpa3.cfg"
            config.write_text(config_text(steps=steps, height=height, width=width,
                                          nw=nw, options=options, work=work))
            result = subprocess.run([binary, str(config)], capture_output=True,
                                    text=True)
            outputs = [work / "out" / f"img_0000_{k}.tiff" for k in range(3)]
            if result.returncode != 0 or not all(p.is_file() for p in outputs):
                tail = "\n".join((result.stdout + result.stderr).strip()
                                 .splitlines()[-15:])
                raise RuntimeError(f"umpa3 failed (exit {result.returncode}):\n{tail}")
            ux, uy, transmission = (np.asarray(tifffile.imread(p), dtype=np.float32)
                                    for p in outputs)

        # umpa3 leaves a margin of Nw + max_shift + 1 px unset; cropped, as
        # the CPU UMPA's output is smaller by its window margin.
        margin = nw + int(options["max_shift"]) + 1
        inner = (slice(margin, -margin or None), slice(margin, -margin or None))
        return {"dx": ux[inner], "dy": uy[inner], "T": transmission[inner]}
