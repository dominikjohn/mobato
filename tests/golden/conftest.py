"""Locating the golden-data fixture.

The fixture is a real (partial) DESY P07 scan, far too large for git. It lives
outside the repo and is found via `$MOBATO_GOLDEN_DIR`, falling back to
`mobato_golden_small/` beside the repo root. Every test here skips when it is
absent, so the suite still runs on a machine that has never seen beamline data.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

#: The scan the current fixture holds.
SCAN = "008_tum13_liver_C_low"

#: Ground truth, read off the fixture's own NeXus and settings.p. These are
#: the numbers a port must keep reproducing.
EXPECTED = {
    "n_projections": 3500,
    "n_steps": 16,
    "n_flats": 200,
    "n_darks": 40,
    "frame_shape": (1701, 3720),
    "energy_ev": 37500.0,
    # 0.0069 mm / 5.0970125 / 1e3, the legacy effective-pixel-size formula.
    "pixel_size_m": 1.3537e-6,
    "propagation_distance_m": 0.7000134,
    "exposure": 65.0,
    "nexus_variant": "nexus:p05p07-current",
    # The detector writes TIFF Orientation=3 (stored rotated 180).
    "orientation_tag": 3,
    # UMPA trims w + max_shift = 1 + 4 = 5 pixels from each edge.
    "result_shape": (1691, 3710),
}


def _fixture_root() -> Path | None:
    override = os.environ.get("MOBATO_GOLDEN_DIR")
    candidates = [Path(override)] if override else []
    candidates.append(Path(__file__).resolve().parents[2] / "mobato_golden_small")
    for candidate in candidates:
        if (candidate / "raw").is_dir():
            return candidate
    return None


@pytest.fixture(scope="session")
def golden_root() -> Path:
    root = _fixture_root()
    if root is None:
        pytest.skip(
            "no golden fixture; set $MOBATO_GOLDEN_DIR or place one at "
            "mobato_golden_small/")
    return root


@pytest.fixture(scope="session")
def raw_dir(golden_root: Path) -> Path:
    return golden_root / "raw"


@pytest.fixture(scope="session")
def processed_dir(golden_root: Path) -> Path:
    return golden_root / "processed" / SCAN


@pytest.fixture(scope="session")
def loader(raw_dir: Path):
    from mobato.loaders import create_loader
    # missing_ok because the fixture deliberately holds only a few frames of
    # each kind; a full scan would not need it.
    return create_loader("desy_dpc", raw_dir, SCAN, missing_ok=True)


#: The Monash MCT file, if it was placed beside the DESY fixture.
MONASH_FILE = "CT_Test.h5"

MONASH_EXPECTED = {
    "n_projections": 1820,
    "n_steps": 1,
    "frame_shape": (830, 2560),
    "energy_ev": 20000.0,       # recorded as 20.0 keV
    "pixel_size_m": 3.6e-6,     # recorded as 3.6 um
    # Not recorded: the config must supply it. This is the stage-coordinate
    # gap, kept in metadata.extra for reference only.
    "stage_gap_m": 0.155,
    "max_angle_deg": 182.4821,
    "flat_blocks": (("BEFORE", 100),),
}


@pytest.fixture(scope="session")
def monash_loader(golden_root: Path):
    from mobato.loaders import create_loader
    if not (golden_root / MONASH_FILE).exists():
        pytest.skip(f"no {MONASH_FILE} in the fixture")
    return create_loader("monash_mct", golden_root, Path(MONASH_FILE).stem)
