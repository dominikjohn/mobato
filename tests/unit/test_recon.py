"""Stitching opposing projections, and the reconstruction geometry."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from mobato.recon import (
    ReconGeometry,
    StitchGeometry,
    angles_for,
    available,
    create_backend,
    is_antisymmetric,
    level,
    max_stitchable_index,
    needs_levelling,
    opposing_index,
    stitch_pair,
)
from mobato.recon.base import ReconBackendNotFound


# --------------------------------------------------------------------------- #
# what a channel is
# --------------------------------------------------------------------------- #

def test_dx_is_antisymmetric_and_nothing_else_is():
    # dx is a derivative along the mirrored axis, so flipping negates it.
    # Getting this wrong yields a plausible-looking, subtly wrong volume.
    assert is_antisymmetric("dx")
    assert is_antisymmetric("dx_stitched")
    for channel in ("dy", "T", "df", "f", "Int_q"):
        assert not is_antisymmetric(channel), channel


def test_only_differential_channels_are_levelled():
    # T and df are absolute; dx/dy are gradients defined up to a constant.
    assert needs_levelling("dx") and needs_levelling("dy")
    assert not needs_levelling("T")
    assert not needs_levelling("df")


# --------------------------------------------------------------------------- #
# stitch geometry
# --------------------------------------------------------------------------- #

def test_offset_is_the_primary_quantity():
    # One number, meaning the displacement between the two halves.
    assert StitchGeometry(offset_px=200).offset_px == 200
    assert StitchGeometry(offset_px=200).axis_shift_px == 100


def test_from_axis_shift_doubles_it():
    # The axis sits halfway between the halves.
    assert StitchGeometry.from_axis_shift(100).offset_px == 200


def test_the_swept_value_is_the_offset():
    """`offset_px` is the value the legacy pipeline swept; only its folder
    names were doubled (`legacy_suffix`)."""
    swept = 2500.0
    assert StitchGeometry(offset_px=swept).offset_px == swept
    assert StitchGeometry.from_axis_shift(swept / 2).offset_px == swept


def test_label_names_the_real_offset_and_legacy_names_double_it():
    geometry = StitchGeometry(offset_px=2500)
    assert geometry.label() == "off2500.00"
    assert geometry.legacy_suffix() == "5000.00"


def test_whole_and_subpixel_parts():
    geometry = StitchGeometry(offset_px=100.6)
    assert geometry.whole_pixels == 101
    assert geometry.subpixel == pytest.approx(0.4)


def test_integer_offset_has_no_subpixel_remainder():
    assert StitchGeometry(offset_px=100).subpixel == 0


def test_stitched_width_grows_by_the_offset():
    assert StitchGeometry(offset_px=200).stitched_width(1000) == 1200


def test_negative_offset_is_refused_with_the_alternative():
    with pytest.raises(ValueError, match="mirrored=True"):
        StitchGeometry(offset_px=-10)


# --------------------------------------------------------------------------- #
# levelling
# --------------------------------------------------------------------------- #

def test_levelling_removes_the_edge_offset():
    projection = np.full((20, 200), 7.0)
    assert np.allclose(level(projection, "right", "dy"), 0.0)


def test_left_side_is_flipped():
    projection = np.tile(np.arange(200.0), (20, 1))
    flipped = level(projection, "left", "dy")
    # Column 0 of the result comes from column 199 of the input.
    assert flipped[0, 0] > flipped[0, -1]


def test_left_side_negates_dx_but_not_dy():
    ramp = np.tile(np.linspace(-1, 1, 200), (20, 1))
    as_dx = level(ramp, "left", "dx")
    as_dy = level(ramp, "left", "dy")
    assert np.allclose(as_dx, -as_dy)


def test_unknown_side_is_refused():
    with pytest.raises(ValueError, match="'left' or 'right'"):
        level(np.zeros((10, 200)), "middle", "dx")


# --------------------------------------------------------------------------- #
# stitching
# --------------------------------------------------------------------------- #

@pytest.fixture
def halves():
    """A wide scene, and the two half-views an off-axis scan would record:
    the primary projection on the right of the widened frame, the flipped
    opposing one on the left.
    """
    rng = np.random.default_rng(0)
    scene = rng.normal(0, 1, (24, 400))
    primary = scene[:, 100:]                 # covers columns 100..399
    opposing = np.fliplr(scene[:, :300])     # covers 0..299, seen mirrored
    return scene, primary, opposing


def test_stitched_width_matches_the_geometry(halves):
    _, primary, opposing = halves
    geometry = StitchGeometry.from_axis_shift(50)
    stitched = stitch_pair(primary, opposing, geometry, "T")
    assert stitched.shape == (24, geometry.stitched_width(300))


def test_stitching_recovers_the_wider_scene(halves):
    """Two half views stitch into the full projection."""
    scene, primary, opposing = halves
    # Two 300-wide halves covering a 400-wide scene are offset by 100, which
    # is 2 * center_shift.
    stitched = stitch_pair(primary, opposing, StitchGeometry.from_axis_shift(50), "T")
    assert stitched.shape[1] == 400
    assert np.allclose(stitched, scene, atol=1e-6)


def test_overlap_is_averaged():
    geometry = StitchGeometry.from_axis_shift(50)
    # Feed two constant halves with different values; the overlap should sit
    # between them, the wings at their own values.
    ones = np.ones((24, 300))
    threes = np.full((24, 300), 3.0)
    stitched = stitch_pair(ones, np.fliplr(threes), geometry, "T")
    assert stitched[0, 0] == pytest.approx(3.0)      # left wing only
    assert stitched[0, -1] == pytest.approx(1.0)     # right wing only
    assert stitched[0, 150] == pytest.approx(2.0)    # overlap, averaged


def test_blending_ramps_across_the_overlap():
    ones = np.ones((8, 300))
    threes = np.full((8, 300), 3.0)
    geometry = StitchGeometry.from_axis_shift(50)
    blended = stitch_pair(ones, np.fliplr(threes), geometry, "T", blend=True)
    overlap = blended[0, 100:300]
    # Monotonic from the left half's value towards the right half's, instead
    # of a flat average with a seam at each end.
    assert overlap[0] > overlap[-1]
    assert np.all(np.diff(overlap) <= 1e-9)


def test_mirrored_swaps_which_half_is_which(halves):
    _, primary, opposing = halves
    geometry = StitchGeometry.from_axis_shift(50)
    normal = stitch_pair(primary, opposing, geometry, "T")
    swapped = stitch_pair(opposing, primary, geometry, "T", mirrored=True)
    assert np.allclose(normal, swapped)


def test_subpixel_shift_is_applied():
    geometry = StitchGeometry.from_axis_shift(50.25)
    stitched = stitch_pair(np.ones((8, 300)), np.ones((8, 300)), geometry, "T")
    assert stitched.shape[1] == geometry.stitched_width(300)
    assert np.isfinite(stitched).all()


def test_mismatched_halves_are_refused():
    with pytest.raises(ValueError, match="same shape"):
        stitch_pair(np.zeros((8, 300)), np.zeros((8, 280)),
                    StitchGeometry.from_axis_shift(10), "T")


def _localised_scene(width=400, rows=8):
    """A scene with a feature in the middle and flat background at the edges.

    The levelling step subtracts the mean of an edge strip from each half, so
    it assumes those strips are background. A global ramp breaks that
    assumption and the halves end up offset from each other - correct
    behaviour, but not what these tests are about.
    """
    x = np.arange(float(width))
    profile = -((x - width / 2) / 40) * np.exp(-(((x - width / 2) / 40) ** 2))
    return np.tile(profile, (rows, 1))


def test_dx_halves_are_joined_with_the_sign_flip():
    """A mirrored dx half must be negated, or the join folds the gradient."""
    scene = _localised_scene()
    primary = scene[:, 100:]
    # An opposing view of a gradient is mirrored *and* negated.
    opposing = -np.fliplr(scene[:, :300])

    stitched = stitch_pair(primary, opposing, StitchGeometry.from_axis_shift(50), "dx")
    assert np.abs(stitched - scene).max() < 0.01 * np.abs(scene).max()


def test_treating_dx_as_a_symmetric_channel_ruins_the_join():
    """The failure the sign flip prevents, shown explicitly.

    'dy' is not antisymmetric, so it skips the negation. Applied to a dx
    field, the mirrored half comes back inverted and the error is the full
    amplitude of the signal - a volume that looks plausible and is wrong.
    """
    scene = _localised_scene()
    primary = scene[:, 100:]
    opposing = -np.fliplr(scene[:, :300])

    wrong = stitch_pair(primary, opposing, StitchGeometry.from_axis_shift(50), "dy")
    assert np.abs(wrong - scene).max() > 0.9 * np.abs(scene).max()


# --------------------------------------------------------------------------- #
# opposing indices
# --------------------------------------------------------------------------- #

def test_opposing_index_is_half_a_turn_away():
    assert opposing_index(0, 0.09) == 2000
    assert opposing_index(10, 0.09) == 2010


def test_opposing_index_rejects_a_non_positive_step():
    with pytest.raises(ValueError, match="must be positive"):
        opposing_index(0, 0)


def test_max_stitchable_index_stays_inside_a_short_scan():
    # A scan just short of a full turn has no partner for its last projections.
    step = 359.8625 / 3999
    highest = max_stitchable_index(4000, step)
    assert opposing_index(highest, step) <= 3999
    assert opposing_index(highest + 1, step) > 3999


# --------------------------------------------------------------------------- #
# reconstruction geometry
# --------------------------------------------------------------------------- #

def test_axis_offset_follows_the_marie_convention():
    # +shift * pixel_size, in the same units as the panel - not the base
    # builder's -shift * 1e3 * (pixel_size * 1e3), which is the opposite sign
    # and a different scale.
    geometry = ReconGeometry(pixel_size_m=1.28e-6, angles_deg=angles_for(10, 180),
                             axis_shift_px=2500)
    assert geometry.rotation_axis_offset_m == pytest.approx(2500 * 1.28e-6)


def test_zero_shift_puts_the_axis_at_the_centre():
    geometry = ReconGeometry(pixel_size_m=1e-6, angles_deg=angles_for(10, 180))
    assert geometry.rotation_axis_offset_m == 0.0


def test_geometry_reports_its_angular_range():
    geometry = ReconGeometry(pixel_size_m=1e-6, angles_deg=angles_for(4000, 359.8625))
    assert geometry.n_angles == 4000
    assert geometry.angular_range_deg == pytest.approx(359.8625)


def test_geometry_rejects_a_non_positive_pixel_size():
    with pytest.raises(ValueError, match="pixel_size_m must be positive"):
        ReconGeometry(pixel_size_m=0, angles_deg=angles_for(10, 180))


def test_geometry_rejects_too_few_angles():
    with pytest.raises(ValueError, match="at least 2 angles"):
        ReconGeometry(pixel_size_m=1e-6, angles_deg=np.array([0.0]))


def test_cone_beam_is_not_implemented_yet():
    with pytest.raises(ValueError, match="only parallel-beam"):
        ReconGeometry(pixel_size_m=1e-6, angles_deg=angles_for(10, 180), beam="cone")


def test_describe_mentions_the_axis_offset():
    geometry = ReconGeometry(pixel_size_m=1e-6, angles_deg=angles_for(10, 180),
                             axis_shift_px=17)
    assert "17 px" in geometry.describe()


# --------------------------------------------------------------------------- #
# the backend
# --------------------------------------------------------------------------- #

def test_cil_backend_is_registered():
    assert "cil_fbp" in available()


def test_unknown_backend_lists_what_exists():
    with pytest.raises(ReconBackendNotFound, match="cil_fbp"):
        create_backend("nope")


def test_missing_cil_says_how_to_install_it(monkeypatch):
    from mobato.recon.builtin.cil import _load_cil
    monkeypatch.setitem(sys.modules, "cil.framework", None)
    with pytest.raises(ImportError) as excinfo:
        _load_cil()
    assert "conda" in str(excinfo.value)


def test_backend_checks_the_projection_count():
    geometry = ReconGeometry(pixel_size_m=1e-6, angles_deg=angles_for(10, 180))
    with pytest.raises(ValueError, match="disagree about how many"):
        create_backend("cil_fbp")(np.zeros((5, 4, 4)), geometry)


def test_backend_checks_dimensionality():
    geometry = ReconGeometry(pixel_size_m=1e-6, angles_deg=angles_for(10, 180))
    with pytest.raises(ValueError, match=r"\(n_angles, n_rows, n_cols\)"):
        create_backend("cil_fbp")(np.zeros((10, 4)), geometry)


# --------------------------------------------------------------------------- #
# the projector underneath CIL
# --------------------------------------------------------------------------- #

def test_an_unknown_projector_engine_is_refused():
    """CIL provides the framework, not the projector, and the two engines
    disagree about axis order. A name that is neither would reach `reorder`
    and CIL would reconstruct whatever it was handed."""
    import numpy as np
    import pytest

    from mobato.recon.builtin.cil import CilFbpBackend
    from mobato.recon.geometry import ReconGeometry

    geometry = ReconGeometry(pixel_size_m=1e-6, angles_deg=np.linspace(0, 180, 4),
                             axis_shift_px=0.0, detector_distance_m=0.0)
    with pytest.raises(ValueError, match="unknown projector engine"):
        CilFbpBackend()(np.zeros((4, 2, 2), dtype=np.float32), geometry,
                        engine="tomopy")


def test_the_install_hint_names_a_projector():
    """CIL alone installs and imports and then fails at the first FBP, which
    is a long way from the message that would have helped."""
    from mobato.recon.builtin.cil import INSTALL_HINT

    assert "astra-toolbox" in INSTALL_HINT
    assert "projector" in INSTALL_HINT


def test_astra_is_the_default_projector():
    """Both legacy packages used it, so a volume from mobato is comparable
    with one from them without the projector being a candidate explanation
    for a difference. CIL's own default is tigre."""
    import inspect

    from mobato.recon.builtin.cil import CilFbpBackend

    signature = inspect.signature(CilFbpBackend.__call__)
    assert signature.parameters["engine"].default == "astra"
    assert CilFbpBackend.ENGINES[0] == "astra"


def test_a_machine_without_a_gpu_is_told_so(monkeypatch):
    """CIL's 3-D FBP is GPU-only whichever engine is chosen, and ASTRA aborts
    the process rather than raising - which in a notebook is a dead kernel
    and no traceback at all."""
    import numpy as np
    import pytest

    from mobato.recon.builtin import cil as cil_backend
    from mobato.recon.geometry import ReconGeometry

    monkeypatch.setattr(cil_backend, "gpu_available", lambda engine: False)
    geometry = ReconGeometry(pixel_size_m=1e-6, angles_deg=np.linspace(0, 180, 4),
                             axis_shift_px=0.0, detector_distance_m=0.0)

    with pytest.raises(RuntimeError, match="needs a CUDA device"):
        cil_backend.CilFbpBackend()(np.zeros((4, 2, 2), dtype=np.float32), geometry)


def test_an_unanswerable_gpu_check_does_not_block(monkeypatch):
    """`None` means the question could not be asked - no nvidia-smi, an astra
    too old to say. Refusing on that would block machines that work."""
    from mobato.recon.builtin import cil as cil_backend

    monkeypatch.setattr(cil_backend, "gpu_available", lambda engine: None)
    cil_backend._require_gpu("astra")      # does not raise


def _gpus_here(monkeypatch, cuda, gpus):
    from mobato.recon.builtin import cil as cil_backend

    monkeypatch.setattr(cil_backend, "gpu_available", lambda engine: True)
    monkeypatch.setattr(cil_backend, "_cuda_major", lambda: cuda)
    monkeypatch.setattr(cil_backend, "_gpus", lambda: gpus)
    return cil_backend


def test_a_card_older_than_the_cuda_build_is_refused_before_reconstructing(monkeypatch):
    import pytest

    cil_backend = _gpus_here(monkeypatch, 13, [("Tesla V100-SXM2-32GB", (7, 0))])
    assert "V100" in cil_backend.gpu_too_old()
    assert cil_backend.gpu_status("astra")[0] is False
    with pytest.raises(RuntimeError, match="too old.*A100"):
        cil_backend._require_gpu("astra")


def test_a_card_the_cuda_build_supports_passes(monkeypatch):
    cil_backend = _gpus_here(monkeypatch, 13, [("NVIDIA A100-SXM4-80GB", (8, 0))])
    assert cil_backend.gpu_too_old() is None
    assert cil_backend.gpu_status("astra") == (True, "NVIDIA A100-SXM4-80GB")
    cil_backend._require_gpu("astra")


def test_the_same_card_passes_with_an_older_cuda_build(monkeypatch):
    cil_backend = _gpus_here(monkeypatch, 12, [("Tesla V100-SXM2-32GB", (7, 0))])
    assert cil_backend.gpu_too_old() is None


def test_an_unknown_cuda_build_does_not_block(monkeypatch):
    cil_backend = _gpus_here(monkeypatch, None, [("Tesla P100", (6, 0))])
    assert cil_backend.gpu_too_old() is None


def test_an_empty_volume_from_real_projections_is_refused(monkeypatch):
    """ASTRA reports a CUDA failure on stderr and returns zeros rather than
    raising, so every sweep candidate "succeeds" quickly and scores
    identically, and a full run would write a volume of zeros and look
    finished."""
    import numpy as np
    import pytest

    from mobato.recon.builtin import cil as cil_backend
    from mobato.recon.geometry import ReconGeometry

    class _Empty:
        def __init__(self, data, **kwargs): pass
        def run(self, verbose=0): return self
        def as_array(self): return np.zeros((1, 4, 4))

    class _Data:
        def __init__(self, array, geometry=None): pass
        def reorder(self, order): pass

    class _Geometry:
        @staticmethod
        def create_Parallel3D(**kwargs): return _Geometry()
        def set_panel(self, **kwargs): return self
        def set_angles(self, **kwargs): return self

    monkeypatch.setattr(cil_backend, "gpu_available", lambda engine: True)
    monkeypatch.setattr(cil_backend, "_load_cil",
                        lambda: (_Geometry, _Data, _Empty))

    geometry = ReconGeometry(pixel_size_m=1e-6, angles_deg=np.linspace(0, 180, 4),
                             axis_shift_px=0.0, detector_distance_m=0.0)
    projections = np.ones((4, 4, 4), dtype=np.float32)

    with pytest.raises(RuntimeError, match="empty volume"):
        cil_backend.CilFbpBackend()(projections, geometry)


def test_empty_projections_may_reconstruct_to_nothing(monkeypatch):
    """A genuinely blank input is allowed to produce a blank volume - the
    check is about the projector failing, not about the data."""
    import numpy as np

    from mobato.recon.builtin import cil as cil_backend
    from mobato.recon.geometry import ReconGeometry

    class _Empty:
        def __init__(self, data, **kwargs): pass
        def run(self, verbose=0): return self
        def as_array(self): return np.zeros((1, 4, 4))

    class _Data:
        def __init__(self, array, geometry=None): pass
        def reorder(self, order): pass

    class _Geometry:
        @staticmethod
        def create_Parallel3D(**kwargs): return _Geometry()
        def set_panel(self, **kwargs): return self
        def set_angles(self, **kwargs): return self

    monkeypatch.setattr(cil_backend, "gpu_available", lambda engine: True)
    monkeypatch.setattr(cil_backend, "_load_cil",
                        lambda: (_Geometry, _Data, _Empty))

    geometry = ReconGeometry(pixel_size_m=1e-6, angles_deg=np.linspace(0, 180, 4),
                             axis_shift_px=0.0, detector_distance_m=0.0)
    volume = cil_backend.CilFbpBackend()(np.zeros((4, 4, 4), dtype=np.float32),
                                         geometry)
    assert not volume.any()
