"""The stitching and reconstruction stages.

Reconstruction is exercised through a stub backend. CIL cannot be installed
here, and the stage's own job - selecting projections, binning, chunking rows,
building a consistent geometry, writing slices - is worth testing on its own
either way.
"""

from __future__ import annotations

import numpy as np
import pytest

from mobato.config import (
    ExecutionConfig,
    GeometryConfig,
    OutputConfig,
    PostConfig,
    ReconConfig,
    RunConfig,
    ScanConfig,
    StitchConfig,
)
from mobato.io import Layout, TiffWriter
from mobato.loaders import ScanLoaderBase, ScanMetadata
from mobato.loaders import registry as loader_registry
from mobato.pipeline.reconstruct import bin_image, load_projection_stack, run_reconstruction
from mobato.pipeline.stitch import run_stitching, stitched_name
from mobato.recon import base as recon_base

SCAN = "fake_scan"
N_PROJECTIONS = 8
FRAME = (6, 20)


class FakeLoader(ScanLoaderBase):
    """A loader with angles but no real files - the stages read from disk."""

    name = "fake_stage_loader"

    def __init__(self, path, scan, **options):
        self.path, self.scan = path, scan

    @property
    def n_projections(self):
        return N_PROJECTIONS

    @property
    def n_steps(self):
        return 4

    @property
    def frame_shape(self):
        return FRAME

    def metadata(self):
        # Half a turn per 4 projections, so index i pairs with i+4.
        return ScanMetadata(energy_ev=30000.0, pixel_size_m=1e-6,
                            propagation_distance_m=0.5,
                            angles=np.linspace(0, 360, N_PROJECTIONS,
                                               endpoint=False))


class StubBackend(recon_base.ReconBackendBase):
    """Records what it was handed and returns a volume of the right shape."""

    name = "stub"
    calls: list = []

    def __call__(self, projections, geometry, **params):
        self.check_inputs(projections, geometry)
        StubBackend.calls.append(
            {"shape": projections.shape, "geometry": geometry, "params": params})
        n_rows, n_cols = projections.shape[1], projections.shape[2]
        return np.ones((n_rows, n_cols, n_cols), dtype=np.float32)


@pytest.fixture(autouse=True)
def register_stubs():
    loader_registry.register(FakeLoader)
    recon_base.register(StubBackend)
    StubBackend.calls = []
    yield
    StubBackend.calls = []


@pytest.fixture
def config(tmp_path) -> RunConfig:
    return RunConfig(
        scan=ScanConfig(loader="fake_stage_loader", name=SCAN, path=tmp_path / "raw"),
        geometry=GeometryConfig(pixel_size_m=1e-6),
        post=PostConfig(integration=None),
        output=OutputConfig(root=tmp_path),
        execution=ExecutionConfig(executor="serial", retries=0, use_task_db=False),
    )


def _layout(config: RunConfig) -> Layout:
    return Layout(root=config.output.root, scan=SCAN, subdir=config.results_subdir)


def _write_channel(config: RunConfig, channel: str, maker) -> Layout:
    layout = _layout(config)
    writer = TiffWriter(layout, clip={})
    for index in range(N_PROJECTIONS):
        writer.write(channel, index, maker(index))
    return layout


# --------------------------------------------------------------------------- #
# stitching
# --------------------------------------------------------------------------- #

def test_stitching_produces_wider_projections(config):
    config = config.replace(
        stitch=StitchConfig(enabled=True, offset_px=4, channels=("T",)))
    _write_channel(config, "T", lambda i: np.full(FRAME, float(i)))

    report = run_stitching(config)
    assert report.failed == []

    layout = _layout(config)
    stitched = layout.path(stitched_name("T"), 0)
    assert stitched.exists()
    from mobato.io import read_tiff
    assert read_tiff(stitched).shape == (FRAME[0], FRAME[1] + 4)


def test_stitching_covers_only_the_first_half_turn(config):
    config = config.replace(
        stitch=StitchConfig(enabled=True, offset_px=4, channels=("T",)))
    _write_channel(config, "T", lambda i: np.full(FRAME, float(i)))
    report = run_stitching(config)
    # 8 projections over 360 degrees: only 0..3 have a partner.
    assert report.attempted == 4


def test_stitching_pairs_opposing_projections(config):
    """Projection i must be joined with i+180 degrees, not i+1."""
    config = config.replace(
        stitch=StitchConfig(enabled=True, offset_px=4, channels=("T",)))
    # Each projection is a constant equal to its index, so the stitched result
    # reveals which two were combined.
    _write_channel(config, "T", lambda i: np.full(FRAME, float(i)))
    run_stitching(config)

    from mobato.io import read_tiff
    joined = read_tiff(_layout(config).path(stitched_name("T"), 0))
    # Projection 0 pairs with 4; the overlap averages 0 and 4.
    assert joined.max() == pytest.approx(4.0)
    assert joined[0, FRAME[1] // 2] == pytest.approx(2.0)


def test_stitching_multiple_channels(config):
    config = config.replace(
        stitch=StitchConfig(enabled=True, offset_px=4, channels=("dx", "dy")))
    for channel in ("dx", "dy"):
        _write_channel(config, channel, lambda i: np.full(FRAME, float(i)))
    run_stitching(config)
    layout = _layout(config)
    assert layout.path(stitched_name("dx"), 0).exists()
    assert layout.path(stitched_name("dy"), 0).exists()


def test_stitching_resumes(config):
    config = config.replace(
        stitch=StitchConfig(enabled=True, offset_px=4, channels=("T",)))
    _write_channel(config, "T", lambda i: np.full(FRAME, float(i)))
    run_stitching(config)
    assert run_stitching(config).skipped == 4


def test_stitching_refuses_an_index_without_a_partner(config):
    config = config.replace(
        stitch=StitchConfig(enabled=True, offset_px=4, channels=("T",)))
    _write_channel(config, "T", lambda i: np.full(FRAME, float(i)))
    with pytest.raises(ValueError, match="no opposing partner"):
        run_stitching(config, indices=[7])


def test_stitching_without_input_says_to_run_retrieval(config):
    config = config.replace(
        stitch=StitchConfig(enabled=True, offset_px=4, channels=("T",)))
    with pytest.raises(FileNotFoundError, match="Run the retrieval stage first"):
        run_stitching(config)


def test_stitching_disabled_is_an_explicit_error(config):
    with pytest.raises(ValueError, match="stitch.enabled is false"):
        run_stitching(config)


def test_stitch_offset_is_required_when_enabled():
    from mobato.config import ConfigError
    incomplete = StitchConfig(enabled=True)
    assert incomplete.missing() == ["offset_px"]
    with pytest.raises(ConfigError):
        incomplete.check_complete()


# --------------------------------------------------------------------------- #
# binning
# --------------------------------------------------------------------------- #

def test_binning_averages_blocks():
    image = np.arange(16, dtype=float).reshape(4, 4)
    binned = bin_image(image, 2)
    assert binned.shape == (2, 2)
    assert binned[0, 0] == pytest.approx((0 + 1 + 4 + 5) / 4)


def test_binning_by_one_is_a_no_op():
    image = np.arange(9, dtype=float).reshape(3, 3)
    assert np.array_equal(bin_image(image, 1), image)


def test_binning_drops_the_ragged_edge_from_the_top_left():
    # Keeps the far edge aligned, where the rotation axis is.
    image = np.arange(25, dtype=float).reshape(5, 5)
    assert bin_image(image, 2).shape == (2, 2)


# --------------------------------------------------------------------------- #
# reconstruction
# --------------------------------------------------------------------------- #

def _recon_config(config: RunConfig, **overrides) -> RunConfig:
    backend = overrides.pop("backend", "stub")
    return config.replace(
        recon=ReconConfig(enabled=True, backend=backend, channel="Int_q",
                          **overrides))


def test_reconstruction_writes_one_slice_per_row(config):
    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    report = run_reconstruction(config)
    assert report.succeeded == FRAME[0]
    assert _layout(config).path("reco", 0).exists()


class FlatBackend(recon_base.ReconBackendBase):
    """A backend returning a single slice, two-dimensional."""

    name = "flat_stub"

    def __call__(self, projections, geometry, **params):
        self.check_inputs(projections, geometry)
        n_cols = projections.shape[2]
        return np.ones((n_cols, n_cols), dtype=np.float32)


def test_a_single_slice_is_written_as_one_image(config):
    """`np.atleast_3d` appends its new axis at the *end*, so a 2-D volume
    would become (H, W, 1) and the writer would write H images one pixel wide.
    """
    from mobato.io.writers import read_tiff

    recon_base.register(FlatBackend)
    config = _recon_config(config, backend="flat_stub")
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    report = run_reconstruction(config)

    assert report.succeeded == 1, "a single slice should be one file"
    written = read_tiff(_layout(config).path("reco", 0))
    assert written.shape == (FRAME[1], FRAME[1])
    assert not _layout(config).path("reco", 1).exists()


def test_reconstruction_passes_every_projection(config):
    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    run_reconstruction(config)
    assert StubBackend.calls[0]["shape"][0] == N_PROJECTIONS


def test_geometry_matches_the_projections_handed_over(config):
    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    run_reconstruction(config)
    call = StubBackend.calls[0]
    assert call["geometry"].n_angles == call["shape"][0]


def test_binning_scales_the_pixel_size_and_axis_shift_together(config):
    """Binning must not silently move the rotation axis."""
    config = _recon_config(config, binning=2, axis_shift_px=8)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    run_reconstruction(config)

    geometry = StubBackend.calls[0]["geometry"]
    assert geometry.pixel_size_m == pytest.approx(2e-6)     # 1e-6 * 2
    assert geometry.axis_shift_px == pytest.approx(4)       # 8 / 2
    # The physical offset is unchanged.
    assert geometry.rotation_axis_offset_m == pytest.approx(8 * 1e-6)


def test_binning_shrinks_the_projections(config):
    config = _recon_config(config, binning=2)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    run_reconstruction(config)
    assert StubBackend.calls[0]["shape"][1:] == (FRAME[0] // 2, FRAME[1] // 2)


def test_chunking_splits_the_rows(config):
    config = _recon_config(config, chunk_rows=2)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    report = run_reconstruction(config)
    assert len(StubBackend.calls) == FRAME[0] // 2
    assert report.succeeded == FRAME[0]


def test_row_range_limits_what_is_reconstructed(config):
    config = _recon_config(config, rows=(1, 4))
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    run_reconstruction(config)
    assert StubBackend.calls[0]["shape"][1] == 3


def test_projection_subset_gives_sparser_angles(config):
    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    run_reconstruction(config, indices=[0, 2, 4, 6])
    assert StubBackend.calls[0]["geometry"].n_angles == 4


def test_reconstruction_without_projections_says_so(config):
    config = _recon_config(config)
    with pytest.raises(FileNotFoundError, match="Run the earlier stages first"):
        run_reconstruction(config)


def test_reconstruction_needs_at_least_two_projections(config):
    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    with pytest.raises(ValueError, match="at least 2"):
        run_reconstruction(config, indices=[0])


def test_reconstruction_disabled_is_an_explicit_error(config):
    with pytest.raises(ValueError, match="recon.enabled is false"):
        run_reconstruction(config)


def test_load_projection_stack_shape(config):
    layout = _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    stack = load_projection_stack(layout, "Int_q", [0, 1, 2])
    assert stack.shape == (3,) + FRAME
    assert stack.dtype == np.float32


# --------------------------------------------------------------------------- #
# the centre-shift sweep
# --------------------------------------------------------------------------- #

def test_sweep_writes_one_preview_per_candidate(config):
    from mobato.pipeline import load_previews, run_sweep
    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    results = run_sweep(config, "axis_shift", [-4, 0, 4], rows=(2, 4), binning=1)
    assert [r.value for r in results] == [-4.0, 0.0, 4.0]
    assert all(r.ok for r in results)
    assert len(load_previews(results)) == 3


def test_a_sweep_reads_each_projection_once(config, monkeypatch):
    """The candidates differ only in the axis shift, so the stack is read
    once and reused, also by a later sweep given the same cache."""
    import mobato.pipeline.reconstruct as reconstruct
    from mobato.pipeline import run_sweep
    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    reads = []
    real = reconstruct.read_tiff_rows
    monkeypatch.setattr(reconstruct, "read_tiff_rows",
                        lambda path, rows=None: reads.append(path) or real(path, rows))
    cache = {}
    run_sweep(config, "axis_shift", [-4, 0, 4], rows=(2, 4), binning=1,
              stack_cache=cache)
    first = len(reads)
    run_sweep(config, "axis_shift", [-1, 1], rows=(2, 4), binning=1,
              stack_cache=cache)
    assert first == len(set(reads)) > 0
    assert len(reads) == first
    assert [c["geometry"].axis_shift_px for c in StubBackend.calls] == [-4, 0, 4, -1, 1]


def test_each_candidate_reconstructs_at_its_own_axis_shift(config):
    """Each candidate is reconstructed with its own axis shift."""
    from mobato.pipeline import run_sweep
    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    run_sweep(config, "axis_shift", [-4, 8], rows=(2, 4), binning=1)
    shifts = [call["geometry"].axis_shift_px for call in StubBackend.calls]
    assert shifts == [-4.0, 8.0]


def test_candidates_do_not_overwrite_each_other(config):
    from mobato.pipeline import run_sweep
    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    results = run_sweep(config, "axis_shift", [-4, 4], rows=(2, 4), binning=1)
    assert results[0].directory != results[1].directory
    assert results[0].preview != results[1].preview
    assert all(r.preview is not None and r.preview.is_file() for r in results)


def test_sweep_directories_are_named_by_the_real_value(config):
    from mobato.pipeline import run_sweep
    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    results = run_sweep(config, "axis_shift", [-6.5], rows=(2, 4), binning=1)
    assert results[0].directory.parent.name == "-6.50"


def test_a_failing_candidate_does_not_abandon_the_sweep(config, monkeypatch):
    from mobato.pipeline import run_sweep

    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    calls = {"n": 0}
    original = StubBackend.__call__

    def flaky(self, projections, geometry, **params):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("projector blew up")
        return original(self, projections, geometry, **params)

    monkeypatch.setattr(StubBackend, "__call__", flaky)
    results = run_sweep(config, "axis_shift", [0, 1, 2], rows=(2, 4), binning=1)
    assert [r.ok for r in results] == [True, False, True]
    assert "projector blew up" in results[1].error


def test_sweep_rejects_an_unknown_parameter(config):
    from mobato.pipeline import run_sweep
    with pytest.raises(ValueError, match="cannot sweep"):
        run_sweep(_recon_config(config), "nonsense", [1, 2])


def test_sweep_needs_at_least_one_value(config):
    from mobato.pipeline import run_sweep
    with pytest.raises(ValueError, match="at least one value"):
        run_sweep(_recon_config(config), "axis_shift", [])


def test_sweep_binning_shrinks_the_previews(config):
    from mobato.pipeline import run_sweep
    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    run_sweep(config, "axis_shift", [0], binning=2)
    assert StubBackend.calls[0]["shape"][1:] == (FRAME[0] // 2, FRAME[1] // 2)


# --------------------------------------------------------------------------- #
# where sweep previews end up
# --------------------------------------------------------------------------- #

def test_previews_are_collected_into_one_directory(config):
    """A directory per candidate is a nuisance to open. One directory of
    images named by the value they came from is what gets looked at."""
    from mobato.pipeline.sweep import preview_dir, run_sweep

    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    results = run_sweep(config, "axis_shift", [-2.0, 0.0, 2.0],
                        rows=(1, 3), binning=1)

    assert all(r.ok for r in results), [r.error for r in results]
    directory = preview_dir(config, "axis_shift")
    names = {p.name for p in directory.glob("*.tif")}
    assert names == {"axis_shift_-0002.00.tif", "axis_shift_+0000.00.tif",
                     "axis_shift_+0002.00.tif"}


def test_preview_names_carry_the_value_at_a_fixed_width(config):
    """Named by what produced them rather than by an index. They do *not*
    sort numerically - '+' precedes '-' in ASCII - which is worth knowing
    before reading a file listing as an ordering."""
    from mobato.pipeline.sweep import preview_path

    names = [preview_path(config, "axis_shift", v).name
             for v in (-10.0, -2.5, 0.0, 2.5, 10.0)]
    assert names == ["axis_shift_-0010.00.tif", "axis_shift_-0002.50.tif",
                     "axis_shift_+0000.00.tif", "axis_shift_+0002.50.tif",
                     "axis_shift_+0010.00.tif"]
    assert len({len(name) for name in names}) == 1


def test_the_candidate_directories_are_cleared(config):
    from mobato.pipeline.sweep import run_sweep

    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    results = run_sweep(config, "axis_shift", [0.0], rows=(1, 3), binning=1)
    assert not results[0].directory.exists()


def test_keeping_the_slices_keeps_them(config):
    from mobato.pipeline.sweep import run_sweep

    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    results = run_sweep(config, "axis_shift", [0.0], rows=(1, 3), binning=1,
                        keep_slices=True)
    assert results[0].directory.is_dir()
    assert sorted(results[0].directory.glob("reco_*.tif"))


def test_previews_are_what_load_previews_reads(config):
    from mobato.pipeline.sweep import load_previews, run_sweep

    config = _recon_config(config)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    results = run_sweep(config, "axis_shift", [-2.0, 2.0], rows=(1, 3), binning=1)
    previews = load_previews(results)

    assert sorted(previews) == [-2.0, 2.0]
    assert all(image.ndim == 2 for image in previews.values())


def test_a_sweep_stops_when_every_candidate_fails_alike(config, monkeypatch):
    """A missing projector fails every candidate identically. Reconstructing
    a dozen more to confirm it is thirteen identical warnings and no answer."""
    import pytest

    from mobato.pipeline import sweep

    attempts = []

    def always_fails(config, value, subdir, *, rows, binning, indices, stack_cache):
        attempts.append(value)
        raise ImportError("This plugin requires the additional package TIGRE")

    monkeypatch.setattr(sweep, "_sweep_axis_shift", always_fails)

    with pytest.raises(RuntimeError, match="every candidate is failing"):
        sweep.run_sweep(_recon_config(config), "axis_shift",
                        [-30.0, -25.0, -20.0, -15.0, -10.0])

    assert len(attempts) == 2, "should stop after the second identical failure"


def test_a_single_bad_candidate_does_not_stop_the_sweep(config, monkeypatch):
    from mobato.pipeline import sweep

    def fails_once(config, value, subdir, *, rows, binning, indices, stack_cache):
        if value == -25.0:
            raise ValueError("just this one")

    monkeypatch.setattr(sweep, "_sweep_axis_shift", fails_once)
    results = sweep.run_sweep(_recon_config(config), "axis_shift",
                              [-30.0, -25.0, -20.0])

    assert [r.ok for r in results] == [True, False, True]


def test_the_electron_density_factor_matches_the_old_scripts():
    """desy-processing used wavevector / (2 pi) / r_e / 1e27."""
    import scipy.constants as constants

    from mobato.pipeline.reconstruct import electron_density_factor

    for energy in (20000.0, 30000.0):
        k = 2 * np.pi * energy / (
            constants.physical_constants["Planck constant in eV s"][0] * constants.c)
        r_e = constants.physical_constants["classical electron radius"][0]
        assert electron_density_factor(energy) == pytest.approx(
            k / (2 * np.pi) / r_e / 1e27, rel=1e-7)
    assert electron_density_factor(20000.0) == pytest.approx(5.7244e-3, rel=1e-4)


def test_phase_is_written_as_electron_density_unless_switched_off(config, tmp_path):
    """FlatBackend returns ones, so the slice holds the factor itself."""
    from mobato.io.writers import read_tiff
    from mobato.pipeline.reconstruct import electron_density_factor

    recon_base.register(FlatBackend)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))

    run_reconstruction(_recon_config(config, backend="flat_stub"), subdir="rho")
    run_reconstruction(_recon_config(config, backend="flat_stub",
                                     electron_density=False), subdir="native")
    root = _layout(config)
    rho = read_tiff(root.path("reco", 0).parents[2] / "rho" / "reco" / "reco_0000.tif")
    native = read_tiff(root.path("reco", 0).parents[2] / "native" / "reco" / "reco_0000.tif")
    assert np.allclose(native, 1.0)
    assert np.allclose(rho, electron_density_factor(30000.0))


def test_several_binnings_go_to_their_own_directories(config, tmp_path):
    """`mobato run --binning 2,4` reconstructs each binning into reco_bN/,
    beside and without touching reco/."""
    from mobato.cli.__main__ import main
    from mobato.config import save_config
    from mobato.io.writers import read_tiff

    recon_base.register(FlatBackend)
    config = _recon_config(config, backend="flat_stub", binning=1)
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    path = save_config(config, tmp_path / "run.yaml")

    assert main(["run", str(path), "--stage", "reconstruct", "--binning", "2,4"]) == 0
    layout = _layout(config)
    for factor in (2, 4):
        written = read_tiff(layout.path(f"reco_b{factor}", 0))
        assert written.shape == (FRAME[1] // factor, FRAME[1] // factor)
    assert not layout.channel_dir("reco").exists() or not any(
        layout.channel_dir("reco").iterdir())


def test_binning_is_refused_for_other_stages(config, tmp_path):
    from mobato.cli.__main__ import main
    from mobato.config import save_config

    path = save_config(_recon_config(config), tmp_path / "run.yaml")
    assert main(["run", str(path), "--stage", "integrate", "--binning", "2"]) == 2


# --------------------------------------------------------------------------- #
# integration of a stitched scan
# --------------------------------------------------------------------------- #

def _double(config, side="right"):
    from mobato.config import BackgroundAreas
    return config.replace(
        post=PostConfig(integration="fourier"),
        prep=config.prep.replace(background=BackgroundAreas(
            fov_mode="double", free_side="left", y=(0, FRAME[0]), left_x=(0, 4))),
        stitch=StitchConfig(enabled=True, offset_px=4, channels=("dx", "dy"),
                            axis_side=side))


def test_a_stitched_scan_integrates_its_stitched_projections(config):
    from mobato.io.writers import read_tiff
    from mobato.pipeline.integrate import run_integration

    config = _double(config)
    rng = np.random.default_rng(0)
    _write_channel(config, "dx", lambda i: rng.normal(size=FRAME))
    _write_channel(config, "dy", lambda i: rng.normal(size=FRAME))
    run_stitching(config)
    report = run_integration(config)

    layout = _layout(config)
    # One per opposing pair: the first half-turn, 4 of the 8 projections.
    assert report.attempted == N_PROJECTIONS // 2
    assert [layout.path("Int_q", i).exists() for i in range(N_PROJECTIONS)] == \
        [True] * 4 + [False] * 4
    assert read_tiff(layout.path("Int_q", 0)).shape == (FRAME[0], FRAME[1] + 4)


def test_the_stitched_background_is_at_both_outer_edges(config):
    from mobato.pipeline.integrate import stitched_mask

    for side in ("right", "left"):
        mask = stitched_mask(_double(config, side), FRAME)
        assert mask.shape == (FRAME[0], FRAME[1] + 4)
        columns = np.flatnonzero(mask.all(axis=0)).tolist()
        if side == "right":
            # The free strip of each half, at the outer edge it lands on.
            assert columns == [0, 1, 2, 3, 20, 21, 22, 23]
        assert not mask[:, 6:18].any()


def test_the_gui_counts_the_stitched_projections(config):
    from mobato.gui import workflow
    from mobato.gui.workflow import ScanFacts, ScanGeometry, assess

    config = _double(config)
    angles = tuple(np.linspace(0, 360, 5000, endpoint=False))
    facts = ScanFacts(name=SCAN, loader="desy_dpc", beamtime=config.output.root,
                      config_path=workflow.config_path(config.output.root, SCAN),
                      config=config, geometry=ScanGeometry(5000, 16, FRAME, angles=angles),
                      counts={"dx_stitched": 2500, "Int_q": 1200},
                      eigenflat_groups=16)
    a = assess(facts)
    assert (a.step("stitch").present, a.step("stitch").expected) == (2500, 2500)
    assert a.step("stitch").state == "done"
    assert a.step("integrate").expected == 2500


# --------------------------------------------------------------------------- #
# reading in row blocks
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("binning,rows", [(1, None), (2, None), (2, (1, 6)),
                                          (3, (None, 5))])
def test_row_blocks_read_the_same_rows_as_reading_everything(config, binning, rows):
    from mobato.pipeline.reconstruct import row_blocks
    rng = np.random.default_rng(1)
    layout = _write_channel(config, "Int_q", lambda i: rng.normal(size=FRAME))
    indices = list(range(N_PROJECTIONS))
    whole = load_projection_stack(layout, "Int_q", indices, binning, rows)
    for chunk in (1, 2):
        blocks = row_blocks(FRAME[0], rows, binning, N_PROJECTIONS, FRAME[1], chunk)
        assert all((stop - start) % binning == 0 for start, stop in blocks)
        parts = [load_projection_stack(layout, "Int_q", indices, binning, block)
                 for block in blocks]
        assert np.array_equal(np.concatenate(parts, axis=1), whole)


def test_blocks_fit_the_memory_budget():
    from mobato.pipeline.reconstruct import row_blocks
    # A large stitched scan: 2499 projections of 1651 x 9424.
    blocks = row_blocks(1651, None, 1, 2499, 9424, None)
    per_row = 4 * (2499 * 9424 + 9424 ** 2)
    assert max(stop - start for start, stop in blocks) * per_row <= 32e9
    assert blocks[0][0] == 0 and blocks[-1][1] == 1651
    assert len(row_blocks(1651, None, 1, 2499, 9424, 500)) == 4


def test_a_reconstruction_in_blocks_writes_every_slice_once(config, caplog):
    import logging
    config = _recon_config(config)
    config = config.replace(recon=config.recon.replace(chunk_rows=2))
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    with caplog.at_level(logging.INFO, logger="mobato.pipeline.reconstruct"):
        report = run_reconstruction(config)
    assert report.succeeded == FRAME[0]
    assert len(StubBackend.calls) == FRAME[0] // 2
    reco = _layout(config).channel_dir("reco")
    assert len(list(reco.glob("*.tif"))) == FRAME[0]
    assert "block 3 of 3 written (6 slices by this task)" in caplog.text


def test_a_second_run_redoes_only_the_blocks_with_a_slice_missing(config):
    config = _recon_config(config)
    config = config.replace(recon=config.recon.replace(chunk_rows=2),
                            execution=config.execution.replace(use_task_db=True))
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    assert run_reconstruction(config).succeeded == FRAME[0]
    reco = _layout(config).channel_dir("reco")
    sorted(reco.glob("*.tif"))[3].unlink()          # in the second block
    StubBackend.calls = []
    assert run_reconstruction(config).succeeded == 2
    assert len(StubBackend.calls) == 1
    assert len(list(reco.glob("*.tif"))) == FRAME[0]
    StubBackend.calls = []
    assert run_reconstruction(config).succeeded == 0
    assert StubBackend.calls == []


def test_array_tasks_share_the_blocks_without_overlap(config):
    from concurrent.futures import ThreadPoolExecutor
    config = _recon_config(config)
    config = config.replace(recon=config.recon.replace(chunk_rows=1),
                            execution=config.execution.replace(use_task_db=True))
    _write_channel(config, "Int_q", lambda i: np.full(FRAME, float(i)))
    with ThreadPoolExecutor(3) as pool:
        reports = list(pool.map(lambda _: run_reconstruction(config), range(3)))
    assert sum(r.succeeded for r in reports) == FRAME[0]
    assert len(StubBackend.calls) == FRAME[0]


# --------------------------------------------------------------------------- #
# attenuation and dark field
# --------------------------------------------------------------------------- #

class MeanBackend(recon_base.ReconBackendBase):
    """Each slice filled with the mean of the projections handed over."""

    name = "mean_stub"

    def __call__(self, projections, geometry, **params):
        self.check_inputs(projections, geometry)
        n_rows, n_cols = projections.shape[1], projections.shape[2]
        return np.full((n_rows, n_cols, n_cols), projections.mean(),
                       dtype=np.float32)


def test_the_attenuation_is_reconstructed_from_minus_ln_t(config):
    from mobato.io import read_tiff
    recon_base.register(MeanBackend)
    config = _recon_config(config, backend="mean_stub")
    _write_channel(config, "T", lambda i: np.full(FRAME, 0.5))

    report = run_reconstruction(config, signal="attenuation")

    assert report.succeeded == FRAME[0]
    layout = _layout(config)
    # In 1/cm.
    assert np.allclose(read_tiff(layout.path("reco_T", 0)), np.log(2) / 100)
    # The phase's volume is left alone, and not scaled to electron density.
    assert not layout.channel_dir("reco").is_dir()


def test_the_dark_field_follows_the_retrieval(config):
    from mobato.config import RetrievalConfig
    from mobato.pipeline.reconstruct import signal_source, volume_quantity
    assert signal_source(config, "darkfield") == ("df", True)
    mist = config.replace(retrieval=RetrievalConfig(backend="mist_devolving"))
    assert signal_source(mist, "darkfield") == ("df_pos", False)
    assert volume_quantity(mist, "darkfield") == ("Dark field", "a.u.")
    stitched = config.replace(stitch=StitchConfig(enabled=True, offset_px=4))
    assert signal_source(stitched, "attenuation") == ("T_stitched", True)
    assert signal_source(stitched, "phase") == ("Int_q", False)
    assert volume_quantity(_recon_config(config), "phase") == ("Electron density", "1/nm³")
    assert volume_quantity(config, "attenuation") == ("Linear attenuation coefficient", "1/cm")


def test_a_stitched_attenuation_says_to_stitch_t_first(config):
    config = _recon_config(config).replace(
        stitch=StitchConfig(enabled=True, offset_px=4))
    _write_channel(config, "T", lambda i: np.full(FRAME, 0.5))
    with pytest.raises(FileNotFoundError, match="--stage stitch --channel T"):
        run_reconstruction(config, signal="attenuation")


def test_stitching_one_channel_is_a_stage_of_its_own(config):
    config = config.replace(
        stitch=StitchConfig(enabled=True, offset_px=4, channels=("dx", "dy")))
    _write_channel(config, "T", lambda i: np.full(FRAME, 0.5))
    report = run_stitching(config, channels=("T",))
    assert report.stage == "stitch-T" and report.failed == []
    layout = _layout(config)
    assert layout.path("T_stitched", 0).exists()
    assert not layout.channel_dir("dx_stitched").is_dir()


def test_the_jm_ring_filter_takes_out_a_stationary_stripe():
    from mobato.recon.rings import jm_ring_filter
    rng = np.random.default_rng(1)
    clean = 0.6 + 0.02 * rng.random((40, 16, 64))
    stripe = np.ones(64)
    stripe[20] = 1.02
    filtered = jm_ring_filter(clean * stripe, intensities=True)
    assert abs(filtered[:, :, 20].mean() / filtered[:, :, 19].mean() - 1) < 0.005
    # A step larger than 3 % is the sample's, and stays.
    strong = np.ones(64)
    strong[20] = 1.2
    kept = jm_ring_filter(clean * strong, intensities=True)
    assert kept[:, :, 20].mean() / kept[:, :, 19].mean() > 1.15
    # Line integrals: the same as an offset, up to 3 % of their range. The
    # sample changes little from pixel to pixel, as a mean over all angles
    # does.
    sample = np.linspace(0, 1, 512)[None, None, :] * np.ones((20, 16, 1))
    phase = sample + rng.normal(0, 0.002, sample.shape)
    phase[:, :, 300] += 0.02
    filtered = jm_ring_filter(phase, intensities=False)
    assert abs((filtered - sample)[:, :, 300].mean()) < 0.004


def test_the_jm_ring_filter_runs_before_the_logarithm(config):
    from mobato.io import read_tiff
    recon_base.register(MeanBackend)
    config = _recon_config(config, backend="mean_stub", ring_filter_jm=True)
    _write_channel(config, "T", lambda i: np.full(FRAME, 0.5))
    run_reconstruction(config, signal="attenuation")
    assert np.allclose(read_tiff(_layout(config).path("reco_T", 0)),
                       np.log(2) / 100, rtol=1e-4)


def test_the_paganin_stage_filters_another_runs_step_mean_transmission(config):
    from mobato.config import PaganinConfig
    from mobato.io import read_tiff
    from mobato.pipeline.paganin import run_paganin
    config = config.replace(geometry=GeometryConfig(
        pixel_size_m=1e-6, energy_ev=20000.0, propagation_distance_m=0.4))
    _write_channel(config, "attenuation", lambda i: np.full(FRAME, 0.5))
    filtered = config.replace(
        retrieval=config.retrieval.replace(subdir="tie_db250"),
        paganin=PaganinConfig(enabled=True, source=config.results_subdir,
                              delta_beta=250.0, normalise=False))
    report = run_paganin(filtered)
    assert report.succeeded == N_PROJECTIONS and report.failed == []
    out = Layout(root=config.output.root, scan=SCAN, subdir="tie_db250")
    assert np.allclose(read_tiff(out.path("T", 0)), 0.5, atol=1e-4)
    # Its own run, not the source's.
    assert not _layout(config).channel_dir("T").exists()
    assert run_paganin(filtered).skipped == N_PROJECTIONS


def test_a_paganin_sweep_writes_a_slice_per_delta_beta(config):
    from mobato.pipeline.paganin import read_scores, run_paganin_sweep, sweep_dir
    config = _recon_config(config).replace(geometry=GeometryConfig(
        pixel_size_m=1e-6, energy_ev=20000.0, propagation_distance_m=0.4))
    _write_channel(config, "attenuation", lambda i: np.full(FRAME, 0.5))
    results = run_paganin_sweep(config, [50, 500], row=0, binning=1)
    assert [r["delta_beta"] for r in results] == [50.0, 500.0]
    scores = read_scores(sweep_dir(config, 0))
    assert set(scores) == {50.0, 500.0}
    assert (sweep_dir(config, 0) / scores[50.0]["preview"]).is_file()
