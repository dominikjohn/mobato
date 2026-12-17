"""The eigenflat cache, the streaming preparer, and the prepare stage.

* flats are read one group at a time;
* streaming produces the same bases as reading all groups at once;
* a cached group is read rather than recomputed.
"""

from __future__ import annotations

import numpy as np
import pytest

from mobato.config import (
    BackgroundAreas,
    ExecutionConfig,
    OutputConfig,
    PrepConfig,
    RunConfig,
    ScanConfig,
)
from mobato.loaders import ScanLoaderBase, ScanMetadata
from mobato.loaders import registry as loader_registry
from mobato.prep import Preparer, eigenflats_per_step
from mobato.prep.cache import EigenflatCache, basis_key, cache_for
from mobato.pipeline.prepare import run_preparation

SCAN = "fake_prep_scan"
FRAME = (12, 16)
N_GROUPS = 4
N_FLATS = 8


def _flats(group: int) -> np.ndarray:
    """Flats for one group, with a drift halfway so the split has something
    to find, and a group-dependent pattern so bases cannot be confused."""
    rng = np.random.default_rng(group)
    base = np.linspace(100, 120, FRAME[0] * FRAME[1]).reshape(FRAME)
    mode = np.sin(np.linspace(0, 2 + group, FRAME[0] * FRAME[1])).reshape(FRAME)
    frames = []
    for i in range(N_FLATS):
        drift = 0.0 if i < N_FLATS // 2 else 3.0
        frames.append(base + drift + rng.normal(0, 1) * mode)
    return np.stack(frames).astype(np.float32)


class FakeLoader(ScanLoaderBase):
    """A loader that records how its flats were asked for."""

    name = "fake_prep_loader"
    #: Class-level so the record survives being handed to the preparer.
    flat_reads: list = []

    def __init__(self, path, scan, **options):
        self.path, self.scan = path, scan

    @property
    def n_projections(self):
        return 4

    @property
    def n_steps(self):
        return N_GROUPS

    @property
    def frame_shape(self):
        return FRAME

    @property
    def n_flats(self):
        return N_FLATS

    def metadata(self):
        return ScanMetadata(energy_ev=30000.0, pixel_size_m=1e-6,
                            propagation_distance_m=0.5)

    def read_projection(self, index, steps=None):
        return np.stack([_flats(g)[0] for g in range(N_GROUPS)])

    def read_flats(self, step=None):
        FakeLoader.flat_reads.append(step)
        if step is not None:
            return _flats(step)
        return np.stack([_flats(g) for g in range(N_GROUPS)])

    def read_darks(self):
        return np.zeros((2,) + FRAME, dtype=np.float32)


@pytest.fixture(autouse=True)
def register_loader():
    loader_registry.register(FakeLoader)
    FakeLoader.flat_reads = []
    yield
    FakeLoader.flat_reads = []


@pytest.fixture
def prep() -> PrepConfig:
    return PrepConfig(
        n_components=2,
        background=BackgroundAreas(fov_mode="single", y=(2, -2),
                                   left_x=(0, 3), right_x=(-3, None)),
    )


@pytest.fixture
def config(tmp_path, prep) -> RunConfig:
    return RunConfig(
        scan=ScanConfig(loader="fake_prep_loader", name=SCAN, path=tmp_path / "raw"),
        prep=prep,
        output=OutputConfig(root=tmp_path),
        execution=ExecutionConfig(executor="serial", retries=0, use_task_db=False),
    )


# --------------------------------------------------------------------------- #
# the cache itself
# --------------------------------------------------------------------------- #

def test_a_basis_survives_a_round_trip(tmp_path, prep):
    cache = EigenflatCache(directory=tmp_path / "ef")
    loader = FakeLoader(tmp_path, SCAN)
    dark = np.zeros(FRAME, dtype=np.float32)
    basis = Preparer.decompose_group(loader, prep, dark, 0)

    cache.write(0, basis)
    restored = cache.read(0)

    assert np.array_equal(np.asarray(restored.components), basis.components)
    assert np.array_equal(restored.mean, basis.mean)
    assert np.array_equal(restored.eigenvalues, basis.eigenvalues)
    assert restored.split == basis.split
    assert restored.n_components == basis.n_components


def test_a_group_is_absent_until_its_marker_is_written(tmp_path, prep):
    """The marker is written last, so a task killed mid-write leaves a group
    that reads as absent rather than as a truncated component stack."""
    cache = EigenflatCache(directory=tmp_path / "ef")
    loader = FakeLoader(tmp_path, SCAN)
    basis = Preparer.decompose_group(loader, prep, np.zeros(FRAME), 0)

    assert not cache.has(0)
    cache.write(0, basis)
    assert cache.has(0)

    cache.marker_path(0).unlink()
    assert not cache.has(0)
    assert cache.missing(range(N_GROUPS)) == [0, 1, 2, 3]


def test_the_key_tracks_what_changes_the_numbers(prep):
    common = dict(frame_shape=FRAME, n_flats=N_FLATS, n_groups=N_GROUPS)
    base = basis_key(prep, **common)

    assert basis_key(prep.replace(n_components=3), **common) != base
    assert basis_key(prep.replace(split_flats=False), **common) != base
    assert basis_key(prep, **{**common, "frame_shape": (10, 10)}) != base
    assert basis_key(prep, **{**common, "n_flats": 9}) != base
    # Same settings, same key - otherwise nothing would ever be reused.
    assert basis_key(prep, **common) == base


def test_the_key_ignores_what_does_not(config):
    """A second backend over one scan decomposes the flats identically, so it
    must land on the same cache rather than rebuild an identical basis."""
    loader = FakeLoader(config.scan.path, SCAN)
    umpa = cache_for(config, loader)
    mist = cache_for(
        config.replace(retrieval=config.retrieval.replace(backend="mist_evolving")),
        loader)
    assert umpa.directory == mist.directory


def test_caching_can_be_switched_off(config):
    loader = FakeLoader(config.scan.path, SCAN)
    assert cache_for(config.replace(
        prep=config.prep.replace(cache_eigenflats=False)), loader) is None
    assert cache_for(config.replace(
        prep=config.prep.replace(use_eigenflats=False)), loader) is None


# --------------------------------------------------------------------------- #
# the preparer streams
# --------------------------------------------------------------------------- #

def test_the_flats_are_read_one_group_at_a_time(config):
    """The preparer never reads all flat groups in one call."""
    Preparer.build(FakeLoader(config.scan.path, SCAN), config.prep)

    assert None not in FakeLoader.flat_reads
    assert sorted(FakeLoader.flat_reads) == list(range(N_GROUPS))


def test_streaming_gives_the_same_bases_as_reading_everything(config):
    """The numerics pin: streaming changes the memory use, not the maths."""
    config = config.replace(prep=config.prep.replace(flat_bad_pixel_threshold=0.0))
    loader = FakeLoader(config.scan.path, SCAN)
    streamed = Preparer.build(loader, config.prep).bases

    dark = np.zeros(FRAME, dtype=np.float32)
    everything = np.stack([_flats(g) for g in range(N_GROUPS)]) - dark
    reference = eigenflats_per_step(everything, n_components=config.prep.n_components,
                                    split=True, middle=None)

    assert len(streamed) == len(reference)
    for got, want in zip(streamed, reference):
        assert np.allclose(np.asarray(got.components), want.components)
        assert np.allclose(got.mean, want.mean)
        assert np.allclose(got.eigenvalues, want.eigenvalues)


def test_mean_flats_stream_too(config):
    config = config.replace(prep=config.prep.replace(use_eigenflats=False))
    preparer = Preparer.build(FakeLoader(config.scan.path, SCAN), config.prep)

    assert None not in FakeLoader.flat_reads
    assert preparer.mean_flats.shape == (N_GROUPS,) + FRAME


# --------------------------------------------------------------------------- #
# the preparer uses the cache
# --------------------------------------------------------------------------- #

def test_a_cached_group_is_read_rather_than_recomputed(config, tmp_path):
    cache = EigenflatCache(directory=tmp_path / "ef")
    loader = FakeLoader(config.scan.path, SCAN)

    first = Preparer.build(loader, config.prep, cache=cache)
    assert sorted(FakeLoader.flat_reads) == list(range(N_GROUPS))

    FakeLoader.flat_reads = []
    second = Preparer.build(loader, config.prep, cache=cache)

    # Not one flat was read the second time.
    assert FakeLoader.flat_reads == []
    for got, want in zip(second.bases, first.bases):
        assert np.array_equal(np.asarray(got.components), np.asarray(want.components))


def test_a_partial_cache_builds_only_what_is_missing(config, tmp_path):
    cache = EigenflatCache(directory=tmp_path / "ef")
    loader = FakeLoader(config.scan.path, SCAN)
    dark = np.zeros(FRAME, dtype=np.float32)
    for group in (0, 2):
        cache.write(group, Preparer.decompose_group(loader, config.prep, dark, group))

    FakeLoader.flat_reads = []
    Preparer.build(loader, config.prep, cache=cache)
    assert sorted(FakeLoader.flat_reads) == [1, 3]


# --------------------------------------------------------------------------- #
# the stage
# --------------------------------------------------------------------------- #

def test_the_stage_fills_the_cache(config):
    report = run_preparation(config)

    assert report.stage == "prepare"
    assert report.succeeded == N_GROUPS
    assert report.ok

    cache = cache_for(config, FakeLoader(config.scan.path, SCAN))
    assert cache.missing(range(N_GROUPS)) == []


def test_the_stage_is_resumable(config):
    run_preparation(config)
    FakeLoader.flat_reads = []

    report = run_preparation(config)
    assert report.skipped == N_GROUPS
    assert report.succeeded == 0
    assert FakeLoader.flat_reads == []


def test_the_stage_can_do_one_group(config):
    """One group is what one array task does, and what you check first."""
    report = run_preparation(config, indices=[1])
    assert report.succeeded == 1

    cache = cache_for(config, FakeLoader(config.scan.path, SCAN))
    assert cache.has(1)
    assert not cache.has(0)


def test_retrieval_then_reads_what_the_stage_wrote(config):
    run_preparation(config)
    FakeLoader.flat_reads = []

    loader = FakeLoader(config.scan.path, SCAN)
    preparer = Preparer.build(loader, config.prep,
                              cache=cache_for(config, loader))
    assert FakeLoader.flat_reads == []
    assert len(preparer.bases) == N_GROUPS


def test_the_stage_refuses_when_there_is_nowhere_to_put_the_result(config):
    config = config.replace(prep=config.prep.replace(cache_eigenflats=False))
    with pytest.raises(ValueError, match="cache_eigenflats"):
        run_preparation(config)


def test_the_stage_refuses_when_there_are_no_eigenflats_to_build(config):
    config = config.replace(prep=config.prep.replace(use_eigenflats=False))
    with pytest.raises(ValueError, match="use_eigenflats"):
        run_preparation(config)


def test_a_changed_setting_does_not_inherit_the_old_bases(config):
    """The trap the key exists to avoid: output that looks complete to a run
    that would have produced something different."""
    run_preparation(config)

    changed = config.replace(prep=config.prep.replace(n_components=3))
    cache = cache_for(changed, FakeLoader(config.scan.path, SCAN))
    assert cache.missing(range(N_GROUPS)) == list(range(N_GROUPS))


# --------------------------------------------------------------------------- #
# dividing the work
# --------------------------------------------------------------------------- #

def test_groups_are_claimed_a_few_at_a_time(config, tmp_path):
    """One array task must not claim every group, or the rest idle.

    `claim_many` hands over everything it is offered, so the claim size is
    what actually divides the work between nodes.
    """
    from mobato.execution.taskdb import TaskDatabase
    from mobato.pipeline.retrieve import _batches

    database = TaskDatabase(tmp_path / "tasks.db", range(N_GROUPS))
    batches = []
    for batch in _batches(config, database, list(range(N_GROUPS))):
        batches.append(batch)
        for group in batch:
            database.complete(group)

    assert [len(batch) for batch in batches] == [1] * N_GROUPS
    assert sorted(group for batch in batches for group in batch) == list(range(N_GROUPS))


def test_a_second_process_gets_what_the_first_left(config, tmp_path):
    from mobato.execution.taskdb import TaskDatabase
    from mobato.pipeline.retrieve import _batches

    database = TaskDatabase(tmp_path / "tasks.db", range(N_GROUPS))
    first = next(iter(_batches(config, database, list(range(N_GROUPS)))))
    database.complete(first[0])

    second = next(iter(_batches(config, database, list(range(N_GROUPS)))))
    assert second != first


def test_alone_the_whole_list_goes_at_once(config):
    """No database means nobody to divide with, so the executor gets it all."""
    from mobato.pipeline.retrieve import _batches
    assert list(_batches(config, None, [0, 1, 2])) == [[0, 1, 2]]


def test_the_stage_works_through_the_task_database(config):
    config = config.replace(execution=config.execution.replace(use_task_db=True))
    report = run_preparation(config)

    assert report.succeeded == N_GROUPS
    cache = cache_for(config, FakeLoader(config.scan.path, SCAN))
    assert cache.missing(range(N_GROUPS)) == []


def test_flat_groups_of_different_shapes_are_refused(config):
    """Reading groups separately means nothing stacks them, so nothing else
    would notice until the first projection failed to match."""
    class Ragged(FakeLoader):
        name = "ragged_prep_loader"

        def read_flats(self, step=None):
            frames = _flats(0 if step is None else step)
            return frames[:, :-1] if step == 1 else frames

    with pytest.raises(ValueError, match=r"flat group 1 .*cannot differ"):
        Preparer.build(Ragged(config.scan.path, SCAN), config.prep)


# --------------------------------------------------------------------------- #
# the cost of a projection
# --------------------------------------------------------------------------- #

def test_components_come_back_in_memory_not_mapped(tmp_path, prep):
    """Every projection contracts the whole component stack, so a mapped
    basis is re-read from disk once per projection - minutes of shared-
    filesystem traffic where resident memory costs one read per process."""
    cache = EigenflatCache(directory=tmp_path / "ef")
    loader = FakeLoader(tmp_path, SCAN)
    cache.write(0, Preparer.decompose_group(loader, prep, np.zeros(FRAME), 0))

    assert not isinstance(cache.read(0).components, np.memmap)
    mapped = EigenflatCache(directory=tmp_path / "ef", mmap=True)
    assert isinstance(mapped.read(0).components, np.memmap)


def test_the_design_matrices_are_built_once(config):
    from mobato.prep.matching import design_matrix

    preparer = Preparer.build(FakeLoader(config.scan.path, SCAN), config.prep)

    assert preparer.designs is not None
    assert len(preparer.designs) == N_GROUPS
    for basis, design in zip(preparer.bases, preparer.designs):
        assert np.array_equal(design, design_matrix(basis, preparer.mask))


def test_a_precomputed_design_gives_the_same_fit(config):
    """Hoisting it out of the loop must not change a single weight."""
    from mobato.prep.matching import design_matrix, match_flat

    preparer = Preparer.build(FakeLoader(config.scan.path, SCAN), config.prep)
    basis, mask = preparer.bases[0], preparer.mask
    frame = _flats(0)[0].astype(float)

    fresh = match_flat(frame, basis, mask)
    hoisted = match_flat(frame, basis, mask, design_matrix(basis, mask))

    assert np.array_equal(fresh.weights, hoisted.weights)
    assert np.array_equal(fresh.flat, hoisted.flat)
    assert fresh.residual == hoisted.residual


def test_reconstruct_needs_no_full_size_temporary(config):
    """einsum rather than broadcast-then-sum: same arithmetic, without
    allocating a second copy of the component stack per step per projection."""
    preparer = Preparer.build(FakeLoader(config.scan.path, SCAN), config.prep)
    basis = preparer.bases[0]
    weights = np.arange(1.0, basis.n_components + 1.0)

    expected = np.sum(weights[:, None, None] * basis.components, axis=0) + basis.mean
    assert np.allclose(basis.reconstruct(weights), expected)


def test_the_first_group_is_written_as_tiffs_to_look_at(config):
    """The mean flat as one image, the components as one stack."""
    import tifffile

    from mobato.prep.cache import cache_for

    loader = FakeLoader(config.scan.path, SCAN)
    cache = cache_for(config, loader)
    preparer = Preparer.build(loader, config.prep, cache=cache)

    mean_path, components_path = cache.preview_paths(0)
    basis = preparer.bases[0]
    assert np.allclose(tifffile.imread(mean_path), basis.mean)
    stack = tifffile.imread(components_path)
    assert stack.shape == np.asarray(basis.components).shape
    assert not cache.preview_paths(1)[0].exists()     # only the first group


def test_an_existing_cache_gets_its_preview_on_the_next_read(config):
    from mobato.prep.cache import cache_for

    loader = FakeLoader(config.scan.path, SCAN)
    cache = cache_for(config, loader)
    Preparer.build(loader, config.prep, cache=cache)
    for path in cache.preview_paths(0):
        path.unlink()
    Preparer.build(loader, config.prep, cache=cache)         # all from the cache
    assert cache.has_preview(0)
