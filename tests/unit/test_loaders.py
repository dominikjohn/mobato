"""The loader contract and how loaders are discovered."""

from __future__ import annotations

import numpy as np
import pytest

from mobato.config import GeometryConfig
from mobato.loaders import (
    LoaderNotFound,
    ScanLoader,
    ScanLoaderBase,
    ScanMetadata,
    clean_number,
)
from mobato.loaders import registry
# Imported before the first discover(), as other test files do: the built-in
# loaders must still come back after registry.clear().
import mobato.loaders.builtin  # noqa: F401,E402


@pytest.fixture(autouse=True)
def clean_registry():
    registry.clear()
    yield
    registry.clear()


class FakeLoader(ScanLoaderBase):
    """A minimal loader - roughly what a new beamline has to write."""

    name = "fake"

    def __init__(self, n_proj=5, n_steps=3, shape=(8, 6)):
        self._n_proj, self._n_steps, self._shape = n_proj, n_steps, shape

    @property
    def n_projections(self):
        return self._n_proj

    @property
    def n_steps(self):
        return self._n_steps

    @property
    def frame_shape(self):
        return self._shape

    def read_projection(self, index, steps=None):
        index = self.check_index(index)
        stack = np.full((self._n_steps,) + self._shape, float(index), dtype=np.float32)
        return stack if steps is None else stack[list(steps)]

    def read_flats(self, step=None):
        if step is None:
            return np.ones((self._n_steps, 4) + self._shape, dtype=np.float32)
        return np.ones((4,) + self._shape, dtype=np.float32)

    def read_darks(self):
        return self.zero_darks()


# --------------------------------------------------------------------------- #
# placeholder handling
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("value", ["set_manually", "", "  ", None, "unknown", "nan"])
def test_clean_number_rejects_placeholders(value):
    # The P05/P07 NeXus files write these in place of real numbers.
    assert clean_number(value) is None


@pytest.mark.parametrize("value", [0, 0.0, "0", float("nan"), float("inf")])
def test_clean_number_rejects_sentinels_and_non_finite(value):
    # A zero propagation distance yields a phase map of zeros rather than an
    # error, so it must not survive as data.
    assert clean_number(value) is None


@pytest.mark.parametrize("value,expected", [(20000, 20000.0), ("37500", 37500.0),
                                            (1.28e-6, 1.28e-6), (np.float32(5), 5.0)])
def test_clean_number_accepts_real_values(value, expected):
    assert clean_number(value) == pytest.approx(expected)


# --------------------------------------------------------------------------- #
# metadata
# --------------------------------------------------------------------------- #

def test_metadata_reports_what_is_missing():
    meta = ScanMetadata(energy_ev=20000.0)
    assert meta.missing() == ["pixel_size_m", "propagation_distance_m"]


def test_config_geometry_overrides_the_files():
    # Exactly why GeometryConfig exists: correcting a beamtime whose recorded
    # geometry is wrong.
    meta = ScanMetadata(energy_ev=20000.0, pixel_size_m=1e-6, source="nexus v1")
    merged = meta.overridden_by(GeometryConfig(energy_ev=37500.0))
    assert merged.energy_ev == 37500.0
    assert merged.pixel_size_m == 1e-6
    assert merged.source == "nexus v1"


def test_unset_config_geometry_leaves_metadata_alone():
    meta = ScanMetadata(energy_ev=20000.0)
    assert meta.overridden_by(GeometryConfig()) == meta


def test_metadata_describe_mentions_the_source():
    meta = ScanMetadata(energy_ev=20000.0, source="nexus v4")
    assert "nexus v4" in meta.describe() and "unset" in meta.describe()


# --------------------------------------------------------------------------- #
# the contract
# --------------------------------------------------------------------------- #

def test_fake_loader_satisfies_the_protocol():
    assert isinstance(FakeLoader(), ScanLoader)


def test_read_projection_shape():
    assert FakeLoader().read_projection(0).shape == (3, 8, 6)


def test_read_projection_step_subset():
    assert FakeLoader().read_projection(0, steps=[0, 2]).shape == (2, 8, 6)


def test_negative_index_works_like_python():
    loader = FakeLoader(n_proj=5)
    assert loader.read_projection(-1)[0, 0, 0] == 4


def test_out_of_range_index_is_reported_clearly():
    with pytest.raises(IndexError, match="out of range"):
        FakeLoader(n_proj=5).read_projection(5)


def test_flats_all_steps_versus_one():
    loader = FakeLoader()
    assert loader.read_flats().shape == (3, 4, 8, 6)
    assert loader.read_flats(step=0).shape == (4, 8, 6)


def test_zero_darks_for_detectors_without_them():
    # Photon-counting detectors have no dark current.
    darks = FakeLoader().read_darks()
    assert darks.shape == (1, 8, 6) and not darks.any()


def test_default_corrections_are_inert():
    corrections = FakeLoader().corrections(0)
    assert corrections.intensity_scale is None
    assert not corrections.flip_vertical and not corrections.flip_horizontal
    assert corrections.bad_steps == ()


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #

def test_register_and_create():
    registry.register(FakeLoader)
    assert "fake" in registry.available()
    assert isinstance(registry.create_loader("fake", n_proj=2), FakeLoader)


def test_register_with_explicit_name():
    registry.register(FakeLoader, name="other")
    assert registry.get_loader_class("other") is FakeLoader


def test_register_requires_a_name():
    class Nameless(ScanLoaderBase):
        pass
    with pytest.raises(ValueError, match="needs a 'name'"):
        registry.register(Nameless)


def test_unknown_loader_lists_what_is_available():
    registry.register(FakeLoader)
    with pytest.raises(LoaderNotFound, match="fake"):
        registry.get_loader_class("nope")


def test_unknown_loader_mentions_the_drop_in_path():
    with pytest.raises(LoaderNotFound, match="MOBATO_LOADER_PATH"):
        registry.get_loader_class("nope")


def test_drop_in_file_is_discovered(tmp_path):
    # The beamtime case: no pip install, just a .py next to the notebook.
    (tmp_path / "my_beamline.py").write_text(
        "from mobato.loaders import ScanLoaderBase, register\n"
        "@register\n"
        "class Mine(ScanLoaderBase):\n"
        "    name = 'my_beamline'\n"
    )
    assert registry.load_directory(tmp_path) == ["my_beamline"]
    assert registry.get_loader_class("my_beamline").name == "my_beamline"


def test_drop_in_path_env_is_scanned(tmp_path, monkeypatch):
    (tmp_path / "env_loader.py").write_text(
        "from mobato.loaders import ScanLoaderBase, register\n"
        "@register\n"
        "class Mine(ScanLoaderBase):\n"
        "    name = 'from_env'\n"
    )
    monkeypatch.setenv(registry.LOADER_PATH_ENV, str(tmp_path))
    assert "from_env" in registry.available()


def test_broken_drop_in_does_not_break_the_others(tmp_path, caplog):
    # A typo in one beamtime file must not take the whole registry down.
    (tmp_path / "broken.py").write_text("this is not python\n")
    (tmp_path / "good.py").write_text(
        "from mobato.loaders import ScanLoaderBase, register\n"
        "@register\n"
        "class Mine(ScanLoaderBase):\n"
        "    name = 'good'\n"
    )
    registered = registry.load_directory(tmp_path)
    assert registered == ["good"]
    assert "broken.py" in caplog.text


def test_underscore_files_are_skipped(tmp_path):
    (tmp_path / "_helper.py").write_text("raise RuntimeError('should not run')\n")
    assert registry.load_directory(tmp_path) == []


def test_missing_directory_is_not_an_error(tmp_path):
    assert registry.load_directory(tmp_path / "nope") == []


def test_shadowing_a_loader_is_logged(caplog):
    class Other(ScanLoaderBase):
        name = "fake"
    registry.register(FakeLoader)
    registry.register(Other)
    assert registry.get_loader_class("fake") is Other
    assert "replacing" in caplog.text


def test_builtins_survive_a_clear(clean_registry):
    """The built-in loaders return after clear(), although their module is
    not imported again."""
    assert "desy_dpc" in registry.available()
    registry.clear()
    assert "desy_dpc" in registry.available()


def test_a_loader_need_not_know_where_its_flats_split():
    # None means "cannot tell"; the preparer then assumes the midpoint, which
    # is what the legacy pipeline always did.
    assert FakeLoader().flat_split_index() is None


def test_step_folders_of_a_longer_scan_name_are_not_taken(tmp_path):
    # One scan name is a prefix of another; each has its own steps.
    from mobato.loaders.builtin.desy import DesyDpcLoader
    for scan in ("P04riS1_e", "P04riS1_e1", "other_extra"):
        for step in range(2):
            (tmp_path / f"{scan}_DPC_{step:03d}").mkdir()
    loader = DesyDpcLoader.__new__(DesyDpcLoader)
    loader.path, loader.strict = tmp_path, False
    loader.scan = "P04riS1_e"
    assert [f.name for f in loader._find_step_folders()] == [
        "P04riS1_e_DPC_000", "P04riS1_e_DPC_001"]
    loader.scan = "other"           # non-strict: extra text before the marker
    assert len(loader._find_step_folders()) == 2
    loader.strict = True
    assert loader._find_step_folders() == []
