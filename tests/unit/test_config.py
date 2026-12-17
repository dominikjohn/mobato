"""Config objects: validation, round-tripping, and the region/background logic."""

from __future__ import annotations

import numpy as np
import pytest

from mobato.config import (
    BackgroundAreas,
    ConfigError,
    Region,
    RetrievalConfig,
    RunConfig,
    ScanConfig,
    dumps_config,
    load_config,
    loads_config,
    save_config,
)


# --------------------------------------------------------------------------- #
# Region
# --------------------------------------------------------------------------- #

def test_region_matches_numpy_slicing():
    frame = np.arange(100 * 80).reshape(100, 80)
    region = Region(y=(10, -20), x=(5, 40))
    assert np.array_equal(region.apply(frame), frame[10:-20, 5:40])


def test_region_applies_to_last_two_axes_of_a_stack():
    stack = np.arange(4 * 100 * 80).reshape(4, 100, 80)
    region = Region(y=(10, 50), x=(5, 40))
    assert region.apply(stack).shape == (4, 40, 35)


def test_region_resolve_makes_negative_bounds_absolute():
    assert Region(y=(10, -20), x=(None, None)).resolve((100, 80)) == Region(
        y=(10, 80), x=(0, 80))


def test_region_size():
    assert Region(y=(10, -20), x=(5, 40)).size((100, 80)) == (70, 35)


def test_region_round_trips_through_numpy_slices():
    region = Region(y=(200, -600), x=(100, 350))
    assert Region.from_slices(region.as_slices()) == region


def test_region_from_numpy_s_directly():
    assert Region.from_slices(np.s_[200:-600, 100:350]) == Region(
        y=(200, -600), x=(100, 350))


def test_region_rejects_strides():
    with pytest.raises(ConfigError):
        Region.from_slices(np.s_[0:10:2, 0:10])


def test_region_rejects_inverted_range():
    with pytest.raises(ConfigError, match="inverted"):
        Region(y=(500, 200), x=(0, 10))


def test_region_allows_mixed_sign_range():
    # 200:-600 is normal and cannot be judged without a frame shape.
    assert Region(y=(200, -600), x=(0, 10)).y == (200, -600)


# --------------------------------------------------------------------------- #
# BackgroundAreas
# --------------------------------------------------------------------------- #

def test_single_fov_missing_side_is_incomplete_not_invalid():
    # Constructible - a notebook fills this in one field at a time - but not
    # runnable.
    areas = BackgroundAreas(fov_mode="single", y=(200, -600), left_x=(100, 350))
    assert areas.missing() == ["right_x"]
    with pytest.raises(ConfigError, match="incomplete"):
        areas.check_complete()


def test_incomplete_background_accessors_give_a_real_error():
    areas = BackgroundAreas(fov_mode="single", y=(0, 10))
    with pytest.raises(ConfigError, match="incomplete"):
        _ = areas.left


def test_single_fov_real_areas_are_both_sides():
    areas = BackgroundAreas(
        fov_mode="single", y=(200, -600), left_x=(100, 350), right_x=(-350, -100))
    assert areas.real() == [areas.left, areas.right]
    assert areas.resolved_free_side is None


def test_double_fov_infers_free_side():
    areas = BackgroundAreas(fov_mode="double", y=(200, -600), right_x=(100, 350))
    assert areas.resolved_free_side == "right"


def test_double_fov_rejects_ambiguous_sides_at_construction():
    # Both sides given with nothing saying which is real: a contradiction, not
    # an omission, so it fails immediately rather than at run time.
    with pytest.raises(ConfigError, match="exactly one"):
        BackgroundAreas(fov_mode="double", y=(0, 10),
                        left_x=(100, 350), right_x=(-350, -100))


def test_double_fov_accepts_both_sides_with_explicit_free_side():
    areas = BackgroundAreas(fov_mode="double", y=(0, 10), left_x=(100, 350),
                            right_x=(-350, -100), free_side="left")
    assert areas.resolved_free_side == "left"
    assert areas.real() == [areas.left]


def test_empty_background_is_constructible_but_incomplete():
    assert BackgroundAreas().missing() == ["left_x", "right_x"]


def test_double_fov_mirrors_the_placeholder_side():
    areas = BackgroundAreas(fov_mode="double", y=(200, -600), right_x=(100, 350))
    # The mirrored side exists only so downstream code has two areas.
    assert areas.left.x == (-350, -100)
    assert areas.right.x == (100, 350)


def test_double_fov_excludes_the_placeholder_from_real_areas():
    # The mirrored placeholder must never reach a background fit.
    areas = BackgroundAreas(fov_mode="double", y=(200, -600), right_x=(100, 350))
    assert areas.real() == [areas.right]


def test_mask_columns_covers_both_sides_for_single_fov():
    areas = BackgroundAreas(
        fov_mode="single", y=(0, 10), left_x=(10, 15), right_x=(-5, None))
    assert areas.mask_columns(100) == [10, 11, 12, 13, 14, 95, 96, 97, 98, 99]


def test_mask_columns_covers_only_the_free_side_for_double_fov():
    areas = BackgroundAreas(fov_mode="double", y=(0, 10), right_x=(90, 95))
    assert areas.mask_columns(100) == [90, 91, 92, 93, 94]


# --------------------------------------------------------------------------- #
# window convention
# --------------------------------------------------------------------------- #

def test_window_is_the_full_odd_window():
    assert RetrievalConfig(window=3).half_width == 1
    assert RetrievalConfig(window=5).half_width == 2
    assert RetrievalConfig(window=1).half_width == 0


def test_even_window_is_rejected_with_a_migration_hint():
    # The legacy packages stored the half-width; passing w=1 straight across
    # would silently mean a 1x1 window instead of 3x3.
    with pytest.raises(ConfigError, match="full window"):
        RetrievalConfig(window=2)


def test_results_subdir_names_the_full_window():
    cfg = RunConfig(scan=ScanConfig(loader="desy_p05", name="s"),
                    retrieval=RetrievalConfig(backend="umpa", window=3))
    assert cfg.results_subdir == "umpa_w3"


# --------------------------------------------------------------------------- #
# validation and round-tripping
# --------------------------------------------------------------------------- #

def test_scan_config_reports_missing_required_fields():
    assert ScanConfig(name="s").missing() == ["loader"]
    assert ScanConfig(loader="desy_p05").missing() == ["name"]
    assert ScanConfig(loader="desy_p05", name="s").missing() == []


def test_run_config_completeness_reports_dotted_paths():
    missing = RunConfig().missing()
    assert "scan.loader" in missing and "scan.name" in missing
    assert "prep.background.left_x" in missing


def test_check_complete_passes_for_a_filled_config():
    _example().replace(
        prep=_example().prep.replace(
            background=BackgroundAreas(fov_mode="double", y=(200, -600),
                                       right_x=(100, 350)))
    ).check_complete()


def test_str_coerces_to_path():
    assert ScanConfig(loader="l", name="n", path="/beamtime/raw").path.name == "raw"


def test_list_coerces_to_tuple():
    assert Region(y=[10, 20], x=[0, 5]).y == (10, 20)


def test_replace_revalidates():
    cfg = RetrievalConfig(window=3)
    assert cfg.replace(window=5).window == 5
    with pytest.raises(ConfigError):
        cfg.replace(window=4)


def test_replace_rejects_unknown_field():
    with pytest.raises(ConfigError, match="unknown field"):
        RetrievalConfig(window=3).replace(windwo=5)


def _example() -> RunConfig:
    return RunConfig(
        scan=ScanConfig(loader="desy_p05", name="008_tum13_liver_C_low",
                        path="/beamtime/raw", options={"camera": "ximea"}),
        retrieval=RetrievalConfig(backend="umpa", window=3),
    )


def test_yaml_round_trip_is_lossless():
    cfg = _example()
    assert loads_config(dumps_config(cfg)) == cfg


def test_json_round_trip_is_lossless():
    cfg = _example()
    assert loads_config(dumps_config(cfg, fmt="json"), fmt="json") == cfg


def test_round_trip_preserves_background_areas():
    cfg = _example().replace(
        prep=_example().prep.replace(
            background=BackgroundAreas(fov_mode="double", y=(200, -600),
                                       right_x=(100, 350))))
    restored = loads_config(dumps_config(cfg))
    assert restored == cfg
    assert restored.prep.background.resolved_free_side == "right"


def test_save_and_load_file(tmp_path):
    cfg = _example()
    path = save_config(cfg, tmp_path / "scan.yaml")
    assert load_config(path) == cfg


def test_unknown_key_is_rejected_not_ignored(tmp_path):
    # A typo silently falling back to the default is how a run quietly uses
    # the wrong window size.
    path = tmp_path / "scan.yaml"
    path.write_text("retrieval:\n  windwo: 5\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(path)


def test_config_error_names_the_file(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("retrieval:\n  window: 4\n")
    with pytest.raises(ConfigError, match="broken.yaml"):
        load_config(path)


def test_literal_field_is_validated():
    with pytest.raises(ConfigError, match="one of"):
        loads_config("execution:\n  executor: slurmy\n")


def test_defaults_round_trip():
    assert loads_config(dumps_config(RunConfig())) == RunConfig()


def test_mask_columns_ignores_a_row_range_that_overruns_the_frame():
    # Real settings.p asks for rows 300:2500 of a 1701-row frame; only the
    # columns matter here, and resolving the rows would be both wrong and
    # impossible without a height.
    areas = BackgroundAreas(fov_mode="single", y=(300, 2500),
                            left_x=(20, 24), right_x=(-4, None))
    assert areas.mask_columns(100) == [20, 21, 22, 23, 96, 97, 98, 99]


def test_incomplete_background_areas_describe_themselves_without_raising():
    from mobato.config import BackgroundAreas
    text = str(BackgroundAreas(fov_mode="single", y=(33, 1643), left_x=(52, 524)))
    assert text == "single FOV, incomplete (missing right_x): y (33, 1643), left_x (52, 524)"
    assert "incomplete" in str(BackgroundAreas(fov_mode="double"))


def test_each_strip_can_have_rows_of_its_own():
    import numpy as np
    from mobato.config import BackgroundAreas
    from mobato.prep.matching import background_mask
    areas = BackgroundAreas(fov_mode="single", y=(0, 10), left_x=(0, 4),
                            right_x=(-4, None), left_y=(2, 6))
    mask = background_mask((10, 20), areas)
    assert mask[:, :4].any(axis=1).tolist() == [False] * 2 + [True] * 4 + [False] * 4
    assert mask[:, -4:].all(axis=1).all()            # the right strip has y
    shared = background_mask((10, 20), areas.replace(left_y=None))
    assert shared[:, :4].all()
    assert "left_y (2, 6)" in str(BackgroundAreas(fov_mode="single", left_y=(2, 6)))


def test_configs_with_the_first_name_of_the_dark_threshold_still_load():
    from mobato.config import PrepConfig
    assert PrepConfig().background_min_flat_over_dark == 2.0
    old = PrepConfig.from_dict({"background_min_above_dark": 1.0})
    assert old.background_min_flat_over_dark == 2.0
    assert PrepConfig.from_dict({"background_min_flat_over_dark": 3.0}) \
        .background_min_flat_over_dark == 3.0
