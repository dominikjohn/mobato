"""Detector orientation and the TIFF Orientation tag."""

from __future__ import annotations

import numpy as np
import pytest

from mobato.loaders.orientation import (
    TAG_TO_TRANSFORM,
    TRANSFORMS,
    Orientation,
    check_against_tag,
    read_orientation_tag,
)


@pytest.fixture
def frame() -> np.ndarray:
    return np.arange(12, dtype=np.float32).reshape(3, 4)


# --------------------------------------------------------------------------- #
# transforms
# --------------------------------------------------------------------------- #

def test_identity(frame):
    assert np.array_equal(TRANSFORMS["identity"](frame), frame)


def test_rotate_180_is_both_flips(frame):
    assert np.array_equal(TRANSFORMS["rotate_180"](frame), frame[::-1, ::-1])


def test_rotate_180_matches_the_legacy_np_flip(frame):
    # The legacy loader does np.flip(im) with no axis, i.e. both axes.
    assert np.array_equal(TRANSFORMS["rotate_180"](frame), np.flip(frame))


def test_flips(frame):
    assert np.array_equal(TRANSFORMS["flip_vertical"](frame), frame[::-1, :])
    assert np.array_equal(TRANSFORMS["flip_horizontal"](frame), frame[:, ::-1])


def test_rotations_are_inverses(frame):
    once = TRANSFORMS["rotate_90"](frame)
    assert np.array_equal(TRANSFORMS["rotate_270"](once), frame)


def test_transforms_apply_to_the_last_two_axes(frame):
    stack = np.stack([frame, frame + 100])
    for name, transform in TRANSFORMS.items():
        result = transform(stack)
        assert result.shape[0] == 2, name
        assert np.array_equal(result[0], transform(frame)), name


@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_every_transform_preserves_the_pixel_multiset(frame, name):
    assert sorted(TRANSFORMS[name](frame).ravel()) == sorted(frame.ravel())


def test_all_eight_tag_values_are_mapped():
    assert sorted(TAG_TO_TRANSFORM) == list(range(1, 9))
    assert all(name in TRANSFORMS for name in TAG_TO_TRANSFORM.values())


# --------------------------------------------------------------------------- #
# modes
# --------------------------------------------------------------------------- #

def test_raw_ignores_the_tag(frame):
    assert np.array_equal(Orientation("raw").apply(frame, tag=3), frame)


def test_tag_mode_applies_the_tag(frame):
    assert np.array_equal(Orientation("tag").apply(frame, tag=3), frame[::-1, ::-1])


def test_tag_mode_without_a_tag_is_identity(frame):
    assert np.array_equal(Orientation("tag").apply(frame, tag=None), frame)


def test_tag_mode_with_a_normal_tag_is_identity(frame):
    assert np.array_equal(Orientation("tag").apply(frame, tag=1), frame)


def test_explicit_transform_overrides_the_tag(frame):
    # The file says rotate 180; the config insists on a vertical flip.
    result = Orientation("flip_vertical").apply(frame, tag=3)
    assert np.array_equal(result, frame[::-1, :])


def test_tag_mode_is_the_default(frame):
    assert Orientation().mode == "tag"
    assert np.array_equal(Orientation().apply(frame, tag=3), frame[::-1, ::-1])


def test_tag_3_is_the_legacy_kit_flip(frame):
    # The legacy pipelines applied np.flip(im) for a KIT camera, inferred from
    # the effective pixel size. That is the same operation Orientation=3 asks
    # for - the heuristic was rediscovering what the file already recorded.
    assert np.array_equal(Orientation("tag").apply(frame, tag=3), np.flip(frame))


def test_unknown_mode_lists_the_valid_ones():
    with pytest.raises(ValueError, match="orientation mode must be one of"):
        Orientation("sideways")


def test_describe_mentions_the_tag():
    assert "tag 3" in Orientation("tag").describe(3)


# --------------------------------------------------------------------------- #
# the disagreement warning
# --------------------------------------------------------------------------- #

def test_raw_mode_warns_about_a_non_trivial_tag(caplog):
    """The classic failure: viewer honours the tag, pipeline does not."""
    check_against_tag(Orientation("raw"), 3, "frame.tif")
    assert "Orientation=3" in caplog.text
    assert "picked by eye" in caplog.text


def test_no_warning_for_a_normal_tag(caplog):
    check_against_tag(Orientation("raw"), 1, "frame.tif")
    assert not caplog.text


def test_no_warning_when_there_is_no_tag(caplog):
    check_against_tag(Orientation("raw"), None, "frame.tif")
    assert not caplog.text


def test_no_warning_when_the_transform_agrees_with_the_tag(caplog):
    check_against_tag(Orientation("rotate_180"), 3, "frame.tif")
    assert not caplog.text


def test_warning_when_an_explicit_transform_contradicts_the_tag(caplog):
    check_against_tag(Orientation("flip_vertical"), 3, "frame.tif")
    assert "One of the two is wrong" in caplog.text


def test_tag_mode_never_disagrees(caplog):
    for tag in range(1, 9):
        check_against_tag(Orientation("tag"), tag, "frame.tif")
    assert not caplog.text


# --------------------------------------------------------------------------- #
# reading the tag
# --------------------------------------------------------------------------- #

def test_read_tag_round_trip(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    path = tmp_path / "oriented.tif"
    tifffile.imwrite(str(path), np.zeros((4, 4), dtype=np.uint16),
                     extratags=[(274, "H", 1, 3, True)])
    assert read_orientation_tag(path) == 3


def test_read_tag_absent_is_none(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    path = tmp_path / "plain.tif"
    tifffile.imwrite(str(path), np.zeros((4, 4), dtype=np.uint16))
    assert read_orientation_tag(path) in (None, 1)


def test_read_tag_of_a_missing_file_is_none(tmp_path):
    assert read_orientation_tag(tmp_path / "nope.tif") is None
