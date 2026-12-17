"""Detector orientation, and the TIFF tag that records it.

TIFF tag 274 (`Orientation`) says how the stored pixel array maps to the
displayed image: 1 is "as stored", the other seven a flip, a rotation or
both. `tifffile` and Pillow return the stored pixels and ignore the tag;
many viewers apply it. mobato applies the tag by default, so arrays match
what such a viewer shows, and warns when a configured orientation
disagrees with the file.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

#: Transform names, and what each does to a stored array.
#: np.rot90 rotates counter-clockwise.
TRANSFORMS: dict[str, Callable[[NDArray], NDArray]] = {
    "identity": lambda a: a,
    "flip_horizontal": lambda a: a[..., :, ::-1],
    "flip_vertical": lambda a: a[..., ::-1, :],
    "rotate_180": lambda a: a[..., ::-1, ::-1],
    "transpose": lambda a: np.swapaxes(a, -2, -1),
    "rotate_90": lambda a: np.rot90(a, 1, axes=(-2, -1)),
    "rotate_270": lambda a: np.rot90(a, 3, axes=(-2, -1)),
    "transverse": lambda a: np.rot90(np.swapaxes(a, -2, -1), 2, axes=(-2, -1)),
}

#: TIFF Orientation tag value -> the transform that puts the array upright.
#: Matches PIL's `ImageOps.exif_transpose` table.
TAG_TO_TRANSFORM: dict[int, str] = {
    1: "identity",
    2: "flip_horizontal",
    3: "rotate_180",
    4: "flip_vertical",
    5: "transpose",
    6: "rotate_270",
    7: "transverse",
    8: "rotate_90",
}

TAG_DESCRIPTIONS: dict[int, str] = {
    1: "row 0 top, col 0 left (as stored)",
    2: "row 0 top, col 0 right (mirrored)",
    3: "row 0 bottom, col 0 right (rotated 180)",
    4: "row 0 bottom, col 0 left (flipped vertically)",
    5: "row 0 left, col 0 top (transposed)",
    6: "row 0 right, col 0 top (rotated 90 clockwise)",
    7: "row 0 right, col 0 bottom (transverse)",
    8: "row 0 left, col 0 bottom (rotated 90 counter-clockwise)",
}

MODES = ("raw", "tag") + tuple(TRANSFORMS)


def read_orientation_tag(path: str | Path) -> int | None:
    """The TIFF Orientation tag of `path`, or None if it has none."""
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as handle:
            tag = handle.pages[0].tags.get("Orientation")
            if tag is None:
                return None
            value = tag.value
            # Some writers store it as a length-1 sequence.
            if isinstance(value, bytes):
                return int(value[0]) if value else None
            if isinstance(value, (list, tuple, np.ndarray)):
                return int(value[0]) if len(value) else None
            return int(value)
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not read the orientation tag of %s: %s", path, exc)
        return None


@dataclasses.dataclass(frozen=True)
class Orientation:
    """How to map stored pixels to the frame mobato works in.

    Parameters
    ----------
    mode
        ``'tag'``   - the default: apply the file's Orientation tag.
        ``'raw'``   - use the stored pixels unchanged.
        a transform name - apply it, whatever the file says.

    ``'raw'`` and explicit transforms are for detectors that write a wrong
    tag; both warn when they disagree with the file.
    """

    mode: str = "tag"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(
                f"orientation mode must be one of {', '.join(MODES)}, "
                f"got {self.mode!r}")

    def transform_for(self, tag: int | None) -> str:
        """The transform to apply to a frame whose tag is `tag`."""
        if self.mode == "raw":
            return "identity"
        if self.mode == "tag":
            if tag is None:
                return "identity"
            return TAG_TO_TRANSFORM.get(tag, "identity")
        return self.mode

    def apply(self, frames: NDArray, tag: int | None = None) -> NDArray:
        """Apply this orientation to a frame or stack of frames."""
        name = self.transform_for(tag)
        if name == "identity":
            return frames
        return TRANSFORMS[name](frames)

    def describe(self, tag: int | None = None) -> str:
        transform = self.transform_for(tag)
        if self.mode == "tag":
            return f"tag {tag} -> {transform}"
        return f"{self.mode} -> {transform}"


def check_against_tag(orientation: Orientation, tag: int | None,
                      path: str | Path) -> None:
    """Warn when the configured orientation disagrees with the file's tag."""
    if tag is None or tag == 1:
        return

    description = TAG_DESCRIPTIONS.get(tag, f"value {tag}")
    wanted = TAG_TO_TRANSFORM.get(tag, "identity")
    applying = orientation.transform_for(tag)

    if orientation.mode == "raw":
        logger.warning(
            "%s carries TIFF Orientation=%d (%s) but orientation mode is 'raw', "
            "so the stored pixels are used unchanged. Viewers that honour the "
            "tag will show this data %s relative to the frame mobato works in - "
            "so regions picked by eye in such a viewer will not match. Use "
            "orientation='tag' (or '%s') if the displayed view is the correct "
            "one.", Path(path).name, tag, description, wanted, wanted)
    elif applying != wanted:
        logger.warning(
            "%s carries TIFF Orientation=%d (%s), which asks for '%s', but the "
            "configured orientation applies '%s'. One of the two is wrong.",
            Path(path).name, tag, description, wanted, applying)
