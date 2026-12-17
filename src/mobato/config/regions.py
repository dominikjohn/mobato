"""Rectangular regions of interest, and the sample-free background areas.

`Region` is a serializable rectangle with numpy index semantics (negative
bounds count from the far edge), converted to slices where it is used.
`BackgroundAreas` describes the sample-free columns of the field of view.
"""

from __future__ import annotations

import dataclasses
from typing import Literal, Sequence

from mobato.config.base import ConfigBase, ConfigError

Bound = tuple[int | None, int | None]
FovMode = Literal["single", "double"]
Side = Literal["left", "right"]


def _check_bound(bound: Bound, name: str) -> None:
    if not isinstance(bound, tuple) or len(bound) != 2:
        raise ConfigError("expected a (start, stop) pair", name)
    start, stop = bound
    for part in (start, stop):
        if part is not None and not isinstance(part, int):
            raise ConfigError(f"bounds must be int or null, got {part!r}", name)
    # Bounds of mixed sign (e.g. 200:-600) can only be checked against a frame.
    if start is not None and stop is not None:
        same_sign = (start >= 0) == (stop >= 0)
        if same_sign and start >= stop:
            raise ConfigError(f"empty or inverted range {start}:{stop}", name)


@dataclasses.dataclass(frozen=True)
class Region(ConfigBase):
    """A rectangular ROI in image coordinates, with numpy index semantics.

    `y` and `x` are (start, stop) pairs; either end may be None (open) or
    negative (from the far edge), exactly as in `np.s_[200:-600, 100:350]`.
    """

    y: Bound = (None, None)
    x: Bound = (None, None)

    def validate(self) -> None:
        _check_bound(self.y, "y")
        _check_bound(self.x, "x")

    def as_slices(self) -> tuple[slice, slice]:
        """The `(row_slice, col_slice)` tuple to index an array with."""
        return (slice(*self.y), slice(*self.x))

    def apply(self, array):
        """Index `array`'s last two dimensions with this region."""
        rows, cols = self.as_slices()
        return array[..., rows, cols]

    def resolve(self, shape: Sequence[int]) -> "Region":
        """An equivalent region with absolute, non-negative bounds, for a frame
        of `shape` (..., height, width)."""
        height, width = shape[-2], shape[-1]
        rows, cols = self.as_slices()
        y0, y1, _ = rows.indices(height)
        x0, x1, _ = cols.indices(width)
        return Region(y=(y0, y1), x=(x0, x1))

    def size(self, shape: Sequence[int]) -> tuple[int, int]:
        """(height, width) this region covers in a frame of `shape`."""
        resolved = self.resolve(shape)
        return (resolved.y[1] - resolved.y[0], resolved.x[1] - resolved.x[0])

    @classmethod
    def from_slices(cls, slices: tuple[slice, slice]) -> "Region":
        """Build from a `np.s_[a:b, c:d]` tuple."""
        rows, cols = slices
        for part in (rows, cols):
            if part.step not in (None, 1):
                raise ConfigError("strided regions are not supported")
        return cls(y=(rows.start, rows.stop), x=(cols.start, cols.stop))

    def __str__(self) -> str:
        def fmt(bound: Bound) -> str:
            start, stop = bound
            return f"{'' if start is None else start}:{'' if stop is None else stop}"
        return f"[{fmt(self.y)}, {fmt(self.x)}]"


@dataclasses.dataclass(frozen=True)
class BackgroundAreas(ConfigBase):
    """The sample-free area(s) of the field of view.

    Used to match eigenflats to each projection and as the zero-phase
    reference in phase integration.

    `fov_mode`:
        ``'single'`` - both sides are free of sample; give `left_x` and
            `right_x`.
        ``'double'`` - an off-axis scan with one free side; give only that
            side. The other is mirrored to the opposite edge for code that
            expects two areas, and is excluded from `real()`.
    """

    fov_mode: FovMode = "single"
    y: Bound = (None, None)
    left_x: Bound | None = None
    right_x: Bound | None = None
    free_side: Side | None = None
    #: Rows of one strip where they differ from `y`; unset, a strip has `y`.
    left_y: Bound | None = None
    right_y: Bound | None = None

    def validate(self) -> None:
        _check_bound(self.y, "y")
        for name in ("left_y", "right_y"):
            if getattr(self, name) is not None:
                _check_bound(getattr(self, name), name)
        if self.left_x is not None:
            _check_bound(self.left_x, "left_x")
        if self.right_x is not None:
            _check_bound(self.right_x, "right_x")

        # For a double field of view the free side must be known; refuse to
        # guess when both sides are given.
        if (self.fov_mode == "double" and self.free_side is None
                and self.left_x is not None and self.right_x is not None):
            raise ConfigError(
                "fov_mode 'double' takes exactly one of left_x/right_x - whichever "
                "side is genuinely free of sample - or an explicit free_side if you "
                "want to give both", "fov_mode")

    def missing(self) -> list[str]:
        if self.fov_mode == "single":
            return [name for name in ("left_x", "right_x")
                    if getattr(self, name) is None]
        if self.free_side == "left" and self.left_x is None:
            return ["left_x"]
        if self.free_side == "right" and self.right_x is None:
            return ["right_x"]
        if self.free_side is None and self.left_x is None and self.right_x is None:
            return ["left_x or right_x"]
        return []

    def _require_complete(self) -> None:
        """Raise if the areas are not fully specified."""
        missing = self.missing()
        if missing:
            raise ConfigError(
                f"background areas are incomplete; set: {', '.join(missing)}")

    @property
    def resolved_free_side(self) -> Side | None:
        """The sample-free side ('double' only; None for 'single')."""
        if self.fov_mode == "single":
            return None
        self._require_complete()
        if self.free_side is not None:
            return self.free_side
        return "left" if self.left_x is not None else "right"

    def _x_bounds(self) -> tuple[Bound, Bound]:
        """(left_x, right_x), with the mirrored placeholder for 'double'."""
        self._require_complete()
        if self.fov_mode == "single":
            assert self.left_x is not None and self.right_x is not None
            return self.left_x, self.right_x

        side = self.resolved_free_side
        if side == "left":
            assert self.left_x is not None
            start, stop = self.left_x
            mirrored = (None if stop is None else -stop,
                        None if start is None else -start)
            return self.left_x, mirrored
        assert self.right_x is not None
        start, stop = self.right_x
        mirrored = (None if stop is None else -stop,
                    None if start is None else -start)
        return mirrored, self.right_x

    def rows_of(self, side: Side) -> Bound:
        """The rows of one strip: its own, else `y`."""
        own = self.left_y if side == "left" else self.right_y
        return own if own is not None else self.y

    @property
    def left(self) -> Region:
        return Region(y=self.rows_of("left"), x=self._x_bounds()[0])

    @property
    def right(self) -> Region:
        return Region(y=self.rows_of("right"), x=self._x_bounds()[1])

    def real(self) -> list[Region]:
        """The area(s) that are sample-free: both for 'single', the free side
        for 'double'. Use these for previews and background fits."""
        if self.fov_mode == "single":
            return [self.left, self.right]
        return [self.left] if self.resolved_free_side == "left" else [self.right]

    def mask_columns(self, width: int) -> list[int]:
        """Absolute column indices covered by the real background area(s)."""
        columns: list[int] = []
        for region in self.real():
            # Resolve the columns only; the row range may legitimately overrun
            # the frame, which numpy truncates.
            start, stop, _ = slice(*region.x).indices(width)
            columns.extend(range(start, stop))
        return sorted(set(columns))

    def __str__(self) -> str:
        missing = self.missing()
        if missing:
            # Describing an unfinished config must not fail.
            given = ", ".join(f"{name} {getattr(self, name)}"
                              for name in ("y", "left_x", "right_x", "left_y",
                                           "right_y", "free_side")
                              if getattr(self, name) is not None)
            return (f"{self.fov_mode} FOV, incomplete (missing "
                    f"{', '.join(missing)})" + (f": {given}" if given else ""))
        if self.fov_mode == "single":
            return f"single FOV, background {self.left} and {self.right}"
        side = self.resolved_free_side
        free = self.left if side == "left" else self.right
        return f"double FOV, background {free} ({side} side only)"
