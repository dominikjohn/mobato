"""Writing result channels, and the resume check: `exists()` and `missing()`
decide what is already done."""

from __future__ import annotations

import logging
import os
import socket
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from mobato.io.layout import Layout

logger = logging.getLogger(__name__)

#: Per-channel clip ranges applied before saving. None means no clipping.
DEFAULT_CLIP: dict[str, tuple[float, float]] = {
    "T": (-1.0, 50.0),
    "dx": (-15.0, 15.0),
    "dy": (-15.0, 15.0),
    "df": (-10.0, 15.0),
    "f": (-1e7, 1e8),
    "attenuation": (-1.0, 50.0),
}


@runtime_checkable
class ResultWriter(Protocol):
    """Writes one channel of one projection, and says what is already done."""

    def write(self, channel: str, index: int, data: NDArray) -> Path: ...

    def exists(self, channel: str, index: int) -> bool: ...


class TiffWriter:
    """One float32 TIFF per projection per channel; the default writer.

    Parameters
    ----------
    layout
        Resolves channel/index to a path.
    clip
        Per-channel `(low, high)` ranges, defaulting to `DEFAULT_CLIP`. `{}`
        disables clipping; `{"dx": None}` disables it for one channel.
    min_valid_bytes
        A file smaller than this counts as absent. Default 0: writes are
        atomic, so any file under the final name is complete. Raise it only
        for output written in place by older tools, and keep it below the
        size of a genuine output.
    """

    name = "tiff"

    def __init__(self, layout: Layout, clip: Mapping[str, Any] | None = None,
                 min_valid_bytes: int = 0):
        self.layout = layout
        self.clip = dict(DEFAULT_CLIP) if clip is None else dict(clip)
        self.min_valid_bytes = min_valid_bytes

    def _clip(self, channel: str, data: NDArray) -> NDArray:
        limits = self.clip.get(channel)
        if limits is None:
            return data
        low, high = limits
        return np.clip(data, low, high)

    def write(self, channel: str, index: int, data: NDArray) -> Path:
        path = self.layout.path(channel, index)
        path.parent.mkdir(parents=True, exist_ok=True)
        prepared = self._clip(channel, np.asarray(data, dtype=np.float32))

        # Unclipped channels can carry infinities, which spread through a
        # reconstruction.
        nonfinite = int(np.count_nonzero(~np.isfinite(prepared)))
        if nonfinite:
            logger.warning(
                "%s %d: %d of %d pixels are not finite. Reconstruction "
                "filters across the whole row, so these will not stay where "
                "they are; set output.clip for this channel once a run has "
                "shown its range.",
                channel, index, nonfinite, prepared.size)

        # Write to a temporary name of this process and rename, so the final
        # name only ever holds a complete file, also when two processes write
        # the same projection.
        temporary = path.with_name(
            f"{path.name}.{socket.gethostname()}.{os.getpid()}.partial")
        try:
            _write_tiff(temporary, prepared)
            if not temporary.exists():
                # The writer returned without writing a file.
                raise OSError(
                    f"writing {channel} produced no file: the data was "
                    f"{prepared.shape} {prepared.dtype}, which the TIFF "
                    f"writer accepted without writing anything")
            temporary.replace(path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return path

    def exists(self, channel: str, index: int) -> bool:
        path = self.layout.path(channel, index)
        try:
            size = path.stat().st_size
        except OSError:
            return False
        # A zero-byte file never counts.
        return size > 0 and size >= self.min_valid_bytes

    def missing(self, channels: list[str], indices: list[int]) -> list[int]:
        """Indices for which any of `channels` is absent. The resume check."""
        return [index for index in indices
                if not all(self.exists(channel, index) for channel in channels)]


def _write_tiff(path: Path, data: NDArray) -> None:
    try:
        import tifffile
        tifffile.imwrite(str(path), data)
        return
    except ImportError:
        pass
    from PIL import Image
    Image.fromarray(data).save(str(path))


def read_tiff_rows(path: str | Path,
                   rows: tuple[int | None, int | None] | None = None) -> NDArray:
    """Rows `rows` = (start, stop) of a TIFF as float32.

    An uncompressed file is memory-mapped, so only those rows are read; any
    other is read whole and cropped.
    """
    if rows is None:
        return read_tiff(path)
    try:
        import tifffile
        mapped = tifffile.memmap(str(path), mode="r")
    except Exception:  # noqa: BLE001 - compressed, or no tifffile
        return read_tiff(path)[slice(*rows)]
    return np.array(mapped[slice(*rows)], dtype=np.float32)


def read_tiff(path: str | Path) -> NDArray:
    """Read a TIFF as float32, via tifffile or Pillow."""
    try:
        import tifffile
        return np.asarray(tifffile.imread(str(path)), dtype=np.float32)
    except Exception:  # noqa: BLE001 - broken tifffile/imagecodecs builds too
        from PIL import Image
        with Image.open(str(path)) as image:
            return np.asarray(image, dtype=np.float32)


def get_writer(name: str, layout: Layout, **kwargs) -> ResultWriter:
    """Build a writer by name."""
    if name == "tiff":
        return TiffWriter(layout, **kwargs)
    raise ValueError(f"unknown writer {name!r}; expected one of: tiff")
