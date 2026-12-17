"""Reading P05/P07 NeXus files.

Each known file layout is a `NexusVariant`. They are tried in order; the one
that matched is recorded in `ScanMetadata.source`, and a total failure lists
what each variant was missing.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from mobato.loaders.base import ScanMetadata, clean_number

logger = logging.getLogger(__name__)

#: image_key values in the scan log.
KEY_PROJECTION = 0
KEY_FLAT = 1
KEY_DARK = 2


@dataclasses.dataclass(frozen=True)
class NexusVariant:
    """One known P05/P07 NeXus layout.

    Each field names the dataset holding it and the factor converting it to eV
    or metres. `pixel_size` is a (physical pixel size, magnification) pair.
    """

    name: str
    energy: str
    distance: str | None
    pixel_size: str
    magnification: str
    exposure: str | None = None
    sensor_x: str | None = None
    sensor_y: str | None = None
    beamline: str | None = "entry/beamline/experiment"
    #: Multiplied onto pixel_size/magnification to reach metres.
    pixel_scale: float = 1e-3
    #: Multiplied onto the raw distance to reach metres.
    distance_scale: float = 1e-3


#: Tried in order; the names say which beamtimes each layout comes from.
VARIANTS: tuple[NexusVariant, ...] = (
    NexusVariant(
        name="p05p07-current",
        energy="entry/scan/setup/p07_energy",
        distance="entry/scan/setup/o_ccd_dist",
        pixel_size="entry/hardware/camera/pixelsize",
        magnification="entry/hardware/camera/magnification",
        exposure="entry/hardware/camera/exptime",
        sensor_x="entry/hardware/camera/sensorsize_x",
        sensor_y="entry/hardware/camera/sensorsize_y",
    ),
    NexusVariant(
        name="p07-dec22",
        energy="entry/scan/setup/p07_energy",
        distance="entry/scan/setup/pos_o_ccd_dist",
        pixel_size="entry/hardware/camera1/pixelsize",
        magnification="entry/hardware/camera1/magnification",
        exposure="entry/hardware/camera1/exptime",
        sensor_x="entry/hardware/camera1/sensorsize_x",
        sensor_y="entry/hardware/camera1/sensorsize_y",
    ),
    NexusVariant(
        name="p05-v3",
        energy="entry/scan/setup/pos_p05_energy",
        distance="entry/scan/setup/pos_o_ccd_dist",
        pixel_size="entry/hardware/camera/pixelsize",
        magnification="entry/hardware/camera/magnification",
        exposure="entry/hardware/camera/exptime",
        sensor_x="entry/hardware/camera/sensorsize_x",
        sensor_y="entry/hardware/camera/sensorsize_y",
    ),
    NexusVariant(
        name="p05-v2",
        energy="entry/hardware/dcm_energy/Position/value",
        distance=None,  # not recorded; must come from the config
        pixel_size="entry/hardware/camera1/camera/px_size",
        magnification="entry/hardware/camera1/calibration/magnification",
        exposure="entry/hardware/camera1/calibration/exptime",
        sensor_x="entry/hardware/camera1/camera/xsize",
        sensor_y="entry/hardware/camera1/camera/ysize",
    ),
    NexusVariant(
        name="p05-nov22",
        energy="entry/scan/setup/pos_p05_energy",
        distance="entry/scan/setup/pos_o_ccd_dist",
        pixel_size="entry/hardware/camera/pixelsize",
        magnification="entry/hardware/camera/magnification",
        exposure="entry/hardware/camera/exptime",
        sensor_x="entry/hardware/camera/sensorsize_x",
        sensor_y="entry/hardware/camera/sensorsize_y",
    ),
)


class NexusError(RuntimeError):
    """Raised when a NeXus file cannot be read as any known layout."""


def _first(handle: Any, path: str | None) -> Any:
    """First element of a dataset, or None if it is absent or empty."""
    if not path or path not in handle:
        return None
    try:
        values = np.asarray(handle[path][()]).ravel()
    except Exception:  # noqa: BLE001
        return None
    return values[0] if values.size else None


def _text(handle: Any, path: str | None) -> str | None:
    value = _first(handle, path)
    if value is None:
        return None
    return value.decode() if isinstance(value, bytes) else str(value)


def read_metadata(path: str | Path) -> ScanMetadata:
    """Read acquisition metadata, trying each known layout in order."""
    import h5py

    path = Path(path)
    attempts: list[str] = []

    with h5py.File(path, "r") as handle:
        for variant in VARIANTS:
            energy = clean_number(_first(handle, variant.energy))
            pixel_size = clean_number(_first(handle, variant.pixel_size))
            magnification = clean_number(_first(handle, variant.magnification))

            if energy is None or pixel_size is None or magnification is None:
                missing = [name for name, value in
                           (("energy", energy), ("pixel_size", pixel_size),
                            ("magnification", magnification)) if value is None]
                attempts.append(f"{variant.name} (no {', '.join(missing)})")
                continue

            distance = clean_number(_first(handle, variant.distance))
            if distance is not None:
                distance *= variant.distance_scale

            sensor_x = clean_number(_first(handle, variant.sensor_x))
            sensor_y = clean_number(_first(handle, variant.sensor_y))

            metadata = ScanMetadata(
                energy_ev=energy,
                pixel_size_m=pixel_size / magnification * variant.pixel_scale,
                propagation_distance_m=distance,
                exposure=clean_number(_first(handle, variant.exposure)),
                detector=_text(handle, variant.beamline),
                source=f"nexus:{variant.name}",
                extra={
                    "magnification": magnification,
                    "raw_pixel_size": pixel_size,
                    "sensor_shape": (
                        None if sensor_y is None else int(sensor_y),
                        None if sensor_x is None else int(sensor_x)),
                    "nexus_file": str(path),
                },
            )
            if attempts:
                # A later variant usually means an older beamtime.
                logger.info("%s matched NeXus layout %r (tried: %s)",
                            path.name, variant.name, "; ".join(attempts))
            else:
                logger.debug("%s matched NeXus layout %r", path.name, variant.name)
            if metadata.propagation_distance_m is None:
                logger.warning(
                    "%s records no propagation distance (layout %r); set "
                    "geometry.propagation_distance_m in the config",
                    path.name, variant.name)
            return metadata

    raise NexusError(
        f"{path} matches no known P05/P07 NeXus layout. Tried: "
        + "; ".join(attempts)
        + ". Add a variant to mobato.loaders.builtin.desy_nexus.VARIANTS, or set "
          "the geometry explicitly in the config to bypass metadata reading.")


@dataclasses.dataclass(frozen=True)
class ScanLog:
    """The per-frame table one NeXus file records for one modulator step."""

    #: Frame paths, relative to the step folder (often 'tiff0000/...').
    filenames: NDArray
    #: 0 projection, 1 flat, 2 dark.
    image_key: NDArray
    #: Millisecond timestamps, used to look up the ring current per frame.
    timestamps: NDArray
    #: Rotation angle per frame.
    rotation: NDArray

    def indices_of(self, key: int) -> NDArray:
        return np.flatnonzero(self.image_key == key)

    def files_of(self, key: int) -> NDArray:
        return self.filenames[self.image_key == key]

    @property
    def n_projections(self) -> int:
        return int((self.image_key == KEY_PROJECTION).sum())

    @property
    def n_flats(self) -> int:
        return int((self.image_key == KEY_FLAT).sum())

    @property
    def n_darks(self) -> int:
        return int((self.image_key == KEY_DARK).sum())


def read_scan_log(path: str | Path) -> ScanLog:
    """Read the frame table from one step's NeXus file."""
    import h5py

    with h5py.File(str(path), "r") as handle:
        try:
            filenames = np.array(
                handle["entry/scan/data/image_file/value"][()], dtype=str)
            image_key = np.array(
                handle["entry/scan/data/image_key/value"][()], dtype=int)
            timestamps = np.array(
                handle["entry/scan/data/image_file/time"][()], dtype=np.int64)
        except KeyError as exc:
            raise NexusError(
                f"{path} is missing the scan log dataset {exc}; it may be a "
                f"truncated or aborted scan") from None

        # Check the lengths agree before indexing one with another.
        if not (filenames.size == image_key.size == timestamps.size):
            raise NexusError(
                f"{path} scan log is inconsistent: {filenames.size} "
                f"filenames, {image_key.size} image keys, {timestamps.size} "
                f"timestamps. A scan that was aborted, or one still being "
                f"written, records more frames in the log than it has files")

        rotation = np.zeros(filenames.size, dtype=float)
        try:
            values = np.asarray(handle["entry/scan/data/s_rot/value"][()], dtype=float)
            not_dark = image_key != KEY_DARK
            if values.size == filenames.size:
                rotation = values
            elif values.size == int(not_dark.sum()):
                # Older P07 files record s_rot only for non-dark frames.
                rotation[not_dark] = values
            else:
                # The angles cannot be assigned to frames; leave them unset.
                logger.warning(
                    "%s records %d s_rot values for %d frames (%d non-dark); "
                    "the angles cannot be matched to frames and are ignored. "
                    "Set geometry.max_angle_deg and geometry.n_projections to "
                    "supply them", path, values.size, filenames.size,
                    int(not_dark.sum()))
        except (KeyError, ValueError):
            logger.debug("%s records no usable s_rot", path)

    return ScanLog(filenames=filenames, image_key=image_key,
                   timestamps=timestamps, rotation=rotation)


def read_beam_current(path: str | Path):
    """A callable mapping frame timestamp to ring current, or None.

    Linear, extrapolated beyond the sampled range.
    """
    import h5py

    with h5py.File(str(path), "r") as handle:
        try:
            times = np.asarray(
                handle["entry/hardware/beam_current/current/time"][()], dtype=float)
            values = np.asarray(
                handle["entry/hardware/beam_current/current/value"][()], dtype=float)
        except KeyError:
            logger.warning("%s records no beam current; skipping normalisation", path)
            return None

    if times.size < 2:
        logger.warning("%s has too few beam current samples (%d)", path, times.size)
        return None

    from scipy.interpolate import interp1d
    return interp1d(times, values, kind="linear", bounds_error=False,
                    fill_value="extrapolate")


def intensity_scale(beam_current, timestamps: Sequence[float]) -> NDArray | None:
    """Per-frame normalisation from the ring current: `100 mA / current`."""
    if beam_current is None:
        return None
    current = np.asarray(beam_current(np.asarray(timestamps, dtype=float)), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = 1.0 / (current / 100.0)
    if not np.all(np.isfinite(scale)):
        logger.warning("beam current gave non-finite scaling; skipping normalisation")
        return None
    return scale
