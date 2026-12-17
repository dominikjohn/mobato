"""Plots for checking choices by eye: background areas, sweep candidates,
channels and slices.

Needs matplotlib (`mobato[viz]`), imported lazily.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "plotting needs matplotlib: pip install 'mobato[viz]'") from exc
    return plt


def _bin_for_display(image: NDArray, factor: int) -> NDArray:
    if factor <= 1:
        return image
    height, width = image.shape[-2:]
    trimmed = image[:height - height % factor, :width - width % factor]
    return trimmed.reshape(trimmed.shape[0] // factor, factor,
                           trimmed.shape[1] // factor, factor).mean(axis=(1, 3))


def _percentile_limits(image: NDArray, low: float = 1, high: float = 99):
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return None, None
    return np.percentile(finite, low), np.percentile(finite, high)


#: Fixed transmission range for the background preview, so empty beam always
#: sits at the top of the scale.
TRANSMISSION_LIMITS = (0.3, 1.1)

#: Colour map for the panel with the areas blacked out.
BACKGROUND_CMAP = "jet"


def _preview_cache(loader, step: int, count: int, flat_correct: bool,
                   directory=None):
    """Where a computed preview is cached, or None if it cannot be placed.

    Reading and flat-correcting is the whole cost, and the areas are usually
    adjusted several times.
    """
    from pathlib import Path as _Path

    if directory is None:
        path, scan = getattr(loader, "path", None), getattr(loader, "scan", None)
        if path is None or scan is None:
            return None
        directory = _Path(path).parent / "scratch_cc" / str(scan) / "preview"
    kind = "transmission" if flat_correct else "raw"
    return _Path(directory) / f"min_step{step}_n{count}_{kind}.npy"


def show_background_areas(loader, areas, *, index: int = 0, step: int = 0,
                          bin_factor: int = 4, sample_projections: int = 1,
                          flat_correct: bool = True, use_cache: bool = True,
                          cache_dir=None,
                          vmin: float | None = None, vmax: float | None = None,
                          cmap: str = BACKGROUND_CMAP, axes=None):
    """Show a projection beside the same projection with the areas blacked out.

    `sample_projections` takes the pixel-wise minimum over several evenly
    spaced projections, so anything that ever passes through darkens. Only the
    real background areas are drawn. With `flat_correct` the preview is
    divided by the mean flat and shown on `TRANSMISSION_LIMITS`.
    """
    plt = _pyplot()

    count = max(1, sample_projections)
    cache = _preview_cache(loader, step, count, flat_correct, cache_dir) \
        if use_cache else None

    image = None
    if cache is not None and cache.is_file():
        image = np.load(cache)
        logger.info("preview from %s", cache)
        if flat_correct and vmin is None and vmax is None:
            vmin, vmax = TRANSMISSION_LIMITS

    if image is None:
        indices = [index]
        if count > 1:
            indices = np.linspace(0, loader.n_projections - 1,
                                  count, dtype=int).tolist()

        frames = []
        for i in indices:
            try:
                frames.append(loader.read_projection(i, steps=[step])[0])
            except FileNotFoundError:
                logger.debug("projection %d unavailable for the preview", i)
        if not frames:
            raise FileNotFoundError("no projections could be read for the preview")

        image = np.min(np.stack(frames), axis=0) if len(frames) > 1 else frames[0]

        if flat_correct:
            try:
                flat = np.asarray(loader.read_flats(step), dtype=float)
                flat = flat.mean(axis=0) if flat.ndim == 3 else flat
                with np.errstate(divide="ignore", invalid="ignore"):
                    image = np.where(flat > 0, image / flat, np.nan)
                if vmin is None and vmax is None:
                    vmin, vmax = TRANSMISSION_LIMITS
            except Exception as exc:  # noqa: BLE001
                logger.warning("no flats for the preview (%s); showing raw "
                               "counts on a percentile scale", exc)

        if cache is not None:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, image)
                logger.info("preview cached to %s", cache)
            except OSError as exc:
                logger.debug("could not cache the preview: %s", exc)

    height, width = image.shape
    if vmin is None or vmax is None:
        vmin, vmax = _percentile_limits(image)

    overlay = image.copy()
    for region in areas.real():
        rows, cols = region.resolve((height, width)).as_slices()
        overlay[rows, cols] = 0.0

    display = _bin_for_display(image, bin_factor)
    blacked = _bin_for_display(overlay, bin_factor)

    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(14, 7 * height / max(width, 1) + 1))
    axes[0].imshow(display, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title(
        f"{'minimum over %d projections' % count if count > 1 else 'projection %d' % index}"
        f"{', transmission' if flat_correct else ', raw counts'}")
    axes[1].imshow(blacked, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[1].set_title(f"{areas}\nthe blacked-out areas must contain no sample")
    for ax in axes:
        ax.set_axis_off()
    return axes



def show_background_detection(detection, axes=None):
    """Show an automatic background detection: the minimum transmission over
    the sampled projections with the areas marked, the beam profile, and the
    per-column score against its threshold."""
    plt = _pyplot()
    if axes is None:
        _, axes = plt.subplots(3, 1, figsize=(14, 11),
                               gridspec_kw={"height_ratios": [3, 1, 1]})
    x0, x1 = detection.illuminated_x
    y0, y1 = detection.illuminated_y
    b = detection.bin_factor
    columns = np.arange(detection.beam_columns.size)

    axes[0].imshow(detection.preview, cmap="gray", vmin=TRANSMISSION_LIMITS[0],
                   vmax=TRANSMISSION_LIMITS[1], aspect="auto",
                   extent=(x0, x0 + detection.preview.shape[1] * b,
                           y0 + detection.preview.shape[0] * b, y0))
    axes[0].set_title(f"minimum transmission over {len(detection.projections)} "
                      f"projections, illuminated field")

    axes[1].plot(columns, detection.beam_columns, color="0.3")
    axes[1].axhline(detection.min_beam_fraction, color="tab:red", linestyle="--",
                    label=f"{detection.min_beam_fraction:.0%} of centre")
    axes[1].legend(loc="lower center")
    axes[1].set_ylabel("beam / centre")

    axes[2].plot(columns, detection.score, color="0.3")
    axes[2].axhline(detection.threshold, color="tab:red", linestyle="--",
                    label=f"threshold {detection.threshold:.4f}")
    axes[2].set_ylabel("max |T - 1|")
    axes[2].set_xlabel("column")
    axes[2].legend(loc="upper right")

    for ax in axes:
        ax.axvspan(0, x0, color="0.85", zorder=0)
        ax.axvspan(x1, columns.size, color="0.85", zorder=0)
        if detection.sample_x is not None:
            ax.axvspan(*detection.sample_x, color="tab:orange", alpha=0.15)
        if detection.areas is not None:
            for region in detection.areas.real():
                start, stop = region.x
                ax.axvspan(start, stop, color="tab:green", alpha=0.25)
        ax.set_xlim(0, columns.size)
    axes[0].set_xlim(0, columns.size)
    return axes


def save_background_detection(detection, path) -> None:
    """Write `show_background_detection` to an image file."""
    plt = _pyplot()
    figure, axes = plt.subplots(3, 1, figsize=(14, 11),
                                gridspec_kw={"height_ratios": [3, 1, 1]})
    show_background_detection(detection, axes=axes)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def show_sweep(previews: dict, *, columns: int = 5, best: float | None = None,
               cmap: str = "gray",
               crop: tuple[int, int] | None = None):
    """Show each candidate's preview slice, labelled with its value."""
    plt = _pyplot()

    if not previews:
        raise ValueError("no previews to show; the sweep produced nothing")

    values = sorted(previews)
    rows = (len(values) + columns - 1) // columns
    figure, axes = plt.subplots(rows, min(columns, len(values)),
                                figsize=(4 * min(columns, len(values)), 4 * rows),
                                squeeze=False)

    for position, value in enumerate(values):
        ax = axes[position // columns][position % columns]
        image = previews[value]
        if crop is not None:
            middle_y, middle_x = image.shape[0] // 2, image.shape[1] // 2
            half = crop[0] // 2
            image = image[max(0, middle_y - half):middle_y + half,
                          max(0, middle_x - half):middle_x + half]
        low, high = _percentile_limits(image)
        ax.imshow(image, cmap=cmap, vmin=low, vmax=high)
        label = f"{value:g}"
        if best is not None and value == best:
            label += "  (chosen)"
            for spine in ax.spines.values():
                spine.set_edgecolor("red")
                spine.set_linewidth(3)
            ax.set_axis_on()
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.set_axis_off()
        ax.set_title(label)

    for position in range(len(values), rows * columns):
        axes[position // columns][position % columns].set_axis_off()

    figure.suptitle("Pick the sharpest", fontsize=14)
    figure.tight_layout()
    return figure


def show_channels(layout, index: int = 0, cmap: str = "gray",
                  channels: Sequence[str] = (
        "attenuation", "T", "dx", "dy", "Int_q")):
    """Show one projection in every channel a run produced."""
    plt = _pyplot()
    from mobato.io.writers import read_tiff

    found = [(name, layout.path(name, index)) for name in channels]
    found = [(name, path) for name, path in found if path.exists()]
    if not found:
        raise FileNotFoundError(
            f"none of {', '.join(channels)} exist for projection {index}")

    figure, axes = plt.subplots(1, len(found), figsize=(5 * len(found), 5),
                                squeeze=False)
    for position, (name, path) in enumerate(found):
        image = read_tiff(path)
        ax = axes[0][position]
        low, high = _percentile_limits(image)
        ax.imshow(image, cmap=cmap, vmin=low, vmax=high)
        ax.set_title(f"{name}  {image.shape[1]}x{image.shape[0]}")
        ax.set_axis_off()
    figure.suptitle(f"Projection {index}")
    figure.tight_layout()
    return figure


def show_slice(path: str | Path, *, title: str | None = None,
               cmap: str = "gray", ax=None):
    """Show one reconstructed slice."""
    plt = _pyplot()
    from mobato.io.writers import read_tiff

    image = read_tiff(path)
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 9))
    low, high = _percentile_limits(image)
    ax.imshow(image, cmap=cmap, vmin=low, vmax=high)
    ax.set_title(title or Path(path).name)
    ax.set_axis_off()
    return ax
