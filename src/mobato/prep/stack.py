"""Turning a loader and a config into the (sample, reference) stacks a backend
takes.

`Preparer` holds what is built once per scan - the averaged dark and the
eigenflat bases - and passes it to workers through the executor's `shared`.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.typing import NDArray

from mobato.config import PrepConfig
from mobato.loaders.base import ScanLoader
from mobato.prep.cache import EigenflatCache
from mobato.prep.eigenflats import EigenflatBasis, eigenflats
from mobato.prep.frames import (apply_intensity_scale, average_darks,
                                clamp_positive, correct_bad_pixels, correct_frames)
from mobato.prep.matching import background_mask, design_matrix, match_stack

logger = logging.getLogger(__name__)

#: The flat group whose eigenflats are also written as TIFFs.
PREVIEW_GROUP = 0

#: Most threads used for the flat bad-pixel correction. Each holds about five
#: frame-sized temporaries, about 0.5 GB at 20 MP.
MAX_FLAT_THREADS = 16


def flat_threads(n_flats: int) -> int:
    """Threads for the flat bad-pixel correction: the cores this process may
    use (the SLURM allocation on a cluster), at most `MAX_FLAT_THREADS`."""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        cores = os.cpu_count() or 1
    return max(1, min(cores, MAX_FLAT_THREADS, n_flats))


@dataclasses.dataclass(frozen=True)
class ProjectionStack:
    """One projection, ready for retrieval.

    `sample` and `reference` are both (n_steps, Y, X), with the same
    corrections applied to both.
    """

    index: int
    sample: NDArray
    reference: NDArray
    #: Eigenflat weights per step, or None when plain mean flats were used.
    weights: NDArray | None = None

    @property
    def n_steps(self) -> int:
        return int(self.sample.shape[0])

    @property
    def transmission(self) -> NDArray:
        """Mean sample over mean reference: a quick attenuation image."""
        return self.sample.mean(axis=0) / self.reference.mean(axis=0)


@dataclasses.dataclass
class Preparer:
    """Builds `ProjectionStack`s for a scan.

    Construct once per scan, call `prepare(index)` per projection.
    """

    loader: ScanLoader
    config: PrepConfig
    dark: NDArray | None = None
    bases: list[EigenflatBasis] | None = None
    mean_flats: NDArray | None = None
    mask: NDArray | None = None
    #: Per-basis design matrices for the background fit, built once per scan.
    designs: list[NDArray] | None = None

    @staticmethod
    def _clip(config: PrepConfig, frames: NDArray) -> NDArray:
        """Crop away unilluminated detector area.

        Applied identically to projections, flats and darks.
        """
        return frames if config.clip is None else config.clip.apply(frames)

    @staticmethod
    def _flat_blocks(loader: ScanLoader, config: PrepConfig,
                     n_flats: int) -> tuple[bool, int | None]:
        """Whether to split the flats into before/after blocks, and where.

        The config says whether to split; the loader says where the boundary
        is. A scan with one block is never split.
        """
        if not config.split_flats:
            return False, None

        middle = loader.flat_split_index()
        if middle is None:
            # The loader cannot tell; assume the midpoint.
            return True, None

        if middle in (0, n_flats):
            logger.info(
                "the scan records a single block of %d flats, so there is no "
                "before/after drift to model; decomposing them as one block",
                n_flats)
            return False, None

        if middle != n_flats // 2:
            logger.info(
                "flats split %d before / %d after, not at the midpoint",
                middle, n_flats - middle)
        return True, middle

    @classmethod
    def group_flats(cls, loader: ScanLoader, config: PrepConfig, dark: NDArray,
                    group: int, count: int | None = None) -> NDArray:
        """One flat group, cropped, dark-subtracted, normalised by the ring
        current like the projections, and with bad pixels replaced:
        (n_flats, Y, X). With `count`, only that many flats, evenly spread.

        Groups are read one at a time to bound memory.
        """
        indices = None
        if count is not None:
            sample = getattr(loader, "read_flats_sample", None)
            if sample is None:
                from mobato.loaders.base import ScanLoaderBase
                indices, raw = ScanLoaderBase.read_flats_sample(loader, group,
                                                                count)
            else:
                indices, raw = sample(group, count)
        else:
            raw = loader.read_flats(group)
        flats = cls._clip(config, np.asarray(raw, dtype=np.float32))
        # Explicit check, for an error that names the group.
        if flats.shape[-2:] != np.shape(dark):
            raise ValueError(
                f"flat group {group} has frame shape {flats.shape[-2:]} but "
                f"the dark is {np.shape(dark)}; flats, darks and projections "
                f"are combined pixel for pixel, so they cannot differ")
        flats = flats - dark
        if config.beam_current_correction:
            scale = getattr(loader, "flat_intensity_scale", lambda g: None)(group)
            if scale is not None and indices is not None:
                scale = np.asarray(scale)[indices]
            flats = apply_intensity_scale(flats, scale)
        flats = clamp_positive(flats)
        if config.flat_bad_pixel_threshold > 0:
            started = time.monotonic()
            threads = flat_threads(flats.shape[0])

            def correct(frame: NDArray) -> NDArray:
                return correct_bad_pixels(frame, config.flat_bad_pixel_threshold,
                                          config.flat_saturation)

            # The median filter releases the GIL, so threads share the cores
            # without copying the flats.
            with ThreadPoolExecutor(threads) as pool:
                flats = np.stack(list(pool.map(correct, flats)))
            logger.info("group %d: bad pixels in %d flats corrected on %d "
                        "thread(s) in %.1fs", group, flats.shape[0], threads,
                        time.monotonic() - started)
        return flats.astype(np.float32)

    @classmethod
    def decompose_group(cls, loader: ScanLoader, config: PrepConfig,
                        dark: NDArray, group: int) -> EigenflatBasis:
        """Read one flat group and decompose it.

        The unit of work of the `prepare` stage.
        """
        flats = cls.group_flats(loader, config, dark, group)
        split, middle = cls._flat_blocks(loader, config, flats.shape[0])
        started = time.monotonic()
        basis = eigenflats(flats, n_components=config.n_components,
                           split=split, middle=middle)
        logger.info("group %d: %d flats -> %d components in %.1fs",
                    group, flats.shape[0], basis.n_components,
                    time.monotonic() - started)
        return basis

    @classmethod
    def _build_bases(cls, loader: ScanLoader, config: PrepConfig,
                     dark: NDArray,
                     cache: EigenflatCache | None) -> list[EigenflatBasis]:
        """Every group's basis, from the cache where possible.

        Groups missing from the cache are decomposed and, with a cache, saved.
        """
        n_groups = loader.n_flat_groups
        started = time.monotonic()
        bases: list[EigenflatBasis] = []
        read = 0
        for group in range(n_groups):
            if cache is not None and cache.has(group):
                bases.append(cache.read(group))
                read += 1
                continue
            basis = cls.decompose_group(loader, config, dark, group)
            if cache is not None:
                cache.write(group, basis)
            bases.append(basis)

        # The first group's mean flat and components as TIFFs, to look at.
        if cache is not None and bases and not cache.has_preview(PREVIEW_GROUP):
            cache.write_preview(PREVIEW_GROUP, bases[PREVIEW_GROUP])

        logger.info("eigenflats: %d group(s), %d read from cache, %d computed "
                    "in %.1fs", n_groups, read, n_groups - read,
                    time.monotonic() - started)
        return bases

    @classmethod
    def _build_mean_flats(cls, loader: ScanLoader, config: PrepConfig,
                          dark: NDArray) -> NDArray:
        """Per-group mean flats, reading one group at a time."""
        means = [cls.group_flats(loader, config, dark, group).mean(axis=0)
                 for group in range(loader.n_flat_groups)]
        return np.stack(means)

    @classmethod
    def build(cls, loader: ScanLoader, config: PrepConfig, *,
              cache: EigenflatCache | None = None) -> "Preparer":
        """Read the darks and flats and build the eigenflat bases.

        With `cache`, groups already decomposed are read from disk.
        """
        preparer = cls(loader=loader, config=config)
        preparer.dark = average_darks(cls._clip(config, loader.read_darks()))
        logger.info("dark: mean %.1f over %s", preparer.dark.mean(), preparer.dark.shape)

        if config.use_eigenflats:
            preparer.bases = cls._build_bases(loader, config, preparer.dark, cache)
            frame_shape = preparer.bases[0].frame_shape
            # Groups are read separately, so check they share a frame shape.
            shapes = {basis.frame_shape for basis in preparer.bases}
            if len(shapes) > 1:
                raise ValueError(
                    f"the flat groups have differing frame shapes "
                    f"{sorted(shapes)}; they are combined pixel for pixel with "
                    f"the projections, so they cannot differ")
        else:
            logger.info("eigenflats disabled; using plain mean flats")
            preparer.mean_flats = cls._build_mean_flats(loader, config, preparer.dark)
            frame_shape = tuple(preparer.mean_flats.shape[-2:])

        preparer.mask = background_mask(frame_shape, config.background)
        logger.info("background mask covers %d pixels of %s",
                    int(preparer.mask.sum()), frame_shape)
        if config.background_min_flat_over_dark > 1:
            preparer.mask = cls._enough_counts(preparer, config)

        if preparer.bases is not None:
            # Built once per scan rather than once per projection.
            started = time.monotonic()
            preparer.designs = [design_matrix(basis, preparer.mask)
                                for basis in preparer.bases]
            total = sum(design.nbytes for design in preparer.designs)
            logger.info("background design matrices: %d x %s, %.1f GB, in %.1fs",
                        len(preparer.designs), preparer.designs[0].shape,
                        total / 1e9, time.monotonic() - started)
        return preparer

    @staticmethod
    def _enough_counts(preparer: "Preparer", config: PrepConfig) -> np.ndarray:
        """The background mask without the pixels whose flat, in any group,
        is less than `background_min_flat_over_dark` times the dark: their
        counts are mostly dark current."""
        level = float(np.median(preparer.dark))
        # The flats are dark-subtracted: F times the dark is (F - 1) above it.
        factor = config.background_min_flat_over_dark
        floor = (factor - 1.0) * level
        means = ([basis.mean for basis in preparer.bases]
                 if preparer.bases is not None else list(preparer.mean_flats))
        lowest = np.asarray(means[0], dtype=np.float32)
        for mean in means[1:]:
            lowest = np.minimum(lowest, mean)
        mask = preparer.mask & (lowest >= floor)
        total, kept = int(preparer.mask.sum()), int(mask.sum())
        if kept == 0:
            raise ValueError(
                f"no pixel of the background areas has a flat of {factor:g} "
                f"times the dark ({level:.0f}); move the areas onto brighter "
                f"beam, or lower prep.background_min_flat_over_dark")
        logger.info("background: %d of %d pixels left out, their flat less than "
                    "%g times the dark of %.0f", total - kept, total, factor,
                    level)
        if kept < total / 2:
            logger.warning("more than half of the background areas has too few "
                           "counts over the dark current; the flat fit rests on "
                           "%d pixels", kept)
        return mask

    def prepare(self, index: int) -> ProjectionStack:
        """Load one projection and build its matching reference."""
        raw = self._clip(self.config, self.loader.read_projection(index))
        corrections = self.loader.corrections(index)

        sample = correct_frames(
            raw,
            dark=self.dark,
            intensity_scale=(corrections.intensity_scale
                             if self.config.beam_current_correction else None),
            bad_pixel_threshold=self.config.bad_pixel_threshold,
        )

        # The flat group for each frame: one per step, or alternating sets
        # for an interlaced scan.
        groups = list(self.loader.flat_steps_for(index))

        if self.bases is not None:
            assert self.mask is not None
            designs = (None if self.designs is None
                       else [self.designs[g] for g in groups])
            reference, weights = match_stack(
                sample, [self.bases[g] for g in groups], self.mask, designs)
        else:
            assert self.mean_flats is not None
            reference = self.mean_flats[groups].astype(sample.dtype)
            weights = None

        return ProjectionStack(index=index, sample=sample,
                               reference=reference, weights=weights)

    def shared(self) -> dict:
        """The constant state to broadcast to workers via `Executor.map`."""
        return {"preparer": self}
