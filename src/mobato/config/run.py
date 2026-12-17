"""The configuration sections that make up a mobato run."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, ClassVar, Literal

from mobato.config.base import ConfigBase, ConfigError
from mobato.config.regions import BackgroundAreas, Region


@dataclasses.dataclass(frozen=True)
class ScanConfig(ConfigBase):
    """Which data to process, and which beamline plugin reads it."""

    loader: str = ""
    path: Path = Path()
    name: str = ""
    #: Loader-specific knobs, passed through to the plugin untouched.
    options: dict[str, Any] = dataclasses.field(default_factory=dict)

    def missing(self) -> list[str]:
        # Checked when a run starts, so a config can be built up field by field.
        return [name for name in ("loader", "name") if not getattr(self, name)]


@dataclasses.dataclass(frozen=True)
class GeometryConfig(ConfigBase):
    """Acquisition geometry.

    A field left as None is taken from the scan's metadata; a value overrides
    it, e.g. where the NeXus file records a placeholder.
    """

    energy_ev: float | None = None
    pixel_size_m: float | None = None
    propagation_distance_m: float | None = None
    max_angle_deg: float | None = None
    n_projections: int | None = None

    def validate(self) -> None:
        for name in ("energy_ev", "pixel_size_m", "propagation_distance_m"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ConfigError(f"must be positive, got {value}", name)
        if self.n_projections is not None and self.n_projections < 1:
            raise ConfigError("must be at least 1", "n_projections")


@dataclasses.dataclass(frozen=True)
class PrepConfig(ConfigBase):
    """Turning raw frames into (sample, reference) stacks ready for retrieval."""

    background: BackgroundAreas = dataclasses.field(default_factory=BackgroundAreas)
    #: Crop applied to every raw frame, to drop unilluminated detector area.
    clip: Region | None = None
    #: PCA components kept per flat block. With `split_flats` a basis holds two
    #: blocks, i.e. twice this many full-frame components per modulator step.
    n_components: int = 15
    #: Decompose the flats taken before and after the scan as separate blocks,
    #: since the beam drifts between them. A scan with flats on one side only
    #: is always one block.
    split_flats: bool = True
    #: Fit eigenflats to each projection. False falls back to plain mean flats.
    use_eigenflats: bool = True
    #: Normalise each frame by the ring current recorded alongside it.
    beam_current_correction: bool = True
    #: Pixels of the background areas are left out of the flat fit where the
    #: flat, in counts, is less than this many times the dark: their counts
    #: are mostly dark current. 1 or less keeps every pixel of the areas.
    background_min_flat_over_dark: float = 2.0
    #: Relative threshold for dead/hot pixel correction; 0 disables it.
    bad_pixel_threshold: float = 0.0
    #: The same for the flats, applied before the eigenflat decomposition:
    #: the lowest fraction of pixels relative to their 5x5 median, and pixels
    #: above `flat_saturation`, are replaced by the median. 0 disables it.
    flat_bad_pixel_threshold: float = 0.001
    flat_saturation: float = 4000.0
    #: Keep each flat group's eigenflat basis on disk and reuse it, so it is
    #: computed once per scan rather than once per process. The `prepare`
    #: stage writes this cache.
    cache_eigenflats: bool = True

    def validate(self) -> None:
        if self.n_components < 1:
            raise ConfigError("must be at least 1", "n_components")
        if not 0.0 <= self.bad_pixel_threshold < 1.0:
            raise ConfigError("must be in [0, 1)", "bad_pixel_threshold")
        if self.background_min_flat_over_dark < 0:
            raise ConfigError("must be non-negative", "background_min_flat_over_dark")

    @classmethod
    def from_dict(cls, data):
        # Older configs use `background_min_above_dark` (the flat this many
        # darks above the dark): the same rule as a factor less one.
        if isinstance(data, dict) and "background_min_above_dark" in data:
            data = dict(data)
            old = data.pop("background_min_above_dark")
            data.setdefault("background_min_flat_over_dark", float(old) + 1.0)
        return super().from_dict(data)
        if not 0.0 <= self.flat_bad_pixel_threshold < 1.0:
            raise ConfigError("must be in [0, 1)", "flat_bad_pixel_threshold")


@dataclasses.dataclass(frozen=True)
class RetrievalConfig(ConfigBase):
    """Which modulation-based retrieval backend to run, and how."""

    backend: str = "umpa"
    #: Full analysis window in pixels, odd: 3 means 3x3. Backends convert it
    #: to their own convention.
    window: int = 3
    #: Fit the darkfield/scattering channel as well.
    darkfield: bool = True
    #: Backend-specific parameters, passed through untouched.
    params: dict[str, Any] = dataclasses.field(default_factory=dict)
    #: Output directory name, overriding the one derived from the backend and
    #: window. Keeps apart runs that differ only in `params`.
    subdir: str | None = None

    def validate(self) -> None:
        if not self.backend:
            raise ConfigError("a backend name is required", "backend")
        if self.window < 1:
            raise ConfigError("must be at least 1", "window")
        if self.window % 2 == 0:
            raise ConfigError(
                f"must be an odd full window size (3, 5, 7, ...), got {self.window}. "
                f"Note this is the full window, not the half-width: pass 3 for a "
                f"half-width of 1.", "window")

    @property
    def half_width(self) -> int:
        """The half-width form (`w`) that UMPA and similar backends take."""
        return (self.window - 1) // 2


@dataclasses.dataclass(frozen=True)
class PostConfig(ConfigBase):
    """Post-processing of the retrieved signals."""

    #: Phase integration method, or None to skip integration entirely.
    integration: str | None = "fourier"
    #: Interpolate over pixels whose UMPA residual exceeds this percentile.
    residual_percentile: float = 99.0
    #: Polynomial order of the background ramp correction.
    ramp_order: int = 1
    params: dict[str, Any] = dataclasses.field(default_factory=dict)

    def validate(self) -> None:
        if not 0 < self.residual_percentile <= 100:
            raise ConfigError("must be in (0, 100]", "residual_percentile")
        if self.ramp_order < 0:
            raise ConfigError("must be non-negative", "ramp_order")


@dataclasses.dataclass(frozen=True)
class StitchConfig(ConfigBase):
    """Joining opposing projections of an off-axis 360 degree scan."""

    enabled: bool = False
    #: Displacement between the two half-projections, in detector pixels:
    #: twice the rotation-axis shift. See mobato.recon.stitch.StitchGeometry.
    offset_px: float | None = None
    #: Channels to stitch. Differential channels are levelled and dx is
    #: sign-flipped when mirrored; T and df are joined as they are.
    channels: tuple[str, ...] = ("dx", "dy")
    #: Swap which half is placed unflipped; mirrors the joined projection.
    mirrored: bool = False
    #: The side of the frame the rotation axis is near, where the halves
    #: overlap: "left", or "right" when the sample runs off the right edge.
    axis_side: Literal["left", "right"] = "left"
    #: Ramp the weighting across the overlap instead of averaging abruptly.
    blend: bool = False
    #: Levelling of the halves before joining: "air" from each half's outer
    #: air strip; "overlap" also sets the dx offset of each half per row so
    #: that the halves agree in the overlap and each joined row sums to zero
    #: (mobato.recon.stitch.level_by_overlap).
    levelling: Literal["air", "overlap"] = "overlap"
    #: Degrees between consecutive projections. Taken from the scan metadata
    #: when unset.
    angle_step_deg: float | None = None

    def validate(self) -> None:
        if self.offset_px is not None and self.offset_px < 0:
            raise ConfigError(
                "must be non-negative; set axis_side for an axis on the "
                "other side", "offset_px")
        if self.angle_step_deg is not None and self.angle_step_deg <= 0:
            raise ConfigError("must be positive", "angle_step_deg")
        if self.enabled and not self.channels:
            raise ConfigError("at least one channel is required", "channels")

    def missing(self) -> list[str]:
        return ["offset_px"] if self.enabled and self.offset_px is None else []


@dataclasses.dataclass(frozen=True)
class PaganinConfig(ConfigBase):
    """Paganin's filter on the step-mean transmission, for one material:
    a run of its own, e.g. `tie_db250`, whose T is reconstructed as the
    attenuation. See `mobato.pipeline.paganin`."""

    enabled: bool = False
    #: The run directory whose `attenuation` (mean over the modulator steps)
    #: is filtered, e.g. `umpa_w3`.
    source: str | None = None
    #: The filter's delta/beta; for a stain, the contrast to the bulk.
    delta_beta: float | None = None
    #: What delta/beta was computed for, if not typed in; for the record.
    stain: str | None = None
    bulk: str | None = None
    #: Divide each projection by its mean over the background areas first.
    normalise: bool = True
    #: Fraction of each side padded by reflection before filtering.
    pad: float = 0.25

    def validate(self) -> None:
        if self.delta_beta is not None and self.delta_beta < 0:
            raise ConfigError("must not be negative", "delta_beta")
        if not 0 <= self.pad <= 1:
            raise ConfigError("must be between 0 and 1", "pad")


@dataclasses.dataclass(frozen=True)
class BinConfig(ConfigBase):
    """Binned copies of projections or volumes, written beside the originals.

    Separate from `recon.binning`, which bins projections only on their way
    into the reconstruction. A factor of 1 turns either off.
    """

    #: Bin the retrieved projection channels by this factor.
    projections: int = 1
    #: Bin the reconstructed volume by this factor, along all three axes.
    volume: int = 1
    #: Projection channels to bin. Empty means every channel present.
    channels: tuple[str, ...] = ()
    #: How to combine a block: `mean`, or `sum` for counts.
    method: Literal["mean", "sum"] = "mean"

    @property
    def enabled(self) -> bool:
        return self.projections > 1 or self.volume > 1

    def validate(self) -> None:
        for name in ("projections", "volume"):
            if getattr(self, name) < 1:
                raise ConfigError("must be at least 1", name)


@dataclasses.dataclass(frozen=True)
class ReconConfig(ConfigBase):
    """Turning projections into a volume."""

    enabled: bool = False
    backend: str = "cil_fbp"
    #: Channel to reconstruct - the integrated phase by default.
    channel: str = "Int_q"
    #: Rotation-axis displacement from the detector centre, in pixels. Usually
    #: 0 for a stitched scan.
    axis_shift_px: float = 0.0
    #: Bin projections by this factor before reconstructing.
    binning: int = 1
    #: Read and reconstruct this many (binned) detector rows at a time, to
    #: bound memory. None sizes the blocks to fit about 32 GB, projections
    #: and slices together.
    chunk_rows: int | None = None
    #: Detector rows to reconstruct, as (start, stop). None does all of them.
    rows: tuple[int | None, int | None] | None = None
    #: CIL's RingRemover on the sinograms (wavelet-Fourier, Münch et al.).
    ring_removal: bool = False
    #: The Moosmann ring filter on the projections, as in the DESY
    #: scripts: the pattern of the mean projection, from median filters of
    #: `ring_filter_kernels`, corrections above `ring_filter_max` left out.
    ring_filter_jm: bool = False
    ring_filter_kernels: tuple[int, ...] = (3, 5, 13)
    ring_filter_max: float = 0.03
    #: Write reconstructions of a phase channel (`Int_q`, `phase`) as
    #: electron density in 1/nm^3, relative to the background. False keeps
    #: the backprojected phase per metre, k * delta in 1/m.
    electron_density: bool = True
    params: dict[str, Any] = dataclasses.field(default_factory=dict)

    def validate(self) -> None:
        if not self.backend:
            raise ConfigError("a backend name is required", "backend")
        if self.binning < 1:
            raise ConfigError("must be at least 1", "binning")
        if self.chunk_rows is not None and self.chunk_rows < 1:
            raise ConfigError("must be at least 1", "chunk_rows")


@dataclasses.dataclass(frozen=True)
class OutputConfig(ConfigBase):
    """Where results go and in what form."""

    writer: str = "tiff"
    #: Results root. None means the raw data's parent, which holds processed/
    #: and scratch_cc/ at DESY.
    root: Path | None = None
    #: Per-channel (low, high) clipping applied before writing. None disables
    #: clipping for a channel.
    clip: dict[str, Any] = dataclasses.field(default_factory=dict)
    #: The resume check skips channels already on disk and at least this
    #: large. 0 accepts any non-empty file.
    min_valid_bytes: int = 0

    def validate(self) -> None:
        if not self.writer:
            raise ConfigError("a writer name is required", "writer")
        if self.min_valid_bytes < 0:
            raise ConfigError("must be non-negative", "min_valid_bytes")


@dataclasses.dataclass(frozen=True)
class ExecutionConfig(ConfigBase):
    """How the work is spread out.

    `executor` sets the parallelism within one process; the task database
    divides work between processes, such as SLURM array tasks.
    """

    executor: Literal["serial", "process", "ray"] = "serial"
    #: Worker count; None lets the backend decide from the machine.
    workers: int | None = None
    #: Extra passes to pick up projections that failed the first time.
    retries: int = 2
    #: Coordinate work across processes/nodes through the shared task database.
    use_task_db: bool = True
    #: How long `prepare` waits, in seconds, for other processes to finish the
    #: flat groups it did not decompose itself; retrieval needs all of them.
    #: 0 disables the wait.
    wait_for_peers_s: int = 3600

    def validate(self) -> None:
        if self.workers is not None and self.workers < 1:
            raise ConfigError("must be at least 1", "workers")
        if self.retries < 0:
            raise ConfigError("must be non-negative", "retries")
        if self.wait_for_peers_s < 0:
            raise ConfigError("must be non-negative", "wait_for_peers_s")


@dataclasses.dataclass(frozen=True)
class RunConfig(ConfigBase):
    """A complete mobato run: everything needed to go from raw data to results."""

    scan: ScanConfig = dataclasses.field(default_factory=ScanConfig)
    geometry: GeometryConfig = dataclasses.field(default_factory=GeometryConfig)
    prep: PrepConfig = dataclasses.field(default_factory=PrepConfig)
    retrieval: RetrievalConfig = dataclasses.field(default_factory=RetrievalConfig)
    post: PostConfig = dataclasses.field(default_factory=PostConfig)
    stitch: StitchConfig = dataclasses.field(default_factory=StitchConfig)
    recon: ReconConfig = dataclasses.field(default_factory=ReconConfig)
    paganin: PaganinConfig = dataclasses.field(default_factory=PaganinConfig)
    bin: BinConfig = dataclasses.field(default_factory=BinConfig)
    output: OutputConfig = dataclasses.field(default_factory=OutputConfig)
    execution: ExecutionConfig = dataclasses.field(default_factory=ExecutionConfig)

    #: Fields a stage does not need, within the sections it depends on.
    #: Decomposing the flats does not use the background areas, so `prepare`
    #: can run before they are chosen.
    STAGE_EXEMPTIONS: ClassVar[dict[str, tuple[str, ...]]] = {
        "prepare": ("prep.background.",),
    }

    #: The config sections each stage depends on.
    STAGE_REQUIREMENTS: ClassVar[dict[str, tuple[str, ...]]] = {
        "prepare": ("scan", "prep"),
        "retrieve": ("scan", "prep"),
        "stitch": ("scan", "stitch"),
        "integrate": ("scan", "prep"),
        "reconstruct": ("scan", "recon"),
        "paganin": ("scan", "paganin"),
        "bin": ("scan",),
    }

    def missing_for(self, stage: str) -> list[str]:
        """Required fields still unset among the sections `stage` uses."""
        try:
            sections = self.STAGE_REQUIREMENTS[stage]
        except KeyError:
            raise ConfigError(
                f"unknown stage {stage!r}; expected one of "
                f"{', '.join(self.STAGE_REQUIREMENTS)}") from None
        exempt = self.STAGE_EXEMPTIONS.get(stage, ())
        found: list[str] = []
        for name in sections:
            section = getattr(self, name)
            found.extend(f"{name}.{field}" for field in section.missing())
        return [field for field in found if not field.startswith(exempt)]

    def check_complete_for(self, stage: str) -> None:
        """Raise if anything `stage` needs is unset."""
        missing = self.missing_for(stage)
        if missing:
            raise ConfigError(
                f"{stage} is missing: {', '.join(missing)}")

    @property
    def results_subdir(self) -> str:
        """Directory name for this run's results, e.g. ``umpa_w3``.

        The backend name, plus the full window for backends that have one.
        `retrieval.subdir` overrides it.
        """
        if self.retrieval.subdir:
            return self.retrieval.subdir
        if not _backend_uses_window(self.retrieval.backend):
            return self.retrieval.backend
        return f"{self.retrieval.backend}_w{self.retrieval.window}"


def _backend_uses_window(name: str) -> bool:
    """Whether `name`'s analysis window belongs in the directory name.

    Looked up in the registry. An unregistered backend keeps the window, so a
    config can be read where its backend is not installed.
    """
    from mobato.retrieval import get_backend_class
    try:
        return bool(getattr(get_backend_class(name), "uses_window", True))
    except Exception:  # noqa: BLE001
        return True
