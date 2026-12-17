"""The retrieval backend contract.

A backend takes a sample stack and a matching reference stack and returns
one array per signal. Loading, flat matching, parallelism, writing and
resuming are done by the pipeline.
"""

from __future__ import annotations

from typing import Any, ClassVar, Protocol, runtime_checkable

from numpy.typing import NDArray

#: Signals the pipeline knows how to write and post-process. Others are passed
#: to the writer unchanged.
KNOWN_SIGNALS = ("dx", "dy", "T", "df", "f")


@runtime_checkable
class RetrievalBackend(Protocol):
    """Extracts signals from a modulator-stepped sample/reference pair."""

    name: ClassVar[str]
    #: Signals this backend produces, e.g. ("dx", "dy", "T", "df", "f").
    signals: ClassVar[tuple[str, ...]]

    def __call__(self, sample: NDArray, reference: NDArray,
                 **params: Any) -> dict[str, NDArray]:
        """Both inputs are (n_steps, Y, X). Returns {signal: (Y, X)}."""


class RetrievalBackendBase:
    """Convenience base: validates the inputs every backend cares about."""

    name: ClassVar[str] = ""
    signals: ClassVar[tuple[str, ...]] = KNOWN_SIGNALS

    #: Whether the backend needs the scan's geometry (energy, pixel size,
    #: propagation distance), passed as `geometry=` only if set.
    needs_geometry: ClassVar[bool] = False

    #: Whether the output directory includes the analysis window (`umpa_w3`)
    #: or only the backend name (`mist_evolving`).
    uses_window: ClassVar[bool] = True

    #: Output ranges for this backend's channels, over the writer's defaults;
    #: `None` disables clipping for a channel.
    clip: ClassVar[dict[str, tuple[float, float] | None]] = {}

    #: Whether the backend's install steps need a GPU node.
    install_on_gpu: ClassVar[bool] = False
    #: The channel a dark-field volume is reconstructed from, and whether -ln
    #: is taken: UMPA's `df` is a ratio of visibilities, a diffusion
    #: coefficient (MIST, LCS) is a line integral already.
    darkfield_channel: ClassVar[str] = "df"
    darkfield_log: ClassVar[bool] = True

    @classmethod
    def missing(cls, environment: str | None = None) -> str | None:
        """What the backend needs and `environment` (a prefix; this one by
        default) lacks, or None when it can run there."""
        return None

    @classmethod
    def install_script(cls, environment: str) -> str | None:
        """Shell commands installing what `missing` reports, into
        `environment`; None if there is nothing to install."""
        return None

    def check_inputs(self, sample: NDArray, reference: NDArray) -> None:
        if sample.ndim != 3:
            raise ValueError(
                f"sample must be (n_steps, Y, X), got shape {sample.shape}")
        if sample.shape != reference.shape:
            # Usually a step-slicing or flat-matching error upstream.
            raise ValueError(
                f"sample {sample.shape} and reference {reference.shape} "
                f"must have the same shape")
        if sample.shape[0] < 2:
            raise ValueError(
                f"need at least 2 modulator steps, got {sample.shape[0]}")

    def __call__(self, sample: NDArray, reference: NDArray,
                 **params: Any) -> dict[str, NDArray]:
        raise NotImplementedError
