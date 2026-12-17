"""A notebook panel listing a beamtime's scans and their processing status.

Needs ipywidgets (`mobato[notebook]`), imported lazily.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from mobato.status import ScanStatus, beamtime_status

logger = logging.getLogger(__name__)

#: Colour per stage.
STAGE_COLOURS = {
    "raw": "#9e9e9e",
    "retrieved": "#1e88e5",
    "stitched": "#00897b",
    "integrated": "#fb8c00",
    "reconstructed": "#43a047",
}


def _widgets():
    try:
        import ipywidgets
    except ImportError as exc:
        raise ImportError(
            "the browser needs ipywidgets: pip install 'mobato[notebook]'"
        ) from exc
    return ipywidgets


class BeamtimeBrowser:
    """Lists a beamtime's scans with their processing status.

    Selecting one sets `selected` and calls `on_select`, so a notebook can
    carry straight on with the chosen scan:

        browser = BeamtimeBrowser("/asap3/.../<beamtime>")
        browser.display()
        ...
        scan_name = browser.selected
    """

    def __init__(self, beamtime: str | Path, *, subdir: str = "umpa_w3",
                 on_select: Callable[[ScanStatus], None] | None = None,
                 open_scans: bool = True):
        self.beamtime = Path(beamtime)
        self.subdir = subdir
        self.on_select = on_select
        self.open_scans = open_scans
        self.statuses: list[ScanStatus] = []
        self.selected: str | None = None
        self.selected_status: ScanStatus | None = None
        self._built = False

    # -- data -------------------------------------------------------------- #

    def load(self) -> list[ScanStatus]:
        """Re-read the beamtime."""
        self.statuses = beamtime_status(
            self.beamtime, subdir=self.subdir, open_scans=self.open_scans)
        return self.statuses

    def summary(self) -> str:
        """One line per stage, with the number of scans at it."""
        if not self.statuses:
            return "no scans"
        tally: dict[str, int] = {}
        for status in self.statuses:
            tally[status.stage] = tally.get(status.stage, 0) + 1
        return "  ".join(f"{count} {stage}" for stage, count in tally.items())

    # -- widgets ----------------------------------------------------------- #

    def _row(self, status: ScanStatus):
        widgets = _widgets()

        button = widgets.Button(
            description=status.name[:44],
            tooltip=f"{status.name}\n{status.loader}\n{status.describe()}",
            layout=widgets.Layout(width="380px"))

        stage = widgets.HTML(
            f"<span style='color:{STAGE_COLOURS.get(status.stage, '#666')};"
            f"font-weight:600'>{status.symbol} {status.stage}</span>",
            layout=widgets.Layout(width="140px"))

        progress = widgets.FloatProgress(
            value=status.progress, min=0, max=1,
            bar_style={"reconstructed": "success", "raw": ""}.get(status.stage, "info"),
            layout=widgets.Layout(width="150px"))

        counts = widgets.HTML(
            f"<span style='color:#666;font-size:90%'>"
            f"{', '.join(str(c) for c in status.counts) or 'nothing yet'}"
            f"{'  ' + status.note if status.note else ''}</span>")

        def choose(_button, status=status):
            self.selected = status.name
            self.selected_status = status
            self._chosen.value = (
                f"<b>{status.name}</b> &nbsp; {status.loader} &nbsp; "
                f"<span style='color:{STAGE_COLOURS.get(status.stage)}'>"
                f"{status.stage}</span>")
            if self.on_select is not None:
                self.on_select(status)

        button.on_click(choose)
        return widgets.HBox([button, stage, progress, counts])

    def build(self):
        """Assemble the panel."""
        widgets = _widgets()
        self.load()

        self._chosen = widgets.HTML("<i>no scan selected</i>")
        header = widgets.HTML(
            f"<h4 style='margin:2px'>{self.beamtime}</h4>"
            f"<span style='color:#666'>{len(self.statuses)} scan(s) &nbsp; "
            f"{self.summary()}</span>")

        refresh = widgets.Button(description="Refresh", icon="refresh",
                                 layout=widgets.Layout(width="110px"))
        rows = widgets.VBox([self._row(status) for status in self.statuses]
                            or [widgets.HTML("<i>no scans found under raw/</i>")])

        def reload(_button):
            self.load()
            rows.children = tuple(self._row(status) for status in self.statuses)
            header.value = (
                f"<h4 style='margin:2px'>{self.beamtime}</h4>"
                f"<span style='color:#666'>{len(self.statuses)} scan(s) &nbsp; "
                f"{self.summary()}</span>")

        refresh.on_click(reload)

        self._built = True
        return widgets.VBox([
            widgets.HBox([header, refresh]),
            rows,
            widgets.HTML("<hr style='margin:6px 0'>"),
            self._chosen,
        ])

    def display(self):
        from IPython.display import display
        display(self.build())
        return self

    def _ipython_display_(self):
        self.display()


def show_beamtime(beamtime: str | Path, **kwargs) -> BeamtimeBrowser:
    """Build and display a browser in one call."""
    return BeamtimeBrowser(beamtime, **kwargs).display()
