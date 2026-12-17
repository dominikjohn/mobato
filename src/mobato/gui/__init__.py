"""mobato's graphical interfaces.

Qt windows, listed in `APPS` and started with `launch` (or `./mobato` from
the repository), need `mobato[gui]`. `BeamtimeBrowser` is the notebook panel
and needs `mobato[notebook]`.
"""

from __future__ import annotations

from mobato.gui.notebook import STAGE_COLOURS, BeamtimeBrowser, show_beamtime

#: Qt windows by name: (module, factory, one-line description). The factory
#: takes the parsed command-line arguments and returns a QWidget.
APPS = {
    "beamtime": ("mobato.gui.beamtime", "create",
                 "a beamtime's scans, their status, and the next step"),
}


def launch(argv: list[str] | None = None) -> int:
    """Start a Qt window; see `mobato.gui.app.main`."""
    from mobato.gui.app import main
    return main(argv)


__all__ = ["APPS", "BeamtimeBrowser", "STAGE_COLOURS", "launch",
           "show_beamtime"]
