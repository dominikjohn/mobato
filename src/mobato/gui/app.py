"""Starts one of the Qt windows in `mobato.gui.APPS`.

    python -m mobato.gui [app] [arguments]

The app defaults to `beamtime`. Each app module provides
`add_arguments(parser)` and `create(args) -> QWidget`.
"""

from __future__ import annotations

import argparse
import importlib
import os
import signal
import sys
from typing import Callable

from mobato.gui import APPS


def split_app(argv: list[str]) -> tuple[str, list[str]]:
    """(app name, its arguments); the first argument names the app if it is
    one, else the default app takes them all."""
    if argv and argv[0] in APPS:
        return argv[0], argv[1:]
    return "beamtime", argv


def _check_qt() -> None:
    try:
        import qtpy  # noqa: F401
        from qtpy import QtWidgets  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - qtpy raises its own types
        raise SystemExit(
            f"the mobato GUI needs Qt: python -m pip install 'mobato[gui]'\n"
            f"  ({type(exc).__name__}: {exc})") from None


def run(create: Callable[[], object], name: str = "mobato") -> int:
    """Create the application, show the window `create` returns, run."""
    _check_qt()
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    from mobato.gui import style

    if hasattr(Qt, "AA_EnableHighDpiScaling"):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(name)
    app.setOrganizationName("mobato")
    style.apply(app)
    # Qt's event loop gives Python no chance to handle Ctrl+C; quit at once.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    window = create()
    _keep_running_on_errors(window)
    window.show()
    code = app.exec() if hasattr(app, "exec") else app.exec_()
    # Background reads (a detection, a listing) cannot be interrupted and
    # would hold the process open; SLURM jobs are not affected.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _keep_running_on_errors(window) -> None:
    """Report an exception raised in a button's or timer's handler, instead
    of PyQt's default for them, which aborts the whole program."""
    import traceback

    from qtpy.QtWidgets import QMessageBox

    reporting = []

    def report(kind, value, trace) -> None:
        if issubclass(kind, KeyboardInterrupt):
            sys.__excepthook__(kind, value, trace)
            return
        text = "".join(traceback.format_exception(kind, value, trace))
        sys.stderr.write(text)
        if reporting:
            return        # an error while showing an error
        reporting.append(True)
        try:
            if hasattr(window, "say"):
                window.say(f"error: {kind.__name__}: {value}", error=True)
            box = QMessageBox(window)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("Something went wrong")
            box.setText(f"{kind.__name__}: {value}")
            box.setInformativeText("The window keeps running; what you did "
                                   "last was not completed. The traceback is "
                                   "in the terminal and under Details.")
            box.setDetailedText(text)
            box.exec() if hasattr(box, "exec") else box.exec_()
        finally:
            reporting.clear()

    sys.excepthook = report


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] in (["-h"], ["--help"]):
        print(__doc__.strip())
        print("\napps:")
        for name, (_, _, description) in APPS.items():
            print(f"  {name:<12} {description}")
        print("\n`<app> --help` lists an app's arguments.")
        return 0

    name, rest = split_app(argv)
    module_name, factory, description = APPS[name]
    _check_qt()
    module = importlib.import_module(module_name)
    parser = argparse.ArgumentParser(prog=f"mobato {name}",
                                     description=description)
    module.add_arguments(parser)
    args = parser.parse_args(rest)
    return run(lambda: getattr(module, factory)(args), name=f"mobato {name}")
