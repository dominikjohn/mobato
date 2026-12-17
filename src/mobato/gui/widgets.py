"""Pieces shared by the mobato Qt windows."""

from __future__ import annotations

from typing import Callable

from qtpy.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from qtpy.QtWidgets import (QFrame, QHBoxLayout, QLabel, QProgressBar,
                            QPushButton, QToolButton, QVBoxLayout, QWidget)

from mobato.gui import style


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _Call(QRunnable):
    def __init__(self, function: Callable[[], object]):
        super().__init__()
        self.function = function
        self.signals = _Signals()

    def run(self) -> None:
        try:
            result = self.function()
        except Exception as exc:  # noqa: BLE001 - reported to the window
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.signals.done.emit(result)


_RUNNING: set[_Call] = set()


def in_background(function: Callable[[], object],
                  done: Callable[[object], None],
                  failed: Callable[[str], None]) -> None:
    """Run `function` on the thread pool; `done` or `failed` is called on the
    GUI thread."""
    call = _Call(function)
    call.setAutoDelete(False)
    _RUNNING.add(call)

    def finish(handler, value):
        _RUNNING.discard(call)
        handler(value)

    call.signals.done.connect(lambda result: finish(done, result))
    call.signals.failed.connect(lambda message: finish(failed, message))
    QThreadPool.globalInstance().start(call)


def section(text: str) -> QLabel:
    """A heading over a hairline."""
    label = QLabel(text)
    label.setObjectName("section")
    return label


def muted(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setObjectName("muted")
    label.setWordWrap(True)
    return label


def rgba(colour: str, alpha: float) -> str:
    """`#rrggbb` with an alpha, for a stylesheet."""
    red, green, blue = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red}, {green}, {blue}, {round(alpha * 255)})"


class Chip(QLabel):
    """A word in one colour, e.g. a status; plain text, no box."""

    def __init__(self, text: str = "", colour: str = style.MUTED):
        super().__init__(text)
        self.setObjectName("chip")
        self.set(text, colour)

    def set(self, text: str, colour: str) -> None:
        self.setText(text)
        self.setStyleSheet(f"color: {colour};")
        self.setVisible(bool(text))


def progress(fraction: float | None, colour: str = style.ACCENT, *,
             text: str = "", text_width: int = 0, busy: bool = False,
             margins: tuple[int, int] = (0, 8), stacked: bool = False) -> QWidget:
    """A thin bar, with a label before it, or above it when `stacked`, so
    both have the full width of a narrow column. `busy` animates a bar
    whose end is unknown; a None fraction without it draws no bar."""
    holder = QWidget()
    holder.setObjectName("form")
    if stacked:
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(margins[0], 3, margins[1], 5)
        layout.setSpacing(3)
    else:
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(margins[0], 0, margins[1], 0)
        layout.setSpacing(8)
    if text:
        label = QLabel(text)
        label.setObjectName("muted")
        if text_width:
            label.setFixedWidth(text_width)
        layout.addWidget(label)
    bar = QProgressBar()
    bar.setTextVisible(False)
    bar.setFixedHeight(4 if stacked else 6)
    bar.setStyleSheet(f"QProgressBar::chunk {{ background: {colour}; "
                      f"border-radius: 3px; }}")
    if busy and fraction is None:
        bar.setRange(0, 0)
    else:
        bar.setRange(0, 1000)
        bar.setValue(round(1000 * (fraction or 0.0)))
        bar.setVisible(fraction is not None)
    layout.addWidget(bar, 1)
    return holder


def panel() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(8)
    return frame, layout


def button(text: str, icon_name: str | None = None, *, role: str | None = None,
           tooltip: str = "", colour: str | None = None) -> QPushButton:
    """A link-like action, or by `role` the filled primary one or a danger
    one. The icon is in the text's colour unless `colour` is given."""
    if colour is None:
        colour = {"danger": style.TONES["failed"], "primary": style.ON_ACCENT,
                  "minor": style.MUTED}.get(role, style.ACCENT)
    widget = QPushButton(text)
    if icon_name:
        widget.setIcon(style.icon(icon_name, colour))
    if tooltip:
        widget.setToolTip(tooltip)
    if role:
        style.set_role(widget, role)
    widget.setCursor(Qt.PointingHandCursor)
    return widget


def tool_button(icon_name: str, tooltip: str, *,
                checkable: bool = False) -> QToolButton:
    widget = QToolButton()
    widget.setIcon(style.icon(icon_name, style.ACCENT))
    widget.setToolTip(tooltip)
    widget.setCheckable(checkable)
    widget.setCursor(Qt.PointingHandCursor)
    return widget


def header(title: str, subtitle: QLabel | None = None
           ) -> tuple[QWidget, QHBoxLayout, QLabel]:
    """The logo, a title and room on the right for buttons. Returns the
    widget, its layout and the title label."""
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(14)

    # The mark from its SVG, the word as text: the lockup's SVG text is cut
    # off where its font is missing and a wider one stands in.
    logo = QHBoxLayout()
    logo.setSpacing(7)
    mark = QLabel()
    pixmap = style.svg_pixmap("mobato-mark.svg", 40,
                              ratio=widget.devicePixelRatioF())
    if pixmap is not None:
        mark.setPixmap(pixmap)
        logo.addWidget(mark)
    word = QLabel("mobato")
    word.setObjectName("wordmark")
    logo.addWidget(word)
    layout.addLayout(logo)

    divider = QFrame()
    divider.setFrameShape(QFrame.VLine)
    divider.setStyleSheet(f"color: {style.BORDER};")
    layout.addWidget(divider)

    text = QVBoxLayout()
    text.setSpacing(0)
    name = QLabel(title)
    name.setObjectName("title")
    text.addWidget(name)
    if subtitle is not None:
        subtitle.setObjectName("subtitle")
        text.addWidget(subtitle)
    layout.addLayout(text)
    layout.addStretch(1)
    return widget, layout, name


class Spinner(QWidget):
    """A turning arc, drawn here so it needs no icon font."""

    def __init__(self, size: int = 28, colour: str = style.ACCENT,
                 parent: QWidget | None = None):
        from qtpy.QtCore import QTimer
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.colour = colour
        self.angle = 0
        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._turn)

    def _turn(self) -> None:
        self.angle = (self.angle + 12) % 360
        self.update()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt's name
        self.timer.start()
        super().showEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt's name
        self.timer.stop()
        super().hideEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt's name
        from qtpy.QtGui import QColor, QPainter, QPen
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        width = max(2, self.width() // 9)
        pen = QPen(QColor(self.colour), width)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        margin = width
        rect = self.rect().adjusted(margin, margin, -margin, -margin)
        # Qt counts arcs in sixteenths of a degree, anticlockwise.
        painter.drawArc(rect, -self.angle * 16, 270 * 16)


class BusyOverlay(QWidget):
    """A spinner and a line of text over the middle of `parent`, e.g. an
    empty list still being filled; it follows the parent's size."""

    def __init__(self, parent: QWidget, text: str = ""):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(10)
        self.spinner = Spinner(parent=self)
        layout.addWidget(self.spinner, 0, Qt.AlignHCenter)
        self.label = muted(text)
        self.label.setAlignment(Qt.AlignHCenter)
        layout.addWidget(self.label, 0, Qt.AlignHCenter)
        parent.installEventFilter(self)
        self.hide()

    def show_text(self, text: str) -> None:
        self.label.setText(text)
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt's name
        from qtpy.QtCore import QEvent
        if watched is self.parentWidget() and event.type() == QEvent.Resize:
            self.setGeometry(watched.rect())
        return False
