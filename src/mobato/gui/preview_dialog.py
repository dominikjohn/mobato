"""A window following what a step writes: live, the newest item every few
seconds; frozen, any item by hand. Opened beside the main window."""

from __future__ import annotations

import datetime as dt

import numpy as np
from qtpy.QtCore import QEvent, Qt, QTimer
from qtpy.QtGui import (QColor, QDoubleValidator, QImage, QLinearGradient,
                         QPainter, QPixmap)
from qtpy.QtWidgets import (QCheckBox, QComboBox, QDialog, QGridLayout,
                            QHBoxLayout, QLabel, QLineEdit, QSizePolicy,
                            QSlider, QVBoxLayout, QWidget)

from mobato.gui import style
from mobato.gui.background_dialog import to_gray8 as gray_between
from mobato.gui.preview import PANELS, POLL_S, Item, Panel, Source
from mobato.gui.widgets import button, in_background, muted


#: Grey-level windows by percentile of the image's finite values.
#: The choice once a value is typed in: those values, for every image.
CUSTOM = "custom"
WINDOWS = {"1–99 %": (1.0, 99.0), "0.1–99.9 %": (0.1, 99.9),
           "5–95 %": (5.0, 95.0), "min–max": (0.0, 100.0)}


#: Zoom per wheel step, and the largest zoom relative to fitting the view.
ZOOM_STEP = 1.25
MAX_ZOOM = 64.0


class ColourBar(QWidget):
    """The grey levels of an image's window as a bar: white at the top end,
    black at the bottom, values between, the unit above and what the values
    are along its side."""

    #: Values written along the bar.
    TICKS = 5

    def __init__(self):
        super().__init__()
        self.setFixedWidth(104)
        self.limits: tuple[float, float] | None = None
        self.unit = ""
        self.quantity = ""

    def set(self, limits: tuple[float, float] | None, unit: str,
            quantity: str = "") -> None:
        self.limits, self.unit, self.quantity = limits, unit, quantity
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt's name
        if self.limits is None:
            return
        painter = QPainter(self)
        metrics = painter.fontMetrics()
        line = metrics.height()
        top, bottom = line + 10, self.height() - line // 2 - 2
        if bottom - top < 2 * line:
            return
        painter.setPen(QColor(style.TEXT))
        painter.drawText(0, 0, self.width(), line + 4,
                         Qt.AlignHCenter | Qt.AlignVCenter, self.unit)
        gradient = QLinearGradient(0, top, 0, bottom)
        gradient.setColorAt(0.0, QColor(255, 255, 255))
        gradient.setColorAt(1.0, QColor(0, 0, 0))
        painter.fillRect(4, top, 14, bottom - top, gradient)
        painter.setPen(QColor(style.BORDER))
        painter.drawRect(4, top, 14, bottom - top)
        low, high = self.limits
        painter.setPen(QColor(style.MUTED))
        for k in range(self.TICKS):
            y = top + (bottom - top) * k / (self.TICKS - 1)
            value = high - (high - low) * k / (self.TICKS - 1)
            painter.drawLine(18, int(y), 22, int(y))
            painter.drawText(25, int(y - line / 2), self.width() - 25, line,
                             Qt.AlignLeft | Qt.AlignVCenter, f"{value:.3g}")
        if self.quantity:
            # Along the right edge, read from below.
            length = bottom - top
            text = metrics.elidedText(self.quantity, Qt.ElideRight, length)
            painter.save()
            painter.translate(self.width() - 2, top + length / 2)
            painter.rotate(-90)
            painter.drawText(int(-length / 2), -line, length, line,
                             Qt.AlignHCenter | Qt.AlignVCenter, text)
            painter.restore()
        painter.end()


class ImagePanel(QWidget):
    """A title, an image scaled to fit, and its grey-level window: from
    percentiles of the image (1 to 99 by default), or typed in. "Keep"
    holds the window when the image changes. The wheel zooms around the
    cursor, dragging pans, a double-click fits the image again; the zoom is
    kept for the next image, at the same scale and the same point relative
    to its centre."""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.title = muted()
        layout.addWidget(self.title)

        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(muted("Window"))
        self.low = QLineEdit()
        self.high = QLineEdit()
        for edit, tip in ((self.low, "black at or below"),
                          (self.high, "white at or above")):
            edit.setValidator(QDoubleValidator())
            edit.setMaximumWidth(110)
            edit.setToolTip(tip)
            edit.editingFinished.connect(self._typed)
        row.addWidget(self.low)
        row.addWidget(muted("to"))
        row.addWidget(self.high)
        self.preset = QComboBox()
        self.preset.addItems(list(WINDOWS) + [CUSTOM])
        self.preset.setToolTip("Window from percentiles of this image, or "
                               "custom: the values typed in, for every image")
        self.preset.activated.connect(lambda *_: self._auto())
        row.addWidget(self.preset)
        self.keep = QCheckBox("Keep")
        self.keep.setToolTip("Hold this window when the image changes")
        row.addWidget(self.keep)
        row.addStretch(1)
        self.zoom_label = muted("fit")
        self.zoom_label.setToolTip("Wheel: zoom around the cursor. Drag: pan. "
                                   "Double-click: fit")
        row.addWidget(self.zoom_label)
        self.fit_button = button("Fit", "mdi6.fit-to-screen-outline",
                                 tooltip="Show the whole image")
        self.fit_button.clicked.connect(self.fit)
        row.addWidget(self.fit_button)
        layout.addLayout(row)

        self.view = QLabel()
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(160, 120)
        self.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.view.setStyleSheet("background: #000; border-radius: 6px;")
        shown = QHBoxLayout()
        shown.setSpacing(6)
        shown.addWidget(self.view, 1)
        # For values with a unit, e.g. electron densities.
        self.bar = ColourBar()
        self.bar.hide()
        shown.addWidget(self.bar)
        layout.addLayout(shown, 1)
        self.unit = self.quantity = ""
        self._pixmap: QPixmap | None = None
        self._image: np.ndarray | None = None
        self._limits: tuple[float, float] | None = None
        self._limit_text: tuple[str, str] | None = None
        #: Zoom relative to fitting the view, and the image point at the
        #: centre of the view.
        self.zoom = 1.0
        self.centre: tuple[float, float] | None = None
        #: The image region shown and where it is drawn, for the mouse.
        self._shown = None
        self._drag = None
        self.view.installEventFilter(self)

    def set(self, panel: Panel) -> None:
        if panel.image is None:
            self.title.setText(f"{panel.title}, not readable yet")
            self._pixmap = self._image = None
            self.view.clear()
            return
        image = np.asarray(panel.image, dtype=np.float32)
        if image.ndim > 2:
            image = image.reshape(-1, *image.shape[-2:])[0]
        self._carry_zoom(image.shape)
        self._image = image
        self.unit, self.quantity = panel.unit, panel.quantity
        self.bar.setVisible(bool(self.unit))
        self.title.setText(f"{panel.title}, {image.shape[1]}×{image.shape[0]}")
        if self._limits is not None and (self.keep.isChecked()
                                         or self.preset.currentText() == CUSTOM):
            self._render()
        else:
            self._auto()

    def limits(self) -> tuple[float, float] | None:
        return self._limits

    def set_limits(self, low: float, high: float) -> None:
        """Window from `low` (black) to `high` (white)."""
        if not high > low:
            high = low + max(abs(low) * 1e-6, 1e-12)
        self._limits = (float(low), float(high))
        self.low.setText(f"{low:.6g}")
        self.high.setText(f"{high:.6g}")
        # As shown, to tell a value typed in from leaving the field.
        self._limit_text = (self.low.text(), self.high.text())
        self.bar.set(self._limits, self.unit, self.quantity)
        self._render()

    def _auto(self) -> None:
        if self._image is None:
            return
        if self.preset.currentText() == CUSTOM:
            # The values typed in stay; without any yet, the edits take them.
            if self._limits is not None:
                self._render()
            return
        finite = self._image[np.isfinite(self._image)]
        if finite.size == 0:
            self.set_limits(0.0, 1.0)
            return
        if finite.size > 400_000:
            finite = finite[:: finite.size // 400_000]
        low, high = np.percentile(finite, WINDOWS[self.preset.currentText()])
        self.set_limits(float(low), float(high))

    def _typed(self) -> None:
        if (self.low.text(), self.high.text()) == self._limit_text:
            return
        try:
            low, high = float(self.low.text()), float(self.high.text())
        except ValueError:
            return
        self.preset.setCurrentText(CUSTOM)
        self.set_limits(low, high)

    def _render(self) -> None:
        if self._image is None or self._limits is None:
            return
        gray = np.ascontiguousarray(gray_between(self._image, self._limits))
        height, width = gray.shape
        self._pixmap = QPixmap.fromImage(QImage(
            gray.data, width, height, width, QImage.Format_Grayscale8).copy())
        self._fit()

    def _carry_zoom(self, shape) -> None:
        """Keep a zoom for the next image, of any size: the same screen
        pixels per image pixel, and the same point relative to the image
        centre (the rotation axis, for a slice)."""
        if (self._image is None or self.zoom <= 1.0 or self._shown is None
                or self.centre is None):
            self.zoom, self.centre = 1.0, None
            return
        old_h, old_w = self._image.shape
        new_h, new_w = shape
        scale = self._shown[2]
        self.centre = (new_w / 2 + self.centre[0] - old_w / 2,
                       new_h / 2 + self.centre[1] - old_h / 2)
        view_w, view_h = max(1, self.view.width()), max(1, self.view.height())
        fitted = min(view_w / new_w, view_h / new_h)
        self.zoom = min(MAX_ZOOM, max(1.0, scale / fitted))

    def fit(self) -> None:
        """Show the whole image."""
        self.zoom, self.centre = 1.0, None
        self._fit()

    def _fit(self) -> None:
        """Draw the region of the image the zoom and centre select."""
        if self._pixmap is None:
            return
        width, height = self._pixmap.width(), self._pixmap.height()
        view_w, view_h = max(1, self.view.width()), max(1, self.view.height())
        scale = min(view_w / width, view_h / height) * self.zoom
        shown_w = min(width, view_w / scale)
        shown_h = min(height, view_h / scale)
        cx, cy = self.centre or (width / 2, height / 2)
        cx = min(max(cx, shown_w / 2), width - shown_w / 2)
        cy = min(max(cy, shown_h / 2), height - shown_h / 2)
        self.centre = (cx, cy)
        left, top = int(round(cx - shown_w / 2)), int(round(cy - shown_h / 2))
        region = self._pixmap.copy(left, top, max(1, int(round(shown_w))),
                                   max(1, int(round(shown_h))))
        # Past 1:1 the pixels are shown as blocks, not smoothed.
        mode = (Qt.FastTransformation if scale > 1.5
                else Qt.SmoothTransformation)
        drawn = region.scaled(int(round(region.width() * scale)),
                              int(round(region.height() * scale)),
                              Qt.KeepAspectRatio, mode)
        self.view.setPixmap(drawn)
        self._shown = (left, top, scale, (view_w - drawn.width()) / 2,
                       (view_h - drawn.height()) / 2)
        self.zoom_label.setText("fit" if self.zoom <= 1.0 else
                                f"{scale * 100:.0f} %")

    def _image_point(self, x: float, y: float) -> tuple[float, float] | None:
        if self._shown is None:
            return None
        left, top, scale, pad_x, pad_y = self._shown
        return left + (x - pad_x) / scale, top + (y - pad_y) / scale

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt's name
        if watched is not self.view or self._pixmap is None:
            return super().eventFilter(watched, event)
        kind = event.type()
        if kind == QEvent.Wheel:
            steps = event.angleDelta().y() / 120.0
            if steps:
                position = event.position() if hasattr(event, "position") \
                    else event.posF()
                self.zoom_at(position.x(), position.y(), ZOOM_STEP ** steps)
            return True
        if kind == QEvent.MouseButtonDblClick:
            self.fit()
            return True
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            self._drag = (event.pos().x(), event.pos().y(), self.centre)
            return True
        if kind == QEvent.MouseMove and self._drag is not None:
            x0, y0, (cx, cy) = self._drag
            scale = self._shown[2] if self._shown else 1.0
            self.centre = (cx - (event.pos().x() - x0) / scale,
                           cy - (event.pos().y() - y0) / scale)
            self._fit()
            return True
        if kind == QEvent.MouseButtonRelease:
            self._drag = None
            return True
        return super().eventFilter(watched, event)

    def zoom_at(self, x: float, y: float, factor: float) -> None:
        """Zoom by `factor`, keeping the image point under (x, y) there."""
        before = self._image_point(x, y)
        self.zoom = min(MAX_ZOOM, max(1.0, self.zoom * factor))
        self._fit()
        after = self._image_point(x, y)
        if before is not None and after is not None and self.centre is not None:
            self.centre = (self.centre[0] + before[0] - after[0],
                           self.centre[1] + before[1] - after[1])
            self._fit()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt's name
        super().resizeEvent(event)
        self._fit()


def same_height(position: int, count: int, new_count: int) -> int:
    """The slice of a volume of `new_count` slices at the height of slice
    `position` of one of `count`: the same fraction through the volume,
    taken at the slice's centre. Between a volume and its binning by N,
    slices N*k to N*k+N-1 map to k."""
    if new_count <= 0:
        return 0
    if count <= 0 or count == new_count:
        return min(max(position, 0), new_count - 1)
    fraction = (position + 0.5) / count
    return min(max(int(fraction * new_count), 0), new_count - 1)


class PreviewWindow(QDialog):
    """`source` decides what is listed and shown; this window only follows
    it. Non-modal: open with show()."""

    def __init__(self, source: Source, *, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(1200, 760)
        self.source = source
        self.items: list[Item] = []
        self.shown: Item | None = None
        self.busy = False
        self.closed = False

        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.freeze = button("Freeze", "mdi6.pause", tooltip=(
            "Hold the frame shown; step through the others with the slider. "
            "Live again follows the newest"))
        self.freeze.setCheckable(True)
        self.freeze.toggled.connect(self._toggle)
        bar.addWidget(self.freeze)
        self.newest = button("Newest", "mdi6.skip-forward",
                             tooltip="Show the newest and follow it again")
        self.newest.clicked.connect(lambda: self.freeze.setChecked(False))
        bar.addWidget(self.newest)
        self.volume = QComboBox()
        self.volume.setToolTip("The volume shown; another shows the slice at "
                               "the same height, unless live output is "
                               "followed")
        self.volume.addItems(source.choices())
        self.volume.setCurrentText(source.chosen)
        self.volume.setVisible(bool(source.choices()))
        self.volume.activated.connect(lambda *_: self._choose())
        bar.addWidget(self.volume)
        #: (position, count) to show at the same height once the items of
        #: another choice are listed.
        self._position: tuple[int, int] | None = None
        self.status = muted("Looking for output…")
        bar.addWidget(self.status, 1)
        layout.addLayout(bar)
        if not source.live:
            self.freeze.hide()
            self.newest.hide()

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._slid)
        layout.addWidget(self.slider)

        self.grid = QGridLayout()
        self.grid.setSpacing(10)
        self.panels: list[ImagePanel] = []
        layout.addLayout(self.grid, 1)
        self.refreshed = muted("Not refreshed yet")
        layout.addWidget(self.refreshed, 0, Qt.AlignLeft)

        self.timer = QTimer(self)
        self.timer.setInterval(int(POLL_S * 1000))
        self.timer.timeout.connect(self.poll)
        if source.live:
            self.timer.start()
        self.poll()

    # --------------------------------------------------------------- polling

    def poll(self) -> None:
        if self.busy or self.closed:
            return
        self.busy = True
        chosen = self.source.chosen

        def listed(items: list[Item]) -> None:
            if chosen == self.source.chosen:
                self._listed(items)
            else:
                # Listed before another volume was chosen.
                self.busy = False
                self.poll()

        in_background(self.source.items, listed, self._failed)

    def _listed(self, items: list[Item]) -> None:
        self.busy = False
        if self.closed:
            return
        self.refreshed.setText(f"Last refreshed {dt.datetime.now():%H:%M:%S}")
        self.items = items
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, len(items) - 1))
        self.slider.blockSignals(False)
        self.slider.setEnabled(bool(items))
        if not items:
            self.status.setText("Nothing written yet; looking again every "
                                f"{POLL_S:g} s")
            return
        if self._position is not None:
            # Another volume chosen: the slice at the same height, held.
            (position, count), self._position = self._position, None
            self._show(items[same_height(position, count, len(items))])
            return
        if not self.source.live:
            self._show(self.shown if self.shown in items else items[0])
            return
        if self.freeze.isChecked():
            self._place_slider(self.shown)
            return
        newest = self.source.newest(items)
        if newest != self.shown:
            self._show(newest)
        else:
            self._describe()

    def _failed(self, message: str) -> None:
        self.busy = False
        if not self.closed:
            self.status.setText(f"Cannot list the output: {message}")
            self.refreshed.setText(
                f"Last refresh failed {dt.datetime.now():%H:%M:%S}")

    # --------------------------------------------------------------- showing

    def _show(self, item: Item) -> None:
        if self.closed:
            return
        self.shown = item
        self._place_slider(item)
        self.status.setText(f"Reading {item.label}…")

        def done(panels: list[Panel]) -> None:
            if self.closed or item != self.shown:
                return
            self._fill(panels)
            self._describe()

        def failed(message: str) -> None:
            if not self.closed:
                self.status.setText(f"{item.label}: cannot read: {message}")

        in_background(lambda: self.source.load(item), done, failed)

    def _fill(self, panels: list[Panel]) -> None:
        while len(self.panels) < len(panels):
            self.panels.append(ImagePanel())
        # Wide frames above each other, others side by side.
        first = next((p.image for p in panels if p.image is not None), None)
        wide = first is not None and first.shape[-1] > 1.6 * first.shape[-2]
        for panel in self.panels:
            self.grid.removeWidget(panel)
            panel.hide()
        for k, (widget, panel) in enumerate(zip(self.panels, panels)):
            widget.set(panel)
            self.grid.addWidget(widget, k if wide else 0, 0 if wide else k)
            widget.show()

    def _describe(self) -> None:
        item = self.shown
        if item is None:
            return
        when = dt.datetime.fromtimestamp(item.mtime).strftime("%H:%M:%S")
        position = self.items.index(item) + 1 if item in self.items else "?"
        if not self.source.live:
            self.status.setText(f"{item.label}, {position} of "
                                f"{len(self.items)}, slide to go through them")
            return
        mode = "frozen" if self.freeze.isChecked() else "live"
        self.status.setText(f"{item.label}, written {when}, {position} of "
                            f"{len(self.items)}, {mode}")

    def _place_slider(self, item: Item | None) -> None:
        if item in self.items:
            self.slider.blockSignals(True)
            self.slider.setValue(self.items.index(item))
            self.slider.blockSignals(False)

    # ------------------------------------------------------------- controls

    def _choose(self) -> None:
        name = self.volume.currentText()
        if name == self.source.chosen:
            return
        # Held unless the window follows the newest output of a live source.
        held = ((not self.source.live or self.freeze.isChecked())
                and self.shown in self.items)
        self._position = ((self.items.index(self.shown), len(self.items))
                          if held else None)
        self.source.choose(name)
        self.shown = None
        self.items = []
        self.poll()

    def _slid(self, position: int) -> None:
        if not (0 <= position < len(self.items)):
            return
        if self.source.live and not self.freeze.isChecked():
            self.freeze.setChecked(True)
        self._show(self.items[position])

    def _toggle(self, frozen: bool) -> None:
        self.freeze.setText("Frozen" if frozen else "Freeze")
        self.freeze.setIcon(style.icon("mdi6.play" if frozen else "mdi6.pause",
                                       style.ACCENT))
        if not frozen:
            self.shown = None
            self.poll()
        else:
            self._describe()

    def done(self, result: int) -> None:  # noqa: D401 - Qt's name
        self.closed = True
        self.timer.stop()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt's name
        self.closed = True
        self.timer.stop()
        super().closeEvent(event)


__all__ = ["PreviewWindow", "PANELS"]
