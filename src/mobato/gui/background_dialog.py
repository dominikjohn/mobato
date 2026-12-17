"""The background areas of a scan: detected automatically, shown on the
whole frame's preview, adjusted by hand (numbers, or dragging the strip edges
on the image) and accepted."""

from __future__ import annotations

import numpy as np
from qtpy.QtCore import QObject, QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog,
                            QDialogButtonBox,
                            QFormLayout, QHBoxLayout, QLabel, QProgressBar,
                            QRadioButton, QSizePolicy, QSpinBox, QVBoxLayout,
                            QWidget)

from mobato.gui import style, workflow
from mobato.gui.widgets import button, in_background, muted

SAMPLE = QColor(248, 113, 113, 28)
AREA = QColor(74, 222, 128, 45)
GUESS = QColor(250, 204, 21, 35)
UNUSED = QColor(139, 149, 163, 30)

#: Views of the preview: jet on transmission 0.3-1.1 with the areas blacked
#: out, as `mobato.viz.show_background_areas` draws it, or grey on the
#: image's own 1st-99th percentile.
VIEWS = ("jet", "grey")


def jet(gray: np.ndarray) -> np.ndarray:
    """8-bit values through matplotlib's 'jet', as (rows, cols, 3) uint8."""
    x = np.arange(256) / 255.0
    lut = np.stack([np.clip(1.5 - np.abs(4 * x - k), 0, 1) for k in (3, 2, 1)],
                   axis=1)
    return (lut[gray] * 255).astype(np.uint8)


class Cancelled(Exception):
    """Raised in the detection's thread once the dialog is closed."""


class _Progress(QObject):
    """Carries the detection's progress from its thread to the dialog."""

    changed = Signal(int, int, str)


class ImageView(QLabel):
    """A label reporting presses and drags in its own coordinates."""

    pressed = Signal(float, float)
    dragged = Signal(float, float)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt's name
        point = event.position() if hasattr(event, "position") else event.pos()
        self.pressed.emit(point.x(), point.y())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt's name
        point = event.position() if hasattr(event, "position") else event.pos()
        self.dragged.emit(point.x(), point.y())


def to_gray8(image: np.ndarray, limits) -> np.ndarray:
    lo, hi = limits
    scaled = np.nan_to_num((image - lo) * (255.0 / (hi - lo)), nan=0.0)
    return np.clip(scaled, 0, 255).astype(np.uint8)


class BackgroundDialog(QDialog):
    """Runs the detection on opening. `changes` holds the dotted config keys
    once accepted."""

    def __init__(self, config, mode: str, *, title: str,
                 frame_shape: tuple[int, int] | None = None,
                 current=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1200, 820)
        self.config = config
        self.mode = mode
        self.frame_shape = frame_shape
        #: What the flat fit asks of a background pixel: a flat this many
        #: times the dark.
        self.min_flat_over_dark = float(getattr(
            config.prep, "background_min_flat_over_dark", 2.0))
        self.detection = None
        self._guessed = False
        self.changes: dict = {}
        self._base: QPixmap | None = None
        #: Frame coordinates of the preview's corner, and its binning.
        self._origin = (0, 0, 1)
        #: Where the scaled preview sits in the label: x, y, scale.
        self._view = (0.0, 0.0, 1.0)
        self._edge: str | None = None

        layout = QVBoxLayout(self)
        self.status = muted(
            "Detecting the background: reading the flats and 16 "
            "projections…")
        layout.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setFixedHeight(6)
        self.bar.setTextVisible(False)
        layout.addWidget(self.bar)
        self._progress = _Progress()
        self._progress.changed.connect(self._advance)

        self.image = ImageView()
        self.image.pressed.connect(self._press)
        self.image.dragged.connect(self._drag)
        self.image.setCursor(Qt.CrossCursor)
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image.setStyleSheet("background: #000; border-radius: 8px;")
        self.image.setMinimumHeight(360)
        layout.addWidget(self.image, 1)

        view_row = QHBoxLayout()
        view_row.addWidget(muted("View"))
        self.view = QComboBox()
        self.view.addItem("Jet, transmission 0.3–1.1", "jet")
        self.view.addItem("Grey, 1–99 % of this image", "grey")
        self.view.addItem("Flat over dark, 1–6", "flat")
        self.view.currentIndexChanged.connect(lambda *_: self._repaint())
        view_row.addWidget(self.view)
        view_row.addStretch(1)
        layout.addLayout(view_row)
        self.legend = muted()
        layout.addWidget(self.legend)
        self._frame: np.ndarray | None = None

        controls = QWidget()
        controls.setObjectName("form")
        form = QFormLayout(controls)
        form.setContentsMargins(0, 0, 0, 0)
        self.side_row = QWidget()
        self.side_row.setObjectName("form")
        side_layout = QHBoxLayout(self.side_row)
        side_layout.setContentsMargins(0, 0, 0, 0)
        self.sides = QButtonGroup(self)
        for side in ("left", "right"):
            radio = QRadioButton(side.capitalize())
            radio.setProperty("side", side)
            self.sides.addButton(radio)
            side_layout.addWidget(radio)
        side_layout.addStretch(1)
        self.sides.buttonToggled.connect(lambda *_: self._redraw())
        form.addRow("Free side", self.side_row)
        self.side_row.setVisible(mode == "double")
        form.labelForField(self.side_row).setVisible(mode == "double")

        self.spins: dict[str, QSpinBox] = {}
        for key in ("y0", "y1", "ly0", "ly1", "ry0", "ry1",
                    "l0", "l1", "r0", "r1"):
            spin = QSpinBox()
            spin.setRange(0, 100_000)
            spin.setSuffix(" px")
            spin.valueChanged.connect(lambda *_: self._redraw())
            self.spins[key] = spin
        self.same_rows = QCheckBox("Same rows for both strips")
        self.same_rows.setChecked(True)
        self.same_rows.setToolTip("Untick to give the left and right strip "
                                  "rows of their own")
        self.same_rows.toggled.connect(self._rows_locked)
        form.addRow("", self.same_rows)
        self.row_fields: dict[str, QWidget] = {}
        for label, (a, b) in (("Rows", ("y0", "y1")),
                              ("Left rows", ("ly0", "ly1")),
                              ("Right rows", ("ry0", "ry1")),
                              ("Left strip", ("l0", "l1")),
                              ("Right strip", ("r0", "r1"))):
            holder = QWidget()
            holder.setObjectName("form")
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(self.spins[a])
            row.addWidget(QLabel("to"))
            row.addWidget(self.spins[b])
            row.addStretch(1)
            form.addRow(label, holder)
            self.row_fields[label] = holder
        self.form = form
        self._rows_locked(True)
        controls.setEnabled(False)
        self.controls = controls
        layout.addWidget(controls)

        # The areas an existing config holds, to compare with the detection.
        self.current = current
        if current is not None:
            row = QHBoxLayout()
            row.addWidget(muted(f"In the config now: {current}"), 1)
            self.use_current = button("Load these", "mdi6.file-restore-outline",
                                      tooltip="Put the config's areas in the "
                                              "fields above")
            self.use_current.clicked.connect(self._load_current)
            self.use_current.setEnabled(False)
            row.addWidget(self.use_current)
            layout.addLayout(row)

        # The flat over the dark current inside each area.
        self.counts = muted()
        layout.addWidget(self.counts)

        self.error = QLabel()
        self.error.setStyleSheet(f"color: {style.TONES['failed']};")
        self.error.setWordWrap(True)
        self.error.hide()
        layout.addWidget(self.error)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.accept_button = buttons.button(QDialogButtonBox.Ok)
        self.accept_button.setText("Accept")
        self.accept_button.setEnabled(False)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.cancelled = False

        def progress(done, total, what):
            # Stops the detection at the next file once the dialog closes.
            if self.cancelled:
                raise Cancelled
            self._progress.changed.emit(done, total, what)

        in_background(lambda: workflow.detect_areas(config, mode,
                                                    progress=progress),
                      self._detected, self._failed)

    def done(self, result: int) -> None:  # noqa: D401 - Qt's name
        self.cancelled = True
        super().done(result)

    # ------------------------------------------------------------ detection

    def _rows_locked(self, locked: bool) -> None:
        """One row range for both strips, or one each (single FOV only)."""
        own = not locked and self.mode == "single"
        if own:
            # Each strip starts from the shared rows.
            for key in ("ly", "ry"):
                self.spins[f"{key}0"].setValue(self.spins["y0"].value())
                self.spins[f"{key}1"].setValue(self.spins["y1"].value())
        for label, visible in (("Rows", not own), ("Left rows", own),
                               ("Right rows", own)):
            self.row_fields[label].setVisible(visible)
            self.form.labelForField(self.row_fields[label]).setVisible(visible)
        self.same_rows.setVisible(self.mode == "single")
        self._redraw()

    def _own_rows(self) -> bool:
        return self.mode == "single" and not self.same_rows.isChecked()

    def _rows(self, side: str) -> tuple[int, int]:
        """The rows a strip covers."""
        if self._own_rows():
            key = "ly" if side == "left" else "ry"
            return self._strip(f"{key}0", f"{key}1")
        return self._strip("y0", "y1")

    def _load_current(self) -> None:
        height, width = self.frame_shape
        current = self.current
        values = {}
        rows = workflow.resolve_bound(current.y, height)
        values["y0"], values["y1"] = rows
        own = {side: getattr(current, f"{side}_y", None) for side in ("left", "right")}
        for side, key in (("left", "ly"), ("right", "ry")):
            values[f"{key}0"], values[f"{key}1"] = (
                workflow.resolve_bound(own[side], height) if own[side] else rows)
        for side, (a, b) in (("left", ("l0", "l1")), ("right", ("r0", "r1"))):
            strip = workflow.resolve_bound(getattr(current, f"{side}_x"), width)
            if strip is not None:
                values[a], values[b] = strip
        separate = self.mode == "single" and any(own.values())
        self.same_rows.blockSignals(True)
        self.same_rows.setChecked(not separate)
        self.same_rows.blockSignals(False)
        for key, value in values.items():
            self.spins[key].setValue(int(value))
        self._rows_locked(not separate)
        if self.mode == "double" and current.free_side:
            for radio in self.sides.buttons():
                radio.setChecked(radio.property("side") == current.free_side)
        self._redraw()

    def _ready(self) -> None:
        """Detection over, or failed: the fields can be edited."""
        self.controls.setEnabled(True)
        self.accept_button.setEnabled(True)
        if self.current is not None and self.frame_shape:
            self.use_current.setEnabled(True)

    def _advance(self, done: int, total: int, what: str) -> None:
        if self.detection is not None:
            return
        self.bar.setRange(0, max(total, 1))
        self.bar.setValue(done)
        self.status.setText(f"Detecting the background: {what} "
                            f"({done} of {total})…")

    def _failed(self, message: str) -> None:
        if self.cancelled:
            return
        self.bar.hide()
        self.status.setStyleSheet(f"color: {style.TONES['failed']};")
        if not self.frame_shape:
            self.status.setText(f"Detection failed: {message}")
            return
        # Set by hand, starting from config-init's guess.
        guess = workflow.guessed_areas(self.frame_shape)
        height, width = self.frame_shape
        self._set_values({"y0": guess["rows"][0], "y1": guess["rows"][1],
                          "l0": guess["left"][0], "l1": guess["left"][1],
                          "r0": guess["right"][0], "r1": guess["right"][1]})
        for radio in self.sides.buttons():
            radio.setChecked(radio.property("side") == "right")
        self.status.setText(f"Detection failed: {message}\nSet the areas by "
                            f"hand ({width}×{height} frame); there is no "
                            f"preview to check them on.")
        self._ready()

    def _set_values(self, values: dict[str, int]) -> None:
        for spin in self.spins.values():
            spin.blockSignals(True)
        for key, value in values.items():
            self.spins[key].setValue(int(value))
        for spin in self.spins.values():
            spin.blockSignals(False)
        self._redraw()

    def _detected(self, detection) -> None:
        if self.cancelled:
            return
        self.detection = detection
        self.bar.hide()
        x0, x1 = detection.illuminated_x
        y0, y1 = detection.illuminated_y
        b = detection.bin_factor
        frame = getattr(detection, "frame_preview", None)
        if frame is not None:
            image, self._origin = np.asarray(frame, dtype=float), (0, 0, b)
            shape = self.frame_shape or (image.shape[0] * b, image.shape[1] * b)
        else:
            image, self._origin = (np.asarray(detection.preview, dtype=float),
                                   (x0, y0, b))
            shape = self.frame_shape or (y1, x1)

        found = detection.areas is not None
        self._guessed = not found
        strips = workflow.side_strips(detection)
        guess = workflow.guessed_areas(shape)
        if found:
            side = detection.areas.free_side or "left"
        else:
            # The brighter edge of the beam is likelier to be empty.
            side = (workflow.brighter_side(frame, (x0, x1), b)
                    if frame is not None else "right")
        values = {"y0": y0, "y1": y1}
        for name, (a, c) in (("left", ("l0", "l1")), ("right", ("r0", "r1"))):
            strip = strips[name] if found and strips[name] else guess[name]
            values[a], values[c] = strip
        self._set_values(values)
        for radio in self.sides.buttons():
            radio.setChecked(radio.property("side") == side)

        self._frame = image
        self._paint_base()

        problems = "  ".join(f"{w[0].upper()}{w[1:]}." for w in
                             detection.warnings)
        if found:
            self.status.setStyleSheet("")
            sample = detection.sample_x
            text = (f"Found: sample in columns {sample[0]}–{sample[1]}, "
                    f"background areas marked on the image. Check them; drag "
                    f"an edge or edit the numbers, then accept.")
            if problems:
                text += f"  {problems}"
        else:
            self.status.setStyleSheet(f"color: {style.TONES['failed']};")
            text = (f"No background areas found.  {problems}  Shown in "
                    f"yellow: config-init's guess from the frame size, not "
                    f"checked against the image, "
                    + (f"on the {side} side" if self.mode == "double"
                       else "on both sides")
                    + ". Drag their "
                    f"edges onto empty beam before accepting.")
        self.status.setText(text)
        self._ready()
        self._redraw()

    # -------------------------------------------------------------- drawing

    def _side(self) -> str | None:
        checked = self.sides.checkedButton()
        return checked.property("side") if checked is not None else None

    def _strip(self, a: str, b: str) -> tuple[int, int]:
        return self.spins[a].value(), self.spins[b].value()

    def _jet_view(self) -> bool:
        """Jet: transmission on fixed limits, as `viz.show_background_areas`,
        or the flat over the dark."""
        return self.view.currentData() in ("jet", "flat")

    def _flat_over_dark(self):
        """The mean flat over the dark current, binned like the preview, or
        None without darks."""
        detection = self.detection
        flat = getattr(detection, "flat_preview", None)
        dark = getattr(detection, "dark_level", 0.0)
        if flat is None or not dark:
            return None
        return (np.asarray(flat, dtype=float) + dark) / dark

    def _hatch_faint(self, painter, rect, side) -> None:
        """Hatch the pixels of the areas in use that the flat fit leaves
        out, their flat too close to the dark current."""
        from qtpy.QtGui import QBrush
        ratio = self._flat_over_dark()
        if ratio is None or self.min_flat_over_dark <= 1:
            return
        ox, oy, b = self._origin
        faint = ratio < self.min_flat_over_dark
        brush = QBrush(QColor(255, 255, 255, 170), Qt.BDiagPattern)
        for name, (a, c) in (("left", ("l0", "l1")), ("right", ("r0", "r1"))):
            if not (self.mode == "single" or name == side):
                continue
            x0, x1 = self._strip(a, c)
            y0, y1 = self._rows(name)
            area = faint[y0 // b:y1 // b, x0 // b:x1 // b]
            # One hatched rectangle per run of faint pixels along each row.
            for row, line in enumerate(area):
                columns = np.flatnonzero(np.diff(np.concatenate(
                    [[0], line.astype(np.int8), [0]])))
                for start, stop in zip(columns[::2], columns[1::2]):
                    painter.fillRect(rect(((x0 // b + start) * b,
                                           (x0 // b + stop) * b),
                                          ((y0 // b + row) * b,
                                           (y0 // b + row + 1) * b)), brush)

    def _show_counts(self) -> None:
        """The flat over the dark inside each area in use, red where it falls
        below what the detection asks of a row or column."""
        ratio = self._flat_over_dark()
        if ratio is None or self.detection is None:
            self.counts.setText("")
            return
        _, _, b = self._origin
        least = self.min_flat_over_dark
        parts, low = [], False
        for name, (a, c) in (("left", ("l0", "l1")), ("right", ("r0", "r1"))):
            if not (self.mode == "single" or name == self._side()):
                continue
            x0, x1 = self._strip(a, c)
            y0, y1 = self._rows(name)
            area = ratio[y0 // b:max(y0 // b + 1, y1 // b),
                         x0 // b:max(x0 // b + 1, x1 // b)]
            if area.size == 0:
                continue
            smallest = float(np.min(area))
            low = low or smallest < least
            kept = float(np.mean(area >= least))
            parts.append(f"{name} {smallest:.1f}–{float(np.max(area)):.1f} "
                         f"(median {float(np.median(area)):.1f}, {kept:.0%} "
                         f"of its pixels used)")
        if not parts:
            self.counts.setText("")
            return
        text = ("Flat over dark current in the areas: " + ", ".join(parts)
                + f". Pixels below {least:g} (hatched) are left out of the "
                  f"flat fit.")
        if low:
            text += " Part of an area is that faint: mostly dark current."
        self.counts.setText(text)
        self.counts.setStyleSheet(f"color: {style.TONES['failed']};" if low else "")

    def _paint_base(self) -> None:
        """The preview in the chosen view, without the overlays."""
        from mobato.viz import TRANSMISSION_LIMITS
        image = self._frame
        if image is None:
            return
        jet_view = self._jet_view()
        limits = (TRANSMISSION_LIMITS if jet_view
                  else workflow.display_limits(image))
        if self.view.currentData() == "flat":
            ratio = self._flat_over_dark()
            if ratio is not None:
                image, limits = ratio, (1.0, 6.0)
        gray = to_gray8(image, limits)
        height, width = gray.shape
        if jet_view:
            rgb = np.ascontiguousarray(jet(gray))
            picture = QImage(rgb.data, width, height, 3 * width,
                             QImage.Format_RGB888).copy()
        else:
            gray = np.ascontiguousarray(gray)
            picture = QImage(gray.data, width, height, width,
                             QImage.Format_Grayscale8).copy()
        self._base = QPixmap.fromImage(picture)
        self.legend.setText(
            ("The whole frame: the mean flat over the dark current, from 1 "
             "(dark current only) to 6. Where it is low the counts are mostly "
             "dark current, which the background fit does not cope with. "
             if self.view.currentData() == "flat" else
             "The whole frame: minimum transmission over the sampled "
             "projections, so anything that ever passes through a column "
             "darkens it. ") + (
                "Darkened, framed in white: background areas; they must "
                "contain no sample. White edges: drag one to move "
                "it; yellow dashes when guessed. Black dashes: the sample as "
                "detected. White dots: the usable field."
                if jet_view else
                "Green: background areas as detected; yellow dashes: guessed. "
                "Drag an edge to move it. Grey: the side not used. Red "
                "dashes: the sample as detected. Yellow dots: the usable "
                "field.") +
            " The usable field is where the beam reaches 10 % of its centre "
            "and flat-corrects to empty beam.")

    def _repaint(self) -> None:
        self._paint_base()
        self._redraw()

    def _redraw(self) -> None:
        if self._base is None or self.detection is None:
            return
        jet_view = self._jet_view()
        detection = self.detection
        ox, oy, b = self._origin
        pixmap = self._base.copy()
        painter = QPainter(pixmap)

        def rect(cols, rows):
            return QRectF((cols[0] - ox) / b, (rows[0] - oy) / b,
                          (cols[1] - cols[0]) / b, (rows[1] - rows[0]) / b)

        full_rows = (oy, oy + pixmap.height() * b)
        width = max(1.0, pixmap.width() / 600)
        beam = QPen(QColor(255, 255, 255) if jet_view else QColor(250, 204, 21),
                    width, Qt.DotLine)
        painter.setPen(beam)
        for column in detection.illuminated_x:
            x = (column - ox) / b
            painter.drawLine(QPointF(x, 0), QPointF(x, pixmap.height()))
        if detection.sample_x:
            span = rect(detection.sample_x, full_rows)
            if not jet_view:
                painter.fillRect(span, SAMPLE)
            painter.setPen(QPen(QColor(0, 0, 0) if jet_view
                                else QColor(248, 113, 113), width * (2 if jet_view else 1),
                                Qt.DashLine))
            painter.drawLine(span.topLeft(), span.bottomLeft())
            painter.drawLine(span.topRight(), span.bottomRight())
        side = self._side()
        guessed = self._guessed
        edge = (QColor(250, 204, 21) if guessed else
                QColor(255, 255, 255) if jet_view else QColor(74, 222, 128))
        pen = QPen(edge, width * 1.5, Qt.DashLine if guessed else Qt.SolidLine)
        for name, (a, c) in (("left", ("l0", "l1")), ("right", ("r0", "r1"))):
            used = self.mode == "single" or name == side
            area = rect(self._strip(a, c), self._rows(name))
            if jet_view:
                # Darkened, not blacked out: whatever reaches into an area
                # has to stay visible to be judged.
                fill = QColor(0, 0, 0, 110) if used else QColor(0, 0, 0, 50)
            else:
                fill = (GUESS if guessed else AREA) if used else UNUSED
            painter.fillRect(area, fill)
            if used:
                painter.setPen(pen)
                painter.drawRect(area)
        self._hatch_faint(painter, rect, side)
        painter.end()
        self._show_counts()
        scaled = pixmap.scaled(self.image.size(), Qt.KeepAspectRatio,
                               Qt.SmoothTransformation)
        self._view = ((self.image.width() - scaled.width()) / 2,
                      (self.image.height() - scaled.height()) / 2,
                      scaled.width() / max(pixmap.width(), 1))
        self.image.setPixmap(scaled)

    # ------------------------------------------------------------- dragging

    def _frame_point(self, x: float, y: float) -> tuple[float, float]:
        """A point on the label in frame pixels."""
        left, top, scale = self._view
        ox, oy, b = self._origin
        return (ox + (x - left) / scale * b, oy + (y - top) / scale * b)

    def _editable(self, fx: float) -> dict[str, tuple[str, int]]:
        """The edges a press at column `fx` may grab. With rows of their
        own, the top and bottom of the strip nearest horizontally."""
        edges = {}
        if self._own_rows():
            spans = {"ly": self._strip("l0", "l1"), "ry": self._strip("r0", "r1")}
            key = min(spans, key=lambda k: 0 if spans[k][0] <= fx <= spans[k][1]
                      else min(abs(fx - spans[k][0]), abs(fx - spans[k][1])))
            for end in ("0", "1"):
                edges[key + end] = ("y", self.spins[key + end].value())
        else:
            edges = {"y0": ("y", self.spins["y0"].value()),
                     "y1": ("y", self.spins["y1"].value())}
        side = self._side()
        for name, keys in (("left", ("l0", "l1")), ("right", ("r0", "r1"))):
            if self.mode == "single" or name == side:
                for key in keys:
                    edges[key] = ("x", self.spins[key].value())
        return edges

    def _press(self, x: float, y: float) -> None:
        if self._base is None or not self.controls.isEnabled():
            return
        fx, fy = self._frame_point(x, y)
        self._edge = workflow.nearest_edge(fx, fy, self._editable(fx))
        self._drag(x, y)

    def _drag(self, x: float, y: float) -> None:
        if self._edge is None:
            return
        fx, fy = self._frame_point(x, y)
        value = fy if self._edge[-2] == "y" or self._edge.startswith("y") else fx
        self.spins[self._edge].setValue(max(0, int(round(value))))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt's name
        super().resizeEvent(event)
        self._redraw()

    # -------------------------------------------------------------- accept

    def _accept(self) -> None:
        try:
            own = self._own_rows()
            self.changes = workflow.area_changes(
                self.mode, self._strip("y0", "y1"), self._strip("l0", "l1"),
                self._strip("r0", "r1"), self._side(),
                left_rows=self._rows("left") if own else None,
                right_rows=self._rows("right") if own else None)
        except ValueError as exc:
            self.error.setText(str(exc))
            self.error.show()
            return
        self.accept()
