"""The axis search's preview slices, one per candidate shift, with the
scores from its job log, a way to set the shift by hand, and to search
again over another range."""

from __future__ import annotations

from pathlib import Path

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QComboBox, QDialog, QDialogButtonBox,
                            QDoubleSpinBox, QHBoxLayout, QListWidget,
                            QListWidgetItem, QSpinBox, QSplitter,
                            QVBoxLayout, QWidget)

from mobato.gui import style
from mobato.gui.preview import Panel
from mobato.gui.metric_plot import MetricPlot
from mobato.gui.preview_dialog import ImagePanel
from mobato.gui.widgets import Chip, button, muted
from mobato.gui.workflow import (FOCUS_METRIC_LABELS, FocusSearch,
                                 FocusSummary)


class AxisPreviewDialog(QDialog):
    """`chosen` holds the shift to write once accepted with "Use"; `rerun`
    the range and metric to search again with, once accepted with "Search
    again". `search` is the last search's, `running` disables a new one."""

    def __init__(self, previews: list[tuple[float, Path]],
                 summary: FocusSummary, current: float, *, title: str,
                 search: FocusSearch | None = None, running: bool = False,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1100, 900)
        self.previews = previews
        self.summary = summary
        self.chosen: float | None = None
        self.rerun: FocusSearch | None = None
        if search is None:
            values = [value for value, _ in previews] or [-40.0, 40.0]
            search = FocusSearch(min(values), max(values), 11)

        layout = QVBoxLayout(self)
        head = QHBoxLayout()
        head.setSpacing(18)
        if summary.best is not None:
            colour = style.TONES["failed" if summary.warnings else "done"]
            head.addWidget(Chip(f"best {summary.best:+.2f} px", colour))
        head.addWidget(Chip(f"in config {current:+.2f} px", style.MUTED))
        head.addWidget(muted(f"score: {FOCUS_METRIC_LABELS.get(search.metric, search.metric)}, "
                             f"larger is better"))
        head.addStretch(1)
        layout.addLayout(head)
        if summary.warnings:
            warning = muted("Not applied automatically: "
                            + "; ".join(summary.warnings))
            warning.setStyleSheet(f"color: {style.TONES['failed']};")
            layout.addWidget(warning)

        body_widget = QWidget()
        body = QHBoxLayout(body_widget)
        body.setContentsMargins(0, 0, 0, 0)
        self.list = QListWidget()
        self.list.setFixedWidth(260)
        best_row = 0
        nearest = (min(previews, key=lambda p: abs(p[0] - summary.best))[0]
                   if summary.best is not None and previews else None)
        metrics = self._metrics(previews, summary, search.metric)
        for row, (value, _) in enumerate(previews):
            score = metrics.get(round(value, 2), {}).get(search.metric)
            if score is None:
                score = summary.scores.get(round(value, 2))
            text = f"{value:+8.2f} px"
            if score is not None:
                text += f"   {score:.4g}"
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, value)
            if value == nearest:
                exact = abs(value - summary.best) < 0.005
                item.setText(text + ("   ← best" if exact
                                     else "   ← nearest to best"))
                item.setForeground(style_colour(style.TONES["done"]))
                best_row = row
            self.list.addItem(item)
        self.list.currentRowChanged.connect(self._show)
        body.addWidget(self.list)

        # Zoom and grey-level window, both kept from candidate to candidate.
        self.image = ImagePanel()
        body.addWidget(self.image, 1)

        # Every metric over the candidates, from metrics.jsonl beside the
        # previews; without it, the scores from the job log.
        self.plot = MetricPlot("px")
        from mobato.pipeline.autofocus import peaks
        self.plot.set_data(metrics, peaks(metrics) if metrics else {},
                           search.metric)
        self.plot.picked.connect(self._pick)
        split = QSplitter(Qt.Vertical)
        split.addWidget(body_widget)
        split.addWidget(self.plot)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([560, 220])
        layout.addWidget(split, 1)
        layout.addWidget(muted(
            "Each curve is scaled to its own range, larger is better; "
            "triangles mark each metric's peak. Click a legend entry to hide "
            "it, a point to show its slice."))

        self.caption = muted()
        layout.addWidget(self.caption)

        again = QHBoxLayout()
        again.addWidget(muted("Search again from"))
        self.low, self.high = QDoubleSpinBox(), QDoubleSpinBox()
        for box, value in ((self.low, search.low), (self.high, search.high)):
            box.setRange(-2000.0, 2000.0)
            box.setDecimals(1)
            box.setSuffix(" px")
            box.setValue(value)
            again.addWidget(box)
            if box is self.low:
                again.addWidget(muted("to"))
        again.addWidget(muted("in"))
        self.steps = QSpinBox()
        self.steps.setRange(3, 101)
        self.steps.setValue(int(search.steps))
        self.steps.setSuffix(" steps")
        again.addWidget(self.steps)
        again.addWidget(muted("by"))
        self.metric = QComboBox()
        for name, label in FOCUS_METRIC_LABELS.items():
            self.metric.addItem(name, name)
            self.metric.setItemData(self.metric.count() - 1, label,
                                    Qt.ToolTipRole)
        self.metric.setCurrentText(search.metric)
        again.addWidget(self.metric)
        self.search_again = button(
            "Search again", "mdi6.restart",
            tooltip="Submit the axis search over this range; like the first, "
                    "it writes its best shift to the config and its slices "
                    "beside these")
        self.search_again.setEnabled(not running)
        if running:
            self.search_again.setToolTip("The axis search is still running")
        self.search_again.clicked.connect(self._again)
        again.addWidget(self.search_again)
        again.addStretch(1)
        layout.addLayout(again)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.use = button("Use this shift", "mdi6.check", role="primary",
                          colour=style.ON_ACCENT,
                          tooltip="Write it to recon.axis_shift_px")
        self.use.clicked.connect(lambda: self._use())
        buttons.addButton(self.use, QDialogButtonBox.AcceptRole)
        if summary.best is not None:
            # The search refines between candidates, so the best value may
            # have no preview of its own.
            use_best = button(f"Use best {summary.best:+.2f} px",
                              "mdi6.target",
                              tooltip="The refined value the search chose")
            use_best.clicked.connect(lambda: self._use(summary.best))
            buttons.addButton(use_best, QDialogButtonBox.ActionRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        if previews:
            self.list.setCurrentRow(best_row)

    @staticmethod
    def _metrics(previews, summary, metric):
        from mobato.pipeline.autofocus import read_metrics
        if previews:
            found = read_metrics(previews[0][1].parent)
            if found:
                return found
        return {value: {metric: score} for value, score in summary.scores.items()}

    def _pick(self, value: float) -> None:
        rows = [abs(v - value) for v, _ in self.previews]
        if rows:
            self.list.setCurrentRow(rows.index(min(rows)))

    def _show(self, row: int) -> None:
        if row < 0:
            return
        from mobato.io.writers import read_tiff
        value, path = self.previews[row]
        self.plot.set_selected(value)
        try:
            image = read_tiff(path)
        except Exception as exc:  # noqa: BLE001 - shown in place
            self.image.set(Panel(f"cannot read {path.name}: {exc}", None))
            return
        self.image.set(Panel(f"shift {value:+.2f} px", image, path))
        self.caption.setText(path.name)

    def _again(self) -> None:
        low, high = self.low.value(), self.high.value()
        if not high > low:
            self.caption.setText("The range needs its upper end above the lower.")
            return
        self.rerun = FocusSearch(low, high, self.steps.value(),
                                 self.metric.currentData())
        self.accept()

    def _use(self, value: float | None = None) -> None:
        if value is None:
            item = self.list.currentItem()
            if item is None:
                return
            value = item.data(Qt.UserRole)
        self.chosen = float(value)
        self.accept()


def style_colour(colour: str):
    from qtpy.QtGui import QColor
    return QColor(colour)
