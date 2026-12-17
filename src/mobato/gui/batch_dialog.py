"""One scan's config applied to other scans of the same setup, optionally
with every step submitted."""

from __future__ import annotations

from qtpy.QtCore import Qt
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout,
                            QListWidget, QListWidgetItem, QVBoxLayout)

from mobato.gui import style
from mobato.gui.widgets import button, muted
from mobato.gui.workflow import SCAN_TYPES, BatchTarget, ScanAssessment


class BatchDialog(QDialog):
    """Once accepted, `chosen` holds the scans to configure, `keep_axis` and
    `submit` the options."""

    def __init__(self, source: ScanAssessment, targets: list[BatchTarget], *,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Apply the config of {source.name}")
        self.resize(640, 560)
        self.targets = targets
        self.chosen: list[BatchTarget] = []

        layout = QVBoxLayout(self)
        config = source.facts.config
        layout.addWidget(muted(
            f"Writes a config for each scan ticked: {source.name}'s "
            f"({SCAN_TYPES[source.facts.scan_type]}), with only the scan "
            f"changed. Its background areas are taken as they are and count "
            f"as checked. Scans that differ from {source.name} are not ticked; "
            f"the differences are listed."))

        self.list = QListWidget()
        for target in targets:
            text = target.name
            if target.differences:
                text += ": " + "; ".join(target.differences)
            item = QListWidgetItem(text)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if target.matches else Qt.Unchecked)
            if not target.matches:
                item.setForeground(QColor(style.TONES["failed"]))
            self.list.addItem(item)
        self.list.itemChanged.connect(lambda *_: self._update())
        layout.addWidget(self.list, 1)

        row = QHBoxLayout()
        for label, state in (("All", True), ("None", False)):
            pick = button(label)
            pick.clicked.connect(lambda _, state=state: self._tick(state))
            row.addWidget(pick)
        matching = button("Matching")
        matching.clicked.connect(self._tick_matching)
        row.addWidget(matching)
        row.addStretch(1)
        layout.addLayout(row)

        shift = config.recon.axis_shift_px if config is not None else 0.0
        self.keep_axis = QCheckBox(
            f"Keep the axis shift ({shift:+g} px) instead of searching each "
            f"scan's own")
        self.keep_axis.setVisible(bool(shift)
                                  and source.facts.scan_type != "double")
        layout.addWidget(self.keep_axis)
        self.submit = QCheckBox(
            "Submit every step of each scan, each waiting for the last, up to "
            "the first that needs a config field set")
        layout.addWidget(self.submit)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._update()

    def _items(self):
        return [self.list.item(i) for i in range(self.list.count())]

    def _tick(self, state: bool) -> None:
        for item in self._items():
            item.setCheckState(Qt.Checked if state else Qt.Unchecked)

    def _tick_matching(self) -> None:
        for item, target in zip(self._items(), self.targets):
            item.setCheckState(Qt.Checked if target.matches else Qt.Unchecked)

    def _ticked(self) -> list[BatchTarget]:
        return [target for item, target in zip(self._items(), self.targets)
                if item.checkState() == Qt.Checked]

    def _update(self) -> None:
        count = len(self._ticked())
        self.ok.setText(f"Write {count} config(s)")
        self.ok.setEnabled(count > 0)

    def _accept(self) -> None:
        self.chosen = self._ticked()
        self.accept()
