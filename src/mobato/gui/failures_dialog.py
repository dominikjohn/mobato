"""Why a step's array tasks ended without completing: sacct's state, exit
code, node and memory per task, a cause in words, and the end of its log."""

from __future__ import annotations

from qtpy.QtCore import Qt
from qtpy.QtGui import QColor, QFont, QGuiApplication
from qtpy.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout,
                            QHeaderView, QPlainTextEdit, QSplitter,
                            QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from mobato.gui import style
from mobato.gui.widgets import button, muted
from mobato.gui.workflow import TaskEnd, summarize_ends

COLUMNS = ("TASK", "STATE", "CAUSE", "NODE", "RAN", "MEMORY")


class FailuresDialog(QDialog):

    def __init__(self, ends: list[TaskEnd], *, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1000, 720)
        self.ends = ends

        layout = QVBoxLayout(self)
        summary = summarize_ends(ends)
        text = (f"{sum(end.count for end in ends)} task(s) ended without "
                f"completing: " + "; ".join(summary) if ends else
                "No task of this step's jobs ended without completing, "
                "as far as sacct knows.")
        if any(not end.started for end in ends):
            text += ("\nTasks cancelled before they started never ran: a job "
                     "they waited on was cancelled or failed, or they were "
                     "cancelled by hand. Resubmit the step.")
        head = muted(text)
        head.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(head)

        split = QSplitter(Qt.Vertical)
        self.table = QTreeWidget()
        self.table.setColumnCount(len(COLUMNS))
        self.table.setHeaderLabels(COLUMNS)
        self.table.setRootIsDecorated(False)
        self.table.setUniformRowHeights(True)
        header = self.table.header()
        for column in range(len(COLUMNS)):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setStretchLastSection(False)
        tones = {"PREEMPTED": "running", "CANCELLED": "raw"}
        for end in ends:
            item = QTreeWidgetItem([end.label, end.state.lower(), end.cause,
                                    end.node, end.elapsed, end.memory])
            item.setToolTip(2, end.cause)
            colour = style.TONES.get(tones.get(end.state, "failed"),
                                     style.TONES["failed"])
            item.setForeground(1, QColor(colour))
            self.table.addTopLevelItem(item)
        self.table.currentItemChanged.connect(lambda *_: self._show())
        split.addWidget(self.table)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Select a task to see the end of its log.")
        font = QFont(style.MONO.split(",")[0].strip("'"))
        font.setStyleHint(QFont.Monospace)
        self.log.setFont(font)
        split.addWidget(self.log)
        split.setSizes([340, 300])
        layout.addWidget(split, 1)

        row = QHBoxLayout()
        self.path = muted()
        row.addWidget(self.path, 1)
        self.copy = button("", "mdi6.content-copy", tooltip="Copy the log path")
        self.copy.clicked.connect(self._copy)
        row.addWidget(self.copy)
        layout.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        if ends:
            self.table.setCurrentItem(self.table.topLevelItem(0))
        else:
            self._show()

    def _current(self) -> TaskEnd | None:
        index = self.table.indexOfTopLevelItem(self.table.currentItem())
        return self.ends[index] if 0 <= index < len(self.ends) else None

    def _show(self) -> None:
        end = self._current()
        self.copy.setEnabled(end is not None and end.log is not None)
        if end is None:
            self.path.setText("")
            self.log.setPlainText("")
            return
        details = (f"exit code {end.exit_code}, ran {end.elapsed or '?'} of "
                   f"{end.time_limit or '?'}, memory {end.memory or '?'}")
        if not end.started:
            self.path.setText(f"Task(s) {end.label} never started, so there "
                              f"is no log.")
            self.log.setPlaceholderText("No log: the task never started.")
            self.log.setPlainText("")
            return
        self.log.setPlaceholderText("No log found for this task.")
        if end.log is None:
            self.path.setText(f"{details}. No log found for task {end.label}.")
            self.log.setPlainText("")
            return
        self.path.setText(f"{details}. {end.log} (last {len(end.tail)} lines)")
        self.log.setPlainText("\n".join(end.tail))
        self.log.verticalScrollBar().setValue(
            self.log.verticalScrollBar().maximum())

    def _copy(self) -> None:
        end = self._current()
        if end is not None and end.log is not None:
            QGuiApplication.clipboard().setText(str(end.log))
