"""How long each of a scan's jobs waited in the queue and ran, from sacct."""

from __future__ import annotations

import datetime as dt

from qtpy.QtCore import Qt
from qtpy.QtGui import QColor, QGuiApplication
from qtpy.QtWidgets import (QDialog, QDialogButtonBox, QHeaderView,
                            QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from mobato.execution.timing import duration
from mobato.gui import style
from mobato.gui.widgets import button, muted

COLUMNS = ("STEP", "JOB", "TASKS", "SUBMITTED", "QUEUED", "RAN",
           "PER TASK", "LONGEST TASK", "TASK TIME")


def rows(timings, now: dt.datetime | None = None) -> list[list[str]]:
    """One row of text per step, in `COLUMNS` order."""
    now = now or dt.datetime.now()
    found = []
    for entry in timings:
        t = entry.timing
        if t is None:
            found.append([entry.label, entry.job, "", "", "", "no record in sacct",
                          "", "", ""])
            continue
        done = sum(c for s, c in t.states.items() if s == "COMPLETED")
        tasks = f"{done} of {t.tasks}" if done != t.tasks else str(t.tasks)
        wall = duration(t.wall_s(now))
        if t.started is None:
            wall = "waiting"
        elif not t.finished:
            wall += " so far"
        found.append([
            entry.label, entry.job, tasks,
            t.submitted.strftime("%d.%m. %H:%M") if t.submitted else "",
            duration(t.queued_s), wall, duration(t.median_task_s),
            duration(t.max_task_s),
            duration(t.total_task_s) if t.task_seconds else ""])
    return found


def overall(timings, now: dt.datetime | None = None) -> str:
    """First submission to the last end, over every job."""
    known = [e.timing for e in timings if e.timing is not None]
    submitted = [t.submitted for t in known if t.submitted]
    if not submitted:
        return "sacct knows none of the scan's jobs."
    running = any(not t.finished for t in known)
    end = (now or dt.datetime.now()) if running else max(
        t.ended for t in known if t.ended)
    span = duration((end - min(submitted)).total_seconds())
    total = duration(sum(t.total_task_s for t in known))
    return (f"First submission to {'now' if running else 'last end'}: {span}. "
            f"Task time over all jobs: {total}.")


class TimingDialog(QDialog):

    def __init__(self, timings, *, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1100, 520)
        layout = QVBoxLayout(self)
        layout.addWidget(muted(overall(timings)))
        layout.addWidget(muted(
            "Queued: submission to the first task's start, including waiting "
            "for the step before. Ran: first task's start to the last one's "
            "end. Per task: median run time. Task time: run time summed over "
            "the tasks. Newest job of each step."))

        self.table = QTreeWidget()
        self.table.setColumnCount(len(COLUMNS))
        self.table.setHeaderLabels(COLUMNS)
        self.table.setRootIsDecorated(False)
        self.table.setUniformRowHeights(True)
        header = self.table.header()
        for column in range(len(COLUMNS)):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setStretchLastSection(False)
        self.text = rows(timings)
        for entry, values in zip(timings, self.text):
            item = QTreeWidgetItem(values)
            for column in range(2, len(COLUMNS)):
                item.setTextAlignment(column, Qt.AlignRight | Qt.AlignVCenter)
            t = entry.timing
            if t is not None and not t.finished:
                item.setForeground(5, QColor(style.TONES["running"]))
            self.table.addTopLevelItem(item)
        layout.addWidget(self.table, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        copy = button("Copy as text", "mdi6.content-copy",
                      tooltip="Copy the table, tab-separated")
        copy.clicked.connect(self._copy)
        buttons.addButton(copy, QDialogButtonBox.ActionRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _copy(self) -> None:
        lines = ["\t".join(COLUMNS)] + ["\t".join(r) for r in self.text]
        QGuiApplication.clipboard().setText("\n".join(lines))
