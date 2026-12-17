"""Finding the stitch offset of a double field of view: a guess from the
overlap of opposing projections, then a GPU job reconstructing preview
slices at offsets around it, submitted once the guess is in and listed as
they arrive. Opened beside the main window."""

from __future__ import annotations

import socket

from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtpy.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QFormLayout,
                            QHBoxLayout, QListWidget, QListWidgetItem,
                            QProgressBar, QSpinBox, QSplitter, QVBoxLayout,
                            QWidget)

from mobato.gui import style, workflow
from mobato.gui.metric_plot import MetricPlot
from mobato.gui.preview import Panel
from mobato.gui.preview_dialog import ImagePanel
from mobato.gui.widgets import button, in_background, muted

#: Seconds between looks for new previews and the job's state.
POLL_S = 5.0

CHANNEL_LABELS = {"T": "Transmission", "Int_q": "Integrated phase"}



class _Progress(QObject):
    changed = Signal(int, int, str)


class StitchOffsetDialog(QDialog):
    """`accepted_offset` and `accepted_side` hold what was written, once
    "Use" was pressed. Non-modal: open with show()."""

    def __init__(self, facts, cluster, *, on_written=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Stitch offset – {facts.name}")
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.facts = facts
        self.cluster = cluster
        self.on_written = on_written
        self.guess = None
        self.job: str | None = None
        self.job_state = ""
        # Where a sweep can run is looked up first; the automatic sweep
        # waits for it.
        self.places_known = False
        self.ended = ""
        self.expected = 0
        # The sweep starts on its own once the guess is in, unless the
        # first look at the previews finds some.
        self.auto_sweep = False
        self.polled = False
        self.closed = False
        self.busy = False
        self.entries: dict[float, dict] = {}
        self.accepted_offset: float | None = None
        self.accepted_side: str | None = None
        record = facts.jobs.get(workflow.STITCH_SEARCH)
        if record is not None and record.active:
            self.job = record.job

        layout = QVBoxLayout(self)
        self.host = socket.gethostname().split(".")[0]
        self.status = muted(f"Guessing here on {self.host}, from the overlap "
                            f"of opposing projections…")
        layout.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setMaximumHeight(6)
        self.bar.setRange(0, 0)
        self._progress = _Progress()
        self._progress.changed.connect(self._advance)
        layout.addWidget(self.bar)

        controls = QWidget()
        controls.setObjectName("form")
        form = QFormLayout(controls)
        form.setContentsMargins(0, 0, 0, 0)
        guess_row = QHBoxLayout()
        self.guess_label = muted("…")
        guess_row.addWidget(self.guess_label, 1)
        self.use_guess = button("Use the guess", "mdi6.check",
                                tooltip="Write the guessed offset and axis "
                                        "side to the config")
        self.use_guess.setEnabled(False)
        self.use_guess.clicked.connect(
            lambda: self._use(self.guess.offset_px if self.guess else None))
        guess_row.addWidget(self.use_guess)
        form.addRow("Guess", guess_row)

        self.side = QComboBox()
        self.side.addItem("from the guess", None)
        self.side.addItem("left", "left")
        self.side.addItem("right", "right")
        self.side.setToolTip("Side of the frame the rotation axis is near: "
                             "where the sample runs off the frame")
        self.side.setMaximumWidth(220)
        form.addRow("Axis side", self.side)

        sweep_row = QHBoxLayout()
        height = (facts.geometry.frame_shape or (2048, 0))[0]
        self.row = QSpinBox()
        self.row.setRange(0, max(0, height - 1))
        self.row.setValue(height // 2)
        self.row.setPrefix("row ")
        self.row.valueChanged.connect(lambda *_: self._reload())
        sweep_row.addWidget(self.row)
        self.channel = QComboBox()
        for key, label in CHANNEL_LABELS.items():
            self.channel.addItem(label, key)
        self.channel.currentIndexChanged.connect(lambda *_: self._reload())
        sweep_row.addWidget(self.channel)
        self.range = QDoubleSpinBox()
        self.range.setRange(1, 2000)
        self.range.setValue(40)
        self.range.setPrefix("± ")
        self.range.setSuffix(" px")
        sweep_row.addWidget(self.range)
        self.steps = QSpinBox()
        self.steps.setRange(3, 101)
        self.steps.setValue(17)
        self.steps.setSuffix(" offsets")
        sweep_row.addWidget(self.steps)
        self.sweep = button("Sweep on the GPU", "mdi6.play",
                            tooltip="Reconstruct the row at each offset around "
                                    "the guess, the guess first; previews "
                                    "appear as they are done")
        self.sweep.clicked.connect(lambda: self._submit(None))
        sweep_row.addWidget(self.sweep)
        sweep_row.addStretch(1)
        form.addRow("Sweep", sweep_row)
        self.where = QComboBox()
        self.where.addItem(f"queued in {cluster.gpu_partition}", None)
        self.where.setToolTip(
            "Where the sweep runs: as a step in an interactive job of yours "
            "on a GPU node, which starts at once, or as a new job in the "
            "queue")
        self.where.currentIndexChanged.connect(lambda *_: self._update_buttons())
        form.addRow("Run", self.where)
        layout.addWidget(controls)

        split = QSplitter(Qt.Horizontal)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(lambda *_: self._show_selected())
        split.addWidget(self.list)
        self.image = ImagePanel()
        split.addWidget(self.image)
        split.setSizes([300, 900])
        self.plot = MetricPlot("px")
        self.plot.picked.connect(self._pick)
        rows = QSplitter(Qt.Vertical)
        rows.addWidget(split)
        rows.addWidget(self.plot)
        rows.setStretchFactor(0, 3)
        rows.setStretchFactor(1, 1)
        rows.setSizes([520, 220])
        # Shown with the first preview; until then the dialog is the guess,
        # the sweep settings and the job's progress.
        self.results = QWidget()
        results = QVBoxLayout(self.results)
        results.setContentsMargins(0, 0, 0, 0)
        results.addWidget(rows, 1)
        results.addWidget(muted(
            "Each curve is scaled to its own range, larger is better; "
            "triangles mark each metric's peak. Click a legend entry to hide "
            "it, a point to show its slice."))
        self.results.hide()
        layout.addWidget(self.results, 1)

        buttons = QHBoxLayout()
        self.refine = button("Refine around this", "mdi6.magnify-plus-outline",
                             tooltip="A finer sweep of ± two steps around the "
                                     "selected offset")
        self.refine.clicked.connect(self._refine)
        buttons.addWidget(self.refine)
        buttons.addStretch(1)
        self.use = button("Use this offset", "mdi6.check-bold", role="primary",
                          colour=style.ON_ACCENT)
        self.use.clicked.connect(lambda: self._use(self._selected()))
        buttons.addWidget(self.use)
        close = button("Close")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.refine.hide()
        self.use.hide()
        self._update_buttons()
        self.resize(1000, self.sizeHint().height())

        self.timer = QTimer(self)
        self.timer.setInterval(int(POLL_S * 1000))
        self.timer.timeout.connect(self._poll)
        self.timer.start()

        in_background(self._guess_work, self._guessed, self._guess_failed)
        in_background(workflow.own_gpu_allocations, self._places,
                      lambda message: self._places([]))
        self._reload()

    # ------------------------------------------------------------- the guess

    def _guess_work(self):
        from mobato.pipeline.stitch_search import guess_offset
        # Not yet in the facts when the dialog opens during the first
        # listing, which does not open the scans.
        angles = workflow.scan_angles(self.facts)
        if not angles:
            raise ValueError("the scan's angles are unknown")

        def progress(done, total, what):
            if self.closed:
                raise RuntimeError("closed")
            self._progress.changed.emit(done, total, what)

        return guess_offset(self.facts.config, angles, progress=progress)

    def _advance(self, done: int, total: int, what: str) -> None:
        if self.closed or self.guess is not None:
            return
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.status.setText(f"Guessing here on {self.host}: {what} "
                            f"({done + 1} of {total})")

    def _guessed(self, guess) -> None:
        if self.closed:
            return
        self.guess = guess
        self.bar.hide()
        self.guess_label.setText(guess.describe())
        self.use_guess.setEnabled(True)
        self.auto_sweep = True
        self._sweep_if_new()
        self._update_buttons()

    def _places(self, allocations) -> None:
        if self.closed:
            return
        for index, allocation in enumerate(allocations):
            self.where.insertItem(index, allocation.describe(), allocation.job)
        if allocations:
            self.where.setCurrentIndex(0)
        self.places_known = True
        self._sweep_if_new()
        self._update_buttons()

    def _sweep_if_new(self) -> None:
        """Once the guess, the first look at the previews and the places to
        run are in: the sweep around the guess, unless one runs or this row
        has previews."""
        if (not (self.auto_sweep and self.polled and self.places_known)
                or self.closed):
            return
        self.auto_sweep = False
        if self.job is not None:
            return
        if self.entries:
            self.status.setText(
                "Previews from an earlier sweep of this row are listed; "
                "\"Sweep on the GPU\" runs another around the guess.")
            return
        self._submit(None)

    def _guess_failed(self, message: str) -> None:
        if self.closed:
            return
        self.bar.hide()
        self.guess_label.setText(f"no guess: {message}")
        self.status.setText("Set the axis side and sweep around an offset "
                            "typed in the config, or retrieve more first.")
        self._update_buttons()

    # ------------------------------------------------------------- the sweep

    def _axis_side(self) -> str | None:
        chosen = self.side.currentData()
        if chosen:
            return chosen
        return self.guess.axis_side if self.guess else None

    def _submit(self, around: float | None, *, half_range: float | None = None,
                steps: int | None = None) -> None:
        if around is None:
            around = self.guess.offset_px if self.guess else None
        job = workflow.stitch_search_job(
            around=around, axis_side=self._axis_side(),
            half_range=half_range or self.range.value(),
            steps=steps or self.steps.value(), row=self.row.value(),
            channel=self.channel.currentData())
        facts, cluster = self.facts, self.cluster
        allocation = self.where.currentData()
        # A sweep still waiting in the queue gives way to one starting now.
        queued = self.job if (self.job and allocation
                              and self.job_state == "PENDING") else None
        self.expected = steps or self.steps.value()
        self.sweep.setEnabled(False)
        self.status.setText(f"Starting in job {allocation}…" if allocation
                            else "Submitting…")

        def work():
            if queued:
                from mobato.execution.slurm import _shell
                _shell(f"scancel {queued}")
            return workflow.submit_stitch_search(facts, job, cluster,
                                                 allocation=allocation)

        def done(job_id):
            self.job, self.job_state = job_id, ""
            where = (f"started as step {job_id} in your job {allocation}"
                     if allocation else
                     f"submitted to {cluster.gpu_partition} as job {job_id}")
            self.status.setText(
                f"Sweep {where}" + (f"; queued job {queued} cancelled" if queued
                                    else "")
                + ". Previews appear here as the GPU finishes them.")
            self._update_buttons()

        def failed(message):
            self.status.setText(f"Not started: {message}")
            self._update_buttons()

        in_background(work, done, failed)

    def _refine(self) -> None:
        value = self._selected()
        if value is None:
            return
        values = sorted(self.entries)
        spacing = min((b - a for a, b in zip(values, values[1:])), default=4.0)
        self._submit(value, half_range=max(0.5, spacing), steps=9)

    # --------------------------------------------------------------- polling

    def _directory(self):
        from mobato.pipeline.stitch_search import sweep_dir
        return sweep_dir(self.facts.config, self.channel.currentData(),
                         self.row.value())

    def _poll(self) -> None:
        if self.closed or self.busy:
            return
        self.busy = True
        directory, job = self._directory(), self.job

        cluster = self.cluster

        def work():
            from mobato.pipeline.stitch_search import read_scores
            if not job:
                return read_scores(directory), {}, ""
            return (read_scores(directory), workflow.job_details(job),
                    workflow.last_log_line(job, cluster))

        def done(result):
            self.busy = False
            if self.closed:
                return
            if directory != self._directory():
                # The row or channel changed meanwhile; look again.
                self._poll()
                return
            entries, details, last = result
            if entries != self.entries:
                self._list(entries)
            if not self.polled:
                self.polled = True
                self._sweep_if_new()
            state = details.get("state", "")
            self.job_state = state
            if self.job and state and state not in workflow.ACTIVE_STATES:
                self.ended = (f"Job {self.job} {state.lower()} on "
                              f"{details.get('node') or '?'} after "
                              f"{details.get('elapsed') or '?'}")
                self.job = None
            if self.job:
                if state == "PENDING" or not state:
                    where = (f"waiting in {details['partition']}"
                             if details.get("partition") else "submitted")
                else:
                    # Steps of an allocation have no partition of their own.
                    within = (details.get("partition")
                              or f"in job {self.job.split('.')[0]}")
                    where = (f"{state.lower()} on {details.get('node')} "
                             f"({within}), {details.get('elapsed')}")
                text = (f"Job {self.job} {where}, {len(entries)} of "
                        f"{self.expected or '?'} preview(s)")
                if last:
                    text += f"\nLog: {last[-160:]}"
                self.status.setText(text)
            elif self.ended:
                self.status.setText(f"{self.ended}; {len(entries)} preview(s).")
            self._update_buttons()

        def failed(message):
            self.busy = False

        in_background(work, done, failed)

    def _reload(self) -> None:
        # Another row or channel: wait for its previews before sweeping.
        self.polled = False
        self.entries = {}
        self.list.clear()
        self.image.set(Panel("no preview selected", None))
        self._show_results(False)
        self._poll()

    def _show_results(self, shown: bool) -> None:
        if shown != self.results.isHidden():
            return
        self.results.setVisible(shown)
        self.refine.setVisible(shown)
        self.use.setVisible(shown)
        if shown:
            self.resize(max(self.width(), 1200), max(self.height(), 900))
        else:
            QTimer.singleShot(0, lambda: self.resize(
                self.width(), self.minimumSizeHint().height()))

    def _list(self, entries: dict[float, dict]) -> None:
        selected = self._selected()
        self.entries = entries
        self._show_results(bool(entries))
        scored = {v: e["score"] for v, e in entries.items() if "score" in e}
        best = max(scored, key=scored.get) if scored else None
        self.list.blockSignals(True)
        self.list.clear()
        for value in sorted(entries):
            entry = entries[value]
            text = f"{value:9.2f} px"
            if "score" in entry:
                text += f"   {entry['score']:.4g}"
            else:
                text += "   failed"
            marks = [m for m, on in (("guess", entry.get("guess")),
                                     ("← best", value == best)) if on]
            if marks:
                text += "   " + " ".join(marks)
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, value)
            if "error" in entry:
                item.setToolTip(entry["error"])
            self.list.addItem(item)
        self.list.blockSignals(False)
        from mobato.pipeline.autofocus import peaks
        metrics = {v: e.get("scores") or {e.get("metric", "score"): e["score"]}
                   for v, e in entries.items() if "score" in e}
        chosen = next((e.get("metric") for e in entries.values()
                       if e.get("metric")), None)
        self.plot.set_data(metrics, peaks(metrics) if metrics else {}, chosen)
        target = selected if selected in entries else best
        if target is not None:
            self.list.setCurrentRow(sorted(entries).index(target))

    def _selected(self) -> float | None:
        item = self.list.currentItem()
        return item.data(Qt.UserRole) if item is not None else None

    def _pick(self, value: float) -> None:
        values = sorted(self.entries)
        if value in values:
            self.list.setCurrentRow(values.index(value))

    def _show_selected(self) -> None:
        from mobato.pipeline.stitch_search import preview_path
        value = self._selected()
        self.plot.set_selected(value)
        self._update_buttons()
        if value is None or "error" in self.entries.get(value, {}):
            return
        path = preview_path(self._directory(), value)

        def done(image):
            if not self.closed and self._selected() == value:
                self.image.set(Panel(f"offset {value:.2f} px", image, path))

        def failed(message):
            if not self.closed:
                self.image.set(Panel(f"offset {value:.2f} px: {message}", None))

        from mobato.io.writers import read_tiff
        in_background(lambda: read_tiff(path), done, failed)

    # ------------------------------------------------------------ accepting

    def _use(self, value: float | None) -> None:
        side = self._axis_side()
        if value is None or side is None:
            self.status.setText("Choose the axis side first.")
            return
        entry = self.entries.get(value, {})
        side = entry.get("axis_side", side) if self.side.currentData() is None \
            else side
        workflow.set_stitch_offset(self.facts.config_path, value, side)
        self.accepted_offset, self.accepted_side = value, side
        if self.job:
            # The offset is chosen; the rest of the sweep is not needed.
            try:
                from mobato.execution.slurm import _shell
                _shell(f"scancel {self.job}")
            except Exception:  # noqa: BLE001 - it may have ended meanwhile
                pass
        if self.on_written is not None:
            self.on_written(value, side, self.job)
        self.close()

    def _update_buttons(self) -> None:
        selected = self._selected()
        usable = selected is not None and "score" in self.entries.get(selected, {})
        self.use.setEnabled(usable)
        self.refine.setEnabled(usable and self.job is None)
        # Without a guess here, the job guesses for itself. A sweep waiting
        # in the queue can be replaced by one starting in an allocation.
        replaces_queued = (self.job_state == "PENDING"
                           and self.where.currentData() is not None)
        self.sweep.setEnabled(self.job is None or replaces_queued)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt's name
        self.closed = True
        self.timer.stop()
        super().closeEvent(event)
