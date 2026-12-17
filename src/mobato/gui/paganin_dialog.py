"""Choosing a Paganin filter: delta/beta by slider, or from a stain and the
bulk material at the scan's energy; the step-mean transmission of one
projection filtered as it changes; slices at several values from a GPU job.
`chosen` holds (delta/beta, stain, bulk) once accepted."""

from __future__ import annotations

import math

import numpy as np
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDialog,
                            QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                            QHBoxLayout, QLineEdit, QListWidget,
                            QListWidgetItem, QRadioButton, QSlider, QSpinBox,
                            QVBoxLayout, QWidget)

from mobato import optics
from mobato.gui import workflow
from mobato.gui.preview import Panel
from mobato.gui.preview_dialog import ImagePanel
from mobato.gui.widgets import button, in_background, muted, section

#: The slider's range of delta/beta, on a log scale, and its steps.
LOW, HIGH, TICKS = 1.0, 20000.0, 400
#: The projection is binned this much for the preview, so the filter keeps up
#: with the slider.
PREVIEW_BINNING = 2
#: Seconds between looks for new slices.
POLL_S = 10.0
#: The slice job's values, as factors of the chosen one.
SWEEP_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)


def to_slider(value: float) -> int:
    value = min(max(value, LOW), HIGH)
    return round(TICKS * math.log(value / LOW) / math.log(HIGH / LOW))


def from_slider(position: int) -> float:
    return LOW * (HIGH / LOW) ** (position / TICKS)


class PaganinDialog(QDialog):
    def __init__(self, facts, cluster, *, parent=None):
        super().__init__(parent)
        from mobato.io.layout import Layout

        self.setWindowTitle(f"Filtered attenuation – {facts.name}")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(1300, 860)
        self.facts, self.cluster = facts, cluster
        self.layout_ = Layout(root=facts.root, scan=facts.name, subdir=facts.subdir)
        self.chosen: tuple[float, str | None, str | None] | None = None
        self.metadata = None
        self.source = None          # the binned, normalised projection
        self.busy = False
        self.dirty = False
        self.job: str | None = None

        layout = QHBoxLayout(self)
        controls = QWidget()
        controls.setFixedWidth(400)
        side = QVBoxLayout(controls)
        side.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(controls)
        images = QVBoxLayout()
        layout.addLayout(images, 1)

        self.status = muted("Reading the scan's geometry…")
        side.addWidget(self.status)

        side.addWidget(section("delta/beta"))
        self.by_value = QRadioButton("Set by hand")
        self.by_material = QRadioButton("From a stain and the bulk material")
        group = QButtonGroup(self)
        for radio in (self.by_value, self.by_material):
            group.addButton(radio)
            side.addWidget(radio)
        self.by_value.setChecked(True)
        group.buttonToggled.connect(lambda *_: self._mode())

        row = QHBoxLayout()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, TICKS)
        self.value = QDoubleSpinBox()
        self.value.setRange(0.0, HIGH)
        self.value.setDecimals(1)
        self.value.setValue(250.0)
        self.slider.setValue(to_slider(250.0))
        self.slider.valueChanged.connect(
            lambda position: self.value.setValue(round(from_slider(position), 1)))
        self.value.valueChanged.connect(self._value_changed)
        row.addWidget(self.slider, 1)
        row.addWidget(self.value)
        side.addLayout(row)

        form = QFormLayout()
        self.stain = QComboBox()
        self.stain.addItem("none", None)
        for key, material in optics.STAINS.items():
            self.stain.addItem(material.label, key)
        self.bulk = QComboBox()
        for key, material in optics.BULK.items():
            self.bulk.addItem(material.label, key)
        self.energy = QDoubleSpinBox()
        self.energy.setRange(1.0, 300.0)
        self.energy.setDecimals(2)
        self.energy.setSuffix(" keV")
        for widget in (self.stain, self.bulk):
            widget.currentIndexChanged.connect(lambda *_: self._from_materials())
        self.energy.valueChanged.connect(lambda *_: self._from_materials())
        form.addRow("Stain", self.stain)
        form.addRow("Bulk", self.bulk)
        form.addRow("Energy", self.energy)
        side.addLayout(form)
        self.material_note = muted()
        side.addWidget(self.material_note)

        side.addWidget(section("Projection"))
        form = QFormLayout()
        self.index = QSpinBox()
        self.index.setRange(0, max(0, (facts.geometry.n_projections or 1) - 1))
        self.index.setValue((facts.geometry.n_projections or 0) // 4)
        self.index.editingFinished.connect(self._load_projection)
        form.addRow("Index", self.index)
        side.addLayout(form)
        self.minus_log = QCheckBox("Show −ln T, the line integral")
        self.minus_log.toggled.connect(lambda *_: self._show())
        side.addWidget(self.minus_log)
        self.unfiltered = QCheckBox("Show unfiltered")
        self.unfiltered.toggled.connect(lambda *_: self._show())
        side.addWidget(self.unfiltered)

        side.addWidget(section("Slices"))
        side.addWidget(muted("A GPU job reconstructs a few rows at several "
                             "delta/beta, in 1/cm; select one to see it."))
        form = QFormLayout()
        self.values = QLineEdit()
        self.values.setToolTip("delta/beta values, separated by commas")
        form.addRow("Values", self.values)
        self.row = QSpinBox()
        height = (facts.geometry.frame_shape or (2048, 0))[0]
        self.row.setRange(0, max(0, height - 1))
        self.row.setValue(height // 2)
        form.addRow("Row", self.row)
        side.addLayout(form)
        self.sweep = button("Reconstruct slices", "mdi6.play",
                            tooltip="Submit mobato paganin-sweep on a GPU node")
        self.sweep.clicked.connect(self._submit_sweep)
        side.addWidget(self.sweep)
        self.slices = QListWidget()
        self.slices.currentItemChanged.connect(lambda *_: self._show_slice())
        side.addWidget(self.slices, 1)

        self.projection = ImagePanel()
        images.addWidget(self.projection, 3)
        self.slice = ImagePanel()
        images.addWidget(self.slice, 2)

        self.submit_now = True
        bottom = QHBoxLayout()
        self.now = QCheckBox("Reconstruct it now")
        self.now.setChecked(True)
        bottom.addWidget(self.now)
        bottom.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.add = button("Add filtered attenuation", "mdi6.plus", role="primary")
        self.add.clicked.connect(self._accept)
        buttons.addButton(self.add, QDialogButtonBox.AcceptRole)
        buttons.rejected.connect(self.reject)
        bottom.addWidget(buttons)
        side.addLayout(bottom)

        self.recompute = QTimer(self)
        self.recompute.setSingleShot(True)
        self.recompute.setInterval(150)
        self.recompute.timeout.connect(self._filter)
        self.timer = QTimer(self)
        self.timer.setInterval(int(POLL_S * 1000))
        self.timer.timeout.connect(self._poll)
        self.timer.start()

        missing = optics.missing()
        if missing:
            self.by_material.setEnabled(False)
            self.by_material.setToolTip(missing)
        self._mode()
        self._suggest_values()
        self._read_geometry()
        self._poll()

    # ------------------------------------------------------------ geometry

    def _read_geometry(self) -> None:
        config = self.facts.config

        def read():
            from mobato.loaders import create_loader
            loader = create_loader(config.scan.loader, config.scan.path,
                                   config.scan.name, **config.scan.options)
            return loader.metadata().overridden_by(config.geometry)

        def done(metadata):
            self.metadata = metadata
            missing = [name for name in ("energy_ev", "pixel_size_m",
                                         "propagation_distance_m")
                       if getattr(metadata, name) is None]
            if missing:
                self.status.setText(f"The filter needs geometry.{missing[0]}, "
                                    f"which the scan does not record.")
                self.add.setEnabled(False)
                return
            self.energy.blockSignals(True)
            self.energy.setValue(metadata.energy_ev / 1000)
            self.energy.blockSignals(False)
            self.status.setText(
                f"{metadata.energy_ev / 1000:.4g} keV, "
                f"{metadata.propagation_distance_m * 1000:.4g} mm, "
                f"{metadata.pixel_size_m * 1e6:.4g} µm pixels")
            self._from_materials()
            self._load_projection()

        in_background(read, done,
                      lambda message: self.status.setText(f"Cannot read the "
                                                          f"geometry: {message}"))

    # ---------------------------------------------------------- the value

    def _mode(self) -> None:
        by_hand = self.by_value.isChecked()
        self.slider.setEnabled(by_hand)
        self.value.setEnabled(by_hand)
        for widget in (self.stain, self.bulk, self.energy):
            widget.setEnabled(not by_hand)
        if not by_hand:
            self._from_materials()
        else:
            self.material_note.setText("")

    def _from_materials(self) -> None:
        if self.by_value.isChecked() or optics.missing():
            return
        stain = self.stain.currentData()
        bulk = optics.BULK[self.bulk.currentData()]
        energy = self.energy.value() * 1000
        try:
            value = optics.delta_beta(
                optics.STAINS[stain] if stain else None, bulk, energy)
        except Exception as exc:  # noqa: BLE001 - shown in place
            self.material_note.setText(f"Cannot compute: {exc}")
            return
        what = (f"the contrast of {optics.STAINS[stain].label.lower()} to "
                f"{bulk.label.lower()}" if stain else bulk.label.lower())
        self.material_note.setText(f"delta/beta {value:.4g}: {what} at "
                                   f"{energy / 1000:.4g} keV (xraylib)")
        self.value.blockSignals(True)
        self.value.setValue(round(value, 1))
        self.value.blockSignals(False)
        self.slider.blockSignals(True)
        self.slider.setValue(to_slider(value))
        self.slider.blockSignals(False)
        self._value_changed()

    def _value_changed(self, *_) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(to_slider(self.value.value()))
        self.slider.blockSignals(False)
        self._suggest_values()
        self.recompute.start()

    def _suggest_values(self) -> None:
        value = self.value.value() or 250.0
        self.values.setText(", ".join(f"{value * f:.4g}" for f in SWEEP_FACTORS))

    # --------------------------------------------------------- projection

    def _load_projection(self) -> None:
        index = self.index.value()
        path = self.layout_.path("attenuation", index)
        config = self.facts.config

        def read():
            from mobato.io.writers import read_tiff
            from mobato.pipeline.binning import bin_image
            from mobato.pipeline.paganin import background_of, normalise
            image = np.asarray(read_tiff(path), dtype=np.float32)
            image = normalise(image, background_of(config, image.shape))
            return bin_image(image, PREVIEW_BINNING)

        def done(image):
            self.source = image
            self._filter()

        in_background(read, done, lambda message: self.projection.set(
            Panel(f"projection {index}: {message}", None)))

    def _filter(self) -> None:
        if self.source is None or self.metadata is None:
            return
        if self.busy:
            self.dirty = True
            return
        self.busy = True
        source, metadata, value = self.source, self.metadata, self.value.value()

        def work():
            from mobato.pipeline.paganin import paganin_filter
            return paganin_filter(
                source, delta_beta=value,
                distance_m=metadata.propagation_distance_m,
                wavelength=optics.wavelength_m(metadata.energy_ev),
                pixel_size_m=metadata.pixel_size_m * PREVIEW_BINNING)

        def done(filtered):
            self.busy = False
            self.filtered = filtered
            self._show()
            if self.dirty:
                self.dirty = False
                self._filter()

        def failed(message):
            self.busy = False
            self.projection.set(Panel(f"cannot filter: {message}", None))

        in_background(work, done, failed)

    def _show(self) -> None:
        image = getattr(self, "filtered", None)
        if image is None:
            return
        if self.unfiltered.isChecked():
            image = self.source
        title = (f"projection {self.index.value()}, "
                 + ("unfiltered" if self.unfiltered.isChecked()
                    else f"δ/β {self.value.value():.4g}"))
        if self.minus_log.isChecked():
            image = -np.log(np.clip(image, 1e-4, None))
            title += ", −ln T"
        self.projection.set(Panel(title, image))

    # ------------------------------------------------------------- slices

    def _values(self) -> list[float]:
        values = []
        for part in self.values.text().replace(";", ",").split(","):
            try:
                value = float(part)
            except ValueError:
                continue
            if value > 0:
                values.append(value)
        return values

    def _submit_sweep(self) -> None:
        import shutil
        values = self._values()
        if not values:
            self.status.setText("Type the delta/beta values to reconstruct.")
            return
        if shutil.which("sbatch") is None:
            self.status.setText("sbatch is not on PATH here; submit from a "
                                "Maxwell display or login node.")
            return
        self.sweep.setEnabled(False)
        facts, cluster, row = self.facts, self.cluster, self.row.value()

        def done(job):
            self.job = job
            self.status.setText(f"Slices: job {job} submitted; they appear "
                                f"below as they are done.")
            self.sweep.setEnabled(True)

        def failed(message):
            self.status.setText(f"Slices not submitted: {message}")
            self.sweep.setEnabled(True)

        in_background(lambda: workflow.submit_paganin_sweep(
            facts, cluster, values, row=row), done, failed)

    def _poll(self) -> None:
        from mobato.pipeline.paganin import read_scores, sweep_dir
        directory = sweep_dir(self.facts.config, self.row.value())
        scores = read_scores(directory)
        shown = {self.slices.item(k).data(Qt.UserRole)
                 for k in range(self.slices.count())}
        for value in sorted(scores):
            if value in shown:
                continue
            item = QListWidgetItem(f"δ/β {value:.4g}")
            item.setData(Qt.UserRole, value)
            item.setData(Qt.UserRole + 1, str(directory / scores[value]["preview"]))
            self.slices.addItem(item)
        self.slices.sortItems()

    def _show_slice(self) -> None:
        item = self.slices.currentItem()
        if item is None:
            return
        from mobato.io.writers import read_tiff
        try:
            image = read_tiff(item.data(Qt.UserRole + 1))
        except Exception as exc:  # noqa: BLE001 - shown in place
            self.slice.set(Panel(f"cannot read: {exc}", None))
            return
        self.slice.set(Panel(f"slice, δ/β {item.data(Qt.UserRole):.4g}", image,
                             unit="1/cm",
                             quantity="Linear attenuation coefficient"))

    # ------------------------------------------------------------- accept

    def _accept(self) -> None:
        value = self.value.value()
        if value <= 0:
            self.status.setText("delta/beta must be above 0.")
            return
        stain = bulk = None
        if self.by_material.isChecked():
            stain = self.stain.currentData()
            bulk = self.bulk.currentData() if stain else None
        self.chosen = (round(value, 1), stain, bulk)
        self.submit_now = self.now.isChecked()
        self.accept()

    def done(self, result: int) -> None:  # noqa: D401 - Qt's name
        self.timer.stop()
        super().done(result)
