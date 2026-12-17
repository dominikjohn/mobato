"""Binning a finished volume after the fact: which volume, by how much, and
whether its full-resolution slices are deleted once the binned volume is
complete."""

from __future__ import annotations

from qtpy.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                            QFormLayout, QVBoxLayout)

from mobato.gui import style, workflow
from mobato.gui.widgets import button, in_background, muted


def _gigabytes(size: int) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e8 else f"{size / 1e6:.1f} MB"


class BinDialog(QDialog):
    """`chosen` holds (source, factor, delete) once accepted."""

    def __init__(self, facts, sources: list, *, selected: str | None = None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Bin volume – {facts.name}")
        self.resize(560, 300)
        self.facts = facts
        self.sources = sources
        self.chosen = None
        self.sizes: dict[str, int] = {}
        self.closed = False

        layout = QVBoxLayout(self)
        layout.addWidget(muted(
            "Bins the reconstructed slices along all three axes into "
            "reco_b<N> beside them (reco_T_b<N>, reco_df_b<N>), in a CPU job. "
            "The voxel grows by the factor; values are means."))
        form = QFormLayout()
        self.volume = QComboBox()
        for source in sources:
            self.volume.addItem(f"{source.label} ({source.slices} slices)")
        if selected is not None:
            for index, source in enumerate(sources):
                if selected in (source.label, source.run + ":" + source.signal):
                    self.volume.setCurrentIndex(index)
        self.volume.currentIndexChanged.connect(lambda *_: self._update())
        form.addRow("Volume", self.volume)
        self.factor = QComboBox()
        for factor in workflow.BIN_FACTORS:
            self.factor.addItem(f"{factor}×", factor)
        self.factor.currentIndexChanged.connect(lambda *_: self._update())
        form.addRow("Binning", self.factor)
        self.delete = QCheckBox("Delete the full-resolution slices once the "
                                "binned volume is complete")
        self.delete.toggled.connect(lambda *_: self._update())
        form.addRow("", self.delete)
        layout.addLayout(form)

        self.note = muted()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        layout.addStretch(1)

        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.submit = button("Submit", "mdi6.play", role="primary",
                             colour=style.ON_ACCENT)
        self.submit.clicked.connect(self._accept)
        buttons.addButton(self.submit, QDialogButtonBox.AcceptRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._update()

    def _source(self):
        index = self.volume.currentIndex()
        return self.sources[index] if 0 <= index < len(self.sources) else None

    def _measure(self, source) -> None:
        directory = source.directory(self.facts)

        def work():
            total = 0
            for path in directory.glob("*.tif"):
                try:
                    total += path.stat().st_size
                except OSError:
                    pass
            return total

        def done(total):
            self.sizes[str(directory)] = total
            if not self.closed:
                self._update()

        in_background(work, done, lambda message: None)

    def _update(self) -> None:
        source = self._source()
        self.submit.setEnabled(source is not None)
        if source is None:
            self.note.setText("No volume is reconstructed and complete.")
            return
        factor = self.factor.currentData()
        directory = source.directory(self.facts)
        size = self.sizes.get(str(directory))
        if size is None:
            self._measure(source)
        text = f"{source.slices} slices become {-(-source.slices // factor)}"
        if size is not None:
            text += (f", {_gigabytes(size)} become about "
                     f"{_gigabytes(size // factor ** 3)}")
        text += "."
        if self.delete.isChecked():
            text += (f" Then {source.run}/{source.channel} is deleted"
                     + (f", freeing {_gigabytes(size)}" if size else "")
                     + ". It cannot be undone; reconstructing again at full "
                       "resolution redoes the reconstruction.")
            self.note.setStyleSheet(f"color: {style.TONES['failed']};")
        else:
            self.note.setStyleSheet("")
        self.note.setText(text)

    def _accept(self) -> None:
        source = self._source()
        if source is None:
            return
        self.chosen = (source, self.factor.currentData(),
                       self.delete.isChecked())
        self.accept()

    def done(self, result) -> None:  # noqa: A003 - Qt's name
        self.closed = True
        super().done(result)
