"""A dialog editing the config fields in `mobato.gui.settings.SETTINGS`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy.QtCore import Qt
from qtpy.QtGui import QFont
from qtpy.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                            QFormLayout, QFrame, QHBoxLayout, QLabel,
                            QLineEdit, QPlainTextEdit, QScrollArea, QSpinBox,
                            QVBoxLayout, QWidget)

from mobato.gui import settings, style
from mobato.gui.settings import Setting
from mobato.gui.widgets import button, muted, section


class ConfigDialog(QDialog):
    """Edits `config`; `changes` holds the dotted keys changed, once
    accepted. Values are checked by rebuilding the config before the dialog
    closes."""

    def __init__(self, config, *, title: str, note: str = "", cluster=None,
                 parent=None):
        super().__init__(parent)
        import sys
        from mobato.gui.workflow import ClusterSettings
        #: Where jobs run: backends are checked against its environment.
        self.cluster = cluster or ClusterSettings(environment=sys.prefix)
        self.setWindowTitle(title)
        self.setMinimumSize(560, 620)
        self.config = config
        self.initial = settings.values(config)
        self.changes: dict[str, Any] = {}
        self.result_config = config
        self.fields: dict[str, tuple[Setting, QWidget]] = {}

        outer = QVBoxLayout(self)
        outer.setSpacing(10)
        if note:
            outer.addWidget(muted(note))
        # Shown while the chosen backend is not installed for the jobs.
        self.install_bar = QWidget()
        bar = QHBoxLayout(self.install_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        self.install_text = muted()
        self.install_text.setStyleSheet(f"color: {style.TONES['failed']};")
        bar.addWidget(self.install_text, 1)
        self.install_button = button("Install…", "mdi6.download-outline",
                                     tooltip="The install steps, to copy or "
                                             "run as a job")
        self.install_button.clicked.connect(self._install)
        bar.addWidget(self.install_button)
        self.install_bar.hide()
        outer.addWidget(self.install_bar)

        body = QWidget()
        body.setObjectName("form")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 8, 0)
        for name in settings.sections():
            layout.addWidget(section(name))
            form = QFormLayout()
            form.setSpacing(8)
            form.setLabelAlignment(Qt.AlignLeft)
            for setting in settings.SETTINGS:
                if setting.section != name:
                    continue
                widget = self._widget(setting, self.initial.get(setting.key))
                if setting.help:
                    widget.setToolTip(setting.help)
                label = QLabel(setting.label)
                label.setFixedWidth(150)
                form.addRow(label, widget)
                self.fields[setting.key] = (setting, widget)
            layout.addLayout(form)
            layout.addSpacing(6)
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setObjectName("detail")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet(f"color: {style.TONES['failed']};")
        self.error.hide()
        outer.addWidget(self.error)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

        backend = self.fields.get("retrieval.backend")
        if backend is not None and "retrieval.darkfield" in self.fields:
            backend[1].currentIndexChanged.connect(lambda *_: self._darkfield())
            self._darkfield()
        if backend is not None:
            self._mark_backends()
            backend[1].currentIndexChanged.connect(lambda *_: self._installed())
            self._installed()
        eigenflats = self.fields.get("prep.use_eigenflats")
        if eigenflats is not None:
            eigenflats[1].toggled.connect(lambda *_: self._eigenflats())
            self._eigenflats()

    def _mark_backends(self) -> None:
        """Backends the job environment lacks: listed as not installed and
        not selectable, except the one the config already uses."""
        from mobato.gui import workflow
        combo = self.fields["retrieval.backend"][1]
        current = self.initial.get("retrieval.backend")
        model = combo.model()
        for index in range(combo.count()):
            name = combo.itemData(index)
            problem = workflow.backend_missing(name, self.cluster.environment)
            item = model.item(index)
            label = settings.choice_label("retrieval.backend", name)
            if problem:
                item.setText(f"{label} — not installed")
                item.setToolTip(problem)
                item.setEnabled(name == current)
            else:
                item.setText(label)
                item.setToolTip("")
                item.setEnabled(True)

    def _installed(self) -> None:
        from mobato.gui import workflow
        from mobato.retrieval import get_backend_class
        name = self.fields["retrieval.backend"][1].currentData()
        problem = workflow.backend_missing(name, self.cluster.environment)
        try:
            installable = get_backend_class(name).install_script(
                self.cluster.environment) is not None
        except Exception:  # noqa: BLE001 - unknown backend
            installable = False
        self.install_bar.setVisible(bool(problem))
        if problem:
            self.install_text.setText(
                f"{settings.choice_label('retrieval.backend', name)}: {problem}; "
                f"its jobs would fail.")
        self.install_button.setVisible(bool(problem) and installable)

    def _install(self) -> None:
        from mobato.gui.install_dialog import InstallDialog
        name = self.fields["retrieval.backend"][1].currentData()
        dialog = InstallDialog(name, settings.choice_label("retrieval.backend", name),
                               self.cluster, parent=self)
        dialog.exec() if hasattr(dialog, "exec") else dialog.exec_()
        self._mark_backends()
        self._installed()

    def _eigenflats(self) -> None:
        """The components only matter with eigenflats on."""
        on = self.fields["prep.use_eigenflats"][1].isChecked()
        if "prep.n_components" in self.fields:
            self.fields["prep.n_components"][1].setEnabled(on)

    def _darkfield(self) -> None:
        """The dark-field box follows the backend: off and fixed for one
        without a dark-field signal (umpa3)."""
        backend = self.fields["retrieval.backend"][1].currentData()
        setting, box = self.fields["retrieval.darkfield"]
        if settings.has_darkfield(backend):
            box.setEnabled(True)
            box.setToolTip(setting.help or "")
        else:
            box.setChecked(False)
            box.setEnabled(False)
            box.setToolTip(f"{backend} writes no dark-field signal")

    # ------------------------------------------------------------- widgets

    def _widget(self, setting: Setting, value) -> QWidget:
        kind = setting.kind
        if kind == "choice":
            widget = QComboBox()
            options = setting.options()
            if value not in [option for option, _ in options]:
                options.append((value, settings.choice_label(setting.key, value)))
            for option, label in options:
                widget.addItem(label, option)
            widget.setCurrentIndex([o for o, _ in options].index(value))
            return widget
        if kind == "bool":
            widget = QCheckBox()
            widget.setChecked(bool(value))
            return widget
        if kind == "int" and not setting.optional:
            widget = QSpinBox()
            widget.setRange(int(setting.minimum if setting.minimum is not None
                                else -10**6),
                            int(setting.maximum if setting.maximum is not None
                                else 10**6))
            widget.setValue(int(value or 0))
            return widget
        widget = QLineEdit()
        widget.setPlaceholderText(setting.placeholder
                                  or ("start:stop" if kind == "bound" else ""))
        if kind == "bound":
            widget.setText(settings.format_bound(value))
        elif value is not None:
            widget.setText(f"{value:g}" if isinstance(value, float)
                           else str(value))
        return widget

    def _read(self, setting: Setting, widget: QWidget):
        kind = setting.kind
        if kind == "choice":
            return widget.currentData()
        if kind == "bool":
            return widget.isChecked()
        if isinstance(widget, QSpinBox):
            return widget.value()
        text = widget.text().strip()
        if kind == "bound":
            return settings.parse_bound(text)
        if not text:
            if setting.optional:
                return None
            raise ValueError("needs a value")
        if kind == "int":
            return int(text)
        if kind == "float":
            number = float(text)
            if setting.minimum is not None and number < setting.minimum:
                raise ValueError(f"must be at least {setting.minimum:g}")
            return number
        return text

    def values(self) -> dict[str, Any]:
        found = {}
        for key, (setting, widget) in self.fields.items():
            try:
                found[key] = self._read(setting, widget)
            except ValueError as exc:
                raise ValueError(f"{setting.section} / {setting.label}: "
                                 f"{exc}") from None
        return found

    def _accept(self) -> None:
        from mobato.config import ConfigError
        try:
            changes = settings.changed(self.initial, self.values())
            self.result_config = settings.apply(self.config, changes)
        except (ValueError, ConfigError) as exc:
            self.error.setText(str(exc))
            self.error.show()
            return
        self.changes = changes
        self.accept()


class ConfigTextDialog(QDialog):
    """`mobato.yaml` as text. Saved only if it parses as a config; the text
    is written as typed, comments included."""

    def __init__(self, path: Path, parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.setWindowTitle(str(self.path))
        self.setMinimumSize(720, 760)
        layout = QVBoxLayout(self)
        layout.addWidget(muted(str(self.path)))
        self.text = QPlainTextEdit()
        font = QFont("monospace")
        font.setStyleHint(QFont.Monospace)
        self.text.setFont(font)
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.text.setPlainText(self.path.read_text())
        layout.addWidget(self.text, 1)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet(f"color: {style.TONES['failed']};")
        self.error.hide()
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _save(self) -> None:
        from mobato.config import ConfigError, loads_config
        text = self.text.toPlainText()
        try:
            loads_config(text)
        except (ConfigError, ValueError) as exc:
            self.error.setText(f"Not saved: {exc}")
            self.error.show()
            return
        except Exception as exc:  # noqa: BLE001 - e.g. a YAML syntax error
            self.error.setText(f"Not saved: {type(exc).__name__}: {exc}")
            self.error.show()
            return
        self.path.write_text(text)
        self.accept()
