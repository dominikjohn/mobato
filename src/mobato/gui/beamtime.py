"""The beamtime window: a beamtime's scans, how far each has got, and a
button for its next step.

Statuses come from `mobato.gui.workflow`; config-init runs as a subprocess,
SLURM submissions through `mobato.execution.slurm`, both off the GUI thread.
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import datetime as dt
import shutil
import sys
from pathlib import Path

from qtpy.QtCore import QProcess, QSettings, QSize, Qt, QTimer
from qtpy.QtGui import (QColor, QFont, QGuiApplication, QIcon,
                        QTextCursor)
from qtpy.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
                            QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                            QFormLayout, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
                            QLabel, QLineEdit, QMainWindow, QMessageBox,
                            QPlainTextEdit, QScrollArea, QSpinBox, QSplitter,
                            QTreeWidget, QTreeWidgetItem, QVBoxLayout,
                            QWidget)

from mobato.gui import style, workflow
from mobato.gui.widgets import (BusyOverlay, Chip, button, header, in_background, muted,
                                panel, progress, section, tool_button)
from mobato.gui.workflow import ClusterSettings, ScanAssessment

#: Seconds between automatic refreshes.
AUTO_REFRESH_S = 60
#: Seconds between automatic refreshes while a job runs.
RUNNING_REFRESH_S = 20
RECENT_LIMIT = 12
LOG_LINES = 120


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("beamtime", nargs="?", type=Path,
                        help="beamtime directory holding raw/; default the "
                             "last one opened")
    parser.add_argument("--environment",
                        help="environment prefix activated on the nodes; "
                             "default the one running the GUI")
    parser.add_argument("--fast", action="store_true",
                        help="do not open the scans; progress then shows "
                             "counts without totals")


def settings_written(store, text: str) -> bool:
    """Whether `text` reached the settings file on disk. Qt reports no error
    when the write fails (a full home directory leaves the file empty), so
    the file is read back. Settings kept elsewhere than in a file (macOS
    preferences, the Windows registry) count as written."""
    path = Path(store.fileName())
    if sys.platform in ("darwin", "win32") or path.suffix not in (".conf", ".ini"):
        return True
    try:
        return text in path.read_text(errors="replace")
    except OSError:
        return False


def _exec(dialog) -> int:
    return dialog.exec() if hasattr(dialog, "exec") else dialog.exec_()


def create(args: argparse.Namespace) -> "BeamtimeWindow":
    return BeamtimeWindow(args.beamtime, environment=args.environment,
                          open_scans=not args.fast)


class SettingsDialog(QDialog):
    """Where jobs are sent."""

    FIELDS = (
        ("environment", "Environment",
         "prefix activated on the compute nodes"),
        ("cpu_partition", "CPU partition", "prepare, retrieval, integration"),
        ("gpu_partition", "GPU partition", "axis search, reconstruction"),
        ("gpu_constraint", "GPU constraint", "node features, e.g. A100|H100"),
        ("log_dir", "Log directory", "default ~/slurm_logs"),
    )

    def __init__(self, settings: ClusterSettings, settle_min: float,
                 parent=None, *, bell: bool = True):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(10)
        self.edits = {}
        for key, label, hint in self.FIELDS:
            edit = QLineEdit(getattr(settings, key) or "")
            edit.setPlaceholderText(hint)
            edit.setToolTip(hint)
            form.addRow(label, edit)
            self.edits[key] = edit
        self.settle = QDoubleSpinBox()
        self.settle.setRange(1, 240)
        self.settle.setDecimals(0)
        self.settle.setSuffix(" min")
        self.settle.setValue(settle_min)
        self.settle.setToolTip(
            "A scan counts as acquiring until its raw data has not changed "
            "for this long, or a later scan has been written to")
        form.addRow("Settle time", self.settle)
        self.bell = QCheckBox("Ring the bell when a step is done")
        self.bell.setChecked(bell)
        self.bell.setToolTip("The X bell, which FastX may pass on to your "
                             "computer; the window is flashed in the "
                             "taskbar either way")
        form.addRow("", self.bell)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> ClusterSettings:
        values = {key: edit.text().strip() for key, edit in self.edits.items()}
        values["log_dir"] = values["log_dir"] or None
        defaults = ClusterSettings()
        return ClusterSettings(**{key: value or getattr(defaults, key)
                                  for key, value in values.items()})


#: Width the window opens at, at least: the scan list's columns beside the
#: steps with their progress.
MIN_WIDTH = 1280


class BeamtimeWindow(QMainWindow):

    def __init__(self, beamtime: Path | None = None, *,
                 environment: str | None = None, open_scans: bool = True):
        super().__init__()
        self.setWindowTitle("mobato – beamtime")
        # Two thirds of the screen's width, at least what the scan list's
        # columns and the steps need, and most of its height.
        screen = QApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            self.resize(min(area.width(), max(MIN_WIDTH, area.width() * 2 // 3)),
                        int(area.height() * 0.9))
        else:
            self.resize(MIN_WIDTH, 860)

        self.store = QSettings("mobato", "beamtime")
        self._settings_warned = False
        self.cluster = self._load_cluster(environment)
        try:
            self.settle_min = float(self.store.value("settle_min",
                                                     workflow.SETTLE_MIN))
        except (TypeError, ValueError):
            self.settle_min = workflow.SETTLE_MIN
        self.open_scans = open_scans
        self.beamtime: Path | None = None
        self.assessments: dict[str, ScanAssessment] = {}
        self.geometries: dict[str, workflow.ScanGeometry] = {}
        self.loading = False
        self.pending_refresh = False
        self.process: QProcess | None = None
        self._template_scan: str | None = None
        # The scan the type switch was last set for; another scan starts at Auto.
        self._type_scan: str | None = None
        # The beamtime the last listing came from: steps are announced as
        # they finish only between listings of the same one.
        self._seen_beamtime: Path | None = None
        self.bell = self.store.value("bell", "true") in (True, "true")
        #: Settings chosen before a scan's config exists, by scan.
        self.pending: dict[str, dict] = {}
        #: Background areas accepted before a scan's config exists, by scan:
        #: (fov mode, config changes).
        self.background: dict[str, tuple[str, dict]] = {}

        self._build()

        self.timer = QTimer(self)
        self.timer.setInterval(AUTO_REFRESH_S * 1000)
        self.timer.timeout.connect(self.refresh)
        if self.store.value("auto_refresh", "true") == "true":
            self.auto.setChecked(True)

        start = beamtime or (self._recent()[0] if self._recent() else None)
        if start:
            QTimer.singleShot(0, lambda: self.open_beamtime(Path(start)))
        else:
            self._show_scan(None)

    # ------------------------------------------------------------- layout

    def _build(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        self.summary = QLabel("Choose a beamtime")
        top, top_layout, self.header_title = header("Beamtime", self.summary)
        settings = tool_button("mdi6.cog-outline",
                               "Cluster and acquisition settings")
        settings.clicked.connect(self.edit_settings)
        top_layout.addWidget(settings)
        root.addWidget(top)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.path = QComboBox()
        self.path.setEditable(True)
        self.path.setInsertPolicy(QComboBox.NoInsert)
        # Long paths scroll in the field instead of widening the window.
        self.path.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.path.setMinimumContentsLength(24)
        self.path.lineEdit().setPlaceholderText(
            "/asap3/petra3/gpfs/p07/2026/data/<beamtime>")
        self.path.addItems(self._recent())
        self.path.setCurrentIndex(-1)
        self.path.lineEdit().returnPressed.connect(
            lambda: self.open_beamtime(Path(self.path.currentText().strip())))
        self.path.activated.connect(
            lambda index: self.open_beamtime(Path(self.path.itemText(index))))
        bar.addWidget(self.path, 1)
        browse = button("Browse", "mdi6.folder-open-outline")
        browse.clicked.connect(self.browse)
        bar.addWidget(browse)
        self.refresh_button = button("Refresh", "mdi6.refresh")
        self.refresh_button.clicked.connect(self.refresh)
        bar.addWidget(self.refresh_button)
        self.auto = tool_button("mdi6.timer-sync-outline",
                                f"Refresh every {AUTO_REFRESH_S} s, every "
                                f"{RUNNING_REFRESH_S} s while a job runs",
                                checkable=True)
        self.auto.toggled.connect(self._toggle_auto)
        bar.addWidget(self.auto)
        root.addLayout(bar)

        vertical = QSplitter(Qt.Vertical)
        vertical.setChildrenCollapsible(False)
        horizontal = QSplitter(Qt.Horizontal)
        horizontal.setChildrenCollapsible(False)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter scans")
        self.filter.setClearButtonEnabled(True)
        self.filter.addAction(style.icon("mdi6.magnify", style.FAINT),
                              QLineEdit.LeadingPosition)
        self.filter.textChanged.connect(self._apply_filter)
        left_layout.addWidget(self.filter)
        self.scans = QTreeWidget()
        self.scans.setColumnCount(4)
        self.scans.setHeaderLabels(["Scan", "Status", "Progress", "Next"])
        self.scans.setRootIsDecorated(False)
        self.scans.setUniformRowHeights(True)
        self.scans.setSelectionMode(QAbstractItemView.SingleSelection)
        self.scans.setSortingEnabled(False)
        head = self.scans.header()
        head.setSectionResizeMode(0, QHeaderView.Stretch)
        for column, width in ((1, 140), (2, 130), (3, 120)):
            head.setSectionResizeMode(column, QHeaderView.Interactive)
            self.scans.setColumnWidth(column, width)
        head.setStretchLastSection(False)
        self.scans.itemSelectionChanged.connect(self._selection_changed)
        self.busy = BusyOverlay(self.scans.viewport())
        left_layout.addWidget(self.scans, 1)
        legend = muted(
            f"<span style='color: {style.ACCENT};'>●</span> needs manual input"
            f"&nbsp;&nbsp;&nbsp;&nbsp;<span style='color: "
            f"{style.TONES['running']};'>○</span> running")
        legend.setTextFormat(Qt.RichText)
        left_layout.addWidget(legend)
        horizontal.addWidget(left)

        horizontal.addWidget(self._build_detail())
        horizontal.setStretchFactor(0, 2)
        horizontal.setStretchFactor(1, 3)
        # The scan list as wide as its columns, the rest for the details.
        horizontal.setSizes([int(self.width() * 0.45), int(self.width() * 0.55)])
        vertical.addWidget(horizontal)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        # A hint as text, not a placeholder, which Qt draws dimmed; the first
        # line written replaces it.
        self.log.setPlainText("Output of config-init, submissions and job logs")
        self._log_hint = True
        vertical.addWidget(self.log)
        vertical.setStretchFactor(0, 4)
        vertical.setStretchFactor(1, 1)
        vertical.setSizes([680, 130])
        root.addWidget(vertical, 1)

        self.setCentralWidget(central)
        self.statusBar().setSizeGripEnabled(False)

    def _build_detail(self) -> QWidget:
        frame, layout = panel()

        # The name, and its scan type beside it in the same label, so both
        # come in one font on one baseline.
        self.scan_title = QLabel()
        self.scan_title.setObjectName("scanTitle")
        self.scan_title.setTextFormat(Qt.RichText)
        self.scan_title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.scan_title.setWordWrap(True)
        self.scan_title.setToolTip("The scan type: from mobato.yaml once it "
                                   "exists; interlaced by loader, double FOV "
                                   "with stitch.enabled or fov_mode double")
        layout.addWidget(self.scan_title)
        self.scan_info = muted()
        layout.addWidget(self.scan_info)
        status = QHBoxLayout()
        status.setSpacing(6)
        self.status_label = muted("Status:")
        self.status_label.setWordWrap(False)
        status.addWidget(self.status_label)
        self.chip = Chip()
        status.addWidget(self.chip)
        status.addStretch(1)
        layout.addLayout(status)

        layout.addSpacing(6)
        layout.addWidget(section("Steps"))
        self.steps = QTreeWidget()
        self.steps.setColumnCount(4)
        self.steps.setHeaderHidden(True)
        self.steps.setRootIsDecorated(False)
        self.steps.setUniformRowHeights(True)
        self.steps.setFocusPolicy(Qt.NoFocus)
        head = self.steps.header()
        head.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        head.setSectionResizeMode(1, QHeaderView.Stretch)
        head.setSectionResizeMode(2, QHeaderView.Fixed)
        self.steps.setColumnWidth(2, 120)
        # Sized to its states and buttons once filled.
        head.setSectionResizeMode(3, QHeaderView.Fixed)
        head.setStretchLastSection(False)
        self.steps.setFixedHeight(len(workflow.STEPS) * 28 + 8)
        layout.addWidget(self.steps)
        self.eta = QLabel()
        self.eta.setStyleSheet(f"color: {style.ACCENT}; font-weight: 600;")
        self.eta.setToolTip("Time left at the current rate, and when the step "
                            "should be done, in this computer's time")
        layout.addWidget(self.eta)
        self.speed = muted()
        self.speed.setToolTip("From the times of the files written in the "
                              "last 15 minutes")
        layout.addWidget(self.speed)

        layout.addSpacing(6)
        layout.addWidget(section("Next"))
        # Shown while the scan has no config: how to write it.
        self.template_row = QWidget()
        self.template_row.setObjectName("form")
        form = QFormLayout(self.template_row)
        form.setContentsMargins(0, 0, 0, 4)
        form.setSpacing(8)
        self.template = QComboBox()
        self.template.setToolTip(
            "Another scan's config (mobato config-init --like), or a fresh "
            "one with background areas guessed from the frame size")
        self.template.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.template.setMinimumContentsLength(16)
        self.template.currentIndexChanged.connect(self._update_type_label)
        form.addRow("Start from", self.template)
        self.scan_type = QComboBox()
        self.scan_type.setToolTip(
            "Sets the steps that apply. Auto: interlaced by loader, double "
            "FOV for a 360° rotation, else single FOV. A template of another "
            "type is converted")
        self.scan_type.addItem("Auto", "auto")
        for key, label in workflow.SCAN_TYPES.items():
            self.scan_type.addItem(label, key)
        self.scan_type.currentIndexChanged.connect(self._type_changed)
        form.addRow("Scan type", self.scan_type)
        background_row = QHBoxLayout()
        self.check_background = button(
            "Background…", "mdi6.select-compare",
            tooltip="Detect the sample-free areas on the scan's preview, "
                    "adjust them if needed, accept")
        self.check_background.clicked.connect(
            lambda: self.choose_background(self._current()))
        background_row.addWidget(self.check_background)
        self.background_label = muted()
        background_row.addWidget(self.background_label, 1)
        form.addRow("Background", background_row)
        self.period = QSpinBox()
        self.period.setRange(2, 200)
        self.period.setValue(10)
        self.period.setToolTip("Modulator positions per projection; not "
                               "recorded in the files")
        form.addRow("Period", self.period)
        self.flat_cycle = QSpinBox()
        self.flat_cycle.setRange(1, 8)
        self.flat_cycle.setValue(2)
        self.flat_cycle.setToolTip("2 when the modulator sweeps forward and "
                                   "back")
        form.addRow("Flat cycle", self.flat_cycle)
        settings_row = QHBoxLayout()
        self.create_settings = button("Settings…", "mdi6.tune-variant",
                                      tooltip="Retrieval, integration, "
                                              "geometry and reconstruction "
                                              "settings for the new config")
        self.create_settings.clicked.connect(self.edit_new_settings)
        settings_row.addWidget(self.create_settings)
        self.pending_label = muted()
        settings_row.addWidget(self.pending_label, 1)
        form.addRow("", settings_row)
        self.type_form = form
        layout.addWidget(self.template_row)

        self.next_button = button("Next step", "mdi6.play", role="primary",
                                  colour=style.ON_ACCENT)
        self.next_button.clicked.connect(self.start_next)
        layout.addWidget(self.next_button)
        self.next_hint = muted()
        layout.addWidget(self.next_hint)
        self.finished_button = button(
            "Mark as finished", "mdi6.flag-checkered",
            tooltip="Acquisition is over: stop treating the scan as "
                    "acquiring. Remembered in processed/mobato_gui.json")
        self.finished_button.clicked.connect(self.mark_finished)
        layout.addWidget(self.finished_button)
        self.all_button = button("Submit all remaining", "mdi6.fast-forward",
                                 tooltip="Each step waits for the previous "
                                         "one to succeed (afterok)")
        self.all_button.clicked.connect(self.start_remaining)
        layout.addWidget(self.all_button)
        self.resubmit_button = button(
            "Resubmit failed tasks", "mdi6.restart",
            tooltip="New tasks take over the projections of tasks that "
                    "failed or were preempted, while the rest still run")
        self.resubmit_button.clicked.connect(self.resubmit_failed)
        layout.addWidget(self.resubmit_button)
        self.cancel_button = button(
            "Cancel jobs…", "mdi6.stop-circle-outline",
            tooltip="Cancel the selected step's job and the steps queued on "
                    "it, or every running or queued job of the scan")
        self.cancel_button.clicked.connect(self.cancel_jobs)
        layout.addWidget(self.cancel_button)

        layout.addSpacing(6)
        layout.addWidget(section("Tools"))
        # The ones used most in a row of their own, larger; then the bulk
        # apply and the folder; then the rest, smaller.
        self.preview_button = button(
            "Preview", "mdi6.monitor-eye", role="prominent",
            tooltip="Follow what the selected step, or the running one, "
                    "writes: retrieved, stitched and integrated projections, "
                    "eigenflats, reconstructed slices")
        self.preview_button.clicked.connect(self.show_preview)
        self.background_button = button(
            "Background", "mdi6.select-compare", role="prominent",
            tooltip="Detect the background areas on the scan's preview, "
                    "compare with the config's, adjust and accept")
        self.background_button.clicked.connect(
            lambda: self.check_config_background(self._current()))
        self.axis_button = button("Axis", "mdi6.crosshairs-gps", role="prominent",
                                  tooltip="The axis search's preview slices "
                                          "and scores; set the shift by hand")
        self.axis_button.clicked.connect(self._axis_or_offset)
        self.edit_config = button("Settings", "mdi6.tune-variant",
                                  role="prominent",
                                  tooltip="Edit the config's settings")
        self.edit_config.clicked.connect(self.edit_settings_of_scan)
        main = QHBoxLayout()
        main.setSpacing(14)
        for widget in (self.preview_button, self.background_button,
                       self.axis_button, self.edit_config):
            main.addWidget(widget)
        main.addStretch(1)
        layout.addLayout(main)

        self.batch_button = button(
            "Apply to other scans…", "mdi6.content-duplicate",
            tooltip="Bulk: write this scan's config for several other scans "
                    "of the same setup, and optionally submit their steps")
        self.batch_button.clicked.connect(self.apply_to_scans)
        self.open_folder = button("Open folder", "mdi6.folder-open-outline",
                                  tooltip="Open processed/<scan> in a window")
        self.open_folder.clicked.connect(self.open_scan_folder)
        self.bin_button = button(
            "Bin volume…", "mdi6.grid-large",
            tooltip="Bin a finished reconstruction by 2, 4 or 8 into "
                    "reco_b<N> beside it, optionally deleting the "
                    "full-resolution slices")
        self.bin_button.clicked.connect(self.bin_volume)
        middle = QHBoxLayout()
        middle.setSpacing(14)
        middle.addWidget(self.batch_button)
        middle.addWidget(self.open_folder)
        middle.addWidget(self.bin_button)
        middle.addStretch(1)
        layout.addLayout(middle)

        self.show_log = button("Job log", "mdi6.text-box-search-outline",
                               role="minor",
                               tooltip="Show the newest SLURM log of the "
                                       "selected step, or of the step that "
                                       "failed or runs")
        self.show_log.clicked.connect(self.show_job_log)
        self.failures_button = button(
            "Failures", "mdi6.alert-circle-outline", role="minor",
            tooltip="Why tasks of the selected step, or of the step with "
                    "failed tasks, ended without completing: sacct's state, "
                    "node and memory, and each task's log")
        self.failures_button.clicked.connect(self.show_failures)
        self.timing_button = button(
            "Timing", "mdi6.timer-outline", role="minor",
            tooltip="How long each of the scan's jobs waited in the queue "
                    "and ran, from sacct")
        self.timing_button.clicked.connect(self.show_timing)
        # In-app, as display nodes may have no editor to open it with.
        self.open_config = button("Config", "mdi6.file-document-edit-outline",
                                  role="minor",
                                  tooltip="Edit mobato.yaml as text")
        self.open_config.clicked.connect(self.edit_config_text)
        self.copy_path = button("Copy config path", "mdi6.content-copy",
                                role="minor",
                                tooltip="Copy the path of mobato.yaml")
        self.copy_path.clicked.connect(self._copy_path)
        minor = QHBoxLayout()
        minor.setSpacing(10)
        for widget in (self.show_log, self.failures_button,
                       self.timing_button, self.open_config, self.copy_path):
            minor.addWidget(widget)
        minor.addStretch(1)
        layout.addLayout(minor)
        # Open preview windows, kept so they are not collected.
        self.previews: list = []
        # Each gated control's own tooltip (`_gate`).
        self._tips: dict[int, str] = {}

        layout.addSpacing(6)
        layout.addWidget(section("Reset"))
        reset_row = QHBoxLayout()
        self.reset_button = button("Reset scan", "mdi6.delete-sweep-outline",
                                   role="danger", colour=style.TONES["failed"],
                                   tooltip="Cancel the scan's jobs and delete "
                                           "processed/<scan> and "
                                           "scratch_cc/<scan>")
        self.reset_button.clicked.connect(self.reset_scan)
        reset_row.addWidget(self.reset_button)
        self.reset_step_button = button(
            "Reset step…", "mdi6.backup-restore", role="danger",
            colour=style.TONES["failed"],
            tooltip="Cancel the selected step's jobs and delete its output, "
                    "e.g. the reconstructed slices; optionally the later "
                    "steps' too. The config is kept")
        self.reset_step_button.clicked.connect(self.reset_selected_step)
        reset_row.addWidget(self.reset_step_button)
        reset_row.addStretch(1)
        layout.addLayout(reset_row)
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setObjectName("detail")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(400)
        scroll.setWidget(frame)
        return scroll

    # ------------------------------------------------------------ settings

    def _load_cluster(self, environment: str | None) -> ClusterSettings:
        defaults = ClusterSettings()
        values = {}
        for key, _, _ in SettingsDialog.FIELDS:
            stored = self.store.value(f"cluster/{key}")
            values[key] = stored or getattr(defaults, key)
        if environment:
            values["environment"] = environment
        return ClusterSettings(**values)

    def edit_settings(self) -> None:
        dialog = SettingsDialog(self.cluster, self.settle_min, self,
                                bell=self.bell)
        if _exec(dialog):
            self.cluster = dialog.values()
            self.bell = dialog.bell.isChecked()
            self.store.setValue("bell", "true" if self.bell else "false")
            changed = dialog.settle.value() != self.settle_min
            self.settle_min = dialog.settle.value()
            self.store.setValue("settle_min", self.settle_min)
            if changed:
                self.refresh()
            for key, _, _ in SettingsDialog.FIELDS:
                self.store.setValue(f"cluster/{key}",
                                    getattr(self.cluster, key) or "")
            self.say(f"jobs go to {self.cluster.cpu_partition} / "
                     f"{self.cluster.gpu_partition} "
                     f"({self.cluster.gpu_constraint}), environment "
                     f"{self.cluster.environment}")

    def _recent(self) -> list[str]:
        value = self.store.value("recent", [])
        if isinstance(value, str):
            value = [value]
        return [str(item) for item in (value or []) if item]

    def _remember(self, path: Path) -> None:
        recent = [str(path)] + [item for item in self._recent()
                                if item != str(path)]
        recent = recent[:RECENT_LIMIT]
        self.store.setValue("recent", recent)
        self.store.sync()
        if not self._settings_warned and not settings_written(self.store, str(path)):
            self._settings_warned = True
            self.say(f"the GUI settings could not be saved to "
                     f"{self.store.fileName()} (home directory over its quota?); "
                     f"this beamtime will not be opened at the next start",
                     error=True)
        self.path.blockSignals(True)
        self.path.clear()
        self.path.addItems(recent)
        self.path.setCurrentIndex(0)
        self.path.blockSignals(False)

    def _toggle_auto(self, on: bool) -> None:
        self.store.setValue("auto_refresh", "true" if on else "false")
        if on:
            self.timer.start()
        else:
            self.timer.stop()

    # ------------------------------------------------------------- loading

    def browse(self) -> None:
        start = str(self.beamtime or Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "Beamtime", start)
        if chosen:
            self.open_beamtime(Path(chosen))

    def open_beamtime(self, path: Path) -> None:
        path = Path(str(path)).expanduser()
        if not str(path).strip() or str(path) == ".":
            return
        if not path.is_dir():
            self.say(f"{path} does not exist", error=True)
            return
        if not workflow.is_beamtime(path):
            if workflow.is_beamtime(path.parent) and path.name in ("raw", "processed"):
                path = path.parent
            else:
                self.say(f"{path} holds no raw/; listing scans directly in it")
        if path != self.beamtime:
            self.assessments = {}
            self.geometries = {}
            self.scans.clear()
            self._show_scan(None)
        self.beamtime = path
        self._remember(path)
        self.setWindowTitle(f"mobato – {path.name}")
        self.header_title.setText(path.name)
        self.summary.setText(str(path))
        self.refresh()

    def refresh(self) -> None:
        if self.beamtime is None:
            return
        if self.loading:
            self.pending_refresh = True
            return
        # A quick pass without opening the scans first, when some have not
        # been opened yet.
        quick = self.open_scans and not self.assessments
        self._load(quick=quick)

    def _load(self, quick: bool) -> None:
        self.loading = True
        self.refresh_button.setEnabled(False)
        self.statusBar().showMessage(
            "Listing scans…" if quick else
            ("Opening scans…" if len(self.geometries) < len(self.assessments)
             or not self.assessments else "Refreshing…"))
        beamtime, geometries = self.beamtime, self.geometries
        settle_min = self.settle_min
        open_scans = self.open_scans and not quick
        if not self.assessments:
            # Nothing listed yet: listing a beamtime on GPFS takes a while.
            self.busy.show_text(f"Listing the scans of {beamtime.name}…")

        def work():
            return workflow.gather_beamtime(beamtime, open_scans=open_scans,
                                            geometries=geometries,
                                            settle_min=settle_min)

        def done(result):
            self.loading = False
            self.refresh_button.setEnabled(True)
            if beamtime != self.beamtime:
                return
            self.busy.hide()
            self._populate(result)
            if quick:
                self._load(quick=False)
            elif self.pending_refresh:
                self.pending_refresh = False
                self.refresh()

        def failed(message):
            self.loading = False
            self.refresh_button.setEnabled(True)
            self.busy.hide()
            self.statusBar().clearMessage()
            self.say(f"could not read {beamtime}: {message}", error=True)

        in_background(work, done, failed)

    # ------------------------------------------------------------ the list

    def _populate(self, assessments: list[ScanAssessment]) -> None:
        selected = self._current_name()
        if self._seen_beamtime == self.beamtime:
            self._announce(*workflow.step_changes(self.assessments, assessments))
        self._seen_beamtime = self.beamtime
        self.assessments = {a.name: a for a in assessments}
        self.scans.setUpdatesEnabled(False)
        self.scans.clear()
        for assessment in assessments:
            item = QTreeWidgetItem(self.scans)
            # Room for the progress text with its bar underneath.
            item.setSizeHint(0, QSize(0, self._line_height() * 2 + 10))
            self._fill_row(item, assessment)
        self.scans.setUpdatesEnabled(True)
        self._apply_filter(self.filter.text())

        if selected in self.assessments:
            self._select(selected)
        elif assessments:
            self.scans.setCurrentItem(self.scans.topLevelItem(0))
        else:
            self._show_scan(None)

        tally: dict[str, int] = {}
        for assessment in assessments:
            tally[assessment.tone] = tally.get(assessment.tone, 0) + 1
        words = {"acquiring": "acquiring", "running": "running",
                 "failed": "failed", "done": "finished",
                 "invalid": "invalid config", "unreadable": "unreadable",
                 "raw": "raw only"}
        parts = [f"{len(assessments)} scans"] + [
            f"{tally[tone]} {word}" for tone, word in words.items()
            if tally.get(tone)]
        turns = [workflow.attention(a).kind for a in assessments]
        if turns.count("input"):
            parts.insert(1, f"● {turns.count('input')} need your input")
        mismatched = sum(bool(a.facts.type_mismatch) for a in assessments)
        if mismatched:
            parts.append(f"⚠ {mismatched} with a config of the wrong scan type")
        self.summary.setText(", ".join(parts))
        self.timer.setInterval(1000 * (RUNNING_REFRESH_S if tally.get("running")
                                       or tally.get("acquiring")
                                       else AUTO_REFRESH_S))
        self.statusBar().showMessage(
            f"Updated {dt.datetime.now():%H:%M:%S}"
            + ("" if self.open_scans else " (scans not opened)"))

    def _fill_row(self, item: QTreeWidgetItem, a: ScanAssessment) -> None:
        colour = style.TONES[a.tone]
        turn = workflow.attention(a)
        item.setText(0, a.name)
        item.setData(0, Qt.UserRole, a.name)
        item.setIcon(0, style.attention_icon(turn.kind))
        item.setToolTip(0, f"{a.name}\n{a.facts.loader}\n"
                           f"{style.ATTENTION_WORDS[turn.kind]}: {turn.reason}")
        item.setIcon(1, style.icon(style.TONE_ICONS[a.tone], colour))
        item.setText(1, a.headline)
        item.setForeground(1, QColor(colour))
        item.setToolTip(1, "\n".join(
            f"{s.label:<16} {s.state:<8} {s.detail}" for s in a.steps))
        # The step in hand with its count, else the steps done.
        current = a.current
        if current is not None and current.fraction is not None:
            text = f"{current.present}/{current.expected}"
            fraction = current.fraction
            tip = f"{current.label}: {current.present} of {current.expected}"
            if current.remaining_s is not None:
                text += f", done ≈ {workflow.finish_time(current.remaining_s)}"
            if current.rate:
                tip += f"\n{current.eta()}\n{current.speed()}"
        else:
            done = sum(s.state == "done" for s in a.steps)
            counted = sum(s.state != "skipped" for s in a.steps)
            text, fraction = f"{done}/{counted}", a.progress
            tip = f"{done} of {counted} steps done"
        item.setToolTip(2, tip)
        self.scans.setItemWidget(item, 2, progress(
            fraction, colour if current is not None else style.ACCENT_DARK,
            text=text, margins=(4, 10), stacked=True))
        # What the user is to do; while jobs run, what follows, muted.
        item.setText(3, turn.action if turn.kind in ("input", "new")
                     else a.next_label or "")
        item.setToolTip(3, turn.reason)
        item.setForeground(3, QColor(style.ACCENT if turn.needs_input
                                     else style.MUTED))
        font = QFont(item.font(3))
        font.setWeight(QFont.DemiBold if turn.needs_input else QFont.Normal)
        item.setFont(3, font)

    def _announce(self, done: list, failed: list) -> None:
        """Steps finished since the last refresh: a log line each, the
        window flashed in the taskbar, and the bell for a step done."""
        if not done and not failed:
            return
        for scan, label in done:
            self.say(f"✓ {scan}: {label.lower()} done")
        for scan, label in failed:
            self.say(f"✗ {scan}: {label.lower()} failed", error=True)
        QApplication.alert(self)
        if self.bell and done:
            QApplication.beep()

    def _apply_filter(self, text: str) -> None:
        needle = text.strip().lower()
        for index in range(self.scans.topLevelItemCount()):
            item = self.scans.topLevelItem(index)
            item.setHidden(bool(needle) and needle not in
                           f"{item.text(0)} {item.text(1)}".lower())

    def _select(self, name: str) -> None:
        for index in range(self.scans.topLevelItemCount()):
            item = self.scans.topLevelItem(index)
            if item.data(0, Qt.UserRole) == name:
                self.scans.setCurrentItem(item)
                return

    def _current_name(self) -> str | None:
        item = self.scans.currentItem()
        return item.data(0, Qt.UserRole) if item is not None else None

    def _current(self) -> ScanAssessment | None:
        return self.assessments.get(self._current_name())

    def _selection_changed(self) -> None:
        self._show_scan(self._current())

    # ---------------------------------------------------------- the detail

    def _show_scan(self, a: ScanAssessment | None) -> None:
        self.resubmit_button.hide()
        self.cancel_button.hide()
        self.finished_button.hide()
        widgets = (self.next_button, self.all_button, self.open_config,
                   self.open_folder, self.show_log, self.copy_path,
                   self.edit_config, self.reset_button,
                   self.reset_step_button, self.axis_button,
                   self.background_button)
        if a is None:
            self.scan_title.setText("No scan selected")
            self.scan_info.setText("Choose a beamtime above, then a scan."
                                   if self.beamtime is None else "")
            self.chip.set("", style.MUTED)
            self.status_label.hide()
            self.steps.clear()
            self.speed.hide()
            self.eta.hide()
            self.template_row.hide()
            self.next_hint.setText("")
            for widget in widgets:
                widget.setEnabled(False)
            return

        facts = a.facts
        turn = workflow.attention(a)
        geometry = facts.geometry
        info = [facts.loader]
        if geometry.n_projections:
            info.append(f"{geometry.n_projections} projections")
        if geometry.n_flat_groups:
            info.append(f"{geometry.n_flat_groups} flat groups")
        if geometry.frame_shape:
            info.append(f"{geometry.frame_shape[1]}×{geometry.frame_shape[0]}")
        if geometry.angular_range is not None:
            info.append(f"{geometry.angular_range:.0f}°")
        if facts.config is not None:
            info.append(facts.subdir)
        if geometry.error:
            info.append(f"could not open: {geometry.error}")
        self.scan_info.setText("\u2003\u2003".join(info))
        self.status_label.show()
        self.chip.set(a.headline, style.TONES[a.tone])
        if not facts.type_known:
            kind = ("Scan type unknown: could not open the scan"
                    if geometry.error else
                    "Scan type unknown until the scan is opened")
        else:
            kind = (workflow.SCAN_TYPES[facts.scan_type]
                    + ("" if facts.config is not None else
                       " (provisional: acquiring)" if facts.acquiring
                       else " (detected)"))
        if facts.type_mismatch:
            kind += f" – ⚠ {facts.type_mismatch}"
        self.scan_title.setText(
            f"{html.escape(a.name)}&nbsp;&nbsp;&nbsp;<span style='font-size: "
            f"14px; font-weight: 400; color: {style.MUTED};'>"
            f"{html.escape(kind)}</span>")

        running = [state for state in a.steps
                   if state.state == "running" and state.rate]
        self.eta.setText("\n".join(f"{state.label}: {state.eta()}"
                                   for state in running if state.eta()))
        self.eta.setVisible(bool(self.eta.text()))
        self.speed.setText("\n".join(f"{state.label}: {state.speed()}"
                                     for state in running))
        self.speed.setVisible(bool(self.speed.text()))
        self.steps.clear()
        rows = 0
        for state in a.steps:
            item = self._step_row(self.steps, state)
            rows += 1
            if state.step == a.next_step:
                font = QFont(item.font(0))
                font.setBold(True)
                item.setFont(0, font)
            if state.step == "reconstruct" and a.volumes:
                # The phase is the step itself; the others on request, the
                # filtered attenuations last and a row to add one.
                self._step_row(item, state, label="Phase")
                rows += 1
                filters = []
                for volume in a.volumes:
                    if volume.step.startswith("filter:"):
                        filters.append(volume)
                        continue
                    self._volume_row(item, a, volume)
                    rows += 1
                # The filtered attenuations under their own row.
                group = self._add_filter_row(item, a)
                rows += 1
                for volume in filters:
                    self._volume_row(group, a, volume)
                    rows += 1
                group.setExpanded(True)
                item.setExpanded(True)
        if turn.needs_input and turn.step is not None:
            self._mark_input(turn)
        self.steps.setFixedHeight(rows * self._step_row_height() + 8)
        self._fit_state_column()

        offset_needed = (a.next_step == "stitch" and a.blocked is not None
                         and workflow.needs_stitch_offset(a))
        # The search needs the retrieved projections over all angles.
        finding_offset = offset_needed and workflow.stitch_offset_searchable(a)
        # Waiting only for background areas: the button asks for them first.
        choosing_areas = workflow.needs_background(a)
        self.next_button.setEnabled(a.next_step is not None
                                    and (a.blocked is None or finding_offset
                                         or choosing_areas)
                                    and self.process is None)
        self.next_button.setText(
            "Find stitch offset…" if finding_offset
            else "Find stitch offset (after retrieval)" if offset_needed
            else a.next_label or "Nothing left to do")
        self.next_button.setIcon(style.icon(
            "mdi6.file-plus-outline" if a.next_step == "config" else "mdi6.play",
            style.ON_ACCENT if a.next_step else style.FAINT))
        hint = self._next_hint(a)
        # Whose turn it is first; the step's own hint where it adds to it.
        repeats = (facts.config_error or a.blocked or a.next_step is None
                   or turn.step != a.next_step)
        if turn.needs_input:
            hint = f"● Your input: {turn.reason}." + (
                "" if repeats else f" {hint}")
        elif turn.kind == "running":
            hint = f"○ Running on its own: {turn.reason}." + (
                "" if a.next_step is None else f" {hint}")
        self.next_hint.setText(hint)

        remaining = [step for step in a.remaining() if step != "config"]
        self.all_button.setVisible(a.next_step not in (None, "config"))
        self.all_button.setEnabled(len(remaining) > 1 or choosing_areas)
        self.all_button.setText(
            f"Submit all remaining ({len(remaining)})" if len(remaining) > 1
            else "Submit all remaining")

        self.finished_button.setVisible(a.facts.acquiring)
        active = workflow.to_cancel(a)
        self.cancel_button.setVisible(bool(active))
        self.cancel_button.setText(f"Cancel jobs ({len(active)})…" if active
                                   else "Cancel jobs…")
        broken = a.resubmittable
        self.resubmit_button.setVisible(broken is not None)
        if broken is not None:
            self.resubmit_button.setText(
                f"Resubmit {broken.job.failed_tasks} failed task(s): "
                f"{broken.label.lower()}")

        self.template_row.setVisible(a.next_step == "config" and not a.blocked)
        if a.next_step == "config":
            self._fill_templates()
            self._update_type_label()

        has_config = facts.config_path.is_file()
        has_jobs = bool(facts.jobs)
        no_config = "waits for the config (Create config)"
        self._gate(self.open_config, has_config, no_config)
        self._gate(self.copy_path, has_config, no_config)
        self._gate(self.edit_config, facts.config is not None, no_config)
        self._gate(self.batch_button, facts.config is not None, no_config)
        self._gate(self.background_button,
                   facts.config is not None and not geometry.error,
                   no_config if facts.config is None
                   else "the scan cannot be opened")
        ready = workflow.previewable(a)
        self._gate(self.preview_button, bool(ready),
                   "nothing written yet; waits for the eigenflats or the "
                   "retrieval to write output")
        self._gate(self.show_log, has_jobs, "no job submitted yet")
        self._gate(self.timing_button, has_jobs, "no job submitted yet")
        failures = workflow.has_failures(facts)
        self._gate(self.failures_button, failures,
                   "no task has ended without completing")
        self._gate(self.bin_button,
                   bool(workflow.bin_sources(facts)) and self.process is None,
                   "waits for a complete reconstruction")
        broken_steps = a.unresolved_failures
        self.failures_button.setText(
            f"Failures ({sum(s.job.failed_tasks for s in broken_steps)})"
            if broken_steps else "Failures")
        self.open_folder.setEnabled(facts.config_path.parent.is_dir())
        if facts.scan_type == "double":
            # No axis search: the stitch offset places the axis.
            self.axis_button.setText("Offset")
            retrieved = a.step("retrieve").state == "done"
            self.axis_button.setToolTip(
                "Find or check the stitch offset: a guess, and slices at "
                "offsets around it")
            self._tips.pop(id(self.axis_button), None)
            self._gate(self.axis_button, facts.config is not None and (
                retrieved or facts.config.stitch.offset_px is not None),
                no_config if facts.config is None else
                "the stitch offset is found on the retrieved projections; "
                "waits for the retrieval")
        else:
            self.axis_button.setText("Axis")
            self.axis_button.setToolTip("The axis search's preview slices and "
                                        "scores; set the shift by hand")
            self._tips.pop(id(self.axis_button), None)
            self._gate(self.axis_button, facts.config is not None
                       and bool(workflow.axis_previews(facts)),
                       no_config if facts.config is None else
                       "waits for the axis search to write its slices")
        self._gate(self.reset_step_button, facts.config is not None, no_config)
        self.reset_button.setEnabled(
            facts.config_path.parent.is_dir()
            or (facts.beamtime / "scratch_cc" / facts.name).is_dir())
        self._show_pending()

    def _line_height(self) -> int:
        """One line of text in the application's font."""
        from qtpy.QtGui import QFontMetrics
        return QFontMetrics(QApplication.font()).height()

    def _step_row_height(self) -> int:
        """A row of the steps list: a line, its padding and the rule below,
        or a compact button, whichever is taller."""
        first = self.steps.topLevelItem(0)
        if first is not None:
            shown = self.steps.visualItemRect(first).height()
            if shown:
                return shown
        return max(28, self._line_height() + 12)

    def _step_row(self, parent, state, *, label: str | None = None
                  ) -> QTreeWidgetItem:
        """A row of the steps list: icon and label, detail, progress, state."""
        colour = style.STATES[state.state]
        item = QTreeWidgetItem(parent)
        item.setIcon(0, style.icon(style.STEP_ICONS.get(state.step,
                                                        "mdi6.cube-outline"),
                                   style.MUTED if state.state != "skipped"
                                   else style.STATES["skipped"]))
        item.setText(0, label or state.label)
        item.setData(0, Qt.UserRole, state.step)
        item.setText(1, state.detail)
        item.setToolTip(1, state.detail)
        item.setForeground(1, QColor(style.MUTED if state.state != "skipped"
                                     else style.FAINT))
        # No empty track for a step that has not started.
        if state.state in ("running", "partial", "failed") or (
                state.expected and state.state != "skipped" and state.present):
            self.steps.setItemWidget(item, 2, progress(
                state.fraction, colour, busy=state.state == "running"))
        item.setIcon(3, style.icon(style.STATE_ICONS[state.state], colour))
        item.setText(3, state.state)
        item.setForeground(3, QColor(colour))
        if state.state == "skipped":
            item.setForeground(0, QColor(style.FAINT))
        return item

    def _gate(self, widget, ready: bool, waits_for: str = "") -> None:
        """Enable `widget` when its input exists; otherwise disable it, with
        a tooltip naming what it waits for. Its own tooltip is kept."""
        own = self._tips.setdefault(id(widget), widget.toolTip())
        widget.setEnabled(ready)
        widget.setToolTip(own if ready or not waits_for
                          else f"{own}\n\nNot yet: {waits_for}.")

    def _mark_input(self, turn) -> None:
        """The step row waiting for the user: a filled dot and "your input"
        in place of its state."""
        for index in range(self.steps.topLevelItemCount()):
            item = self.steps.topLevelItem(index)
            if item.data(0, Qt.UserRole) != turn.step:
                continue
            # A failed step keeps its red state, which says as much.
            if (self.steps.itemWidget(item, 3) is not None
                    or item.text(3) == "failed"):
                return
            item.setIcon(3, style.attention_icon("input"))
            item.setText(3, "your input")
            item.setForeground(3, QColor(style.ACCENT))
            item.setToolTip(3, turn.reason)
            return

    def _row_button(self, item, action) -> None:
        """`action` in place of the row's state, which its verb tells;
        compact, to fit a row of the list."""
        item.setText(3, "")
        item.setIcon(3, QIcon())
        action.setStyleSheet("padding: 0 8px;")
        action.setFixedSize(action.sizeHint().width(), 22)
        item.setSizeHint(3, QSize(action.width() + 6, 22))
        self.steps.setItemWidget(item, 3, action)

    def _fit_state_column(self) -> None:
        """The last column as wide as its widest state or button."""
        from qtpy.QtGui import QFontMetrics
        metrics = QFontMetrics(self.steps.font())
        width = metrics.horizontalAdvance("skipped") + 36
        iterator = [self.steps.topLevelItem(k)
                    for k in range(self.steps.topLevelItemCount())]
        while iterator:
            item = iterator.pop()
            iterator += [item.child(k) for k in range(item.childCount())]
            widget = self.steps.itemWidget(item, 3)
            if widget is not None:
                width = max(width, widget.width() + 12)
        self.steps.setColumnWidth(3, width)

    def _add_filter_row(self, parent, a: ScanAssessment) -> QTreeWidgetItem:
        """The row adding a Paganin-filtered attenuation."""
        ready = bool(a.facts.counts.get("attenuation"))
        item = QTreeWidgetItem(parent)
        item.setIcon(0, style.icon("mdi6.blur", style.MUTED))
        item.setText(0, "Filtered attenuation")
        item.setText(1, "Paganin filter on the step-mean transmission"
                     if ready else "after the retrieval")
        item.setForeground(1, QColor(style.MUTED))
        action = button("Add…", "mdi6.plus", tooltip=(
            "Choose a delta/beta, by slider or from a stain and the bulk "
            "material, preview it and add the filtered attenuation as a run "
            "of its own"))
        action.setEnabled(ready and self.process is None)
        action.clicked.connect(lambda: self.add_filter(a))
        self._row_button(item, action)
        return item

    def _volume_row(self, parent, a: ScanAssessment, state) -> None:
        """A volume on request under the reconstruction, with a button to
        submit it while it is not done or running."""
        if state.step.startswith(workflow.BIN_PREFIX):
            self._step_row(parent, state)
            return
        if state.step.startswith("filter:"):
            item = self._step_row(parent, state)
            if state.state in ("done", "running"):
                return
            verb = {"failed": "Resubmit", "partial": "Resume"}.get(
                state.state, "Reconstruct")
            action = button(verb, "mdi6.play", tooltip=(
                "Filter, stitch T for a double FOV scan, and reconstruct"))
            action.setEnabled(self.process is None)
            name = state.step.split(":")[1]
            action.clicked.connect(lambda: self.submit_filter(a, name))
            self._row_button(item, action)
            return
        signal = state.step.removeprefix("reconstruct_")
        blocked = workflow.volume_blocked(a, signal)
        if blocked and state.state == "todo":
            state = dataclasses.replace(state, detail=blocked)
        item = self._step_row(parent, state)
        if state.state in ("done", "running"):
            return
        verb = {"failed": "Resubmit", "partial": "Resume"}.get(state.state,
                                                               "Reconstruct")
        action = button(verb, "mdi6.play", tooltip=(
            f"Reconstruct the {workflow.EXTRA_VOLUMES[signal].lower()}"
            + (", stitching its channel first" if a.facts.config.stitch.enabled
               else "")))
        action.setEnabled(blocked is None and self.process is None)
        action.clicked.connect(lambda: self.submit_volume(a, signal))
        self._row_button(item, action)

    def add_filter(self, a: ScanAssessment) -> None:
        from mobato.gui.paganin_dialog import PaganinDialog
        dialog = PaganinDialog(a.facts, self.cluster, parent=self)
        if not _exec(dialog) or dialog.chosen is None:
            return
        value, stain, bulk = dialog.chosen
        try:
            variant = workflow.create_filter(a.facts, value, stain=stain,
                                             bulk=bulk)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.say(f"{a.name}: filter not added: {exc}", error=True)
            return
        self.say(f"{a.name}: added {variant.title} as {variant.name}/")
        if dialog.submit_now:
            fresh = workflow.assess(dataclasses.replace(
                a.facts, filters=a.facts.filters + (variant,)))
            self.submit_filter(fresh, variant.name)
        else:
            self.refresh()

    def submit_filter(self, a: ScanAssessment, name: str) -> None:
        if shutil.which("sbatch") is None:
            self.say("sbatch is not on PATH here; submit from a Maxwell "
                     "display or login node", error=True)
            return
        cluster = self.cluster

        def done(submitted):
            for key, job in submitted:
                self.say(f"{a.name}: {name} {key.split(':')[-1]} submitted as "
                         f"job {job}")
            if not submitted:
                self.say(f"{a.name}: {name} has nothing left to do")
            self.refresh()

        def failed(message):
            self.say(f"{a.name}: {name} not submitted: {message}", error=True)
            self.refresh()

        in_background(lambda: workflow.submit_filter(a, name, cluster),
                      done, failed)

    def bin_volume(self) -> None:
        from mobato.gui.bin_dialog import BinDialog
        a = self._current()
        if a is None:
            return
        if shutil.which("sbatch") is None:
            self.say("sbatch is not on PATH here; submit from a Maxwell "
                     "display or login node", error=True)
            return
        sources = workflow.bin_sources(a.facts)
        if not sources:
            self.say(f"{a.name}: no reconstructed volume is complete")
            return
        item = self.steps.currentItem()
        step = item.data(0, Qt.UserRole) if item is not None else None
        selected = None
        if step == "reconstruct":
            selected = "Phase"
        elif step in {workflow.volume_key(s) for s in workflow.EXTRA_VOLUMES}:
            selected = workflow.EXTRA_VOLUMES[step.removeprefix("reconstruct_")]
        elif step and step.startswith("filter:"):
            variant = workflow.filter_of(a.facts, step)
            selected = variant.title if variant is not None else None
        dialog = BinDialog(a.facts, sources, selected=selected, parent=self)
        if not _exec(dialog) or dialog.chosen is None:
            return
        source, factor, delete = dialog.chosen
        facts, cluster = a.facts, self.cluster
        what = f"{source.label.lower()} binned {factor}×"

        def done(job):
            self.say(f"{a.name}: {what} submitted as job {job}"
                     + (", deleting the full resolution after" if delete
                        else ""))
            self.refresh()

        def failed(message):
            self.say(f"{a.name}: {what} not submitted: {message}", error=True)

        in_background(lambda: workflow.submit_bin(
            facts, source, factor, cluster, delete_source=delete), done, failed)

    def submit_volume(self, a: ScanAssessment, signal: str) -> None:
        if shutil.which("sbatch") is None:
            self.say("sbatch is not on PATH here; submit from a Maxwell "
                     "display or login node", error=True)
            return
        label = workflow.EXTRA_VOLUMES[signal].lower()
        cluster = self.cluster

        def done(submitted):
            for key, job in submitted:
                self.say(f"{a.name}: {workflow.STEP_LABELS[key].lower()} "
                         f"submitted as job {job}")
            self.refresh()

        def failed(message):
            self.say(f"{a.name}: {label} not submitted: {message}", error=True)
            self.refresh()

        self.say(f"{a.name}: submitting the {label}")
        in_background(lambda: workflow.submit_volume(a, signal, cluster),
                      done, failed)

    def _next_hint(self, a: ScanAssessment) -> str:
        if a.facts.config_error:
            return f"Fix the config: {a.facts.config_error}"
        if a.next_step is None:
            running = [s for s in a.steps if s.state == "running"]
            return ("Waiting for " + ", ".join(s.label.lower() for s in running)
                    if running else "Every step is done.")
        if workflow.needs_background(a):
            return ("Opens the background dialog first: the areas are not "
                    "complete yet. Accepting them submits the step.")
        if (a.next_step == "stitch" and workflow.needs_stitch_offset(a)
                and not workflow.stitch_offset_searchable(a)):
            return ("The stitch offset is found on the retrieved projections; "
                    "the search can start once the retrieval is done.")
        if a.blocked:
            return f"Blocked: {a.blocked}"
        if a.next_step == "config":
            return (f"Writes processed/{a.name}/{workflow.CONFIG_NAME} with "
                    f"mobato config-init, set up for the scan type")
        try:
            job = workflow.job_for(a.next_step, a.facts)
        except ValueError as exc:
            return str(exc)
        partition = (f"{self.cluster.gpu_partition} ({self.cluster.gpu_constraint})"
                     if job.gpu else self.cluster.cpu_partition)
        tasks = job.array.split("-")[-1]
        text = (f"{tasks} task(s) on {partition}, {job.memory}, "
                f"{job.time.replace('0-', '')}")
        waits = a.waits_for
        if waits is not None:
            return (f"Starts only after {waits.label.lower()} (job {a.after}) "
                    f"has finished successfully; SLURM holds it until then. "
                    f"{text}.")
        return text

    def _template_type(self) -> str | None:
        """The scan type of the chosen template config."""
        path = self.template.currentData()
        for other in self.assessments.values():
            if path and str(other.facts.config_path) == path:
                return other.facts.scan_type
        return None

    def _chosen_type(self, a: ScanAssessment) -> str:
        chosen = self.scan_type.currentData()
        if chosen and chosen != "auto":
            return chosen
        return self._chosen_type_auto(a)

    def _update_type_label(self, *_) -> None:
        a = self._current()
        if a is None or a.next_step != "config":
            return
        locked = a.facts.loader == workflow.INTERLACED_LOADER
        if self._type_scan != a.name:
            self._type_scan = a.name
            self.scan_type.blockSignals(True)
            self.scan_type.setCurrentIndex(0)
            self.scan_type.blockSignals(False)
        if locked:
            self.scan_type.setCurrentIndex(
                self.scan_type.findData("interlaced"))
        self.scan_type.setEnabled(not locked)
        self.scan_type.setItemText(
            0, f"Auto: {workflow.SCAN_TYPES[self._chosen_type_auto(a)]}"
            if a.facts.type_known else "Auto: unknown until the scan is opened")
        self._type_changed()

    def _chosen_type_auto(self, a: ScanAssessment) -> str:
        return a.facts.scan_type

    def _type_changed(self, *_) -> None:
        a = self._current()
        if a is None:
            return
        kind = self._chosen_type(a)
        for widget, visible in ((self.period, kind == "interlaced"),
                                (self.flat_cycle, kind == "interlaced")):
            widget.setVisible(visible)
            self.type_form.labelForField(widget).setVisible(visible)
        self._show_background(a)

    def _background_mode(self, a: ScanAssessment) -> str:
        return "double" if self._chosen_type(a) == "double" else "single"

    def _accepted_background(self, a: ScanAssessment) -> dict | None:
        mode, changes = self.background.get(a.name, (None, {}))
        return changes if mode == self._background_mode(a) else None

    def _background_needed(self, a: ScanAssessment) -> bool:
        """A double field of view needs its free side seen, unless a double
        template supplies it."""
        return (self._background_mode(a) == "double"
                and self._accepted_background(a) is None
                and not (self.template.currentData()
                         and self._template_type() == "double"))

    def _show_background(self, a: ScanAssessment) -> None:
        changes = self._accepted_background(a)
        if changes:
            side = changes.get("prep.background.free_side")
            strips = [f"{name} {changes[f'prep.background.{name}_x'][0]}–"
                      f"{changes[f'prep.background.{name}_x'][1]}"
                      for name in ("left", "right")
                      if changes.get(f"prep.background.{name}_x")]
            text = ("accepted: " + (f"{side} side free, " if side else "")
                    + ", ".join(strips))
        elif self._background_needed(a):
            text = "checked on the preview when the config is created"
        elif self.template.currentData():
            text = "from the template"
        else:
            text = "guessed from the frame size"
        self.background_label.setText(text)

    def _fill_templates(self) -> None:
        # A choice is kept across refreshes of the same scan.
        current = (self.template.currentData()
                   if self._template_scan == self._current_name() else None)
        self._template_scan = self._current_name()
        self.template.clear()
        templates = workflow.config_templates(self.assessments.values())
        # Configs of the same type first.
        a = self._current()
        types = {str(other.facts.config_path): other.facts.scan_type
                 for other in self.assessments.values()}
        if a is not None:
            templates.sort(key=lambda path: types.get(str(path))
                           != a.facts.scan_type)
        for path in templates:
            self.template.addItem(f"{path.parent.name}", str(path))
        self.template.addItem("A fresh config", None)
        if current is not None:
            index = self.template.findData(current)
            if index >= 0:
                self.template.setCurrentIndex(index)

    # ------------------------------------------------------------- actions

    def start_next(self) -> None:
        a = self._current()
        if a is None or a.next_step is None:
            return
        if a.next_step == "config":
            self.create_config(a)
        elif a.next_step == "stitch" and workflow.needs_stitch_offset(a):
            if workflow.stitch_offset_searchable(a):
                self.find_stitch_offset()
        else:
            a = self._with_areas(a)
            if a is not None:
                self.submit(a, [a.next_step])

    def start_remaining(self) -> None:
        a = self._current()
        if a is None:
            return
        a = self._with_areas(a)
        if a is None:
            return
        steps = [step for step in a.remaining() if step != "config"]
        if steps:
            self.submit(a, steps)

    def _with_areas(self, a: ScanAssessment) -> ScanAssessment | None:
        """`a`, or, while its next step waits for background areas, `a`
        once the background dialog has set them; None if it was cancelled."""
        if not workflow.needs_background(a):
            return a
        if not self.check_config_background(
                a, reason=f"needed for {a.step(a.next_step).label.lower()}"):
            self.say(f"{a.name}: nothing submitted; the background areas were "
                     f"not accepted")
            return None
        try:
            fresh = workflow.with_config(a)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.say(f"{a.name}: cannot read the config back: {exc}", error=True)
            return None
        if fresh.blocked:
            self.say(f"{a.name}: still blocked: {fresh.blocked}", error=True)
            return None
        return fresh

    def create_config(self, a: ScanAssessment) -> None:
        like = self.template.currentData()
        if (not a.facts.type_known
                and self.scan_type.currentData() in (None, "auto")):
            self.say(f"{a.name}: the scan type is not known until the scan "
                     f"is opened; wait for it, or choose the type.", error=True)
            return
        kind = self._chosen_type(a)
        if self._background_needed(a) and not self.choose_background(a):
            return
        background = self._accepted_background(a) or {}
        free_side = background.get("prep.background.free_side") or "right"
        options = ({"period": self.period.value(),
                    "flat_cycle": self.flat_cycle.value()}
                   if kind == "interlaced" else None)
        command = workflow.config_init_command(
            a.facts, like=Path(like) if like else None, scan_type=kind,
            options=options)
        a.facts.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.say("$ " + workflow.shell_line(command))
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(
            lambda: self._append(bytes(process.readAllStandardOutput())
                                 .decode(errors="replace")))

        def finished(code, _status):
            self.process = None
            if code == 0:
                try:
                    from mobato.config import load_config, save_config
                    path = a.facts.config_path
                    config = workflow.apply_scan_type(
                        load_config(path), kind, free_side=free_side)
                    changes = {**self.pending.pop(a.name, {}), **background}
                    self.background.pop(a.name, None)
                    if background:
                        workflow.mark_background_checked(a.facts.beamtime,
                                                         a.name)
                    if changes:
                        from mobato.gui import settings
                        config = settings.apply(config, changes)
                    save_config(config, path)
                    self.say(f"config written: {path} "
                             f"({workflow.SCAN_TYPES[kind]}"
                             + (f", {len(changes)} setting(s) changed"
                                if changes else "") + ")")
                except Exception as exc:  # noqa: BLE001 - shown to the user
                    self.say(f"config written but not set up as "
                             f"{workflow.SCAN_TYPES[kind]}: {exc}", error=True)
            else:
                self.say(f"config-init failed with status {code}", error=True)
            self.refresh()

        process.finished.connect(finished)
        self.process = process
        self.next_button.setEnabled(False)
        process.start(command[0], command[1:])

    # ------------------------------------------------------------ settings

    def _show_pending(self) -> None:
        a = self._current()
        changes = self.pending.get(a.name, {}) if a is not None else {}
        self.pending_label.setText(
            f"{len(changes)} changed" if changes else "defaults")
        self.pending_label.setToolTip(
            "\n".join(f"{key} = {value!r}" for key, value in changes.items()))

    def _base_config(self, a: ScanAssessment):
        """What the new config will start from, for the settings dialog."""
        from mobato.config import RunConfig, ScanConfig, load_config
        like = self.template.currentData()
        kind = self._chosen_type(a)
        scan = ScanConfig(loader=a.facts.loader,
                          path=workflow.raw_dir(a.facts.beamtime), name=a.name)
        if kind == "interlaced":
            scan = scan.replace(loader=workflow.INTERLACED_LOADER, options={
                "period": self.period.value(),
                "flat_cycle": self.flat_cycle.value()})
        config = RunConfig(scan=scan)
        if like:
            # The template's settings, this scan.
            template = load_config(like)
            config = template.replace(scan=template.scan.replace(
                loader=scan.loader, path=scan.path, name=scan.name,
                options={**template.scan.options, **scan.options}))
        background = self._accepted_background(a) or {}
        config = workflow.apply_scan_type(
            config, kind,
            free_side=background.get("prep.background.free_side") or "right")
        changes = self.pending.get(a.name)
        if changes:
            from mobato.gui import settings
            config = settings.apply(config, changes)
        return config

    def choose_background(self, a: ScanAssessment | None) -> bool:
        """Detect the background areas on the scan's preview and let them be
        adjusted and accepted. Returns whether they were accepted."""
        from mobato.gui.background_dialog import BackgroundDialog
        if a is None:
            return False
        try:
            base = self._base_config(a)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.say(f"{a.name}: cannot prepare the detection: {exc}",
                     error=True)
            return False
        mode = self._background_mode(a)
        dialog = BackgroundDialog(
            base, mode, parent=self, frame_shape=a.facts.geometry.frame_shape,
            title=f"Background – {a.name} – "
                  f"{'double' if mode == 'double' else 'single'} FOV")
        if not _exec(dialog):
            return False
        self.background[a.name] = (mode, dialog.changes)
        self.say(f"{a.name}: background " + ", ".join(
            f"{k.split('.')[-1]}={v}" for k, v in dialog.changes.items()
            if v is not None))
        self._show_background(a)
        return True

    def check_config_background(self, a: ScanAssessment | None, *,
                                reason: str = "") -> bool:
        """The background dialog for a scan with a config: detection, the
        config's areas beside it, and what is accepted written back.
        Returns whether areas were accepted."""
        from mobato.config import load_config, save_config
        from mobato.gui import settings
        from mobato.gui.background_dialog import BackgroundDialog
        if a is None or not a.facts.config_path.is_file():
            return False
        try:
            config = load_config(a.facts.config_path)
        except Exception as exc:  # noqa: BLE001
            self.say(f"{a.name}: cannot read the config: {exc}", error=True)
            return False
        configured = workflow.config_scan_type(config)
        measured = workflow.detect_scan_type(config.scan.loader,
                                             a.facts.geometry)
        if configured == "single" and measured == "double":
            span = a.facts.geometry.angular_range
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("Scan type")
            box.setText(f"{a.name} rotates through {span:.0f}°, but its config "
                        f"is single FOV.")
            box.setInformativeText(
                "Convert the config to double FOV? This enables stitching "
                "and keeps one background area, on the free side; the "
                "stitch offset is then to be set.")
            box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
            box.button(QMessageBox.Yes).setText("Convert to double FOV")
            box.button(QMessageBox.No).setText("Keep single FOV")
            box.setDefaultButton(QMessageBox.Yes)
            if _exec(box) == QMessageBox.Yes:
                config = workflow.apply_scan_type(config, "double")
        mode = ("double" if workflow.config_scan_type(config) == "double"
                else "single")
        dialog = BackgroundDialog(
            config, mode, parent=self, frame_shape=a.facts.geometry.frame_shape,
            current=config.prep.background,
            title=f"Background – {a.name} – {mode} FOV"
                  + (f" – {reason}" if reason else ""))
        if not _exec(dialog):
            return False
        try:
            save_config(settings.apply(config, dialog.changes),
                        a.facts.config_path)
        except Exception as exc:  # noqa: BLE001
            self.say(f"{a.name}: areas not saved: {exc}", error=True)
            return False
        workflow.mark_background_checked(a.facts.beamtime, a.name)
        self.say(f"{a.name}: background areas saved to "
                 f"{a.facts.config_path.name}")
        if a.step("retrieve").state in ("done", "running", "partial"):
            self.say(f"{a.name}: retrieval has used the previous areas; "
                     f"reset the scan, keeping {workflow.CONFIG_NAME}, to "
                     f"retrieve with these")
        self.refresh()
        return True

    def edit_new_settings(self) -> None:
        from mobato.gui.config_dialog import ConfigDialog
        a = self._current()
        if a is None:
            return
        try:
            base = self._base_config(a)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.say(f"could not prepare the settings: {exc}", error=True)
            return
        dialog = ConfigDialog(
            base, title=f"Settings for {a.name}", parent=self,
            cluster=self.cluster,
            note="Applied after mobato config-init writes the config. "
                 "Background areas left as they are here are guessed from "
                 "the frame size, or taken from the template.")
        if _exec(dialog):
            # Relative to the template or fresh config, not to `base`.
            merged = dict(self.pending.get(a.name, {}), **dialog.changes)
            self.pending[a.name] = merged
            self._show_pending()
            if merged:
                self.say(f"{a.name}: {len(merged)} setting(s) for the new "
                         f"config: " + ", ".join(
                             f"{k}={v!r}" for k, v in merged.items()))

    def edit_settings_of_scan(self) -> None:
        from mobato.config import load_config, save_config
        from mobato.gui.config_dialog import ConfigDialog
        a = self._current()
        if a is None or not a.facts.config_path.is_file():
            return
        try:
            config = load_config(a.facts.config_path)
        except Exception as exc:  # noqa: BLE001
            self.say(f"cannot edit {a.facts.config_path}: {exc}", error=True)
            return
        note = "Applies to steps submitted from now on."
        if any(record.active for record in a.facts.jobs.values()):
            note += " Jobs of this scan are running and read the config as " \
                    "they start."
        dialog = ConfigDialog(config, title=f"Settings for {a.name}",
                              note=note, parent=self, cluster=self.cluster)
        if _exec(dialog) and dialog.changes:
            save_config(dialog.result_config, a.facts.config_path)
            self.say(f"{a.name}: " + ", ".join(
                f"{k}={v!r}" for k, v in dialog.changes.items()))
            self.refresh()

    # --------------------------------------------------------------- reset

    def reset_scan(self) -> None:
        a = self._current()
        if a is None:
            return
        self.reset_button.setEnabled(False)
        self.reset_button.setText("Measuring…")
        self.say(f"{a.name}: measuring processed/{a.name} and scratch_cc/"
                 f"{a.name}; the confirmation follows (a while for a finished "
                 f"scan, every file is counted)")

        def restore():
            self.reset_button.setEnabled(True)
            self.reset_button.setText("Reset scan")

        def done(targets):
            restore()
            self._confirm_reset(a, targets)

        def failed(message):
            restore()
            self.say(f"{a.name}: cannot reset: {message}", error=True)

        in_background(lambda: workflow.reset_targets(a.facts), done, failed)

    def _confirm_reset(self, a: ScanAssessment, targets) -> None:
        from qtpy.QtWidgets import QCheckBox
        active = sorted({r.job for r in a.facts.jobs.values() if r.active})
        if not targets and not active:
            self.say(f"{a.name}: nothing processed to delete")
            return
        lines = [f"{t.path}\n    {t.files} files, {t.bytes / 1e9:.2f} GB"
                 for t in targets]
        if active:
            lines.insert(0, f"Cancels job(s) {', '.join(active)}")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Reset scan")
        box.setText(f"Delete everything processed for {a.name}?")
        box.setInformativeText("\n".join(lines)
                               + "\n\nThe raw data is not touched. This "
                                 "cannot be undone.")
        keep = QCheckBox(f"Keep {workflow.CONFIG_NAME}")
        keep.setToolTip("Start again from the same settings")
        keep.setEnabled(a.facts.config_path.is_file())
        box.setCheckBox(keep)
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        box.button(QMessageBox.Yes).setText("Delete")
        box.setDefaultButton(QMessageBox.Cancel)
        if _exec(box) != QMessageBox.Yes:
            return
        keep_config = keep.isChecked()
        self.reset_button.setEnabled(False)
        workflow.mark_resetting(a.facts.beamtime, a.name)
        self.refresh()

        def done(lines):
            for line in lines:
                self.say(f"{a.name}: {line}")
            self.say(f"{a.name}: reset")
            self.refresh()

        def failed(message):
            self.say(f"{a.name}: reset failed: {message}", error=True)
            self.refresh()

        in_background(lambda: workflow.reset_scan(a, keep_config=keep_config),
                      done, failed)

    def reset_selected_step(self) -> None:
        a = self._current()
        if a is None or a.facts.config is None:
            return
        item = self.steps.currentItem()
        step = item.data(0, Qt.UserRole) if item is not None else None
        if isinstance(step, str) and step.startswith("filter:"):
            self._remove_filter(a, step)
            return
        if isinstance(step, str) and step.startswith(workflow.BIN_PREFIX):
            self._remove_binned(a, step)
            return
        if step not in workflow.RESETTABLE:
            self.say("select the step to reset in the list: eigenflats, "
                     "retrieval, stitching, integration, axis search or a "
                     "reconstruction")
            return
        later = workflow.later_steps(a, step)
        self.reset_step_button.setEnabled(False)
        self.say(f"{a.name}: measuring the output of "
                 f"{workflow.STEP_LABELS[step].lower()}")

        def measure():
            return {s: workflow.step_targets(a.facts, s) for s in [step] + later}

        def done(targets):
            self.reset_step_button.setEnabled(True)
            self._confirm_step_reset(a, step, later, targets)

        def failed(message):
            self.reset_step_button.setEnabled(True)
            self.say(f"{a.name}: cannot reset: {message}", error=True)

        in_background(measure, done, failed)

    def _remove_filter(self, a: ScanAssessment, key: str) -> None:
        variant = workflow.filter_of(a.facts, key)
        if variant is None:
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Reset step")
        box.setText(f"Remove {variant.title} of {a.name}?")
        box.setInformativeText(
            f"Cancels its jobs and deletes {variant.name}/ in processed/ and "
            f"scratch_cc/: its filtered T, stitched T and reconstruction. "
            f"The retrieval it was filtered from is kept. This cannot be "
            f"undone.")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        box.button(QMessageBox.Yes).setText("Delete")
        box.setDefaultButton(QMessageBox.Cancel)
        if _exec(box) != QMessageBox.Yes:
            return

        def done(lines):
            for line in lines:
                self.say(f"{a.name}: {line}")
            self.refresh()

        def failed(message):
            self.say(f"{a.name}: removing {variant.name} failed: {message}",
                     error=True)
            self.refresh()

        in_background(lambda: workflow.remove_filter(a, key), done, failed)

    def _remove_binned(self, a: ScanAssessment, key: str) -> None:
        label = workflow.job_label(a.facts, key)
        _, run, channel = key.split(":", 2)
        entry = next((e for c, e in (a.facts.binned if run == a.facts.subdir
                                     else next((v.binned for v in a.facts.filters
                                                if v.name == run), {})).items()
                      if c == channel), {})
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Reset step")
        box.setText(f"Remove {label} of {a.name}?")
        text = (f"Cancels its job and deletes {run}/{channel}. The "
                f"full-resolution volume is kept.")
        if entry.get("source_deleted"):
            text = (f"Cancels its job and deletes {run}/{channel}. Its "
                    f"full-resolution volume was deleted, so nothing of this "
                    f"reconstruction is left afterwards.")
        box.setInformativeText(text + " This cannot be undone.")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        box.button(QMessageBox.Yes).setText("Delete")
        box.setDefaultButton(QMessageBox.Cancel)
        if _exec(box) != QMessageBox.Yes:
            return

        def done(lines):
            for line in lines:
                self.say(f"{a.name}: {line}")
            self.refresh()

        def failed(message):
            self.say(f"{a.name}: removing {channel} failed: {message}",
                     error=True)
            self.refresh()

        in_background(lambda: workflow.remove_binned(a, key), done, failed)

    def _confirm_step_reset(self, a: ScanAssessment, step: str,
                            later: list[str], targets) -> None:
        from qtpy.QtWidgets import QCheckBox

        def describe(s):
            found = targets.get(s, [])
            files = sum(t.files for t in found)
            size = sum(t.bytes for t in found) / 1e9
            return (f"{workflow.STEP_LABELS[s]}: {len(found)} folder(s), "
                    f"{files} files, {size:.2f} GB")

        label = workflow.STEP_LABELS[step].lower()
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Reset step")
        box.setText(f"Reset {label} of {a.name}?")
        lines = [describe(step)] + [f"  {t.path}" for t in targets[step]]
        if step == "focus":
            lines.append("Sets recon.axis_shift_px to 0.")
        box.setInformativeText(
            "\n".join(lines) + "\n\nIts running or queued jobs are cancelled "
            "and its task databases removed. The raw data and the config are "
            "kept. This cannot be undone.")
        also = None
        if later:
            also = QCheckBox("Also the later steps, made from this one")
            also.setToolTip("\n".join(describe(s) for s in later))
            box.setCheckBox(also)
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
        box.button(QMessageBox.Yes).setText("Delete")
        box.setDefaultButton(QMessageBox.Cancel)
        if _exec(box) != QMessageBox.Yes:
            return
        steps = [step] + (later if also is not None and also.isChecked() else [])

        def done(lines):
            for line in lines:
                self.say(f"{a.name}: {line}")
            self.say(f"{a.name}: reset "
                     + ", ".join(workflow.STEP_LABELS[s].lower() for s in steps))
            self.refresh()

        def failed(message):
            self.say(f"{a.name}: reset failed: {message}", error=True)
            self.refresh()

        in_background(lambda: workflow.reset_step(a, steps), done, failed)

    def mark_finished(self) -> None:
        a = self._current()
        if a is None:
            return
        try:
            workflow.mark_finished(a.facts.beamtime, a.name)
        except OSError as exc:
            self.say(f"{a.name}: cannot mark finished: {exc}", error=True)
            return
        self.say(f"{a.name}: marked finished")
        self.refresh()

    def cancel_jobs(self) -> None:
        a = self._current()
        if a is None:
            return
        item = self.steps.currentItem()
        selected = item.data(0, Qt.UserRole) if item is not None else None
        states = workflow.to_cancel(a, selected)
        if not states:
            self.say(f"{a.name}: no running or queued job to cancel")
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Cancel jobs")
        box.setText(f"Cancel {len(states)} job(s) of {a.name}?")
        box.setInformativeText("\n".join(
            f"{s.label}: job {s.job.job}, " + ", ".join(
                f"{n} {state.lower()}" for state, n in sorted(s.job.states.items()))
            for s in states)
            + "\n\nOutput already written is kept; the steps can be "
              "resumed later.")
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        box.button(QMessageBox.Yes).setText("Cancel jobs")
        box.button(QMessageBox.No).setText("Keep running")
        box.setDefaultButton(QMessageBox.No)
        if _exec(box) != QMessageBox.Yes:
            return
        self.cancel_button.setEnabled(False)

        def done(lines):
            self.cancel_button.setEnabled(True)
            for line in lines:
                self.say(f"{a.name}: {line}")
            self.refresh()

        def failed(message):
            self.cancel_button.setEnabled(True)
            self.say(f"{a.name}: cancelling failed: {message}", error=True)

        in_background(lambda: workflow.cancel_jobs(states), done, failed)

    def resubmit_failed(self) -> None:
        a = self._current()
        broken = a.resubmittable if a is not None else None
        if broken is None:
            return
        if shutil.which("sbatch") is None:
            self.say("sbatch is not on PATH here; submit from a Maxwell "
                     "display or login node", error=True)
            return
        counts = ", ".join(f"{n} {state.lower()}" for state, n in
                           sorted(broken.job.states.items()))
        dependents = a.queued_after(broken.step)
        text = (f"Job {broken.job.job}: {counts}.\n\n"
                f"New tasks take over the projections without output; ones "
                f"the running tasks are working on may be done twice.")
        if dependents:
            text += ("\n\nCancels, as they wait on the old job and would "
                     "never start: " + ", ".join(
                         f"{s.label.lower()} (job {s.job.job})"
                         for s in dependents)
                     + ". Queue them again afterwards.")
        box = QMessageBox(self)
        box.setWindowTitle("Resubmit")
        box.setText(f"Resubmit {broken.job.failed_tasks} failed task(s) of "
                    f"{broken.label.lower()} for {a.name}?")
        box.setInformativeText(text)
        box.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        box.button(QMessageBox.Ok).setText("Resubmit")
        if _exec(box) != QMessageBox.Ok:
            return
        cluster = self.cluster
        self.resubmit_button.setEnabled(False)

        def done(lines):
            self.resubmit_button.setEnabled(True)
            for line in lines:
                self.say(f"{a.name}: {line}")
            self.refresh()

        def failed(message):
            self.resubmit_button.setEnabled(True)
            self.say(f"{a.name}: resubmission failed: {message}", error=True)
            self.refresh()

        in_background(lambda: workflow.resubmit_step(a, broken.step, cluster),
                      done, failed)

    def submit(self, a: ScanAssessment, steps: list[str]) -> None:
        if shutil.which("sbatch") is None:
            self.say("sbatch is not on PATH here; submit from a Maxwell "
                     "display or login node", error=True)
            return
        if "retrieve" in steps:
            missing = workflow.missing_program(a.facts, self.cluster)
            if missing:
                self.say(f"{a.name}: retrieval not submitted: {missing}",
                         error=True)
                return
        if ("retrieve" in steps and a.name
                not in workflow.background_checked(a.facts.beamtime)):
            # Retrieval is the first step to use the areas.
            if not self.check_config_background(
                    a, reason="check before retrieval"):
                self.say(f"{a.name}: retrieval not submitted; its background "
                         f"areas have not been accepted")
                return
            a = self.assessments.get(a.name, a)
        try:
            jobs = [workflow.job_for(step, a.facts) for step in steps]
        except ValueError as exc:
            self.say(str(exc), error=True)
            return

        lines = []
        for job in jobs:
            partition = (f"{self.cluster.gpu_partition} "
                         f"[{self.cluster.gpu_constraint}]" if job.gpu
                         else self.cluster.cpu_partition)
            lines.append(f"{workflow.STEP_LABELS[job.step]:<15} "
                         f"array {job.array:<7} {job.memory:>6}  {partition}")
        waiting = a.waits_for
        waits = (f"\n\nQueued: starts only after "
                 f"{waiting.label.lower()} (job {a.after}) has finished "
                 f"successfully." if waiting is not None else "")
        chained = "\nEach waits for the one before." if len(steps) > 1 else ""
        box = QMessageBox(self)
        box.setWindowTitle("Submit")
        box.setText(f"Submit to SLURM for {a.name}?")
        box.setInformativeText(
            "\n".join(lines) + waits + chained
            + f"\n\nEnvironment: {self.cluster.environment}")
        box.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        box.button(QMessageBox.Ok).setText("Submit")
        box.setDefaultButton(QMessageBox.Ok)
        font = QFont(style.MONO.split(",")[0].strip("'"))
        font.setStyleHint(QFont.Monospace)
        box.setFont(font)
        if _exec(box) != QMessageBox.Ok:
            return

        cluster = self.cluster
        self.next_button.setEnabled(False)
        self.all_button.setEnabled(False)

        def work():
            if len(steps) == 1:
                job = workflow.submit_step(a, steps[0], cluster, after=a.after)
                return [(steps[0], job)]
            return workflow.submit_remaining(a, cluster)

        def done(submitted):
            for step, job in submitted:
                self.say(f"{a.name}: {workflow.STEP_LABELS[step].lower()} "
                         f"submitted as job {job}")
            self.refresh()

        def failed(message):
            self.say(f"{a.name}: submission failed: {message}", error=True)
            self.refresh()

        in_background(work, done, failed)

    def apply_to_scans(self) -> None:
        from mobato.gui.batch_dialog import BatchDialog
        a = self._current()
        if a is None or a.facts.config is None:
            return
        targets = workflow.batch_targets(a, self.assessments.values())
        if not targets:
            self.say("every other scan has a config already, or is still "
                     "being written")
            return
        dialog = BatchDialog(a, targets, parent=self)
        if not _exec(dialog) or not dialog.chosen:
            return
        submit = dialog.submit.isChecked()
        if submit and shutil.which("sbatch") is None:
            self.say("sbatch is not on PATH here; configs are written but not "
                     "submitted", error=True)
            submit = False
        source, keep_axis = a.facts.config, dialog.keep_axis.isChecked()
        facts = [target.assessment.facts for target in dialog.chosen]
        cluster = self.cluster

        def work():
            results = []
            for scan in facts:
                try:
                    workflow.apply_config_to(source, [scan], keep_axis=keep_axis)
                except Exception as exc:  # noqa: BLE001 - reported per scan
                    results.append((scan.name, None, str(exc)))
                    continue
                if not submit:
                    results.append((scan.name, [], None))
                    continue
                try:
                    results.append((scan.name, workflow.submit_configured(
                        scan, cluster), None))
                except Exception as exc:  # noqa: BLE001
                    results.append((scan.name, [], f"not submitted: {exc}"))
            return results

        def done(results):
            for name, jobs, error in results:
                if jobs is None:
                    self.say(f"{name}: no config written: {error}", error=True)
                    continue
                text = f"{name}: config written from {a.name}"
                if jobs:
                    text += "; submitted " + ", ".join(
                        f"{workflow.STEP_LABELS[step].lower()} {job}"
                        for step, job in jobs)
                self.say(text)
                if error:
                    self.say(f"{name}: {error}", error=True)
            self.refresh()

        def failed(message):
            self.say(f"batch failed: {message}", error=True)
            self.refresh()

        self.say(f"applying {a.name}'s config to {len(facts)} scan(s)"
                 + (" and submitting their steps" if submit else ""))
        in_background(work, done, failed)

    def _preview_step(self, a: ScanAssessment) -> str | None:
        """The selected step, else the running one, else the last done,
        among those with a preview."""
        item = self.steps.currentItem()
        step = item.data(0, Qt.UserRole) if item is not None else None
        ready = workflow.previewable(a)
        if step in ready:
            return step
        main = [s for s in a.steps if s.step in ready]
        for wanted in ("running", "partial", "done"):
            found = [s.step for s in main if s.state == wanted]
            if found:
                return found[0] if wanted != "done" else found[-1]
        return ready[0] if ready else None

    def _axis_or_offset(self) -> None:
        a = self._current()
        if a is not None and a.facts.scan_type == "double":
            self.find_stitch_offset()
        else:
            self.show_axis_previews()

    def find_stitch_offset(self) -> None:
        from mobato.gui.stitch_dialog import StitchOffsetDialog
        a = self._current()
        if a is None or a.facts.config is None:
            return
        name = a.name

        def written(offset, side, job):
            self.say(f"{name}: stitch.offset_px = {offset:.2f}, axis on the "
                     f"{side}" + (f"; job {job} cancelled" if job else ""))
            self.refresh()

        dialog = StitchOffsetDialog(a.facts, self.cluster, on_written=written,
                                    parent=self)
        self.previews = [w for w in self.previews
                         if not getattr(w, "closed", True)] + [dialog]
        dialog.show()

    def show_preview(self) -> None:
        from mobato.gui.preview import source_for
        from mobato.gui.preview_dialog import PreviewWindow
        a = self._current()
        if a is None:
            return
        step = self._preview_step(a)
        source = source_for(a.facts, step) if step else None
        if source is None:
            self.say(f"{a.name}: nothing to preview yet; select retrieval, "
                     f"stitching, integration, eigenflats or reconstruction")
            return
        window = PreviewWindow(source, parent=self, title=(
            f"Preview – {a.name} – "
            f"{workflow.STEP_LABELS['reconstruct' if step.startswith(('reconstruct', 'filter:', 'bin:')) else step]}"))
        self.previews = [w for w in self.previews if not w.closed] + [window]
        window.show()

    def show_failures(self) -> None:
        from mobato.gui.failures_dialog import FailuresDialog
        a = self._current()
        if a is None:
            return
        item = self.steps.currentItem()
        selected = item.data(0, Qt.UserRole) if item is not None else None
        broken = [s.step for s in a.unresolved_failures]
        # The step with failures, unless the selected one has some or there
        # are none to show.
        if selected in broken or (not broken and selected in a.facts.jobs):
            step = selected
        else:
            step = broken[0] if broken else None
        if step is None:
            self.say(f"{a.name}: no task has ended without completing; select "
                     f"a step with a job to check it")
            return
        facts, cluster = a.facts, self.cluster
        self.say(f"{a.name}: asking sacct why {workflow.job_label(a.facts, step).lower()} "
                 f"tasks ended…")

        def done(ends):
            dialog = FailuresDialog(
                ends, title=f"Failures – {a.name} – "
                            f"{workflow.job_label(a.facts, step)}", parent=self)
            _exec(dialog)

        def failed(message):
            self.say(f"{a.name}: could not read the task states: {message}",
                     error=True)

        in_background(lambda: workflow.task_ends(facts, step, cluster),
                      done, failed)

    def show_timing(self) -> None:
        from mobato.gui.timing_dialog import TimingDialog
        a = self._current()
        if a is None:
            return
        if not a.facts.jobs:
            self.say(f"{a.name}: no job is recorded for this scan yet")
            return
        facts = a.facts
        self.say(f"{a.name}: asking sacct how long the jobs took…")

        def done(timings):
            _exec(TimingDialog(timings, title=f"Timing – {a.name}", parent=self))

        def failed(message):
            self.say(f"{a.name}: could not read the job times: {message}",
                     error=True)

        in_background(lambda: workflow.step_timings(facts), done, failed)

    def show_job_log(self) -> None:
        a = self._current()
        if a is None:
            return
        item = self.steps.currentItem()
        step = item.data(0, Qt.UserRole) if item is not None else None
        if step not in a.facts.jobs:
            preferred = ([s.step for s in a.steps if s.state == "failed"]
                         + [s.step for s in a.steps if s.state == "running"]
                         + [s for s in reversed(workflow.STEPS)
                            if s in a.facts.jobs])
            step = preferred[0] if preferred else None
        if step is None:
            self.say("no jobs recorded for this scan")
            return
        logs = workflow.log_files(a, step, self.cluster)
        record = a.facts.jobs[step]
        if not logs:
            self.say(f"no log yet for {step} job {record.job} in "
                     f"{self.cluster.log_dir or '~/slurm_logs'}")
            return
        path = logs[0]
        try:
            lines = path.read_text(errors="replace").splitlines()[-LOG_LINES:]
        except OSError as exc:
            self.say(f"could not read {path}: {exc}", error=True)
            return
        self.say(f"── {path} ({len(logs)} task log(s), last {len(lines)} lines)")
        self._append("\n".join(lines) + "\n")

    def show_axis_previews(self) -> None:
        from mobato.gui.axis_dialog import AxisPreviewDialog
        a = self._current()
        if a is None or a.facts.config is None:
            return
        previews = workflow.axis_previews(a.facts)
        if not previews:
            self.say(f"{a.name}: no axis previews yet")
            return
        summary = workflow.FocusSummary()
        logs = workflow.log_files(a, "focus", self.cluster)
        if logs:
            try:
                summary = workflow.parse_focus_log(
                    logs[0].read_text(errors="replace"))
            except OSError:
                pass
        record = a.facts.jobs.get("focus")
        dialog = AxisPreviewDialog(
            previews, summary, a.facts.config.recon.axis_shift_px,
            title=f"Axis search – {a.name}",
            search=workflow.last_focus_search(a.facts),
            running=record is not None and record.active, parent=self)
        if not _exec(dialog):
            return
        if dialog.rerun is not None:
            self.search_axis_again(a, dialog.rerun)
        elif dialog.chosen is not None:
            workflow.set_axis_shift(a.facts.config_path, dialog.chosen)
            self.say(f"{a.name}: recon.axis_shift_px = {dialog.chosen:+.2f}")
            self.refresh()

    def search_axis_again(self, a: ScanAssessment, search) -> None:
        if shutil.which("sbatch") is None:
            self.say("sbatch is not on PATH here; submit from a Maxwell "
                     "display or login node", error=True)
            return
        cluster = self.cluster

        def done(job):
            self.say(f"{a.name}: axis search from {search.low:+g} to "
                     f"{search.high:+g} px in {search.steps} steps by "
                     f"{search.metric} submitted as job {job}")
            self.refresh()

        def failed(message):
            self.say(f"{a.name}: axis search not submitted: {message}",
                     error=True)

        in_background(lambda: workflow.submit_focus(a, search, cluster),
                      done, failed)

    def edit_config_text(self) -> None:
        from mobato.gui.config_dialog import ConfigTextDialog
        a = self._current()
        if a is None or not a.facts.config_path.is_file():
            return
        dialog = ConfigTextDialog(a.facts.config_path, parent=self)
        if _exec(dialog):
            self.say(f"{a.name}: saved {a.facts.config_path}")
            self.refresh()

    def open_scan_folder(self) -> None:
        """processed/<scan> in the desktop's file manager, or, where the
        display node has none, in a file window of the app's own."""
        a = self._current()
        if a is None:
            return
        folder = a.facts.config_path.parent
        if not folder.is_dir():
            self.say(f"{a.name}: {folder} does not exist yet")
            return
        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self.say(f"{a.name}: opened {folder}")
            return
        from qtpy.QtWidgets import QFileDialog
        browser = QFileDialog(self, f"{a.name} – {folder}", str(folder))
        browser.setOption(QFileDialog.DontUseNativeDialog, True)
        browser.setOption(QFileDialog.ReadOnly, True)
        browser.setFileMode(QFileDialog.ExistingFiles)
        browser.setViewMode(QFileDialog.Detail)
        browser.setLabelText(QFileDialog.Accept, "Copy path")
        browser.filesSelected.connect(
            lambda paths: self._copy(Path(paths[0]), "Path") if paths else None)
        browser.setAttribute(Qt.WA_DeleteOnClose)
        browser.resize(900, 600)
        browser.show()
        self.previews = [w for w in self.previews
                         if not getattr(w, "closed", True)] + [browser]

    def _copy(self, path: Path, what: str) -> None:
        QGuiApplication.clipboard().setText(str(path))
        self.say(f"{what} copied: {path}")
        self.statusBar().showMessage(f"{what} copied", 3000)

    def _copy_path(self) -> None:
        a = self._current()
        if a is not None:
            self._copy(a.facts.config_path, "Config path")

    # ----------------------------------------------------------------- log

    def say(self, text: str, *, error: bool = False) -> None:
        stamp = dt.datetime.now().strftime("%H:%M:%S")
        self._append(f"{stamp}  {'ERROR  ' if error else ''}{text}\n")
        if error:
            self.statusBar().showMessage(text, 8000)

    def _append(self, text: str) -> None:
        if self._log_hint:
            self.log.clear()
            self._log_hint = False
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.ensureCursorVisible()
