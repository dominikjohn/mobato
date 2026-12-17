"""Installing what a retrieval backend needs into the job environment: its
install steps to copy, or submitted as a job, and a check afterwards."""

from __future__ import annotations

from qtpy.QtCore import QTimer
from qtpy.QtGui import QFont, QGuiApplication
from qtpy.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout,
                            QPlainTextEdit, QVBoxLayout)

from mobato.gui import style, workflow
from mobato.gui.widgets import button, in_background, muted

#: Seconds between looks at the install job.
POLL_S = 10.0


def pasteable(script: str) -> str:
    """`script` as one block for a terminal: run by a child bash that stops
    at the first error, leaving the terminal open."""
    return f"bash -euo pipefail <<'MOBATO_INSTALL'\n{script}MOBATO_INSTALL\n"


class InstallDialog(QDialog):
    """`installed` is true once the check finds nothing missing."""

    def __init__(self, backend: str, label: str, cluster, *, parent=None):
        super().__init__(parent)
        from mobato.retrieval import get_backend_class

        self.setWindowTitle(f"Install {label}")
        self.resize(820, 560)
        self.backend = backend
        self.cluster = cluster
        self.job: str | None = None
        self.installed = False
        cls = get_backend_class(backend)
        self.on_gpu = getattr(cls, "install_on_gpu", False)
        node = "a GPU node" if self.on_gpu else "a CPU node"

        layout = QVBoxLayout(self)
        self.status = muted()
        layout.addWidget(self.status)
        layout.addWidget(muted(
            f"Installs into {cluster.environment}, the environment the jobs "
            f"activate. Paste it into a shell on {node} of Maxwell (it stops "
            f"at the first error and leaves the shell open), or run it as a "
            f"job there. Either way it changes the shared environment for "
            f"everyone using it."))
        self.script = QPlainTextEdit(pasteable(
            cls.install_script(cluster.environment) or ""))
        self.script.setReadOnly(True)
        font = QFont(style.MONO.split(",")[0].strip("'"))
        font.setStyleHint(QFont.Monospace)
        self.script.setFont(font)
        layout.addWidget(self.script, 1)

        row = QHBoxLayout()
        copy = button("Copy", "mdi6.content-copy", tooltip="Copy the commands")
        copy.clicked.connect(self._copy)
        row.addWidget(copy)
        self.run = button(f"Run as a job on {node}", "mdi6.play",
                          role="primary", colour=style.ON_ACCENT)
        self.run.clicked.connect(self._submit)
        row.addWidget(self.run)
        check = button("Check again", "mdi6.refresh",
                       tooltip="Look for it in the environment again")
        check.clicked.connect(self._check)
        row.addWidget(check)
        row.addStretch(1)
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.timer = QTimer(self)
        self.timer.setInterval(int(POLL_S * 1000))
        self.timer.timeout.connect(self._poll)
        self._check()

    def _copy(self) -> None:
        QGuiApplication.clipboard().setText(self.script.toPlainText())
        self.status.setText("Copied.")

    def _check(self) -> None:
        missing = workflow.backend_missing(self.backend, self.cluster.environment)
        self.installed = missing is None
        if self.installed:
            self.status.setText("Installed: nothing is missing.")
            self.status.setStyleSheet(f"color: {style.TONES['done']};")
        elif self.job is None:
            self.status.setText(f"Not installed: {missing}.")
            self.status.setStyleSheet(f"color: {style.TONES['failed']};")

    def _submit(self) -> None:
        import shutil
        if shutil.which("sbatch") is None:
            self.status.setText("sbatch is not on PATH here; copy the commands "
                                "and run them on Maxwell instead.")
            return
        self.run.setEnabled(False)
        backend, cluster = self.backend, self.cluster

        def done(result):
            self.job, self.log = result
            self.status.setStyleSheet("")
            self.status.setText(f"Job {self.job} submitted; log {self.log}")
            self.timer.start()

        def failed(message):
            self.run.setEnabled(True)
            self.status.setText(f"Not submitted: {message}")

        in_background(lambda: workflow.submit_install(backend, cluster),
                      done, failed)

    def _poll(self) -> None:
        job, cluster = self.job, self.cluster
        if job is None:
            return

        def done(result):
            details, last = result
            state = details.get("state", "")
            if state and state not in workflow.ACTIVE_STATES:
                self.timer.stop()
                self.job = None
                self.run.setEnabled(True)
                self._check()
                if not self.installed:
                    self.status.setText(
                        f"Job {job} {state.lower()}, still not installed; the "
                        f"end of its log: {last}\nLog: {self.log}")
                return
            where = (f"on {details['node']}" if details.get("node")
                     and state == "RUNNING" else "waiting")
            self.status.setText(f"Job {job} {state.lower() or 'submitted'} "
                                f"{where}" + (f", {last[-140:]}" if last else ""))

        in_background(lambda: (workflow.job_details(job),
                               workflow.last_log_line(job, cluster)),
                      done, lambda message: None)

    def done(self, result: int) -> None:  # noqa: D401 - Qt's name
        self.timer.stop()
        super().done(result)
