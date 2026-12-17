"""Look shared by the mobato Qt windows: a light palette of neutral greys
with one Prussian blue, IBM Plex (bundled in `fonts/`, SIL Open Font
License), one stylesheet, icons from qtawesome (Material Design Icons) and
the logo from `docs/assets`.

Few boxes: panels and lists are set off by whitespace and hairlines,
secondary actions are links, and only the next step is a filled button."""

from __future__ import annotations

from pathlib import Path

#: The logo files, in the repository.
ASSET_DIRS = (Path(__file__).resolve().parents[3] / "docs" / "assets",)
#: IBM Plex Sans and Mono, loaded into the application on start.
FONT_DIR = Path(__file__).resolve().parent / "fonts"
#: The tick of a checked box, for the stylesheet.
CHECK = (Path(__file__).resolve().parent / "icons" / "check.svg").as_posix()
SANS = "IBM Plex Sans"

BACKGROUND = "#F5F6F8"
SURFACE = "#ECEEF1"
PANEL = "#FFFFFF"
RAISED = "#DFE3E8"
BORDER = "#C9CFD6"
TEXT = "#1A222B"
MUTED = "#55606C"
FAINT = "#8C959F"
ACCENT = "#1F5F8B"
ACCENT_DARK = "#174A6D"
ON_ACCENT = "#FFFFFF"
#: Text on the black of the log and other text views.
TERMINAL_TEXT = "#FFFFFF"

#: Colour per scan tone (`ScanAssessment.tone`) and step state.
TONES = {
    "raw": "#7D8590",
    "config": "#6A4C93",
    "progress": "#1F5F8B",
    "running": "#A86A12",
    "acquiring": "#2C7A8C",
    "done": "#3A7D44",
    "failed": "#B2342B",
    "invalid": "#B2342B",
    "unreadable": "#B2342B",
}
STATES = {
    "done": TONES["done"],
    "running": TONES["running"],
    "failed": TONES["failed"],
    "partial": TONES["progress"],
    "todo": FAINT,
    "skipped": BORDER,
}

#: Icon per step (Material Design Icons 6, via qtawesome).
STEP_ICONS = {
    "config": "mdi6.file-cog-outline",
    "prepare": "mdi6.layers-triple-outline",
    "retrieve": "mdi6.dots-grid",
    "stitch": "mdi6.vector-combine",
    "integrate": "mdi6.function-variant",
    "focus": "mdi6.crosshairs-gps",
    "reconstruct": "mdi6.cube-outline",
    "reconstruct_attenuation": "mdi6.cube-outline",
    "reconstruct_darkfield": "mdi6.cube-outline",
}
STATE_ICONS = {
    "done": "mdi6.check-circle",
    "running": "mdi6.progress-clock",
    "failed": "mdi6.alert-circle",
    "partial": "mdi6.circle-half-full",
    "todo": "mdi6.circle-outline",
    "skipped": "mdi6.minus-circle-outline",
}
TONE_ICONS = {
    "raw": "mdi6.circle-outline",
    "config": "mdi6.file-check-outline",
    "progress": "mdi6.circle-half-full",
    "running": "mdi6.progress-clock",
    "acquiring": "mdi6.record-circle-outline",
    "done": "mdi6.check-circle",
    "failed": "mdi6.alert-circle",
    "invalid": "mdi6.alert-circle",
    "unreadable": "mdi6.file-alert-outline",
}

#: Whose turn it is on a scan (`workflow.attention`): a filled dot where the
#: user has to act, a hollow ring while jobs go on by themselves.
ATTENTION_ICONS = {
    "input": ("mdi6.circle", ACCENT),
    "running": ("mdi6.circle-outline", TONES["running"]),
    "done": (None, None),
    "new": (None, None),
}
ATTENTION_WORDS = {
    "input": "needs manual input",
    "running": "running",
    "done": "done",
    "new": "not started",
}


def attention_icon(kind: str):
    """The marker of an attention kind, a little smaller than other icons;
    a transparent one where there is none, so names stay aligned."""
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QIcon, QPixmap
    name, colour = ATTENTION_ICONS.get(kind, (None, None))
    if name:
        try:
            import qtawesome
            return qtawesome.icon(name, color=colour, scale_factor=0.62)
        except Exception:  # noqa: BLE001 - missing package or unknown name
            pass
    blank = QPixmap(16, 16)
    blank.fill(Qt.transparent)
    return QIcon(blank)


MONO = "'IBM Plex Mono', 'DejaVu Sans Mono', Menlo, monospace"

STYLESHEET = f"""
QWidget {{
    background: {BACKGROUND};
    color: {TEXT};
    font-family: '{SANS}';
    font-size: 13px;
}}
QToolTip {{
    background: {PANEL};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 4px 6px;
}}
QLabel, QWidget#form {{ background: transparent; }}
QLabel#title {{ font-size: 20px; font-weight: 600; }}
QLabel#wordmark {{ color: {TEXT}; font-size: 24px; font-weight: 600; }}
QLabel#scanTitle {{ font-size: 17px; font-weight: 600; }}
QLabel#muted, QLabel#subtitle {{ color: {MUTED}; }}
QLabel#section {{
    color: {TEXT};
    font-weight: 600;
    border-bottom: 1px solid {BORDER};
    padding: 0 0 4px 0;
    margin-top: 6px;
}}
QLabel#chip {{ font-weight: 600; }}
QFrame#panel {{ background: transparent; border: none; }}
QPushButton, QToolButton {{
    background: transparent;
    border: none;
    border-radius: 2px;
    color: {ACCENT};
    padding: 4px 6px;
}}
QPushButton:hover, QToolButton:hover {{ background: {RAISED}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {BORDER}; }}
QPushButton:disabled, QToolButton:disabled {{
    background: transparent;
    color: {FAINT};
}}
QToolButton:checked {{ background: {RAISED}; }}
QPushButton[role="primary"] {{
    background: {ACCENT};
    color: {ON_ACCENT};
    font-weight: 600;
    padding: 8px 16px;
}}
QPushButton[role="primary"]:hover {{ background: {ACCENT_DARK}; }}
QPushButton[role="primary"]:disabled {{
    background: {RAISED};
    color: {FAINT};
}}
QPushButton[role="prominent"] {{ font-size: 14px; font-weight: 600; }}
QPushButton[role="minor"] {{ color: {MUTED}; font-size: 12px; }}
QPushButton[role="danger"] {{ color: {TONES["failed"]}; }}
QPushButton[role="danger"]:hover {{ background: #F6E7E5; }}
QPushButton[role="danger"]:disabled {{ color: {FAINT}; }}
QCheckBox {{ background: transparent; spacing: 6px; }}
QCheckBox::indicator, QListView::indicator {{
    width: 14px; height: 14px;
    border: 1px solid {MUTED};
    border-radius: 2px;
    background: {PANEL};
}}
QCheckBox::indicator:hover, QListView::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked, QListView::indicator:checked {{
    border-color: {ACCENT};
    background: {ACCENT};
    image: url("{CHECK}");
}}
QCheckBox::indicator:disabled {{ border-color: {BORDER}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {PANEL};
    border: none;
    border-bottom: 1px solid {FAINT};
    border-radius: 0;
    padding: 5px 6px;
    selection-background-color: {ACCENT};
    selection-color: {ON_ACCENT};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-bottom: 2px solid {ACCENT};
}}
QComboBox QAbstractItemView {{
    background: {PANEL};
    border: 1px solid {BORDER};
    selection-background-color: {RAISED};
    selection-color: {TEXT};
}}
QTreeWidget, QListWidget {{
    background: transparent;
    alternate-background-color: transparent;
    border: none;
    border-top: 1px solid {BORDER};
    outline: 0;
}}
QTreeWidget::item, QListWidget::item {{
    padding: 5px 4px;
    border: none;
    border-bottom: 1px solid {RAISED};
}}
QTreeWidget::item:hover, QListWidget::item:hover {{ background: {SURFACE}; }}
QTreeWidget::item:selected, QListWidget::item:selected {{
    background: {RAISED};
    color: {TEXT};
}}
QHeaderView::section {{
    background: transparent;
    color: {MUTED};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 4px 6px;
    font-weight: 600;
}}
QProgressBar {{
    background: {RAISED};
    border: none;
    border-radius: 0;
    max-height: 4px;
    text-align: center;
}}
QProgressBar::chunk {{ background: {ACCENT}; }}
QPlainTextEdit {{
    background: #000000;
    color: {TERMINAL_TEXT};
    border: none;
    selection-background-color: {ACCENT};
    selection-color: {ON_ACCENT};
    padding: 6px;
    font-family: {MONO};
    font-size: 12px;
    font-weight: 500;
}}
QSplitter::handle {{ background: {BORDER}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER};
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{ background: {FAINT}; }}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {BORDER};
    border-radius: 3px;
    min-width: 24px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollArea#detail {{ background: transparent; border: none; }}
QScrollArea#detail > QWidget#qt_scrollarea_viewport {{ background: transparent; }}
QDialog, QMessageBox {{ background: {SURFACE}; }}
QStatusBar {{ color: {MUTED}; }}
"""


def icon(name: str, colour: str = TEXT):
    """A qtawesome icon, or an empty one without qtawesome."""
    from qtpy.QtGui import QIcon
    try:
        import qtawesome
        return qtawesome.icon(name, color=colour)
    except Exception:  # noqa: BLE001 - missing package or unknown name
        return QIcon()


def asset(name: str) -> Path | None:
    for directory in ASSET_DIRS:
        path = directory / name
        if path.is_file():
            return path
    return None


def svg_pixmap(name: str, height: int, ratio: float = 1.0):
    """An SVG asset rendered at `height` logical pixels, or None."""
    path = asset(name)
    if path is None:
        return None
    from qtpy.QtCore import QRectF, Qt
    from qtpy.QtGui import QPainter, QPixmap
    try:
        from qtpy.QtSvg import QSvgRenderer
    except ImportError:
        return None
    renderer = QSvgRenderer(str(path))
    if not renderer.isValid():
        return None
    size = renderer.defaultSize()
    width = round(height * size.width() / max(size.height(), 1))
    pixmap = QPixmap(round(width * ratio), round(height * ratio))
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    renderer.render(painter, QRectF(0, 0, pixmap.width(), pixmap.height()))
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


def palette():
    """The palette, for what the stylesheet does not reach (dialogs, menus)."""
    from qtpy.QtGui import QColor, QPalette
    colours = {
        QPalette.Window: BACKGROUND, QPalette.WindowText: TEXT,
        QPalette.Base: PANEL, QPalette.AlternateBase: SURFACE,
        QPalette.Text: TEXT, QPalette.Button: PANEL,
        QPalette.ButtonText: TEXT, QPalette.ToolTipBase: RAISED,
        QPalette.ToolTipText: TEXT, QPalette.Highlight: ACCENT,
        QPalette.HighlightedText: ON_ACCENT, QPalette.Link: ACCENT,
        QPalette.PlaceholderText: FAINT,
    }
    result = QPalette()
    for role, colour in colours.items():
        result.setColor(role, QColor(colour))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        result.setColor(QPalette.Disabled, role, QColor(FAINT))
    return result


def load_fonts() -> bool:
    """Add the bundled IBM Plex to the application. False if none loaded,
    and Qt's default font is used."""
    from qtpy.QtGui import QFontDatabase
    loaded = [QFontDatabase.addApplicationFont(str(path))
              for path in sorted(FONT_DIR.glob("*.ttf"))]
    return any(font >= 0 for font in loaded)


def apply(app) -> None:
    """Fusion with the palette, the bundled font and the stylesheet, and the
    mark as the icon."""
    from qtpy.QtGui import QFont, QIcon
    app.setStyle("Fusion")
    if load_fonts():
        app.setFont(QFont(SANS, 10))
    app.setPalette(palette())
    app.setStyleSheet(STYLESHEET)
    mark = asset("mobato-mark.svg")
    if mark is not None:
        app.setWindowIcon(QIcon(str(mark)))


def set_role(widget, role: str) -> None:
    """Style a button by role: primary or flat."""
    widget.setProperty("role", role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
