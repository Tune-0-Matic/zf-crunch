"""Original retro look: dark grey panels, one orange accent, crisp un-antialiased monospace text."""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

ACCENT = "#FF6A00"
BG, PANEL, FIELD, LINE, TEXT, DIM = "#1c1c1e", "#2a2a2d", "#17171a", "#3d3d42", "#e6e6e6", "#9a9aa2"
MONO_FAMILIES = ["Consolas", "DejaVu Sans Mono", "Menlo", "Liberation Mono", "Courier New", "monospace"]


def ui_font(pixel: bool, scale: float) -> QFont:
    """Bitmap-style: a monospace face drawn without antialiasing at a whole pixel size (crisp edges).
    Plain: the system sans-serif, antialiased."""
    size = max(8, round(12 * scale))
    if pixel:
        available = set(QFontDatabase.families())
        family = next((f for f in MONO_FAMILIES if f in available), "monospace")
        font = QFont(family)
        font.setStyleStrategy(QFont.StyleStrategy(QFont.NoAntialias | QFont.PreferBitmap))
        font.setHintingPreference(QFont.PreferFullHinting)
    else:
        font = QFont()
        font.setStyleHint(QFont.SansSerif)
    font.setPixelSize(size)
    return font


def stylesheet(scale: float) -> str:
    pad = max(2, round(4 * scale))
    rad = 0  # square corners suit the retro look
    return f"""
    QWidget {{ background: {BG}; color: {TEXT}; }}
    QMainWindow::separator {{ background: {LINE}; width: 2px; height: 2px; }}
    QDockWidget::title {{ background: {PANEL}; padding: {pad}px; border-bottom: 2px solid {ACCENT}; }}
    QMenuBar, QMenu, QStatusBar, QToolBar {{ background: {PANEL}; }}
    QMenu::item:selected, QMenuBar::item:selected {{ background: {ACCENT}; color: #000; }}
    QTabWidget::pane {{ border: 1px solid {LINE}; }}
    QTabBar::tab {{ background: {PANEL}; padding: {pad}px {pad * 2}px; border: 1px solid {LINE}; }}
    QTabBar::tab:selected {{ background: {BG}; border-bottom: 2px solid {ACCENT}; }}
    QPushButton, QToolButton {{ background: {PANEL}; border: 1px solid {LINE}; padding: {pad}px {pad * 2}px;
        border-radius: {rad}px; }}
    QPushButton:hover, QToolButton:hover {{ border-color: {ACCENT}; }}
    QPushButton:pressed, QToolButton:checked {{ background: {ACCENT}; color: #000; }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTreeWidget, QListWidget, QTableWidget, QPlainTextEdit {{
        background: {FIELD}; border: 1px solid {LINE}; padding: {max(1, pad // 2)}px; border-radius: {rad}px;
        selection-background-color: {ACCENT}; selection-color: #000; }}
    QComboBox QAbstractItemView {{ background: {FIELD}; selection-background-color: {ACCENT}; }}
    QHeaderView::section {{ background: {PANEL}; border: 1px solid {LINE}; padding: {pad}px; }}
    QSlider::groove:horizontal {{ height: {pad}px; background: {LINE}; }}
    QSlider::handle:horizontal {{ background: {ACCENT}; width: {pad * 3}px; margin: -{pad}px 0; }}
    QSlider::sub-page:horizontal {{ background: #8a3a00; }}
    QCheckBox::indicator {{ width: {pad * 3}px; height: {pad * 3}px; border: 1px solid {LINE}; background: {FIELD}; }}
    QCheckBox::indicator:checked {{ background: {ACCENT}; }}
    QProgressBar {{ border: 1px solid {LINE}; background: {FIELD}; text-align: center; }}
    QProgressBar::chunk {{ background: {ACCENT}; }}
    QLabel#dim {{ color: {DIM}; }}
    QLabel#warn {{ color: {ACCENT}; }}
    QScrollBar {{ background: {PANEL}; }}
    QScrollBar::handle {{ background: {LINE}; }}
    QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {ACCENT}; }}
    """


def apply(app: QApplication, scale: float, pixel: bool) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, col in ((QPalette.Window, BG), (QPalette.Base, FIELD), (QPalette.Text, TEXT),
                      (QPalette.WindowText, TEXT), (QPalette.Button, PANEL), (QPalette.ButtonText, TEXT),
                      (QPalette.Highlight, ACCENT), (QPalette.HighlightedText, "#000000")):
        pal.setColor(role, QColor(col))
    app.setPalette(pal)
    app.setFont(ui_font(pixel, scale))
    app.setStyleSheet(stylesheet(scale))
