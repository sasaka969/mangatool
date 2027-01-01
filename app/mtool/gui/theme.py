"""Colours, stylesheet and icons. The surroundings stay neutral so the page reads true; colour marks the step."""
from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

def _colours(light):
    global INK, PANEL, RAISED, LINE, TEXT, MUTED, PAGE, AMBER, SKY, VIOLET, PINK, GREEN, DARK
    PAGE, PANEL, INK, RAISED, LINE, TEXT, MUTED = (
        ("#ffffff", "#ffffff", "#ffffff", "#e5e7eb", "#e5e7eb", "#1f2937", "#6b7280") if light else
        ("#0b0f19", "#0b0f19", "#1f2937", "#374151", "#374151", "#f3f4f6", "#9ca3af"))
    AMBER = SKY = VIOLET = GREEN = TEXT
    PINK, DARK = "#f97316", "#ffffff"  # the web version's orange


_colours(False)

PATHS = {
    "open": '<path d="M6 3h8l4 4v14H6zM14 3v4h4"/>',
    "folder": '<path d="M3 6h6l2 2h10v11H3z"/>',
    "detect": '<path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4"/><circle cx="12" cy="12" r="3"/>',
    "read": '<path d="M12 6C9 4 6 4 3 5v14c3-1 6-1 9 1 3-2 6-2 9-1V5c-3-1-6-1-9 1zM12 6v14"/>',
    "translate": '<path d="M4 5h16v11h-9l-5 4v-4H4zM8 9h8M8 12h5"/>',
    "run": '<path d="M7 5l11 7-11 7z"/>',
    "export": '<path d="M12 4v11M7 10l5 5 5-5M4 20h16"/>',
    "eye": '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "move": '<path d="M5 3l14 8-6 2-3 6z"/>',
    "box": '<rect x="4" y="6" width="16" height="12" rx="1" stroke-dasharray="3 3"/>',
    "brush": '<path d="M14 4l6 6-9 9H5v-6zM12 6l6 6"/>',
    "hand": '<path d="M12 3v18M3 12h18M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3"/>',
    "order": '<path d="M10 6h10M10 12h10M10 18h10M4 5l1-1v4M4 11h2l-2 3h2M4 17h2v4H4"/>',
}

def style():
    return f"""
QMainWindow, QDialog, QMenuBar, QStatusBar {{ background: {PANEL}; color: {TEXT}; }}
QMenuBar::item {{ padding: 5px 10px; border-radius: 5px; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {RAISED}; }}
QMenu {{ background: {PANEL}; border: 1px solid {LINE}; padding: 5px; }}
QMenu::item {{ padding: 6px 24px; border-radius: 5px; }}
QToolBar {{ background: {PANEL}; border: 0; border-bottom: 1px solid {LINE}; padding: 6px; spacing: 4px; }}
QToolBar#rail {{ border: 0; border-right: 1px solid {LINE}; }}
QToolButton {{ padding: 7px 11px; border: 1px solid transparent; border-radius: 8px; }}
QToolButton:hover {{ background: {RAISED}; }}
QToolButton:checked {{ background: {RAISED}; border-color: {PINK}; }}
QToolButton#primary {{ background: {PINK}; color: {DARK}; font-weight: 600; }}
QToolButton#primary:hover {{ background: #ea580c; }}
QToolButton::menu-indicator {{ image: none; }}
QToolBar#rail QToolButton {{ min-width: 40px; padding: 7px 4px; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: {PANEL}; border: 0; }}
QLabel#section {{ color: {TEXT}; font-size: 14px; font-weight: 600; padding-top: 8px; }}
QListWidget, QPlainTextEdit {{ background: {INK}; border: 1px solid {LINE}; border-radius: 8px; padding: 4px; }}
QPlainTextEdit:focus, QSpinBox:focus, QComboBox:focus, QLineEdit:focus {{ border: 1px solid {PINK}; }}
QListWidget::item {{ padding: 6px; border-radius: 6px; }}
QListWidget::item:selected {{ background: {RAISED}; color: {TEXT}; }}
QGraphicsView {{ background: {INK}; border: 0; }}
QPushButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 7px; padding: 6px 10px; }}
QPushButton:hover {{ border-color: {MUTED}; }}
QPushButton:focus {{ border-color: {PINK}; }}
QPushButton#primary {{ background: {PINK}; color: {DARK}; font-weight: 600; border: 0; padding: 8px 18px; }}
QLabel#info {{ background: {INK}; border: 1px solid {LINE}; border-radius: 8px; padding: 8px; font-family: Consolas, monospace; }}
QPushButton#danger {{ color: #ff8b8b; }}
QSpinBox, QComboBox, QLineEdit {{ background: {INK}; border: 1px solid {LINE}; border-radius: 6px; padding: 4px 8px; }}
QSplitter::handle {{ background: {LINE}; width: 1px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
"""


def icon(name, colour=None):
    colour = colour or TEXT
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{colour}" '
           f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{PATHS[name]}</svg>')
    pix = QPixmap(48, 48)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    return QIcon(pix)


def apply(app):
    app.setStyle("Fusion")
    scheme = getattr(app.styleHints(), "colorScheme", None)
    _colours(bool(scheme) and scheme() == Qt.ColorScheme.Light)
    pal = QPalette()
    for role, colour in (("Window", PANEL), ("WindowText", TEXT), ("Base", INK), ("Text", TEXT), ("Button", RAISED),
                         ("ButtonText", TEXT), ("Highlight", PINK), ("HighlightedText", DARK),
                         ("PlaceholderText", MUTED), ("ToolTipBase", RAISED), ("ToolTipText", TEXT)):
        pal.setColor(getattr(QPalette, role), QColor(colour))
    app.setPalette(pal)
    if "Segoe UI" in app.font().family():
        app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(style())
