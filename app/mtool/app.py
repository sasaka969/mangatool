"""Desktop app. All image work is done by the same engine as the web UI and the commands."""
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import QProcess, QSettings, Qt, QTimer, QPointF, QSize
from PySide6.QtGui import QActionGroup, QIcon, QImageReader, QAction, QColor, QImage, QKeySequence, QPen, QPixmap, QPolygonF, QShortcut
from PySide6.QtWidgets import (QGraphicsItem, QGraphicsSimpleTextItem, QHBoxLayout, QToolBar, QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QLabel, QListWidget, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QSpinBox, QDoubleSpinBox, QSplitter, QVBoxLayout, QWidget)
from . import inpaint, reader
from .classic import bubble_at
from .gui.canvas import Canvas
from .gui.export import Export
from PySide6.QtWidgets import QMenu, QScrollArea, QSizePolicy, QToolButton
from .gui import theme
from .gui.job import Job
from .gui.order import BubbleList, Order, number
from .gui.project import Page, natural, read, unpack
from .gui.text_actions import TextActions
from .gui.text_move import TextMove
from .config import HERE, IMAGE_EXT
from .detect import REGISTRY, detect
from .fonts import find_font, list_fonts
from .manual import custom_region
from .ocr import _ocr_crop, ocr_available
from .render import render
from .split import auto_cut, merge_pieces, split_bubble

class Window(Order, TextMove, TextActions, Export, QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("mangatool")
        self.resize(1360, 880)
        self.setAcceptDrops(True)
        self.pages, self.page, self.img, self.current, self.job, self.loading = [], None, None, -1, None, False
        self.drag, self.rect_, self.pix, self.overlay = None, None, None, []
        self.cache = None
        self.pending = QTimer(singleShot=True, interval=90)  # skip pages you are only passing
        self.pending.timeout.connect(lambda: self.show_page(self.thumbs.currentRow()))
        self.thumb_queue = []
        self.thumb_timer = QTimer(interval=0)
        self.thumb_timer.timeout.connect(self.next_thumb)
        self.clicked = []
        self.store = QSettings("mangatool", "mangatool")
        self.timer = QTimer(singleShot=True, interval=700)
        self.timer.timeout.connect(self.refresh)

        def act(text, key, fn=None, **kw):
            a = QAction(text, self, **kw)
            if key:
                a.setShortcut(QKeySequence(key))
                a.setToolTip(f"{text} ({key})")
            if fn:
                a.triggered.connect(lambda _=False, f=fn: f())
            return a

        openf = act("Open files", "Ctrl+O", self.open_files)
        opend = act("Open folder", "Ctrl+Shift+O", self.open_folder)
        det = act("Detect", "Ctrl+D", self.detect_page)
        jp = act("Read Japanese", "Ctrl+R", self.read_japanese)
        tr = act("Translate", "Ctrl+G", lambda: self.translate_pages(False))
        run = act("Translate all pages", "Ctrl+Shift+G", lambda: self.translate_pages(True))
        exports = [act("Export images", "Ctrl+E", self.export), act("Export CBZ", "Ctrl+Shift+E", lambda: self.export(True)),
                   act("Export PDF", "Ctrl+Shift+P", lambda: self.export("pdf"))]
        self.preview = act("Show translation", "Ctrl+T", checkable=True, checked=True)
        self.preview.toggled.connect(lambda _: self.draw())
        self.numbers = act("Show bubble numbers", "", checkable=True, checked=True)
        self.numbers.toggled.connect(lambda _: self.draw())
        self.rtl = act("Right-to-left reading", "", checkable=True, checked=True)
        self.ai = act("AI cleanup (LaMa)", "", checkable=True)
        self.ai.toggled.connect(self.set_ai)
        menus = (("File", [openf, opend, *exports]),
                 ("Edit", [act("Undo", "Ctrl+Z", self.undo), act("Split bubble", "Ctrl+J", self.split),
                           act("Copy Japanese", "Ctrl+Shift+C", self.copy_jp), act("Paste translations", "Ctrl+Shift+V", self.paste_en)]),
                 ("Page", [det, act("Detect all pages", "Ctrl+Shift+D", self.detect_all), jp, tr, run, self.rtl]),
                 ("View", [self.preview, self.numbers, act("Fit page", "Ctrl+0", lambda: self.canvas.fit()),
                           act("Zoom in", "Ctrl+=", lambda: self.canvas.zoom_by(1.25)),
                           act("Zoom out", "Ctrl+-", lambda: self.canvas.zoom_by(0.8))]),
                 ("Settings", [act("Translation settings", "Ctrl+,", self.settings), self.ai]))
        for name, actions in menus:
            self.menuBar().addMenu(name).addActions(actions)
        for a, name, colour, short in ((openf, "open", theme.AMBER, "Open"), (opend, "folder", theme.AMBER, "Folder"),
                                       (det, "detect", theme.SKY, "Detect"), (jp, "read", theme.VIOLET, "Read Japanese"),
                                       (tr, "translate", theme.PINK, "Translate"), (run, "run", theme.DARK, "Translate all"),
                                       (self.preview, "eye", theme.TEXT, "Show translation")):
            a.setIcon(theme.icon(name, colour))
            a.setIconText(short)
        top = self.addToolBar("Workflow")
        top.setMovable(False)
        top.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        top.addActions([openf, opend])
        top.addSeparator()
        top.addActions([det, jp, tr, run])
        top.widgetForAction(run).setObjectName("primary")
        top.addSeparator()
        export = QToolButton(text="Export", popupMode=QToolButton.InstantPopup,
                             toolButtonStyle=Qt.ToolButtonTextBesideIcon)
        export.setIcon(theme.icon("export", theme.GREEN))
        menu = QMenu(export)
        menu.addActions(exports)
        export.setMenu(menu)
        top.addWidget(export)
        gap = QWidget()
        gap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        top.addWidget(gap)
        top.addAction(self.preview)

        self.thumbs = QListWidget()
        self.thumbs.setIconSize(QSize(56, 80))
        self.thumbs.currentRowChanged.connect(lambda _: self.pending.start())
        self.canvas = Canvas()
        rail = QToolBar()
        rail.setOrientation(Qt.Vertical)
        rail.setObjectName("rail")
        rail.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        group, self.tools = QActionGroup(self), {}
        for name, text, key in (("move", "Move", "V"), ("box", "Box", "M"), ("brush", "Brush", "B"), ("hand", "Hand", "H"), ("order", "Order", "N")):
            a = self.tools[name] = act(text, key, checkable=True)
            a.toggled.connect(lambda on, n=name: on and self.set_tool(n))
            a.setIcon(theme.icon(name))
            group.addAction(a)
            rail.addAction(a)
        self.brush = self.tools["brush"]
        self.brush_size = QSpinBox(minimum=4, maximum=200, value=20, prefix="Brush ", suffix=" px  ([ ])", buttonSymbols=QSpinBox.NoButtons)
        self.brush_size.valueChanged.connect(lambda v: setattr(self.canvas, "brush_px", v))
        self.canvas.can_nudge = lambda: bool(self.rect_)
        self.canvas.zoomed.connect(lambda: self.page and self.frame())
        self.canvas.picked.connect(self.pick)
        self.canvas.boxed.connect(self.add_box)
        self.canvas.stroked.connect(self.add_stroke)
        self.canvas.grabbed.connect(self.grab_text)
        self.canvas.dragged.connect(self.drag_text)
        self.canvas.dropped.connect(self.drop_text)
        self.canvas.nudged.connect(self.nudge)
        middle = QWidget()
        mid = QVBoxLayout(middle)
        mid.setContentsMargins(0, 0, 0, 0)
        mid.addWidget(self.brush_size)
        row = QHBoxLayout()
        row.addWidget(rail)
        row.addWidget(self.canvas, 1)
        mid.addLayout(row)

        self.crop = QLabel(alignment=Qt.AlignCenter)
        self.list = BubbleList()
        self.list.reordered.connect(self.apply_list_order)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(self.load_bubble)
        self.jp, self.en = QPlainTextEdit(readOnly=True), QPlainTextEdit()
        self.jp.setMaximumHeight(70)
        self.en.setMaximumHeight(90)
        self.jp.setPlaceholderText("Press Read Japanese (Ctrl+R). It installs the reader the first time.")
        self.en.setPlaceholderText("Translation. Ctrl+Enter goes to the next bubble. - protects it, | breaks a split.")
        self.en.textChanged.connect(self.edit)
        self.use = QCheckBox("Use this bubble")
        self.use.toggled.connect(self.edit)
        self.font = QComboBox()
        first = find_font()
        system = [Path("C:/Windows/Fonts") / n for n in ("comicbd.ttf", "arialbd.ttf")]
        for f in [*(list_fonts() or [Path(first)]), *(p for p in system if p.exists())]:
            self.font.addItem(f.stem.replace("_", " "), str(f))
        self.font.currentIndexChanged.connect(lambda _: self.draw())
        form = QFormLayout()
        self.spins = {}
        for key, label, lo, hi in (("scale", "Text size %", 20, 400), ("angle", "Rotate", -180, 180),
                                   ("dx", "Move right", -5000, 5000), ("dy", "Move down", -5000, 5000)):
            sp = self.spins[key] = QSpinBox(minimum=lo, maximum=hi, buttonSymbols=QSpinBox.NoButtons)
            sp.valueChanged.connect(self.edit)
            form.addRow(label, sp)
        sp = self.spins["spacing"] = QSpinBox(minimum=60, maximum=200, value=100, buttonSymbols=QSpinBox.NoButtons)
        sp.valueChanged.connect(self.edit)
        self.color, self.outline = QComboBox(), QComboBox()
        self.color.addItems(["black", "white"])
        self.outline.addItems(["auto", "on", "off"])
        for box in (self.color, self.outline):
            box.currentTextChanged.connect(self.edit)
        for label, w in (("Line spacing %", sp), ("Text colour", self.color), ("Outline", self.outline),
                         ("Font", self.font)):
            form.addRow(label, w)
        sp = self.spins["pad"] = QSpinBox(minimum=0, maximum=40, buttonSymbols=QSpinBox.NoButtons)
        sp.valueChanged.connect(self.edit)
        form.addRow("Extra space %", sp)
        self.fill_one = QCheckBox("Erase this whole bubble")
        self.fill_one.toggled.connect(self.edit)
        form.addRow(self.fill_one)
        reset, delete = QPushButton("Reset text position"), QPushButton("Delete bubble")
        reset.clicked.connect(self.reset_text)
        delete.clicked.connect(self.delete)
        side = QWidget()
        col = QVBoxLayout(side)
        copy_button, paste_button = QPushButton("Copy all Japanese"), QPushButton("Paste translations")
        copy_button.clicked.connect(lambda _=False: self.copy_jp())
        paste_button.clicked.connect(lambda _=False: self.paste_en())
        buttons = QHBoxLayout()
        buttons.addWidget(copy_button)
        buttons.addWidget(paste_button)
        moves = QHBoxLayout()
        for text, step in (("Move up  (Alt+↑)", -1), ("Move down  (Alt+↓)", 1)):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, v=step: self.move_bubble(v))
            moves.addWidget(button)
        for key, step in (("Alt+Up", -1), ("Alt+Down", 1)):
            QShortcut(QKeySequence(key), self, lambda v=step: self.move_bubble(v))
        def section(title):
            col.addWidget(QLabel(title, objectName="section"))
        self.list.setMinimumHeight(150)
        delete.setObjectName("danger")
        section("Bubbles")
        col.addWidget(self.list)
        col.addLayout(moves)
        extra = QHBoxLayout()
        for text, fn in (("Select all", lambda: self.use_all(True)), ("Select none", lambda: self.use_all(False)),
                         ("Join halves", self.join)):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, f=fn: f())
            extra.addWidget(button)
        col.addLayout(extra)
        section("Original")
        for w in (self.crop, self.jp):
            col.addWidget(w)
        col.addLayout(buttons)
        section("Translation")
        col.addWidget(self.en)
        col.addWidget(self.use)
        section("Text style")
        col.addLayout(form)
        col.addWidget(reset)
        col.addWidget(delete)
        scroll = QScrollArea(widgetResizable=True)  # short screens scroll instead of clipping
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(side)
        scroll.setMinimumWidth(320)
        split = QSplitter()
        for w in (self.thumbs, middle, scroll):
            split.addWidget(w)
        split.setSizes([200, 820, 340])
        split.setStretchFactor(1, 1)
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.addWidget(QLabel("<b>1</b> open pages → <b>2</b> detect → <b>3</b> fix the boxes → <b>4</b> type English "
                               "→ <b>5</b> export → <b>6</b> move any text that sits wrong."))
        self.info = QLabel("Checking what is installed...", objectName="info")
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        outer.addWidget(self.info)
        options = QHBoxLayout()
        self.detector = QComboBox()
        for name, (label, _) in REGISTRY.items():
            self.detector.addItem(label, name)
        self.conf = QDoubleSpinBox(minimum=0.1, maximum=0.9, singleStep=0.05, value=0.35)
        self.upper = QCheckBox("UPPERCASE", checked=True)
        self.fill_all = QCheckBox("Erase whole bubble (all)")
        for box in (self.upper, self.fill_all):
            box.toggled.connect(lambda _: self.draw())
        for w in (QLabel("Detector"), self.detector, QLabel("AI confidence"), self.conf, self.upper, self.fill_all):
            options.addWidget(w)
        options.addStretch()
        for text, fn, kind in (("Read pasted text", self.read_clip, ""), ("Open web version", self.open_web, ""),
                               ("1. Detect bubbles", self.detect_page, "primary")):
            button = QPushButton(text, objectName=kind)
            button.clicked.connect(lambda _=False, f=fn: f())
            options.addWidget(button)
        outer.addLayout(options)
        outer.addWidget(split, 1)
        self.setCentralWidget(page)
        self.probe = QProcess(self)  # a separate process: PyTorch must not load inside the window
        self.probe.setWorkingDirectory(str(HERE))
        self.probe.finished.connect(lambda *_: self.info.setText(
            bytes(self.probe.readAllStandardOutput()).decode(errors="replace").strip() or "Could not check."))
        self.check_installed()
        QShortcut(QKeySequence(Qt.Key_Delete), self.canvas, self.delete, context=Qt.WidgetShortcut)
        for key, step in (("[", -4), ("]", 4)):
            QShortcut(QKeySequence(key), self.canvas, lambda v=step: self.brush_size.setValue(
                self.brush_size.value() + v), context=Qt.WidgetShortcut)
        for key, step in (("Ctrl+Return", 1), ("Ctrl+Shift+Return", -1)):
            QShortcut(QKeySequence(key), self, lambda v=step: self.select(self.list.currentRow() + v))
        for key, step in (("Alt+Right", 1), ("Alt+Left", -1), ("PgDown", 1), ("PgUp", -1)):
            QShortcut(QKeySequence(key), self, lambda v=step: self.thumbs.setCurrentRow(
                max(0, min(len(self.pages) - 1, self.thumbs.currentRow() + v))))
        self.stop_button = QPushButton("Stop reading", visible=False)
        self.stop_button.clicked.connect(lambda _=False: reader.stop())
        self.zoom = QLabel()
        self.canvas.zoomed.connect(lambda: self.zoom.setText(f"{self.canvas.transform().m11():.0%}"))
        self.statusBar().addPermanentWidget(self.stop_button)
        self.statusBar().addPermanentWidget(self.zoom)
        self.set_tool("move")
        self.statusBar().showMessage("Drop pages, a folder or a CBZ here.")

    # ---- same features as the web version
    def check_installed(self):
        self.probe.start(sys.executable, ["-c", "from mtool.hardware import hardware_report as r; print(r(light=True))"])

    def look(self):
        return self.upper.isChecked(), self.fill_all.isChecked()

    def open_web(self):
        subprocess.Popen([sys.executable, str(HERE / "mangatool.py"), "ui"], cwd=HERE)
        self.statusBar().showMessage("Starting the web version. Your browser opens shortly; see the black window.")

    def use_all(self, on):
        if self.page and not self.job:
            self.page.keep()
            for b in self.page.bubbles:
                b["active"] = on
            self.fill(max(self.list.currentRow(), 0))
            self.save()

    def join(self):
        b = self.bubble()
        if not b or self.job or b.get("group") is None:
            return self.statusBar().showMessage("Pick one half of a split bubble first.")
        members = [m for m in self.page.bubbles if m.get("group") == b["group"]]
        row = self.page.bubbles.index(members[0])
        self.page.keep()
        merged = merge_pieces(members)
        self.page.bubbles = [m for m in self.page.bubbles if m.get("group") != b["group"]]
        self.page.bubbles.insert(row, merged)
        number(self.page.bubbles)
        self.fill(row)
        self.save()

    def read_clip(self):
        image = QApplication.clipboard().image()
        if self.job:
            return
        if image.isNull() or not ocr_available():
            return self.statusBar().showMessage("Snip the text first (Win+Shift+S). The Japanese reader must be installed.")
        path = HERE / "logs" / "clip.png"
        path.parent.mkdir(exist_ok=True)
        image.save(str(path))

        def done(text):
            path.unlink(missing_ok=True)
            QApplication.clipboard().setText(text)
            QMessageBox.information(self, "Japanese (copied)", text or "Nothing was read.")

        self.run("Reading the pasted text...", lambda: reader.read(path, [], True), done)

    # ---- opening
    def open_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Open pages", "", "Pages (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.cbz *.zip)")
        self.load(files)

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Open folder")
        if folder:
            self.load([folder])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.load([u.toLocalFile() for u in e.mimeData().urls()])

    def load(self, names):
        if not names or self.job:
            return
        found = []
        try:
            for p in map(Path, names):
                if p.is_dir():
                    found += sorted((q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT
                                     and not q.stem.endswith(("_en", "_preview"))), key=natural)
                elif p.suffix.lower() in (".cbz", ".zip"):
                    found += unpack(p)
                elif p.suffix.lower() in IMAGE_EXT:
                    found.append(p)
        except (OSError, zipfile.BadZipFile, RuntimeError) as e:
            return self.error(str(e))
        if not found:
            return self.error("No pages found there.")
        self.save()
        self.page, self.current = None, -1
        self.pages = [Page(p) for p in found]
        self.thumbs.clear()
        for p in self.pages:
            self.thumbs.addItem(p.path.name)
            self.tag(self.thumbs.item(self.thumbs.count() - 1), p)
        self.thumb_queue = list(range(len(self.pages)))
        self.thumb_timer.start()
        self.thumbs.setCurrentRow(0)
        self.pending.stop()
        self.show_page(0)

    def next_thumb(self):
        if not self.thumb_queue:
            return self.thumb_timer.stop()
        i = self.thumb_queue.pop(0)
        r = QImageReader(str(self.pages[i].path))
        r.setScaledSize(r.size().scaled(56, 80, Qt.KeepAspectRatio))
        self.thumbs.item(i).setIcon(QIcon(QPixmap.fromImage(r.read())))

    def show_page(self, row):
        if not 0 <= row < len(self.pages) or row == self.current:
            return
        self.save()
        self.clicked, self.drag = [], None  # never carry bubbles to another page
        try:
            img = read(self.pages[row].path)
        except (OSError, ValueError) as e:
            return self.error(str(e))
        self.page, self.img, self.current = self.pages[row], img, row
        self.rebuild(False)
        self.fill()
        self.canvas.fit()
        if self.page.locked:
            self.error(f"{self.page.json.name} is not readable. Changes to this page will not be saved.")

    # ---- view
    def label(self, b):
        return f"{b['id']}.  {' '.join((b.get('en') or b.get('jp') or '(empty)').split())[:40]}"

    def fill(self, row=0):
        self.list.blockSignals(True)
        self.list.clear()
        self.list.addItems([self.label(b) for b in self.page.bubbles])
        for i, b in enumerate(self.page.bubbles):
            self.list.item(i).setData(Qt.UserRole, b["id"])
        self.list.blockSignals(False)
        self.list.setCurrentRow(min(row, len(self.page.bubbles) - 1))
        self.load_bubble()

    def bubble(self):
        row = self.list.currentRow()
        return self.page.bubbles[row] if self.page and 0 <= row < len(self.page.bubbles) else None

    def select(self, row):
        if 0 <= row < self.list.count():
            self.list.setCurrentRow(row)
            self.en.setFocus()

    def load_bubble(self, *_):
        b, self.loading = self.bubble(), True
        adj = (b or {}).get("adj") or {}
        self.jp.setPlainText((b or {}).get("jp", ""))
        self.crop.clear()
        if b:
            c = np.ascontiguousarray(_ocr_crop(self.img, b))
            img = QImage(c.data, c.shape[1], c.shape[0], 3 * c.shape[1], QImage.Format_RGB888).copy()
            self.crop.setPixmap(QPixmap.fromImage(img).scaled(300, 170, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.en.setPlainText((b or {}).get("en", ""))
        self.use.setChecked(bool(b) and b.get("active", True))
        self.spins["scale"].setValue(round(adj.get("scale", 1) * 100))
        for k in ("dx", "dy", "angle"):
            self.spins[k].setValue(round(adj.get(k, 0)))
        self.spins["spacing"].setValue(round(adj.get("spacing", 1) * 100))
        self.spins["pad"].setValue(round(adj.get("pad", 0) * 100))
        self.fill_one.setChecked(bool(adj.get("fill")))
        self.color.setCurrentText(adj.get("color", "black"))
        self.outline.setCurrentText(adj.get("outline", "auto"))
        self.loading = False
        self.draw()

    def draw(self):
        if not self.page:
            return
        rgb = None
        if self.preview.isChecked():
            try:
                key = (json.dumps(self.page.bubbles, sort_keys=True), self.font.currentData(), *self.look())
                if not self.cache or self.cache[0] is not self.base or self.cache[1] != key:
                    image = np.ascontiguousarray(render(self.base, self.page.bubbles, key[1], *self.look()))
                    self.cache = (self.base, key, image)
                rgb = self.cache[2]
            except Exception as e:
                self.statusBar().showMessage(f"Preview failed: {e}")
        if rgb is None:
            rgb = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scene = self.canvas.scene()
        scene.clear()
        self.canvas.band = self.canvas.item = None
        self.pix = scene.addPixmap(self.pixmap(rgb))
        scene.setSceneRect(0, 0, w, h)
        self.overlay = []
        b = self.bubble()
        self.rect_ = self.text_rect(b) if b and self.preview.isChecked() else None
        for c in self.page.bubbles:
            if c is b and self.rect_:
                continue  # its text frame is shown instead
            if self.preview.isChecked() and c.get("en") and c is not b:
                continue  # translated: show it clean
            color = "#ff5d8f" if c is b else "#22b573" if c.get("active", True) else "#888888"
            scene.addPolygon(QPolygonF([QPointF(x, y) for x, y in c["contour"]]), self.pen(color, 3 if c is b else 2))
        self.frame()
        if self.numbers.isChecked():
            for c in self.page.bubbles:
                self.badge(c, c is b)

    def badge(self, b, chosen):
        """The bubble's list number at its top right corner. Editor only, never exported."""
        x, y, w, h = b["bbox"]
        color = QColor("#e8336d" if chosen else "#157347")
        dot = self.canvas.scene().addEllipse(-12, -12, 24, 24, QPen(QColor("#ffffff"), 2), color)
        dot.setPos(x + w, y)
        dot.setFlag(QGraphicsItem.ItemIgnoresTransformations)  # same size at any zoom
        dot.setZValue(2)
        label = QGraphicsSimpleTextItem(str(b["id"]), dot)
        label.setBrush(QColor("#ffffff"))
        font = label.font()
        font.setBold(True)
        label.setFont(font)
        box = label.boundingRect()
        label.setPos(-box.width() / 2, -box.height() / 2)

    def set_tool(self, name):
        self.clicked = []
        self.canvas.tool = name
        self.tools[name].setChecked(True)
        self.brush_size.setVisible(name == "brush")
        self.canvas.setCursor({"move": Qt.ArrowCursor, "hand": Qt.OpenHandCursor}.get(name, Qt.CrossCursor))
        if name == "brush":
            self.preview.setChecked(True)
        hints = {"move": "Drag text to move it. Corner resizes, round knob rotates, arrow keys nudge.",
                 "box": "Drag a box around missed text, or click inside a bubble.",
                 "brush": "Paint over leftover text. Ctrl+Z undoes.", "hand": "Drag to pan. Ctrl+wheel zooms, Shift+wheel moves sideways.",
                 "order": "Click the bubbles in reading order: first, second, third..."}
        self.statusBar().showMessage(hints[name])

    def tag(self, item, p):
        done = sum(1 for b in p.bubbles if b.get("en"))
        item.setText(f"{p.path.name}\n{done}/{len(p.bubbles)} translated" if p.bubbles else p.path.name)

    def set_ai(self, on):
        if not on:
            inpaint.unload()
            return self.rebuild()
        if self.job:
            return self.ai.setChecked(False)
        self.run("Loading AI cleanup. The first time downloads 208 MB.", inpaint.load,
                 lambda _: self.rebuild(), lambda: self.ai.setChecked(False))

    def add_stroke(self, points):
        if not self.page or self.job:
            return self.draw()
        self.page.keep()
        stroke = {"points": points, "size": self.brush_size.value()}
        self.page.erase.append(stroke)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.base = inpaint.apply_strokes(self.base, [stroke])
            self.draw()
        except Exception as e:
            self.error(f"AI cleanup failed: {e}")
        finally:
            QApplication.restoreOverrideCursor()
        self.save()

    # ---- editing
    def edit(self, *_):
        b = self.bubble()
        if self.loading or not b:
            return
        b["en"], b["active"] = self.en.toPlainText(), self.use.isChecked()
        adj = dict(b.get("adj") or {})
        adj.update(scale=self.spins["scale"].value() / 100, dx=self.spins["dx"].value(), dy=self.spins["dy"].value(),
                   angle=self.spins["angle"].value(),
                   pad=self.spins["pad"].value() / 100, fill=self.fill_one.isChecked(),
                   spacing=self.spins["spacing"].value() / 100, color=self.color.currentText(),
                   outline=self.outline.currentText())
        b["adj"] = adj
        self.list.currentItem().setText(self.label(b))
        self.timer.start()

    def refresh(self):
        self.save()
        self.draw()

    def save(self):
        if self.page:
            try:
                self.page.save()
                if self.thumbs.item(self.current):
                    self.tag(self.thumbs.item(self.current), self.page)
            except OSError as e:
                self.statusBar().showMessage(f"Could not save: {e}")

    def pick(self, x, y):
        if not self.page or self.job:
            return
        if self.canvas.tool == "order":
            return self.order_click(x, y)
        for i, b in sorted(enumerate(self.page.bubbles), key=lambda t: t[1]["bbox"][2] * t[1]["bbox"][3]):
            if cv2.pointPolygonTest(np.array(b["contour"], np.int32), (x, y), False) >= 0:
                return self.select(i)
        b = bubble_at(self.img, x, y)
        if b:
            self.add(b)

    def add_box(self, x0, y0, x1, y1):
        if not self.page or self.job:
            return
        mask = np.zeros(self.img.shape[:2], np.uint8)
        cv2.rectangle(mask, (int(x0), int(y0)), (int(x1), int(y1)), 1, 3)
        try:
            self.add(custom_region(self.img, mask, "Area / outline I drew"))
        except ValueError as e:
            self.statusBar().showMessage(str(e))

    def add(self, b):
        self.page.keep()
        b["id"] = max((c["id"] for c in self.page.bubbles), default=0) + 1
        self.page.bubbles.append(b)
        self.fill(len(self.page.bubbles) - 1)
        self.save()
        self.en.setFocus()
        if ocr_available():
            self.read_japanese(b)  # in the background, just the new one

    def delete(self):
        b, row = self.bubble(), self.list.currentRow()
        if b and not self.job:
            self.page.keep()
            self.page.bubbles.remove(b)
            number(self.page.bubbles)
            self.fill(row)
            self.save()

    def split(self):
        b = self.bubble()
        if not b or self.job:
            return
        try:
            cut, _ = auto_cut(self.img, b)
            if cut is None:
                raise ValueError("No join found. Delete it and drag two boxes instead.")
            parts = split_bubble(self.img, b, cut, max(c["id"] for c in self.page.bubbles) + 1)
        except ValueError as e:
            return self.statusBar().showMessage(str(e))
        self.page.keep()
        row = self.list.currentRow()
        self.page.bubbles[row:row + 1] = parts
        number(self.page.bubbles)
        self.fill(row)
        self.save()

    def undo(self):
        if self.page and self.page.undo and not self.job:
            self.page.bubbles, self.page.erase = self.page.undo.pop()
            self.rebuild(False)
            self.fill()
            self.save()

    # ---- long jobs
    def run(self, message, fn, done, failed=None, lock=True):
        if self.job:
            return
        self.timer.stop()
        self.save()
        self.statusBar().showMessage(message)
        started = time.monotonic()
        self.clock = QTimer(self, interval=1000)
        self.clock.timeout.connect(lambda: self.statusBar().showMessage(f"{message}  ({time.monotonic() - started:.0f} s)"))
        self.clock.start()
        self.centralWidget().setEnabled(not lock)
        self.stop_button.setVisible(message.startswith(("Reading", "Detecting")))
        self.job = Job(fn)

        def finish(result=None, error=None):
            self.clock.stop()
            self.job.wait()
            self.job = None
            self.centralWidget().setEnabled(True)
            self.stop_button.setVisible(False)
            if error:
                if failed:
                    failed()
                return self.error(error)
            done(result)

        self.job.done.connect(lambda r: finish(r))
        self.job.failed.connect(lambda e: finish(error=e))
        self.job.start()

    def find(self, pages):
        rtl = self.rtl.isChecked()
        detector, conf = self.detector.currentData(), self.conf.value()

        def work():
            out, problems = [], []
            for p in pages:
                img = read(p.path)
                bubbles = detect(img, rtl=rtl, detector=detector, conf=conf)
                if ocr_available():
                    try:
                        bubbles = reader.read(p.path, bubbles)
                    except RuntimeError as e:
                        problems.append(str(e))  # keep the detected bubbles
                out.append((p, bubbles))
            return out, problems

        def done(result):
            out, problems = result
            for p, bubbles in out:
                p.keep()
                p.bubbles = bubbles
                p.save()
                self.tag(self.thumbs.item(self.pages.index(p)), p)
            self.fill()
            self.statusBar().showMessage(f"Detected {sum(len(b) for _, b in out)} bubbles on {len(out)} page(s).")
            if problems:
                self.error(f"Japanese was not read: {problems[0]}")

        self.run(f"Detecting {len(pages)} page(s). The first run downloads the model.", work, done)

    def detect_page(self):
        if self.page and (not any(b.get("en") for b in self.page.bubbles) or QMessageBox.question(
                self, "Detect again?", "This replaces the bubbles and translations on this page.") == QMessageBox.Yes):
            self.find([self.page])

    def detect_all(self):
        todo = [p for p in self.pages if not p.bubbles and not p.locked]  # never replace existing work
        if todo:
            self.find(todo)

    def error(self, text):
        print("warning:", text, file=sys.stderr)
        QMessageBox.warning(self, "mangatool", text)

    def closeEvent(self, e):
        if self.job:
            if QMessageBox.question(self, "mangatool", "Still working. Quit anyway?") != QMessageBox.Yes:
                return e.ignore()
            self.save()
            reader.stop()
            os._exit(0)  # a busy thread cannot be closed politely
        self.save()
        reader.stop()
        e.accept()

def launch_app(paths=()):
    app = QApplication.instance() or QApplication(sys.argv[:1])
    theme.apply(app)
    win = Window()
    win.showMaximized()
    win.load(list(paths))
    app.exec()
