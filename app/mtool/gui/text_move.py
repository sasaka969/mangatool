"""Dragging, resizing and rotating the translated text."""
import math

import cv2
import numpy as np
from PIL import Image, ImageChops
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPen, QPixmap
from PySide6.QtWidgets import QApplication

from .. import inpaint
from ..clean import erase_text
from ..render import render
from ..split import resolve_text
from ..typeset import draw_layout, layout


class TextMove:
    def pixmap(self, rgb):
        h, w = rgb.shape[:2]
        return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())

    def pen(self, color, width):
        pen = QPen(QColor(color), width)
        pen.setCosmetic(True)
        return pen

    # ---- moving text by hand
    def text_of(self, b):
        t = resolve_text([c for c in self.page.bubbles if c.get("active", True)]).get(b["id"], "")
        return "" if t == "-" else t

    def text_rect(self, b):
        """Where the English of this bubble lands, found by drawing it on a blank sheet."""
        text = self.text_of(b)
        if not text:
            return None
        font = self.font.currentData()
        lay = layout(b, text, font, self.upper.isChecked())
        x, y, w, h = b["bbox"]
        adj = lay["adj"]
        half = int(max(w, h) * max(1.5, 1.5 * adj.get("scale", 1) * adj.get("spacing", 1)))
        x0 = int(x + w / 2 + adj.get("dx", 0)) - half
        y0 = int(y + h / 2 + adj.get("dy", 0)) - half
        blank = Image.new("RGB", (2 * half, 2 * half), (128, 128, 128))
        draw_layout(blank, {**lay, "ox": lay["ox"] - x0, "oy": lay["oy"] - y0}, font)
        box = ImageChops.difference(blank, Image.new("RGB", blank.size, (128, 128, 128))).getbbox()
        return (box[0] + x0, box[1] + y0, box[2] - box[0], box[3] - box[1]) if box else None

    def handles(self):
        x, y, w, h = self.rect_
        s = 6 / max(self.canvas.transform().m11(), 0.05)  # same size on screen at any zoom
        return s, QPointF(x + w, y + h), QPointF(x + w / 2, y - 4 * s)

    def frame(self):
        scene = self.canvas.scene()
        for item in self.overlay:
            scene.removeItem(item)
        self.overlay = []
        if not self.rect_:
            return
        x, y, w, h = self.rect_
        s, corner, knob = self.handles()
        pen = self.pen("#2f9bff", 2)
        self.overlay = [scene.addRect(x, y, w, h, pen),
                        scene.addRect(corner.x() - s, corner.y() - s, 2 * s, 2 * s, pen, QColor("#ffffff")),
                        scene.addLine(x + w / 2, y, knob.x(), knob.y(), pen),
                        scene.addEllipse(knob.x() - s, knob.y() - s, 2 * s, 2 * s, pen, QColor("#ffffff"))]

    def grab_text(self, x, y):
        self.drag = None
        if not self.page or self.job:
            return
        reach = 14 / max(self.canvas.transform().m11(), 0.05)
        for i, c in enumerate(self.page.bubbles if self.numbers.isChecked() else []):
            bx, by, bw, _ = c["bbox"]
            if math.hypot(x - (bx + bw), y - by) < reach:
                return self.list.setCurrentRow(i)
        mode = None
        if self.rect_:
            s, corner, knob = self.handles()
            bx, by, w, h = self.rect_
            if math.hypot(x - corner.x(), y - corner.y()) < 2 * s:
                mode = "size"
            elif math.hypot(x - knob.x(), y - knob.y()) < 2 * s:
                mode = "turn"
            elif bx <= x <= bx + w and by <= y <= by + h:
                mode = "move"
        if not mode:
            def inside(c):
                adj = c.get("adj") or {}
                point = (float(x - adj.get("dx", 0)), float(y - adj.get("dy", 0)))
                return cv2.pointPolygonTest(np.array(c["contour"], np.int32), point, False) >= 0
            hits = [i for i, c in enumerate(self.page.bubbles) if inside(c)]
            if not hits:
                self.canvas.pan = True
                return
            self.list.setCurrentRow(min(hits, key=lambda i: np.prod(self.page.bubbles[i]["bbox"][2:])))
            mode = "move"
        self.drag = {"mode": mode, "from": (x, y), "adj": dict(self.bubble().get("adj") or {}), "back": None}

    def prepare_drag(self):
        b, font = self.bubble(), self.font.currentData()
        text = self.text_of(b)
        if not text or not self.preview.isChecked():
            self.statusBar().showMessage("Type the English and turn on Show translation, then drag it.")
            return False
        self.page.keep()
        rest = render(self.base, [c for c in self.page.bubbles if c is not b], font, *self.look())
        bgr = cv2.cvtColor(np.asarray(rest), cv2.COLOR_RGB2BGR)
        erase_text(bgr, b, bool((b.get("adj") or {}).get("fill")))
        self.drag["back"] = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self.drag["lay"] = layout(b, text, font, self.upper.isChecked())
        return True

    def drag_text(self, x, y):
        d = self.drag
        if not d:
            return
        x0, y0 = d["from"]
        if d["back"] is None:
            if math.hypot(x - x0, y - y0) < 4 / max(self.canvas.transform().m11(), 0.05):
                return  # a click, not a drag
            if not self.prepare_drag():
                self.drag = None
                return
        b, old = self.bubble(), d["adj"]
        adj = dict(old)
        if d["mode"] == "move":
            adj.update(dx=round(old.get("dx", 0) + x - x0), dy=round(old.get("dy", 0) + y - y0))
        elif self.rect_:
            rx, ry, w, h = self.rect_
            cx, cy = d.setdefault("centre", (rx + w / 2, ry + h / 2))
            if d["mode"] == "size":
                ratio = math.hypot(x - cx, y - cy) / max(math.hypot(x0 - cx, y0 - cy), 1)
                adj["scale"] = round(min(4, max(0.2, old.get("scale", 1) * ratio)), 2)
            else:
                turn = math.degrees(math.atan2(y - cy, x - cx) - math.atan2(y0 - cy, x0 - cx))
                adj["angle"] = round((old.get("angle", 0) - turn + 180) % 360 - 180)
        b["adj"] = adj
        frame = d["back"].copy()
        draw_layout(frame, {**d["lay"], "adj": adj}, self.font.currentData())
        self.pix.setPixmap(self.pixmap(np.ascontiguousarray(frame)))
        self.rect_ = self.text_rect(b)
        self.frame()

    def drop_text(self):
        d, self.drag = self.drag, None
        if d and d["back"] is not None:
            self.load_bubble()
            self.save()

    def nudge(self, dx, dy):
        b = self.bubble()
        if b and not self.job:
            adj = b.get("adj") or {}
            b["adj"] = {**adj, "dx": adj.get("dx", 0) + dx, "dy": adj.get("dy", 0) + dy}
            self.load_bubble()
            self.timer.start()

    def reset_text(self):
        b = self.bubble()
        if b and not self.job:
            self.page.keep()
            b["adj"] = {k: v for k, v in (b.get("adj") or {}).items() if k not in ("dx", "dy", "scale", "angle")}
            self.load_bubble()
            self.save()

    # ---- cleanup
    def rebuild(self, redraw=True):
        if not self.page:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.base = inpaint.apply_strokes(self.img, self.page.erase)
            if redraw:
                self.draw()
        finally:
            QApplication.restoreOverrideCursor()

