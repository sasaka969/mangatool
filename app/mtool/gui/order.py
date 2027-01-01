"""Reading order: drag in the list, Alt+Up / Down, or click the bubbles in turn with the Order tool."""
import math

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QAbstractItemView, QListWidget

from ..split import renumber_groups


class BubbleList(QListWidget):
    reordered = Signal()

    def __init__(self):
        super().__init__()
        self.setDragDropMode(QAbstractItemView.InternalMove)

    def dropEvent(self, e):
        super().dropEvent(e)
        QTimer.singleShot(0, self.reordered.emit)  # after Qt has finished moving the row


def number(bubbles):
    """Numbers follow the list order: 1..n."""
    for n, b in enumerate(bubbles, 1):
        b["id"] = n
    renumber_groups(bubbles)


class Order:
    def set_order(self, order, chosen):
        if not self.page or self.job:
            return
        self.page.keep()
        number(order)
        self.page.bubbles = order
        self.fill(order.index(chosen))
        self.save()

    def apply_list_order(self):
        by_id = {b["id"]: b for b in self.page.bubbles}
        order = [by_id[self.list.item(i).data(Qt.UserRole)] for i in range(self.list.count())]
        item = self.list.currentItem()
        if item and order != self.page.bubbles:
            self.set_order(order, by_id[item.data(Qt.UserRole)])

    def move_bubble(self, step):
        row = self.list.currentRow()
        if self.page and row >= 0 and 0 <= row + step < len(self.page.bubbles):
            order = list(self.page.bubbles)
            order[row], order[row + step] = order[row + step], order[row]
            self.set_order(order, order[row + step])

    def hit(self, x, y):
        """The bubble whose number or shape is at this point."""
        reach = 14 / max(self.canvas.transform().m11(), 0.05)
        for b in self.page.bubbles:
            left, top, width, _ = b["bbox"]
            if self.numbers.isChecked() and math.hypot(x - left - width, y - top) < reach:
                return b
        inside = [b for b in self.page.bubbles
                  if cv2.pointPolygonTest(np.array(b["contour"], np.int32), (float(x), float(y)), False) >= 0]
        return min(inside, key=lambda b: b["bbox"][2] * b["bbox"][3], default=None)

    def order_click(self, x, y):
        b = self.hit(x, y)
        if b is None or any(b is c for c in self.clicked):
            return
        self.clicked.append(b)
        rest = [c for c in self.page.bubbles if not any(c is d for d in self.clicked)]
        self.set_order(self.clicked + rest, b)
        done, total = len(self.clicked), len(self.page.bubbles)
        self.statusBar().showMessage(f"Next: click bubble {done + 1}." if done < total else "Order set.")
        if done >= total:
            self.clicked = []
