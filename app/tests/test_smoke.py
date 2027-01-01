"""Run:  .venv/bin/python -m unittest discover tests   (Windows: .venv\\Scripts\\python)"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtool import detect, render  # noqa: E402
from mtool.fonts import find_font  # noqa: E402
from mtool.manual import new_strokes  # noqa: E402
from mtool.inpaint import apply_strokes  # noqa: E402
from mtool.symbols import runs  # noqa: E402


class Smoke(unittest.TestCase):
    def test_detect_and_render(self):
        page = np.full((1500, 1100, 3), 200, np.uint8)
        cv2.ellipse(page, (550, 750), (230, 190), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(page, (550, 750), (230, 190), 0, 0, 360, (0, 0, 0), 4)
        for col in range(4):
            for row in range(6):
                cv2.putText(page, "EHKM"[row % 4], (470 + col * 45, 670 + row * 32), 0, 0.9, (0, 0, 0), 2)
        bubbles = detect(page, detector="classic")
        self.assertEqual(len(bubbles), 1)
        bubbles[0]["en"] = "Hello there"
        self.assertEqual(render(page, bubbles).size, (1100, 1500))

    def test_brush_erases_only_where_painted(self):
        page = np.full((300, 300, 3), 255, np.uint8)
        cv2.circle(page, (100, 100), 6, (0, 0, 0), -1)
        cv2.circle(page, (220, 220), 6, (0, 0, 0), -1)
        out = apply_strokes(page, [{"points": [[100, 100]], "size": 30}])
        self.assertGreater(out[100, 100, 0], 240)
        self.assertEqual(out[220, 220, 0], 0)

    def test_only_new_lines_are_used(self):
        used = np.zeros((200, 200), np.uint8)
        cv2.line(used, (10, 100), (190, 100), 1, 8)  # an old red line
        both = used.copy()
        cv2.line(both, (100, 10), (100, 190), 1, 8)  # a new one crossing it
        new = new_strokes(both, used)
        self.assertEqual(new[100, 30], 0)  # old line ignored
        self.assertEqual(new[100, 100], 1)  # no gap where they cross
        self.assertEqual(new[30, 100], 1)

    def test_text_is_kept_when_split_by_font(self):
        font = find_font()
        parts = runs(font, "Yes~ \u2665")
        self.assertEqual("".join(piece for _, piece in parts), "Yes~ \u2665")


if __name__ == "__main__":
    unittest.main()
