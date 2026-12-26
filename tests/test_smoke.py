"""Run:  .venv/bin/python -m unittest discover tests   (Windows: .venv\\Scripts\\python)"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mtool import detect, render  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
