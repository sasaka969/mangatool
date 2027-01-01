"""Pages on disk: reading, archive import, and the page.json file."""
import copy
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ..config import IMAGE_EXT

def natural(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]

def read(path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read {path}")
    return img

def unpack(archive):
    """CBZ / ZIP -> a folder of pages beside it. Entry paths are flattened, so nothing escapes it."""
    out = archive.with_name(archive.stem + "_pages")
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names = sorted((n for n in z.namelist() if Path(n).suffix.lower() in IMAGE_EXT), key=natural)
        for i, n in enumerate(names, 1):
            dest = out / f"{i:04d}_{Path(n).name}"
            if not dest.exists():
                dest.write_bytes(z.read(n))
    return sorted(out.iterdir(), key=natural)

class Page:
    def __init__(self, path):
        self.path, self.bubbles, self.undo, self.locked = path, [], [], False
        self.erase = []
        self.written = None  # what is on disk now
        self.json = path.with_suffix(".json")
        if self.json.exists():
            try:
                self.written = self.json.read_text(encoding="utf-8")
                data = json.loads(self.written)
                self.bubbles, self.erase = data["bubbles"], data.get("erase", [])
            except (ValueError, KeyError, TypeError, OSError):
                self.locked = True  # not our file or damaged: never overwrite it

    def save(self):
        if not self.locked and (self.bubbles or self.erase or self.json.exists()):
            text = json.dumps({"bubbles": self.bubbles, "erase": self.erase}, ensure_ascii=False, indent=1)
            if text == self.written:
                return
            tmp = self.json.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(self.json)
            self.written = text

    def keep(self):
        self.undo = self.undo[-30:] + [copy.deepcopy((self.bubbles, self.erase))]

