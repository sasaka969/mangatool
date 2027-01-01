"""Export to images, CBZ or PDF."""
import re
import zipfile
from pathlib import Path

from PySide6.QtWidgets import QFileDialog

from .. import inpaint
from ..render import render
from .project import read


class Export:
    def export(self, cbz=False):
        if not self.pages or self.job:
            return
        pdf, cbz = cbz == "pdf", cbz is True
        if pdf:
            dest, _ = QFileDialog.getSaveFileName(self, "Export PDF", "chapter_en.pdf", "PDF (*.pdf)")
        elif cbz:
            dest, _ = QFileDialog.getSaveFileName(self, "Export CBZ", "chapter_en.cbz", "Comic archive (*.cbz)")
        else:
            dest = QFileDialog.getExistingDirectory(self, "Export pages to")
        if not dest:
            return
        pages, font, look = list(self.pages), self.font.currentData(), self.look()

        def work():
            if pdf:
                first, *rest = [render(inpaint.apply_strokes(read(p.path), p.erase), p.bubbles, font, *look).convert("RGB")
                                for p in pages]
                first.save(dest, "PDF", save_all=True, append_images=rest)
                return len(pages)
            z = zipfile.ZipFile(dest, "w") if cbz else None
            for i, p in enumerate(pages, 1):
                out = render(inpaint.apply_strokes(read(p.path), p.erase), p.bubbles, font, *look)
                stem = re.sub(r"^\d{4}_", "", p.path.stem)
                name = f"{i:04d}_{stem}_en.png"
                if z:
                    with z.open(name, "w") as f:
                        out.save(f, "PNG")
                else:
                    out.save(Path(dest) / name)
            if z:
                z.close()
            return len(pages)

        self.run("Exporting...", work, lambda n: self.statusBar().showMessage(f"Exported {n} page(s) to {dest}"))

