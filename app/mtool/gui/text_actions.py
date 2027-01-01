"""Reading Japanese, translating, copying and pasting."""
import copy
import re

from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from .. import reader, translate
from ..detect import detect
from ..ocr import install_ocr, ocr_available
from ..symbols import has_glyph
from .project import read
from .settings import Settings


class TextActions:
    # ---- text
    def read_japanese(self, only=None):
        if not self.page or self.job:
            return
        source = self.store.value("source", "Japanese")
        if source != "Japanese":
            return self.statusBar().showMessage(f"The reader is Japanese only. Translate reads {source} from the picture.")
        if not self.page.bubbles:
            return self.statusBar().showMessage("Detect or draw bubbles first.")
        if not ocr_available() and QMessageBox.question(
                self, "Install the Japanese reader?", "A large one-time download (manga-ocr and PyTorch). "
                "It can take many minutes; progress shows in the black window.") != QMessageBox.Yes:
            return
        page, targets = self.page, [only] if only else list(self.page.bubbles)
        bubbles = copy.deepcopy(targets)

        def work():
            if not ocr_available():
                install_ocr()
            return reader.read(page.path, bubbles)

        def done(result):
            page.keep()
            for old, new in zip(targets, result):  # only the Japanese: typing done meanwhile stays
                old["jp"] = new.get("jp", "")
            page.save()
            if page is self.page:
                for n, b in enumerate(page.bubbles):
                    self.list.item(n).setText(self.label(b))
                self.jp.setPlainText((self.bubble() or {}).get("jp", ""))
            got = sum(1 for b in targets if b.get("jp"))
            self.statusBar().showMessage(f"Read {got} of {len(targets)} bubble(s).")

        self.run("Reading Japanese. The first time downloads the model (see logs/reader.log).", work, done, lock=False)

    def settings(self):
        return Settings(self, self.store).exec() == QDialog.Accepted

    def translate_pages(self, everything):
        if not self.page or self.job:
            return
        if not self.store.value("model", "") and not (self.settings() and self.store.value("model", "")):
            return
        cfg = [self.store.value(k, "") for k in ("url", "key", "model")]
        languages = {"source": self.store.value("source", "Japanese"), "target": self.store.value("target", "English")}
        rtl = self.rtl.isChecked()
        pages = [p for p in (self.pages if everything else [self.page]) if not p.locked]
        work_on = [(p, copy.deepcopy(p.bubbles)) for p in pages]

        def work():
            out, context = [], ""
            for p, bubbles in work_on:
                try:
                    img = read(p.path)
                    bubbles = bubbles or detect(img, rtl=rtl)
                    translate.translate(img, bubbles, *cfg, context=context, **languages)
                except Exception as e:
                    return out, f"{p.path.name}: {e}"  # keep the pages already finished
                context = "\n".join(b.get("en", "") for b in bubbles)
                out.append((p, bubbles))
            return out, None

        def done(result):
            out, problem = result
            for p, bubbles in out:
                p.keep()
                p.bubbles = bubbles
                p.save()
                self.tag(self.thumbs.item(self.pages.index(p)), p)
            self.fill()
            self.preview.setChecked(True)
            self.fit_font()
            self.statusBar().showMessage(f"Translated {len(out)} page(s). Check them before exporting.")
            if problem:
                self.error(problem)

        self.run(f"Translating {len(pages)} page(s)...", work, done)

    def copy_jp(self):
        lines = [f"{b['id']}. {b['jp']}" for b in (self.page.bubbles if self.page else []) if b.get("jp")]
        if not lines:
            return self.statusBar().showMessage("Nothing to copy yet. Press Read Japanese first.")
        QApplication.clipboard().setText("\n".join(lines))
        self.statusBar().showMessage(f"Copied {len(lines)} of {len(self.page.bubbles)} bubbles.")

    def fit_font(self):
        """Switch to a font that has the letters of the translation, if the chosen one does not."""
        chars = {c for b in self.page.bubbles for c in b.get("en", "").upper() if c.isalpha()}
        def covers(path):
            return all(has_glyph(path, c) for c in chars)
        if covers(self.font.currentData()):
            return
        for i in range(self.font.count()):
            if covers(self.font.itemData(i)):
                return self.font.setCurrentIndex(i)
        self.error("No listed font has all these letters. Put a suitable font in the fonts folder and restart.")

    def paste_en(self):
        if not self.page or self.job:
            return
        lines = dict(re.findall(r"^\s*(\d+)\s*[.):]\s*(.+?)\s*$", QApplication.clipboard().text(), re.M))
        if not lines:
            return self.statusBar().showMessage("Copy numbered lines first, like: 1. Hello")
        self.page.keep()
        for b in self.page.bubbles:
            b["en"] = lines.get(str(b["id"]), b.get("en", ""))
        self.fill()
        self.save()

