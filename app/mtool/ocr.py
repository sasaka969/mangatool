import threading
import time
import cv2
import numpy as np
from PIL import Image
from PIL import ImageOps
from .config import CPU_THREADS, POOL


_MOCR = None


_MOCR_LOCK = threading.Lock()


def ocr_available():
    import importlib.util
    return importlib.util.find_spec("manga_ocr") is not None


def get_ocr():
    """Load the manga-ocr model once and reuse it (loading is the slow part). Uses the GPU if torch sees one."""
    global _MOCR
    with _MOCR_LOCK:
        if _MOCR is None:
            try:
                from manga_ocr import MangaOcr
            except ImportError:
                raise RuntimeError("manga-ocr is not installed. Run:  python mangatool.py setup --ocr")
            t = time.time()
            print("Loading the Japanese reading model (slow the first time)...")
            _MOCR = MangaOcr()
            import torch
            torch.set_num_threads(max(1, CPU_THREADS // 2))
            try:
                dev = next(_MOCR.model.parameters()).device
            except Exception:
                dev = "?"
            print(f"Reading model ready on {dev} in {time.time() - t:.0f}s")
        return _MOCR


def ocr_many(images, batch=8):
    """Read many crops; batched on the GPU when possible, one by one otherwise."""
    mocr = get_ocr()
    out = []
    try:
        import torch
        from manga_ocr.ocr import post_process
        dev = next(mocr.model.parameters()).device
        for s in range(0, len(images), batch):
            x = torch.stack([mocr._preprocess(im.convert("L").convert("RGB"))
                             for im in images[s:s + batch]]).to(dev)
            with torch.inference_mode():
                ids = mocr.model.generate(x, max_length=300).cpu()
            out += [post_process(mocr.tokenizer.decode(i, skip_special_tokens=True)) for i in ids]
        return [t.strip() for t in out]
    except Exception:
        return [mocr(im).strip() for im in images]


def _ocr_crop(img_bgr, b):
    H, W = img_bgr.shape[:2]
    if b.get("text_boxes"):  # the AI's text box is a tighter, cleaner crop than the whole bubble
        tb = np.array(b["text_boxes"], float)
        x0, y0 = int(max(tb[:, 0].min() - 6, 0)), int(max(tb[:, 1].min() - 6, 0))
        x1, y1 = int(min(tb[:, 2].max() + 6, W)), int(min(tb[:, 3].max() + 6, H))
        crop = img_bgr[y0:y1, x0:x1].copy()
    else:
        x, y, w, h = b["bbox"]
        inside = np.zeros((h, w), np.uint8)
        cv2.fillPoly(inside, [np.array(b["contour"], np.int32) - [x, y]], 255)
        crop = img_bgr[y:y + h, x:x + w].copy()
        crop[inside == 0] = 255  # blank out the artwork around the bubble
    crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def split_columns(im, most=3):
    """manga-ocr shrinks every crop to a small square, so a big block loses detail.
    Cut long vertical text between columns; pieces come back right to left."""
    ink = (np.array(im.convert("L")) < 128).sum(0) > 1
    cols = np.flatnonzero(np.diff(np.r_[0, ink.astype(int), 0])).reshape(-1, 2).tolist()
    if not cols:
        return [im]
    wide = np.percentile([b - a for a, b in cols], 75)
    merged = []
    for a, b in cols:  # left to right; furigana is a thin strip just right of its column
        if merged and b - a < 0.6 * wide:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    if len(merged) < 5:
        return [im]  # short text reads best whole
    parts = []
    for end in range(len(merged), 0, -most):
        group = merged[max(end - most, 0):end]
        part = im.crop((max(group[0][0] - 3, 0), 0, min(group[-1][1] + 3, im.width), im.height))
        parts.append(ImageOps.expand(part, border=8, fill=(255, 255, 255)))
    return parts


def ocr_bubbles(img_bgr, bubbles, progress=None):
    """Read the Japanese in each bubble with manga-ocr and store it in b['jp']."""
    if not bubbles:
        return
    if progress:
        progress(0.05, desc=f"Reading {len(bubbles)} bubbles...")
    get_ocr()
    crops = list(POOL.map(lambda b: _ocr_crop(img_bgr, b), bubbles))
    pieces = [split_columns(c) for c in crops]
    texts = iter(ocr_many([p for parts in pieces for p in parts]))
    for b, parts in zip(bubbles, pieces):
        b["jp"] = "".join(next(texts) for _ in parts)


def read_variants(pil_img):
    """Read a crop several ways (as pasted, high contrast, black & white, enlarged).

    Stylised lettering often reads correctly in one version and wrongly in another,
    so every distinct answer is returned as a (label, text) pair.
    """
    base = pil_img.convert("RGB")
    gray = ImageOps.autocontrast(base.convert("L"), cutoff=2)
    _, bw = cv2.threshold(np.array(gray), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants = [("as pasted", base),
                ("high contrast", ImageOps.expand(gray, border=20, fill=255).convert("RGB")),
                ("black and white", ImageOps.expand(Image.fromarray(bw), border=20, fill=255).convert("RGB")),
                ("inverted (white text)", ImageOps.expand(ImageOps.invert(gray), border=20, fill=255).convert("RGB"))]
    if min(base.size) < 250:
        variants.append(("enlarged 2x", base.resize((base.width * 2, base.height * 2), Image.LANCZOS)))
    results = []
    for (label, _), text in zip(variants, ocr_many([v for _, v in variants])):
        if text and text not in [t for _, t in results]:
            results.append((label, text))
    return results


def read_any(pil_img):
    """Text for the UI / CLI: one line per distinct reading."""
    return "\n".join(f"{label}: {text}" for label, text in read_variants(pil_img))


def jp_lines(bubbles):
    return "\n".join(f"{b['id']}. {b['jp']}" for b in bubbles if b.get("jp"))


def install_ocr():
    """Install manga-ocr into the Python that is running (a large download)."""
    import importlib
    import subprocess
    import sys
    from pathlib import Path
    from .config import HERE
    private = Path(sys.prefix).resolve() == (HERE / ".venv").resolve()
    subprocess.check_call([sys.executable, str(HERE / "mangatool.py"), "setup", "--ocr"] if private
                          else [sys.executable, "-m", "pip", "install", "manga-ocr>=0.1.16"])
    importlib.invalidate_caches()
