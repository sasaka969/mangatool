#!/usr/bin/env python3
"""
mangatool - find speech bubbles, erase the old text, typeset your translation.

Install (pick ONE onnxruntime line for the AI bubble detector):
  pip install opencv-python-headless numpy pillow
  pip install onnxruntime-directml   # Windows, any GPU (NVIDIA / AMD / Intel)  <- easiest
  pip install onnxruntime-gpu        # NVIDIA + CUDA 12 / cuDNN 9 (fastest)
  pip install onnxruntime            # no GPU: CPU only (still much better than classic)
Optional:
  pip install gradio                 # web UI
  pip install manga-ocr              # reads the Japanese. For GPU reading on NVIDIA, first:
  pip install torch --index-url https://download.pytorch.org/whl/cu124

Usage:
  python mangatool.py ui                                  # web UI in your browser
  python mangatool.py devices                             # show what CPU / GPU will be used
  python mangatool.py detect page.jpg [more.jpg folder/] [--ocr]
        [--detector auto|ai|classic|both] [--conf 0.35] [--device auto|gpu|cpu] [--ltr]
                                                          # -> page.json + page_preview.png
  python mangatool.py read crop.png                       # read the Japanese in any crop
  python mangatool.py render page.jpg page.json           # -> page_en.png
  python mangatool.py render folder/                      # every page that has a .json
        [--font MyFont.ttf] [--no-upper] [--fill] [--out out.png]

Detectors:
  ai       a neural network trained on ~11k manga/comic pages (ogkalu/comic-text-and-bubble-
           detector, Apache-2.0). Downloaded once (~170 MB) into ./models. Runs on your GPU when
           onnxruntime-gpu / onnxruntime-directml is installed, otherwise on all CPU cores.
           Also finds text outside bubbles (sound effects, narration) as type "free".
  classic  the old white-region search, rewritten: seals broken outlines, tries several
           white levels in parallel, and rejects faces by checking for real text inside.
  auto     ai when available, classic otherwise.     both: ai + anything extra classic finds.

Workflow: detect -> fill in the "en" field of each bubble in the JSON -> render.
Bubbles whose "en" is empty are left untouched (unless you render with --fill, which
clears them). Put "-" as the "en" to protect a bubble even then.

Plain white bubbles clean best. "free" text over artwork is removed by inpainting, which is
rough: check it and touch up in Photoshop / Clip Studio / Krita.
Only use it on pages you have the right to edit (your own work, permission,
or personal study).
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFont, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
CPU_THREADS = os.cpu_count() or 4
cv2.setNumThreads(CPU_THREADS)
POOL = ThreadPoolExecutor(max_workers=CPU_THREADS)  # OpenCV / numpy / onnxruntime release the GIL
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

FONT_CANDIDATES = [
    # drop a comic font (Anime Ace, CC Wild Words, Komika...) in ./fonts and it is used first
    "C:/Windows/Fonts/comicbd.ttf",
    "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
FONT_URL = ("https://raw.githubusercontent.com/google/fonts/main/ofl/comicneue/"
            "ComicNeue-BoldItalic.ttf")  # Comic Neue, SIL Open Font License

MODEL_URL = ("https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/"
             "16e8a622f91fabc6b5b65c96d32d1183f8843546/detector.onnx")
MODEL_SHA256 = "065744e91c0594ad8663aa8b870ce3fb27222942eded5a3cc388ce23421bd195"
MODEL_PATH = HERE / "models" / "comic-text-and-bubble-detector.onnx"
CLS_BUBBLE, CLS_TEXT_BUBBLE, CLS_TEXT_FREE = 0, 1, 2


def find_font(user_font=None):
    if user_font:
        return str(user_font)
    dirs = [HERE / "fonts", Path("fonts")]
    local = [p for d in dirs if d.is_dir() for p in sorted(d.glob("*.[to]tf"))]
    if not local:  # first run: fetch a free comic font so the text looks like a real scan
        try:
            (HERE / "fonts").mkdir(exist_ok=True)
            dest = HERE / "fonts" / "ComicNeue-BoldItalic.ttf"
            urllib.request.urlretrieve(FONT_URL, dest)
            local = [dest]
            print("Downloaded the free font Comic Neue into ./fonts")
        except Exception as e:  # offline: fall back to a system font
            print("Could not download a comic font:", e, file=sys.stderr)
    for p in [*map(str, local), *FONT_CANDIDATES]:
        if Path(p).exists():
            return p
    raise SystemExit("No font found. Pass one with --font path/to/font.ttf")


_FONTS = threading.local()


def get_font(path, size):
    """FreeType fonts are not thread-safe, so every worker thread keeps its own cache."""
    cache = getattr(_FONTS, "cache", None)
    if cache is None:
        cache = _FONTS.cache = {}
    key = (path, size)
    if key not in cache:
        cache[key] = ImageFont.truetype(path, size)
    return cache[key]


# ----------------------------------------------------------------- hardware
def hardware_report():
    lines = [f"CPU: {CPU_THREADS} threads in use"]
    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
        gpu = [p for p in prov if p in ("CUDAExecutionProvider", "DmlExecutionProvider",
                                        "CoreMLExecutionProvider", "ROCMExecutionProvider")]
        lines.append(f"AI detector (onnxruntime {ort.__version__}): "
                     + (f"GPU via {', '.join(gpu)}" if gpu else
                        "CPU only - pip install onnxruntime-directml (Windows) or onnxruntime-gpu (NVIDIA)"))
    except ImportError:
        lines.append("AI detector: not installed - pip install onnxruntime-directml (or onnxruntime-gpu)")
    if ocr_available():
        try:
            import torch
            if torch.cuda.is_available():
                lines.append(f"Japanese reader: GPU ({torch.cuda.get_device_name(0)})")
            else:
                lines.append("Japanese reader: CPU (install CUDA torch for GPU, see the top of this file)")
        except ImportError:
            lines.append("Japanese reader: installed")
    else:
        lines.append("Japanese reader: not installed - pip install manga-ocr")
    try:
        import psutil
        lines.append(f"RAM: {psutil.virtual_memory().total / 2**30:.0f} GB")
    except ImportError:
        pass
    return "\n".join(lines)


# ----------------------------------------------------------------- AI detector
def _download_model(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print("Downloading the AI bubble detector (~170 MB, only once)...")
    sha = hashlib.sha256()
    with urllib.request.urlopen(MODEL_URL, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, last = 0, 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            sha.update(chunk)
            done += len(chunk)
            if total and done - last > total / 20:
                last = done
                print(f"  {100 * done / total:.0f}%")
    if sha.hexdigest() != MODEL_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("The downloaded model file is corrupted (checksum mismatch). Try again.")
    tmp.replace(path)
    print("Model saved to", path)


class AIDetector:
    """RT-DETR-v2 comic detector. Classes: 0 bubble, 1 text in bubble, 2 text outside bubbles."""

    def __init__(self, device="auto", model_path=None):
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):  # lets pip-installed CUDA / cuDNN be found
            try:
                ort.preload_dlls()
            except Exception:
                pass
        path = Path(model_path) if model_path else MODEL_PATH
        if not path.exists():
            _download_model(path)
        avail = ort.get_available_providers()
        gpu_order = ["CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"]
        wanted = [] if device == "cpu" else [p for p in gpu_order if p in avail]
        if device == "gpu" and not wanted:
            print("warning: no GPU support in onnxruntime; using the CPU. "
                  "pip install onnxruntime-directml (Windows) or onnxruntime-gpu (NVIDIA)", file=sys.stderr)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = CPU_THREADS
        if "DmlExecutionProvider" in wanted:
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = []
        for p in wanted:
            providers.append((p, {"cudnn_conv_algo_search": "DEFAULT"}) if p == "CUDAExecutionProvider" else p)
        providers.append("CPUExecutionProvider")
        try:
            self.sess = ort.InferenceSession(str(path), so, providers=providers)
        except Exception as e:  # broken CUDA install etc.: never fail, fall back to the CPU
            if not wanted:
                raise
            print(f"warning: GPU start failed ({e}); using the CPU", file=sys.stderr)
            self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.provider = self.sess.get_providers()[0]
        self.inputs = self.sess.get_inputs()
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.lock = threading.Lock() if self.provider == "DmlExecutionProvider" else None
        print(f"AI detector running on: {self.provider}")

    def _run(self, crop_bgr, conf, ox, oy):
        ch, cw = crop_bgr.shape[:2]
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        feeds, gave_size = {}, False
        for inp in self.inputs:
            if "int" in inp.type or "size" in inp.name.lower():
                feeds[inp.name] = np.array([[cw, ch]], np.int64)
                gave_size = True
            else:
                feeds[inp.name] = x
        if self.lock:
            with self.lock:
                outs = self.sess.run(None, feeds)
        else:
            outs = self.sess.run(None, feeds)
        labels = boxes = scores = None
        for name, a in zip(self.out_names, outs):
            a = np.asarray(a)
            n = name.lower()
            if (a.ndim == 3 and a.shape[-1] == 4) or "box" in n:
                boxes = a.reshape(-1, 4)
            elif np.issubdtype(a.dtype, np.integer) or "label" in n:
                labels = a.reshape(-1)
            else:
                scores = a.reshape(-1)
        if boxes is None or scores is None or labels is None:
            raise RuntimeError(f"Unexpected model outputs: {self.out_names}")
        boxes = boxes.astype(np.float32)
        if boxes.size and boxes.max() <= 1.5:  # normalised coordinates
            boxes *= [cw, ch, cw, ch]
        elif not gave_size:  # coordinates of the 640x640 input
            boxes *= [cw / 640, ch / 640, cw / 640, ch / 640]
        out = []
        for lab, box, sc in zip(labels, boxes, scores):
            if sc < conf:
                continue
            x0, y0, x1, y1 = box
            x0, x1 = max(0, min(x0, x1)), min(cw, max(x0, x1))
            y0, y1 = max(0, min(y0, y1)), min(ch, max(y0, y1))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            out.append({"cls": int(lab), "score": float(sc),
                        "box": [x0 + ox, y0 + oy, x1 + ox, y1 + oy]})
        return out

    def __call__(self, img_bgr, conf=0.35):
        h, w = img_bgr.shape[:2]
        if h <= 1.6 * w and w <= 1.6 * h:
            tiles = [(0, 0, w, h)]
        else:  # long webtoon strips / spreads: overlapping near-square tiles, run in parallel
            tiles = []
            if h > w:
                th, step = int(1.2 * w), int(0.9 * w)
                tiles = [(0, y, w, min(h, y + th)) for y in range(0, max(h - th, 0) + step, step)]
            else:
                tw, step = int(1.2 * h), int(0.9 * h)
                tiles = [(x, 0, min(w, x + tw), h) for x in range(0, max(w - tw, 0) + step, step)]
        jobs = [POOL.submit(self._run, img_bgr[y0:y1, x0:x1], conf, x0, y0) for x0, y0, x1, y1 in tiles]
        dets = [d for j in jobs for d in j.result()]
        return _nms(dets, 0.5) if len(tiles) > 1 else dets


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _inside(inner, outer):
    """Fraction of box `inner` that lies inside box `outer`."""
    ix = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return ix * iy / area if area > 0 else 0.0


def _nms(dets, thr):
    keep = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(k["cls"] != d["cls"] or (_iou(k["box"], d["box"]) < thr and _inside(d["box"], k["box"]) < 0.85)
               for k in keep):
            keep.append(d)
    return keep


_AI = {}
_AI_LOCK = threading.Lock()
_AI_WARNED = set()


def get_ai(device="auto", required=False):
    """Load the AI detector once per device. Returns None (with one warning) if unavailable."""
    with _AI_LOCK:
        if device not in _AI:
            try:
                _AI[device] = AIDetector(device)
            except ImportError:
                _AI[device] = None
                msg = ("AI detector needs onnxruntime:  pip install onnxruntime-directml  (Windows, any GPU)"
                       "  or  pip install onnxruntime-gpu  (NVIDIA)  or  pip install onnxruntime  (CPU)")
            except Exception as e:
                _AI[device] = None
                msg = f"AI detector unavailable: {e}"
            if _AI[device] is None:
                _AI[device + "_msg"] = msg
        det = _AI[device]
    if det is None:
        msg = _AI.get(device + "_msg", "AI detector unavailable")
        if required:
            raise RuntimeError(msg)
        if device not in _AI_WARNED:
            _AI_WARNED.add(device)
            print(msg + "  -> using the classic detector", file=sys.stderr)
    return det


# ----------------------------------------------------------------- shapes from boxes
def _paper(gray):
    return float(np.percentile(gray, 95))


def _contour_of(mask, ox, oy):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea)
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, [c], -1, 1, -1)
    poly = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2) + [ox, oy]
    return poly, filled


def _ellipse_poly(x0, y0, x1, y1, scale=0.97):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax, ay = max(2, (x1 - x0) / 2 * scale), max(2, (y1 - y0) / 2 * scale)
    pts = cv2.ellipse2Poly((int(cx), int(cy)), (int(ax), int(ay)), 0, 0, 360, 8)
    return pts.reshape(-1, 2)


def _rect_poly(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], int)


def _make(kind, poly, text_boxes=(), score=None, source="ai"):
    poly = np.asarray(poly).astype(int)
    x, y = poly.min(0)
    x1, y1 = poly.max(0)
    return {"kind": kind, "bbox": [int(x), int(y), int(x1 - x + 1), int(y1 - y + 1)],
            "contour": poly.tolist(), "text_boxes": [[int(v) for v in b] for b in text_boxes],
            "score": None if score is None else round(float(score), 3), "source": source,
            "jp": "", "en": ""}


def shape_from_box(gray, box, text_boxes=(), score=None, source="ai"):
    """Turn a detector box into the bubble's real outline (its white interior)."""
    H, W = gray.shape
    x0, y0 = max(int(box[0]) - 2, 0), max(int(box[1]) - 2, 0)
    x1, y1 = min(int(np.ceil(box[2])) + 2, W), min(int(np.ceil(box[3])) + 2, H)
    bw, bh = x1 - x0, y1 - y0
    roi = gray[y0:y1, x0:x1]
    paper = float(np.percentile(roi, 90))
    if paper < 170:  # dark or toned bubble: no white interior to trace
        return _make("bubble", _ellipse_poly(x0, y0, x1, y1), text_boxes, score, source)
    white = (roi >= max(150, min(235, paper - 35))).astype(np.uint8)
    for tb in text_boxes:  # the text belongs to the bubble
        tx0, ty0 = max(int(tb[0]) - x0, 0), max(int(tb[1]) - y0, 0)
        white[ty0:max(int(tb[3]) - y0, 0), tx0:max(int(tb[2]) - x0, 0)] = 1
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(white, connectivity=4)
    ell = np.zeros_like(white)
    cv2.ellipse(ell, (bw // 2, bh // 2), (max(1, int(bw * 0.3)), max(1, int(bh * 0.3))), 0, 0, 360, 1, -1)
    counts = np.bincount(lab[ell > 0], minlength=n)
    counts[0] = 0
    if n < 2 or counts.max() == 0:
        return _make("bubble", _ellipse_poly(x0, y0, x1, y1), text_boxes, score, source)
    comp = (lab == counts.argmax()).astype(np.uint8)
    border = np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]])
    if border.mean() > 0.3:  # leaks out through a gap in the outline: clip to a rounded shape
        clip = np.zeros_like(comp)
        cv2.ellipse(clip, (bw // 2, bh // 2), (int(bw * 0.56), int(bh * 0.56)), 0, 0, 360, 1, -1)
        comp &= clip
    comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    poly, filled = _contour_of(comp, x0, y0)
    if poly is None or filled.sum() < 0.3 * bw * bh or len(poly) < 3:
        return _make("bubble", _ellipse_poly(x0, y0, x1, y1), text_boxes, score, source)
    return _make("bubble", poly, text_boxes, score, source)


def grow_bubble(gray, tbox):
    """A text box the AI found without its bubble: look for an enclosing white bubble."""
    H, W = gray.shape
    tw, th = tbox[2] - tbox[0], tbox[3] - tbox[1]
    mx, my = int(0.8 * tw) + 10, int(0.5 * th) + 10
    x0, y0 = max(int(tbox[0]) - mx, 0), max(int(tbox[1]) - my, 0)
    x1, y1 = min(int(tbox[2]) + mx, W), min(int(tbox[3]) + my, H)
    roi = gray[y0:y1, x0:x1]
    white0 = (roi >= max(150, min(235, _paper(roi) - 35))).astype(np.uint8)
    white0[int(tbox[1]) - y0:int(tbox[3]) - y0, int(tbox[0]) - x0:int(tbox[2]) - x0] = 1
    cy, cx = int((tbox[1] + tbox[3]) / 2) - y0, int((tbox[0] + tbox[2]) / 2) - x0
    cy, cx = min(max(cy, 0), roi.shape[0] - 1), min(max(cx, 0), roi.shape[1] - 1)
    for k in (1, 2, 3, 4):  # seal harder and harder until the bubble is closed
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        white = cv2.erode(white0, se)
        white[int(tbox[1]) - y0:int(tbox[3]) - y0, int(tbox[0]) - x0:int(tbox[2]) - x0] = 1
        _, lab = cv2.connectedComponents(white, connectivity=4)
        i = lab[cy, cx]
        if i == 0:
            continue
        comp = cv2.dilate((lab == i).astype(np.uint8), se) & white0
        border = np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]])
        if border.mean() > 0.03:  # still leaks out
            continue
        poly, filled = _contour_of(comp, x0, y0)
        if poly is None or filled.sum() < 1.2 * tw * th:
            continue
        hull = cv2.contourArea(cv2.convexHull(poly.reshape(-1, 1, 2).astype(np.int32)))
        if filled.sum() / max(hull, 1) < 0.8:  # lopsided: leaked into a neighbour
            continue
        return _make("bubble", poly, [tbox], None, "ai")
    return None  # never closed: text over artwork, not a bubble


def detect_ai(img_bgr, ai, conf=0.35):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dets = ai(img_bgr, conf)
    bubbles = _nms([d for d in dets if d["cls"] == CLS_BUBBLE], 0.5)
    texts = _nms([d for d in dets if d["cls"] != CLS_BUBBLE], 0.5)
    owner = {}
    for k, t in enumerate(texts):  # which bubble does each text box belong to
        best = max(range(len(bubbles)), key=lambda j: _inside(t["box"], bubbles[j]["box"]), default=None)
        if best is not None and _inside(t["box"], bubbles[best]["box"]) > 0.5:
            owner[k] = best
    jobs = [POOL.submit(shape_from_box, gray, b["box"],
                        [texts[k]["box"] for k, j in owner.items() if j == i], b["score"])
            for i, b in enumerate(bubbles)]
    out = [j.result() for j in jobs]
    for k, t in enumerate(texts):
        if k in owner:
            continue
        grown = grow_bubble(gray, t["box"]) if t["cls"] == CLS_TEXT_BUBBLE else None
        if grown:
            grown["score"] = round(t["score"], 3)
            out.append(grown)
        else:
            x0, y0, x1, y1 = [int(round(v)) for v in t["box"]]
            out.append(_make("free", _rect_poly(x0, y0, x1, y1), [t["box"]], t["score"]))
    return out


# ----------------------------------------------------------------- classic detector
def _text_stats(g, filled, bw, bh):
    """Does this white region hold lettering? Faces/hands hold a few big or faint marks instead."""
    inner = cv2.erode(filled, np.ones((5, 5), np.uint8))
    dk = ((g < 128) & (inner > 0)).astype(np.uint8)
    darkfrac = dk[filled > 0].mean() if filled.any() else 0
    nd, _, ds, _ = cv2.connectedComponentsWithStats(dk, connectivity=8)
    ds = ds[1:]
    if not len(ds):
        return None
    sz = ds[:, 2:4].max(1)
    gl = ds[sz >= 3]
    if not len(gl):
        return None
    tx0, ty0 = gl[:, 0].min(), gl[:, 1].min()
    tx1, ty1 = (gl[:, 0] + gl[:, 2]).max(), (gl[:, 1] + gl[:, 3]).max()
    hh = gl[:, 3].astype(float)
    crisp = float((g[dk > 0] < 70).mean())  # printed letters are solid black; face lines are thin/grey
    return {"n": len(gl), "big": sz.max() / min(bw, bh), "dark": darkfrac, "crisp": crisp,
            "tdens": dk[ty0:ty1, tx0:tx1].mean(), "cv": hh.std() / hh.mean()}


def _classic_pass(gray, t, k, min_area, max_area):
    H, W = gray.shape
    white = (gray >= t).astype(np.uint8)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)) if k else None
    w2 = cv2.erode(white, se) if k else white  # erosion closes gaps up to 2k px in outlines
    n, lab, st, _ = cv2.connectedComponentsWithStats(w2, connectivity=4)
    found = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < min_area * 0.5 or bw * bh > max_area:
            continue
        if x <= 1 or y <= 1 or x + bw >= W - 1 or y + bh >= H - 1:
            continue  # touches the page edge: margin / gutter, not a bubble
        p = k + 3
        x0, y0, x1, y1 = max(x - p, 0), max(y - p, 0), min(x + bw + p, W), min(y + bh + p, H)
        comp = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        if k:
            comp = cv2.dilate(comp, se) & white[y0:y1, x0:x1]
        poly, filled = _contour_of(comp, x0, y0)
        if poly is None:
            continue
        area = int(filled.sum())
        if area < min_area:
            continue
        cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        if area / max(cv2.contourArea(cv2.convexHull(c)), 1) < 0.55:
            continue  # ragged shape: clothes, hair, background
        g = gray[y0:y1, x0:x1]
        s = _text_stats(g, filled, bw, bh)
        if s is None or s["n"] < 2 or not 0.01 < s["dark"] < 0.5:
            continue
        if s["big"] > 0.38:  # an eye, a mouth, a hand: one big dark shape
            continue
        if s["tdens"] < 0.11:  # sparse faint lines: a face, not lettering
            continue
        if s["n"] >= 5 and s["cv"] > 1.0:  # letters are similar in size, face details are not
            continue
        if s["dark"] < 0.03 and s["crisp"] < 0.45:  # a few faint strokes: eyes / nose of a face
            continue
        ring = cv2.dilate(filled, np.ones((7, 7), np.uint8)) - filled
        outline = float((g[ring > 0] < 110).mean()) if ring.any() else 0.0
        if outline < 0.3:  # nothing dark around it: open background, not a bubble
            continue
        found.append({"poly": poly, "area": area, "score": outline + min(s["tdens"], 0.3),
                      "box": [int(poly[:, 0].min()), int(poly[:, 1].min()),
                              int(poly[:, 0].max()), int(poly[:, 1].max())]})
    return found


def detect_classic(img_bgr, min_area=None, max_frac=0.25):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    min_area = min_area or max(400, int(0.0015 * h * w))
    paper = _paper(gray)
    levels = sorted({int(min(250, max(150, paper - d))) for d in (40, 20, 8)})
    combos = [(t, k) for t in levels for k in (0, 1, 2, 3)]
    jobs = [POOL.submit(_classic_pass, gray, t, k, min_area, max_frac * w * h) for t, k in combos]
    cands = [c for j in jobs for c in j.result()]
    keep = []
    for c in sorted(cands, key=lambda c: (-c["score"], -c["area"])):
        if all(_iou(c["box"], k["box"]) < 0.4 and _inside(c["box"], k["box"]) < 0.7
               and _inside(k["box"], c["box"]) < 0.7 for k in keep):
            keep.append(c)
    return [_make("bubble", c["poly"], (), None, "classic") for c in keep]


# ----------------------------------------------------------------- detection entry
def order_bubbles(bubbles, h, rtl=True):
    band = h * 0.12  # rough reading order: top to bottom, then right to left
    bubbles.sort(key=lambda b: (round(b["bbox"][1] / band),
                                -(b["bbox"][0] + b["bbox"][2] / 2) * (1 if rtl else -1)))
    for k, b in enumerate(bubbles, 1):
        b["id"] = k
    return bubbles


def detect(img_bgr, rtl=True, detector="auto", conf=0.35, device="auto"):
    """Return a list of bubble dicts: id, kind (bubble/free), bbox, contour, text_boxes, jp, en."""
    h = img_bgr.shape[0]
    found = []
    ai = None
    if detector in ("auto", "ai", "both"):
        ai = get_ai(device, required=(detector == "ai"))
    if ai is not None:
        found = detect_ai(img_bgr, ai, conf)
    if ai is None or detector == "both":
        extra = detect_classic(img_bgr)
        boxes = [[b["bbox"][0], b["bbox"][1], b["bbox"][0] + b["bbox"][2], b["bbox"][1] + b["bbox"][3]]
                 for b in found]
        for e in extra:
            eb = [e["bbox"][0], e["bbox"][1], e["bbox"][0] + e["bbox"][2], e["bbox"][1] + e["bbox"][3]]
            if all(_iou(eb, b) < 0.3 and _inside(eb, b) < 0.5 and _inside(b, eb) < 0.5 for b in boxes):
                found.append(e)
    return order_bubbles(found, h, rtl)


def bubble_at(img_bgr, x, y):
    """Bubble under a clicked point (to add one the detector missed)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    x, y = int(min(max(x, 0), W - 1)), int(min(max(y, 0), H - 1))
    paper = _paper(gray)
    for k in (0, 1, 2, 3, 5):
        for t in (paper - 40, paper - 20):
            white = (gray >= max(150, t)).astype(np.uint8)
            w2 = cv2.erode(white, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)) if k else white
            r = 15 + k  # clicked on a letter: use the nearest white pixel
            y0, x0 = max(y - r, 0), max(x - r, 0)
            win = w2[y0:y + r + 1, x0:x + r + 1]
            ys, xs = np.nonzero(win)
            if not len(ys):
                continue
            j = np.argmin((ys + y0 - y) ** 2 + (xs + x0 - x) ** 2)
            sy, sx = ys[j] + y0, xs[j] + x0
            _, lab, st, _ = cv2.connectedComponentsWithStats(w2, connectivity=4)
            i = lab[sy, sx]
            bx, by, bw, bh, a = st[i]
            if bw * bh > 0.25 * H * W or bx <= 1 or by <= 1 or bx + bw >= W - 1 or by + bh >= H - 1:
                continue  # leaked into the background: seal harder
            comp = (lab[by:by + bh, bx:bx + bw] == i).astype(np.uint8)
            if k:
                comp = cv2.copyMakeBorder(comp, k, k, k, k, cv2.BORDER_CONSTANT, value=0)
                se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)
                comp = cv2.dilate(comp, se)
                bx, by = bx - k, by - k
            poly, filled = _contour_of(comp, bx, by)
            if poly is not None and filled.sum() >= 300:
                return _make("bubble", poly, (), None, "manual")
    return None


# ----------------------------------------------------------------- OCR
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
                raise RuntimeError("manga-ocr is not installed. Run:  python -m pip install manga-ocr")
            t = time.time()
            print("Loading the Japanese reading model (slow the first time)...")
            _MOCR = MangaOcr()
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


def ocr_bubbles(img_bgr, bubbles, progress=None):
    """Read the Japanese in each bubble with manga-ocr and store it in b['jp']."""
    if not bubbles:
        return
    if progress:
        progress(0.05, desc=f"Reading {len(bubbles)} bubbles...")
    get_ocr()
    crops = list(POOL.map(lambda b: _ocr_crop(img_bgr, b), bubbles))
    for b, t in zip(bubbles, ocr_many(crops)):
        b["jp"] = t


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


KIND_COLOR = {"bubble": (0, 160, 0), "free": (0, 140, 255), "manual": (255, 90, 0)}


def preview(img_bgr, bubbles):
    out = img_bgr.copy()
    s = max(0.6, img_bgr.shape[0] / 1100)
    th = max(2, int(round(2 * s)))
    for b in bubbles:
        col = KIND_COLOR["manual"] if b.get("source") == "manual" else KIND_COLOR.get(b.get("kind"), (0, 160, 0))
        cv2.polylines(out, [np.array(b["contour"], np.int32)], True, col, th)
        x, y, w, h = b["bbox"]
        label = str(b["id"])
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, th + 1)
        org = (x + w // 2 - tw // 2, y + h // 2 + tht // 2)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, (255, 255, 255), th + 4)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, (0, 0, 255), th + 1)
    return out


# ----------------------------------------------------------------- typesetting
def row_runs(inner):
    """For each row, left/right ends of its longest free run (-1 if the row is empty)."""
    H = inner.shape[0]
    L = np.full(H, -1)
    R = np.full(H, -1)
    for y in range(H):
        row = inner[y].astype(np.int8)
        if not row.any():
            continue
        d = np.diff(np.concatenate(([0], row, [0])))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
        k = np.argmax(ends - starts)
        L[y], R[y] = starts[k], ends[k]
    return L, R


def wrap(words, font, widths, ws=None, sp=None):
    """Greedy line breaking. ws/sp: pre-measured word and space widths (much faster)."""
    if ws is None:
        ws = [font.getlength(w) for w in words]
        sp = font.getlength(" ")
    lines, i = [], 0
    for wd in widths:
        if i >= len(words):
            break
        j, cur = i, -sp
        while j < len(words) and cur + sp + ws[j] <= wd:
            cur += sp + ws[j]
            j += 1
        if j == i:
            return None
        lines.append((" ".join(words[i:j]), cur))
        i = j
    return lines if i >= len(words) else None


def _try_size(mode, size, words, font_path, Lp, Rp, cy_c, cx_c, ymin, ymax):
    """Line layout at one font size, or None if it does not fit.

    mode "strict": every line is centred on ONE vertical axis and its width is symmetric
                   about that axis, so the text forms a tidy oval like a professionally
                   typeset page.
    mode "spine":  line centres follow a straight leaning line through the bubble, so tall or
                   lopsided bubbles are filled neatly instead of zig-zagging.
    """
    win = np.lib.stride_tricks.sliding_window_view
    font = get_font(font_path, size)
    ws = [font.getlength(w) for w in words]  # measure each word once per size
    sp = font.getlength(" ")
    total = sum(ws) + sp * (len(ws) - 1)
    lh = int(size * 1.08)
    span = ymax - ymin + 1
    if lh > span or lh + 1 > len(Lp):
        return None
    Lm = win(Lp, lh + 1).max(axis=1)  # free slice of the shape for a line starting at row y
    Rm = win(Rp, lh + 1).min(axis=1)
    tops_all = np.arange(ymin, ymax + 1, 2)
    for n in range(1, 16):
        if n * lh > span:
            break
        tops = tops_all[tops_all <= ymax - n * lh + 1]
        tops = tops[tops + (n - 1) * lh < len(Lm)]
        if not len(tops):
            continue
        tops = tops[np.argsort(np.abs(tops + n * lh / 2 - cy_c), kind="stable")]  # most central first
        Y = tops[:, None] + np.arange(n) * lh  # every candidate placement at once (vectorised)
        Lt, Rt = Lm[Y].astype(float), Rm[Y].astype(float)
        mids = (Lt + Rt) / 2
        if mode == "strict":
            options = [np.repeat(np.median(mids, axis=1, keepdims=True), n, axis=1),
                       np.full(mids.shape, cx_c)]
        elif n > 1:  # least-squares straight line through the line midpoints
            d = np.arange(n) * lh - (n - 1) * lh / 2
            slope = ((mids - mids.mean(1, keepdims=True)) * d).sum(1, keepdims=True) / (d * d).sum()
            options = [mids.mean(1, keepdims=True) + slope * d]
        else:
            options = [mids]
        cand = []
        for C in options:
            W = 2 * np.minimum(C - Lt, Rt - C)
            ok = (W.min(1) > size) & (W.sum(1) - n * size * 0.15 >= total)  # could hold all words
            cand += [(r, C[r], W[r]) for r in np.flatnonzero(ok)]
        cand.sort(key=lambda c: c[0])
        for r, centers, widths in cand:
            best = None
            for shrink in (1.0, 0.93, 0.86, 0.79, 0.72):  # even out a short last line
                lines = wrap(words, font, [wd * shrink - size * 0.15 for wd in widths], ws, sp)
                if not lines or len(lines) != n:
                    continue
                lens = [ln[1] for ln in lines]
                score = lens[-1] / max(lens) if n > 1 else 1.0
                if best is None or score > best[0] + 0.05:
                    best = (score, [ln[0] for ln in lines])
                if score >= 0.5:
                    break
            if best:
                return {"size": size, "lines": best[1], "ys": [int(v) for v in Y[r]], "lh": lh,
                        "centers": [float(c) for c in centers]}
    return None


def _search(mode, words, font_path, Lp, Rp, cy_c, cx_c, ymin, ymax, max_size):
    """Biggest size that fits: coarse steps down, then refine 1px at a time (much faster than 1px steps)."""
    args = (words, font_path, Lp, Rp, cy_c, cx_c, ymin, ymax)
    step = max(1, max_size // 12)
    size, last_fail, res = max_size, None, None
    while size >= 8:
        res = _try_size(mode, size, *args)
        if res:
            break
        last_fail, size = size, size - step
    if res is None:
        return _try_size(mode, 8, *args) if size != 8 else None
    if last_fail:
        for s in range(last_fail - 1, size, -1):
            r = _try_size(mode, s, *args)
            if r:
                return r
    return res


def layout(bubble, text, font_path, upper=True):
    """Fit `text` into the bubble, centred and shaped like the bubble. Pure computation (thread-safe)."""
    x, y, w, h = bubble["bbox"]
    pad = 6
    ox, oy = x - pad, y - pad
    local = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    cv2.fillPoly(local, [np.array(bubble["contour"], np.int32) - [ox, oy]], 1)
    free = bubble.get("kind") == "free"
    margin = max(2, int(0.03 * min(w, h))) if free else max(5, int(0.07 * min(w, h)))
    inner = cv2.erode(local, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    if not inner.any():
        inner = local
    L, R = row_runs(inner)
    rows = np.flatnonzero(L >= 0)
    ymin, ymax = int(rows.min()), int(rows.max())
    cy_c = float(np.nonzero(inner)[0].mean())
    cx_c = float(np.nonzero(inner)[1].mean())
    if upper:
        text = text.upper()
    words = text.split()
    max_size = max(9, int(min(w, h) * 0.5))
    Lp = np.where(L >= 0, L, 10 ** 6)
    Rp = np.where(R >= 0, R, -10 ** 6)
    args = (words, font_path, Lp, Rp, cy_c, cx_c, ymin, ymax, max_size)
    strict = _search("strict", *args)
    spine = None
    if strict is None or strict["size"] < 0.8 * max_size:
        spine = _search("spine", *args)
    res = strict  # keep the tidy centred layout unless following the shape gives clearly bigger text
    if spine and (strict is None or spine["size"] > strict["size"] * 1.25):
        res = spine
    return {"res": res, "ox": ox, "oy": oy, "cx": cx_c, "cy": cy_c, "text": text, "free": free}


def draw_layout(draw, lay, font_path):
    stroke = {}
    res = lay["res"]
    if res is None:
        font = get_font(font_path, 8)  # nothing fit: tiny text, caller warns
        draw.text((lay["cx"] + lay["ox"], lay["cy"] + lay["oy"]), lay["text"], font=font,
                  fill=(0, 0, 0), anchor="mm")
        return False
    if lay["free"]:  # text over artwork: white outline keeps it readable
        stroke = {"stroke_width": max(2, res["size"] // 7), "stroke_fill": (255, 255, 255)}
    font = get_font(font_path, res["size"])
    for t, c, line in zip(res["ys"], res["centers"], res["lines"]):
        draw.text((c + lay["ox"], t + res["lh"] / 2 + lay["oy"]), line, font=font,
                  fill=(0, 0, 0), anchor="mm", **stroke)
    return True


def typeset(pil, bubble, text, font_path, upper=True):
    """Fit and draw `text` into one bubble. Returns True if it fit."""
    return draw_layout(ImageDraw.Draw(pil), layout(bubble, text, font_path, upper), font_path)


# ----------------------------------------------------------------- cleaning
def _roi(img, bubble, pad):
    H, W = img.shape[:2]
    x, y, w, h = bubble["bbox"]
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, W), min(y + h + pad, H)
    poly = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(poly, [np.array(bubble["contour"], np.int32) - [x0, y0]], 1)
    return x0, y0, x1, y1, poly


def _text_box_mask(bubble, x0, y0, shape, grow=4):
    m = np.zeros(shape, np.uint8)
    for b in bubble.get("text_boxes") or []:
        cv2.rectangle(m, (int(b[0]) - x0 - grow, int(b[1]) - y0 - grow),
                      (int(b[2]) - x0 + grow, int(b[3]) - y0 + grow), 1, -1)
    return m


def erase_inpaint(img, bubble):
    """Text over artwork / toned bubbles: rebuild the background with OpenCV inpainting."""
    x0, y0, x1, y1, poly = _roi(img, bubble, 8)
    roi = img[y0:y1, x0:x1]
    region = _text_box_mask(bubble, x0, y0, poly.shape, 2) if bubble.get("text_boxes") else poly
    if bubble.get("kind") != "free":
        region &= poly
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    dark = (gray < 120) & (region > 0)
    near = cv2.dilate(dark.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    halo = (gray > 215) & near & (region > 0)  # white outline around sound-effect lettering
    mask = cv2.dilate((dark | halo).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    if mask.any():
        roi[:] = cv2.inpaint(roi, mask, 5, cv2.INPAINT_TELEA)


def erase_text(img, bubble, fill_all=False):
    """Whiten the Japanese text inside a bubble without touching its outline.

    Default: only dark pixels that form text strokes are erased. Dark shapes that
    touch the bubble's edge (outline, panel border) are kept, and nothing within
    ~3px of the edge is ever changed. When the AI gave text boxes, nothing outside
    them is touched. fill_all=True fills the whole bubble instead.
    Free text and non-white bubbles are inpainted instead.
    """
    x0, y0, x1, y1, poly = _roi(img, bubble, 4)
    roi = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    core = cv2.erode(poly, np.ones((7, 7), np.uint8))  # interior, 3px away from the edge
    paper = np.percentile(gray[core > 0], 75) if core.any() else 255
    if bubble.get("kind") == "free" or paper < 200:
        return erase_inpaint(img, bubble)
    if fill_all:
        roi[core > 0] = 255
        return
    edge = (poly > 0) & (cv2.erode(poly, np.ones((3, 3), np.uint8)) == 0)  # 1px outer band
    # solid ink only, so faint anti-aliasing does not glue a letter to the outline
    text = np.zeros(poly.shape, bool)
    keep = np.zeros(poly.shape, bool)
    for level in (150, 200):  # second pass also catches faint furigana / grey letters
        dark = ((gray < level) & (poly > 0)).astype(np.uint8)
        _, lab = cv2.connectedComponents(dark, connectivity=8)
        touching = np.unique(lab[edge & (dark > 0)])
        k = np.isin(lab, touching[touching > 0])  # the outline / panel border itself
        text |= (dark > 0) & ~k
        if level == 150:
            keep = k
    if bubble.get("text_boxes"):
        text &= _text_box_mask(bubble, x0, y0, poly.shape, 6) > 0
    text = cv2.dilate(text.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # anti-alias halo
    safe = cv2.erode(poly, np.ones((3, 3), np.uint8)) > 0
    keep_halo = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    roi[text & safe & ~keep_halo] = 255


SKIP = "-"  # type a single dash as the English to leave that bubble completely untouched


def render(img_bgr, bubbles, font_path=None, upper=True, fill_all=False):
    """Erase + typeset bubbles. Returns an RGB PIL image.

    English text given   -> old text erased, English typeset.
    English left empty   -> untouched, unless fill_all is on: then the bubble is cleared.
    English is "-"       -> always untouched.
    """
    font_path = find_font(font_path)
    out = img_bgr.copy()
    text_of = {b["id"]: (b.get("en") or "").strip() for b in bubbles}
    to_erase = [b for b in bubbles if text_of[b["id"]] != SKIP and (text_of[b["id"]] or fill_all)]
    to_write = [b for b in bubbles if text_of[b["id"]] not in ("", SKIP)]
    # layouts are independent: compute them on all CPU cores while the erasing runs
    lay_jobs = [POOL.submit(layout, b, text_of[b["id"]], font_path, upper) for b in to_write]
    for b in to_erase:  # 1) erase the old text, leave the outlines alone
        erase_text(out, b, fill_all)
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for b, job in zip(to_write, lay_jobs):  # 2) typeset the translation
        if not draw_layout(draw, job.result(), font_path):
            print(f"warning: text did not fit in bubble {b['id']}; shorten it", file=sys.stderr)
    return pil


# ----------------------------------------------------------------- web UI
DETECTORS = {"Auto (AI if available)": "auto", "AI model": "ai", "Classic": "classic",
             "AI + classic (catch everything)": "both"}


def launch_ui(share=False):
    import gradio as gr

    def table_rows(bubbles, old_rows=None):
        en = {}
        for r in old_rows or []:
            try:
                en[int(float(r[0]))] = r[3] or ""
            except (ValueError, TypeError, IndexError):
                pass
        return [[b["id"], b.get("kind", "bubble"), b.get("jp", ""), en.get(b["id"], "")] for b in bubbles]

    def do_detect(img, det_name, conf):
        if img is None:
            raise gr.Error("Upload a page first.")
        t = time.time()
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        try:
            bubbles = detect(bgr, detector=DETECTORS[det_name], conf=conf)
        except RuntimeError as e:
            raise gr.Error(str(e))
        print(f"Found {len(bubbles)} bubbles in {time.time() - t:.2f}s")
        prev = cv2.cvtColor(preview(bgr, bubbles), cv2.COLOR_BGR2RGB)
        return prev, table_rows(bubbles), bubbles, ""

    def do_ocr(img, use_ocr, bubbles, rows, progress=gr.Progress()):
        skip = getattr(gr, "skip", gr.update)
        if not use_ocr or not bubbles:
            return skip(), skip(), skip()
        t = time.time()
        try:
            progress(0, desc="Loading the Japanese reading model (only slow the first time)...")
            ocr_bubbles(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), bubbles, progress)
        except RuntimeError as e:
            raise gr.Error(str(e))
        print(f"Read {len(bubbles)} bubbles in {time.time() - t:.1f}s")
        return table_rows(bubbles, rows), bubbles, jp_lines(bubbles)

    def do_add(img, bubbles, rows, use_ocr, evt: gr.SelectData):
        if img is None:
            raise gr.Error("Upload a page first.")
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        x, y = evt.index[0], evt.index[1]
        b = bubble_at(bgr, x, y)
        if b is None:
            raise gr.Error("No closed white bubble there. Click inside the bubble's white area.")
        bubbles = list(bubbles or [])
        b["id"] = max([c["id"] for c in bubbles], default=0) + 1
        if use_ocr and ocr_available():
            try:
                ocr_bubbles(bgr, [b])
            except RuntimeError:
                pass
        bubbles.append(b)
        prev = cv2.cvtColor(preview(bgr, bubbles), cv2.COLOR_BGR2RGB)
        return prev, table_rows(bubbles, rows), bubbles, jp_lines(bubbles)

    def do_remove(img, ids_text, bubbles, rows):
        if img is None or not bubbles:
            raise gr.Error("Detect bubbles first.")
        ids = {int(t) for t in ids_text.replace(",", " ").split() if t.strip().isdigit()}
        bubbles = [b for b in bubbles if b["id"] not in ids]
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        prev = cv2.cvtColor(preview(bgr, bubbles), cv2.COLOR_BGR2RGB)
        return prev, table_rows(bubbles, rows), bubbles, jp_lines(bubbles), ""

    def do_render(img, rows, bubbles, upper, font_file, fill_all):
        if img is None or not bubbles:
            raise gr.Error("Upload a page and press 'Detect bubbles' first.")
        en = {}
        for r in rows or []:
            try:
                en[int(float(r[0]))] = str(r[3] or "")
            except (ValueError, TypeError, IndexError):
                pass
        for b in bubbles:
            b["en"] = en.get(b["id"], "")
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        t = time.time()
        out = render(bgr, bubbles, font_file, upper, fill_all)
        print(f"Rendered in {time.time() - t:.2f}s")
        return out

    def copy_box(label):
        try:
            return gr.Textbox(label=label, lines=6, buttons=["copy"], interactive=False)
        except TypeError:  # older gradio versions
            return gr.Textbox(label=label, lines=6, show_copy_button=True, interactive=False)

    with gr.Blocks(title="mangatool") as demo:
        gr.Markdown("**1** upload a page → **2** detect bubbles → **3** fix: click a missed bubble to add it, "
                    "type numbers to remove wrong ones → **4** type English → **5** render.")
        gr.Markdown("```\n" + hardware_report() + "\n```")
        with gr.Row():
            page = gr.Image(label="Page", type="numpy")
            prev = gr.Image(label="Detected bubbles - click inside a missed bubble to add it", interactive=False)
        with gr.Row():
            det = gr.Dropdown(list(DETECTORS), value="Auto (AI if available)", label="Detector")
            conf = gr.Slider(0.1, 0.9, value=0.35, step=0.05,
                             label="AI confidence (lower = finds more, higher = fewer mistakes)")
            ocr = gr.Checkbox(value=ocr_available(),
                              label="Read the Japanese (needs: python -m pip install manga-ocr)")
        detect_btn = gr.Button("1. Detect bubbles")
        with gr.Row():
            remove_ids = gr.Textbox(label="Wrong detections: bubble numbers to remove (e.g. 2, 7)", scale=4)
            remove_btn = gr.Button("Remove", scale=1)
        table = gr.Dataframe(headers=["bubble", "type", "japanese", "english"], type="array",
                             datatype=["number", "str", "str", "str"], interactive=True,
                             label="Type your translation in the english column (empty = untouched, - = never touch)")
        jp_box = copy_box("Japanese text - copy it from here")
        with gr.Row():
            upper = gr.Checkbox(value=True, label="UPPERCASE")
            fill = gr.Checkbox(value=False, label="Erase whole bubble (also clears bubbles whose English is empty; type - to skip a bubble)")
            font = gr.File(label="Font (.ttf/.otf, optional)", type="filepath")
        render_btn = gr.Button("2. Render page", variant="primary")
        result = gr.Image(label="Output", interactive=False)
        with gr.Accordion("Read any text: floating text, sound effects, anything outside a bubble", open=False):
            gr.Markdown("Snip just the text (Windows: **Win + Shift + S**), click the box below and press "
                        "**Ctrl + V** to paste it, or upload a crop. One piece of text per crop reads best.")
            crop = gr.Image(label="Cropped text", type="numpy", sources=["upload", "clipboard"])
            read_btn = gr.Button("Read this text")
            read_out = copy_box("Japanese - several attempts, the right one may be any of them")

        def do_read(img):
            if img is None:
                raise gr.Error("Paste or upload a crop first.")
            try:
                return read_any(Image.fromarray(img))
            except RuntimeError as e:
                raise gr.Error(str(e))

        read_btn.click(do_read, [crop], read_out)
        state = gr.State([])
        detect_btn.click(do_detect, [page, det, conf], [prev, table, state, jp_box]).then(
            do_ocr, [page, ocr, state, table], [table, state, jp_box])
        prev.select(do_add, [page, state, table, ocr], [prev, table, state, jp_box])
        remove_btn.click(do_remove, [page, remove_ids, state, table], [prev, table, state, jp_box, remove_ids])
        render_btn.click(do_render, [page, table, state, upper, font, fill], result)

    # load the models in the background while you pick a page
    threading.Thread(target=lambda: get_ai("auto"), daemon=True).start()
    if ocr_available():
        threading.Thread(target=get_ocr, daemon=True).start()
    demo.launch(share=share)


# ----------------------------------------------------------------- CLI
def _pages(paths):
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT
                          and not q.stem.endswith(("_preview", "_en")))
        else:
            out.append(p)
    return out


def _imread(path):
    data = np.fromfile(str(path), np.uint8)  # works with non-English folder names on Windows
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise SystemExit(f"Cannot read {path}")
    return img


def _imwrite(path, img):
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if ok:
        buf.tofile(str(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect", help="find bubbles in one or more pages / folders")
    d.add_argument("images", nargs="+")
    d.add_argument("--ocr", action="store_true")
    d.add_argument("--ltr", action="store_true", help="left-to-right reading order")
    d.add_argument("--detector", choices=["auto", "ai", "classic", "both"], default="auto")
    d.add_argument("--conf", type=float, default=0.35, help="AI confidence threshold (default 0.35)")
    d.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    r = sub.add_parser("render", help="render image + json, or a whole folder")
    r.add_argument("image")
    r.add_argument("json", nargs="?")
    r.add_argument("--font")
    r.add_argument("--no-upper", action="store_true")
    r.add_argument("--fill", action="store_true", help="erase the whole bubble, also bubbles with empty English")
    r.add_argument("--out")
    rd = sub.add_parser("read", help="read the Japanese in a cropped image")
    rd.add_argument("image")
    u = sub.add_parser("ui")
    u.add_argument("--share", action="store_true", help="also give a public link (e.g. to open on your phone)")
    sub.add_parser("devices", help="show which CPU / GPU will be used")
    a = ap.parse_args()

    if a.cmd == "ui":
        return launch_ui(a.share)
    if a.cmd == "devices":
        print(hardware_report())
        ai = get_ai("auto")
        if ai is not None:
            print("AI detector loaded on:", ai.provider)
        return
    if a.cmd == "read":
        try:
            print(read_any(Image.open(a.image)))
        except RuntimeError as e:
            raise SystemExit(str(e))
        return
    if a.cmd == "detect":
        pages = _pages(a.images)
        if not pages:
            raise SystemExit("No images found.")
        if a.detector in ("auto", "ai", "both"):
            try:
                get_ai(a.device, required=(a.detector == "ai"))  # load once, before the page threads start
            except RuntimeError as e:
                raise SystemExit(str(e))
        t0 = time.time()

        def one(p):
            img = _imread(p)
            return p, img, detect(img, rtl=not a.ltr, detector=a.detector, conf=a.conf, device=a.device)

        # several pages at once: decoding, shape tracing and the classic search keep every core busy
        with ThreadPoolExecutor(max_workers=max(1, min(4, CPU_THREADS // 2))) as ex:
            for p, img, bubbles in ex.map(one, pages):
                if a.ocr:
                    try:
                        ocr_bubbles(img, bubbles)
                    except RuntimeError as e:
                        raise SystemExit(str(e))
                stem = p.with_suffix("")
                Path(f"{stem}.json").write_text(json.dumps({"bubbles": bubbles}, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
                _imwrite(f"{stem}_preview.png", preview(img, bubbles))
                print(f"{p.name}: {len(bubbles)} bubbles -> {stem.name}.json, {stem.name}_preview.png")
                if a.ocr:
                    print(jp_lines(bubbles))
        print(f"done: {len(pages)} page(s) in {time.time() - t0:.1f}s")
        return
    # render
    if Path(a.image).is_dir():
        jobs = [(p, p.with_suffix(".json")) for p in _pages([a.image]) if p.with_suffix(".json").exists()]
        if not jobs:
            raise SystemExit("No page in that folder has a .json next to it. Run detect first.")
    else:
        if not a.json:
            raise SystemExit("Give the .json too:  python mangatool.py render page.jpg page.json")
        jobs = [(Path(a.image), Path(a.json))]
    for img_path, js in jobs:
        bubbles = json.loads(js.read_text(encoding="utf-8"))["bubbles"]
        out = a.out if (a.out and len(jobs) == 1) else f"{img_path.with_suffix('')}_en.png"
        render(_imread(img_path), bubbles, a.font, not a.no_upper, a.fill).save(out)
        print("saved", out)


if __name__ == "__main__":
    main()