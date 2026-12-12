"""
MangaTool - detect manga speech bubbles, remove original lettering, read Japanese text,
and typeset your English translation. This project is unfinished and open to contributions.

INSTALL BASE DEPENDENCIES
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt

ONNX RUNTIME (choose ONE)
  python -m pip install onnxruntime          # CPU (Windows, Linux, macOS)
  python -m pip install onnxruntime-gpu      # NVIDIA CUDA (Windows / Linux)
  python -m pip install onnxruntime-directml # Windows DirectML GPU only

OPTIONAL
  python -m pip install -r requirements-ui.txt   # Gradio browser UI
  python -m pip install -r requirements-ocr.txt  # Japanese OCR
  # For NVIDIA OCR acceleration, install a PyTorch CUDA build compatible with your system.

WINDOWS QUICK START (Command Prompt / CMD)
  py -3 -m venv venv
  venv\Scripts\activate
  python -m pip install -r requirements-ui.txt
  python -m pip install onnxruntime-gpu       # NVIDIA; or onnxruntime for CPU
  python mangatool.py ui

LINUX QUICK START (Ubuntu / Debian)
  sudo apt update
  sudo apt install -y python3 python3-venv python3-pip
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -r requirements-ui.txt
  python -m pip install onnxruntime           # CPU; use onnxruntime-gpu for NVIDIA CUDA
  python mangatool.py ui

The shell prompt should show (.venv) after activation. Keep the environment active
while running MangaTool. On Linux, use python3 instead of python if your distribution
does not provide a python alias.

COMMANDS
  python mangatool.py ui [--share]
      Start the Gradio browser interface. --share creates a temporary public link.
  python mangatool.py devices
      Report CPU, ONNX Runtime/GPU provider, OCR and RAM information.
  python mangatool.py detect page.jpg [more.jpg folder/] [options]
      Detect bubbles and write page.json plus page_preview.png beside each page.
      Options: --ocr, --detector auto|ai|classic|both, --conf 0.35,
               --device auto|gpu|cpu, --ltr
  python mangatool.py read crop.png
      Read Japanese text in a cropped image (requires manga-ocr).
  python mangatool.py render page.jpg page.json [options]
      Render translations from the JSON file to page_en.png.
      Options: --font MyFont.ttf, --no-upper, --fill, --out output.png
  python mangatool.py render folder/
      Render every page in a folder that has a matching .json file.

BROWSER UI WORKFLOW
  Upload page -> Detect -> correct detections -> enter English -> Render.
  You can deselect or delete false detections; tap, scribble, or draw an outline
  to add missed bubbles. Split joined bubbles automatically or with a drawn cut.
  Adjust each bubble's text position, size, spacing, rotation, padding, colour,
  outline and fill. Save/load project JSON files. Paste or upload text crops for OCR.

TRANSLATION RULES
  Empty English leaves a bubble untouched. A single "-" protects it from changes.
  For a split bubble, enter the full sentence in the first part and use "|" to set
  the break; leave later parts empty. You can also translate each part separately.

DETECTORS
  ai       ONNX neural detector; can detect text outside bubbles as "free" regions.
  classic  white-region detector; useful as a fallback.
  auto     AI when available, classic otherwise.
  both     AI plus additional detections found by classic.

LIMITATIONS
  White bubbles generally clean best. Inpainting text over artwork or toned regions
  can be rough and should be checked and retouched manually. OCR and automatic
  typesetting can make mistakes; proofread and inspect every rendered page.
  Only use pages you have the right to edit.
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
                        "CPU only - install onnxruntime-gpu for NVIDIA CUDA, or onnxruntime for CPU"))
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
        gpu_order = ["CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"]  # Linux NVIDIA uses CUDAExecutionProvider
        wanted = [] if device == "cpu" else [p for p in gpu_order if p in avail]
        if device == "gpu" and not wanted:
            print("warning: no GPU support in onnxruntime; using the CPU. "
                  "pip install onnxruntime-gpu for NVIDIA CUDA, or onnxruntime for CPU", file=sys.stderr)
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
                msg = ("AI detector needs onnxruntime:  pip install onnxruntime-gpu (NVIDIA CUDA) or onnxruntime (CPU)"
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


# ----------------------------------------------------------------- custom bubbles (draw / tap)
CUSTOM_MODES = ["Auto", "Tap inside a bubble", "Area / outline I drew"]
CUSTOM_TYPES = ["Auto", "Normal bubble", "Over artwork (white outline)"]


def to_bgr(img):
    """Gradio gives RGB / RGBA / grey arrays; the engine wants BGR."""
    img = np.asarray(img)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR)


def strokes_from_editor(value, shape):
    """The pixels the user drew in a gradio ImageEditor, as a 0/1 mask the size of the page."""
    H, W = shape
    if not isinstance(value, dict):
        return None
    mask = np.zeros((H, W), np.uint8)

    def fit(m):
        m = m.astype(np.uint8)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        return m > 0

    for layer in value.get("layers") or []:  # a drawn layer is transparent except where you painted
        a = np.asarray(layer)
        if a.ndim == 3 and a.shape[2] == 4:
            mask[fit(a[:, :, 3] > 20)] = 1
    comp, bg = value.get("composite"), value.get("background")
    if not mask.any() and comp is not None and bg is not None:  # no layers: compare with the page itself
        c, b = np.asarray(comp)[:, :, :3].astype(int), np.asarray(bg)[:, :, :3].astype(int)
        if c.shape == b.shape:
            mask[fit(np.abs(c - b).max(2) > 40)] = 1
    return mask


def _fill_holes(m):
    """Pixels completely enclosed by the strokes in m (the inside of a closed outline)."""
    H, W = m.shape
    pad = cv2.copyMakeBorder((m > 0).astype(np.uint8) * 255, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(pad, np.zeros((H + 4, W + 4), np.uint8), (0, 0), 128)
    return pad[1:-1, 1:-1] == 0


def custom_region(img_bgr, strokes, mode="Auto", ttype="Auto"):
    """Turn what the user drew into a bubble dict.

    Tap / scribble inside a closed white bubble -> that bubble's real outline.
    A closed outline you drew                   -> the area inside it.
    Any other scribble                          -> the joined-up area it covers.
    """
    H, W = img_bgr.shape[:2]
    if strokes is None or not np.any(strokes):
        raise ValueError("Draw on the page first: tap inside a bubble, scribble over its text, "
                         "or draw a closed outline around it.")
    ys, xs = np.nonzero(strokes)
    k = max(5, min(25, int(0.012 * min(H, W))))  # also bridges small gaps in a hand-drawn outline
    x0, y0 = max(int(xs.min()) - k - 4, 0), max(int(ys.min()) - k - 4, 0)
    x1, y1 = min(int(xs.max()) + k + 5, W), min(int(ys.max()) + k + 5, H)
    sub = (strokes[y0:y1, x0:x1] > 0).astype(np.uint8)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    holes = _fill_holes(cv2.morphologyEx(sub, cv2.MORPH_CLOSE, se))
    closed_outline = int(holes.sum()) >= max(300, int(sub.sum()))

    def finish(b):
        if ttype.startswith("Over"):
            b["kind"] = "free"
        elif ttype.startswith("Normal"):
            b["kind"] = "bubble"
        return b

    region = None
    if mode in ("Auto", "Area / outline I drew") and closed_outline:
        region = holes
    elif mode in ("Auto", "Tap inside a bubble"):
        n, lab, st, cen = cv2.connectedComponentsWithStats(sub, connectivity=8)
        pts = [(cen[i][0] + x0, cen[i][1] + y0) for i in range(1, n)]
        sy, sx = np.nonzero(sub)
        pts += [(int(sx[j]) + x0, int(sy[j]) + y0) for j in np.linspace(0, len(sx) - 1, 6).astype(int)]
        for px, py in pts:
            b = bubble_at(img_bgr, px, py)
            if b is not None:
                return finish(b)
        if mode == "Tap inside a bubble":
            raise ValueError("No closed white bubble there. Switch to 'Area / outline I drew' and draw "
                             "around the text instead.")
    if region is None:  # a plain scribble: use the joined-up area it covers
        grown = cv2.dilate(sub, se)
        cnts, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        region = np.zeros_like(sub)
        cv2.drawContours(region, [cv2.convexHull(np.vstack(cnts))], -1, 1, -1)
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = region.astype(np.uint8)
    cnts, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 150:
        raise ValueError("That area is too small. Draw a bigger outline.")
    if area > 0.6 * H * W:
        raise ValueError("That area is too big. Draw around just one bubble or text.")
    poly = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    paper = float(np.percentile(gray[full > 0], 75))
    return finish(_make("bubble" if paper >= 200 else "free", poly, (), None, "manual"))


# ----------------------------------------------------------------- joined bubbles: split + text groups
def _mask_of(b, shape_hw, pad=6):
    """The bubble's outline as a 0/1 mask cropped to its box (plus the crop's page position)."""
    H, W = shape_hw
    x, y, w, h = b["bbox"]
    x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.array(b["contour"], np.int32) - [x0, y0]], 1)
    return m, x0, y0


def neck_cut(b, shape_hw, min_dip=1.3):
    """Two bubbles drawn stuck together pinch in the middle (a 'neck').

    Measures the bubble's width along its long axis (ignoring the thin tail) and, if there is
    a clear waist between two wider lobes, returns a page-size 0/1 line across it. Else None.
    """
    H, W = shape_hw
    m, x0, y0 = _mask_of(b, shape_hw)
    w, h = b["bbox"][2], b["bbox"][3]
    r = max(3, int(0.06 * min(w, h)))  # opening removes the tail so it cannot fake a lobe
    core = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    if core.sum() < 0.5 * m.sum():
        core = m
    ys, xs = np.nonzero(core)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    c = pts.mean(0)
    vals, vecs = np.linalg.eigh(np.cov((pts - c).T))
    u, v = vecs[:, 1], vecs[:, 0]  # long axis, and the direction across it
    t = (pts - c) @ u
    prof = np.bincount(np.round(t - t.min()).astype(int)).astype(float)  # width of each slice
    k = max(3, len(prof) // 30)
    prof = np.convolve(prof, np.ones(k) / k, mode="same")
    n = len(prof)
    lo, hi = int(0.18 * n), int(0.82 * n)  # a neck must have a real lobe on both sides
    if hi - lo < 3:
        return None
    score, i = max((min(prof[:i].max(), prof[i:].max()) / max(prof[i], 1.0), i) for i in range(lo, hi))
    if score < min_dip:
        return None
    centre = c + u * (i + t.min())
    L = float(np.hypot(w, h))
    p1, p2 = centre - v * L, centre + v * L
    cut = np.zeros((H, W), np.uint8)
    cv2.line(cut, (int(p1[0] + x0), int(p1[1] + y0)), (int(p2[0] + x0), int(p2[1] + y0)), 1, 1)
    return cut


def split_bubble(img_bgr, b, cut, next_id, rtl=True):
    """Cut a bubble into its pieces along `cut` (a 0/1 line mask). Returns the new bubble dicts.

    The first piece keeps the original id; the rest get next_id, next_id + 1, ... Pieces are
    in reading order and share a `group`, so English typed for the group can be spread over them.
    """
    H, W = img_bgr.shape[:2]
    m, x0, y0 = _mask_of(b, (H, W))
    cm = (cut[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] > 0).astype(np.uint8)
    total = int(m.sum())
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def pieces(line):
        rest = m & (1 - cv2.dilate(line, se))
        n, lab, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=4)
        comps = [(int(st[i, 4]), i) for i in range(1, n) if st[i, 4] >= max(120, 0.06 * total)]
        return lab, sorted(comps, reverse=True)

    lab, comps = pieces(cm)
    if len(comps) < 2 and int(cm.sum()) >= 2:  # your line stopped short: carry it on as a straight line
        pts = np.column_stack(np.nonzero(cm))[:, ::-1].astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        if max(rw, rh) < 2.2 * max(min(rw, rh), 1) or max(rw, rh) < 0.12 * min(b["bbox"][2], b["bbox"][3]):
            raise ValueError("That is a dot, not a line. Draw a line across the bubble where the two halves meet.")
        vx, vy, cx, cy = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        L = float(np.hypot(*m.shape))
        line = np.zeros_like(m)
        cv2.line(line, (int(cx - vx * L), int(cy - vy * L)), (int(cx + vx * L), int(cy + vy * L)), 1, 1)
        lab, comps = pieces(line)
    if len(comps) < 2:
        raise ValueError("That line doesn't cut the bubble in two. Draw it all the way across the bubble, "
                         "from one side to the other, where the two halves meet.")
    parts = []
    for _, i in comps[:4]:
        piece = cv2.dilate((lab == i).astype(np.uint8), se) & m  # give back the strip the cut took
        poly, filled = _contour_of(piece, x0, y0)
        if poly is not None:
            parts.append((poly, filled))
    # reading order: top to bottom when the pieces are stacked, else right to left (or left to right)
    cen = [np.array(np.nonzero(f)).mean(1) + [y0, x0] for _, f in parts]  # (y, x)
    stacked = np.std([c[0] for c in cen]) >= np.std([c[1] for c in cen])
    order = sorted(range(len(parts)), key=lambda j: cen[j][0] if stacked else (-cen[j][1] if rtl else cen[j][1]))
    group = b.get("group", b["id"])
    out = []
    for n_, j in enumerate(order):
        poly, filled = parts[j]
        nb = _make(b.get("kind", "bubble"), poly, (), b.get("score"), "split")
        # text boxes belong to the piece they sit in; a box straddling the cut is dropped (piece reads by outline)
        for tb in b.get("text_boxes") or []:
            bx0, by0, bx1, by1 = [int(v) for v in tb]
            area = max((bx1 - bx0) * (by1 - by0), 1)
            hits = []
            for k, (_, f) in enumerate(parts):
                sub = f[max(by0 - y0, 0):max(by1 - y0, 0), max(bx0 - x0, 0):max(bx1 - x0, 0)]
                hits.append(float(sub.sum()) / area)
            strong = [k for k, hh in enumerate(hits) if hh > 0.2]
            if strong == [j]:
                nb["text_boxes"].append([bx0, by0, bx1, by1])
        nb["id"] = b["id"] if n_ == 0 else next_id + n_ - 1
        nb["group"] = group
        nb["active"] = b.get("active", True)
        if n_ == 0:
            nb["en"] = b.get("en", "")
        out.append(nb)
    return out


def renumber_groups(bubbles):
    """Keep each group's part numbers 1..n in list order."""
    groups = {}
    for b in bubbles:
        if b.get("group") is not None:
            groups.setdefault(b["group"], []).append(b)
    for members in groups.values():
        for k, b in enumerate(members, 1):
            b["part"], b["parts"] = k, len(members)
        if len(members) == 1:  # a lone piece is just a bubble again
            members[0].pop("group", None)
            members[0].pop("part", None)
            members[0].pop("parts", None)


def resolve_text(bubbles):
    """English for every bubble id. Pieces of a split (joined) bubble share one sentence:

    type the whole sentence in the FIRST piece and leave the others empty -> it is spread over
    the pieces by size, or put  |  between the halves to choose exactly where it breaks.
    Or just type each piece's own English and nothing is moved.
    """
    text_of = {b["id"]: (b.get("en") or "").strip() for b in bubbles}
    groups = {}
    for b in bubbles:
        if b.get("group") is not None:
            groups.setdefault(b["group"], []).append(b)
    for members in groups.values():
        if len(members) < 2:
            continue
        first, rest = members[0], members[1:]
        t = text_of[first["id"]]
        if not t or t == SKIP or any(text_of[m["id"]] for m in rest):
            continue
        n = len(members)
        if "|" in t:
            chunks = [c.strip() for c in t.split("|")]
            if len(chunks) > n:
                chunks = chunks[:n - 1] + [" ".join(chunks[n - 1:])]
        else:
            words = t.split()
            areas = np.array([max(cv2.contourArea(np.array(m["contour"], np.int32)), 1.0) for m in members])
            cum = np.cumsum(areas) / areas.sum()
            cuts = [0] + [int(round(len(words) * c)) for c in cum[:-1]] + [len(words)]
            for k in range(1, n):  # every piece gets at least one word when there are enough words
                cuts[k] = min(max(cuts[k], cuts[k - 1] + (1 if len(words) >= n else 0)), len(words))
            chunks = [" ".join(words[cuts[k]:cuts[k + 1]]) for k in range(n)]
        for m, chunk in zip(members, chunks + [""] * (n - len(chunks))):
            text_of[m["id"]] = chunk
    return text_of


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
        on = b.get("active", True)
        col = KIND_COLOR["manual"] if b.get("source") == "manual" else KIND_COLOR.get(b.get("kind"), (0, 160, 0))
        if not on:
            col = (150, 150, 150)  # deselected: skipped when rendering
        cv2.polylines(out, [np.array(b["contour"], np.int32)], True, col, th if on else max(1, th // 2))
        x, y, w, h = b["bbox"]
        label = str(b["id"])
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, th + 1)
        org = (x + w // 2 - tw // 2, y + h // 2 + tht // 2)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, (255, 255, 255), th + 4)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, (0, 0, 255) if on else (140, 140, 140), th + 1)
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
    adj = dict(bubble.get("adj") or {})
    margin = max(2, int(0.03 * min(w, h))) if free else max(5, int(0.07 * min(w, h)))
    margin += int(float(adj.get("pad", 0)) * min(w, h))  # "extra space around the text" slider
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
    return {"res": res, "ox": ox, "oy": oy, "cx": cx_c, "cy": cy_c, "text": text, "free": free, "adj": adj}


def draw_layout(pil, lay, font_path):
    """Draw a computed layout, applying the bubble's manual adjustments:
    move (dx, dy), size (scale), line spacing, rotation, text colour and outline."""
    adj = lay.get("adj") or {}
    res = lay["res"]
    white = adj.get("color") == "white"
    ink = (255, 255, 255) if white else (0, 0, 0)
    dx, dy = float(adj.get("dx", 0)), float(adj.get("dy", 0))
    draw = ImageDraw.Draw(pil)
    if res is None:
        font = get_font(font_path, 8)  # nothing fit: tiny text, caller warns
        draw.text((lay["cx"] + lay["ox"] + dx, lay["cy"] + lay["oy"] + dy), lay["text"], font=font,
                  fill=ink, anchor="mm")
        return False
    scale, spacing = float(adj.get("scale", 1.0)), float(adj.get("spacing", 1.0))
    angle = float(adj.get("angle", 0.0))
    size = max(6, int(round(res["size"] * scale)))
    font = get_font(font_path, size)
    lh = res["lh"] * scale * spacing
    n = len(res["lines"])
    ymid = (res["ys"][0] + res["ys"][-1] + res["lh"]) / 2  # middle of the text block
    pts = [(c + lay["ox"] + dx, ymid + (i - (n - 1) / 2) * lh + lay["oy"] + dy)
           for i, c in enumerate(res["centers"])]
    outline = adj.get("outline", "auto")
    stroke = {}
    if outline == "on" or (outline == "auto" and lay["free"]):  # text over artwork: outline keeps it readable
        stroke = {"stroke_width": max(2, size // 7), "stroke_fill": (0, 0, 0) if white else (255, 255, 255)}
    if abs(angle) < 0.01:
        for (x, y), line in zip(pts, res["lines"]):
            draw.text((x, y), line, font=font, fill=ink, anchor="mm", **stroke)
        return True
    # rotated: draw on a small transparent layer around the text block, rotate it, paste it back
    wmax = max(font.getlength(ln) for ln in res["lines"]) + 2 * size
    half = int(np.hypot(wmax, n * lh + 2 * size) / 2) + 4
    cx, cy = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
    bx0, by0 = int(cx) - half, int(cy) - half
    layer = Image.new("RGBA", (2 * half, 2 * half), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    for (x, y), line in zip(pts, res["lines"]):
        ld.text((x - bx0, y - by0), line, font=font, fill=ink, anchor="mm", **stroke)
    layer = layer.rotate(angle, resample=Image.BICUBIC, center=(cx - bx0, cy - by0))
    pil.paste(layer, (bx0, by0), layer)
    return True


def typeset(pil, bubble, text, font_path, upper=True):
    """Fit and draw `text` into one bubble. Returns True if it fit."""
    return draw_layout(pil, layout(bubble, text, font_path, upper), font_path)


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
    Deselected bubbles (active = false) are never touched.
    A bubble's "adj" settings (move, size, spacing, rotation, colour, erase-whole) are applied.
    """
    font_path = find_font(font_path)
    out = img_bgr.copy()
    bubbles = [b for b in bubbles if b.get("active", True)]
    text_of = resolve_text(bubbles)
    to_erase = [b for b in bubbles if text_of[b["id"]] != SKIP and (text_of[b["id"]] or fill_all)]
    to_write = [b for b in bubbles if text_of[b["id"]] not in ("", SKIP)]
    # layouts are independent: compute them on all CPU cores while the erasing runs
    lay_jobs = [POOL.submit(layout, b, text_of[b["id"]], font_path, upper) for b in to_write]
    for b in to_erase:  # 1) erase the old text, leave the outlines alone
        erase_text(out, b, fill_all or bool((b.get("adj") or {}).get("fill")))
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    for b, job in zip(to_write, lay_jobs):  # 2) typeset the translation
        if not draw_layout(pil, job.result(), font_path):
            print(f"warning: text did not fit in bubble {b['id']}; shorten it", file=sys.stderr)
    return pil


# ----------------------------------------------------------------- web UI
DETECTORS = {"Auto (AI if available)": "auto", "AI model": "ai", "Classic": "classic",
             "AI + classic (catch everything)": "both"}


ADJ_DEFAULT = {"dx": 0, "dy": 0, "scale": 1.0, "spacing": 1.0, "angle": 0, "pad": 0.0,
               "color": "black", "outline": "auto", "fill": False}
OUT_DIR = HERE / "output"


def launch_ui(share=False):
    import gradio as gr
    skip = getattr(gr, "skip", gr.update)

    def table_rows(bubbles, old_rows=None):
        en = {}
        for r in old_rows or []:
            try:
                en[int(float(r[0]))] = "" if r[3] is None or r[3] != r[3] else str(r[3])
            except (ValueError, TypeError, IndexError):
                pass
        return [[b["id"], b.get("kind", "bubble")
                 + (f" part {b['part']}/{b['parts']}" if b.get("group") is not None and b.get("parts") else "")
                 + ("" if b.get("active", True) else " (off)"),
                 b.get("jp", ""), en.get(b["id"], b.get("en", ""))] for b in bubbles]

    def show(bgr, bubbles):
        return cv2.cvtColor(preview(bgr, bubbles), cv2.COLOR_BGR2RGB)

    def pickers(bubbles, keep=None):
        """Refresh the 'bubbles in use' checkboxes and the 'adjust' dropdown."""
        ids = [str(b["id"]) for b in bubbles]
        on = [str(b["id"]) for b in bubbles if b.get("active", True)]
        pick = keep if keep in ids else (ids[0] if ids else None)
        return (gr.CheckboxGroup(choices=ids, value=on), gr.Dropdown(choices=ids, value=pick),
                gr.Dropdown(choices=ids, value=pick))

    def find(bubbles, pick):
        return next((b for b in bubbles or [] if str(b["id"]) == str(pick)), None)

    # ---------------- detect / read ----------------
    def do_detect(img, det_name, conf):
        if img is None:
            raise gr.Error("Upload a page first.")
        t = time.time()
        bgr = to_bgr(img)
        try:
            bubbles = detect(bgr, detector=DETECTORS[det_name], conf=conf)
        except RuntimeError as e:
            raise gr.Error(str(e))
        print(f"Found {len(bubbles)} bubbles in {time.time() - t:.2f}s")
        return (show(bgr, bubbles), table_rows(bubbles), bubbles, "", *pickers(bubbles))

    def do_ocr(img, use_ocr, bubbles, rows, progress=gr.Progress()):
        if not use_ocr or not bubbles:
            return skip(), skip(), skip()
        t = time.time()
        try:
            progress(0, desc="Loading the Japanese reading model (only slow the first time)...")
            ocr_bubbles(to_bgr(img), bubbles, progress)
        except RuntimeError as e:
            raise gr.Error(str(e))
        print(f"Read {len(bubbles)} bubbles in {time.time() - t:.1f}s")
        return table_rows(bubbles, rows), bubbles, jp_lines(bubbles)

    # ---------------- add / remove / deselect ----------------
    def add_bubble(bgr, b, bubbles, rows, use_ocr):
        bubbles = list(bubbles or [])
        b["id"] = max([c["id"] for c in bubbles], default=0) + 1
        if use_ocr and ocr_available():
            try:
                ocr_bubbles(bgr, [b])
            except RuntimeError:
                pass
        bubbles.append(b)
        return (show(bgr, bubbles), table_rows(bubbles, rows), bubbles, jp_lines(bubbles),
                *pickers(bubbles, str(b["id"])))

    def do_add_click(img, bubbles, rows, use_ocr, evt: gr.SelectData):
        if img is None:
            raise gr.Error("Upload a page first.")
        bgr = to_bgr(img)
        b = bubble_at(bgr, evt.index[0], evt.index[1])
        if b is None:
            raise gr.Error("No closed white bubble there. Use the drawing box below to draw around it instead.")
        return add_bubble(bgr, b, bubbles, rows, use_ocr)

    def do_add_drawn(img, drawn, mode, ttype, bubbles, rows, use_ocr):
        if img is None:
            raise gr.Error("Upload a page first.")
        bgr = to_bgr(img)
        try:
            b = custom_region(bgr, strokes_from_editor(drawn, bgr.shape[:2]), mode, ttype)
        except ValueError as e:
            raise gr.Error(str(e))
        return (*add_bubble(bgr, b, bubbles, rows, use_ocr), img)  # last item: clear the drawing

    def do_remove(img, ids_text, bubbles, rows):
        if img is None or not bubbles:
            raise gr.Error("Detect bubbles first.")
        ids = {int(t) for t in ids_text.replace(",", " ").split() if t.strip().isdigit()}
        bubbles = [b for b in bubbles if b["id"] not in ids]
        renumber_groups(bubbles)
        return (show(to_bgr(img), bubbles), table_rows(bubbles, rows), bubbles, jp_lines(bubbles), "",
                *pickers(bubbles))

    def do_set_active(img, ids, bubbles, rows):
        if img is None or not bubbles:
            return skip(), skip(), skip()
        on = set(ids or [])
        for b in bubbles:
            b["active"] = str(b["id"]) in on
        return show(to_bgr(img), bubbles), table_rows(bubbles, rows), bubbles

    def do_all(img, bubbles, rows, value):
        if img is None or not bubbles:
            return skip(), skip(), skip(), skip()
        for b in bubbles:
            b["active"] = value
        return (show(to_bgr(img), bubbles), table_rows(bubbles, rows), bubbles,
                gr.CheckboxGroup(value=[str(b["id"]) for b in bubbles if value]))

    # ---------------- split a joined bubble ----------------
    def do_split(img, drawn, pick, bubbles, rows, use_ocr, auto):
        if img is None or not bubbles:
            raise gr.Error("Detect bubbles first.")
        b = find(bubbles, pick)
        if b is None:
            raise gr.Error("Pick the bubble to split.")
        bgr = to_bgr(img)
        try:
            if auto:
                cut = neck_cut(b, bgr.shape[:2])
                if cut is None:
                    raise ValueError("I couldn't find where these bubbles join. Draw a line across the bubble "
                                     "where it should be cut (in the drawing box), then press "
                                     "'Split along my line'.")
            else:
                cut = strokes_from_editor(drawn, bgr.shape[:2])
                if cut is None or not cut.any():
                    raise ValueError("Draw a line across the bubble first (in the drawing box), "
                                     "from one side of the bubble to the other.")
            parts = split_bubble(bgr, b, cut, max(c["id"] for c in bubbles) + 1)
        except ValueError as e:
            raise gr.Error(str(e))
        if use_ocr and ocr_available():  # each half is read on its own
            try:
                ocr_bubbles(bgr, parts)
            except RuntimeError:
                pass
        i = bubbles.index(b)
        bubbles = bubbles[:i] + parts + bubbles[i + 1:]
        renumber_groups(bubbles)
        return (show(bgr, bubbles), table_rows(bubbles, rows), bubbles, jp_lines(bubbles),
                *pickers(bubbles, str(parts[0]["id"])), img)

    # ---------------- render ----------------
    def do_render(img, rows, bubbles, upper, font_file, fill_all):
        if img is None or not bubbles:
            raise gr.Error("Upload a page and press 'Detect bubbles' first.")
        en = {}
        for r in rows or []:
            try:
                en[int(float(r[0]))] = "" if r[3] is None or r[3] != r[3] else str(r[3])
            except (ValueError, TypeError, IndexError):
                pass
        for b in bubbles:
            b["en"] = en.get(b["id"], "")
        t = time.time()
        out = render(to_bgr(img), bubbles, font_file, upper, fill_all)
        OUT_DIR.mkdir(exist_ok=True)
        dest = OUT_DIR / f"page_{time.strftime('%Y%m%d_%H%M%S')}.png"
        out.save(dest)
        print(f"Rendered in {time.time() - t:.2f}s, saved {dest}")
        return out

    # ---------------- adjust text placement ----------------
    def load_adj(pick, bubbles):
        a = {**ADJ_DEFAULT, **((find(bubbles, pick) or {}).get("adj") or {})}
        return (a["dx"], a["dy"], round(a["scale"] * 100), round(a["spacing"] * 100), a["angle"],
                round(a["pad"] * 100), a["color"], a["outline"], bool(a["fill"]))

    def do_adjust(pick, dx, dy, scale, spacing, angle, pad, color, outline, one_fill,
                  bubbles, img, rows, upper, font_file, fill_all):
        b = find(bubbles, pick)
        if b is None:
            raise gr.Error("Detect bubbles first, then pick a bubble to adjust.")
        b["adj"] = {"dx": dx, "dy": dy, "scale": scale / 100, "spacing": spacing / 100, "angle": angle,
                    "pad": pad / 100, "color": color, "outline": outline, "fill": bool(one_fill)}
        return bubbles, do_render(img, rows, bubbles, upper, font_file, fill_all)

    def do_reset_adj(pick, bubbles, img, rows, upper, font_file, fill_all):
        b = find(bubbles, pick)
        if b is None:
            raise gr.Error("Pick a bubble first.")
        b.pop("adj", None)
        return (bubbles, do_render(img, rows, bubbles, upper, font_file, fill_all),
                *load_adj(pick, bubbles))

    # ---------------- projects ----------------
    def do_save(bubbles, rows):
        if not bubbles:
            raise gr.Error("Nothing to save yet.")
        en = {}
        for r in rows or []:
            try:
                en[int(float(r[0]))] = "" if r[3] is None or r[3] != r[3] else str(r[3])
            except (ValueError, TypeError, IndexError):
                pass
        for b in bubbles:
            b["en"] = en.get(b["id"], b.get("en", ""))
        OUT_DIR.mkdir(exist_ok=True)
        dest = OUT_DIR / f"project_{time.strftime('%Y%m%d_%H%M%S')}.json"
        dest.write_text(json.dumps({"bubbles": bubbles}, ensure_ascii=False, indent=1), encoding="utf-8")
        return str(dest)

    def do_load(file, img):
        if not file:
            return skip(), skip(), skip(), skip(), skip(), skip(), skip()
        path = file if isinstance(file, str) else getattr(file, "name", str(file))
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            bubbles = data["bubbles"] if isinstance(data, dict) else data
            for k, b in enumerate(bubbles, 1):
                b.setdefault("id", k)
        except Exception as e:
            raise gr.Error(f"Could not read that project file: {e}")
        prev = show(to_bgr(img), bubbles) if img is not None else skip()
        return (prev, table_rows(bubbles), bubbles, jp_lines(bubbles), *pickers(bubbles))

    def copy_box(label):
        try:
            return gr.Textbox(label=label, lines=6, buttons=["copy"], interactive=False)
        except TypeError:  # older gradio versions
            return gr.Textbox(label=label, lines=6, show_copy_button=True, interactive=False)

    with gr.Blocks(title="mangatool") as demo:
        gr.Markdown("**1** upload a page → **2** detect → **3** fix the boxes (deselect wrong ones, draw missed "
                    "ones) → **4** type English → **5** render → **6** nudge any text that sits wrong.")
        gr.Markdown("```\n" + hardware_report() + "\n```")
        with gr.Row():
            page = gr.Image(label="Page", type="numpy")
            prev = gr.Image(label="Detected bubbles (grey = deselected). You can also click inside a missed bubble.",
                            interactive=False)
        with gr.Row():
            det = gr.Dropdown(list(DETECTORS), value="Auto (AI if available)", label="Detector")
            conf = gr.Slider(0.1, 0.9, value=0.35, step=0.05,
                             label="AI confidence (lower = finds more, higher = fewer mistakes)")
            ocr = gr.Checkbox(value=ocr_available(),
                              label="Read the Japanese (needs: python -m pip install manga-ocr)")
        detect_btn = gr.Button("1. Detect bubbles")

        with gr.Accordion("Fix the boxes: deselect wrong ones, remove, or draw a missed one", open=True):
            active = gr.CheckboxGroup(choices=[], label="Bubbles in use. Untick a number to deselect that "
                                      "detected bubble: it is skipped when rendering and drawn grey.")
            with gr.Row():
                all_btn = gr.Button("Select all")
                none_btn = gr.Button("Select none")
            with gr.Row():
                remove_ids = gr.Textbox(label="Or delete for good: bubble numbers (e.g. 2, 7)", scale=4)
                remove_btn = gr.Button("Delete", scale=1)
            gr.Markdown("**Add a bubble the detector missed.** Paint on the page below with the brush: "
                        "**tap** inside the bubble, **scribble** over its text, or **draw a closed outline** "
                        "around it (a small gap is fine). Then press *Add*. Use the eraser to undo a stroke.")
            editor = gr.ImageEditor(label="Draw here", type="numpy", sources=[], transforms=[],
                                    brush=gr.Brush(default_size=8, colors=["#ff0000"], default_color="#ff0000",
                                                   color_mode="fixed"))
            with gr.Row():
                mode = gr.Dropdown(CUSTOM_MODES, value="Auto", label="What I drew")
                ttype = gr.Dropdown(CUSTOM_TYPES, value="Auto", label="Text type")
                add_btn = gr.Button("Add this bubble", variant="primary")
            gr.Markdown("**Two bubbles stuck together?** Each half needs its own spot for the English. Pick the "
                        "bubble, then press *Auto split* (it finds the pinched neck), or draw a line across it in the "
                        "box above and press *Split along my line*. Each half then gets its own row. Type the English "
                        "for each half, **or** type the whole sentence in the first half with **|** where it should "
                        "break (leave the other half empty), e.g. `Huh? | I don't need it.`")
            with gr.Row():
                split_pick = gr.Dropdown(choices=[], label="Bubble to split")
                auto_split_btn = gr.Button("Auto split")
                line_split_btn = gr.Button("Split along my line")

        table = gr.Dataframe(headers=["bubble", "type", "japanese", "english"], type="array",
                             datatype=["number", "str", "str", "str"], interactive=True,
                             label="Type your translation in the english column (empty = untouched, - = never touch)")
        jp_box = copy_box("Japanese text - copy it from here")
        with gr.Row():
            upper = gr.Checkbox(value=True, label="UPPERCASE")
            fill = gr.Checkbox(value=False, label="Erase whole bubble (also clears bubbles whose English is empty; type - to skip a bubble)")
            font = gr.File(label="Font (.ttf/.otf, optional)", type="filepath")
        render_btn = gr.Button("2. Render page", variant="primary")

        with gr.Accordion("Adjust text placement: pick a bubble, drag a slider, the page re-renders when you let go",
                          open=False):
            adj_pick = gr.Dropdown(choices=[], label="Bubble to adjust")
            with gr.Row():
                dx = gr.Slider(-300, 300, value=0, step=1, label="Move left / right (px)")
                dy = gr.Slider(-300, 300, value=0, step=1, label="Move up / down (px)")
                scale = gr.Slider(40, 200, value=100, step=1, label="Text size (%)")
            with gr.Row():
                spacing = gr.Slider(60, 160, value=100, step=1, label="Line spacing (%)")
                angle = gr.Slider(-45, 45, value=0, step=1, label="Rotate (degrees)")
                pad = gr.Slider(0, 40, value=0, step=1, label="Extra space around the text (%)")
            with gr.Row():
                color = gr.Radio(["black", "white"], value="black", label="Text colour")
                outline = gr.Radio(["auto", "on", "off"], value="auto", label="Text outline")
                one_fill = gr.Checkbox(value=False, label="Erase this whole bubble (if old text is left behind)")
                reset_btn = gr.Button("Reset this bubble")

        result = gr.Image(label="Output (also saved in the output folder)", interactive=False)
        with gr.Row():
            save_btn = gr.Button("Save project (boxes, text, adjustments)")
            saved = gr.File(label="Project file", interactive=False)
            loaded = gr.File(label="Load a project (upload the same page first)", type="filepath")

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
        boxes = [prev, table, state, jp_box, active, adj_pick, split_pick]  # what every add / remove / detect refreshes
        adj_in = [adj_pick, dx, dy, scale, spacing, angle, pad, color, outline, one_fill]
        render_in = [state, page, table, upper, font, fill]
        adj_vals = [dx, dy, scale, spacing, angle, pad, color, outline, one_fill]

        page.change(lambda img: img, page, editor)  # the drawing box shows the page
        detect_btn.click(do_detect, [page, det, conf], boxes).then(
            do_ocr, [page, ocr, state, table], [table, state, jp_box])
        prev.select(do_add_click, [page, state, table, ocr], boxes)
        add_btn.click(do_add_drawn, [page, editor, mode, ttype, state, table, ocr], boxes + [editor])
        remove_btn.click(do_remove, [page, remove_ids, state, table], [prev, table, state, jp_box, remove_ids,
                                                                      active, adj_pick, split_pick])
        split_in = [page, editor, split_pick, state, table, ocr]
        auto_split_btn.click(lambda *a: do_split(*a, True), split_in, boxes + [editor], api_name="auto_split")
        line_split_btn.click(lambda *a: do_split(*a, False), split_in, boxes + [editor], api_name="line_split")
        active.input(do_set_active, [page, active, state, table], [prev, table, state])
        all_btn.click(lambda i, b, r: do_all(i, b, r, True), [page, state, table], [prev, table, state, active])
        none_btn.click(lambda i, b, r: do_all(i, b, r, False), [page, state, table], [prev, table, state, active])
        render_btn.click(do_render, [page, table, state, upper, font, fill], result)
        adj_pick.change(load_adj, [adj_pick, state], adj_vals)
        for sl in (dx, dy, scale, spacing, angle, pad):  # slider: re-render when you let go
            sl.release(do_adjust, adj_in + render_in, [state, result])
        for ctl in (color, outline, one_fill):
            ctl.input(do_adjust, adj_in + render_in, [state, result])
        reset_btn.click(do_reset_adj, [adj_pick, state, page, table, upper, font, fill],
                        [state, result] + adj_vals)
        save_btn.click(do_save, [state, table], saved)
        loaded.upload(do_load, [loaded, page], [prev, table, state, jp_box, active, adj_pick, split_pick])

    # load the models in the background while you pick a page
    threading.Thread(target=lambda: get_ai("auto"), daemon=True).start()
    if ocr_available():
        threading.Thread(target=get_ocr, daemon=True).start()
    OUT_DIR.mkdir(exist_ok=True)
    demo.launch(share=share, allowed_paths=[str(OUT_DIR.resolve())])  # lets the project file be downloaded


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