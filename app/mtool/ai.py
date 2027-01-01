import hashlib
import sys
import threading
import urllib.request
from pathlib import Path
import cv2
import numpy as np
from .config import CPU_THREADS, HERE, POOL
from .geometry import _nms


MODEL_URL = ("https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/"
             "16e8a622f91fabc6b5b65c96d32d1183f8843546/detector.onnx")


MODEL_SHA256 = "065744e91c0594ad8663aa8b870ce3fb27222942eded5a3cc388ce23421bd195"


MODEL_PATH = HERE / "models" / "comic-text-and-bubble-detector.onnx"


CLS_BUBBLE, CLS_TEXT_BUBBLE, CLS_TEXT_FREE = 0, 1, 2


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
