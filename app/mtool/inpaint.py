"""Fill a masked area: with the LaMa model when it is switched on, with OpenCV otherwise."""
import hashlib
import urllib.request
from collections import OrderedDict

import cv2
import numpy as np

from .config import CPU_THREADS, HERE

# LaMa (Apache-2.0), ONNX export by Carve. Pinned revision and checksum.
URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx"
SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"
PATH = HERE / "models" / "lama_fp32.onnx"
_session = None
_cache = OrderedDict()


def active():
    return _session is not None


def load():
    """Switch the model on, downloading it (~208 MB) the first time."""
    global _session
    import onnxruntime as ort
    if not PATH.exists():
        PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp, sha = PATH.with_suffix(".part"), hashlib.sha256()
        with urllib.request.urlopen(URL, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                sha.update(chunk)
        if sha.hexdigest() != SHA256:
            tmp.unlink()
            raise RuntimeError("The LaMa download is corrupted (checksum mismatch). Try again.")
        tmp.replace(PATH)
    so = ort.SessionOptions()
    so.intra_op_num_threads = CPU_THREADS
    _session = ort.InferenceSession(str(PATH), so, providers=["CPUExecutionProvider"])


def unload():
    global _session
    _session = None


def _lama(crop, mask):
    key = hashlib.sha1(str(crop.shape).encode() + crop.tobytes() + mask.tobytes()).digest()
    if key not in _cache:
        h, w = mask.shape
        rgb = cv2.cvtColor(cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        image = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255
        hole = (cv2.resize(mask, (512, 512)) > 0).astype(np.float32)[None, None]
        out = _session.run(None, {"image": image, "mask": hole})[0][0].transpose(1, 2, 0)
        out = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        _cache[key] = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        while len(_cache) > 64:
            _cache.popitem(last=False)
    return _cache[key]


def fill(img, mask):
    """Rebuild, in place, the pixels of `img` where `mask` (same size as the page) is set."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return
    H, W = mask.shape
    side = max(256, 2 * int(max(xs.max() - xs.min(), ys.max() - ys.min())))  # keep some surroundings
    left = max(0, min(int(xs.min() + xs.max()) // 2 - side // 2, W - side))
    top = max(0, min(int(ys.min() + ys.max()) // 2 - side // 2, H - side))
    crop, m = img[top:top + side, left:left + side], mask[top:top + side, left:left + side]
    out = _lama(crop, m) if _session is not None else cv2.inpaint(crop, m, 5, cv2.INPAINT_TELEA)
    crop[m > 0] = out[m > 0]


def apply_strokes(img, strokes):
    """A copy of the page with the cleanup brush strokes erased."""
    out = img.copy()
    for s in strokes or []:
        mask = np.zeros(img.shape[:2], np.uint8)
        pts = np.array(s["points"], np.int32)
        if len(pts) == 1:
            cv2.circle(mask, (int(pts[0][0]), int(pts[0][1])), max(1, s["size"] // 2), 255, -1)
        else:
            cv2.polylines(mask, [pts], False, 255, s["size"])
        fill(out, mask)
    return out
