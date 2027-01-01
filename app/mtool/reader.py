"""manga-ocr in its own process: loading PyTorch inside the Qt window can hang it."""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

from .config import HERE

_proc = None
LOG = HERE / "logs" / "reader.log"


def read(image_path, bubbles, any_text=False):
    """Return the bubbles with 'jp' filled. The model stays loaded in the helper for the next call."""
    global _proc
    if _proc is None or _proc.poll() is not None:
        LOG.parent.mkdir(exist_ok=True)
        with open(LOG, "w") as log:
            _proc = subprocess.Popen([sys.executable, "-u", "-m", "mtool.reader"], cwd=HERE,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                                     creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    proc = _proc
    try:
        proc.stdin.write(json.dumps({"image": os.path.abspath(image_path), "bubbles": bubbles, "any": any_text}) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
    except OSError:
        line = ""
    if not line:
        tail = LOG.read_text(errors="replace").strip()[-600:]
        raise RuntimeError(f"The Japanese reader stopped.\n{tail}")
    reply = json.loads(line)
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["text" if any_text else "bubbles"]


def stop():
    if _proc is not None and _proc.poll() is None:
        _proc.kill()


def serve():
    out, sys.stdout = sys.stdout, sys.stderr  # library messages must not mix into the replies
    from .config import CPU_THREADS
    from .ocr import ocr_bubbles, read_any
    from PIL import Image
    try:
        import torch
        torch.set_num_threads(max(1, CPU_THREADS // 2))
    except ImportError:
        pass
    for line in sys.stdin:
        try:
            req = json.loads(line)
            img = cv2.imdecode(np.fromfile(req["image"], np.uint8), cv2.IMREAD_COLOR)
            if req.get("any"):
                reply = {"text": read_any(Image.open(req["image"]))}
            else:
                ocr_bubbles(img, req["bubbles"])
                reply = {"bubbles": req["bubbles"]}
        except Exception as e:
            reply = {"error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()


if __name__ == "__main__":
    serve()
