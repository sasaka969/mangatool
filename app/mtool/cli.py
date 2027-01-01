"""
mangatool - find speech bubbles, erase the old text, typeset your translation.

Just run:  python mangatool.py
The first run offers to set up everything in a private folder (./.venv).
Japanese reader (optional, large):  python mangatool.py setup --ocr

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
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import __version__
from .ai import get_ai
from .config import CPU_THREADS, IMAGE_EXT
from .detect import REGISTRY, detect
from .fonts import find_font
from .hardware import hardware_report
from .inpaint import apply_strokes
from .ocr import jp_lines, ocr_bubbles, read_any
from .preview import preview
from .render import render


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


# ----------------------------------------------------------------- commands
COMMANDS = {}


def command(name, help, *arguments):
    """Add a sub-command: decorate a function that takes the parsed arguments."""
    def wrap(fn):
        COMMANDS[name] = (help, arguments, fn)
        return fn
    return wrap


def arg(*names, **kw):
    return names, kw


@command("app", "desktop app (the default)", arg("paths", nargs="*"))
def cmd_app(a):
    from .app import launch_app
    launch_app(a.paths)


@command("ui", "web UI in your browser (optional)",
         arg("--share", action="store_true", help="also give a public link (e.g. to open on your phone)"))
def cmd_ui(a):
    from .ui import launch_ui  # imported late: gradio is slow to load
    launch_ui(a.share)


@command("devices", "show which CPU / GPU will be used")
def cmd_devices(a):
    print(hardware_report())
    ai = get_ai("auto")
    if ai is not None:
        print("AI detector loaded on:", ai.provider)


@command("read", "read the Japanese in a cropped image", arg("image"))
def cmd_read(a):
    try:
        print(read_any(Image.open(a.image)))
    except RuntimeError as e:
        raise SystemExit(str(e))


@command("detect", "find bubbles in one or more pages / folders",
         arg("images", nargs="+"),
         arg("--ocr", action="store_true"),
         arg("--ltr", action="store_true", help="left-to-right reading order"),
         arg("--detector", choices=list(REGISTRY), default="auto"),
         arg("--conf", type=float, default=0.35, help="AI confidence threshold (default 0.35)"),
         arg("--device", choices=["auto", "gpu", "cpu"], default="auto"))
def cmd_detect(a):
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


def _render_one(job):
    img_path, js, out, font, upper, fill = job
    data = json.loads(js.read_text(encoding="utf-8"))
    render(apply_strokes(_imread(img_path), data.get("erase")), data["bubbles"], font, upper, fill).save(out)
    return out


@command("render", "render image + json, or a whole folder",
         arg("image"), arg("json", nargs="?"), arg("--font"),
         arg("--no-upper", action="store_true"),
         arg("--fill", action="store_true", help="erase the whole bubble, also bubbles with empty English"),
         arg("--out"),
         arg("--jobs", type=int, default=0, help="pages rendered at once (default: automatic)"))
def cmd_render(a):
    if Path(a.image).is_dir():
        pairs = [(p, p.with_suffix(".json")) for p in _pages([a.image]) if p.with_suffix(".json").exists()]
        if not pairs:
            raise SystemExit("No page in that folder has a .json next to it. Run detect first.")
    else:
        if not a.json:
            raise SystemExit("Give the .json too:  python mangatool.py render page.jpg page.json")
        pairs = [(Path(a.image), Path(a.json))]
    font = find_font(a.font)  # once, so that workers never download it at the same time
    jobs = [(p, js, a.out if (a.out and len(pairs) == 1) else f"{p.with_suffix('')}_en.png",
             font, not a.no_upper, a.fill) for p, js in pairs]
    workers = max(1, min(len(jobs), a.jobs or min(8, CPU_THREADS // 2)))
    if workers == 1:
        for job in jobs:
            print("saved", _render_one(job))
    else:  # separate processes: text fitting is pure Python, so threads would take turns
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for out in ex.map(_render_one, jobs):
                print("saved", out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mangatool.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version="mangatool " + __version__)
    sub = ap.add_subparsers(dest="cmd")
    for name, (help_, arguments, fn) in COMMANDS.items():
        p = sub.add_parser(name, help=help_)
        for names, kw in arguments:
            p.add_argument(*names, **kw)
        p.set_defaults(run=fn)
    argv = sys.argv[1:] if argv is None else argv
    a = ap.parse_args(argv or ["app"])
    a.run(a)
