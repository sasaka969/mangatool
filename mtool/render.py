import sys
import cv2
from PIL import Image
from .config import POOL, SKIP
from .typeset import draw_layout, layout
from .clean import erase_text
from .fonts import find_font
from .split import resolve_text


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
