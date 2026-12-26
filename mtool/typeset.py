from functools import lru_cache
import cv2
import numpy as np
from PIL import Image
from PIL import ImageDraw
from .fonts import get_font


def row_runs(inner):
    """For each row, left/right ends of its longest free run (-1 if the row is empty)."""
    H = inner.shape[0]
    L = np.full(H, -1)
    R = np.full(H, -1)
    d = np.diff(np.pad((inner > 0).astype(np.int8), ((0, 0), (1, 1))), axis=1)
    y, start = np.nonzero(d == 1)
    end = np.nonzero(d == -1)[1] - 1
    order = np.lexsort((start, start - end, y))  # per row: longest run first, then leftmost
    rows, first = np.unique(y[order], return_index=True)
    L[rows], R[rows] = start[order][first], end[order][first]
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


@lru_cache(maxsize=50_000)
def _width(font_path, size, word):
    return get_font(font_path, size).getlength(word)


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
    ws = [_width(font_path, size, w) for w in words]  # measured once, then remembered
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


@lru_cache(maxsize=2048)
def _fit(bbox, contour, free, extra_pad, text, font_path, upper):
    x, y, w, h = bbox
    pad = 6
    ox, oy = x - pad, y - pad
    local = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    cv2.fillPoly(local, [np.array(contour, np.int32) - [ox, oy]], 1)
    margin = max(2, int(0.03 * min(w, h))) if free else max(5, int(0.07 * min(w, h)))
    margin += int(extra_pad * min(w, h))  # "extra space around the text" slider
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


def layout(bubble, text, font_path, upper=True):
    """Fit `text` into the bubble, centred and shaped like the bubble. Thread-safe.

    Results are cached, so moving or recolouring text does not fit everything again.
    """
    text = text.replace("\u2014", "--")  # many comic fonts have no long dash
    adj = dict(bubble.get("adj") or {})
    fit = _fit(tuple(bubble["bbox"]), tuple(map(tuple, bubble["contour"])), bubble.get("kind") == "free",
               float(adj.get("pad", 0)), text, str(font_path), upper)
    return {**fit, "adj": adj}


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
