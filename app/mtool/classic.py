import cv2
import numpy as np
from .config import POOL
from .geometry import _contour_of, _inside, _iou, _make, _paper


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
        if (bw + 2 * k) * (bh + 2 * k) < min_area:
            continue  # too small even after growing back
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
