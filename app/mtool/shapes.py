import cv2
import numpy as np
from .ai import CLS_BUBBLE, CLS_TEXT_BUBBLE
from .config import POOL
from .geometry import _contour_of, _ellipse_poly, _inside, _make, _nms, _paper, _rect_poly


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
