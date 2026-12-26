import cv2
import numpy as np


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
