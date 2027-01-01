import cv2
import numpy as np
from .config import SKIP
from .geometry import _contour_of, _make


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


def text_box_cut(b, shape_hw):
    """Cut between the detector's separate pieces of lettering inside one bubble, or None."""
    H, W = shape_hw
    boxes = np.array(b.get("text_boxes") or [], float)  # x0, y0, x1, y1 per piece of lettering
    if len(boxes) < 2:
        return None
    cen = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
    d = np.hypot(*(cen[:, None, :] - cen[None, :, :]).transpose(2, 0, 1))
    i, j = np.unravel_index(d.argmax(), d.shape)
    if d[i, j] < 4:
        return None
    u = (cen[j] - cen[i]) / d[i, j]  # direction between the two farthest pieces of lettering
    proj = cen @ u
    half = (np.abs(u[0]) * (boxes[:, 2] - boxes[:, 0]) + np.abs(u[1]) * (boxes[:, 3] - boxes[:, 1])) / 2
    order = np.argsort(proj)
    gap, mid = max(((proj[q] - half[q]) - (proj[a] + half[a]), ((proj[q] - half[q]) + (proj[a] + half[a])) / 2)
                   for a, q in zip(order[:-1], order[1:]))
    if gap < 2:
        return None
    p = cen[i] + u * (mid - proj[i])
    perp = np.array([-u[1], u[0]])
    L = float(np.hypot(b["bbox"][2], b["bbox"][3]))
    cut = np.zeros((H, W), np.uint8)
    cv2.line(cut, (int(p[0] - perp[0] * L), int(p[1] - perp[1] * L)),
             (int(p[0] + perp[0] * L), int(p[1] + perp[1] * L)), 1, 1)
    return cut


def ink_gap_cut(img_bgr, b, min_gap=0.05):
    """Cut through the widest empty band between two groups of lettering along the bubble's long axis."""
    H, W = img_bgr.shape[:2]
    m, x0, y0 = _mask_of(b, (H, W))
    w, h = b["bbox"][2], b["bbox"][3]
    gray = cv2.cvtColor(img_bgr[y0:y0 + m.shape[0], x0:x0 + m.shape[1]], cv2.COLOR_BGR2GRAY)
    r = max(3, int(0.05 * min(w, h)))  # stay away from the outline
    core = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    iy, ix = np.nonzero((gray < 140) & (core > 0))
    if len(iy) < 30:
        return None
    ys, xs = np.nonzero(m)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    c = pts.mean(0)
    vals, vecs = np.linalg.eigh(np.cov((pts - c).T))
    u, v = vecs[:, 1], vecs[:, 0]
    length = float(((pts - c) @ u).max() - ((pts - c) @ u).min())
    t = (np.column_stack([ix, iy]) - c) @ u
    lo = int(np.floor(t.min()))
    occupied = np.zeros(int(np.ceil(t.max())) - lo + 1, bool)
    occupied[(t - lo).astype(int)] = True
    best = (0, 0)  # longest empty run between two inked stretches
    run_start = None
    for k, filled in enumerate(occupied):
        if not filled and run_start is None:
            run_start = k
        elif filled and run_start is not None:
            best = max(best, (k - run_start, (run_start + k) / 2))
            run_start = None
    if best[0] < max(6, min_gap * length):
        return None
    centre = c + u * (best[1] + lo)
    L = float(np.hypot(w, h))
    p1, p2 = centre - v * L, centre + v * L
    cut = np.zeros((H, W), np.uint8)
    cv2.line(cut, (int(p1[0] + x0), int(p1[1] + y0)), (int(p2[0] + x0), int(p2[1] + y0)), 1, 1)
    return cut


def auto_cut(img_bgr, b):
    """Try, in order, every way of finding where a joined bubble should be cut.

    Returns (cut_mask, how) or (None, "").
    """
    shape = img_bgr.shape[:2]
    for how, fn in (("the pinched neck in its outline", lambda: neck_cut(b, shape)),
                    ("the gap between its two pieces of lettering", lambda: text_box_cut(b, shape)),
                    ("a slight pinch in its outline", lambda: neck_cut(b, shape, min_dip=1.12)),
                    ("the empty gap in its lettering", lambda: ink_gap_cut(img_bgr, b))):
        cut = fn()
        if cut is not None:
            return cut, how
    return None, ""


def merge_pieces(members):
    """Undo a split: join the pieces back into one bubble (the first piece keeps its id and English)."""
    pts = np.vstack([np.array(m["contour"], np.int32) for m in members])
    x0, y0 = pts.min(0) - 6
    x1, y1 = pts.max(0) + 7
    x0, y0 = max(int(x0), 0), max(int(y0), 0)
    mask = np.zeros((int(y1) - y0, int(x1) - x0), np.uint8)
    for m in members:
        cv2.fillPoly(mask, [np.array(m["contour"], np.int32) - [x0, y0]], 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    poly, _ = _contour_of(mask, x0, y0)
    first = members[0]
    nb = _make(first.get("kind", "bubble"), poly,
               [tb for m in members for tb in (m.get("text_boxes") or [])], first.get("score"), first.get("source", "manual"))
    nb["id"] = first["id"]
    nb["en"] = first.get("en", "")
    nb["active"] = first.get("active", True)
    if first.get("adj"):
        nb["adj"] = first["adj"]
    return nb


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
