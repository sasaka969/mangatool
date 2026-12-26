import cv2
import numpy as np
from .geometry import _make
from .classic import bubble_at


CUSTOM_MODES = ["Auto", "Tap inside a bubble", "Area / outline I drew"]


CUSTOM_TYPES = ["Auto", "Normal bubble", "Over artwork (white outline)"]


def to_bgr(img):
    """Gradio gives RGB / RGBA / grey arrays; the engine wants BGR."""
    img = np.asarray(img)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR)


def strokes_from_editor(value, shape):
    """The pixels the user drew in a gradio ImageEditor, as a 0/1 mask the size of the page."""
    H, W = shape
    if not isinstance(value, dict):
        return None
    mask = np.zeros((H, W), np.uint8)

    def fit(m):
        m = m.astype(np.uint8)
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        return m > 0

    for layer in value.get("layers") or []:  # a drawn layer is transparent except where you painted
        a = np.asarray(layer)
        if a.ndim == 3 and a.shape[2] == 4:
            mask[fit(a[:, :, 3] > 20)] = 1
    comp, bg = value.get("composite"), value.get("background")
    if not mask.any() and comp is not None and bg is not None:  # no layers: compare with the page itself
        c, b = np.asarray(comp)[:, :, :3].astype(int), np.asarray(bg)[:, :, :3].astype(int)
        if c.shape == b.shape:
            mask[fit(np.abs(c - b).max(2) > 40)] = 1
    return mask


def new_strokes(mask, used):
    """Only what was drawn since the last time: old red lines stay on the screen but are ignored."""
    if mask is None or used is None or used.shape != mask.shape:
        return mask
    new = mask & (1 - used)
    if new.any():  # mend small gaps where a new line crosses an old one
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        new |= cv2.morphologyEx(new, cv2.MORPH_CLOSE, kernel) & mask
    return new


def _fill_holes(m):
    """Pixels completely enclosed by the strokes in m (the inside of a closed outline)."""
    H, W = m.shape
    pad = cv2.copyMakeBorder((m > 0).astype(np.uint8) * 255, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(pad, np.zeros((H + 4, W + 4), np.uint8), (0, 0), 128)
    return pad[1:-1, 1:-1] == 0


def custom_region(img_bgr, strokes, mode="Auto", ttype="Auto"):
    """Turn what the user drew into a bubble dict.

    Tap / scribble inside a closed white bubble -> that bubble's real outline.
    A closed outline you drew                   -> the area inside it.
    Any other scribble                          -> the joined-up area it covers.
    """
    H, W = img_bgr.shape[:2]
    if strokes is None or not np.any(strokes):
        raise ValueError("Draw on the page first: tap inside a bubble, scribble over its text, "
                         "or draw a closed outline around it.")
    ys, xs = np.nonzero(strokes)
    k = max(5, min(25, int(0.012 * min(H, W))))  # also bridges small gaps in a hand-drawn outline
    x0, y0 = max(int(xs.min()) - k - 4, 0), max(int(ys.min()) - k - 4, 0)
    x1, y1 = min(int(xs.max()) + k + 5, W), min(int(ys.max()) + k + 5, H)
    sub = (strokes[y0:y1, x0:x1] > 0).astype(np.uint8)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    holes = _fill_holes(cv2.morphologyEx(sub, cv2.MORPH_CLOSE, se))
    closed_outline = int(holes.sum()) >= max(300, int(sub.sum()))

    def finish(b):
        if ttype.startswith("Over"):
            b["kind"] = "free"
        elif ttype.startswith("Normal"):
            b["kind"] = "bubble"
        return b

    region = None
    if mode in ("Auto", "Area / outline I drew") and closed_outline:
        region = holes
    elif mode in ("Auto", "Tap inside a bubble"):
        n, lab, st, cen = cv2.connectedComponentsWithStats(sub, connectivity=8)
        pts = [(cen[i][0] + x0, cen[i][1] + y0) for i in range(1, n)]
        sy, sx = np.nonzero(sub)
        pts += [(int(sx[j]) + x0, int(sy[j]) + y0) for j in np.linspace(0, len(sx) - 1, 6).astype(int)]
        for px, py in pts:
            b = bubble_at(img_bgr, px, py)
            if b is not None:
                return finish(b)
        if mode == "Tap inside a bubble":
            raise ValueError("No closed white bubble there. Switch to 'Area / outline I drew' and draw "
                             "around the text instead.")
    if region is None:  # a plain scribble: use the joined-up area it covers
        grown = cv2.dilate(sub, se)
        cnts, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        region = np.zeros_like(sub)
        cv2.drawContours(region, [cv2.convexHull(np.vstack(cnts))], -1, 1, -1)
    full = np.zeros((H, W), np.uint8)
    full[y0:y1, x0:x1] = region.astype(np.uint8)
    cnts, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 150:
        raise ValueError("That area is too small. Draw a bigger outline.")
    if area > 0.6 * H * W:
        raise ValueError("That area is too big. Draw around just one bubble or text.")
    poly = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    paper = float(np.percentile(gray[full > 0], 75))
    return finish(_make("bubble" if paper >= 200 else "free", poly, (), None, "manual"))
