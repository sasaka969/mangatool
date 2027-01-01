import cv2
import numpy as np
from .inpaint import fill


def _roi(img, bubble, pad):
    H, W = img.shape[:2]
    x, y, w, h = bubble["bbox"]
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, W), min(y + h + pad, H)
    poly = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(poly, [np.array(bubble["contour"], np.int32) - [x0, y0]], 1)
    return x0, y0, x1, y1, poly


def _text_box_mask(bubble, x0, y0, shape, grow=4):
    m = np.zeros(shape, np.uint8)
    for b in bubble.get("text_boxes") or []:
        cv2.rectangle(m, (int(b[0]) - x0 - grow, int(b[1]) - y0 - grow),
                      (int(b[2]) - x0 + grow, int(b[3]) - y0 + grow), 1, -1)
    return m


def erase_inpaint(img, bubble):
    """Text over artwork / toned bubbles: rebuild the background with OpenCV inpainting."""
    x0, y0, x1, y1, poly = _roi(img, bubble, 8)
    roi = img[y0:y1, x0:x1]
    region = _text_box_mask(bubble, x0, y0, poly.shape, 2) if bubble.get("text_boxes") else poly
    if bubble.get("kind") != "free":
        region &= poly
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    dark = (gray < 120) & (region > 0)
    near = cv2.dilate(dark.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    halo = (gray > 215) & near & (region > 0)  # white outline around sound-effect lettering
    mask = cv2.dilate((dark | halo).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    if mask.any():
        full = np.zeros(img.shape[:2], np.uint8)
        full[y0:y1, x0:x1] = mask
        fill(img, full)


def erase_text(img, bubble, fill_all=False):
    """Whiten the Japanese text inside a bubble without touching its outline.

    Default: only dark pixels that form text strokes are erased. Dark shapes that
    touch the bubble's edge (outline, panel border) are kept, and nothing within
    ~3px of the edge is ever changed. When the AI gave text boxes, nothing outside
    them is touched. fill_all=True fills the whole bubble instead.
    Free text and non-white bubbles are inpainted instead.
    """
    x0, y0, x1, y1, poly = _roi(img, bubble, 4)
    roi = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    core = cv2.erode(poly, np.ones((7, 7), np.uint8))  # interior, 3px away from the edge
    paper = np.percentile(gray[core > 0], 75) if core.any() else 255
    if bubble.get("kind") == "free" or paper < 200:
        return erase_inpaint(img, bubble)
    if fill_all:
        roi[core > 0] = 255
        return
    edge = (poly > 0) & (cv2.erode(poly, np.ones((3, 3), np.uint8)) == 0)  # 1px outer band
    # solid ink only, so faint anti-aliasing does not glue a letter to the outline
    text = np.zeros(poly.shape, bool)
    keep = np.zeros(poly.shape, bool)
    for level in (150, 200):  # second pass also catches faint furigana / grey letters
        dark = ((gray < level) & (poly > 0)).astype(np.uint8)
        _, lab = cv2.connectedComponents(dark, connectivity=8)
        touching = np.unique(lab[edge & (dark > 0)])
        k = np.isin(lab, touching[touching > 0])  # the outline / panel border itself
        text |= (dark > 0) & ~k
        if level == 150:
            keep = k
    if bubble.get("text_boxes"):
        text &= _text_box_mask(bubble, x0, y0, poly.shape, 6) > 0
    text = cv2.dilate(text.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # anti-alias halo
    safe = cv2.erode(poly, np.ones((3, 3), np.uint8)) > 0
    keep_halo = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    roi[text & safe & ~keep_halo] = 255
