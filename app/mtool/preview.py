import cv2
import numpy as np


KIND_COLOR = {"bubble": (0, 160, 0), "free": (0, 140, 255), "manual": (255, 90, 0)}


def preview(img_bgr, bubbles):
    out = img_bgr.copy()
    s = max(0.6, img_bgr.shape[0] / 1100)
    th = max(2, int(round(2 * s)))
    for b in bubbles:
        on = b.get("active", True)
        col = KIND_COLOR["manual"] if b.get("source") == "manual" else KIND_COLOR.get(b.get("kind"), (0, 160, 0))
        if not on:
            col = (150, 150, 150)  # deselected: skipped when rendering
        cv2.polylines(out, [np.array(b["contour"], np.int32)], True, col, th if on else max(1, th // 2))
        x, y, w, h = b["bbox"]
        label = str(b["id"])
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, th + 1)
        org = (x + w // 2 - tw // 2, y + h // 2 + tht // 2)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, (255, 255, 255), th + 4)
        cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, (0, 0, 255) if on else (140, 140, 140), th + 1)
    return out
