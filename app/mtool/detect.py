from .geometry import _inside, _iou
from .shapes import detect_ai
from .classic import detect_classic
from .ai import get_ai


def order_bubbles(bubbles, h, rtl=True):
    band = h * 0.12  # rough reading order: top to bottom, then right to left
    bubbles.sort(key=lambda b: (round(b["bbox"][1] / band),
                                -(b["bbox"][0] + b["bbox"][2] / 2) * (1 if rtl else -1)))
    for k, b in enumerate(bubbles, 1):
        b["id"] = k
    return bubbles


REGISTRY = {}  # name -> (label shown in the UI, function)


def register_detector(name, label):
    """Add a detector. It then shows up in the CLI (--detector) and in the web UI.

    The function takes (img_bgr, conf, device) and returns a list of bubble dicts.
    """
    def wrap(fn):
        REGISTRY[name] = (label, fn)
        return fn
    return wrap


def _box(b):
    x, y, w, h = b["bbox"]
    return [x, y, x + w, y + h]


@register_detector("auto", "Auto (AI if available)")
def _auto(img, conf, device):
    ai = get_ai(device)
    return detect_ai(img, ai, conf) if ai is not None else detect_classic(img)


@register_detector("ai", "AI model")
def _ai_only(img, conf, device):
    return detect_ai(img, get_ai(device, required=True), conf)


@register_detector("classic", "Classic")
def _classic(img, conf, device):
    return detect_classic(img)


@register_detector("both", "AI + classic (catch everything)")
def _both(img, conf, device):
    ai = get_ai(device)
    if ai is None:
        return detect_classic(img)
    found = detect_ai(img, ai, conf)
    boxes = [_box(b) for b in found]
    for e in detect_classic(img):
        eb = _box(e)
        if all(_iou(eb, b) < 0.3 and _inside(eb, b) < 0.5 and _inside(b, eb) < 0.5 for b in boxes):
            found.append(e)
    return found


def detect(img_bgr, rtl=True, detector="auto", conf=0.35, device="auto"):
    """Return a list of bubble dicts: id, kind (bubble/free), bbox, contour, text_boxes, jp, en."""
    found = REGISTRY[detector][1](img_bgr, conf, device)
    return order_bubbles(found, img_bgr.shape[0], rtl)
