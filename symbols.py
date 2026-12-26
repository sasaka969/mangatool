"""Borrow single characters (hearts, music notes, ~) that the chosen comic font does not have."""
import sys
from functools import lru_cache

from PIL import Image, ImageDraw

from .fonts import get_font, list_fonts

SYSTEM_SYMBOL_FONTS = [
    "C:/Windows/Fonts/seguisym.ttf",  # Segoe UI Symbol
    "/System/Library/Fonts/Apple Symbols.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
]


def _picture(path, ch):
    img = Image.new("L", (96, 96))
    ImageDraw.Draw(img).text((24, 24), ch, font=get_font(path, 40), fill=255)
    return img.tobytes()


@lru_cache(maxsize=20_000)
def has_glyph(path, ch):
    try:  # a missing character looks the same as one that no font defines
        return _picture(path, ch) != _picture(path, "\U0010fffd")
    except OSError:
        return False


@lru_cache(maxsize=4096)
def _font_for(path, ch):
    if ch.isspace() or has_glyph(path, ch):
        return path
    for other in [str(p) for p in list_fonts()] + SYSTEM_SYMBOL_FONTS:  # your own fonts first
        if has_glyph(other, ch):
            return other
    print(f"warning: no font has the character {ch!r}", file=sys.stderr)
    return path


def runs(path, text):
    """Cut `text` into [font, piece] parts, each drawn with a font that has its characters."""
    out = []
    for ch in text:
        font = _font_for(path, ch)
        if out and out[-1][0] == font:
            out[-1][1] += ch
        else:
            out.append([font, ch])
    return out


def width(path, size, text):
    return sum(get_font(font, size).getlength(piece) for font, piece in runs(path, text))


def draw_line(draw, xy, line, path, size, **style):
    """Like draw.text(..., anchor="mm"), with borrowed characters where needed."""
    parts = runs(path, line)
    if len(parts) <= 1 and (not parts or parts[0][0] == path):
        draw.text(xy, line, font=get_font(path, size), anchor="mm", **style)
        return
    ascent, descent = get_font(path, size).getmetrics()
    x, baseline = xy[0] - width(path, size, line) / 2, xy[1] + (ascent - descent) / 2
    for font, piece in parts:
        draw.text((x, baseline), piece, font=get_font(font, size), anchor="ls", **style)
        x += get_font(font, size).getlength(piece)
