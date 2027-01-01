import sys
import threading
import urllib.request
from pathlib import Path
from PIL import ImageFont
from .config import HERE


FONT_CANDIDATES = [
    # drop a comic font (Anime Ace, CC Wild Words, Komika...) in ./fonts and it is used first
    "C:/Windows/Fonts/comicbd.ttf",
    "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


FONT_URL = ("https://raw.githubusercontent.com/google/fonts/main/ofl/comicneue/"
            "ComicNeue-BoldItalic.ttf")  # Comic Neue, SIL Open Font License


# Used first, in this order, if the file is in ./fonts. Move a name to the top to change the default.
DEFAULT_FONTS = ["CC_Wild_Words_Roman", "CC_Wild_Words_Italic", "CC_Wild_Words_Bold_Italic", "animeace2_ital"]


def list_fonts():
    """Every font in ./fonts, the preferred ones first."""
    dirs = [HERE / "fonts", Path("fonts")]
    found = {p.resolve(): p for d in dirs if d.is_dir() for p in sorted(d.glob("*.[to]tf"))}
    rank = {name.lower(): i for i, name in enumerate(DEFAULT_FONTS)}
    return sorted(found.values(), key=lambda p: rank.get(p.stem.lower(), len(rank)))


def find_font(user_font=None):
    if user_font:
        return str(user_font)
    local = list_fonts()
    if not local:  # first run: fetch a free comic font so the text looks like a real scan
        try:
            (HERE / "fonts").mkdir(exist_ok=True)
            dest = HERE / "fonts" / "ComicNeue-BoldItalic.ttf"
            urllib.request.urlretrieve(FONT_URL, dest)
            local = [dest]
            print("Downloaded the free font Comic Neue into ./fonts")
        except Exception as e:  # offline: fall back to a system font
            print("Could not download a comic font:", e, file=sys.stderr)
    for p in [*map(str, local), *FONT_CANDIDATES]:
        if Path(p).exists():
            return p
    raise SystemExit("No font found. Pass one with --font path/to/font.ttf")


_FONTS = threading.local()


def get_font(path, size):
    """FreeType fonts are not thread-safe, so every worker thread keeps its own cache."""
    cache = getattr(_FONTS, "cache", None)
    if cache is None:
        cache = _FONTS.cache = {}
    key = (path, size)
    if key not in cache:
        cache[key] = ImageFont.truetype(path, size)
    return cache[key]
