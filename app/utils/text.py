"""
Writing Unicode (Turkish-character) text onto images.

cv2.putText supports ASCII only; characters such as "ç, ğ, ı, ö, ş, ü" come out
as "???". This module writes with Pillow + a TrueType font from the system;
if Pillow or a font is not found, it transliterates to ASCII and falls back to cv2.putText.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from .i18n import tr

_FONT_CANDIDATES = [
    # macOS
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    # Windows
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
_BOLD_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

_TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜâîû", "cgiosuCGIOSUaiu")


@lru_cache(maxsize=32)
def _font(px: int, bold: bool):
    try:
        from PIL import ImageFont
    except Exception:
        return None
    for p in (_BOLD_CANDIDATES + _FONT_CANDIDATES) if bold else _FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, px)
            except Exception:
                continue
    return None


def text_size(text: str, px: int = 16, bold: bool = False) -> Tuple[int, int]:
    text = tr(text)                      # English interface (optional)
    f = _font(px, bold)
    if f is None:
        (w, h), _ = cv2.getTextSize(text.translate(_TR_ASCII), cv2.FONT_HERSHEY_SIMPLEX,
                                    px / 30.0, 2 if bold else 1)
        return w, h
    x0, y0, x1, y1 = f.getbbox(text)
    return x1 - x0, y1 - y0


def put_text(img: np.ndarray, text: str, org: Tuple[int, int], px: int = 16,
             color: Tuple[int, int, int] = (255, 255, 255), bold: bool = False,
             bg: Optional[Tuple[int, int, int]] = None, pad: int = 3) -> np.ndarray:
    """Writes text on img (BGR); org = top-left corner of the text. Modifies in place."""
    text = tr(text)                      # English interface (optional)
    if not text:
        return img
    f = _font(px, bold)
    x, y = int(org[0]), int(org[1])
    tw, th = text_size(text, px, bold)
    H, W = img.shape[:2]
    if bg is not None:
        cv2.rectangle(img, (max(0, x - pad), max(0, y - pad)),
                      (min(W - 1, x + tw + pad), min(H - 1, y + th + 2 * pad)), bg, -1)
    if f is None:
        cv2.putText(img, text.translate(_TR_ASCII), (x, y + th), cv2.FONT_HERSHEY_SIMPLEX,
                    px / 30.0, color, 2 if bold else 1, cv2.LINE_AA)
        return img
    from PIL import Image, ImageDraw
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + tw + 2 * pad + 2), min(H, y + th + 3 * pad + 2)
    if x1 <= x0 or y1 <= y0:
        return img
    roi = img[y0:y1, x0:x1]
    pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    bx0, by0, _, _ = f.getbbox(text)
    d.text((x - x0 - bx0, y - y0 - by0), text, font=f, fill=(color[2], color[1], color[0]))
    img[y0:y1, x0:x1] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return img
