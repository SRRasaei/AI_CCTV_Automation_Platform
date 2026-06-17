# utils/persian_text.py

import os
import logging
import numpy as np

logger = logging.getLogger(__name__)

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    PERSIAN_SUPPORT = True
except ImportError:
    PERSIAN_SUPPORT = False
    logger.warning("نصب کنید: pip install arabic-reshaper python-bidi")

try:
    from PIL import ImageFont, ImageDraw, Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

_FONT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "assets", "Vazirmatn-Regular.ttf"
)
_reshape_cache: dict[str, str] = {}
_font_cache:    dict[int, any]  = {}


def fa(text: str) -> str:
    """reshape + bidi برای Kivy — با cache."""
    if not PERSIAN_SUPPORT or not text:
        return text
    if text not in _reshape_cache:
        _reshape_cache[text] = get_display(arabic_reshaper.reshape(text))
    return _reshape_cache[text]


def _get_font(size: int):
    if size not in _font_cache:
        if os.path.exists(_FONT_PATH):
            _font_cache[size] = ImageFont.truetype(_FONT_PATH, size)
        else:
            _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


def _text_size(text: str, font) -> tuple[int, int]:
    """عرض و ارتفاع متن را برمی‌گرداند."""
    try:
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        size = font.getsize(text)
        return size[0], size[1]


def cv2_put_persian(
    frame: np.ndarray,
    text: str,
    position: tuple[int, int],
    font_size: int = 18,
    color: tuple[int, int, int] = (255, 255, 255),
    anchor: str = "lt",   # lt=left-top  rt=right-top  lc=left-center
) -> np.ndarray:
    """
    نوشتن متن فارسی روی فریم OpenCV.

    anchor:
      "lt" → x,y گوشه چپ-بالا (پیش‌فرض، برای متن انگلیسی)
      "rt" → x,y گوشه راست-بالا (برای متن فارسی RTL)
      "lc" → x,y مرکز-چپ

    پردازش patch-based: فقط ناحیه متن به PIL تبدیل می‌شود.
    """
    if not PIL_AVAILABLE:
        import cv2 as _cv2
        _cv2.putText(frame, text, position, _cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return frame

    display_text = fa(text) if PERSIAN_SUPPORT else text
    if not display_text:
        return frame

    font = _get_font(font_size)
    tw, th = _text_size(display_text, font)
    if tw == 0 or th == 0:
        return frame

    # محاسبه موقعیت بر اساس anchor
    px, py = position
    if anchor == "rt":
        px = px - tw        # راست‌چین: از راست به چپ
    elif anchor == "lc":
        py = py - th // 2

    # clip به داخل فریم
    fh, fw = frame.shape[:2]
    x0 = max(0, px)
    y0 = max(0, py)
    x1 = min(fw, px + tw + 2)
    y1 = min(fh, py + th + 4)

    if x1 <= x0 or y1 <= y0:
        return frame

    # patch-based: فقط ناحیه کوچک پردازش می‌شود
    patch_bgr = frame[y0:y1, x0:x1]
    patch_rgb = patch_bgr[..., ::-1].copy()
    pil_patch = PILImage.fromarray(patch_rgb)
    draw = ImageDraw.Draw(pil_patch)
    draw.text((px - x0, py - y0), display_text, font=font, fill=color[::-1])
    frame[y0:y1, x0:x1] = np.asarray(pil_patch)[..., ::-1]

    return frame
