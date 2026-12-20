# main.py

import os
import sys

# ─── Fix: the actual root cause of the RecursionError ──────────────────────
# Confirmed by tracing this file's own startup order, and it matches Kivy's
# own documentation, which explicitly warns:
#   "Handlers that output to sys.stderr may cause loops, as stderr output
#    is reported as a warning log message."
# (https://kivy.org/doc/stable/api-kivy.logger.html)
#
# Here is exactly what was happening, in this exact file, every single run —
# independent of PyInstaller, independent of pythonw, independent of any
# encoding issue (the two previous fixes here targeted those edge cases and
# correctly changed nothing, because neither was the actual cause):
#
#   1. A few lines below, `from kivy.app import App` triggers Kivy's full
#      package import. As part of that, Kivy replaces sys.stderr with its
#      own line-buffering wrapper: anything written to it is turned into a
#      call to `Logger.warning("stderr: " + line)` on Kivy's own logger.
#   2. Further down, this file built its own console handler with
#      `logging.StreamHandler()` — called with NO explicit stream. Python's
#      logging module defaults that to *whatever sys.stderr is at that
#      moment*. Since this happened AFTER step 1, it silently bound to
#      Kivy's wrapper instead of the real console — even though the
#      surrounding comment says "stdout".
#   3. That handler is attached to the ROOT logger. Kivy's own logger is a
#      child of root and propagates into it. So: any log message anywhere
#      in the app -> reaches the root handler -> writes into Kivy's stderr
#      wrapper -> wrapper calls Logger.warning() again -> propagates to the
#      root handler again -> writes into the wrapper again -> ... forever.
#      Each pass re-emits the same line — exactly the dozens of repeated,
#      identically-timestamped "[WARNING] kivy: stderr: ..." lines reported
#      — until the recursion limit is hit, producing
#      "RecursionError: maximum recursion depth exceeded while calling a
#      Python object", and by then stderr is wrapped several layers deep in
#      itself, hence "lost sys.stderr".
#
# This reproduces on every run regardless of how the app is launched, which
# is why it was identical across attempts.
#
# Fix: capture the real console stream BEFORE Kivy is ever imported, and
# bind this app's own logging handler to that captured reference explicitly
# — never to the live sys.stdout/sys.stderr, which Kivy mutates as a side
# effect of importing it. This breaks the loop structurally: this app's log
# messages can no longer flow back into Kivy's stderr wrapper.
_REAL_STDOUT = sys.stdout
if _REAL_STDOUT is None:
    # Covers pythonw.exe / a PyInstaller windowed build, where there is no
    # console at all -- fall back to a file so logging still has somewhere
    # safe to go instead of leaving the handler with nothing usable.
    _early_log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(_early_log_dir, exist_ok=True)
    _REAL_STDOUT = open(os.path.join(_early_log_dir, "console.log"),
                         "a", encoding="utf-8", buffering=1)

# Also tell Kivy not to install its own console handler. Kivy's docs name
# this as the standard way to avoid exactly the loop described above; Kivy
# still logs everything to its own file under %USERPROFILE%\.kivy\logs\, so
# no information is lost, only the redundant (and loop-prone) console echo.
os.environ["KIVY_NO_CONSOLELOG"] = "1"

# ─── Fix: frozen-executable RTSP worker dispatch ───────────────────────────
# rtsp_stream.py launches each camera's capture worker as a subprocess:
#     subprocess.Popen([sys.executable, "camera/rtsp_worker_proc.py",
#                        "--url", url, "--name", name])
# In a normal "python main.py" run, sys.executable is python(.exe), so this
# correctly starts rtsp_worker_proc.py as a small standalone script.
#
# If this app is packaged into a single executable (e.g. PyInstaller
# --onefile), sys.executable no longer points to a Python interpreter — it
# points to THIS SAME .exe. The command above would then just relaunch the
# whole GUI app again instead of running the worker script (a separate bug,
# independent of the one above — this is a defensive fix in case it's ever
# triggered when this app is packaged that way).
#
# Fix: intercept the special "--rtsp-worker" invocation BEFORE any Kivy
# import happens, run only the worker loop, and exit. rtsp_stream.py passes
# this flag only when running from a frozen build (see camera/rtsp_stream.py).
if "--rtsp-worker" in sys.argv:
    import argparse
    _wp = argparse.ArgumentParser()
    _wp.add_argument("--rtsp-worker", action="store_true")
    _wp.add_argument("--url", required=True)
    _wp.add_argument("--name", default="cam")
    _wargs = _wp.parse_args()
    from camera.rtsp_worker_proc import run as _run_rtsp_worker
    _run_rtsp_worker(_wargs.url, _wargs.name)
    sys.exit(0)

import logging
import time
import cv2

from kivy.app import App
from kivy.core.window import Window
from kivy.uix.image import Image
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.scrollview import ScrollView
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.uix.spinner import Spinner
from kivy.uix.checkbox import CheckBox
from kivy.uix.popup import Popup
from kivy.graphics.texture import Texture
from kivy.graphics import Color, Rectangle, Line, RoundedRectangle
from kivy.uix.anchorlayout import AnchorLayout
from kivy.clock import Clock
from kivy.core.text import LabelBase
from kivy.uix.widget import Widget
from collections import deque

from config import DISPLAY_WIDTH, DISPLAY_HEIGHT, DEFAULT_LANGUAGE
from app_settings import load_app_settings, save_app_settings
from network_config import validate_network
from camera.camera_manager import CameraUnit, build_camera_unit
from lighting import get_lighting_status_text
from camera_store import (load_cameras, save_cameras, add_camera,
                          remove_camera, update_camera, get_name,
                          suggest_gpio, active_cameras, STORE_FILE)
from camera.config_watcher import CameraConfigWatcher
from network_config import (load_network, save_network, build_rtsp_url,
                             RTSP_TEMPLATES, TEMPLATE_NAMES, get_template_path)
from utils import fa

# ─── سیستم لاگ ساختاریافته با سطوح ─────────────────────────────────────────
# Fix #9: INFO → stdout (مانند قبل)، WARNING/ERROR → logs/app.log (فایل)
# RotatingFileHandler: حداکثر ۵MB × ۳ نسخه = ۱۵MB فضا روی کارت SD
import logging.handlers as _lh

_LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(_LOG_DIR, exist_ok=True)

_LOG_FMT  = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_LOG_DATE = "%Y-%m-%d %H:%M:%S"

_root = logging.getLogger()
_root.setLevel(logging.DEBUG)

# handler 1: stdout — همه پیام‌های INFO و بالاتر
# Fix: قبلاً اینجا logging.StreamHandler() بدون آرگومان بود، یعنی هرچه که
# در همان لحظه sys.stderr بود را برمی‌داشت — و چون این خط بعد از
# `from kivy.app import App` اجرا می‌شد، آن "همان لحظه" دیگر کنسول واقعی
# نبود، بلکه wrapper استدرر خودِ Kivy بود (نگاه کنید به توضیح بالای فایل).
# حالا صریحاً به _REAL_STDOUT که قبل از import شدن Kivy گرفته شده وصل می‌شود.
_sh = logging.StreamHandler(_REAL_STDOUT)
_sh.setLevel(logging.INFO)
_sh.setFormatter(logging.Formatter(_LOG_FMT, _LOG_DATE))
_root.addHandler(_sh)

# handler 2: فایل چرخشی — فقط WARNING و بالاتر (خطاها)
_fh = _lh.RotatingFileHandler(
    os.path.join(_LOG_DIR, "app.log"),
    maxBytes=5 * 1024 * 1024,   # 5MB
    backupCount=3,
    encoding="utf-8",
)
_fh.setLevel(logging.WARNING)
_fh.setFormatter(logging.Formatter(_LOG_FMT, _LOG_DATE))
_root.addHandler(_fh)

logger = logging.getLogger(__name__)
logger.info(f"لاگ فایل: {os.path.join(_LOG_DIR, 'app.log')} (WARNING+)")

# ─── فونت ───
# Fix: لیست قبلی فقط مسیرهای Windows را شامل می‌شد. روی Raspberry Pi/Linux
# (هدف اصلی این پروژه) هیچ‌کدام از این مسیرها وجود ندارد، در نتیجه
# find_system_font() همیشه None برمی‌گرداند و KIVY_FONT به "Roboto"
# (فونت پیش‌فرض Kivy) سقوط می‌کرد — که نه گلیف فارسی دارد و نه ایموجی‌های
# رنگی استفاده‌شده در MiniStatsBar/EventLogPanel (👤🚗🔥🚨⛔🔢💡🤖🌑✅📷👥).
# نتیجه‌ی این سقوط، همان مربع‌های خالی/رنگی (□) بود که در UI دیده می‌شد.
#
# اولویت جدید:
#   ۱. assets/Vazirmatn-Regular.ttf — فونت خودِ پروژه (دانلود با download_font.py)
#   ۲. مسیرهای استاندارد فونت فارسی روی لینوکس/رزبری‌پای (در صورت نصب)
#   ۳. مسیرهای Windows (برای توسعه روی ویندوز)
# اگر هیچ‌کدام پیدا نشد، هشدار واضح لاگ می‌شود تا کاربر متوجه نیاز به
# اجرای download_font.py شود — به‌جای سقوط خاموش به Roboto.
_PROJECT_FONT = os.path.join(os.path.dirname(__file__), "assets", "Vazirmatn-Regular.ttf")

SYSTEM_FONTS = [
    _PROJECT_FONT,
    # لینوکس/رزبری‌پای — فونت‌های فارسی رایج در صورت نصب توسط بسته‌های توزیع
    "/usr/share/fonts/truetype/vazirmatn/Vazirmatn-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    # ویندوز (برای توسعه)
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\times.ttf",
]

def find_system_font():
    for p in SYSTEM_FONTS:
        if os.path.exists(p):
            return p
    return None

FONT_PATH = find_system_font()
if FONT_PATH:
    LabelBase.register(name="SysFont", fn_regular=FONT_PATH)
    KIVY_FONT = "SysFont"
    import utils.persian_text as _pt
    _pt._FONT_PATH = FONT_PATH
    logger.info(f"فونت بارگذاری شد: {FONT_PATH}")
else:
    KIVY_FONT = "Roboto"
    logger.warning(
        "هیچ فونت فارسی پیدا نشد! متن فارسی و آیکون‌ها به صورت ناقص "
        "(مربع خالی) نمایش داده می‌شوند. اجرا کنید: python download_font.py"
    )

# ─── نگاشت آیکون (Fix #2 — جایگزین ایموجی رنگی) ───
# ایموجی‌های رنگی (👤🚗🔥...) به glyph رنگی نیاز دارند (مثل Noto Color
# Emoji) که در فونت‌های متنی معمولی (Vazirmatn, Tahoma, DejaVu) وجود
# ندارد و در نتیجه به صورت □ (missing-glyph box) رندر می‌شوند — همان
# مربع‌های رنگی توخالی در نوار بالای UI و در پنل رویدادها.
# جایگزین: نمادهای ASCII که در هر فونت معمولی موجودند.
# (نکته: تست مستقیم arabic_reshaper+bidi نشان داد این کتابخانه‌ها با
# emoji کنار متن فارسی تداخل نمی‌کنند — ترتیب بصری را درست محاسبه
# می‌کنند. علت واقعی «متن فارسی معکوس» در جای دیگری است: رشته‌هایی که
# اصلاً از تابع F() عبور نکرده بودند — نگاه کنید به Fix #3a پایین‌تر.)
ICON = {
    "person":    "P",
    "vehicle":   "V",
    "plate":     "#",
    "granted":   "OK",
    "denied":    "X",
    "fire":      "FIRE",
    "intrusion": "!",
    "camera":    "CAM",
    "light":     "*",
    "crowd":     "N",
    "manual":    "[M]",
    "auto":      "[A]",
    "moon":      "(-)",
}


# ─── تم بصری یکپارچه ────────────────────────────────────────────────────────
# قبلاً هیچ پالت رنگی مرکزی وجود نداشت — هر ویجت رنگ خودش را جدا انتخاب
# می‌کرد، و مهم‌تر: هیچ دکمه/Popup‌ای بافت پیش‌فرض Kivy (خاکستری برجسته‌ی
# دکمه، پوسته‌ی کرم‌رنگ Popup) را پاک نکرده بود — یعنی حتی با دادن رنگ،
# آن بافت پیش‌فرض هنوز زیرش دیده می‌شد. THEME زیر پالت مرکزی است؛ توابع
# کمکی (btn/inp) و ThemedPopup این پالت را به‌صورت یکدست روی کل برنامه
# اعمال می‌کنند.
THEME = {
    "bg":          (0.06, 0.07, 0.10, 1),   # پس‌زمینه‌ی اصلی پنجره
    "surface":     (0.10, 0.11, 0.16, 1),   # سطح پنل‌ها/Popup
    "surface_alt": (0.13, 0.15, 0.21, 1),   # سطح کمی روشن‌تر (نوار عنوان و...)
    "border":      (0.22, 0.25, 0.32, 1),
    "text":        (0.92, 0.94, 0.98, 1),
    "text_dim":    (0.62, 0.66, 0.74, 1),
    "accent":      (0.20, 0.55, 0.85, 1),   # آبی — دکمه‌های اصلی/انتخاب
    "accent_dim":  (0.15, 0.40, 0.62, 1),
    "success":     (0.16, 0.60, 0.35, 1),
    "danger":      (0.75, 0.20, 0.20, 1),
    "danger_dim":  (0.55, 0.15, 0.15, 1),
    "warn":        (0.85, 0.55, 0.15, 1),
    "neutral":     (0.20, 0.21, 0.27, 1),   # دکمه‌ی خنثی/غیرفعال
}

Window.clearcolor = THEME["bg"]


# ─── helpers ───
def F(text): return fa(text) if text else ""

def lbl(text, fs=14, color=(1,1,1,1), h=32, **kw):
    return Label(text=text, font_name=KIVY_FONT, font_size=fs,
                 color=color, size_hint_y=None, height=h,
                 halign="right", valign="middle", **kw)

def _dim(color, factor=0.72):
    """نسخه‌ی تیره‌تر یک رنگ — برای حالت press دکمه استفاده می‌شود."""
    r, g, b = color[0] * factor, color[1] * factor, color[2] * factor
    a = color[3] if len(color) > 3 else 1
    return (r, g, b, a)

def inp(hint="", text="", rtl=False, pw=False):
    return TextInput(
        hint_text=hint, text=text, password=pw,
        font_name=KIVY_FONT, font_size=14,
        multiline=False, write_tab=False,
        size_hint_y=None, height=40, padding=[8, 8],
        halign="right" if rtl else "left",
        # Fix: قبلاً TextInput رنگ پس‌زمینه‌ی سفید پیش‌فرض Kivy را داشت —
        # با تم تیره‌ی بقیه‌ی برنامه کاملاً ناهماهنگ (یک جعبه‌ی روشن روی
        # پس‌زمینه‌ی تیره). حالا با پالت THEME هماهنگ است.
        background_color=THEME["surface_alt"],
        foreground_color=THEME["text"],
        cursor_color=THEME["accent"],
        hint_text_color=THEME["text_dim"],
        padding_y=[10, 10],
    )

def btn(text, color=(0.25,0.25,0.25,1), w=None, h=None, **kw):
    kw.setdefault("font_size", 14)
    # Fix: قبلاً background_normal پاک نمی‌شد، یعنی بافت پیش‌فرض دکمه‌ی
    # Kivy (خاکستری با حاشیه‌ی برجسته‌ی شبه-۳بعدی) هنوز زیر رنگ داده‌شده
    # دیده می‌شد — این تنها عامل، بیشتر از هرچیز دیگری، ظاهر برنامه را
    # «قدیمی/جنریک» نشان می‌داد. با background_normal/background_down=''
    # حالا واقعاً یک رنگ تخت مدرن است، و برای حس فشردن، background_down
    # کمی تیره‌تر از حالت عادی است (نه صرفاً همان رنگ).
    b = Button(
        text=text, font_name=KIVY_FONT,
        background_normal="", background_down="",
        background_color=color,
        color=THEME["text"],
        **kw,
    )
    if w: b.size_hint_x = None; b.width = w
    if h: b.size_hint_y = None; b.height = h

    _normal, _down = color, _dim(color)
    def _on_state(inst, state):
        inst.background_color = _down if state == "down" else _normal
    b.bind(state=_on_state)
    return b


# ─── ویجت‌های دوزبانه ───
class FaLabel(Label):
    def __init__(self, fa_text="", en_text="", lang="fa", **kw):
        self._fa, self._en = fa_text, en_text
        kw.setdefault("font_name", KIVY_FONT)
        kw.setdefault("font_size", 14)
        super().__init__(text=F(fa_text) if lang=="fa" else en_text, **kw)
    def set_lang(self, lang):
        self.text = F(self._fa) if lang=="fa" else self._en
    def set_texts(self, fa_text, en_text, lang):
        self._fa, self._en = fa_text, en_text
        self.set_lang(lang)

class FaButton(Button):
    def __init__(self, fa_text="", en_text="", lang="fa", **kw):
        self._fa, self._en = fa_text, en_text
        kw.setdefault("font_name", KIVY_FONT)
        kw.setdefault("font_size", 14)
        super().__init__(text=F(fa_text) if lang=="fa" else en_text, **kw)
    def set_lang(self, lang):
        self.text = F(self._fa) if lang=="fa" else self._en



# ══════════════════════════════════════════════
# تایید حذف
# ══════════════════════════════════════════════
class ThemedPopup(Popup):
    """
    Popup پایه با تم تیره. قبلاً هیچ‌کدام از Popup های برنامه رنگ
    پس‌زمینه/جداکننده را تنظیم نمی‌کردند، یعنی همه با پوسته‌ی پیش‌فرض
    کرم‌رنگ Kivy (که برای تم روشن طراحی شده) نمایش داده می‌شدند — درست
    وسط یک برنامه‌ی کاملاً تیره، این ناهماهنگی بصری بدجور به چشم می‌آمد.
    هر Popup در برنامه باید از این کلاس ارث‌بری کند، نه مستقیم از Popup.
    """
    def __init__(self, **kw):
        kw.setdefault("separator_color", THEME["accent"])
        kw.setdefault("title_color", THEME["text"])
        kw.setdefault("background", "")            # پوسته‌ی پیش‌فرض کرم‌رنگ حذف می‌شود
        kw.setdefault("background_color", THEME["surface"])
        super().__init__(**kw)


class ConfirmDeletePopup(ThemedPopup):
    def __init__(self, cam_id, cam_name, lang, on_confirm, **kw):
        super().__init__(**kw)
        self.title = F("تایید حذف") if lang=="fa" else "Confirm Delete"
        self.title_font = KIVY_FONT
        self.size_hint = (0.75, 0.28)
        box = BoxLayout(orientation="vertical", spacing=12, padding=15)
        msg = F(f'دوربین "{cam_name}" حذف شود؟') if lang=="fa" \
              else f'Delete camera "{cam_name}"?'
        box.add_widget(lbl(msg, fs=14, h=36))
        brow = BoxLayout(size_hint_y=None, height=44, spacing=10)
        b_yes = btn(F("بله، حذف") if lang=="fa" else "Yes, Delete", color=(0.7,0.1,0.1,1))
        b_no  = btn(F("انصراف")   if lang=="fa" else "Cancel",      color=(0.2,0.2,0.2,1))
        b_yes.bind(on_press=lambda *_: (on_confirm(), self.dismiss()))
        b_no.bind(on_press=self.dismiss)
        brow.add_widget(b_yes); brow.add_widget(b_no)
        box.add_widget(brow)
        self.content = box


class ConfirmActionPopup(ThemedPopup):
    """
    نسخه‌ی عمومی ConfirmDeletePopup برای هر عمل مخرب/برگشت‌ناپذیر دیگر
    (نه فقط حذف دوربین) — مثلاً پاک‌کردن کلیپ‌ها و تاریخچه.
    """
    def __init__(self, message_fa, message_en, lang, on_confirm,
                 confirm_label_fa="بله، پاک کن", confirm_label_en="Yes, Clear", **kw):
        super().__init__(**kw)
        self.title = F("تایید") if lang == "fa" else "Confirm"
        self.title_font = KIVY_FONT
        self.size_hint = (0.75, 0.28)
        box = BoxLayout(orientation="vertical", spacing=12, padding=15)
        msg = F(message_fa) if lang == "fa" else message_en
        box.add_widget(lbl(msg, fs=14, h=36))
        brow = BoxLayout(size_hint_y=None, height=44, spacing=10)
        b_yes = btn(F(confirm_label_fa) if lang == "fa" else confirm_label_en, color=(0.7, 0.1, 0.1, 1))
        b_no  = btn(F("انصراف") if lang == "fa" else "Cancel", color=(0.2, 0.2, 0.2, 1))
        b_yes.bind(on_press=lambda *_: (on_confirm(), self.dismiss()))
        b_no.bind(on_press=self.dismiss)
        brow.add_widget(b_yes); brow.add_widget(b_no)
        box.add_widget(brow)
        self.content = box


# ══════════════════════════════════════════════
# فرم افزودن / ویرایش دوربین
# ══════════════════════════════════════════════
# ─── تعریف رویدادها و نام‌های دوزبانه برای فرم ───────────────────────────────
_DETECTION_EVENTS = [
    # (event_key, fa_name, en_name)
    ("PERSON_DETECTED",  "تشخیص انسان",        "Person Detected"),
    ("VEHICLE_DETECTED", "تشخیص خودرو",        "Vehicle Detected"),
    ("PLATE_DETECTED",   "تشخیص پلاک",         "Plate Detected"),
    ("ACCESS_GRANTED",   "پلاک مجاز",           "Access Granted"),
    ("INTRUSION",        "ورود غیرمجاز",        "Intrusion"),
    ("FIRE_DETECTED",    "تشخیص آتش / دود",    "Fire / Smoke"),
    ("FALL_DETECTED",    "تشخیص سقوط",          "Fall Detected"),
]

_DET_TYPES = [
    # (key, fa_name, en_name, available_now)
    # available_now=False → نمایش می‌شود، غیرفعال (disabled) و با رنگ خاکستری (برای آینده)
    #
    # نکته: "fire" واقعاً پیاده‌سازی و در DETECTOR_MAP موجود است
    # (detection/fire_detector.py) — قبلاً این‌جا اشتباهاً available=False
    # بود که باعث می‌شد در UI «به‌زودی» نشان داده شود با اینکه فعال بود.
    #
    # نکته: "intrusion" اصلاً یک نوع تشخیص مستقل نیست — یک فیلتر ROI روی
    # خروجی تشخیص «person» است (فیلد جدای intrusion_enabled/roi_polygon
    # در camera_pipeline.py). بنابراین اصلاً نباید در این لیست باشد؛ اگر در
    # detection_type ذخیره شود، هیچ detectorی برایش وجود ندارد.
    # برای فعال کردنش باید از ویرایشگر ROI استفاده شود، نه این تیک‌باکس.
    # نکته: "crowd" هم مثل "intrusion" یک detection_type مستقل نیست —
    # شمارش افراد از قبل به‌صورت یک مکانیزم جدا (CentroidTracker +
    # people_count_enabled) پیاده‌سازی شده و حالا یک چک‌باکس اختصاصی
    # («فعال کردن شمارش افراد») در همین فرم دارد، نه یک تیک این‌جا.
    #
    # نکته: "fall" حالا واقعاً پیاده‌سازی شده (detection/fall_detector.py،
    # YOLOv8-Pose + تایید زمانی) — دیگر «به‌زودی» نیست.
    ("person",    "انسان",          "Person",       True),
    ("vehicle",   "خودرو",          "Vehicle",      True),
    ("yolo",      "YOLO",            "YOLO",         True),
    ("fire",      "آتش / دود",      "Fire / Smoke", True),
    ("fall",      "سقوط",           "Fall",         True),
]

_VALID_GPIO = {0, 5, 6, 7, 8, 12, 13, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27}
_GPIO_HINT  = "BCM: 0=غیرفعال  17,27,22,23,24,25,8,7,12,16,20,21,5,6,13,19,26"


class OutputRow(BoxLayout):
    """یک ردیف خروجی GPIO در فرم — رویداد + پین + مدت + حذف."""
    def __init__(self, cfg: dict, lang: str, on_delete, **kw):
        super().__init__(orientation="horizontal", size_hint_y=None,
                         height=46, spacing=4, **kw)
        self.lang = lang
        fa = lang == "fa"

        # Spinner رویداد
        ev_names = [e[1 if fa else 2] for e in _DETECTION_EVENTS]
        ev_keys  = [e[0] for e in _DETECTION_EVENTS]
        cur_ev   = cfg.get("event", "PERSON_DETECTED")
        cur_name = ev_names[ev_keys.index(cur_ev)] if cur_ev in ev_keys else ev_names[0]

        self.spin_ev = Spinner(
            values=ev_names, text=F(cur_name) if fa else cur_name,
            font_name=KIVY_FONT, font_size=11,
            size_hint=(0.38, 1),
        )

        # لیبل GPIO
        self.add_widget(Label(
            text=F("پین:") if fa else "Pin:", font_name=KIVY_FONT,
            font_size=11, size_hint=(None, 1), width=30,
        ))

        # TextInput پین
        self.inp_pin = TextInput(
            text=str(cfg.get("gpio_pin", 0)),
            font_name=KIVY_FONT, font_size=13,
            multiline=False, size_hint=(0.14, 1),
            halign="center", padding=[4, 8],
        )

        # لیبل مدت
        self.add_widget(Label(
            text=F("مدت:") if fa else "Dur:", font_name=KIVY_FONT,
            font_size=11, size_hint=(None, 1), width=32,
        ))

        # TextInput مدت
        self.inp_dur = TextInput(
            text=str(cfg.get("duration", 120)),
            font_name=KIVY_FONT, font_size=13,
            multiline=False, size_hint=(0.14, 1),
            halign="center", padding=[4, 8],
        )

        # لیبل ثانیه
        self.add_widget(Label(
            text=F("ث") if fa else "s", font_name=KIVY_FONT,
            font_size=10, size_hint=(None, 1), width=14,
        ))

        # دکمه حذف
        b_del = Button(
            text="X", font_name=KIVY_FONT, font_size=14,
            size_hint=(None, 1), width=34,
            background_color=(0.6, 0.1, 0.1, 1),
        )
        b_del.bind(on_press=lambda *_: on_delete(self))

        self.add_widget(self.spin_ev)
        self.add_widget(self.inp_pin)
        self.add_widget(self.inp_dur)
        self.add_widget(b_del)

    def get_event_key(self) -> str:
        fa    = self.lang == "fa"
        names = [e[1 if fa else 2] for e in _DETECTION_EVENTS]
        keys  = [e[0] for e in _DETECTION_EVENTS]
        cur   = self.spin_ev.text
        try:
            idx = names.index(cur)
        except ValueError:
            # پیدا کردن بر اساس نام فارسی یا انگلیسی (بعد از تغییر زبان)
            for i, ev in enumerate(_DETECTION_EVENTS):
                if cur in (ev[1], ev[2], F(ev[1])):
                    return keys[i]
            return "PERSON_DETECTED"
        return keys[idx]

    def to_dict(self) -> dict:
        try:
            pin = int(self.inp_pin.text.strip())
        except ValueError:
            pin = 0
        try:
            dur = int(self.inp_dur.text.strip())
        except ValueError:
            dur = 120
        fa = self.lang == "fa"
        ev_key = self.get_event_key()
        ev_info = next((e for e in _DETECTION_EVENTS if e[0] == ev_key), _DETECTION_EVENTS[0])
        return {
            "label":    ev_info[1] if fa else ev_info[2],
            "event":    ev_key,
            "gpio_pin": pin,
            "duration": dur,
            "schedule": ev_key in ("PERSON_DETECTED", "VEHICLE_DETECTED"),
        }


class LineEditorWidget(Widget):
    """
    نمایش یک فریم دوربین + یک خط افقی قابل‌کشیدن (drag با لمس/ماوس) برای
    تعیین موقعیت خط شمارش افراد. مختصات نهایی به فضای تشخیص (320x240،
    همان چیزی که camera_pipeline.py برای people_count_line_y انتظار دارد)
    تبدیل می‌شود، نه پیکسل واقعی نمایش (که می‌تواند هر اندازه‌ای باشد).
    """
    def __init__(self, frame, initial_line_y_det: int, det_h: int = 240, **kw):
        super().__init__(**kw)
        self.det_h = det_h
        self.frame_h, self.frame_w = frame.shape[:2]
        self._init_line_y_det = initial_line_y_det
        self.line_y_widget = None  # بعد از اولین _redraw مقداردهی می‌شود

        buf = cv2.flip(frame, 0).tobytes()
        self._texture = Texture.create(size=(self.frame_w, self.frame_h), colorfmt="bgr")
        self._texture.blit_buffer(buf, colorfmt="bgr", bufferfmt="ubyte")

        with self.canvas:
            Color(1, 1, 1, 1)
            self._img_rect = Rectangle(texture=self._texture, pos=self.pos, size=self.size)
            Color(0, 1, 1, 1)   # فیروزه‌ای پررنگ — روی اکثر صحنه‌ها قابل‌دیدن است
            self._line = Line(points=[0, 0, 0, 0], width=2)

        self.bind(pos=self._redraw, size=self._redraw)

    def _redraw(self, *_):
        self._img_rect.pos = self.pos
        self._img_rect.size = self.size
        if self.size[1] <= 0:
            return
        if self.line_y_widget is None:
            frac_from_top = self._init_line_y_det / self.det_h
            self.line_y_widget = self.pos[1] + self.size[1] * (1 - frac_from_top)
        self._line.points = [
            self.pos[0], self.line_y_widget,
            self.pos[0] + self.size[0], self.line_y_widget,
        ]

    def on_touch_down(self, touch):
        if self.collide_point(*touch.pos):
            touch.grab(self)
            self.line_y_widget = touch.y
            self._redraw()
            return True
        return super().on_touch_down(touch)

    def on_touch_move(self, touch):
        if touch.grab_current is self:
            y = max(self.pos[1], min(self.pos[1] + self.size[1], touch.y))
            self.line_y_widget = y
            self._redraw()
            return True
        return super().on_touch_move(touch)

    def on_touch_up(self, touch):
        if touch.grab_current is self:
            touch.ungrab(self)
            return True
        return super().on_touch_up(touch)

    def get_line_y_det(self) -> int:
        """موقعیت فعلی خط را به مختصات تشخیص (320x240) تبدیل می‌کند."""
        if self.line_y_widget is None or self.size[1] <= 0:
            return self._init_line_y_det
        frac_from_top = 1 - ((self.line_y_widget - self.pos[1]) / self.size[1])
        return int(round(max(0, min(1, frac_from_top)) * self.det_h))


class PeopleCountLineEditorPopup(ThemedPopup):
    """
    ویرایشگر بصری خط شمارش افراد — جایگزین ویرایش دستی people_count_line_y
    در cameras.json. یک فریم زنده از دوربین می‌گیرد، خط را روی آن قابل‌کشیدن
    نمایش می‌دهد، و موقعیت نهایی را به مختصات تشخیص تبدیل می‌کند.
    """
    def __init__(self, frame, current_line_y_det, lang, on_save, **kw):
        super().__init__(**kw)
        fa = lang == "fa"
        self.title = F("ویرایش خط شمارش افراد") if fa else "Edit People-Counting Line"
        self.title_font = KIVY_FONT
        self.size_hint = (0.92, 0.9)
        self.on_save_line = on_save

        outer = BoxLayout(orientation="vertical", spacing=8, padding=10)
        outer.add_widget(lbl(
            F("خط را با کشیدن (لمس یا ماوس) به محل موردنظر جابه‌جا کنید. "
              "عبور شخص از این خط شمارش می‌شود.") if fa
            else "Drag the line to the desired position. A person crossing "
                 "it will be counted.",
            fs=12, h=40,
        ))

        frame_h, frame_w = frame.shape[:2]
        self._aspect = frame_w / max(1, frame_h)

        self._display_container = AnchorLayout()
        self.editor = LineEditorWidget(frame, current_line_y_det, det_h=240)
        self.editor.size_hint = (None, None)
        self._display_container.add_widget(self.editor)
        outer.add_widget(self._display_container)

        brow = BoxLayout(size_hint_y=None, height=48, spacing=10)
        b_save   = btn(F("ذخیره") if fa else "Save",   color=(0.1, 0.55, 0.2, 1))
        b_cancel = btn(F("انصراف") if fa else "Cancel", color=(0.4, 0.1, 0.1, 1))
        b_save.bind(on_press=self._save)
        b_cancel.bind(on_press=self.dismiss)
        brow.add_widget(b_save)
        brow.add_widget(b_cancel)
        outer.add_widget(brow)

        self.content = outer
        self.bind(on_open=self._fit_editor_size)

    def _fit_editor_size(self, *_):
        avail_w, avail_h = self._display_container.size
        if avail_w <= 0 or avail_h <= 0:
            avail_w, avail_h = 800, 450
        target_w = avail_w
        target_h = target_w / self._aspect
        if target_h > avail_h:
            target_h = avail_h
            target_w = target_h * self._aspect
        self.editor.size = (target_w, target_h)
        self.editor._redraw()

    def _save(self, *_):
        self.on_save_line(self.editor.get_line_y_det())
        self.dismiss()


class CameraFormPopup(ThemedPopup):
    """
    فرم ویرایش / افزودن دوربین — بازطراحی کامل:
    - تیک‌باکس نوع تشخیص (می‌توان چند نوع انتخاب کرد)
    - جدول خروجی‌های GPIO: هر ردیف یک رویداد → یک پین → مدت
    - دکمه افزودن خروجی جدید
    """
    def __init__(self, cameras, lang, on_save_cb, cam_id=None, frame_getter=None, **kw):
        super().__init__(**kw)
        self.cameras    = cameras
        self.lang       = lang
        self.cam_id     = cam_id
        self.on_save_cb = on_save_cb
        self.frame_getter = frame_getter   # callable(cam_id) -> np.ndarray|None، برای ویرایشگر بصری خط
        self.is_new     = cam_id is None
        cfg = cameras.get(cam_id, {}) if cam_id else {}
        fa  = lang == "fa"

        self.title = (F("افزودن دوربین جدید") if fa else "Add New Camera")                      if self.is_new else                      (F(f"ویرایش دوربین {cam_id}") if fa else f"Edit Camera {cam_id}")
        self.title_font = KIVY_FONT
        self.size_hint  = (0.93, 0.92)

        # ─── scroll کل محتوا ─────────────────────────────────────────────
        scroll = ScrollView()
        self._main = BoxLayout(orientation="vertical", spacing=10,
                               padding=12, size_hint_y=None)
        self._main.bind(minimum_height=self._main.setter("height"))
        scroll.add_widget(self._main)

        # ─── بخش ۱: اطلاعات پایه ────────────────────────────────────────
        self._add_section(F("اطلاعات پایه") if fa else "Basic Info")

        base = GridLayout(cols=2, spacing=6, size_hint_y=None,
                          row_default_height=42, row_force_default=True)
        base.bind(minimum_height=base.setter("height"))

        def brow(fa_l, en_l, widget):
            base.add_widget(lbl(F(fa_l) if fa else en_l, h=42))
            base.add_widget(widget)

        self.inp_fa  = inp(F("نام فارسی"), cfg.get("name_fa",""), rtl=True)
        self.inp_en  = inp("English name", cfg.get("name_en",""))
        self.inp_ch  = inp("1-16", str(cfg.get("channel", 1)))
        brow("نام فارسی",  "Persian Name", self.inp_fa)
        brow("نام انگلیسی","English Name", self.inp_en)
        brow("شماره کانال","Channel No.",  self.inp_ch)
        self._main.add_widget(base)

        # ─── بخش ۲: نوع تشخیص با تیک‌باکس ──────────────────────────────
        self._add_section(F("نوع تشخیص") if fa else "Detection Type")
        hint = lbl(
            F("(در آینده: تشخیص سقوط)") if fa
            else "(Future: fall detection)",
            fs=10, color=(0.5, 0.7, 0.5, 1), h=22,
        )
        self._main.add_widget(hint)

        # خواندن نوع‌های تشخیص فعلی (ممکن است string یا list باشد)
        raw_det = cfg.get("detection_type", "person")
        cur_dets = raw_det if isinstance(raw_det, list) else [raw_det]

        self._det_checks: dict[str, CheckBox] = {}
        det_grid = GridLayout(cols=2, spacing=4, size_hint_y=None,
                              row_default_height=38, row_force_default=True)
        det_grid.bind(minimum_height=det_grid.setter("height"))

        for key, fa_name, en_name, available in _DET_TYPES:
            is_active = key in cur_dets
            cb = CheckBox(
                # Fix: قبلاً این‌جا حالت active بر اساس cur_dets بدون توجه به
                # available ست می‌شد و کاربر همچنان می‌توانست تیک‌باکس‌های
                # «به‌زودی» را بزند (فقط رنگ خاکستری بود، غیرفعال نبود).
                # این باعث می‌شد نوع‌های تشخیص پیاده‌نشده وارد detection_type
                # شوند و در detection/__init__.py هرکدام یک PersonDetector
                # اضافه (fallback) بسازند — یعنی چند برابر HOG روی هر فریم.
                # حالا چک‌باکس‌های ناموجود هم واقعاً disabled هستند و هم
                # active آن‌ها به‌زور False است، حتی اگر داده‌ی قدیمی
                # (از قبل از این اصلاح) در cameras.json چنین مقداری داشته باشد.
                active=(is_active and available),
                disabled=not available,
                size_hint=(None, 1), width=34,
                color=(0.3, 0.85, 0.5, 1) if available else (0.4, 0.4, 0.4, 1),
            )
            if available:
                cb.bind(active=lambda inst, val, k=key: self._on_det_check(k, val))

            name_txt = (F(fa_name) if fa else en_name)
            if not available:
                name_txt += F(" (به‌زودی)") if fa else " (soon)"

            name_color = (1, 1, 1, 1) if available else (0.5, 0.5, 0.5, 1)
            row_box = BoxLayout(orientation="horizontal", size_hint_y=None, height=38)
            row_box.add_widget(cb)
            row_box.add_widget(Label(
                text=name_txt, font_name=KIVY_FONT, font_size=13,
                halign="right" if fa else "left",
                color=name_color,
            ))
            det_grid.add_widget(row_box)
            det_grid.add_widget(Label(text=""))   # empty second col
            self._det_checks[key] = cb

        self._main.add_widget(det_grid)

        # ─── بخش ۲.۵: شمارش افراد (زیرساختش از قبل در camera_pipeline.py
        # بود — CentroidTracker با خط عبور — ولی هیچ‌جای UI برایش
        # چک‌باکس نداشت، فقط با ویرایش دستی cameras.json قابل‌فعال‌سازی
        # بود. حالا این‌جا در دسترس است. ──────────────────────────────
        self._add_section(F("شمارش افراد") if fa else "People Counting")
        pc_hint = lbl(
            F("با تشخیص YOLO عبور افراد از یک خط افقی شمارش می‌شود. "
              "موقعیت خط را با دکمه‌ی زیر به‌صورت بصری تنظیم کنید.") if fa
            else "Counts people crossing a horizontal line using YOLO detection. "
                 "Set the line position visually with the button below.",
            fs=10, color=(0.55, 0.8, 0.55, 1), h=36,
        )
        self._main.add_widget(pc_hint)

        pc_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=38)
        self.chk_people_count = CheckBox(
            active=cfg.get("people_count_enabled", False),
            size_hint=(None, 1), width=34,
            color=(0.3, 0.85, 0.5, 1),
        )
        pc_row.add_widget(self.chk_people_count)
        pc_row.add_widget(Label(
            text=(F("فعال کردن شمارش افراد") if fa else "Enable people counting"),
            font_name=KIVY_FONT, font_size=13,
            halign="right" if fa else "left",
            color=(1, 1, 1, 1),
        ))
        self._main.add_widget(pc_row)

        # موقعیت فعلی خط (در مختصات تشخیص 320x240) — با ویرایشگر بصری تغییر می‌کند
        self._people_count_line_y = cfg.get("people_count_line_y", 120)

        can_edit_visually = (not self.is_new) and self.frame_getter is not None
        b_edit_line = btn(
            F("ویرایش بصری خط شمارش") if fa else "Edit Counting Line Visually",
            color=(0.15, 0.45, 0.75, 1) if can_edit_visually else (0.3, 0.3, 0.3, 1),
            h=40,
        )
        if can_edit_visually:
            b_edit_line.bind(on_press=self._open_line_editor)
        else:
            b_edit_line.disabled = True
        self._main.add_widget(b_edit_line)
        if not can_edit_visually:
            self._main.add_widget(lbl(
                F("(ابتدا دوربین را ذخیره کنید تا فریم زنده در دسترس باشد)") if fa
                else "(Save the camera first so a live frame is available)",
                fs=10, color=(0.6, 0.6, 0.6, 1), h=20,
            ))

        # ─── بخش ۳: خروجی‌های GPIO ──────────────────────────────────────
        self._add_section(F("خروجی‌های GPIO") if fa else "GPIO Outputs")

        gpio_hint = lbl(
            F(_GPIO_HINT) if fa else _GPIO_HINT.replace("غیرفعال","disabled"),
            fs=10, color=(0.55, 0.8, 0.55, 1), h=22,
        )
        self._main.add_widget(gpio_hint)

        # header ستون‌ها
        hdr = BoxLayout(orientation="horizontal", size_hint_y=None,
                        height=26, spacing=4)
        for txt, sw in [
            (F("رویداد فعال‌ساز") if fa else "Trigger Event",  0.38),
            (F("پین GPIO") if fa else "GPIO Pin",               0.18),
            (F("مدت (ث)") if fa else "Duration(s)",             0.18),
            ("", 0.04),
        ]:
            hdr.add_widget(Label(
                text=txt, font_name=KIVY_FONT, font_size=10,
                size_hint_x=sw, color=(0.6, 0.8, 0.9, 1),
            ))
        self._main.add_widget(hdr)

        # کانتینر ردیف‌های خروجی
        self._outputs_box = BoxLayout(orientation="vertical",
                                      size_hint_y=None, spacing=4)
        self._outputs_box.bind(minimum_height=self._outputs_box.setter("height"))

        # بارگذاری خروجی‌های موجود
        existing_outputs = cfg.get("outputs", [])
        if not existing_outputs:
            # مقدار پیش‌فرض: یک خروجی روشنایی
            existing_outputs = [{
                "event": "PERSON_DETECTED",
                "gpio_pin": cfg.get("light_gpio_pin", 0),
                "duration": cfg.get("light_on_duration", 120),
            }]
        for out_cfg in existing_outputs:
            self._add_output_row(out_cfg)

        self._main.add_widget(self._outputs_box)

        # دکمه افزودن خروجی
        b_add = btn(
            F("+ افزودن خروجی GPIO") if fa else "+ Add GPIO Output",
            color=(0.1, 0.35, 0.55, 1), h=38,
        )
        b_add.size_hint_y = None
        b_add.bind(on_press=lambda *_: self._add_output_row({}))
        self._main.add_widget(b_add)

        # ─── دکمه‌های ذخیره / انصراف ─────────────────────────────────────
        outer = BoxLayout(orientation="vertical", spacing=6)
        outer.add_widget(scroll)
        brow2 = BoxLayout(size_hint_y=None, height=48, spacing=10, padding=[12,0])
        b_save   = btn(F("ذخیره") if fa else "Save",   color=(0.1,0.55,0.2,1))
        b_cancel = btn(F("انصراف") if fa else "Cancel", color=(0.4,0.1,0.1,1))
        b_save.bind(on_press=self._save)
        b_cancel.bind(on_press=self.dismiss)
        brow2.add_widget(b_save)
        brow2.add_widget(b_cancel)
        outer.add_widget(brow2)
        self.content = outer

    # ─── helpers ──────────────────────────────────────────────────────────

    def _add_section(self, title: str):
        self._main.add_widget(Label(
            text=title, font_name=KIVY_FONT, font_size=14,
            size_hint_y=None, height=30,
            color=(0.7, 0.85, 1.0, 1), halign="right",
        ))

    def _open_line_editor(self, *_):
        frame = self.frame_getter(self.cam_id) if self.frame_getter else None
        if frame is None:
            fa = self.lang == "fa"
            Popup(
                title=F("خطا") if fa else "Error",
                content=Label(
                    text=F("فریم زنده‌ای از این دوربین در دسترس نیست.") if fa
                    else "No live frame available from this camera.",
                    font_name=KIVY_FONT, font_size=12,
                ),
                size_hint=(0.7, 0.25), title_font=KIVY_FONT,
            ).open()
            return

        def _on_line_saved(line_y: int):
            self._people_count_line_y = line_y

        PeopleCountLineEditorPopup(
            frame, self._people_count_line_y, self.lang, _on_line_saved,
        ).open()

    def _on_det_check(self, key: str, val: bool):
        """
        multi-select: هر ترکیبی از تیک‌ها مجاز است.
        تنها محدودیت: حداقل یک گزینه باید انتخاب شده باشد.
        """
        if not val:
            # اگر آخرین گزینه هم برداشته می‌شود، دوباره آن را فعال کن
            active_count = sum(1 for cb in self._det_checks.values() if cb.active)
            if active_count == 0:
                self._det_checks[key].active = True

    def _add_output_row(self, cfg: dict):
        row = OutputRow(cfg, self.lang, on_delete=self._del_output_row)
        self._outputs_box.add_widget(row)
        self._outputs_box.height = sum(
            c.height for c in self._outputs_box.children
        ) + 4 * max(0, len(self._outputs_box.children)-1)

    def _del_output_row(self, row: "OutputRow"):
        self._outputs_box.remove_widget(row)

    def _get_det_types(self) -> list[str]:
        """همه نوع‌های تشخیص انتخاب‌شده را به صورت لیست برمی‌گرداند."""
        selected = [k for k, cb in self._det_checks.items() if cb.active]
        return selected if selected else ["yolo"]

    def _get_outputs(self) -> list[dict]:
        return [child.to_dict() for child in reversed(self._outputs_box.children)]

    # ─── ذخیره ────────────────────────────────────────────────────────────

    def _save(self, *_):
        fa = self.lang == "fa"
        errors = []
        try:
            name_fa = self.inp_fa.text.strip() or "دوربین"
            name_en = self.inp_en.text.strip() or "Camera"
            channel = int(self.inp_ch.text.strip())
        except ValueError:
            errors.append(F("مقادیر عددی نامعتبر") if fa else "Invalid numbers")

        if not errors and not (1 <= channel <= 64):
            errors.append(F("شماره کانال باید بین ۱ تا ۶۴ باشد") if fa
                          else "Channel must be 1–64")

        det_types = self._get_det_types()
        # برای سازگاری با ساختار قدیم: اگر فقط یک نوع، string؛ اگر چند نوع، list
        det_type = det_types[0] if len(det_types) == 1 else det_types
        outputs  = self._get_outputs()

        # جمع‌آوری پین‌های استفاده‌شده توسط سایر دوربین‌ها (مورد ۹)
        other_pins: set[int] = set()
        for cid, ccfg in self.cameras.items():
            if cid == self.cam_id:
                continue
            for out_cfg in ccfg.get("outputs", []):
                p = out_cfg.get("gpio_pin", 0)
                if p != 0:
                    other_pins.add(p)
            old_pin = ccfg.get("light_gpio_pin", 0)
            if old_pin:
                other_pins.add(old_pin)

        seen_pins: set[int] = set()
        for out in outputs:
            pin = out.get("gpio_pin", 0)
            dur = out.get("duration", 0)
            if pin != 0 and pin not in _VALID_GPIO:
                errors.append(f"{'پین نامعتبر' if fa else 'Invalid pin'}: {pin}")
            elif pin != 0 and pin in other_pins:
                errors.append(f"{'پین در حال استفاده توسط دوربین دیگر' if fa else 'Pin already used by another camera'}: {pin}")
            elif pin != 0 and pin in seen_pins:
                errors.append(f"{'پین تکراری در همین دوربین' if fa else 'Duplicate pin in this camera'}: {pin}")
            if pin != 0:
                seen_pins.add(pin)
            if dur <= 0:
                errors.append(F("مدت باید بیشتر از صفر باشد") if fa
                              else "Duration must be > 0")

        if errors:
            Popup(
                title=F("خطا") if fa else "Error",
                content=Label(text="\n".join(errors), font_name=KIVY_FONT,
                              font_size=12),
                size_hint=(0.75, 0.3),
                title_font=KIVY_FONT,
            ).open()
            return

        # تبدیل outputs به فیلد light_on_duration (backward compat)
        first_dur = outputs[0]["duration"] if outputs else 120

        if self.is_new:
            gpio_pin = outputs[0]["gpio_pin"] if outputs else 0
            self.cameras, new_id = add_camera(
                self.cameras, name_fa, name_en, channel,
                det_type, gpio_pin, first_dur)
            self.cameras[new_id]["outputs"] = outputs
            self.cameras[new_id]["people_count_enabled"] = self.chk_people_count.active
            self.cameras[new_id]["people_count_line_y"] = self._people_count_line_y
            save_cameras(self.cameras)
            self.on_save_cb(self.cameras, new_id, is_new=True)
        else:
            self.cameras[self.cam_id].update({
                "name_fa":              name_fa,
                "name_en":              name_en,
                "channel":              channel,
                "detection_type":       det_type,
                "light_on_duration":    first_dur,
                "light_gpio_pin":       outputs[0]["gpio_pin"] if outputs else 0,
                "outputs":              outputs,
                "people_count_enabled": self.chk_people_count.active,
                "people_count_line_y":  self._people_count_line_y,
            })
            save_cameras(self.cameras)
            self.on_save_cb(self.cameras, self.cam_id, is_new=False)
        self.dismiss()


# ══════════════════════════════════════════════
# صفحه اصلی تنظیمات — دو تب
# ══════════════════════════════════════════════
class CameraSettingsPopup(ThemedPopup):
    def __init__(self, cameras, net, lang, on_close_cb, frame_getter=None, **kw):
        super().__init__(**kw)
        self.cameras = cameras
        self.net = net
        self.lang = lang
        self.on_close_cb = on_close_cb
        self.frame_getter = frame_getter

        self.title = F("تنظیمات") if lang=="fa" else "Settings"
        self.title_font = KIVY_FONT
        self.size_hint = (0.93, 0.92)

        outer = BoxLayout(orientation="vertical", spacing=6, padding=8)

        # ─── تب‌ها ───
        tab_row = BoxLayout(size_hint_y=None, height=44, spacing=4)
        self.btn_tab_cams = btn(
            F("[CAM] دوربین‌ها") if lang=="fa" else "[CAM] Cameras",
            color=(0.15, 0.45, 0.75, 1),
        )
        self.btn_tab_net = btn(
            F("[NET] شبکه و RTSP") if lang=="fa" else "[NET] Network & RTSP",
            color=(0.25, 0.25, 0.25, 1),
        )
        self.btn_tab_sys = btn(
            F("[SYS] سیستم") if lang == "fa" else "[SYS] System",
            color=(0.25, 0.25, 0.25, 1),
        )
        self.btn_tab_cams.bind(on_press=lambda *_: self._show_tab("cameras"))
        self.btn_tab_net.bind(on_press=lambda *_: self._show_tab("network"))
        self.btn_tab_sys.bind(on_press=lambda *_: self._show_tab("system"))
        tab_row.add_widget(self.btn_tab_cams)
        tab_row.add_widget(self.btn_tab_net)
        tab_row.add_widget(self.btn_tab_sys)
        outer.add_widget(tab_row)

        # ─── محتوای تب دوربین‌ها ───
        self.panel_cameras = self._build_cameras_panel()

        # ─── محتوای تب شبکه ───
        self.panel_network = self._build_network_panel()

        # ─── محتوای تب سیستم ───
        self.panel_system = self._build_system_panel()

        self.active_panel = self.panel_cameras
        outer.add_widget(self.active_panel)

        # ─── دکمه بستن ───
        b_close = btn(
            F("بستن") if lang=="fa" else "Close",
            color=(0.15, 0.15, 0.15, 1), h=46,
        )
        b_close.bind(on_press=lambda *_: (self.on_close_cb(self.cameras, self.net), self.dismiss()))
        outer.add_widget(b_close)

        self.outer = outer
        self.content = outer

    # ── تب‌گردی ──
    def _show_tab(self, tab):
        self.outer.remove_widget(self.active_panel)
        # دکمه‌های تب را highlight کن
        panels = {
            "cameras": (self.panel_cameras, self.btn_tab_cams),
            "network": (self.panel_network, self.btn_tab_net),
            "system":  (self.panel_system, self.btn_tab_sys),
        }
        all_buttons = [self.btn_tab_cams, self.btn_tab_net, self.btn_tab_sys]
        self.active_panel, active_btn = panels[tab]
        for b in all_buttons:
            b.background_color = (0.15, 0.45, 0.75, 1) if b is active_btn else (0.25, 0.25, 0.25, 1)
        # panel را قبل از دکمه بستن اضافه کن
        self.outer.add_widget(self.active_panel, index=1)

    # ── پنل دوربین‌ها ──
    def _build_cameras_panel(self):
        panel = BoxLayout(orientation="vertical", spacing=5)
        b_add = btn(
            F("+ افزودن دوربین") if self.lang=="fa" else "+ Add Camera",
            color=(0.1,0.5,0.2,1), h=44,
        )
        b_add.bind(on_press=self._open_add)
        panel.add_widget(b_add)

        scroll = ScrollView()
        self.list_grid = GridLayout(cols=1, spacing=3, size_hint_y=None)
        self.list_grid.bind(minimum_height=self.list_grid.setter("height"))
        self._rebuild_list()
        scroll.add_widget(self.list_grid)
        panel.add_widget(scroll)
        return panel

    def _rebuild_list(self):
        self.list_grid.clear_widgets()
        for cam_id in sorted(self.cameras.keys()):
            cfg = self.cameras[cam_id]
            row = BoxLayout(size_hint_y=None, height=56, spacing=5)

            row.add_widget(lbl(str(cfg["channel"]), fs=12,
                               color=(0.5,0.5,0.5,1), h=56, size_hint_x=0.07))

            name_box = BoxLayout(orientation="vertical", spacing=1)
            name_box.add_widget(Label(text=F(cfg["name_fa"]), font_name=KIVY_FONT,
                                      font_size=14, halign="right", valign="middle"))
            name_box.add_widget(Label(text=cfg["name_en"], font_name=KIVY_FONT,
                                      font_size=11, color=(0.6,0.6,0.6,1)))
            row.add_widget(name_box)

            b_edit = btn(F("ویرایش") if self.lang=="fa" else "Edit",
                         color=(0.2,0.42,0.72,1), size_hint_x=0.18)
            b_del  = btn(F("حذف")    if self.lang=="fa" else "Del",
                         color=(0.65,0.1,0.1,1),  size_hint_x=0.15)
            b_edit.bind(on_press=lambda _, cid=cam_id: self._open_edit(cid))
            b_del.bind(on_press=lambda  _, cid=cam_id: self._confirm_delete(cid))
            row.add_widget(b_edit); row.add_widget(b_del)
            self.list_grid.add_widget(row)

    # ── پنل شبکه ──
    def _build_network_panel(self):
        panel = BoxLayout(orientation="vertical", spacing=6, padding=[0,4,0,0])

        # اطلاعات دستگاه
        panel.add_widget(lbl(
            F("── اطلاعات DVR/NVR ──") if self.lang=="fa" else "── DVR/NVR Info ──",
            fs=13, color=(0.5,0.85,1,1), h=28,
        ))
        g = GridLayout(cols=2, spacing=6, size_hint_y=None,
                       row_default_height=42, row_force_default=True)
        g.bind(minimum_height=g.setter("height"))

        def row(fa_l, en_l, widget):
            g.add_widget(lbl(F(fa_l) if self.lang=="fa" else en_l, fs=13, h=42))
            g.add_widget(widget)

        self.n_host = inp("IP", self.net.get("host",""))
        self.n_port = inp("554", str(self.net.get("port",554)))
        self.n_user = inp("admin", self.net.get("username",""))
        self.n_pass = inp("", self.net.get("password",""), pw=True)
        row("آدرس IP",   "IP Address", self.n_host)
        row("پورت",      "Port",       self.n_port)
        row("نام کاربری","Username",   self.n_user)
        row("رمز عبور",  "Password",   self.n_pass)
        panel.add_widget(g)

        # الگوی RTSP
        panel.add_widget(lbl(
            F("── الگوی RTSP ──") if self.lang=="fa" else "── RTSP Template ──",
            fs=13, color=(0.5,0.85,1,1), h=28,
        ))
        panel.add_widget(lbl(
            F("سازنده دوربین:") if self.lang=="fa" else "Camera Brand:",
            fs=12, color=(0.75,0.75,0.75,1), h=24,
        ))
        self.n_spin = Spinner(
            values=TEMPLATE_NAMES,
            text=self.net.get("rtsp_template","custom"),
            font_name=KIVY_FONT, font_size=13,
            size_hint_y=None, height=42,
        )
        self.n_spin.bind(text=self._on_template)
        panel.add_widget(self.n_spin)

        panel.add_widget(lbl(
            F("مسیر RTSP — از {channel} برای شماره کانال استفاده کنید:") if self.lang=="fa"
            else "RTSP Path — use {channel} for channel number:",
            fs=11, color=(0.7,0.7,0.7,1), h=24,
        ))
        self.n_path = inp("{channel}", self.net.get("rtsp_path",""))
        self.n_path.bind(text=lambda *_: self._update_preview())
        panel.add_widget(self.n_path)

        # پیش‌نمایش
        panel.add_widget(lbl(
            F("پیش‌نمایش (کانال ۱):") if self.lang=="fa" else "Preview (ch 1):",
            fs=11, color=(0.7,0.7,0.7,1), h=22,
        ))
        self.n_preview = lbl("", fs=11, color=(0.5,1,0.5,1), h=26)
        for w in (self.n_host, self.n_port, self.n_user, self.n_pass, self.n_path):
            w.bind(text=lambda *_: self._update_preview())
        self._update_preview()
        panel.add_widget(self.n_preview)

        # ─── بخش Telegram ──────────────────────────────────────────────
        panel.add_widget(lbl(
            F("── اعلان‌رسانی Telegram ──") if self.lang=="fa" else "── Telegram Notifications ──",
            fs=13, color=(0.5,0.85,1,1), h=28,
        ))
        panel.add_widget(lbl(
            F("توکن Bot (از @BotFather بگیرید):") if self.lang=="fa"
            else "Bot Token (from @BotFather):",
            fs=11, color=(0.7,0.7,0.7,1), h=22,
        ))
        self.n_tg_token = inp("7xxx:AAA...", self.net.get("telegram_token", ""))
        panel.add_widget(self.n_tg_token)
        panel.add_widget(lbl(
            F("Chat ID (شناسه کاربر یا گروه):") if self.lang=="fa" else "Chat ID (user or group):",
            fs=11, color=(0.7,0.7,0.7,1), h=22,
        ))
        self.n_tg_chat = inp("123456789", self.net.get("telegram_chat_id", ""))
        panel.add_widget(self.n_tg_chat)
        panel.add_widget(lbl(
            F("(خالی = غیرفعال  |  رویدادها: نفوذ، آتش، رد دسترسی، قطع اتصال)") if self.lang=="fa"
            else "(Empty = disabled  |  Events: intrusion, fire, access denied, disconnect)",
            fs=10, color=(0.5,0.6,0.5,1), h=22,
        ))

        # دکمه ذخیره شبکه
        b_save_net = btn(
            F("ذخیره تنظیمات شبکه") if self.lang=="fa" else "Save Network Settings",
            color=(0.1,0.5,0.2,1), h=46,
        )
        b_save_net.bind(on_press=self._save_network)
        panel.add_widget(b_save_net)
        return panel

    # ── پنل سیستم (نگهداری/پاک‌سازی) ──
    def _build_system_panel(self):
        panel = BoxLayout(orientation="vertical", spacing=8, padding=[0, 4, 0, 0])

        panel.add_widget(lbl(
            F("── نگهداری و پاک‌سازی ──") if self.lang == "fa" else "── Maintenance & Cleanup ──",
            fs=13, color=(0.5, 0.85, 1, 1), h=28,
        ))
        panel.add_widget(lbl(
            F("این عمل تمام کلیپ‌های ویدئویی ذخیره‌شده (پوشه‌ی clips/) و تمام "
              "تاریخچه‌ی رویدادها (لیست Events) را برای همیشه پاک می‌کند. "
              "قابل بازگشت نیست.") if self.lang == "fa"
            else "This permanently deletes all saved video clips (clips/ folder) "
                 "and all event history (Events list). This cannot be undone.",
            fs=11, color=(0.75, 0.75, 0.75, 1), h=70,
        ))

        self.lbl_clear_status = lbl("", fs=12, color=(0.4, 0.9, 0.4, 1), h=24)

        b_clear = btn(
            F("پاک‌کردن همه‌ی کلیپ‌ها و تاریخچه") if self.lang == "fa" else "Clear All Clips & History",
            color=(0.7, 0.15, 0.15, 1), h=46,
        )
        b_clear.bind(on_press=self._confirm_clear_clips)
        panel.add_widget(b_clear)
        panel.add_widget(self.lbl_clear_status)

        # ─── حداکثر حجم مجاز برای کلیپ‌ها (حذف خودکار قدیمی‌ترین‌ها) ───────
        panel.add_widget(lbl(
            F("── حداکثر حجم ذخیره‌سازی کلیپ‌ها ──") if self.lang == "fa"
            else "── Maximum Clip Storage Size ──",
            fs=13, color=(0.5, 0.85, 1, 1), h=28,
        ))
        panel.add_widget(lbl(
            F("وقتی حجم کل پوشه‌ی clips از این مقدار بیشتر شود، قدیمی‌ترین "
              "کلیپ‌ها خودکار حذف می‌شوند (بر اساس تاریخ در نام فایل). "
              "مقدار ۰ = بدون محدودیت حجم.") if self.lang == "fa"
            else "When total clips folder size exceeds this value, the oldest "
                 "clips are automatically deleted (based on filename timestamp). "
                 "0 = no size limit.",
            fs=11, color=(0.75, 0.75, 0.75, 1), h=54,
        ))

        try:
            from events.clip_recorder import get_recorder
            current_gb = get_recorder().get_max_storage_gb()
        except Exception:
            current_gb = 0

        quota_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=42, spacing=6)
        self.inp_max_storage_gb = inp("مثلاً 10", str(current_gb) if current_gb else "0")
        quota_row.add_widget(self.inp_max_storage_gb)
        quota_row.add_widget(lbl(F("گیگابایت") if self.lang == "fa" else "GB",
                                  fs=13, h=42, size_hint_x=0.3))
        panel.add_widget(quota_row)

        self.lbl_quota_status = lbl("", fs=12, color=(0.4, 0.9, 0.4, 1), h=24)

        b_save_quota = btn(
            F("ذخیره‌ی سقف حجم") if self.lang == "fa" else "Save Storage Limit",
            color=(0.1, 0.5, 0.2, 1), h=44,
        )
        b_save_quota.bind(on_press=self._save_storage_quota)
        panel.add_widget(b_save_quota)
        panel.add_widget(self.lbl_quota_status)

        # فاصله‌ی خالی ته پنل تا دکمه بالا نچسبد
        panel.add_widget(BoxLayout())
        return panel

    def _save_storage_quota(self, *_):
        fa = self.lang == "fa"
        try:
            gb = float(self.inp_max_storage_gb.text.strip() or "0")
            if gb < 0:
                raise ValueError
        except ValueError:
            self.lbl_quota_status.color = (0.9, 0.3, 0.3, 1)
            self.lbl_quota_status.text = F("عدد نامعتبر") if fa else "Invalid number"
            return

        try:
            from events.clip_recorder import get_recorder
            get_recorder().set_max_storage_gb(gb)
            self.lbl_quota_status.color = (0.4, 0.9, 0.4, 1)
            if gb == 0:
                msg = "ذخیره شد — بدون محدودیت حجم." if fa else "Saved — no size limit."
            else:
                msg = f"ذخیره شد — سقف {gb} گیگابایت (پاکسازی فوری اجرا شد)." if fa \
                      else f"Saved — limit {gb}GB (cleanup ran immediately)."
            self.lbl_quota_status.text = F(msg) if fa else msg
        except Exception as e:
            self.lbl_quota_status.color = (0.9, 0.3, 0.3, 1)
            self.lbl_quota_status.text = f"خطا: {e}" if fa else f"Error: {e}"

    def _confirm_clear_clips(self, *_):
        msg_fa = "همه‌ی کلیپ‌های ویدئویی و تاریخچه‌ی رویدادها برای همیشه پاک شوند؟"
        msg_en = "Permanently delete all video clips and event history?"
        ConfirmActionPopup(
            msg_fa, msg_en, self.lang,
            on_confirm=self._do_clear_clips,
        ).open()

    def _do_clear_clips(self):
        """
        پاک‌سازی واقعی: فایل‌های clips/ + جدول رویدادها در دیتابیس.
        هر دو مستقل امتحان می‌شوند (اگر یکی fail شد، دیگری هم انجام می‌شود)
        تا یک خطا کل عملیات را متوقف نکند.
        """
        import os as _os
        from events.clip_recorder import CLIP_DIR

        n_clips_deleted = 0
        clip_errors = 0
        try:
            if _os.path.isdir(CLIP_DIR):
                for fname in _os.listdir(CLIP_DIR):
                    fpath = _os.path.join(CLIP_DIR, fname)
                    try:
                        if _os.path.isfile(fpath):
                            _os.remove(fpath)
                            n_clips_deleted += 1
                    except Exception:
                        clip_errors += 1
        except Exception as e:
            logger.error(f"[پاک‌سازی] خطا در پیمایش پوشه‌ی clips: {e}")

        n_events_deleted = 0
        try:
            from events.db_logger import db_logger
            n_events_deleted = db_logger.clear_all_events()
        except Exception as e:
            logger.error(f"[پاک‌سازی] خطا در پاک‌کردن تاریخچه‌ی رویدادها: {e}")

        status_fa = f"{n_clips_deleted} کلیپ و {n_events_deleted} رویداد پاک شد."
        status_en = f"{n_clips_deleted} clips and {n_events_deleted} events cleared."
        if clip_errors:
            status_fa += f" ({clip_errors} فایل قابل‌حذف نبود)"
            status_en += f" ({clip_errors} files could not be deleted)"
        self.lbl_clear_status.text = F(status_fa) if self.lang == "fa" else status_en

    def _on_template(self, spinner, name):
        if name != "custom":
            self.n_path.text = get_template_path(name)
        self._update_preview()

    def _update_preview(self):
        try:
            preview_net = {
                "host": self.n_host.text or "host",
                "port": self.n_port.text or "554",
                "username": self.n_user.text or "user",
                "password": "****",
                "rtsp_path": self.n_path.text,
            }
            self.n_preview.text = build_rtsp_url(preview_net, 1)
        except Exception:
            self.n_preview.text = "خطا"

    def _save_network(self, *_):
        try:
            port = int(self.n_port.text.strip())
        except ValueError:
            port = 0   # will fail validation

        candidate = {
            "host":             self.n_host.text.strip(),
            "port":             port,
            "username":         self.n_user.text.strip(),
            "password":         self.n_pass.text.strip(),
            "rtsp_template":    self.n_spin.text,
            "rtsp_path":        self.n_path.text.strip(),
            "telegram_token":   self.n_tg_token.text.strip(),
            "telegram_chat_id": self.n_tg_chat.text.strip(),
        }

        errors = validate_network(candidate)
        if errors:
            from kivy.uix.label import Label
            Popup(
                title="خطا در تنظیمات شبکه" if self.lang=="fa" else "Network Error",
                content=Label(text="\n".join(errors), font_name=KIVY_FONT, font_size=13),
                size_hint=(0.75, 0.3),
            ).open()
            return

        self.net = candidate
        save_network(self.net)

        # اگر توکن Telegram تغییر کرده، notifier را restart کن
        app = App.get_running_app()
        if hasattr(app, '_telegram') and app._telegram:
            app._telegram.stop()
            app._telegram = None
        tg_token   = candidate.get("telegram_token", "")
        tg_chat_id = candidate.get("telegram_chat_id", "")
        if tg_token and tg_chat_id:
            try:
                from events.telegram_notifier import TelegramNotifier
                app._telegram = TelegramNotifier(tg_token, tg_chat_id, lang=app.lang)
                app._telegram.start()
                logger.info("[Settings] Telegram notifier راه‌اندازی مجدد شد")
            except Exception as e:
                logger.warning(f"Telegram restart خطا: {e}")

    # ── عملیات دوربین ──
    def _open_add(self, *_):
        CameraFormPopup(self.cameras, self.lang, self._on_cam_saved,
                         frame_getter=self.frame_getter).open()

    def _open_edit(self, cam_id):
        CameraFormPopup(self.cameras, self.lang, self._on_cam_saved, cam_id=cam_id,
                         frame_getter=self.frame_getter).open()

    def _confirm_delete(self, cam_id):
        name = get_name(self.cameras, cam_id, self.lang)
        ConfirmDeletePopup(cam_id, name, self.lang,
                           on_confirm=lambda: self._do_delete(cam_id)).open()

    def _do_delete(self, cam_id):
        self.cameras = remove_camera(self.cameras, cam_id)
        self._rebuild_list()

    def _on_cam_saved(self, cameras, cam_id, is_new):
        self.cameras = cameras
        self._rebuild_list()


# ══════════════════════════════════════════════
# برنامه اصلی
# ══════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# ─── CameraGridCell — یک سلول در Grid چند دوربین ─────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class CameraGridCell(BoxLayout):
    """
    یک سلول در Grid View — شامل تصویر live، نوار عنوان، و نشانگر رویداد.
    با tap روی سلول، دوربین مربوطه به دوربین فعال تبدیل می‌شود.
    """
    _ALERT_COLORS = {
        "INTRUSION":        (0.9, 0.1, 0.1, 1),
        "FIRE_DETECTED":    (0.9, 0.4, 0.0, 1),
        "ACCESS_DENIED":    (0.8, 0.2, 0.0, 1),
        "PERSON_DETECTED":  (0.1, 0.6, 0.2, 1),
        "VEHICLE_DETECTED": (0.1, 0.4, 0.8, 1),
        "PLATE_DETECTED":   (0.5, 0.1, 0.9, 1),
        "CAMERA_DISCONNECTED": (0.4, 0.4, 0.4, 1),
    }
    _NORMAL_BORDER = THEME["border"]

    def __init__(self, cam_id, cam_name, lang, on_select, **kw):
        super().__init__(orientation="vertical", spacing=0, **kw)
        self.cam_id   = cam_id
        self.cam_name = cam_name
        self.lang     = lang
        self.on_select = on_select
        self._tex     = None
        self._alert_until = 0.0   # monotonic — تا این زمان رنگ alert نشان داده می‌شود

        # ─── پس‌زمینه با border ─────────────────────────────────────────
        with self.canvas.before:
            self._border_color = Color(*self._NORMAL_BORDER)
            self._border_rect  = Rectangle(pos=self.pos, size=self.size)
        self.bind(pos=self._update_rect, size=self._update_rect)

        # ─── نوار عنوان بالا ───────────────────────────────────────────
        self._title = Label(
            text=cam_name, font_name=KIVY_FONT, font_size=11,
            size_hint=(1, None), height=22,
            color=(0.85, 0.9, 1, 1),
            halign="center", valign="middle",
        )
        self._title.bind(size=lambda w, s: setattr(w, 'text_size', s))
        self.add_widget(self._title)

        # ─── تصویر live ────────────────────────────────────────────────
        self._img = Image(allow_stretch=True, keep_ratio=True)
        self.add_widget(self._img)

        # ─── نوار وضعیت پایین ──────────────────────────────────────────
        self._status = Label(
            text="●", font_name=KIVY_FONT, font_size=10,
            size_hint=(1, None), height=18,
            color=(0.5, 0.5, 0.5, 1),
        )
        self.add_widget(self._status)

        # اسلات خالی (cam_id=None): دوربینی برای این جای‌گاه وجود ندارد —
        # فقط یک تصویر کاملاً سیاه نمایش داده می‌شود، بدون عنوان/وضعیت،
        # بدون تلاش برای اتصال به هیچ پایپ‌لاینی.
        if self.cam_id is None:
            self._title.text = ""
            self._status.text = ""
            black_tex = Texture.create(size=(4, 4), colorfmt="rgb")
            black_tex.blit_buffer(bytes(4 * 4 * 3), colorfmt="rgb", bufferfmt="ubyte")
            self._img.texture = black_tex

    def _update_rect(self, *_):
        self._border_rect.pos  = self.pos
        self._border_rect.size = self.size

    def update_frame(self, frame, is_connected: bool, event_type: str = ""):
        """فریم جدید را رندر می‌کند — از Clock.schedule_interval فراخوانی می‌شود."""
        if frame is not None:
            import cv2 as _cv2
            buf = _cv2.flip(frame, 0).tobytes()
            h, w = frame.shape[:2]
            if self._tex is None or self._tex.size != (w, h):
                self._tex = Texture.create(size=(w, h), colorfmt="bgr")
            self._tex.blit_buffer(buf, colorfmt="bgr", bufferfmt="ubyte")
            self._img.texture = self._tex
            self._img.canvas.ask_update()

        # رنگ وضعیت
        if not is_connected:
            self._status.color = (0.5, 0.5, 0.5, 1)
            self._status.text  = "● قطع" if self.lang == "fa" else "● Disc"
        else:
            self._status.color = (0.2, 0.8, 0.3, 1)
            self._status.text  = "● متصل" if self.lang == "fa" else "● Live"

        # flash رویداد
        now = time.monotonic()
        if event_type and event_type in self._ALERT_COLORS:
            self._alert_until = now + 3.0
            self._border_color.rgba = self._ALERT_COLORS[event_type]
        elif now > self._alert_until:
            self._border_color.rgba = self._NORMAL_BORDER

    def set_selected(self, selected: bool):
        """دوربین انتخاب‌شده را با border آبی مشخص می‌کند."""
        if selected:
            self._border_color.rgba = THEME["accent"]
            self._title.color = (0.5, 0.85, 1.0, 1)
        else:
            self._border_color.rgba = self._NORMAL_BORDER
            self._title.color = (0.85, 0.9, 1, 1)

    def on_touch_down(self, touch):
        if self.on_select and self.collide_point(*touch.pos):
            self.on_select(self.cam_id)
            return True
        return super().on_touch_down(touch)

    def flash_event(self, event_type: str):
        """از EventBus handler فراخوانی می‌شود تا flash رویداد را تنظیم کند."""
        if event_type in self._ALERT_COLORS:
            self._alert_until = time.monotonic() + 3.0
            Clock.schedule_once(
                lambda dt: setattr(self._border_color, 'rgba',
                                   self._ALERT_COLORS[event_type]), 0
            )


# ═══════════════════════════════════════════════════════════════════════════════
# ─── LiveEventFeed — فید زنده رویدادها در کنار Grid ──────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class LiveEventFeed(BoxLayout):
    """
    نوار عمودی در کنار Grid که آخرین رویدادها را real-time نشان می‌دهد.
    به EventBus subscribe می‌کند و هر رویداد را با رنگ متمایز نمایش می‌دهد.
    حداکثر MAX_ITEMS رویداد نگه می‌دارد.
    """
    MAX_ITEMS = 30

    _EVENT_FA = {
        "PERSON_DETECTED":   ("[P] انسان",     (0.1, 0.7, 0.3, 1)),
        "VEHICLE_DETECTED":  ("[V] خودرو",     (0.1, 0.5, 0.9, 1)),
        "PLATE_DETECTED":    ("[#] پلاک",      (0.6, 0.2, 0.9, 1)),
        "ACCESS_GRANTED":    ("[OK] ورود",      (0.1, 0.7, 0.4, 1)),
        "ACCESS_DENIED":     ("[X] رد دسترسی", (0.9, 0.2, 0.2, 1)),
        "FIRE_DETECTED":     ("[FIRE] آتش",    (0.95, 0.4, 0.0, 1)),
        "INTRUSION":         ("[!] نفوذ",      (0.95, 0.1, 0.1, 1)),
        "CAMERA_CONNECTED":  ("[CAM] اتصال",   (0.3, 0.8, 0.3, 1)),
        "CAMERA_DISCONNECTED":("[CAM] قطع",    (0.5, 0.5, 0.5, 1)),
        "LIGHT_ON":          ("[*] روشن",      (0.9, 0.8, 0.1, 1)),
        "LIGHT_OFF":         ("[*] خاموش",     (0.4, 0.4, 0.4, 1)),
        "PEOPLE_COUNT_UPDATE":("[N] شمارش",    (0.3, 0.6, 0.9, 1)),
    }

    _EVENT_EN = {
        "PERSON_DETECTED":   ("[P] Person",    (0.1, 0.7, 0.3, 1)),
        "VEHICLE_DETECTED":  ("[V] Vehicle",   (0.1, 0.5, 0.9, 1)),
        "PLATE_DETECTED":    ("[#] Plate",     (0.6, 0.2, 0.9, 1)),
        "ACCESS_GRANTED":    ("[OK] Granted",   (0.1, 0.7, 0.4, 1)),
        "ACCESS_DENIED":     ("[X] Denied",    (0.9, 0.2, 0.2, 1)),
        "FIRE_DETECTED":     ("[FIRE] Fire",   (0.95, 0.4, 0.0, 1)),
        "INTRUSION":         ("[!] Intrusion", (0.95, 0.1, 0.1, 1)),
        "CAMERA_CONNECTED":  ("[CAM] Online",  (0.3, 0.8, 0.3, 1)),
        "CAMERA_DISCONNECTED":("[CAM] Offline",(0.5, 0.5, 0.5, 1)),
        "LIGHT_ON":          ("[*] ON",        (0.9, 0.8, 0.1, 1)),
        "LIGHT_OFF":         ("[*] OFF",       (0.4, 0.4, 0.4, 1)),
        "PEOPLE_COUNT_UPDATE":("[N] Count",    (0.3, 0.6, 0.9, 1)),
    }

    def __init__(self, lang="fa", **kw):
        super().__init__(orientation="vertical", spacing=0,
                         size_hint_x=None, width=180, **kw)
        self.lang = lang
        self._items: deque = deque(maxlen=self.MAX_ITEMS)
        self._labels: list = []

        # ─── عنوان ────────────────────────────────────────────
        hdr = Label(
            text=F("رویدادها") if lang == "fa" else "Events",
            font_name=KIVY_FONT, font_size=12,
            size_hint=(1, None), height=28,
            color=(0.6, 0.8, 1, 1),
            bold=True,
        )
        self.add_widget(hdr)

        # ─── Scroll ───────────────────────────────────────────
        self._scroll = ScrollView(do_scroll_x=False)
        self._list   = GridLayout(cols=1, spacing=1, size_hint_y=None)
        self._list.bind(minimum_height=self._list.setter('height'))
        self._scroll.add_widget(self._list)
        self.add_widget(self._scroll)

        # Subscribe به همه رویدادها
        from events.event_bus import bus
        from events.event_types import EventType
        self._bus = bus
        for et in EventType:
            bus.subscribe(et, self._on_event)

    def _on_event(self, event):
        """از EventBus — ممکن است از thread غیر UI باشد."""
        Clock.schedule_once(lambda dt: self._add_item(event), 0)

    def _add_item(self, event):
        """روی UI thread اجرا می‌شود."""
        etype = event.type.name
        lut   = self._EVENT_FA if self.lang == "fa" else self._EVENT_EN
        label_txt, color = lut.get(etype, (etype, (0.7, 0.7, 0.7, 1)))
        # Fix: قبلاً label_txt مستقیماً (بدون F()) به Label پاس می‌شد.
        # حروف فارسی بدون arabic_reshaper به‌صورت جداافتاده/نادرست
        # نمایش می‌یافتند — همان «کلمات فارسی برعکس» که در عکس دیده شد.
        if self.lang == "fa":
            label_txt = F(label_txt)

        # زمان
        t = time.strftime("%H:%M:%S")

        # اطلاعات اضافه (پلاک، شمارش، ...)
        extra = ""
        if etype == "PLATE_DETECTED":
            extra = f"\n{event.data.get('plate', '')}"
        elif etype == "PEOPLE_COUNT_UPDATE":
            extra = f" {event.data.get('count', '')}"
        elif etype in ("INTRUSION",):
            extra = f" cam{event.cam_id}"

        txt = f"[{t}]\n{label_txt}{extra}"

        row = Label(
            text=txt, font_name=KIVY_FONT, font_size=10,
            size_hint_y=None, height=42,
            color=color,
            halign="right" if self.lang == "fa" else "left",
            valign="middle",
            text_size=(175, None),
        )
        row.bind(size=lambda w, s: setattr(w, 'text_size', (175, None)))

        # خط جداکننده
        with row.canvas.before:
            Color(0.2, 0.22, 0.3, 1)
            Rectangle(pos=(0, 0), size=(180, 1))

        self._list.add_widget(row, index=0)   # جدیدترین بالا

        # حذف قدیمی‌ترین اگر از حد بیشتر شد
        if len(self._list.children) > self.MAX_ITEMS:
            old = self._list.children[-1]
            self._list.remove_widget(old)

        # اسکرول به بالا
        Clock.schedule_once(lambda dt: setattr(self._scroll, 'scroll_y', 1), 0.05)

    def set_language(self, lang: str):
        self.lang = lang

    def stop(self):
        from events.event_bus import bus
        from events.event_types import EventType
        for et in EventType:
            try:
                bus.unsubscribe(et, self._on_event)
            except Exception:
                pass


# ═══════════════════════════════════════════════════════════════════════════════
# ─── MiniStatsBar — نوار آمار کوچک ──────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════

class MiniStatsBar(BoxLayout):
    """نوار آمار جلسه: P:3  V:12  FIRE:0  !:1"""
    _COUNTERS = [
        ("PERSON_DETECTED",  "P", (0.2, 0.8, 0.3, 1)),
        ("VEHICLE_DETECTED", "V", (0.2, 0.5, 0.9, 1)),
        ("FIRE_DETECTED",    "FIRE", (0.95, 0.4, 0.0, 1)),
        ("INTRUSION",        "!", (0.95, 0.1, 0.1, 1)),
        ("ACCESS_DENIED",    "X", (0.8, 0.2, 0.2, 1)),
        ("PLATE_DETECTED",   "#", (0.6, 0.2, 0.9, 1)),
    ]

    def __init__(self, lang="fa", **kw):
        super().__init__(
            orientation="horizontal", spacing=8, padding=[10, 2, 10, 2],
            size_hint=(1, None), height=28, **kw
        )
        self.lang = lang
        self._counts = {k: 0 for k, _, _ in self._COUNTERS}
        self._labels = {}
        with self.canvas.before:
            Color(0.06, 0.07, 0.11, 1)
            self._bg = Rectangle(pos=self.pos, size=self.size)
        self.bind(pos=lambda w, _: setattr(self._bg, "pos", w.pos),
                  size=lambda w, _: setattr(self._bg, "size", w.size))
        self.add_widget(Label(
            text=F("جلسه:") if lang == "fa" else "Session:",
            font_name=KIVY_FONT, font_size=10,
            size_hint=(None, 1), width=50,
            color=(0.5, 0.55, 0.65, 1),
        ))
        for etype, icon, color in self._COUNTERS:
            lw = Label(
                text=f"{icon} 0", font_name=KIVY_FONT, font_size=10,
                size_hint=(None, 1), width=54, color=color,
            )
            self._labels[etype] = lw
            self.add_widget(lw)
        self.add_widget(Label(size_hint=(1, 1)))
        b_reset = Button(
            text="↺", font_name=KIVY_FONT, font_size=12,
            size_hint=(None, 1), width=28,
            background_color=(0.15, 0.18, 0.25, 1),
            color=(0.5, 0.6, 0.7, 1),
        )
        b_reset.bind(on_press=self._reset)
        self.add_widget(b_reset)
        from events.event_bus import bus as _bus
        from events.event_types import EventType as _ET
        self._bus = _bus
        for etype, _, _ in self._COUNTERS:
            try:
                _bus.subscribe(_ET[etype], self._on_event)
            except KeyError:
                pass

    def _on_event(self, event):
        etype = event.type.name
        if etype in self._counts:
            self._counts[etype] += 1
            Clock.schedule_once(lambda dt, e=etype: self._refresh(e), 0)

    def _refresh(self, etype):
        if etype in self._labels:
            icon = next(ic for et, ic, _ in self._COUNTERS if et == etype)
            self._labels[etype].text = f"{icon} {self._counts[etype]}"

    def _reset(self, *_):
        for etype in self._counts:
            self._counts[etype] = 0
        for etype, icon, _ in self._COUNTERS:
            if etype in self._labels:
                self._labels[etype].text = f"{icon} 0"

    def stop(self):
        from events.event_bus import bus as _bus
        from events.event_types import EventType as _ET
        for etype, _, _ in self._COUNTERS:
            try:
                _bus.unsubscribe(_ET[etype], self._on_event)
            except Exception:
                pass


class SmartLightingApp(App):

    def build(self):
        _saved = load_app_settings()
        self.lang    = _saved.get('language', DEFAULT_LANGUAGE)
        self.cameras = load_cameras()
        self.net     = load_network()
        self.cam_ids = sorted(self.cameras.keys())
        self.current_index = 0

        from events.db_logger import db_logger

        # ─── داشبورد وب (اختیاری — اگر fastapi نصب باشد) ────────────────
        try:
            from web.dashboard import run_dashboard
            run_dashboard()
        except Exception as _e:
            logger.info(f"داشبورد وب غیرفعال: {_e}")

        # ─── ضبط ویدئو هنگام رویداد ─────────────────────────────────────
        try:
            from events.clip_recorder import get_recorder
            get_recorder()   # singleton را initialize کن
            logger.info("ClipRecorder فعال شد — کلیپ‌ها در پوشه clips/")
        except Exception as _e:
            logger.warning(f"ClipRecorder خطا: {_e}")

        # ─── اعلان‌رسانی Telegram (اختیاری — اگر توکن تنظیم شده باشد) ──
        self._telegram = None
        try:
            from events.telegram_notifier import TelegramNotifier, load_telegram_config
            _tg = load_telegram_config()
            if _tg.get("token") and _tg.get("chat_id"):
                self._telegram = TelegramNotifier(
                    token=_tg["token"],
                    chat_id=_tg["chat_id"],
                    lang=self.lang,
                )
                self._telegram.start()
            else:
                logger.info("Telegram غیرفعال — توکن یا chat_id در network_settings.json تنظیم نشده")
        except Exception as _e:
            logger.warning(f"Telegram notifier خطا: {_e}")

        self.camera_units: dict[int, CameraUnit] = {}
        self._start_all_units()

        # ─── Hot-reload: ناظر تغییر cameras.json ─────────────────────────
        self._config_watcher = CameraConfigWatcher(
            store_file=STORE_FILE,
            on_change=self._on_config_file_changed,
        )
        self._config_watcher.start()

        # ─── ساختار اصلی UI ─────────────────────────────────────────────
        root = BoxLayout(orientation="vertical", spacing=0)

        # ─── نوار عنوان بالا ─────────────────────────────────────────────
        topbar = BoxLayout(size_hint=(1, None), height=46, spacing=4,
                           padding=[6, 3, 6, 3])
        with topbar.canvas.before:
            Color(0.08, 0.1, 0.16, 1)
            self._topbar_rect = Rectangle(pos=topbar.pos, size=topbar.size)
        topbar.bind(pos=lambda w,_: setattr(self._topbar_rect,'pos',w.pos),
                    size=lambda w,_: setattr(self._topbar_rect,'size',w.size))

        # دکمه تغییر view (grid ↔ single)
        self.btn_view = btn(
            "⊞" if self.lang=="fa" else "⊞",
            w=44, color=(0.2, 0.35, 0.6, 1),
        )
        self.btn_view.size_hint_y = 1
        self.btn_view.bind(on_press=self.toggle_grid_view)

        self.btn_mode = btn(
            "[A]",
            w=44, color=(0.15, 0.5, 0.2, 1),
        )
        self.btn_mode.size_hint_y = 1
        self.btn_mode.bind(on_press=self.toggle_mode)

        self.btn_light = btn(
            "[*]", w=44, color=(0.25, 0.25, 0.25, 1),
        )
        self.btn_light.size_hint_y = 1
        self.btn_light.disabled = True
        self.btn_light.bind(on_press=self.manual_toggle_light)

        self.status_label = FaLabel(
            fa_text="بارگذاری...", en_text="Loading...",
            lang=self.lang, size_hint=(1, 1),
            font_size=12, color=(0.8, 0.85, 1, 1),
        )

        b_settings = btn("[CFG]", w=44, color=(0.25, 0.25, 0.25, 1))
        b_settings.size_hint_y = 1
        b_settings.bind(on_press=self.open_settings)

        self.btn_lang = btn(
            "EN" if self.lang=="fa" else "FA",
            w=44, color=(0.15, 0.4, 0.7, 1),
        )
        self.btn_lang.size_hint_y = 1
        self.btn_lang.bind(on_press=self.toggle_language)

        topbar.add_widget(self.btn_view)
        topbar.add_widget(self.btn_mode)
        topbar.add_widget(self.btn_light)
        topbar.add_widget(self.status_label)
        topbar.add_widget(b_settings)
        topbar.add_widget(self.btn_lang)
        root.add_widget(topbar)

        # ─── MiniStatsBar ────────────────────────────────────────────────
        self._stats_bar = MiniStatsBar(lang=self.lang)
        root.add_widget(self._stats_bar)

        # ─── محتوای اصلی: Grid یا Single ─────────────────────────────────
        self._content = BoxLayout(orientation="horizontal", spacing=2)
        root.add_widget(self._content)

        # ─── Live Event Feed ──────────────────────────────────────────────
        self._event_feed = LiveEventFeed(lang=self.lang)

        # ─── Grid View ───────────────────────────────────────────────────
        self._grid_view  = BoxLayout(orientation="vertical")
        self._grid_cells: dict[int, CameraGridCell] = {}
        self._grid_layout: GridLayout | None = None
        # حالت نمایش گرید: ۱/۴/۹ دوربینه + صفحه‌بندی برای وقتی تعداد
        # دوربین‌های واقعی از ظرفیت یک صفحه بیشتر است
        self._grid_mode_size = 9 if len(self.cam_ids) > 4 else (4 if len(self.cam_ids) > 1 else 1)
        self._grid_page = 0
        self._build_grid()

        # ─── Single View ─────────────────────────────────────────────────
        self._single_view = BoxLayout(orientation="vertical")
        self.img_widget   = Image(allow_stretch=True, keep_ratio=True)
        self._single_view.add_widget(self.img_widget)
        self._display_tex = None

        # ─── نوار ناوبری (فقط در Single View) ───────────────────────────
        nav_row = BoxLayout(size_hint=(1, None), height=44, spacing=4,
                            padding=[4, 2, 4, 2])
        with nav_row.canvas.before:
            Color(0.07, 0.08, 0.13, 1)
            self._nav_rect = Rectangle(pos=nav_row.pos, size=nav_row.size)
        nav_row.bind(pos=lambda w,_: setattr(self._nav_rect,'pos',w.pos),
                     size=lambda w,_: setattr(self._nav_rect,'size',w.size))

        self.btn_prev = FaButton(fa_text="◄ قبلی", en_text="◄ Prev", lang=self.lang)
        self.btn_prev.bind(on_press=self.prev_camera)
        self.btn_next = FaButton(fa_text="بعدی ►", en_text="Next ►", lang=self.lang)
        self.btn_next.bind(on_press=self.next_camera)

        self._cam_indicator = Label(
            text="", font_name=KIVY_FONT, font_size=11,
            size_hint=(1, 1), color=(0.6, 0.7, 0.9, 1),
        )
        nav_row.add_widget(self.btn_prev)
        nav_row.add_widget(self._cam_indicator)
        nav_row.add_widget(self.btn_next)
        self._single_view.add_widget(nav_row)

        # ─── حالت اولیه: Grid اگر بیش از ۱ دوربین، Single اگر ۱ دوربین ──
        self._grid_mode = len(self.cam_ids) > 1
        self._apply_view_mode()

        Clock.schedule_interval(self.update_display, 1/15)   # 15fps برای Grid کافی است
        return root

    # ─── Grid View methods ────────────────────────────────────────────────────

    def _total_grid_pages(self) -> int:
        per_page = self._grid_mode_size
        n = len(self.cam_ids)
        return max(1, (n + per_page - 1) // per_page)

    def _current_page_cam_ids(self) -> list:
        per_page = self._grid_mode_size
        start = self._grid_page * per_page
        return self.cam_ids[start:start + per_page]

    def _build_grid_controls(self) -> BoxLayout:
        """
        نوار کنترل بالای Grid View: دکمه‌های انتخاب حالت (۱/۴/۹) + صفحه‌بندی
        قبلی/بعدی (فقط وقتی تعداد دوربین‌ها از ظرفیت یک صفحه بیشتر باشد).
        """
        row = BoxLayout(size_hint=(1, None), height=40, spacing=4, padding=[4, 2, 4, 2])
        with row.canvas.before:
            Color(*THEME["surface_alt"])
            rect = Rectangle(pos=row.pos, size=row.size)
        row.bind(pos=lambda w, _: setattr(rect, 'pos', w.pos),
                 size=lambda w, _: setattr(rect, 'size', w.size))

        for size in (1, 4, 9):
            is_active = (size == self._grid_mode_size)
            b = btn(str(size), w=44,
                    color=THEME["accent"] if is_active else THEME["neutral"])
            b.bind(on_press=lambda _inst, s=size: self._set_grid_mode_size(s))
            row.add_widget(b)

        row.add_widget(BoxLayout())  # فاصله‌ی خالی وسط

        total_pages = self._total_grid_pages()
        if total_pages > 1:
            b_prev = btn(F("◄ قبلی") if self.lang == "fa" else "◄ Prev", w=90)
            b_prev.bind(on_press=lambda *_: self._grid_change_page(-1))
            page_lbl = lbl(f"{self._grid_page + 1}/{total_pages}",
                            fs=12, h=40, size_hint_x=0.2)
            b_next = btn(F("بعدی ►") if self.lang == "fa" else "Next ►", w=90)
            b_next.bind(on_press=lambda *_: self._grid_change_page(1))
            row.add_widget(b_prev)
            row.add_widget(page_lbl)
            row.add_widget(b_next)

        return row

    def _set_grid_mode_size(self, size: int):
        if size == self._grid_mode_size:
            return
        self._grid_mode_size = size
        self._grid_page = 0   # با عوض‌شدن حالت، برگرد به صفحه‌ی اول
        self._build_grid()

    def _grid_change_page(self, delta: int):
        total = self._total_grid_pages()
        self._grid_page = (self._grid_page + delta) % total
        self._build_grid()

    def _build_grid(self):
        """
        Grid Layout را بر اساس حالت فعلی (۱/۴/۹) و صفحه‌ی فعلی می‌سازد.

        اگر دوربین‌های واقعی کمتر از ظرفیت صفحه باشند (مثلاً ۸ دوربین در
        حالت ۹تایی)، اسلات‌های خالی با یک سلول کاملاً سیاه پر می‌شوند —
        این سلول‌ها cam_id واقعی ندارند، در self._grid_cells (که فقط برای
        دوربین‌های واقعی است) ذخیره نمی‌شوند، و هیچ‌وقت در update_display
        لمس نمی‌شوند — یعنی با پایپ‌لاین/کد تشخیص هیچ تداخلی ندارند.
        """
        self._grid_view.clear_widgets()
        self._grid_cells.clear()

        n = len(self.cam_ids)
        if n == 0:
            return

        total_pages = self._total_grid_pages()
        self._grid_page = max(0, min(self._grid_page, total_pages - 1))

        self._grid_view.add_widget(self._build_grid_controls())

        cols = {1: 1, 4: 2, 9: 3}[self._grid_mode_size]
        gl = GridLayout(cols=cols, spacing=2, padding=2)
        self._grid_layout = gl

        page_cam_ids = self._current_page_cam_ids()
        for slot in range(self._grid_mode_size):
            if slot < len(page_cam_ids):
                cid = page_cam_ids[slot]
                name = get_name(self.cameras, cid, self.lang)
                cell = CameraGridCell(
                    cam_id=cid, cam_name=name,
                    lang=self.lang, on_select=self._on_grid_select,
                )
                self._grid_cells[cid] = cell
            else:
                # اسلات خالی — سیاه، بدون cam_id، بدون تعامل
                cell = CameraGridCell(
                    cam_id=None, cam_name="", lang=self.lang, on_select=None,
                )
            gl.add_widget(cell)

        self._grid_view.add_widget(gl)
        self._update_grid_selection()

    def _update_grid_selection(self):
        """cell دوربین انتخاب‌شده را highlight می‌کند."""
        active = self.current_cam_id
        for cid, cell in self._grid_cells.items():
            cell.set_selected(cid == active)

    def _on_grid_select(self, cam_id: int):
        """وقتی کاربر روی یک cell tap می‌کند."""
        if cam_id not in self.cam_ids:
            return
        self.current_index = self.cam_ids.index(cam_id)
        # Fix: قبلاً این‌جا _stop_idle_units() بدون قید صدا زده می‌شد.
        # آن تابع فقط برای Single Mode طراحی شده (فقط دوربین فعلی+بعدی را
        # نگه می‌دارد، بقیه را می‌بندد تا منابع صرفه‌جویی شود). چون این‌جا
        # بدون شرط اجرا می‌شد، هر تپ روی یک cell در Grid View باعث می‌شد
        # ۶-۷ دوربین دیگر پایپ‌لاینشان کامل بسته شود — دقیقاً برعکس هدف
        # Grid View که همه‌ی دوربین‌ها باید هم‌زمان زنده بمانند. همین باعث
        # می‌شد شمارنده‌ی "X/8 cameras online" روی عدد پایین (۱ یا ۲) گیر
        # کند و با دبل‌کلیک مجدد هم درست نشود، چون هر تپ دوباره همان
        # منطق را اجرا می‌کرد.
        if not self._grid_mode:
            self._stop_idle_units()
        self._ensure_unit(cam_id)
        self._refresh_mode_btn()
        self._update_grid_selection()
        # در Single mode مستقیم به آن دوربین برو
        if not self._grid_mode:
            self._update_cam_indicator()

    def toggle_grid_view(self, *_):
        """بین Grid View و Single View جا‌به‌جا می‌شود."""
        self._grid_mode = not self._grid_mode
        self._apply_view_mode()

    def _apply_view_mode(self):
        """محتوا را بر اساس حالت فعلی سوئیچ می‌کند."""
        self._content.clear_widgets()
        if self._grid_mode:
            self.btn_view.text = "▣"
            # در Grid mode: feed | grid
            self._content.add_widget(self._event_feed)
            self._content.add_widget(self._grid_view)
            # همه دوربین‌های visible باید active باشند
            for cid in self.cam_ids:
                self._ensure_unit(cid)
        else:
            self.btn_view.text = "⊞"
            # در Single mode: تصویر | feed
            self._content.add_widget(self._single_view)
            self._content.add_widget(self._event_feed)
            self._stop_idle_units()
        self._update_cam_indicator()

    def _update_cam_indicator(self):
        if not hasattr(self, '_cam_indicator'):
            return
        n = len(self.cam_ids)
        i = self.current_index + 1
        name = get_name(self.cameras, self.current_cam_id, self.lang) if self.current_cam_id else ""
        self._cam_indicator.text = f"{name}  [{i}/{n}]"

    # ─── Fix #6: Lazy Loading ──────────────────────────────────────────────
    def _ensure_unit(self, cam_id: int):
        """دوربین را فقط در صورت نیاز راه‌اندازی می‌کند."""
        if cam_id not in self.camera_units and cam_id in self.cameras:
            cfg  = self.cameras[cam_id]
            unit = build_camera_unit(cam_id, cfg, self.net, lang=self.lang)
            unit.start()
            self.camera_units[cam_id] = unit

    def _start_all_units(self):
        """Fix #6: فقط دوربین فعلی و بعدی را راه‌اندازی می‌کند."""
        if not self.cam_ids:
            return
        targets = {self.cam_ids[self.current_index]}
        next_i  = (self.current_index + 1) % len(self.cam_ids)
        targets.add(self.cam_ids[next_i])
        for cid in targets:
            self._ensure_unit(cid)

    def _stop_unit(self, cam_id: int):
        if cam_id in self.camera_units:
            self.camera_units[cam_id].stop()
            del self.camera_units[cam_id]

    def _stop_idle_units(self):
        """دوربین‌هایی که دور از نمایش هستند را متوقف می‌کند."""
        if len(self.cam_ids) <= 2:
            return
        active = {self.cam_ids[self.current_index],
                  self.cam_ids[(self.current_index+1) % len(self.cam_ids)]}
        for cid in list(self.camera_units.keys()):
            if cid not in active:
                self._stop_unit(cid)

    @property
    def current_cam_id(self):
        if not self.cam_ids: return None
        self.current_index = min(self.current_index, len(self.cam_ids)-1)
        return self.cam_ids[self.current_index]

    def open_settings(self, *_):
        CameraSettingsPopup(
            cameras=self.cameras,
            net=self.net,
            lang=self.lang,
            on_close_cb=self._on_settings_closed,
            frame_getter=self._get_camera_frame,
        ).open()

    def _get_camera_frame(self, cam_id):
        """آخرین فریم زنده‌ی یک دوربین را برمی‌گرداند (برای ویرایشگر بصری خط شمارش)."""
        unit = self.camera_units.get(cam_id)
        if unit is None:
            return None
        try:
            return unit.get_display_frame()
        except Exception:
            return None

    def _on_settings_closed(self, updated_cameras, updated_net):
        old_ids = set(self.cameras.keys())
        new_ids = set(updated_cameras.keys())

        for cid in old_ids - new_ids:
            self._stop_unit(cid)

        self.cameras = updated_cameras
        self.net = updated_net

        # Fix #9: اگر تنظیمات شبکه تغییر کرده — stream واقعاً restart شود
        # (update_network خودش چک می‌کند که URL واقعاً تغییر کرده یا نه)
        for unit in self.camera_units.values():
            unit.update_network(self.net)

        self.cam_ids = sorted(updated_cameras.keys())  # برای محاسبه active range لازم است

        for cid in new_ids - old_ids:
            # احترام به Lazy Loading: فقط اگر دوربین جدید همان دوربین فعلی باشد start شود
            if cid == self.current_cam_id:
                unit = build_camera_unit(cid, self.cameras[cid], self.net, lang=self.lang)
                unit.start()
                self.camera_units[cid] = unit

        # دوربین‌های موجود که config آن‌ها تغییر کرده — rebuild کامل
        # (صرفاً آپدیت dict کافی نیست چون detector/light از config قدیمی ساخته شده‌اند)
        # نکته: فقط روی unit هایی که با Lazy Loading واقعاً start شده‌اند پیمایش می‌کنیم —
        # دوربین‌های start‌نشده با config جدید (self.cameras) بار بعد ساخته خواهند شد.
        loaded_and_kept = set(self.camera_units.keys()) & old_ids & new_ids
        for cid in loaded_and_kept:
            old_cfg = self.camera_units[cid].config
            new_cfg = self.cameras[cid]
            structural_keys = ("detection_type", "light_gpio_pin", "channel",
                               "lpr_enabled", "lpr_backend")
            needs_rebuild = any(old_cfg.get(k) != new_cfg.get(k) for k in structural_keys)

            if needs_rebuild:
                self._stop_unit(cid)
                unit = build_camera_unit(cid, new_cfg, self.net, lang=self.lang)
                unit.start()
                self.camera_units[cid] = unit
            else:
                # فقط تغییرات سطحی (نام، مدت روشنایی) — rebuild لازم نیست
                self.camera_units[cid].config.update(new_cfg)
                self.camera_units[cid].pipeline.light._duration = \
                    new_cfg.get("light_on_duration", 120)
                self.camera_units[cid].set_language(self.lang)

        self.current_index = 0
        self._ensure_unit(self.current_cam_id)   # دوربین صفرم را با Lazy Loading راه‌اندازی کن
        self._refresh_mode_btn()

    def toggle_language(self, *_):
        self.lang = "en" if self.lang=="fa" else "fa"
        self.btn_lang.text = "EN" if self.lang=="fa" else "FA"
        save_app_settings({'language': self.lang})
        for unit in self.camera_units.values():
            unit.set_language(self.lang)
        self.btn_prev.set_lang(self.lang)
        self.btn_next.set_lang(self.lang)
        self._refresh_mode_btn()
        # آپدیت Grid cells و Event Feed
        if hasattr(self, '_event_feed'):
            self._event_feed.set_language(self.lang)
        if hasattr(self, '_grid_cells'):
            for cid, cell in self._grid_cells.items():
                cell.lang = self.lang
                cell.cam_name = get_name(self.cameras, cid, self.lang)
                cell._title.text = cell.cam_name

    def toggle_mode(self, *_):
        """تغییر حالت AUTO ↔ MANUAL برای دوربین فعلی."""
        cam_id = self.current_cam_id
        if not cam_id: return
        unit = self.camera_units.get(cam_id)
        if not unit: return
        new_mode = (unit.light.MODE_MANUAL
                    if unit.light.mode == unit.light.MODE_AUTO
                    else unit.light.MODE_AUTO)
        unit.light.set_mode(new_mode)
        self._refresh_mode_btn()

    def manual_toggle_light(self, *_):
        """روشن/خاموش دستی چراغ دوربین فعلی."""
        cam_id = self.current_cam_id
        if not cam_id: return
        unit = self.camera_units.get(cam_id)
        if not unit: return
        unit.light.manual_toggle()
        self._refresh_light_btn(unit)

    def _refresh_mode_btn(self):
        """ظاهر دکمه حالت را بر اساس وضعیت دوربین فعلی آپدیت می‌کند."""
        cam_id = self.current_cam_id
        if not cam_id: return
        unit = self.camera_units.get(cam_id)
        if not unit: return
        is_manual = unit.light.is_manual
        if self.lang == "fa":
            self.btn_mode.text = ("[M] " + F("دستی")) if is_manual else ("[A] " + F("هوشمند"))
        else:
            self.btn_mode.text = "[M] Manual" if is_manual else "[A] Auto"
        self.btn_mode.background_color = (0.7, 0.4, 0.1, 1) if is_manual else (0.15, 0.5, 0.2, 1)
        self.btn_light.disabled = not is_manual
        self._refresh_light_btn(unit)

    def _refresh_light_btn(self, unit):
        """ظاهر دکمه چراغ را بر اساس وضعیت روشنایی آپدیت می‌کند."""
        if unit.light.is_on:
            self.btn_light.text = ("[*] " + F("خاموش کن")) if self.lang=="fa" else "[*] Turn OFF"
            self.btn_light.background_color = (0.75, 0.6, 0.05, 1)
        else:
            self.btn_light.text = ("[*] " + F("روشن کن")) if self.lang=="fa" else "[*] Turn ON"
            self.btn_light.background_color = (0.25, 0.25, 0.25, 1)

    def update_display(self, dt):
        cam_id = self.current_cam_id
        if not cam_id: return

        # ─── Grid Mode: همه cell ها را آپدیت کن ─────────────────────────
        if self._grid_mode:
            for cid, cell in self._grid_cells.items():
                unit = self.camera_units.get(cid)
                if unit:
                    frame = unit.get_display_frame()
                    cell.update_frame(
                        frame,
                        is_connected=unit.pipeline.stream.is_connected,
                    )
            self._update_status_bar_grid()
            return

        # ─── Single Mode ──────────────────────────────────────────────────
        unit = self.camera_units.get(cam_id)
        if not unit: return

        frame = unit.get_display_frame()
        if frame is not None:
            buf = cv2.flip(frame, 0).tobytes()
            if self._display_tex is None:
                self._display_tex = Texture.create(
                    size=(DISPLAY_WIDTH, DISPLAY_HEIGHT), colorfmt="bgr")
            self._display_tex.blit_buffer(buf, colorfmt="bgr", bufferfmt="ubyte")
            self.img_widget.texture = self._display_tex
            self.img_widget.canvas.ask_update()

        self._update_status_bar_single(cam_id, unit)
        self._update_cam_indicator()

    def _update_status_bar_single(self, cam_id, unit):
        """نوار وضعیت را برای Single View آپدیت می‌کند."""
        now = time.monotonic()
        if (not hasattr(self, "_sched_cache")
                or now - self._sched_cache[0] > 30
                or self._sched_cache[2] != self.lang):
            self._sched_cache = (now, get_lighting_status_text(self.lang), self.lang)
        sched = self._sched_cache[1]

        cam_name = get_name(self.cameras, cam_id, self.lang)
        is_conn  = unit.pipeline.stream.is_connected
        conn_icon = "●" if is_conn else "○"

        mode_txt = (F("دستی") if self.lang=="fa" else "Manual")                    if unit.light.is_manual else                    (F("هوشمند") if self.lang=="fa" else "Auto")
        light_state = unit.light.is_on

        if self.lang == "fa":
            light = ("[*] " + F("روشن")) if light_state else F("خاموش")
            self.status_label.set_texts(
                f"{conn_icon} {cam_name}  |  {mode_txt}  |  {light}  |  {sched}",
                "", "fa")
        else:
            light = "[*] ON" if light_state else "OFF"
            self.status_label.set_texts(
                "",
                f"{conn_icon} {cam_name}  |  {mode_txt}  |  Light: {light}  |  {sched}",
                "en")

        # دکمه روشنایی
        self.btn_light.disabled  = not unit.light.is_manual
        self.btn_light.text      = (("[*] " + F("خاموش")) if light_state else ("[*] " + F("روشن")))                                     if self.lang=="fa" else                                     ("[*] OFF" if light_state else "[*] ON")
        self.btn_light.background_color = (0.6, 0.4, 0.0, 1) if light_state                                            else (0.25, 0.25, 0.25, 1)

    def _update_status_bar_grid(self):
        """نوار وضعیت را برای Grid View آپدیت می‌کند."""
        n      = len(self.cam_ids)
        active = sum(1 for u in self.camera_units.values()
                     if u.pipeline.stream.is_connected)
        if self.lang == "fa":
            self.status_label.set_texts(
                f"[Grid]  |  {active}/{n} دوربین متصل", "", "fa")
        else:
            self.status_label.set_texts(
                "", f"[Grid]  |  {active}/{n} cameras online", "en")

    def next_camera(self, *_):
        if self.cam_ids:
            self.current_index = (self.current_index+1) % len(self.cam_ids)
            self._stop_idle_units()   # حالا با index جدید محاسبه می‌شود
            self._ensure_unit(self.cam_ids[self.current_index])
            self._refresh_mode_btn()

    def prev_camera(self, *_):
        if self.cam_ids:
            self.current_index = (self.current_index-1) % len(self.cam_ids)
            self._stop_idle_units()   # حالا با index جدید محاسبه می‌شود
            self._ensure_unit(self.cam_ids[self.current_index])
            self._refresh_mode_btn()

    def on_stop(self):
        self._config_watcher.stop()
        if self._telegram:
            self._telegram.stop()
        if hasattr(self, '_event_feed'):
            self._event_feed.stop()
        for unit in self.camera_units.values():
            unit.stop()

    # ─── Hot-reload callback (از ترد watcher، باید به UI thread برگردد) ──

    def _on_config_file_changed(self, added: dict, removed: set, changed: dict):
        """
        CameraConfigWatcher این را از ترد پس‌زمینه فراخوانی می‌کند.
        Clock.schedule_once تضمین می‌کند که تغییرات UI روی main thread اعمال شوند.
        """
        from kivy.clock import Clock
        Clock.schedule_once(
            lambda dt: self._apply_hot_reload(added, removed, changed), 0
        )

    def _apply_hot_reload(self, added: dict, removed: set, changed: dict):
        """اعمال تغییرات config روی UI thread — بدون restart کل برنامه."""
        from camera_store import _fill_defaults

        # دوربین‌های حذف‌شده
        for cam_id in removed:
            self._stop_unit(cam_id)
            self.cameras.pop(cam_id, None)
            if cam_id in self.cam_ids:
                self.cam_ids.remove(cam_id)

        # دوربین‌های جدید
        for cam_id, cfg in added.items():
            self.cameras[cam_id] = _fill_defaults(cfg)
            if cam_id not in self.cam_ids:
                self.cam_ids.append(cam_id)
                self.cam_ids.sort()

        # دوربین‌های تغییریافته
        structural_keys = ("detection_type", "light_gpio_pin", "channel",
                           "lpr_enabled", "lpr_backend")
        for cam_id, cfg in changed.items():
            new_cfg = _fill_defaults(cfg)
            self.cameras[cam_id] = new_cfg

            if cam_id not in self.camera_units:
                # هنوز load نشده — config جدید در build بعدی استفاده می‌شود
                continue

            old_cfg = self.camera_units[cam_id].config
            needs_rebuild = any(
                old_cfg.get(k) != new_cfg.get(k) for k in structural_keys
            )

            if needs_rebuild:
                logger.info(f"[HotReload] rebuild دوربین {cam_id}")
                self._stop_unit(cam_id)
                unit = build_camera_unit(cam_id, new_cfg, self.net, lang=self.lang)
                unit.start()
                self.camera_units[cam_id] = unit
            else:
                # تغییر سطحی — فقط config update
                self.camera_units[cam_id].config.update(new_cfg)
                dur = new_cfg.get("light_on_duration", 120)
                self.camera_units[cam_id].pipeline.light._duration = dur
                self.camera_units[cam_id].set_language(self.lang)
                logger.info(f"[HotReload] config دوربین {cam_id} بدون rebuild به‌روز شد")

        if self.cam_ids:
            self.current_index = min(self.current_index, len(self.cam_ids) - 1)
            self._ensure_unit(self.cam_ids[self.current_index])
        self._refresh_mode_btn()
        logger.info("[HotReload] اعمال تغییرات cameras.json بدون restart کامل شد")


if __name__ == "__main__":
    import multiprocessing as _mp
    # ویندوز: spawn method لازم است (پیش‌فرض ویندوز است ولی صریح تنظیم می‌کنیم)
    _mp.freeze_support()
    try:
        _mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass  # قبلاً تنظیم شده
    SmartLightingApp().run()
