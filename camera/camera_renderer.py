# camera/camera_renderer.py
"""
CameraRenderer — رندر فریم نمایشی.

طراحی overlay:
  ┌─────────────────────────────────────────┐
  │ [نام دوربین — راست]   [حالت — چپ]      │  ردیف ۱ (y=8)
  │                        [چراغ — چپ]      │  ردیف ۲ (y=26)
  │ [تشخیص ۱ — راست]                        │  ردیف ۳ (y=44)  ← بعد از نوار
  │ [تشخیص ۲ — راست]                        │  ردیف ۴ (y=60)
  └─────────────────────────────────────────┘
  [پلاک — راست، پایین]
  [چندضلعی ROI — سبز]
  [آمار شمارش — گوشه‌ی چپ پایین]
  [وضعیت اتصال — در صورت قطعی]

قانون RTL/LTR:
  فارسی: نام دوربین راست-بالا، وضعیت چپ-بالا، تشخیص راست (زیر نوار)
  انگلیسی: نام دوربین چپ-بالا، وضعیت راست-بالا، تشخیص چپ (زیر نوار)

اصلاحات V4.1:
  Fix #1 — مثلث سبز در گوشه:
    _draw_polygon حالا مساحت polygon را بررسی می‌کند. اگر مساحت کمتر
    از ۱٪ فریم باشد (داده‌ی اشتباه یا مختصات 320×240 به‌جای 800×480)،
    polygon رسم نمی‌شود.

  Fix #2 — آیکون‌های تشخیص به صورت □ (empty box):
    کاراکتر ✓ (U+2713) در گلیف‌های فونت فارسی cv2_put_persian وجود
    ندارد و به صورت □ رندر می‌شد. جایگزین ASCII «[*]» و «[ ]» استفاده
    می‌شود که در همه فونت‌ها موجود هستند.

  Fix #3 — متن فارسی معکوس روی jعبه‌های تشخیص:
    anchor در _draw_boxes برای زبان فارسی از "lt" به "rt" تغییر کرد
    و x هم از x1+2 به x2-2 تبدیل شد تا متن RTL از راست شروع شود.
"""

import cv2
import numpy as np
from detection import DetectionResult
from detection.base_detector import BaseDetector
from detection.label_map import get_label, get_color, LABEL_MAP
from config import DISPLAY_WIDTH, DISPLAY_HEIGHT
from utils import cv2_put_persian

_DET_W, _DET_H = 320, 240
_BAR_H = 36   # ارتفاع نوار بالا


class CameraRenderer:
    """Stateless — render on demand."""

    def render(
        self,
        frame:         np.ndarray,
        result:        DetectionResult,
        detector:      BaseDetector,
        cam_name:      str,
        lang:          str,
        is_manual:     bool,
        light_is_on:   bool,
        det_types:     list[str],   # لیست نوع‌های تشخیص فعال
        last_plate:    str = "",
        plate_auth:    bool = False,
        polygon:       list = None,  # نقاط چندضلعی ROI
        stats:         dict = None,  # آمار شمارش افراد
        connected:     bool = True,  # وضعیت اتصال دوربین (جدید)
    ) -> np.ndarray:
        """
        رندر فریم با تمام overlayها.
        اگر connected False باشد، صفحه تیره شده و پیام اتصال نمایش داده می‌شود.
        """
        display = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

        # اگر دوربین متصل نیست، پیام قطعی را نمایش بده و برگردان
        if not connected:
            display = (display * 0.3).astype(np.uint8)
            # Fix: ایموجی 📡 حذف شد — فونت فارسی مورد استفاده در
            # cv2_put_persian گلیف این ایموجی را ندارد، در نتیجه به‌جای آن
            # یک باکس خالی (□) رندر می‌شد (دقیقاً همان چیزی که در اسکرین‌شات
            # دیده می‌شد).
            msg = "اتصال برقرار نیست" if lang == "fa" else "No Connection"
            cv2_put_persian(
                display, msg,
                (DISPLAY_WIDTH // 2, DISPLAY_HEIGHT // 2),
                font_size=28, color=(0, 0, 200), anchor="lc"
            )
            # یک نوار وضعیت کوچک هم نشان دهیم
            cv2.putText(display, "Disconnected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return display

        # رندر کامل در حالت عادی
        self._draw_boxes(display, result, lang)
        self._draw_overlay(display, result, cam_name, lang,
                           is_manual, light_is_on, det_types)
        self._draw_plate(display, last_plate, plate_auth)
        self._draw_polygon(display, polygon)
        self._draw_stats(display, stats)
        return display

    # ─── جعبه‌های تشخیص ──────────────────────────────────────────────────────
    def _draw_boxes(self, display: np.ndarray, result: DetectionResult, lang: str):
        sx = DISPLAY_WIDTH  / _DET_W
        sy = DISPLAY_HEIGHT / _DET_H
        for det in result.detections:
            x, y, w, h = det.bbox
            x1 = int(x * sx);  y1 = int(y * sy)
            x2 = int((x+w)*sx); y2 = int((y+h)*sy)
            color = get_color(det.label)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            label_txt = f"{get_label(det.label, lang)} {det.confidence:.0%}"
            ty = max(y1 - 4, _BAR_H + 14)
            # Fix: قبلاً anchor همیشه "lt" (left-top) بود که برای متن فارسی
            # (RTL) باعث می‌شد متن از چپ شروع شود و کاراکترها معکوس دیده
            # شوند. در حالت فارسی anchor باید "rt" (right-top) باشد تا متن
            # از راست جعبه شروع و به چپ ادامه یابد — سازگار با جهت خط RTL.
            text_anchor = "rt" if lang == "fa" else "lt"
            text_x = x2 - 2 if lang == "fa" else x1 + 2
            display[:] = cv2_put_persian(
                display, label_txt, (text_x, ty),
                font_size=12, color=color, anchor=text_anchor,
            )

    # ─── پلاک (پایین تصویر) ──────────────────────────────────────────────────
    def _draw_plate(self, display: np.ndarray, plate_text: str, authorized: bool):
        if not plate_text:
            return
        h, w = display.shape[:2]
        color = (0, 230, 80) if authorized else (0, 60, 230)
        # نوار نیمه‌شفاف پایین
        display[h - 30:h, :] = (display[h - 30:h, :] * 0.45).astype(np.uint8)
        display[:] = cv2_put_persian(
            display, plate_text,
            (w - 8, h - 20),
            font_size=15, color=color, anchor="rt",
        )

    # ─── منطقه‌ی نفوذ (ROI) ─────────────────────────────────────────────────
    def _draw_polygon(self, display: np.ndarray, polygon: list):
        """
        رسم چندضلعی ROI روی فریم با رنگ سبز نیمه‌شفاف.
        polygon: لیست نقاط [(x1,y1), (x2,y2), ...] در مختصات 800x480

        Fix: قبلاً هر polygon با ≥۳ نقطه بدون بررسی اندازه رسم می‌شد.
        اگر نقاط ROI به اشتباه با مختصات کوچک (مثلاً در مختصات 320×240
        به‌جای 800×480) ذخیره شده باشند، یک مثلث کوچک در گوشه‌ی تصویر
        رسم می‌شد. حالا حداقل مساحت (MIN_AREA) چک می‌شود؛ polygonهای
        خیلی کوچک نادیده گرفته می‌شوند.
        """
        if not polygon or len(polygon) < 3:
            return
        pts = np.array(polygon, np.int32).reshape((-1, 1, 2))

        # Fix: بررسی حداقل مساحت — اگر polygon آنقدر کوچک است که
        # احتمالاً یک داده‌ی اشتباه است (مثلاً مختصات 320×240 به‌جای
        # 800×480)، رسم نمی‌شود. حداقل مساحت = 1% از مساحت کل فریم.
        h, w = display.shape[:2]
        min_area = w * h * 0.01   # 1% → برای 800×480 ≈ 3840 پیکسل²
        area = abs(cv2.contourArea(pts))
        if area < min_area:
            return
        cv2.polylines(display, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
        # پر کردن با رنگ نیمه‌شفاف (اختیاری)
        overlay = display.copy()
        cv2.fillPoly(overlay, [pts], (0, 255, 0))
        cv2.addWeighted(overlay, 0.15, display, 0.85, 0, display)

    # ─── آمار شمارش افراد ──────────────────────────────────────────────────
    def _draw_stats(self, display: np.ndarray, stats: dict):
        """
        نمایش آمار شمارش افراد در گوشه‌ی چپ پایین.
        stats: {'inside': int, 'entered': int, 'exited': int}
        """
        if not stats:
            return
        h, w = display.shape[:2]
        text = f"Inside: {stats.get('inside', 0)}  In: {stats.get('entered', 0)}  Out: {stats.get('exited', 0)}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x0, y0 = 8, h - 12
        x1, y1 = x0 + tw + 8, y0 - th - 6
        cv2.rectangle(display, (x0, y0 - th - 8), (x1, y1), (0, 0, 0), -1)
        cv2.putText(display, text, (x0 + 4, y0 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    # ─── overlay اطلاعات ─────────────────────────────────────────────────────
    def _draw_overlay(
        self,
        frame:       np.ndarray,
        result:      DetectionResult,
        cam_name:    str,
        lang:        str,
        is_manual:   bool,
        light_is_on: bool,
        det_types:   list[str],
    ):
        h, w = frame.shape[:2]
        fa = (lang == "fa")

        # ── نوار نیمه‌شفاف بالا ──────────────────────────────────────────────
        frame[0:_BAR_H, :] = (frame[0:_BAR_H, :] * 0.38).astype(np.uint8)

        # ── ردیف ۱: نام دوربین (یک طرف) + حالت (طرف دیگر) ──────────────────
        if fa:
            name_x,  name_anc  = w - 8, "rt"   # نام: راست
            status_x, status_anc = 8,   "lt"   # حالت: چپ
        else:
            name_x,  name_anc  = 8,    "lt"    # نام: چپ
            status_x, status_anc = w - 8, "rt" # حالت: راست

        # نام دوربین
        frame[:] = cv2_put_persian(
            frame, cam_name, (name_x, 6),
            font_size=16, anchor=name_anc,
        )

        # حالت (Auto/Manual)
        mc = (255, 155, 0) if is_manual else (60, 190, 60)
        mode_txt = ("دستی" if is_manual else "هوشمند") if fa \
                   else ("Manual" if is_manual else "Auto")
        frame[:] = cv2_put_persian(
            frame, mode_txt, (status_x, 5),
            font_size=12, color=mc, anchor=status_anc,
        )

        # ── ردیف ۲: وضعیت چراغ (همان طرف حالت) ─────────────────────────────
        lc = (0, 200, 255) if light_is_on else (70, 70, 70)
        light_txt = ("روشن" if light_is_on else "خاموش") if fa \
                    else ("ON" if light_is_on else "OFF")
        frame[:] = cv2_put_persian(
            frame, light_txt, (status_x, 22),
            font_size=12, color=lc, anchor=status_anc,
        )

        # ── وضعیت تشخیص (زیر نوار، همان طرف نام) ────────────────────────────
        det_lines = self._detection_lines(result, det_types, lang)
        det_x, det_anc = (name_x, name_anc)
        for i, (txt, col) in enumerate(det_lines):
            # Fix: در حالت فارسی (RTL) مارکر [*]/[ ] باید در سمت چپ متن
            # فارسی قرار گیرد. ترتیب صحیح: «[*] انسان» — مارکر + فاصله +
            # نام. با anchor="rt" و شروع از راست، این ترتیب درست رندر می‌شود.
            frame[:] = cv2_put_persian(
                frame, txt,
                (det_x, _BAR_H + 4 + i * 18),
                font_size=13, color=col, anchor=det_anc,
            )

    # ─── خطوط وضعیت تشخیص ───────────────────────────────────────────────────
    def _detection_lines(
        self,
        result:    DetectionResult,
        det_types: list[str],
        lang:      str,
    ) -> list[tuple[str, tuple]]:
        """
        برای هر نوع تشخیص فعال یک خط — [*] یا [ ] + نام.
        با label_map: هر کلاس جدید خودکار نمایش داده می‌شود.

        Fix: کاراکتر ✓ (U+2713) از مجموعه‌ی گلیف‌های فونت فارسی
        مورد استفاده در cv2_put_persian خارج است و به صورت □ رندر
        می‌شد — دقیقاً همان مشکل 📡 که قبلاً رفع شد. جایگزین‌های
        ASCII «[*]» و «[ ]» در تمام فونت‌ها موجود هستند.
        """
        lines = []

        # نگاشت det_type → label های مرتبط
        _TYPE_LABELS = {
            "person":  ["person"],
            "vehicle": ["car", "truck", "bus", "motorcycle"],
            "yolo":    list(LABEL_MAP.keys()),
            "fire":    ["fire", "smoke"],
            "fall":    ["fall"],
            "crowd":   ["crowd"],
        }

        detected_labels = set(result.labels)

        for dt in det_types:
            related = _TYPE_LABELS.get(dt, [dt])
            found   = any(l in detected_labels for l in related)

            if found:
                matched = next((l for l in related if l in detected_labels), related[0])
                name  = get_label(matched, lang)
                color = get_color(matched)
            else:
                name  = get_label(related[0], lang) if related else dt
                color = (100, 100, 100)

            # Fix: از [*] و [ ] به‌جای ✓ و - استفاده می‌شود تا در فونت
            # فارسی cv2_put_persian به صورت □ (empty box) رندر نشود.
            marker = "[*]" if found else "[ ]"
            lines.append((f"{marker} {name}", color))

        return lines