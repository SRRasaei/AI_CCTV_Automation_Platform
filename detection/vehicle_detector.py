# detection/vehicle_detector.py
"""
⚠️ LEGACY: این detector بر اساس MOG2 (تفاضل پس‌زمینه/حرکت) است، نه یک مدل
یادگیری‌شده. محدودیت شناخته‌شده: هر جسم متحرک با ابعاد/نسبت مناسب (سایه،
شاخه‌ی درخت در باد، هر چیز دیگر) را می‌تواند «خودرو» تشخیص دهد، چون اصلاً
مفهوم «شکل خودرو» را نمی‌شناسد، فقط «چیزی این‌جا حرکت کرد». shadow-removal
(detectShadows=True) بخشی از این مشکل (ادغام سایه‌ی خودِ خودرو با آن) را حل
می‌کند، ولی اشیاء متحرک نامرتبط دیگر را فیلتر نمی‌کند. برای تشخیص واقعی
خودرو، از YoloDetector (detection_type="yolo") استفاده کنید. این فایل فقط
برای سازگاری قدیمی یا سیستم‌های بسیار محدود نگه داشته شده، دیگر پیش‌فرض
پروژه نیست (نگاه کنید camera_store.py: _DEFAULTS["detection_type"]).
"""
import time
import cv2
import numpy as np
from .base_detector import BaseDetector, Detection, DetectionResult, get_shared_gray

_K3 = np.ones((3, 3), np.uint8)

class VehicleDetector(BaseDetector):
    SUPPORTED_LABELS = ("car", "motorcycle", "bus", "truck")

    def _load_model(self):
        # Fix: قبلاً detectShadows=False بود — یعنی سایه‌ی متحرک ماشین
        # (مثلاً روی جاده‌ی خاکی در نور کم‌زاویه) به‌عنوان بخشی از «پیش‌زمینه‌ی
        # متحرک» با خودِ ماشین در یک contour ادغام می‌شد و یک باکس غول‌پیکر
        # می‌ساخت که هم ماشین و هم مسیر سایه‌اش را دربر می‌گرفت. حالا
        # detectShadows=True است؛ MOG2 پیکسل‌های سایه را جدا (خاکستری،
        # مقدار ۱۲۷) از پیش‌زمینه‌ی واقعی (سفید، ۲۵۵) علامت‌گذاری می‌کند،
        # و در run() با threshold فقط پیش‌زمینه‌ی واقعی نگه داشته می‌شود.
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=True)
        # مورد ۳: از config می‌خواند نه مقدار ثابت
        # برای تصویر 320×240 (÷4 نسبت به 640×480)
        raw_area = self.config.get("min_detection_area", 6000)
        self._motion_min = max(100, raw_area // 4)
        self._last_result = DetectionResult()

    def run(self, frame: np.ndarray) -> DetectionResult:
        t0   = time.monotonic()
        # بهینه‌سازی: استفاده از gray مشترک بین detectorها (به‌جای cvtColor تکراری)
        gray = get_shared_gray(frame)
        fg   = self.bg_sub.apply(gray)
        # با detectShadows=True: پیش‌زمینه‌ی واقعی=255، سایه=127، پس‌زمینه=0.
        # threshold سخت‌گیرانه (>200) فقط پیش‌زمینه‌ی واقعی را نگه می‌دارد و
        # سایه را دور می‌ریزد — دقیقاً همان چیزی که باعث باکس غول‌پیکر می‌شد.
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        fg   = cv2.morphologyEx(fg, cv2.MORPH_OPEN, _K3)
        fg   = cv2.dilate(fg, _K3, iterations=2)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in contours:
            if cv2.contourArea(c) < self._motion_min:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if 1.1 <= w / max(h, 1) <= 5.0:
                dets.append(Detection("car", 0.75, (x, y, w, h),
                                      meta={"method": "motion"}))

        self._last_result = DetectionResult(dets, (time.monotonic()-t0)*1000)
        return self._last_result

    @property
    def boxes(self) -> list:
        return [(d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3], "motion")
                for d in self._last_result.detections]
