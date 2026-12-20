# detection/person_detector.py
"""
⚠️ LEGACY: این detector بر اساس HOG (Histogram of Oriented Gradients، الگوریتم
۲۰۰۵) است. محدودیت شناخته‌شده: اشخاص نیمه‌دیده/در گوشه‌ی فریم را ضعیف تشخیص
می‌دهد (ذات الگوریتم، نه یک باگ قابل رفع با tuning). برای تشخیص واقعی انسان،
از YoloDetector (detection_type="yolo") استفاده کنید که یک شبکه‌ی یادگیری
عمیق واقعی است و این محدودیت را ندارد. این فایل فقط برای سازگاری قدیمی یا
سیستم‌های بسیار محدود (بدون توان اجرای YOLO) نگه داشته شده، دیگر پیش‌فرض
پروژه نیست (نگاه کنید camera_store.py: _DEFAULTS["detection_type"]).
"""
import time
import cv2
import numpy as np
from .base_detector import BaseDetector, Detection, DetectionResult, get_shared_gray

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

class PersonDetector(BaseDetector):
    SUPPORTED_LABELS = ("person",)

    def _load_model(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.win_stride = (12, 12)
        self.padding    = (4, 4)
        self.scale      = 1.08
        self._last_result = DetectionResult()

    def run(self, frame: np.ndarray) -> DetectionResult:
        t0   = time.monotonic()
        # بهینه‌سازی: اگر detector دیگری (مثلاً vehicle/fire) قبلاً روی همین
        # فریم gray محاسبه کرده، همان استفاده می‌شود (بدون cvtColor تکراری)
        gray = get_shared_gray(frame)
        gray = _CLAHE.apply(gray)

        boxes, weights = self.hog.detectMultiScale(
            gray, winStride=self.win_stride,
            padding=self.padding, scale=self.scale,
        )

        min_area = self.min_detection_area / 4   # 320×240 scale
        dets = []
        for i, (x, y, w, h) in enumerate(boxes):
            conf = float(weights[i]) if i < len(weights) else 0.0
            if w * h >= min_area and conf >= self.confidence_threshold:
                dets.append(Detection("person", conf, (x, y, w, h)))

        self._last_result = DetectionResult(dets, (time.monotonic()-t0)*1000)
        return self._last_result

    @property
    def boxes(self) -> list:
        return [(d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3], d.confidence)
                for d in self._last_result.detections]
