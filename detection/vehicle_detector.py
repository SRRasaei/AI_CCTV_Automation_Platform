# detection/vehicle_detector.py

import cv2
import numpy as np
import os
from .base_detector import BaseDetector

_CASCADE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "assets", "haarcascade_car.xml"
)

# kernel ثابت — یک بار ساخته می‌شود
_KERNEL_3 = np.ones((3, 3), np.uint8)   # 3×3 به جای 5×5 — سریع‌تر


class VehicleDetector(BaseDetector):
    """
    تشخیص خودرو با MOG2 Motion Detection.
    ورودی: فریم 320×240.
    Haar Cascade حذف شد — MOG2 برای پارکینگ/کوچه کافی و سریع‌تر است.
    """

    def _load_model(self):
        # MOG2 با history کوتاه‌تر — سریع‌تر adapt می‌شود
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=40,
            detectShadows=False,   # حذف shadow detection = سریع‌تر
        )
        self.boxes = []
        # min area برای 320×240 (÷4 نسبت به 640×480)
        self._motion_area_min = 1500

    def detect(self, frame: np.ndarray) -> bool:
        """ورودی: فریم 320×240."""
        self.boxes = []

        # Grayscale برای MOG2 — سریع‌تر از BGR
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fg   = self.bg_sub.apply(gray)

        # morphology سبک با kernel 3×3
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  _KERNEL_3)
        fg = cv2.dilate(fg, _KERNEL_3, iterations=2)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c in contours:
            area = cv2.contourArea(c)
            if area < self._motion_area_min:
                continue
            x, y, w, h = cv2.boundingRect(c)
            # خودروها عرض بیشتری از ارتفاع دارند
            if 1.1 <= w / max(h, 1) <= 5.0:
                self.boxes.append((x, y, w, h, "motion"))

        return len(self.boxes) > 0

    def draw_detections(self, frame: np.ndarray) -> np.ndarray:
        # رسم توسط camera_manager انجام می‌شود
        return frame
