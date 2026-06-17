# detection/person_detector.py

import cv2
import numpy as np
from .base_detector import BaseDetector


class PersonDetector(BaseDetector):
    """
    تشخیص انسان با HOG + CLAHE.
    بهینه برای تصویر ورودی 320×240 (کاهش بار رزبری‌پای).
    """

    def _load_model(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        # winStride بزرگ‌تر = سریع‌تر، دقت کمی کمتر
        self.win_stride = (12, 12)   # به جای (8,8) — ~2x سریع‌تر
        self.padding    = (4, 4)
        self.scale      = 1.08       # به جای 1.05 — pyramid کمتر

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.boxes  = []

    def detect(self, frame: np.ndarray) -> bool:
        """
        ورودی: فریم 320×240 (از قبل resize شده در camera_manager).
        min_detection_area هم متناسباً کوچک‌تر است.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = self._clahe.apply(gray)

        boxes, weights = self.hog.detectMultiScale(
            gray,
            winStride=self.win_stride,
            padding=self.padding,
            scale=self.scale,
        )

        self.boxes = []
        if len(boxes) == 0:
            return False

        # min_detection_area را برای 320×240 تنظیم می‌کنیم (÷4 نسبت به 640×480)
        scaled_area = self.min_detection_area / 4

        for i, (x, y, w, h) in enumerate(boxes):
            weight = float(weights[i]) if i < len(weights) else 0.0
            if w * h >= scaled_area and weight >= self.confidence_threshold:
                self.boxes.append((x, y, w, h, weight))

        return len(self.boxes) > 0

    def draw_detections(self, frame: np.ndarray) -> np.ndarray:
        # رسم توسط camera_manager انجام می‌شود (scaled)
        return frame
