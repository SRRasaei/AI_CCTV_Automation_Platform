# detection/combined_detector.py

import numpy as np
from .base_detector import BaseDetector
from .person_detector import PersonDetector
from .vehicle_detector import VehicleDetector


class CombinedDetector(BaseDetector):
    """تشخیص همزمان انسان و خودرو روی فریم 320×240."""

    def _load_model(self):
        self._person  = PersonDetector(self.config)
        self._vehicle = VehicleDetector(self.config)

    def detect(self, frame: np.ndarray) -> bool:
        p = self._person.detect(frame)
        v = self._vehicle.detect(frame)
        return p or v

    def draw_detections(self, frame: np.ndarray) -> np.ndarray:
        return frame   # رسم توسط camera_manager

    @property
    def last_person_detected(self) -> bool:
        return len(self._person.boxes) > 0

    @property
    def last_vehicle_detected(self) -> bool:
        return len(self._vehicle.boxes) > 0

    @property
    def boxes(self) -> list:
        """ترکیب boxes هر دو detector برای رسم."""
        return self._person.boxes + self._vehicle.boxes
