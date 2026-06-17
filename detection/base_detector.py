# detection/base_detector.py - کلاس پایه تشخیص

import cv2
import numpy as np
from abc import ABC, abstractmethod


class BaseDetector(ABC):
    """
    کلاس پایه برای همه detector ها.
    هر نوع تشخیص (انسان/خودرو) از این کلاس ارث می‌برد.
    """

    def __init__(self, camera_config: dict):
        self.config = camera_config
        self.confidence_threshold = camera_config.get("confidence_threshold", 0.5)
        self.min_detection_area = camera_config.get("min_detection_area", 3000)
        self._load_model()

    @abstractmethod
    def _load_model(self):
        """بارگذاری مدل تشخیص - در زیرکلاس پیاده‌سازی می‌شود"""
        pass

    @abstractmethod
    def detect(self, frame: np.ndarray) -> bool:
        """
        تشخیص از روی فریم.
        Returns: True اگر شیء مورد نظر تشخیص داده شد
        """
        pass

    def draw_detections(self, frame: np.ndarray) -> np.ndarray:
        """رسم مستطیل‌های تشخیص روی فریم برای نمایش"""
        return frame
