# detection/base_detector.py

from __future__ import annotations
import threading
import cv2
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


# ─────────────────────────────────────────────────────────────────────────────
# get_shared_gray — جلوگیری از تبدیل grayscale تکراری
# ─────────────────────────────────────────────────────────────────────────────
# وقتی چند detector روی یک فریم اجرا می‌شوند (مثلاً person + vehicle + fire
# همزمان، از طریق CompositeDetector)، هرکدام قبلاً جداگانه
# cv2.cvtColor(frame, COLOR_BGR2GRAY) را روی همان فریم صدا می‌زدند —
# یعنی تا ۳ بار تبدیل تکراری برای یک فریم. این تابع با یک کش سبک
# (thread-local، چون هر دوربین یک ترد پردازش جداگانه دارد) همان نتیجه را
# بین detectorهای یک فریم به اشتراک می‌گذارد.
_gray_cache = threading.local()


def get_shared_gray(frame: np.ndarray) -> np.ndarray:
    """grayscale فریم را برمی‌گرداند — با کش بر اساس identity همان آبجکت frame."""
    cached = getattr(_gray_cache, "entry", None)
    if cached is not None and cached[0] is frame:
        return cached[1]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _gray_cache.entry = (frame, gray)
    return gray


# ─────────────────────────────────────────────────────────────────────────────
# Detection — خروجی استاندارد همه detectorها
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Detection:
    """
    یک شیء تشخیص‌داده‌شده.
    همه detectorها (HOG, YOLO, LPR, Face, ...) این فرمت را برمی‌گردانند.
    """
    label:      str             # نام کلاس: "person", "car", "plate", "face", ...
    confidence: float           # اطمینان: 0.0 تا 1.0
    bbox:       tuple[int,int,int,int]  # x, y, w, h  (در اندازه فریم ورودی detector)
    meta:       dict = field(default_factory=dict)
    # meta می‌تواند شامل باشد:
    #   plate_text: str          — پلاک خوانده‌شده
    #   track_id: int            — شناسه track (برای شمارش)
    #   face_id: str             — شناسه چهره
    #   fall_score: float        — امتیاز تشخیص سقوط
    #   fire_score: float        — امتیاز آتش/دود

    @property
    def area(self) -> int:
        return self.bbox[2] * self.bbox[3]

    def scale(self, sx: float, sy: float) -> "Detection":
        """کپی با bbox مقیاس‌شده برای تبدیل از اندازه detection به اندازه نمایش."""
        x, y, w, h = self.bbox
        return Detection(
            label=self.label,
            confidence=self.confidence,
            bbox=(int(x*sx), int(y*sy), int(w*sx), int(h*sy)),
            meta=self.meta,
        )


# ─────────────────────────────────────────────────────────────────────────────
# DetectionResult — خروجی یک فریم کامل
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class DetectionResult:
    detections: list[Detection] = field(default_factory=list)
    inference_ms: float = 0.0   # زمان inference برای profiling

    @property
    def found(self) -> bool:
        return len(self.detections) > 0

    def by_label(self, label: str) -> list[Detection]:
        return [d for d in self.detections if d.label == label]

    def has_label(self, label: str) -> bool:
        return any(d.label == label for d in self.detections)

    @property
    def labels(self) -> set[str]:
        return {d.label for d in self.detections}


# ─────────────────────────────────────────────────────────────────────────────
# BaseDetector — کلاس پایه
# ─────────────────────────────────────────────────────────────────────────────
class BaseDetector(ABC):
    """
    همه detectorها از این کلاس ارث می‌برند.
    خروجی استاندارد: DetectionResult

    زیرکلاس‌های فعلی:  PersonDetector, VehicleDetector, CombinedDetector
    زیرکلاس‌های آینده: YoloDetector, LPRDetector, FaceDetector,
                       FallDetector, FireDetector, IntrusionDetector, ...
    """

    # کلاس‌هایی که این detector تشخیص می‌دهد
    # زیرکلاس باید override کند
    SUPPORTED_LABELS: tuple[str, ...] = ()

    def __init__(self, camera_config: dict):
        self.config               = camera_config
        self.confidence_threshold = camera_config.get("confidence_threshold", 0.5)
        self.min_detection_area   = camera_config.get("min_detection_area", 3000)
        self._enabled             = True
        self._load_model()

    @abstractmethod
    def _load_model(self):
        """بارگذاری مدل — در زیرکلاس پیاده‌سازی می‌شود."""
        pass

    @abstractmethod
    def run(self, frame: np.ndarray) -> DetectionResult:
        """
        اجرای inference روی فریم و برگرداندن نتیجه ساختارمند.
        فریم ممکن است resize‌شده باشد (320×240 برای سرعت).
        """
        pass

    # backward compatibility — کد قدیمی که bool می‌خواهد
    def detect(self, frame: np.ndarray) -> bool:
        return self.run(frame).found

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    # برای overlay و debug
    @property
    def boxes(self) -> list:
        """فرمت legacy برای _draw_boxes_scaled در camera_manager."""
        return []
