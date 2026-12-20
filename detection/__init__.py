# detection/__init__.py
"""
ماژول تشخیص – Factory و ترکیب‌کننده‌ی detectorها.

این ماژول تمام detectorهای موجود را Export می‌کند و یک تابع Factory
برای ساخت detector مناسب بر اساس تنظیمات دوربین ارائه می‌دهد.
"""

import logging

from .base_detector import BaseDetector, Detection, DetectionResult
from .person_detector import PersonDetector
from .vehicle_detector import VehicleDetector
from .combined_detector import CombinedDetector
from .yolo_detector import YoloDetector
from .fire_detector import FireDetector   # <-- اضافه شد
from .fall_detector import FallDetector   # <-- اضافه شد (YOLOv8-Pose)

logger = logging.getLogger(__name__)

# لیست انواع تشخیص قابل پشتیبانی (برای UI و اعتبارسنجی)
DETECTION_TYPES = [
    "person",      # ⚠️ legacy: HOG — دیگر پیش‌فرض نیست، از "yolo" استفاده کنید
    "vehicle",     # ⚠️ legacy: MOG2 — دیگر پیش‌فرض نیست، از "yolo" استفاده کنید
    "yolo",        # تشخیص چندکلاسه‌ی مدرن با YOLOv8 (توصیه‌شده برای person/car)
    "fire",        # تشخیص آتش / دود (سنتی یا YOLO آموزش‌دیده)
    "fall",        # تشخیص سقوط با YOLOv8-Pose + تایید زمانی
    "both",        # ترکیب person + vehicle (قدیمی)
    # در آینده: "intrusion", "crowd", ...
]


class CompositeDetector(BaseDetector):
    """
    یک detector ترکیبی که چندین detector را همزمان اجرا می‌کند.
    خروجی همه‌ی detectorها را جمع‌آوری کرده و به‌صورت یک DetectionResult برمی‌گرداند.
    زمان کل inference برابر مجموع زمان‌های هر detector است.
    """

    SUPPORTED_LABELS = tuple()  # در زمان اجرا از detectorهای زیرمجموعه جمع می‌شود

    def __init__(self, camera_config: dict, detectors: list[BaseDetector]):
        self.config = camera_config
        self.detectors = detectors
        self._enabled = True
        self._load_model()   # بارگذاری مدل‌های زیرمجموعه

    def _load_model(self):
        """بارگذاری مدل هر detector زیرمجموعه."""
        for d in self.detectors:
            d._load_model()

    def run(self, frame) -> DetectionResult:
        """اجرای همه‌ی detectorها و جمع‌آوری نتایج."""
        all_dets = []
        total_ms = 0.0
        for d in self.detectors:
            if d.enabled:
                result = d.run(frame)
                all_dets.extend(result.detections)
                total_ms += result.inference_ms
        return DetectionResult(all_dets, total_ms)

    @property
    def boxes(self):
        """برای سازگاری با کدهای legacy (مثل CameraRenderer)."""
        all_boxes = []
        for d in self.detectors:
            if hasattr(d, 'boxes'):
                all_boxes.extend(d.boxes)
        return all_boxes


def get_detector(camera_config: dict) -> BaseDetector:
    """
    Factory – بر اساس `detection_type` مناسب‌ترین detector را می‌سازد.

    پشتیبانی از:
      - رشته‌ی تکی: "person", "vehicle", "yolo", "fire", "both"
      - لیست: ["person", "vehicle"], ["person", "fire"], ...

    اگر `detection_type` برابر `"both"` باشد، همان CombinedDetector قدیمی برگردانده می‌شود
    (برای سازگاری با کدهای قبلی). در غیر این صورت، یک CompositeDetector از نوع‌های موجود ساخته می‌شود.
    """
    det_type = camera_config.get("detection_type", "person")

    # اگر رشته است، به لیست تبدیل کن
    if isinstance(det_type, str):
        det_types = [det_type]
    else:
        det_types = det_type  # لیست

    # پشتیبانی از "both" به‌عنوان میان‌بر person+vehicle
    if "both" in det_types:
        # اگر دقیقاً "both" باشد یا همراه با دیگران، می‌توانیم CombinedDetector برگردانیم
        # اما برای انعطاف بیشتر، آن را به person و vehicle ترجمه می‌کنیم
        idx = det_types.index("both")
        det_types.pop(idx)
        det_types.extend(["person", "vehicle"])

    # نگاشت نوع → کلاس detector
    DETECTOR_MAP = {
        "person":  PersonDetector,
        "vehicle": VehicleDetector,
        "yolo":    YoloDetector,
        "fire":    FireDetector,
        "fall":    FallDetector,
        # در آینده می‌توان سایر کلاس‌ها را اضافه کرد
    }

    # ساخت detectorها بر اساس نوع‌های موجود
    #
    # Fix: قبلاً برای هر نوعی که در DETECTOR_MAP نبود (مثل "fall", "crowd",
    # "intrusion" که هیچ‌کدام detector واقعی ندارند)، به‌صورت silent یک
    # PersonDetector (HOG) اضافه ساخته می‌شد. اگر detection_type شامل چند
    # نوع ناموجود بود (که در UI قدیمی امکانش بود)، همان تعداد HOG detector
    # اضافه روی هر فریم اجرا می‌شد — مصرف CPU زیاد و کاملاً بی‌فایده، چون
    # نتیجه‌شان هیچ‌وقت به‌عنوان "fall"/"crowd" استفاده نمی‌شد (فقط چند بار
    # "person" اضافه تشخیص داده می‌شد). حالا نوع ناشناخته فقط لاگ می‌شود و
    # هیچ detectorی برایش ساخته نمی‌شود.
    detectors = []
    for t in set(det_types):  # حذف تکراری‌ها
        cls = DETECTOR_MAP.get(t)
        if cls is not None:
            detectors.append(cls(camera_config))
        else:
            logger.warning(
                f"نوع تشخیص ناشناخته یا هنوز پیاده‌نشده نادیده گرفته شد: '{t}' "
                f"(detector ساخته نمی‌شود)"
            )

    # اگر هیچ detector معتبری وجود نداشت → PersonDetector پیش‌فرض
    if not detectors:
        detectors.append(PersonDetector(camera_config))

    # اگر فقط یک detector وجود داشت، همان را برگردان
    if len(detectors) == 1:
        return detectors[0]

    # در غیر این صورت، CompositeDetector بساز
    return CompositeDetector(camera_config, detectors)


# Export کردن همه‌ی کلاس‌های مهم برای استفاده در سایر ماژول‌ها
__all__ = [
    "BaseDetector",
    "Detection",
    "DetectionResult",
    "PersonDetector",
    "VehicleDetector",
    "CombinedDetector",
    "YoloDetector",
    "FireDetector",
    "FallDetector",
    "CompositeDetector",
    "get_detector",
    "DETECTION_TYPES",
]