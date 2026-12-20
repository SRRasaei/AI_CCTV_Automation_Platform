# detection/yolo_detector.py
"""
YoloDetector — پشتیبانی از YOLOv8, YOLOv11, YOLO-NAS

نصب:
    pip install ultralytics          # YOLOv8 / YOLOv11
    pip install super-gradients      # YOLO-NAS

استفاده در cameras.json:
    "detection_type": "yolo"
    "yolo_model": "yolov8n.pt"      # nano=سریع‌ترین روی رزبری‌پای
    "yolo_classes": [0, 2, 3, 7]    # 0=person, 2=car, 3=motorcycle, 7=truck
    "yolo_device": "cpu"            # یا "cuda" اگر GPU دارید

بهینه‌سازی حافظه:
    مدل YOLO بین تمام دوربین‌ها به اشتراک گذاشته می‌شود تا از بارگذاری
    چندین نمونه‌ی جداگانه جلوگیری شود. کلید کش: (model_path, device)
"""

import time
import logging
import threading
import numpy as np
from .base_detector import BaseDetector, Detection, DetectionResult

logger = logging.getLogger(__name__)

# ─── کش سراسری برای مدل‌های YOLO ────────────────────────────────────────────
# کلید: (model_path, device)  →  مقدار: نمونه‌ی مدل
_MODEL_CACHE = {}
_MODEL_CACHE_LOCK = threading.Lock()

# Fix: قفل سراسری برای inference.
# مدل بین تمام دوربین‌ها به اشتراک گذاشته می‌شود (برای صرفه‌جویی در حافظه)،
# اما هر دوربین در ترد جدای خودش پردازش می‌شود. اجرای همزمان forward pass
# روی یک نمونه‌ی مدل ultralytics/torch از چند ترد مختلف thread-safe نیست
# و می‌تواند نتایج نادرست یا کرش تولید کند. این قفل اجرای inference را
# serialize می‌کند — هزینه‌ی آن کم است چون GIL پایتون در طول inference
# واقعی (که اکثراً در کد C/C++ اجرا می‌شود) آزاد می‌شود.
_INFERENCE_LOCK = threading.Lock()


def _get_cached_model(model_path: str, device: str):
    """
    بارگذاری یا بازیابی مدل از کش (thread-safe).
    اگر مدل قبلاً بارگذاری شده باشد، همان نمونه برگردانده می‌شود.
    """
    key = (model_path, device)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    with _MODEL_CACHE_LOCK:
        if key not in _MODEL_CACHE:
            try:
                from ultralytics import YOLO
                logger.info(f"بارگذاری مدل YOLO: {model_path} روی {device}")
                _MODEL_CACHE[key] = YOLO(model_path)
            except Exception as e:
                logger.error(f"خطا در بارگذاری مدل YOLO: {e}")
                raise
        return _MODEL_CACHE[key]


# ─── نگاشت COCO class id → label خوانا ─────────────────────────────────────
_COCO_LABELS = {
    0:  "person",
    2:  "car",
    3:  "motorcycle",
    5:  "bus",
    7:  "truck",
    9:  "traffic light",
    11: "stop sign",
    15: "cat",
    16: "dog",
    24: "backpack",
    26: "handbag",
    28: "suitcase",
    39: "bottle",
    56: "chair",
    57: "couch",
    60: "dining table",
    63: "laptop",
    67: "cell phone",
}


class YoloDetector(BaseDetector):
    """
    Detector مبتنی بر YOLO — یک مدل، چند کلاس همزمان.

    مزایا نسبت به HOG + MOG2:
      ✓ دقت بالاتر
      ✓ False Positive کمتر
      ✓ تشخیص همزمان ده‌ها کلاس
      ✓ آماده برای LPR، تشخیص چهره، آتش، ...

    مدل‌های پیشنهادی برای رزبری‌پای:
      yolov8n.pt  — کوچک‌ترین، ~3-5 fps روی Pi4
      yolov8s.pt  — متوسط،  ~1-2 fps روی Pi4
    """

    SUPPORTED_LABELS = tuple(_COCO_LABELS.values())

    def _load_model(self):
        self._model = None
        self._model_type = None
        self._last_result = DetectionResult()

        model_path = self.config.get("yolo_model", "yolov8n.pt")
        device = self.config.get("yolo_device", "cpu")
        cfg_classes = self.config.get("yolo_classes", None)
        self._filter_classes = set(cfg_classes) if cfg_classes else None
        self._device = device

        # ── تلاش برای بارگذاری با کش ──────────────────────────────────
        try:
            # استفاده از مدل کش‌شده
            self._model = _get_cached_model(model_path, device)
            self._model_type = "ultralytics"
            logger.info(f"YOLOv8/v11 بارگذاری شد (اشتراکی): {model_path} [{device}]")
            return
        except Exception as e:
            logger.warning(f"ultralytics در دسترس نیست: {e}")

        # ── تلاش برای YOLO-NAS (fallback) ─────────────────────────────
        try:
            from super_gradients.training import models
            self._model = models.get("yolo_nas_s", pretrained_weights="coco")
            self._model_type = "nas"
            logger.info("YOLO-NAS بارگذاری شد.")
            return
        except ImportError:
            logger.warning("super-gradients نصب نیست. pip install super-gradients")
        except Exception as e:
            logger.warning(f"خطا در بارگذاری YOLO-NAS: {e}")

        logger.error("هیچ backend YOLO در دسترس نیست. detector غیرفعال شد.")
        self._enabled = False

    def run(self, frame: np.ndarray) -> DetectionResult:
        if not self._enabled or self._model is None:
            return DetectionResult()

        t0 = time.monotonic()
        detections = []

        try:
            if self._model_type == "ultralytics":
                with _INFERENCE_LOCK:
                    detections = self._run_ultralytics(frame)
            elif self._model_type == "nas":
                with _INFERENCE_LOCK:
                    detections = self._run_nas(frame)
        except Exception as e:
            logger.error(f"خطا در YOLO inference: {e}")

        self._last_result = DetectionResult(
            detections=detections,
            inference_ms=(time.monotonic() - t0) * 1000,
        )
        return self._last_result

    def _run_ultralytics(self, frame: np.ndarray) -> list[Detection]:
        results = self._model(frame, verbose=False, device=self._device)[0]
        out = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if self._filter_classes and cls_id not in self._filter_classes:
                continue
            conf = float(box.conf[0])
            if conf < self.confidence_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = _COCO_LABELS.get(cls_id, f"class_{cls_id}")
            out.append(Detection(
                label=label, confidence=conf,
                bbox=(x1, y1, x2 - x1, y2 - y1),
                meta={"cls_id": cls_id},
            ))
        return out

    def _run_nas(self, frame: np.ndarray) -> list[Detection]:
        import torch
        results = self._model.predict(frame, conf=self.confidence_threshold)
        out = []
        for pred in results:
            for bbox, conf, cls_id in zip(
                pred.prediction.bboxes_xyxy,
                pred.prediction.confidence,
                pred.prediction.labels,
            ):
                cls_id = int(cls_id)
                if self._filter_classes and cls_id not in self._filter_classes:
                    continue
                x1, y1, x2, y2 = map(int, bbox)
                label = _COCO_LABELS.get(cls_id, f"class_{cls_id}")
                out.append(Detection(
                    label=label, confidence=float(conf),
                    bbox=(x1, y1, x2 - x1, y2 - y1),
                ))
        return out

    @property
    def boxes(self) -> list:
        return [(d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3], d.confidence)
                for d in self._last_result.detections]