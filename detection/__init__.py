# detection/__init__.py
from .person_detector import PersonDetector
from .vehicle_detector import VehicleDetector
from .combined_detector import CombinedDetector
from .base_detector import BaseDetector

DETECTION_TYPES = ["person", "vehicle", "both"]


def get_detector(camera_config: dict) -> BaseDetector:
    """
    Factory — بر اساس detection_type مناسب‌ترین detector را برمی‌گرداند.
      "person"  → PersonDetector
      "vehicle" → VehicleDetector
      "both"    → CombinedDetector (انسان + خودرو همزمان)
    """
    t = camera_config.get("detection_type", "person")
    if t == "vehicle":
        return VehicleDetector(camera_config)
    elif t == "both":
        return CombinedDetector(camera_config)
    else:
        return PersonDetector(camera_config)
