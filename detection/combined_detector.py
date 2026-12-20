# detection/combined_detector.py
import numpy as np
from .base_detector import BaseDetector, DetectionResult
from .person_detector import PersonDetector
from .vehicle_detector import VehicleDetector

class CombinedDetector(BaseDetector):
    SUPPORTED_LABELS = PersonDetector.SUPPORTED_LABELS + VehicleDetector.SUPPORTED_LABELS

    def _load_model(self):
        self._person  = PersonDetector(self.config)
        self._vehicle = VehicleDetector(self.config)
        self._last_result = DetectionResult()

    def run(self, frame: np.ndarray) -> DetectionResult:
        rp = self._person.run(frame)
        rv = self._vehicle.run(frame)
        self._last_result = DetectionResult(
            detections=rp.detections + rv.detections,
            inference_ms=rp.inference_ms + rv.inference_ms,
        )
        return self._last_result

    @property
    def last_person_detected(self) -> bool:
        return self._person._last_result.found

    @property
    def last_vehicle_detected(self) -> bool:
        return self._vehicle._last_result.found

    @property
    def boxes(self) -> list:
        return self._person.boxes + self._vehicle.boxes
