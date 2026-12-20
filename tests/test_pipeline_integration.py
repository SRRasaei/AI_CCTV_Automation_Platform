# tests/test_pipeline_integration.py
"""
Integration Test — CameraPipeline با وابستگی‌های mock.

چرا integration test و نه unit test؟
  unit test: هر ماژول جداگانه تست می‌شود (مثل test_lighting_schedule.py)
  integration: می‌خواهیم مطمئن شویم که ماژول‌ها با هم درست کار می‌کنند:
    RTSPStream → CameraPipeline → EventBus → DBLogger/Notifier

رویکرد:
  - RTSPStream، Detector، LightController، LPRDetector با mock جایگزین می‌شوند
  - یک فریم dummy به pipeline تزریق می‌شود
  - رویدادهای منتشرشده در EventBus verify می‌شوند

سناریوهای تست:
  1. PERSON_DETECTED وقتی detector انسان پیدا کند
  2. VEHICLE_DETECTED وقتی detector خودرو پیدا کند
  3. INTRUSION وقتی انسان در ROI باشد
  4. وضعیت اتصال: CAMERA_CONNECTED و CAMERA_DISCONNECTED
  5. بدون تشخیص — رویداد DETECTION منتشر می‌شود (با labels خالی)
  6. language switch در حین اجرا
"""

import sys
import os
import time
import threading
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from unittest.mock import MagicMock, patch, PropertyMock

from detection.base_detector import Detection, DetectionResult
from detection.lpr.iran_plate import IranPlate
from events.event_bus import EventBus, bus
from events.event_types import EventType
from events.event_bus import Event


# ─── Fixtures ────────────────────────────────────────────────────────────────

def _dummy_frame(h=480, w=800):
    return np.zeros((h, w, 3), dtype=np.uint8)


def _make_detection(label="person", x=100, y=100, w=50, h=100, conf=0.8):
    return Detection(label=label, bbox=(x, y, w, h), confidence=conf)


def _make_result(*labels):
    dets = [_make_detection(label=l) for l in labels]
    return DetectionResult(detections=dets)


@pytest.fixture(autouse=True)
def clean_bus():
    """هر تست با EventBus تمیز شروع می‌کند."""
    bus.reset()
    yield
    bus.reset()


def _make_pipeline(
    cam_id=1,
    detections=None,
    is_connected=True,
    roi_polygon=None,
    intrusion_enabled=False,
    lang="fa",
):
    """
    یک CameraPipeline با وابستگی‌های mock می‌سازد.
    """
    from camera.camera_pipeline import CameraPipeline

    # ─── Mock: RTSPStream ───
    stream = MagicMock()
    stream.is_connected = is_connected
    frame = _dummy_frame()
    stream.get_frame.return_value = frame

    # ─── Mock: BaseDetector ───
    detector = MagicMock()
    result = _make_result(*detections) if detections else DetectionResult()
    detector.run.return_value = result

    # ─── Mock: LightController ───
    light = MagicMock()
    light.is_manual = False
    light.is_on = False
    type(light).is_manual = PropertyMock(return_value=False)
    type(light).is_on = PropertyMock(return_value=False)

    # ─── Mock: LPRDetector ───
    lpr = MagicMock()
    lpr.enabled = False
    lpr.read_plate.return_value = IranPlate()
    lpr.is_authorized.return_value = False

    # ─── Mock: CameraRenderer ───
    renderer = MagicMock()
    renderer.render.return_value = _dummy_frame()

    config = {
        "detection_type":    "person",
        "outputs":           [],
        "roi_polygon":       roi_polygon or [],
        "intrusion_enabled": intrusion_enabled,
        "people_count_enabled": False,
    }

    pipeline = CameraPipeline(
        cam_id=cam_id,
        config=config,
        stream=stream,
        detector=detector,
        light=light,
        lpr=lpr,
        renderer=renderer,
        name="TestCam",
        lang=lang,
    )
    return pipeline, stream, detector


# ─── سناریو ۱: PERSON_DETECTED ──────────────────────────────────────────────

class TestPersonDetectionEvent:

    def test_person_detected_event_published(self):
        """وقتی detector انسان پیدا کند، PERSON_DETECTED باید منتشر شود."""
        pipeline, stream, detector = _make_pipeline(detections=["person"])

        received = []
        bus.subscribe(EventType.PERSON_DETECTED, lambda e: received.append(e))

        pipeline._process_one_frame()

        assert len(received) == 1
        assert received[0].cam_id == 1

    def test_no_person_no_event(self):
        pipeline, _, _ = _make_pipeline(detections=[])

        received = []
        bus.subscribe(EventType.PERSON_DETECTED, lambda e: received.append(e))

        pipeline._process_one_frame()
        assert received == []

    def test_detection_event_always_published(self):
        """DETECTION عمومی همیشه منتشر می‌شود، حتی بدون تشخیص."""
        pipeline, _, _ = _make_pipeline(detections=[])

        received = []
        bus.subscribe(EventType.DETECTION, lambda e: received.append(e))

        pipeline._process_one_frame()
        assert len(received) == 1


# ─── سناریو ۲: VEHICLE_DETECTED ─────────────────────────────────────────────

class TestVehicleDetectionEvent:

    def test_car_triggers_vehicle_event(self):
        pipeline, _, _ = _make_pipeline(detections=["car"])

        received = []
        bus.subscribe(EventType.VEHICLE_DETECTED, lambda e: received.append(e))

        pipeline._process_one_frame()
        assert len(received) == 1

    def test_truck_triggers_vehicle_event(self):
        pipeline, _, _ = _make_pipeline(detections=["truck"])

        received = []
        bus.subscribe(EventType.VEHICLE_DETECTED, lambda e: received.append(e))

        pipeline._process_one_frame()
        assert len(received) == 1


# ─── سناریو ۳: INTRUSION در ROI ─────────────────────────────────────────────

class TestIntrusionEvent:

    def test_person_in_roi_triggers_intrusion(self):
        """انسان در منطقه ROI باید INTRUSION منتشر کند."""
        # ROI = کل تصویر 800×480
        roi = [[0, 0], [800, 0], [800, 480], [0, 480]]
        pipeline, _, detector = _make_pipeline(
            detections=["person"],
            roi_polygon=roi,
            intrusion_enabled=True,
        )

        received = []
        bus.subscribe(EventType.INTRUSION, lambda e: received.append(e))

        pipeline._process_one_frame()
        assert len(received) == 1
        assert received[0].data.get("count", 0) >= 1

    def test_intrusion_disabled_no_event(self):
        """اگر intrusion_enabled=False باشد، رویداد INTRUSION نباید منتشر شود."""
        roi = [[0, 0], [800, 0], [800, 480], [0, 480]]
        pipeline, _, _ = _make_pipeline(
            detections=["person"],
            roi_polygon=roi,
            intrusion_enabled=False,
        )

        received = []
        bus.subscribe(EventType.INTRUSION, lambda e: received.append(e))

        pipeline._process_one_frame()
        assert received == []

    def test_person_outside_roi_no_intrusion(self):
        """انسان خارج از ROI نباید INTRUSION بدهد."""
        # ROI فقط گوشه راست بالا
        roi = [[600, 0], [800, 0], [800, 200], [600, 200]]
        # انسان در گوشه چپ پایین (x=10, y=300)
        detector_mock = MagicMock()
        det = Detection(label="person", bbox=(10, 300, 50, 100), confidence=0.9)
        detector_mock.run.return_value = DetectionResult(detections=[det])

        from camera.camera_pipeline import CameraPipeline
        stream = MagicMock()
        stream.is_connected = True
        stream.get_frame.return_value = _dummy_frame()
        light = MagicMock()
        type(light).is_manual = PropertyMock(return_value=False)
        type(light).is_on = PropertyMock(return_value=False)
        lpr = MagicMock()
        lpr.enabled = False
        lpr.read_plate.return_value = IranPlate()
        renderer = MagicMock()
        renderer.render.return_value = _dummy_frame()

        pipeline = CameraPipeline(
            cam_id=2, config={
                "detection_type": "person", "outputs": [],
                "roi_polygon": roi, "intrusion_enabled": True,
                "people_count_enabled": False,
            },
            stream=stream, detector=detector_mock, light=light,
            lpr=lpr, renderer=renderer, name="TestCam", lang="fa",
        )

        received = []
        bus.subscribe(EventType.INTRUSION, lambda e: received.append(e))

        pipeline._process_one_frame()
        assert received == []


# ─── سناریو ۴: وضعیت اتصال ──────────────────────────────────────────────────

class TestConnectionEvents:

    def test_disconnection_event_published(self):
        """وقتی اتصال قطع شود، CAMERA_DISCONNECTED باید منتشر شود."""
        pipeline, stream, _ = _make_pipeline(detections=[], is_connected=True)

        # اولین فریم: متصل
        pipeline._process_one_frame()

        received = []
        bus.subscribe(EventType.CAMERA_DISCONNECTED, lambda e: received.append(e))

        # قطع اتصال
        stream.is_connected = False
        stream.get_frame.return_value = None
        pipeline._process_one_frame()

        assert len(received) == 1

    def test_reconnection_event_published(self):
        """بعد از قطعی، وقتی مجدداً متصل شود CAMERA_CONNECTED منتشر شود."""
        pipeline, stream, _ = _make_pipeline(detections=[], is_connected=False)

        # اولین فریم: قطع
        stream.get_frame.return_value = None
        pipeline._process_one_frame()

        received = []
        bus.subscribe(EventType.CAMERA_CONNECTED, lambda e: received.append(e))

        # اتصال مجدد
        stream.is_connected = True
        stream.get_frame.return_value = _dummy_frame()
        pipeline._process_one_frame()

        assert len(received) == 1

    def test_no_duplicate_connection_events(self):
        """اگر وضعیت تغییر نکند، رویداد مکرر نباید منتشر شود."""
        pipeline, stream, _ = _make_pipeline(detections=[], is_connected=True)

        received = []
        bus.subscribe(EventType.CAMERA_CONNECTED, lambda e: received.append(e))
        bus.subscribe(EventType.CAMERA_DISCONNECTED, lambda e: received.append(e))

        # سه فریم پشت سر هم بدون تغییر وضعیت
        for _ in range(3):
            pipeline._process_one_frame()

        assert received == []   # فقط در تغییر وضعیت منتشر می‌شود


# ─── سناریو ۵: fire detection ────────────────────────────────────────────────

class TestFireDetectionEvent:

    def test_fire_label_triggers_fire_event(self):
        pipeline, _, _ = _make_pipeline(detections=["fire"])

        received = []
        bus.subscribe(EventType.FIRE_DETECTED, lambda e: received.append(e))

        pipeline._process_one_frame()
        assert len(received) == 1
        assert received[0].data.get("label") == "fire"

    def test_smoke_label_triggers_fire_event(self):
        pipeline, _, _ = _make_pipeline(detections=["smoke"])

        received = []
        bus.subscribe(EventType.FIRE_DETECTED, lambda e: received.append(e))

        pipeline._process_one_frame()
        assert len(received) == 1
        assert received[0].data.get("label") == "smoke"


# ─── سناریو ۶: language switch ───────────────────────────────────────────────

class TestLanguageSwitch:

    def test_language_switch_no_crash(self):
        """تغییر زبان در حین اجرا نباید crash کند."""
        pipeline, _, _ = _make_pipeline(detections=["person"], lang="fa")

        pipeline._process_one_frame()
        pipeline.set_language("en", "TestCam EN")
        pipeline._process_one_frame()   # باید بدون خطا اجرا شود

        assert pipeline.lang == "en"


# ─── سناریو ۷: snapshot ──────────────────────────────────────────────────────

class TestSnapshot:

    def test_snapshot_returns_none_before_first_frame(self):
        pipeline, _, _ = _make_pipeline(detections=[])
        assert pipeline.snapshot() is None

    def test_snapshot_returns_frame_after_process(self):
        pipeline, _, _ = _make_pipeline(detections=[])
        pipeline._process_one_frame()
        frame = pipeline.snapshot()
        assert frame is not None
        assert frame.shape == (480, 800, 3)

    def test_snapshot_is_copy(self):
        """snapshot باید کپی بگرداند — نه reference."""
        pipeline, _, _ = _make_pipeline(detections=[])
        pipeline._process_one_frame()
        f1 = pipeline.snapshot()
        f2 = pipeline.snapshot()
        # دو کپی مستقل
        assert f1 is not f2
