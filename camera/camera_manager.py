# camera/camera_manager.py
"""
CameraUnit — facade سبک‌وزن.

نکته مهم: رندر فریم نمایشی داخل CameraPipeline (در background thread)
انجام می‌شود. CameraUnit.get_display_frame() فقط آخرین فریم آماده را
برمی‌گرداند — صفر پردازش اضافه روی UI thread.
"""

import numpy as np
import logging
from crypto_utils import decrypt_secret

from camera.rtsp_stream import RTSPStream
from camera.camera_pipeline import CameraPipeline
from camera.camera_renderer import CameraRenderer
from detection import get_detector
from detection.lpr import LPRDetector
from lighting.light_controller import LightController
from lighting.schedule import LightingSchedule

logger = logging.getLogger(__name__)


def _resolve_net(config: dict, global_net: dict) -> dict:
    """
    Fix #8: per-camera DVR/NVR override.
    اگر دوربین فیلدهای cam_host/cam_port/... داشته باشد، آن‌ها را
    روی global_net override می‌کند. بقیه فیلدها از global_net می‌آیند.
    این کار بدون تغییر معماری RTSPStream انجام می‌شود.
    """
    cam_host = config.get("cam_host", "").strip()
    if not cam_host:
        return global_net   # هیچ override ای — همان global

    merged = dict(global_net)
    merged["host"] = cam_host

    cam_port = config.get("cam_port", 0)
    if cam_port:
        merged["port"] = cam_port

    cam_user = config.get("cam_username", "").strip()
    if cam_user:
        merged["username"] = cam_user

    cam_pass = config.get("cam_password", "").strip()
    if not cam_pass and config.get("cam_password_enc"):
        try:
            cam_pass = decrypt_secret(config["cam_password_enc"]).strip()
        except Exception:
            cam_pass = ""
    if cam_pass:
        merged["password"] = cam_pass

    cam_path = config.get("cam_rtsp_path", "").strip()
    if cam_path:
        merged["rtsp_path"] = cam_path

    return merged


def build_camera_unit(
    cam_id: int,
    config: dict,
    net:    dict,
    lang:   str = "fa",
    schedule: LightingSchedule | None = None,
) -> "CameraUnit":
    """
    Factory — وابستگی‌ها را می‌سازد و تزریق می‌کند.
    تنها جایی که get_detector, LightController, LPRDetector ساخته می‌شوند.
    Fix #8: _resolve_net برای per-camera DVR/NVR override.
    """
    name        = config.get(f"name_{lang}", config.get("name_fa", f"cam{cam_id}"))
    cam_net     = _resolve_net(config, net)   # ← per-camera override
    stream      = RTSPStream(config["channel"], name, cam_net)
    detector = get_detector(config)
    light    = LightController(config, schedule=schedule)
    lpr      = LPRDetector(config)
    renderer = CameraRenderer()

    pipeline = CameraPipeline(
        cam_id, config, stream, detector, light, lpr, renderer,
        name=name, lang=lang,
    )
    return CameraUnit(cam_id, config, pipeline, lang)


class CameraUnit:
    """
    Facade سبک — فقط API راحت برای main.py.
    پردازش و رندر واقعی همگی در CameraPipeline (background thread) است.
    """

    def __init__(
        self,
        cam_id:   int,
        config:   dict,
        pipeline: CameraPipeline,
        lang:     str = "fa",
    ):
        self.cam_id   = cam_id
        self.config   = config
        self.pipeline = pipeline
        self.lang     = lang
        self.name     = config.get(f"name_{lang}", config.get("name_fa", ""))

    @property
    def light(self) -> LightController:
        return self.pipeline.light

    def set_language(self, lang: str):
        self.lang = lang
        self.name = self.config.get(f"name_{lang}", self.config.get("name_fa", ""))
        self.pipeline.set_language(lang, self.name)

    def update_network(self, net: dict):
        self.pipeline.stream.update_network(net)

    def start(self):
        self.pipeline.start()

    def stop(self):
        self.pipeline.stop()

    def get_display_frame(self) -> np.ndarray | None:
        """فریم از قبل رندرشده — بدون پردازش اضافه روی UI thread."""
        return self.pipeline.snapshot()
