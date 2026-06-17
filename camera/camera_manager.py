# camera/camera_manager.py

import cv2
import numpy as np
import threading
import logging
import time
from camera.rtsp_stream import RTSPStream
from detection import get_detector
from detection.combined_detector import CombinedDetector
from lighting import LightController
from config import DISPLAY_WIDTH, DISPLAY_HEIGHT
from utils import cv2_put_persian

logger = logging.getLogger(__name__)

# ─── تنظیمات پردازش ───────────────────────────────────────────────────────
# اندازه کوچک برای detection — کاهش بار پردازشی رزبری‌پای
_DET_W, _DET_H = 320, 240     # نصف 640×480 → 4x سریع‌تر در HOG

# interval پردازش — روی رزبری‌پای 4 مقدار 0.25 پایدار است
_DETECTION_INTERVAL = 0.25    # ~4 fps پردازش، نمایش جداست


class CameraUnit:
    def __init__(self, cam_id: int, camera_config: dict, net: dict, lang: str = "fa"):
        self.cam_id = cam_id
        self.config = camera_config
        self.lang   = lang
        self.name   = camera_config.get(f"name_{lang}", camera_config.get("name_fa", ""))

        self.stream   = RTSPStream(camera_config["channel"], self.name, net)
        self.detector = get_detector(camera_config)
        self.light    = LightController(camera_config)

        # آخرین فریم آماده نمایش (با overlay)
        self._display_frame: np.ndarray | None = None
        # آخرین boxes تشخیص — برای رسم روی فریم نمایشی جدید
        self._det_boxes: list = []
        self._detected: bool  = False

        self._lock     = threading.Lock()
        self._running  = False
        self._proc_thread: threading.Thread | None = None

    def set_language(self, lang: str):
        self.lang = lang
        self.name = self.config.get(f"name_{lang}", self.config.get("name_fa", ""))

    def update_network(self, net: dict):
        self.stream.update_network(net)

    def start(self):
        self.stream.start()
        self._running = True
        self._proc_thread = threading.Thread(target=self._loop, daemon=True)
        self._proc_thread.start()

    # ─── حلقه پردازش ──────────────────────────────────────────────────────
    def _loop(self):
        while self._running:
            t0 = time.monotonic()

            frame = self.stream.get_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            # ── detection روی تصویر کوچک‌شده ──
            small = cv2.resize(frame, (_DET_W, _DET_H))
            detected = self.detector.detect(small)

            if detected:
                self.light.trigger()

            # ── آماده‌سازی فریم نمایشی ──
            # resize به اندازه نمایش (بدون copy اضافه)
            display = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
            self._draw_boxes_scaled(display, frame.shape)
            self._overlay(display, detected)

            with self._lock:
                self._display_frame = display
                self._detected = detected

            elapsed = time.monotonic() - t0
            wait = max(0.0, _DETECTION_INTERVAL - elapsed)
            if wait > 0:
                time.sleep(wait)

    def _draw_boxes_scaled(self, display: np.ndarray, orig_shape: tuple):
        """
        مستطیل‌های detection را از اندازه _DET به اندازه display مقیاس می‌دهد.
        از frame.copy() استفاده نمی‌کند.
        """
        sx = DISPLAY_WIDTH  / _DET_W
        sy = DISPLAY_HEIGHT / _DET_H

        boxes = getattr(self.detector, "boxes", [])
        for box in boxes:
            if len(box) == 5:
                x, y, w, h, extra = box
                color  = (0, 255, 0) if not isinstance(extra, str) else \
                         (0, 0, 255) if extra == "haar" else (255, 165, 0)
                label  = f"P:{extra:.2f}" if isinstance(extra, float) else f"V({extra})"
            else:
                continue
            x1, y1 = int(x*sx), int(y*sy)
            x2, y2 = int((x+w)*sx), int((y+h)*sy)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display, label, (x1, max(y1-4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # ─── overlay اطلاعات ──────────────────────────────────────────────────
    def _overlay(self, frame: np.ndarray, detected: bool):
        h, w = frame.shape[:2]

        # نوار نیمه‌شفاف — in-place بدون array جدید
        frame[0:42, 0:w] = (frame[0:42, 0:w] * 0.40).astype(np.uint8)

        # ── نام دوربین: راست‌چین فارسی ──
        anchor = "rt" if self.lang == "fa" else "lt"
        name_x = w - 8 if self.lang == "fa" else 8
        frame[:] = cv2_put_persian(
            frame, self.name, (name_x, 8),
            font_size=17, anchor=anchor
        )

        det_type = self.config["detection_type"]

        # ── وضعیت تشخیص: چپ فریم ──
        if det_type == "both" and isinstance(self.detector, CombinedDetector):
            p_det = self.detector.last_person_detected
            v_det = self.detector.last_vehicle_detected
            p_txt = (f"{'✓' if p_det else '-'} Person"  if self.lang == "en"
                     else f"{'✓' if p_det else '-'} انسان")
            v_txt = (f"{'✓' if v_det else '-'} Vehicle" if self.lang == "en"
                     else f"{'✓' if v_det else '-'} خودرو")
            # متن انگلیسی چپ، فارسی راست
            det_x   = 8     if self.lang == "en" else w - 8
            det_anc = "lt"  if self.lang == "en" else "rt"
            frame[:] = cv2_put_persian(
                frame, p_txt, (det_x, 4), font_size=13,
                color=(0,255,0) if p_det else (110,110,110), anchor=det_anc)
            frame[:] = cv2_put_persian(
                frame, v_txt, (det_x, 20), font_size=13,
                color=(0,200,255) if v_det else (110,110,110), anchor=det_anc)
        else:
            det_fa = {"person": "انسان", "vehicle": "خودرو"}.get(det_type, det_type)
            det_en = {"person": "Person", "vehicle": "Vehicle"}.get(det_type, det_type)
            det_txt = det_en if self.lang == "en" else det_fa
            sc  = (0, 220, 0) if detected else (130, 130, 130)
            det_x   = 8    if self.lang == "en" else w - 8
            det_anc = "lt" if self.lang == "en" else "rt"
            frame[:] = cv2_put_persian(
                frame, f"{'✓' if detected else '-'} {det_txt}",
                (det_x, 10), font_size=14, color=sc, anchor=det_anc)

        # ── چراغ + حالت: گوشه مخالف نام ──
        if self.lang == "en":
            light_txt = "ON"   if self.light.is_on     else "OFF"
            mode_txt  = "[M]"  if self.light.is_manual else "[A]"
            info_x, info_anc = 8, "lt"   # چپ برای انگلیسی
        else:
            light_txt = "روشن"   if self.light.is_on     else "خاموش"
            mode_txt  = "دستی"   if self.light.is_manual else "هوشمند"
            info_x, info_anc = w - 8, "rt"  # راست برای فارسی — ولی ستون چپ

        lc = (0, 210, 255) if self.light.is_on   else (65, 65, 65)
        mc = (255, 170, 0) if self.light.is_manual else (90, 190, 90)

        # چراغ و حالت در ستون چپ تصویر (برعکس نام دوربین)
        status_x   = w - 8 if self.lang == "en" else 8
        status_anc = "rt"  if self.lang == "en" else "lt"
        frame[:] = cv2_put_persian(
            frame, mode_txt,  (status_x, 8),  font_size=13, color=mc, anchor=status_anc)
        frame[:] = cv2_put_persian(
            frame, light_txt, (status_x, 24), font_size=13, color=lc, anchor=status_anc)

    def get_display_frame(self) -> np.ndarray | None:
        with self._lock:
            if self._display_frame is None:
                return None
            # کپی می‌گیریم تا thread اصلی و thread پردازش روی یک array کار نکنند
            return self._display_frame.copy()

    def stop(self):
        self._running = False
        self.stream.stop()
        self.light.cleanup()
