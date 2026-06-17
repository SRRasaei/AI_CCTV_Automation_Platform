# camera/rtsp_stream.py

import cv2
import threading
import logging
import time
from network_config import build_rtsp_url

logger = logging.getLogger(__name__)

_FRAME_STALE_TIMEOUT = 10.0  # ثانیه — بعد از این مدت فریم stale تلقی می‌شود


class RTSPStream:
    def __init__(self, channel: int, camera_name: str, net: dict):
        self.channel     = channel
        self.camera_name = camera_name
        self.net         = net
        self.url         = build_rtsp_url(net, channel)

        self._cap:    cv2.VideoCapture | None = None
        self._frame:  np.ndarray | None = None
        self._frame_time: float = 0.0       # زمان آخرین فریم معتبر
        self._lock    = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._reconnect_delay = 5

    def update_network(self, net: dict):
        self.net = net
        self.url = build_rtsp_url(net, self.channel)
        # invalidate فریم قدیمی
        with self._lock:
            self._frame = None
            self._frame_time = 0.0

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info(f"[{self.camera_name}] RTSP: {self.url}")

    def _loop(self):
        import numpy as np  # local import to avoid top-level numpy dep
        while self._running:
            cap = cv2.VideoCapture(self.url)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  720)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1280)
            cap.set(cv2.CAP_PROP_BRIGHTNESS,   100)
            # کاهش بافر داخلی OpenCV — کمک به real-time بودن فریم‌ها
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                logger.warning(f"[{self.camera_name}] اتصال ناموفق — {self._reconnect_delay}s")
                cap.release()
                time.sleep(self._reconnect_delay)
                continue

            logger.info(f"[{self.camera_name}] متصل شد.")
            self._cap = cap

            while self._running:
                ok, frame = cap.read()
                if not ok:
                    logger.warning(f"[{self.camera_name}] قطع — reconnect...")
                    break
                with self._lock:
                    self._frame      = frame
                    self._frame_time = time.monotonic()

            cap.release()
            self._cap = None
            # در صورت قطع، فریم را پاک کن تا stale نماند
            with self._lock:
                self._frame = None
            time.sleep(self._reconnect_delay)

    def get_frame(self):
        """فریم معتبر را برمی‌گرداند. اگر stale باشد None."""
        with self._lock:
            if self._frame is None:
                return None
            if time.monotonic() - self._frame_time > _FRAME_STALE_TIMEOUT:
                self._frame = None
                return None
            return self._frame.copy()

    def stop(self):
        self._running = False
        if self._cap:
            self._cap.release()

    @property
    def is_connected(self) -> bool:
        return (self._cap is not None and self._cap.isOpened()
                and time.monotonic() - self._frame_time < _FRAME_STALE_TIMEOUT)
