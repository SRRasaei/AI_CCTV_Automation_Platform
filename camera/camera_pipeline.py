# camera/camera_pipeline.py
"""
CameraPipeline — دریافت فریم، تشخیص، LPR، روشنایی، رویدادها، و رندر.

به‌روزرسانی‌های جدید:
  - فیلتر منطقه‌ی نفوذ (ROI) با استفاده از چندضلعی
  - شمارش افراد با CentroidTracker و انتشار آمار
  - تشخیص آتش و دود و انتشار رویدادهای مربوطه
  - پشتیبانی از detection_type به‌عنوان لیست (چند تشخیص همزمان)
  - نمایش وضعیت اتصال دوربین در UI
"""

import cv2
import threading
import logging
import time
import os
import numpy as np

from camera.rtsp_stream import RTSPStream
from camera.camera_renderer import CameraRenderer
from camera.intrusion_filter import filter_by_polygon
from detection import DetectionResult
from detection.base_detector import BaseDetector
from detection.lpr import LPRDetector, IranPlate
from lighting.light_controller import LightController
from lighting.trigger_engine import TriggerEngine
from events import bus, Event, EventType
from events.clip_recorder import get_recorder

logger = logging.getLogger(__name__)

_DET_W, _DET_H      = 320, 240
_DETECTION_INTERVAL = 0.25   # ~4fps پردازش تشخیص — کافی برای رزبری‌پای


class CameraPipeline:
    """
    Pipeline کامل: stream → detect → LPR → light → render → publish.
    وابستگی‌ها از بیرون تزریق می‌شوند (DI).
    خروجی نهایی (snapshot) فریم آماده نمایش است — UI هیچ پردازشی نمی‌کند.
    """

    def __init__(
        self,
        cam_id:   int,
        config:   dict,
        stream:   RTSPStream,
        detector: BaseDetector,
        light:    LightController,
        lpr:      LPRDetector,
        renderer: CameraRenderer,
        name:     str = "",
        lang:     str = "fa",
    ):
        self.cam_id   = cam_id
        self.config   = config
        self.stream   = stream
        self.detector = detector
        self.light    = light
        self.lpr      = lpr
        self.renderer = renderer
        self.name     = name
        self.lang     = lang

        self._last_result:  DetectionResult   = DetectionResult()
        self._last_plate:   IranPlate         = IranPlate()
        self._display_frame: np.ndarray | None = None
        self._lock    = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

        # ─── LPR غیرهمزمان ──────────────────────────────────────────────────
        # بهینه‌سازی: OCR/denoising پلاک (که می‌تواند چند صد میلی‌ثانیه طول
        # بکشد) قبلاً مستقیماً داخل حلقه‌ی اصلی پردازش فریم اجرا می‌شد و در
        # هر بار اجرا، تشخیص/رندر آن دوربین را برای همان مدت بلاک می‌کرد.
        # حالا OCR در یک ترد جدا اجرا می‌شود؛ حلقه‌ی اصلی فقط جدیدترین
        # نتیجه‌ی آماده را می‌خواند و هیچ‌وقت منتظر آن نمی‌ماند.
        self._last_lpr_plate: IranPlate = IranPlate()
        self._lpr_job_lock  = threading.Lock()
        self._lpr_job: tuple[np.ndarray, tuple] | None = None
        self._lpr_job_event = threading.Event()
        self._lpr_thread: threading.Thread | None = None

        # ─── وضعیت اتصال قبلی — برای تشخیص لحظه‌ی تغییر و انتشار رویداد ───
        # (قبلاً CAMERA_CONNECTED/CAMERA_DISCONNECTED هیچ‌وقت publish نمی‌شدند
        #  با اینکه db_logger و trigger_engine به آن‌ها subscribe بودند)
        self._was_connected: bool | None = None

        # ─── LPR dedup — جلوگیری از انتشار مکرر یک پلاک ──────────────────
        # اگر خودرو در تصویر ثابت بماند، throttle داخلی LPR ممکن است
        # همان پلاک را در بازه‌های کوتاه مجدداً publish کند. این متغیرها
        # آخرین پلاک publish‌شده و زمان آن را نگه می‌دارند تا هر پلاک
        # فقط یک‌بار در هر «دیده‌شدن» رویداد منتشر کند.
        self._last_published_plate: str   = ""
        self._last_plate_time:      float = 0.0
        _LPR_DEDUP_WINDOW = 5.0  # ثانیه — در همین تایم‌فریم، پلاک تکراری ignore می‌شود
        self._LPR_DEDUP_WINDOW = _LPR_DEDUP_WINDOW

        # ─── TriggerEngine (خروجی‌های چندگانه GPIO) ───
        outputs = config.get('outputs', [])
        if outputs:
            self._trigger_engine = TriggerEngine(cam_id, outputs)
        else:
            self._trigger_engine = None

        # ─── منطقه‌ی نفوذ (ROI) ───
        self.intrusion_polygon = config.get("roi_polygon", [])
        self.intrusion_enabled = config.get("intrusion_enabled", False)
        self._last_intrusion_publish = 0  # برای throttle

        # ─── شمارش افراد ───
        self.people_count_enabled = config.get("people_count_enabled", False)
        self._tracker = None
        self._last_stats_publish = 0
        if self.people_count_enabled:
            try:
                from tracking.centroid_tracker import CentroidTracker
                line_y = config.get("people_count_line_y", _DET_H // 2)  # در مختصات 320x240
                self._tracker = CentroidTracker(max_disappeared=15, max_distance=60)
                self._tracker.line_y = line_y  # خط در مختصات کوچک
                logger.info(f"[{name}] شمارش افراد فعال شد (خط در y={line_y})")
            except ImportError as e:
                logger.error(f"[{name}] خطا در بارگذاری CentroidTracker: {e}")
                self.people_count_enabled = False

    def start(self):
        self.stream.start()
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        if self.lpr.enabled:
            self._lpr_thread = threading.Thread(
                target=self._lpr_worker_loop, daemon=True,
                name=f"lpr-{self.cam_id}",
            )
            self._lpr_thread.start()

    def stop(self):
        self._running = False
        self.stream.stop()
        self.light.cleanup()
        if self._trigger_engine:
            self._trigger_engine.cleanup()

    def set_language(self, lang: str, name: str):
        """صرفاً flag به‌روزرسانی می‌شود — اعمال در فریم بعدی رندر می‌شود."""
        with self._lock:
            self.lang = lang
            self.name = name

    @property
    def is_connected(self) -> bool:
        """وضعیت اتصال دوربین (از RTSPStream)."""
        return self.stream.is_connected

    # ─── حلقه‌ی اصلی پردازش ──────────────────────────────────────────────────

    def _loop(self):
        # ─── profiling (فقط در صورت فعال بودن CCTV_PROFILE) ────────────
        profile_out = os.environ.get("CCTV_PROFILE", "")
        if profile_out:
            import cProfile, pstats, io
            pr = cProfile.Profile()
            _frame_count = 0
            _PROFILE_FRAMES = 300   # ~75 ثانیه در 4fps
            logger.info(f"[{self.name}] پروفایلر فعال — {_PROFILE_FRAMES} فریم اندازه‌گیری می‌شود")
            while self._running and _frame_count < _PROFILE_FRAMES:
                try:
                    pr.enable()
                    self._process_one_frame()
                    pr.disable()
                    _frame_count += 1
                except Exception as e:
                    pr.disable()
                    logger.error(f"[{self.name}] خطا در پردازش فریم: {e}", exc_info=True)
                    time.sleep(0.2)
            # ذخیره نتایج
            sio = io.StringIO()
            ps  = pstats.Stats(pr, stream=sio).sort_stats("cumulative")
            ps.print_stats(20)
            report = sio.getvalue()
            report_path = profile_out.replace(".prof", f"_cam{self.cam_id}.prof")
            try:
                pr.dump_stats(report_path)
                logger.info(f"[{self.name}] پروفایل ذخیره شد: {report_path}")
            except Exception:
                pass
            logger.info(f"[{self.name}] Top-20 cumulative:\n{report}")
            # ادامه بدون profiling
        while self._running:
            try:
                self._process_one_frame()
            except Exception as e:
                # هیچ استثنایی نباید thread پردازش را بکشد
                logger.error(f"[{self.name}] خطا در پردازش فریم: {e}", exc_info=True)
                time.sleep(0.2)

    def _process_one_frame(self):
        t0    = time.monotonic()
        frame = self.stream.get_frame()
        if frame is None:
            # حتی وقتی فریمی نیست هم وضعیت اتصال ممکن است تغییر کرده باشد
            self._publish_connection_change(self.stream.is_connected)
            time.sleep(0.05)
            return

        # ── وضعیت اتصال ──
        is_connected = self.stream.is_connected
        self._publish_connection_change(is_connected)

        # ── ۱. تشخیص روی فریم کوچک ──
        small = cv2.resize(frame, (_DET_W, _DET_H))
        result = self.detector.run(small)

        # ── ۲. اعمال فیلتر ROI (اگر فعال باشد) ──
        if self.intrusion_enabled and self.intrusion_polygon:
            # تبدیل polygon به مختصات کوچک (320x240)
            sx = _DET_W / 800   # 800 = DISPLAY_WIDTH
            sy = _DET_H / 480   # 480 = DISPLAY_HEIGHT
            small_poly = [(int(x * sx), int(y * sy)) for x, y in self.intrusion_polygon]
            result.detections = filter_by_polygon(result.detections, small_poly, _DET_W, _DET_H)

            # تشخیص INTRUSION: اگر در ROI شخصی باشد
            if result.has_label("person"):
                now = time.time()
                if now - self._last_intrusion_publish > 2.0:  # throttle 2 ثانیه
                    bus.publish(Event(
                        EventType.INTRUSION,
                        self.cam_id,
                        data={"count": len(result.by_label("person"))}
                    ))
                    self._last_intrusion_publish = now

        # ── ۳. LPR (پلاک‌خوانی) ──
        plate = self._run_lpr(frame, result)

        # ── ۴. شمارش افراد (اگر فعال باشد) ──
        if self._tracker and self.people_count_enabled:
            person_dets = result.by_label("person")
            centroids = []
            for det in person_dets:
                x, y, w, h = det.bbox
                cx = x + w // 2
                cy = y + h // 2
                centroids.append((cx, cy))

            # به‌روزرسانی tracker
            if centroids:
                self._tracker.update(centroids)
            else:
                self._tracker.update([])  # برای حذف اشیاء ناپدید

            # انتشار آمار هر ۵ ثانیه
            now = time.time()
            if now - self._last_stats_publish > 5.0:
                bus.publish(Event(
                    type=EventType.PEOPLE_COUNT_UPDATE,
                    cam_id=self.cam_id,
                    data={
                        "inside": self._tracker.inside_count,
                        "entered": self._tracker.count_in,
                        "exited": self._tracker.count_out
                    }
                ))
                self._last_stats_publish = now

        # ── ۵. کنترل روشنایی (TriggerEngine یا Legacy) ──
        if result.found:
            if self._trigger_engine is None:
                self.light.trigger()

        # ── ۶. انتشار رویدادها ──
        self._publish(result, plate)

        # ── ۷. رندر فریم نمایشی ──
        with self._lock:
            lang, name = self.lang, self.name

        # استخراج نوع‌های تشخیص فعال
        raw_det   = self.config.get("detection_type", "person")
        det_types = raw_det if isinstance(raw_det, list) else [raw_det]

        # آماده‌سازی آمار برای رندر (اگر شمارش فعال باشد)
        stats = None
        if self._tracker and self.people_count_enabled:
            stats = {
                "inside": self._tracker.inside_count,
                "entered": self._tracker.count_in,
                "exited": self._tracker.count_out,
            }

        display = self.renderer.render(
            frame       = frame,
            result      = result,
            detector    = self.detector,
            cam_name    = name,
            lang        = lang,
            is_manual   = self.light.is_manual,
            light_is_on = self.light.is_on,
            det_types   = det_types,
            last_plate  = plate.formatted if plate.valid else "",
            plate_auth  = self.lpr.is_authorized(plate) if plate.valid else False,
            polygon     = self.intrusion_polygon if self.intrusion_enabled else None,
            stats       = stats,
            connected   = is_connected,   # <-- ارسال وضعیت اتصال به رندر
        )

        with self._lock:
            self._last_result    = result
            self._last_plate     = plate
            self._display_frame  = display

        # ── ۸. ارسال فریم به ClipRecorder (برای ضبط کلیپ رویداد) ──
        # نکته‌ی موقت برای دیباگ: قبلاً این‌جا `except Exception: pass` بود
        # که هر خطایی را کاملاً بی‌صدا می‌بلعید — یعنی اگر ClipRecorder به
        # هر دلیلی fail می‌شد، هیچ‌وقت در لاگ دیده نمی‌شد. الان لاگ می‌شود
        # (فقط یک‌بار به ازای هر دوربین، نه هر فریم، تا لاگ پر از تکرار نشود)
        # تا علت واقعی قطع‌شدن ضبط کلیپ پیدا شود.
        try:
            get_recorder().push_frame(self.cam_id, display)
        except Exception as _clip_err:
            if not getattr(self, "_clip_error_logged", False):
                logger.error(f"[دیباگ ClipRecorder] cam{self.cam_id}: {_clip_err}")
                self._clip_error_logged = True

        # کنترل نرخ پردازش
        elapsed = time.monotonic() - t0
        sleep_time = max(0.0, _DETECTION_INTERVAL - elapsed)
        time.sleep(sleep_time)

    # ─── وضعیت اتصال ──────────────────────────────────────────────────────

    def _publish_connection_change(self, is_connected: bool):
        """
        اگر وضعیت اتصال دوربین نسبت به فریم قبلی تغییر کرده باشد،
        رویداد CAMERA_CONNECTED یا CAMERA_DISCONNECTED منتشر می‌شود.
        این رویدادها قبلاً تعریف و subscribe شده بودند (در db_logger و
        trigger_engine) اما هیچ‌جا publish نمی‌شدند.
        """
        if self._was_connected is None:
            # اولین بار — فقط وضعیت اولیه را ثبت کن، رویداد لازم نیست
            self._was_connected = is_connected
            return
        if is_connected == self._was_connected:
            return
        self._was_connected = is_connected
        event_type = EventType.CAMERA_CONNECTED if is_connected else EventType.CAMERA_DISCONNECTED
        bus.publish(Event(event_type, self.cam_id, data={"name": self.name}))
        logger.info(f"[{self.name}] {'اتصال برقرار شد' if is_connected else 'اتصال قطع شد'}")

    # ─── LPR ──────────────────────────────────────────────────────────────

    def _run_lpr(self, frame: np.ndarray, result: DetectionResult) -> IranPlate:
        """
        محاسبه‌ی bbox خودرو و ارسال آن به ترد LPR — کاملاً غیربلاک‌کننده.
        آخرین نتیجه‌ی آماده (از OCR قبلی) فوراً برگردانده می‌شود؛ حلقه‌ی اصلی
        هیچ‌وقت منتظر OCR/denoising نمی‌ماند.
        """
        if not self.lpr.enabled:
            return IranPlate()

        vehicle_labels = {"car", "truck", "bus", "motorcycle"}
        vehicles = [d for d in result.detections if d.label in vehicle_labels]
        if vehicles:
            best = max(vehicles, key=lambda d: d.area)
            sx = frame.shape[1] / _DET_W
            sy = frame.shape[0] / _DET_H
            bbox = (int(best.bbox[0]*sx), int(best.bbox[1]*sy),
                    int(best.bbox[2]*sx), int(best.bbox[3]*sy))
            # جدیدترین job را ثبت کن — اگر ترد LPR هنوز کار قبلی را تمام نکرده
            # باشد، job قدیمی به‌سادگی بازنویسی می‌شود (فقط جدیدترین فریم مهم است)
            with self._lpr_job_lock:
                self._lpr_job = (frame, bbox)
            self._lpr_job_event.set()

        with self._lock:
            return self._last_lpr_plate

    def _lpr_worker_loop(self):
        """
        ترد جداگانه‌ی OCR/denoising پلاک. کاملاً مستقل از حلقه‌ی اصلی
        تشخیص/رندر — یک OCR کند (مخصوصاً easyocr روی رزبری‌پای) باعث
        افت fps دوربین نمی‌شود. throttle داخلی (_OCR_INTERVAL) همچنان
        داخل LPRDetector اعمال می‌شود.
        """
        while self._running:
            triggered = self._lpr_job_event.wait(timeout=0.5)
            if not triggered:
                continue
            self._lpr_job_event.clear()
            with self._lpr_job_lock:
                job = self._lpr_job
                self._lpr_job = None
            if job is None:
                continue
            frame, bbox = job
            try:
                plate = self.lpr.read_plate(frame, vehicle_bbox=bbox)
                with self._lock:
                    self._last_lpr_plate = plate
            except Exception as e:
                logger.error(f"[{self.name}] خطا در ترد LPR: {e}", exc_info=True)

    # ─── انتشار رویدادها ────────────────────────────────────────────────────

    def _publish(self, result: DetectionResult, plate: IranPlate):
        # رویداد عمومی تشخیص
        bus.publish(Event(
            type=EventType.DETECTION, cam_id=self.cam_id,
            data={"labels": list(result.labels)},
        ))

        # تشخیص انسان
        if result.has_label("person"):
            bus.publish(Event(EventType.PERSON_DETECTED, self.cam_id))

        # تشخیص خودرو
        if any(result.has_label(l)
               for l in ("car", "truck", "bus", "motorcycle")):
            bus.publish(Event(EventType.VEHICLE_DETECTED, self.cam_id))

        # تشخیص سقوط (جدید — YOLOv8-Pose + تایید زمانی)
        if result.has_label("fall"):
            bus.publish(Event(
                EventType.FALL_DETECTED,
                self.cam_id,
                data={"label": "fall"},
            ))

        # تشخیص آتش و دود (جدید)
        if result.has_label("fire"):
            bus.publish(Event(
                EventType.FIRE_DETECTED,
                self.cam_id,
                data={"label": "fire"}
            ))
        if result.has_label("smoke"):
            bus.publish(Event(
                EventType.FIRE_DETECTED,
                self.cam_id,
                data={"label": "smoke"}
            ))

        # پلاک
        if plate.valid:
            authorized = self.lpr.is_authorized(plate)
            now        = time.time()
            plate_key  = plate.compact  # فرمت کوتاه بدون فاصله برای مقایسه

            # dedup: فقط اگر پلاک جدید است یا window منقضی شده publish کن
            is_new_plate = (
                plate_key != self._last_published_plate or
                (now - self._last_plate_time) > self._LPR_DEDUP_WINDOW
            )
            if is_new_plate:
                self._last_published_plate = plate_key
                self._last_plate_time      = now
                bus.publish(Event(
                    type=EventType.PLATE_DETECTED, cam_id=self.cam_id,
                    data={"plate": plate.formatted, "authorized": authorized},
                ))
                bus.publish(Event(
                    type=EventType.ACCESS_GRANTED if authorized else EventType.ACCESS_DENIED,
                    cam_id=self.cam_id,
                    data={"plate": plate.formatted},
                ))

    # ─── snapshot برای UI ─────────────────────────────────────────────────

    def snapshot(self) -> np.ndarray | None:
        """
        فریم از قبل رندرشده را برمی‌گرداند — هیچ پردازشی در این تابع انجام نمی‌شود.
        UI thread با هر fps که بخواهد می‌تواند این را صدا بزند بدون نگرانی performance.
        """
        with self._lock:
            return self._display_frame.copy() if self._display_frame is not None else None