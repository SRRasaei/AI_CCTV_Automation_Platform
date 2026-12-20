# events/clip_recorder.py
"""
ClipRecorder — ضبط کلیپ ویدئویی هنگام رویدادهای مهم.

معماری (نسخه‌ی session-based با تمدید خودکار):
  - هر دوربین یک circular buffer از فریم‌های خام نگه می‌دارد (pre-event)
  - وقتی رویداد trigger منتشر می‌شود:
      ۱. اگر session فعالی برای این دوربین نباشد: یک session جدید باز
         می‌شود، فریم‌های pre-event نوشته می‌شوند، و پایان session روی
         (لحظه‌ی رویداد + POST_SECONDS) تنظیم می‌شود.
      ۲. اگر session فعالی از قبل باز باشد: پایانش تمدید می‌شود به
         (لحظه‌ی این رویداد جدید + POST_SECONDS) — دقیقاً رفتار «تمدید
         نوار زمانی» که کاربر خواسته: هر تشخیص جدید در طول ضبط، ۳۰ ثانیه
         از همان لحظه اضافه می‌کند، نه این‌که کلیپ را قطع/از‌نو کند.
      ۳. session تا وقتی چیزی trigger نشود ادامه دارد، بعد بسته می‌شود.

Fix تاریخچه‌ای (نسخه‌ی قبلی):
  قبلاً هر رویداد یک job با post_seconds=10 ثابت می‌ساخت و رویدادهای
  بعدی در همان بازه‌ی کوتاه dedup (نادیده گرفته) می‌شدند — یعنی کلیپ
  هیچ‌وقت تمدید نمی‌شد، فقط یک‌بار با طول ثابت ضبط می‌شد. حالا رویداد
  جدید حین ضبط باعث تمدید می‌شود، نه دور انداختن یا نادیده‌گرفتن.

  هم‌چنین قبلاً فقط INTRUSION/FIRE_DETECTED/ACCESS_DENIED کلیپ می‌ساختند؛
  PERSON_DETECTED و VEHICLE_DETECTED با اینکه در camera_pipeline.py
  منتشر می‌شدند، اصلاً به ClipRecorder subscribe نشده بودند — یعنی
  تشخیص ساده‌ی «شخص» یا «خودرو» هیچ‌وقت (نه قبلاً، نه بعداً) خودش به‌تنهایی
  باعث ضبط نمی‌شد. حالا این دو هم اضافه شدند.

ساختار پوشه خروجی:
    clips/
        cam1_INTRUSION_2025-01-15_20-30-45.avi
        cam2_FIRE_DETECTED_2025-01-15_21-10-00.avi
        (اگر session با چند نوع رویداد تمدید شده باشد، اسم اولین رویداد
        در نام فایل می‌ماند؛ نوع‌های بعدی در لاگ ثبت می‌شوند)

پیکربندی:
    PRE_SECONDS      = 5     # ثانیه قبل از رویداد
    POST_SECONDS     = 30    # هر trigger این‌قدر از لحظه‌ی خودش تمدید می‌کند
    MAX_SESSION_SECS  = 600   # سقف ایمنی — جلوگیری از پر شدن دیسک با یک رویداد پیوسته
    FPS              = 4     # نرخ فریم ذخیره — باید دقیقاً با نرخ واقعی
                              # push_frame() از camera_pipeline.py هماهنگ باشد!
    MAX_CLIPS        = 100   # حداکثر تعداد کلیپ — قدیمی‌ترین‌ها حذف می‌شوند
    MAX_WORKERS      = 8     # به تعداد دوربین‌ها — هر دوربین حداکثر یک session هم‌زمان

Fix مهم (باگ FPS): قبلاً این‌جا FPS=10 هاردکد شده بود، در حالی که
camera_pipeline.py هر فریم را با نرخ واقعی ~۴ در ثانیه پردازش و ارسال
می‌کند (_DETECTION_INTERVAL=0.25s در camera_pipeline.py). چون
cv2.VideoWriter مقدار fps را فقط به‌عنوان «برچسب پخش» در متادیتای فایل
ذخیره می‌کند (نه این‌که واقعاً صبر کند فریم با آن سرعت برسد)، یک session
که ۳۰ ثانیه‌ی واقعی طول می‌کشید و ~۱۲۰ فریم واقعی می‌نوشت، در فایل خروجی
با برچسب ۱۰fps ذخیره می‌شد → هنگام پخش، پلیر آن ۱۲۰ فریم را در ۱۲۰/۱۰=۱۲
ثانیه نمایش می‌داد، نه ۳۰ ثانیه‌ی واقعی. این دقیقاً همان چیزی بود که به
نظر می‌رسید «ضبط انجام می‌شود ولی نه ۳۰ ثانیه». حالا FPS=4 است تا با نرخ
واقعی هماهنگ باشد. **هشدار برای آینده:** اگر _DETECTION_INTERVAL در
camera_pipeline.py تغییر کند، این عدد هم باید متناظر تغییر کند — این دو
مقدار مستقل نیستند و باید همیشه با هم هماهنگ بمانند.
"""

import os
import cv2
import json
import time
import logging
import threading
import queue
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from events.event_bus import bus, Event
from events.event_types import EventType

logger = logging.getLogger(__name__)

# ─── تنظیمات ──────────────────────────────────────────────────────────────────
PRE_SECONDS      = 5
POST_SECONDS     = 30      # طبق درخواست: هر رویداد جدید ۳۰ ثانیه از لحظه‌ی خودش تمدید می‌کند
MAX_SESSION_SECS = 600     # سقف ایمنی برای یک session پیوسته (۱۰ دقیقه)
FPS              = 4       # باید با نرخ واقعی push_frame() از camera_pipeline.py (~4fps) هماهنگ باشد
MAX_WORKERS      = 8       # هر دوربین حداکثر یک session فعال — پس به تعداد دوربین‌ها کافی است
CLIP_DIR         = os.path.join(os.path.dirname(os.path.dirname(__file__)), "clips")
MAX_CLIPS        = 100
MAX_STORAGE_GB   = 0        # 0 = بدون محدودیت حجم (فقط MAX_CLIPS اعمال می‌شود)
_SETTINGS_FILE   = os.path.join(os.path.dirname(os.path.dirname(__file__)), "clip_settings.json")

# رویدادهایی که ضبط کلیپ را فعال/تمدید می‌کنند
_TRIGGER_EVENTS = {
    EventType.INTRUSION,
    EventType.FIRE_DETECTED,
    EventType.ACCESS_DENIED,
    EventType.PERSON_DETECTED,
    EventType.VEHICLE_DETECTED,
    EventType.FALL_DETECTED,
}


# ─── CameraFrameBuffer ────────────────────────────────────────────────────────

class CameraFrameBuffer:
    """
    بافر دایره‌ای فریم‌های یک دوربین.
    هر دوربین یک نمونه از این کلاس دارد.
    """

    def __init__(self, cam_id: int, fps: int = FPS, pre_seconds: int = PRE_SECONDS):
        self.cam_id  = cam_id
        self._maxlen = fps * pre_seconds
        self._buf: deque = deque(maxlen=self._maxlen)
        self._lock   = threading.Lock()

    def push(self, frame):
        """فریم جدید را اضافه کن (از pipeline thread). کپی می‌گیرد."""
        with self._lock:
            self._buf.append((frame.copy(), time.monotonic()))

    def snapshot(self) -> list:
        """کپی فریم‌های موجود را برمی‌گرداند — بافر را خالی نمی‌کند."""
        with self._lock:
            return list(self._buf)


# ─── RecordingSession ─────────────────────────────────────────────────────────

class RecordingSession:
    """
    یک session ضبط فعال برای یک دوربین.
    از لحظه‌ی اولین trigger تا (آخرین trigger + POST_SECONDS) زنده می‌ماند؛
    هر trigger جدید در همین بازه، end_time را تمدید می‌کند (نه ری‌ست).
    """

    def __init__(self, cam_id: int, filepath: str, fourcc, fps: int, w: int, h: int,
                 first_event_name: str, end_time: float):
        self.cam_id = cam_id
        self.filepath = filepath
        self.writer = cv2.VideoWriter(filepath, fourcc, float(fps), (w, h))
        self.w, self.h = w, h
        self.first_event_name = first_event_name
        self.event_names_seen = {first_event_name}
        self.end_time = end_time          # monotonic — کی باید تمام شود
        self.frame_count = 0
        self._lock = threading.Lock()
        self.frames_queue: "queue.Queue" = queue.Queue()

    def extend(self, new_end_time: float, event_name: str):
        """پایان session را تمدید کن (فقط اگر جلوتر از پایان فعلی باشد)."""
        with self._lock:
            if new_end_time > self.end_time:
                self.end_time = new_end_time
            self.event_names_seen.add(event_name)

    def get_end_time(self) -> float:
        with self._lock:
            return self.end_time

    def push_frame(self, frame):
        try:
            self.frames_queue.put_nowait(frame.copy())
        except queue.Full:
            pass  # هیچ‌وقت نباید پر شود (Queue بدون سقف است)، صرفاً محافظت


# ─── ClipRecorder ─────────────────────────────────────────────────────────────

class ClipRecorder:
    """
    Subscriber در EventBus — کلیپ‌های ویدئویی رویداد را با پشتیبانی از
    تمدید (rolling extension) ذخیره می‌کند.
    """

    def __init__(self,
                 clip_dir:         str = CLIP_DIR,
                 fps:              int = FPS,
                 pre_seconds:      int = PRE_SECONDS,
                 post_seconds:     int = POST_SECONDS,
                 max_session_secs: int = MAX_SESSION_SECS,
                 max_clips:        int = MAX_CLIPS,
                 max_storage_gb:   float = MAX_STORAGE_GB,
                 max_workers:      int = MAX_WORKERS):
        self._clip_dir         = clip_dir
        self._fps              = fps
        self._pre_seconds      = pre_seconds
        self._post_seconds     = post_seconds
        self._max_session_secs = max_session_secs
        self._max_clips        = max_clips
        self._max_workers      = max_workers

        os.makedirs(clip_dir, exist_ok=True)

        # حداکثر حجم مجاز (گیگابایت) — از فایل تنظیمات پایدار خوانده می‌شود
        # (اگر موجود بود) تا بعد از ری‌استارت هم حفظ شود؛ در غیر این صورت
        # از مقدار پیش‌فرض/پارامتر ورودی استفاده می‌شود.
        self._max_storage_gb = self._load_persisted_max_storage_gb(default=max_storage_gb)

        # بافر فریم‌ها به ازای هر دوربین (برای pre-event)
        self._buffers: dict[int, CameraFrameBuffer] = {}
        self._buf_lock = threading.Lock()

        # session های فعال به ازای هر دوربین — حداکثر یکی هم‌زمان برای هر دوربین
        self._sessions: dict[int, RecordingSession] = {}
        self._sessions_lock = threading.Lock()

        self._executor: ThreadPoolExecutor | None = None

        self._started = False
        self._start_lock = threading.Lock()

    # ─── lifecycle ────────────────────────────────────────────────────────

    def start(self):
        with self._start_lock:
            if self._started:
                logger.debug("[ClipRecorder] قبلاً start شده — نادیده گرفته می‌شود")
                return
            self._started = True

        self._executor = ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="clip-writer",
        )
        for evt in _TRIGGER_EVENTS:
            bus.subscribe(evt, self._on_trigger_event)

        logger.info(
            f"[ClipRecorder] فعال شد — کلیپ‌ها در: {self._clip_dir} "
            f"(post_seconds={self._post_seconds}, max_workers={self._max_workers})"
        )

    def stop(self):
        with self._start_lock:
            if not self._started:
                return
            self._started = False

        for evt in _TRIGGER_EVENTS:
            bus.unsubscribe(evt, self._on_trigger_event)

        if self._executor:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._executor = None

        logger.info("[ClipRecorder] متوقف شد")

    # ─── push فریم از pipeline ───────────────────────────────────────────

    def push_frame(self, cam_id: int, frame):
        """
        از ترد pipeline فراخوانی می‌شود — باید سریع باشد.
        همیشه در بافر pre-event ذخیره می‌شود، و اگر session فعالی برای
        این دوربین باز باشد، مستقیماً به صف نوشتن آن session هم اضافه می‌شود.
        """
        with self._buf_lock:
            if cam_id not in self._buffers:
                self._buffers[cam_id] = CameraFrameBuffer(
                    cam_id, self._fps, self._pre_seconds
                )
            buf = self._buffers[cam_id]
        buf.push(frame)

        with self._sessions_lock:
            session = self._sessions.get(cam_id)
        if session is not None:
            session.push_frame(frame)

    # ─── رویداد trigger ───────────────────────────────────────────────────

    def _on_trigger_event(self, event: Event):
        """
        از EventBus فراخوانی می‌شود. اگر session فعالی برای این دوربین
        باشد، تمدیدش می‌کند؛ وگرنه session جدید می‌سازد.
        غیربلاک‌کننده — هیچ I/O سنگینی این‌جا انجام نمی‌شود.
        """
        if not self._started or self._executor is None:
            return

        cam_id = event.cam_id
        event_name = event.type.name
        trigger_mono = time.monotonic()
        new_end_time = trigger_mono + self._post_seconds

        with self._sessions_lock:
            session = self._sessions.get(cam_id)
            if session is not None:
                # ── تمدید session موجود ──
                # سقف ایمنی: اگر یک رویداد پیوسته session را خیلی طولانی
                # نگه داشته، دیگر تمدید نکن (جلوگیری از پر شدن دیسک)
                if new_end_time - trigger_mono > 0 and \
                   new_end_time < (session.frame_count / max(self._fps, 1)) + self._max_session_secs:
                    session.extend(new_end_time, event_name)
                    logger.debug(
                        f"[ClipRecorder] cam{cam_id}: session تمدید شد "
                        f"({event_name}, پایان جدید تا {self._post_seconds}s دیگر)"
                    )
                else:
                    logger.warning(
                        f"[ClipRecorder] cam{cam_id}: session به سقف {self._max_session_secs}s "
                        f"رسیده — دیگر تمدید نمی‌شود"
                    )
                return

        # ── ساخت session جدید ──
        with self._buf_lock:
            buf = self._buffers.get(cam_id)
        pre_frames = [f for f, _ in buf.snapshot()] if buf is not None else []

        try:
            self._executor.submit(
                self._start_session_job,
                cam_id, event_name, pre_frames, new_end_time,
            )
        except RuntimeError:
            pass  # executor shutdown شده

    # ─── job مدیریت یک session (در thread pool) ───────────────────────────

    def _start_session_job(self, cam_id: int, event_name: str, pre_frames: list, end_time: float):
        """
        در یک ترد از pool اجرا می‌شود. تا وقتی end_time (که ممکن است از
        بیرون توسط trigger های جدید تمدید شود) نرسیده، فریم‌های ورودی از
        صف را می‌نویسد. با رسیدن به پایان، فایل را می‌بندد.
        """
        if not pre_frames:
            logger.warning(f"[ClipRecorder] بافر pre-event خالی برای cam{cam_id} — با اولین فریم زنده شروع می‌شود")

        ts_str   = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"cam{cam_id}_{event_name}_{ts_str}.avi"
        filepath = os.path.join(self._clip_dir, filename)
        fourcc = cv2.VideoWriter_fourcc(*"XVID")

        session = None
        try:
            # اگر pre_frames داریم، ابعاد از همان‌جا؛ وگرنه صبر می‌کنیم اولین
            # فریم زنده از صف برسد (نادر — یعنی pipeline تازه استارت شده)
            if pre_frames:
                h, w = pre_frames[0].shape[:2]
            else:
                h, w = 480, 640  # fallback ابعاد پیش‌فرض، بعداً resize می‌شود

            session = RecordingSession(cam_id, filepath, fourcc, self._fps, w, h,
                                        event_name, end_time)
            if not session.writer.isOpened():
                logger.error(f"[ClipRecorder] نمی‌توان فایل ویدئو باز کرد: {filepath}")
                return

            with self._sessions_lock:
                self._sessions[cam_id] = session

            for frame in pre_frames:
                if frame.shape[:2] != (h, w):
                    frame = cv2.resize(frame, (w, h))
                session.writer.write(frame)
                session.frame_count += 1

            # ── حلقه‌ی اصلی: تا end_time (که ممکن است تمدید شود) بنویس ──
            while True:
                remaining = session.get_end_time() - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    frame = session.frames_queue.get(timeout=min(remaining, 1.0))
                except queue.Empty:
                    continue
                if frame.shape[:2] != (h, w):
                    frame = cv2.resize(frame, (w, h))
                session.writer.write(frame)
                session.frame_count += 1

        except Exception as e:
            logger.error(f"[ClipRecorder] خطا در نوشتن ویدئو cam{cam_id}: {e}")
        finally:
            with self._sessions_lock:
                self._sessions.pop(cam_id, None)
            if session is not None:
                session.writer.release()
                events_str = "+".join(sorted(session.event_names_seen))
                logger.info(
                    f"[ClipRecorder] کلیپ ذخیره شد: {os.path.basename(filepath)} "
                    f"({session.frame_count} فریم، رویدادها: {events_str})"
                )
            self._cleanup_old_clips()

    def _cleanup_old_clips(self):
        """اگر تعداد کلیپ‌ها از MAX_CLIPS بیشتر شد، یا حجم کل از سقف مجاز
        (self._max_storage_gb، اگر >۰ باشد) بیشتر شد، قدیمی‌ترین‌ها حذف می‌شوند."""
        try:
            clips = sorted(
                [f for f in os.listdir(self._clip_dir) if f.endswith(".avi")],
                key=lambda x: os.path.getmtime(os.path.join(self._clip_dir, x))
            )
            # ۱. محدودیت تعداد (رفتار قبلی، بدون تغییر)
            while len(clips) > self._max_clips:
                oldest = clips.pop(0)
                os.remove(os.path.join(self._clip_dir, oldest))
                logger.info(f"[ClipRecorder] کلیپ قدیمی حذف شد (سقف تعداد): {oldest}")

            # ۲. محدودیت حجم — فقط اگر کاربر مقدار >۰ تنظیم کرده باشد
            if self._max_storage_gb and self._max_storage_gb > 0:
                max_bytes = self._max_storage_gb * (1024 ** 3)
                total_bytes = sum(
                    os.path.getsize(os.path.join(self._clip_dir, f)) for f in clips
                )
                while total_bytes > max_bytes and clips:
                    oldest = clips.pop(0)
                    fpath = os.path.join(self._clip_dir, oldest)
                    try:
                        size = os.path.getsize(fpath)
                        os.remove(fpath)
                        total_bytes -= size
                        logger.info(
                            f"[ClipRecorder] کلیپ قدیمی حذف شد (سقف حجم "
                            f"{self._max_storage_gb}GB): {oldest}"
                        )
                    except Exception as e:
                        logger.warning(f"[ClipRecorder] خطا در حذف {oldest}: {e}")
        except Exception as e:
            logger.warning(f"[ClipRecorder] خطا در پاکسازی: {e}")

    # ─── محدودیت حجم — تنظیم زنده + پایداری بین اجراها ────────────────────────

    def set_max_storage_gb(self, gb: float):
        """
        حداکثر حجم مجاز (گیگابایت) را در حین اجرا تغییر می‌دهد و در فایل
        تنظیمات ذخیره می‌کند تا بعد از بستن/بازکردن برنامه هم حفظ شود.
        gb=0 یعنی غیرفعال (فقط MAX_CLIPS اعمال می‌شود).
        بلافاصله بعد از تنظیم، یک پاکسازی هم اجرا می‌شود (نه این‌که منتظر
        بمانیم تا کلیپ بعدی ذخیره شود).
        """
        self._max_storage_gb = max(0.0, float(gb))
        try:
            with open(_SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump({"max_storage_gb": self._max_storage_gb}, f)
        except Exception as e:
            logger.warning(f"[ClipRecorder] خطا در ذخیره‌ی تنظیم حجم: {e}")
        self._cleanup_old_clips()

    @staticmethod
    def _load_persisted_max_storage_gb(default: float) -> float:
        try:
            if os.path.exists(_SETTINGS_FILE):
                with open(_SETTINGS_FILE, encoding="utf-8") as f:
                    data = json.load(f)
                return float(data.get("max_storage_gb", default))
        except Exception as e:
            logger.warning(f"[ClipRecorder] خطا در خواندن تنظیم حجم، از پیش‌فرض استفاده می‌شود: {e}")
        return default

    def get_max_storage_gb(self) -> float:
        return self._max_storage_gb

    @property
    def is_running(self) -> bool:
        return self._started


# ─── singleton سراسری (thread-safe) ──────────────────────────────────────────
_recorder: ClipRecorder | None = None
_singleton_lock = threading.Lock()


def get_recorder() -> ClipRecorder:
    """نمونه‌ی سراسری ClipRecorder را برمی‌گرداند (lazy init، thread-safe)."""
    global _recorder
    if _recorder is not None:
        return _recorder
    with _singleton_lock:
        if _recorder is None:
            _recorder = ClipRecorder()
            _recorder.start()
    return _recorder


def reset_recorder():
    """فقط برای تست — singleton را ریست می‌کند."""
    global _recorder
    with _singleton_lock:
        if _recorder is not None:
            _recorder.stop()
            _recorder = None
