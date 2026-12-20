# events/db_logger.py
import sqlite3
import json
import logging
import threading
import queue
import time
from datetime import datetime
from .event_bus import Event, bus
from .event_types import EventType

logger = logging.getLogger(__name__)

class DBLogger:
    """
    لاگر ناهمگام (Async) با صف.
    عملیات سنگین نوشتن روی دیتابیس در یک ترد جداگانه انجام می‌شود تا ترد اصلی تشخیص مسدود نشود.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, db_path: str = "logs/events.db"):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._init(db_path)
        return cls._instance

    def _init(self, db_path: str):
        import os
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._queue = queue.Queue(maxsize=500)
        self._running = True
        self._init_db()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self._subscribe_to_events()
        # پاکسازی رکوردهای قدیمی در زمان راه‌اندازی
        self.cleanup_old_events(days=30)

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL,
                date_text TEXT,
                cam_id INTEGER,
                event_type TEXT,
                data_json TEXT
            )
        """)
        # ایندکس برای جستجوی سریع بر اساس دوربین و زمان
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cam_time ON events(cam_id, timestamp)")
        conn.commit()
        conn.close()
        logger.info(f"دیتابیس لاگ آماده شد: {self.db_path}")

    def _subscribe_to_events(self):
        # اشتراک در تمام رویدادهای مهم
        important_events = [
            EventType.PERSON_DETECTED,
            EventType.VEHICLE_DETECTED,
            EventType.PLATE_DETECTED,
            EventType.ACCESS_GRANTED,
            EventType.ACCESS_DENIED,
            EventType.FIRE_DETECTED,
            EventType.INTRUSION,
            EventType.CAMERA_CONNECTED,
            EventType.CAMERA_DISCONNECTED,
            EventType.PEOPLE_COUNT_UPDATE,  # برای آمار شمارش
        ]
        for evt in important_events:
            bus.subscribe(evt, self._enqueue)

    def _enqueue(self, event: Event):
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            logger.warning("صف لاگ پر است - یک رویداد از دست رفت")

    def _worker(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        # بهینه‌سازی: WAL + synchronous=NORMAL برای کاهش fsync روی هر نوشتن.
        # حالت قبلی (DELETE journal + synchronous=FULL پیش‌فرض) یعنی هر
        # commit یک fsync کامل روی دیسک/کارت SD انجام می‌دهد.
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
        except Exception as e:
            logger.warning(f"تنظیم PRAGMA دیتابیس ناموفق بود: {e}")
        cur = conn.cursor()

        # ── commit دسته‌ای ──────────────────────────────────────────────
        # قبلاً هر INSERT بلافاصله commit می‌شد → یک fsync روی کارت SD به ازای
        # هر رویداد (با چند دوربین فعال این می‌تواند چندین بار در ثانیه باشد
        # و عمر کارت SD رزبری‌پای را به‌شدت کاهش دهد و سرعت نوشتن را پایین بیاورد).
        # حالا commit حداکثر هر BATCH_INTERVAL ثانیه یا هر BATCH_SIZE رویداد
        # انجام می‌شود — و در صورت خالی شدن صف (بدون رویداد جدید) هم فوراً
        # commit می‌شود تا داده‌ها بیش از حد در حافظه نمانند.
        BATCH_SIZE     = 20
        BATCH_INTERVAL = 1.0
        pending      = 0
        last_commit  = time.monotonic()

        while self._running:
            try:
                event = self._queue.get(timeout=0.5)
                if event is None:
                    break
                # حذف داده‌های حجیم مثل فریم (اگر در event باشند)
                safe_data = {k: v for k, v in event.data.items() if not k == "frame"}
                cur.execute(
                    "INSERT INTO events (timestamp, date_text, cam_id, event_type, data_json) VALUES (?, ?, ?, ?, ?)",
                    (
                        event.timestamp,
                        datetime.fromtimestamp(event.timestamp).isoformat(),
                        event.cam_id,
                        event.type.name,
                        json.dumps(safe_data, ensure_ascii=False)
                    )
                )
                pending += 1
                now = time.monotonic()
                if pending >= BATCH_SIZE or (now - last_commit) >= BATCH_INTERVAL:
                    conn.commit()
                    pending     = 0
                    last_commit = now
            except queue.Empty:
                # صف خالی شد — هر رویداد در انتظار را همین الان commit کن
                if pending > 0:
                    conn.commit()
                    pending     = 0
                    last_commit = time.monotonic()
                continue
            except Exception as e:
                logger.error(f"خطا در نوشتن لاگ: {e}")

        if pending > 0:
            conn.commit()
        conn.close()

    def cleanup_old_events(self, days: int = 30):
        """
        رکوردهای قدیمی‌تر از `days` روز را از دیتابیس حذف می‌کند.
        در زمان راه‌اندازی اجرا می‌شود تا دیتابیس بی‌نهایت رشد نکند.
        """
        cutoff = time.time() - days * 86400
        try:
            conn = sqlite3.connect(self.db_path)
            cur  = conn.cursor()
            cur.execute("DELETE FROM events WHERE timestamp < ?", (cutoff,))
            deleted = cur.rowcount
            conn.commit()
            conn.close()
            if deleted:
                logger.info(f"پاکسازی دیتابیس: {deleted} رکورد قدیمی‌تر از {days} روز حذف شد.")
        except Exception as e:
            logger.error(f"خطا در پاکسازی دیتابیس: {e}")

    def clear_all_events(self) -> int:
        """
        همه‌ی رکوردهای رویداد را پاک می‌کند (نه فقط قدیمی‌ترها).
        برای دکمه‌ی «پاک‌کردن تاریخچه» در تنظیمات استفاده می‌شود.
        Returns: تعداد رکورد حذف‌شده
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cur  = conn.cursor()
            cur.execute("DELETE FROM events")
            deleted = cur.rowcount
            conn.commit()
            conn.close()
            logger.info(f"تاریخچه‌ی رویدادها پاک شد: {deleted} رکورد حذف شد.")
            return deleted
        except Exception as e:
            logger.error(f"خطا در پاک‌کردن تاریخچه: {e}")
            return 0

    def stop(self):
        self._running = False
        if self._thread:
            self._queue.put(None)
            self._thread.join(timeout=2)

# ایجاد نمونه‌ی سراسری (در main.py یا نقطه‌ی ورودی مقداردهی شود)
db_logger = DBLogger()