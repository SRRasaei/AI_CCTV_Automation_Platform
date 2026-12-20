# camera/rtsp_stream.py
"""
RTSPStream — هر decoder FFmpeg در یک subprocess.Popen مجزا اجرا می‌شود.
سازگار کامل با ویندوز (spawn) و Linux (fork).

ارتباط از طریق pipe بایتی — بدون multiprocessing.Queue که روی ویندوز
نیاز به محافظ __name__ == "__main__" دارد.

بهینه‌سازی‌ها:
  - Exponential backoff برای restart زیرپروسس‌ها (۳ → ۴.۵ → ۶.۷۵ → ... → ۶۰ ثانیه)
  - بازنشانی backoff پس از اتصال موفق
  - مدیریت بهتر threadها هنگام stop
"""

import os
import sys
import time
import struct
import threading
import subprocess
import logging
import queue
import numpy as np
from urllib.parse import urlsplit
from network_config import build_rtsp_url

logger = logging.getLogger(__name__)

_WORKER = os.path.join(os.path.dirname(__file__), "rtsp_worker_proc.py")
_HEADER = struct.Struct("!IIHH")   # size(4) h(4) w(2) c(2)
_STALE  = 10.0
_QUEUE_SIZE = 2   # فقط آخرین ۲ فریم نگه داشته می‌شود — حافظه bounded

def _redact_rtsp_url(url: str) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    path = parsed.path or ""
    return f"rtsp://{host}{path}" if host else "rtsp://<configured-camera>"   # فقط آخرین ۲ فریم نگه داشته می‌شود — حافظه bounded


class RTSPStream:
    """
    هر دوربین → یک subprocess.Popen جداگانه با rtsp_worker_proc.py.
    ارتباط از طریق stdout pipe (binary frames).
    اگر subprocess با crash/SIGABRT بمیرد → monitor thread آن را restart می‌کند.
    با backoff نمایی برای جلوگیری از مصرف بی‌رویه CPU هنگام قطعی طولانی.
    """

    def __init__(self, channel: int, camera_name: str, net: dict):
        self.channel     = channel
        self.camera_name = camera_name
        self.net         = net
        self.url         = build_rtsp_url(net, channel)

        # ─── صف محدود فریم‌ها ────────────────────────────────────────────
        # maxsize=2: اگر پردازش کند باشد، فریم‌های قدیمی drop می‌شوند نه انباشته.
        # هر فریم به همراه timestamp ذخیره می‌شود تا بتوان stale را تشخیص داد.
        self._frame_queue: queue.Queue = queue.Queue(maxsize=_QUEUE_SIZE)
        self._last_frame_time: float = 0.0
        self._queue_lock = threading.Lock()

        self._lock    = threading.Lock()
        self._running = False
        self._proc:   subprocess.Popen | None = None
        self._monitor_thread: threading.Thread | None = None
        self._reader_thread:  threading.Thread | None = None

        # ─── Exponential backoff ───────────────────────────────────────────
        self._backoff_delay = 3.0
        self._max_backoff   = 60.0
        self._backoff_lock  = threading.Lock()

    # ─── public API ───────────────────────────────────────────────────────

    def start(self):
        self._running = True
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, daemon=True,
            name=f"rtsp-mon-{self.channel}"
        )
        self._monitor_thread.start()

    def update_network(self, net: dict):
        new_url = build_rtsp_url(net, self.channel)
        if new_url == self.url:
            return
        logger.info(f"[{self.camera_name}] URL تغییر کرد — restart subprocess...")
        self.url = new_url
        self.net = net
        self._drain_queue()
        # بازنشانی backoff برای شروع دوباره
        with self._backoff_lock:
            self._backoff_delay = 3.0
        self._kill_proc()   # monitor_loop خودش دوباره spawn می‌کند

    def get_frame(self) -> np.ndarray | None:
        """
        آخرین فریم موجود را برمی‌گرداند.
        اگر چند فریم در صف باشد، همه را drain می‌کند و فقط آخری را برمی‌گرداند
        تا پردازنده همیشه با جدیدترین تصویر کار کند.
        """
        last_item = None
        try:
            while True:
                last_item = self._frame_queue.get_nowait()
        except queue.Empty:
            pass

        if last_item is None:
            return None

        frame, ts = last_item
        if time.monotonic() - ts > _STALE:
            return None
        return frame.copy()

    def stop(self):
        self._running = False
        self._kill_proc()

    @property
    def is_connected(self) -> bool:
        # Fix: قبلاً اینجا `and not self._frame_queue.empty()` هم بود.
        # اما get_frame() هر بار که صدا زده می‌شود، کل صف را drain می‌کند
        # (تا همیشه جدیدترین فریم را بدهد) — یعنی بلافاصله بعد از هر بار
        # گرفتن یک فریم موفق، صف خالی است. چون در main.py دقیقاً همین
        # الگو اجرا می‌شود (get_frame() و بعد فوراً is_connected در همان
        # iteration)، این شرط تقریباً همیشه/اکثرا False می‌شد، حتی وقتی
        # دوربین کاملاً سالم و آنلاین بود — و این دقیقاً همان قطع/وصل شدن
        # سریع و تصادفی است که در لاگ و روی صفحه (بنر Disconnected روی
        # تصویر زنده) دیده می‌شد. تشخیص اتصال حالا فقط بر اساس این است که
        # آخرین فریمی که واقعاً از subprocess رسیده (در ترد reader، نه در
        # لحظه‌ی مصرف توسط get_frame) چقدر تازه است — مستقل از اینکه چه
        # موقع مصرف‌کننده آن را برداشته.
        return (
            self._proc is not None
            and self._proc.poll() is None
            and time.monotonic() - self._last_frame_time < _STALE
        )

    def _drain_queue(self):
        """همه فریم‌های موجود در صف را پاک می‌کند."""
        try:
            while True:
                self._frame_queue.get_nowait()
        except queue.Empty:
            pass

    # ─── subprocess lifecycle ─────────────────────────────────────────────

    def _monitor_loop(self):
        while self._running:
            try:
                self._spawn()
                proc = self._proc
                if proc:
                    proc.wait()
                    if self._running:
                        code = proc.returncode
                        with self._backoff_lock:
                            delay = self._backoff_delay
                            self._backoff_delay = min(delay * 1.5, self._max_backoff)
                        logger.warning(
                            f"[{self.camera_name}] subprocess خاتمه یافت "
                            f"(exit={code}) — restart در {delay:.1f}s..."
                        )
                        self._drain_queue()
                        time.sleep(delay)
                else:
                    with self._backoff_lock:
                        delay = self._backoff_delay
                        self._backoff_delay = min(delay * 1.5, self._max_backoff)
                    logger.warning(
                        f"[{self.camera_name}] spawn ناموفق — تلاش مجدد در {delay:.1f}s..."
                    )
                    time.sleep(delay)
            except Exception as e:
                logger.error(f"[{self.camera_name}] خطا در monitor_loop: {e}")
                with self._backoff_lock:
                    delay = self._backoff_delay
                    self._backoff_delay = min(delay * 1.5, self._max_backoff)
                time.sleep(delay)

    def _spawn(self):
        self._kill_proc()

        # Fix: در حالت عادی (python main.py)، sys.executable به python(.exe)
        # اشاره می‌کند و باید مسیر اسکریپت rtsp_worker_proc.py را هم بدهیم.
        # اما اگر برنامه با PyInstaller (یا مشابه) به یک exe واحد بسته شده
        # باشد، sys.executable خودِ همین exe است — در آن حالت اجرای
        # [exe, "camera/rtsp_worker_proc.py", ...] چیزی جز راه‌اندازی مجدد
        # کل برنامه‌ی GUI نیست (چون فایل .py داخل exe وجود ندارد و exe هر
        # آرگومانی بگیرد فقط main.py را اجرا می‌کند) — این باعث می‌شد هر
        # دوربین یک نمونه‌ی کامل جدید از برنامه را اجرا کند، که خودش هم
        # برای دوربین‌هایش نمونه‌ی جدید اجرا می‌کرد و به همین ترتیب رشد
        # نمایی پردازش‌ها تا کرش با RecursionError ادامه می‌یافت.
        # در حالت frozen، به‌جای مسیر فایل، فلگ "--rtsp-worker" پاس داده
        # می‌شود؛ main.py همین فلگ را قبل از import کردن Kivy تشخیص می‌دهد
        # و فقط حلقه‌ی worker را اجرا می‌کند (نگاه کنید به ابتدای main.py).
        if getattr(sys, "frozen", False):
            cmd = [
                sys.executable, "--rtsp-worker",
                "--url",  self.url,
                "--name", self.camera_name,
            ]
        else:
            cmd = [
                sys.executable, _WORKER,
                "--url",  self.url,
                "--name", self.camera_name,
            ]

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,   # فریم‌ها از stdout می‌آیند
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except Exception as e:
            logger.error(f"[{self.camera_name}] خطا در ساخت subprocess: {e}")
            self._proc = None
            return

        # اگر موفق بود، backoff را بازنشانی کن (اتصال پایدار)
        with self._backoff_lock:
            self._backoff_delay = 3.0

        logger.info(f"[{self.camera_name}] RTSP subprocess شروع شد "
                    f"(pid={self._proc.pid}): {_redact_rtsp_url(self.url)}")

        self._reader_thread = threading.Thread(
            target=self._read_frames,
            daemon=True,
            name=f"rtsp-rd-{self.channel}"
        )
        self._reader_thread.start()

    def _read_frames(self):
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        pipe = proc.stdout
        header_size = _HEADER.size   # 12 bytes

        while self._running and proc.poll() is None:
            raw = self._read_exact(pipe, header_size)
            if raw is None:
                break

            try:
                size, h, w, c = _HEADER.unpack(raw)
            except struct.error:
                break

            if size == 0 or size > 30_000_000:
                logger.debug(f"[{self.camera_name}] header نامعتبر: {size}")
                break

            data = self._read_exact(pipe, size)
            if data is None:
                break

            try:
                frame = np.frombuffer(data, dtype=np.uint8).reshape(h, w, c)
                ts = time.monotonic()
                item = (frame.copy(), ts)
                # Fix: زمان دریافت را همین‌جا (در ترد reader، لحظه‌ی رسیدن
                # فریم واقعی از subprocess) ثبت می‌کنیم — نه در get_frame().
                # قبلاً فقط در get_frame() ثبت می‌شد، یعنی "تازگی" به نرخ
                # مصرف‌کننده (پردازش/UI) بستگی داشت نه به اینکه واقعاً
                # داده‌ی جدیدی از دوربین رسیده یا نه. این خودش به‌تنهایی هم
                # کافی نبود، چون is_connected زیر هم با شرط دیگری اشتباه
                # محاسبه می‌شد — توضیح کامل را در is_connected ببینید.
                self._last_frame_time = ts
                # اگر صف پر است، قدیمی‌ترین را دور بینداز
                try:
                    self._frame_queue.put_nowait(item)
                except queue.Full:
                    try:
                        self._frame_queue.get_nowait()  # قدیمی‌ترین را حذف
                    except queue.Empty:
                        pass
                    try:
                        self._frame_queue.put_nowait(item)
                    except queue.Full:
                        pass
            except Exception as e:
                logger.debug(f"[{self.camera_name}] reshape خطا: {e}")

    @staticmethod
    def _read_exact(pipe, n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n:
            try:
                chunk = pipe.read(n - len(buf))
            except Exception:
                return None
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _kill_proc(self):
        proc = self._proc
        self._proc = None
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._drain_queue()