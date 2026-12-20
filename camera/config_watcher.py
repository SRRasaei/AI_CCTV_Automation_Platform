# camera/config_watcher.py
"""
CameraConfigWatcher — ناظر تغییر cameras.json برای Hot-reload.

هر POLL_INTERVAL ثانیه mtime فایل را چک می‌کند. اگر تغییری باشد،
callback را با {cam_id: new_cfg} فراخوانی می‌کند — فقط دوربین‌های
تغییریافته، نه همه آن‌ها.

استفاده:
    watcher = CameraConfigWatcher(
        store_file="cameras.json",
        on_change=app.on_camera_config_changed,
    )
    watcher.start()
    ...
    watcher.stop()
"""

import os
import json
import logging
import threading
import time

logger = logging.getLogger(__name__)

POLL_INTERVAL = 2.0   # ثانیه — کافی برای Raspberry Pi SD card


class CameraConfigWatcher:
    """
    یک ترد daemon که cameras.json را هر POLL_INTERVAL ثانیه نظارت می‌کند.
    callback با دو آرگومان فراخوانی می‌شود:
        on_change(added: dict, removed: set, changed: dict)
          - added:   {cam_id: cfg} دوربین‌های جدید
          - removed: {cam_id}      دوربین‌های حذف‌شده
          - changed: {cam_id: cfg} دوربین‌هایی که config آن‌ها تغییر کرده
    """

    def __init__(self, store_file: str, on_change):
        self._file      = store_file
        self._on_change = on_change
        self._mtime:  float = 0.0
        self._last:   dict  = {}      # آخرین snapshot: {int_id: cfg}
        self._running = False
        self._thread: threading.Thread | None = None

    # ─── lifecycle ────────────────────────────────────────────────────────

    def start(self):
        """شروع نظارت — snapshot اولیه گرفته می‌شود تا تغییرات آینده با آن مقایسه شوند."""
        self._last  = self._read_file()
        self._mtime = self._current_mtime()
        self._running = True
        self._thread  = threading.Thread(
            target=self._loop, daemon=True, name="cfg-watcher"
        )
        self._thread.start()
        logger.info(f"[ConfigWatcher] شروع نظارت روی: {self._file}")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=POLL_INTERVAL + 1)

    # ─── حلقه اصلی ───────────────────────────────────────────────────────

    def _loop(self):
        while self._running:
            time.sleep(POLL_INTERVAL)
            try:
                self._check()
            except Exception as e:
                logger.error(f"[ConfigWatcher] خطا در بررسی فایل: {e}")

    def _check(self):
        new_mtime = self._current_mtime()
        if new_mtime == self._mtime:
            return   # تغییری نبوده

        new_data = self._read_file()
        if new_data is None:
            return   # فایل موقتاً در حال نوشتن است یا corrupt — صبر کن

        self._mtime = new_mtime
        old_data    = self._last
        self._last  = new_data

        old_ids = set(old_data.keys())
        new_ids = set(new_data.keys())

        added   = {k: new_data[k] for k in new_ids - old_ids}
        removed = old_ids - new_ids
        changed = {
            k: new_data[k]
            for k in old_ids & new_ids
            if new_data[k] != old_data[k]
        }

        if not added and not removed and not changed:
            return   # تغییر mtime بود ولی محتوا یکسان (مثلاً touch)

        logger.info(
            f"[ConfigWatcher] تغییر در cameras.json — "
            f"جدید: {list(added)}, حذف: {list(removed)}, تغییر: {list(changed)}"
        )
        self._on_change(added=added, removed=removed, changed=changed)

    # ─── helpers ──────────────────────────────────────────────────────────

    def _current_mtime(self) -> float:
        try:
            return os.path.getmtime(self._file)
        except FileNotFoundError:
            return 0.0

    def _read_file(self) -> dict | None:
        """
        فایل را می‌خواند و {int_id: cfg} برمی‌گرداند.
        اگر فایل در حال نوشته شدن باشد یا JSON نامعتبر باشد، None برمی‌گرداند.

        Fix #3: کلیدها ممکن است string یا int باشند — همیشه به int تبدیل
        می‌شوند. اگر یک کلید غیرعددی باشد (دستکاری اشتباه فایل)، آن رکورد
        با warning نادیده گرفته می‌شود به‌جای crash کل watcher.
        """
        try:
            with open(self._file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            result = {}
            for k, v in raw.items():
                try:
                    result[int(k)] = v
                except (ValueError, TypeError):
                    logger.warning(
                        f"[ConfigWatcher] کلید نامعتبر در cameras.json: {k!r} — نادیده گرفته شد"
                    )
            return result
        except (json.JSONDecodeError, FileNotFoundError, OSError):
            return None
