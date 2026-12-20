# events/telegram_notifier.py
"""
TelegramNotifier — ارسال اعلان به Telegram هنگام رویدادهای مهم.

پیکربندی (در network_settings.json یا مستقیم):
    telegram_token: "7xxx:AAA..."   # توکن bot از @BotFather
    telegram_chat_id: "123456789"   # chat_id کاربر یا گروه

فعال‌سازی در main.py:
    from events.telegram_notifier import TelegramNotifier
    TelegramNotifier(token=..., chat_id=...).start()

رویدادهایی که اعلان می‌فرستد:
    INTRUSION, FIRE_DETECTED, ACCESS_DENIED, CAMERA_DISCONNECTED
"""

import json
import logging
import queue
import threading
import time
import urllib.request
import urllib.parse
import urllib.error
from .event_bus import bus, Event
from .event_types import EventType

logger = logging.getLogger(__name__)

# رویدادهایی که Telegram اعلان می‌فرستند — اولویت‌بندی‌شده
_NOTIFY_EVENTS = {
    EventType.INTRUSION:            ("🚨 نفوذ",        "⚠️ Intrusion detected"),
    EventType.FIRE_DETECTED:        ("🔥 آتش/دود",     "🔥 Fire/Smoke detected"),
    EventType.ACCESS_DENIED:        ("⛔ رد دسترسی",   "⛔ Access denied"),
    EventType.CAMERA_DISCONNECTED:  ("📡 قطع اتصال",   "📡 Camera disconnected"),
    EventType.ACCESS_GRANTED:       ("✅ ورود مجاز",   "✅ Access granted"),
}

_COOLDOWN = 30.0   # حداقل فاصله زمانی بین دو اعلان برای یک رویداد+دوربین (ثانیه)


class TelegramNotifier:
    """
    Subscriber در EventBus — پیام‌ها را در صف می‌گذارد و یک ترد جداگانه
    آن‌ها را به Telegram می‌فرستد تا حلقه‌ی اصلی block نشود.
    """

    def __init__(self, token: str, chat_id: str, lang: str = "fa"):
        self._token   = token
        self._chat_id = str(chat_id)
        self._lang    = lang
        self._queue:  queue.Queue = queue.Queue(maxsize=50)
        self._running = False
        self._thread: threading.Thread | None = None
        # cooldown tracker: (event_type, cam_id) → last_sent_time
        self._last_sent: dict[tuple, float] = {}

    def start(self):
        """شروع subscriber و ترد ارسال."""
        if not self._token or not self._chat_id:
            logger.warning("[Telegram] توکن یا chat_id تنظیم نشده — اعلان غیرفعال است")
            return
        self._running = True
        for evt in _NOTIFY_EVENTS:
            bus.subscribe(evt, self._on_event)
        self._thread = threading.Thread(
            target=self._send_loop, daemon=True, name="telegram-notifier"
        )
        self._thread.start()
        logger.info(f"[Telegram] اعلان‌رسانی فعال شد → chat_id: {self._chat_id}")

    def stop(self):
        self._running = False
        for evt in _NOTIFY_EVENTS:
            bus.unsubscribe(evt, self._on_event)
        if self._thread:
            self._queue.put(None)
            self._thread.join(timeout=5)

    # ─── subscriber ──────────────────────────────────────────────────────

    def _on_event(self, event: Event):
        """از هر thread فراخوانی می‌شود — فقط در صف می‌گذارد."""
        key = (event.type, event.cam_id)
        now = time.time()
        last = self._last_sent.get(key, 0)
        if now - last < _COOLDOWN:
            return   # cooldown فعال است
        self._last_sent[key] = now
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            pass   # اگر صف پر باشد، رویداد drop می‌شود

    # ─── sender loop ─────────────────────────────────────────────────────

    def _send_loop(self):
        while self._running:
            try:
                event = self._queue.get(timeout=1.0)
                if event is None:
                    break
                msg = self._format_message(event)
                self._send(msg)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"[Telegram] خطا در ارسال: {e}")

    def _format_message(self, event: Event) -> str:
        fa = self._lang == "fa"
        titles = _NOTIFY_EVENTS.get(event.type, ("رویداد", "Event"))
        title  = titles[0] if fa else titles[1]

        cam_part = f"دوربین {event.cam_id}" if fa else f"Camera {event.cam_id}"
        ts_str   = time.strftime("%H:%M:%S", time.localtime(event.timestamp))

        lines = [f"*{title}*", f"📷 {cam_part}", f"🕐 {ts_str}"]

        data = event.data or {}
        if "plate" in data:
            lines.append(f"🔢 پلاک: `{data['plate']}`" if fa else f"🔢 Plate: `{data['plate']}`")
        if "label" in data:
            label = data["label"]
            lines.append(f"🏷 نوع: {label}" if fa else f"🏷 Type: {label}")
        if "name" in data:
            lines.append(f"📷 {data['name']}")

        return "\n".join(lines)

    def _send(self, text: str, retries: int = 3):
        """ارسال پیام به Telegram API با retry."""
        url  = f"https://api.telegram.org/bot{self._token}/sendMessage"
        data = urllib.parse.urlencode({
            "chat_id":    self._chat_id,
            "text":       text,
            "parse_mode": "Markdown",
        }).encode()

        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, data=data, method="POST")
                with urllib.request.urlopen(req, timeout=10) as resp:
                    result = json.loads(resp.read())
                    if result.get("ok"):
                        return
                    logger.warning(f"[Telegram] API error: {result}")
                    return
            except urllib.error.URLError as e:
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    logger.error(f"[Telegram] ارسال ناموفق پس از {retries} تلاش: {e}")
            except Exception as e:
                logger.error(f"[Telegram] خطای غیرمنتظره: {e}")
                return


# ─── helper برای بارگذاری از network_settings.json ──────────────────────────

def load_telegram_config(settings_file: str = None) -> dict:
    """
    توکن و chat_id را از network_settings.json می‌خواند.
    اگر تنظیم نشده باشد، دیکشنری خالی برمی‌گرداند.
    """
    if settings_file is None:
        import os
        settings_file = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "network_settings.json"
        )
    try:
        with open(settings_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        token = data.get("telegram_token", "")
        if not token and data.get("telegram_token_enc"):
            from crypto_utils import decrypt_secret
            token = decrypt_secret(data["telegram_token_enc"])
        token = token or os.environ.get("CCTV_TELEGRAM_TOKEN", "")
        chat_id = data.get("telegram_chat_id", "") or os.environ.get("CCTV_TELEGRAM_CHAT_ID", "")
        return {"token": token, "chat_id": chat_id}
    except Exception:
        return {"token": "", "chat_id": ""}
