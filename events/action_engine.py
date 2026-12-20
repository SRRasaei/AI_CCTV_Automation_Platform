# events/action_engine.py
"""
Fix #10: Action Engine — لایه میانی بین Detection و عملیات.

Architecture:
    Detection → EventBus → ActionEngine → Actions
                               ↓
              (turn_on_light / open_gate / send_alert /
               save_snapshot / start_recording / ...)

استفاده:
    engine = ActionEngine()
    engine.register(EventType.PLATE_DETECTED, open_gate_action)
    engine.register(EventType.FIRE_DETECTED,  send_alert_action)
    engine.start()
"""

from __future__ import annotations
import logging
import threading
import queue
from typing import Callable
from .event_bus import Event, bus
from .event_types import EventType

logger = logging.getLogger(__name__)

Action = Callable[[Event], None]


class ActionEngine:
    """
    Action Engine — پردازش رویدادها و اجرای عملیات.

    - رویدادها را در یک صف دریافت می‌کند (thread-safe)
    - Action های ثبت‌شده را در thread جداگانه اجرا می‌کند
    - هر EventType می‌تواند چند Action داشته باشد
    """

    def __init__(self):
        self._actions: dict[EventType, list[Action]] = {}
        self._queue:   queue.Queue[Event]             = queue.Queue(maxsize=200)
        self._running = False
        self._thread: threading.Thread | None         = None

    def register(self, event_type: EventType, action: Action):
        """ثبت یک Action برای یک نوع رویداد."""
        self._actions.setdefault(event_type, []).append(action)
        bus.subscribe(event_type, self._enqueue)
        logger.debug(f"Action ثبت شد: {event_type.name} → {action.__name__}")

    def unregister(self, event_type: EventType, action: Action):
        actions = self._actions.get(event_type, [])
        if action in actions:
            actions.remove(action)

    def start(self):
        self._running = True
        self._thread  = threading.Thread(
            target=self._worker, daemon=True, name="ActionEngine"
        )
        self._thread.start()
        logger.info("ActionEngine شروع به کار کرد.")

    def stop(self):
        self._running = False
        self._queue.put(None)  # sentinel

    def _enqueue(self, event: Event):
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            logger.warning(f"صف Action پر است — رویداد {event.type.name} نادیده گرفته شد.")

    def _worker(self):
        while self._running:
            try:
                event = self._queue.get(timeout=1.0)
                if event is None:
                    break
                for action in self._actions.get(event.type, []):
                    try:
                        action(event)
                    except Exception as e:
                        logger.error(f"خطا در action برای {event.type.name}: {e}")
            except queue.Empty:
                continue


# ─── Action های آماده ─────────────────────────────────────────────────────────

def log_event_action(event: Event):
    """Action پیش‌فرض: ثبت همه رویدادها در log."""
    logger.info(f"[CAM {event.cam_id}] {event.type.name} | {event.data}")


def save_snapshot_action(frame_getter: Callable[[int], None], save_dir: str = "snapshots"):
    """
    Factory برای ساخت action ذخیره تصویر.

    مثال:
        engine.register(EventType.PLATE_DETECTED,
                        save_snapshot_action(get_frame_func, "snapshots/plates"))
    """
    import os, cv2, time as _t
    os.makedirs(save_dir, exist_ok=True)

    def _action(event: Event):
        frame = frame_getter(event.cam_id)
        if frame is None:
            return
        ts    = _t.strftime("%Y%m%d_%H%M%S")
        plate = event.data.get("plate", "")
        fname = os.path.join(save_dir, f"cam{event.cam_id}_{ts}_{plate}.jpg")
        cv2.imwrite(fname, frame)
        logger.info(f"Snapshot ذخیره شد: {fname}")

    _action.__name__ = "save_snapshot_action"
    return _action


# singleton پیش‌فرض
default_engine = ActionEngine()
