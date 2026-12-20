# events/event_bus.py
"""
EventBus — اتوبوس رویداد مرکزی.

هر ماژول (detector, LPR, notifier, logger) می‌تواند:
  - publish کند:  bus.publish(Event(EventType.PLATE_DETECTED, ...))
  - subscribe کند: bus.subscribe(EventType.PLATE_DETECTED, my_handler)

این الگو اجازه می‌دهد هر ماژول آینده (Telegram, DB, Access Control)
را بدون تغییر کد موجود اضافه کنیم.

Fix — dedup subscription:
  subscribe دیگر handler تکراری را دوبار ثبت نمی‌کند.
  اگر همان callable برای همان EventType دوبار subscribe شود، فقط یک بار
  در لیست نگه می‌شود. این مشکل را در singleton‌هایی مثل get_recorder()
  که ممکن است چند بار start() شوند حل می‌کند.
"""

from __future__ import annotations
import threading
import logging
import time
from dataclasses import dataclass, field
from typing import Callable
from .event_types import EventType

logger = logging.getLogger(__name__)


@dataclass
class Event:
    type:      EventType
    cam_id:    int  = 0
    timestamp: float = field(default_factory=time.time)
    data:      dict  = field(default_factory=dict)
    # data می‌تواند شامل باشد:
    #   detections: list[Detection]
    #   plate_text: str
    #   plate_confidence: float
    #   frame: np.ndarray   (برای ذخیره snapshot)
    #   authorized: bool


Handler = Callable[[Event], None]


class EventBus:
    """Thread-safe singleton event bus با dedup subscription."""

    _instance: "EventBus | None" = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._handlers: dict[EventType, list[Handler]] = {}
                cls._instance._queue_lock = threading.Lock()
        return cls._instance

    def subscribe(self, event_type: EventType, handler: Handler):
        """
        handler را برای event_type ثبت می‌کند.
        اگر همان handler قبلاً ثبت شده باشد، دوبار ثبت نمی‌شود (dedup).
        """
        with self._queue_lock:
            handlers = self._handlers.setdefault(event_type, [])
            if handler not in handlers:          # ← Fix: dedup
                handlers.append(handler)

    def unsubscribe(self, event_type: EventType, handler: Handler):
        with self._queue_lock:
            handlers = self._handlers.get(event_type, [])
            if handler in handlers:
                handlers.remove(handler)

    def publish(self, event: Event):
        """رویداد را منتشر و همه handler های ثبت‌شده را فراخوانی می‌کند."""
        with self._queue_lock:
            handlers = list(self._handlers.get(event.type, []))
        for h in handlers:
            try:
                h(event)
            except Exception as e:
                logger.error(f"خطا در handler رویداد {event.type}: {e}")

    def subscriber_count(self, event_type: EventType) -> int:
        """تعداد handler های ثبت‌شده برای یک EventType — برای تست."""
        with self._queue_lock:
            return len(self._handlers.get(event_type, []))

    def reset(self):
        """پاک کردن همه subscription ها — فقط برای تست."""
        with self._queue_lock:
            self._handlers.clear()


# singleton global
bus = EventBus()
