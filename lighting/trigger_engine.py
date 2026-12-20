# lighting/trigger_engine.py
"""
TriggerEngine — موتور قوانین فعال‌سازی خروجی‌های GPIO.

هر دوربین می‌تواند چند خروجی GPIO داشته باشد:
  - light_gpio_pin  → روشنایی
  - gate_gpio_pin   → کنترل درب / بازوبند
  - alarm_gpio_pin  → زنگ / سیرن

هر خروجی با یک "Trigger Rule" کنترل می‌شود:
  {
    "event":    "PERSON_DETECTED",   ← نوع رویداد
    "gpio_pin": 17,                  ← پین GPIO
    "duration": 120,                 ← مدت فعال ماندن (ثانیه)، 0 = تا لغو دستی
    "schedule": true                 ← فقط در ساعت شبانه؟
  }

مثال در cameras.json:
  "outputs": [
    {"label": "روشنایی",  "event": "PERSON_DETECTED",  "gpio_pin": 17,  "duration": 120, "schedule": true},
    {"label": "درب",      "event": "ACCESS_GRANTED",   "gpio_pin": 27,  "duration": 5,   "schedule": false},
    {"label": "هشدار",   "event": "INTRUSION",         "gpio_pin": 22,  "duration": 30,  "schedule": false}
  ]

بهینه‌سازی:
  GPIOOutput به‌جای threading.Timer از یک deadline و thread checker
  استفاده می‌کند (همانند LightController) تا سربار ایجاد thread
  در هر تریگر حذف شود.
"""

import threading
import time
import logging
from lighting.schedule import LightingSchedule, default_schedule
from events import Event, EventType

logger = logging.getLogger(__name__)


class GPIOOutput:
    """
    یک خروجی GPIO با تایمر مبتنی بر deadline (به‌جای threading.Timer).

    هر نمونه یک thread checker داخلی دارد که هر ۱ ثانیه چک می‌کند
    آیا deadline گذشته است یا خیر. این روش سربار ایجاد thread را
    به‌شدت کاهش می‌دهد، مخصوصاً زمانی که تعداد خروجی‌ها زیاد باشد.
    """

    def __init__(self, pin: int, label: str, duration: int,
                 schedule: LightingSchedule | None = None):
        self.pin = pin
        self.label = label
        self.duration = duration
        self._sched = schedule or default_schedule
        self._is_on = False
        self._deadline: float = 0.0   # زمان خاموش‌شدن (time.monotonic())
        self._lock = threading.Lock()
        self._running = True

        self._setup_gpio()

        # شروع thread checker
        self._checker = threading.Thread(target=self._check_loop, daemon=True)
        self._checker.start()

    def _setup_gpio(self):
        if self.pin == 0:
            return
        try:
            import RPi.GPIO as GPIO
            GPIO.setup(self.pin, GPIO.OUT, initial=GPIO.LOW)
        except ImportError:
            pass

    def _check_loop(self):
        """حلقه‌ی بررسی deadline (هر ۱ ثانیه)."""
        while self._running:
            time.sleep(1.0)
            with self._lock:
                if (self._is_on
                        and self._deadline > 0
                        and time.monotonic() > self._deadline):
                    self._set(False)
                    self._deadline = 0.0

    def trigger(self, respect_schedule: bool = True):
        """
        فعال‌سازی خروجی با رعایت زمان‌بندی (در صورت درخواست).
        اگر duration > 0 باشد، deadline تعیین می‌شود، در غیر این صورت
        تا خاموش‌سازی دستی روشن می‌ماند.
        """
        if respect_schedule and not self._sched.is_active():
            return
        with self._lock:
            self._set(True)
            if self.duration > 0:
                self._deadline = time.monotonic() + self.duration
            else:
                self._deadline = 0.0   # تا دستی خاموش نشود

    def force_off(self):
        """خاموش‌سازی اجباری (لغو تایمر)."""
        with self._lock:
            self._set(False)
            self._deadline = 0.0

    def _set(self, state: bool):
        if self._is_on == state:
            return
        self._is_on = state
        try:
            import RPi.GPIO as GPIO
            if self.pin != 0:
                GPIO.output(self.pin, GPIO.HIGH if state else GPIO.LOW)
        except ImportError:
            pass
        icon = "💡" if state else "○"
        logger.info(f"{icon} [{self.label}] pin={self.pin} {'ON' if state else 'OFF'}")

    def cleanup(self):
        """پاکسازی منابع و خاموش‌سازی نهایی."""
        self._running = False
        self._set(False)
        try:
            import RPi.GPIO as GPIO
            if self.pin != 0:
                GPIO.cleanup(self.pin)
        except ImportError:
            pass

    @property
    def is_on(self) -> bool:
        return self._is_on


class TriggerEngine:
    """
    ثبت قوانین فعال‌سازی و اجرای خودکار هنگام رویداد.
    هر دوربین یک TriggerEngine دارد.
    """

    # نگاشت string → EventType
    _EVENT_MAP: dict[str, EventType] = {
        "DETECTION":          EventType.DETECTION,
        "PERSON_DETECTED":    EventType.PERSON_DETECTED,
        "VEHICLE_DETECTED":   EventType.VEHICLE_DETECTED,
        "PLATE_DETECTED":     EventType.PLATE_DETECTED,
        "FACE_DETECTED":      EventType.FACE_DETECTED,
        "FALL_DETECTED":      EventType.FALL_DETECTED,
        "FIRE_DETECTED":      EventType.FIRE_DETECTED,
        "INTRUSION":          EventType.INTRUSION,
        "ACCESS_GRANTED":     EventType.ACCESS_GRANTED,
        "ACCESS_DENIED":      EventType.ACCESS_DENIED,
        "CAMERA_CONNECTED":   EventType.CAMERA_CONNECTED,
        "CAMERA_DISCONNECTED": EventType.CAMERA_DISCONNECTED,
        "PEOPLE_COUNT_UPDATE": EventType.PEOPLE_COUNT_UPDATE,
    }

    def __init__(self, cam_id: int, outputs_cfg: list[dict],
                 schedule: LightingSchedule | None = None):
        self.cam_id = cam_id
        self._outputs: list[tuple[EventType, GPIOOutput, bool]] = []
        # (event_type, output, respect_schedule)

        for cfg in outputs_cfg:
            event_str = cfg.get("event", "PERSON_DETECTED")
            event_type = self._EVENT_MAP.get(event_str)
            if event_type is None:
                logger.warning(f"رویداد ناشناخته در trigger: {event_str}")
                continue
            pin = int(cfg.get("gpio_pin", 0))
            label = cfg.get("label", f"output-{pin}")
            duration = int(cfg.get("duration", 120))
            sched = cfg.get("schedule", True)

            out = GPIOOutput(pin, label, duration, schedule)
            self._outputs.append((event_type, out, sched))

        self._subscribe()

    def _subscribe(self):
        from events import bus
        subscribed = set()
        for (ev, out, sched) in self._outputs:
            if ev not in subscribed:
                bus.subscribe(ev, self._on_event)
                subscribed.add(ev)

    def _on_event(self, event: Event):
        if event.cam_id != self.cam_id:
            return
        for (ev_type, out, respect_sched) in self._outputs:
            if ev_type == event.type:
                out.trigger(respect_schedule=respect_sched)

    @property
    def outputs(self) -> list[GPIOOutput]:
        return [out for (_, out, _) in self._outputs]

    def cleanup(self):
        for (_, out, _) in self._outputs:
            out.cleanup()