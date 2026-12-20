# lighting/light_controller.py
"""
LightController — بهینه‌سازی مورد ۶:
  به‌جای ساخت یک threading.Timer جدید در هر فریم (4fps × چند دوربین = ده‌ها thread/ثانیه)،
  یک deadline (time.monotonic() + duration) ذخیره می‌شود و یک thread واحد checker آن را
  چک می‌کند. این رویکرد سربار OS thread را به‌شدت کاهش می‌دهد.
"""

import time
import threading
import logging
from lighting.schedule import LightingSchedule, default_schedule

logger = logging.getLogger(__name__)

try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    logger.info("GPIO رزبری‌پای شناسایی شد.")
except ImportError:
    GPIO_AVAILABLE = False
    logger.warning("GPIO در دسترس نیست - حالت شبیه‌سازی فعال شد.")


class LightController:
    MODE_AUTO   = "auto"
    MODE_MANUAL = "manual"

    def __init__(self, camera_config: dict, schedule: LightingSchedule | None = None):
        self._name     = camera_config.get("name_fa") or camera_config.get("name", "cam")
        self._pin      = camera_config.get("light_gpio_pin", 0)
        self._duration = camera_config.get("light_on_duration", 120)
        self._schedule = schedule or default_schedule

        self._is_on   = False
        self._mode    = self.MODE_AUTO
        self._deadline: float = 0.0   # مورد ۶: به‌جای Timer
        self._lock    = threading.Lock()

        # یک thread checker مشترک برای کنترل deadline
        self._checker = threading.Thread(target=self._check_loop, daemon=True)
        self._checker.start()

        self._setup_gpio()

    # ─── GPIO ─────────────────────────────────────────────────────────────
    def _setup_gpio(self):
        if self._pin == 0:
            return
        if GPIO_AVAILABLE:
            GPIO.setup(self._pin, GPIO.OUT, initial=GPIO.LOW)
            logger.info(f"[{self._name}] GPIO {self._pin} آماده.")

    def _gpio_write(self, state: bool):
        if GPIO_AVAILABLE and self._pin != 0:
            GPIO.output(self._pin, GPIO.HIGH if state else GPIO.LOW)

    # ─── checker thread ────────────────────────────────────────────────────
    def _check_loop(self):
        """
        مورد ۶: بررسی deadline هر ۱ ثانیه.
        به‌جای ساخت threading.Timer در هر تریگر، یک thread واحد کافی است.
        """
        while True:
            time.sleep(1.0)
            with self._lock:
                if (self._is_on
                        and self._mode == self.MODE_AUTO
                        and self._deadline > 0
                        and time.monotonic() > self._deadline):
                    self._set_light(False)
                    self._deadline = 0.0

    # ─── AUTO ─────────────────────────────────────────────────────────────
    def trigger(self):
        if self._mode != self.MODE_AUTO:
            return
        if not self._schedule.is_active():
            return
        with self._lock:
            self._set_light(True)
            self._deadline = time.monotonic() + self._duration   # مورد ۶

    # ─── MANUAL ───────────────────────────────────────────────────────────
    def set_mode(self, mode: str):
        with self._lock:
            if mode == self._mode:
                return
            self._mode = mode
            if mode == self.MODE_AUTO:
                self._set_light(False)
                self._deadline = 0.0
                logger.info(f"[{self._name}] حالت هوشمند")
            else:
                logger.info(f"[{self._name}] حالت دستی")

    def manual_toggle(self):
        if self._mode != self.MODE_MANUAL:
            return
        with self._lock:
            self._set_light(not self._is_on)

    def manual_on(self):
        if self._mode == self.MODE_MANUAL:
            with self._lock:
                self._set_light(True)

    def manual_off(self):
        if self._mode == self.MODE_MANUAL:
            with self._lock:
                self._set_light(False)

    # ─── داخلی ────────────────────────────────────────────────────────────
    def _set_light(self, state: bool):
        if self._is_on == state:
            return
        self._is_on = state
        self._gpio_write(state)
        logger.info(f"[{self._name}] {'ON' if state else 'OFF'} "
                    f"(pin={self._pin}, mode={self._mode})")

    # ─── properties ───────────────────────────────────────────────────────
    @property
    def is_on(self) -> bool:
        return self._is_on

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_manual(self) -> bool:
        return self._mode == self.MODE_MANUAL

    def cleanup(self):
        with self._lock:
            self._set_light(False)
            self._deadline = 0.0
        if GPIO_AVAILABLE and self._pin != 0:
            GPIO.cleanup(self._pin)
