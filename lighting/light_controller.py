# lighting/light_controller.py

import threading
import logging
from lighting.schedule import is_lighting_time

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
    """
    دو حالت کاری:
      AUTO   — تشخیص هوشمند + تایمر + محدودیت ساعت شبانه
      MANUAL — روشن/خاموش دستی، بدون تایمر، بدون محدودیت ساعت
    """

    MODE_AUTO   = "auto"
    MODE_MANUAL = "manual"

    def __init__(self, camera_config: dict):
        self.camera_name = camera_config.get("name_fa") or camera_config.get("name", "cam")
        self.gpio_pin    = camera_config["light_gpio_pin"]
        self.on_duration = camera_config["light_on_duration"]

        self._is_on  = False
        self._mode   = self.MODE_AUTO   # حالت پیش‌فرض: هوشمند
        self._timer: threading.Timer | None = None
        self._lock   = threading.Lock()

        self._setup_gpio()

    # ─── GPIO ───
    def _setup_gpio(self):
        if self.gpio_pin == 0:
            logger.warning(f"[{self.camera_name}] پین GPIO تنظیم نشده (0).")
            return
        if GPIO_AVAILABLE:
            GPIO.setup(self.gpio_pin, GPIO.OUT, initial=GPIO.LOW)
            logger.info(f"[{self.camera_name}] GPIO {self.gpio_pin} آماده.")

    def _gpio_write(self, state: bool):
        if GPIO_AVAILABLE and self.gpio_pin != 0:
            GPIO.output(self.gpio_pin, GPIO.HIGH if state else GPIO.LOW)

    # ─── حالت AUTO: فراخوانی از detector ───
    def trigger(self):
        """تشخیص هوشمند — فقط در حالت AUTO و در ساعت شبانه کار می‌کند."""
        if self._mode != self.MODE_AUTO:
            return
        if not is_lighting_time():
            return

        with self._lock:
            self._cancel_timer()
            self._turn_on()
            self._timer = threading.Timer(self.on_duration, self._auto_turn_off)
            self._timer.daemon = True
            self._timer.start()

    def _auto_turn_off(self):
        """خاموش شدن خودکار بعد از تایمر — فقط اگر هنوز در حالت AUTO باشیم."""
        with self._lock:
            if self._mode == self.MODE_AUTO:
                self._turn_off_unsafe()

    # ─── حالت MANUAL: کنترل دستی ───
    def set_mode(self, mode: str):
        """
        تغییر حالت بین AUTO و MANUAL.
        هنگام رفتن به AUTO: چراغ خاموش می‌شود (detector دوباره تصمیم می‌گیرد).
        هنگام رفتن به MANUAL: تایمر لغو می‌شود.
        """
        with self._lock:
            if mode == self._mode:
                return
            self._cancel_timer()
            self._mode = mode
            if mode == self.MODE_AUTO:
                self._turn_off_unsafe()
                logger.info(f"[{self.camera_name}] حالت هوشمند فعال شد.")
            else:
                logger.info(f"[{self.camera_name}] حالت دستی فعال شد.")

    def manual_toggle(self):
        """روشن/خاموش دستی — فقط در حالت MANUAL."""
        if self._mode != self.MODE_MANUAL:
            return
        with self._lock:
            if self._is_on:
                self._turn_off_unsafe()
            else:
                self._turn_on()

    def manual_on(self):
        """روشن کردن دستی."""
        if self._mode != self.MODE_MANUAL:
            return
        with self._lock:
            self._turn_on()

    def manual_off(self):
        """خاموش کردن دستی."""
        if self._mode != self.MODE_MANUAL:
            return
        with self._lock:
            self._turn_off_unsafe()

    # ─── توابع داخلی ───
    def _turn_on(self):
        if not self._is_on:
            self._is_on = True
            self._gpio_write(True)
            logger.info(f"[{self.camera_name}] 💡 روشن (پین {self.gpio_pin}) [{self._mode}]")

    def _turn_off_unsafe(self):
        """بدون lock — باید از داخل lock فراخوانی شود."""
        if self._is_on:
            self._is_on = False
            self._gpio_write(False)
            logger.info(f"[{self.camera_name}] 🌑 خاموش [{self._mode}]")

    def _cancel_timer(self):
        if self._timer:
            self._timer.cancel()
            self._timer = None

    # ─── properties ───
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
        self._cancel_timer()
        with self._lock:
            self._turn_off_unsafe()
        if GPIO_AVAILABLE and self.gpio_pin != 0:
            GPIO.cleanup(self.gpio_pin)
