# lighting/schedule.py
"""
زمان‌بند روشنایی با پشتیبانی از Dependency Injection.

استفاده پیش‌فرض (از config):
    sched = LightingSchedule()
    sched.is_active()

تست‌پذیر (ساعت تزریقی):
    sched = LightingSchedule(start=18, end=7)
    sched.is_active(now=datetime(2025, 1, 1, 20, 0))
"""

from __future__ import annotations
from datetime import datetime
from config import LIGHTING_START_HOUR, LIGHTING_END_HOUR


class LightingSchedule:
    """
    کپسوله‌سازی منطق زمان‌بندی.
    تزریق‌پذیر است — برای تست نیازی به mock کردن datetime نیست.
    """

    def __init__(
        self,
        start: int = LIGHTING_START_HOUR,
        end:   int = LIGHTING_END_HOUR,
    ):
        self.start = start   # ساعت شروع (مثلاً 18)
        self.end   = end     # ساعت پایان (مثلاً 7)

    def is_active(self, now: datetime | None = None) -> bool:
        """آیا الان باید چراغ فعال باشد؟"""
        h = (now or datetime.now()).hour
        if self.start > self.end:   # بازه از شب به صبح
            return h >= self.start or h < self.end
        return self.start <= h < self.end

    def status_text(self, lang: str = "fa",
                    now: datetime | None = None) -> str:
        now = now or datetime.now()
        h, m = now.hour, now.minute
        cur  = h * 60 + m

        if self.is_active(now):
            end_min = self.end * 60
            if cur >= self.start * 60:
                remaining = (24 * 60 - cur) + end_min
            else:
                remaining = end_min - cur
            rh, rm = remaining // 60, remaining % 60
            return (f"Active (Night) | Off in {rh}h {rm}m" if lang == "en"
                    else f"فعال (شب) | خاموشی در {rh}h {rm}m")
        else:
            remaining = self.start * 60 - cur
            rh, rm = remaining // 60, remaining % 60
            return (f"Inactive (Day) | On in {rh}h {rm}m" if lang == "en"
                    else f"غیرفعال (روز) | روشنایی در {rh}h {rm}m")


# ─── singleton پیش‌فرض برای استفاده در پروژه ─────────────────────────────────
default_schedule = LightingSchedule()

# توابع سازگار با کد قدیمی
# backward compat — از default_schedule.is_active() مستقیم استفاده کن
def is_lighting_time() -> bool:
    return default_schedule.is_active()

def get_lighting_status_text(lang: str = "fa") -> str:
    return default_schedule.status_text(lang)
