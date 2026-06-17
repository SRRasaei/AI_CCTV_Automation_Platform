# lighting/schedule.py
from datetime import datetime
from config import LIGHTING_START_HOUR, LIGHTING_END_HOUR


def is_lighting_time() -> bool:
    h = datetime.now().hour
    return h >= LIGHTING_START_HOUR or h < LIGHTING_END_HOUR


def get_lighting_status_text(lang: str = "fa") -> str:
    now = datetime.now()
    h, m = now.hour, now.minute

    if is_lighting_time():
        end_min = LIGHTING_END_HOUR * 60
        cur_min = h * 60 + m
        if cur_min >= LIGHTING_START_HOUR * 60:
            remaining = (24 * 60 - cur_min) + end_min
        else:
            remaining = end_min - cur_min
        rh, rm = remaining // 60, remaining % 60
        return (f"Active (Night) | Off in {rh}h {rm}m" if lang == "en"
                else f"فعال (شب) | خاموشی در {rh}h {rm}m")
    else:
        remaining = LIGHTING_START_HOUR * 60 - (h * 60 + m)
        rh, rm = remaining // 60, remaining % 60
        return (f"Inactive (Day) | On in {rh}h {rm}m" if lang == "en"
                else f"غیرفعال (روز) | روشنایی در {rh}h {rm}m")
