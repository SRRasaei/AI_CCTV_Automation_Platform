# events/event_types.py
from enum import Enum, auto

class EventType(Enum):
    # ── تشخیص ──────────────────────────────
    DETECTION        = auto()   # هر تشخیص عمومی
    PERSON_DETECTED  = auto()   # انسان
    VEHICLE_DETECTED = auto()   # خودرو
    PLATE_DETECTED   = auto()   # پلاک خوانده شد  ← مرحله اول
    FACE_DETECTED    = auto()   # چهره شناخته شد
    FALL_DETECTED    = auto()   # سقوط سالمند
    FIRE_DETECTED    = auto()   # آتش/دود
    INTRUSION        = auto()   # ورود به منطقه ممنوعه

    # ── روشنایی ─────────────────────────────
    LIGHT_ON         = auto()
    LIGHT_OFF        = auto()
    LIGHT_MANUAL     = auto()

    # ── دسترسی ──────────────────────────────
    ACCESS_GRANTED   = auto()   # پلاک مجاز → درب باز
    ACCESS_DENIED    = auto()   # پلاک غیرمجاز

    # ── سیستم ───────────────────────────────
    CAMERA_CONNECTED    = auto()
    CAMERA_DISCONNECTED = auto()

    # ── شمارش افراد ─────────────────────────────
    PEOPLE_COUNT_UPDATE = auto()   # برای آمار شمارش افراد
