# detection/label_map.py
"""
نگاشت مرکزی برچسب‌های تشخیص → نام فارسی/انگلیسی + رنگ + آیکون.
هر بار که یک کلاس جدید اضافه می‌شود (آتش، سقوط، ...) فقط اینجا ثبت شود.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LabelInfo:
    fa:    str             # نام فارسی
    en:    str             # نام انگلیسی
    color: tuple[int,int,int]  # BGR برای OpenCV
    icon:  str             # نماد متنی برای overlay


# ─── ثبت مرکزی همه کلاس‌ها ──────────────────────────────────────────────────
LABEL_MAP: dict[str, LabelInfo] = {
    # ── تشخیص‌های موجود ──
    "person":     LabelInfo("انسان",       "Person",     (0, 200, 0),   "👤"),
    "car":        LabelInfo("خودرو",       "Car",        (0, 120, 255), "🚗"),
    "truck":      LabelInfo("کامیون",      "Truck",      (0, 80,  200), "🚚"),
    "bus":        LabelInfo("اتوبوس",      "Bus",        (0, 60,  180), "🚌"),
    "motorcycle": LabelInfo("موتور",       "Motorcycle", (255, 140, 0), "🏍"),

    # ── پلاک ──
    "plate":      LabelInfo("پلاک",        "Plate",      (0, 220, 220), "🔡"),

    # ── آتش و دود ── (فقط یک بار تعریف شده‌اند)
    "fire":       LabelInfo("آتش",         "Fire",       (0,  60, 255), "🔥"),
    "smoke":      LabelInfo("دود",         "Smoke",      (80, 80, 80),  "💨"),

    # ── آینده ──
    "fall":       LabelInfo("سقوط",        "Fall",       (0,  0,  200), "⚠"),
    "crowd":      LabelInfo("ازدحام",      "Crowd",      (180,0,  180), "👥"),
    "intrusion":  LabelInfo("ورود غیرمجاز","Intrusion",  (0,  0,  255), "🚫"),
}


def get_label(label: str, lang: str = "fa") -> str:
    info = LABEL_MAP.get(label)
    if info is None:
        return label
    return info.fa if lang == "fa" else info.en


def get_color(label: str) -> tuple[int, int, int]:
    info = LABEL_MAP.get(label)
    return info.color if info else (180, 180, 180)


def get_icon(label: str) -> str:
    info = LABEL_MAP.get(label)
    return info.icon if info else "?"