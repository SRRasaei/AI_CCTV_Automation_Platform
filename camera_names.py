# camera_names.py - مدیریت کامل دوربین‌ها (بارگذاری، ذخیره، افزودن، حذف)

import json
import os
import logging

logger = logging.getLogger(__name__)

CAMERAS_FILE = os.path.join(os.path.dirname(__file__), "cameras.json")

# مقادیر پیش‌فرض برای دوربین جدید
DEFAULT_CAM = {
    "name_fa": "دوربین جدید",
    "name_en": "New Camera",
    "channel": 1,
    "detection_type": "person",
    "light_gpio_pin": 0,
    "light_on_duration": 120,
    "confidence_threshold": 0.55,
    "min_detection_area": 3000,
}


def load_cameras() -> dict:
    """همه دوربین‌ها را از cameras.json بارگذاری می‌کند."""
    if not os.path.exists(CAMERAS_FILE):
        logger.error(f"cameras.json یافت نشد: {CAMERAS_FILE}")
        return {}
    try:
        with open(CAMERAS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        # کلیدها را به int تبدیل می‌کنیم
        return {int(k): v for k, v in data.items()}
    except Exception as e:
        logger.error(f"خطا در بارگذاری cameras.json: {e}")
        return {}


def save_cameras(cameras: dict) -> bool:
    """همه دوربین‌ها را در cameras.json ذخیره می‌کند."""
    try:
        serializable = {str(k): v for k, v in cameras.items()}
        with open(CAMERAS_FILE, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
        logger.info("cameras.json ذخیره شد.")
        return True
    except Exception as e:
        logger.error(f"خطا در ذخیره cameras.json: {e}")
        return False


def add_camera(cameras: dict, name_fa: str, name_en: str,
               channel: int, detection_type: str,
               gpio_pin: int, light_duration: int) -> tuple[dict, int]:
    """
    دوربین جدید اضافه می‌کند.
    ID جدید = بزرگترین ID موجود + 1
    Returns: (cameras_updated, new_id)
    """
    new_id = max(cameras.keys(), default=0) + 1
    cameras[new_id] = {
        "name_fa": name_fa or DEFAULT_CAM["name_fa"],
        "name_en": name_en or DEFAULT_CAM["name_en"],
        "channel": channel,
        "detection_type": detection_type,
        "light_gpio_pin": gpio_pin,
        "light_on_duration": light_duration,
        "confidence_threshold": DEFAULT_CAM["confidence_threshold"],
        "min_detection_area": (
            DEFAULT_CAM["min_detection_area"] if detection_type == "person" else 6000
        ),
    }
    save_cameras(cameras)
    return cameras, new_id


def remove_camera(cameras: dict, cam_id: int) -> dict:
    """دوربین را حذف و فایل را ذخیره می‌کند."""
    if cam_id in cameras:
        del cameras[cam_id]
        save_cameras(cameras)
    return cameras


def get_name(cameras: dict, cam_id: int, lang: str) -> str:
    if cam_id in cameras:
        return cameras[cam_id].get(f"name_{lang}",
               cameras[cam_id].get("name_fa", f"Camera {cam_id}"))
    return f"Camera {cam_id}"
