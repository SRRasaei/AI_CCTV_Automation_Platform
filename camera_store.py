# camera_store.py - مدیریت کامل دوربین‌ها (افزودن، حذف، ویرایش، ذخیره)

import json
import os
import logging
from config import CAMERA_CONFIG, RTSP_USERNAME, RTSP_PASSWORD, RTSP_HOST, RTSP_PORT

logger = logging.getLogger(__name__)

STORE_FILE = os.path.join(os.path.dirname(__file__), "cameras.json")

# پین‌های GPIO پیش‌فرض برای دوربین‌های جدید
DEFAULT_GPIO_PINS = [17, 27, 22, 23, 24, 25, 8, 7, 5, 6, 13, 19, 26, 12, 16, 20]


def _default_store() -> dict:
    """ساختار پیش‌فرض از config.py"""
    cameras = {}
    for cam_id, cfg in CAMERA_CONFIG.items():
        cameras[str(cam_id)] = {
            "name_fa":              cfg["name_fa"],
            "name_en":              cfg["name_en"],
            "channel":              cfg["channel"],
            "detection_type":       cfg["detection_type"],
            "light_gpio_pin":       cfg["light_gpio_pin"],
            "light_on_duration":    cfg["light_on_duration"],
            "confidence_threshold": cfg["confidence_threshold"],
            "min_detection_area":   cfg["min_detection_area"],
            "enabled":              True,
        }
    return cameras


def load_cameras() -> dict:
    if os.path.exists(STORE_FILE):
        try:
            with open(STORE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            logger.info(f"{len(data)} دوربین از فایل بارگذاری شد.")
            return data
        except Exception as e:
            logger.error(f"خطا در بارگذاری cameras.json: {e}")
    data = _default_store()
    save_cameras(data)
    return data


def save_cameras(cameras: dict) -> bool:
    try:
        with open(STORE_FILE, "w", encoding="utf-8") as f:
            json.dump(cameras, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        logger.error(f"خطا در ذخیره: {e}")
        return False


def next_cam_id(cameras: dict) -> int:
    """بزرگ‌ترین ID موجود + 1"""
    if not cameras:
        return 1
    return max(int(k) for k in cameras.keys()) + 1


def used_gpio_pins(cameras: dict) -> set:
    return {v["light_gpio_pin"] for v in cameras.values()}


def suggest_gpio(cameras: dict) -> int:
    used = used_gpio_pins(cameras)
    for pin in DEFAULT_GPIO_PINS:
        if pin not in used:
            return pin
    return 0


def build_camera_config(cameras: dict) -> dict:
    """تبدیل store به فرمت CAMERA_CONFIG برای استفاده در CameraUnit"""
    result = {}
    for key, cam in cameras.items():
        if cam.get("enabled", True):
            result[int(key)] = {
                "name_fa":              cam["name_fa"],
                "name_en":              cam["name_en"],
                "channel":              cam["channel"],
                "detection_type":       cam["detection_type"],
                "light_gpio_pin":       cam["light_gpio_pin"],
                "light_on_duration":    cam["light_on_duration"],
                "confidence_threshold": cam["confidence_threshold"],
                "min_detection_area":   cam["min_detection_area"],
            }
    return result


def get_name(cameras: dict, cam_id: int, lang: str) -> str:
    key = str(cam_id)
    if key in cameras:
        return cameras[key].get(f"name_{lang}", cameras[key].get("name_fa", f"Camera {cam_id}"))
    return f"Camera {cam_id}"
