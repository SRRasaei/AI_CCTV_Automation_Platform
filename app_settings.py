# app_settings.py - تنظیمات عمومی برنامه (زبان، ...)
import json, os, logging
logger = logging.getLogger(__name__)

_FILE = os.path.join(os.path.dirname(__file__), "app_settings.json")

_DEFAULTS: dict = {
    "language": "fa",
}

def load_app_settings() -> dict:
    if os.path.exists(_FILE):
        try:
            with open(_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k, v in _DEFAULTS.items():
                data.setdefault(k, v)
            return data
        except Exception as e:
            logger.error(f"خطا در بارگذاری app_settings: {e}")
    return _DEFAULTS.copy()

def save_app_settings(settings: dict) -> bool:
    try:
        with open(_FILE, "w", encoding="utf-8") as f:
            json.dump(settings, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        logger.error(f"خطا در ذخیره app_settings: {e}")
        return False
