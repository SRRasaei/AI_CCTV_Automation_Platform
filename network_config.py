# network_config.py - مدیریت تنظیمات شبکه و الگوهای RTSP

import json
import os
import logging

logger = logging.getLogger(__name__)

NETWORK_FILE = os.path.join(os.path.dirname(__file__), "network_settings.json")

# ─── الگوهای RTSP استاندارد سازندگان مختلف ───
# {channel} جای شماره کانال قرار می‌گیرد
RTSP_TEMPLATES = {
    "custom":        "/mode=real&idc={channel}&ids=1",          # فعلی (پیش‌فرض)
    "Hikvision":     "/Streaming/Channels/{channel}01",          # هایک‌ویژن
    "Dahua":         "/cam/realmonitor?channel={channel}&subtype=0",  # داهوا
    "Axis":          "/axis-media/media.amp?videocodec=h264&camera={channel}",
    "Reolink":       "/h264Preview_{channel:02d}_main",
    "Amcrest":       "/cam/realmonitor?channel={channel}&subtype=00",
    "Uniview":       "/unicast/c{channel}/s0/live",
    "Tiandy":        "/mode=real&idc={channel}&ids=1",
    "Generic /1":    "/{channel}",
    "Generic main":  "/live/ch{channel:02d}",
}

TEMPLATE_NAMES = list(RTSP_TEMPLATES.keys())

DEFAULT_NETWORK = {
    "host": "192.168.1.9",
    "port": 554,
    "username": "admin",
    "password": "admin",
    "rtsp_template": "custom",
    "rtsp_path": RTSP_TEMPLATES["custom"],
}


def load_network() -> dict:
    if os.path.exists(NETWORK_FILE):
        try:
            with open(NETWORK_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            # مقادیر گمشده را با پیش‌فرض پر کن
            for k, v in DEFAULT_NETWORK.items():
                data.setdefault(k, v)
            return data
        except Exception as e:
            logger.error(f"خطا در بارگذاری network_settings.json: {e}")
    return DEFAULT_NETWORK.copy()


def save_network(net: dict) -> bool:
    try:
        with open(NETWORK_FILE, "w", encoding="utf-8") as f:
            json.dump(net, f, ensure_ascii=False, indent=2)
        logger.info("تنظیمات شبکه ذخیره شد.")
        return True
    except Exception as e:
        logger.error(f"خطا در ذخیره network_settings.json: {e}")
        return False


def build_rtsp_url(net: dict, channel: int) -> str:
    """
    آدرس RTSP کامل را می‌سازد.
    path می‌تواند شامل {channel} یا {channel:02d} باشد.
    """
    try:
        path = net["rtsp_path"].format(channel=channel)
    except (KeyError, ValueError):
        path = net["rtsp_path"].replace("{channel}", str(channel))

    return (
        f"rtsp://{net['username']}:{net['password']}"
        f"@{net['host']}:{net['port']}{path}"
    )


def get_template_path(template_name: str) -> str:
    """path پیش‌فرض یک الگو را برمی‌گرداند."""
    return RTSP_TEMPLATES.get(template_name, RTSP_TEMPLATES["custom"])
