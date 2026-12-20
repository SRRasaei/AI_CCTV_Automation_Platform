# network_config.py
import json
import os
import logging
import stat
from urllib.parse import quote
from crypto_utils import encrypt_password, decrypt_password, encrypt_secret, decrypt_secret

logger = logging.getLogger(__name__)

NETWORK_FILE = os.path.join(os.path.dirname(__file__), "network_settings.json")

RTSP_TEMPLATES = {
    "custom":       "/mode=real&idc={channel}&ids=1",
    "Hikvision":    "/Streaming/Channels/{channel}01",
    "Dahua":        "/cam/realmonitor?channel={channel}&subtype=0",
    "Axis":         "/axis-media/media.amp?videocodec=h264&camera={channel}",
    "Reolink":      "/h264Preview_{channel:02d}_main",
    "Amcrest":      "/cam/realmonitor?channel={channel}&subtype=00",
    "Uniview":      "/unicast/c{channel}/s0/live",
    "Tiandy":       "/mode=real&idc={channel}&ids=1",
    "Generic /1":   "/{channel}",
    "Generic main": "/live/ch{channel:02d}",
}
TEMPLATE_NAMES = list(RTSP_TEMPLATES.keys())

# Fix #2: اعتبارسنجی IP
import re
_IP_RE = re.compile(
    r'^((25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(25[0-5]|2[0-4]\d|[01]?\d\d?)$'
)

# Fix #2: پیش‌فرض بدون credential
DEFAULT_NETWORK: dict = {
    "host":          "",
    "port":          554,
    "username":      "",
    "password":      "",
    "rtsp_template": "custom",
    "rtsp_path":     RTSP_TEMPLATES["custom"],
}


def load_network() -> dict:
    if os.path.exists(NETWORK_FILE):
        try:
            with open(NETWORK_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k, v in DEFAULT_NETWORK.items():
                data.setdefault(k, v)

            # ─── تبدیل رمز قدیمی به جدید (یکبار انجام می‌شود) ───
            if "password" in data and data["password"] and not data.get("password_enc"):
                # رمز قدیمی را رمزگذاری کن
                data["password_enc"] = encrypt_password(data["password"])
                data["password"] = ""  # پاک کن (برای امنیت)
                save_network(data)  # ذخیره با رمز جدید
                logger.info("رمز عبور به فرمت رمزگذاری شده تبدیل شد.")

            # ─── رمزگشایی برای استفاده در برنامه ───
            if data.get("password_enc"):
                data["password"] = decrypt_password(data["password_enc"])
            else:
                data["password"] = ""  # اگر رمزی وجود ندارد

            if data.get("telegram_token_enc"):
                data["telegram_token"] = decrypt_secret(data["telegram_token_enc"])
            elif data.get("telegram_token"):
                data["telegram_token_enc"] = encrypt_secret(data["telegram_token"])
                save_network(data)
                logger.info("توکن تلگرام به فرمت رمزگذاری شده تبدیل شد.")
            else:
                data["telegram_token"] = ""  # اگر رمزی وجود ندارد

            return data
        except Exception as e:
            logger.error(f"خطا در بارگذاری network_settings.json: {e}")
    return DEFAULT_NETWORK.copy()


def save_network(net: dict) -> bool:
    try:
        # ─── رمزگذاری قبل از ذخیره ───
        net_copy = net.copy()

        # اگر رمز جدید وارد شده باشد (حالت دستی یا تغییر)
        if net_copy.get("password"):
            net_copy["password_enc"] = encrypt_password(net_copy["password"])
            net_copy["password"] = ""  # فیلد plaintext را پاک کن

        # اگر password_enc وجود دارد ولی password خالی است (حالت عادی)
        elif net_copy.get("password_enc") and not net_copy.get("password"):
            # قبلاً رمزگذاری شده، نیازی به تغییر نیست
            pass

        # حذف کامل فیلد password (برای اطمینان از عدم ذخیره plaintext)
        net_copy.pop("password", None)

        if net_copy.get("telegram_token"):
            net_copy["telegram_token_enc"] = encrypt_secret(net_copy["telegram_token"])
            net_copy.pop("telegram_token", None)
        elif net_copy.get("telegram_token_enc") and not net_copy.get("telegram_token"):
            pass
        else:
            net_copy.pop("telegram_token", None)
            net_copy.pop("telegram_token_enc", None)

        import tempfile
        directory = os.path.dirname(NETWORK_FILE)
        with tempfile.NamedTemporaryFile(
            "w", dir=directory, suffix=".tmp", delete=False, encoding="utf-8"
        ) as tf:
            json.dump(net_copy, tf, ensure_ascii=False, indent=2)
            tmp_file = tf.name
        os.replace(tmp_file, NETWORK_FILE)
        try:
            os.chmod(NETWORK_FILE, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
        logger.info("تنظیمات شبکه ذخیره شد.")
        return True
    except Exception as e:
        logger.error(f"خطا در ذخیره: {e}")
        return False


def build_rtsp_url(net: dict, channel: int) -> str:
    """
    Fix #3: URL-encode username و password.
    کاراکترهای @ : # % در رمز عبور را امن می‌کند.
    """
    user = quote(str(net.get("username", "")), safe="")
    pwd  = quote(str(net.get("password", "")), safe="")
    host = net.get("host", "")
    port = net.get("port", 554)

    try:
        path = net["rtsp_path"].format(channel=channel)
    except (KeyError, ValueError):
        path = str(net.get("rtsp_path", "")).replace("{channel}", str(channel))

    if user and pwd:
        return f"rtsp://{user}:{pwd}@{host}:{port}{path}"
    elif user:
        return f"rtsp://{user}@{host}:{port}{path}"
    return f"rtsp://{host}:{port}{path}"


def validate_network(net: dict) -> list[str]:
    """
    Fix #5: اعتبارسنجی تنظیمات شبکه.
    Returns: لیست خطاها (خالی = معتبر)
    """
    errors = []
    host = net.get("host", "").strip()
    if not host:
        errors.append("آدرس IP خالی است")
    elif not _IP_RE.match(host) and not host.replace(".", "").replace("-", "").isalnum():
        errors.append(f"آدرس IP نامعتبر: {host}")

    port = net.get("port", 0)
    if not isinstance(port, int) or not (1 <= port <= 65535):
        errors.append(f"پورت نامعتبر: {port} (باید بین ۱ تا ۶۵۵۳۵ باشد)")

    return errors


def get_template_path(name: str) -> str:
    return RTSP_TEMPLATES.get(name, RTSP_TEMPLATES["custom"])