# camera_store.py - تنها منبع حقیقت برای مدیریت دوربین‌ها
"""
مدیریت CRUD دوربین‌ها با پشتیبانی از:
- تشخیص چندگانه (person, vehicle, yolo, fire, ...)
- خروجی‌های چندگانه GPIO (TriggerEngine)
- LPR (پلاک‌خوانی)
- منطقه‌ی نفوذ (ROI)
- شمارش افراد
- تشخیص آتش (سنتی / YOLO)
- تنظیمات YOLO (مدل، کلاس‌ها، دستگاه)
"""

import json
import os
import logging
from crypto_utils import encrypt_secret, decrypt_secret

logger = logging.getLogger(__name__)

STORE_FILE = os.path.join(os.path.dirname(__file__), "cameras.json")

# پین‌های BCM رزبری‌پای به ترتیب اولویت
_GPIO_POOL = [17, 27, 22, 23, 24, 25, 8, 7, 5, 6, 13, 19, 26, 12, 16, 20]


# ─── اعتبارسنجی ROI ───────────────────────────────────────────────────────────

def validate_roi_polygon(polygon: list, width: int = 800, height: int = 480) -> tuple[bool, str]:
    """
    اعتبارسنجی چندضلعی ROI.
    Returns: (is_valid, error_message)
    - حداقل ۳ نقطه لازم است
    - هر نقطه باید [x, y] یا (x, y) باشد
    - x باید در [0, width) و y باید در [0, height) باشد
    """
    if not polygon:
        return True, ""   # خالی = غیرفعال، مجاز است

    if len(polygon) < 3:
        return False, f"چندضلعی ROI باید حداقل ۳ نقطه داشته باشد (تعداد فعلی: {len(polygon)})"

    for i, pt in enumerate(polygon):
        if not (isinstance(pt, (list, tuple)) and len(pt) == 2):
            return False, f"نقطه‌ی {i} نامعتبر است — باید [x, y] باشد، دریافتی: {pt}"
        x, y = pt
        if not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
            return False, f"نقطه‌ی {i}: مختصات باید عدد باشند، دریافتی: ({x}, {y})"
        if not (0 <= x < width):
            return False, f"نقطه‌ی {i}: x={x} خارج از محدوده‌ی [0, {width}) است"
        if not (0 <= y < height):
            return False, f"نقطه‌ی {i}: y={y} خارج از محدوده‌ی [0, {height}) است"

    return True, ""

# ─── مقدار پیش‌فرض کامل برای یک دوربین ──────────────────────────────────────
_DEFAULTS = {
    # ── اطلاعات پایه ──
    "name_fa":              "دوربین جدید",
    "name_en":              "New Camera",
    "channel":              1,
    "enabled":              True,

    # ── تنظیمات شبکه مستقل (per-camera DVR/NVR) ──
    # اگر خالی باشند، از network_settings.json سراسری استفاده می‌شود.
    # برای دوربین‌هایی که به DVR/NVR متفاوتی وصل هستند این فیلدها را پر کنید.
    "cam_host":             "",   # IP دستگاه (خالی = از global net)
    "cam_port":             0,    # پورت RTSP (0 = از global net)
    "cam_username":         "",   # نام کاربری (خالی = از global net)
    "cam_password":         "",   # رمز عبور (خالی = از global net)
    "cam_password_enc":     "",   # رمز عبور رمزنگاری‌شدهٔ مستقل دوربین
    "cam_rtsp_path":        "",   # مسیر RTSP (خالی = از global net)

    # ── تشخیص ──
    # Fix: پیش‌فرض قبلی "person" بود که یعنی فقط PersonDetector قدیمی
    # (HOG، الگوریتم ۲۰۰۵) فعال می‌شد. HOG و VehicleDetector (MOG2 حرکتی)
    # هر دو heuristic کلاسیک هستند با همان کلاس مشکلی که آتش/دود اولیه
    # داشت: HOG اشخاص نیمه‌دیده در گوشه‌ی فریم را ذاتاً ضعیف تشخیص می‌دهد
    # (محدودیت شناخته‌شده‌ی الگوریتم، نه tuning)، و MOG2 حرکتی هر جسم/سایه/
    # برگ متحرکی با ابعاد مناسب را «خودرو» می‌بیند. برخلاف آتش، این‌جا از
    # قبل یک مدل واقعی و آموزش‌دیده (YoloDetector، یک شبکه‌ی YOLOv8 روی
    # میلیون‌ها تصویر COCO) در دسترس است که همین برچسب‌های "person"/"car"
    # را با کیفیت بسیار بالاتر تولید می‌کند. پیش‌فرض جدید فقط "yolo" است؛
    # PersonDetector/VehicleDetector قدیمی حذف نشده‌اند (برای سازگاری یا
    # سیستم‌های خیلی محدود بدون توان اجرای YOLO) ولی دیگر پیش‌فرض نیستند.
    "detection_type":       ["yolo", "fire"],  # می‌تواند رشته یا لیست باشد
    "confidence_threshold": 0.55,
    "min_detection_area":   3000,              # برای person (برای vehicle در کد تنظیم می‌شود)

    # ── روشنایی (Legacy) ──
    "light_gpio_pin":       0,
    "light_on_duration":    120,

    # ── خروجی‌های GPIO (TriggerEngine) ──
    "outputs":              [],                # لیست قوانین فعال‌سازی

    # ── LPR ──
    "lpr_enabled":          False,
    "lpr_backend":          "easyocr",   # "easyocr" | "yolo_lpr" | "paddle" | "tesseract"
    "lpr_yolo_model":       "lpr_iran.pt",  # مسیر مدل YOLO پلاک (فقط برای yolo_lpr)
    "authorized_plates":    [],

    # ── YOLO ──
    # Fix: قبلاً پیش‌فرض yolo_classes=None بود (یعنی همه‌ی ۸۰ کلاس COCO)،
    # که باعث می‌شد هر دوربین جدید class_10 (fire hydrant) و امثالش را هم
    # نمایش دهد. حالا پیش‌فرض فقط person+car است — دقیقاً چیزی که در UI
    # واقعاً قابل‌انتخاب است. اگر دوربین جدیدی نیاز به کلاس بیشتر داشت،
    # باید صریحاً در تنظیماتش اضافه شود، نه این‌که پیش‌فرض «همه‌چیز» باشد.
    "yolo_model":           "yolov8n.pt",
    "yolo_classes":         [0, 2],            # فقط person(0) و car(2) — نه None/همه
    "yolo_device":          "cuda",            # روی سیستم‌هایی بدون CUDA باید دستی به "cpu" تغییر کند

    # ── تشخیص آتش ──
    # Fix: پیش‌فرض قبلی "traditional" بود که فقط heuristic رنگی/حرکتی
    # (false-positive بالا روی اشیاء نارنجی و نور/سایه) اجرا می‌کند. حالا
    # پیش‌فرض "yolo" است تا هر دوربین جدید مستقیم از مدل آموزش‌دیده استفاده
    # کند. **توجه: این یعنی فایل models/fire.pt باید از قبل وجود داشته
    # باشد وگرنه FireDetector خودش با یک لاگ warning به traditional
    # fallback می‌کند (رفتار ایمن، کرش نمی‌کند) — پس این پیش‌فرض بی‌خطر است
    # حتی برای نصب‌های تازه‌ای که هنوز fire.pt ندارند.**
    "fire_detection_mode":  "yolo",
    "fire_yolo_model":      "models/fire.pt",  # مسیر نسبی به ریشه‌ی پروژه

    # ── منطقه‌ی نفوذ (ROI) ──
    "roi_polygon":          [],                # لیست نقاط [[x,y], ...] در مختصات 800x480
    "intrusion_enabled":    False,

    # ── شمارش افراد ──
    "people_count_enabled": False,
    "people_count_line_y":  240,               # موقعیت خط شمارش (در 480p)
}


# ─── I/O ──────────────────────────────────────────────────────────────────────

def load_cameras() -> dict[int, dict]:
    """
    cameras.json → {int_id: cfg_dict}

    Fix #3: کلیدهای غیرعددی به‌جای crash، با warning نادیده گرفته می‌شوند.
    این حالت وقتی پیش می‌آید که کاربر دستی فایل را ویرایش کرده باشد.
    """
    if os.path.exists(STORE_FILE):
        try:
            with open(STORE_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            cameras = {}
            migrated = False
            for k, v in raw.items():
                try:
                    cfg = _fill_defaults(v)
                    if cfg.get("cam_password_enc"):
                        cfg["cam_password"] = decrypt_secret(cfg["cam_password_enc"])
                    elif cfg.get("cam_password"):
                        cfg["cam_password_enc"] = encrypt_secret(cfg["cam_password"])
                        migrated = True
                    cameras[int(k)] = cfg
                except (ValueError, TypeError):
                    logger.warning(f"کلید نامعتبر در cameras.json: {k!r} — نادیده گرفته شد")
            if migrated:
                save_cameras(cameras)
            logger.info(f"{len(cameras)} دوربین بارگذاری شد.")
            return cameras
        except Exception as e:
            logger.error(f"خطا در بارگذاری cameras.json: {e}")
    logger.warning("cameras.json یافت نشد — دیکشنری خالی برگردانده شد.")
    return {}


def save_cameras(cameras: dict[int, dict]) -> bool:
    """
    {int_id: cfg_dict} → cameras.json
    استراتژی امن: write-then-rename (atomic) + backup
      ۱. محتوا روی یک فایل موقت .tmp نوشته می‌شود
      ۲. فایل قبلی به .bak کپی می‌شود
      ۳. فایل موقت با rename (atomic روی Linux) جایگزین می‌شود
    در صورت قطع برق بین مرحله ۱ و ۳، cameras.json سالم باقی می‌ماند.
    """
    import shutil
    tmp_file = STORE_FILE + ".tmp"
    bak_file = STORE_FILE + ".bak"
    try:
        serializable = {}
        for k, cfg in cameras.items():
            protected = dict(cfg)
            if protected.get("cam_password"):
                protected["cam_password_enc"] = encrypt_secret(protected["cam_password"])
            protected["cam_password"] = ""
            serializable[str(k)] = protected
        # مرحله ۱: نوشتن روی فایل موقت
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
        # مرحله ۲: پشتیبان از نسخه فعلی (اگر وجود دارد)
        if os.path.exists(STORE_FILE):
            shutil.copy2(STORE_FILE, bak_file)
        # مرحله ۳: جایگزینی atomic
        os.replace(tmp_file, STORE_FILE)
        logger.info("cameras.json ذخیره شد.")
        return True
    except Exception as e:
        logger.error(f"خطا در ذخیره cameras.json: {e}")
        # پاک‌سازی فایل موقت در صورت خطا
        if os.path.exists(tmp_file):
            try: os.remove(tmp_file)
            except: pass
        return False


def _fill_defaults(cfg: dict) -> dict:
    """
    فیلدهای جدید را با مقدار پیش‌فرض پر می‌کند (backward compatibility).
    هر فیلدی که در cfg نباشد، از _DEFAULTS گرفته می‌شود.
    """
    result = dict(_DEFAULTS)
    result.update(cfg)
    return result


# ─── CRUD ─────────────────────────────────────────────────────────────────────

def add_camera(
    cameras: dict[int, dict],
    name_fa:        str,
    name_en:        str,
    channel:        int,
    detection_type,          # می‌تواند str یا list باشد
    gpio_pin:       int,
    light_duration: int,
    **kwargs                # برای پذیرش فیلدهای جدید در آینده
) -> tuple[dict[int, dict], int]:
    """
    دوربین جدید اضافه می‌کند و cameras.json را ذخیره می‌کند.

    پارامترهای اضافی (اختیاری) از طریق **kwargs قابل قبول هستند:
        - lpr_enabled, lpr_backend, authorized_plates
        - yolo_model, yolo_classes, yolo_device
        - fire_detection_mode, fire_yolo_model
        - roi_polygon, intrusion_enabled
        - people_count_enabled, people_count_line_y
        - outputs (لیست خروجی‌های GPIO)

    Returns: (cameras_updated, new_id)
    """
    new_id = max(cameras.keys(), default=0) + 1

    # محاسبه min_detection_area بر اساس نوع تشخیص (سازگاری با قبل)
    if isinstance(detection_type, str):
        det = detection_type
    elif isinstance(detection_type, list):
        # اگر ترکیبی است، از مقدار متوسط استفاده کن (یا بزرگترین)
        det = "person" if "person" in detection_type else "vehicle"
    else:
        det = "person"

    min_area = 3000 if det == "person" else 6000

    # ساخت دیکشنری دوربین با استفاده از پیش‌فرض‌ها
    cam_dict = {
        **_DEFAULTS,
        "name_fa":           name_fa or _DEFAULTS["name_fa"],
        "name_en":           name_en or _DEFAULTS["name_en"],
        "channel":           channel,
        "detection_type":    detection_type,
        "light_gpio_pin":    gpio_pin,
        "light_on_duration": light_duration,
        "min_detection_area": min_area,
    }

    # به‌روزرسانی با پارامترهای اضافی (در صورت وجود)
    for key, value in kwargs.items():
        if key in _DEFAULTS:
            cam_dict[key] = value

    # اعتبارسنجی ROI (اگر وجود داشت)
    roi = cam_dict.get("roi_polygon", [])
    valid, err = validate_roi_polygon(roi)
    if not valid:
        logger.warning(f"[add_camera] roi_polygon نامعتبر — {err}. ROI پاک شد.")
        cam_dict["roi_polygon"]    = []
        cam_dict["intrusion_enabled"] = False

    cameras[new_id] = cam_dict
    save_cameras(cameras)
    return cameras, new_id


def remove_camera(cameras: dict[int, dict], cam_id: int) -> dict[int, dict]:
    """دوربین را حذف و فایل را ذخیره می‌کند."""
    if cam_id in cameras:
        del cameras[cam_id]
        save_cameras(cameras)
    return cameras


def update_camera(cameras: dict[int, dict], cam_id: int,
                  **fields) -> dict[int, dict]:
    """
    فیلدهای مشخص‌شده را برای یک دوربین به‌روزرسانی می‌کند.
    اگر فیلدی در _DEFAULTS نباشد، اضافه می‌شود (برای توسعه‌ی آتی).
    """
    if cam_id in cameras:
        for key, value in fields.items():
            cameras[cam_id][key] = value

        # اعتبارسنجی ROI (اگر در این update بود یا از قبل وجود داشت)
        roi = cameras[cam_id].get("roi_polygon", [])
        valid, err = validate_roi_polygon(roi)
        if not valid:
            logger.warning(f"[update_camera cam_id={cam_id}] roi_polygon نامعتبر — {err}. ROI پاک شد.")
            cameras[cam_id]["roi_polygon"]    = []
            cameras[cam_id]["intrusion_enabled"] = False

        save_cameras(cameras)
    return cameras


# ─── Helpers ──────────────────────────────────────────────────────────────────

def get_name(cameras: dict[int, dict], cam_id: int, lang: str) -> str:
    """نام دوربین را به زبان درخواستی برمی‌گرداند."""
    cam = cameras.get(cam_id, {})
    return cam.get(f"name_{lang}", cam.get("name_fa", f"Camera {cam_id}"))


def suggest_gpio(cameras: dict[int, dict]) -> int:
    """اولین پین BCM آزاد را پیشنهاد می‌دهد (برای افزودن دوربین جدید)."""
    used = set()
    for cam in cameras.values():
        # پین از خروجی‌ها
        for out in cam.get("outputs", []):
            pin = out.get("gpio_pin", 0)
            if pin != 0:
                used.add(pin)
        # پین اصلی (legacy)
        main_pin = cam.get("light_gpio_pin", 0)
        if main_pin != 0:
            used.add(main_pin)
    for pin in _GPIO_POOL:
        if pin not in used:
            return pin
    return 0


def active_cameras(cameras: dict[int, dict]) -> dict[int, dict]:
    """فقط دوربین‌های فعال را برمی‌گرداند."""
    return {k: v for k, v in cameras.items() if v.get("enabled", True)}


def get_detection_types(cameras: dict[int, dict], cam_id: int) -> list:
    """نوع‌های تشخیص یک دوربین را به‌صورت لیست برمی‌گرداند (حتی اگر رشته باشد)."""
    cfg = cameras.get(cam_id, {})
    det = cfg.get("detection_type", "person")
    if isinstance(det, str):
        return [det]
    return det[:]  # کپی


def set_detection_types(cameras: dict[int, dict], cam_id: int, types: list) -> dict:
    """نوع‌های تشخیص را به‌روزرسانی می‌کند (ذخیره‌سازی خودکار)."""
    if cam_id in cameras:
        cameras[cam_id]["detection_type"] = types
        save_cameras(cameras)
    return cameras


# ─── توابع کمکی برای ویژگی‌های جدید ──────────────────────────────────────────

def has_intrusion(cameras: dict[int, dict], cam_id: int) -> bool:
    """آیا دوربین دارای منطقه‌ی نفوذ فعال است؟"""
    cfg = cameras.get(cam_id, {})
    return cfg.get("intrusion_enabled", False) and bool(cfg.get("roi_polygon", []))


def has_people_count(cameras: dict[int, dict], cam_id: int) -> bool:
    """آیا شمارش افراد برای این دوربین فعال است؟"""
    return cameras.get(cam_id, {}).get("people_count_enabled", False)


def has_fire_detection(cameras: dict[int, dict], cam_id: int) -> bool:
    """آیا تشخیص آتش برای این دوربین فعال است (بر اساس detection_type)؟"""
    types = get_detection_types(cameras, cam_id)
    return "fire" in types