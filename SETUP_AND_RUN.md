# راهنمای نصب و اجرا

## ۱. پیش‌نیازها

- Python 3.11 یا جدیدتر
- دوربین، DVR یا NVR قابل دسترس از شبکه
- Windows 10/11 برای توسعه؛ Raspberry Pi OS 64-bit برای اجرا در دستگاه
- برای GPIO: Raspberry Pi و پین‌های BCM

روی Raspberry Pi متغیرهای محیطی و اطلاعات ورود را در محیط اجرا تنظیم کنید؛ فایل‌های تنظیمات نباید وارد Git شوند.

## ۲. ساخت محیط مجازی

### Windows

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / Raspberry Pi

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

روی Raspberry Pi:

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv libopencv-dev
pip install RPi.GPIO
```

## ۳. ساخت فایل‌های تنظیمات

```bash
cp cameras.example.json cameras.json
cp network_settings.example.json network_settings.json
```

فایل‌های واقعی را فقط روی دستگاه نگه دارید.

`cameras.example.json` یک قالب است. دوربین‌ها را با کلیدهای عددی، مانند `"1"`، اضافه کنید:

```json
{
  "1": {
    "name_fa": "ورودی",
    "name_en": "Entrance",
    "channel": 1,
    "enabled": true,
    "detection_type": ["yolo"],
    "confidence_threshold": 0.55,
    "yolo_model": "yolov8n.pt",
    "yolo_classes": [0, 2],
    "yolo_device": "cpu",
    "roi_polygon": [],
    "intrusion_enabled": false,
    "people_count_enabled": false,
    "outputs": []
  }
}
```

## ۴. تنظیم شبکه

برنامه را یک‌بار اجرا کنید، سپس:

1. روی **⚙ شبکه** کلیک کنید.
2. IP DVR/NVR را وارد کنید.
3. پورت را روی مقدار معمول، معمولاً `554`، تنظیم کنید.
4. نام کاربری و رمز را وارد کنید.
5. برند دوربین یا قالب سفارشی RTSP را انتخاب کنید.
6. مسیر را ذخیره کنید.

فایل `network_settings.example.json` نمونهٔ بدون رمز است. یک نمونهٔ قابل استفاده:

```json
{
  "host": "192.168.1.10",
  "port": 554,
  "username": "",
  "password_enc": "",
  "rtsp_template": "Hikvision",
  "rtsp_path": "/Streaming/Channels/{channel}01",
  "telegram_token": "",
  "telegram_chat_id": ""
}
```

رمزها را فقط از رابط یا متغیرهای محیطی امن وارد کنید؛ نمونهٔ مخزن نباید شامل IP، حساب یا رمز واقعی باشد.

## ۵. تست RTSP

```bash
python test_rtsp.py
```

اگر اتصال موفق بود، ابتدا فریم دریافت شده را بررسی کنید و سپس تصویر را حذف کنید اگر اطلاعات خصوصی دارد.

خطاهای رایج:

| خطا | اقدام |
|---|---|
| `401 Unauthorized` | نام کاربری یا رمز را بررسی کنید |
| `Connection refused` | IP، پورت و فایروال را بررسی کنید |
| `DESCRIBE failed` | قالب RTSP یا channel را تغییر دهید |
| بدون فریم | codec، شبکه یا مسیر RTSP را بررسی کنید |

## ۶. اجرای رابط اصلی

```bash
python main.py
```

روی ویندوز، GPIO فقط حالت شبیه‌سازی دارد اگر ماژول Raspberry Pi GPIO موجود نباشد.

## ۷. اجرای داشبورد وب

```bash
export CCTV_DASHBOARD_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python web/dashboard.py
```

باز کنید:

```text
http://127.0.0.1:8080
```

در صفحهٔ ورود همان توکن را وارد کنید. برای دسترسی شبکه‌ای، داشبورد را با HTTPS reverse proxy پشت فایروال اجرا کنید.

روی Windows PowerShell توکن را می‌توانید با این دستور تنظیم کنید:

```powershell
$env:CCTV_DASHBOARD_TOKEN = [Convert]::ToBase64String((1..32 | ForEach-Object { Get-Random -Max 256 }))
python web/dashboard.py
```

## ۸. فعال‌سازی YOLO

مدل را در ریشهٔ پروژه قرار دهید یا مسیر مشخص کنید:

```json
"detection_type": ["yolo"],
"yolo_model": "yolov8n.pt",
"yolo_classes": [0, 2],
"yolo_device": "cpu"
```

برای GPU روی رزبری‌پای یا سیستم بدون پکیج سازگار، از `cpu` استفاده کنید.

## ۹. فعال‌سازی آتش/دود

```json
"detection_type": ["fire"],
"fire_detection_mode": "yolo",
"fire_yolo_model": "models/fire.pt"
```

اگر فایل مدل موجود نباشد، کد باید به تشخیص سنتی fallback کند؛ برای تشخیص قابل اعتماد دادهٔ آموزشی خود را آماده و اعتبارسنجی کنید.

## ۱۰. فعال‌سازی پلاک‌خوانی

```bash
pip install easyocr
```

```json
"lpr_enabled": true,
"lpr_backend": "easyocr",
"authorized_plates": []
```

پلاک‌ها و تصاویر واقعی را در گیت commit نکنید.

## ۱۱. اجرای تست‌ها

```bash
pytest
```

فایل `pytest.ini` پوشهٔ رسمی تست‌ها را روی `tests/` محدود می‌کند.

## ۱۲. انتشار روی GitHub

پیش از push، این فایل‌ها را پاک کنید یا ignore کنید:

- `cameras.json`
- `cameras.json.bak`
- `network_settings.json`
- `app_settings.json`
- `logs/`
- `clips/`
- `.venv/`
- `.pytest_cache/`
- `__pycache__/`
- `fire_smoke_training/cameras_for_negatives.json`
- فایل‌های تصویری و ویدئویی واقعی
