# AI CCTV Automation Platform

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Kivy](https://img.shields.io/badge/Kivy-2.3+-brightgreen)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688)
![License](https://img.shields.io/badge/License-MIT-yellow)

یک نرم‌افزار ماژولار و دو زبانه (فارسی/انگلیسی) برای مدیریت چند دوربین CCTV. این پروژه تشخیص انسان، خودرو، آتش و دود، پلاک‌خوانی ایرانی، مناطق نفوذ، شمارش افراد، کنترل GPIO و مشاهدهٔ رویدادها را در یک رابط دسکتاپ و داشبورد وب فراهم می‌کند.

**توسعه روی Windows؛ اجرا و استفادهٔ اصلی روی Raspberry Pi 64-bit**

## قابلیت‌ها

- چند دوربین RTSP با reconnect خودکار و backoff
- تشخیص HOG/CLAHE، MOG2، YOLO و مدل آتش/دود
- شناسه‌گذاری و شمارش افراد، منطقهٔ نفوذ ROI و قوانین چند خروجی GPIO
- پلاک‌خوانی ایرانی با EasyOCR، PaddleOCR، Tesseract یا YOLO crop
- SQLite برای تاریخچهٔ رویدادها، کلیپ‌های AVI و اعلان تلگرام
- داشبورد FastAPI با REST و WebSocket
- رابط Kivy فارسی/انگلیسی و انتشار رشته‌ای بازنویسی‌شدهٔ نسخهٔ نهایی

## ساختار پروژه

```text
AI_CCTV_Automation_Platform/
├── main.py                    # نقطه ورود Kivy
├── config.py
├── app_settings.py
├── camera_store.py
├── network_config.py
├── crypto_utils.py
├── test_rtsp.py
├── requirements.txt
├── pytest.ini
├── cameras.example.json       # قالب بدون اطلاعات واقعی
├── network_settings.example.json
├── camera/                    # جریان RTSP، pipeline و رندر
├── detection/                 # تشخیص انسان، خودرو، YOLO، آتش و پلاک
├── lighting/                  # schedule و کنترل GPIO
├── events/                    # bus، SQLite، Telegram و کلیپ
├── tracking/                  # شمارش افراد
├── ui/                        # ویرایشگر ROI
├── utils/                     # متن فارسی و راست‌چین
├── web/dashboard.py
├── models/                    # مدل‌های اختیاری
├── tests/                     # تست‌های رسمی
└── fire_smoke_training/       # ابزارهای آموزش آتش/دود
```

پوشه‌ها و فایل‌های زیر نباید در مخزن قرار گیرند:

- `cameras.json` و `cameras.json.bak`
- `network_settings.json`
- `app_settings.json`
- فایل‌های `logs/`، `clips/` و پایگاه دادهٔ SQLite
- کش‌های `__pycache__/`، `.pytest_cache/` و `.venv/`
- خروجی‌های آموزش، عکس‌های RTSP و فایل‌های IDE
- اطلاعات ورود دوربین‌ها، توکن تلگرام و کلیدهای رمزنگاری

## پیش‌نیازها

- Python 3.11 یا جدیدتر
- دوربین/DVR/NVR قابل دسترس با RTSP
- برای GPIO: Raspberry Pi OS 64-bit و پایگاه رزبری‌پای
- برای توسعهٔ Windows: ویندوز ۱۰/۱۱

## نصب

### Windows

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

روی ویندوز می‌توانید برای اجرای ساده:

```powershell
python main.py
```

### Raspberry Pi OS

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv libopencv-dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install RPi.GPIO
```

برای بسته‌های Kivy روی Raspberry Pi در صورت شکست `pip install -r requirements.txt`, ابتدا پکیج‌های موردنیاز سیستم را نصب کنید و سپس دوباره نصب را انجام دهید.

## تنظیم اولیه

فایل‌های نمونه را کپی کنید و اطلاعات خود را وارد کنید:

```bash
cp cameras.example.json cameras.json
cp network_settings.example.json network_settings.json
```

سپس برنامه را اجرا کنید و از **⚙ → شبکه** برای وارد کردن آدرس DVR، پورت، نام کاربری و رمز عبور استفاده کنید. این تنظیمات پس از ذخیره در `network_settings.json` نگهداری می‌شوند؛ رمز رمزنگاری شده است، اما کلید Fernet و این فایل باید محرمانه بمانند.

نمونهٔ فایل شبکه:

```json
{
  "host": "192.168.1.10",
  "port": 554,
  "username": "admin",
  "password": "",
  "password_enc": "",
  "rtsp_template": "Hikvision",
  "rtsp_path": "/Streaming/Channels/{channel}01",
  "telegram_token": "",
  "telegram_chat_id": ""
}
```

برای دوربین‌ها، `cameras.example.json` را به عنوان قالب استفاده کنید. برای فعال‌سازی تشخیص پیش‌فرض باید مدل‌های موردنیاز قابل‌دسترسی باشند:

- `yolov8n.pt`: تنظیم `yolo_model`
- `models/fire.pt`: فقط در صورت فعال‌بودن تشخیص آتش YOLO
- `lpr_iran.pt`: فقط برای backend `yolo_lpr`

مدل‌ها باید از مخازن یا آموزش‌های معتبر تهیه شوند؛ فایل باینری `*.pt` را بدون provenance و checksum به پروژه اضافه نکنید.

## تست اتصال RTSP

قبل از اجرای کامل رابط گرافیکی، اتصال را بررسی کنید:

```bash
python test_rtsp.py
```

برای استفادهٔ مستقیم از فایل، تنظیمات را در بخش UI وارد کنید یا از خروجی URL سازندهٔ پروژه استفاده کنید. دستورهای فعلی test script را پیش از ارسال اطلاعات واقعی بررسی کنید.

نمونهٔ باز کردن یک فریم:

```bash
python test_rtsp.py
```

در صورت موفقیت، فریمی دریافت می‌شود و خطاهای `401 Unauthorized`، مسیر اشتباه یا ارتباط شبکه قابل تشخیص هستند.

## اجرای برنامه

```bash
python main.py
```

روی اولین اجرا:

1. **⚙ → شبکه** را باز کنید.
2. اطلاعات DVR را وارد کنید.
3. برند و قالب RTSP را انتخاب کنید.
4. دوربین‌ها را فعال کنید یا از `cameras.json` استفاده کنید.
5. خروجی‌های GPIO و برنامهٔ زمان‌بندی را پیکربندی کنید.

## تشخیص و تنظیم دوربین

فیلدهای مهم هر دوربین در `cameras.json`:

```json
{
  "1": {
    "name_fa": "ورودی اصلی",
    "name_en": "Main Entrance",
    "channel": 1,
    "enabled": true,
    "detection_type": ["yolo", "fire"],
    "confidence_threshold": 0.55,
    "min_detection_area": 3000,
    "yolo_model": "yolov8n.pt",
    "yolo_classes": [0, 2],
    "yolo_device": "cpu",
    "fire_detection_mode": "traditional",
    "fire_yolo_model": "models/fire.pt",
    "roi_polygon": [],
    "intrusion_enabled": false,
    "people_count_enabled": false,
    "people_count_line_y": 240,
    "outputs": []
  }
}
```

کلاس‌های YOLO به‌صورت کدهای COCO هستند:

- `0`: person
- `2`: car
- `7`: truck

## حالت‌های تشخیص

| حالت | الگوریتم | GPU ضروری |
|---|---|---|
| `person` | HOG + CLAHE | خیر |
| `vehicle` | MOG2 | خیر |
| `yolo` | Ultralytics YOLO | اختیاری |
| `fire` | HSV/motion یا YOLO | اختیاری |

دوربین می‌تواند چند حالت را با آرایه اجرا کند:

```json
"detection_type": ["person", "vehicle", "yolo", "fire"]
```

## پلاک‌خوانی ایرانی

برای هر دوربین فعال کنید:

```json
"lpr_enabled": true,
"lpr_backend": "easyocr",
"lpr_yolo_model": "lpr_iran.pt",
"authorized_plates": ["12ب345 ایران 11"]
```

Backendهای موجود:

- `easyocr`: پیشنهادشده برای متن فارسی
- `paddle`: گزینهٔ جایگزین
- `tesseract`: fallback اصلی برای نمونه‌های ساده
- `yolo_lpr`: crop سریع‌تر با YOLO و OCR ثانویه

مدل و دادهٔ پلاک‌ها نباید شامل تصاویر واقعی یا اطلاعات مالک باشد مگر با مجوز مناسب.

## GPIO و منطقهٔ نفوذ

نمونهٔ چند خروجی برای دوربین:

```json
"outputs": [
  {
    "label": "Lighting",
    "event": "PERSON_DETECTED",
    "gpio_pin": 17,
    "duration": 120,
    "schedule": true
  },
  {
    "label": "Buzzer",
    "event": "INTRUSION",
    "gpio_pin": 27,
    "duration": 5,
    "schedule": false
  }
]
```

- `schedule: true` فقط در ساعات روشنایی یا شب سیستم فعال می‌شود.
- `schedule: false` در تمام ساعات فعال است.
- ROI باید حداقل ۳ نقطه داشته باشد و مختصات آن داخل بازهٔ دوربین باشد.

## پایگاه داده و کلیپ‌ها

- پایگاه داده: `logs/events.db`
- تصاویر/ویدئو کلیپ: `clips/`
- لاگ: `logs/app.log`
- نگهداری خودکار رویدادهای قدیمی و محدودیت تعداد کلیپ در کد پیاده‌سازی شده است.

پوشه‌های بالا را نباید در گیت commit کنید.

## داشبورد وب

ابتدا وابستگی‌ها را نصب کنید:

```bash
pip install fastapi uvicorn websockets
export CCTV_DASHBOARD_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python web/dashboard.py
```

آدرس پیشنهادی پیش‌فرض روی `127.0.0.1:8080` است. برای دسترسی از موبایل یا شبکهٔ دیگر، فقط پشت HTTPS reverse proxy اجرا کنید و listener را با firewall محدود کنید.

توکن را در متغیر محیطی نگه دارید؛ آن را در README، URL یا فایل کد قرار ندهید.

## اجرای تست‌ها

```bash
python -m pip install pytest
pytest
```

پیکربندی رسمی تست‌ها در `pytest.ini` قرار دارد؛ تست‌های داخل `tests/` اجرا می‌شوند و دو نام تکراری فایل RTSP از مجموعهٔ تست حذف می‌شوند.

نتایج فعلی نسخهٔ بررسی‌شده: `78 passed`.

## مشکلات رایج

| مشکل | راه‌حل |
|---|---|
| `401 Unauthorized` | نام کاربری، رمز و برند RTSP را بررسی کنید |
| `Connection refused` | IP/پورت DVR و اتصال شبکه را بررسی کنید |
| `method DESCRIBE failed` | قالب RTSP دوربین را اصلاح کنید |
| مدل YOLO بارگذاری نمی‌شود | وجود فایل مدل و نصب `ultralytics` را بررسی کنید |
| دوربین روی صفحه ظاهر نمی‌شود | ابتدا `python test_rtsp.py` را اجرا کنید |
| GPU یافت نمی‌شود | `yolo_device` را به `cpu` تغییر دهید |

## امنیت انتشار عمومی

قبل از push:

1. فایل‌های تنظیمات و پایگاه داده را حذف کنید.
2. کلیدهای Fernet، توکن تلگرام و رمزهای دوربین را rotate کنید.
3. اطلاعات RTSP موجود در آرشیو و فایل‌های آموزش را حذف کنید.
4. فایل‌های مدل را با provenance و checksum منتشر کنید یا از Git LFS استفاده کنید.
5. تصویرها، ویدئوها و فریم‌های واقعی را حذف کنید.
6. خروجی‌های آموزشی و کش‌های IDE را حذف کنید.

## مجوز

پروژه تحت مجوز MIT منتشر می‌شود؛ متن مجوز در [LICENSE](LICENSE) قرار دارد.

## نویسنده

**Reza Rasaei**

GitHub: [@SRRasaei](https://github.com/SRRasaei)
