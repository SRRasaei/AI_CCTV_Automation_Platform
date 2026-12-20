# راهنمای آموزش مدل YOLO برای تشخیص آتش و دود
### (جایگزین heuristic فعلی در AI_CCTV_Automation_Platform)

این پکیج شما را از «دیتاست خام» تا «فایل `fire.pt` آماده‌ی استفاده در پلتفرم» می‌برد.
همه‌چیز روی سیستم خودتان (Windows 11 / RTX 4050) اجرا می‌شود — نه این‌جا،
چون دیتاست چند گیگابایتی است و باید از لینک‌های OneDrive/Kaggle دانلود شود.

---

## چرا این دیتاست؟

**D-Fire** (توسط گروه تحقیقاتی GAIA / دانشگاه UFMG) را برایتان انتخاب کردم، نه هر دیتاست دیگری، به این دلیل مشخص:

| ویژگی | چرا مهم است برای مشکل شما |
|---|---|
| ۲۱٬۰۰۰+ تصویر، فرمت YOLO آماده | نیازی به تبدیل annotation نیست |
| ۹٬۸۳۸ تصویر «None» (بدون آتش/دود) شامل اشیاء هم‌رنگ آتش (نور غروب، چراغ قرمز و…) | **دقیقاً** مشکل شما — بشکه‌ی نارنجی — را به‌عنوان negative sample پوشش می‌دهد |
| بنچمارک رسمی روی YOLOv8n/s (mAP@50 ≈ 0.62–0.65 با YOLOv8n خام) | می‌دانیم از چه baseline شروع می‌کنیم |
| همان گروه یک روش ترکیبی YOLO+temporal (AVT/TPT) هم منتشر کرده‌اند | می‌توانیم بعداً tracker خودمان (`_BlobTracker` که در `fire_detector.py` ساختیم) را با این مدل واقعی هم ترکیب کنیم، به‌جای رنگ خام |

منابع رسمی:
- دیتاست: https://github.com/gaia-solutions-on-demand/DFireDataset (لینک‌های دانلود در README همان‌جا — OneDrive و یک نسخه‌ی آماده روی Kaggle)
- نسخه‌ی ترکیبی YOLO+temporal همان تیم (مرجع الهام‌بخش، نه اجباری): https://github.com/pedbrgs/Fire-Detection

⚠️ **نکته‌ی مهم درباره‌ی ترتیب کلاس‌ها:** طبق چند منبع، در لیبل‌های D-Fire کلاس `0 = smoke` و `1 = fire` است (برعکسِ چیزی که در `fire_detector.py` فرض کرده بودیم: `0=fire, 1=smoke`). **این را کورکورانه باور نکنید** — مرحله‌ی ۲ (`verify_dataset.py`) دقیقاً برای این است که با چشم خودتان چند نمونه را ببینید و ترتیب واقعی را تایید کنید، قبل از این‌که ساعت‌ها وقت آموزش را با لیبل اشتباه هدر بدهید.

---

## مرحله ۱: دانلود دیتاست

### روش خودکار (پیشنهادی) — `download_dfire.py`

```bash
pip install kaggle
kaggle auth login          # یک‌بار، تب مرورگر برای لاگین باز می‌شود
```
یک‌بار هم در صفحه‌ی خود دیتاست وارد شوید و قوانین را بپذیرید (وگرنه ۴۰۳ می‌گیرید حتی با لاگین درست):
https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo → دکمه‌ی «I Understand and Accept»

سپس:
```bash
python download_dfire.py --out D:\datasets\dfire_raw
```

⚠️ نکته: کتابخانه‌ی `kaggle` اخیراً روش احراز هویتش را عوض کرده (دیگر فایل کلاسیک `kaggle.json` نیست، OAuth است). جزئیات کامل و troubleshooting داخل خود فایل `download_dfire.py`.

### روش دستی (جایگزین)

1. به https://github.com/gaia-solutions-on-demand/DFireDataset بروید
2. لینک «D-Fire dataset (only images and labels)» یا نسخه‌ی «Kaggle version ready to use» را دانلود کنید (نسخه‌ی Kaggle معمولاً از قبل train/val/test split شده و ساده‌تر است)
3. در پوشه‌ای مثل `D:\datasets\dfire_raw` استخراج کنید

ساختار مورد انتظار بعد از استخراج معمولاً چیزی شبیه این است (ممکن است کمی فرق کند، `prepare_dfire.py` هر دو حالت رایج را پشتیبانی می‌کند):
```
dfire_raw/
├── train/
│   ├── images/   *.jpg
│   └── labels/   *.txt   (فرمت YOLO: class x_center y_center w h، نرمال‌شده ۰ تا ۱)
├── val/  (یا test/)
│   ├── images/
│   └── labels/
```

---

## مرحله ۲: تایید ترتیب کلاس‌ها (اجباری، قبل از آموزش)

```bash
cd fire_smoke_training
pip install ultralytics opencv-python matplotlib pyyaml
python verify_dataset.py --dataset D:\datasets\dfire_raw --split train --n 12
```

این اسکریپت ۱۲ تصویر تصادفی را با باکس‌های رنگی و شماره‌ی کلاس نمایش می‌دهد، ذخیره می‌کند در `verify_output/`.
نگاه کنید: باکس‌های دور **شعله** با کدام عدد (۰ یا ۱) نمایش داده می‌شوند؟ همان عدد = fire.
این عدد را در `dfire.yaml` (مرحله‌ی بعد) درست وارد کنید.

---

## مرحله ۳: آماده‌سازی ساختار نهایی + افزودن hard-negative های خودتان

```bash
python prepare_dfire.py --src D:\datasets\dfire_raw --dst D:\datasets\dfire_yolo
```

این اسکریپت دیتاست را به ساختار استاندارد Ultralytics (`train/images`, `train/labels`, `val/images`, `val/labels`) می‌برد.

**قدم مهم و خیلی مؤثر:** چند ده فریم از هرکدام از ۸ دوربینی که false-positive می‌دهند بگیرید (بدون آتش واقعی در صحنه)، به‌عنوان **hard negative** به دیتاست train اضافه کنید — یعنی تصویر در `train/images` باشد ولی فایل `.txt` لیبل آن **خالی** باشد (یعنی «هیچ آتش/دودی این‌جا نیست»). این دقیقاً همان تکنیکی است که مستندات YOLOv5/v8 هم برای کاهش false-positive توصیه می‌کنند (۰ تا ۱۰٪ تصاویر پس‌زمینه‌ی بدون شیء).

برای ۸ دوربین همزمان، از `collect_hard_negatives_multi.py` استفاده کنید (برای یک دوربین تکی، `collect_hard_negatives.py` کافی است). **جزئیات کامل — از جمله چرا باید در ۴ بازه‌ی زمانی مختلف (صبح/ظهر/غروب/شب-IR) اجرا شود و چرا یک دیتاست مشترک برای هر ۸ دوربین کافی است — در بخش «ساختار نهایی دیتاست» پایین‌تر توضیح داده شده.**

---

## مرحله ۴: آموزش

```bash
python train_fire_smoke.py --data D:\datasets\dfire_yolo\dfire.yaml --model yolov8n.pt --epochs 100 --batch 16 --imgsz 640
```

تنظیمات پیش‌فرض این اسکریپت مخصوص RTX 4050 (6GB VRAM) تیون شده — جزئیات و دلیل هر پارامتر در کامنت‌های خود فایل `train_fire_smoke.py` توضیح داده شده.

مدت‌زمان تقریبی: با ۲۱K تصویر، batch=16، روی RTX 4050 هر epoch حدود ۳ تا ۶ دقیقه طول می‌کشد → ۱۰۰ epoch حدود ۵ تا ۱۰ ساعت (می‌توانید شب اجرا کنید؛ `patience=20` باعث می‌شود اگر بهبود متوقف شد، زودتر تمام شود).

---

## مرحله ۵: ارزیابی و یکپارچه‌سازی

بعد از آموزش، بهترین وزن در `runs/detect/train/weights/best.pt` قرار می‌گیرد.

```bash
python evaluate_on_custom_scene.py --weights runs/detect/train/weights/best.pt --image path/to/barrel_screenshot.jpg
```
این‌جا می‌توانید دقیقاً همان اسکرین‌شات بشکه را تست کنید و ببینید مدل جدید چه می‌گوید.

سپس طبق `integrate_with_platform.md`:
1. `best.pt` را کپی کنید به پوشه‌ی مدل‌های پلتفرم (مثلاً `models/fire.pt`)
2. در `cameras.json` برای دوربین موردنظر: `"fire_detection_mode": "yolo"`, `"fire_yolo_model": "models/fire.pt"`, `"yolo_device": "cuda"`
3. چون در گام ۱ زیرساخت cache/lock مشترک را ساختیم، این مدل خودکار با مدل COCO روی همان GPU هماهنگ کار می‌کند، بدون بارگذاری تکراری

---

## ساختار نهایی دیتاست — این را حتماً بخوانید قبل از شروع

دیتاست train شما از **دو منبع ترکیب‌شده** تشکیل می‌شود، نه یکی:

```
train/images/
├── 2500فایل D-Fire (fire_xxx.jpg, smoke_xxx.jpg, none_xxx.jpg)   ← آتش/دود واقعی، لیبل‌دار
├── cam1_morning_0000.jpg ... cam1_night_0039.jpg                  ← از دوربین ۱ شما، لیبل خالی
├── cam2_morning_0000.jpg ... cam2_night_0039.jpg                  ← از دوربین ۲ شما، لیبل خالی
...
└── cam8_morning_0000.jpg ... cam8_night_0039.jpg                  ← از دوربین ۸ شما، لیبل خالی

train/labels/  → همان اسم‌ها با .txt (لیبل خالی برای فریم‌های hard-negative)
```

مدل از تصاویر D-Fire یاد می‌گیرد «آتش/دود چه شکلی است»، و از فریم‌های
۸-دوربینی شما یاد می‌گیرد «این اشیاء خاص محیط تو (بشکه، نور، سایه، چراغ
ماشین، بازتاب شیشه...) با اینکه شاید هم‌رنگ به نظر برسند، آتش نیستند».

### چک‌لیست عملی برای جمع‌آوری hard-negative از ۸ دوربین

1. یک فایل `cameras_for_negatives.json` بسازید با آدرس RTSP هر ۸ دوربین (نمونه در `collect_hard_negatives_multi.py`)
2. این دستور را **۴ بار در ساعات مختلف روز** اجرا کنید (نه یک‌بار):

```bash
# صبح
python collect_hard_negatives_multi.py --config cameras_for_negatives.json \
    --out D:\datasets\dfire_yolo\train\images --count-per-camera 40 --time-tag morning

# ظهر
python collect_hard_negatives_multi.py --config cameras_for_negatives.json \
    --out D:\datasets\dfire_yolo\train\images --count-per-camera 40 --time-tag noon

# غروب
python collect_hard_negatives_multi.py --config cameras_for_negatives.json \
    --out D:\datasets\dfire_yolo\train\images --count-per-camera 40 --time-tag evening

# شب (با IR روشن — همان چیزی که دوربین‌ها واقعاً شب نشان می‌دهند)
python collect_hard_negatives_multi.py --config cameras_for_negatives.json \
    --out D:\datasets\dfire_yolo\train\images --count-per-camera 40 --time-tag night
```

نتیجه: ۸ دوربین × ۴ بازه‌ی زمانی × ۴۰ فریم = ۱٬۲۸۰ فریم hard-negative با پوشش کامل شبانه‌روزی، همه در یک دیتاست مشترک. این عدد کنار ۲۱K تصویر D-Fire یک نسبت منطقی negative/positive برای این کاربرد است (حدود ۵-۶٪ — در بازه‌ی توصیه‌شده‌ی ۰ تا ۱۰٪ که مستندات YOLO پیشنهاد می‌دهد).

**چرا یک مدل مشترک برای هر ۸ دوربین کافی است، نه ۸ مدل جدا:** یک مدل که روی تنوع بیشتری (۸ صحنه‌ی متفاوت، هر دو حالت روز/IR شب) آموزش دیده، **کلی‌تر و مقاوم‌تر** از ۸ مدل جدا می‌شود — هرکدام از آن ۸ مدل فقط صحنه‌ی خودش را می‌دید و در برابر شرایط جدید (مثلاً نور متفاوت یک روز ابری) شکننده‌تر بود. تنها حالتی که مدل جدا لازم است این است که یک دوربین از نظر نوع سنسور کاملاً متفاوت باشد (مثلاً یک دوربین حرارتی/thermal واقعی، نه IR معمولی) — که فرض نمی‌کنم مورد شما باشد مگر خلافش را بگویید.

---



حتی مدل آموزش‌دیده هم ۱۰۰٪ نمی‌شود. اگر بعد از این مرحله هنوز false-positive باقی ماند (بعید ولی ممکن)، قدم بعدی ترکیب مدل با `_BlobTracker` که در `fire_detector.py` ساختیم است — دقیقاً روش AVT که گروه D-Fire هم پیشنهاد داده: مدل YOLO ناحیه را candidate می‌کند، tracker تایید زمانی می‌کند. آن نسخه را جداگانه و بعد از این‌که مدل پایه را در دست داشتید طراحی می‌کنیم.
