"""
train_fire_smoke.py
─────────────────────
اسکریپت fine-tune مدل YOLOv8 برای تشخیص آتش/دود، تنظیم‌شده برای:
  GPU: RTX 4050 (6GB VRAM) — همان چیزی که در پلتفرم CCTV استفاده می‌کنید
  هدف: مدلی که بعداً در fire_detector.py (fire_detection_mode="yolo") جایگزین می‌شود

چرا این تنظیمات:
  - model پیش‌فرض yolov8n.pt (nano): برای real-time چند-دوربینه با VRAM محدود
    مهم است سبک بماند — یادتان باشد مدل COCO اصلی هم هم‌زمان روی همین GPU
    است (طبق معماری فعلی پلتفرم که هردو مدل را cache می‌کند). اگر بعد از
    تست دقت کافی نبود، yolov8s.pt را امتحان کنید (دقت بالاتر، حجم VRAM بیشتر).
  - batch=-1 (auto-batch): ultralytics خودش بر اساس VRAM آزاد بزرگ‌ترین
    batch size ایمن را انتخاب می‌کند — روی 6GB معمولاً چیزی بین 16 تا 32
    برای yolov8n در imgsz=640 انتخاب می‌شود. اگر out-of-memory گرفتید،
    دستی با --batch 8 امتحان کنید.
  - amp=True (mixed precision/FP16): تقریباً نصف VRAM و افزایش سرعت،
    افت دقت ناچیز — دقیقاً همان توصیه‌ای که برای inference هم در
    یادداشت‌های قبلی معماری دادیم، این‌جا برای آموزش هم صدق می‌کند.
  - patience=20: اگر ۲۰ epoch پشت‌سرهم بهبودی در val loss نبود، زودتر
    متوقف می‌شود — روی یک GPU خانگی صرفه‌جویی در زمان مهم است.
  - cache="disk" (پیش‌فرض امن‌تر، خصوصاً روی ویندوز): کش کردن روی دیسک
    سرعت خوبی می‌دهد بدون ریسک RAM. اگر RAM سیستم زیاد بود (۳۲GB+)
    می‌توانید با --cache ram امتحان کنید (سریع‌تر) ولی روی ویندوز یک خطر
    واقعی دارد: وقتی ultralytics در میانه‌ی آموزش دیتالودر را از نو
    می‌سازد (مثلاً موقع «Closing dataloader mosaic»، معمولاً epoch =
    epochs-10)، پایتون روی ویندوز باید کل دیتاست کش‌شده در RAM را برای
    worker جدید pickle کند (multiprocessing با روش spawn) — این می‌تواند
    MemoryError بدهد حتی وقتی RAM آزاد به‌نظر کافی می‌رسیده. اگر این خطا
    را دیدید، یا cache="disk"/False بگذارید یا workers=0.

استفاده:
    python train_fire_smoke.py --data D:\\datasets\\dfire_yolo\\dfire.yaml
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="مسیر فایل dfire.yaml")
    ap.add_argument("--model", default="yolov8n.pt",
                     help="مدل پایه (yolov8n.pt سریع‌تر / yolov8s.pt دقیق‌تر)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", default=-1,
                     help="-1 برای auto-batch بر اساس VRAM آزاد، یا عدد دستی مثل 16")
    ap.add_argument("--workers", type=int, default=4,
                     help="روی ویندوز مقدار پایین‌تر (4) از بروز خطای multiprocessing جلوگیری می‌کند")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--device", default="0", help="'0' برای اولین GPU (RTX 4050)، 'cpu' برای تست بدون GPU")
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--name", default="fire_smoke")
    ap.add_argument("--cache", default="disk", choices=["ram", "disk", "False"],
                     help="'disk' پیش‌فرض امن (خصوصاً ویندوز)؛ 'ram' سریع‌تر ولی ریسک MemoryError دارد؛ 'False' کندترین ولی مطمئن‌ترین")
    args = ap.parse_args()

    batch = int(args.batch) if str(args.batch).lstrip("-").isdigit() else args.batch
    cache = False if args.cache == "False" else args.cache

    model = YOLO(args.model)  # وزن‌های از‌پیش‌آموزش‌دیده‌ی COCO — transfer learning

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        workers=args.workers,
        patience=args.patience,
        device=args.device,
        project=args.project,
        name=args.name,
        amp=True,           # FP16 mixed precision — حیاتی برای 6GB VRAM
        cache=cache,
        # augmentation های پیش‌فرض ultralytics (mosaic, hsv jitter, flip) را
        # نگه می‌داریم چون دقیقاً برای صحنه‌های بیرونی متنوع (نور/زاویه‌ی مختلف) مفیدند
        val=True,
        plots=True,          # نمودار loss/precision/recall/mAP در پایان ذخیره می‌شود — حتماً نگاه کنید
    )

    print("\n✅ آموزش تمام شد.")
    print(f"   بهترین وزن: {args.project}/{args.name}/weights/best.pt")
    print("   مرحله‌ی بعد: python evaluate_on_custom_scene.py --weights <best.pt> --image <عکس بشکه>")


if __name__ == "__main__":
    main()
