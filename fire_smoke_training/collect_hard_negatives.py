"""
collect_hard_negatives.py
──────────────────────────
از دوربینی که false-positive می‌دهد (مثل صحنه‌ی بشکه) چند ده فریم می‌گیرد،
مستقیم در پوشه‌ی train/images می‌ریزد، و برای هرکدام یک فایل .txt خالی
می‌سازد (یعنی «هیچ آتش/دودی نیست» — hard negative).

این دقیقاً همان چیزی است که مستندات YOLOv5/YOLOv8 برای کاهش false-positive
توصیه می‌کنند: چند درصد تصویر پس‌زمینه‌ی بدون شیء در دیتاست train.

⚠️ نکته‌ی مهم درباره‌ی شب/روز:
دیتاست عمومی D-Fire عمدتاً تصاویر رنگی/روز دارد. دوربین‌های CCTV شما شب‌ها
احتمالاً به حالت IR/مادون‌قرمز (تک‌رنگ) می‌روند که از نظر بصری کاملاً با
روز فرق دارد. اگر hard-negative ها را فقط یک‌بار و فقط روز بگیرید، مدل در
حالت IR شب پوشش کافی نخواهد داشت. **این اسکریپت را حداقل ۴ بار در ساعت‌های
مختلف اجرا کنید**: صبح، ظهر، غروب، و شب (با IR روشن). هر بار prefix متفاوت
بدهید (مثلاً --prefix cam1_morning, cam1_night) تا فایل‌ها رونویسی نشوند.

⚠️ نکته‌ی مهم درباره‌ی چند دوربین:
اگر چند دوربین دارید (مثلاً ۸ تا)، **یک مدل مشترک** برای همه کافی است —
نیازی به مدل/دیتاست جدا برای هر دوربین نیست. فقط باید از **هر دوربین** چند
ده فریم hard-negative بگیرید و همه را در همان یک پوشه‌ی train/images
مشترک بریزید (با prefix متفاوت برای هر دوربین تا قاطی نشوند). تنوع بیشتر
از منابع مختلف باعث می‌شود مدل کلی‌تر و مقاوم‌تر شود، نه ضعیف‌تر. برای
گرفتن خودکار از چند دوربین پشت‌سرهم، از collect_hard_negatives_multi.py
استفاده کنید.

استفاده (از یک استریم RTSP زنده):
    python collect_hard_negatives.py --rtsp "rtsp://<USER>:<PASSWORD>@<CAMERA_IP>/stream1" \\
        --out D:\\datasets\\dfire_yolo\\train\\images --prefix cam1_morning --count 60 --interval 3

یا از یک فایل ویدیوی ضبط‌شده:
    python collect_hard_negatives.py --video path\\to\\recording.mp4 \\
        --out D:\\datasets\\dfire_yolo\\train\\images --prefix cam1_night --count 60 --interval 3

نکته: بعد از اجرا، برای هر تصویر یک .txt هم‌نام در پوشه‌ی labels (نه images!)
باید بسازید — این اسکریپت خودش آن را در پوشه‌ی labels موازی می‌سازد (با فرض
اینکه ساختار train/images و train/labels کنار هم هستند، طبق prepare_dfire.py).
"""
import argparse
import time
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    src_group = ap.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--rtsp", help="آدرس RTSP دوربین زنده")
    src_group.add_argument("--video", help="مسیر فایل ویدیوی ضبط‌شده")
    ap.add_argument("--out", required=True, help="مسیر پوشه‌ی train/images مقصد")
    ap.add_argument("--prefix", default="hardneg", help="پیشوند نام فایل‌ها")
    ap.add_argument("--count", type=int, default=60, help="تعداد فریم برای گرفتن")
    ap.add_argument("--interval", type=float, default=3.0,
                     help="فاصله‌ی زمانی بین فریم‌ها به ثانیه (برای تنوع بیشتر در نور/زاویه)")
    args = ap.parse_args()

    images_dir = Path(args.out)
    images_dir.mkdir(parents=True, exist_ok=True)
    # فرض: labels کنار images است (طبق ساختار prepare_dfire.py)
    labels_dir = images_dir.parent / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    source = args.rtsp if args.rtsp else args.video
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"باز کردن منبع ویدیو ناموفق بود: {source}")

    saved = 0
    last_save = 0.0
    print(f"شروع گرفتن {args.count} فریم با فاصله‌ی {args.interval} ثانیه...")

    while saved < args.count:
        ok, frame = cap.read()
        if not ok:
            print("⚠️ فریم بیشتری موجود نیست (پایان ویدیو یا قطع اتصال).")
            break

        now = time.monotonic()
        if now - last_save < args.interval:
            continue
        last_save = now

        fname = f"{args.prefix}_{saved:04d}.jpg"
        img_path = images_dir / fname
        cv2.imwrite(str(img_path), frame)

        # لیبل خالی = «هیچ آتش/دودی این‌جا نیست» (hard negative)
        (labels_dir / (img_path.stem + ".txt")).touch()

        saved += 1
        print(f"  [{saved}/{args.count}] ذخیره شد: {fname}")

    cap.release()
    print(f"\n✅ {saved} فریم hard-negative ذخیره شد در {images_dir.resolve()}")
    print("   نکته: قبل از آموزش یک نگاه سریع به این تصاویر بیندازید و مطمئن شوید")
    print("   که واقعاً هیچ آتش/دود واقعی در هیچ‌کدام نیست (وگرنه مدل را گیج می‌کنید).")


if __name__ == "__main__":
    main()
