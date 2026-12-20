"""
evaluate_on_custom_scene.py
──────────────────────────────
بعد از آموزش، مدل جدید را دقیقاً روی همان تصویرهایی که heuristic قبلی
اشتباه تشخیص می‌داد (بشکه، نور/سایه) تست می‌کند — سریع‌ترین راه برای
فهمیدن این‌که آیا مشکل واقعاً حل شده یا نه، قبل از این‌که وارد پلتفرم اصلی کنید.

استفاده (تک تصویر یا چند تصویر جدا):
    python evaluate_on_custom_scene.py --weights runs/detect/fire_smoke/weights/best.pt \\
        --image barrel_screenshot.jpg --conf 0.25

استفاده (کل یک پوشه، مثلاً چند عکس تست دانلودشده):
    python evaluate_on_custom_scene.py --weights runs/detect/fire_smoke/weights/best.pt \\
        --folder "C:\\Users\\Dr Reza\\Desktop\\images" --conf 0.25
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="مسیر best.pt")
    ap.add_argument("--image", action="append", default=[],
                     help="یک یا چند مسیر تصویر (می‌توانید چند بار --image تکرار کنید)")
    ap.add_argument("--folder", default=None,
                     help="به‌جای --image، کل تصاویر داخل یک پوشه را تست کن")
    ap.add_argument("--conf", type=float, default=0.25, help="آستانه‌ی اطمینان")
    ap.add_argument("--out", default="eval_output", help="پوشه‌ی خروجی")
    args = ap.parse_args()

    images = list(args.image)
    if args.folder:
        folder = Path(args.folder)
        images += sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    if not images:
        raise SystemExit("هیچ تصویری داده نشده — از --image یا --folder استفاده کنید.")

    model = YOLO(args.weights)
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    summary = []  # (نام فایل, لیست تشخیص‌ها) برای جدول خلاصه‌ی پایانی

    for img_path in images:
        img_path = Path(img_path)
        results = model(str(img_path), conf=args.conf, verbose=False)[0]

        print(f"\n📷 {img_path.name}:")
        detections_str = []
        if len(results.boxes) == 0:
            print("   هیچ آتش/دودی تشخیص داده نشد")
        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names.get(cls_id, f"class_{cls_id}")
            conf = float(box.conf[0])
            print(f"   {cls_name}: {conf:.2f}")
            detections_str.append(f"{cls_name} ({conf:.2f})")

        summary.append((img_path.name, detections_str))

        annotated = results.plot()  # تصویر با باکس‌های رسم‌شده
        out_path = out_dir / f"eval_{img_path.stem}.jpg"
        cv2.imwrite(str(out_path), annotated)

    print(f"\nهمه‌ی تصاویر خروجی (با باکس رسم‌شده) در {out_dir.resolve()} ذخیره شدند.")

    if len(images) > 1:
        print("\n" + "=" * 50)
        print("خلاصه‌ی نتایج:")
        for name, dets in summary:
            status = ", ".join(dets) if dets else "— (چیزی تشخیص داده نشد)"
            print(f"  {name}: {status}")


if __name__ == "__main__":
    main()
