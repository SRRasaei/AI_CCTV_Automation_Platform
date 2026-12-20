"""
verify_dataset.py
──────────────────
قبل از هر آموزشی، این اسکریپت را اجرا کنید تا با چشم خودتان ترتیب کلاس‌های
دیتاست D-Fire (کدام عدد = fire، کدام = smoke) را تایید کنید.

اگر یک data.yaml در ریشه‌ی دیتاست باشد (نسخه‌ی Kaggle این را دارد)، همان
فایل منبع اصلی (authoritative) برای مسیر تصاویر/لیبل‌ها و اسم کلاس‌هاست —
اول آن را می‌خوانیم. اگر نبود، دو ساختار رایج دیگر را حدس می‌زنیم.

استفاده:
    python verify_dataset.py --dataset C:\\datasets\\dfire_raw --split train --n 12
"""
import argparse
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import yaml

# رنگ متفاوت برای هر کلاس تا در تصویر خروجی به‌راحتی از هم تشخیص داده شوند
CLASS_COLORS = {
    0: (255, 80, 0),    # آبی/نارنجی در BGR -> نمایش به‌عنوان کلاس ۰
    1: (0, 200, 255),   # زرد/نارنجی روشن -> نمایش به‌عنوان کلاس ۱
}


def read_data_yaml(dataset_root: Path):
    """اگر data.yaml وجود داشت، مسیرهای train/val/test و names را از آن می‌خواند.
    نکته: فیلد 'path' داخل data.yaml معمولاً یک مسیر مطلقِ داخلی Kaggle است
    (مثلاً /kaggle/working/...) که روی سیستم شما معتبر نیست — نادیده گرفته
    می‌شود؛ به‌جایش از dataset_root واقعی که خودتان داده‌اید استفاده می‌کنیم."""
    yaml_path = dataset_root / "data.yaml"
    if not yaml_path.exists():
        return None
    with open(yaml_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data


def find_images_labels(dataset_root: Path, split: str):
    """اول data.yaml (اگر بود)، بعد دو ساختار رایج دیگر را امتحان می‌کند."""
    yaml_data = read_data_yaml(dataset_root)
    if yaml_data and split in yaml_data:
        # مثلاً "data/train/images" → نسبت به dataset_root واقعی (نه فیلد path داخل yaml)
        rel_img_path = Path(yaml_data[split])
        img_dir = dataset_root / rel_img_path
        # طبق قرارداد رایج YOLO: پوشه‌ی labels موازی images است،
        # فقط اسم "images" با "labels" عوض می‌شود
        lbl_dir = dataset_root / Path(*[
            "labels" if part == "images" else part for part in rel_img_path.parts
        ])
        if img_dir.exists():
            names = yaml_data.get("names")
            return img_dir, lbl_dir, names

    candidates = [
        (dataset_root / split / "images", dataset_root / split / "labels"),
        (dataset_root / "images" / split, dataset_root / "labels" / split),
    ]
    for img_dir, lbl_dir in candidates:
        if img_dir.exists() and lbl_dir.exists():
            return img_dir, lbl_dir, None

    raise FileNotFoundError(
        f"پوشه‌ی images/labels برای split='{split}' زیر {dataset_root} پیدا نشد. "
        f"نه data.yaml معتبری پیدا شد نه ساختار پوشه‌ی رایج. با دستور "
        f"'Get-ChildItem -Recurse -Directory {dataset_root}' ساختار واقعی را بفرستید."
    )


def draw_boxes(image_path: Path, label_path: Path, names=None):
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    h, w = img.shape[:2]

    if label_path.exists():
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label_text = f"class_{cls_id}"
            if names:
                name = names[cls_id] if isinstance(names, list) else names.get(cls_id)
                if name:
                    label_text = f"{cls_id}={name}"
            cv2.putText(img, label_text, (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="مسیر ریشه‌ی دیتاست D-Fire خام")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=12, help="تعداد نمونه برای نمایش")
    ap.add_argument("--out", default="verify_output", help="پوشه‌ی خروجی برای ذخیره‌ی تصاویر")
    args = ap.parse_args()

    dataset_root = Path(args.dataset)
    img_dir, lbl_dir, names = find_images_labels(dataset_root, args.split)

    if names:
        print(f"ℹ️  data.yaml در دیتاست پیدا شد و names را مشخص کرده: {names}")
        print("   (این احتمالاً همان جواب نهایی است؛ تصاویر زیر فقط برای تایید چشمی‌اند)")

    all_images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if not all_images:
        raise FileNotFoundError(f"هیچ تصویری در {img_dir} پیدا نشد.")

    # ترجیح با تصاویری که واقعاً لیبل دارند (نه تصاویر خالی/None) تا بتوانیم کلاس‌ها را ببینیم
    labeled = [p for p in all_images if (lbl_dir / (p.stem + ".txt")).exists()
               and (lbl_dir / (p.stem + ".txt")).stat().st_size > 0]
    pool = labeled if len(labeled) >= args.n else all_images
    sample = random.sample(pool, min(args.n, len(pool)))

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    cols = 4
    rows = (len(sample) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = axes.flatten() if rows * cols > 1 else [axes]

    for i, img_path in enumerate(sample):
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        rgb = draw_boxes(img_path, lbl_path, names)
        if rgb is not None:
            axes[i].imshow(rgb)
            axes[i].set_title(img_path.name, fontsize=8)
        axes[i].axis("off")

    for j in range(len(sample), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    out_file = out_dir / f"verify_{args.split}.png"
    plt.savefig(out_file, dpi=110)
    print(f"\n✅ خروجی ذخیره شد: {out_file.resolve()}")
    print("این فایل را باز کنید و ببینید باکس‌های دور شعله با کدام class_N نمایش داده شده‌اند.")
    print("همان N را در dfire.yaml برای 'fire' استفاده کنید (و N دیگر برای 'smoke').")


if __name__ == "__main__":
    main()
