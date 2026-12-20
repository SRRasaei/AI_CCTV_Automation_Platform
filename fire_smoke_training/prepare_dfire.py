"""
prepare_dfire.py
──────────────────
ساختار خام D-Fire (که ممکن است متفاوت باشد بسته به این‌که از کجا دانلود کرده‌اید)
را به ساختار استاندارد مورد انتظار Ultralytics تبدیل می‌کند:

    dst/
    ├── train/images  ├── train/labels
    ├── val/images    ├── val/labels
    └── dfire.yaml

اگر یک data.yaml در ریشه‌ی src باشد (نسخه‌ی Kaggle این را دارد)، مسیرهای
دقیق train/val/test و اسم واقعی کلاس‌ها از همان‌جا خوانده می‌شود — نیازی
به حدس‌زدن ساختار پوشه یا وارد کردن دستی --fire-class-id نیست (مگر
بخواهید override کنید). اگر data.yaml نبود، به حالت قبلی (حدس ساختار
پوشه‌ی رایج + آرگومان‌های دستی) برمی‌گردد.

پیش‌فرض: کپی نمی‌کند، symlink می‌سازد (سریع‌تر، فضای دیسک اضافه مصرف نمی‌کند).
اگر Windows بدون دسترسی ادمین اجازه‌ی symlink ندهد، به‌صورت خودکار کپی می‌کند.

استفاده:
    python prepare_dfire.py --src C:\\datasets\\dfire_raw --dst C:\\datasets\\dfire_yolo
"""
import argparse
import shutil
from pathlib import Path

import yaml


def read_data_yaml(src: Path):
    yaml_path = src / "data.yaml"
    if not yaml_path.exists():
        return None
    with open(yaml_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_split_from_yaml(src: Path, data: dict, split_key: str):
    """split_key مثل 'train'/'val'/'test' — مقدارش در data.yaml چیزی مثل
    'data/train/images' است (نسبت به src واقعی، نه فیلد 'path' داخل yaml
    که معمولاً یک مسیر داخلی Kaggle و روی سیستم شما نامعتبر است)."""
    if split_key not in data:
        return None, None
    rel_img = Path(data[split_key])
    img_dir = src / rel_img
    lbl_dir = src / Path(*["labels" if p == "images" else p for p in rel_img.parts])
    if img_dir.exists():
        return img_dir, lbl_dir
    return None, None


def find_split_dir(src: Path, split_names: list[str]):
    """چند اسم رایج برای هر split امتحان می‌کند (train / valid / val / test)."""
    for name in split_names:
        for pattern in [(src / name / "images", src / name / "labels"),
                         (src / "images" / name, src / "labels" / name),
                         (src / "data" / name / "images", src / "data" / name / "labels")]:
            if pattern[0].exists():
                return pattern
    return None, None


def link_or_copy(src_file: Path, dst_file: Path):
    if dst_file.exists():
        return
    try:
        dst_file.symlink_to(src_file.resolve())
    except OSError:
        shutil.copy2(src_file, dst_file)


def populate_split(img_dir: Path, lbl_dir: Path, dst_root: Path, split_name: str):
    dst_img = dst_root / split_name / "images"
    dst_lbl = dst_root / split_name / "labels"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    count = 0
    for img_path in images:
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        link_or_copy(img_path, dst_img / img_path.name)
        if lbl_path.exists():
            link_or_copy(lbl_path, dst_lbl / lbl_path.name)
        else:
            # تصویر بدون فایل لیبل = تصویر «None» (بدون آتش/دود) — لیبل خالی می‌سازیم
            (dst_lbl / (img_path.stem + ".txt")).touch()
        count += 1
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="مسیر دیتاست خام D-Fire")
    ap.add_argument("--dst", required=True, help="مسیر خروجی با ساختار استاندارد")
    ap.add_argument("--fire-class-id", type=int, default=None,
                     help="عدد کلاس fire — اگر ندهید و data.yaml موجود باشد خودکار خوانده می‌شود")
    ap.add_argument("--smoke-class-id", type=int, default=None,
                     help="عدد کلاس smoke — اگر ندهید و data.yaml موجود باشد خودکار خوانده می‌شود")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    yaml_data = read_data_yaml(src)
    fire_id, smoke_id = args.fire_class_id, args.smoke_class_id

    if yaml_data:
        print(f"ℹ️  data.yaml پیدا شد در {src} — از آن برای مسیرها و اسم کلاس‌ها استفاده می‌شود.")
        train_img, train_lbl = resolve_split_from_yaml(src, yaml_data, "train")
        val_img, val_lbl = resolve_split_from_yaml(src, yaml_data, "val")
        if val_img is None:
            val_img, val_lbl = resolve_split_from_yaml(src, yaml_data, "test")

        names = yaml_data.get("names")
        if names and fire_id is None and smoke_id is None:
            # names می‌تواند لیست (['smoke','fire']) یا دیکشنری ({0:'smoke',1:'fire'}) باشد
            items = enumerate(names) if isinstance(names, list) else names.items()
            for idx, name in items:
                if str(name).lower() == "fire":
                    fire_id = int(idx)
                elif str(name).lower() == "smoke":
                    smoke_id = int(idx)
            print(f"   از data.yaml خوانده شد: fire=class {fire_id}, smoke=class {smoke_id}")
    else:
        train_img = train_lbl = val_img = val_lbl = None

    if train_img is None:
        # data.yaml نبود یا مسیرش پیدا نشد → حالت قدیمی: حدس ساختار پوشه
        train_img, train_lbl = find_split_dir(src, ["train"])
        val_img, val_lbl = find_split_dir(src, ["val", "valid"])
        if val_img is None:
            val_img, val_lbl = find_split_dir(src, ["test"])

    if train_img is None:
        raise FileNotFoundError(
            f"پوشه‌ی train زیر {src} پیدا نشد (نه در data.yaml، نه در ساختارهای رایج حدسی). "
            f"با 'Get-ChildItem -Recurse -Directory {src}' ساختار واقعی را چک کنید."
        )

    # اگر هنوز مشخص نشده (نه از data.yaml، نه دستی)، به پیش‌فرض قدیمی برمی‌گردیم
    if fire_id is None:
        fire_id = 1
    if smoke_id is None:
        smoke_id = 0

    n_train = populate_split(train_img, train_lbl, dst, "train")
    print(f"train: {n_train} تصویر آماده شد")

    n_val = 0
    if val_img is not None:
        n_val = populate_split(val_img, val_lbl, dst, "val")
        print(f"val:   {n_val} تصویر آماده شد")
    else:
        print("⚠️ پوشه‌ی val/valid/test پیدا نشد — باید دستی از train جدا کنید یا از --val-split در آموزش استفاده کنید.")

    names_dict = {fire_id: "fire", smoke_id: "smoke"}
    names_yaml = "\n".join(f"  {k}: {v}" for k, v in sorted(names_dict.items()))

    yaml_content = f"""# dfire.yaml — تنظیمات دیتاست، خودکار توسط prepare_dfire.py ساخته شده
path: {dst.resolve()}
train: train/images
val: val/images
names:
{names_yaml}
"""
    yaml_path = dst / "dfire.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"\n✅ dfire.yaml ساخته شد: {yaml_path.resolve()}")
    print(f"   fire  = class {fire_id}")
    print(f"   smoke = class {smoke_id}")
    print("   (اگر این ترتیب اشتباه بود، --fire-class-id / --smoke-class-id را دستی بدهید و دوباره اجرا کنید)")


if __name__ == "__main__":
    main()
