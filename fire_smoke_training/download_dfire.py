"""
download_dfire.py
────────────────────
دانلود خودکار دیتاست D-Fire (نسخه‌ی آماده‌ی Kaggle که از قبل train/val/test
شده) به‌جای کلیک دستی روی لینک OneDrive.

چرا Kaggle و نه OneDrive:
لینک‌های OneDrive (1drv.ms) که در README گاهی به آن‌ها اشاره شده، shortened-
link هستند و برای دانلود خودکار/اسکریپتی قابل‌اعتماد نیستند (redirect،
نیاز به تایید مرورگر و گاهی محدودیت حجم). نسخه‌ی Kaggle
(sayedgamal99/smoke-fire-detection-yolo) همان دیتاست D-Fire است ولی از
طریق Kaggle API قابل دانلود خودکار و پایدار است.

⚠️ نکته: کتابخانه‌ی kaggle اخیراً روش احراز هویتش عوض شده — دیگر فایل
کلاسیک kaggle.json (username+key) نیست، بلکه OAuth است. این‌جا مطابق
همان روش جدید نوشته شده (تست شده، نه فرضی).

پیش‌نیاز (یک‌بار، حدود ۲ دقیقه):
  1. نصب کتابخانه:
       pip install kaggle
  2. ورود با OAuth (یک تب مرورگر باز می‌شود، وارد حساب Kaggle خود شوید):
       kaggle auth login
     (اگر روی سروری بدون مرورگر هستید: kaggle auth login --no-launch-browser
      و لینک را دستی در مرورگر دیگری باز کنید)
  3. یک‌بار در صفحه‌ی خود دیتاست وارد شوید و قوانین استفاده را بپذیرید
     (وگرنه دانلود ۴۰۳ می‌دهد حتی با لاگین درست):
       https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo
     → دکمه‌ی "I Understand and Accept"

استفاده:
    python download_dfire.py --out D:\\datasets\\dfire_raw
"""
import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

KAGGLE_DATASET = "sayedgamal99/smoke-fire-detection-yolo"


def kaggle_package_installed() -> bool:
    # از importlib.util.find_spec استفاده می‌کنیم نه import مستقیم، چون
    # import کردن ماژول kaggle خودش یک auth check انجام می‌دهد و اگر
    # لاگین نباشید کل پروسه را می‌بندد (sys.exit) — نمی‌خواهیم این اتفاق
    # این‌جا زودتر از موقعش بیفتد.
    return importlib.util.find_spec("kaggle") is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="پوشه‌ی مقصد برای استخراج دیتاست")
    args = ap.parse_args()

    if not kaggle_package_installed():
        print("❌ کتابخانه‌ی kaggle نصب نیست. اجرا کنید:")
        print("   pip install kaggle")
        sys.exit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"📥 در حال دانلود دیتاست از Kaggle: {KAGGLE_DATASET}")
    print("   (اگر اولین بار است، ممکن است یک تب مرورگر برای لاگین OAuth باز شود)")

    result = subprocess.run(
        [sys.executable, "-m", "kaggle", "datasets", "download",
         "-d", KAGGLE_DATASET, "-p", str(out_dir), "--unzip"],
        text=True,
    )

    if result.returncode != 0:
        print("\n❌ دانلود ناموفق بود. راهنمای رفع خطاهای رایج:")
        print("  - 'Authentication required' → یک‌بار اجرا کنید: kaggle auth login")
        print("  - 403 Forbidden → باید یک‌بار در صفحه‌ی دیتاست روی Kaggle دکمه‌ی")
        print("    'I Understand and Accept' (پذیرش قوانین) را بزنید:")
        print(f"    https://www.kaggle.com/datasets/{KAGGLE_DATASET}")
        sys.exit(1)

    print(f"\n✅ دیتاست دانلود و استخراج شد در: {out_dir.resolve()}")
    print("   مرحله‌ی بعد: python verify_dataset.py --dataset "
          f"\"{out_dir.resolve()}\" --split train --n 12")
    print("   (ساختار پوشه ممکن است با آنچه prepare_dfire.py انتظار دارد کمی فرق کند —")
    print("    اگر verify_dataset.py خطای 'پوشه‌ی images/labels پیدا نشد' داد، محتوای")
    print(f"    {out_dir} را با `dir` یا `ls` چک کنید و ساختار واقعی را ببینید.)")


if __name__ == "__main__":
    main()
