# download_font.py
# این اسکریپت را یک بار اجرا کن تا فونت فارسی دانلود شود
# python download_font.py

import os
import urllib.request

FONT_DIR = os.path.join(os.path.dirname(__file__), "assets")
FONT_PATH = os.path.join(FONT_DIR, "Vazirmatn-Regular.ttf")

MIRRORS = [
    # mirror مستقیم فایل خام از GitHub
    "https://raw.githubusercontent.com/rastikerdar/vazirmatn/master/fonts/ttf/Vazirmatn-Regular.ttf",
    # release رسمی
    "https://github.com/rastikerdar/vazirmatn/releases/download/v33.003/Vazirmatn-Regular.ttf",
]

os.makedirs(FONT_DIR, exist_ok=True)

if os.path.exists(FONT_PATH):
    size = os.path.getsize(FONT_PATH)
    if size > 10000:
        print(f"✓ فونت از قبل موجود است: {FONT_PATH}  ({size:,} bytes)")
        exit(0)
    else:
        print(f"⚠ فایل موجود ناقص است ({size} bytes) - دوباره دانلود می‌شود.")
        os.remove(FONT_PATH)

for i, url in enumerate(MIRRORS, 1):
    print(f"[{i}/{len(MIRRORS)}] دانلود از: {url}")
    try:
        opener = urllib.request.build_opener()
        opener.addheaders = [("User-Agent", "Mozilla/5.0")]
        urllib.request.install_opener(opener)
        urllib.request.urlretrieve(url, FONT_PATH)
        size = os.path.getsize(FONT_PATH)
        if size > 10000:
            print(f"✓ دانلود موفق! ({size:,} bytes)")
            print(f"  مسیر: {FONT_PATH}")
            break
        else:
            print(f"✗ فایل ناقص ({size} bytes)")
            os.remove(FONT_PATH)
    except Exception as e:
        print(f"✗ خطا: {e}")
else:
    print("\n─────────────────────────────────────────────────")
    print("دانلود خودکار ناموفق بود. فونت را دستی دانلود کن:")
    print()
    print("۱. این آدرس را در مرورگر باز کن:")
    print("   https://github.com/rastikerdar/vazirmatn/releases/tag/v33.003")
    print()
    print("۲. فایل  Vazirmatn-Regular.ttf  را دانلود کن")
    print()
    print(f"۳. در این مسیر قرار بده:")
    print(f"   {FONT_PATH}")
    print("─────────────────────────────────────────────────")
    exit(1)
