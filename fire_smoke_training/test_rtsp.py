"""
test_rtsp.py
──────────────
تست سریع اتصال RTSP هر دوربین/کانالِ داخل cameras_for_negatives.json —
برای هرکدام یک فریم می‌گیرد، در یک پنجره نمایش می‌دهد (چند ثانیه، بعد خودکار
می‌رود سراغ بعدی)، و یک snapshot هم در پوشه‌ی test_snapshots ذخیره می‌کند تا
بعداً هم بتوانید نگاه کنید.

هدف: قبل از اجرای collect_hard_negatives_multi.py (که ساعت‌ها طول می‌کشد)،
مطمئن شوید همه‌ی ۸ کانال واقعاً درست وصل می‌شوند — نه این‌که بعد از ۲۴ ساعت
بفهمید نصف دوربین‌ها اصلاً وصل نشده بودند.

استفاده:
    python test_rtsp.py --config cameras_for_negatives.json

اگر پنجره‌ی نمایش تصویر نمی‌خواهید (مثلاً روی سرور بدون مانیتور):
    python test_rtsp.py --config cameras_for_negatives.json --no-display
"""
import argparse
import json
import os
import time
from pathlib import Path

# مجبور به استفاده از TCP (پایدارتر از UDP پیش‌فرض برای اکثر DVR/NVR ها)
# و timeout ۵ ثانیه‌ای — بدون این، اگر IP/پورت اشتباه باشد ممکن است
# برنامه برای مدت طولانی (یا بی‌نهایت) بدون هیچ پیام خطایی معلق بماند.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"

import cv2


def test_one_camera(name: str, rtsp_url: str, show: bool, save_dir: Path, display_seconds: float):
    print(f"\n📷 {name}")
    print(f"   URL: {rtsp_url}")

    t0 = time.monotonic()
    cap = cv2.VideoCapture(rtsp_url)

    if not cap.isOpened():
        print(f"   ❌ اتصال ناموفق (باز نشد) — {time.monotonic()-t0:.1f}s")
        print("      احتمالات: IP/پورت اشتباه، شماره‌ی کانال (idc) اشتباه، یا دوربین/DVR خاموش است.")
        cap.release()
        return False

    ok, frame = cap.read()
    elapsed = time.monotonic() - t0

    if not ok or frame is None:
        print(f"   ❌ اتصال باز شد ولی فریمی دریافت نشد — {elapsed:.1f}s")
        print("      احتمالات: شماره‌ی کانال (idc) اشتباه است، یا فرمت stream پشتیبانی نمی‌شود.")
        cap.release()
        return False

    h, w = frame.shape[:2]
    print(f"   ✅ موفق — رزولوشن {w}x{h}، {elapsed:.1f}s")

    save_dir.mkdir(exist_ok=True)
    snap_path = save_dir / f"{name}.jpg"
    cv2.imwrite(str(snap_path), frame)
    print(f"      snapshot ذخیره شد: {snap_path.resolve()}")

    if show:
        window = f"{name} — یک کلید بزنید یا صبر کنید تا خودکار برود بعدی"
        cv2.imshow(window, frame)
        cv2.waitKey(int(display_seconds * 1000))
        cv2.destroyWindow(window)

    cap.release()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="cameras_for_negatives.json")
    ap.add_argument("--save-dir", default="test_snapshots")
    ap.add_argument("--no-display", action="store_true", help="فقط snapshot ذخیره کن، پنجره باز نکن")
    ap.add_argument("--display-seconds", type=float, default=3.0,
                     help="هر پنجره چند ثانیه باز بماند قبل از رفتن به دوربین بعدی")
    args = ap.parse_args()

    cameras = json.loads(Path(args.config).read_text(encoding="utf-8"))
    save_dir = Path(args.save_dir)

    results = {}
    for cam in cameras:
        ok = test_one_camera(cam["name"], cam["rtsp"], not args.no_display,
                              save_dir, args.display_seconds)
        results[cam["name"]] = ok

    cv2.destroyAllWindows()

    print("\n" + "=" * 40)
    print("خلاصه:")
    for name, ok in results.items():
        print(f"  {'✅' if ok else '❌'} {name}")
    n_ok = sum(results.values())
    print(f"\n{n_ok} از {len(results)} دوربین درست وصل شدند.")
    if n_ok < len(results):
        print("برای موارد ❌، --config را با IP/پورت/شماره‌کانال متفاوت اصلاح کنید و دوباره تست کنید.")


if __name__ == "__main__":
    main()
