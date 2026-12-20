"""
collect_hard_negatives_multi.py
──────────────────────────────────
نسخه‌ی چند-دوربینه‌ی collect_hard_negatives.py — به‌جای اجرای دستی ۸ بار
(یک بار برای هر دوربین)، یک فایل تنظیمات cameras.json می‌دهید و همه را
پشت‌سرهم می‌گیرد. برای هر دوربین به‌طور خودکار یک prefix جدا می‌سازد تا
فایل‌ها با هم قاطی نشوند.

⚠️ یادتان باشد: هدف یک دیتاست/مدل مشترک برای همه‌ی دوربین‌هاست، نه مدل
جدا برای هرکدام. همه‌ی خروجی‌ها در همان یک پوشه‌ی train/images می‌ریزند.

دو حالت اجرا:

  ۱) حالت ساده (یک‌بار اجرا، پیش‌فرض):
     یک دسته عکس می‌گیرد و تمام می‌شود. باید خودتان چند بار در ساعات
     مختلف اجرا کنید (--time-tag را هر بار عوض کنید).

         python collect_hard_negatives_multi.py --config cameras.json \\
             --out D:\\datasets\\dfire_yolo\\train\\images \\
             --count-per-camera 40 --time-tag night

  ۲) حالت خودکار ۲۴ ساعته (--sessions > 1):
     یک بار اجرا می‌کنید، برنامه در پس‌زمینه (در همان پنجره‌ی cmd) باز
     می‌ماند و خودش به‌طور خودکار در بازه‌های زمانی مساوی (مثلاً هر ۶ ساعت،
     ۴ بار در ۲۴ ساعت) از همه‌ی دوربین‌ها عکس می‌گیرد. نیازی به اجرای دستی
     دوباره نیست — فقط پنجره را باز نگه دارید (یا با systemd/Task Scheduler
     در پس‌زمینه اجرا کنید).

         python collect_hard_negatives_multi.py --config cameras.json \\
             --out D:\\datasets\\dfire_yolo\\train\\images \\
             --count-per-camera 40 --duration-hours 24 --sessions 4

     این دستور: هر ۶ ساعت (۲۴÷۴) یک دسته از هر ۸ دوربین می‌گیرد، با تگ‌های
     خودکار session0, session1, session2, session3 (که تقریباً معادل
     شب/صبح/ظهر/عصر خواهند بود بسته به ساعت شروع). می‌توانید Ctrl+C کنید
     و بعداً با --resume-from ادامه دهید (پایین توضیح داده شده).

فایل تنظیمات نمونه (cameras_for_negatives.json):
[
  {"name": "cam1_example", "rtsp": "rtsp://<USER>:<PASSWORD>@<CAMERA_IP_1>/stream1"},
  {"name": "cam2_example", "rtsp": "rtsp://<USER>:<PASSWORD>@<CAMERA_IP_2>/stream1"},
  {"name": "cam3_example", "rtsp": "rtsp://<USER>:<PASSWORD>@<CAMERA_IP_3>/stream1"}
  ... تا ۸ دوربین
]
"""
import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2


def capture_from_camera(source: str, out_images: Path, out_labels: Path,
                         prefix: str, count: int, interval: float):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"   ⚠️ اتصال ناموفق: {source} — رد شد")
        return 0

    saved = 0
    last_save = 0.0
    while saved < count:
        ok, frame = cap.read()
        if not ok:
            print("   ⚠️ فریم بیشتری موجود نیست.")
            break
        now = time.monotonic()
        if now - last_save < interval:
            continue
        last_save = now

        fname = f"{prefix}_{saved:04d}.jpg"
        cv2.imwrite(str(out_images / fname), frame)
        (out_labels / f"{prefix}_{saved:04d}.txt").touch()
        saved += 1

    cap.release()
    return saved


def run_one_session(cameras, images_dir, labels_dir, time_tag, count_per_camera, interval):
    total = 0
    for cam in cameras:
        prefix = f"{cam['name']}_{time_tag}"
        print(f"\n📷 دوربین: {cam['name']}  (تگ زمانی: {time_tag})")
        n = capture_from_camera(cam["rtsp"], images_dir, labels_dir,
                                 prefix, count_per_camera, interval)
        print(f"   {n} فریم ذخیره شد")
        total += n
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="فایل JSON لیست دوربین‌ها ({name, rtsp})")
    ap.add_argument("--out", required=True, help="مسیر پوشه‌ی train/images مشترک")
    ap.add_argument("--count-per-camera", type=int, default=40)
    ap.add_argument("--interval", type=float, default=3.0,
                     help="فاصله بین فریم‌ها داخل هر session، به ثانیه")
    ap.add_argument("--time-tag", default="unknown",
                     help="[فقط حالت ساده] برچسب زمانی دستی، مثلاً morning/noon/evening/night")
    ap.add_argument("--sessions", type=int, default=1,
                     help="تعداد دفعاتی که باید در طول --duration-hours تکرار شود. "
                          "۱ = حالت ساده (پیش‌فرض)، بیشتر از ۱ = حالت خودکار ۲۴ ساعته")
    ap.add_argument("--duration-hours", type=float, default=24.0,
                     help="[فقط حالت خودکار] کل بازه‌ی زمانی که session ها در آن پخش می‌شوند")
    ap.add_argument("--resume-from-session", type=int, default=0,
                     help="[فقط حالت خودکار] اگر قبلاً Ctrl+C کردید، از کدام session ادامه بدهد")
    args = ap.parse_args()

    cameras = json.loads(Path(args.config).read_text(encoding="utf-8"))
    images_dir = Path(args.out)
    labels_dir = images_dir.parent / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    if args.sessions <= 1:
        # ── حالت ساده: یک دسته می‌گیرد و تمام می‌شود ──────────────────
        total = run_one_session(cameras, images_dir, labels_dir,
                                 args.time_tag, args.count_per_camera, args.interval)
        print(f"\n✅ مجموع: {total} فریم hard-negative از {len(cameras)} دوربین "
              f"(تگ زمانی: {args.time_tag}) در {images_dir.resolve()}")
        print("   یادتان باشد این اسکریپت را در ساعات دیگر روز هم (--time-tag متفاوت) دوباره اجرا کنید.")
        return

    # ── حالت خودکار ۲۴ ساعته: چند session با فاصله‌ی مساوی ──────────────
    gap_seconds = (args.duration_hours * 3600) / args.sessions
    print(f"🕐 حالت خودکار: {args.sessions} session، هر {gap_seconds/3600:.1f} ساعت یک‌بار، "
          f"مجموع بازه‌ی {args.duration_hours:.0f} ساعت.")
    print("   این پنجره را باز نگه دارید (یا با Task Scheduler در پس‌زمینه اجرا کنید).")
    print("   با Ctrl+C هر وقت متوقف کنید، بعداً با --resume-from-session ادامه می‌دهید.\n")

    grand_total = 0
    for session_idx in range(args.resume_from_session, args.sessions):
        now_str = datetime.now().strftime("%H:%M")
        tag = f"session{session_idx}_{now_str.replace(':', '')}"
        print(f"\n{'='*60}\n▶️ session {session_idx + 1}/{args.sessions} — شروع در ساعت {now_str} — تگ: {tag}\n{'='*60}")
        total = run_one_session(cameras, images_dir, labels_dir, tag,
                                 args.count_per_camera, args.interval)
        grand_total += total
        print(f"   جمع این session: {total} فریم")

        is_last = session_idx == args.sessions - 1
        if not is_last:
            next_time = datetime.now() + timedelta(seconds=gap_seconds)
            print(f"⏳ در انتظار session بعدی، ساعت تقریبی: {next_time.strftime('%H:%M')} "
                  f"(اگر می‌خواهید صبر نکنید و بعداً دستی ادامه دهید: Ctrl+C کنید و بعداً با "
                  f"--resume-from-session {session_idx + 1} اجرا کنید)")
            time.sleep(gap_seconds)

    print(f"\n✅ همه‌ی {args.sessions} session تمام شد. مجموع کل: {grand_total} فریم "
          f"در {images_dir.resolve()}")


if __name__ == "__main__":
    main()
