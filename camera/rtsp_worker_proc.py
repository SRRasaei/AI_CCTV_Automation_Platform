# camera/rtsp_worker_proc.py
"""
RTSP Worker — اجرا در subprocess مجزا توسط rtsp_stream.py.
فریم‌ها را به صورت binary به stdout ارسال می‌کند.

فرمت هر فریم:
  Header (12 bytes): [size:4][height:4][width:2][channels:2]   big-endian
  Data   (size bytes): raw numpy frame bytes

اجرا مستقیم:
  python rtsp_worker_proc.py --url "rtsp://..." --name "cam1"
"""

import os
import sys
import time
import struct
import argparse

_HEADER = struct.Struct("!IIHH")   # size(4) h(4) w(2) c(2) = 12 bytes


def _set_ffmpeg_options(transport: str):
    """
    Fix: گزینه‌های FFmpeg را همین‌جا (به‌ازای هر تلاش اتصال) تنظیم می‌کنیم،
    نه فقط یک‌بار در ابتدای فایل. OpenCV این متغیر محیطی را هر بار که
    cv2.VideoCapture(...) صدا زده می‌شود از نو می‌خواند، بنابراین می‌توانیم
    بین تلاش‌های مختلف transport را عوض کنیم (نگاه کنید به run()).
    """
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        f"rtsp_transport;{transport}|threads;1|stimeout;5000000"
        "|fflags;nobuffer|flags;low_delay"
    )
    os.environ["OPENCV_FFMPEG_THREAD_COUNT"] = "1"
    os.environ["OPENCV_LOG_LEVEL"] = "ERROR"


_set_ffmpeg_options("tcp")
import cv2


def run(url: str, name: str):
    """
    حلقه اصلی: اتصال → capture → ارسال فریم به stdout.
    اگر کرش کند (حتی SIGABRT)، فقط این subprocess از بین می‌رود.

    Fix: بعضی DVR/NVR های عمومی (به‌خصوص برندهای generic چینی) با
    rtsp_transport=tcp در FFmpeg ناسازگارند — اتصال برقرار می‌شود، یک یا
    چند فریم می‌رسد، و بعد cap.read() پیوسته ok=False برمی‌گرداند (دقیقاً
    همان الگویی که باعث نمایش پیام "اتصال برقرار نیست" می‌شد). این یک
    مشکل شناخته‌شده‌ی سازگاری است، نه باگ منطقی در حلقه‌ی reconnect.
    اگر چند نشست پشت‌سرهم خیلی کوتاه باشند (کمتر از ۳ فریم)، transport را
    به‌صورت خودکار بین tcp و udp عوض می‌کنیم تا اگر مشکل از نوع سازگاری
    transport باشد، خودش را اصلاح کند.
    """
    out = sys.stdout.buffer   # binary stdout
    reconnect_delay = 5.0
    transport = "tcp"
    short_session_streak = 0

    while True:
        _set_ffmpeg_options(transport)
        cap = cv2.VideoCapture(url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            cap.release()
            short_session_streak += 1
            if short_session_streak >= 3:
                transport = "udp" if transport == "tcp" else "tcp"
                short_session_streak = 0
            time.sleep(reconnect_delay)
            continue

        errors = 0
        frames_this_session = 0
        while True:
            try:
                ok, frame = cap.read()
            except Exception:
                errors += 1
                if errors >= 5:
                    break
                time.sleep(0.2)
                continue

            if not ok or frame is None:
                break

            errors = 0
            frames_this_session += 1
            h, w, c = frame.shape

            # ارسال header + data به stdout
            try:
                data   = frame.tobytes()
                header = _HEADER.pack(len(data), h, w, c)
                out.write(header)
                out.write(data)
                out.flush()
            except (BrokenPipeError, OSError):
                return   # parent process بسته شده

        cap.release()

        # Fix: تشخیص نشست‌های خیلی کوتاه و سوییچ خودکار tcp<->udp
        if frames_this_session < 3:
            short_session_streak += 1
            if short_session_streak >= 3:
                transport = "udp" if transport == "tcp" else "tcp"
                short_session_streak = 0
        else:
            short_session_streak = 0

        time.sleep(reconnect_delay)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url",  required=True)
    p.add_argument("--name", default="cam")
    args = p.parse_args()
    run(args.url, args.name)
