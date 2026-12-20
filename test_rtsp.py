#!/usr/bin/env python3
"""
test_rtsp.py — تست مستقل اتصال RTSP
اجرا: python test_rtsp.py

این فایل بدون نیاز به Kivy، مستقیماً اتصال دوربین را بررسی می‌کند.
"""

import os
import sys
import json

# تنظیمات FFmpeg برای پایداری
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
    "rtsp_transport;tcp|threads;1|stimeout;5000000"
)

import cv2

def load_settings():
    """تنظیمات شبکه را از فایل json می‌خواند."""
    net_file = os.path.join(os.path.dirname(__file__), "network_settings.json")
    cam_file = os.path.join(os.path.dirname(__file__), "cameras.json")

    net = {}
    if os.path.exists(net_file):
        with open(net_file, encoding="utf-8") as f:
            net = json.load(f)

    cameras = {}
    if os.path.exists(cam_file):
        with open(cam_file, encoding="utf-8") as f:
            cameras = json.load(f)

    return net, cameras


def build_url(net, channel):
    from urllib.parse import quote
    user = quote(str(net.get("username", "")), safe="")
    pwd  = quote(str(net.get("password", "")), safe="")
    host = net.get("host", "")
    port = net.get("port", 554)
    path = net.get("rtsp_path", "/mode=real&idc={channel}&ids=1")
    path = path.replace("{channel}", str(channel))
    if user and pwd:
        return f"rtsp://{user}:{pwd}@{host}:{port}{path}"
    return f"rtsp://{host}:{port}{path}"


def test_camera(cam_id, cfg, net):
    channel  = cfg.get("channel", cam_id)
    name_fa  = cfg.get("name_fa", f"Camera {cam_id}")
    url      = build_url(net, channel)

    print(f"\n{'─'*50}")
    print(f"  دوربین {cam_id}: {name_fa}")
    print(f"  URL: {url}")
    print(f"{'─'*50}")

    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        print("  ✗ اتصال ناموفق")
        return False

    print("  ✓ اتصال برقرار شد — دریافت فریم...")
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        print("  ✗ فریم دریافت نشد")
        return False

    h, w = frame.shape[:2]
    print(f"  ✓ فریم دریافت شد: {w}×{h} پیکسل")

    # ذخیره تصویر تست
    out_path = f"test_cam_{cam_id}_{name_fa.replace(' ','_')}.jpg"
    cv2.imwrite(out_path, frame)
    print(f"  ✓ تصویر ذخیره شد: {out_path}")
    return True


def main():
    print("\n" + "═"*50)
    print("   AI CCTV Automation Platform — تست اتصال")
    print("═"*50)

    net, cameras = load_settings()

    if not net.get("host"):
        print("\n⚠ network_settings.json یافت نشد — ابتدا تنظیمات را در برنامه ذخیره کنید")
        return

    print(f"\nتنظیمات شبکه:")
    print(f"  Host : {net.get('host')}")
    print(f"  Port : {net.get('port')}")
    print(f"  User : {net.get('username')}")
    print(f"  Path : {net.get('rtsp_path')}")

    if not cameras:
        print("\n⚠ cameras.json یافت نشد — تست روی کانال ۱")
        cameras = {"1": {"name_fa": "تست", "channel": 1}}

    success = 0
    fail    = 0
    for cam_id, cfg in sorted(cameras.items(), key=lambda x: int(x[0])):
        if test_camera(int(cam_id), cfg, net):
            success += 1
        else:
            fail += 1

    print(f"\n{'═'*50}")
    print(f"  نتیجه: {success} موفق / {fail} ناموفق از {len(cameras)} دوربین")
    print("═"*50)

    if success > 0:
        print("\n✓ اتصال برقرار است — می‌توانی main.py را اجرا کنی")
    else:
        print("\n✗ هیچ دوربینی متصل نشد")
        print("  بررسی کن: IP، پورت، نام کاربری، رمز عبور، و مسیر RTSP")


if __name__ == "__main__":
    main()
