# tests/test_clip_recorder.py
"""
Unit tests for ClipRecorder — بافر، dedup، و cleanup.
cv2.VideoWriter نیاز ندارد — فقط منطق buffer و queue تست می‌شود.
"""

import sys
import os
import time
import threading
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from collections import deque
from events.clip_recorder import CameraFrameBuffer, ClipRecorder, CLIP_DIR


# ─── CameraFrameBuffer ───────────────────────────────────────────────────────

class TestCameraFrameBuffer:

    def _dummy_frame(self, val=0):
        return np.zeros((480, 800, 3), dtype=np.uint8) + val

    def test_push_and_snapshot(self):
        buf = CameraFrameBuffer(cam_id=1, fps=5, pre_seconds=2)
        for i in range(5):
            buf.push(self._dummy_frame(i))
        frames = [f for f, _ in buf.snapshot()]
        assert len(frames) == 5

    def test_snapshot_does_not_clear_buffer(self):
        # Fix: این تست قبلاً drain() را تست می‌کرد (که بافر را خالی می‌کرد).
        # API واقعی الان snapshot() است که عمداً غیرمخرب است — چون
        # ClipRecorder باید بتواند برای چند trigger پشت‌سرهم همان
        # pre-event buffer را دوباره بخواند، نه این‌که با اولین خواندن خالی شود.
        buf = CameraFrameBuffer(cam_id=1, fps=5, pre_seconds=2)
        buf.push(self._dummy_frame())
        first = buf.snapshot()
        second = buf.snapshot()
        assert len(first) == 1
        assert len(second) == 1   # هنوز همان‌جاست — snapshot خالی نمی‌کند

    def test_circular_overflow(self):
        """maxlen=5 — push 10 → فقط 5 تا نگه می‌داره"""
        buf = CameraFrameBuffer(cam_id=1, fps=5, pre_seconds=1)
        for i in range(10):
            buf.push(self._dummy_frame(i))
        frames = [f for f, _ in buf.snapshot()]
        assert len(frames) == 5   # maxlen = fps * pre_seconds = 5*1 = 5

    def test_thread_safety(self):
        """چند thread همزمان push کنند — crash نشود"""
        buf = CameraFrameBuffer(cam_id=1, fps=10, pre_seconds=2)
        errors = []

        def pusher():
            try:
                for _ in range(50):
                    buf.push(self._dummy_frame())
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=pusher) for _ in range(4)]
        for t in threads: t.start()
        for t in threads: t.join()
        assert errors == []

    def test_frame_is_copied(self):
        """push باید کپی بگیرد، نه reference"""
        buf = CameraFrameBuffer(cam_id=1, fps=5, pre_seconds=2)
        frame = self._dummy_frame(100)
        buf.push(frame)
        frame[:] = 0   # تغییر اصلی
        frames = [f for f, _ in buf.snapshot()]
        # فریم داخل بافر باید هنوز 100 داشته باشد
        assert int(frames[0][0, 0, 0]) == 100


# ─── ClipRecorder — init و start/stop ───────────────────────────────────────

class TestClipRecorderInit:

    def test_start_stop(self, tmp_path):
        recorder = ClipRecorder(clip_dir=str(tmp_path), fps=5,
                                pre_seconds=1, post_seconds=1, max_clips=10)
        recorder.start()
        time.sleep(0.1)
        recorder.stop()

    def test_push_frame_creates_buffer(self, tmp_path):
        recorder = ClipRecorder(clip_dir=str(tmp_path), fps=5,
                                pre_seconds=1, post_seconds=1, max_clips=10)
        recorder.start()
        frame = np.zeros((480, 800, 3), dtype=np.uint8)
        recorder.push_frame(cam_id=1, frame=frame)
        time.sleep(0.1)
        with recorder._buf_lock:
            assert 1 in recorder._buffers
        recorder.stop()

    def test_clips_dir_created(self, tmp_path):
        clip_dir = str(tmp_path / "new_clips")
        recorder = ClipRecorder(clip_dir=clip_dir)
        recorder.start()
        recorder.stop()
        assert os.path.isdir(clip_dir)


# ─── cleanup قدیمی‌ترین کلیپ‌ها ─────────────────────────────────────────────

class TestClipCleanup:

    def test_cleanup_removes_oldest(self, tmp_path):
        """اگر بیشتر از max_clips فایل وجود داشته باشد، قدیمی‌ترین حذف شود"""
        # ۵ فایل dummy بساز با timestamp های مختلف
        for i in range(5):
            fpath = tmp_path / f"cam1_INTRUSION_2025-01-0{i+1}_00-00-00.avi"
            fpath.write_bytes(b"dummy")
            # mtime متفاوت
            os.utime(str(fpath), (i * 10, i * 10))

        recorder = ClipRecorder(clip_dir=str(tmp_path), max_clips=3)
        recorder._cleanup_old_clips()

        remaining = [f for f in os.listdir(str(tmp_path)) if f.endswith(".avi")]
        assert len(remaining) == 3

    def test_no_cleanup_under_limit(self, tmp_path):
        for i in range(3):
            fpath = tmp_path / f"cam1_FIRE_{i}.avi"
            fpath.write_bytes(b"dummy")

        recorder = ClipRecorder(clip_dir=str(tmp_path), max_clips=10)
        recorder._cleanup_old_clips()

        remaining = [f for f in os.listdir(str(tmp_path)) if f.endswith(".avi")]
        assert len(remaining) == 3
