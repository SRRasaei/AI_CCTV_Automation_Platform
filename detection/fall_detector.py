# detection/fall_detector.py
"""
FallDetector — تشخیص سقوط انسان با YOLOv8-Pose (مدل آماده و از‌پیش‌آموزش‌دیده‌ی
ultralytics روی ۱۷ نقطه‌ی کلیدی بدن COCO) + تایید زمانی، دقیقاً همان الگویی
که برای fire/smoke ساختیم: مدل واقعی به‌جای heuristic خام، به‌علاوه‌ی چند
فریم تاییدِ رفتاری قبل از هر alert.

چرا pose-based، نه فقط نسبت ابعاد باکس (عرض/ارتفاع):
یک نسبت ابعاد ساده نمی‌تواند «نشستن روی صندلی» یا «خم‌شدن» را از «افتادن
واقعی روی زمین» تفکیک کند. با کلیدنقطه‌ها (شانه، لگن) می‌توان زاویه‌ی واقعی
«محور بدن» (بردار شانه→لگن) را نسبت به افق محاسبه کرد:
  ایستاده/نشسته: بردار نزدیک به عمودی (زاویه با افق نزدیک ۹۰ درجه)
  افتاده روی زمین: بردار نزدیک به افقی (زاویه با افق نزدیک ۰ درجه)

منطق تایید سقوط (چند شرط با هم، نه یک فریم تنها):
  ۱. پایداری: حداقل SUSTAIN_FRAMES فریم پشت‌سرهم در وضعیت افقی بماند —
     رد می‌کند خم‌شدن لحظه‌ای برای برداشتن چیزی از زمین (که سریع دوباره
     می‌ایستد، پس هیچ‌وقت به SUSTAIN_FRAMES نمی‌رسد).
  ۲. گذار قابل‌مشاهده: باید حداقل چند فریم قبل از شروع وضعیت افقی، شخص
     در وضعیت غیرافقی (ایستاده/نشسته) دیده شده باشد — رد می‌کند حالتی که
     شخص از همان اول ورودش به کادر روی زمین بوده (این حالت بیشتر مشکوک
     به noise/occlusion است، نه یک سقوط قابل‌مشاهده در همین دوربین).

محدودیت شناخته‌شده (صادقانه، مثل هر heuristic دیگر): بی‌نقص نیست. کسی که
عمداً روی زمین دراز بکشد (ورزش، بازی با بچه، تعمیر زیر ماشین) هم ممکن
است تشخیص داده شود. این محدودیت کلی تمام سیستم‌های تجاری fall-detection
مبتنی بر تصویر است، نه فقط این پیاده‌سازی — برای کاهش بیشتر معمولاً
دوربین حرارتی یا سنسور پوشیدنی هم اضافه می‌شود که خارج از scope این
پروژه است.

نیازی به آموزش مدل نیست — yolov8n-pose.pt توسط ultralytics به‌صورت
خودکار دانلود می‌شود، دقیقاً مثل yolov8n.pt.
"""
import time
import math
import logging
from collections import deque

import numpy as np

from .base_detector import BaseDetector, Detection, DetectionResult
from .yolo_detector import _get_cached_model, _INFERENCE_LOCK

logger = logging.getLogger(__name__)

# اندیس نقاط کلیدی COCO-pose (خروجی استاندارد YOLOv8-Pose)
_L_SHOULDER, _R_SHOULDER = 5, 6
_L_HIP, _R_HIP = 11, 12
_KPT_CONF_MIN = 0.3   # زیر این آستانه، نقطه‌ی کلیدی نامعتبر در نظر گرفته می‌شود


class _PersonPoseTrack:
    """یک شخص ردیابی‌شده در طول چند فریم — تاریخچه‌ی وضعیت افقی/عمودی بدن."""
    __slots__ = ("bbox", "centroid", "horiz_history", "frames_seen", "frames_missed",
                 "sustained_horiz_frames", "fall_reported")

    def __init__(self, bbox, is_horizontal, window):
        self.bbox = bbox
        x, y, w, h = bbox
        self.centroid = (x + w / 2, y + h / 2)
        self.horiz_history = deque(maxlen=window)
        self.horiz_history.append(is_horizontal)
        self.frames_seen = 1
        self.frames_missed = 0
        self.sustained_horiz_frames = 1 if is_horizontal else 0
        self.fall_reported = False   # جلوگیری از تکرار alert برای همان سقوط


class FallDetector(BaseDetector):
    """تشخیص سقوط با YOLOv8-Pose + تایید زمانی (گذار قابل‌مشاهده + پایداری)."""
    SUPPORTED_LABELS = ("fall",)

    MATCH_DIST            = 80    # حداکثر فاصله‌ی centroid برای مچ‌کردن (px)
    MAX_MISSED            = 2     # چند فریم غیبت مجاز قبل از حذف track
    WINDOW                = 10    # طول تاریخچه (فریم) — ~۲.۵ ثانیه در ۴fps
    SUSTAIN_FRAMES        = 6     # حداقل فریم پشت‌سرهم افقی برای تایید (~۱.۵s)
    ANGLE_HORIZONTAL_DEG  = 35    # کمتر از این با افق = «افتاده» در نظر گرفته می‌شود
    ANGLE_VERTICAL_DEG    = 60    # بیشتر از این با افق = «ایستاده/نشسته»

    def _load_model(self):
        self._device = self.config.get("yolo_device", "cpu")
        model_path = self.config.get("fall_pose_model", "yolov8n-pose.pt")
        try:
            self._model = _get_cached_model(model_path, self._device)
            logger.info(f"Pose مدل برای تشخیص سقوط بارگذاری شد: {model_path} [{self._device}]")
        except Exception as e:
            logger.warning(f"مدل Pose در دسترس نیست، تشخیص سقوط غیرفعال می‌شود: {e}")
            self._model = None
        self._tracks: list[_PersonPoseTrack] = []
        self._last_result = DetectionResult()

    def run(self, frame: np.ndarray) -> DetectionResult:
        t0 = time.monotonic()
        detections = self._run_pose(frame) if self._model is not None else []
        self._last_result = DetectionResult(detections, (time.monotonic() - t0) * 1000)
        return self._last_result

    @staticmethod
    def _body_angle_from_horizontal(kpts_xy, kpts_conf):
        """زاویه‌ی بردار شانه→لگن نسبت به افق (۰=افقی/افتاده، ۹۰=عمودی/ایستاده).
        اگر نقاط کلیدی لازم قابل‌اعتماد نبودند None برمی‌گرداند."""
        needed = (_L_SHOULDER, _R_SHOULDER, _L_HIP, _R_HIP)
        if any(kpts_conf[i] < _KPT_CONF_MIN for i in needed):
            return None
        shoulder_mid = (kpts_xy[_L_SHOULDER] + kpts_xy[_R_SHOULDER]) / 2
        hip_mid = (kpts_xy[_L_HIP] + kpts_xy[_R_HIP]) / 2
        dx = abs(hip_mid[0] - shoulder_mid[0])
        dy = abs(hip_mid[1] - shoulder_mid[1])
        if dx < 1e-3 and dy < 1e-3:
            return None
        return math.degrees(math.atan2(dy, dx))

    def _run_pose(self, frame):
        with _INFERENCE_LOCK:
            results = self._model(frame, verbose=False, device=self._device)[0]

        candidates = []
        if results.keypoints is not None and len(results.boxes) > 0:
            xy_all = results.keypoints.xy.cpu().numpy()          # (N, 17, 2)
            conf_all = results.keypoints.conf
            conf_all = conf_all.cpu().numpy() if conf_all is not None else np.ones(xy_all.shape[:2])

            for i, box in enumerate(results.boxes):
                cls_id = int(box.cls[0])
                if self._model.names.get(cls_id) != "person":
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                bbox = (x1, y1, x2 - x1, y2 - y1)

                angle = self._body_angle_from_horizontal(xy_all[i], conf_all[i])
                if angle is None:
                    continue
                candidates.append((bbox, angle < self.ANGLE_HORIZONTAL_DEG))

        return self._update_tracks_and_confirm(candidates)

    def _update_tracks_and_confirm(self, candidates):
        unmatched = list(range(len(candidates)))
        matched_tracks = []

        for track in self._tracks:
            best_idx, best_dist = None, self.MATCH_DIST
            for i in unmatched:
                bbox, _ = candidates[i]
                x, y, w, h = bbox
                cx, cy = x + w / 2, y + h / 2
                dist = ((cx - track.centroid[0]) ** 2 + (cy - track.centroid[1]) ** 2) ** 0.5
                if dist < best_dist:
                    best_idx, best_dist = i, dist

            if best_idx is not None:
                bbox, is_horizontal = candidates[best_idx]
                track.bbox = bbox
                x, y, w, h = bbox
                track.centroid = (x + w / 2, y + h / 2)
                track.horiz_history.append(is_horizontal)
                track.frames_seen += 1
                track.frames_missed = 0
                if is_horizontal:
                    track.sustained_horiz_frames += 1
                else:
                    track.sustained_horiz_frames = 0
                    track.fall_reported = False  # دوباره ایستاد → آماده‌ی تشخیص سقوط بعدی
                unmatched.remove(best_idx)
                matched_tracks.append(track)
            else:
                track.frames_missed += 1

        for i in unmatched:
            bbox, is_horizontal = candidates[i]
            self._tracks.append(_PersonPoseTrack(bbox, is_horizontal, self.WINDOW))

        self._tracks = [t for t in self._tracks if t.frames_missed <= self.MAX_MISSED]

        out = []
        for track in matched_tracks:
            if track.fall_reported or track.sustained_horiz_frames < self.SUSTAIN_FRAMES:
                continue

            # Fix (باگ off-by-one): شرط قبلی `frames_seen > SUSTAIN_FRAMES`
            # یک proxy ناقص بود. دقیقاً در لحظه‌ای که sustained_horiz_frames
            # اولین‌بار به SUSTAIN_FRAMES می‌رسید (یعنی frames_seen ==
            # SUSTAIN_FRAMES، نه بیشتر)، این شرط False می‌شد و «گذار
            # قابل‌مشاهده» اصلاً چک نمی‌شد — یعنی کسی که از همان اول ورودش
            # به کادر افتاده بوده (fallen از فریم ۰)، دقیقاً همان لحظه یک
            # alert اشتباه می‌گرفت. شرط درست: اگر کل عمر ردیابی‌شده‌ی این
            # شخص افقی بوده (sustained >= frames_seen)، یعنی هیچ‌وقت
            # ایستاده دیده نشده، پس قطعاً «گذار قابل‌مشاهده» نداریم.
            if track.sustained_horiz_frames >= track.frames_seen:
                continue

            # شرط «گذار قابل‌مشاهده»: باید حداقل یک فریم غیرافقی قبل از شروع
            # این سری افقی دیده باشیم — رد می‌کند حالتی که شخص از همان اول
            # ورودش به کادر روی زمین بوده (احتمال occlusion/noise بیشتر است
            # تا یک سقوط واقعی که در همین دوربین قابل‌مشاهده بوده).
            history = list(track.horiz_history)
            before_streak = history[:-track.sustained_horiz_frames] if track.sustained_horiz_frames < len(history) else []
            saw_upright_before = any(not h for h in before_streak)
            if not saw_upright_before:
                continue

            track.fall_reported = True
            x, y, w, h = track.bbox
            out.append(Detection(
                "fall", 0.7, (x, y, w, h),
                meta={"method": "pose+temporal", "sustained_frames": track.sustained_horiz_frames},
            ))
        return out
