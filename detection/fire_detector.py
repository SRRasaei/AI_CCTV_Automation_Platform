# detection/fire_detector.py
import time
import cv2
import numpy as np
import logging
from collections import deque
from .base_detector import BaseDetector, Detection, DetectionResult, get_shared_gray
from .yolo_detector import _get_cached_model, _INFERENCE_LOCK

logger = logging.getLogger(__name__)


class _BlobTrack:
    """
    یک ردیاب سبک برای یک ناحیه‌ی کاندید (آتش یا دود) در طول چند فریم.
    فقط centroid و area را نگه می‌دارد؛ هدف تشخیص «الگو در طول زمان»ست،
    نه ردیابی دقیق شیء (نیازی به Kalman/optical-flow نیست چون فقط باید
    فرق «ثابت» را از «فلیکر/رشد» تشخیص بدهیم).
    """
    __slots__ = ("bbox", "centroid", "areas", "frames_seen", "frames_missed")

    def __init__(self, bbox, window):
        self.bbox = bbox
        x, y, w, h = bbox
        self.centroid = (x + w / 2, y + h / 2)
        self.areas = deque(maxlen=window)
        self.areas.append(w * h)
        self.frames_seen = 1
        self.frames_missed = 0


class _BlobTracker:
    """
    ردیاب عمومی برای اتصال کاندیدهای هر فریم به track های قبلی، بر اساس
    نزدیک‌ترین centroid. برای هم آتش (رنگ) و هم دود (حرکت) استفاده می‌شود
    چون منطق matching یکسان است؛ فقط معیار تایید نهایی فرق دارد.
    """
    def __init__(self, match_dist=60, max_missed=3, window=8):
        self.match_dist = match_dist
        self.max_missed = max_missed
        self.window = window
        self.tracks: list[_BlobTrack] = []

    def update(self, candidates: list[tuple]) -> list[_BlobTrack]:
        """candidates: لیست bbox های (x, y, w, h) کاندید در فریم فعلی.
        خروجی: همان trackهایی که در این فریم مچ شدند (برای بررسی تایید)."""
        unmatched = list(range(len(candidates)))
        matched_tracks = []

        for track in self.tracks:
            best_idx, best_dist = None, self.match_dist
            for i in unmatched:
                x, y, w, h = candidates[i]
                cx, cy = x + w / 2, y + h / 2
                dist = ((cx - track.centroid[0]) ** 2 + (cy - track.centroid[1]) ** 2) ** 0.5
                if dist < best_dist:
                    best_idx, best_dist = i, dist

            if best_idx is not None:
                x, y, w, h = candidates[best_idx]
                track.bbox = (x, y, w, h)
                track.centroid = (x + w / 2, y + h / 2)
                track.areas.append(w * h)
                track.frames_seen += 1
                track.frames_missed = 0
                unmatched.remove(best_idx)
                matched_tracks.append(track)
            else:
                track.frames_missed += 1

        # کاندیدهای مچ‌نشده → track جدید
        for i in unmatched:
            self.tracks.append(_BlobTrack(candidates[i], self.window))

        # حذف trackهایی که مدتی دیده نشدند
        self.tracks = [t for t in self.tracks if t.frames_missed <= self.max_missed]

        return matched_tracks


class FireDetector(BaseDetector):
    """
    تشخیص آتش و دود با دو روش:
    - mode='traditional': رنگ (HSV) برای آتش + حرکت (MOG2) برای دود،
      هر دو حالا با «تایید زمانی» (temporal confirmation) روی چند فریم
      به‌جای تصمیم تک‌فریمی.
    - mode='yolo': نیاز به مدل ultralytics (مثلاً fire.pt)

    چرا تایید زمانی لازم بود:
    نسخه‌ی قبلی صرفاً بر اساس یک فریم تصمیم می‌گرفت:
      - آتش: هر ناحیه‌ی نارنجی/قرمز با نسبت ابعاد مناسب = «آتش» با
        اطمینان ثابت ۰.۶ — یعنی یک بشکه‌ی نارنجی ثابت که هیچ‌وقت تغییر
        نمی‌کند دقیقاً به همان اندازه‌ی شعله‌ی واقعی این شرط را رد می‌کرد
        (چون شرط فقط رنگ+شکل بود، نه رفتار). نتیجه: بشکه = آتش دائمی.
      - دود: هر ناحیه‌ی متحرک با کنتراست محلی پایین = «دود» با اطمینان
        ثابت ۰.۵ — نور/سایه‌ی متحرک (مثلاً آفتاب از لابه‌لای برگ‌ها روی
        زمین سنگ‌فرش) هم دقیقاً «حرکت + سطح یکنواخت کم‌کنتراست» است.
      نتیجه: هر دو مورد در اسکرین‌شات کاربر (بشکه→Fire 60%،
      نور/سایه→smoke 50%) دقیقاً محصول همین دو شرط ساده‌لوح بودند.

    راه‌حل: به‌جای تصمیم تک‌فریمی، هر ناحیه‌ی کاندید در طول چند فریم
    (با _BlobTracker) دنبال می‌شود و فقط وقتی الگوی رفتاری واقعی نشان
    داد، تایید می‌شود:
      - آتش واقعی می‌سوزد و می‌لرزد → مساحت/شکل کانتور بین فریم‌ها
        نوسان محسوسی دارد (coefficient of variation بالا). شیء ثابت
        (بشکه) این نوسان را ندارد چون بین فریم‌ها عملاً تغییر نمی‌کند.
      - دود واقعی منبسط می‌شود → مساحت ناحیه‌ی متحرک در طول چند فریم
        روند صعودی دارد. لکه‌ی نور/سایه‌ی متحرک معمولاً رشد پیوسته ندارد
        (نوسانی/تصادفی حرکت می‌کند، بزرگ نمی‌شود).
      علاوه بر این، هر دو باید حداقل چند فریم پشت‌سرهم دیده شوند (فیلتر
      نویز تک‌فریمی).

    به‌روزرسانی بعد از آموزش یک مدل YOLO واقعی (fine-tune شده روی D-Fire +
    hard-negative های خود کاربر): مدل به‌تنهایی خیلی بهتر از heuristic
    رنگی است، ولی هنوز چند false-positive خاص داشت — مثلاً چراغ عقب
    قرمز ماشین در مه‌ی شب صبح‌های زمستانی (نور قرمز پخش‌شده در مه از نظر
    بصری واقعاً شبیه شعله/دود است، حتی برای چشم انسان). راه‌حل اینجا هم
    زمانی است، نه دقت مدل: ماشینِ عبوری فقط ۱-۲ فریم در یک نقطه دیده
    می‌شود (چون حرکت می‌کند و رد می‌شود)، ولی آتش واقعی ده‌ها فریم
    پشت‌سرهم در همان‌جا می‌ماند. پس همان _BlobTracker حالا برای خروجی
    YOLO هم اعمال می‌شود — این‌بار بدون شرط CV/رشد (چون دیگر heuristic
    رنگ نیست، مدل واقعی است)، فقط با شرط «پایداری مکانی چند فریمی» تا
    اشیاء گذری (چراغ ماشین رد‌شونده، بازتاب لحظه‌ای) فیلتر شوند.

    محدودیت شناخته‌شده: این هم‌چنان heuristic نیست ولی صد-در-صد هم نیست؛
    هیچ سیستم بینایی در همه‌ی سناریوهای دنیای واقعی خطای صفر مطلق ندارد.
    هدف واقع‌بینانه، کاهش مداوم false-positive نادر با لایه‌های دفاعی
    (مدل + تایید زمانی + در آینده احتمالاً fine-tune دوم با نمونه‌های
    واقعی صحنه‌ی خاص) است، نه یک اصلاح نهایی که همه‌چیز را یک‌جا حل کند.
    """
    SUPPORTED_LABELS = ("fire", "smoke")

    # --- آستانه‌های تایید زمانی برای حالت traditional (روی fps پایپ‌لاین ~4fps) ---
    TRACK_WINDOW = 8          # طول تاریخچه (فریم)
    MATCH_DIST = 60           # حداکثر فاصله‌ی centroid برای مچ‌کردن (px)
    MAX_MISSED = 3            # چند فریم غیبت مجاز قبل از حذف track

    FIRE_MIN_FRAMES_SEEN = 4        # حداقل تعداد دفعات دیده‌شدن برای بررسی
    FIRE_MIN_AREA_CV = 0.12         # حداقل ضریب تغییرات مساحت (نوسان/فلیکر)

    SMOKE_MIN_FRAMES_SEEN = 4
    SMOKE_MIN_GROWTH_RATIO = 1.15   # نسبت میانگین مساحت نیمه‌ی دوم به اول

    # --- آستانه‌های تایید زمانی برای حالت yolo (فقط پایداری مکانی، بدون CV/رشد) ---
    YOLO_TRACK_WINDOW = 5
    YOLO_MATCH_DIST = 80             # کمی سخاوتمندتر از رنگ، چون باکس مدل بین فریم‌ها کمی می‌لرزد
    YOLO_MAX_MISSED = 1              # اگر حتی یک فریم غیبت کند حذف شود (شیء گذری معمولاً برنمی‌گردد)
    YOLO_MIN_FRAMES_SEEN = 3         # حدوداً ۰.۵-۱ ثانیه پایداری لازم قبل از تایید

    def _load_model(self):
        self.mode = self.config.get("fire_detection_mode", "traditional")
        self._last_result = DetectionResult()

        # آستانه‌های سنتی
        self.fire_lower1 = np.array([0, 50, 50])
        self.fire_upper1 = np.array([10, 255, 255])
        self.fire_lower2 = np.array([170, 50, 50])
        self.fire_upper2 = np.array([180, 255, 255])
        self.min_fire_area = 500  # در تصویر 320x240

        if self.mode == "yolo":
            self._device = self.config.get("yolo_device", "cpu")
            model_path = self.config.get("fire_yolo_model", "fire.pt")
            try:
                self._model = _get_cached_model(model_path, self._device)
                logger.info(f"Fire YOLO مدل بارگذاری شد (اشتراکی): {model_path} [{self._device}]")
                self._yolo_fire_tracker = _BlobTracker(
                    self.YOLO_MATCH_DIST, self.YOLO_MAX_MISSED, self.YOLO_TRACK_WINDOW)
                self._yolo_smoke_tracker = _BlobTracker(
                    self.YOLO_MATCH_DIST, self.YOLO_MAX_MISSED, self.YOLO_TRACK_WINDOW)
            except Exception as e:
                logger.warning(f"YOLO برای آتش در دسترس نیست، fallback به سنتی: {e}")
                self.mode = "traditional"
                self._model = None

        if self.mode != "yolo":
            # برای تشخیص حرکت (دود)
            self.bg_sub = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50, detectShadows=False)
            self._model = None
            self._fire_tracker = _BlobTracker(self.MATCH_DIST, self.MAX_MISSED, self.TRACK_WINDOW)
            self._smoke_tracker = _BlobTracker(self.MATCH_DIST, self.MAX_MISSED, self.TRACK_WINDOW)

    def run(self, frame: np.ndarray) -> DetectionResult:
        t0 = time.monotonic()
        detections = []

        if self.mode == "yolo" and self._model:
            detections = self._run_yolo(frame)
        else:
            detections = self._run_traditional(frame)

        self._last_result = DetectionResult(detections, (time.monotonic() - t0) * 1000)
        return self._last_result

    def _run_yolo(self, frame):
        with _INFERENCE_LOCK:
            results = self._model(frame, verbose=False, device=self._device)[0]

        fire_candidates, smoke_candidates = [], []
        conf_lookup = {}
        for box in results.boxes:
            cls_id = int(box.cls[0])
            # Fix: قبلاً این‌جا فرض ثابت "0=fire, 1=smoke" hardcode شده بود.
            # این فرض فقط تصادفاً درست است اگر مدل دقیقاً با همین ترتیب
            # آموزش دیده باشد. دیتاست‌های عمومی fire/smoke (مثل D-Fire)
            # لزوماً همین ترتیب را ندارند (مثلاً D-Fire معمولاً برعکس:
            # 0=smoke, 1=fire). به‌جای حدس ثابت، از خودِ model.names که
            # ultralytics موقع بارگذاری best.pt از data.yaml آموزش می‌خواند
            # استفاده می‌کنیم — همیشه با هر مدلی که جایگزین شود درست است.
            label = self._model.names.get(cls_id, f"class_{cls_id}")
            if label not in ("fire", "smoke"):
                # کلاس ناشناخته (مثلاً مدلی با کلاس‌های دیگر) — نادیده گرفته می‌شود
                continue
            conf = float(box.conf[0])
            if conf < self.confidence_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bbox = (x1, y1, x2 - x1, y2 - y1)
            conf_lookup[bbox] = conf
            (fire_candidates if label == "fire" else smoke_candidates).append(bbox)

        # تایید زمانی (پایداری مکانی چند فریمی) — فیلتر اشیاء گذری مثل
        # چراغ عقب ماشینی که در مه از جلوی دوربین رد می‌شود؛ آتش/دود واقعی
        # ساکن می‌ماند و در فریم‌های بعدی هم در همان‌جا دیده می‌شود.
        out = []
        for label, tracker, candidates in (
            ("fire", self._yolo_fire_tracker, fire_candidates),
            ("smoke", self._yolo_smoke_tracker, smoke_candidates),
        ):
            matched = tracker.update(candidates)
            for track in matched:
                if track.frames_seen < self.YOLO_MIN_FRAMES_SEEN:
                    continue
                conf = conf_lookup.get(track.bbox, self.confidence_threshold)
                out.append(Detection(label, conf, track.bbox,
                                      meta={"method": "yolo+persistence", "frames_seen": track.frames_seen}))
        return out

    @staticmethod
    def _area_cv(areas: deque) -> float:
        """ضریب تغییرات (std/mean) مساحت در طول تاریخچه — معیار فلیکر."""
        arr = np.asarray(areas, dtype=np.float32)
        mean = arr.mean()
        if mean <= 0:
            return 0.0
        return float(arr.std() / mean)

    @staticmethod
    def _growth_ratio(areas: deque) -> float:
        """نسبت میانگین نیمه‌ی دوم به نیمه‌ی اول تاریخچه — معیار انبساط دود."""
        arr = np.asarray(areas, dtype=np.float32)
        if len(arr) < 4:
            return 1.0
        mid = len(arr) // 2
        first_half = arr[:mid].mean()
        second_half = arr[mid:].mean()
        if first_half <= 0:
            return 1.0
        return float(second_half / first_half)

    def _run_traditional(self, frame):
        detections = []

        # ── آتش: رنگ + تایید زمانی (فلیکر) ──────────────────────────
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, self.fire_lower1, self.fire_upper1)
        mask2 = cv2.inRange(hsv, self.fire_lower2, self.fire_upper2)
        fire_mask = cv2.bitwise_or(mask1, mask2)
        fire_mask = cv2.erode(fire_mask, None, iterations=2)
        fire_mask = cv2.dilate(fire_mask, None, iterations=2)

        contours, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fire_candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_fire_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / max(h, 1)
            if 0.5 < aspect < 4.0:
                fire_candidates.append((x, y, w, h))

        matched_fire = self._fire_tracker.update(fire_candidates)
        for track in matched_fire:
            if track.frames_seen < self.FIRE_MIN_FRAMES_SEEN:
                continue
            cv = self._area_cv(track.areas)
            if cv < self.FIRE_MIN_AREA_CV:
                # نوسان کافی نیست → به‌احتمال زیاد شیء ثابت هم‌رنگ آتش است
                # (مثل بشکه‌ی نارنجی)، نه شعله‌ی واقعی
                continue
            x, y, w, h = track.bbox
            # اطمینان بر اساس شدت نوسان مقیاس می‌شود (نه یک عدد ثابت)
            conf = min(0.9, 0.55 + cv)
            detections.append(Detection("fire", conf, (x, y, w, h),
                                         meta={"method": "color+flicker", "area_cv": round(cv, 3)}))

        # ── دود: حرکت + تایید زمانی (رشد) ───────────────────────────
        gray = get_shared_gray(frame)
        fg = self.bg_sub.apply(gray)
        fg = cv2.dilate(fg, None, iterations=3)
        contours_motion, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        smoke_candidates = []
        for cnt in contours_motion:
            area = cv2.contourArea(cnt)
            if 200 < area < 3000:
                x, y, w, h = cv2.boundingRect(cnt)
                roi = gray[y:y + h, x:x + w]
                if roi.size > 0 and roi.std() < 30:
                    smoke_candidates.append((x, y, w, h))

        matched_smoke = self._smoke_tracker.update(smoke_candidates)
        for track in matched_smoke:
            if track.frames_seen < self.SMOKE_MIN_FRAMES_SEEN:
                continue
            growth = self._growth_ratio(track.areas)
            if growth < self.SMOKE_MIN_GROWTH_RATIO:
                # منبسط نمی‌شود → به‌احتمال زیاد نور/سایه‌ی متحرک است، نه دود
                continue
            x, y, w, h = track.bbox
            conf = min(0.9, 0.45 + (growth - 1.0))
            detections.append(Detection("smoke", conf, (x, y, w, h),
                                         meta={"method": "motion+growth", "growth_ratio": round(growth, 2)}))

        return detections