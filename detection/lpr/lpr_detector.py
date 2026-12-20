# detection/lpr/lpr_detector.py
"""
LPRDetector — پلاک‌خوانی هوشمند بهینه‌شده برای ایران

Pipeline:
  فریم اصلی
      │
      ▼
  [ناحیه خودرو YOLO]
      │
      ▼
  [پیش‌پردازش تطبیقی] ← CLAHE, denoise, threshold
      │
      ├──► [EasyOCR / PaddleOCR / Tesseract]
      │
      ▼
  [parse_plate] ← اصلاح OCR + regex ایران
      │
      ▼
  [اعتبارسنجی + normalize]
      │
      ▼
  [مقایسه با لیست مجاز]

نصب:
  pip install easyocr          ← پیشنهاد اول
  pip install paddleocr        ← پیشنهاد دوم (سریع‌تر)
  pip install pytesseract      ← fallback
  pip install ultralytics      ← برای backend یولو (yolo_lpr)

در cameras.json:
  "lpr_enabled": true
  "lpr_backend": "easyocr"     ← یا "yolo_lpr" برای مدل سفارشی
  "lpr_yolo_model": "lpr_iran.pt"   ← مسیر مدل YOLO پلاک ایران
  "authorized_plates": ["12ب345-78", "11الف222-33"]

backend "yolo_lpr":
  یک مدل YOLOv8n که فقط روی تشخیص و crop پلاک ایران fine-tune شده.
  به‌جای OCR مستقیم روی کل ناحیه خودرو، YOLO ناحیه دقیق پلاک را
  تشخیص می‌دهد و سپس OCR (EasyOCR) فقط روی آن crop اجرا می‌شود.
  نتیجه: ۳-۵x سریع‌تر از OCR روی کل تصویر + دقت بالاتر.
  Dataset: https://roboflow.com/search?q=iran+license+plate
"""

import logging
import time
import threading
import numpy as np
import cv2
from .iran_plate import IranPlate, parse_plate, plates_match, normalize_text

logger = logging.getLogger(__name__)

# ─── ثابت‌های پیش‌پردازش ─────────────────────────────────────────────────────
_PLATE_ASPECT_MIN = 2.5   # نسبت عرض/ارتفاع پلاک ایران ≈ 3.7
_PLATE_ASPECT_MAX = 5.5
_UPSCALE_W        = 240   # عرض هدف crop پلاک برای OCR
_CLAHE            = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
_K_SHARP          = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])  # sharpen kernel

# ─── throttle: حداکثر یک OCR هر N ثانیه برای هر دوربین ─────────────────────
_OCR_INTERVAL = 1.5   # ثانیه


class LPRDetector:
    """
    پلاک‌خوان thread-safe برای پلاک‌های ایران.
    هر CameraUnit یک نمونه دارد.
    """

    def __init__(self, config: dict):
        self.config        = config
        self.backend       = config.get("lpr_backend",   "easyocr")
        self.enabled       = config.get("lpr_enabled",   False)
        self._lpr_yolo_model = config.get("lpr_yolo_model", "lpr_iran.pt")
        self._reader       = None
        self._yolo_lpr     = None   # مدل YOLO پلاک (فقط برای backend yolo_lpr)
        self._lock         = threading.Lock()

        # آخرین نتیجه
        self._last_plate:  IranPlate = IranPlate()
        self._last_time:   float     = 0.0

        # لیست پلاک‌های مجاز (normalize شده)
        raw_list = config.get("authorized_plates", [])
        self._authorized: set[str] = {
            normalize_text(p.replace(" ", "").replace("ایران", ""))
            for p in raw_list
        }

        if self.enabled:
            self._load_backend()

    # ─── بارگذاری backend ─────────────────────────────────────────────────────
    def _load_backend(self):
        # ─── backend: yolo_lpr — YOLO تشخیص ناحیه پلاک + EasyOCR ─────────
        if self.backend == "yolo_lpr":
            try:
                from ultralytics import YOLO as _YOLO
                import os
                model_path = self._lpr_yolo_model
                if not os.path.isabs(model_path):
                    model_path = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        model_path,
                    )
                if not os.path.exists(model_path):
                    logger.warning(
                        f"[LPR] مدل yolo_lpr در '{model_path}' یافت نشد. "
                        f"fallback به easyocr. "
                        f"برای دانلود dataset: https://roboflow.com/search?q=iran+license+plate"
                    )
                    self.backend = "easyocr"
                else:
                    self._yolo_lpr = _YOLO(model_path)
                    self._yolo_lpr.fuse()   # سرعت inference را افزایش می‌دهد
                    logger.info(f"[LPR] مدل YOLO پلاک بارگذاری شد: {model_path}")
                    # EasyOCR هم لازم است (برای خواندن متن پلاک پس از crop YOLO)
                    try:
                        import easyocr
                        self._reader = easyocr.Reader(
                            ["fa", "en"], gpu=False,
                            recognizer_network="generation2",
                        )
                        logger.info("[LPR] EasyOCR (fa+en) برای yolo_lpr بارگذاری شد.")
                        return
                    except Exception as e:
                        logger.warning(f"[LPR] EasyOCR در yolo_lpr: {e} — fallback به easyocr")
                        self.backend = "easyocr"
                        self._yolo_lpr = None
            except ImportError:
                logger.warning("[LPR] ultralytics نصب نیست: pip install ultralytics — fallback به easyocr")
                self.backend = "easyocr"
            except Exception as e:
                logger.warning(f"[LPR] yolo_lpr خطا: {e} — fallback به easyocr")
                self.backend = "easyocr"

        if self.backend == "easyocr":
            try:
                import easyocr
                # fa: فارسی، en: اعداد لاتین — هر دو لازم است
                self._reader = easyocr.Reader(
                    ["fa", "en"], gpu=False,
                    recognizer_network="generation2",
                )
                logger.info("EasyOCR (fa+en) بارگذاری شد.")
                return
            except ImportError:
                logger.warning("easyocr نصب نیست: pip install easyocr")
            except Exception as e:
                logger.warning(f"EasyOCR خطا: {e}")

        if self.backend in ("easyocr", "paddle"):  # fallback به paddle
            try:
                from paddleocr import PaddleOCR
                self._reader = PaddleOCR(
                    use_angle_cls=True,
                    lang="en",
                    show_log=False,
                    use_gpu=False,
                )
                self.backend = "paddle"
                logger.info("PaddleOCR بارگذاری شد.")
                return
            except ImportError:
                logger.warning("paddleocr نصب نیست: pip install paddleocr")
            except Exception as e:
                logger.warning(f"PaddleOCR خطا: {e}")

        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            self._reader = pytesseract
            self.backend = "tesseract"
            logger.info("Tesseract بارگذاری شد.")
            return
        except Exception:
            logger.warning("Tesseract در دسترس نیست.")

        logger.error("هیچ OCR backend نصب نیست — LPR غیرفعال شد.")
        self.enabled = False

    # ─── API اصلی ─────────────────────────────────────────────────────────────
    def read_plate(
        self,
        frame: np.ndarray,
        vehicle_bbox: tuple[int, int, int, int] | None = None,
    ) -> IranPlate:
        """
        پلاک را از فریم می‌خواند.

        vehicle_bbox: (x,y,w,h) ناحیه خودرو در فریم اصلی.
                      None → روی کل فریم اجرا می‌شود.

        throttle: اگر در فاصله _OCR_INTERVAL ثانیه قبلاً خوانده شده،
                  آخرین نتیجه را برمی‌گرداند (صرفه‌جویی CPU).
        """
        if not self.enabled or self._reader is None:
            return IranPlate()

        now = time.monotonic()
        with self._lock:
            if now - self._last_time < _OCR_INTERVAL:
                return self._last_plate

        # crop ناحیه خودرو
        if vehicle_bbox:
            x, y, w, h = vehicle_bbox
            pad = int(max(w, h) * 0.05)
            fh, fw = frame.shape[:2]
            crop = frame[
                max(0, y - pad): min(fh, y + h + pad),
                max(0, x - pad): min(fw, x + w + pad),
            ]
        else:
            crop = frame

        if crop.size == 0:
            return IranPlate()

        # پیدا کردن ناحیه پلاک در crop خودرو
        plate_crop = self._locate_plate(crop)
        if plate_crop is None:
            plate_crop = crop   # fallback: OCR روی کل ناحیه خودرو

        # پیش‌پردازش + OCR
        processed  = self._preprocess(plate_crop)
        raw_text   = self._run_ocr(processed)
        plate      = parse_plate(raw_text)

        with self._lock:
            self._last_plate = plate
            self._last_time  = now

        if plate.valid:
            logger.info(f"پلاک خوانده شد: {plate.formatted} (raw: {raw_text!r})")
        else:
            logger.debug(f"پلاک نامعتبر: {raw_text!r}")

        return plate

    # ─── یافتن ناحیه پلاک (YOLO یا contour) ────────────────────────────────
    def _locate_plate(self, vehicle_crop: np.ndarray) -> np.ndarray | None:
        """
        در داخل crop خودرو، ناحیه پلاک را پیدا می‌کند.
        اگر _yolo_lpr موجود باشد: YOLO inference (دقیق‌تر و سریع‌تر).
        وگرنه: contour-based fallback.
        بر اساس نسبت ابعاد پلاک ایران (≈3.7:1) و موقعیت معمول (پایین خودرو).
        """
        # ─── روش ۱: YOLO (اگر مدل بارگذاری شده باشد) ──────────────────
        if self._yolo_lpr is not None:
            try:
                results = self._yolo_lpr(vehicle_crop, verbose=False, conf=0.4)
                if results and len(results[0].boxes):
                    # بزرگ‌ترین bbox را انتخاب کن (اگر چند پلاک باشد)
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    best  = boxes[areas.argmax()].astype(int)
                    x1, y1, x2, y2 = best
                    pad = 4
                    h, w = vehicle_crop.shape[:2]
                    crop = vehicle_crop[
                        max(0, y1 - pad): min(h, y2 + pad),
                        max(0, x1 - pad): min(w, x2 + pad),
                    ]
                    if crop.size > 0:
                        return crop
            except Exception as e:
                logger.debug(f"[LPR] YOLO locate خطا: {e} — fallback به contour")
        gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # edge detection
        edges = cv2.Canny(blur, 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))

        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:20]

        h_crop, w_crop = vehicle_crop.shape[:2]
        best_crop = None
        best_score = 0.0

        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w < 40 or h < 10:
                continue

            aspect = w / max(h, 1)
            if not (_PLATE_ASPECT_MIN <= aspect <= _PLATE_ASPECT_MAX):
                continue

            # پلاک باید در نیمه پایین خودرو باشد
            center_y = y + h / 2
            if center_y < h_crop * 0.3:
                continue

            # امتیاز: نزدیکی به نسبت ابعاد ایده‌آل + اندازه بزرگ‌تر بهتر
            ideal_aspect = 3.7
            score = (1.0 - abs(aspect - ideal_aspect) / ideal_aspect) * w * h
            if score > best_score:
                best_score = score
                pad = 4
                best_crop = vehicle_crop[
                    max(0, y-pad): y+h+pad,
                    max(0, x-pad): x+w+pad,
                ]

        return best_crop if best_score > 0 else None

    # ─── پیش‌پردازش ──────────────────────────────────────────────────────────
    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """
        پیش‌پردازش تطبیقی برای OCR پلاک ایران.
        بهینه برای:
          - تصاویر دوربین IR (شب)
          - زوایای مختلف (perspective)
          - روشنایی نامتناسب
        """
        # ۱. بزرگ‌نمایی به عرض هدف
        h, w = img.shape[:2]
        if w < _UPSCALE_W:
            scale = _UPSCALE_W / w
            img   = cv2.resize(img, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_CUBIC)

        # ۲. grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) \
               if len(img.shape) == 3 else img.copy()

        # ۳. denoise — مهم برای تصاویر IR شب
        gray = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7,
                                         searchWindowSize=21)

        # ۴. CLAHE — تنظیم کنتراست محلی
        gray = _CLAHE.apply(gray)

        # ۵. sharpen
        gray = cv2.filter2D(gray, -1, _K_SHARP)
        gray = np.clip(gray, 0, 255).astype(np.uint8)

        # ۶. آستانه‌گذاری — Otsu برای انعطاف
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # ۷. morphological cleanup
        k = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)

        return binary

    # ─── اجرای OCR ───────────────────────────────────────────────────────────
    def _run_ocr(self, img: np.ndarray) -> str:
        try:
            if self.backend == "easyocr":
                results = self._reader.readtext(
                    img,
                    detail=1,
                    paragraph=False,
                    # محدود کردن به کاراکترهای پلاک ایران + اعداد
                    allowlist="0123456789ابپتجچحخدرزژسصطعفقکگلمنوهی الف",
                )
                if not results:
                    return ""
                # ترکیب همه بخش‌های متن (پلاک ممکن است دو خط باشد)
                texts = sorted(results, key=lambda r: r[0][0][0])  # چپ به راست
                return " ".join(r[1] for r in texts)

            elif self.backend == "paddle":
                results = self._reader.ocr(img, cls=False)
                if not results or not results[0]:
                    return ""
                texts = sorted(results[0], key=lambda r: r[0][0][0])
                return " ".join(r[1][0] for r in texts)

            elif self.backend == "tesseract":
                import pytesseract
                # تنظیم Tesseract برای پلاک
                cfg = (
                    "--psm 7 "                   # یک خط متن
                    "-c tessedit_char_whitelist="
                    "0123456789"
                    "ابپتجچحخدرزژسصطعفقکگلمنوهی "
                )
                return pytesseract.image_to_string(img, lang="fas+eng", config=cfg)

        except Exception as e:
            logger.error(f"خطا در OCR: {e}")
        return ""

    # ─── اعتبارسنجی ──────────────────────────────────────────────────────────
    def is_authorized(self, plate: IranPlate) -> bool:
        """
        بررسی مجاز بودن پلاک.
        از normalize برای تحمل اختلافات جزئی OCR استفاده می‌کند.
        """
        if not plate.valid:
            return False
        compact = normalize_text(plate.compact.replace("-", ""))
        for auth in self._authorized:
            if plates_match(compact, auth):
                return True
        return False

    def add_authorized(self, plate_text: str):
        """افزودن پلاک به لیست سفید در حین اجرا."""
        normalized = normalize_text(plate_text.replace(" ", "").replace("ایران", ""))
        self._authorized.add(normalized)

    def remove_authorized(self, plate_text: str):
        normalized = normalize_text(plate_text.replace(" ", "").replace("ایران", ""))
        self._authorized.discard(normalized)

    # ─── properties ──────────────────────────────────────────────────────────
    @property
    def last_plate(self) -> IranPlate:
        with self._lock:
            return self._last_plate

    @property
    def last_plate_text(self) -> str:
        return self._last_plate.formatted if self._last_plate.valid else ""
