# tracking/centroid_tracker.py
"""
CentroidTracker — ردیابی اشیاء با استفاده از مراکز ثقل و فاصله‌ی اقلیدسی.

این پیاده‌سازی جایگزین نسخه‌ی مبتنی بر scipy شده است و با استفاده از NumPy
ماتریس فاصله را محاسبه می‌کند. برای کارایی در Raspberry Pi بهینه شده است.

ویژگی‌ها:
  - شمارش ورود/خروج با خط فرضی (line_y)
  - حذف اشیاء ناپدیدشده پس از max_disappeared فریم
  - تطابق اشیاء با فاصله‌ی حداکثر (max_distance)
"""

import numpy as np
import time
import logging

logger = logging.getLogger(__name__)


class CentroidTracker:
    """
    ردیاب مرکز ثقل برای شمارش افراد و اشیاء متحرک.

    پارامترها:
        max_disappeared: حداکثر تعداد فریم‌های متوالی که یک شیء ناپدید می‌شود
                         قبل از حذف از ردیابی (پیش‌فرض: 15)
        max_distance: حداکثر فاصله‌ی اقلیدسی برای تطابق یک شیء با مرکز جدید
                      (پیش‌فرض: 50 پیکسل)
    """

    def __init__(self, max_disappeared: int = 15, max_distance: int = 50):
        self.next_object_id = 0
        self.objects = {}           # object_id -> (x, y) centroid
        self.disappeared = {}       # object_id -> تعداد فریم‌های ناپدید
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

        # آمار شمارش
        self.count_in = 0           # تعداد ورودی‌ها
        self.count_out = 0          # تعداد خروجی‌ها
        self.inside_count = 0       # تعداد اشیاء داخل صحنه
        self.line_y = 240           # موقعیت خط شمارش (در مختصات فریم تشخیص)

        self._total_objects_seen = 0  # تعداد کل اشیاء ردیابی‌شده (برای debug)

    def _compute_distance_matrix(self, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
        """
        محاسبه‌ی ماتریس فاصله‌ی اقلیدسی بین دو مجموعه نقطه بدون scipy.

        Args:
            pts1: آرایه‌ی (N, 2) از نقاط
            pts2: آرایه‌ی (M, 2) از نقاط

        Returns:
            ماتریس (N, M) از فواصل اقلیدسی
        """
        # استفاده از broadcasting برای محاسبه‌ی اختلاف همه‌ی جفت‌ها
        # diff.shape = (N, M, 2)
        diff = pts1[:, np.newaxis, :] - pts2[np.newaxis, :, :]
        # محاسبه‌ی ریشه‌ی مربعات
        return np.sqrt(np.sum(diff ** 2, axis=2))

    def update(self, centroids: list[tuple]) -> dict:
        """
        به‌روزرسانی ردیاب با مراکز جدید.

        Args:
            centroids: لیستی از تاپل‌های (x, y) مراکز اشیاء در فریم فعلی

        Returns:
            دیکشنری object_id -> centroid (x, y) برای اشیاء فعال
        """
        # اگر هیچ مرکزی دریافت نشد، همه‌ی اشیاء را ناپدید شده در نظر بگیر
        if len(centroids) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self._deregister(obj_id)
            return self.objects

        # اگر هیچ شیء ردیابی‌شده‌ای وجود ندارد، همه‌ی مراکز را ثبت کن
        if len(self.objects) == 0:
            for c in centroids:
                self._register(c)
            self.inside_count = len(self.objects)
            return self.objects

        # ─── مرحله‌ی تطابق ──────────────────────────────────────────────
        object_ids = list(self.objects.keys())
        object_centroids = np.array(list(self.objects.values()))
        centroids_np = np.array(centroids)

        # محاسبه‌ی ماتریس فاصله
        D = self._compute_distance_matrix(object_centroids, centroids_np)

        # مرتب‌سازی سطرها بر اساس کمترین فاصله
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for row, col in zip(rows, cols):
            # اگر قبلاً استفاده شده، رد کن
            if row in used_rows or col in used_cols:
                continue

            # اگر فاصله بیش از حد مجاز است، رد کن
            if D[row, col] > self.max_distance:
                continue

            # تطابق پیدا شد
            obj_id = object_ids[row]
            old_c = self.objects[obj_id]
            new_c = tuple(centroids_np[col])

            # ── شمارش عبور از خط ──
            if old_c[1] < self.line_y <= new_c[1]:
                self.count_in += 1
                logger.debug(f"Object {obj_id} entered: {old_c[1]} -> {new_c[1]}")
            elif old_c[1] >= self.line_y > new_c[1]:
                self.count_out += 1
                logger.debug(f"Object {obj_id} exited: {old_c[1]} -> {new_c[1]}")

            # به‌روزرسانی موقعیت و بازنشانی ناپدیدشدگی
            self.objects[obj_id] = new_c
            self.disappeared[obj_id] = 0
            used_rows.add(row)
            used_cols.add(col)

        # ─── اشیاء قدیمی که تطابق نداشتند ──────────────────────────────
        for row in range(D.shape[0]):
            if row not in used_rows:
                obj_id = object_ids[row]
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self._deregister(obj_id)

        # ─── اشیاء جدید ──────────────────────────────────────────────────
        for col in range(D.shape[1]):
            if col not in used_cols:
                self._register(tuple(centroids_np[col]))

        self.inside_count = len(self.objects)
        return self.objects

    def _register(self, centroid: tuple):
        """ثبت یک شیء جدید با مرکز داده‌شده."""
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1
        self._total_objects_seen += 1
        logger.debug(f"Object {self.next_object_id - 1} registered at {centroid}")

    def _deregister(self, obj_id: int):
        """حذف یک شیء از ردیابی."""
        if obj_id in self.objects:
            del self.objects[obj_id]
        if obj_id in self.disappeared:
            del self.disappeared[obj_id]
        logger.debug(f"Object {obj_id} deregistered (disappeared too long)")

    def reset_stats(self):
        """بازنشانی آمار شمارش (برای استفاده در شرایط خاص)."""
        self.count_in = 0
        self.count_out = 0
        self.inside_count = 0
        # توجه: اشیاء فعلی پاک نمی‌شوند، فقط آمار صفر می‌شود

    def get_stats(self) -> dict:
        """دریافت آمار جاری به‌صورت دیکشنری."""
        return {
            "inside": self.inside_count,
            "entered": self.count_in,
            "exited": self.count_out,
            "total_seen": self._total_objects_seen,
            "active_objects": len(self.objects),
        }

    @property
    def active_objects(self) -> int:
        """تعداد اشیاء فعال در حال ردیابی."""
        return len(self.objects)

    @property
    def all_centroids(self) -> list:
        """لیست مراکز تمام اشیاء فعال."""
        return list(self.objects.values())

    def __repr__(self) -> str:
        return (f"CentroidTracker(active={len(self.objects)}, "
                f"in={self.count_in}, out={self.count_out}, "
                f"inside={self.inside_count})")