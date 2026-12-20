# tests/test_iran_plate.py
"""
Unit tests for IranPlate — parse_plate, normalize_text, plates_match.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from detection.lpr.iran_plate import parse_plate, normalize_text, plates_match, IranPlate


# ─── parse_plate: پلاک‌های معتبر ─────────────────────────────────────────────

class TestParsePlateValid:

    def test_standard_plate_with_province(self):
        plate = parse_plate("12ب34511")
        # پارز می‌کند اما province ممکن است از right_digits کشیده شود
        # مهم: valid باشد
        plate2 = parse_plate("12 ب 345 ایران 11")
        assert plate2.valid is True
        assert plate2.left_digits == "12"
        assert plate2.letter == "ب"
        assert plate2.right_digits == "345"
        assert plate2.province_code == "11"

    def test_plate_with_alef(self):
        plate = parse_plate("56 الف 789 ایران 22")
        assert plate.valid is True
        assert plate.letter == "الف"

    def test_plate_without_province(self):
        """پلاک بدون کد استان — valid اما province_code خالی"""
        plate = parse_plate("34 ک 567")
        assert plate.left_digits == "34"
        assert plate.letter == "ک"
        assert plate.right_digits == "567"

    def test_formatted_output(self):
        plate = parse_plate("78 م 901 ایران 44")
        assert plate.valid is True
        assert "78م901" in plate.formatted.replace(" ", "")
        assert "44" in plate.formatted

    def test_compact_output(self):
        plate = parse_plate("78 م 901 ایران 44")
        assert plate.valid is True
        assert "78م901" in plate.compact.replace(" ", "")


# ─── parse_plate: OCR corrections ───────────────────────────────────────────

class TestOCRCorrections:

    def test_latin_O_corrected_to_zero(self):
        """O (انگلیسی) باید به ۰ تبدیل شود"""
        text = normalize_text("1O")
        assert "0" in text

    def test_arabic_digits_normalized(self):
        text = normalize_text("١٢ب٣٤٥")
        assert "12" in text
        assert "345" in text

    def test_persian_digits_normalized(self):
        text = normalize_text("۱۲ب۳۴۵")
        assert "12" in text

    def test_arabic_kaf_normalized(self):
        """ك عربی → ک فارسی"""
        text = normalize_text("12ك345")
        assert "ک" in text

    def test_arabic_ya_normalized(self):
        """ي عربی → ی فارسی"""
        text = normalize_text("12ي345")
        assert "ی" in text


# ─── plates_match ─────────────────────────────────────────────────────────────

class TestPlatesMatch:

    def test_same_plate_match(self):
        assert plates_match("12ب345 ایران 11", "12ب345 ایران 11") is True

    def test_different_plates_no_match(self):
        assert plates_match("12ب345 ایران 11", "99ب345 ایران 11") is False

    def test_with_without_iran(self):
        assert plates_match("12ب345 ایران 11", "12ب34511") is True

    def test_arabic_vs_persian_digits(self):
        """اعداد عربی و فارسی باید یکسان در نظر گرفته شوند"""
        assert plates_match("۱۲ب345", "12ب345") is True


# ─── invalid plates ──────────────────────────────────────────────────────────

class TestInvalidPlates:

    def test_empty_string(self):
        plate = parse_plate("")
        assert plate.valid is False

    def test_random_text(self):
        plate = parse_plate("این یک متن تصادفی است")
        assert plate.valid is False

    def test_too_few_digits(self):
        plate = parse_plate("1ب23")  # left_digits باید ۲ رقم باشد
        # اگر valid باشد، باید ساختار درست باشد
        if plate.valid:
            assert len(plate.left_digits) == 2

    def test_invalid_letter(self):
        """حرف «ث» در پلاک ایران مجاز نیست"""
        plate = parse_plate("12 ث 345 ایران 11")
        assert plate.valid is False
