# tests/test_lighting_schedule.py
"""
Unit tests for LightingSchedule.
تست‌های بدون نیاز به mock — تزریق datetime مستقیم.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from datetime import datetime
from lighting.schedule import LightingSchedule


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def night_schedule():
    """بازه‌ی معمول شب: ۱۸:۰۰ تا ۰۷:۰۰"""
    return LightingSchedule(start=18, end=7)


@pytest.fixture
def day_schedule():
    """بازه‌ی روز (برای تست منطق معمول): ۰۸:۰۰ تا ۱۷:۰۰"""
    return LightingSchedule(start=8, end=17)


# ─── is_active: بازه از شب به صبح (start > end) ─────────────────────────────

class TestNightSchedule:

    def test_active_at_start_hour(self, night_schedule):
        assert night_schedule.is_active(datetime(2025, 1, 1, 18, 0)) is True

    def test_active_midnight(self, night_schedule):
        assert night_schedule.is_active(datetime(2025, 1, 1, 0, 0)) is True

    def test_active_just_before_end(self, night_schedule):
        assert night_schedule.is_active(datetime(2025, 1, 1, 6, 59)) is True

    def test_inactive_at_end_hour(self, night_schedule):
        """ساعت end دقیقاً دیگر فعال نیست"""
        assert night_schedule.is_active(datetime(2025, 1, 1, 7, 0)) is False

    def test_inactive_midday(self, night_schedule):
        assert night_schedule.is_active(datetime(2025, 1, 1, 12, 0)) is False

    def test_inactive_just_before_start(self, night_schedule):
        assert night_schedule.is_active(datetime(2025, 1, 1, 17, 59)) is False

    def test_active_at_23(self, night_schedule):
        assert night_schedule.is_active(datetime(2025, 1, 1, 23, 30)) is True


# ─── is_active: بازه‌ی روز (start < end) ───────────────────────────────────

class TestDaySchedule:

    def test_active_at_start(self, day_schedule):
        assert day_schedule.is_active(datetime(2025, 6, 1, 8, 0)) is True

    def test_active_midday(self, day_schedule):
        assert day_schedule.is_active(datetime(2025, 6, 1, 12, 0)) is True

    def test_inactive_at_end(self, day_schedule):
        assert day_schedule.is_active(datetime(2025, 6, 1, 17, 0)) is False

    def test_inactive_before_start(self, day_schedule):
        assert day_schedule.is_active(datetime(2025, 6, 1, 7, 59)) is False

    def test_inactive_after_end(self, day_schedule):
        assert day_schedule.is_active(datetime(2025, 6, 1, 20, 0)) is False


# ─── status_text ─────────────────────────────────────────────────────────────

class TestStatusText:

    def test_active_text_fa(self, night_schedule):
        text = night_schedule.status_text(lang="fa", now=datetime(2025, 1, 1, 20, 0))
        assert "فعال" in text
        assert "شب" in text

    def test_inactive_text_en(self, night_schedule):
        text = night_schedule.status_text(lang="en", now=datetime(2025, 1, 1, 10, 0))
        assert "Inactive" in text
        assert "Day" in text

    def test_remaining_time_shown(self, night_schedule):
        """باید زمان باقی‌مانده در متن وجود داشته باشد"""
        text = night_schedule.status_text(lang="en", now=datetime(2025, 1, 1, 20, 0))
        assert "h" in text  # ساعت باقی‌مانده


# ─── edge cases ──────────────────────────────────────────────────────────────

class TestEdgeCases:

    def test_same_start_end_raises_no_error(self):
        """start == end نباید crash کند"""
        sched = LightingSchedule(start=12, end=12)
        # هیچ‌وقت فعال نیست (بازه‌ی صفر)
        result = sched.is_active(datetime(2025, 1, 1, 12, 0))
        assert isinstance(result, bool)

    def test_default_schedule_uses_config(self):
        """سازنده‌ی بدون آرگومان باید از config.py بخواند"""
        from lighting.schedule import LightingSchedule
        from config import LIGHTING_START_HOUR, LIGHTING_END_HOUR
        sched = LightingSchedule()
        assert sched.start == LIGHTING_START_HOUR
        assert sched.end   == LIGHTING_END_HOUR
