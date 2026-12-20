# tests/test_camera_store.py
"""
Unit tests for camera_store — validate_roi_polygon, add_camera, update_camera.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from camera_store import validate_roi_polygon, add_camera, update_camera


# ─── validate_roi_polygon ────────────────────────────────────────────────────

class TestValidateRoiPolygon:

    def test_empty_polygon_is_valid(self):
        """پولیگون خالی = غیرفعال — باید مجاز باشد"""
        valid, msg = validate_roi_polygon([])
        assert valid is True

    def test_three_valid_points(self):
        pts = [[100, 100], [700, 100], [400, 400]]
        valid, msg = validate_roi_polygon(pts)
        assert valid is True
        assert msg == ""

    def test_four_valid_points(self):
        pts = [[50, 50], [750, 50], [750, 430], [50, 430]]
        valid, msg = validate_roi_polygon(pts)
        assert valid is True

    def test_two_points_rejected(self):
        pts = [[100, 100], [700, 100]]
        valid, msg = validate_roi_polygon(pts)
        assert valid is False
        assert "۳" in msg  # پیام باید به حداقل ۳ نقطه اشاره کند

    def test_one_point_rejected(self):
        valid, msg = validate_roi_polygon([[100, 100]])
        assert valid is False

    def test_x_out_of_bounds(self):
        pts = [[100, 100], [900, 100], [400, 400]]  # x=900 خارج از 800
        valid, msg = validate_roi_polygon(pts, width=800, height=480)
        assert valid is False
        assert "x" in msg.lower() or "900" in msg

    def test_y_out_of_bounds(self):
        pts = [[100, 100], [700, 100], [400, 500]]  # y=500 خارج از 480
        valid, msg = validate_roi_polygon(pts, width=800, height=480)
        assert valid is False

    def test_negative_x_rejected(self):
        pts = [[-10, 100], [700, 100], [400, 400]]
        valid, msg = validate_roi_polygon(pts)
        assert valid is False

    def test_tuple_points_accepted(self):
        """نقاط tuple هم باید قبول شوند"""
        pts = [(100, 100), (700, 100), (400, 400)]
        valid, msg = validate_roi_polygon(pts)
        assert valid is True

    def test_non_numeric_point_rejected(self):
        pts = [[100, 100], ["a", 200], [400, 400]]
        valid, msg = validate_roi_polygon(pts)
        assert valid is False

    def test_custom_dimensions(self):
        """تست با ابعاد سفارشی"""
        pts = [[50, 50], [150, 50], [100, 150]]
        valid, _ = validate_roi_polygon(pts, width=200, height=200)
        assert valid is True

    def test_boundary_values_valid(self):
        """نقاط دقیقاً روی مرز (x=0, y=0) باید مجاز باشند"""
        pts = [[0, 0], [799, 0], [400, 479]]
        valid, _ = validate_roi_polygon(pts, width=800, height=480)
        assert valid is True


# ─── add_camera با roi_polygon نامعتبر ──────────────────────────────────────

class TestAddCameraWithInvalidRoi:

    def test_invalid_roi_cleared_on_add(self):
        """اگر roi_polygon نامعتبر باشد، باید خودکار پاک شود"""
        cameras = {}
        cameras, new_id = add_camera(
            cameras,
            name_fa="تست", name_en="Test",
            channel=1, detection_type="person",
            gpio_pin=17, light_duration=120,
            roi_polygon=[[100, 100]],  # فقط ۱ نقطه — نامعتبر
            intrusion_enabled=True,
        )
        assert cameras[new_id]["roi_polygon"] == []
        assert cameras[new_id]["intrusion_enabled"] is False

    def test_valid_roi_kept_on_add(self):
        cameras = {}
        roi = [[100, 100], [700, 100], [400, 400]]
        cameras, new_id = add_camera(
            cameras,
            name_fa="تست", name_en="Test",
            channel=1, detection_type="person",
            gpio_pin=17, light_duration=120,
            roi_polygon=roi,
            intrusion_enabled=True,
        )
        assert cameras[new_id]["roi_polygon"] == roi
        assert cameras[new_id]["intrusion_enabled"] is True


# ─── update_camera با roi_polygon نامعتبر ────────────────────────────────────

class TestUpdateCameraWithInvalidRoi:

    def test_invalid_roi_cleared_on_update(self):
        cameras = {1: {"roi_polygon": [], "intrusion_enabled": False}}
        cameras = update_camera(cameras, 1, roi_polygon=[[5, 5]])  # فقط ۱ نقطه
        assert cameras[1]["roi_polygon"] == []

    def test_valid_roi_kept_on_update(self):
        cameras = {1: {"roi_polygon": [], "intrusion_enabled": False}}
        new_roi = [[10, 10], [200, 10], [100, 200]]
        cameras = update_camera(cameras, 1, roi_polygon=new_roi, intrusion_enabled=True)
        assert cameras[1]["roi_polygon"] == new_roi
        assert cameras[1]["intrusion_enabled"] is True
