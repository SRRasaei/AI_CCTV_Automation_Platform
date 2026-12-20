# camera/intrusion_filter.py
import cv2
import numpy as np

def filter_by_polygon(detections: list, polygon_points: list, display_w: int = 800, display_h: int = 480):
    """
    تشخیص‌هایی که مرکز یا پایین آن‌ها خارج از چندضلعی باشد را حذف می‌کند.
    polygon_points باید در مختصات نمایش (800x480) باشد.
    """
    if not polygon_points or len(polygon_points) < 3:
        return detections  # بدون فیلتر

    polygon = np.array(polygon_points, dtype=np.int32)
    filtered = []
    for det in detections:
        x, y, w, h = det.bbox
        # نقطه‌ی پایین-مرکز (معمولاً پای فرد یا خودرو روی زمین)
        cx = x + w // 2
        cy = y + h  # پایین bounding box
        # بررسی داخل بودن
        inside = cv2.pointPolygonTest(polygon, (cx, cy), False) >= 0
        if inside:
            filtered.append(det)
        else:
            # اگر خارج بود، ولی برای DEBUG می‌توان لاگ کرد
            pass
    return filtered