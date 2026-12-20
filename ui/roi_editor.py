# ui/roi_editor.py
from kivy.uix.popup import Popup
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.graphics import Color, Line
from config import DISPLAY_WIDTH, DISPLAY_HEIGHT
import cv2
import numpy as np

class ROIDrawPopup(Popup):
    def __init__(self, cam_id, frame_getter, on_save, initial_polygon=None, **kw):
        super().__init__(**kw)
        self.cam_id = cam_id
        self.frame_getter = frame_getter
        self.on_save = on_save
        self.initial_polygon = initial_polygon or []  # نقاط ذخیره‌شده
        self.points = self.initial_polygon.copy()  # شروع با نقاط موجود
        self.title = "ناحیه‌ی نفوذ را رسم کنید (کلیک برای نقطه، دوبارکلیک برای بستن)"
        self.size_hint = (0.9, 0.9)

        layout = BoxLayout(orientation="vertical")
        self.image = Image()
        layout.add_widget(self.image)

        btn_box = BoxLayout(size_hint_y=None, height=50)
        btn_save = Button(text="ذخیره", on_press=self.save)
        btn_clear = Button(text="پاک کردن", on_press=self.clear)
        btn_close = Button(text="بستن", on_press=self.dismiss)
        btn_box.add_widget(btn_save)
        btn_box.add_widget(btn_clear)
        btn_box.add_widget(btn_close)
        layout.add_widget(btn_box)

        self.content = layout
        self.bind(on_open=self.on_open)

    def on_open(self, *args):
        # گرفتن یک فریم از دوربین
        frame = self.frame_getter(self.cam_id)
        if frame is not None:
            buf = cv2.flip(frame, 0).tobytes()
            from kivy.graphics.texture import Texture
            tex = Texture.create(size=(frame.shape[1], frame.shape[0]), colorfmt='bgr')
            tex.blit_buffer(buf, colorfmt='bgr', bufferfmt='ubyte')
            self.image.texture = tex

        self.image.bind(on_touch_down=self.on_click)
        self.image.bind(on_touch_up=self.on_release)

        # اگر نقاط اولیه وجود دارد، رسم کن
        if self.points:
            self.redraw()

    def on_click(self, instance, touch):
        if not self.image.collide_point(*touch.pos):
            return
        # تبدیل مختصات کلیک به مختصات واقعی (DISPLAY_WIDTH x DISPLAY_HEIGHT)
        # نسبت اندازه ویجت به اندازه واقعی
        img_w = self.image.width
        img_h = self.image.height
        if img_w <= 0 or img_h <= 0:
            return
        nx = touch.x / img_w
        ny = 1 - (touch.y / img_h)  # وارونگی Y
        px = int(nx * DISPLAY_WIDTH)
        py = int(ny * DISPLAY_HEIGHT)
        # محدود کردن به محدوده
        px = max(0, min(px, DISPLAY_WIDTH))
        py = max(0, min(py, DISPLAY_HEIGHT))
        self.points.append((px, py))
        self.redraw()

    def redraw(self):
        self.image.canvas.after.clear()
        # نکته: img_w/img_h قبل از هر شرطی محاسبه می‌شوند چون در پایین تابع
        # (رسم دایره‌ی نقاط) هم لازم هستند — حتی وقتی فقط یک نقطه ثبت شده باشد.
        # باگ قبلی: وقتی len(points) == 1 بود، این دو متغیر هرگز تعریف نمی‌شدند
        # و خط بعدی (رسم دایره) با NameError کرش می‌کرد.
        img_w = self.image.width
        img_h = self.image.height
        if img_w <= 0 or img_h <= 0:
            return
        if len(self.points) >= 2:
            with self.image.canvas.after:
                Color(1, 0, 0, 0.7)
                for i in range(len(self.points)-1):
                    x1, y1 = self.points[i]
                    x2, y2 = self.points[i+1]
                    # تبدیل به مختصات ویجت
                    px1 = (x1 / DISPLAY_WIDTH) * img_w
                    py1 = (1 - y1 / DISPLAY_HEIGHT) * img_h
                    px2 = (x2 / DISPLAY_WIDTH) * img_w
                    py2 = (1 - y2 / DISPLAY_HEIGHT) * img_h
                    Line(points=[px1, py1, px2, py2], width=2)
                if len(self.points) > 2:
                    x1, y1 = self.points[-1]
                    x2, y2 = self.points[0]
                    px1 = (x1 / DISPLAY_WIDTH) * img_w
                    py1 = (1 - y1 / DISPLAY_HEIGHT) * img_h
                    px2 = (x2 / DISPLAY_WIDTH) * img_w
                    py2 = (1 - y2 / DISPLAY_HEIGHT) * img_h
                    Line(points=[px1, py1, px2, py2], width=2)
        # نمایش نقاط به صورت دایره
        with self.image.canvas.after:
            Color(0, 1, 0, 0.8)
            for (x, y) in self.points:
                px = (x / DISPLAY_WIDTH) * img_w
                py = (1 - y / DISPLAY_HEIGHT) * img_h
                Line(circle=(px, py, 4), width=2)

    def on_release(self, instance, touch):
        if touch.is_double_tap:
            self.save(None)

    def save(self, *args):
        if len(self.points) < 3:
            return
        self.on_save(self.points)
        self.dismiss()

    def clear(self, *args):
        self.points = []
        self.image.canvas.after.clear()