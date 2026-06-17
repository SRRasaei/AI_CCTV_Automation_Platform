# main.py

import os
import logging
import cv2

from kivy.app import App
from kivy.uix.image import Image
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.scrollview import ScrollView
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.uix.spinner import Spinner
from kivy.uix.popup import Popup
from kivy.graphics.texture import Texture
from kivy.clock import Clock
from kivy.core.text import LabelBase

from config import DISPLAY_WIDTH, DISPLAY_HEIGHT, DEFAULT_LANGUAGE
from camera import CameraUnit
from lighting import get_lighting_status_text
from camera_names import load_cameras, save_cameras, add_camera, remove_camera, get_name
from network_config import (load_network, save_network, build_rtsp_url,
                             RTSP_TEMPLATES, TEMPLATE_NAMES, get_template_path)
from utils import fa

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# ─── فونت ───
SYSTEM_FONTS = [
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\times.ttf",
]

def find_system_font():
    for p in SYSTEM_FONTS:
        if os.path.exists(p):
            return p
    return None

FONT_PATH = find_system_font()
if FONT_PATH:
    LabelBase.register(name="SysFont", fn_regular=FONT_PATH)
    KIVY_FONT = "SysFont"
    import utils.persian_text as _pt
    _pt._FONT_PATH = FONT_PATH
else:
    KIVY_FONT = "Roboto"


# ─── helpers ───
def F(text): return fa(text) if text else ""

def lbl(text, fs=14, color=(1,1,1,1), h=32, **kw):
    return Label(text=text, font_name=KIVY_FONT, font_size=fs,
                 color=color, size_hint_y=None, height=h,
                 halign="right", valign="middle", **kw)

def inp(hint="", text="", rtl=False, pw=False):
    return TextInput(
        hint_text=hint, text=text, password=pw,
        font_name=KIVY_FONT, font_size=14,
        multiline=False, write_tab=False,
        size_hint_y=None, height=40, padding=[8, 8],
        halign="right" if rtl else "left",
    )

def btn(text, color=(0.25,0.25,0.25,1), w=None, h=None, **kw):
    kw.setdefault("font_size", 14)
    b = Button(text=text, font_name=KIVY_FONT,
               background_color=color, **kw)
    if w: b.size_hint_x = None; b.width = w
    if h: b.size_hint_y = None; b.height = h
    return b


# ─── ویجت‌های دوزبانه ───
class FaLabel(Label):
    def __init__(self, fa_text="", en_text="", lang="fa", **kw):
        self._fa, self._en = fa_text, en_text
        kw.setdefault("font_name", KIVY_FONT)
        kw.setdefault("font_size", 14)
        super().__init__(text=F(fa_text) if lang=="fa" else en_text, **kw)
    def set_lang(self, lang):
        self.text = F(self._fa) if lang=="fa" else self._en
    def set_texts(self, fa_text, en_text, lang):
        self._fa, self._en = fa_text, en_text
        self.set_lang(lang)

class FaButton(Button):
    def __init__(self, fa_text="", en_text="", lang="fa", **kw):
        self._fa, self._en = fa_text, en_text
        kw.setdefault("font_name", KIVY_FONT)
        kw.setdefault("font_size", 14)
        super().__init__(text=F(fa_text) if lang=="fa" else en_text, **kw)
    def set_lang(self, lang):
        self.text = F(self._fa) if lang=="fa" else self._en



# ══════════════════════════════════════════════
# تایید حذف
# ══════════════════════════════════════════════
class ConfirmDeletePopup(Popup):
    def __init__(self, cam_id, cam_name, lang, on_confirm, **kw):
        super().__init__(**kw)
        self.title = F("تایید حذف") if lang=="fa" else "Confirm Delete"
        self.title_font = KIVY_FONT
        self.size_hint = (0.75, 0.28)
        box = BoxLayout(orientation="vertical", spacing=12, padding=15)
        msg = F(f'دوربین "{cam_name}" حذف شود؟') if lang=="fa" \
              else f'Delete camera "{cam_name}"?'
        box.add_widget(lbl(msg, fs=14, h=36))
        brow = BoxLayout(size_hint_y=None, height=44, spacing=10)
        b_yes = btn(F("بله، حذف") if lang=="fa" else "Yes, Delete", color=(0.7,0.1,0.1,1))
        b_no  = btn(F("انصراف")   if lang=="fa" else "Cancel",      color=(0.2,0.2,0.2,1))
        b_yes.bind(on_press=lambda *_: (on_confirm(), self.dismiss()))
        b_no.bind(on_press=self.dismiss)
        brow.add_widget(b_yes); brow.add_widget(b_no)
        box.add_widget(brow)
        self.content = box


# ══════════════════════════════════════════════
# فرم افزودن / ویرایش دوربین
# ══════════════════════════════════════════════
class CameraFormPopup(Popup):
    def __init__(self, cameras, lang, on_save_cb, cam_id=None, **kw):
        super().__init__(**kw)
        self.cameras = cameras
        self.lang = lang
        self.cam_id = cam_id
        self.on_save_cb = on_save_cb
        self.is_new = cam_id is None
        cfg = cameras.get(cam_id, {})

        self.title = (F("افزودن دوربین جدید") if lang=="fa" else "Add New Camera") \
                     if self.is_new else \
                     (F(f"ویرایش دوربین {cam_id}") if lang=="fa" else f"Edit Camera {cam_id}")
        self.title_font = KIVY_FONT
        self.size_hint = (0.90, 0.78)

        scroll = ScrollView()
        grid = GridLayout(cols=2, spacing=8, padding=15,
                          size_hint_y=None, row_default_height=44, row_force_default=True)
        grid.bind(minimum_height=grid.setter("height"))

        def row(fa_l, en_l, widget):
            grid.add_widget(lbl(F(fa_l) if lang=="fa" else en_l, h=44))
            grid.add_widget(widget)

        self.inp_fa   = inp(F("نام فارسی"), cfg.get("name_fa",""), rtl=True)
        self.inp_en   = inp("English name", cfg.get("name_en",""))
        self.inp_ch   = inp("1-16",  str(cfg.get("channel", 1)))
        self.inp_dur  = inp("120",   str(cfg.get("light_on_duration", 120)))
        self.inp_gpio = inp("مثال: 17",  str(cfg.get("light_gpio_pin", 0)))

        self.spin_type = Spinner(
            values=["person", "vehicle", "both"],
            text=cfg.get("detection_type", "person"),
            font_name=KIVY_FONT, font_size=14,
            size_hint_y=None, height=40,
        )

        row("نام فارسی",          "Persian Name",        self.inp_fa)
        row("نام انگلیسی",        "English Name",        self.inp_en)
        row("شماره کانال",        "Channel No.",         self.inp_ch)
        row("نوع تشخیص",          "Detection Type",      self.spin_type)
        row("مدت روشنایی (ثانیه)", "Light Duration (s)",  self.inp_dur)
        row("پین GPIO رزبری‌پای", "Raspberry Pi GPIO",   self.inp_gpio)

        # راهنمای GPIO
        gpio_hint_text = (
            F("پین‌های BCM: 17,27,22,23,24,25,8,7,12,16,20,21")
            if lang == "fa" else
            "BCM pins: 17,27,22,23,24,25,8,7,12,16,20,21"
        )
        grid.add_widget(Label(text="", size_hint_y=None, height=0))  # spacer
        grid.add_widget(lbl(gpio_hint_text, fs=10, color=(0.55, 0.8, 0.55, 1), h=22))

        scroll.add_widget(grid)
        outer = BoxLayout(orientation="vertical", spacing=8, padding=[0,0,0,8])
        outer.add_widget(scroll)
        brow = BoxLayout(size_hint_y=None, height=48, spacing=10, padding=[15,0])
        b_save   = btn(F("ذخیره")   if lang=="fa" else "Save",   color=(0.1,0.55,0.2,1))
        b_cancel = btn(F("انصراف") if lang=="fa" else "Cancel",  color=(0.4,0.1,0.1,1))
        b_save.bind(on_press=self._save)
        b_cancel.bind(on_press=self.dismiss)
        brow.add_widget(b_save); brow.add_widget(b_cancel)
        outer.add_widget(brow)
        self.content = outer

    def _save(self, *_):
        try:
            name_fa  = self.inp_fa.text.strip()   or "دوربین"
            name_en  = self.inp_en.text.strip()   or "Camera"
            channel  = int(self.inp_ch.text.strip())
            det_type = self.spin_type.text
            duration = int(self.inp_dur.text.strip())
            gpio     = int(self.inp_gpio.text.strip())
        except ValueError:
            return
        if self.is_new:
            self.cameras, new_id = add_camera(
                self.cameras, name_fa, name_en, channel, det_type, gpio, duration)
            self.on_save_cb(self.cameras, new_id, is_new=True)
        else:
            self.cameras[self.cam_id].update({
                "name_fa": name_fa, "name_en": name_en,
                "channel": channel, "detection_type": det_type,
                "light_on_duration": duration, "light_gpio_pin": gpio,
            })
            save_cameras(self.cameras)
            self.on_save_cb(self.cameras, self.cam_id, is_new=False)
        self.dismiss()


# ══════════════════════════════════════════════
# صفحه اصلی تنظیمات — دو تب
# ══════════════════════════════════════════════
class CameraSettingsPopup(Popup):
    def __init__(self, cameras, net, lang, on_close_cb, **kw):
        super().__init__(**kw)
        self.cameras = cameras
        self.net = net
        self.lang = lang
        self.on_close_cb = on_close_cb

        self.title = F("تنظیمات") if lang=="fa" else "Settings"
        self.title_font = KIVY_FONT
        self.size_hint = (0.93, 0.92)

        outer = BoxLayout(orientation="vertical", spacing=6, padding=8)

        # ─── تب‌ها ───
        tab_row = BoxLayout(size_hint_y=None, height=44, spacing=4)
        self.btn_tab_cams = btn(
            F("📷 دوربین‌ها") if lang=="fa" else "📷 Cameras",
            color=(0.15, 0.45, 0.75, 1),
        )
        self.btn_tab_net = btn(
            F("🌐 شبکه و RTSP") if lang=="fa" else "🌐 Network & RTSP",
            color=(0.25, 0.25, 0.25, 1),
        )
        self.btn_tab_cams.bind(on_press=lambda *_: self._show_tab("cameras"))
        self.btn_tab_net.bind(on_press=lambda *_: self._show_tab("network"))
        tab_row.add_widget(self.btn_tab_cams)
        tab_row.add_widget(self.btn_tab_net)
        outer.add_widget(tab_row)

        # ─── محتوای تب دوربین‌ها ───
        self.panel_cameras = self._build_cameras_panel()

        # ─── محتوای تب شبکه ───
        self.panel_network = self._build_network_panel()

        self.active_panel = self.panel_cameras
        outer.add_widget(self.active_panel)

        # ─── دکمه بستن ───
        b_close = btn(
            F("بستن") if lang=="fa" else "Close",
            color=(0.15, 0.15, 0.15, 1), h=46,
        )
        b_close.bind(on_press=lambda *_: (self.on_close_cb(self.cameras, self.net), self.dismiss()))
        outer.add_widget(b_close)

        self.outer = outer
        self.content = outer

    # ── تب‌گردی ──
    def _show_tab(self, tab):
        self.outer.remove_widget(self.active_panel)
        # دکمه‌های تب را highlight کن
        if tab == "cameras":
            self.active_panel = self.panel_cameras
            self.btn_tab_cams.background_color = (0.15, 0.45, 0.75, 1)
            self.btn_tab_net.background_color  = (0.25, 0.25, 0.25, 1)
        else:
            self.active_panel = self.panel_network
            self.btn_tab_net.background_color  = (0.15, 0.45, 0.75, 1)
            self.btn_tab_cams.background_color = (0.25, 0.25, 0.25, 1)
        # panel را قبل از دکمه بستن اضافه کن
        self.outer.add_widget(self.active_panel, index=1)

    # ── پنل دوربین‌ها ──
    def _build_cameras_panel(self):
        panel = BoxLayout(orientation="vertical", spacing=5)
        b_add = btn(
            F("+ افزودن دوربین") if self.lang=="fa" else "+ Add Camera",
            color=(0.1,0.5,0.2,1), h=44,
        )
        b_add.bind(on_press=self._open_add)
        panel.add_widget(b_add)

        scroll = ScrollView()
        self.list_grid = GridLayout(cols=1, spacing=3, size_hint_y=None)
        self.list_grid.bind(minimum_height=self.list_grid.setter("height"))
        self._rebuild_list()
        scroll.add_widget(self.list_grid)
        panel.add_widget(scroll)
        return panel

    def _rebuild_list(self):
        self.list_grid.clear_widgets()
        for cam_id in sorted(self.cameras.keys()):
            cfg = self.cameras[cam_id]
            row = BoxLayout(size_hint_y=None, height=56, spacing=5)

            row.add_widget(lbl(str(cfg["channel"]), fs=12,
                               color=(0.5,0.5,0.5,1), h=56, size_hint_x=0.07))

            name_box = BoxLayout(orientation="vertical", spacing=1)
            name_box.add_widget(Label(text=F(cfg["name_fa"]), font_name=KIVY_FONT,
                                      font_size=14, halign="right", valign="middle"))
            name_box.add_widget(Label(text=cfg["name_en"], font_name=KIVY_FONT,
                                      font_size=11, color=(0.6,0.6,0.6,1)))
            row.add_widget(name_box)

            b_edit = btn(F("ویرایش") if self.lang=="fa" else "Edit",
                         color=(0.2,0.42,0.72,1), size_hint_x=0.18)
            b_del  = btn(F("حذف")    if self.lang=="fa" else "Del",
                         color=(0.65,0.1,0.1,1),  size_hint_x=0.15)
            b_edit.bind(on_press=lambda _, cid=cam_id: self._open_edit(cid))
            b_del.bind(on_press=lambda  _, cid=cam_id: self._confirm_delete(cid))
            row.add_widget(b_edit); row.add_widget(b_del)
            self.list_grid.add_widget(row)

    # ── پنل شبکه ──
    def _build_network_panel(self):
        panel = BoxLayout(orientation="vertical", spacing=6, padding=[0,4,0,0])

        # اطلاعات دستگاه
        panel.add_widget(lbl(
            F("── اطلاعات DVR/NVR ──") if self.lang=="fa" else "── DVR/NVR Info ──",
            fs=13, color=(0.5,0.85,1,1), h=28,
        ))
        g = GridLayout(cols=2, spacing=6, size_hint_y=None,
                       row_default_height=42, row_force_default=True)
        g.bind(minimum_height=g.setter("height"))

        def row(fa_l, en_l, widget):
            g.add_widget(lbl(F(fa_l) if self.lang=="fa" else en_l, fs=13, h=42))
            g.add_widget(widget)

        self.n_host = inp("IP", self.net.get("host",""))
        self.n_port = inp("554", str(self.net.get("port",554)))
        self.n_user = inp("admin", self.net.get("username",""))
        self.n_pass = inp("", self.net.get("password",""), pw=True)
        row("آدرس IP",   "IP Address", self.n_host)
        row("پورت",      "Port",       self.n_port)
        row("نام کاربری","Username",   self.n_user)
        row("رمز عبور",  "Password",   self.n_pass)
        panel.add_widget(g)

        # الگوی RTSP
        panel.add_widget(lbl(
            F("── الگوی RTSP ──") if self.lang=="fa" else "── RTSP Template ──",
            fs=13, color=(0.5,0.85,1,1), h=28,
        ))
        panel.add_widget(lbl(
            F("سازنده دوربین:") if self.lang=="fa" else "Camera Brand:",
            fs=12, color=(0.75,0.75,0.75,1), h=24,
        ))
        self.n_spin = Spinner(
            values=TEMPLATE_NAMES,
            text=self.net.get("rtsp_template","custom"),
            font_name=KIVY_FONT, font_size=13,
            size_hint_y=None, height=42,
        )
        self.n_spin.bind(text=self._on_template)
        panel.add_widget(self.n_spin)

        panel.add_widget(lbl(
            F("مسیر RTSP — از {channel} برای شماره کانال استفاده کنید:") if self.lang=="fa"
            else "RTSP Path — use {channel} for channel number:",
            fs=11, color=(0.7,0.7,0.7,1), h=24,
        ))
        self.n_path = inp("{channel}", self.net.get("rtsp_path",""))
        self.n_path.bind(text=lambda *_: self._update_preview())
        panel.add_widget(self.n_path)

        # پیش‌نمایش
        panel.add_widget(lbl(
            F("پیش‌نمایش (کانال ۱):") if self.lang=="fa" else "Preview (ch 1):",
            fs=11, color=(0.7,0.7,0.7,1), h=22,
        ))
        self.n_preview = lbl("", fs=11, color=(0.5,1,0.5,1), h=26)
        for w in (self.n_host, self.n_port, self.n_user, self.n_pass, self.n_path):
            w.bind(text=lambda *_: self._update_preview())
        self._update_preview()
        panel.add_widget(self.n_preview)

        # دکمه ذخیره شبکه
        b_save_net = btn(
            F("ذخیره تنظیمات شبکه") if self.lang=="fa" else "Save Network Settings",
            color=(0.1,0.5,0.2,1), h=46,
        )
        b_save_net.bind(on_press=self._save_network)
        panel.add_widget(b_save_net)
        return panel

    def _on_template(self, spinner, name):
        if name != "custom":
            self.n_path.text = get_template_path(name)
        self._update_preview()

    def _update_preview(self):
        try:
            preview_net = {
                "host": self.n_host.text or "host",
                "port": self.n_port.text or "554",
                "username": self.n_user.text or "user",
                "password": "****",
                "rtsp_path": self.n_path.text,
            }
            self.n_preview.text = build_rtsp_url(preview_net, 1)
        except Exception:
            self.n_preview.text = "خطا"

    def _save_network(self, *_):
        try:
            port = int(self.n_port.text.strip())
        except ValueError:
            port = 554
        self.net = {
            "host":          self.n_host.text.strip(),
            "port":          port,
            "username":      self.n_user.text.strip(),
            "password":      self.n_pass.text.strip(),
            "rtsp_template": self.n_spin.text,
            "rtsp_path":     self.n_path.text.strip(),
        }
        save_network(self.net)

    # ── عملیات دوربین ──
    def _open_add(self, *_):
        CameraFormPopup(self.cameras, self.lang, self._on_cam_saved).open()

    def _open_edit(self, cam_id):
        CameraFormPopup(self.cameras, self.lang, self._on_cam_saved, cam_id=cam_id).open()

    def _confirm_delete(self, cam_id):
        name = get_name(self.cameras, cam_id, self.lang)
        ConfirmDeletePopup(cam_id, name, self.lang,
                           on_confirm=lambda: self._do_delete(cam_id)).open()

    def _do_delete(self, cam_id):
        self.cameras = remove_camera(self.cameras, cam_id)
        self._rebuild_list()

    def _on_cam_saved(self, cameras, cam_id, is_new):
        self.cameras = cameras
        self._rebuild_list()


# ══════════════════════════════════════════════
# برنامه اصلی
# ══════════════════════════════════════════════
class SmartLightingApp(App):

    def build(self):
        self.lang    = DEFAULT_LANGUAGE
        self.cameras = load_cameras()
        self.net     = load_network()
        self.cam_ids = sorted(self.cameras.keys())
        self.current_index = 0

        self.camera_units: dict[int, CameraUnit] = {}
        self._start_all_units()

        root = BoxLayout(orientation="vertical")
        self.img_widget = Image()
        root.add_widget(self.img_widget)

        self.status_label = FaLabel(
            fa_text="در حال بارگذاری...", en_text="Loading...",
            lang=self.lang, size_hint=(1,None), height=32,
        )
        root.add_widget(self.status_label)

        # ─── نوار کنترل چراغ ───
        light_row = BoxLayout(size_hint=(1, None), height=50, spacing=6, padding=[5, 3])
        self.btn_mode = btn(
            F("🤖 هوشمند") if self.lang=="fa" else "🤖 Auto",
            color=(0.15, 0.5, 0.2, 1), h=44,
        )
        self.btn_mode.size_hint_y = 1
        self.btn_mode.bind(on_press=self.toggle_mode)
        self.btn_light = btn(
            F("💡 روشن") if self.lang=="fa" else "💡 Turn ON",
            color=(0.25, 0.25, 0.25, 1), h=44,
        )
        self.btn_light.size_hint_y = 1
        self.btn_light.disabled = True
        self.btn_light.bind(on_press=self.manual_toggle_light)
        light_row.add_widget(self.btn_mode)
        light_row.add_widget(self.btn_light)
        root.add_widget(light_row)

        # ─── نوار ناوبری ───
        brow = BoxLayout(size_hint=(1,None), height=50, spacing=6, padding=[5,3])
        self.btn_prev = FaButton(fa_text="◄ قبلی", en_text="◄ Prev", lang=self.lang)
        self.btn_prev.bind(on_press=self.prev_camera)
        self.btn_next = FaButton(fa_text="بعدی ►", en_text="Next ►", lang=self.lang)
        self.btn_next.bind(on_press=self.next_camera)
        b_settings = btn("⚙", w=55, font_size=20, color=(0.3,0.3,0.3,1))
        b_settings.size_hint_y = 1
        b_settings.bind(on_press=self.open_settings)
        self.btn_lang = btn("EN" if self.lang=="fa" else "FA", w=60, color=(0.2,0.5,0.8,1))
        self.btn_lang.size_hint_y = 1
        self.btn_lang.bind(on_press=self.toggle_language)
        brow.add_widget(self.btn_prev)
        brow.add_widget(self.btn_next)
        brow.add_widget(b_settings)
        brow.add_widget(self.btn_lang)
        root.add_widget(brow)

        Clock.schedule_interval(self.update_display, 1/30)
        return root

    def _start_all_units(self):
        for cam_id, cfg in self.cameras.items():
            if cam_id not in self.camera_units:
                unit = CameraUnit(cam_id, cfg, self.net, lang=self.lang)
                unit.start()
                self.camera_units[cam_id] = unit

    def _stop_unit(self, cam_id):
        if cam_id in self.camera_units:
            self.camera_units[cam_id].stop()
            del self.camera_units[cam_id]

    @property
    def current_cam_id(self):
        if not self.cam_ids: return None
        self.current_index = min(self.current_index, len(self.cam_ids)-1)
        return self.cam_ids[self.current_index]

    def open_settings(self, *_):
        CameraSettingsPopup(
            cameras=self.cameras,
            net=self.net,
            lang=self.lang,
            on_close_cb=self._on_settings_closed,
        ).open()

    def _on_settings_closed(self, updated_cameras, updated_net):
        old_ids = set(self.cameras.keys())
        new_ids = set(updated_cameras.keys())

        for cid in old_ids - new_ids:
            self._stop_unit(cid)

        self.cameras = updated_cameras
        self.net = updated_net

        # اگر تنظیمات شبکه تغییر کرده — همه stream ها آپدیت شوند
        for unit in self.camera_units.values():
            unit.update_network(self.net)

        for cid in new_ids - old_ids:
            unit = CameraUnit(cid, self.cameras[cid], self.net, lang=self.lang)
            unit.start()
            self.camera_units[cid] = unit

        for cid in old_ids & new_ids:
            self.camera_units[cid].config.update(self.cameras[cid])
            self.camera_units[cid].set_language(self.lang)

        self.cam_ids = sorted(self.cameras.keys())
        self.current_index = 0

    def toggle_language(self, *_):
        self.lang = "en" if self.lang=="fa" else "fa"
        self.btn_lang.text = "EN" if self.lang=="fa" else "FA"
        for unit in self.camera_units.values():
            unit.set_language(self.lang)
        self.btn_prev.set_lang(self.lang)
        self.btn_next.set_lang(self.lang)
        self._refresh_mode_btn()

    def toggle_mode(self, *_):
        """تغییر حالت AUTO ↔ MANUAL برای دوربین فعلی."""
        cam_id = self.current_cam_id
        if not cam_id: return
        unit = self.camera_units.get(cam_id)
        if not unit: return
        new_mode = (unit.light.MODE_MANUAL
                    if unit.light.mode == unit.light.MODE_AUTO
                    else unit.light.MODE_AUTO)
        unit.light.set_mode(new_mode)
        self._refresh_mode_btn()

    def manual_toggle_light(self, *_):
        """روشن/خاموش دستی چراغ دوربین فعلی."""
        cam_id = self.current_cam_id
        if not cam_id: return
        unit = self.camera_units.get(cam_id)
        if not unit: return
        unit.light.manual_toggle()
        self._refresh_light_btn(unit)

    def _refresh_mode_btn(self):
        """ظاهر دکمه حالت را بر اساس وضعیت دوربین فعلی آپدیت می‌کند."""
        cam_id = self.current_cam_id
        if not cam_id: return
        unit = self.camera_units.get(cam_id)
        if not unit: return
        is_manual = unit.light.is_manual
        if self.lang == "fa":
            self.btn_mode.text = F("🖐 دستی") if is_manual else F("🤖 هوشمند")
        else:
            self.btn_mode.text = "🖐 Manual" if is_manual else "🤖 Auto"
        self.btn_mode.background_color = (0.7, 0.4, 0.1, 1) if is_manual else (0.15, 0.5, 0.2, 1)
        self.btn_light.disabled = not is_manual
        self._refresh_light_btn(unit)

    def _refresh_light_btn(self, unit):
        """ظاهر دکمه چراغ را بر اساس وضعیت روشنایی آپدیت می‌کند."""
        if unit.light.is_on:
            self.btn_light.text = F("🌑 خاموش کن") if self.lang=="fa" else "🌑 Turn OFF"
            self.btn_light.background_color = (0.75, 0.6, 0.05, 1)
        else:
            self.btn_light.text = F("💡 روشن کن") if self.lang=="fa" else "💡 Turn ON"
            self.btn_light.background_color = (0.25, 0.25, 0.25, 1)

    def update_display(self, dt):
        cam_id = self.current_cam_id
        if not cam_id: return
        unit = self.camera_units.get(cam_id)
        if not unit: return

        # schedule text هر ۳۰ ثانیه یک بار محاسبه می‌شود نه هر فریم
        import time as _time
        now = _time.monotonic()
        if not hasattr(self, "_sched_cache") or now - self._sched_cache[0] > 30:
            self._sched_cache = (now, get_lighting_status_text(self.lang))
        sched = self._sched_cache[1]

        frame = unit.get_display_frame()
        if frame is not None:
            buf = cv2.flip(frame, 0).tobytes()
            # texture هر بار از نو ساخته می‌شود تا Kivy update را تشخیص دهد
            tex = Texture.create(size=(DISPLAY_WIDTH, DISPLAY_HEIGHT), colorfmt="bgr")
            tex.blit_buffer(buf, colorfmt="bgr", bufferfmt="ubyte")
            self.img_widget.texture = tex
            self.img_widget.canvas.ask_update()

        cam_name = get_name(self.cameras, cam_id, self.lang)
        cfg = self.cameras[cam_id]
        # وضعیت حالت برای status bar
        if unit.light.is_manual:
            mode_txt = F("دستی 🖐") if self.lang=="fa" else "Manual 🖐"
        else:
            mode_txt = F("هوشمند 🤖") if self.lang=="fa" else "Auto 🤖"

        if self.lang=="fa":
            det_type = cfg["detection_type"]
            det = {"person": "انسان", "vehicle": "خودرو", "both": "انسان+خودرو"}.get(det_type, det_type)
            light = "روشن 💡" if unit.light.is_on else "خاموش"
            self.status_label.set_texts(
                f"{cam_name}  |  {mode_txt}  |  چراغ: {light}  |  {sched}", "", "fa")
        else:
            det_type = cfg["detection_type"]
            det = {"person": "Person", "vehicle": "Vehicle", "both": "Person+Vehicle"}.get(det_type, det_type)
            light = "ON 💡" if unit.light.is_on else "OFF"
            self.status_label.set_texts(
                "", f"{cam_name}  |  {mode_txt}  |  Light: {light}  |  {sched}", "en")

    def next_camera(self, *_):
        if self.cam_ids:
            self.current_index = (self.current_index+1) % len(self.cam_ids)
            self._refresh_mode_btn()

    def prev_camera(self, *_):
        if self.cam_ids:
            self.current_index = (self.current_index-1) % len(self.cam_ids)
            self._refresh_mode_btn()

    def on_stop(self):
        for unit in self.camera_units.values():
            unit.stop()


if __name__ == "__main__":
    SmartLightingApp().run()
