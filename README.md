# AI CCTV Automation Platform

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue?logo=python" />
  <img src="https://img.shields.io/badge/Kivy-2.3.1-brightgreen?logo=kivy" />
  <img src="https://img.shields.io/badge/OpenCV-4.x-red?logo=opencv" />
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20Raspberry%20Pi-lightgrey" />
  <img src="https://img.shields.io/badge/License-MIT-yellow" />
</p>

A modular, bilingual (Persian/English) smart lighting control system that monitors RTSP CCTV cameras and automatically switches lights on or off based on AI detection of people and vehicles — active only during nighttime hours.

---

## ✨ Features

| Category | Details |
|----------|---------|
| **Detection** | Person (HOG + CLAHE), Vehicle (Haar Cascade + MOG2), or both simultaneously |
| **Lighting** | Auto mode (AI-triggered timer) and Manual mode (on/off toggle) |
| **Schedule** | Active only between 18:00–07:00; works with IR night-vision cameras |
| **RTSP** | Multi-brand support with live URL preview |
| **Camera Management** | Add, edit, delete cameras at runtime — no restart needed |
| **GPIO** | Raspberry Pi BCM GPIO control per camera zone |
| **Language** | Full bilingual UI (Persian / English), switchable at runtime |
| **Performance** | Patch-based Persian text rendering, texture reuse, frame staleness detection |

---

## 📁 Project Structure

```
smart_lighting_project/
│
├── main.py                    # Kivy UI — app entry point
├── config.py                  # System constants (display, schedule hours)
├── cameras.json               # Camera database (editable at runtime)
├── network_settings.json      # RTSP network config (auto-generated)
│
├── camera/
│   ├── rtsp_stream.py         # Threaded RTSP capture with stale-frame detection
│   └── camera_manager.py      # Coordinates stream + detector + light per camera
│
├── detection/
│   ├── base_detector.py       # Abstract base class
│   ├── person_detector.py     # HOG + CLAHE (optimized for IR cameras)
│   ├── vehicle_detector.py    # Haar Cascade + MOG2 motion detection
│   └── combined_detector.py   # Person + vehicle simultaneously
│
├── lighting/
│   ├── light_controller.py    # AUTO / MANUAL modes, GPIO, thread-safe timer
│   └── schedule.py            # Night schedule logic (18:00–07:00)
│
├── utils/
│   └── persian_text.py        # RTL Persian rendering for Kivy and OpenCV
│
├── camera_names.py            # Camera CRUD — load/save/add/remove
└── network_config.py          # RTSP URL builder + brand templates
```

---

## 🚀 Getting Started

### Requirements

- Python 3.11+
- Windows 10/11 or Raspberry Pi OS (64-bit recommended)
- CCTV cameras with RTSP stream support

### Installation

```bash
# Clone the repository
git clone https://github.com/SRRasaei/AI_CCTV_Automation_Platform.git
cd AI_CCTV_Automation_Platform

# Install dependencies
pip install kivy opencv-python arabic-reshaper python-bidi Pillow RPi.GPIO
```

> **Note:** `RPi.GPIO` is only required on Raspberry Pi. On Windows it is automatically skipped and GPIO runs in simulation mode.

### Run

```bash
python main.py
```

---

## ⚙️ Configuration

### Camera Database (`cameras.json`)

Each camera entry supports:

```json
{
  "1": {
    "name_fa": "ورودی ساختمان",
    "name_en": "Building Entrance",
    "channel": 1,
    "detection_type": "person",
    "light_gpio_pin": 17,
    "light_on_duration": 120,
    "confidence_threshold": 0.55,
    "min_detection_area": 3000
  }
}
```

| Field | Description |
|-------|-------------|
| `channel` | RTSP channel number on your DVR/NVR |
| `detection_type` | `"person"`, `"vehicle"`, or `"both"` |
| `light_gpio_pin` | Raspberry Pi BCM pin number (`0` = disabled) |
| `light_on_duration` | Seconds the light stays on after last detection |
| `confidence_threshold` | Detection confidence `0.0–1.0` |
| `min_detection_area` | Minimum bounding box area in pixels |

### Network Settings

Configured via the in-app **⚙ Settings → Network** panel or directly in `network_settings.json`:

```json
{
  "host": "192.168.1.9",
  "port": 554,
  "username": "admin",
  "password": "admin",
  "rtsp_template": "custom",
  "rtsp_path": "/mode=real&idc={channel}&ids=1"
}
```

### Supported RTSP Brands

| Brand | Path Template |
|-------|--------------|
| Custom (default) | `/mode=real&idc={channel}&ids=1` |
| Hikvision | `/Streaming/Channels/{channel}01` |
| Dahua | `/cam/realmonitor?channel={channel}&subtype=0` |
| Axis | `/axis-media/media.amp?videocodec=h264&camera={channel}` |
| Reolink | `/h264Preview_{channel:02d}_main` |
| Amcrest | `/cam/realmonitor?channel={channel}&subtype=00` |
| Uniview | `/unicast/c{channel}/s0/live` |

The path supports `{channel}` and `{channel:02d}` format strings. Any brand not listed can be entered manually.

---

## 🖥️ UI Overview

```
┌─────────────────────────────────────────────┐
│  [Live camera feed — 800×480]               │
│  ┌─ overlay ──────────────────────────────┐ │
│  │  Camera Name    هوشمند  خاموش  - انسان │ │
│  └────────────────────────────────────────┘ │
├─────────────────────────────────────────────┤
│  Building Entrance | Auto 🤖 | Light: OFF    │
├──────────────────┬──────────────────────────┤
│  🤖 Auto (green) │  💡 Turn ON (disabled)   │
├────────┬─────────┴──────┬──────────┬────────┤
│ ◄ Prev │    Next ►      │    ⚙     │   EN   │
└────────┴────────────────┴──────────┴────────┘
```

### Controls

| Button | Action |
|--------|--------|
| `◄ Prev` / `Next ►` | Switch between cameras |
| `🤖 Auto` / `🖐 Manual` | Toggle detection mode for current camera |
| `💡 Turn ON` / `🌑 Turn OFF` | Manual light control (active in Manual mode only) |
| `⚙` | Open camera management & network settings |
| `EN` / `FA` | Switch UI language |

---

## 🔦 Detection Modes

### Auto Mode (default)
- AI detector watches the stream at ~7 fps
- On detection → GPIO HIGH → starts countdown timer
- On timeout (configurable per camera) → GPIO LOW
- Respects nighttime schedule (18:00–07:00 by default)
- Each new detection resets the timer

### Manual Mode
- Bypasses AI and schedule
- Light stays on/off until you toggle it
- Useful for maintenance or override situations

---

## 🌙 Night Schedule

Lights operate only between **18:00 and 07:00** (configurable in `config.py`):

```python
LIGHTING_START_HOUR = 18   # 6:00 PM
LIGHTING_END_HOUR   = 7    # 7:00 AM
```

The status bar always shows the remaining time until the next state change.

---

## 🍓 Raspberry Pi GPIO

Valid BCM pins for relay control:

```
17, 27, 22, 23, 24, 25, 8, 7, 12, 16, 20, 21
```

Set `light_gpio_pin` to `0` to disable GPIO for a camera (detection still runs, no physical output).

---

## 🌐 Persian / Farsi Support

The app is fully bilingual. Persian text rendering requires two extra libraries:

```bash
pip install arabic-reshaper python-bidi
```

Persian text in the Kivy UI uses the **Tahoma** system font (Windows). On other systems, place any Persian TTF font at:

```
assets/Vazirmatn-Regular.ttf
```

Persian text overlaid on camera frames uses PIL patch-based rendering for performance (~5× faster than full-frame conversion).

---

## 🗂️ Runtime Camera Management

All camera operations take effect immediately without restarting the app:

- **Add** a new camera with full configuration form
- **Edit** name (Persian + English), channel, detection type, GPIO pin, light duration
- **Delete** a camera — its RTSP stream stops instantly
- Changes are persisted to `cameras.json` automatically

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `kivy` | Cross-platform UI framework |
| `opencv-python` | RTSP capture, HOG detection, image processing |
| `arabic-reshaper` | Persian character joining |
| `python-bidi` | Right-to-left text direction |
| `Pillow` | Persian text rendering on OpenCV frames |
| `RPi.GPIO` | Raspberry Pi GPIO control *(Pi only)* |

---

## 📝 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👤 Author

**Seyed Reza Rasaei** — Electrical Engineer & Embedded Systems Developer  
GitHub: [@SRRasaei](https://github.com/SRRasaei)

## 📌 Version History

| Version | Date       | Description |
|---------|------------|-------------|
| v1.0.0  | 2026-06-17 | Initial release – core features: AI detection, Auto/Manual modes, RTSP, GPIO, bilingual UI. |
| Next    | TBD        | Planned:  |
