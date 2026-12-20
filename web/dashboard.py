# web/dashboard.py
"""
داشبورد وب AI CCTV — FastAPI + WebSocket + Chart.js.

مسیر کوتاه‌مدت/میان‌مدت/بلندمدت UI:
  ✅ کوتاه‌مدت : Grid View + LiveEventFeed در Kivy (main.py)
  ✅ میان‌مدت  : این فایل — نمودار ۷ روزه + WebSocket live + REST کنترل
  🔜 بلندمدت  : WebSocket live frame streaming → UI اصلی = مرورگر

قابلیت‌های این نسخه:
  - نمودار ۷ روزه رویدادها (Chart.js)
  - WebSocket /ws/events — رویدادهای زنده بدون polling
  - REST PATCH /api/cameras/{id} — ویرایش تنظیمات از مرورگر
  - PWA manifest + service_worker.js — نصب روی موبایل
  - تب GPIO status
  - تب کلیپ‌ها با دانلود
"""

import os, sys, json, sqlite3, logging, threading, asyncio, hmac, ipaddress
from datetime import datetime, timedelta
from typing import Optional
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logger = logging.getLogger(__name__)

try:
    from fastapi import FastAPI, Query, HTTPException, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, RedirectResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn
    _FASTAPI_AVAILABLE = True
except ImportError:
    _FASTAPI_AVAILABLE = False
    logger.warning("FastAPI/uvicorn نصب نیست: pip install fastapi uvicorn")

DB_PATH  = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs", "events.db")
CAM_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cameras.json")
CLIPS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "clips")
WEB_PORT = 8080
WEB_HOST = os.environ.get("CCTV_DASHBOARD_HOST", "127.0.0.1")
_AUTH_COOKIE = "cctv_dashboard_session"
_AUTH_TOKEN_ENV = "CCTV_DASHBOARD_TOKEN"
_AUTH_TOKEN_MIN_LENGTH = 32
_SESSION_MAX_AGE = 12 * 60 * 60

_LOGIN_HTML = """<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ورود به داشبورد CCTV</title></head>
<body>
  <main>
    <h1>ورود به داشبورد CCTV</h1>
    <form id="login-form">
      <label for="token">توکن داشبورد</label>
      <input id="token" name="token" type="password" autocomplete="current-password" required>
      <button type="submit">ورود</button>
    </form>
    <p id="login-error" role="alert"></p>
  </main>
  <script>
    document.getElementById('login-form').addEventListener('submit', async (event) => {
      event.preventDefault();
      const token = document.getElementById('token').value;
      const response = await fetch('/login', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({token})
      });
      if (response.ok) {
        window.location.replace('/');
      } else {
        document.getElementById('login-error').textContent =
          response.status === 503 ? 'توکن داشبورد پیکربندی نشده است.' : 'توکن نامعتبر است.';
      }
    });
  </script>
</body>
</html>"""

# ─── WebSocket connection manager ────────────────────────────────────────────

class _WSManager:
    def __init__(self):
        self._clients: list[WebSocket] = []
        self._lock = threading.Lock()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        with self._lock:
            self._clients.append(ws)

    def disconnect(self, ws: WebSocket):
        with self._lock:
            if ws in self._clients:
                self._clients.remove(ws)

    def broadcast_sync(self, payload: dict):
        """از thread غیر-async فراخوانی می‌شود (EventBus handler)."""
        import json as _json
        msg = _json.dumps(payload, ensure_ascii=False)
        with self._lock:
            clients = list(self._clients)
        for ws in clients:
            try:
                asyncio.run_coroutine_threadsafe(
                    ws.send_text(msg), _get_loop()
                )
            except Exception:
                pass

_ws_manager = _WSManager()
_event_loop: asyncio.AbstractEventLoop | None = None

def _get_loop():
    return _event_loop

# ─── EventBus bridge → WebSocket ─────────────────────────────────────────────

def _start_event_bridge():
    """به همه EventType‌ها subscribe می‌کند و رویدادها را به WebSocket ارسال می‌کند."""
    try:
        from events.event_bus import bus
        from events.event_types import EventType

        def _handler(event):
            try:
                _ws_manager.broadcast_sync({
                    "type":      event.type.name,
                    "cam_id":    event.cam_id,
                    "timestamp": event.timestamp,
                    "data":      event.data,
                })
            except Exception:
                pass

        for et in EventType:
            bus.subscribe(et, _handler)
    except Exception as e:
        logger.warning(f"[Dashboard] EventBus bridge خطا: {e}")

# ─── HTML داشبورد کامل ───────────────────────────────────────────────────────

_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#0f1117">
<link rel="manifest" href="/manifest.json">
<title>AI CCTV Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg:      #0f1117;
    --surface: #1a1d2e;
    --border:  #2d3748;
    --text:    #e2e8f0;
    --muted:   #718096;
    --accent:  #63b3ed;
    --green:   #68d391;
    --red:     #fc8181;
    --orange:  #f6ad55;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: Tahoma, 'Segoe UI', sans-serif; }

  /* ── Navigation ── */
  .nav { background: var(--surface); border-bottom: 1px solid var(--border);
         display: flex; align-items: center; gap: 0; padding: 0; position: sticky; top: 0; z-index: 100; }
  .nav-brand { padding: 14px 20px; font-size: 16px; color: var(--accent); font-weight: bold; border-left: 1px solid var(--border); }
  .nav-tabs { display: flex; flex: 1; }
  .tab { padding: 14px 18px; cursor: pointer; color: var(--muted); font-size: 13px; border-bottom: 2px solid transparent;
         transition: all .2s; white-space: nowrap; }
  .tab:hover { color: var(--text); background: #ffffff08; }
  .tab.active { color: var(--accent); border-bottom-color: var(--accent); }
  .nav-badge { margin-right: auto; padding: 0 16px; display: flex; align-items: center; gap: 8px; }
  .badge { padding: 3px 10px; border-radius: 12px; font-size: 11px; }
  .badge-ok  { background: #2d6a4f; color: #95d5b2; }
  .badge-err { background: #742a2a; color: #fed7d7; }
  .live-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green);
              animation: pulse 1.5s infinite; display: inline-block; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.3} }

  /* ── Pages ── */
  .page { display: none; padding: 20px; }
  .page.active { display: block; }

  /* ── Grid layout ── */
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; margin-bottom: 20px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }

  /* ── Cards ── */
  .card { background: var(--surface); border-radius: 10px; padding: 16px; border: 1px solid var(--border); }
  .card-title { color: #90cdf4; margin-bottom: 14px; font-size: 13px; font-weight: bold; }

  /* ── Stats ── */
  .stat { display: flex; justify-content: space-between; align-items: center;
          padding: 8px 0; border-bottom: 1px solid #2d374840; }
  .stat:last-child { border: none; }
  .stat-val { font-size: 22px; font-weight: bold; color: var(--green); }

  /* ── Chart ── */
  .chart-wrap { position: relative; height: 220px; }

  /* ── Table ── */
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { background: var(--border); padding: 9px 12px; text-align: right; color: var(--muted); }
  td { padding: 8px 12px; border-bottom: 1px solid #2d374828; }
  tr:hover td { background: #2d374820; }

  /* ── Badges ── */
  .b { padding: 2px 8px; border-radius: 8px; font-size: 11px; }
  .PERSON_DETECTED   { background:#2d6a4f; color:#95d5b2; }
  .VEHICLE_DETECTED  { background:#1a4a7a; color:#90cdf4; }
  .PLATE_DETECTED    { background:#44337a; color:#d6bcfa; }
  .ACCESS_GRANTED    { background:#276749; color:#9ae6b4; }
  .ACCESS_DENIED     { background:#742a2a; color:#fed7d7; }
  .FIRE_DETECTED     { background:#744210; color:#fbd38d; }
  .INTRUSION         { background:#7b1a1a; color:#fed7d7; }
  .CAMERA_DISCONNECTED{background:#4a5568; color:#cbd5e0; }
  .CAMERA_CONNECTED  { background:#2d6a4f; color:#95d5b2; }

  /* ── Live Feed ── */
  #live-feed { max-height: 420px; overflow-y: auto; }
  .feed-item { padding: 7px 12px; border-bottom: 1px solid var(--border); font-size: 12px;
               display: flex; justify-content: space-between; align-items: center; animation: fadeIn .3s; }
  @keyframes fadeIn { from{opacity:0;transform:translateY(-4px)} to{opacity:1;transform:none} }
  .feed-time { color: var(--muted); font-size: 11px; min-width: 60px; text-align: left; }

  /* ── Filter bar ── */
  .filter-bar { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; align-items: center; }
  select, input[type=number], input[type=text] {
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
    padding: 7px 10px; border-radius: 6px; font-size: 13px; }
  .btn { background: #2b6cb0; color: white; border: none; padding: 7px 16px;
         border-radius: 6px; cursor: pointer; font-size: 13px; }
  .btn:hover { background: #3182ce; }
  .btn-sm { padding: 4px 10px; font-size: 12px; }
  .btn-danger { background: #742a2a; }
  .btn-danger:hover { background: #9b2c2c; }
  .btn-success { background: #276749; }
  .btn-success:hover { background: #2d7a55; }

  /* ── GPIO ── */
  .pin-row { display: flex; justify-content: space-between; align-items: center;
             padding: 8px 0; border-bottom: 1px solid #2d374840; gap: 8px; }
  .pin-state-high { color: var(--green); font-weight: bold; }
  .pin-state-low  { color: var(--muted); }
  .pin-state-err  { color: var(--red); }

  /* ── Clips ── */
  .clip-row { display: flex; justify-content: space-between; align-items: center;
              padding: 10px; border-bottom: 1px solid var(--border); }

  /* ── Camera editor ── */
  .form-row { display: flex; gap: 8px; align-items: center; margin-bottom: 8px; }
  .form-label { color: var(--muted); font-size: 12px; min-width: 130px; text-align: right; }
  .form-input { flex: 1; background: var(--surface); color: var(--text);
                border: 1px solid var(--border); padding: 6px 10px;
                border-radius: 6px; font-size: 13px; }

  @media (max-width: 640px) {
    .grid-2 { grid-template-columns: 1fr; }
    .nav-tabs { overflow-x: auto; }
    .tab { padding: 12px 12px; font-size: 12px; }
  }
</style>
</head>
<body>

<nav class="nav">
  <div class="nav-brand">🎥 AI CCTV</div>
  <div class="nav-tabs">
    <div class="tab active" onclick="showPage('dashboard')">📊 داشبورد</div>
    <div class="tab" onclick="showPage('events')">📋 رویدادها</div>
    <div class="tab" onclick="showPage('live')">🔴 زنده</div>
    <div class="tab" onclick="showPage('clips')">🎬 کلیپ‌ها</div>
    <div class="tab" onclick="showPage('gpio')">⚡ GPIO</div>
    <div class="tab" onclick="showPage('cameras')">⚙ دوربین‌ها</div>
  </div>
  <div class="nav-badge">
    <span class="live-dot" id="ws-dot" style="background:var(--muted)"></span>
    <span class="badge badge-ok" id="status-badge">اتصال...</span>
  </div>
</nav>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- PAGE: Dashboard                                                        -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div id="page-dashboard" class="page active">
  <div class="grid" id="stats-grid"></div>

  <div class="grid-2">
    <div class="card">
      <div class="card-title">📈 رویدادهای ۷ روز اخیر</div>
      <div class="chart-wrap"><canvas id="chart-week"></canvas></div>
    </div>
    <div class="card">
      <div class="card-title">🗂 توزیع رویدادها امروز</div>
      <div class="chart-wrap"><canvas id="chart-today"></canvas></div>
    </div>
  </div>
</div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- PAGE: Events                                                           -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div id="page-events" class="page">
  <div class="filter-bar">
    <select id="f-type"><option value="">همه رویدادها</option></select>
    <select id="f-cam"><option value="">همه دوربین‌ها</option></select>
    <input type="number" id="f-limit" value="50" min="10" max="500" style="width:72px" title="تعداد">
    <button class="btn" onclick="loadEvents()">🔍 فیلتر</button>
    <span id="events-count" style="color:var(--muted);font-size:12px"></span>
    <span style="margin-right:auto;color:var(--muted);font-size:12px" id="events-ts"></span>
  </div>
  <div class="card">
    <table>
      <thead><tr><th>زمان</th><th>دوربین</th><th>رویداد</th><th>اطلاعات</th></tr></thead>
      <tbody id="events-body"></tbody>
    </table>
  </div>
</div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- PAGE: Live Feed (WebSocket)                                            -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div id="page-live" class="page">
  <div style="display:flex;gap:12px;align-items:center;margin-bottom:14px">
    <span id="ws-status" style="color:var(--muted);font-size:13px">در حال اتصال...</span>
    <button class="btn btn-sm" onclick="clearFeed()">🗑 پاک کردن</button>
    <label style="font-size:12px;color:var(--muted)">
      <input type="checkbox" id="live-sound" style="margin-left:4px"> صدای هشدار
    </label>
  </div>
  <div class="card" style="padding:0">
    <div id="live-feed"></div>
  </div>
</div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- PAGE: Clips                                                            -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div id="page-clips" class="page">
  <div class="filter-bar">
    <button class="btn" onclick="loadClips()">🔄 بارگذاری مجدد</button>
    <span id="clips-count" style="color:var(--muted);font-size:12px"></span>
  </div>
  <div class="card" style="padding:0">
    <div id="clips-list"><p style="padding:20px;color:var(--muted)">در حال بارگذاری...</p></div>
  </div>
</div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- PAGE: GPIO                                                             -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div id="page-gpio" class="page">
  <div class="filter-bar">
    <button class="btn" onclick="loadGPIO()">🔄 بروزرسانی</button>
    <span id="gpio-avail" style="font-size:12px;color:var(--muted)"></span>
  </div>
  <div class="card">
    <div class="card-title">⚡ وضعیت پین‌های GPIO</div>
    <div id="gpio-list"></div>
  </div>
</div>

<!-- ══════════════════════════════════════════════════════════════════════ -->
<!-- PAGE: Cameras (REST editor)                                            -->
<!-- ══════════════════════════════════════════════════════════════════════ -->
<div id="page-cameras" class="page">
  <div id="cam-list"></div>
</div>


<script>
// ── i18n ──────────────────────────────────────────────────────────────────
const EV = {
  PERSON_DETECTED:'👤 تشخیص انسان', VEHICLE_DETECTED:'🚗 تشخیص خودرو',
  PLATE_DETECTED:'🔢 پلاک', ACCESS_GRANTED:'✅ ورود مجاز',
  ACCESS_DENIED:'⛔ ورود غیرمجاز', FIRE_DETECTED:'🔥 آتش/دود',
  INTRUSION:'🚨 نفوذ', CAMERA_CONNECTED:'📷 اتصال',
  CAMERA_DISCONNECTED:'📷 قطع اتصال', LIGHT_ON:'💡 روشن',
  LIGHT_OFF:'💡 خاموش', PEOPLE_COUNT_UPDATE:'👥 شمارش',
};

// ── Tab navigation ────────────────────────────────────────────────────────
function showPage(name) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('page-' + name).classList.add('active');
  event.target.classList.add('active');
  if (name === 'events')  loadEvents();
  if (name === 'clips')   loadClips();
  if (name === 'gpio')    loadGPIO();
  if (name === 'cameras') loadCameras();
}

// ── WebSocket Live Feed ───────────────────────────────────────────────────
let _ws = null;
let _feedCount = 0;
const MAX_FEED = 200;

function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  _ws = new WebSocket(`${proto}://${location.host}/ws/events`);

  _ws.onopen = () => {
    document.getElementById('ws-dot').style.background = 'var(--green)';
    document.getElementById('ws-status').textContent = '🟢 متصل به سرور';
    document.getElementById('status-badge').textContent = 'آنلاین';
    document.getElementById('status-badge').className = 'badge badge-ok';
  };

  _ws.onclose = () => {
    document.getElementById('ws-dot').style.background = 'var(--muted)';
    document.getElementById('ws-status').textContent = '🔴 قطع شد — تلاش مجدد...';
    document.getElementById('status-badge').className = 'badge badge-err';
    document.getElementById('status-badge').textContent = 'آفلاین';
    setTimeout(connectWS, 3000);
  };

  _ws.onmessage = (e) => {
    const ev = JSON.parse(e.data);
    addFeedItem(ev);
    // sound alert for critical events
    if (['INTRUSION','FIRE_DETECTED'].includes(ev.type) &&
        document.getElementById('live-sound').checked) {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = ctx.createOscillator();
      osc.connect(ctx.destination);
      osc.frequency.value = ev.type === 'FIRE_DETECTED' ? 880 : 660;
      osc.start(); osc.stop(ctx.currentTime + 0.15);
    }
  };
}

function addFeedItem(ev) {
  const feed = document.getElementById('live-feed');
  const t = new Date(ev.timestamp * 1000).toLocaleTimeString('fa-IR');
  const label = EV[ev.type] || ev.type;
  const extra = ev.data?.plate || ev.data?.count || '';
  const div = document.createElement('div');
  div.className = 'feed-item';
  div.innerHTML = `
    <span class="b ${ev.type}">${label}</span>
    <span style="color:var(--text);font-size:12px">cam${ev.cam_id} ${extra ? '| ' + extra : ''}</span>
    <span class="feed-time">${t}</span>`;
  feed.insertBefore(div, feed.firstChild);
  _feedCount++;
  if (_feedCount > MAX_FEED) feed.removeChild(feed.lastChild);
}

function clearFeed() {
  document.getElementById('live-feed').innerHTML = '';
  _feedCount = 0;
}

// ── Dashboard Stats + Charts ─────────────────────────────────────────────
let _chartWeek = null;
let _chartToday = null;

async function loadDashboard() {
  const r = await fetch('/api/stats');
  const d = await r.json();

  // stat cards
  document.getElementById('stats-grid').innerHTML = `
    <div class="card">
      <div class="card-title">📊 رویدادهای امروز</div>
      ${Object.entries(d.today||{}).map(([k,v])=>
        `<div class="stat"><span>${EV[k]||k}</span><span class="stat-val">${v}</span></div>`
      ).join('') || '<p style="color:var(--muted);padding:8px">بدون رویداد</p>'}
    </div>
    <div class="card">
      <div class="card-title">📷 وضعیت دوربین‌ها</div>
      ${(d.cameras||[]).map(c=>`
        <div class="stat">
          <span>${c.name}</span>
          <span class="badge ${c.connected?'badge-ok':'badge-err'}">${c.connected?'متصل':'قطع'}</span>
        </div>`).join('')}
    </div>
    <div class="card">
      <div class="card-title">🔢 آمار کلی</div>
      <div class="stat"><span>کل رویدادها</span><span class="stat-val">${d.total||0}</span></div>
      <div class="stat"><span>۷ روز اخیر</span><span class="stat-val">${d.week||0}</span></div>
      <div class="stat"><span>دوربین‌ها</span><span class="stat-val">${(d.cameras||[]).length}</span></div>
    </div>`;

  document.getElementById('status-badge').textContent = `${(d.cameras||[]).length} دوربین`;

  // chart: 7-day history
  const rw = await fetch('/api/stats/weekly');
  const dw = await rw.json();
  const ctx1 = document.getElementById('chart-week').getContext('2d');
  if (_chartWeek) _chartWeek.destroy();
  _chartWeek = new Chart(ctx1, {
    type: 'bar',
    data: {
      labels: dw.labels,
      datasets: [
        { label: 'انسان',  data: dw.person,  backgroundColor: '#2d6a4f88', borderColor: '#68d391', borderWidth:1 },
        { label: 'خودرو', data: dw.vehicle, backgroundColor: '#1a4a7a88', borderColor: '#63b3ed', borderWidth:1 },
        { label: 'نفوذ',  data: dw.intrusion, backgroundColor: '#7b1a1a88', borderColor: '#fc8181', borderWidth:1 },
      ]
    },
    options: { responsive:true, maintainAspectRatio:false,
      plugins:{ legend:{ labels:{ color:'#e2e8f0', font:{size:11} } } },
      scales:{ x:{ ticks:{color:'#a0aec0'}, grid:{color:'#2d374840'} },
               y:{ ticks:{color:'#a0aec0'}, grid:{color:'#2d374840'} } } }
  });

  // chart: today doughnut
  const ctx2 = document.getElementById('chart-today').getContext('2d');
  if (_chartToday) _chartToday.destroy();
  const todayEntries = Object.entries(d.today||{});
  if (todayEntries.length) {
    _chartToday = new Chart(ctx2, {
      type: 'doughnut',
      data: {
        labels: todayEntries.map(([k])=> EV[k]||k),
        datasets: [{ data: todayEntries.map(([,v])=>v),
          backgroundColor: ['#2d6a4f','#1a4a7a','#742a2a','#744210','#44337a','#4a5568'],
          borderColor: '#0f1117', borderWidth:2 }]
      },
      options: { responsive:true, maintainAspectRatio:false,
        plugins:{ legend:{ position:'right', labels:{ color:'#e2e8f0', font:{size:11}, boxWidth:12 } } } }
    });
  } else {
    const p = document.createElement('p');
    p.textContent = 'رویدادی ثبت نشده'; p.style.color='var(--muted)'; p.style.padding='20px';
    document.getElementById('chart-today').replaceWith(p);
  }
}

// ── Events table ──────────────────────────────────────────────────────────
async function loadEvents() {
  const type  = document.getElementById('f-type').value;
  const cam   = document.getElementById('f-cam').value;
  const limit = document.getElementById('f-limit').value;
  const p = new URLSearchParams({limit});
  if (type) p.set('event_type', type);
  if (cam)  p.set('cam_id', cam);
  const r = await fetch(`/api/events?${p}`);
  const d = await r.json();
  const tbody = document.getElementById('events-body');
  tbody.innerHTML = d.events.map(e => {
    const dt = new Date(e.timestamp*1000).toLocaleString('fa-IR');
    const info = e.data ? Object.entries(e.data).map(([k,v])=>`${k}: ${v}`).join(' | ') : '';
    return `<tr><td>${dt}</td><td>cam${e.cam_id}</td>
      <td><span class="b ${e.event_type}">${EV[e.event_type]||e.event_type}</span></td>
      <td style="font-size:11px;color:var(--muted)">${info}</td></tr>`;
  }).join('');
  document.getElementById('events-count').textContent = `${d.count} رویداد`;
  document.getElementById('events-ts').textContent = 'بروز: ' + new Date().toLocaleTimeString('fa-IR');
}

// ── Clips ─────────────────────────────────────────────────────────────────
async function loadClips() {
  const r = await fetch('/api/clips?limit=50');
  const d = await r.json();
  document.getElementById('clips-count').textContent = `${d.count} کلیپ`;
  const container = document.getElementById('clips-list');
  if (!d.clips?.length) {
    container.innerHTML = '<p style="padding:20px;color:var(--muted)">کلیپی ضبط نشده</p>';
    return;
  }
  container.innerHTML = d.clips.map(c => {
    const dt = new Date(c.timestamp*1000).toLocaleString('fa-IR');
    const parts = c.filename.replace('.avi','').split('_');
    const evType = parts[1] || '';
    return `<div class="clip-row">
      <div>
        <span class="b ${evType}">${EV[evType]||evType}</span>
        <span style="font-size:11px;color:var(--muted);margin-right:8px">${dt} — ${c.size_kb} KB</span>
      </div>
      <a href="/api/clips/${c.filename}" download class="btn btn-sm">⬇ دانلود</a>
    </div>`;
  }).join('');
}

// ── GPIO ──────────────────────────────────────────────────────────────────
async function loadGPIO() {
  const r = await fetch('/api/gpio_status');
  const d = await r.json();
  document.getElementById('gpio-avail').textContent =
    d.gpio_available ? '✅ GPIO فعال (Raspberry Pi)' : '⚠ GPIO در دسترس نیست (شبیه‌سازی)';
  const list = document.getElementById('gpio-list');
  if (!d.pins?.length) { list.innerHTML = '<p style="color:var(--muted)">پینی تنظیم نشده</p>'; return; }
  list.innerHTML = d.pins.map(p => {
    const state = p.state === true ? '<span class="pin-state-high">● HIGH (روشن)</span>'
                : p.state === false ? '<span class="pin-state-low">○ LOW (خاموش)</span>'
                : '<span class="pin-state-err">⚠ خطا</span>';
    return `<div class="pin-row">
      <span style="color:var(--muted);font-size:11px">cam${p.cam_id}</span>
      <span>${p.label || p.event}</span>
      <span style="font-size:11px;color:var(--muted)">Pin ${p.pin}</span>
      ${state}
    </div>`;
  }).join('');
}

// ── Camera REST editor ────────────────────────────────────────────────────
async function loadCameras() {
  const r = await fetch('/api/cameras/full');
  const d = await r.json();
  const list = document.getElementById('cam-list');
  list.replaceChildren();
  for (const c of d.cameras) {
    const id = String(c.id);
    const card = document.createElement('div');
    card.className = 'card';
    card.style.marginBottom = '14px';

    const title = document.createElement('div');
    title.className = 'card-title';
    title.textContent = `📷 ${c.name_fa ?? ''} — کانال ${c.channel ?? ''}`;
    card.append(title);

    const addField = (labelText, suffix, value, type = 'text') => {
      const row = document.createElement('div');
      row.className = 'form-row';
      const label = document.createElement('span');
      label.className = 'form-label';
      label.textContent = labelText;
      const input = document.createElement('input');
      input.className = 'form-input';
      input.id = `c${id}_${suffix}`;
      input.type = type;
      input.value = value ?? '';
      row.append(label, input);
      card.append(row);
      return input;
    };

    addField('نام فارسی', 'name_fa', c.name_fa);
    addField('نام انگلیسی', 'name_en', c.name_en);
    const channelInput = addField('کانال', 'channel', c.channel, 'number');
    channelInput.style.width = '80px';

    const enabledRow = document.createElement('div');
    enabledRow.className = 'form-row';
    const enabledLabel = document.createElement('span');
    enabledLabel.className = 'form-label';
    enabledLabel.textContent = 'فعال';
    const enabled = document.createElement('input');
    enabled.type = 'checkbox';
    enabled.id = `c${id}_enabled`;
    enabled.checked = Boolean(c.enabled);
    enabledRow.append(enabledLabel, enabled);
    card.append(enabledRow);

    const actions = document.createElement('div');
    actions.style.marginTop = '10px';
    actions.style.display = 'flex';
    actions.style.gap = '8px';
    const save = document.createElement('button');
    save.type = 'button';
    save.className = 'btn btn-sm btn-success';
    save.textContent = '💾 ذخیره';
    save.addEventListener('click', () => saveCamera(id));
    const message = document.createElement('span');
    message.id = `c${id}_msg`;
    message.style.fontSize = '12px';
    message.style.color = 'var(--green)';
    actions.append(save, message);
    card.append(actions);
    list.append(card);
  }
}

async function saveCamera(id) {
  const body = {
    name_fa:  document.getElementById(`c${id}_name_fa`).value,
    name_en:  document.getElementById(`c${id}_name_en`).value,
    channel:  parseInt(document.getElementById(`c${id}_channel`).value),
    enabled:  document.getElementById(`c${id}_enabled`).checked,
  };
  const r = await fetch(`/api/cameras/${encodeURIComponent(id)}`, { method:'PATCH',
    headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const msg = document.getElementById(`c${id}_msg`);
  if (r.ok) {
    msg.style.color='var(--green)'; msg.textContent = '✅ ذخیره شد';
  } else {
    msg.style.color='var(--red)'; msg.textContent = '❌ خطا';
  }
  setTimeout(() => msg.textContent='', 3000);
}

// ── Filters init ──────────────────────────────────────────────────────────
async function initFilters() {
  const [rt, rc] = await Promise.all([fetch('/api/event_types'), fetch('/api/cameras')]);
  const [dt, dc] = await Promise.all([rt.json(), rc.json()]);
  const sel = document.getElementById('f-type');
  dt.types.forEach(t => { const o=new Option(EV[t]||t,t); sel.add(o); });
  const sc = document.getElementById('f-cam');
  dc.cameras.forEach(c => { const o=new Option(c.name,c.id); sc.add(o); });
}

// ── Auto-refresh dashboard ────────────────────────────────────────────────
async function autoRefreshDashboard() {
  if (document.getElementById('page-dashboard').classList.contains('active')) {
    await loadDashboard();
  }
  setTimeout(autoRefreshDashboard, 10000);
}

// ── Init ──────────────────────────────────────────────────────────────────
connectWS();
initFilters();
loadDashboard();
autoRefreshDashboard();
</script>
</body>
</html>
"""

_MANIFEST = """{
  "name": "AI CCTV Dashboard",
  "short_name": "CCTV",
  "start_url": "/",
  "display": "standalone",
  "background_color": "#0f1117",
  "theme_color": "#1a1d2e",
  "icons": [
    {"src": "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🎥</text></svg>",
     "sizes": "192x192", "type": "image/svg+xml"}
  ]
}"""


# ─── FastAPI app ─────────────────────────────────────────────────────────────

def _get_db():
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=503, detail="دیتابیس هنوز ایجاد نشده")
    return sqlite3.connect(DB_PATH)

def _configured_auth_token() -> Optional[str]:
    token = os.environ.get(_AUTH_TOKEN_ENV, "")
    return token if len(token) >= _AUTH_TOKEN_MIN_LENGTH else None

def _origin_matches_host(origin: str, host: str) -> bool:
    parsed = urlsplit(origin)
    return parsed.scheme in {"http", "https"} and parsed.netloc.lower() == host.lower()

def _is_loopback_client(host: Optional[str]) -> bool:
    if not host:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"

def create_app() -> "FastAPI":
    if not _FASTAPI_AVAILABLE:
        raise RuntimeError("pip install fastapi uvicorn websockets")

    global _event_loop
    app = FastAPI(title="AI CCTV Dashboard", version="2.0.0")

    @app.middleware("http")
    async def require_dashboard_auth(request: Request, call_next):
        client_host = request.client.host if request.client else None
        if request.url.scheme != "https" and not _is_loopback_client(client_host):
            return JSONResponse({"detail": "HTTPS is required for network access."}, status_code=403)

        if request.url.path == "/login":
            return await call_next(request)

        configured_token = _configured_auth_token()
        if configured_token is None:
            return JSONResponse(
                {"detail": f"Set a random {_AUTH_TOKEN_MIN_LENGTH}+ character {_AUTH_TOKEN_ENV} to enable the dashboard."},
                status_code=503,
            )

        session_token = request.cookies.get(_AUTH_COOKIE, "")
        if not session_token or not hmac.compare_digest(session_token, configured_token):
            if request.method == "GET" and request.url.path == "/":
                return RedirectResponse("/login", status_code=303)
            return JSONResponse({"detail": "Authentication required."}, status_code=401)

        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin", "")
            host = request.headers.get("host", "")
            if not _origin_matches_host(origin, host):
                return JSONResponse({"detail": "Invalid request origin."}, status_code=403)

        return await call_next(request)

    @app.get("/login", response_class=HTMLResponse)
    async def login_page():
        return HTMLResponse(_LOGIN_HTML, headers={"Cache-Control": "no-store"})

    @app.post("/login")
    async def login(request: Request):
        configured_token = _configured_auth_token()
        if configured_token is None:
            return JSONResponse(
                {"detail": f"Set a random {_AUTH_TOKEN_MIN_LENGTH}+ character {_AUTH_TOKEN_ENV} to enable the dashboard."},
                status_code=503,
            )
        try:
            payload = await request.json()
        except ValueError:
            return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)
        supplied_token = payload.get("token") if isinstance(payload, dict) else None
        if not isinstance(supplied_token, str) or not hmac.compare_digest(supplied_token, configured_token):
            return JSONResponse({"detail": "Invalid token."}, status_code=401)

        response = JSONResponse({"ok": True})
        response.set_cookie(
            _AUTH_COOKIE,
            configured_token,
            max_age=_SESSION_MAX_AGE,
            httponly=True,
            secure=request.url.scheme == "https",
            samesite="strict",
            path="/",
        )
        return response

    @app.post("/logout")
    async def logout():
        response = JSONResponse({"ok": True})
        response.delete_cookie(_AUTH_COOKIE, path="/", httponly=True, samesite="strict")
        return response

    @app.on_event("startup")
    async def startup():
        global _event_loop
        _event_loop = asyncio.get_event_loop()
        _start_event_bridge()

    # ── WebSocket ──────────────────────────────────────────────────────────
    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket):
        configured_token = _configured_auth_token()
        session_token = ws.cookies.get(_AUTH_COOKIE, "")
        origin = ws.headers.get("origin", "")
        host = ws.headers.get("host", "")
        client_host = ws.client.host if ws.client else None
        if (
            configured_token is None
            or not session_token
            or not hmac.compare_digest(session_token, configured_token)
            or not _origin_matches_host(origin, host)
            or (
                not _is_loopback_client(client_host)
                and urlsplit(origin).scheme != "https"
            )
        ):
            await ws.close(code=1008)
            return
        await _ws_manager.connect(ws)
        try:
            while True:
                await asyncio.sleep(30)
                await ws.send_text('{"type":"ping"}')
        except WebSocketDisconnect:
            _ws_manager.disconnect(ws)
        except Exception:
            _ws_manager.disconnect(ws)

    # ── HTML ───────────────────────────────────────────────────────────────
    @app.get("/", response_class=HTMLResponse)
    async def root():
        return _DASHBOARD_HTML

    @app.get("/manifest.json")
    async def manifest():
        return JSONResponse(json.loads(_MANIFEST))

    # ── Events ─────────────────────────────────────────────────────────────
    @app.get("/api/events")
    async def get_events(
        limit:      int           = Query(50, ge=1, le=500),
        event_type: Optional[str] = Query(None),
        cam_id:     Optional[int] = Query(None),
        hours:      Optional[int] = Query(None),
    ):
        conn = _get_db(); cur = conn.cursor()
        sql = "SELECT timestamp,cam_id,event_type,data_json FROM events WHERE 1=1"
        params = []
        if event_type: sql += " AND event_type=?"; params.append(event_type)
        if cam_id:     sql += " AND cam_id=?";     params.append(cam_id)
        if hours:
            cutoff = (datetime.now() - timedelta(hours=hours)).timestamp()
            sql += " AND timestamp>?"; params.append(cutoff)
        sql += " ORDER BY timestamp DESC LIMIT ?"; params.append(limit)
        rows = cur.execute(sql, params).fetchall(); conn.close()
        events = []
        for ts, cid, etype, ds in rows:
            try: data = json.loads(ds) if ds else {}
            except: data = {}
            events.append({"timestamp":ts,"cam_id":cid,"event_type":etype,"data":data})
        return {"events": events, "count": len(events)}

    @app.get("/api/event_types")
    async def get_event_types():
        conn = _get_db()
        rows = conn.execute("SELECT DISTINCT event_type FROM events ORDER BY event_type").fetchall()
        conn.close()
        return {"types": [r[0] for r in rows]}

    # ── Stats ──────────────────────────────────────────────────────────────
    @app.get("/api/stats")
    async def get_stats():
        conn = _get_db(); cur = conn.cursor()
        total = cur.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        week_cut = (datetime.now() - timedelta(days=7)).timestamp()
        week  = cur.execute("SELECT COUNT(*) FROM events WHERE timestamp>?", (week_cut,)).fetchone()[0]
        today_cut = datetime.now().replace(hour=0,minute=0,second=0).timestamp()
        rows  = cur.execute("SELECT event_type,COUNT(*) FROM events WHERE timestamp>? GROUP BY event_type", (today_cut,)).fetchall()
        today = {r[0]: r[1] for r in rows}
        conn.close()
        cameras = []
        try:
            with open(CAM_FILE,"r",encoding="utf-8") as f: raw = json.load(f)
            for cid, cfg in raw.items():
                cameras.append({"id":cid,"name":cfg.get("name_fa",f"cam{cid}"),"connected":True})
        except Exception: pass
        return {"total":total,"week":week,"today":today,"cameras":cameras}

    @app.get("/api/stats/weekly")
    async def get_weekly_stats():
        """نمودار ۷ روزه — داده برای Chart.js."""
        conn = _get_db(); cur = conn.cursor()
        labels, person, vehicle, intrusion = [], [], [], []
        for i in range(6, -1, -1):
            day = datetime.now() - timedelta(days=i)
            start = day.replace(hour=0,minute=0,second=0).timestamp()
            end   = start + 86400
            label = day.strftime("%m/%d")
            labels.append(label)
            def count(etype):
                return cur.execute(
                    "SELECT COUNT(*) FROM events WHERE event_type=? AND timestamp>=? AND timestamp<?",
                    (etype, start, end)
                ).fetchone()[0]
            person.append(count("PERSON_DETECTED"))
            vehicle.append(count("VEHICLE_DETECTED"))
            intrusion.append(count("INTRUSION"))
        conn.close()
        return {"labels":labels,"person":person,"vehicle":vehicle,"intrusion":intrusion}

    # ── Cameras (read + PATCH) ─────────────────────────────────────────────
    @app.get("/api/cameras")
    async def get_cameras():
        try:
            with open(CAM_FILE,"r",encoding="utf-8") as f: raw = json.load(f)
            cameras = [{"id":k,"name":v.get("name_fa",f"cam{k}")} for k,v in raw.items()]
        except Exception: cameras = []
        return {"cameras": cameras}

    @app.get("/api/cameras/full")
    async def get_cameras_full():
        """همه فیلدهای قابل ویرایش دوربین‌ها."""
        try:
            with open(CAM_FILE,"r",encoding="utf-8") as f: raw = json.load(f)
            cameras = []
            for k,v in raw.items():
                cameras.append({
                    "id": k, "name_fa": v.get("name_fa",""),
                    "name_en": v.get("name_en",""), "channel": v.get("channel",1),
                    "enabled": v.get("enabled",True),
                })
        except Exception: cameras = []
        return {"cameras": cameras}

    @app.patch("/api/cameras/{cam_id}")
    async def patch_camera(cam_id: str, body: dict):
        """ویرایش تنظیمات پایه یک دوربین از مرورگر — hot-reload آن را تشخیص می‌دهد."""
        allowed = {"name_fa","name_en","channel","enabled"}
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="بدنهٔ JSON نامعتبر است")
        if set(body) - allowed:
            raise HTTPException(status_code=400, detail="فیلدهای غیر مجاز")
        if "name_fa" in body:
            if not isinstance(body["name_fa"], str) or len(body["name_fa"]) > 80:
                raise HTTPException(status_code=400, detail="نام فارسی نامعتبر است")
        if "name_en" in body:
            if not isinstance(body["name_en"], str) or len(body["name_en"]) > 80:
                raise HTTPException(status_code=400, detail="نام انگلیسی نامعتبر است")
        if "channel" in body:
            if not isinstance(body["channel"], int) or isinstance(body["channel"], bool) or not 1 <= body["channel"] <= 64:
                raise HTTPException(status_code=400, detail="شمارهٔ کانال نامعتبر است")
        if "enabled" in body and not isinstance(body["enabled"], bool):
            raise HTTPException(status_code=400, detail="مقدار فعال‌سازی نامعتبر است")
        try:
            with open(CAM_FILE,"r",encoding="utf-8") as f: raw = json.load(f)
        except Exception:
            raise HTTPException(status_code=500, detail="cameras.json خوانده نشد")
        if cam_id not in raw:
            raise HTTPException(status_code=404, detail="دوربین یافت نشد")
        for k,v in body.items():
            if k in allowed:
                raw[cam_id][k] = v
        # atomic write (مثل camera_store.py)
        import shutil, tempfile
        with tempfile.NamedTemporaryFile("w", dir=os.path.dirname(CAM_FILE),
                                         suffix=".tmp", delete=False, encoding="utf-8") as tf:
            json.dump(raw, tf, ensure_ascii=False, indent=2)
            tmp = tf.name
        shutil.move(tmp, CAM_FILE)
        return {"ok": True, "cam_id": cam_id}

    # ── Clips ──────────────────────────────────────────────────────────────
    @app.get("/api/clips")
    async def get_clips(limit: int = Query(20, ge=1, le=200)):
        if not os.path.exists(CLIPS_DIR):
            return {"clips":[],"count":0}
        files = sorted(
            [f for f in os.listdir(CLIPS_DIR) if f.endswith(".avi")],
            key=lambda x: os.path.getmtime(os.path.join(CLIPS_DIR,x)), reverse=True
        )[:limit]
        clips = []
        for fname in files:
            fp = os.path.join(CLIPS_DIR, fname)
            clips.append({"filename":fname,"timestamp":os.path.getmtime(fp),
                          "date":datetime.fromtimestamp(os.path.getmtime(fp)).isoformat(),
                          "size_kb":round(os.path.getsize(fp)/1024,1)})
        return {"clips":clips,"count":len(clips)}

    @app.get("/api/clips/{filename}")
    async def download_clip(filename: str):
        safe = os.path.basename(filename)
        if not safe.endswith(".avi") or safe != filename:
            raise HTTPException(status_code=400, detail="نام فایل نامعتبر")
        fp = os.path.join(CLIPS_DIR, safe)
        if not os.path.exists(fp):
            raise HTTPException(status_code=404, detail="کلیپ یافت نشد")
        return FileResponse(fp, media_type="video/x-msvideo", filename=safe)

    # ── GPIO ───────────────────────────────────────────────────────────────
    @app.get("/api/gpio_status")
    async def get_gpio_status():
        try:
            with open(CAM_FILE,"r",encoding="utf-8") as f: raw = json.load(f)
        except Exception:
            return {"pins":[],"gpio_available":False,"error":"cameras.json خوانده نشد"}
        gpio_available = False; pin_states = {}
        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM); gpio_available = True
        except ImportError: pass
        pins_info = []
        for cam_id, cfg in raw.items():
            cam_name = cfg.get("name_fa", f"cam{cam_id}")
            outputs  = cfg.get("outputs", [])
            lp = cfg.get("light_gpio_pin", 0)
            if lp: outputs = [{"gpio_pin":lp,"label":"روشنایی","event":"PERSON_DETECTED"}] + outputs
            for out in outputs:
                pin = out.get("gpio_pin",0)
                if not pin: continue
                if pin not in pin_states and gpio_available:
                    try:
                        GPIO.setup(pin, GPIO.IN)
                        pin_states[pin] = bool(GPIO.input(pin))
                    except Exception: pin_states[pin] = None
                pins_info.append({"cam_id":cam_id,"cam_name":cam_name,"pin":pin,
                                  "label":out.get("label",""),"event":out.get("event",""),
                                  "state":pin_states.get(pin),"readable":pin in pin_states})
        return {"pins":pins_info,"gpio_available":gpio_available,
                "total_pins":len({p["pin"] for p in pins_info})}

    # ── Health ─────────────────────────────────────────────────────────────
    @app.get("/api/health")
    async def health():
        clip_count = len([f for f in os.listdir(CLIPS_DIR) if f.endswith(".avi")]) \
                     if os.path.exists(CLIPS_DIR) else 0
        return {"status":"ok","db":os.path.exists(DB_PATH),"clips":clip_count,
                "ws_clients": len(_ws_manager._clients)}

    return app


# ─── راه‌اندازی ──────────────────────────────────────────────────────────────
_server_thread = None

def run_dashboard(host=WEB_HOST, port=WEB_PORT):
    if not _FASTAPI_AVAILABLE:
        logger.warning("FastAPI نصب نیست — داشبورد وب غیرفعال")
        return
    if _configured_auth_token() is None:
        logger.error(
            "داشبورد وب راه‌اندازی نشد: یک توکن تصادفی با حداقل "
            f"{_AUTH_TOKEN_MIN_LENGTH} نویسه در {_AUTH_TOKEN_ENV} تنظیم کنید."
        )
        return
    def _run():
        import uvicorn
        uvicorn.run(create_app(), host=host, port=port, log_level="warning")
    global _server_thread
    _server_thread = threading.Thread(target=_run, daemon=True, name="web-dashboard")
    _server_thread.start()
    logger.info(f"داشبورد وب: http://{host}:{port}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if not _FASTAPI_AVAILABLE:
        print("pip install fastapi uvicorn websockets"); sys.exit(1)
    if _configured_auth_token() is None:
        print(
            f"Set a random {_AUTH_TOKEN_ENV} with at least "
            f"{_AUTH_TOKEN_MIN_LENGTH} characters before starting the dashboard."
        )
        sys.exit(1)
    import uvicorn
    print(f"\n داشبورد: http://{WEB_HOST}:{WEB_PORT}\n")
    uvicorn.run(create_app(), host=WEB_HOST, port=WEB_PORT, log_level="info")
