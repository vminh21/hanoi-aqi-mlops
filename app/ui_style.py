"""Visual layer for the Streamlit app: page CSS and the hero illustration.

Kept apart from streamlit_app.py so the data logic there stays readable.
Light theme: warm off-white surfaces with a terracotta-orange accent.
Plain CSS + SVG only; no scripts.
"""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).parent / "assets"

BG = "#faf9f5"         # page
SURFACE = "#ffffff"    # cards
SURFACE_2 = "#f0eee6"  # sidebar, subtle fills
BORDER = "#e6e3da"
TEXT = "#141413"
TEXT_2 = "#6b6a65"
ACCENT = "#d97757"     # terracotta orange
ACCENT_DARK = "#c15f3c"
GRID = "#ebe8df"
NEUTRAL = "#a8a49a"    # baseline / secondary series

PAGE_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@500;600;700;800;900&display=swap&subset=vietnamese');

/* One rounded font everywhere, except Material icon glyphs. */
html, body, [data-testid="stAppViewContainer"] *:not([data-testid*="Icon"]):not(code):not(pre),
[data-testid="stSidebar"] *:not([data-testid*="Icon"]) {{
  font-family: 'Nunito', system-ui, sans-serif !important;
}}
p, li, label, span {{ font-weight: 600; }}
[data-testid="stAppViewContainer"] {{
  background:
    radial-gradient(1100px 520px at 90% -12%, rgba(217,119,87,.13), transparent 60%),
    radial-gradient(800px 480px at -8% 35%, rgba(217,119,87,.06), transparent 60%),
    {BG};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: {SURFACE_2}; border-right: 1px solid {BORDER}; }}
.block-container {{ padding-top: 2rem; max-width: 1320px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; font-weight: 900 !important; color: {TEXT}; }}

/* Tabs as pills */
.stTabs [data-baseweb="tab-list"] {{
  gap: 6px; background: {SURFACE}; padding: 6px; border-radius: 14px; border: 1px solid {BORDER};
  box-shadow: 0 1px 2px rgba(20,20,19,.04);
}}
.stTabs [data-baseweb="tab"] {{
  height: 40px; padding: 0 16px; border-radius: 10px; color: {TEXT_2}; transition: background .2s, color .2s;
}}
.stTabs [data-baseweb="tab"]:hover {{ color: {TEXT}; background: {SURFACE_2}; }}
.stTabs [aria-selected="true"] {{ color: #fff !important; background: {ACCENT} !important; }}
.stTabs [aria-selected="true"] p {{ color: #fff !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* Cards with a 3D tilt on hover */
[data-testid="stMetric"], .card {{
  background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 18px; padding: 18px 20px;
  box-shadow: 0 1px 2px rgba(20,20,19,.04), 0 8px 24px -16px rgba(20,20,19,.12);
  transform: perspective(800px) rotateX(0) rotateY(0);
  transition: transform .4s cubic-bezier(.2,.8,.2,1), box-shadow .4s, border-color .4s;
}}
.card {{ height: 100%; }}
[data-testid="stMetric"]:hover, .card:hover {{
  transform: perspective(800px) rotateX(7deg) rotateY(-7deg) translateY(-4px);
  box-shadow: 0 26px 50px -24px rgba(217,119,87,.55); border-color: rgba(217,119,87,.55);
}}
[data-testid="stMetricLabel"] {{ color: {TEXT_2}; }}
.step-num {{
  display:inline-grid; place-items:center; width:30px; height:30px; border-radius:9px;
  background: rgba(217,119,87,.14); color:{ACCENT_DARK}; font-weight:700; margin-bottom:10px;
}}
.step-title {{ font-weight:700; font-size:1.02rem; margin-bottom:4px; color:{TEXT}; }}
.step-body {{ color:{TEXT_2}; font-size:.9rem; line-height:1.55; }}
.step-tag {{ display:inline-block; margin-top:10px; font-size:.75rem; color:{TEXT_2}; background:{SURFACE_2};
  border:1px solid {BORDER}; border-radius:999px; padding:2px 9px; }}
.step-tag.planned {{ border-style: dashed; background: transparent; }}
.eyebrow {{ text-transform:uppercase; letter-spacing:.14em; font-size:.72rem; color:{TEXT_2}; font-weight:600; }}
.big-num {{ font-size: 2.6rem; font-weight: 800; letter-spacing:-.03em; line-height:1.05; color:{TEXT}; }}
.big-num small {{ font-size: 1rem; font-weight:500; color:{TEXT_2}; margin-left:4px; }}
.muted {{ color:{TEXT_2}; }}
.aqi-pill {{ display:inline-flex; align-items:center; padding:5px 12px; border-radius:999px;
  font-weight:600; font-size:.85rem; }}
.legend-row {{ display:flex; flex-wrap:wrap; gap:14px; color:{TEXT_2}; font-size:.82rem; margin:6px 0 2px; }}
.legend-row span {{ display:inline-flex; align-items:center; gap:6px; }}
.legend-row i {{ width:12px; height:12px; border-radius:3px; display:inline-block; border:1px solid rgba(20,20,19,.12); }}

[data-testid="stExpander"] details {{ border-radius: 14px; border: 1px solid {BORDER}; background: {SURFACE}; }}
[data-testid="stDataFrame"] {{ border-radius: 12px; overflow: hidden; border: 1px solid {BORDER}; }}
.stButton button {{ border-radius: 12px; font-weight: 600; transition: transform .2s, box-shadow .2s; }}
.stButton button:hover {{ transform: translateY(-2px); box-shadow: 0 10px 24px -12px rgba(217,119,87,.8);
  border-color: {ACCENT}; color: {ACCENT_DARK}; }}

/* Hero */
.hero {{ position:relative; border-radius:24px; overflow:hidden; border:1px solid {BORDER}; background:#f3ece1;
  transform: perspective(1400px) rotateX(0deg); transition: transform .6s cubic-bezier(.2,.8,.2,1), box-shadow .6s;
  box-shadow: 0 30px 70px -45px rgba(20,20,19,.45); margin-bottom: 18px; }}
.hero:hover {{ transform: perspective(1400px) rotateX(4deg) translateY(-3px);
  box-shadow: 0 45px 80px -45px rgba(217,119,87,.75); }}
.hero img {{ display:block; width:100%; height:auto; }}
.hero-text {{ position:absolute; left:4%; top:50%; transform: translateY(-50%); max-width:58%; }}
.hero-eyebrow {{ text-transform:uppercase; letter-spacing:.16em; font-size:.75rem; color:{TEXT_2}; font-weight:600; }}
.hero-num {{ font-size: clamp(3rem, 7vw, 5.6rem); font-weight:800; letter-spacing:-.04em; line-height:1; color:{TEXT};
  margin:.3rem 0 .6rem; }}
.hero-num small {{ font-size: 1.3rem; font-weight:600; color:{TEXT_2}; margin-left:6px; letter-spacing:0; }}
.hero-pill {{ display:inline-block; padding:6px 14px; border-radius:999px; font-weight:700; font-size:.95rem; }}
.hero-meta {{ color:{TEXT_2}; font-size:.88rem; margin-top:.9rem; }}
</style>
"""


def _skyline_path(rng: np.random.Generator, width: int, base: int, min_h: int, max_h: int,
                  min_w: int, max_w: int, spire_p: float) -> str:
    """A stepped outline of rectangular buildings, closed along the bottom edge."""
    d = [f"M0,{base}"]
    x = 0
    while x < width:
        w = int(rng.integers(min_w, max_w))
        h = int(rng.integers(min_h, max_h))
        top = base - h
        d.append(f"L{x},{top}")
        if rng.random() < spire_p:  # a thin antenna or spire
            mid = x + w // 2
            d.append(f"L{mid - 2},{top} L{mid},{top - int(h * .35)} L{mid + 2},{top}")
        d.append(f"L{x + w},{top}")
        x += w
    d.append(f"L{width},{base} Z")
    return " ".join(d)


def _bridge(width: int, y: int, color: str) -> str:
    """Long Bien-style truss bridge: repeated arches over the river."""
    parts = [f'<line x1="0" y1="{y}" x2="{width}" y2="{y}" stroke="{color}" stroke-width="5"/>']
    span = 64
    for x in range(-20, width + span, span):
        parts.append(f'<path d="M{x},{y} Q{x + span / 2},{y - 34} {x + span},{y}" fill="none" '
                     f'stroke="{color}" stroke-width="3.5"/>')
        for k in range(1, 4):
            px = x + span * k / 4
            depth = 34 * (1 - (2 * k / 4 - 1) ** 2)
            parts.append(f'<line x1="{px:.0f}" y1="{y}" x2="{px:.0f}" y2="{y - depth:.0f}" '
                         f'stroke="{color}" stroke-width="1.5"/>')
        parts.append(f'<rect x="{x - 3}" y="{y}" width="6" height="40" fill="{color}"/>')
    return "\n".join(parts)


def _user_photo() -> str | None:
    for name in ("hero.jpg", "hero.jpeg", "hero.png", "hero.webp"):
        path = ASSETS / name
        if path.exists():
            mime = "jpeg" if path.suffix in (".jpg", ".jpeg") else path.suffix[1:]
            return f"data:image/{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
    return None


def hero_svg(pm25: float, color: str) -> str:
    """Self-contained animated SVG: Hanoi skyline under haze tinted by the forecast AQI colour."""
    w, h = 1400, 380
    rng = np.random.default_rng(7)
    far = _skyline_path(rng, w, 265, 40, 120, 18, 46, .10)
    mid = _skyline_path(rng, w, 292, 30, 150, 26, 70, .18)
    near = _skyline_path(rng, w, 380, 20, 90, 40, 110, .05)
    # Haze density grows with PM2.5: faint in clean air, heavy above ~150 µg/m³.
    haze = float(np.clip(pm25 / 150, 0.14, 0.8))
    n_dust = int(np.clip(pm25 / 2, 10, 90))
    dust = "\n".join(
        f'<circle cx="{rng.uniform(w * .35, w):.0f}" cy="{rng.uniform(40, 350):.0f}" '
        f'r="{rng.uniform(1, 2.8):.1f}" fill="{color}" opacity="{rng.uniform(.35, .8):.2f}" class="dust" '
        f'style="animation-delay:-{rng.uniform(0, 14):.1f}s;animation-duration:{rng.uniform(9, 20):.1f}s"/>'
        for _ in range(n_dust)
    )
    photo = _user_photo()
    scene = (f'<image href="{photo}" x="0" y="0" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice"/>'
             if photo else f"""
  <circle cx="{w * .8:.0f}" cy="120" r="150" fill="url(#sun)" opacity="{1 - haze * .5:.2f}"/>
  <circle cx="{w * .8:.0f}" cy="120" r="42" fill="#f3a27f" opacity="{.95 - haze * .45:.2f}"/>
  <g class="far"><path d="{far}" fill="#d9cdbd"/></g>
  <g class="mid"><path d="{mid}" fill="#bfae99"/>{_bridge(w, 308, '#a8957e')}</g>
  <rect x="0" y="315" width="{w}" height="65" fill="url(#river)"/>
  <g class="near"><path d="{near}" fill="#8a7763"/></g>""")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
<style>
  .haze {{ animation: drift 24s ease-in-out infinite alternate; }}
  .haze2 {{ animation: drift 32s ease-in-out infinite alternate-reverse; }}
  @keyframes drift {{ from {{ transform: translateX(-70px); }} to {{ transform: translateX(70px); }} }}
  .dust {{ animation-name: float; animation-iteration-count: infinite; animation-timing-function: ease-in-out; }}
  @keyframes float {{ 0% {{ transform: translate(0,0); }} 50% {{ transform: translate(16px,-20px); }} 100% {{ transform: translate(0,0); }} }}
  .far {{ animation: sway 40s ease-in-out infinite alternate; }}
  .mid {{ animation: sway 30s ease-in-out infinite alternate-reverse; }}
  @keyframes sway {{ from {{ transform: translateX(-8px); }} to {{ transform: translateX(8px); }} }}
  @media (prefers-reduced-motion: reduce) {{ .haze, .haze2, .dust, .far, .mid {{ animation: none; }} }}
</style>
<defs>
  <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#fbf6ee"/><stop offset=".7" stop-color="#f3e6d6"/><stop offset="1" stop-color="#ead8c3"/>
  </linearGradient>
  <radialGradient id="sun" cx=".5" cy=".5" r=".5">
    <stop offset="0" stop-color="#f6b496" stop-opacity=".9"/><stop offset="1" stop-color="#f6b496" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="hazeGrad" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="{color}" stop-opacity="0"/>
    <stop offset=".55" stop-color="{color}" stop-opacity="{haze * .5:.2f}"/>
    <stop offset="1" stop-color="{color}" stop-opacity="{haze:.2f}"/>
  </linearGradient>
  <linearGradient id="river" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#c9b8a3"/><stop offset="1" stop-color="#e9dccb"/>
  </linearGradient>
  <linearGradient id="fade" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#faf9f5" stop-opacity=".97"/>
    <stop offset=".42" stop-color="#faf9f5" stop-opacity=".75"/>
    <stop offset=".7" stop-color="#faf9f5" stop-opacity="0"/>
  </linearGradient>
</defs>
<rect width="{w}" height="{h}" fill="url(#sky)"/>
{scene}
<rect class="haze" x="-90" y="70" width="{w + 180}" height="{h}" fill="url(#hazeGrad)"/>
<rect class="haze2" x="-90" y="160" width="{w + 180}" height="{h}" fill="url(#hazeGrad)" opacity=".55"/>
{dust}
<rect width="{w}" height="{h}" fill="url(#fade)"/>
</svg>"""


def hero_html(pm25: float, category_vi: str, color: str, target_label: str,
              model_label: str, baseline: float | None, overlay: str = "") -> str:
    # st.html sanitises inline <svg>, so the scene is embedded as an image (its CSS animations still run).
    svg_uri = "data:image/svg+xml;base64," + base64.b64encode(hero_svg(pm25, color).encode()).decode()
    text_color = "#141413" if category_vi in ("Tốt", "Trung bình") else "#fff"
    base_txt = f" · Baseline “mai = hôm nay”: {baseline:.1f} µg/m³" if baseline is not None else ""
    return f"""
<div class="hero">
  <img src="{svg_uri}" alt="Hà Nội dưới lớp bụi, màu theo mức AQI dự báo"/>
  <div class="hero-text">
    <div class="hero-eyebrow">Dự báo PM2.5 · Hà Nội · {target_label}</div>
    <div class="hero-num">{pm25:.1f}<small>µg/m³</small></div>
    <span class="hero-pill" style="background:{color};color:{text_color}">{category_vi}</span>
    <div class="hero-meta">{model_label}{base_txt}</div>
  </div>
  <div style="position:absolute;right:3%;bottom:4%;max-width:36%">{overlay}</div>
</div>
"""


def step_card(num: str, title: str, body: str, tag: str, planned: bool = False) -> str:
    cls = "step-tag planned" if planned else "step-tag"
    return (f'<div class="card"><div class="step-num">{num}</div><div class="step-title">{title}</div>'
            f'<div class="step-body">{body}</div><span class="{cls}">{tag}</span></div>')


def stat_card(label: str, value: str, unit: str = "", note: str = "") -> str:
    unit_html = f"<small>{unit}</small>" if unit else ""
    note_html = f'<div class="muted" style="font-size:.85rem;margin-top:6px">{note}</div>' if note else ""
    return (f'<div class="card"><div class="eyebrow">{label}</div>'
            f'<div class="big-num" style="margin-top:6px">{value}{unit_html}</div>{note_html}</div>')


# ---------------------------------------------------------------- playful layer (lesson-path style)

PLAY_CSS = f"""
<style>
/* Chunky pressable buttons */
.stButton button {{
  border: 2px solid {BORDER} !important; border-bottom-width: 5px !important; border-radius: 16px !important;
  font-weight: 800 !important; letter-spacing: .03em; background: {SURFACE};
  transition: transform .08s, border-bottom-width .08s, box-shadow .2s !important;
}}
.stButton button:hover {{ transform: translateY(-1px); border-color: {ACCENT} !important; color: {ACCENT_DARK} !important; }}
.stButton button:active {{ transform: translateY(3px) !important; border-bottom-width: 2px !important; }}
.stButton button[kind="primary"] {{
  background: {ACCENT} !important; color: #fff !important; border-color: {ACCENT_DARK} !important;
}}
.stButton button[kind="primary"]:hover {{ color: #fff !important; filter: brightness(1.04); }}

/* Lesson path */
.path {{ display:flex; flex-direction:column; gap:18px; padding: 8px 0 4px; }}
.path-row {{ display:flex; align-items:center; gap:18px; }}
.node {{
  width:78px; height:72px; border-radius:50%; flex:none; display:grid; place-items:center;
  background:{ACCENT}; color:#fff; font-weight:800; font-size:1.55rem;
  box-shadow: 0 7px 0 {ACCENT_DARK}; transition: transform .15s, box-shadow .15s; position:relative;
}}
.node:hover {{ transform: translateY(-3px); box-shadow: 0 10px 0 {ACCENT_DARK}; }}
.node.locked {{ background:#e9e5da; color:{NEUTRAL}; box-shadow: 0 7px 0 #d3cdbf; }}
.node.locked:hover {{ box-shadow: 0 10px 0 #d3cdbf; }}
.node .ring {{ position:absolute; inset:-9px; border-radius:50%; border:4px solid rgba(217,119,87,.25); }}
.node-label b {{ display:block; font-size:1.02rem; color:{TEXT}; }}
.node-label span {{ color:{TEXT_2}; font-size:.88rem; line-height:1.45; display:block; max-width:420px; }}
.node-label em {{ font-style:normal; font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
  color:{ACCENT_DARK}; }}

/* Mascot + speech bubble */
.buddy {{ display:flex; align-items:flex-end; gap:12px; }}
.buddy img {{ width:120px; height:auto; flex:none; }}
.bubble {{ position:relative; background:{SURFACE}; border:2px solid {BORDER}; border-bottom-width:4px;
  border-radius:18px; padding:12px 16px; font-weight:600; color:{TEXT}; margin-bottom:34px; }}
.bubble:after {{ content:""; position:absolute; left:-11px; bottom:18px; width:18px; height:18px; background:{SURFACE};
  border-left:2px solid {BORDER}; border-bottom:2px solid {BORDER}; transform: rotate(45deg); }}

/* Game */
.xp-chip {{ display:inline-flex; align-items:center; gap:6px; padding:6px 12px; border-radius:999px; font-weight:800;
  background:{SURFACE}; border:2px solid {BORDER}; border-bottom-width:4px; margin-right:8px; }}
.xp-bar {{ height:16px; border-radius:999px; background:#ece8de; overflow:hidden; border:2px solid {BORDER}; }}
.xp-bar > div {{ height:100%; background:{ACCENT}; border-radius:999px;
  box-shadow: inset 0 -4px 0 rgba(0,0,0,.12), inset 0 4px 0 rgba(255,255,255,.25); transition: width .6s; }}
.verdict {{ border-radius:18px; padding:16px 20px; font-weight:700; border:2px solid; border-bottom-width:5px; }}
.verdict.win  {{ background:#e9f6e5; border-color:#7cc46a; color:#2c6b1f; }}
.verdict.near {{ background:#fff3e6; border-color:#f0b37e; color:#8a4b14; }}
.verdict.miss {{ background:#fdeceb; border-color:#ec9a96; color:#8c2a24; }}
.chip-row {{ display:flex; flex-wrap:wrap; gap:8px; margin:6px 0 2px; }}
.chip {{ background:{SURFACE}; border:2px solid {BORDER}; border-bottom-width:4px; border-radius:14px; padding:6px 12px;
  font-weight:600; font-size:.9rem; }}
.chip b {{ color:{ACCENT_DARK}; }}
</style>
"""

ADVICE = {
    "Good": "Không khí trong lành! Ra ngoài chạy bộ thôi.",
    "Moderate": "Tạm ổn. Ai nhạy cảm thì đừng ở ngoài quá lâu nhé.",
    "Unhealthy for Sensitive Groups": "Hơi bụi rồi. Trẻ em và người lớn tuổi nên đeo khẩu trang.",
    "Unhealthy": "Bụi nhiều! Đeo khẩu trang và đóng cửa sổ nhé.",
    "Very Unhealthy": "Rất ô nhiễm. Hạn chế ra ngoài, bật máy lọc không khí.",
    "Hazardous": "Nguy hiểm! Ở trong nhà nếu có thể.",
}


def _mix(hex_color: str, with_hex: str, t: float) -> str:
    a = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(with_hex[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x * (1 - t) + y * t):02x}" for x, y in zip(a, b))


def mascot_uri(category: str, color: str) -> str:
    """'Bụi', a little dust cloud whose face follows the AQI category. Original artwork, pure SVG."""
    body = _mix(color, "#ffffff", .55)
    edge = _mix(color, "#141413", .25)
    masked = category in ("Unhealthy", "Very Unhealthy", "Hazardous")
    if category == "Good":
        mouth = '<path d="M92,118 Q110,140 128,118" fill="#7a2e1d" stroke="#141413" stroke-width="3"/>' \
                '<path d="M101,126 Q110,133 119,126" fill="#f28b82"/>'
    elif category == "Moderate":
        mouth = '<path d="M95,121 Q110,134 125,121" fill="none" stroke="#141413" stroke-width="4" stroke-linecap="round"/>'
    elif category == "Unhealthy for Sensitive Groups":
        mouth = ('<path d="M97,126 L123,126" stroke="#141413" stroke-width="4" stroke-linecap="round"/>'
                 '<path d="M150,70 q6,12 0,16 q-6,-4 0,-16z" fill="#7fc8f8" stroke="#3b8fc9" stroke-width="1.5"/>')
    else:
        mouth = ""
    mask = ('<path d="M58,104 Q40,98 34,86" stroke="#8fb5cf" stroke-width="3" fill="none"/>'
            '<path d="M162,104 Q180,98 186,86" stroke="#8fb5cf" stroke-width="3" fill="none"/>'
            '<rect x="70" y="104" width="80" height="38" rx="14" fill="#dff1fb" stroke="#8fb5cf" stroke-width="3"/>'
            '<path d="M78,116 H142 M78,126 H142" stroke="#b9d9ec" stroke-width="2.5"/>') if masked else ""
    brows = ('<path d="M74,72 L92,78 M146,72 L128,78" stroke="#141413" stroke-width="4" stroke-linecap="round"/>'
             if category in ("Very Unhealthy", "Hazardous") else "")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 190" width="220" height="190">
<style>
  .bob {{ animation: bob 2.6s ease-in-out infinite; transform-origin: 110px 150px; }}
  @keyframes bob {{ 0%,100% {{ transform: translateY(0) scale(1,1); }} 50% {{ transform: translateY(-7px) scale(1.02,.98); }} }}
  .blink {{ animation: blink 4.5s infinite; transform-origin: center 88px; }}
  @keyframes blink {{ 0%,92%,100% {{ transform: scaleY(1); }} 95% {{ transform: scaleY(.1); }} }}
  @media (prefers-reduced-motion: reduce) {{ .bob, .blink {{ animation: none; }} }}
</style>
<ellipse cx="110" cy="176" rx="62" ry="9" fill="#141413" opacity=".10"/>
<g class="bob">
  <g fill="{body}" stroke="{edge}" stroke-width="5" stroke-linejoin="round">
    <path d="M52,160 C22,160 18,118 46,112 C38,80 74,62 96,76 C106,44 158,46 164,82 C192,80 206,112 186,128
             C204,146 186,166 164,160 Z"/>
  </g>
  <ellipse cx="72" cy="112" rx="11" ry="7" fill="#f4a3a3" opacity=".75"/>
  <ellipse cx="148" cy="112" rx="11" ry="7" fill="#f4a3a3" opacity=".75"/>
  <g class="blink">
    <ellipse cx="88" cy="90" rx="10" ry="13" fill="#141413"/><circle cx="92" cy="85" r="4" fill="#fff"/>
    <ellipse cx="132" cy="90" rx="10" ry="13" fill="#141413"/><circle cx="136" cy="85" r="4" fill="#fff"/>
  </g>
  {brows}{mouth}{mask}
</g>
</svg>"""
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def buddy_html(category: str, color: str, line: str | None = None, size: int = 120) -> str:
    return (f'<div class="buddy"><img src="{mascot_uri(category, color)}" style="width:{size}px" alt="Bụi"/>'
            f'<div class="bubble">{line or ADVICE[category]}</div></div>')


def path_html(steps: list[tuple[str, str, str, str, bool]]) -> str:
    """Zig-zag lesson path. steps: (num, title, body, when, done)."""
    offsets = [0, 70, 120, 70, 0, 70]
    rows = []
    for i, (num, title, body, when, done) in enumerate(steps):
        cls = "node" if done else "node locked"
        ring = '<div class="ring"></div>' if done and i == sum(s[4] for s in steps) - 1 else ""
        rows.append(f'<div class="path-row" style="margin-left:{offsets[i % len(offsets)]}px">'
                    f'<div class="{cls}">{ring}{num if done else "🔒"}</div>'
                    f'<div class="node-label"><em>{when}</em><b>{title}</b><span>{body}</span></div></div>')
    return f'<div class="path">{"".join(rows)}</div>'


def xp_html(xp: int, streak: int, rounds: int, wins: int) -> str:
    level, into = divmod(xp, 50)
    return (f'<span class="xp-chip">🔥 {streak} chuỗi thắng</span><span class="xp-chip">⭐ {xp} XP</span>'
            f'<span class="xp-chip">🏆 {wins}/{rounds} lần thắng model</span>'
            f'<div style="margin-top:12px" class="eyebrow">Cấp {level + 1} · còn {50 - into} XP để lên cấp</div>'
            f'<div class="xp-bar" style="margin-top:6px"><div style="width:{into * 2}%"></div></div>')


NAV_CSS = f"""
<style>
/* ---------- Sidebar as a navigation rail ---------- */
[data-testid="stSidebar"] {{ background: {SURFACE} !important; border-right: 2px solid {BORDER} !important; }}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{ padding: 18px 14px; }}
[data-testid="stSidebarHeader"] {{ height: 8px; padding: 0; }}
.brand {{ display:flex; align-items:center; gap:10px; padding: 4px 8px 18px; }}
.brand img {{ width:54px; height:auto; }}
.brand .word {{ font-weight:900; font-size:1.5rem; color:{ACCENT}; letter-spacing:-.02em; line-height:1; }}
.brand .sub {{ font-size:.78rem; color:{TEXT_2}; font-weight:700; margin-top:3px; }}

[data-testid="stSidebar"] .stButton {{ margin-bottom: -6px; }}
[data-testid="stSidebar"] .stButton button {{
  justify-content: flex-start !important; padding: 10px 14px !important; min-height: 50px;
  background: transparent !important; border: 2px solid transparent !important; border-bottom-width: 2px !important;
  box-shadow: none !important; transform: none !important; color: {TEXT_2} !important;
}}
[data-testid="stSidebar"] .stButton button > div {{ justify-content: flex-start !important; gap: 14px; }}
[data-testid="stSidebar"] .stButton button p {{
  font-size: .95rem; font-weight: 900 !important; letter-spacing: .05em; text-transform: uppercase;
}}
[data-testid="stSidebar"] .stButton button [data-testid="stIconMaterial"] {{ font-size: 1.55rem; color: {NEUTRAL}; }}
[data-testid="stSidebar"] .stButton button:hover {{ background: {SURFACE_2} !important; color: {TEXT} !important; }}
[data-testid="stSidebar"] .stButton button[kind="primary"] {{
  background: #fdf0ea !important; border-color: #f2c2ae !important; color: {ACCENT_DARK} !important;
}}
[data-testid="stSidebar"] .stButton button[kind="primary"] [data-testid="stIconMaterial"] {{ color: {ACCENT}; }}
.side-foot {{ margin-top: 26px; padding: 0 12px; font-size: .8rem; color: {NEUTRAL}; line-height: 1.6; }}

</style>
"""


def brand_html(color: str, category: str) -> str:
    return (f'<div class="brand"><img src="{mascot_uri(category, color)}" alt="Bụi"/>'
            f'<div><div class="word">bụi.hn</div><div class="sub">Dự báo PM2.5 · MLOps</div></div></div>')


def sidebar_footer_html(n_days: int, last_day) -> str:
    return (f'<div class="side-foot">{n_days:,} ngày dữ liệu · mới nhất {last_day:%d/%m}<br/>'
            'Tự chạy 07:00 mỗi sáng (giờ Hà Nội)</div>')
