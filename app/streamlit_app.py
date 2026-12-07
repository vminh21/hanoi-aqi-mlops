"""Interactive UI to explore and test the Hanoi PM2.5 pipeline.

    make ui     # http://localhost:8501

Page loads only read local files (data/, mlflow.db). Open-Meteo is called only
when you press a button in the "Pipeline" tab.

Without local data (the hosted demo), the app reads the state that the GitHub
Actions pipeline publishes on the `state` branch instead; see demo_state.py.
"""
from __future__ import annotations

import os
from textwrap import dedent
import subprocess
import sys
from datetime import timedelta

import altair as alt
import mlflow
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from sklearn.metrics import mean_absolute_error

import demo_state
import ui_style as ui

DEMO = demo_state.enable_if_needed()  # before importing aqi: it may set AQI_HOME

from aqi import config, monitor  # noqa: E402
from aqi.features import TARGET, feature_columns, make_features  # noqa: E402
from aqi.predict import build_input, us_aqi_category  # noqa: E402
from aqi.train import evaluation_model_uri, model_input, time_split  # noqa: E402

st.set_page_config(page_title="Hanoi PM2.5 · MLOps", page_icon=":material/air:", layout="wide")
st.markdown(ui.PAGE_CSS + ui.PLAY_CSS + ui.NAV_CSS, unsafe_allow_html=True)


@st.cache_resource(ttl=3600, show_spinner="Đang tải dữ liệu mới nhất mà pipeline đã chạy trên GitHub…")
def sync_demo_state() -> pd.Timestamp:
    """Refresh the published pipeline state at most once an hour."""
    demo_state.download_state(config.HOME)
    st.cache_data.clear()
    return pd.Timestamp.now(tz=config.TIMEZONE)


if DEMO:
    try:
        synced_at = sync_demo_state()
    except Exception as err:  # network or the state branch is missing
        st.error(f"Không tải được dữ liệu của pipeline ({type(err).__name__}). Thử tải lại trang sau.",
                 icon=":material/cloud_off:")
        st.stop()

GRID_PATH = config.DATA_DIR / "grid.parquet"  # written by `make grid`, never fetched on page load

# US EPA 2024 breakpoints for 24h PM2.5, with the official AQI colours.
AQI_BANDS = [
    (0.0, 9.0, "Good", "Tốt", "#00e400"),
    (9.0, 35.4, "Moderate", "Trung bình", "#ffff00"),
    (35.4, 55.4, "Unhealthy for Sensitive Groups", "Kém (nhóm nhạy cảm)", "#ff7e00"),
    (55.4, 125.4, "Unhealthy", "Xấu", "#ff0000"),
    (125.4, 225.4, "Very Unhealthy", "Rất xấu", "#8f3f97"),
    (225.4, 500.0, "Hazardous", "Nguy hại", "#7e0023"),
]
CATEGORY_VI = {en: vi for _, _, en, vi, _ in AQI_BANDS}
CATEGORY_COLOR = {en: c for _, _, en, _, c in AQI_BANDS}

FEATURE_INFO = {
    "pm25_today": "PM2.5 trung bình hôm nay (ngày t)",
    "pm25_max_today": "PM2.5 cao nhất trong ngày t",
    "pm25_lag_1": "PM2.5 trung bình 1 ngày trước (t−1)",
    "pm25_lag_2": "PM2.5 trung bình 2 ngày trước (t−2)",
    "pm25_lag_3": "PM2.5 trung bình 3 ngày trước (t−3)",
    "pm25_lag_7": "PM2.5 trung bình 7 ngày trước (t−7)",
    "pm25_roll_3": "Trung bình PM2.5 của 3 ngày gần nhất",
    "pm25_roll_7": "Trung bình PM2.5 của 7 ngày gần nhất",
    "pm25_roll_14": "Trung bình PM2.5 của 14 ngày gần nhất",
    "temperature_2m_mean": "Nhiệt độ trung bình (°C)",
    "relative_humidity_2m_mean": "Độ ẩm trung bình (%)",
    "precipitation_sum": "Tổng lượng mưa (mm)",
    "wind_speed_10m_max": "Tốc độ gió lớn nhất (km/h)",
    "wind_dir_sin": "Hướng gió (thành phần sin)",
    "wind_dir_cos": "Hướng gió (thành phần cos)",
    "doy_sin": "Mùa trong năm của ngày t+1 (sin)",
    "doy_cos": "Mùa trong năm của ngày t+1 (cos)",
    "dow_tomorrow": "Thứ trong tuần của ngày t+1 (0 = thứ Hai)",
    "fc_temp_next": "Dự báo nhiệt độ ngày t+1 (°C)",
    "fc_rh_next": "Dự báo độ ẩm ngày t+1 (%)",
    "fc_precip_next": "Dự báo lượng mưa ngày t+1 (mm)",
    "fc_wind_next": "Dự báo gió mạnh nhất ngày t+1 (km/h)",
    "fc_rain_change": "Mưa ngày t+1 (dự báo) trừ mưa hôm nay",
    "fc_wind_change": "Gió ngày t+1 (dự báo) trừ gió hôm nay",
}


# ---------------------------------------------------------------- data access

@st.cache_data
def load_daily() -> pd.DataFrame:
    return pd.read_parquet(config.RAW_PATH)


@st.cache_data
def registry() -> pd.DataFrame:
    """One row per registered model version, with the metrics of the run that produced it."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = mlflow.MlflowClient()
    rows = []
    for v in client.search_model_versions(f"name='{config.MODEL_NAME}'"):
        run = client.get_run(v.run_id)
        m, p, t = run.data.metrics, run.data.params, run.data.tags
        rows.append({
            "version": int(v.version),
            "created": pd.Timestamp(v.creation_timestamp, unit="ms", tz="UTC").tz_convert(config.TIMEZONE),
            "test_mae": m.get("test_mae"),
            "baseline_mae": m.get("test_baseline_mae"),
            "valid_mae": m.get("valid_mae"),
            "train_end": p.get("train_end"),
            "test_end": p.get("test_end"),
            "refit_end": p.get("refit_end"),
            "gate_reason": t.get("gate_reason", "(registered before the quality gate existed)"),
            "run_id": v.run_id,
        })
    return pd.DataFrame(rows).sort_values("version", ascending=False).reset_index(drop=True)


@st.cache_data
def gate_history() -> pd.DataFrame:
    """Every training run, including the ones the quality gate rejected."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    runs = mlflow.search_runs(experiment_names=[config.EXPERIMENT_NAME],
                              order_by=["start_time DESC"])
    cols = {"start_time": "Thời điểm", "metrics.test_mae": "Test MAE",
            "metrics.test_baseline_mae": "Baseline MAE",
            "metrics.test_current_model_mae": "MAE model đang dùng",
            "tags.registered": "Được đăng ký?", "tags.gate_reason": "Lý do"}
    out = runs[[c for c in cols if c in runs.columns]].rename(columns=cols)
    if "Thời điểm" in out:
        out["Thời điểm"] = out["Thời điểm"].dt.tz_convert(config.TIMEZONE).dt.strftime("%Y-%m-%d %H:%M")
    return out


@st.cache_resource
def load_model(version: int):
    """The registered model: what production forecasts with (a refit on all data, for newer versions)."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    return mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}/{version}")


@st.cache_resource
def load_eval_model(version: int):
    """The version's holdout model, which never saw the test window. Used for every evaluation."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    return mlflow.pyfunc.load_model(evaluation_model_uri(version))


@st.cache_data
def test_frame(version: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(features of the current test window, actual/model/baseline per forecast day)."""
    feats = make_features(load_daily())
    _, _, test = time_split(feats, 180, 180)
    model = load_eval_model(version)
    pred = model.predict(model_input(model, test[feature_columns(feats)]))
    curves = pd.DataFrame({"Thực tế": test[TARGET].to_numpy(), "Model": pred,
                           "Baseline (mai = hôm nay)": test["pm25_today"].to_numpy()},
                          index=test.index + pd.Timedelta(days=1))
    return test, curves


@st.cache_data
def permutation_importance(version: int, repeats: int = 5) -> pd.DataFrame:
    """How much test MAE rises when one feature is shuffled. Bigger = the model relies on it more."""
    test, _ = test_frame(version)
    model = load_eval_model(version)
    cols = list(model_input(model, test.drop(columns=TARGET)).columns)
    base = mean_absolute_error(test[TARGET], model.predict(test[cols]))
    rng = np.random.default_rng(0)
    rows = []
    for col in cols:
        rises = []
        for _ in range(repeats):
            shuffled = test[cols].copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            rises.append(mean_absolute_error(test[TARGET], model.predict(shuffled)) - base)
        rows.append({"feature": col, "mô tả": FEATURE_INFO.get(col, col), "MAE tăng thêm": np.mean(rises)})
    return pd.DataFrame(rows).sort_values("MAE tăng thêm", ascending=False)


@st.cache_data
def forecast_history() -> pd.DataFrame:
    files = sorted(config.PREDICTIONS_DIR.glob("*.parquet")) if config.PREDICTIONS_DIR.exists() else []
    if not files:
        return pd.DataFrame()
    preds = pd.concat([pd.read_parquet(f) for f in files])
    daily = load_daily()
    out = pd.DataFrame({
        "Ngày được dự báo": preds["target_date"].dt.date,
        "Dự báo PM2.5": preds["pm25_pred"].round(1),
        "Mức AQI dự báo": preds["aqi_category"].map(CATEGORY_VI),
        # Forecasts saved before version pinning stored the alias "latest".
        "Model": preds["model_uri"].str.rsplit("/", n=1).str[-1].map(
            lambda v: f"v{v}" if v.isdigit() else "latest (chưa ghi version)"),
    }).reset_index(drop=True)
    actual = daily["pm25_mean"].reindex(pd.to_datetime(out["Ngày được dự báo"]))
    out["Thực tế PM2.5"] = actual.round(1).to_numpy()
    out["Sai số"] = (out["Dự báo PM2.5"] - out["Thực tế PM2.5"]).round(1)
    return out.sort_values("Ngày được dự báo", ascending=False)


def clear_caches() -> None:
    st.cache_data.clear()
    st.cache_resource.clear()



@st.cache_data
def load_grid() -> pd.DataFrame | None:
    return pd.read_parquet(GRID_PATH) if GRID_PATH.exists() else None


# ---------------------------------------------------------------- small views

def aqi_pill(pm25: float) -> str:
    cat = us_aqi_category(pm25)
    color = CATEGORY_COLOR[cat]
    text = "#000" if cat in ("Good", "Moderate") else "#fff"
    return f'<span class="aqi-pill" style="background:{color};color:{text}">{CATEGORY_VI[cat]}</span>'


def aqi_legend() -> str:
    items = "".join(f'<span><i style="background:{c}"></i>{vi} ({lo:g}–{hi:g})</span>'
                    for lo, hi, _, vi, c in AQI_BANDS[:5])
    return f'<div class="legend-row">{items}<span><i style="background:{AQI_BANDS[5][4]}"></i>' \
           f'{AQI_BANDS[5][3]} (&gt;225.4)</span></div>'


def big_value(label: str, value: float | None, sub: str = "", muted: bool = False) -> str:
    if value is None or pd.isna(value):
        body = '<div class="big-num muted" style="font-size:1.4rem">Chưa có số liệu</div>'
    else:
        color = ui.TEXT_2 if muted else ui.TEXT
        body = (f'<div class="big-num" style="color:{color}">{value:.1f}<small>µg/m³</small></div>'
                f'<div style="margin-top:8px">{aqi_pill(value)}</div>')
    sub_html = f'<div class="muted" style="font-size:.85rem;margin-top:10px">{sub}</div>' if sub else ""
    return f'<div class="card"><div class="eyebrow">{label}</div><div style="margin-top:8px">{body}</div>{sub_html}</div>'


def aqi_band_layer(y_max: float) -> alt.Chart:
    bands = pd.DataFrame([{"lo": lo, "hi": min(hi, y_max), "Mức": vi, "color": c}
                          for lo, hi, _, vi, c in AQI_BANDS if lo < y_max])
    return alt.Chart(bands).mark_rect(opacity=0.10).encode(
        y="lo:Q", y2="hi:Q", color=alt.Color("color:N", scale=None),
        tooltip=["Mức:N", alt.Tooltip("lo:Q", title="từ"), alt.Tooltip("hi:Q", title="đến")],
    )


def styled(chart: alt.Chart) -> alt.Chart:
    """Recessive axes and grid on the dark surface."""
    return chart.configure(background="transparent", font="Nunito").configure_axis(
        labelColor=ui.TEXT_2, titleColor=ui.TEXT_2, gridColor=ui.GRID, domainColor=ui.BORDER,
        tickColor=ui.BORDER, labelFontSize=11, titleFontSize=12, titleFontWeight=500,
    ).configure_view(strokeWidth=0).configure_legend(
        labelColor=ui.TEXT_2, titleColor=ui.TEXT_2, orient="top", labelFontSize=12,
    )


def run_command(args: list[str], timeout: int) -> None:
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1", "PYTHONUNBUFFERED": "1"}
    with st.spinner(f"Đang chạy `python {' '.join(args)}` …"):
        try:
            proc = subprocess.run([sys.executable, *args], cwd=config.ROOT, env=env,
                                  capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            st.error(f"Quá {timeout // 60} phút mà chưa xong nên đã dừng.")
            return
    output = (proc.stdout + proc.stderr).strip()
    # Keep the lines a human cares about; Prefect and MLflow are chatty.
    keep = [ln for ln in output.splitlines()
            if any(k in ln for k in ("Upserted", "Updated", "Saved", "PM2.5", "MAE", "Registered", "Kept",
                                     "registered", "Finished in state", "Error", "error", "incomplete"))]
    if proc.returncode == 0:
        st.success("Xong", icon=":material/check_circle:")
    else:
        st.error(f"Lỗi (exit code {proc.returncode})", icon=":material/error:")
    st.code("\n".join(keep) or output[-3000:], language="text")
    with st.expander("Log đầy đủ"):
        st.code(output[-20000:], language="text")
    clear_caches()


def section(title: str, lead: str = "") -> None:
    st.markdown(f"### {title}")
    if lead:
        st.markdown(f'<p class="muted" style="margin-top:-6px">{lead}</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------- guard

if not config.RAW_PATH.exists():
    st.error("Chưa có dữ liệu. Chạy `make ingest` rồi `make train` trước, sau đó tải lại trang.")
    st.stop()

daily = load_daily()
reg = registry()
if reg.empty:
    st.error("Chưa có model nào được đăng ký. Chạy `make train` rồi tải lại trang.")
    st.stop()
latest_version = int(reg["version"].max())
yesterday = config.today() - timedelta(days=1)

# ---------------------------------------------------------------- layout: nav sidebar + content + right rail

PAGES = {
    "overview": (":material/home:", "Tổng quan"),
    "data": (":material/monitoring:", "Dữ liệu"),
    "try": (":material/science:", "Thử dự báo"),
    "game": (":material/sports_esports:", "Thử thách"),
    "model": (":material/model_training:", "Model"),
    "pipeline": (":material/play_circle:", "Pipeline"),
}
hist = forecast_history()
if not hist.empty:
    last = hist.iloc[0]
    hero_pm, hero_target = float(last["Dự báo PM2.5"]), last["Ngày được dự báo"]
    hero_model = (f"Model {last['Model']} · " if last["Model"].startswith("v") else "") + "Lưu bởi flow daily-forecast"
    base_row = daily["pm25_mean"].get(pd.Timestamp(hero_target) - pd.Timedelta(days=1))
else:  # no production forecast yet: compute one in memory for the last complete day
    run_d = min(daily.index.max().date(), yesterday)
    prod_model = load_model(latest_version)
    hero_pm = float(prod_model.predict(model_input(prod_model, build_input(daily, run_d)))[0])
    hero_target, hero_model = run_d + timedelta(days=1), f"Model v{latest_version} · tính trực tiếp"
    base_row = daily["pm25_mean"].get(pd.Timestamp(run_d))
cat = us_aqi_category(hero_pm)

with st.sidebar:
    st.markdown(ui.brand_html(CATEGORY_COLOR[cat], cat), unsafe_allow_html=True)
    st.session_state.setdefault("page", "overview")
    for key, (icon, label) in PAGES.items():
        if st.button(label, icon=icon, key=f"nav_{key}", width="stretch",
                     type="primary" if st.session_state.page == key else "secondary"):
            st.session_state.page = key
            st.rerun()
    page = st.session_state.page
    st.markdown(ui.sidebar_footer_html(len(daily), daily.index.max()), unsafe_allow_html=True)

main = st.container()
version = st.session_state.get("version_sel", latest_version)

model = load_eval_model(version)
row_v = reg.set_index("version").loc[version]
prod = reg.set_index("version").loc[latest_version]

with main:
    # ---------------------------------------------------------------- overview

    if page == "overview":
        st.html(ui.hero_html(hero_pm, CATEGORY_VI[cat], CATEGORY_COLOR[cat], f"{hero_target:%d/%m/%Y}",
                             hero_model, None if base_row is None or pd.isna(base_row) else float(base_row),
                             overlay=ui.buddy_html(cat, CATEGORY_COLOR[cat], size=110)))
        done = hist.dropna(subset=["Sai số"]) if not hist.empty else hist
        c1, c2, c3 = st.columns(3)
        c1.markdown(ui.stat_card("Sai số trung bình", f"{prod['test_mae']:.1f}", "µg/m³",
                                 note=f"tốt hơn cách đoán “mai = hôm nay” "
                                      f"{(1 - prod['test_mae'] / prod['baseline_mae']) * 100:.0f}%"),
                    unsafe_allow_html=True)
        c2.markdown(ui.stat_card("Dữ liệu", f"{len(daily):,}", "ngày",
                                 note=f"từ {daily.index.min():%m/%Y} đến {daily.index.max():%d/%m/%Y}"),
                    unsafe_allow_html=True)
        c3.markdown(ui.stat_card("Model đang chạy", f"v{latest_version}",
                                 note="tự kiểm tra và retrain mỗi thứ Hai"), unsafe_allow_html=True)

        st.write("")
        section("Mỗi ngày hệ thống làm gì?")
        st.markdown(ui.path_html([
            ("1", "Lấy dữ liệu", "PM2.5 và thời tiết hôm qua từ Open-Meteo.", "07:00", True),
            ("2", "Dự báo", "Model đoán PM2.5 trung bình của ngày mai.", "07:00", True),
            ("3", "Lưu kết quả", "Để hôm sau so với thực tế.", "07:00", True),
            ("4", "Retrain", "Train lại với dữ liệu mới, chỉ dùng nếu qua kiểm tra chất lượng.", "thứ Hai", True),
            ("5", "Theo dõi", "So dự báo hôm qua với thực tế, cảnh báo nếu model thua baseline.", "07:00", True),
        ]), unsafe_allow_html=True)

        st.write("")
        with st.expander("Giải thích thêm", icon=":material/lightbulb:"):
            st.markdown(dedent("""
    - **PM2.5:** bụi mịn ≤ 2.5 µm, đo bằng µg/m³. Màu AQI theo mốc của US EPA.
    - **Sai số (MAE):** trung bình model đoán lệch bao nhiêu µg/m³. Càng thấp càng tốt.
    - **Cách đoán “mai = hôm nay”:** mốc so sánh đơn giản nhất. Model phải thắng được nó mới có ý nghĩa.
    - **Không gian lận dữ liệu:** model chỉ được nhìn những gì đã biết vào cuối ngày. Có unit test kiểm tra điều này.
    - **Retrain có kiểm duyệt:** model mới phải thắng model cũ trên cùng một bộ đề thì mới được thay vào.
    """))

    # ---------------------------------------------------------------- 3D map

    if page == "data":
        grid = load_grid()
        if grid is None:
            st.info("Chưa có dữ liệu bản đồ. Vào tab **Pipeline** và bấm *Tải dữ liệu bản đồ*, hoặc chạy `make grid`.",
                    icon=":material/map:")
        else:
            section("PM2.5 trên vùng đồng bằng sông Hồng",
                    "Mỗi cột là một ô lưới CAMS khoảng 45 × 45 km. Chiều cao và màu cho biết PM2.5 trung bình ngày. "
                    "Giữ Ctrl (hoặc chuột phải) rồi kéo để xoay, cuộn để zoom.")
            days = sorted(grid["date"].dt.date.unique())
            day = st.select_slider("Ngày", options=days, value=days[-1], format_func=lambda d: f"{d:%d/%m}")
            g = grid[grid["date"].dt.date == day].copy()

            def rgba(pm: float) -> list[int]:
                h = CATEGORY_COLOR[us_aqi_category(pm)].lstrip("#")
                return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [215]

            g["color"] = g["pm25"].map(rgba)
            g["label"] = g["pm25"].map(lambda v: f"{v:.1f} µg/m³ · {CATEGORY_VI[us_aqi_category(v)]}")
            g["is_hanoi"] = (g["lat"].sub(config.LATITUDE).abs() < 1e-3) & (g["lon"].sub(config.LONGITUDE).abs() < 1e-3)

            columns = pdk.Layer(
                "ColumnLayer", data=g, get_position=["lon", "lat"], get_elevation="pm25",
                elevation_scale=1500, radius=15000, disk_resolution=4, angle=45,
                get_fill_color="color", pickable=True, auto_highlight=True, extruded=True,
                get_line_color=[20, 20, 19, 40], material={"ambient": .45, "diffuse": .6, "shininess": 40},
            )
            deck = pdk.Deck(
                layers=[columns], map_provider="carto", map_style="light",
                initial_view_state=pdk.ViewState(latitude=config.LATITUDE - .25, longitude=config.LONGITUDE,
                                                 zoom=6.5, pitch=48, bearing=-15),
                tooltip={"html": "<b>{label}</b><br/>lat {lat}, lon {lon}",
                         "style": {"backgroundColor": "#ffffff", "color": "#141413", "fontSize": "12px", "border": "1px solid #e6e3da"}},
            )
            left, right = st.columns([3, 1])
            with left:
                st.pydeck_chart(deck, height=560)
                st.markdown(aqi_legend(), unsafe_allow_html=True)
            with right:
                hn = g.loc[g["is_hanoi"], "pm25"]
                st.markdown(ui.stat_card("Ô chứa Hà Nội", f"{hn.iloc[0]:.1f}" if len(hn) else "—", "µg/m³",
                                         note=CATEGORY_VI[us_aqi_category(hn.iloc[0])] if len(hn) else ""),
                            unsafe_allow_html=True)
                st.write("")
                st.markdown(ui.stat_card("Cao nhất vùng", f"{g['pm25'].max():.1f}", "µg/m³",
                                         note=f"thấp nhất {g['pm25'].min():.1f}"), unsafe_allow_html=True)
                st.write("")
                st.caption("Dữ liệu mô phỏng của CAMS, không phải trạm đo. Lưới gốc ~0.4°, nên bản đồ cố tình "
                           "không zoom tới cấp quận: lấy mẫu dày hơn chỉ cho ra giá trị nội suy.")

    # ---------------------------------------------------------------- data

    if page == "data":
        section("PM2.5 theo ngày", "Dải màu nền là các mức AQI. Rê chuột lên đường để xem số liệu từng ngày.")
        min_d, max_d = daily.index.min().date(), daily.index.max().date()
        start, end = st.slider("Khoảng thời gian", min_value=min_d, max_value=max_d,
                               value=(max(min_d, max_d - timedelta(days=365)), max_d), format="DD/MM/YYYY",
                               label_visibility="collapsed")
        view = daily.loc[str(start):str(end)].reset_index()
        y_max = float(view["pm25_mean"].max()) * 1.1
        hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
        base = alt.Chart(view).encode(x=alt.X("date:T", title=None))
        line = base.mark_line(color=ui.ACCENT, strokeWidth=2).encode(
            y=alt.Y("pm25_mean:Q", title="PM2.5 trung bình ngày (µg/m³)", scale=alt.Scale(domain=[0, y_max])))
        rule = base.mark_rule(color=ui.NEUTRAL).encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("date:T", title="Ngày", format="%d/%m/%Y"),
                     alt.Tooltip("pm25_mean:Q", title="PM2.5 TB", format=".1f"),
                     alt.Tooltip("pm25_max:Q", title="PM2.5 max", format=".1f"),
                     alt.Tooltip("precipitation_sum:Q", title="Mưa (mm)", format=".1f"),
                     alt.Tooltip("wind_speed_10m_max:Q", title="Gió max (km/h)", format=".1f")],
        ).add_params(hover)
        dot = base.mark_circle(size=70, color=ui.ACCENT, stroke=ui.BG, strokeWidth=2).encode(
            y="pm25_mean:Q", opacity=alt.condition(hover, alt.value(1), alt.value(0)))
        st.altair_chart(styled((aqi_band_layer(y_max) + line + rule + dot).properties(height=340)), width="stretch")
        st.markdown(aqi_legend(), unsafe_allow_html=True)

        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            section("Trung bình theo tháng")
            monthly = daily.groupby(daily.index.month)["pm25_mean"].mean().rename_axis("tháng").reset_index()
            st.altair_chart(styled(alt.Chart(monthly).mark_bar(color=ui.ACCENT, cornerRadiusTopLeft=4,
                                                               cornerRadiusTopRight=4, width={"band": .7}).encode(
                x=alt.X("tháng:O", title="Tháng", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("pm25_mean:Q", title="PM2.5 TB (µg/m³)"),
                tooltip=[alt.Tooltip("tháng:O", title="Tháng"), alt.Tooltip("pm25_mean:Q", title="PM2.5 TB", format=".1f")],
            ).properties(height=250)), width="stretch")
            st.caption("Dữ liệu CAMS gần như **không có mùa**: các tháng chỉ chênh nhau 40–58 µg/m³, trong khi thực tế "
                       "Hà Nội ô nhiễm nặng nhất vào mùa khô. Đây là lý do roadmap có mục chuyển sang dữ liệu trạm đo của OpenAQ.")
        with c2:
            section("Thời tiết ảnh hưởng thế nào?")
            weather = st.selectbox("Biến thời tiết", ["wind_speed_10m_max", "precipitation_sum",
                                                      "relative_humidity_2m_mean", "temperature_2m_mean"],
                                   format_func=lambda c: FEATURE_INFO[c], label_visibility="collapsed")
            st.altair_chart(styled(alt.Chart(daily.reset_index()).mark_circle(size=16, opacity=.4, color=ui.ACCENT).encode(
                x=alt.X(f"{weather}:Q", title=FEATURE_INFO[weather]),
                y=alt.Y("pm25_mean:Q", title="PM2.5 TB (µg/m³)"),
                tooltip=[alt.Tooltip("date:T", title="Ngày", format="%d/%m/%Y"),
                         alt.Tooltip("pm25_mean:Q", title="PM2.5", format=".1f"),
                         alt.Tooltip(f"{weather}:Q", title=FEATURE_INFO[weather], format=".1f")],
            ).properties(height=250)), width="stretch")
            corr = daily[weather].corr(daily["pm25_mean"])
            st.caption(f"Tương quan với PM2.5: **{corr:+.2f}**. Gió mạnh và mưa làm bụi phân tán, nên tương quan âm.")

        with st.expander("Bảng dữ liệu thô", icon=":material/table:"):
            st.dataframe(daily.sort_index(ascending=False).round(2), width="stretch")

    # ---------------------------------------------------------------- try a forecast


    def forecast_tab() -> None:
        section("Thử dự báo cho một ngày bất kỳ",
                "Chọn ngày t, model sẽ dự báo PM2.5 của ngày t+1. Trang này dùng bản đánh giá của model (chỉ train "
                "trên dữ liệu cũ) để phép thử công bằng, và không lưu kết quả.")
        first_ok = daily.index.min().date() + timedelta(days=14)
        last_ok = min(daily.index.max().date(), yesterday)
        run_date = st.date_input("Ngày t", value=last_ok, min_value=first_ok, max_value=last_ok, format="DD/MM/YYYY")

        try:
            x_row = build_input(daily, run_date)
        except ValueError as err:
            st.error(str(err))
            return
        pred = float(model.predict(model_input(model, x_row))[0])
        target = run_date + timedelta(days=1)
        actual = daily["pm25_mean"].get(pd.Timestamp(target))
        baseline = float(x_row["pm25_today"].iloc[0])

        c1, c2, c3 = st.columns(3)
        c1.markdown(big_value(f"Model v{version} · {target:%d/%m/%Y}", pred), unsafe_allow_html=True)
        c2.markdown(big_value("Baseline · mai = hôm nay", baseline, muted=True), unsafe_allow_html=True)
        if actual is not None and not pd.isna(actual):
            winner = "model" if abs(pred - actual) < abs(baseline - actual) else "baseline"
            sub = (f"Model lệch {abs(pred - actual):.1f}, baseline lệch {abs(baseline - actual):.1f}. "
                   f"Lần này <b>{winner}</b> đúng hơn.")
            c3.markdown(big_value("Thực tế", float(actual), sub), unsafe_allow_html=True)
        else:
            c3.markdown(big_value("Thực tế", None, "Ngày này chưa xảy ra hoặc chưa có số liệu."),
                        unsafe_allow_html=True)

        st.write("")
        train_end = pd.Timestamp(row_v["train_end"]).date() if row_v["train_end"] else None
        if train_end and run_date <= train_end:
            st.warning(f"Ngày này nằm trong **tập train** của v{version} (train đến {train_end:%d/%m/%Y}). Model đã "
                       f"học giai đoạn này nên kết quả đẹp hơn thực tế. Muốn thử công bằng, hãy chọn ngày sau "
                       f"{train_end:%d/%m/%Y}.", icon=":material/warning:")
        else:
            st.success(f"Model v{version} (bản đánh giá, train đến {train_end:%d/%m/%Y}) chưa từng thấy ngày này, "
                       "nên đây là phép thử công bằng.",
                       icon=":material/verified:")

        c1, c2 = st.columns([3, 2])
        with c1:
            recent = daily["pm25_mean"].loc[pd.Timestamp(run_date) - pd.Timedelta(days=14):pd.Timestamp(run_date)]
            hist_df = recent.rename("pm25").reset_index()
            pts = pd.DataFrame({"date": [pd.Timestamp(target)] * 2, "pm25": [pred, baseline],
                                "Đường": [f"Model v{version}", "Baseline"]})
            if actual is not None and not pd.isna(actual):
                pts = pd.concat([pts, pd.DataFrame({"date": [pd.Timestamp(target)], "pm25": [actual],
                                                    "Đường": ["Thực tế"]})])
            scale = alt.Scale(domain=[f"Model v{version}", "Baseline", "Thực tế"],
                              range=[ui.ACCENT, ui.NEUTRAL, ui.TEXT])
            chart = (
                alt.Chart(hist_df).mark_line(color=ui.TEXT, strokeWidth=2).encode(
                    x=alt.X("date:T", title=None), y=alt.Y("pm25:Q", title="PM2.5 TB (µg/m³)"))
                + alt.Chart(hist_df).mark_circle(size=60, color=ui.TEXT).encode(
                    x="date:T", y="pm25:Q",
                    tooltip=[alt.Tooltip("date:T", title="Ngày", format="%d/%m/%Y"),
                             alt.Tooltip("pm25:Q", title="PM2.5", format=".1f")])
                + alt.Chart(pts).mark_point(size=180, filled=True, strokeWidth=2, stroke=ui.BG).encode(
                    x="date:T", y="pm25:Q", color=alt.Color("Đường:N", scale=scale, title=None),
                    shape=alt.Shape("Đường:N", scale=alt.Scale(
                        domain=[f"Model v{version}", "Baseline", "Thực tế"], range=["circle", "diamond", "square"]),
                        title=None),
                    tooltip=["Đường:N", alt.Tooltip("pm25:Q", title="PM2.5", format=".1f")])
            ).properties(height=300, title=alt.Title("14 ngày trước và điểm dự báo", color=ui.TEXT_2,
                                                     fontWeight=500, fontSize=13, anchor="start"))
            st.altair_chart(styled(chart), width="stretch")
        with c2:
            st.markdown('<div class="eyebrow" style="margin-bottom:6px">Model đã nhìn thấy gì</div>',
                        unsafe_allow_html=True)
            shown = x_row.T.reset_index()
            shown.columns = ["feature", "giá trị"]
            shown["feature"] = shown["feature"].map(FEATURE_INFO)
            st.dataframe(shown.round(2), width="stretch", hide_index=True, height=300)


    if page == "try":
        forecast_tab()

    # ---------------------------------------------------------------- game

    WEEKDAYS_VI = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]


    def game_tab() -> None:
        ss = st.session_state
        for key, val in {"xp": 0, "streak": 0, "rounds": 0, "wins": 0, "round_id": 0, "revealed": False}.items():
            ss.setdefault(key, val)

        # Questions come from the test window, which the production model never trained on.
        test, _ = test_frame(latest_version)
        cols = [c for c in test.columns if c != TARGET]
        rng = np.random.default_rng(2026 + ss.round_id)
        t = test.index[int(rng.integers(len(test)))]
        actual = float(test.at[t, TARGET])
        base = float(test.at[t, "pm25_today"])
        eval_model = load_eval_model(latest_version)
        pred = float(eval_model.predict(model_input(eval_model, test.loc[[t], cols]))[0])
        tomorrow = t + pd.Timedelta(days=1)

        st.markdown(ui.xp_html(ss.xp, ss.streak, ss.rounds, ss.wins), unsafe_allow_html=True)
        st.write("")
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.markdown(f'<div class="eyebrow">Câu {ss.rounds + (0 if ss.revealed else 1)}</div>', unsafe_allow_html=True)
            st.markdown(f"### Hôm nay là {WEEKDAYS_VI[t.day_of_week]}, {t:%d/%m/%Y}. "
                        f"PM2.5 trung bình ngày mai sẽ là bao nhiêu?")
            week = daily["pm25_mean"].loc[t - pd.Timedelta(days=6):t].rename("pm25").reset_index()
            week["label"] = week["date"].dt.strftime("%d/%m")
            week["color"] = week["pm25"].map(lambda v: CATEGORY_COLOR[us_aqi_category(v)])
            bars = alt.Chart(week).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, width={"band": .72},
                                            stroke=ui.TEXT, strokeOpacity=.15).encode(
                x=alt.X("label:O", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("pm25:Q", title="PM2.5 TB (µg/m³)"),
                color=alt.Color("color:N", scale=None),
                tooltip=[alt.Tooltip("label:O", title="Ngày"), alt.Tooltip("pm25:Q", title="PM2.5", format=".1f")])
            text = alt.Chart(week).mark_text(dy=-8, fontWeight=700, color=ui.TEXT).encode(
                x=alt.X("label:O", sort=None), y="pm25:Q", text=alt.Text("pm25:Q", format=".0f"))
            st.altair_chart(styled((bars + text).properties(height=230, title=alt.Title(
                "7 ngày gần nhất (ngày cuối là hôm nay)", color=ui.TEXT_2, fontWeight=500, fontSize=13,
                anchor="start"))), width="stretch")
            w = daily.loc[t]
            st.markdown(
                '<div class="chip-row">'
                f'<span class="chip">Mưa hôm nay <b>{w.precipitation_sum:.1f} mm</b></span>'
                f'<span class="chip">Gió mạnh nhất <b>{w.wind_speed_10m_max:.0f} km/h</b></span>'
                f'<span class="chip">Độ ẩm <b>{w.relative_humidity_2m_mean:.0f}%</b></span>'
                f'<span class="chip">Nhiệt độ <b>{w.temperature_2m_mean:.1f}°C</b></span></div>',
                unsafe_allow_html=True)
            st.caption("Gợi ý: mưa và gió mạnh thường làm bụi giảm vào hôm sau.")

        with right:
            guess = st.slider("Bạn đoán (µg/m³)", 0, int(max(150, daily["pm25_mean"].max())), int(round(base)),
                              key=f"guess_{ss.round_id}", disabled=ss.revealed)
            st.markdown(ui.buddy_html(us_aqi_category(guess), CATEGORY_COLOR[us_aqi_category(guess)],
                                      f"{guess} µg/m³ là mức <b>{CATEGORY_VI[us_aqi_category(guess)]}</b>.", size=96),
                        unsafe_allow_html=True)

            if not ss.revealed:
                if st.button("KIỂM TRA", type="primary", width="stretch", key=f"check_{ss.round_id}"):
                    err_user, err_model = abs(guess - actual), abs(pred - actual)
                    win = err_user < err_model
                    gained = 15 if win else (5 if err_user <= 10 else 0)
                    ss.xp += gained
                    ss.streak = ss.streak + 1 if win else 0
                    ss.rounds += 1
                    ss.wins += int(win)
                    ss.last = {"guess": guess, "win": win, "gained": gained, "err_user": err_user, "err_model": err_model}
                    ss.revealed = True
                    st.rerun()
            else:
                last = ss.last
                if last["win"]:
                    kind, face, msg = "win", ("Good", "#7cc46a"), f"Tuyệt vời! Bạn đoán sát hơn model. +{last['gained']} XP"
                elif last["err_user"] <= 10:
                    kind, face, msg = "near", ("Moderate", "#f0b37e"), f"Gần đúng rồi! Lệch chưa tới 10. +{last['gained']} XP"
                else:
                    kind, face, msg = "miss", ("Unhealthy for Sensitive Groups", "#ec9a96"), "Lần này model thắng. Thử lại nhé!"
                st.markdown(f'<div class="verdict {kind}">{msg}<div style="font-weight:500;margin-top:6px">'
                            f"Thực tế {tomorrow:%d/%m}: <b>{actual:.1f}</b> · Bạn lệch {last['err_user']:.1f} · "
                            f"Model v{latest_version} đoán {pred:.1f} (lệch {last['err_model']:.1f}) · "
                            f"Baseline {base:.1f}</div></div>", unsafe_allow_html=True)
                st.write("")
                st.markdown(ui.buddy_html(face[0], face[1],
                                          "Model nhìn cả PM2.5 lẫn thời tiết, kể cả dự báo gió và mưa ngày mai. Xem tab Model để biết nó dựa vào "
                                          "đâu nhiều nhất.", size=90), unsafe_allow_html=True)
                if st.button("TIẾP TỤC", type="primary", width="stretch", key=f"next_{ss.round_id}"):
                    ss.round_id += 1
                    ss.revealed = False
                    st.rerun()


    if page == "game":
        game_tab()

    # ---------------------------------------------------------------- model

    if page == "model":
        st.selectbox("Xem model version", reg["version"].tolist(), key="version_sel",
                     format_func=lambda v: f"v{v}" + ("  ·  production" if v == latest_version else ""),
                     help="Production luôn dùng version mới nhất. Chọn version cũ để so sánh.")
        section("MLflow registry",
                "Mỗi version đã qua quality gate trên cùng một tập test. Qua gate rồi, model được train lại trên toàn "
                "bộ dữ liệu (cột Refit đến) để production luôn biết những tuần gần nhất.")
        show = reg.assign(
            created=reg["created"].dt.strftime("%Y-%m-%d %H:%M"),
            test_mae=reg["test_mae"].round(2), baseline_mae=reg["baseline_mae"].round(2),
            valid_mae=reg["valid_mae"].round(2),
        ).rename(columns={"version": "Version", "created": "Tạo lúc", "test_mae": "Test MAE",
                          "baseline_mae": "Baseline MAE", "valid_mae": "Valid MAE",
                          "train_end": "Train đến", "test_end": "Test đến",
                          "refit_end": "Refit đến", "gate_reason": "Lý do quality gate"})
        st.dataframe(show.drop(columns="run_id"), width="stretch", hide_index=True)
        with st.expander("Mọi lần train, kể cả lần bị gate từ chối", icon=":material/rule:"):
            st.dataframe(gate_history(), width="stretch", hide_index=True)

        test, curves = test_frame(version)
        mae_m = mean_absolute_error(curves["Thực tế"], curves["Model"])
        mae_b = mean_absolute_error(curves["Thực tế"], curves["Baseline (mai = hôm nay)"])
        st.write("")
        section(f"v{version} trên tập test hiện tại",
                f"{curves.index.min():%d/%m/%Y} → {curves.index.max():%d/%m/%Y}. Mọi version được chấm trên cùng "
                "khoảng này nên so sánh được với nhau.")
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE model", f"{mae_m:.2f}")
        c2.metric("MAE baseline", f"{mae_b:.2f}")
        c3.metric("Cải thiện", f"{(1 - mae_m / mae_b) * 100:.1f}%")
        long = curves.reset_index(names="date").melt("date", var_name="Đường", value_name="pm25")
        domain = ["Thực tế", "Model", "Baseline (mai = hôm nay)"]
        zoom = alt.selection_interval(encodings=["x"], bind="scales")
        st.altair_chart(styled(alt.Chart(long).mark_line(strokeWidth=2).encode(
            x=alt.X("date:T", title="Ngày được dự báo"),
            y=alt.Y("pm25:Q", title="PM2.5 TB (µg/m³)"),
            color=alt.Color("Đường:N", scale=alt.Scale(domain=domain, range=[ui.TEXT, ui.ACCENT, ui.NEUTRAL]),
                            title=None),
            strokeDash=alt.condition(alt.datum["Đường"] == domain[2], alt.value([5, 4]), alt.value([1, 0])),
            tooltip=[alt.Tooltip("date:T", title="Ngày", format="%d/%m/%Y"), "Đường:N",
                     alt.Tooltip("pm25:Q", title="PM2.5", format=".1f")],
        ).add_params(zoom).properties(height=340)), width="stretch")
        st.caption("Kéo để di chuyển, cuộn để zoom. Đường baseline là đường thực tế bị trễ 1 ngày. Model cũng trễ "
                   "khi PM2.5 tăng đột ngột, vì dữ liệu hôm nay ít khi báo trước được cú tăng của ngày mai.")

        st.write("")
        section("Model dựa vào feature nào?",
                "Permutation importance: xáo trộn một feature rồi đo MAE trên tập test tăng thêm bao nhiêu.")
        imp = permutation_importance(version)
        st.altair_chart(styled(alt.Chart(imp).mark_bar(color=ui.ACCENT, cornerRadiusTopRight=4,
                                                       cornerRadiusBottomRight=4, height={"band": .7}).encode(
            x=alt.X("MAE tăng thêm:Q", title="MAE tăng thêm khi xáo trộn (µg/m³)"),
            y=alt.Y("mô tả:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
            tooltip=["feature:N", alt.Tooltip("MAE tăng thêm:Q", format=".2f")],
        ).properties(height=24 * len(imp))), width="stretch")

    # ---------------------------------------------------------------- history

    if page == "model":
        section("Lịch sử dự báo của production",
                "Mỗi lần flow daily-forecast chạy sẽ lưu một file. Khi ngày đó qua đi, ta biết model đúng hay sai. "
                "Theo dõi sai số này theo thời gian chính là monitoring.")
        if hist.empty:
            st.info("Chưa có dự báo nào. Vào tab **Pipeline** và chạy flow daily-forecast.", icon=":material/info:")
        else:
            report = monitor.forecast_vs_actual(daily, monitor.load_predictions(config.PREDICTIONS_DIR))
            h = monitor.health(report)
            c1, c2, c3 = st.columns(3)
            c1.metric("Số ngày đã đối chiếu", h.observed_days)
            if h.mae_7 is None:
                c2.metric("MAE 7 ngày", "chưa đủ", help="Cần ít nhất 7 ngày dự báo đã có số liệu thực tế.")
                c3.metric("MAE baseline 7 ngày", "chưa đủ")
            else:
                c2.metric("MAE 7 ngày", f"{h.mae_7:.2f}", delta=f"{h.mae_7 - h.baseline_mae_7:+.2f} so với baseline",
                          delta_color="inverse")
                c3.metric("MAE baseline 7 ngày", f"{h.baseline_mae_7:.2f}")
            if h.alert:
                st.error("7 ngày gần nhất model đoán tệ hơn cả cách \"mai = hôm nay\". Nên xem lại dữ liệu hoặc retrain.",
                         icon=":material/notification_important:")
            obs = report.dropna(subset=["actual"])
            if len(obs) >= 2:
                long = (obs[["actual", "forecast", "baseline"]]
                        .rename(columns={"actual": "Thực tế", "forecast": "Dự báo", "baseline": "Baseline"})
                        .reset_index(names="date").melt("date", var_name="Đường", value_name="pm25"))
                st.altair_chart(styled(alt.Chart(long).mark_line(point=True, strokeWidth=2).encode(
                    x=alt.X("date:T", title="Ngày được dự báo"), y=alt.Y("pm25:Q", title="PM2.5 TB (µg/m³)"),
                    color=alt.Color("Đường:N", title=None, scale=alt.Scale(
                        domain=["Thực tế", "Dự báo", "Baseline"], range=[ui.TEXT, ui.ACCENT, ui.NEUTRAL])),
                    tooltip=[alt.Tooltip("date:T", title="Ngày", format="%d/%m/%Y"), "Đường:N",
                             alt.Tooltip("pm25:Q", title="PM2.5", format=".1f")],
                ).properties(height=260)), width="stretch")
            st.dataframe(hist, width="stretch", hide_index=True)

    # ---------------------------------------------------------------- pipeline

    if page == "pipeline" and DEMO:
        section("Pipeline chạy trên GitHub Actions",
                "Đây là bản demo. Pipeline không chạy trong app mà chạy theo lịch trên GitHub Actions, rồi lưu dữ "
                "liệu, dự báo và MLflow registry vào nhánh state. App đọc lại nhánh đó mỗi giờ.")
        st.markdown(dedent(f"""
        | Lúc (giờ Hà Nội) | Việc |
        |---|---|
        | ~07:17 mỗi ngày | Flow daily-forecast: cập nhật → dự báo → theo dõi |
        | ~09:17 mỗi ngày | Chạy lại nếu lần đầu chưa ra dự báo |
        | ~06:17 thứ Hai | Flow weekly-retrain: cập nhật → train → gate → refit |

        Lần tải dữ liệu gần nhất: **{synced_at:%H:%M %d/%m/%Y}**.
        [Xem các lần chạy](https://github.com/vminh21/hanoi-aqi-mlops/actions/workflows/pipeline.yml) ·
        [Xem nhánh state](https://github.com/vminh21/hanoi-aqi-mlops/tree/state)
        """))

    if page == "pipeline" and not DEMO:
        section("Chạy pipeline thật",
                "Các nút này chạy đúng những lệnh mà Prefect chạy theo lịch. Chúng gọi API Open-Meteo miễn phí, "
                "vốn có giới hạn số request mỗi ngày, nên đừng bấm liên tục.")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(ui.step_card("1", "Cập nhật dữ liệu", "Tải lại 30 ngày gần nhất rồi upsert.", "make update"),
                        unsafe_allow_html=True)
            if st.button("Chạy", key="b_update", icon=":material/download:", width="stretch"):
                run_command(["-m", "aqi.ingest", "--recent", "30"], timeout=600)
        with c2:
            st.markdown(ui.step_card("2", "Flow daily-forecast",
                                     "Cập nhật → dự báo → lưu. Nếu dữ liệu chưa đủ, flow chờ và thử lại (≤ 20 phút).",
                                     "make daily"), unsafe_allow_html=True)
            if st.button("Chạy", key="b_daily", icon=":material/play_arrow:", width="stretch"):
                run_command(["-m", "aqi.flows", "daily"], timeout=1800)
        with c3:
            st.markdown(ui.step_card("3", "Flow weekly-retrain",
                                     "Cập nhật → train → gate. Có thể tạo một version mới trong registry.",
                                     "make retrain"), unsafe_allow_html=True)
            confirm = st.checkbox("Cho phép tạo version mới")
            if st.button("Chạy", key="b_retrain", icon=":material/autorenew:", width="stretch", disabled=not confirm):
                run_command(["-m", "aqi.flows", "retrain"], timeout=1800)
        with c4:
            st.markdown(ui.step_card("4", "Dữ liệu bản đồ 3D", "PM2.5 7 ngày qua trên lưới 7×7 ô quanh Hà Nội.",
                                     "make grid"), unsafe_allow_html=True)
            if st.button("Chạy", key="b_grid", icon=":material/public:", width="stretch"):
                run_command(["-m", "aqi.grid"], timeout=600)

        st.write("")
        section("Các giao diện khác")
        st.markdown(dedent("""
    | Công cụ | Lệnh | Địa chỉ | Xem được gì |
    |---|---|---|---|
    | MLflow UI | `make mlflow-ui` | http://127.0.0.1:5001 | Mọi lần train: tham số, metric, artifact, registry |
    | Prefect UI | `prefect server start` | http://127.0.0.1:4200 | Lịch chạy, lịch sử flow run, log từng task |
    | Lịch tự động | `make serve` | (terminal) | Chạy 2 flow lúc 07:00 hằng ngày và 06:00 thứ Hai |
    """))
