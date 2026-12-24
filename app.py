import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Delhi AQI & Smart Health Advisor",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Modern Colourful CSS ───────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #1d4ed8 0%, #7c3aed 55%, #ec4899 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(124, 58, 237, 0.25);
    }
    .hero-banner h1 { margin: 0; font-size: 2rem; font-weight: 800; color: white; }
    .hero-banner p { margin: 0.35rem 0 0 0; opacity: 0.92; font-size: 0.98rem; }
    .aqi-card {
        padding: 1.3rem 1.6rem;
        border-radius: 16px;
        color: white;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.14);
        margin-bottom: 1rem;
    }
    .aqi-big { font-size: 3.1rem; font-weight: 800; line-height: 1; margin: 0.2rem 0; }
    .aqi-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.24);
        font-weight: 700;
        font-size: 0.9rem;
        margin-top: 0.3rem;
    }
    .info-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .info-card h4 { margin: 0 0 0.35rem 0; color: #0f172a; }
    .info-card p { margin: 0; color: #334155; font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Load Data & Train Model ────────────────────────────────────────────────────
@st.cache_data
def load_and_train():
    df = pd.read_csv("delhi_aqi_data.csv")
    features = ["PM2.5", "PM10", "NO2", "CO"]
    X = df[features]
    y = df["AQI"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    all_pred = model.predict(X)
    return df, features, model, r2, mae, y_test, y_pred, all_pred


df, FEATURES, model, model_r2, model_mae, y_test, y_pred, all_pred = load_and_train()


# ── Helpers ────────────────────────────────────────────────────────────────────
def predict_aqi(pm25, pm10, no2, co):
    row = pd.DataFrame([[pm25, pm10, no2, co]], columns=FEATURES)
    val = float(model.predict(row)[0])
    return max(0, min(500, round(val)))


def get_cpcb_meta(aqi):
    if aqi <= 50:
        return "Good", "#16a34a", "linear-gradient(135deg, #16a34a, #22c55e)", "No mask needed", "All outdoor sports & assemblies are safe"
    elif aqi <= 100:
        return "Satisfactory", "#65a30d", "linear-gradient(135deg, #4d7c0f, #84cc16)", "Optional cloth mask", "Normal outdoor activities are safe"
    elif aqi <= 200:
        return "Moderate", "#d97706", "linear-gradient(135deg, #b45309, #f59e0b)", "Mask for sensitive students", "Reduce heavy outdoor exertion if asthmatic"
    elif aqi <= 300:
        return "Poor", "#ea580c", "linear-gradient(135deg, #c2410c, #fb923c)", "Wear N95 / KN95 outside", "Limit prolonged outdoor PE & games"
    elif aqi <= 400:
        return "Very Poor", "#dc2626", "linear-gradient(135deg, #991b1b, #ef4444)", "N95 mask mandatory", "Shift sports & PE indoors; close windows"
    else:
        return "Severe", "#7e22ce", "linear-gradient(135deg, #581c87, #a855f7)", "Strict N95 + stay indoors", "Cancel outdoor activities completely"


LOCALITIES = {
    "Mayur Vihar (Near School)": {"pm25": 1.00, "pm10": 1.00, "no2": 1.00, "co": 1.00},
    "Anand Vihar (High Traffic)": {"pm25": 1.45, "pm10": 1.42, "no2": 1.38, "co": 1.35},
    "Rohini (North-West)": {"pm25": 1.20, "pm10": 1.18, "no2": 1.10, "co": 1.12},
    "Dwarka (West Delhi)": {"pm25": 1.08, "pm10": 1.10, "no2": 0.96, "co": 0.95},
    "Connaught Place (Central)": {"pm25": 1.12, "pm10": 1.08, "no2": 1.25, "co": 1.22},
    "Lodhi Road (Greener Zone)": {"pm25": 0.80, "pm10": 0.82, "no2": 0.78, "co": 0.80},
}

SEASONS = {
    "Winter (Nov–Jan) — High Smog": (175, 330, 68, 2.2),
    "Post-Monsoon (Oct) — Rising": (90, 188, 46, 1.35),
    "Summer (Apr–Jun) — Dusty": (72, 172, 38, 1.1),
    "Monsoon (Jul–Sep) — Cleanest": (36, 76, 24, 0.7),
}

TIME_FACTORS = {
    "Early Morning (6–8 AM)": 1.18,
    "Late Morning (9–11 AM)": 1.02,
    "Afternoon (12–4 PM)": 0.82,
    "Evening (6–9 PM)": 1.12,
    "Night (10 PM–1 AM)": 1.15,
}


def estimate_pollutants(locality, season, time_of_day):
    base_pm25, base_pm10, base_no2, base_co = SEASONS[season]
    loc = LOCALITIES[locality]
    tf = TIME_FACTORS[time_of_day]
    return (
        round(base_pm25 * loc["pm25"] * tf, 1),
        round(base_pm10 * loc["pm10"] * tf, 1),
        round(base_no2 * loc["no2"] * tf, 1),
        round(base_co * loc["co"] * tf, 2),
    )


def make_gauge(aqi):
    _, bar_color, _, _, _ = get_cpcb_meta(aqi)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=aqi,
            number={"font": {"size": 46, "color": bar_color}},
            title={"text": "Predicted AQI (0–500)", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 500], "tickwidth": 1},
                "bar": {"color": bar_color, "thickness": 0.28},
                "steps": [
                    {"range": [0, 50], "color": "#dcfce7"},
                    {"range": [50, 100], "color": "#ecfccb"},
                    {"range": [100, 200], "color": "#fef3c7"},
                    {"range": [200, 300], "color": "#ffedd5"},
                    {"range": [300, 400], "color": "#fee2e2"},
                    {"range": [400, 500], "color": "#f3e8ff"},
                ],
                "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.8, "value": aqi},
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


# ── Sidebar Navigation ─────────────────────────────────────────────────────────
st.sidebar.markdown("## 🌬️ Navigation")
page = st.sidebar.radio(
    "Choose a feature:",
    [
        "🏠 Smart Advisor (Easy Mode)",
        "🧪 What-If AI Simulator",
        "🗺️ Compare Areas & Safe Time",
        "🤖 Inside the AI Model",
    ],
)
st.sidebar.divider()
st.sidebar.info(
    "**Amity International School, Mayur Vihar**\n\n"
    "Class XII-C AI Capstone Project\n"
    "Model: Multiple Linear Regression\n"
    f"Test Accuracy (R²): **{model_r2:.3f}**"
)

# ── Top Hero Banner ────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-banner">
        <h1>Delhi AQI & Smart Health Advisor</h1>
        <p>Turning air-quality AI into simple daily decisions for students, parents, and commuters.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: SMART ADVISOR (NO POLLUTANT NUMBERS REQUIRED!)
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Smart Advisor (Easy Mode)":
    st.subheader("Check your air quality without knowing any pollutant numbers")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        locality = st.selectbox("📍 Delhi Area", list(LOCALITIES.keys()), index=0)
    with c2:
        season = st.selectbox("📅 Season", list(SEASONS.keys()), index=0)
    with c3:
        time_of_day = st.selectbox("🕒 Time of Day", list(TIME_FACTORS.keys()), index=0)
    with c4:
        profile = st.selectbox(
            "🧑 Who is checking?",
            ["Regular Student / Commuter", "Outdoor Sports / PE", "Sensitive / Asthma"],
        )

    pm25, pm10, no2, co = estimate_pollutants(locality, season, time_of_day)
    pred_aqi = predict_aqi(pm25, pm10, no2, co)
    category, hex_col, gradient, mask_tip, act_tip = get_cpcb_meta(pred_aqi)
    cigs = round(pm25 / 22.0, 1)

    # Personalize advice for selected profile
    if profile == "Outdoor Sports / PE":
        if pred_aqi > 250:
            extra_tip = "Cancel heavy outdoor cardio (football/running). Switch to indoor badminton, yoga, or stretching."
        elif pred_aqi > 150:
            extra_tip = "Keep outdoor matches short (under 30 mins) and schedule them in the afternoon window (12–4 PM)."
        else:
            extra_tip = "Conditions are fine for regular school sports and morning races."
    elif profile == "Sensitive / Asthma":
        if pred_aqi > 150:
            extra_tip = "Keep your inhaler handy, avoid main-road traffic fumes, and wear a fitted N95 mask outdoors."
        else:
            extra_tip = "Monitor any throat irritation; take light breaks during outdoor activities."
    else:
        if pred_aqi > 300:
            extra_tip = "Prefer Metro over open autos/bikes during peak hours and drink plenty of warm fluids."
        elif pred_aqi > 200:
            extra_tip = "Keep classroom/car windows shut near busy junctions."
        else:
            extra_tip = "Great time for normal school commutes and evening walks."

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown(
            f"""
            <div class="aqi-card" style="background: {gradient};">
                <div style="font-size:0.95rem; opacity:0.9;">Estimated AQI — {locality} ({time_of_day})</div>
                <div class="aqi-big">{pred_aqi}</div>
                <div class="aqi-badge">CPCB Category: {category}</div>
                <div style="margin-top:0.8rem; font-size:0.95rem;">
                    <b>Estimated Pollutants:</b> PM2.5: {pm25} µg/m³ · PM10: {pm10} µg/m³ · NO₂: {no2} µg/m³ · CO: {co} mg/m³
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.plotly_chart(make_gauge(pred_aqi), use_container_width=True)

    # Awareness KPI cards
    k1, k2, k3 = st.columns(3)
    k1.metric("😷 Mask Guidance", mask_tip)
    k2.metric("🚬 Cigarette Equivalent / Day", f"~{cigs} cigs", help="Rough awareness estimate based on Berkeley Earth rule (~22 µg/m³ PM2.5 ≈ 1 cigarette/day).")
    k3.metric("🏃 Safe Activity Score", f"{max(5, round(100 - pred_aqi / 5))}/100")

    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            f"""<div class="info-card"><h4>🏫 General Guidance</h4><p>{act_tip}</p></div>""",
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            f"""<div class="info-card"><h4>🎯 Personalized Tip ({profile})</h4><p>{extra_tip}</p></div>""",
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: INTERACTIVE WHAT-IF POLLUTANT SIMULATOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🧪 What-If AI Simulator":
    st.subheader("Drag sliders or click a real-world scenario to see AQI change live!")

    # Session defaults for scenario buttons
    if "sim_pm25" not in st.session_state:
        st.session_state.sim_pm25 = 110.0
        st.session_state.sim_pm10 = 220.0
        st.session_state.sim_no2 = 52.0
        st.session_state.sim_co = 1.5

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("🌧️ After Rain (-35% PM)", use_container_width=True):
        st.session_state.sim_pm25 = round(max(10.0, st.session_state.sim_pm25 * 0.65), 1)
        st.session_state.sim_pm10 = round(max(20.0, st.session_state.sim_pm10 * 0.65), 1)
    if b2.button("🚗 Odd-Even (-25% Traffic)", use_container_width=True):
        st.session_state.sim_no2 = round(max(10.0, st.session_state.sim_no2 * 0.75), 1)
        st.session_state.sim_co = round(max(0.2, st.session_state.sim_co * 0.75), 2)
    if b3.button("🔥 Stubble Peak (+45% PM2.5)", use_container_width=True):
        st.session_state.sim_pm25 = round(min(400.0, st.session_state.sim_pm25 * 1.45), 1)
    if b4.button("🔄 Reset Baseline", use_container_width=True):
        st.session_state.sim_pm25 = 110.0
        st.session_state.sim_pm10 = 220.0
        st.session_state.sim_no2 = 52.0
        st.session_state.sim_co = 1.5

    s1, s2 = st.columns(2)
    with s1:
        pm25 = st.slider("PM2.5 (µg/m³) — Safe limit: 60", 10.0, 400.0, float(st.session_state.sim_pm25), 1.0)
        no2 = st.slider("NO₂ (µg/m³) — Safe limit: 80", 5.0, 200.0, float(st.session_state.sim_no2), 1.0)
    with s2:
        pm10 = st.slider("PM10 (µg/m³) — Safe limit: 100", 20.0, 550.0, float(st.session_state.sim_pm10), 1.0)
        co = st.slider("CO (mg/m³) — Safe limit: 2.0", 0.1, 6.0, float(st.session_state.sim_co), 0.1)

    sim_aqi = predict_aqi(pm25, pm10, no2, co)
    cat, hex_col, _, mask_tip, act_tip = get_cpcb_meta(sim_aqi)

    g_col, c_col = st.columns([1, 1.25])
    with g_col:
        st.plotly_chart(make_gauge(sim_aqi), use_container_width=True)
        st.markdown(f"**Category:** :{ 'green' if sim_aqi<=100 else 'orange' if sim_aqi<=300 else 'red' }[{cat}] — {act_tip}")
    with c_col:
        # Bar chart: times over CPCB 24-hr safe limit
        ratios = [pm25 / 60.0, pm10 / 100.0, no2 / 80.0, co / 2.0]
        bar_fig = go.Figure(
            go.Bar(
                x=["PM2.5", "PM10", "NO₂", "CO"],
                y=[round(r, 2) for r in ratios],
                marker_color=["#ef4444" if r > 1 else "#22c55e" for r in ratios],
                text=[f"{r:.2f}×" for r in ratios],
                textposition="outside",
            )
        )
        bar_fig.add_hline(y=1.0, line_dash="dash", line_color="#0f172a", annotation_text="CPCB Safe Limit (1×)")
        bar_fig.update_layout(
            title="How many times above the safe limit?",
            yaxis_title="Multiple of Safe Limit",
            height=300,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(bar_fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: LOCALITY COMPARATOR & BEST-TIME PLANNER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Compare Areas & Safe Time":
    st.subheader("Compare two Delhi localities and find the cleanest time to go outside")
    col_a, col_b, col_s = st.columns(3)
    with col_a:
        area_a = st.selectbox("Area A", list(LOCALITIES.keys()), index=0)
    with col_b:
        area_b = st.selectbox("Area B", list(LOCALITIES.keys()), index=1)
    with col_s:
        comp_season = st.selectbox("Season", list(SEASONS.keys()), index=0)

    # Hourly curve across day
    hours = ["6 AM", "8 AM", "10 AM", "12 PM", "2 PM", "4 PM", "6 PM", "8 PM", "10 PM"]
    hour_factors = [1.20, 1.15, 0.98, 0.84, 0.78, 0.86, 1.06, 1.16, 1.14]

    aqi_a_list, aqi_b_list = [], []
    base_pm25, base_pm10, base_no2, base_co = SEASONS[comp_season]
    for hf in hour_factors:
        la, lb = LOCALITIES[area_a], LOCALITIES[area_b]
        aqi_a_list.append(predict_aqi(base_pm25 * la["pm25"] * hf, base_pm10 * la["pm10"] * hf, base_no2 * la["no2"] * hf, base_co * la["co"] * hf))
        aqi_b_list.append(predict_aqi(base_pm25 * lb["pm25"] * hf, base_pm10 * lb["pm10"] * hf, base_no2 * lb["no2"] * hf, base_co * lb["co"] * hf))

    best_idx = int(np.argmin(aqi_a_list))
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Avg AQI — {area_a.split(' (')[0]}", round(np.mean(aqi_a_list)))
    m2.metric(f"Avg AQI — {area_b.split(' (')[0]}", round(np.mean(aqi_b_list)), delta=f"{round(np.mean(aqi_b_list) - np.mean(aqi_a_list)):+d} vs Area A", delta_color="inverse")
    m3.metric("🌿 Best Time for Area A", hours[best_idx], delta=f"AQI ~{aqi_a_list[best_idx]}")

    line_fig = go.Figure()
    line_fig.add_trace(go.Scatter(x=hours, y=aqi_a_list, mode="lines+markers", name=area_a, line=dict(color="#2563eb", width=3)))
    line_fig.add_trace(go.Scatter(x=hours, y=aqi_b_list, mode="lines+markers", name=area_b, line=dict(color="#e11d48", width=3)))
    line_fig.update_layout(
        title=f"Estimated Hourly AQI Trend — {comp_season}",
        xaxis_title="Time of Day",
        yaxis_title="Predicted AQI",
        height=370,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(line_fig, use_container_width=True)

    st.success(f"**Cleaner Choice:** Between these two, **{area_a if np.mean(aqi_a_list) <= np.mean(aqi_b_list) else area_b}** stays cleaner overall. Best outdoor window is around **12 PM – 4 PM**, when sunlight disperses trapped smog.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: INSIDE THE AI MODEL (VIVA-READY EXPLAINER)
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.subheader("How our Linear Regression AI model works")
    st.write("This page lets teachers and examiners inspect the real math, accuracy, and training data behind our app.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Model Type", "Linear Regression")
    m2.metric("Test R² Score", f"{model_r2:.3f}")
    m3.metric("Mean Absolute Error", f"{model_mae:.1f} AQI pts")

    formula_parts = [f"({coef:.2f} × {feat})" for coef, feat in zip(model.coef_, FEATURES)]
    st.code(f"AQI = {model.intercept_:.2f} + " + " + ".join(formula_parts), language="text")

    p1, p2 = st.columns(2)
    with p1:
        scat = go.Figure()
        scat.add_trace(go.Scatter(x=df["AQI"], y=all_pred, mode="markers", marker=dict(size=10, color="#7c3aed"), name="Predictions"))
        scat.add_trace(go.Scatter(x=[0, 500], y=[0, 500], mode="lines", line=dict(dash="dash", color="#0f172a"), name="Perfect Fit"))
        scat.update_layout(title="Actual vs. Predicted AQI", xaxis_title="Actual AQI", yaxis_title="Predicted AQI", height=320)
        st.plotly_chart(scat, use_container_width=True)

    with p2:
        # Standardized importance (coef * std)
        imp = np.abs(model.coef_ * df[FEATURES].std().values)
        imp_pct = (imp / imp.sum()) * 100
        imp_fig = go.Figure(
            go.Bar(
                y=FEATURES,
                x=[round(v, 1) for v in imp_pct],
                orientation="h",
                marker_color=["#2563eb", "#7c3aed", "#ec4899", "#f59e0b"],
                text=[f"{v:.1f}%" for v in imp_pct],
                textposition="outside",
            )
        )
        imp_fig.update_layout(title="Relative Feature Importance (%)", xaxis_title="Impact on AQI", height=320)
        st.plotly_chart(imp_fig, use_container_width=True)

    with st.expander("📄 View Training Dataset (`delhi_aqi_data.csv`)"):
        st.dataframe(df, use_container_width=True)
