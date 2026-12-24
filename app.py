import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Delhi AQI & Health Advisory Predictor", page_icon="🌫️")

st.title("Delhi AQI & Health Advisory Predictor")
st.caption("Class XII-C AI Capstone Project | Amity International School, Mayur Vihar")

@st.cache_data
def load_and_train():
    df = pd.read_csv("delhi_aqi_data.csv")
    X = df[["PM2.5", "PM10", "NO2", "CO"]]
    y = df["AQI"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    return model, score

model, r2_score = load_and_train()

def get_advisory(aqi):
    if aqi <= 50:
        return "Good", "green", "Air quality is clean. Safe for all outdoor sports, morning assembly, and cycling."
    elif aqi <= 100:
        return "Satisfactory", "green", "Air quality is acceptable. Normal outdoor activities are safe for most students."
    elif aqi <= 200:
        return "Moderate", "orange", "Sensitive students (asthma/allergies) should avoid heavy outdoor exertion."
    elif aqi <= 300:
        return "Poor", "orange", "Wear a mask during morning commute and limit prolonged outdoor sports/PT."
    elif aqi <= 400:
        return "Very Poor", "red", "Shift PE/sports indoors, wear an N95 mask outside, and keep classroom windows closed."
    else:
        return "Severe", "red", "Avoid outdoor activities completely. Stay indoors and use air purification if available."

st.subheader("1. Choose a Preset or Enter Pollutant Values")
preset = st.selectbox(
    "Quick Delhi Presets:",
    [
        "Custom Input",
        "October Moderate Day (Avg ~166 AQI)",
        "Mayur Vihar - Poor Day (~226 AQI)",
        "Anand Vihar - Very Poor/Severe Day (~418 AQI)",
    ],
)

if preset == "October Moderate Day (Avg ~166 AQI)":
    d_pm25, d_pm10, d_no2, d_co = 76.0, 162.0, 42.0, 1.2
elif preset == "Mayur Vihar - Poor Day (~226 AQI)":
    d_pm25, d_pm10, d_no2, d_co = 108.0, 220.0, 52.0, 1.5
elif preset == "Anand Vihar - Very Poor/Severe Day (~418 AQI)":
    d_pm25, d_pm10, d_no2, d_co = 228.0, 420.0, 86.0, 2.7
else:
    d_pm25, d_pm10, d_no2, d_co = 100.0, 200.0, 48.0, 1.4

col1, col2 = st.columns(2)
with col1:
    pm25 = st.number_input("PM2.5 (µg/m³)", min_value=0.0, max_value=500.0, value=d_pm25)
    no2 = st.number_input("NO2 (µg/m³)", min_value=0.0, max_value=300.0, value=d_no2)
with col2:
    pm10 = st.number_input("PM10 (µg/m³)", min_value=0.0, max_value=600.0, value=d_pm10)
    co = st.number_input("CO (mg/m³)", min_value=0.0, max_value=10.0, value=d_co, step=0.1)

if st.button("Predict AQI", type="primary"):
    input_df = pd.DataFrame([[pm25, pm10, no2, co]], columns=["PM2.5", "PM10", "NO2", "CO"])
    pred_aqi = max(0, min(500, round(float(model.predict(input_df)[0]))))
    category, color, advisory = get_advisory(pred_aqi)

    st.divider()
    st.metric("Predicted AQI", f"{pred_aqi}", delta=category)
    if color == "green":
        st.success(f"**CPCB Category: {category}** — {advisory}")
    elif color == "orange":
        st.warning(f"**CPCB Category: {category}** — {advisory}")
    else:
        st.error(f"**CPCB Category: {category}** — {advisory}")

st.caption(f"Model: Multiple Linear Regression (Test R² = {r2_score:.2f})")