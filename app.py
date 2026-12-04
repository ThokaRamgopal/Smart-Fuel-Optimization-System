import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path
from model_utils import load_model, prepare_input, recommendations

st.set_page_config(page_title="Smart Fuel Optimization", page_icon="⛽", layout="wide")
st.title("⛽ Smart Fuel Optimization System")
st.caption("Machine-learning demonstration for fuel-consumption prediction and driving insights.")

MODEL_PATH = Path("models/fuel_random_forest.joblib")
if not MODEL_PATH.exists():
    st.warning("Model not found. Train it first using: python train_model.py")
    st.stop()

model = load_model(MODEL_PATH)
with st.sidebar:
    st.header("Vehicle & driving inputs")
    speed = st.slider("Speed (km/h)", 0, 180, 60)
    rpm = st.slider("Engine RPM", 700, 6000, 2000, step=100)
    throttle = st.slider("Throttle position (%)", 0, 100, 40)
    load = st.slider("Vehicle load (kg)", 200, 2000, 500, step=50)
    distance = st.number_input("Distance travelled (km)", 1.0, 1000.0, 50.0)
    road = st.selectbox("Road type", ["City", "Highway", "Rural", "Mountain"])
    weather = st.selectbox("Weather", ["Clear", "Rain", "Fog", "Hot", "Cold"])
    predict = st.button("Predict fuel consumption", type="primary", use_container_width=True)

if "trips" not in st.session_state:
    st.session_state.trips = []

inputs = prepare_input(speed, rpm, throttle, load, distance, road, weather)
prediction = float(model.predict(inputs)[0])
eco_score = int(np.clip(100 - max(prediction - 4, 0) * 8, 0, 100))
fuel_needed = prediction * distance / 100

c1,c2,c3 = st.columns(3)
c1.metric("Predicted fuel consumption", f"{prediction:.2f} L/100 km")
c2.metric("Estimated fuel for trip", f"{fuel_needed:.2f} L")
c3.metric("Eco score", f"{eco_score}/100")

st.subheader("Driving recommendations")
for item in recommendations(speed, rpm, throttle, load, road, prediction):
    st.write("• " + item)

if st.button("Save this trip"):
    st.session_state.trips.append({
        "speed_kmh":speed, "engine_rpm":rpm, "throttle_percent":throttle,
        "vehicle_load_kg":load, "distance_km":distance, "road_type":road,
        "weather":weather, "predicted_fuel_l_per_100km":round(prediction,2),
        "estimated_trip_fuel_l":round(fuel_needed,2), "eco_score":eco_score
    })
    st.success("Trip saved in this session.")

st.divider()
st.subheader("Trip history and analysis")
if st.session_state.trips:
    trips = pd.DataFrame(st.session_state.trips)
    st.dataframe(trips, use_container_width=True)
    left,right = st.columns(2)
    with left:
        st.plotly_chart(px.line(trips, y="predicted_fuel_l_per_100km",
                                title="Predicted fuel consumption by saved trip",
                                markers=True), use_container_width=True)
    with right:
        st.plotly_chart(px.scatter(trips, x="speed_kmh", y="predicted_fuel_l_per_100km",
                                   color="road_type", title="Speed vs predicted fuel use"),
                        use_container_width=True)
    st.download_button("Download trip history CSV", trips.to_csv(index=False),
                       "fuel_trip_history.csv", "text/csv")
else:
    st.info("Save a trip to view trip history, charts, and CSV export.")

with st.expander("About this machine-learning model"):
    st.write("The app uses a trained Random Forest Regressor. The supplied CSV is synthetic demonstration data, not measured vehicle/OBD sensor data. Predictions are educational estimates and should not be treated as calibrated vehicle measurements.")
