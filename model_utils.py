from pathlib import Path
import joblib
import pandas as pd

FEATURES = ["speed_kmh", "engine_rpm", "throttle_percent", "vehicle_load_kg",
            "distance_km", "road_type", "weather"]

def prepare_input(speed, rpm, throttle, load, distance, road, weather):
    return pd.DataFrame([{
        "speed_kmh": speed, "engine_rpm": rpm, "throttle_percent": throttle,
        "vehicle_load_kg": load, "distance_km": distance,
        "road_type": road, "weather": weather
    }], columns=FEATURES)

def load_model(path):
    return joblib.load(Path(path))

def recommendations(speed, rpm, throttle, load, road, predicted):
    tips = []
    if speed > 100: tips.append("Maintain a steady, moderate speed; high speed can increase fuel use.")
    if rpm > 3000: tips.append("Avoid unnecessarily high engine RPM and shift gears smoothly.")
    if throttle > 70: tips.append("Avoid sudden acceleration; apply throttle gradually.")
    if load > 1000: tips.append("Remove unnecessary vehicle load where possible.")
    if road == "City": tips.append("In city traffic, anticipate stops and avoid prolonged idling.")
    if predicted > 10: tips.append("Review driving conditions and vehicle maintenance because predicted consumption is relatively high.")
    if not tips: tips.append("The selected inputs look moderate. Continue smooth acceleration and regular vehicle maintenance.")
    return tips
