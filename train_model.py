from pathlib import Path
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "sample_fuel_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
target = "fuel_consumption_l_per_100km"
features = ["speed_kmh", "engine_rpm", "throttle_percent", "vehicle_load_kg",
            "distance_km", "road_type", "weather"]
X, y = df[features], df[target]
numeric = ["speed_kmh", "engine_rpm", "throttle_percent", "vehicle_load_kg", "distance_km"]
categorical = ["road_type", "weather"]

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)
])
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=250, random_state=42,
                                        min_samples_leaf=2, n_jobs=-1))
])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
metrics = {
    "mae_l_per_100km": round(mean_absolute_error(y_test, pred), 4),
    "rmse_l_per_100km": round(mean_squared_error(y_test, pred) ** 0.5, 4),
    "r2": round(r2_score(y_test, pred), 4),
    "test_rows": int(len(y_test))
}
joblib.dump(pipeline, MODEL_DIR / "fuel_random_forest.joblib")
pd.Series(metrics).to_json(MODEL_DIR / "evaluation_metrics.json", indent=2)
print("Model trained and saved.")
print(metrics)
