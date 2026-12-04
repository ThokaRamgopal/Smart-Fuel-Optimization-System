"""Regenerate the synthetic sample dataset used for demonstration/training."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 2500
speed = rng.uniform(20, 130, n)
rpm = rng.uniform(900, 4500, n)
throttle = rng.uniform(10, 95, n)
load = rng.uniform(200, 1600, n)
distance = rng.uniform(2, 300, n)
road = rng.choice(["City", "Highway", "Rural", "Mountain"], n)
weather = rng.choice(["Clear", "Rain", "Fog", "Hot", "Cold"], n)
rf = pd.Series(road).map({"City":1.15,"Highway":0.88,"Rural":0.95,"Mountain":1.28}).to_numpy()
wf = pd.Series(weather).map({"Clear":1.0,"Rain":1.08,"Fog":1.04,"Hot":1.03,"Cold":1.06}).to_numpy()
fuel = (4 + speed*.018 + np.maximum(rpm-1800,0)*.0012 + throttle*.025 +
        np.maximum(load-500,0)*.0015) * rf * wf + rng.normal(0,.45,n)
data = pd.DataFrame({"speed_kmh":speed.round(1),"engine_rpm":rpm.round().astype(int),
 "throttle_percent":throttle.round(1),"vehicle_load_kg":load.round(1),
 "distance_km":distance.round(1),"road_type":road,"weather":weather,
 "fuel_consumption_l_per_100km":np.clip(fuel,3,None).round(2)})
out = Path(__file__).parent / "data" / "sample_fuel_data.csv"
out.parent.mkdir(exist_ok=True)
data.to_csv(out,index=False)
print(f"Saved {len(data)} rows to {out}")
