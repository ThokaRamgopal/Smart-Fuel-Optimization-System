# Smart Fuel Optimization System (Machine Learning)

A Streamlit application that estimates fuel consumption from vehicle and driving inputs, gives basic driving recommendations, and visualizes saved trip records.

## Features
- Inputs: speed, engine RPM, throttle position, vehicle load, distance, road type, and weather.
- Random Forest Regression model predicts fuel consumption in L/100 km.
- Estimated fuel needed for the entered trip distance.
- Rule-based driving recommendations.
- Session trip history, charts, and CSV export.
- Model training and evaluation script.

## Project structure
```text
Smart_Fuel_Optimization_ML/
├── app.py
├── model_utils.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── sample_fuel_data.csv
└── models/
    └── (created after training)
```

## Run on Windows (PowerShell)
1. Install Python 3.10 or newer.
2. Open this folder in VS Code.
3. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
4. Install packages:
   ```powershell
   python -m pip install -r requirements.txt
   ```
5. Train the model:
   ```powershell
   python train_model.py
   ```
6. Start the app:
   ```powershell
   streamlit run app.py
   ```

## Dataset note
`data/sample_fuel_data.csv` is synthetic demonstration data generated for this starter project. It is not actual vehicle sensor, OBD, or laboratory data. Model metrics therefore measure performance on this synthetic dataset and do not establish real-world vehicle accuracy. Replace it with a validated fuel-consumption dataset before making real-world claims.

## Model
A scikit-learn Pipeline containing:
- StandardScaler for numeric inputs
- OneHotEncoder for road type and weather
- RandomForestRegressor for fuel-consumption regression

The model is evaluated with MAE, RMSE, and R² on a held-out test split.
