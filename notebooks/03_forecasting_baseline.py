# notebooks/03_forecasting_baseline.py
import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import os

# --- Load dataset ---
if os.path.exists("data/processed/flights_with_emissions.csv"):
    df = pd.read_csv("data/processed/flights_with_emissions.csv")
else:
    df = pd.read_csv("data/raw/synthetic_flights.csv")

# --- Ensure revenue column exists ---
if 'Revenue' not in df.columns:
    price_col = [c for c in df.columns if 'price' in c.lower()][0]
    book_col = [c for c in df.columns if 'book' in c.lower()][0]
    df['Revenue'] = df[price_col] * df[book_col]

# --- Ensure CO2 column exists ---
co2_col = None
for c in df.columns:
    if 'co2' in c.lower() or 'emission' in c.lower():
        co2_col = c
        break
if not co2_col:
    df['estimated_co2_kg'] = df['fuel_burn_per_km'] * df['distance_km'] * 3.16
    co2_col = 'estimated_co2_kg'

df['date'] = pd.to_datetime(df['date'], errors='coerce')
daily = df.groupby('date').agg({'Revenue': 'sum', co2_col: 'sum'}).reset_index()
daily['Revenue_lag1'] = daily['Revenue'].shift(1)
daily['CO2_lag1'] = daily[co2_col].shift(1)
daily = daily.dropna()

# --- Train model ---
X = daily[['Revenue_lag1', 'CO2_lag1']]
y = daily['Revenue']
model = LinearRegression()
model.fit(X, y)

# --- Save model ---
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/revenue_forecast_model.pkl")

print("✅ Model trained and saved successfully at: models/revenue_forecast_model.pkl")
