import pickle
import pandas as pd
from datetime import datetime

# 1️⃣ Load the saved pipeline
pipeline = pickle.load(open("models/revenue_forecast_model.pkl", "rb"))

# 2️⃣ Create a sample input (example flight)
data = {
    "source": ["Pune"],
    "destination": ["Delhi"],
    "distance_km": [1200],
    "date": [datetime(2025, 11, 1)],  # 👈 add a real date here
    "aircraft_type": ["A320"],
    "base_price": [5000],
    "seats": [180],
    "bookings": [150],
    "load_factor": [0.83],
    "fuel_burn_per_km": [2.5],
}

df_new = pd.DataFrame(data)

# 3️⃣ Add the missing columns
df_new["month"] = pd.to_datetime(df_new["date"]).dt.month
df_new["day_of_week"] = pd.to_datetime(df_new["date"]).dt.weekday

# 4️⃣ Drop the date column if the model doesn’t use it directly
df_new = df_new.drop(columns=["date"])

# 5️⃣ Predict
y_pred = pipeline.predict(df_new)

print("💰 Predicted revenue:", y_pred)

