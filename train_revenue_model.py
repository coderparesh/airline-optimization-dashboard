# --- train_revenue_model.py ---
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# --- Load dataset ---
data_path = "data/revenue_data.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"❌ Dataset not found at {data_path}")

df = pd.read_csv(data_path)
print("✅ Dataset loaded with columns:", df.columns.tolist())

# --- Create revenue target ---
df['revenue'] = df['base_price'] * df['seats'] * (df['load_factor'] / 100)

# --- Feature selection ---
features = [
    'source', 'destination', 'distance_km', 'aircraft_type',
    'base_price', 'seats', 'load_factor', 'fuel_burn_per_km'
]
target = 'revenue'

X = df[features]
y = df[target]

# --- Split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Preprocessing ---
categorical = ['source', 'destination', 'aircraft_type']
numeric = ['distance_km', 'base_price', 'seats', 'load_factor', 'fuel_burn_per_km']

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical),
    ("num", "passthrough", numeric)
])

# --- Pipeline ---
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(n_estimators=100, random_state=42))
])

# --- Train ---
pipeline.fit(X_train, y_train)

# --- Save pipeline ---
os.makedirs("models", exist_ok=True)
with open("models/revenue_pipeline.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("✅ Model and preprocessing pipeline saved to 'models/revenue_pipeline.pkl'")




