# train_forecast_model.py
import os
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error

# Try to import OneHotEncoder with both arg names for compatibility
from sklearn.preprocessing import OneHotEncoder
try:
    # sklearn >=1.2 uses sparse_output
    OH_KWARGS = {"handle_unknown": "ignore", "sparse_output": False}
    _ = OneHotEncoder(**OH_KWARGS)
except TypeError:
    # older sklearn uses sparse
    OH_KWARGS = {"handle_unknown": "ignore", "sparse": False}

print("Using OneHotEncoder kwargs:", OH_KWARGS)

# Paths
DATA_PATH = "data/revenue_data.csv"   # update if your file path differs
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "revenue_forecast_model.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_names_forecast.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

# --- Load data ---
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
print("Loaded data:", df.shape)

# --- Basic cleaning / defensive column handling ---
# Ensure date is datetime
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
else:
    df["date"] = pd.NaT

# Derive weekday/month if date exists
df["day_of_week"] = df["date"].dt.dayofweek.fillna(-1).astype(int)
df["month"] = df["date"].dt.month.fillna(0).astype(int)

# Create revenue target if not present
if "revenue" not in df.columns:
    if {"base_price", "bookings"}.issubset(df.columns):
        df["revenue"] = df["base_price"] * df["bookings"]
    elif {"base_price", "seats", "load_factor"}.issubset(df.columns):
        df["revenue"] = df["base_price"] * df["seats"] * df["load_factor"]
    else:
        raise ValueError("Cannot create 'revenue' target: missing columns (base_price/bookings or base_price/seats/load_factor).")

# Select candidate features (only keep columns that exist)
candidate_cat = ["source", "destination", "aircraft_type"]
candidate_num = ["distance_km", "load_factor", "fuel_burn_per_km", "estimated_co2_kg", "day_of_week", "month"]
categorical = [c for c in candidate_cat if c in df.columns]
numeric = [c for c in candidate_num if c in df.columns]

print("Categorical features used:", categorical)
print("Numeric features used:", numeric)

if len(categorical) + len(numeric) == 0:
    raise ValueError("No features found. Please check your CSV columns.")

features = categorical + numeric
target = "revenue"

X = df[features].copy()
y = df[target].copy()

# Fill NaNs for numeric columns
for col in numeric:
    X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

# Fill NaNs for categorical columns
for col in categorical:
    X[col] = X[col].fillna("UNKNOWN").astype(str)

# --- Preprocessing ---
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(**OH_KWARGS), categorical) if categorical else ("cat", "passthrough", []),
        ("num", "passthrough", numeric) if numeric else ("num", "passthrough", [])
    ],
    remainder="drop"
)

# --- Pipeline (preprocessor + model) ---
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
])

# --- Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

print("Training model...")
pipeline.fit(X_train, y_train)
print("Model trained.")

# --- Evaluate ---
y_pred = pipeline.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"R2: {r2:.4f}  MAE: {mae:.2f}")

# --- Save pipeline ---
with open(MODEL_PATH, "wb") as f:
    pickle.dump(pipeline, f)
print(f"Saved pipeline to {MODEL_PATH}")

# --- Save post-preprocessing feature names (important for later alignment) ---
# We will attempt to extract the output feature names after preprocessing
try:
    # scikit-learn >=1.0 has get_feature_names_out
    pre = pipeline.named_steps["preprocessor"]
    cols_out = pre.get_feature_names_out()
    feature_names = list(cols_out)
except Exception:
    # fallback: build names manually from OneHotEncoder categories + numeric names
    feature_names = []
    if categorical:
        ohe = pipeline.named_steps["preprocessor"].named_transformers_.get("cat")
        if hasattr(ohe, "get_feature_names_out"):
            cat_names = list(ohe.get_feature_names_out(categorical))
        else:
            # older sklearn: use categories_ to build names
            cat_names = []
            for i, cat in enumerate(categorical):
                cats = ohe.categories_[i]
                cat_names += [f"{categorical[i]}_{c}" for c in cats]
        feature_names.extend(cat_names)
    feature_names.extend(numeric)

# Save list
with open(FEATURES_PATH, "wb") as f:
    pickle.dump(feature_names, f)
print(f"Saved feature names to {FEATURES_PATH} (count={len(feature_names)})")
