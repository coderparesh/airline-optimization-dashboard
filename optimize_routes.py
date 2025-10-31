import pandas as pd
import os

# ========== CONFIG ==========
DATA_PATH = "data/processed/flights_with_emissions.csv"
OUTPUT_PATH = "data/processed/optimized_routes.csv"

# ========== LOAD DATA ==========
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"❌ Dataset not found at {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
print("✅ Data loaded successfully!")

# ========== FEATURE CREATION ==========
print("🔧 Calculating route metrics...")

# Revenue and efficiency metrics
df["revenue"] = df["base_price"] * df["bookings"]
df["co2_efficiency"] = df["revenue"] / df["estimated_co2_kg"]
df["profit_per_km"] = df["revenue"] / df["distance_km"]
df["route"] = df["source"] + " → " + df["destination"]

# ========== GROUP BY ROUTE ==========
route_summary = df.groupby("route").agg({
    "revenue": "sum",
    "load_factor": "mean",
    "estimated_co2_kg": "sum",
    "co2_efficiency": "mean",
    "profit_per_km": "mean"
}).reset_index()

# ========== OPTIMIZATION LOGIC ==========
def optimize_route(row):
    if row["load_factor"] > 0.85 and row["co2_efficiency"] > 500:
        return "✅ High performer — increase frequency or use larger aircraft"
    elif row["load_factor"] < 0.6 and row["co2_efficiency"] < 200:
        return "⚠ Low demand — consider reducing frequency or smaller aircraft"
    elif row["load_factor"] >= 0.6 and row["load_factor"] <= 0.85:
        return "🟡 Stable — maintain current schedule"
    else:
        return "🔍 Needs review — check route performance manually"

route_summary["recommendation"] = route_summary.apply(optimize_route, axis=1)

# ========== OUTPUT RESULTS ==========
print("\n✨ Top 5 Performing Routes:")
print(route_summary.sort_values(by="revenue", ascending=False)
      .head(5)[["route", "revenue", "load_factor", "co2_efficiency", "recommendation"]])

print("\n⚠ Bottom 5 Routes:")
print(route_summary.sort_values(by="revenue", ascending=True)
      .head(5)[["route", "revenue", "load_factor", "co2_efficiency", "recommendation"]])

# ========== SAVE RESULTS ==========
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
route_summary.to_csv(OUTPUT_PATH, index=False)
print(f"\n✅ Optimization summary saved to: {OUTPUT_PATH}")
