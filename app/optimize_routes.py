import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Load dataset
df = pd.read_csv("data/airline_data.csv")

# Step 2: Create 'route' column (combine source & destination)
df["route"] = df["source"] + "-" + df["destination"]

# Step 3: Summarize route performance
routes_summary = df.groupby("route").agg({
    "distance_km": "mean",
    "fuel_burn_per_km": "mean",
    "load_factor": "mean"
}).reset_index()

# Step 4: Calculate efficiency score
routes_summary["efficiency_score"] = (
    routes_summary["load_factor"] / routes_summary["fuel_burn_per_km"]
)

# Step 5: Sort by efficiency
routes_summary = routes_summary.sort_values(by="efficiency_score", ascending=False)

# Step 6: Display top 10 routes
top_routes = routes_summary.head(10)
print("Top 10 Optimized Routes:")
print(top_routes)

# Step 7: Visualization
plt.figure(figsize=(10,6))
plt.barh(top_routes["route"], top_routes["efficiency_score"], color='skyblue')
plt.xlabel("Efficiency Score")
plt.ylabel("Route")
plt.title("Top 10 Optimized Airline Routes by Efficiency Score")
plt.gca().invert_yaxis()  # highest score on top
plt.grid(axis='x', linestyle='--', alpha=0.6)
plt.tight_layout()

# Step 8: Show the plot
plt.show()


