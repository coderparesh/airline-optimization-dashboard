import pandas as pd

EMISSION_FACTOR = 3.16  # kg CO₂ per kg jet fuel

def estimate_fuel(distance_km, fuel_burn_per_km=2.5):
    return distance_km * fuel_burn_per_km

def estimate_emissions(distance_km, fuel_burn_per_km=2.5):
    fuel_burn = estimate_fuel(distance_km, fuel_burn_per_km)
    return fuel_burn * EMISSION_FACTOR

def add_emission_column(df):
    df["estimated_co2_kg"] = df.apply(
        lambda x: estimate_emissions(x["distance_km"], x["fuel_burn_per_km"]), axis=1
    )
    df["co2_per_passenger_kg"] = df["estimated_co2_kg"] / df["bookings"]
    return df
