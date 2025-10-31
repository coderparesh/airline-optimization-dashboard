import pandas as pd
import numpy as np
import random, os
from datetime import datetime, timedelta

def generate_synthetic_flights(n=500):
    random.seed(42)
    np.random.seed(42)

    routes = [
        ("Delhi", "London", 6700),
        ("Mumbai", "Dubai", 1900),
        ("Bangalore", "Singapore", 3200),
        ("Chennai", "Kuala Lumpur", 2600),
        ("Hyderabad", "Doha", 3100),
        ("Delhi", "New York", 11700)
    ]
    aircrafts = ["A320", "B737", "A350", "B777", "B787"]

    start_date = datetime(2024, 1, 1)
    data = []

    for i in range(n):
        route = random.choice(routes)
        dep_time = random.choice(range(500, 2359, 100))
        base_price = random.randint(4000, 25000)
        seats = random.randint(100, 300)
        bookings = random.randint(int(seats * 0.3), seats)
        load_factor = round(bookings / seats, 2)
        fuel_burn_per_km = random.uniform(2.0, 3.5)
        flight_date = start_date + timedelta(days=random.randint(0, 180))

        data.append({
            "flight_id": f"AI-{1000+i}",
            "source": route[0],
            "destination": route[1],
            "distance_km": route[2],
            "date": flight_date.date(),
            "dep_time": dep_time,
            "aircraft_type": random.choice(aircrafts),
            "base_price": base_price,
            "seats": seats,
            "bookings": bookings,
            "load_factor": load_factor,
            "fuel_burn_per_km": fuel_burn_per_km
        })

    df = pd.DataFrame(data)
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/synthetic_flights.csv", index=False)
    print("✅ Synthetic dataset saved to data/raw/synthetic_flights.csv")

if __name__ == "__main__":
    generate_synthetic_flights()
