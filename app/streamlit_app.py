import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Airline AI System", layout="wide")

st.title("✈️ AI-Powered Airline Revenue & Operations Management System")
st.markdown("### With Carbon Emission Tracking")

@st.cache_data
def load_data():
    return pd.read_csv("data/processed/flights_with_emissions.csv")

df = load_data()

st.sidebar.header("Filters")
route_filter = st.sidebar.selectbox("Select Route", options=df["source"].unique())

filtered = df[df["source"] == route_filter]

col1, col2 = st.columns(2)
with col1:
    st.metric("Average Load Factor", f"{filtered['load_factor'].mean()*100:.1f}%")
with col2:
    st.metric("Average CO₂/Passenger (kg)", f"{filtered['co2_per_passenger_kg'].mean():.2f}")

fig = px.scatter(filtered, x="distance_km", y="estimated_co2_kg",
                 color="aircraft_type", size="bookings",
                 title="CO₂ Emissions vs Distance")
st.plotly_chart(fig, use_container_width=True)

st.dataframe(filtered.head(10))

# app/streamlit_app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

st.set_page_config(page_title="AI Airline Revenue & Emissions Dashboard", layout="wide")
sns.set_theme(style="whitegrid")

# --- Load data ---
@st.cache_data
def load_data():
    if os.path.exists("data/processed/flights_with_emissions.csv"):
        df = pd.read_csv("data/processed/flights_with_emissions.csv")
    else:
        df = pd.read_csv("data/raw/synthetic_flights.csv")
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Create revenue column if missing
    if 'Revenue' not in df.columns:
        price_col = [c for c in df.columns if 'price' in c.lower()][0]
        book_col = [c for c in df.columns if 'book' in c.lower()][0]
        df['Revenue'] = df[price_col] * df[book_col]

    # Handle emissions column
    co2_col = None
    for c in df.columns:
        if 'co2' in c.lower() or 'emission' in c.lower():
            co2_col = c
            break
    if not co2_col:
        df['estimated_co2_kg'] = df['fuel_burn_per_km'] * df['distance_km'] * 3.16
        co2_col = 'estimated_co2_kg'

    return df, co2_col

df, co2_col = load_data()

# --- Sidebar ---
st.sidebar.title("⚙️ Controls")
view = st.sidebar.radio("Select View", ["Overview", "Forecast", "Insights"])

st.title("✈️ AI-Powered Airline Revenue & Carbon Management Dashboard")
st.markdown("Analyze revenue, demand, and carbon emissions — powered by Machine Learning.")

# --- Overview ---
if view == "Overview":
    st.subheader("📊 Operational Summary")
    total_rev = df['Revenue'].sum()
    total_co2 = df[co2_col].sum()
    avg_load = df['load_factor'].mean() if 'load_factor' in df.columns else 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Revenue", f"${total_rev:,.0f}")
    col2.metric("Total CO₂ Emissions", f"{total_co2:,.0f} kg")
    col3.metric("Avg Load Factor", f"{avg_load:.1f}%")

    st.divider()

    st.subheader("📆 Revenue & CO₂ Trends Over Time")
    daily = df.groupby('date').agg({'Revenue':'sum', co2_col:'sum'}).reset_index()

    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(daily['date'], daily['Revenue'], label='Revenue', color='blue')
    ax.set_ylabel("Revenue", color='blue')
    ax2 = ax.twinx()
    ax2.plot(daily['date'], daily[co2_col], label='CO₂', color='green')
    ax2.set_ylabel("CO₂ (kg)", color='green')
    plt.title("Daily Revenue vs CO₂ Emissions")
    st.pyplot(fig)

# --- Forecast Section ---
elif view == "Forecast":
    st.subheader("🔮 Revenue Forecast")

    if os.path.exists("models/revenue_forecast_model.pkl"):
        model = joblib.load("models/revenue_forecast_model.pkl")
        daily = df.groupby('date').agg({'Revenue':'sum', co2_col:'sum'}).reset_index()
        daily['Revenue_lag1'] = daily['Revenue'].shift(1)
        daily['CO2_lag1'] = daily[co2_col].shift(1)
        daily = daily.dropna()

        X = daily[['Revenue_lag1', 'CO2_lag1']]
        y_pred = model.predict(X)

        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(daily['date'], daily['Revenue'], label='Actual Revenue', color='blue')
        ax.plot(daily['date'], y_pred, label='Predicted Revenue', color='orange')
        plt.title("Forecasted Revenue vs Actuals")
        plt.legend()
        st.pyplot(fig)

        st.success("✅ Forecast generated using trained AI model.")
    else:
        st.warning("⚠️ Forecast model not found. Please train it in 03_forecasting_baseline.ipynb first.")

# --- Insights Section ---
elif view == "Insights":
    st.subheader("💡 Revenue & Carbon Insights")

    fig, ax = plt.subplots(figsize=(8,5))
    sns.scatterplot(data=df, x=co2_col, y='Revenue', hue='aircraft_type', palette='cool', ax=ax)
    plt.title("Revenue vs CO₂ Emissions by Aircraft Type")
    st.pyplot(fig)

    if 'load_factor' in df.columns:
        fig, ax = plt.subplots(figsize=(8,5))
        sns.scatterplot(data=df, x='load_factor', y='Revenue', hue='aircraft_type', palette='viridis', ax=ax)
        plt.title("Load Factor vs Revenue by Aircraft Type")
        st.pyplot(fig)

st.caption("© 2025 AI Airline Management System | Developed for College Major Project")
