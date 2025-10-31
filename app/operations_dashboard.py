import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.application import MIMEApplication
import tempfile
import requests
from datetime import datetime
import time
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from datetime import datetime, timedelta
from io import BytesIO
from fpdf import FPDF

# ========== CONFIG ==========
st.set_page_config(page_title="AI Airline Optimization Dashboard", layout="wide")

DATA_PATH = "data/processed/flights_with_emissions.csv"
MODEL_PATH = "models/revenue_forecast_model.pkl"

st.title("✈️ AI-Powered Airline Revenue & Operations Dashboard")
st.caption("Smart insights for revenue growth, emission reduction & route optimization.")

# ========== LOAD DATA ==========
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# Load model
model = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
else:
    st.warning("⚠ Revenue forecast model not found — forecast section will be skipped.")

# ==================== REAL-TIME DATA LOADER ====================

@st.cache_data(ttl=300)  # refresh every 5 minutes
def load_realtime_data():
    """
    Fetches real-time or latest flight data.
    Can be from a local CSV, API, or simulated updates.
    """
    try:
        # Replace this with your live data source (CSV path, API, etc.)
        df_live = pd.read_csv(DATA_PATH)
        df_live["last_updated"] = datetime.now()
        return df_live
    except Exception as e:
        st.error(f"⚠️ Error loading live data: {e}")
        return pd.DataFrame()

# Preprocessing
df["revenue"] = df["base_price"] * df["bookings"]
df["route"] = df["source"] + " → " + df["destination"]

# Sidebar filters
st.sidebar.header("🔍 Filters")
aircrafts = st.sidebar.multiselect("Select Aircraft Type", df["aircraft_type"].unique())
routes = st.sidebar.multiselect("Select Route", df["route"].unique())
date_range = st.sidebar.date_input("Select Date Range", [])

filtered_df = df.copy()
if aircrafts:
    filtered_df = filtered_df[filtered_df["aircraft_type"].isin(aircrafts)]
if routes:
    filtered_df = filtered_df[filtered_df["route"].isin(routes)]
if len(date_range) == 2:
    start, end = date_range
    filtered_df = filtered_df[
        (pd.to_datetime(filtered_df["date"]) >= pd.to_datetime(start)) &
        (pd.to_datetime(filtered_df["date"]) <= pd.to_datetime(end))
    ]


# ========== MAIN TABS ==========
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["📊 Overview", "📈 Forecast", "🧭 Optimization", "🌱 CO₂ Analysis", "🧮 Route Simulator", "🤖 AI Forecasting","🧠 Model Trainer"])

# ============================== TAB 1: OVERVIEW ==============================
with tab1:
    st.subheader("📊 Key Performance Indicators")

    col1, col2, col3 = st.columns(3)
    total_rev = filtered_df["revenue"].sum()
    avg_load = filtered_df["load_factor"].mean()
    total_co2 = filtered_df["estimated_co2_kg"].sum() / 1000  # tons

    col1.metric("💰 Total Revenue (₹)", f"{total_rev:,.0f}")
    col2.metric("📈 Avg Load Factor", f"{avg_load:.2f}")
    col3.metric("🌍 CO₂ Emitted (tons)", f"{total_co2:.2f}")

    st.subheader("💸 Revenue by Aircraft Type")
    fig1, ax1 = plt.subplots(figsize=(8,4))
    sns.barplot(data=filtered_df, x="aircraft_type", y="revenue", estimator=sum, ax=ax1, errorbar=None)
    ax1.set_title("Total Revenue by Aircraft Type")
    st.pyplot(fig1)

    st.subheader("🌿 Average CO₂ Emission per Route")
    fig2, ax2 = plt.subplots(figsize=(10,5))
    top_routes = filtered_df.groupby("route")["estimated_co2_kg"].mean().nlargest(10)
    sns.barplot(x=top_routes.index, y=top_routes.values, ax=ax2)
    plt.xticks(rotation=45)
    st.pyplot(fig2)

# ============================== TAB 2: FORECAST ==============================
with tab2:
    st.subheader("📈 Real-Time Revenue Forecast (Next 30 Days)")
    
    refresh_col1, refresh_col2 = st.columns([1, 3])
    with refresh_col1:
        if st.button("🔄 Refresh Data Now"):
            st.cache_data.clear()
            st.success("✅ Data refreshed successfully!")
            st.experimental_rerun()

    with refresh_col2:
        st.caption("Auto-refreshes every 5 minutes ⏱️")

    # Load live data
    df_live = load_realtime_data()
    if df_live.empty:
        st.warning("⚠ No data found for forecasting.")
    else:
        st.success(f"✅ Live data loaded — last updated at {df_live['last_updated'].max()}")

        # Forecast generation (same as before)
        if model:
            future_days = 30
            future_dates = pd.date_range(datetime.now(), periods=future_days)

            common_source = df_live["source"].mode()[0]
            common_dest = df_live["destination"].mode()[0]
            common_aircraft = df_live["aircraft_type"].mode()[0]
            avg_price = df_live["base_price"].mean()
            avg_distance = df_live["distance_km"].mean()
            avg_bookings = df_live["bookings"].mean()
            avg_load = df_live["load_factor"].mean()
            avg_fuel_burn = df_live["fuel_burn_per_km"].mean()

            X_future = pd.DataFrame({
                "source": [common_source] * future_days,
                "destination": [common_dest] * future_days,
                "aircraft_type": [common_aircraft] * future_days,
                "base_price": [avg_price] * future_days,
                "distance_km": [avg_distance] * future_days,
                "bookings": [avg_bookings] * future_days,
                "load_factor": [avg_load] * future_days,
                "fuel_burn_per_km": [avg_fuel_burn] * future_days,
                "day_of_week": [d.weekday() for d in future_dates],
                "month": [d.month for d in future_dates]
            })

            y_pred = model.predict(X_future)

            fig3, ax3 = plt.subplots(figsize=(10, 4))
            ax3.plot(future_dates, y_pred, color="blue", linewidth=2)
            ax3.set_title("Predicted Revenue for Next 30 Days (Auto-Refreshed)")
            ax3.set_xlabel("Date")
            ax3.set_ylabel("Revenue (₹)")
            st.pyplot(fig3)

            st.metric("📆 Last Forecast Update", datetime.now().strftime("%H:%M:%S"))
        else:
            st.warning("⚠️ No trained model found. Please train one in the Model Trainer tab.")
    
# ============================== TAB 3: OPTIMIZATION ==============================
with tab3:
    st.header("✈️ Route Optimization Insights")

    # Combine source and destination into 'route'
    df["route"] = df["source"] + "-" + df["destination"]

    # Calculate summary metrics per route
    routes_summary = df.groupby("route").agg({
        "distance_km": "mean",
        "fuel_burn_per_km": "mean",
        "load_factor": "mean",
        "estimated_co2_kg": "mean"
    }).reset_index()

    # Efficiency Score = Load Factor / Fuel Burn Rate
    routes_summary["efficiency_score"] = (
        routes_summary["load_factor"] / routes_summary["fuel_burn_per_km"]
    )

    # Sort and display top 10 routes
    top_routes = routes_summary.sort_values(by="efficiency_score", ascending=False).head(10)

    st.subheader("Top 10 Optimized Routes")
    st.dataframe(top_routes)

    # Create Matplotlib chart
    plt.figure(figsize=(8, 5))
    plt.barh(top_routes["route"], top_routes["efficiency_score"], color="skyblue")
    plt.xlabel("Efficiency Score")
    plt.ylabel("Route")
    plt.title("Top 10 Efficient Airline Routes")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    # Convert plot to image for Streamlit display
    buffer = BytesIO()
    plt.savefig(buffer, format="png")
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close()

    st.image(f"data:image/png;base64,{image_base64}")

    # -------------------- AI-POWERED OPTIMIZATION SUGGESTIONS -------------------- #
    st.subheader("🤖 AI-Powered Optimization Suggestions")

    # Identify top and bottom performing routes
    best_route = top_routes.iloc[0]
    worst_route = routes_summary.sort_values(by="efficiency_score").iloc[0]

    # Generate AI-style insights
    suggestions = f"""
    ✅ **Best Route Recommendation:**  
    The route **{best_route['route']}** has the highest efficiency score of **{best_route['efficiency_score']:.2f}**, 
    making it ideal for expansion or scheduling more flights.

    ⚠️ **Underperforming Route Alert:**  
    The route **{worst_route['route']}** has a lower efficiency score of **{worst_route['efficiency_score']:.2f}**.  
    Consider reducing flight frequency or using a more fuel-efficient aircraft.

    💡 **Optimization Suggestion:**  
    Improving load factor on low-efficiency routes or switching to aircraft with lower fuel burn rates 
    can increase overall network efficiency.
    """
    st.markdown(suggestions)

    # -------------------- DOWNLOADABLE PDF REPORT -------------------- #
    from fpdf import FPDF
    import tempfile

    st.subheader("📄 Generate Optimization Report")

    if st.button("Download Route Efficiency Report"):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 10, "Airline Route Optimization Report", ln=True, align="C")

        pdf.set_font("Arial", "", 12)
        pdf.ln(10)
        pdf.multi_cell(0, 10, "This report summarizes route efficiency and optimization suggestions.\n\n")

        # Add table header
        pdf.set_font("Arial", "B", 12)
        pdf.cell(60, 10, "Route", 1)
        pdf.cell(40, 10, "Efficiency Score", 1, ln=True)

        pdf.set_font("Arial", "", 12)
        for _, row in top_routes.iterrows():
            pdf.cell(60, 10, row["route"], 1)
            pdf.cell(40, 10, f"{row['efficiency_score']:.2f}", 1, ln=True)

        pdf.ln(10)
        pdf.multi_cell(0, 10, "AI Suggestions:\n" + suggestions)

        # Save and allow user to download
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            pdf.output(tmp_file.name)
            with open(tmp_file.name, "rb") as f:
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=f,
                    file_name="route_optimization_report.pdf",
                    mime="application/pdf"
                )
    
            
# ============================== TAB 4: CO₂ ANALYSIS ==============================
with tab4:
    st.subheader("🌱 CO₂ Efficiency Analysis")

    df["co2_efficiency_score"] = df["load_factor"] / (df["estimated_co2_kg"] / df["distance_km"])
    avg_efficiency = df["co2_efficiency_score"].mean()
    st.metric("🌍 Avg CO₂ Efficiency Score", f"{avg_efficiency:.2f}")

    fig4, ax4 = plt.subplots(figsize=(10,5))
    sns.barplot(data=df, x="aircraft_type", y="co2_efficiency_score", estimator='mean', ax=ax4, errorbar=None)
    ax4.set_title("Average CO₂ Efficiency Score by Aircraft Type")
    plt.xticks(rotation=45)
    st.pyplot(fig4)

# ============================== TAB 5: ROUTE SIMULATOR ==============================
with tab5:
    st.subheader("🧮 Smart Route Simulator")

    col1, col2, col3 = st.columns(3)
    distance = col1.number_input("Route Distance (km)", min_value=100, max_value=15000, value=1200)
    aircraft = col2.selectbox("Aircraft Type", df["aircraft_type"].unique())
    load_factor = col3.slider("Expected Load Factor (%)", 30, 100, 75)
    seats = st.number_input("Total Seats", min_value=50, max_value=400, value=180)
    base_price = st.number_input("Base Ticket Price (₹)", min_value=1000, max_value=20000, value=8000)

    if st.button("🔍 Simulate Route"):
        # Estimate emissions and revenue
        fuel_burn = df[df["aircraft_type"] == aircraft]["fuel_burn_per_km"].mean()
        estimated_co2 = fuel_burn * distance * 3.16  # 1 kg fuel = 3.16 kg CO2
        revenue = base_price * seats * (load_factor / 100)
        co2_efficiency = (load_factor / (estimated_co2 / distance))

        st.success(f"💰 Estimated Revenue: ₹{revenue:,.0f}")
        st.info(f"🌍 Estimated CO₂ Emission: {estimated_co2/1000:.2f} tons")
        st.metric("♻️ CO₂ Efficiency Score", f"{co2_efficiency:.2f}")

        # AI insight
        if co2_efficiency > 2:
            st.success("✅ Great! This route is both profitable and CO₂-efficient.")
        elif revenue > 5000000:
            st.warning("💰 Profitable but high CO₂ emissions. Consider using a newer aircraft model.")
        else:
            st.error("⚠️ Low efficiency — not an ideal route setup.")

# ============================== TAB 6: AI FORECASTING ==============================
with tab6:
    st.header("🤖 AI Forecasting — Future Route Performance")

    import pickle

    MODEL_PATH = "models/revenue_forecast_model.pkl"
    if not os.path.exists(MODEL_PATH):
        st.error("❌ Model file not found! Please train and save 'revenue_forecast_model.pkl' first.")
    else:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        st.success("✅ Model Loaded Successfully")

        # Create simulated future data (next 10 routes)
        st.subheader("📅 Simulated Future Route Data")
        future_data = pd.DataFrame({
            "source": ["DEL", "MUM", "BLR", "HYD", "DEL", "MUM", "BLR", "HYD", "DEL", "MUM"],
            "destination": ["BOM", "DEL", "HYD", "BLR", "BLR", "HYD", "MUM", "DEL", "HYD", "BLR"],
            "distance_km": [1100, 900, 720, 820, 600, 1000, 950, 850, 1200, 1150],
            "load_factor": [0.82, 0.75, 0.78, 0.80, 0.76, 0.81, 0.79, 0.77, 0.83, 0.74],
            "fuel_burn_per_km": [3.5, 3.8, 3.2, 3.4, 3.6, 3.7, 3.3, 3.5, 3.4, 3.9],
            "base_price": [8000, 7500, 8200, 7800, 7900, 8100, 8300, 7600, 8000, 7950],
            "bookings": [150, 120, 140, 160, 130, 155, 145, 135, 170, 150],
            "day_of_week": [1, 2, 3, 4, 5, 6, 0, 1, 2, 3],
            "month": [11, 11, 11, 11, 11, 11, 11, 11, 11, 11],
            "aircraft_type": ["A320", "B737", "A320", "A320", "B737", "A320", "A320", "B737", "A320", "B737"]
        })
# ============================== TAB 7: ADVANCED MODEL TRAINER ==============================
with tab7:
    st.header("🧠 Advanced AI Model Trainer — Auto Retraining & Comparison")

    st.markdown("""
    Train and compare multiple AI models on your flight data.  
    Automatically saves the **best performing model** in `models/revenue_forecast_model.pkl`
    """)

    uploaded_file = st.file_uploader("📤 Upload your flight data CSV", type=["csv"])

    if uploaded_file is not None:
        df_train = pd.read_csv(uploaded_file)
        st.success(f"✅ Data Loaded — {df_train.shape[0]} rows, {df_train.shape[1]} columns")
        st.dataframe(df_train.head())

        target_col = st.selectbox("🎯 Select Target Column (e.g. revenue)", df_train.columns)
        feature_cols = st.multiselect("🧩 Select Feature Columns", [c for c in df_train.columns if c != target_col])

        model_type = st.selectbox("🤖 Choose Model Type", [
            "RandomForestRegressor",
            "XGBRegressor",
            "LinearRegression",
            "Compare All"
        ])

        if st.button("🚀 Train / Retrain Model"):
            if not feature_cols:
                st.error("Please select feature columns!")
                st.stop()

            X = df_train[feature_cols]
            y = df_train[target_col]
            X = pd.get_dummies(X, drop_first=True)

            from sklearn.model_selection import train_test_split
            from sklearn.metrics import mean_absolute_error, r2_score

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            progress = st.progress(0)
            results = []

            def train_and_evaluate(model, name):
                start = time.time()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                duration = time.time() - start
                return {"Model": name, "MAE": mae, "R²": r2, "Time (s)": duration, "ModelObj": model}

            # Compare All Models
            if model_type == "Compare All":
                models = [
                    ("RandomForest", RandomForestRegressor(n_estimators=200, random_state=42)),
                    ("XGBoost", XGBRegressor(n_estimators=200, random_state=42, verbosity=0)),
                    ("LinearReg", LinearRegression())
                ]

                for i, (name, model) in enumerate(models):
                    progress.progress(int((i + 1) / len(models) * 100))
                    st.write(f"⚙️ Training {name} ...")
                    result = train_and_evaluate(model, name)
                    results.append(result)
                    time.sleep(0.8)

                progress.empty()

                results_df = pd.DataFrame(results).drop(columns=["ModelObj"])
                st.subheader("📊 Model Comparison")
                st.dataframe(results_df)

                best_model = max(results, key=lambda x: x["R²"])
                st.success(f"🏆 Best Model: {best_model['Model']} (R²={best_model['R²']:.3f})")

                # Save best model
                import os, pickle
                os.makedirs("models", exist_ok=True)
                model_path = os.path.join("models", "revenue_forecast_model.pkl")
                with open(model_path, "wb") as f:
                    pickle.dump(best_model["ModelObj"], f)
                st.success(f"💾 Best model saved to: {model_path}")

            else:
                # Train single selected model
                if model_type == "RandomForestRegressor":
                    model = RandomForestRegressor(n_estimators=200, random_state=42)
                elif model_type == "XGBRegressor":
                    model = XGBRegressor(n_estimators=200, random_state=42, verbosity=0)
                else:
                    model = LinearRegression()

                for i in range(1, 101):
                    progress.progress(i)
                    time.sleep(0.01)

                st.write(f"⚙️ Training {model_type} ...")
                result = train_and_evaluate(model, model_type)
                st.write(f"📈 **MAE:** {result['MAE']:.3f}")
                st.write(f"📊 **R² Score:** {result['R²']:.3f}")
                st.write(f"⏱️ Training Time: {result['Time (s)']:.2f}s")

                # Save model
                import os, pickle
                os.makedirs("models", exist_ok=True)
                model_path = os.path.join("models", "revenue_forecast_model.pkl")
                with open(model_path, "wb") as f:
                    pickle.dump(model, f)
                st.success(f"💾 Model saved to: {model_path}")


        st.dataframe(future_data)

        # Make predictions
        try:
            y_pred = model.predict(future_data)
            future_data["predicted_revenue"] = y_pred
            st.success("✅ Predictions Generated Successfully")
        except Exception as e:
            st.error(f"Prediction Error: {e}")
            st.stop()

        # Display results
        st.subheader("🔮 Predicted Future Route Revenue")
        st.dataframe(future_data[["source", "destination", "predicted_revenue"]])

        # Visualize predictions
        plt.figure(figsize=(10, 5))
        plt.barh(
            future_data["source"] + "-" + future_data["destination"],
            future_data["predicted_revenue"],
            color="orange"
        )
        plt.xlabel("Predicted Revenue (₹)")
        plt.ylabel("Route")
        plt.title("AI Forecasted Route Revenue")
        plt.gca().invert_yaxis()
        st.pyplot(plt)

        # Add AI suggestions
        best = future_data.loc[future_data["predicted_revenue"].idxmax()]
        worst = future_data.loc[future_data["predicted_revenue"].idxmin()]

        st.markdown(f"""
        ### 🧠 AI Recommendations
        ✅ **Most Profitable Future Route:** {best['source']} → {best['destination']}  
        Expected Revenue: **₹{best['predicted_revenue']:,.0f}**

        ⚠️ **Least Profitable Route:** {worst['source']} → {worst['destination']}  
        Predicted Revenue: **₹{worst['predicted_revenue']:,.0f}**

        💡 *Tip:* Focus more flights on high-efficiency routes and optimize fares for low-demand routes.
        """)

# ============================== REPORT DOWNLOAD ==============================
st.sidebar.markdown("---")
if st.sidebar.button("📄 Download Summary Report"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(200, 10, txt="AI Airline Optimization Report", ln=True, align="C")

    pdf.set_font("Arial", size=12)
    pdf.ln(10)
    pdf.cell(200, 10, txt=f"Total Revenue: ₹{total_rev:,.0f}", ln=True)
    pdf.cell(200, 10, txt=f"Average Load Factor: {avg_load:.2f}", ln=True)
    pdf.cell(200, 10, txt=f"CO₂ Emitted: {total_co2:.2f} tons", ln=True)
    pdf.cell(200, 10, txt=f"Avg Efficiency Score: {avg_efficiency:.2f}", ln=True)

    pdf.ln(10)
    pdf.cell(200, 10, txt="Top 3 Optimization Suggestions:", ln=True)
    for s in suggestions[:3]:
        pdf.multi_cell(0, 10, f"- {s}")

    buffer = BytesIO()
    pdf.output(buffer)
    st.sidebar.download_button("⬇️ Download Report (PDF)", buffer.getvalue(), file_name="airline_report.pdf")


# -------------------- EMAIL & PDF AUTOMATION -------------------- #
import tempfile
from fpdf import FPDF
import re


# --- Clean unsupported characters ---
def remove_non_latin1(text):
    """Remove any non-Latin-1 characters (like emojis) that FPDF can't encode."""
    return re.sub(r'[^\x00-\xFF]', '', text or "")

# --- Generate PDF from dashboard data ---
def generate_pdf_report(top_routes, suggestions):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, remove_non_latin1("Airline Route Optimization Report"), ln=True, align="C")
    pdf.ln(10)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(60, 10, remove_non_latin1("Route"), 1)
    pdf.cell(40, 10, remove_non_latin1("Efficiency Score"), 1, ln=True)

    pdf.set_font("Arial", "", 12)
    for _, row in top_routes.iterrows():
        pdf.cell(60, 10, remove_non_latin1(row["route"]), 1)
        pdf.cell(40, 10, f"{row['efficiency_score']:.2f}", 1, ln=True)

    pdf.ln(10)
    pdf.multi_cell(0, 10, remove_non_latin1("AI Insights:\n" + suggestions))

    # Save PDF temporarily
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    pdf.output(tmp_file.name)
    with open(tmp_file.name, "rb") as f:
        pdf_data = f.read()
    return pdf_data

# --- Send the PDF via email ---
def send_email_report(recipient_email, subject, body, pdf_data):
    sender_email = "pareshpatil9275@gmail.com"
    sender_password = "pcxlzowoyvapudit"  # Use Gmail App Password (not normal password)
    
    msg = MIMEMultipart()
    msg["From"] = sender_email
    msg["To"] = recipient_email
    msg["Subject"] = subject

    msg.attach(MIMEText(body, "plain"))

    # Attach the generated PDF
    pdf_attachment = MIMEApplication(pdf_data, _subtype="pdf")
    pdf_attachment.add_header("Content-Disposition", "attachment", filename="Route_Optimization_Report.pdf")
    msg.attach(pdf_attachment)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender_email, sender_password)
        server.send_message(msg)

# --- Streamlit UI for report ---
st.subheader("📤 Email Optimization Report")

email_input = st.text_input("Enter recipient email address")

if st.button("Send Report via Email"):
    pdf_data = generate_pdf_report(top_routes, suggestions)
    if email_input:
        send_email_report(
            recipient_email=email_input,
            subject="Airline Route Optimization Report",
            body="Please find attached the latest AI-generated route optimization report.",
            pdf_data=pdf_data
        )
        st.success(f"✅ Report sent successfully to {email_input}")
    else:
        st.warning("⚠️ Please enter a valid email address before sending.")












