# ✈️ Airline Route Optimization Dashboard

An AI-powered data analytics dashboard built with **Streamlit** that optimizes airline routes based on **efficiency scores**, **load factors**, and **fuel usage**.  
Includes interactive visualizations, AI-based recommendations, and downloadable PDF reports.

---

## 🚀 Features
- 📊 Route efficiency analytics
- 🤖 AI-powered optimization suggestions
- 📈 Interactive charts (Plotly)
- 🧾 Downloadable PDF reports
- ☁️ Deployed via Streamlit Cloud

---

## 🧠 Tech Stack
- **Python**
- **Pandas**, **NumPy**
- **Plotly**, **Streamlit**
- **FPDF2** (for PDF reports)
- **Scikit-learn / XGBoost** *(for AI scoring)*

---

## 💡 AI Optimization Logic
The dashboard computes a weighted efficiency score using metrics like:
- Load Factor (Passenger Efficiency)
- Fuel Burn Rate
- Delay Rate

This score helps identify:
- ✅ Best routes for expansion
- ⚠️ Underperforming routes for improvement

---

## 🖥️ Run Locally
```bash
git clone https://github.com/YOUR_USERNAME/airline-optimization-dashboard.git
cd airline-optimization-dashboard
pip install -r requirements.txt
streamlit run app/operations_dashboard.py
