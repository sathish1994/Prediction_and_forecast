import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(layout="wide")

# =====================================================
# LOAD MODELS + FEATURE COLUMNS
# =====================================================
@st.cache_resource
def load_models():
    no_show_model = joblib.load("models/no_show_model.pkl")
    demand_model = joblib.load("models/demand_forecast_model.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")
    return no_show_model, demand_model, feature_columns

no_show_model, demand_model, feature_columns = load_models()

tab1, tab2 = st.tabs(["No-Show Predictor", "Demand Forecast"])

# =====================================================
# TAB 1 - NO SHOW PREDICTION
# =====================================================
with tab1:
    st.header("No-Show Risk Prediction")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["M", "F"])
            age = st.number_input("Age", min_value=0, max_value=120, value=30)
            specialty = st.text_input("Specialty", "General")
            shift = st.selectbox("Shift", ["Morning", "Afternoon", "Evening"])
            place = st.text_input("City", "CityA")

        with col2:
            hipertension = st.selectbox("Hypertension", [0,1])
            diabetes = st.selectbox("Diabetes", [0,1])
            alcoholism = st.selectbox("Alcoholism", [0,1])
            handcap = st.selectbox("Handcap", [0,1])
            scholarship = st.selectbox("Scholarship", [0,1])
            sms = st.selectbox("SMS Received", [0,1])

        submit = st.form_submit_button("Predict")

    if submit:

        input_df = pd.DataFrame([{
            'gender': gender,
            'age': age,
            'under_12': int(age < 12),
            'over_60': int(age > 60),
            'specialty': specialty,
            'appointment_shift': shift,
            'place': place,
            'Hipertension': hipertension,
            'Diabetes': diabetes,
            'Alcoholism': alcoholism,
            'Handcap': handcap,
            'Scholarship': scholarship,
            'SMS_received': sms,
            'average_temp_day': 25,
            'rain_intensity': 0,
            'heat_intensity': 0,
            'rainy_day_before': 0,
            'storm_day_before': 0
        }])

        with st.spinner("Predicting..."):
            prob = no_show_model.predict_proba(input_df)[0][1]

        st.metric("No-Show Risk", f"{prob*100:.2f}%")

        if prob > 0.5:
            st.error("High Risk – Recommend phone confirmation.")
        else:
            st.success("Low Risk – Standard reminder sufficient.")

# =====================================================
# TAB 2 - DEMAND FORECAST
# =====================================================
with tab2:
    st.header("Demand Forecast")

    col1, col2 = st.columns(2)

    with col1:
        lag_1 = st.number_input("Yesterday Demand", min_value=0, value=100)
        lag_7 = st.number_input("Last Week Same Day Demand", min_value=0, value=110)
        rolling_mean_7 = st.number_input("7-Day Rolling Mean", min_value=0, value=105)
        rolling_std_7 = st.number_input("7-Day Rolling Std", min_value=0, value=10)

    with col2:
        day_of_week = st.selectbox("Day of Week", list(range(7)))
        month = st.selectbox("Month", list(range(1, 13)))
        day_of_month = st.number_input("Day of Month", 1, 31, 15)
        week_of_year = st.number_input("Week of Year", 1, 53, 20)

    if st.button("Forecast Demand"):

        # Auto compute weekend
        is_weekend = 1 if day_of_week in [5, 6] else 0

        input_data = {
            'day_of_week': day_of_week,
            'month': month,
            'day_of_month': day_of_month,
            'week_of_year': week_of_year,
            'is_weekend': is_weekend,
            'lag_1': lag_1,
            'lag_7': lag_7,
            'rolling_mean_7': rolling_mean_7,
            'rolling_std_7': rolling_std_7
        }

        input_df = pd.DataFrame([input_data])

        # 🔥 Ensure exact feature order used in training
        input_df = input_df[feature_columns]

        with st.spinner("Forecasting..."):
            pred = demand_model.predict(input_df)[0]

        st.metric("Predicted Appointments", int(pred))
