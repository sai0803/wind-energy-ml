import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Wind Turbine Power Prediction")
st.write("Enter wind conditions to predict turbine power output.")

# Input fields
wind_speed = st.number_input("Wind Speed (m/s)", min_value=0.0, max_value=30.0, value=10.0)
wind_direction = st.number_input("Wind Direction (°)", min_value=0.0, max_value=360.0, value=180.0)
theoretical_power = st.number_input("Theoretical Power (kWh)", min_value=0.0, value=500.0)

# Predict button
if st.button("Predict Power Output"):
    input_data = np.array([[wind_speed, wind_direction, theoretical_power]])
    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Power Output: {prediction:.2f} kW")
