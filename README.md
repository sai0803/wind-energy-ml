# 🌬 Wind Energy Power Prediction

## Overview
This project predicts wind turbine power output using real-world SCADA data.  
It demonstrates an end-to-end machine learning pipeline including preprocessing, model training, evaluation, and deployment.

Final Model Performance:
- R² ≈ 0.91

---

## Problem Statement
Given wind parameters:
- Wind Speed (m/s)
- Wind Direction (°)
- Theoretical Power Curve (kWh)

Predict:
- Actual Active Power Output (kW)

---

## Tech Stack
- Python
- Pandas & NumPy
- Scikit-learn
- TensorFlow (Neural Network)
- Streamlit

## Project Structure

wind_capstone/
├── data/
├── notebooks/
├── src/
├── models/
├── run_training.py
├── app.py
└── requirements.txt

Install dependencies:

```bash
pip install -r requirements.txt
Train model:

python run_training.py

Run UI:

streamlit run app.py

Key Learning

Modeled non-linear wind-power relationship.

Compared Linear Regression, Random Forest, and Neural Network.

Built modular ML pipeline with separate training and prediction scripts.
