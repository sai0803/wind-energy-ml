import joblib
import numpy as np

def load_model(model_path="models/model.pkl", scaler_path="models/scaler.pkl"):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

def predict_power(wind_speed, wind_direction, theoretical_power):
    model, scaler = load_model()

    input_data = np.array([[wind_speed, wind_direction, theoretical_power]])
    prediction = model.predict(input_data)

    return prediction[0]

