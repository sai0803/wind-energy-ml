from sklearn.ensemble import RandomForestRegressor
import joblib

def train_model(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model

def save_model(model, scaler, model_path="models/model.pkl", scaler_path="models/scaler.pkl"):
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

