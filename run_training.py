from src.preprocess import load_data, prepare_features, split_and_scale
from src.train import train_model, save_model

# Load data
df = load_data("data/T1.csv")

# Prepare features
X, y = prepare_features(df)

# Split and scale
X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale(X, y)

# Train model
model = train_model(X_train_scaled, y_train)

# Save model
save_model(model, scaler)

print("Training complete. Model saved.")

