import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df = pd.read_csv(path)
    df['Date/Time'] = pd.to_datetime(df['Date/Time'], dayfirst=True)
    return df

def prepare_features(df):
    features = [
        'Wind Speed (m/s)',
        'Wind Direction (°)',
        'Theoretical_Power_Curve (KWh)'
    ]
    target = 'LV ActivePower (kW)'

    X = df[features]
    y = df[target]

    return X, y

def split_and_scale(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

