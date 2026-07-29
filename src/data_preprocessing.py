import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Load dataset
df = pd.read_csv("data/raw/air_quality.csv")

# Select required columns
df = df[["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]]

# Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Split features and target
X = df.drop("PM2.5", axis=1)
y = df["PM2.5"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler
os.makedirs("model", exist_ok=True)
joblib.dump(scaler, "model/scaler.pkl")

# Save processed data
processed_df = pd.DataFrame(X_scaled, columns=X.columns)
processed_df["PM2.5"] = y.values
processed_df.to_csv("data/processed/cleaned_air_quality.csv", index=False)

print("Data preprocessing completed and scaler saved")