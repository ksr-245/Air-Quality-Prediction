import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

print("Loading dataset...")
df = pd.read_csv("data/processed/cleaned_air_quality.csv")
print("Dataset loaded successfully!")

print(f"Original Shape: {df.shape}")

# If you have missing values and want to show cleaned shape after dropping na:
cleaned_df = df.dropna()
print(f"Cleaned Shape: {cleaned_df.shape}")

# Split features and target
X = cleaned_df.drop("PM2.5", axis=1)
y = cleaned_df["PM2.5"]

# Train-test split
print("Training model...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae}")
print(f"R2 Score: {r2}")

# Save model
os.makedirs("model", exist_ok=True)
save_path = os.path.join("model", "air_quality_model.pkl")
joblib.dump(model, save_path)

print(f"Model saved successfully at {save_path}")