import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

# -------------------------------
# 1. Load Processed Data
# -------------------------------
df = pd.read_csv("data/processed/cleaned_air_quality.csv")
X = df.drop("PM2.5", axis=1)
y = df["PM2.5"]

# -------------------------------
# 2. Split Train-Test
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 3. Load Trained Model
# -------------------------------
model = joblib.load("model/air_quality_model.pkl")
print("Model loaded successfully!")

# -------------------------------
# 4. Predictions
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# 5. Evaluation Metrics
# -------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation on Test Set:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.2f}")

# -------------------------------
# 6. Plot Predicted vs Actual PM2.5
# -------------------------------
os.makedirs("reports/evaluation", exist_ok=True)
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.xlabel("Actual PM2.5")
plt.ylabel("Predicted PM2.5")
plt.title("Predicted vs Actual PM2.5")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')  # 45-degree line
plt.savefig("reports/evaluation/predicted_vs_actual.png")
plt.close()

print("Evaluation plot saved in 'reports/evaluation/' folder.")