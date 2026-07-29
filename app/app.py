from flask import Flask, render_template, request
import joblib
import numpy as np
import csv
import os
from datetime import datetime

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "air_quality_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "..", "model", "scaler.pkl")
CSV_FILE = os.path.join(BASE_DIR, "data", "predictions.csv")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


# Create CSV file if it doesn't exist
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Timestamp", "PM10", "NO2", "SO2", "CO", "O3",
            "Predicted_PM2.5", "AQI_Category"
        ])

def get_aqi_category(pm25):
    if pm25 <= 12:
        return "Good"
    elif pm25 <= 35.4:
        return "Moderate"
    else:
        return "Poor"

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    aqi_category = None

    if request.method == "POST":
        PM10 = float(request.form.get("PM10"))
        NO2  = float(request.form.get("NO2"))
        SO2  = float(request.form.get("SO2"))
        CO   = float(request.form.get("CO"))
        O3   = float(request.form.get("O3"))

        features = np.array([[PM10, NO2, SO2, CO, O3]])
        features_scaled = scaler.transform(features)

        prediction = round(float(model.predict(features_scaled)[0]), 2)
        aqi_category = get_aqi_category(prediction)

        # Save to CSV
        with open(CSV_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                PM10, NO2, SO2, CO, O3,
                prediction, aqi_category
            ])

    return render_template(
        "index.html",
        prediction=prediction,
        aqi_category=aqi_category
    )

if __name__ == "__main__":
    app.run(debug=True)