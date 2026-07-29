# Air-Quality-Prediction
Flask web app for predicting PM2.5 air quality using a machine learning model. Features AQI classification, real-time predictions, and CSV-based prediction history.

# 🌍 Air Quality Prediction System

## Overview

The Air Quality Prediction System is a Flask-based web application that predicts **PM2.5 concentration** using a trained Machine Learning model. Users can enter air pollutant values such as **PM10, NO₂, SO₂, CO, and O₃**, and the application estimates the PM2.5 level along with its corresponding Air Quality Index (AQI) category.

The application also stores every prediction with a timestamp in a CSV file, allowing users to maintain a history of predictions for future reference.

---

## Features

- Predicts PM2.5 concentration using Machine Learning
- Displays the Air Quality (AQI) category
- Simple and interactive Flask web interface
- Saves prediction history in a CSV file
- Fast and easy to use

---

## Technologies Used

- Python
- Flask
- Scikit-learn
- NumPy
- Joblib
- HTML & CSS

---

## Project Structure


Air-Quality-Prediction/
│── app/
│── data/
│── model/
│── reports/
│── src/
│── requirements.txt
│── README.md


## Installation

1. Clone this repository.

```bash
git clone https://github.com/ksr-245/Air-Quality-Prediction.git
```

2. Install the required packages.

```bash
pip install -r requirements.txt
```

3. Place the trained model files (`air_quality_model.pkl` and `scaler.pkl`) inside the **model/** folder.

4. Run the application.

```bash
python app.py
```

5. Open your browser and visit:
http://127.0.0.1:5000


## Note

The trained model files (`air_quality_model.pkl` and `scaler.pkl`) are **not included** in this repository because they exceed GitHub's file size limit. You can generate these files by training the model using the source code or add your own trained model files to the **model/** directory.


## Future Enhancements

- Support additional air quality parameters
- Interactive graphs and visualizations
- Database integration
- Cloud deployment
- Enhanced AQI categorization
