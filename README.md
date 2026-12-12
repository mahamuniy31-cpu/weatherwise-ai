# 🌦️ WEATHERWISE AI — Weather Data Analysis & Prediction System

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white)
![Internship](https://img.shields.io/badge/CodeC%20Technologies-AI%20Internship-8b5cf6)

> **WEATHERWISE AI** is an end-to-end machine learning and weather analytics platform built with Python, Scikit-learn, Open-Meteo APIs, Plotly, Seaborn, and Streamlit.

---

## 📋 Project Overview

WeatherWise AI collects real historical weather observations and short-term forecasts via Open-Meteo APIs (with full custom CSV upload support), executes a leak-free chronological preprocessing and feature-engineering pipeline, trains and compares three regression models (**Linear Regression**, **Random Forest Regressor**, and **Decision Tree Regressor**), and presents interactive visualizations and multi-step temperature estimates inside a dark glassmorphism dashboard.

## 🎯 Project Objectives

1. **Collect real weather data** using Open-Meteo Geocoding, Historical Archive, and Forecast APIs with local response caching and graceful error handling.
2. **Preprocess time-series weather data** (chronological sorting, deduplication, physical bounds validation, IQR outlier clipping, and causal missing-value imputation).
3. **Engineer leak-free features** using calendar attributes, cyclical seasonality encodings, and strictly past-only temperature lags (`shift(1)`).
4. **Train and evaluate ML models** chronologically without random shuffling using **MAE**, **MSE**, **RMSE**, and **R² Score**.
5. **Generate multi-horizon predictions** (7, 15, and 30 days) via recursive forecasting while clearly separating experimental ML estimates from Open-Meteo's external meteorological forecasts.
6. **Deliver a 7-page interactive dashboard** supporting CSV upload/download, statistical insights, and session prediction history.

---

## ✨ Key Features

- **Dynamic City Search:** Convert city names into coordinates and timezones via Open-Meteo Geocoding.
- **Historical & Forecast API Integration:** Separate views for actual historical archive observations, Open-Meteo short-term external forecasts, and ML predictions.
- **CSV Dataset Management:** Upload custom CSV datasets, auto-map columns, validate schemas, clean records, and download processed CSVs.
- **Chronological ML Pipeline:** Trains Linear Regression, Random Forest Regressor, and Decision Tree Regressor on the exact same train/test time split and persists artifacts with Joblib.
- **Interactive Analytics:** Plotly interactive charts paired with Seaborn/Matplotlib diagnostic visualizations.
- **Data-Driven Statistical Insights:** Automatically identifies warmest/coldest months, temperature variability, rainfall distribution, seasonal breakdowns, and linear trend slopes.

---

## 🧰 Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python 3 |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn (`LinearRegression`, `RandomForestRegressor`, `DecisionTreeRegressor`), Joblib |
| **Visualization** | Plotly, Matplotlib, Seaborn |
| **Frontend UI** | Streamlit (multi-page app + custom dark glassmorphism CSS) |
| **External APIs** | Open-Meteo Geocoding, Historical Archive, and Forecast APIs (`requests`) |
| **Testing** | Pytest |

---

## 🔬 Machine Learning Workflow

```text
Open-Meteo APIs / CSV Upload
        │
        ▼
Data Preprocessing (chronological sort, dedup, bounds check, IQR clipping, causal ffill)
        │
        ▼
Feature Engineering (year, month, day, day_of_week, day_of_year, season, sin/cos,
                     prev_day_temp, prev_3d_avg_temp, prev_7d_avg_temp, prev_30d_avg_temp)
        │
        ▼
Chronological Split (80% Train / 20% Test, shuffle=False)
        │
        ├──► Linear Regression (StandardScaler + OLS)
        ├──► Random Forest Regressor (150 trees)
        └──► Decision Tree Regressor
        │
        ▼
Evaluation on Shared Test Window (MAE, MSE, RMSE, R²) ──► Joblib Persistence
        │
        ▼
Recursive Multi-Step Forecasting (7 / 15 / 30 days ahead)
```

---

## 🌐 Dataset & API Documentation

- **Open-Meteo Geocoding API:** https://open-meteo.com/en/docs/geocoding-api (`https://geocoding-api.open-meteo.com/v1/search`)
- **Open-Meteo Historical Weather API:** https://open-meteo.com/en/docs/historical-weather-api (`https://archive-api.open-meteo.com/v1/archive`)
- **Open-Meteo Forecast API:** https://open-meteo.com/en/docs/forecast-api (`https://api.open-meteo.com/v1/forecast`)
- **Offline Baseline CSV:** Included at `data/sample_weather.csv` for offline testing or demonstration.

---

## 📁 Project Architecture

```text
weatherwise-ai/
├── app.py                          # Main Streamlit entrypoint
├── requirements.txt                # Project dependencies
├── README.md                       # Documentation
├── .gitignore
├── .streamlit/
│   └── config.toml                 # Dark theme configuration
├── assets/
│   └── logo.png                    # Application logo
├── data/
│   ├── .gitkeep
│   └── sample_weather.csv          # Offline baseline dataset
├── models/
│   └── .gitkeep                    # Saved Joblib model bundles
├── src/
│   ├── weather_api.py              # Open-Meteo API client & response cache
│   ├── data_loader.py              # CSV loader, column mapper, validator
│   ├── preprocessing.py            # Cleaning, outlier clipping, imputation
│   ├── feature_engineering.py      # Leak-free time & lag features
│   ├── train_model.py              # Chronological training & Joblib export
│   ├── prediction.py               # Recursive multi-step forecasting
│   ├── evaluation.py               # MAE, MSE, RMSE, R² & model selection
│   ├── insights.py                 # Statistical weather insights generator
│   └── ui_helpers.py               # Shared CSS, Plotly styling, sidebar state
├── pages/
│   ├── 1_Dashboard.py              # Main overview dashboard
│   ├── 2_Historical_Analysis.py    # 6 interactive historical Plotly charts + CSV export
│   ├── 3_AI_Prediction.py          # 7/15/30-day ML predictions & comparison
│   ├── 4_Model_Performance.py      # Model metrics, scatter & residual diagnostics
│   ├── 5_Weather_Insights.py       # Statistical findings & Year×Month heatmap
│   ├── 6_Dataset_Management.py     # CSV upload, mapping, cleaning & retraining
│   └── 7_About.py                  # Architecture, methodology & limitations
└── tests/
    ├── test_weather_api.py
    ├── test_preprocessing.py
    └── test_prediction.py
```

---

## ⚙️ Installation & Execution Instructions

### 1. Navigate to the Project Directory
```bash
cd weatherwise-ai
```

### 2. Create & Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run app.py
```

### 5. Run the Automated Test Suite
```bash
pytest -v
```

---

## 📊 Model Evaluation Methodology

All three models are trained on the first 80% of chronological daily records and evaluated strictly on the remaining 20% unseen future window (never randomly shuffled). The **Model Performance** page reports live computed **MAE**, **MSE**, **RMSE**, and **R² Score** for the active city or uploaded dataset, selecting the best model by lowest test RMSE.

---

## ⚠️ Limitations & Future Improvements

- **Limitations:** Recursive predictions rely solely on calendar seasonality and historical temperature momentum; long-horizon (15–30 day) error accumulates without atmospheric pressure or synoptic dynamics. Experimental ML estimates should never replace official meteorological warnings.
- **Future Improvements:** Conformal prediction intervals, multivariate exogenous weather modeling, gradient-boosted regressors (XGBoost/LightGBM), and multi-city comparison views.

---

## 🎓 Internship Information

Developed as part of the **CodeC Technologies AI Internship**.
