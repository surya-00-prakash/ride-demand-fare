# 🛺 Ride Demand and Fare Prediction (Python, scikit-learn, Streamlit)

**▶ [Try the live app](https://surya-ride-demand-fare.streamlit.app)**

Forecasts **how many ride requests** each zone of a city will get in every hour, and estimates the **fare of a trip** including busy-hour and rain surge.
Python, pandas, scikit-learn (HistGradientBoosting), Streamlit.

> **Data is simulated** (`src/generate_data.py`): 8 city zones, 2 years of hourly ride requests (140,000 rows) and 60,000 trips with bike taxi, auto and cab fares. It includes rush hours by zone type (station, market, office, college, residential), weekends, rain, festivals and surge pricing. Replace the CSVs in `data/` with real ride data (same columns) to get real results.

## What it is used for
- **Driver planning:** the expected rides per hour in a zone, the peak hour, and how many drivers to have there (rides / rides one driver completes per hour).
- **Fare estimate:** the price of a trip given vehicle, distance, time, hour, weather and how busy the zone is, compared with the plain meter price.
- **Accuracy:** test results on weeks the models never saw.

## Method
- **Demand model:** Poisson gradient boosting on what happened at the same hour 1 to 4 weeks ago, hour, weekday, rain, festival, temperature and payday. Every lag is at least a week old, so tomorrow can be forecast with data that already exists (no leakage).
- **Fare model:** predicts the fare from vehicle, zone, hour, distance, trip time, rain and a **demand index** (recent demand at that zone and hour compared with normal, calculated from training data only). The model learns how surge follows demand and rain.
- **Honest testing:** the last 56 days are held out, never a random split.
- **Baselines:** demand vs "same hour last week" and "average of the last 4 weeks"; fare vs a plain price meter (base + per km + per minute, no surge).

## Results (test = last 56 days)
| Forecast | Model | Average of last 4 weeks | Same hour last week |
|---|---|---|---|
| Hourly rides per zone (WAPE) | **10.3%** | 14.0% | 15.9% |

Daily total rides per zone are within **4.8%**.

| Fare per trip | Model | Plain meter (no surge) |
|---|---|---|
| Average error | **Rs 5.2 (5.3%)** | Rs 10.4 (10.7%) |

## Run it
```bash
pip install -r requirements.txt
python src/generate_data.py   # simulated data -> data/
python src/train.py           # trains both models -> models/, reports/
streamlit run app.py
```
The data and model files are not stored in git. If they are missing, the app creates them on first start (about 15 seconds).

## Structure
```
app.py                  Streamlit app: driver planning, fare estimate, accuracy
src/common.py           zones, vehicle prices, hourly demand shapes
src/generate_data.py    simulated rides and trips
src/features.py         lag features (1 to 4 weeks back)
src/train.py            trains and tests both models
src/forecast.py         demand forecast and fare estimate used by the app
reports/                metrics.json, model_check.png (created by train.py)
```
