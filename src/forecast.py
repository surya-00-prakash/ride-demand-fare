"""Forecasts used by the app: ride demand per hour, and a fare estimate for one trip."""
import numpy as np
import pandas as pd
from common import VEHICLES, temperature
from features import HOURLY_NUM, hourly_features

def future_calendar(dates, rain, festival):
    dates = pd.DatetimeIndex(dates)
    return pd.DataFrame({"date": dates, "temp": temperature(dates), "rain": rain, "festival": festival,
                         "payday": (dates.day <= 5).astype(int), "dow": dates.dayofweek})

def forecast_demand(M, rides, cal, zone, days=1, rain=None, festival=None):
    """Hourly ride forecast for the `days` days after the last day in the data. rain/festival: list of 0/1 per day."""
    rain = list(rain) if rain is not None else [0] * days; festival = list(festival) if festival is not None else [0] * days
    h = rides[rides.zone == zone].sort_values(["date", "hour"])
    h = h[h.date >= h.date.max() - pd.Timedelta(days=35)]          # 5 weeks of history is enough for the 4-week lags
    start = rides.date.max() + pd.Timedelta(days=1); dates = pd.date_range(start, periods=days)
    fut = pd.DataFrame([(zone, d, hr, np.nan) for d in dates for hr in range(24)], columns=["zone", "date", "hour", "rides"])
    cal_all = pd.concat([cal[cal.date < start], future_calendar(dates, rain, festival)], ignore_index=True)
    H = hourly_features(pd.concat([h, fut], ignore_index=True), cal_all)
    H = H[H.date >= start].reset_index(drop=True)
    X = pd.concat([H[HOURLY_NUM], H.zone.map(M["zones"]).rename("zone_id")], axis=1)[M["demand_cols"]]
    out = pd.DataFrame({"date": H.date, "hour": H.hour, "forecast_rides": np.round(M["demand_model"].predict(X), 1)})
    typ = pd.Series(list(zip(H.zone, H.hour))).map(M["typical"]).values
    out["demand_index"] = H.mean_4wk_same_hour.values / typ        # >1 means busier than a normal day at this hour
    return out, H

def meter_fare(vehicle, distance_km, duration_min):
    """What the trip costs with no surge: base + per km + per minute (minimum fare applies)."""
    base, km, mn, mf = VEHICLES[vehicle]
    return max(mf, base + km * distance_km + mn * duration_min)

def estimate_fare(M, rides, cal, zone, vehicle, distance_km, duration_min, day_offset, hour, rain, festival):
    """Fare estimate for a trip starting in `zone` on day `day_offset` (0 = first forecast day) at `hour`."""
    days = day_offset + 1
    r = [0] * days; f = [0] * days; r[day_offset] = int(rain); f[day_offset] = int(festival)
    _, H = forecast_demand(M, rides, cal, zone, days, r, f)
    row = H[(H.date == H.date.min() + pd.Timedelta(days=day_offset)) & (H.hour == hour)].iloc[0]
    idx = row.mean_4wk_same_hour / M["typical"][(zone, hour)]
    x = pd.DataFrame([{"vehicle_id": M["vehicles"][vehicle], "zone_id": M["zones"][zone], "hour": hour, "dow": int(row.dow), "rain": int(rain),
                       "festival": int(festival), "distance_km": distance_km, "duration_min": duration_min, "demand_index": idx}])[M["fare_cols"]]
    fare = float(np.exp(M["fare_model"].predict(x))[0])
    return max(fare, VEHICLES[vehicle][3]), idx
