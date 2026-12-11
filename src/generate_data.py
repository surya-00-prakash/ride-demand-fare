"""Simulated ride requests per zone and hour, and individual trips with fares. SIMULATED data.
Run: python src/generate_data.py"""
import numpy as np
import pandas as pd
from common import DATA, VEHICLES, ZONES, hour_profile, temperature

def generate(days=730, end="2026-12-10", n_trips=60000, seed=21):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=end, periods=days)
    cal = pd.DataFrame({"date": dates})
    cal["temp"] = temperature(dates) + np.round(rng.normal(0, 1.5, days), 1)
    cal["rain"] = (rng.random(days) < np.where(dates.month.isin([6, 7, 8, 9]), 0.45, 0.08)).astype(int)
    cal["festival"] = 0; cal.loc[rng.choice(days, 28, replace=False), "festival"] = 1
    cal["payday"] = (dates.day <= 5).astype(int); cal["dow"] = dates.dayofweek
    t = np.arange(days); parts = []
    for z, (kind, avg) in ZONES.items():
        # daily level = base x growth x weekday x rain x festival; rain pushes demand up (people avoid walking), festivals add a lot
        level = avg * 24 * (1 + 0.0004 * t) * np.where(cal.dow >= 5, 1.1, 1.0) * (1 + 0.3 * cal.rain) * (1 + 0.35 * cal.festival) * (1 + 0.004 * (cal.temp - 25))
        for i, d in enumerate(dates):
            share = hour_profile(kind, d.dayofweek >= 5)
            parts.append(pd.DataFrame({"zone": z, "date": d, "hour": np.arange(24), "rides": rng.poisson(level[i] * share)}))
    rides = pd.concat(parts, ignore_index=True)
    # typical rides for a zone and hour of day: demand above typical creates surge pricing
    rides["typical"] = rides.groupby(["zone", "hour"]).rides.transform("mean")
    # individual trips: more trips are sampled where and when there are more rides
    idx = rng.choice(len(rides), n_trips, p=rides.rides / rides.rides.sum())
    tr = rides.iloc[idx].reset_index(drop=True).merge(cal[["date", "rain", "festival", "dow"]], on="date")
    n = len(tr); veh = rng.choice(list(VEHICLES), n, p=[.4, .35, .25]); tr["vehicle"] = veh
    mult = pd.Series(veh).map({"Bike taxi": 0.85, "Auto": 1.0, "Cab": 1.25}).values
    tr["distance_km"] = np.round(np.clip(rng.gamma(2.2, 1.6, n) * mult + 0.8, 0.8, 30), 1)
    traffic = 1 + 0.35 * np.isin(tr.hour, [8, 9, 18, 19, 20])
    tr["duration_min"] = np.round(tr.distance_km * 3.2 * traffic * (1 + 0.2 * tr.rain) * rng.lognormal(0, 0.12, n) + 2, 1)
    ratio = (tr.rides + 10) / (tr.typical + 10)          # smoothed: at night a few extra rides must not look like a demand spike
    tr["surge"] = np.round(np.clip(1 + 0.8 * np.maximum(0, ratio - 1.1) + 0.2 * tr.rain, 1, 2.5), 1)
    base, km, mn, mf = (pd.Series(veh).map({v: p[i] for v, p in VEHICLES.items()}).values for i in range(4))
    fare = (base + km * tr.distance_km + mn * tr.duration_min) * tr.surge * rng.lognormal(0, 0.05, n)
    tr["fare"] = np.round(np.maximum(fare, mf), 0)
    return cal, rides.drop(columns="typical"), tr[["zone", "date", "hour", "vehicle", "distance_km", "duration_min", "rain", "festival", "dow", "surge", "fare"]]

if __name__ == "__main__":
    cal, rides, trips = generate()
    cal.to_csv(DATA / "calendar.csv", index=False); rides.to_csv(DATA / "hourly_rides.csv", index=False); trips.to_csv(DATA / "trips.csv", index=False)
    print(rides.shape, trips.shape); print("rides per hour by zone:", rides.groupby("zone").rides.mean().round(0).to_dict())
    print("surge share >1:", round((trips.surge > 1).mean(), 3), "mean fare:", round(trips.fare.mean()))
