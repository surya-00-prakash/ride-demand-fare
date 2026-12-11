"""Train (1) hourly ride demand per zone and (2) trip fare. Run: python src/train.py
USE: demand -> how many drivers to place where and when; fare -> price estimate that includes surge."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from common import DATA, MODELS, REPORTS, VEHICLES, ZONES
from features import HOURLY_NUM, hourly_features

cal = pd.read_csv(DATA / "calendar.csv", parse_dates=["date"])
rides = pd.read_csv(DATA / "hourly_rides.csv", parse_dates=["date"])
trips = pd.read_csv(DATA / "trips.csv", parse_dates=["date"])
wape = lambda y, p: float(np.abs(y - p).sum() / max(y.sum(), 1))

TEST_DAYS = 56                                                       # last 8 weeks are never used for training
cut = cal.date.max() - pd.Timedelta(days=TEST_DAYS - 1)
zones, vehicles = sorted(ZONES), sorted(VEHICLES)
zmap, vmap = {z: i for i, z in enumerate(zones)}, {v: i for i, v in enumerate(vehicles)}
out = {}

# ---------------- 1. demand model (rides per zone and hour) ----------------
H = hourly_features(rides, cal).dropna(subset=HOURLY_NUM[1:6])
X_h = lambda h: pd.concat([h[HOURLY_NUM].reset_index(drop=True), h.zone.map(zmap).rename("zone_id").reset_index(drop=True)], axis=1)
tr_h, te_h = H[H.date < cut], H[H.date >= cut]
catm = [c == "zone_id" for c in X_h(tr_h.head(5)).columns]
m_d = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.06, categorical_features=catm, random_state=0).fit(X_h(tr_h), tr_h.rides)
p = m_d.predict(X_h(te_h)); te_h = te_h.assign(pred=p)
out["demand"] = {"test_days": TEST_DAYS, "model_WAPE": round(wape(te_h.rides, p), 4), "model_MAE": round(float(np.abs(te_h.rides - p).mean()), 2),
                 "naive_last_week_WAPE": round(wape(te_h.rides, te_h.lag_1w), 4), "avg_4_weeks_same_hour_WAPE": round(wape(te_h.rides, te_h.mean_4wk_same_hour), 4)}
dt = te_h.groupby(["zone", "date"])[["rides", "pred"]].sum(); out["demand"]["daily_total_WAPE"] = round(wape(dt.rides, dt.pred), 4)
# typical rides per zone and hour of day, from TRAINING data only: demand above typical means surge
typical = tr_h.groupby(["zone", "hour"]).rides.mean().to_dict()

# ---------------- 2. fare model ----------------
T = trips.merge(H[["zone", "date", "hour", "mean_4wk_same_hour"]], on=["zone", "date", "hour"]).dropna()
T["demand_index"] = T.mean_4wk_same_hour / pd.Series(list(zip(T.zone, T.hour))).map(typical).values   # known in advance, no leakage
FARE_COLS = ["vehicle_id", "zone_id", "hour", "dow", "rain", "festival", "distance_km", "duration_min", "demand_index"]
def X_f(t): return t.assign(vehicle_id=t.vehicle.map(vmap), zone_id=t.zone.map(zmap))[FARE_COLS]
trf, tef = T[T.date < cut], T[T.date >= cut]
catf = [c in ("vehicle_id", "zone_id") for c in FARE_COLS]
m_f = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, categorical_features=catf, random_state=0).fit(X_f(trf), np.log(trf.fare))
pf = np.exp(m_f.predict(X_f(tef)))
# baseline: a price meter (per-vehicle linear fit on distance and time, no surge, no demand)
pb = np.zeros(len(tef)); lin = {}
for v in vehicles:
    a = trf[trf.vehicle == v]; lin[v] = LinearRegression().fit(a[["distance_km", "duration_min"]], a.fare)
    mask = (tef.vehicle == v).values; pb[mask] = lin[v].predict(tef[mask][["distance_km", "duration_min"]])
mape = lambda y, p: float(np.mean(np.abs(y - p) / y))
out["fare"] = {"model_MAE_rs": round(float(np.abs(tef.fare - pf).mean()), 2), "model_MAPE": round(mape(tef.fare, pf), 4),
               "meter_baseline_MAE_rs": round(float(np.abs(tef.fare - pb).mean()), 2), "meter_baseline_MAPE": round(mape(tef.fare, pb), 4),
               "mean_fare_rs": round(float(tef.fare.mean()), 1)}
print(json.dumps(out, indent=1))
joblib.dump({"demand_model": m_d, "fare_model": m_f, "zones": zmap, "vehicles": vmap, "typical": typical, "fare_cols": FARE_COLS,
             "demand_cols": list(X_h(tr_h.head(2)).columns), "metrics": out}, MODELS / "ride_models.joblib")
with open(REPORTS / "metrics.json", "w") as f: json.dump(out, f, indent=1)

z0 = zones[-1] if "Railway Station" not in zones else "Railway Station"
q = te_h[(te_h.zone == z0) & (te_h.date == te_h.date.max())]
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].bar(q.hour - 0.2, q.rides, 0.4, label="actual"); ax[0].bar(q.hour + 0.2, q.pred, 0.4, label="forecast"); ax[0].set_title(f"{z0}: rides per hour on {te_h.date.max().date()}"); ax[0].legend()
s = tef.assign(pred=pf).sample(600, random_state=0); ax[1].scatter(s.fare, s.pred, s=6, alpha=.5); ax[1].plot([0, s.fare.max()], [0, s.fare.max()], "--", c="grey")
ax[1].set_xlabel("actual fare Rs"); ax[1].set_ylabel("predicted fare Rs"); ax[1].set_title("Fare: predicted vs actual (test trips)")
plt.tight_layout(); plt.savefig(REPORTS / "model_check.png", dpi=110)
