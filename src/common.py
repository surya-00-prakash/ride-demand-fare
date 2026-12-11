"""Shared settings: paths, city zones, vehicle prices and daily demand shapes. SIMULATED city, no real company data."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS, REPORTS = ROOT / "data", ROOT / "models", ROOT / "reports"
for _p in (DATA, MODELS, REPORTS): _p.mkdir(exist_ok=True)      # empty folders are not stored in git

# zone: (type, average ride requests per hour)
ZONES = {"Railway Station": ("transit", 70), "Airport Road": ("transit", 45), "Main Road Market": ("market", 65),
         "Morabadi": ("residential", 40), "Kanke Road": ("residential", 45), "Lalpur Chowk": ("office", 55),
         "Hinoo": ("residential", 35), "Doranda College": ("college", 40)}
# vehicle: (base fare Rs, Rs per km, Rs per minute, minimum fare Rs)
VEHICLES = {"Bike taxi": (15, 6.5, 0.6, 25), "Auto": (25, 10.0, 0.9, 40), "Cab": (45, 14.5, 1.4, 90)}

def temperature(dates):
    doy = pd.DatetimeIndex(dates).dayofyear.values
    return np.round(25 + 7 * np.sin(2 * np.pi * (doy - 100) / 365), 1)

def hour_profile(kind, weekend):
    """Share of the day's rides in each hour (sums to 1)."""
    h = np.arange(24); g = lambda c, w: np.exp(-((h - c) / w) ** 2)
    if kind == "transit": w = 0.25 + 2.3 * g(7, 1.8) + 2.0 * g(19, 2.2) + 0.8 * g(13, 2)
    elif kind == "market": w = 0.2 + 1.8 * g(12, 2.2) + 2.6 * g(18, 2.3)
    elif kind == "office": w = 0.2 + 2.8 * g(9, 1.5) + 2.6 * g(18, 1.8) + 0.6 * g(13, 1.5)
    elif kind == "college": w = 0.2 + 2.4 * g(8.5, 1.6) + 1.8 * g(16.5, 2.0)
    else: w = 0.2 + 2.0 * g(8.5, 1.8) + 2.4 * g(20, 2.4)
    if weekend: w = w * 0.8 + 0.5 * g(17, 3.5)                  # weekends: flatter, evening leisure trips
    w[:5] *= 0.15
    return w / w.sum()
