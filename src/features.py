"""Features known in advance. Every lag is >= 1 week (168 hours), so tomorrow is forecast with data that already exists."""
import pandas as pd

def hourly_features(df, cal):
    """df: zone, date, hour, rides (NaN for future hours)."""
    h = df.merge(cal, on="date", how="left").sort_values(["zone", "date", "hour"]).reset_index(drop=True)
    g = h.groupby("zone")["rides"]
    for k in (1, 2, 3, 4): h[f"lag_{k}w"] = g.shift(168 * k)
    h["mean_4wk_same_hour"] = h[["lag_1w", "lag_2w", "lag_3w", "lag_4w"]].mean(axis=1)
    return h

HOURLY_NUM = ["hour", "lag_1w", "lag_2w", "lag_3w", "lag_4w", "mean_4wk_same_hour", "dow", "festival", "rain", "temp", "payday"]
