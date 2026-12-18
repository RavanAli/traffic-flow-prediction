"""Feature engineering for H-hour-ahead forecasting."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

CALENDAR = ["hour", "day_of_week", "month", "day", "is_weekend", "is_holiday", "is_peak",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
            "hour_daytype"]
WEATHER_NUM = ["temp_origin", "rain_origin", "snow_origin", "clouds_origin"]
WEATHER_CAT = ["weather_origin"]
_RAW_WEATHER = {"temp_origin": "temp", "rain_origin": "rain_1h", "snow_origin": "snow_1h",
                "clouds_origin": "clouds_all", "weather_origin": "weather_main"}


def recent_lag_names(h: int) -> list[str]:
    return [f"lag_{h}", f"lag_{h + 1}", f"lag_{h + 2}"] + [f"roll_mean_{w}" for w in config.ROLL_WINDOWS]


def seasonal_lag_names(h: int) -> list[str]:
    return [f"lag_{k}" for k in config.SEASONAL_LAGS if k >= h and k not in (h, h + 1, h + 2)] + ["lag_week_mean4"]


def feature_sets(h: int) -> dict[str, list[str]]:
    rec, sea = recent_lag_names(h), seasonal_lag_names(h)
    return {
        "calendar": CALENDAR,
        "calendar+weather": CALENDAR + WEATHER_NUM + WEATHER_CAT,
        "calendar+seasonal lags": CALENDAR + sea,
        "calendar+all lags": CALENDAR + sea + rec,
        "full": CALENDAR + sea + rec + WEATHER_NUM + WEATHER_CAT,
    }


def feature_groups(h: int) -> dict[str, list[str]]:
    return {"recent traffic (\u2264 origin)": recent_lag_names(h),
            "seasonal traffic (same hour, past days/weeks)": seasonal_lag_names(h),
            "calendar": CALENDAR, "weather at origin": WEATHER_NUM + WEATHER_CAT}


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index
    out = pd.DataFrame(index=idx)
    out["hour"] = idx.hour
    out["day_of_week"] = idx.day_of_week
    out["month"] = idx.month
    out["day"] = idx.day
    out["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    out["is_holiday"] = (df["holiday"] != "None").astype(int).to_numpy()
    workday = (out["is_weekend"] == 0) & (out["is_holiday"] == 0)
    peak_hour = out["hour"].isin(list(config.AM_PEAK) + list(config.PM_PEAK))
    out["is_peak"] = (workday & peak_hour).astype(int)
    for col, period, short in [("hour", 24, "hour"), ("day_of_week", 7, "dow"), ("month", 12, "month")]:
        out[f"{short}_sin"] = np.sin(2 * np.pi * out[col] / period)
        out[f"{short}_cos"] = np.cos(2 * np.pi * out[col] / period)
    out["hour_daytype"] = out["hour"].astype(str) + "_" + np.where(workday, "work", "off")
    return out


def _grid(s: pd.Series) -> pd.Series:
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))


# Rows are indexed by target hour tau; origin t = tau - h. History uses only data at or before t.
def add_history(clean: pd.DataFrame, h: int) -> pd.DataFrame:
    y = _grid(clean[config.TARGET]).astype(float)
    out = pd.DataFrame(index=y.index)
    for name in recent_lag_names(h) + seasonal_lag_names(h):
        if name.startswith("lag_") and name != "lag_week_mean4":
            k = int(name.split("_")[1])
            assert k >= h, "lag shorter than the horizon would leak the future"
            out[name] = y.shift(k)
    # Same hour over the previous four weeks
    out["lag_week_mean4"] = pd.concat([y.shift(168 * w) for w in range(1, 5)], axis=1).mean(axis=1)
    # Rolling means over the w hours ending at the origin
    origin = y.shift(h)
    for w in config.ROLL_WINDOWS:
        out[f"roll_mean_{w}"] = origin.rolling(w, min_periods=max(1, w // 2)).mean()
    # Weather observed at the origin, not at the target hour
    for new, raw in _RAW_WEATHER.items():
        out[new] = _grid(clean[raw]).shift(h)
    return out.reindex(clean.index)


def build_feature_frame(clean: pd.DataFrame, h: int = config.HORIZON) -> pd.DataFrame:
    X = pd.concat([add_calendar(clean), add_history(clean, h)], axis=1)
    X[config.TARGET] = clean[config.TARGET]
    return X


def chronological_split(df: pd.DataFrame):
    n = len(df)
    n_tr = int(round(config.TRAIN_FRAC * n))
    n_va = int(round(config.VAL_FRAC * n))
    return df.iloc[:n_tr], df.iloc[n_tr:n_tr + n_va], df.iloc[n_tr + n_va:]
