"""Download, load and clean the UCI Metro Interstate Traffic Volume dataset."""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
import gzip

import numpy as np
import pandas as pd

from . import config


def download_dataset(force: bool = False) -> None:
    if config.RAW_CSV.exists() and not force:
        return
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {config.DATA_URL} ...")
    with urllib.request.urlopen(config.DATA_URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        name = next(n for n in zf.namelist() if n.startswith("Metro_Interstate"))
        raw = zf.read(name)
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    config.RAW_CSV.write_bytes(raw)
    print(f"Saved {config.RAW_CSV} ({len(raw):,} bytes)")


def sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_raw() -> pd.DataFrame:
    download_dataset()
    digest = sha256(config.RAW_CSV)
    if digest != config.RAW_CSV_SHA256:
        print(f"WARNING: CSV checksum {digest} differs from the one used in the report.")
    df = pd.read_csv(config.RAW_CSV, keep_default_na=False)
    df["date_time"] = pd.to_datetime(df["date_time"])
    return df


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    info = {"raw_rows": len(df), "raw_cols": raw.shape[1],
            "exact_duplicate_rows": int(df.duplicated().sum()),
            "duplicate_timestamps": int(df["date_time"].duplicated().sum())}

    # Holiday label is only on the 00:00 row: spread it to the whole day
    df["date"] = df["date_time"].dt.normalize()
    hol = df.loc[df["holiday"] != "None"].groupby("date")["holiday"].first()
    df["holiday"] = df["date"].map(hol).fillna("None")
    info["holiday_dates"] = int(hol.size)

    # Physically impossible readings become missing (imputed later from training data)
    info["temp_zero_kelvin"] = int((df["temp"] <= 0).sum())
    info["rain_over_100mm"] = int((df["rain_1h"] > 100).sum())
    df.loc[df["temp"] <= 0, "temp"] = np.nan
    df.loc[df["rain_1h"] > 100, "rain_1h"] = np.nan

    # One row per hour (the raw file repeats an hour once per weather label)
    agg = {"holiday": "first", "temp": "mean", "rain_1h": "mean", "snow_1h": "mean",
           "clouds_all": "mean", "weather_main": "first",
           "weather_description": "first", config.TARGET: "first"}
    out = (df.sort_values("date_time", kind="stable")
             .groupby("date_time", sort=True).agg(agg))
    out.index.name = "date_time"
    info["clean_rows"] = len(out)
    full = pd.date_range(out.index.min(), out.index.max(), freq="h")
    info["expected_hours"] = len(full)
    info["missing_hours"] = len(full) - len(out)
    gaps = out.index.to_series().diff()
    info["largest_gap_hours"] = float(gaps.max() / pd.Timedelta(hours=1))
    info["largest_gap_start"] = str(out.index[gaps.argmax() - 1])
    info["date_min"], info["date_max"] = str(out.index.min()), str(out.index.max())
    return out, info


def load_clean() -> tuple[pd.DataFrame, dict]:
    return clean(load_raw())
