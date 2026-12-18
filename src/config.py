"""Central configuration: paths, constants and experiment settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
RAW_CSV = DATA_DIR / "Metro_Interstate_Traffic_Volume.csv"
DATA_URL = "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"
RAW_CSV_SHA256 = "749c90d720360a4215bb15345526073c079ba4cc95e3fa558796d083f85fce9e"

OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
RES_DIR = OUT_DIR / "results"
MODEL_DIR = OUT_DIR / "models"

RANDOM_STATE = 42
TARGET = "traffic_volume"

# Chronological split: 70 % train, 15 % validation, 15 % test
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15

# Forecast setup: predict t + HORIZON hours from data available at t
HORIZON = 1
ROBUSTNESS_HORIZONS = (1, 3, 24)
ROLL_WINDOWS = (3, 6, 12, 24)
SEASONAL_LAGS = (24, 168, 336)
BASELINE_LAG = 168

AM_PEAK = range(6, 10)
PM_PEAK = range(15, 19)

SVR_SCALING_SIZES = (2500, 5000, 10000, 20000)
SVR_MAX_TRAIN = None

N_TIMING_REPEATS = 7
N_SINGLE_ROW_CALLS = 200
