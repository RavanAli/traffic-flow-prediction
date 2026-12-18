"""Model-specific preprocessing pipelines (sklearn ColumnTransformer)."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .features import WEATHER_CAT, WEATHER_NUM

FLAGS = ["is_weekend", "is_holiday", "is_peak"]
CYCLIC = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
ORDINAL_CAL = ["hour", "day_of_week", "month", "day"]


def _present(cols, features):
    return [c for c in cols if c in features]


def _num_pipe(scale: bool):
    steps = [SimpleImputer(strategy="median", add_indicator=True)]
    if scale:
        steps.append(StandardScaler())
    return make_pipeline(*steps)


def make_preprocessor(kind: str, features: list[str]) -> ColumnTransformer:
    lags = [c for c in features if c.startswith(("lag_", "roll_mean_"))]
    num = _present(WEATHER_NUM, features) + lags
    cat_weather = _present(WEATHER_CAT, features)
    flags = _present(FLAGS, features)
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)

    if kind == "linear":
        cats = _present(["hour_daytype", "day_of_week", "month"], features) + cat_weather
        parts = [("cat", ohe, cats), ("num", _num_pipe(True), num), ("flags", "passthrough", flags)]
    elif kind == "kernel":
        parts = [("cyc", StandardScaler(), _present(CYCLIC, features)),
                 ("cat", ohe, cat_weather),
                 ("num", _num_pipe(True), num),
                 ("flags", "passthrough", flags)]
    elif kind == "tree":
        parts = [("ord", "passthrough", _present(ORDINAL_CAL, features) + flags),
                 ("num", "passthrough", num),
                 ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                        encoded_missing_value=-1), cat_weather)]
    else:
        raise ValueError(kind)
    parts = [p for p in parts if len(p[2])]
    ct = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct
