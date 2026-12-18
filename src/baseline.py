"""Baseline forecasts: persistence, same hour last week, last week + deviation, seasonal profile."""
from __future__ import annotations

import pandas as pd

from . import config

PERSIST = "Baseline: persistence"
WEEK = "Baseline: same hour last week"
DEVIATION = "Baseline: last week + deviation"
PROFILE = "Baseline: seasonal profile"
LOOKUP_BASELINES = [PERSIST, WEEK, DEVIATION]
ALL_BASELINES = LOOKUP_BASELINES + [PROFILE]


def _lookup(y: pd.Series, index: pd.DatetimeIndex, hours_back: int) -> pd.Series:
    return pd.Series(y.reindex(index - pd.Timedelta(hours=hours_back)).to_numpy(dtype=float),
                     index=index)


def persistence(y: pd.Series, index: pd.DatetimeIndex, h: int = config.HORIZON) -> pd.Series:
    return _lookup(y, index, h).rename(PERSIST)


def same_hour_last_week(y: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    return _lookup(y, index, config.BASELINE_LAG).rename(WEEK)


# y(tau-168) + [y(t) - y(t-168)]: last week's value shifted by the current deviation
def last_week_plus_deviation(y: pd.Series, index: pd.DatetimeIndex, h: int = config.HORIZON) -> pd.Series:
    assert h <= 168, "deviation baseline needs y(tau-168) to be in the past"
    week = _lookup(y, index, 168)
    deviation = _lookup(y, index, h) - _lookup(y, index, h + 168)
    return (week + deviation).rename(DEVIATION)


class SeasonalProfile:
    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.table_ = y.groupby([X["day_of_week"], X["hour"]]).mean()
        self.global_ = float(y.mean())
        return self

    def predict(self, X: pd.DataFrame):
        keys = pd.MultiIndex.from_arrays([X["day_of_week"], X["hour"]])
        return self.table_.reindex(keys).fillna(self.global_).to_numpy()


def all_baselines(y_full: pd.Series, fit_X: pd.DataFrame, fit_y: pd.Series,
                  X: pd.DataFrame, h: int = config.HORIZON):
    prof = SeasonalProfile().fit(fit_X, fit_y)
    idx = X.index
    preds = {PERSIST: persistence(y_full, idx, h), WEEK: same_hour_last_week(y_full, idx),
             DEVIATION: last_week_plus_deviation(y_full, idx, h),
             PROFILE: pd.Series(prof.predict(X), index=idx, name=PROFILE)}
    return preds, prof
