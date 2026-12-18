"""Metrics, uncertainty estimates, and computational measurements."""
from __future__ import annotations

import io
import pickle
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from . import config


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": r2_score(y_true, y_pred), "n": int(len(y_true))}


# Bootstrap whole days, because errors within a day are correlated
def block_bootstrap_mae(y_true: pd.Series, preds: dict, ref: str, n_boot: int = 1000,
                        seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    day = y_true.index.normalize()
    abs_err = pd.DataFrame({k: (y_true - v).abs() for k, v in preds.items()})
    daily_sum = abs_err.groupby(day).sum()
    daily_n = abs_err.groupby(day).size()
    days = np.arange(len(daily_n))
    rows = []
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(days, size=len(days), replace=True)
        boots.append(daily_sum.iloc[pick].sum() / daily_n.iloc[pick].sum())
    boots = pd.DataFrame(boots)
    for k in preds:
        diff = boots[ref] - boots[k]
        rows.append({"model": k,
                     "MAE_lo": boots[k].quantile(0.025), "MAE_hi": boots[k].quantile(0.975),
                     "improvement_vs_ref_lo": diff.quantile(0.025),
                     "improvement_vs_ref_hi": diff.quantile(0.975)})
    return pd.DataFrame(rows).set_index("model")


def serialized_size_bytes(obj) -> int:
    buf = io.BytesIO()
    joblib.dump(obj, buf, protocol=pickle.HIGHEST_PROTOCOL)
    return buf.getbuffer().nbytes


def complexity(pipe) -> str:
    m = pipe.named_steps["model"]
    name = type(m).__name__
    if name == "LinearRegression":
        return f"{m.coef_.size + 1} parameters (coef + intercept)"
    if name == "RandomForestRegressor":
        nodes = sum(e.tree_.node_count for e in m.estimators_)
        depth = max(e.tree_.max_depth for e in m.estimators_)
        return f"{len(m.estimators_)} trees, {nodes:,} nodes, max depth {depth}"
    if name == "HistGradientBoostingRegressor":
        nodes = sum(len(p[0].nodes) for p in m._predictors)
        return f"{m.n_iter_} trees, {nodes:,} nodes"
    if name == "TransformedTargetRegressor":
        s = m.regressor_
        nsv, d = s.support_vectors_.shape
        return f"{nsv:,} support vectors x {d} dims (+{nsv:,} dual coefs)"
    return "n/a"


def complexity_count(pipe) -> int:
    m = pipe.named_steps["model"]
    name = type(m).__name__
    if name == "LinearRegression":
        return int(m.coef_.size + 1)
    if name == "RandomForestRegressor":
        return int(sum(e.tree_.node_count for e in m.estimators_))
    if name == "HistGradientBoostingRegressor":
        return int(sum(len(p[0].nodes) for p in m._predictors))
    if name == "TransformedTargetRegressor":
        s = m.regressor_
        return int(s.support_vectors_.size + s.dual_coef_.size + 1)
    return 0


# Single-threaded inference timing: batch (median of repeats) and single-row latency
def timing(pipe, X: pd.DataFrame) -> dict:
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    if hasattr(model, "n_jobs"):
        model.set_params(n_jobs=1)
    out = {}
    with threadpool_limits(limits=1):
        pipe.predict(X.iloc[:100])
        t_batch, t_prep, t_model = [], [], []
        for _ in range(config.N_TIMING_REPEATS):
            t0 = time.perf_counter(); pipe.predict(X); t_batch.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); Z = prep.transform(X); t_prep.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); model.predict(Z); t_model.append(time.perf_counter() - t0)
        rng = np.random.default_rng(config.RANDOM_STATE)
        rows = rng.integers(0, len(X), config.N_SINGLE_ROW_CALLS)
        lat = []
        for i in rows:
            xi = X.iloc[[i]]
            t0 = time.perf_counter(); pipe.predict(xi); lat.append(time.perf_counter() - t0)
    out["batch_s"] = float(np.median(t_batch))
    out["batch_prep_s"] = float(np.median(t_prep))
    out["batch_model_s"] = float(np.median(t_model))
    out["per_obs_us"] = out["batch_s"] / len(X) * 1e6
    out["single_row_ms_median"] = float(np.median(lat) * 1e3)
    out["single_row_ms_p95"] = float(np.percentile(lat, 95) * 1e3)
    return out
