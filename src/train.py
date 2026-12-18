"""Model definitions, time-series-aware hyper-parameter tuning, final fitting."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import pandas as pd
from scipy.stats import loguniform
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from . import config
from .preprocessing import make_preprocessor


@dataclass
class ModelSpec:
    name: str
    kind: str
    estimator: object
    param_distributions: dict = field(default_factory=dict)
    n_iter: int = 0
    max_train_rows: int | None = None


def model_specs() -> list[ModelSpec]:
    rs = config.RANDOM_STATE
    return [
        ModelSpec("Linear Regression", "linear", LinearRegression()),
        ModelSpec(
            "Random Forest", "tree",
            RandomForestRegressor(n_estimators=200, random_state=rs, n_jobs=1),
            {"model__max_depth": [12, 20, None],
             "model__min_samples_leaf": [1, 3, 10],
             "model__max_features": [0.33, 0.6, 1.0]},
            n_iter=8),
        ModelSpec(
            "HistGradientBoosting", "tree",
            HistGradientBoostingRegressor(random_state=rs, early_stopping=False),
            {"model__learning_rate": [0.03, 0.06, 0.1],
             "model__max_iter": [300, 600, 1000],
             "model__max_leaf_nodes": [15, 31, 63],
             "model__min_samples_leaf": [20, 50, 100],
             "model__l2_regularization": [0.0, 1.0, 10.0]},
            n_iter=12),
        ModelSpec(
            "SVR (RBF)", "kernel",
            TransformedTargetRegressor(regressor=SVR(kernel="rbf", cache_size=1000),
                                       transformer=StandardScaler()),
            {"model__regressor__C": loguniform(1, 100),
             "model__regressor__gamma": ["scale", 0.02, 0.05],
             "model__regressor__epsilon": [0.05, 0.1, 0.2]},
            n_iter=6, max_train_rows=config.SVR_MAX_TRAIN),
    ]


def make_pipeline(spec: ModelSpec, features: list[str], params: dict | None = None) -> Pipeline:
    from sklearn.base import clone
    pipe = Pipeline([("prep", make_preprocessor(spec.kind, features)),
                     ("model", clone(spec.estimator))])
    if params:
        pipe.set_params(**params)
    return pipe


def _limit(X, y, spec):
    if spec.max_train_rows and len(X) > spec.max_train_rows:
        return X.iloc[-spec.max_train_rows:], y.iloc[-spec.max_train_rows:]
    return X, y


# Hyper-parameter search on the training window only (expanding-window CV)
def tune(spec: ModelSpec, X: pd.DataFrame, y: pd.Series, n_jobs: int = 4) -> dict:
    Xs, ys = _limit(X, y, spec)
    if not spec.param_distributions:
        from sklearn.model_selection import cross_val_score
        t0 = time.perf_counter()
        sc = -cross_val_score(make_pipeline(spec, list(X.columns)), Xs, ys,
                              cv=TimeSeriesSplit(n_splits=4), scoring="neg_mean_absolute_error")
        return {"best_params": {}, "cv_mae": float(sc.mean()), "cv_mae_std": float(sc.std()),
                "seconds": time.perf_counter() - t0, "n_candidates": 1,
                "train_rows_used": int(len(Xs))}
    search = RandomizedSearchCV(
        make_pipeline(spec, list(X.columns)), spec.param_distributions,
        n_iter=spec.n_iter, cv=TimeSeriesSplit(n_splits=4),
        scoring="neg_mean_absolute_error", random_state=config.RANDOM_STATE,
        n_jobs=n_jobs, refit=False)
    t0 = time.perf_counter()
    search.fit(Xs, ys)
    cv = pd.DataFrame(search.cv_results_)
    best = cv.loc[cv["rank_test_score"].idxmin()]
    return {"best_params": {k: (v.item() if hasattr(v, "item") else v)
                            for k, v in best["params"].items()},
            "cv_mae": float(-best["mean_test_score"]),
            "cv_mae_std": float(best["std_test_score"]),
            "seconds": time.perf_counter() - t0,
            "n_candidates": int(len(cv)),
            "train_rows_used": int(len(Xs))}


def fit(spec: ModelSpec, X: pd.DataFrame, y: pd.Series, params: dict) -> tuple[Pipeline, float, int]:
    from threadpoolctl import threadpool_limits
    Xs, ys = _limit(X, y, spec)
    pipe = make_pipeline(spec, list(X.columns), params)
    with threadpool_limits(limits=1):
        t0 = time.perf_counter()
        pipe.fit(Xs, ys)
        secs = time.perf_counter() - t0
    return pipe, secs, len(Xs)
