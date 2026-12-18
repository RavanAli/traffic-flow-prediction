#!/usr/bin/env python
"""Leakage and alignment checks for the H-hour-ahead pipeline (H = config.HORIZON)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import baseline, config, data_loader, features, train

H = config.HORIZON
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"check": name, "passed": bool(cond), "detail": detail})
    assert cond, f"FAIL: {name} {detail}"
    print(f"PASS  {name}" + (f"  [{detail}]" if detail else ""))


def same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all((a == b) | (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, equal_nan=True)))


def main():
    clean, _ = data_loader.load_clean()
    y = clean[config.TARGET]
    F = features.build_feature_frame(clean, H)
    tr, va, te = features.chronological_split(F)
    feats = features.feature_sets(H)["full"]
    rng = np.random.default_rng(0)
    rows = F.index[rng.choice(len(F), 3000, replace=False)]

    # 1. structure of the data and the split
    check("one row per hour, sorted", clean.index.is_unique and clean.index.is_monotonic_increasing)
    check("train < validation < test (disjoint, chronological)",
          tr.index.max() < va.index.min() and va.index.max() < te.index.min())
    check("splits cover every cleaned row exactly once", len(tr) + len(va) + len(te) == len(clean))

    # 2. target definition
    check("target of row tau is traffic_volume(tau) = volume at t + H",
          same(F[config.TARGET], y.reindex(F.index)))
    check("target column is not among the model inputs", config.TARGET not in feats)

    # 3. traffic lags: exact timestamps, all at or before the origin
    lag_cols = [c for c in feats if c.startswith("lag_") and c != "lag_week_mean4"]
    for c in lag_cols:
        k = int(c.split("_")[1])
        check(f"{c} == y(tau - {k} h) = y(t - {k - H} h), k >= H",
              k >= H and same(F.loc[rows, c], y.reindex(rows - pd.Timedelta(hours=k))))
    wk = pd.concat([y.reindex(rows - pd.Timedelta(hours=168 * w)).reset_index(drop=True)
                    for w in range(1, 5)], axis=1).mean(axis=1)
    check("lag_week_mean4 == mean of y(tau - 168w), w = 1..4 (missing weeks skipped)",
          same(F.loc[rows, "lag_week_mean4"], wk))

    # 4. rolling means end at the origin and exclude the target hour
    for w in config.ROLL_WINDOWS:
        exp = []
        for tau in rows[:500]:
            t = tau - pd.Timedelta(hours=H)
            window = y.reindex(pd.date_range(t - pd.Timedelta(hours=w - 1), t, freq="h"))
            exp.append(window.mean() if window.notna().sum() >= max(1, w // 2) else np.nan)
        check(f"roll_mean_{w} == mean of y over [t-{w - 1}, t] (target hour excluded)",
              same(F.loc[rows[:500], f"roll_mean_{w}"], exp))

    # 5. weather is observed at the origin t, not at the target tau
    for new, raw in features._RAW_WEATHER.items():
        exp = clean[raw].reindex(rows - pd.Timedelta(hours=H)).to_numpy()
        got = F.loc[rows, new].to_numpy()
        ok = all((a == b) or (pd.isna(a) and pd.isna(b)) or
                 (isinstance(a, float) and np.isclose(a, b)) for a, b in zip(got, exp))
        check(f"{new} == {raw} observed at t = tau - {H} h", ok)

    # 6. perturbation test: nothing after the origin can change a feature
    T = te.index[len(te) // 2]
    mod = clean.copy()
    late = mod.index >= T
    mod.loc[late, config.TARGET] = 99999
    mod.loc[late, ["temp", "rain_1h", "snow_1h", "clouds_all"]] = -1.0
    mod.loc[late, "weather_main"] = "Perturbed"
    F_mod = features.build_feature_frame(mod, H)
    keep = F.index < T + pd.Timedelta(hours=H)
    changed = [c for c in feats if not F.loc[keep, c].equals(F_mod.loc[keep, c])]
    check("features of every forecast issued before T unchanged when all data >= T is altered",
          not changed, f"T = {T}, rows checked = {int(keep.sum()):,}, changed columns = {changed}")
    b0, _ = baseline.all_baselines(y, tr, tr[config.TARGET], F, H)
    b1, _ = baseline.all_baselines(mod[config.TARGET], tr, tr[config.TARGET], F_mod, H)
    for name in baseline.LOOKUP_BASELINES:
        check(f"{name} unchanged under the same perturbation", same(b0[name][keep], b1[name][keep]))
    after = (F.index >= T + pd.Timedelta(hours=H)) & (F.index < T + pd.Timedelta(days=3))
    check("perturbation does affect forecasts issued after T (sanity)",
          not F.loc[after, f"lag_{H}"].equals(F_mod.loc[after, f"lag_{H}"]))

    # 7. baseline formulas
    idx = te.index
    yl = lambda k: y.reindex(idx - pd.Timedelta(hours=k)).to_numpy(float)
    bt, _ = baseline.all_baselines(y, tr, tr[config.TARGET], te, H)
    check("persistence == y(t)", same(bt[baseline.PERSIST], yl(H)))
    check("same hour last week == y(tau - 168)", same(bt[baseline.WEEK], yl(168)))
    check("last week + deviation == y(tau-168) + y(t) - y(t-168)",
          same(bt[baseline.DEVIATION], yl(168) + yl(H) - yl(H + 168)))
    cov = {k: float(v.notna().mean()) for k, v in bt.items()}
    check("baseline coverage on test reported", True, ", ".join(f"{k.split(': ')[1]} {100*v:.1f}%"
                                                               for k, v in cov.items()))

    # 8. preprocessing is fitted on training rows only
    for spec in train.model_specs():
        pipe = train.make_pipeline(spec, feats).fit(tr[feats], tr[config.TARGET]) \
            if spec.name != "SVR (RBF)" else None
        if pipe is None:
            pipe = train.make_pipeline(spec, feats)
            pipe.named_steps["prep"].fit(tr[feats])
        prep = pipe.named_steps["prep"]
        for name, tf, cols in prep.transformers_:
            if name == "remainder" or tf == "passthrough":
                continue
            steps = getattr(tf, "steps", [(None, tf)])
            for _, step in steps:
                cls = type(step).__name__
                if cls == "SimpleImputer":
                    ok = np.allclose(step.statistics_, tr[cols].median().to_numpy())
                    check(f"{spec.name}/{name}: imputer medians = training medians", ok)
                elif cls == "StandardScaler" and name == "cyc":
                    ok = np.allclose(step.mean_, tr[cols].mean().to_numpy())
                    check(f"{spec.name}/{name}: scaler means = training means", ok)
                elif cls in ("OneHotEncoder", "OrdinalEncoder"):
                    seen = set().union(*[set(tr[c].dropna().astype(str)) for c in cols])
                    learned = set(str(v) for cats in step.categories_ for v in cats if pd.notna(v))
                    learned.discard("infrequent_sklearn")
                    check(f"{spec.name}/{name}: encoder categories come from training data",
                          learned <= seen)
        if "num" in prep.named_transformers_ and hasattr(prep.named_transformers_["num"], "steps"):
            num = prep.named_transformers_["num"]
            if len(num.steps) == 2:
                cols = [c for n, _, cs in prep.transformers_ if n == "num" for c in cs]
                Z = num.steps[0][1].transform(tr[cols])
                check(f"{spec.name}/num: scaler fitted on imputed TRAINING data",
                      np.allclose(num.steps[1][1].mean_, Z.mean(axis=0)))
    check("no automatic feature selection step in any pipeline", all(
        not any("select" in type(s).__name__.lower() for s in train.make_pipeline(sp, feats).named_steps.values())
        for sp in train.model_specs()))

    # 9. model selection never saw the test window
    tuning_path = config.RES_DIR / "tuning.json"
    if tuning_path.exists():
        tuning = json.loads(tuning_path.read_text())
        check("hyper-parameter search used only the training window",
              all(v.get("train_rows_used") == len(tr) for v in tuning.values()),
              f"rows used = {sorted({v.get('train_rows_used') for v in tuning.values()})}, train = {len(tr)}")
    cfg_path = config.RES_DIR / "experiment_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        check("recorded split matches the code's split",
              cfg["splits"]["test"]["start"] == str(te.index[0]) and cfg["splits"]["train"]["rows"] == len(tr))
    val_path = config.RES_DIR / "validation_metrics.csv"
    summ_path = config.RES_DIR / "run_summary.json"
    if val_path.exists() and summ_path.exists():
        val = pd.read_csv(val_path, index_col=0)
        chosen = json.loads(summ_path.read_text())["strongest_baseline_validation"]
        check("strongest baseline = lowest VALIDATION MAE among baselines",
              chosen == val.loc[baseline.ALL_BASELINES, "MAE"].idxmin(), chosen)

    out = config.RES_DIR / "leakage_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"horizon": H, "n_checks": len(RESULTS),
                               "all_passed": all(r["passed"] for r in RESULTS), "checks": RESULTS}, indent=2))
    print(f"All {len(RESULTS)} checks passed. Written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
