#!/usr/bin/env python
"""Run the complete experiment end to end."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn

from src import baseline, config, data_loader, evaluate, features, train, visualization as viz
from src.baseline import ALL_BASELINES, DEVIATION, LOOKUP_BASELINES, PERSIST, PROFILE, WEEK

H = config.HORIZON
BASELINES = ALL_BASELINES


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dump_json(obj, name):
    (config.RES_DIR / name).write_text(json.dumps(obj, indent=2, default=str))


def environment() -> dict:
    cpu = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    try:
        mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError):
        mem_gb = None
    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__, "os": platform.platform(),
            "cpu": cpu, "logical_cpus": os.cpu_count(), "ram_gb": mem_gb}


def permutation_importance(pipe, X, y, groups: dict, n_repeats=5, seed=config.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    base = evaluate.metrics(y, pipe.predict(X))["MAE"]
    out = {}
    for name, cols in groups.items():
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].to_numpy()[perm]
            deltas.append(evaluate.metrics(y, pipe.predict(Xp))["MAE"] - base)
        out[name] = {"mean": float(np.mean(deltas)), "std": float(np.std(deltas))}
    return pd.DataFrame(out).T


def used_columns(pipe):
    return [c for name, _t, cols in pipe.named_steps["prep"].transformers_ if name != "remainder"
            for c in cols]


def dataset_profile(clean: pd.DataFrame, raw_info: dict) -> dict:
    y = clean[config.TARGET]
    gaps = clean.index.to_series().diff()
    big = gaps[gaps > pd.Timedelta(hours=24)].sort_values(ascending=False)
    wd = (clean.index.day_of_week < 5) & (clean["holiday"] == "None")
    am = wd & (clean.index.hour == 7)
    yr = clean.groupby(clean.index.year)[config.TARGET].agg(["count", "mean", "median"])
    yr["share_of_year_hours_present"] = yr["count"] / [
        (pd.Timestamp(f"{t+1}-01-01") - pd.Timestamp(f"{t}-01-01")) / pd.Timedelta(hours=1) for t in yr.index]
    return {
        "source": "UCI ML Repository #492 (Hogue 2019), doi:10.24432/C5X60B",
        "location": "single sensor: MN DoT ATR station 301, Interstate 94 westbound, roughly midway "
                    "between Minneapolis and St Paul, MN (per UCI dataset description)",
        "n_locations": 1, "direction": "westbound only", "frequency": "hourly (local CST time stamps)",
        "date_min": str(clean.index.min()), "date_max": str(clean.index.max()),
        "hours_present": len(clean), "hours_in_span": raw_info["expected_hours"],
        "share_hours_present": len(clean) / raw_info["expected_hours"],
        "gaps_over_24h": {str(k - v): f"{v / pd.Timedelta(hours=1):.0f} h" for k, v in big.items()},
        "previous_hour_present_share": float(np.mean(clean.index.isin(clean.index + pd.Timedelta(hours=1)))),
        "yearly": yr.round(3).to_dict(orient="index"),
        "workday_0700_mean_by_year": y[am].groupby(clean.index[am].year).mean().round(0).to_dict(),
        "hours_below_100_vph": int((y < 100).sum()),
        "hours_below_100_vph_by_hour": y[y < 100].groupby(clean.index[y < 100].hour).size().to_dict(),
    }


def segments(df_feat: pd.DataFrame, y: pd.Series, clean_te: pd.DataFrame, q_lo: float, q_hi: float) -> dict:
    h = y.index.hour
    hol = (df_feat["is_holiday"] == 1).to_numpy()
    wk = (df_feat["is_weekend"] == 1).to_numpy()
    workday = ~wk & ~hol
    w = clean_te["weather_main"].to_numpy()
    yv = y.to_numpy()
    seg = {
        "Workday AM peak (06-09)": workday & np.isin(h, list(config.AM_PEAK)),
        "Workday PM peak (15-18)": workday & np.isin(h, list(config.PM_PEAK)),
        "Workday other daytime (10-14, 19-21)": workday & np.isin(h, [10, 11, 12, 13, 14, 19, 20, 21]),
        "Night (22-05)": (h >= 22) | (h < 6),
        "All workday hours": workday,
        "All weekend hours": wk & ~hol,
        "Holidays": hol,
        f"High traffic (\u2265 {q_hi:,.0f}, train Q3)": yv >= q_hi,
        f"Low traffic (\u2264 {q_lo:,.0f}, train Q1)": yv <= q_lo,
    }
    for cat in ["Clear", "Clouds", "Rain", "Mist", "Snow"]:
        seg[f"Weather at target: {cat}"] = w == cat
    return seg


def main(reuse_tuning: bool):
    for d in (config.FIG_DIR, config.RES_DIR, config.MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    env = environment()
    log(f"Environment: {env}")

    # data
    clean, clean_info = data_loader.load_clean()
    y_all = clean[config.TARGET]
    clean_info["target_stats"] = y_all.describe().round(2).to_dict()
    clean_info["holiday_rows_after_propagation"] = int((clean["holiday"] != "None").sum())
    clean_info["weather_main_counts"] = clean["weather_main"].value_counts().to_dict()
    log(f"Clean data: {clean_info['clean_rows']} hourly rows")

    F = features.build_feature_frame(clean, H)
    tr, va, te = features.chronological_split(F)
    splits = {"train": (tr.index[0], tr.index[-1]), "validation": (va.index[0], va.index[-1]),
              "test": (te.index[0], te.index[-1])}
    clean_info["splits"] = {k: {"start": str(a), "end": str(b), "rows": len(x)}
                            for (k, (a, b)), x in zip(splits.items(), [tr, va, te])}
    feats = features.feature_sets(H)["full"]
    lagcols = [c for c in feats if c.startswith(("lag_", "roll_"))]
    clean_info["lag_missing_fraction"] = F[lagcols].isna().mean().round(4).to_dict()
    assert tr.index.max() < va.index.min() and va.index.max() < te.index.min(), "split overlap"

    log("Dataset profile + EDA figures")
    profile_info = dataset_profile(clean, clean_info)
    _, corr, weather_tbl = viz.eda_figures(clean, splits)
    corr.round(3).to_csv(config.RES_DIR / "eda_correlation_spearman.csv")
    weather_tbl.round(1).to_csv(config.RES_DIR / "eda_weather_daytime_workday.csv")
    workday = (clean.index.day_of_week < 5) & (clean["holiday"] == "None")
    eda = {
        "mean_by_hour_workday": y_all[workday].groupby(clean.index.hour[workday]).mean().round(0).to_dict(),
        "mean_by_hour_offday": y_all[~workday].groupby(clean.index.hour[~workday]).mean().round(0).to_dict(),
        "mean_by_dow": y_all.groupby(clean.index.day_of_week).mean().round(0).to_dict(),
        "mean_by_month": y_all.groupby(clean.index.month).mean().round(0).to_dict(),
        "mean_workday": float(y_all[workday].mean()), "mean_offday": float(y_all[~workday].mean()),
        "share_snow_1h_positive": float((clean["snow_1h"] > 0).mean()),
        "mean_abs_hourly_change": float(y_all.asfreq("h").diff().abs().mean()),
    }
    dump_json({"cleaning": clean_info, "eda": eda, "dataset_profile": profile_info}, "data_summary.json")

    Xtr, ytr = tr[feats], tr[config.TARGET]
    Xva, yva = va[feats], va[config.TARGET]
    Xte, yte = te[feats], te[config.TARGET]
    Xtv, ytv = pd.concat([Xtr, Xva]), pd.concat([ytr, yva])
    specs = train.model_specs()
    names = [s.name for s in specs]

    exp_config = {
        "task": f"{H}-hour-ahead forecast of hourly traffic_volume",
        "row_index": "target time tau; origin t = tau - H",
        "inputs": "calendar(tau), holiday(tau), traffic at or before t, weather observed at t",
        "features_full": feats, "split_fractions": [config.TRAIN_FRAC, config.VAL_FRAC,
                                                    round(1 - config.TRAIN_FRAC - config.VAL_FRAC, 2)],
        "splits": clean_info["splits"], "random_state": config.RANDOM_STATE,
        "tuning": "RandomizedSearchCV, TimeSeriesSplit(n_splits=4) on train window, scoring = MAE",
        "search_spaces": {s.name: {k: (f"loguniform({v.args[0]}, {v.args[1]})" if hasattr(v, "rvs") else str(v))
                                   for k, v in s.param_distributions.items()} for s in specs},
        "final_fit": "train + validation, single evaluation on test",
        "evaluation_subset": "test hours where persistence, same-hour-last-week and last-week+deviation "
                             "are all defined",
        "strongest_baseline_rule": "lowest validation MAE among the four baselines",
        "timing": "single-threaded (threadpoolctl limit 1, n_jobs=1); tuning used 4 workers",
        "bootstrap": "1000 day-block resamples of the common test subset",
        "robustness_horizons": list(config.ROBUSTNESS_HORIZONS),
        "svr_max_train_rows": config.SVR_MAX_TRAIN,
    }
    dump_json(exp_config, "experiment_config.json")

    # tuning
    tune_path = config.RES_DIR / "tuning.json"
    if reuse_tuning and tune_path.exists():
        tuning = json.loads(tune_path.read_text())
        log("Reusing tuning results")
    else:
        tuning = {}
        for spec in specs:
            log(f"Tuning {spec.name} (TimeSeriesSplit on train only)")
            tuning[spec.name] = train.tune(spec, Xtr, ytr)
            log(f"  -> {tuning[spec.name]}")
        dump_json(tuning, "tuning.json")

    # validation
    log("Validation-set evaluation (fit on train)")
    val_pred = pd.DataFrame({"actual": yva})
    for spec in specs:
        pipe, _, _ = train.fit(spec, Xtr, ytr, tuning[spec.name]["best_params"])
        val_pred[spec.name] = pipe.predict(Xva)
    bp, _ = baseline.all_baselines(y_all, tr, ytr, va, H)
    for k, v in bp.items():
        val_pred[k] = v
    vcommon = val_pred[LOOKUP_BASELINES].notna().all(axis=1)
    val_rows = {m: evaluate.metrics(val_pred.loc[vcommon, "actual"], val_pred.loc[vcommon, m])
                for m in names + BASELINES}
    val_table = pd.DataFrame(val_rows).T
    val_table.to_csv(config.RES_DIR / "validation_metrics.csv")
    # The strongest baseline is chosen on validation data, never on the test set
    strongest = val_table.loc[BASELINES, "MAE"].idxmin()
    log(f"Strongest baseline on validation: {strongest}")

    log("Feature-set ablation (HistGradientBoosting, validation)")
    hgb_spec = next(s for s in specs if s.name == "HistGradientBoosting")
    abl = {}
    for fs_name, cols in features.feature_sets(H).items():
        pipe, _, _ = train.fit(hgb_spec, tr[cols], ytr, tuning[hgb_spec.name]["best_params"])
        p = pipe.predict(va[cols])
        abl[fs_name] = evaluate.metrics(yva[vcommon], p[vcommon.to_numpy()])
    pd.DataFrame(abl).T.to_csv(config.RES_DIR / "ablation_feature_sets_validation.csv")

    log("SVR training-size experiment (validation)")
    svr_spec = next(s for s in specs if s.name == "SVR (RBF)")
    scal = []
    for n in list(config.SVR_SCALING_SIZES) + [len(Xtr)]:
        svr_spec.max_train_rows = n
        pipe, secs, used = train.fit(svr_spec, Xtr, ytr, tuning[svr_spec.name]["best_params"])
        scal.append({"n_train": used, "fit_s": secs, "train_start": str(Xtr.index[-used]),
                     "val_MAE": evaluate.metrics(yva, pipe.predict(Xva))["MAE"]})
    svr_spec.max_train_rows = config.SVR_MAX_TRAIN
    scal = pd.DataFrame(scal)
    scal.to_csv(config.RES_DIR / "svr_scaling.csv", index=False)

    # final test eval
    log("Final refit on train+validation, single evaluation on test")
    preds = pd.DataFrame({"actual": yte})
    comp, fitted = {}, {}
    for spec in specs:
        pipe, secs, n = train.fit(spec, Xtv, ytv, tuning[spec.name]["best_params"])
        fitted[spec.name] = pipe
        preds[spec.name] = pipe.predict(Xte)
        tm = evaluate.timing(pipe, Xte)
        size = evaluate.serialized_size_bytes(pipe)
        joblib.dump(pipe, config.MODEL_DIR / f"{spec.name.split()[0].lower()}.joblib")
        comp[spec.name] = {"train_s": secs, "train_rows": n, "size_MB": size / 1e6,
                           "complexity": evaluate.complexity(pipe),
                           "complexity_count": evaluate.complexity_count(pipe),
                           "tuning_s": tuning[spec.name]["seconds"],
                           "tuning_candidates": tuning[spec.name]["n_candidates"]} | tm
        log(f"  {spec.name}: fit {secs:.1f}s, MAE(all test) "
            f"{evaluate.metrics(yte, preds[spec.name])['MAE']:.1f}")
    bp, prof = baseline.all_baselines(y_all, pd.concat([tr, va]), ytv, te, H)
    for k, v in bp.items():
        preds[k] = v
    comp[PROFILE] = {"size_MB": evaluate.serialized_size_bytes(prof) / 1e6,
                     "complexity": f"{len(prof.table_)} stored means (7 days x 24 h)",
                     "complexity_count": int(len(prof.table_))}
    comp[PERSIST] = {"size_MB": 0.0, "complexity": "0 parameters (copy last value)", "complexity_count": 0}
    comp[WEEK] = {"size_MB": 0.0, "complexity": "0 parameters (table lookup)", "complexity_count": 0}
    comp[DEVIATION] = {"size_MB": 0.0, "complexity": "0 parameters (3 look-ups)", "complexity_count": 0}
    preds.to_csv(config.RES_DIR / "test_predictions.csv")

    order = names + BASELINES
    # Compare every method on the same hours (where all look-up baselines exist)
    common = preds[LOOKUP_BASELINES].notna().all(axis=1)
    coverage = {b: float(preds[b].notna().mean()) for b in BASELINES} | {"common": float(common.mean())}
    rows_common = {m: evaluate.metrics(preds.loc[common, "actual"], preds.loc[common, m]) for m in order}
    rows_full = {m: evaluate.metrics(preds["actual"], preds[m]) for m in names + [PROFILE]}
    table = pd.DataFrame(rows_common).T.join(pd.DataFrame(comp).T)
    sb = table.loc[strongest]
    table["MAE_improvement_vs_strongest_pct"] = 100 * (sb["MAE"] - table["MAE"]) / sb["MAE"]
    table["RMSE_improvement_vs_strongest_pct"] = 100 * (sb["RMSE"] - table["RMSE"]) / sb["RMSE"]
    for b in BASELINES:
        slug = b.split(": ")[1].replace(" + ", "_plus_").replace(" ", "_")
        table[f"MAE_improvement_vs_{slug}_pct"] = \
            100 * (table.loc[b, "MAE"] - table["MAE"]) / table.loc[b, "MAE"]
    table.to_csv(config.RES_DIR / "test_metrics_common_subset.csv")
    pd.DataFrame(rows_full).T.to_csv(config.RES_DIR / "test_metrics_full_test.csv")
    best = table.loc[names, "MAE"].idxmin()

    sub_actual = preds.loc[common, "actual"]
    sub_preds = {m: preds.loc[common, m] for m in order}
    ci = evaluate.block_bootstrap_mae(sub_actual, sub_preds, ref=strongest)
    ci_best = evaluate.block_bootstrap_mae(sub_actual, sub_preds, ref=best)
    ci["diff_vs_best_lo"] = -ci_best["improvement_vs_ref_hi"]
    ci["diff_vs_best_hi"] = -ci_best["improvement_vs_ref_lo"]
    ci.to_csv(config.RES_DIR / "test_bootstrap_ci.csv")

    # error analysis
    log("Error breakdowns")
    sub = preds[common]
    q_lo, q_hi = ytr.quantile(0.25), ytr.quantile(0.75)
    masks = segments(te.loc[common], sub["actual"], clean.loc[sub.index], q_lo, q_hi)
    seg = {}
    for sname, mask in masks.items():
        mask = np.asarray(mask, bool)
        if mask.sum() == 0:
            continue
        seg[sname] = {m: evaluate.metrics(sub.loc[mask, "actual"], sub.loc[mask, m])["MAE"] for m in order}
        seg[sname] |= {"n_hours": int(mask.sum()), "mean_actual": float(sub.loc[mask, "actual"].mean())}
        seg[sname]["best_rel_MAE_pct"] = 100 * seg[sname][best] / seg[sname]["mean_actual"]
    seg = pd.DataFrame(seg).T
    seg.to_csv(config.RES_DIR / "test_mae_by_segment.csv")

    abs_err = (sub["actual"] - sub[best]).abs()
    worst_days = abs_err.resample("D").mean().nlargest(8)
    worst = pd.DataFrame({
        "daily_MAE_best": worst_days,
        "daily_MAE_strongest_baseline": (sub["actual"] - sub[strongest]).abs().resample("D").mean()
                                        .reindex(worst_days.index),
        "holiday": te["is_holiday"].resample("D").max().reindex(worst_days.index),
        "mean_actual": sub["actual"].resample("D").mean().reindex(worst_days.index),
        "snow_hours": (clean.loc[te.index, "weather_main"] == "Snow").resample("D").sum()
                      .reindex(worst_days.index)})
    worst.index = worst.index.strftime("%Y-%m-%d (%a)")
    worst.round(1).to_csv(config.RES_DIR / "test_worst_days.csv")

    # feature importance
    log("Permutation importance (test set)")
    for m in ["HistGradientBoosting", "Random Forest"]:
        pipe = fitted[m]
        if hasattr(pipe.named_steps["model"], "n_jobs"):
            pipe.named_steps["model"].set_params(n_jobs=-1)
        single = {c: [c] for c in used_columns(pipe)}
        imp = permutation_importance(pipe, Xte, yte, single, n_repeats=5 if m.startswith("Hist") else 3)
        imp.to_csv(config.RES_DIR / f"permutation_importance_{m.split()[0].lower()}.csv")
        viz.feature_importance(imp, m)
    groups = {g: [c for c in cols if c in Xte.columns] for g, cols in features.feature_groups(H).items()}
    gi = permutation_importance(fitted[best], Xte, yte, groups, n_repeats=5)
    gi.to_csv(config.RES_DIR / "grouped_permutation_importance.csv")

    # robustness: horizons
    log("Robustness: forecast horizons")
    hz_rows, hz_tab = {}, []
    lr_spec = next(s for s in specs if s.name == "Linear Regression")
    for h in config.ROBUSTNESS_HORIZONS:
        Fh = features.build_feature_frame(clean, h)
        trh, vah, teh = features.chronological_split(Fh)
        cols = features.feature_sets(h)["full"]
        tvh = pd.concat([trh, vah])
        ph = pd.DataFrame({"actual": teh[config.TARGET]})
        for spec in (hgb_spec, lr_spec):
            pipe, _, _ = train.fit(spec, tvh[cols], tvh[config.TARGET], tuning[spec.name]["best_params"])
            ph[spec.name] = pipe.predict(teh[cols])
        bph, _ = baseline.all_baselines(y_all, tvh, tvh[config.TARGET], teh, h)
        for k, v in bph.items():
            ph[k] = v
        ch = ph[LOOKUP_BASELINES].notna().all(axis=1)
        for m in ph.columns.drop("actual"):
            r = evaluate.metrics(ph.loc[ch, "actual"], ph.loc[ch, m])
            hz_tab.append({"horizon_h": h, "model": m, **r, "common_coverage": float(ch.mean())})
        hz_rows[h] = {m: evaluate.metrics(ph.loc[ch, "actual"], ph.loc[ch, m])["MAE"]
                      for m in ph.columns.drop("actual")}
    pd.DataFrame(hz_tab).to_csv(config.RES_DIR / "robustness_horizons.csv", index=False)
    hz = pd.DataFrame(hz_rows).T
    hz.index.name = "horizon_h"

    # robustness: test months
    month = sub.index.to_period("M")
    mon = pd.DataFrame({m: (sub["actual"] - sub[m]).abs().groupby(month).mean() for m in order})
    mon["n_hours"] = sub.groupby(month).size()
    mon.index = mon.index.strftime("%b %Y")
    mon.to_csv(config.RES_DIR / "robustness_monthly_mae.csv")

    # figures
    log("Result figures")
    viz.comparison_bar(table[["MAE", "RMSE"]])
    viz.actual_vs_predicted(preds, best, strongest, start="2018-03-05", days=7, horizon=H)
    viz.scatter_actual_pred(preds, best)
    viz.residual_plots(preds, best, strongest)
    viz.error_by_hour(sub, [best, "Linear Regression"] +
                      [b for b in (strongest, WEEK, PROFILE) if b != best][:2])
    viz.segment_errors(seg[[best, strongest, WEEK, "n_hours"]] if strongest != WEEK else
                       seg[[best, WEEK, PROFILE, "n_hours"]], best,
                       [strongest, WEEK] if strongest != WEEK else [WEEK, PROFILE])
    viz.grouped_importance(gi, best)
    viz.horizon_plot(hz[["HistGradientBoosting", "Linear Regression"] + BASELINES])
    hz.to_csv(config.RES_DIR / "robustness_horizons_mae_pivot.csv")
    viz.monthly_stability(mon, [best, strongest] + [b for b in (WEEK, PROFILE) if b != strongest][:1])
    viz.svr_scaling(scal)
    viz.accuracy_vs_cost(table.loc[names])

    summary = {"environment": env, "best_model": best, "strongest_baseline_validation": strongest,
               "coverage_on_test": coverage, "n_test": len(te), "n_test_common": int(common.sum()),
               "horizon_hours": H, "features_full": feats, "high_low_thresholds": [q_lo, q_hi],
               "runtime_s": time.perf_counter() - t_start}
    dump_json(summary, "run_summary.json")

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(table[["MAE", "RMSE", "R2", "train_s", "per_obs_us", "size_MB",
                     "MAE_improvement_vs_strongest_pct", "RMSE_improvement_vs_strongest_pct"]].round(2))
        print(hz.round(1))
    log(f"Done in {summary['runtime_s']:.0f}s. Best model: {best}; strongest baseline: {strongest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reuse-tuning", action="store_true",
                    help="skip the hyper-parameter search and reuse outputs/results/tuning.json")
    main(ap.parse_args().reuse_tuning)
