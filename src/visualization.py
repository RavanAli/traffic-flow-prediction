"""Plotting helpers (matplotlib). All figures are written to outputs/figures/."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from . import config

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY, DARKGREY, INK, INK2 = "#9c9c9c", "#666666", "#191919", "#666666"
MODEL_COLORS = {"Linear Regression": VIOLET, "Random Forest": AQUA,
                "HistGradientBoosting": BLUE, "SVR (RBF)": ORANGE,
                "Baseline: same hour last week": GREY,
                "Baseline: seasonal profile": DARKGREY,
                "Baseline: persistence": YELLOW,
                "Baseline: last week + deviation": MAGENTA}
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelcolor": INK2, "axes.edgecolor": "#cccccc", "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.6,
})
thousands = mtick.FuncFormatter(lambda v, _: f"{v:,.0f}")


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# EDA
def eda_figures(clean: pd.DataFrame, splits: dict) -> dict:
    y = clean[config.TARGET]
    paths = {}

    fig, ax = plt.subplots(figsize=(10, 3.2))
    daily = y.resample("D").mean()
    ax.plot(daily.index, daily.values, color=BLUE, lw=0.8)
    for label, (start, _end) in splits.items():
        if label != "train":
            ax.axvline(start, color=INK2, ls="--", lw=1)
            ax.text(start, ax.get_ylim()[1] * 0.98, f" {label} \u2192", va="top", fontsize=9, color=INK2)
    ax.set(title="Daily mean traffic volume, Oct 2012 - Sep 2018 (gaps = missing data)",
           ylabel="Vehicles per hour (daily mean)")
    ax.yaxis.set_major_formatter(thousands)
    paths["volume_over_time"] = _save(fig, "eda_volume_over_time")

    workday = (clean.index.day_of_week < 5) & (clean["holiday"] == "None")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for mask, lab, col in [(workday, "Workday", BLUE), (~workday, "Weekend / holiday", ORANGE)]:
        prof = y[mask].groupby(clean.index.hour[mask]).agg(["mean", "std"])
        ax.plot(prof.index, prof["mean"], color=col, marker="o", ms=3, label=lab)
        ax.fill_between(prof.index, prof["mean"] - prof["std"], prof["mean"] + prof["std"],
                        color=col, alpha=0.12, lw=0)
    ax.set(title="Average volume by hour of day (\u00b11 SD)", xlabel="Hour of day",
           ylabel="Vehicles per hour", xticks=range(0, 24, 3))
    ax.yaxis.set_major_formatter(thousands); ax.legend(loc="upper left")
    paths["by_hour"] = _save(fig, "eda_by_hour")

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    dow = y.groupby(clean.index.day_of_week).mean()
    ax.bar([DOW[i] for i in dow.index], dow.values, color=BLUE, width=0.7)
    ax.set(title="Average volume by day of week", ylabel="Vehicles per hour")
    ax.yaxis.set_major_formatter(thousands)
    paths["by_dow"] = _save(fig, "eda_by_dow")

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    mon = y.groupby(clean.index.month).mean()
    ax.bar([MONTHS[i - 1] for i in mon.index], mon.values, color=BLUE, width=0.7)
    ax.set(title="Average volume by month", ylabel="Vehicles per hour",
           ylim=(0, mon.max() * 1.1))
    ax.yaxis.set_major_formatter(thousands)
    ax.tick_params(axis="x", labelsize=8)
    paths["by_month"] = _save(fig, "eda_by_month")

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.hist(y, bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
    ax.axvline(y.median(), color=INK, ls="--", lw=1)
    ax.text(y.median(), ax.get_ylim()[1] * 0.95, f"  median {y.median():,.0f}", fontsize=9)
    ax.set(title="Distribution of hourly traffic volume", xlabel="Vehicles per hour",
           ylabel="Number of hours")
    ax.xaxis.set_major_formatter(thousands)
    paths["distribution"] = _save(fig, "eda_distribution")

    day_mask = workday & (clean.index.hour >= 7) & (clean.index.hour <= 18)
    w = clean[day_mask].groupby("weather_main")[config.TARGET].agg(["mean", "count"])
    w = w[w["count"] >= 30].sort_values("mean")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.barh(w.index, w["mean"], color=BLUE, height=0.65)
    for i, (m, c) in enumerate(zip(w["mean"], w["count"])):
        ax.text(m, i, f" n={c:,}", va="center", fontsize=8, color=INK2)
    ax.set(title="Mean volume by weather\n(workdays 07:00-18:59, categories with n \u2265 30)",
           xlabel="Vehicles per hour", xlim=(0, w["mean"].max() * 1.25))
    ax.xaxis.set_major_formatter(thousands)
    paths["weather"] = _save(fig, "eda_weather")

    num = clean[["temp", "rain_1h", "snow_1h", "clouds_all", config.TARGET]].copy()
    num["hour"] = clean.index.hour
    num["lag_24"] = y.reindex(clean.index - pd.Timedelta(hours=24)).to_numpy()
    num["lag_168"] = y.reindex(clean.index - pd.Timedelta(hours=168)).to_numpy()
    corr = num.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman \u03c1")
    ax.set_title("Correlation of numeric variables (Spearman)")
    paths["correlation"] = _save(fig, "eda_correlation")
    return paths, corr, w


# results
def comparison_bar(table: pd.DataFrame):
    t = table.sort_values("MAE", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0), sharey=True)
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        cols = [MODEL_COLORS.get(m, BLUE) for m in t.index]
        ax.barh(t.index, t[metric], color=cols, height=0.65)
        for i, v in enumerate(t[metric]):
            ax.text(v, i, f" {v:,.0f}", va="center", fontsize=9, color=INK)
        ax.set(title=f"Test {metric} (lower is better)", xlabel="Vehicles per hour",
               xlim=(0, t[metric].max() * 1.18))
    axes[0].invert_yaxis()
    fig.tight_layout()
    return _save(fig, "results_model_comparison")


def actual_vs_predicted(test_pred: pd.DataFrame, best: str, baseline: str, start: str,
                        days: int = 7, horizon: int = 1):
    sl = test_pred.loc[start:pd.Timestamp(start) + pd.Timedelta(days=days)]
    sl = sl.asfreq("h")
    fig, ax = plt.subplots(figsize=(10, 3.0))
    ax.plot(sl.index, sl["actual"], color=INK, lw=1.6, label="Actual")
    ax.plot(sl.index, sl[best], color=BLUE, lw=1.3, label=f"{best} ({horizon} h ahead)")
    ax.plot(sl.index, sl[baseline], color=MODEL_COLORS.get(baseline, GREY), lw=1.1, ls="--",
            label=baseline.replace("Baseline: ", "") + " (baseline)")
    ax.set(title=f"Actual vs. predicted hourly volume, {days} days of the test period",
           ylabel="Vehicles per hour")
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return _save(fig, "results_actual_vs_predicted")


def scatter_actual_pred(test_pred: pd.DataFrame, best: str):
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.scatter(test_pred["actual"], test_pred[best], s=3, alpha=0.25, color=BLUE, lw=0)
    lim = [0, max(test_pred["actual"].max(), test_pred[best].max()) * 1.03]
    ax.plot(lim, lim, color=INK, lw=1, ls="--")
    ax.set(xlim=lim, ylim=lim, xlabel="Actual (veh/h)", ylabel="Predicted (veh/h)",
           title=f"{best}: test set")
    ax.xaxis.set_major_formatter(thousands); ax.yaxis.set_major_formatter(thousands)
    return _save(fig, "results_scatter")


def residual_plots(test_pred: pd.DataFrame, best: str, baseline: str):
    res = test_pred["actual"] - test_pred[best]
    base = test_pred["actual"] - test_pred[baseline]
    blab = baseline.replace("Baseline: ", "")
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    bins = np.linspace(-3000, 3000, 81)
    ax.hist(base.dropna().clip(-3000, 3000), bins=bins, color=GREY, alpha=0.6, label=blab)
    ax.hist(res.clip(-3000, 3000), bins=bins, color=BLUE, alpha=0.75, label=best)
    ax.set(title="Test residuals (actual - predicted)", xlabel="Residual (veh/h), clipped to \u00b13,000",
           ylabel="Number of hours")
    ax.legend(loc="upper left")
    p1 = _save(fig, "results_residual_hist")

    fig, ax = plt.subplots(figsize=(10, 3.0))
    daily = res.abs().resample("D").mean()
    daily_b = base.abs().resample("D").mean()
    ax.plot(daily_b.index, daily_b.values, color=GREY, lw=1, label=blab)
    ax.plot(daily.index, daily.values, color=BLUE, lw=1.3, label=best)
    top = daily.nlargest(4)
    for d, v in top.items():
        ax.annotate(d.strftime("%b %d"), (d, v), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8, color=INK2)
    ax.set(title="Daily mean absolute error over the test period", ylabel="MAE (veh/h)")
    ax.yaxis.set_major_formatter(thousands)
    ax.legend(loc="upper right")
    p2 = _save(fig, "results_residuals_over_time")
    return p1, p2


def error_by_hour(test_pred: pd.DataFrame, models: list[str]):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    hours = test_pred.index.hour
    for m in models:
        mae = (test_pred["actual"] - test_pred[m]).abs().groupby(hours).mean()
        ls = "--" if m.startswith("Baseline") else "-"
        ax.plot(mae.index, mae.values, color=MODEL_COLORS.get(m, BLUE), ls=ls, label=m,
                marker="o", ms=2.5)
    ax.set(title="Test MAE by hour of day", xlabel="Hour of day", ylabel="MAE (veh/h)",
           xticks=range(0, 24, 3))
    ax.legend(fontsize=8)
    return _save(fig, "results_error_by_hour")


def feature_importance(imp: pd.DataFrame, model: str):
    t = imp.sort_values("mean").tail(15)
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.barh(t.index, t["mean"], xerr=t["std"], color=MODEL_COLORS.get(model, BLUE),
            height=0.65, error_kw={"lw": 0.8, "ecolor": INK2})
    ax.set(title=f"Permutation importance - {model}\n(increase in test MAE when shuffled)",
           xlabel="\u0394 MAE (veh/h)")
    return _save(fig, f"results_feature_importance_{model.split()[0].lower()}")


def svr_scaling(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    axes[0].plot(df["n_train"], df["fit_s"], color=ORANGE, marker="o")
    axes[0].set(title="SVR fit time", xlabel="Training rows",
                ylabel="Fit time (s, single thread)")
    axes[1].plot(df["n_train"], df["val_MAE"], color=ORANGE, marker="o")
    axes[1].set(title="SVR validation MAE", xlabel="Training rows",
                ylabel="Validation MAE (veh/h)")
    for ax in axes:
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    fig.tight_layout()
    return _save(fig, "results_svr_scaling")


def accuracy_vs_cost(table: pd.DataFrame):
    t = table.dropna(subset=["train_s"])
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for m, r in t.iterrows():
        ax.scatter(r["per_obs_us"], r["MAE"], s=60, color=MODEL_COLORS.get(m, BLUE),
                   edgecolor="white", linewidth=1.5, zorder=3)
        off = {"HistGradientBoosting": (8, -16), "Random Forest": (8, 2)}.get(m, (8, -4))
        ax.annotate(f"{m}\n{r['size_MB']:,.2f} MB, fit {r['train_s']:.1f} s",
                    (r["per_obs_us"], r["MAE"]), textcoords="offset points",
                    xytext=off, fontsize=8.5)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set(title="Accuracy vs. inference cost (test set)",
           xlabel="Batch inference time per observation (\u00b5s, log scale)",
           ylabel="Test MAE (veh/h)", xlim=(1, 5000))
    ax.margins(y=0.2)
    return _save(fig, "results_accuracy_vs_latency")


def segment_errors(seg: pd.DataFrame, best: str, baselines: list[str]):
    t = seg.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 0.36 * len(t) + 1.0))
    names = [best] + baselines
    hgt = 0.8 / len(names)
    ypos = np.arange(len(t))
    for i, m in enumerate(names):
        ax.barh(ypos + (len(names) - 1 - i) * hgt - 0.4 + hgt / 2, t[m], height=hgt * 0.92,
                color=MODEL_COLORS.get(m, BLUE), label=m.replace("Baseline: ", "") +
                (" (baseline)" if m.startswith("Baseline") else ""))
    ax.set_yticks(ypos, [f"{i}  (n={int(n):,})" for i, n in zip(t.index, t["n_hours"])], fontsize=9)
    ax.set(xlabel="Test MAE (veh/h)", title="Test MAE by traffic condition")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    return _save(fig, "results_error_by_condition")


def horizon_plot(hz: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for m in hz.columns:
        ls = "--" if m.startswith("Baseline") else "-"
        ax.plot(hz.index, hz[m], marker="o", ls=ls, color=MODEL_COLORS.get(m, BLUE),
                label=m.replace("Baseline: ", "") + (" (baseline)" if m.startswith("Baseline") else ""))
    ax.set_xscale("log")
    ax.set_xticks(hz.index, [f"{h} h" for h in hz.index])
    ax.minorticks_off()
    top = 1.15 * hz.drop(columns=[c for c in hz.columns if "persistence" in c]).max().max()
    for c in hz.columns:
        for h, v in hz[c].items():
            if v > top:
                ax.annotate(f"{v:,.0f} \u2191", (h, top), textcoords="offset points", xytext=(0, -10),
                            ha="center", fontsize=7.5, color=MODEL_COLORS.get(c, INK2))
    ax.set(title="Test MAE vs. forecast horizon", xlabel="Forecast horizon", ylabel="MAE (veh/h)",
           ylim=(0, top))
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    return _save(fig, "results_horizon")


def monthly_stability(mon: pd.DataFrame, cols: list[str]):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for m in cols:
        ls = "--" if m.startswith("Baseline") else "-"
        ax.plot(range(len(mon.index)), mon[m], marker="o", ls=ls, color=MODEL_COLORS.get(m, BLUE),
                label=m.replace("Baseline: ", "") + (" (baseline)" if m.startswith("Baseline") else ""))
    ax.set(title="Test MAE by calendar month (2018)", ylabel="MAE (veh/h)", ylim=(0, None))
    ax.set_xticks(range(len(mon.index)), [m.split()[0] for m in mon.index])
    ax.tick_params(axis="x", labelsize=8.5)
    ax.legend(fontsize=7.5)
    return _save(fig, "results_monthly_stability")


def grouped_importance(gi: pd.DataFrame, model: str):
    t = gi.sort_values("mean")
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.barh(t.index, t["mean"], xerr=t["std"], color=MODEL_COLORS.get(model, BLUE), height=0.6,
            error_kw={"lw": 0.8, "ecolor": INK2})
    for i, v in enumerate(t["mean"]):
        ax.text(v, i, f"  +{v:,.0f}", va="center", fontsize=8.5)
    ax.set(title=f"Grouped permutation importance - {model}", xlabel="\u0394 test MAE when group is shuffled (veh/h)",
           xlim=(0, t["mean"].max() * 1.25))
    return _save(fig, "results_grouped_importance")
