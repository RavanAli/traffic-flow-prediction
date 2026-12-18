#!/usr/bin/env python
"""Generate and execute notebooks/exploratory_analysis.ipynb."""
import sys
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "exploratory_analysis.ipynb"

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Traffic Flow Prediction - Exploratory Data Analysis\n"
       "ECE6210 final project. Dataset: UCI *Metro Interstate Traffic Volume* "
       "(hourly westbound I-94 volume, MN DoT ATR station 301, 2012-2018).\n\n"
       "**Forecasting task used in the project:** at hour *t* predict the volume at *t + 1 h* "
       "from traffic observed up to *t*, weather observed at *t* and the calendar. This notebook "
       "explores the data that motivates that design. Every number below is computed from the "
       "downloaded file when the notebook runs."),
    code("import sys, pathlib\n"
         "ROOT = pathlib.Path.cwd().resolve().parent if pathlib.Path.cwd().name == 'notebooks' else pathlib.Path.cwd()\n"
         "sys.path.insert(0, str(ROOT))\n"
         "import pandas as pd\n"
         "from IPython.display import Image, display\n"
         "from src import config, data_loader, features, visualization as viz\n"
         "pd.set_option('display.width', 120)"),
    md("## 1. Raw data: dimensions, types, missing values, duplicates"),
    code("raw = data_loader.load_raw()\n"
         "print('shape:', raw.shape)\n"
         "print(raw.dtypes)\n"
         "print('\\nempty cells per column:\\n', raw.isna().sum())\n"
         "print('\\n\"None\" in holiday column:', (raw.holiday == 'None').sum())\n"
         "print('fully duplicated rows:', raw.duplicated().sum())\n"
         "print('repeated timestamps:', raw.date_time.duplicated().sum())\n"
         "print('date range:', raw.date_time.min(), '->', raw.date_time.max())\n"
         "raw.describe().T"),
    md("**Observations.** There are no empty cells, but the data has three quality issues: "
       "(i) the same hour appears on several rows when several weather conditions were "
       "reported (traffic is identical on those rows), (ii) physically impossible "
       "readings (0 K temperature, a 9,831 mm hourly rainfall), and (iii) the `holiday` "
       "label is only set on the 00:00 row of each holiday."),
    code("print(raw[raw.temp <= 0][['date_time','temp']].head(3))\n"
         "print(raw[raw.rain_1h > 100][['date_time','rain_1h']])\n"
         "print('hours of day carrying a holiday label:', raw.loc[raw.holiday != 'None', 'date_time'].dt.hour.unique())\n"
         "dup = raw[raw.date_time.duplicated(keep=False)].sort_values('date_time')\n"
         "print('distinct traffic values per repeated timestamp (max):', dup.groupby('date_time').traffic_volume.nunique().max())\n"
         "dup[['date_time','weather_main','weather_description','traffic_volume']].head(6)"),
    md("## 2. Cleaning\n"
       "`data_loader.clean` keeps one row per hour, propagates the holiday label to the whole "
       "calendar day (holidays are known in advance, so this is not leakage) and turns the "
       "invalid readings into NaN, which are imputed later *inside* the model pipeline using "
       "training-set statistics only. Missing hours are not interpolated."),
    code("clean, info = data_loader.clean(raw)\n"
         "pd.Series(info)"),
    code("F = features.build_feature_frame(clean)\n"
         "tr, va, te = features.chronological_split(F)\n"
         "splits = {'train': (tr.index[0], tr.index[-1]), 'validation': (va.index[0], va.index[-1]),\n"
         "          'test': (te.index[0], te.index[-1])}\n"
         "pd.DataFrame({k: {'start': a, 'end': b, 'rows': len(x)} for (k, (a, b)), x in zip(splits.items(), [tr, va, te])}).T"),
    md("## 3. Visual exploration"),
    code("paths, corr, weather = viz.eda_figures(clean, splits)\n"
         "display(Image(paths['volume_over_time']))"),
    md("**Volume over time.** Daily means mostly lie between about 2,500 and 4,000 veh/h, with sharp "
       "one-day dips (holidays, storms). The long gap from Aug 2014 to Jun 2015 is missing "
       "data, not zero traffic. The dashed lines mark the chronological validation and test "
       "boundaries used for modelling."),
    code("y = clean[config.TARGET]\n"
         "workday = (clean.index.day_of_week < 5) & (clean.holiday == 'None')\n"
         "prof = pd.DataFrame({'workday': y[workday].groupby(clean.index.hour[workday]).mean(),\n"
         "                     'weekend/holiday': y[~workday].groupby(clean.index.hour[~workday]).mean()}).round(0)\n"
         "print('workday peak hours:', prof.workday.nlargest(2).to_dict())\n"
         "print('off-day max:', prof['weekend/holiday'].max())\n"
         "display(Image(paths['by_hour']))"),
    md("**Hour of day.** Workdays have two commuter peaks (around 07:00 and 16:00) while "
       "weekends/holidays have a single broad midday plateau. Hour of day alone therefore "
       "does not determine volume: the model needs the hour x day-type interaction."),
    code("print(y.groupby(clean.index.day_of_week).mean().round(0).rename(index=dict(enumerate(viz.DOW))))\n"
         "display(Image(paths['by_dow']))"),
    md("**Day of week.** Tuesday-Friday are the busiest days; Saturday and especially "
       "Sunday are markedly lower, and Monday is slightly lower than mid-week."),
    code("print(y.groupby(clean.index.month).mean().round(0))\n"
         "display(Image(paths['by_month']))"),
    md("**Month.** Seasonal variation in the mean is small compared with the daily and "
       "weekly cycles; December and January are the lowest months."),
    code("print(y.describe().round(1))\n"
         "display(Image(paths['distribution']))"),
    md("**Target distribution.** Hourly volume is clearly multi-modal: a large mass of "
       "low night-time values and a broad daytime mode. A single global mean is a poor "
       "predictor; the distribution is driven by the daily cycle."),
    code("print(weather)\n"
         "display(Image(paths['weather']))"),
    md("**Weather.** To avoid comparing night-time snow with daytime sunshine, this plot "
       "uses only workday hours 07:00-18:59. Mean volume differs only modestly across "
       "weather categories; snow hours have the lowest mean. These are associations, not "
       "causal effects (weather type is confounded with season and with which hours/years "
       "were recorded)."),
    code("print(corr.round(2))\n"
         "display(Image(paths['correlation']))"),
    md("**Correlations.** The strongest monotone relationships with `traffic_volume` are "
       "its own values one week (lag 168 h) and one day (lag 24 h) earlier. The numeric "
       "weather variables have weak rank correlations with volume (|rho| <= 0.15). "
       "`snow_1h` is almost always 0 in this file, so snow is better represented by the "
       "categorical `weather_main`. These findings motivate (a) calendar features with an "
       "hour x day-type interaction, (b) lagged-traffic features that respect the forecast "
       "horizon, and (c) the same-hour-last-week baseline."),
    code("print('share of hours with snow_1h > 0:', round((clean.snow_1h > 0).mean(), 4))\n"
         "print('share of hours with rain_1h > 0:', round((clean.rain_1h > 0).mean(), 4))"),
    md("## 4. Why one-hour-ahead, and why persistence alone is weak\n"
       "Consecutive hours are strongly related, but traffic also ramps up and down by thousands of "
       "vehicles per hour around the commuter peaks. Copying the last value (persistence) therefore "
       "fails exactly when changes are fastest, while the same hour last week ignores today's "
       "conditions. The model combines both kinds of history."),
    code("g = y.asfreq('h')\n"
         "chg = g.diff()\n"
         "print('Spearman rho, y(t) vs y(t-1):', round(g.corr(g.shift(1), method='spearman'), 3))\n"
         "print('Spearman rho, y(t) vs y(t-168):', round(g.corr(g.shift(168), method='spearman'), 3))\n"
         "print('mean |y(t) - y(t-1)| (veh/h):', round(chg.abs().mean(), 1))\n"
         "print('mean |hourly change| by hour of day (workdays):')\n"
         "wd = (g.index.day_of_week < 5)\n"
         "chg[wd].abs().groupby(g.index.hour[wd]).mean().round(0)"),
    md("**Interpretation.** Volume one hour earlier and one week earlier are both highly rank-correlated "
       "with the current volume, but the absolute hour-to-hour change is large on average and largest "
       "in the early-morning ramp and the evening drop. This is why we evaluate three look-up baselines "
       "(persistence, same hour last week, and last week + current deviation) plus a seasonal profile."),
    md("## 5. Single-location context\n"
       "All measurements come from **one** sensor (MN DoT ATR 301, westbound I-94). Coverage per year "
       "varies because of missing periods, so results describe this road and direction only."),
    code("yr = clean.groupby(clean.index.year)[config.TARGET].agg(['count', 'mean'])\n"
         "yr['share_of_hours_present'] = (yr['count'] / [8784 if t % 4 == 0 else 8760 for t in yr.index]).round(3)\n"
         "yr.round(1)"),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(OUT.parent)}})
OUT.parent.mkdir(exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT)
