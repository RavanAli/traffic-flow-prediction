# Traffic Flow Prediction Using Machine Learning

**ECE6210 Machine Learning: Final Project, Group 2** 

 Team members 

 Ravan Abdullayev 
 Ravan Khidirov 
 Ravan Aliyev 

**One-hour-ahead forecasting** of hourly freeway traffic volume (westbound I-94, Minneapolis–St Paul).
At hour *t* we predict the volume at *t + 1 h* using only information available at *t*. Four ML models
are compared against four simple forecasting baselines on the most recent, unseen data, under a strictly
chronological protocol with automated leakage checks.


## Engineering problem and task definition

Traffic centres and navigation services act on what happens next. With row index = target hour
τ and origin t = τ − 1 h, the inputs are:

* **recent traffic:** y(t), y(t−1), y(t−2), plus rolling means over the 3, 6, 12 and 24 h ending at t;
* **seasonal traffic:** y(τ−24), y(τ−168), y(τ−336), plus the 4-week mean of the same hour;
* **calendar of τ:** hour, weekday, month, day, weekend/holiday/peak flags, cyclic encodings, hour × day-type;
* **weather observed at t:** temperature, rain, snow, clouds, category. Weather at τ is *not* used, because using it would require a forecast.

Every look-up is by exact timestamp on an hourly grid. A missing hour gives NaN; it is never replaced by a neighbouring hour.

## Dataset

UCI Machine Learning Repository, *Metro Interstate Traffic Volume* (ID 492, J. Hogue, 2019, CC BY 4.0,
doi:10.24432/C5X60B): <https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume>.
**One sensor** (MN DoT ATR 301), one direction, hourly, 2012-10-02 → 2018-09-30. The raw file has
48,204 rows × 9 columns. After removing 7,629 repeated timestamps, 40,575 unique hours remain
(77 % of the span; the largest gap is 308 days). The data is **not committed**. See
[`data/README.md`](data/README.md) for download instructions, the checksum and the verified facts.

## Method summary

* **Baselines** (`src/baseline.py`):
  * persistence ŷ = y(t);
  * same hour last week ŷ = y(τ−168);
  * **last week + deviation** ŷ = y(τ−168) + [y(t) − y(t−168)];
  * seasonal (weekday, hour) mean from the training data.
* **Models** (`src/train.py`): Linear Regression, Random Forest, HistGradientBoosting and RBF SVR, each in
  an sklearn `Pipeline`/`ColumnTransformer`, fitted on training rows only.
* **Validation**: chronological split into train 70 % (28,402 h), validation 15 % (6,086 h) and
  test 15 % (6,087 h, 2018-01-19 → 2018-09-30).
  * Hyper-parameters: `RandomizedSearchCV` + `TimeSeriesSplit` on the training window.
  * Strongest baseline: chosen on **validation** data.
  * Final models: refit on train + validation and scored once on test.
  * All methods are compared on the 6,045 test hours (99.3 %) where every look-up baseline is defined.
  * 95 % CIs come from a 1,000-sample day-block bootstrap.
* **Leakage checks** (`scripts/verify_no_leakage.py`): 43 automated checks, including a perturbation test
  that overwrites all data after a cut-off and confirms that no earlier forecast input changes.
* **Robustness**: the same protocol at 3 h and 24 h horizons, plus month-by-month test MAE.

## Final results (test set, `outputs/results/test_metrics_common_subset.csv`)

| Method | MAE | RMSE | R² | Fit (s) | µs / pred. | Size (MB) | ΔMAE vs strongest | ΔRMSE vs strongest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | **136.9** | **212.0** | **0.988** | 6.3 | 29 | 7.23 | **+37.4 %** | **+40.0 %** |
| Random Forest | 140.8 | 221.1 | 0.987 | 40.2 | 56 | 895.61 | +35.6 % | +37.4 % |
| SVR (RBF) | 144.3 | 224.6 | 0.987 | 61.1 | 1,345 | 7.69 | +34.0 % | +36.4 % |
| Linear Regression | 185.5 | 280.1 | 0.980 | 0.3 | 2 | 0.01 | +15.2 % | +20.7 % |
| Baseline: last week + deviation (strongest, chosen on validation) | 218.7 | 353.3 | 0.968 | – | – | 0 | 0 | 0 |
| Baseline: seasonal profile | 258.3 | 446.7 | 0.949 | – | – | 0.01 | −18.1 % | −26.4 % |
| Baseline: same hour last week | 323.1 | 626.3 | 0.899 | – | – | 0 | −47.7 % | −77.3 % |
| Baseline: persistence | 591.2 | 816.1 | 0.829 | – | – | 0 | −170.3 % | −131.0 % |

MAE and RMSE are in vehicles per hour. Improvement = (baseline error − model error) / baseline error.

**HistGradientBoosting compared with the baseline and the next model:**
* Its gain over the strongest baseline is 71–94 veh/h (95 % CI).
* Random Forest is 1.6–6.4 veh/h worse (paired CI).
* It beats the strongest baseline in every analysed condition and every test month.

**At longer horizons the advantage shrinks.** HistGradientBoosting MAE rises to 174 at 3 h and 209
at 24 h, while the best baseline at those horizons is the seasonal profile (258).

**What the model relies on.** Grouped permutation importance (increase in MAE when the group is
shuffled): recent traffic +1,107, seasonal traffic +750, calendar +331, weather +4.

**Timing.** Measured on an Intel i5-1135G7 laptop (8 logical CPUs, 8 GB RAM), single-threaded,
Python 3.12.3, scikit-learn 1.10.0. Timings vary by machine; accuracy numbers are deterministic
(fixed seeds).

## Installation (Ubuntu / Linux; tested with Python 3.12.3)

```bash
sudo apt install python3-venv
git clone <REPOSITORY-URL> traffic-flow-prediction && cd traffic-flow-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing everything (run from the repository root, venv activated)

```bash
python scripts/download_data.py        # 1. UCI CSV -> data/raw/ (run_all.py also downloads it if missing)
python scripts/run_all.py              # 2. full experiment incl. tuning -> outputs/{results,figures,models}
python scripts/verify_no_leakage.py    # 3. 43 leakage checks (needs step 2's outputs)
python scripts/build_notebook.py       # 4. execute notebooks/exploratory_analysis.ipynb
```

These steps were run in a fresh virtual environment on a fresh copy of the repository and took about
19 minutes in total (step 2: ~17 min; step 3: ~1.5 min; the others take seconds). Peak memory was 2.2 GB
(step 2).

* `python scripts/run_all.py --reuse-tuning` skips the ~8-minute hyper-parameter search and reuses
  `outputs/results/tuning.json`.
* Accuracy results are deterministic (fixed seeds). Timings vary between runs and machines.
* Fitted models go to `outputs/models/` and are git-ignored; the Random Forest pipeline alone is ~0.9 GB.

## Repository structure

```
traffic-flow-prediction/
├── README.md, requirements.txt, .gitignore
├── data/README.md                 # dataset source, download, verified facts (raw data not committed)
├── notebooks/exploratory_analysis.ipynb
├── src/
│   ├── config.py                  # paths, horizon, lags, rolling windows, split fractions, seeds
│   ├── data_loader.py             # download, load, clean
│   ├── features.py                # calendar / traffic-history / weather-at-origin features, split
│   ├── preprocessing.py           # ColumnTransformers per model family
│   ├── baseline.py                # persistence, same hour last week, last week + deviation, profile
│   ├── train.py                   # model specs, time-series tuning, single-threaded fitting
│   ├── evaluate.py                # metrics, block bootstrap, timing, size, complexity
│   └── visualization.py           # all figures
├── scripts/
│   ├── run_all.py                 # end-to-end experiment
│   ├── verify_no_leakage.py       # 43 automated checks -> outputs/results/leakage_checks.json
│   ├── download_data.py           # dataset download
│   └── build_notebook.py          # generates and executes the EDA notebook
├── outputs/{figures,results,models}/
├── report/ECE6210_Final_Abdullayev_Khidirov_Aliyev.pdf
└── presentation/ECE6210_Final_Presentation.pdf
```

## AI use disclosure

Claude Code was used as an AI assistant. At the team's direction it optimized the project code, ran the experiments, and produced graphs of the report and slides. 
