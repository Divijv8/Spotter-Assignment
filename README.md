# Freight Rate Prediction

My solution to the Spotter Machine Learning Engineer assessment. It predicts `posted_rate` for
12,000 loads from Nov–Dec 2025, using 48,000 labelled loads from Jan–Oct 2025.

**Result:** 1.54% MAPE ($36 MAE) on clean labels, averaged over a 3-fold time-based backtest.
That is 2.9× better than a rate-per-mile baseline and 28% lower than plain LightGBM.

- Report: [`reports/Freight_Rate_Report.pdf`](reports/Freight_Rate_Report.pdf) (also as `.docx`)
- Predictions: [`validation_predictions.csv`](validation_predictions.csv)
- December chart: [`reports/figures/07_candidate_december.png`](reports/figures/07_candidate_december.png)

## Setup

Requires Python 3.10+ (tested on 3.12).

```bash
python -m venv .venv
# Windows (PowerShell):   .venv\Scripts\Activate.ps1
# macOS / Linux:          source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

Run everything from the repo root.

```bash
python -m src.eda        # exploration: prints findings, saves reports/figures/01-06
python -m src.validate   # time-based backtest of all candidate models (~1 min)
python -m src.predict    # final model: writes both submission files
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`src.predict` trains on all of Jan–Oct, writes `validation_predictions.csv`, and fills the
`predicted_rate` column of `data/december_chart_inputs.csv` in place. The provided `score.py` then
checks both files and draws `scorer_results/candidate_december.png`. Every step is deterministic,
so reruns give the same output.

## Approach

**Data quality** ([`reports/eda_findings.md`](reports/eda_findings.md))

| Issue | Fix |
|---|---|
| 677 mislabelled rates (1.4%), off by 2–6× | Removed from training only, using a robust-fit residual cutoff |
| Negative weights are sign flips | Absolute value, plus a flag |
| Weight ceiling at 47,500 lb | Flag column |
| Missing `weight` / `market_index` | NaN plus a flag / that day's mean `market_index` |
| `quote_signal`'s daily behavior changes in Nov–Dec | Excluded from the model |
| 8 cities appear only in validation | Coordinates used instead of city IDs |

**Split** ([`reports/validation.md`](reports/validation.md)). The task is a two-month-ahead forecast,
so validation uses an expanding-window backtest: train Jan–Apr → validate May–Jun, train Jan–Jun →
validate Jul–Aug, train Jan–Aug → validate Sep–Oct. A random split would leak each day's market
level across the split.

**Model.** A hybrid in two stages:
1. A log-linear market model: distance, equipment, weight, location, daily `market_index`, linear
   trend, and a quarter-end rise.
2. LightGBM fitted to its log residual, using only features with no time position.

Trees can't extrapolate a time trend, so the linear stage carries the trend and market level into
Nov–Dec, and the trees add non-linear detail.

**December chart.** The chart inputs have no `market_index` or coordinates. Coordinates come from
each city's fixed pair in the data, and `market_index` from that day's mean across the December
loads in `validation.csv`.

## Repository layout

```
data/                     input CSVs from Spotter (december_chart_inputs.csv is filled by src.predict)
src/data.py               loading and cleaning rules, outlier flagging, lookups
src/features.py           feature engineering shared by training and prediction
src/models.py             baseline, linear, LightGBM and hybrid models
src/eda.py                exploratory analysis and figures
src/validate.py           time-based backtest
src/predict.py            final training and submission files
score.py                  provided by Spotter, unchanged
reports/                  report (PDF/DOCX), findings, backtest results, figures
validation_predictions.csv
```
