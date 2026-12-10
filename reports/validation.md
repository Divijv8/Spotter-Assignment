# Train/validation split and model selection

To reproduce: `python -m src.validate`. Per-fold numbers are saved in `reports/backtest_results.csv`.

## How the data is split

The final task trains on **Jan–Oct 2025** and predicts **Nov–Dec 2025**: two months that come
entirely after the training data. The development split copies that setup with an **expanding-window,
time-based backtest**:

| Fold | Train on | Validate on | Why it matters |
|---|---|---|---|
| 1 | Jan–Apr | May–Jun | Includes a quarter-end month (June) |
| 2 | Jan–Jun | Jul–Aug | A period after a quarter end, where rates drop back |
| 3 (primary) | Jan–Aug | Sep–Oct | Closest to the real task: most data, and a quarter-end month (Sep) |

I rejected a random K-fold split. It would put loads from the same day into both training and validation,
so the model could learn each day's market level from its neighbours. That inflates scores, and the real
Nov–Dec forecast gets no such help.

**Outlier handling during validation.** The 677 mislabelled rates (see `eda_findings.md`) are removed
from every training fold. Validation reports two scores: on **clean rows**, which measures how well the
model has learned the pricing, and on **all rows**, which is what a scorer working from raw labels would
see. The outliers are off by 2–6× and can't be predicted from the inputs, so they add about $55 of MAE
to every model.

## Candidates

| Model | Idea |
|---|---|
| Baseline | Median $/mile by equipment and distance band |
| Linear market model | Log-linear model: distance (cubic), equipment, weight, coordinates, daily `market_index`, linear trend, quarter-end rise |
| LightGBM | Gradient-boosted trees on all features, including a time index |
| Hybrid | The linear market model, plus LightGBM trained on its log residual, using features that have **no time position** |
| `+ quote_signal` | The same models with `quote_signal` and its within-day deviation added |

All models are trained on log(rate), so errors are relative and the long-haul loads don't dominate.

## Results

Mean across the 3 folds:

| Model | MAE clean | RMSE clean | MAPE clean | MAE all rows |
|---|---|---|---|---|
| Baseline: median $/mile | $104.22 | $140.72 | 4.54% | $157.49 |
| Linear market model | $47.79 | $68.53 | 2.07% | $101.67 |
| LightGBM | $50.24 | $72.85 | 2.14% | $104.13 |
| LightGBM + quote_signal | $61.54 | $92.81 | 2.86% | $115.23 |
| **Hybrid: linear + LightGBM residual** | **$36.31** | **$52.35** | **1.54%** | **$90.33** |
| Hybrid + quote_signal | $38.94 | $59.21 | 1.63% | $92.89 |

MAPE on clean rows, per fold:

| Model | May–Jun | Jul–Aug | Sep–Oct |
|---|---|---|---|
| Linear market model | 1.97% | 2.20% | 2.03% |
| LightGBM | 2.29% | 2.16% | 1.98% |
| **Hybrid** | **1.39%** | **1.74%** | 1.47% |
| Hybrid + quote_signal | 1.20% | 2.41% | 1.29% |

## Decisions

1. **Hybrid model.** It's the best on average and in every fold except where `quote_signal`
   happened to help. Trees alone can't carry the upward trend past the last training date, so
   plain LightGBM predicts new months at the old price level and only matches the linear model. The hybrid lets
   the linear part carry the trend, market level and quarter-end rise forward, while the trees pick up
   non-linear distance, location and weight effects.
2. **No `quote_signal`.** It helps two folds and clearly hurts the third (Jul–Aug: 1.74% → 2.41%;
   with only its within-day deviation, 2.24%). That fits the EDA finding that its daily behavior
   changes in validation. A feature that is right only some of the time is too risky for a forecast.
3. **No recent-level anchoring.** Shifting predictions by the last 14, 30 or 60 days' mean residual
   changed MAPE by less than 0.01 points in every fold.
4. **Residual error is close to the noise floor.** On the primary fold, the hybrid's remaining log error
   has a standard deviation of about 1.8%, with no pattern by distance, equipment or weekday. The one
   visible miss is October, about 1% too low: the price level stepped up in October in a way the earlier months
   don't predict. The final model trains on data through October, so that step is included in its fit.
