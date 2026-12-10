# Exploratory data analysis: findings

To reproduce the numbers and figures, run `python -m src.eda`. The cleaning rules live in `src/data.py`.

## The data at a glance

|  | train_test.csv | validation.csv |
|---|---|---|
| Rows | 48,000 | 12,000 |
| Dates | 2025-01-01 → 2025-10-31 | 2025-11-01 → 2025-12-31 |
| Cities | 64 | 72 (8 never seen in training) |
| Equipment | Dry Van 57%, Reefer 25%, Flatbed 18% | same mix |

The validation set comes entirely **after** the training period, so this is a forecasting problem. The
development split has to be time-based. A random split would leak future market conditions into
training and make the validation scores look better than they really are.

## Data-quality issues and how they're handled

| Issue | Evidence | Fix |
|---|---|---|
| **Mislabelled target rates**: 677 rows (1.4%) | Off by 2–6× (high) or 0.15–0.5× (low) compared with a robust fit. Nothing falls between 0.15 and 0.7 on the log scale (fig 01). They're spread evenly across months and equipment, and nothing in the inputs predicts them. | Dropped from training (cutoff: log residual of ±0.5). Never dropped from what gets predicted. |
| **Negative weights**: 292 train, 145 validation | Rates for these rows match their absolute weight, so they're sign flips (fig 02). | Take the absolute value and keep a flag column. |
| **Weight ceiling**: about 2.5% of rows at exactly 47,500 lb | A spike at the top of the histogram (fig 02). Those rows price about 1.4% lower than a straight-line weight effect would predict. | Keep the value and add a `weight_capped` flag. |
| **Missing weight**: 300 train, 165 validation | Rates for these rows look normal. | Leave as NaN for the tree model and add a flag. |
| **Missing market_index**: 374 train, 249 validation | `market_index` is a daily series plus about ±0.025 noise per load. | Fill with that date's mean from the same file. |
| **Shifted city coordinates** | Each city has one fixed coordinate pair, but the pairs are offset from the real cities and clipped to a box (Boston and Providence at lon −69.5, Laredo at lat 25.5). The listed distances are 1.13–1.40× the straight-line distance between those coordinates, so they behave like road miles. | Use the coordinates only as smooth location features. Use `distance` as given: rates follow each load's own distance, not the average for its route. |
| **8 cities appear only in validation**: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego (1,447 loads) | City IDs can't be learned for these. | Rely on coordinates, not city IDs (see the city-effects row in the next section). |

## What drives the rate

1. **Distance dominates.** Rate per mile falls from about $2.60 on short trips to about $1.90 beyond 2,100 miles.
   Distance, equipment, weight and the daily market terms together explain **99.75%** of the variance in
   log rate on clean rows. The remaining error is about 2.5% per load.
2. **Equipment:** Reefer pays about 13% more than Dry Van per mile, and Flatbed about 8% more.
3. **Weight:** a mild effect, about +7% per mile from the lightest to the heaviest loads.
4. **The daily market level** (figs 03, 04) is explained almost entirely (R² 0.98) by three parts:
   - **`market_index`** on the same day: +0.1 index ≈ +1.4% rate. The index follows a seasonal hump
     that peaks in May and a strong **7-day cycle** that peaks on Thursday and bottoms out on Sunday.
   - **A linear upward trend** of about +7.5% a year.
   - **A quarter-end rise.** In the last month of each quarter (Mar, Jun, Sep), rates climb steadily to about
     **+4% by month end**, then drop back on the 1st. December closes a quarter, so the December chart
     should show this rise.
   - Holidays (New Year, Memorial Day, July 4, Labor Day) show **no** separate effect.
5. **City effects are small** (±3%) and identical for pickup and delivery (correlation 0.99). They
   follow geography: Texas and the South pay more, the Northeast and Great Lakes pay less, and latitude
   alone correlates −0.84 with them (fig 06). That's why coordinate features can cover the cities that
   never appear in training.

## A trap: quote_signal changes behavior in validation

In training, the daily average of `quote_signal` steps up and down with the quarter-end rise
(correlation 0.66 with the daily rate level that the other features don't explain). In validation its daily average is
**flat** (day-to-day std 0.016, compared with 0.129 in training; fig 05). A model that learns the quarter-end
rise through `quote_signal` would lose it in November and December. Per load, `quote_signal` adds very little
(correlation 0.08 with the remaining residual).

**Consequence for modelling:** learn the quarter-end and trend effects from **calendar features** (day of
quarter, days since start), not from `quote_signal`. Compare models with and without `quote_signal` on the
time-based validation split.

## The December chart needs market_index

`december_chart_inputs.csv` contains only lane, distance, equipment, weight and date, with no `market_index`
or `quote_signal`. Since `market_index` is a daily series, fill it with **that day's mean from
validation.csv** (about 200 December loads per day). The chart will then show the weekly cycle,
the upward trend and the quarter-end rise.

## Figures

| File | Shows |
|---|---|
| `figures/01_outliers.png` | Mislabelled rates and the gap that separates them |
| `figures/02_weight.png` | Negative weights and the 47,500 lb ceiling |
| `figures/03_market_index.png` | Seasonal hump and weekly cycle in `market_index`, train vs validation |
| `figures/04_daily_level.png` | Daily rate level explained by `market_index` + trend + quarter-end rise |
| `figures/05_quote_signal_drift.png` | `quote_signal` daily swings disappearing in validation |
| `figures/06_city_effects.png` | City premiums against latitude |
