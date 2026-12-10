"""Train the final model on all of Jan-Oct and write both submission files.

Run from the repo root:  python -m src.predict

Outputs:
- validation_predictions.csv          load_id,predicted_rate for all 12,000 loads
- data/december_chart_inputs.csv      predicted_rate column filled in place
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (
    DATA_DIR,
    add_coordinates,
    city_coordinates,
    clean,
    daily_market_index,
    load_clean_train,
    load_train,
    load_validation,
)
from src.features import build
from src.models import HybridModel

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = DATA_DIR / "validation_predictions_template.csv"
DECEMBER = DATA_DIR / "december_chart_inputs.csv"
OUTPUT = ROOT / "validation_predictions.csv"


def fit_final_model() -> HybridModel:
    train = build(load_clean_train())
    print(f"Training on {len(train):,} clean loads, "
          f"{train['date'].min():%Y-%m-%d} to {train['date'].max():%Y-%m-%d}")
    return HybridModel().fit(train)


def predict_validation(model: HybridModel, val: pd.DataFrame) -> pd.DataFrame:
    pred = pd.Series(model.predict(build(val)), index=val["load_id"])
    template = pd.read_csv(TEMPLATE)
    template["predicted_rate"] = template["load_id"].map(pred).round(2)
    if template["predicted_rate"].isna().any():
        raise SystemExit("ERROR: some template load_ids have no prediction")
    template.to_csv(OUTPUT, index=False)
    print(f"Wrote {OUTPUT.name}: {len(template):,} rows")
    return template


def predict_december(model: HybridModel, val: pd.DataFrame) -> pd.DataFrame:
    # Keep the file's own text for every column except predicted_rate.
    raw = pd.read_csv(DECEMBER, dtype=str)
    frame = raw.drop(columns="predicted_rate").copy()
    frame["distance"] = frame["distance"].astype(float)
    frame["weight"] = frame["weight"].astype(float)
    frame["date"] = pd.to_datetime(frame["date"])

    # The chart inputs carry no market_index: use that day's mean across all
    # validation loads (about 200 per December day).
    mi_lookup = daily_market_index(val)
    missing = set(frame["date"]) - set(mi_lookup.index)
    if missing:
        raise SystemExit(f"ERROR: no validation market_index for {sorted(missing)}")

    # Nor does it carry coordinates: every city has one fixed pair in the data.
    frame = add_coordinates(frame, city_coordinates(load_train(), val))

    feat = build(clean(frame), mi_day=mi_lookup)
    raw["predicted_rate"] = np.round(model.predict(feat), 2)
    raw.to_csv(DECEMBER, index=False)
    print(f"Filled {DECEMBER.relative_to(ROOT)}: {len(raw)} rows")
    return raw.assign(market_index=feat["mi_day"].round(3).to_numpy())


def main() -> None:
    model = fit_final_model()
    val = clean(load_validation())

    preds = predict_validation(model, val)
    rate = preds["predicted_rate"]
    print(f"  predicted_rate: min ${rate.min():,.2f}, median ${rate.median():,.2f}, max ${rate.max():,.2f}")

    december = predict_december(model, val)
    dec_rate = december["predicted_rate"].astype(float)
    print(f"  December: ${dec_rate.min():,.2f} to ${dec_rate.max():,.2f} "
          f"(mean ${dec_rate.mean():,.2f})")


if __name__ == "__main__":
    main()
