"""Time-based backtest of the candidate models.

The real task trains on Jan-Oct and predicts the next two months (Nov-Dec).
Each fold copies that: train on everything before a cutoff, predict the two
months after it. Folds expand forward in time, and the last one (train
Jan-Aug, predict Sep-Oct) is the closest match to the real task.

Run from the repo root:  python -m src.validate
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import clean, flag_rate_outliers, load_train
from src.features import build
from src.models import (
    GBMModel,
    HybridModel,
    LinearMarketModel,
    RatePerMileBaseline,
)

REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"

FOLDS = [  # (first validation day, last validation day)
    ("2025-05-01", "2025-06-30"),
    ("2025-07-01", "2025-08-31"),
    ("2025-09-01", "2025-10-31"),
]


def candidates():
    return [
        RatePerMileBaseline(),
        LinearMarketModel(),
        GBMModel(),
        GBMModel(use_quote_signal=True),
        HybridModel(),
        HybridModel(use_quote_signal=True),
    ]


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    ape = np.abs(err) / actual
    return {
        "MAE": np.mean(np.abs(err)),
        "RMSE": np.sqrt(np.mean(err**2)),
        "MAPE_%": 100 * np.mean(ape),
        "MedAPE_%": 100 * np.median(ape),
    }


def run() -> pd.DataFrame:
    data = clean(load_train())
    data["is_outlier"] = flag_rate_outliers(data)
    feat = build(data)

    rows = []
    for start, end in FOLDS:
        train_mask = (feat["date"] < start) & ~feat["is_outlier"]
        val = feat[(feat["date"] >= start) & (feat["date"] <= end)]
        fold = f"{start[:7]}..{end[:7]}"
        print(f"\nFold {fold}: train {train_mask.sum():,} rows, validate {len(val):,} rows")
        for model in candidates():
            model.fit(feat[train_mask])
            pred = model.predict(val)
            actual = val["posted_rate"].to_numpy()
            clean_rows = ~val["is_outlier"].to_numpy()
            m_clean = metrics(actual[clean_rows], pred[clean_rows])
            m_all = metrics(actual, pred)
            rows.append({"fold": fold, "model": model.name,
                         **{f"{k} (clean)": v for k, v in m_clean.items()},
                         **{f"{k} (all)": v for k, v in m_all.items()}})
            print(f"  {model.name:<48} MAE clean ${m_clean['MAE']:7.2f}  "
                  f"MAPE clean {m_clean['MAPE_%']:5.2f}%  |  MAE all ${m_all['MAE']:7.2f}")
    return pd.DataFrame(rows)


def main() -> None:
    results = run()
    REPORT_DIR.mkdir(exist_ok=True)
    results.round(3).to_csv(REPORT_DIR / "backtest_results.csv", index=False)

    cols = ["MAE (clean)", "RMSE (clean)", "MAPE_% (clean)", "MAE (all)", "MAPE_% (all)"]
    print("\n=== Mean over folds ===")
    print(results.groupby("model", sort=False)[cols].mean().round(2).to_string())
    print("\n=== Primary fold (train Jan-Aug, validate Sep-Oct) ===")
    last = results[results["fold"] == results["fold"].iloc[-1]]
    print(last.set_index("model")[cols].round(2).to_string())
    print("\nSaved reports/backtest_results.csv")


if __name__ == "__main__":
    main()
