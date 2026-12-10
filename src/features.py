"""Feature engineering shared by training, validation and the December chart.

Inputs are frames that have already been through ``src.data.clean``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("2025-01-01")
EQUIPMENT_CODES = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
QUARTER_END_MONTHS = (3, 6, 9, 12)

# Features with no time position, safe for a tree model to split on.
GBM_FEATURES = [
    "log_distance", "equipment_code", "weight", "weight_missing", "weight_capped",
    "weight_was_negative", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "mi_day", "mi_dev", "day_of_week", "quarter_end_ramp", "month_in_quarter",
]
QUOTE_FEATURES = ["quote_signal", "qs_dev"]


def build(df: pd.DataFrame, mi_day: pd.Series | None = None) -> pd.DataFrame:
    """Add model features.

    mi_day: optional daily market_index lookup (date -> mean). If omitted, it is
    computed from ``df`` itself, which is right for any file that holds many
    loads per day. The December chart has one row per day and no market_index,
    so it must pass the lookup taken from validation.csv.
    """
    out = df.copy()
    date = out["date"]

    out["log_distance"] = np.log(out["distance"])
    out["equipment_code"] = out["equipment"].map(EQUIPMENT_CODES).astype(int)

    if mi_day is None:
        mi_day = out.groupby("date")["market_index"].mean()
    out["mi_day"] = date.map(mi_day).astype(float)
    if "market_index" not in out:
        out["market_index"] = out["mi_day"]
    out["mi_dev"] = out["market_index"] - out["mi_day"]

    out["t_years"] = (date - EPOCH).dt.days / 365.0
    out["day_of_week"] = date.dt.dayofweek
    month_in_quarter = (date.dt.month - 1) % 3 + 1
    out["month_in_quarter"] = month_in_quarter
    # 0 outside the last month of a quarter; climbs to 1 on its last day.
    out["quarter_end_ramp"] = np.where(
        month_in_quarter == 3, date.dt.day / date.dt.days_in_month, 0.0
    )

    if "quote_signal" in out:
        out["qs_dev"] = out["quote_signal"] - out.groupby("date")["quote_signal"].transform("mean")
    return out


def linear_design(feat: pd.DataFrame, weight_fill: float) -> np.ndarray:
    """Design matrix for the log-linear market model (stage 1)."""
    log_d = feat["log_distance"]
    weight = feat["weight"].fillna(weight_fill) / 1e4
    return np.column_stack([
        np.ones(len(feat)),
        log_d, log_d**2, log_d**3,
        weight, feat["weight_capped"],
        feat["equipment_code"].eq(1), feat["equipment_code"].eq(2),
        feat["mi_day"], feat["mi_dev"],
        feat["t_years"], feat["quarter_end_ramp"],
        feat["pickup_lat"], feat["pickup_lon"], feat["delivery_lat"], feat["delivery_lon"],
    ]).astype(float)
