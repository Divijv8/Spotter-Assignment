"""Loading and cleaning for the freight-rate data.

Every cleaning rule here comes from the exploration in ``src/eda.py``; see
``reports/eda_findings.md`` for the evidence behind each one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TARGET = "posted_rate"

# 47,500 lb is a hard ceiling in both files (~2.5% of rows sit exactly on it).
WEIGHT_CAP = 47_500.0

# Mislabelled rates sit 2-6x above or 0.15-0.5x below the robust fit, with an
# empty gap between |log residual| 0.15 and 0.7, so any cutoff in that gap
# gives the same rows. 0.5 sits in the middle of it.
OUTLIER_LOG_RESIDUAL = 0.5


def load(name: str) -> pd.DataFrame:
    """Read one of the CSVs in data/ with the date column parsed."""
    return pd.read_csv(DATA_DIR / name, parse_dates=["date"])


def load_train() -> pd.DataFrame:
    return load("train_test.csv")


def load_validation() -> pd.DataFrame:
    return load("validation.csv")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix input-feature problems. Safe for train, validation and December rows.

    - weight: negatives are sign flips (their rates match |weight|), so take the
      absolute value. Missing weights stay NaN for the model to handle, with a
      flag column. Rows at the 47,500 lb ceiling are flagged.
    - market_index: a daily series plus small per-load noise, so a missing value
      is filled with that date's mean from the same file.
    """
    out = df.copy()

    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].abs()
    out["weight_capped"] = (out["weight"] >= WEIGHT_CAP).astype(int)

    if "market_index" in out:
        out["market_index_missing"] = out["market_index"].isna().astype(int)
        daily = out.groupby("date")["market_index"].transform("mean")
        out["market_index"] = out["market_index"].fillna(daily)

    return out


def daily_market_index(df: pd.DataFrame) -> pd.Series:
    """Mean market_index per date. Used to fill the December chart inputs,
    which carry no market_index column."""
    return df.groupby("date")["market_index"].mean()


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon) as used in the data. Each city has exactly one
    coordinate pair across both files, so this is a lossless lookup. Used to
    fill the December chart inputs, which carry no coordinates."""
    parts = []
    for df in frames:
        for end in ("pickup", "delivery"):
            parts.append(df[[end, f"{end}_lat", f"{end}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    coords = pd.concat(parts).drop_duplicates()
    if coords["city"].duplicated().any():
        raise ValueError("a city has more than one coordinate pair")
    return coords.set_index("city")


def add_coordinates(df: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for end in ("pickup", "delivery"):
        missing = set(out[end]) - set(coords.index)
        if missing:
            raise ValueError(f"no coordinates for {end} cities {sorted(missing)}")
        out[f"{end}_lat"] = out[end].map(coords["lat"])
        out[f"{end}_lon"] = out[end].map(coords["lon"])
    return out


def _robust_design(df: pd.DataFrame) -> np.ndarray:
    """Simple log-linear design matrix that captures the known structure of
    the rate, used only to find mislabelled targets."""
    t = (df["date"] - pd.Timestamp("2025-01-01")).dt.days / 365
    quarter_end = df["date"].dt.month.isin([3, 6, 9, 12])
    log_d = np.log(df["distance"])
    weight = df["weight"].abs().fillna(df["weight"].abs().median()) / 1e4
    day_mi = df.groupby("date")["market_index"].transform("mean")
    return np.column_stack([
        np.ones(len(df)),
        log_d,
        log_d**2,
        weight,
        df["equipment"].eq("Reefer"),
        df["equipment"].eq("Flatbed"),
        day_mi,
        t,
        quarter_end * df["date"].dt.day / 30,
        df["pickup_lat"],
        df["delivery_lat"],
    ]).astype(float)


def rate_log_residual(df: pd.DataFrame, iterations: int = 3) -> pd.Series:
    """Log residual of posted_rate against an iteratively trimmed linear fit."""
    X = _robust_design(df)
    y = np.log(df[TARGET].to_numpy())
    keep = np.ones(len(y), dtype=bool)
    for _ in range(iterations):
        beta = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
        resid = y - X @ beta
        scale = 1.4826 * np.median(np.abs(resid[keep] - np.median(resid[keep])))
        keep = np.abs(resid) < 6 * scale
    return pd.Series(resid, index=df.index, name="rate_log_residual")


def flag_rate_outliers(df: pd.DataFrame) -> pd.Series:
    """True for rows whose posted_rate is off by more than ~1.65x either way."""
    return rate_log_residual(df).abs() > OUTLIER_LOG_RESIDUAL


def load_clean_train() -> pd.DataFrame:
    """Training data with input fixes applied and target outliers removed."""
    df = clean(load_train())
    outlier = flag_rate_outliers(df)
    return df.loc[~outlier].reset_index(drop=True)
