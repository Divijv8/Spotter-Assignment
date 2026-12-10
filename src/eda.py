"""Exploratory analysis: prints the key numbers and saves report figures.

Run from the repo root:  python -m src.eda
Figures go to reports/figures/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import (
    OUTLIER_LOG_RESIDUAL,
    WEIGHT_CAP,
    clean,
    load_train,
    load_validation,
    rate_log_residual,
)

FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"

# Reference categorical palette (light mode), first three slots + neutrals.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, MUTED, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"
EQUIP_COLORS = {"Dry Van": BLUE, "Reefer": ORANGE, "Flatbed": AQUA}

plt.rcParams.update({
    "figure.dpi": 140,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GRAY,
    "axes.labelcolor": TEXT,
    "axes.titlelocation": "left",
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "lines.linewidth": 2,
})


def save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved reports/figures/{name}")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def summarize(train: pd.DataFrame, val: pd.DataFrame) -> None:
    section("Shape and coverage")
    for name, df in [("train", train), ("validation", val)]:
        print(f"{name:>10}: {len(df):,} rows, {df['date'].min():%Y-%m-%d} to "
              f"{df['date'].max():%Y-%m-%d}, {df['pickup'].nunique()} cities")
    unseen = sorted((set(val["pickup"]) | set(val["delivery"]))
                    - (set(train["pickup"]) | set(train["delivery"])))
    n_unseen = (val["pickup"].isin(unseen) | val["delivery"].isin(unseen)).sum()
    print(f"cities only in validation: {unseen} ({n_unseen:,} loads touch one)")

    section("Input data quality")
    for name, df in [("train", train), ("validation", val)]:
        print(f"{name:>10}: weight missing={df['weight'].isna().sum()}, "
              f"negative={(df['weight'] < 0).sum()}, "
              f"at {WEIGHT_CAP:,.0f} cap={(df['weight'] == WEIGHT_CAP).sum()}, "
              f"market_index missing={df['market_index'].isna().sum()}")


def fig_outliers(train: pd.DataFrame) -> pd.Series:
    resid = rate_log_residual(clean(train))
    outlier = resid.abs() > OUTLIER_LOG_RESIDUAL
    section("Target outliers")
    print(f"{outlier.sum()} rows ({outlier.mean():.2%}) off by >{np.exp(OUTLIER_LOG_RESIDUAL):.2f}x; "
          f"low={(resid < -OUTLIER_LOG_RESIDUAL).sum()}, high={(resid > OUTLIER_LOG_RESIDUAL).sum()}")
    print(f"robust residual std of the rest: {resid[~outlier].std():.4f} (log units)")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    a.scatter(train.loc[~outlier, "distance"], train.loc[~outlier, "posted_rate"],
              s=2, color=GRAY, alpha=0.35, label="Kept", rasterized=True)
    a.scatter(train.loc[outlier, "distance"], train.loc[outlier, "posted_rate"],
              s=9, color=ORANGE, label=f"Flagged outlier (n={outlier.sum()})")
    a.set_yscale("log")
    a.set(xlabel="Distance (miles)", ylabel="Posted rate ($, log scale)",
          title="Rate vs distance: 1.4% of rows are 2-6x off")
    a.legend(loc="lower right", markerscale=2)

    bins = np.linspace(-2.2, 2.2, 89)
    b.hist(resid.clip(-2.2, 2.2), bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
    b.set_yscale("log")
    for x in (-OUTLIER_LOG_RESIDUAL, OUTLIER_LOG_RESIDUAL):
        b.axvline(x, color=TEXT, linestyle="--", linewidth=1)
    b.set(xlabel="Log residual vs robust linear fit", ylabel="Loads (log scale)",
          title="Clean gap between good and bad labels")
    b.text(OUTLIER_LOG_RESIDUAL + 0.05, b.get_ylim()[1] * 0.3, "cutoff ±0.5", color=MUTED, fontsize=9)
    save(fig, "01_outliers.png")
    return outlier


def fig_weight(train: pd.DataFrame, val: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(-WEIGHT_CAP, WEIGHT_CAP, 96)
    ax.hist(train["weight"].dropna(), bins=bins, color=BLUE, edgecolor="white", linewidth=0.4)
    ax.set(xlabel="Weight (lb) as given", ylabel="Loads",
           title="Weight: negative sign flips and a hard 47,500 lb ceiling")
    neg = (train["weight"] < 0).sum()
    cap = (train["weight"] == WEIGHT_CAP).sum()
    ax.annotate(f"{neg} negative values", xy=(-30000, 20), xytext=(-44000, 600),
                color=MUTED, fontsize=9, arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.annotate(f"{cap:,} rows at the cap", xy=(WEIGHT_CAP - 500, 1580), xytext=(-12000, 1800),
                color=MUTED, fontsize=9, arrowprops=dict(arrowstyle="-", color=GRAY))
    save(fig, "02_weight.png")


def daily_level(train: pd.DataFrame, keep: pd.Series) -> pd.DataFrame:
    """Daily mean log-rate after removing distance, weight and equipment."""
    c = clean(train).loc[keep].copy()
    log_d = np.log(c["distance"])
    X = np.column_stack([np.ones(len(c)), log_d, log_d**2,
                         c["weight"].fillna(c["weight"].median()) / 1e4,
                         c["equipment"].eq("Reefer"), c["equipment"].eq("Flatbed")]).astype(float)
    y = np.log(c["posted_rate"].to_numpy())
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    c["level"] = y - X @ beta
    return c.groupby("date").agg(level=("level", "mean"),
                                 market_index=("market_index", "mean"),
                                 quote_signal=("quote_signal", "mean"))


def fig_market(train: pd.DataFrame, val: pd.DataFrame, keep: pd.Series) -> None:
    d = daily_level(train, keep)
    v = val.groupby("date")[["market_index", "quote_signal"]].mean()

    t = (d.index - d.index[0]).days.to_numpy() / 365
    quarter_ramp = d.index.month.isin([3, 6, 9, 12]) * d.index.day / 30
    A = np.column_stack([np.ones(len(d)), d["market_index"], t, quarter_ramp])
    beta = np.linalg.lstsq(A, d["level"], rcond=None)[0]
    fitted = A @ beta
    r2 = 1 - np.var(d["level"] - fitted) / np.var(d["level"])

    section("Daily price level")
    print(f"daily level ~ market_index + trend + quarter-end ramp: R2={r2:.3f}")
    print(f"  +0.1 market_index -> {np.expm1(0.1 * beta[1]):+.2%} rate; "
          f"trend {np.expm1(beta[2]):+.1%}/yr; quarter-end ramp reaches {np.expm1(beta[3]):+.1%} by month end")
    dow = pd.concat([d["market_index"], v["market_index"]])
    print("market_index by weekday (Mon..Sun):",
          dow.groupby(dow.index.dayofweek).mean().round(3).tolist())

    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(d.index, d["market_index"], color=BLUE, linewidth=1.2, label="Train (Jan-Oct)")
    ax.plot(v.index, v["market_index"], color=ORANGE, linewidth=1.2, label="Validation (Nov-Dec)")
    ax.set(ylabel="Daily mean market_index",
           title="market_index: seasonal hump plus a 7-day cycle (peaks Thursday)")
    ax.legend(loc="upper right")
    save(fig, "03_market_index.png")

    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(d.index, d["level"], color=GRAY, linewidth=1.2, label="Observed daily level")
    ax.plot(d.index, fitted, color=BLUE, linewidth=1.6,
            label=f"market_index + trend + quarter-end ramp (R²={r2:.2f})")
    for m in (3, 6, 9):
        ax.axvspan(pd.Timestamp(2025, m, 1), pd.Timestamp(2025, m + 1, 1), color=ORANGE, alpha=0.08)
    ax.set(ylabel="Mean log-rate residual",
           title="Daily rate level is explained by market_index, a trend, and a quarter-end ramp")
    ax.text(pd.Timestamp(2025, 3, 3), ax.get_ylim()[1] * 0.85, "quarter-end months shaded",
            color=MUTED, fontsize=9)
    ax.legend(loc="lower right")
    save(fig, "04_daily_level.png")

    section("quote_signal drift")
    print(f"std of daily mean quote_signal: train={d['quote_signal'].std():.3f}, "
          f"validation={v['quote_signal'].std():.3f}")
    print(f"corr(daily quote_signal, unexplained daily level) in train: "
          f"{d['quote_signal'].corr(d['level'] - A[:, :3] @ np.linalg.lstsq(A[:, :3], d['level'], rcond=None)[0]):.2f}")

    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(d.index, d["quote_signal"], color=BLUE, linewidth=1.2, label="Train (Jan-Oct)")
    ax.plot(v.index, v["quote_signal"], color=ORANGE, linewidth=1.2, label="Validation (Nov-Dec)")
    ax.set(ylabel="Daily mean quote_signal",
           title="quote_signal: daily swings track quarter-end in train, then go flat in validation")
    ax.legend(loc="upper right")
    save(fig, "05_quote_signal_drift.png")


def fig_geography(train: pd.DataFrame, keep: pd.Series) -> None:
    raw = clean(train).loc[keep]
    # City effects relative to a model WITHOUT latitude, so geography is visible.
    log_d = np.log(raw["distance"])
    X = np.column_stack([np.ones(len(raw)), log_d, log_d**2,
                         raw["weight"].fillna(raw["weight"].median()) / 1e4,
                         raw["equipment"].eq("Reefer"), raw["equipment"].eq("Flatbed"),
                         raw.groupby("date")["market_index"].transform("mean"),
                         (raw["date"] - raw["date"].min()).dt.days / 365,
                         raw["date"].dt.month.isin([3, 6, 9, 12]) * raw["date"].dt.day / 30]).astype(float)
    y = np.log(raw["posted_rate"].to_numpy())
    r = pd.Series(y - X @ np.linalg.lstsq(X, y, rcond=None)[0], index=raw.index)
    city = pd.DataFrame({
        "pickup_effect": r.groupby(raw["pickup"]).mean(),
        "delivery_effect": r.groupby(raw["delivery"]).mean(),
        "lat": raw.groupby("pickup")["pickup_lat"].first(),
    })

    section("City effects")
    print(f"pickup vs delivery effect corr: {city['pickup_effect'].corr(city['delivery_effect']):.2f}; "
          f"corr with latitude: {city['pickup_effect'].corr(city['lat']):.2f}; "
          f"spread {city['pickup_effect'].min():+.3f} to {city['pickup_effect'].max():+.3f}")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.scatter(city["lat"], np.expm1(city["pickup_effect"]) * 100, s=36, color=BLUE,
               edgecolor="white", linewidth=1)
    for name in ["Dallas", "Houston", "Syracuse", "Albany", "Lexington", "Fort Wayne"]:
        ax.annotate(name, (city.loc[name, "lat"], np.expm1(city.loc[name, "pickup_effect"]) * 100),
                    xytext=(5, 3), textcoords="offset points", fontsize=8, color=MUTED)
    ax.axhline(0, color=GRAY, linewidth=1)
    ax.set(xlabel="City latitude (as given in data)", ylabel="Pickup-city rate premium (%)",
           title="City premiums are small (±3%) and follow geography")
    ax.grid(axis="x", visible=False)
    save(fig, "06_city_effects.png")


def main() -> None:
    train, val = load_train(), load_validation()
    summarize(train, val)
    keep = ~fig_outliers(train)
    fig_weight(train, val)
    fig_market(train, val, keep)
    fig_geography(train, keep)


if __name__ == "__main__":
    main()
