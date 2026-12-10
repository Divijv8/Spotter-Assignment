"""Candidate models. All are trained on log(posted_rate) and predict dollars.

- RatePerMileBaseline: median $/mile by equipment and distance band.
- LinearMarketModel:   log-linear model of distance, equipment, weight, location,
                       market_index, trend and quarter-end rise.
- GBMModel:            LightGBM on all features, including a time index.
- HybridModel:         LinearMarketModel, then LightGBM on its residual using
                       features with no time position. The linear part carries
                       the trend forward; the trees add non-linear detail.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import GBM_FEATURES, QUOTE_FEATURES, linear_design

TARGET = "posted_rate"
DISTANCE_BANDS = [0, 250, 500, 750, 1000, 1500, 2000, 2500, np.inf]

GBM_PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=1500,
    verbose=-1,
    random_state=7,
)


class RatePerMileBaseline:
    name = "Baseline: median $/mile"

    def fit(self, feat: pd.DataFrame) -> "RatePerMileBaseline":
        band = pd.cut(feat["distance"], DISTANCE_BANDS)
        self.table = (feat[TARGET] / feat["distance"]).groupby(
            [feat["equipment"], band], observed=True).median()
        return self

    def predict(self, feat: pd.DataFrame) -> np.ndarray:
        band = pd.cut(feat["distance"], DISTANCE_BANDS)
        keys = pd.MultiIndex.from_arrays([feat["equipment"], band])
        return self.table.reindex(keys).to_numpy() * feat["distance"].to_numpy()


class LinearMarketModel:
    name = "Linear market model"

    def fit(self, feat: pd.DataFrame) -> "LinearMarketModel":
        self.weight_fill = float(feat["weight"].median())
        X = linear_design(feat, self.weight_fill)
        self.beta = np.linalg.lstsq(X, np.log(feat[TARGET].to_numpy()), rcond=None)[0]
        return self

    def predict_log(self, feat: pd.DataFrame) -> np.ndarray:
        return linear_design(feat, self.weight_fill) @ self.beta

    def predict(self, feat: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(feat))


class GBMModel:
    def __init__(self, use_quote_signal: bool = False):
        self.features = GBM_FEATURES + ["t_years"] + (QUOTE_FEATURES if use_quote_signal else [])
        self.name = "LightGBM" + (" + quote_signal" if use_quote_signal else "")

    def fit(self, feat: pd.DataFrame) -> "GBMModel":
        self.model = lgb.LGBMRegressor(**GBM_PARAMS)
        self.model.fit(feat[self.features], np.log(feat[TARGET]),
                       categorical_feature=["equipment_code"])
        return self

    def predict(self, feat: pd.DataFrame) -> np.ndarray:
        return np.exp(self.model.predict(feat[self.features]))


class HybridModel:
    def __init__(self, use_quote_signal: bool = False):
        self.features = GBM_FEATURES + (QUOTE_FEATURES if use_quote_signal else [])
        self.name = "Hybrid: linear + LightGBM residual" + (" + quote_signal" if use_quote_signal else "")

    def fit(self, feat: pd.DataFrame) -> "HybridModel":
        self.linear = LinearMarketModel().fit(feat)
        residual = np.log(feat[TARGET].to_numpy()) - self.linear.predict_log(feat)
        self.model = lgb.LGBMRegressor(**GBM_PARAMS)
        self.model.fit(feat[self.features], residual, categorical_feature=["equipment_code"])
        return self

    def predict(self, feat: pd.DataFrame) -> np.ndarray:
        return np.exp(self.linear.predict_log(feat) + self.model.predict(feat[self.features]))
