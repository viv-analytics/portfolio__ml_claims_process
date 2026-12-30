"""Claim frequency: Poisson models for claims per year of exposure.

The target is Claims / Exposure with Exposure as weight. This is the same
likelihood as a count model with log(Exposure) as offset. Exposure is never a
feature: its value is unknown when a policy is priced.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from claims.data import CATEGORICAL, FEATURES, NUMERIC, SEED


def linear_glm():
    prep = ColumnTransformer([("n", StandardScaler(), NUMERIC),
                              ("c", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return make_pipeline(prep, PoissonRegressor(alpha=1e-5, max_iter=1000, solver="newton-cholesky"))


def spline_glm():
    """GLM with a smooth curve per numeric feature. Still one table of factors."""
    splines = SplineTransformer(n_knots=7, degree=3, knots="quantile", extrapolation="constant")
    prep = ColumnTransformer([("n", splines, NUMERIC),
                              ("c", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)], sparse_threshold=0)
    return make_pipeline(prep, PoissonRegressor(alpha=1e-5, max_iter=1000, solver="newton-cholesky"))


class BoostedPoisson:
    """LightGBM. The number of trees comes from a validation part of the training data."""

    def __init__(self, seed: int = SEED, n_jobs: int = 2):
        self.seed, self.n_jobs = seed, n_jobs

    def _new(self, n):
        return LGBMRegressor(objective="poisson", n_estimators=n, learning_rate=0.1, num_leaves=16,
                             min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                             reg_lambda=5, random_state=self.seed, n_jobs=self.n_jobs, verbose=-1)

    def fit(self, X, rate, weight):
        inner = np.random.default_rng(self.seed).random(len(X)) < 0.15
        probe = self._new(800).fit(
            X[~inner], rate[~inner], sample_weight=weight[~inner],
            eval_set=[(X[inner], rate[inner])], eval_sample_weight=[weight[inner]],
            callbacks=[early_stopping(30, verbose=False), log_evaluation(0)])
        self.model = self._new(probe.best_iteration_).fit(X, rate, sample_weight=weight)
        return self

    def predict(self, X):
        return self.model.predict(X)


MODELS = {"Linear GLM": linear_glm, "Spline GLM": spline_glm, "LightGBM": BoostedPoisson}


def fit_model(name: str, train: pd.DataFrame):
    rate = (train["Claims"] / train["Exposure"]).to_numpy()
    weight = train["Exposure"].to_numpy()
    model = MODELS[name]()
    if name == "LightGBM":
        return model.fit(train[FEATURES], rate, weight)
    return model.fit(train[FEATURES], rate, poissonregressor__sample_weight=weight)


def balance(pred: np.ndarray, claims: np.ndarray, exposure: np.ndarray) -> float:
    """Factor that makes predicted and actual claims agree on the given data."""
    return claims.sum() / (pred * exposure).sum()


def cross_predict(name: str, df: pd.DataFrame, seeds: int = 1) -> np.ndarray:
    """Out-of-fold claim frequency per year. The balance factor uses training data only."""
    out = np.zeros(len(df))
    for fold in sorted(df["fold"].unique()):
        test = (df["fold"] == fold).to_numpy()
        train = df[~test]
        if name == "Average":
            out[test] = train["Claims"].sum() / train["Exposure"].sum()
            continue
        model = fit_model(name, train)
        factor = balance(model.predict(train[FEATURES]), train["Claims"].to_numpy(), train["Exposure"].to_numpy())
        out[test] = factor * model.predict(df.loc[test, FEATURES])
    return out


def recalibrate(pred: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """Isotonic recalibration of out-of-fold predictions, fitted on the other folds.

    Afterwards each price level should pay for its own claims (auto-calibration).
    """
    out = np.zeros(len(df))
    rate, weight = (df["Claims"] / df["Exposure"]).to_numpy(), df["Exposure"].to_numpy()
    for fold in sorted(df["fold"].unique()):
        test = (df["fold"] == fold).to_numpy()
        iso = IsotonicRegression(out_of_bounds="clip").fit(pred[~test], rate[~test], sample_weight=weight[~test])
        floor = weight[~test] @ rate[~test] / weight[~test].sum() / 20
        out[test] = np.maximum(iso.predict(pred[test]), floor)
    return out
