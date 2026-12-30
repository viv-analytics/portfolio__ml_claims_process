"""Claim severity in three parts: standard amounts, ordinary claims, large claims.

* Four fixed amounts make up 40% of the claims. They look like flat-rate
  settlements, so they get a probability, not a regression.
* Ordinary claims up to a cap follow a Gamma GLM.
* The part above the cap is too rare to predict per policy. It is spread evenly
  over all claims, and its tail is described by a generalised Pareto distribution.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import genpareto
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import GammaRegressor, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from claims.data import CATEGORICAL, FEATURES, NUMERIC

STANDARD = (1204.00, 1128.12, 1172.00, 1128.00)
CAP = 20_000


def is_standard(amount) -> np.ndarray:
    return np.isin(np.round(np.asarray(amount, float), 2), STANDARD)


def _prep():
    splines = SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant")
    return ColumnTransformer([("n", splines, NUMERIC), ("c", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
                             sparse_threshold=0)


@dataclass
class SeverityModel:
    """Expected cost per claim = p · standard + (1 - p) · ordinary + excess load."""

    alpha: float = 0.01
    cap: float = CAP

    def fit(self, claims: pd.DataFrame):
        amount = claims["ClaimAmount"].to_numpy()
        std = is_standard(amount)
        self.standard_mean_ = amount[std].mean()
        self.choice_ = make_pipeline(_prep(), LogisticRegression(C=0.1, max_iter=3000)).fit(claims[FEATURES], std)
        capped = np.minimum(amount, self.cap)
        self.body_ = make_pipeline(_prep(), GammaRegressor(alpha=self.alpha, max_iter=3000))
        self.body_.fit(claims.loc[~std, FEATURES], capped[~std])
        self.excess_ = np.maximum(amount - self.cap, 0).mean()
        self.factor_ = 1.0
        self.factor_ = capped.sum() / self.predict_capped(claims).sum()
        return self

    def predict_capped(self, X: pd.DataFrame) -> np.ndarray:
        p = self.choice_.predict_proba(X[FEATURES])[:, 1]
        return self.factor_ * (p * self.standard_mean_ + (1 - p) * self.body_.predict(X[FEATURES]))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_capped(X) + self.excess_


def cross_predict(claims: pd.DataFrame, policies: pd.DataFrame | None = None) -> np.ndarray:
    """Out-of-fold expected cost per claim, for the claims or for given policies."""
    target = claims if policies is None else policies
    out = np.zeros(len(target))
    for fold in sorted(target["fold"].unique()):
        model = SeverityModel().fit(claims[claims["fold"] != fold])
        rows = (target["fold"] == fold).to_numpy()
        out[rows] = model.predict(target[rows])
    return out


def tail_table(amounts, thresholds=(5_000, 10_000, 20_000, 50_000), n_boot: int = 200, seed: int = 0):
    """Generalised Pareto fit above several thresholds, with bootstrap interval for the shape.

    With a shape of 1 or more the mean is infinite. Near 1 the average cost of a
    large claim cannot be estimated from the data.
    """
    x, rng, rows = np.asarray(amounts, float), np.random.default_rng(seed), []
    for u in thresholds:
        e = x[x > u] - u
        shape, _, scale = genpareto.fit(e, floc=0)
        draws = [genpareto.fit(rng.choice(e, len(e)), floc=0)[0] for _ in range(n_boot)]
        low, high = np.percentile(draws, [2.5, 97.5])
        q = u + genpareto.ppf(0.9, shape, scale=scale)
        rows.append({"threshold": u, "claims": len(e), "shape": shape, "low": low, "high": high, "scale": scale,
                     "90% of claims above it are below": q})
    return pd.DataFrame(rows).set_index("threshold")


def upper_limits(claims: pd.DataFrame, level: float = 0.9) -> pd.DataFrame:
    """Upper cost limit per claim that holds for a share `level` of new claims.

    Split conformal prediction with the package pyconformal. A quantile model is
    trained on three folds, shifted on a fourth, and applied to the fifth. The
    guarantee needs no distribution, only that old and new claims are
    exchangeable. It holds on average over claims, not for every risk group.
    """
    from lightgbm import LGBMRegressor
    from pyconformal import ConformalizedQuantileRegressor

    log_amount = np.log(claims["ClaimAmount"].to_numpy())
    folds = sorted(claims["fold"].unique())
    out = pd.DataFrame(index=claims.index, columns=["model", "conformal", "constant"], dtype=float)
    for i, fold in enumerate(folds):
        cal = (claims["fold"] == folds[(i + 1) % len(folds)]).to_numpy()
        test = (claims["fold"] == fold).to_numpy()
        train = ~cal & ~test
        model = LGBMRegressor(objective="quantile", alpha=level, n_estimators=150, learning_rate=0.05, num_leaves=8,
                              min_child_samples=100, random_state=0, verbose=-1, n_jobs=2)
        model.fit(claims.loc[train, FEATURES], log_amount[train])
        q_cal, q_test = (model.predict(claims.loc[m, FEATURES]) for m in (cal, test))

        def pair(q):  # no lower limit, so the whole error budget goes to the upper side
            return np.column_stack([np.full(len(q), -1e6), q])

        cqr = ConformalizedQuantileRegressor(alpha=1 - level).calibrate(quantiles=pair(q_cal), y=log_amount[cal])
        out.loc[test, "model"] = np.exp(q_test)
        out.loc[test, "conformal"] = np.exp(np.asarray(cqr.predict_interval(quantiles=pair(q_test)))[:, 1])
        out.loc[test, "constant"] = np.exp(np.quantile(log_amount[train | cal], level))
    return out
