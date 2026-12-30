"""Evaluation of rates: deviance, its decomposition, calibration by group, lift."""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


def poisson_deviance(claims, exposure, freq) -> float:
    """Mean Poisson deviance per year of exposure."""
    y, mu = np.asarray(claims, float), np.asarray(freq, float) * np.asarray(exposure, float)
    log_term = np.zeros_like(y)
    pos = y > 0
    log_term[pos] = y[pos] * np.log(y[pos] / mu[pos])
    return 2 * float(np.sum(log_term - y + mu) / np.sum(exposure))


def gamma_deviance(y, mu, weight=None) -> float:
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return 2 * float(np.average(np.log(mu / y) + y / mu - 1, weights=weight))


def explained(claims, exposure, freq, reference) -> float:
    """Share of the Poisson deviance explained, compared with the average frequency."""
    return 1 - poisson_deviance(claims, exposure, freq) / poisson_deviance(claims, exposure, reference)


def decompose(claims, exposure, freq) -> dict:
    """Split the deviance: score = miscalibration - discrimination + uncertainty.

    Uses the isotonic recalibration of the predictions on the same data. A model
    with miscalibration 0 cannot be improved by changing its price levels.
    """
    claims, exposure = np.asarray(claims, float), np.asarray(exposure, float)
    average = np.full(len(claims), claims.sum() / exposure.sum())
    iso = IsotonicRegression().fit_transform(freq, claims / exposure, sample_weight=exposure)
    iso = np.maximum(iso, 1e-9)
    score, best, unc = (poisson_deviance(claims, exposure, f) for f in (freq, iso, average))
    return {"score": score, "miscalibration": score - best, "discrimination": unc - best, "uncertainty": unc}


def weighted_groups(score, weight, n_groups: int = 10) -> np.ndarray:
    """Group numbers 0..n-1 with equal exposure, lowest score first."""
    order = np.argsort(np.asarray(score), kind="stable")
    share = np.cumsum(np.asarray(weight, float)[order]) / np.sum(weight)
    group = np.empty(len(order), int)
    group[order] = np.minimum((share * n_groups).astype(int), n_groups - 1)
    return group


def lift_table(actual, exposure, pred, score=None, n_groups: int = 10, n_boot: int = 300, seed: int = 0):
    """Actual and predicted rate per group, with a bootstrap interval over policies.

    `score` sorts the policies. By default that is the prediction itself.
    """
    actual, exposure, pred = (np.asarray(v, float) for v in (actual, exposure, pred))
    group = weighted_groups(pred if score is None else score, exposure, n_groups)
    rng, rows = np.random.default_rng(seed), []
    for g in range(n_groups):
        a, e, p = actual[group == g], exposure[group == g], pred[group == g]
        n = len(a)
        draws = []
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            draws.append(a[i].sum() / e[i].sum())
        low, high = np.percentile(draws, [2.5, 97.5])
        rows.append({"group": g + 1, "predicted": (p * e).sum() / e.sum(), "actual": a.sum() / e.sum(),
                     "low": low, "high": high, "exposure": e.sum()})
    return pd.DataFrame(rows).set_index("group")


def gini(actual, exposure, pred) -> float:
    """Gini index of the ranking: 0 for a random order, higher is better."""
    order = np.argsort(-np.asarray(pred), kind="stable")
    x = np.concatenate([[0], np.cumsum(np.asarray(exposure, float)[order])])
    y = np.concatenate([[0], np.cumsum(np.asarray(actual, float)[order])])
    return float(2 * np.trapezoid(y / y[-1], x / x[-1]) - 1)


def paired_bootstrap(claims, exposure, freqs: dict, reference: str, n_boot: int = 300, seed: int = 0):
    """Share of deviance explained per model, with interval, resampling policies."""
    claims, exposure = np.asarray(claims, float), np.asarray(exposure, float)
    parts = {}
    for name, f in freqs.items():
        mu = np.asarray(f, float) * exposure
        term = np.where(claims > 0, claims * np.log(np.maximum(claims, 1) / mu), 0) - claims + mu
        parts[name] = term
    rng, draws = np.random.default_rng(seed), []
    names = [n for n in freqs if n != reference]
    for _ in range(n_boot):
        w = rng.poisson(1, len(claims))
        ref = w @ parts[reference]
        draws.append([1 - w @ parts[n] / ref for n in names])
    draws = np.array(draws)
    ref = parts[reference].sum()
    table = pd.DataFrame({"explained": [1 - parts[n].sum() / ref for n in names],
                          "low": np.percentile(draws, 2.5, axis=0),
                          "high": np.percentile(draws, 97.5, axis=0)}, index=names)
    return table, pd.DataFrame(draws, columns=names)
