"""A small synthetic portfolio with known rates. The tests need no download."""

import numpy as np
import pandas as pd
import pytest

from claims.data import build_policies, claims_table, clean

BLOCK = 300


def make_tables(n=12_000, seed=0):
    """Policies with a leading block of claims without amounts, like in the published file."""
    rng = np.random.default_rng(seed)
    freq = pd.DataFrame({
        "IDpol": np.arange(1, n + 1),
        "Exposure": rng.uniform(0.1, 1.1, n),
        "VehPower": rng.integers(4, 12, n),
        "VehAge": rng.integers(0, 20, n),
        "DrivAge": rng.integers(18, 85, n),
        "BonusMalus": rng.integers(50, 120, n),
        "Density": rng.integers(1, 5000, n),
        "VehBrand": rng.choice(["B1", "B2"], n),
        "VehGas": rng.choice(["Diesel", "Regular"], n),
        "Region": rng.choice(["R1", "R2", "R3"], n),
    })
    rate = 0.3 * np.exp(0.02 * (freq["BonusMalus"] - 85))
    count = rng.poisson(rate * freq["Exposure"].clip(upper=1))
    count[BLOCK] = 0
    ids = np.repeat(freq["IDpol"], count)
    amount = np.where(rng.random(len(ids)) < 0.4, 1204.0, rng.gamma(1.0, 2000, len(ids)) + 1)
    sev = pd.DataFrame({"IDpol": ids.to_numpy(), "ClaimAmount": amount})
    sev = sev[sev["IDpol"] > BLOCK]
    freq["ClaimNb"] = np.where(np.arange(n) < BLOCK, 1, count)
    return freq, sev


@pytest.fixture(scope="session")
def tables():
    return make_tables()


@pytest.fixture(scope="session")
def policies(tables):
    return clean(build_policies(*tables))


@pytest.fixture(scope="session")
def claims(policies, tables):
    return claims_table(policies, tables[1])
