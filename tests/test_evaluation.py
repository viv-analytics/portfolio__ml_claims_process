import numpy as np
import pytest
from sklearn.metrics import mean_poisson_deviance

from claims import evaluation as ev


@pytest.fixture
def rates():
    rng = np.random.default_rng(1)
    exposure = rng.uniform(0.1, 1, 20_000)
    freq = rng.choice([0.05, 0.1, 0.3], len(exposure))
    return rng.poisson(freq * exposure).astype(float), exposure, freq


def test_deviance_matches_scikit_learn(rates):
    y, v, f = rates
    assert ev.poisson_deviance(y, v, f) == pytest.approx(mean_poisson_deviance(y / v, f, sample_weight=v))


def test_decomposition_adds_up(rates):
    p = ev.decompose(*rates)
    assert p["score"] == pytest.approx(p["miscalibration"] - p["discrimination"] + p["uncertainty"])


def test_wrong_level_is_miscalibration_only(rates):
    y, v, f = rates
    right, doubled = ev.decompose(y, v, f), ev.decompose(y, v, 2 * f)
    assert doubled["discrimination"] == pytest.approx(right["discrimination"])
    assert doubled["miscalibration"] > 10 * right["miscalibration"]


def test_groups_have_equal_exposure(rates):
    y, v, f = rates
    share = np.bincount(ev.weighted_groups(f, v), weights=v) / v.sum()
    assert np.allclose(share, 0.1, atol=0.001)


def test_gini(rates):
    y, v, f = rates
    assert ev.gini(y, v, f) > 0.2
    assert abs(ev.gini(y, v, np.random.default_rng(2).random(len(y)))) < 0.05
