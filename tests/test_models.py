import numpy as np
import pytest

from claims import frequency as fr
from claims import severity as sv


@pytest.mark.parametrize("name", ["Linear GLM", "Spline GLM", "LightGBM"])
def test_frequency_finds_the_built_in_effect(policies, name):
    pred = fr.cross_predict(name, policies)
    n, v = policies["Claims"].to_numpy(), policies["Exposure"].to_numpy()
    assert (pred * v).sum() == pytest.approx(n.sum(), rel=0.03)
    truth = 0.3 * np.exp(0.02 * (policies["BonusMalus"] - 85))
    assert np.corrcoef(pred, truth)[0, 1] > 0.9


def test_frequency_does_not_use_exposure():
    assert "Exposure" not in fr.FEATURES


def test_severity_reproduces_the_total_cost(claims):
    model = sv.SeverityModel().fit(claims)
    assert model.predict(claims).sum() == pytest.approx(claims["ClaimAmount"].sum())


def test_standard_amounts():
    assert sv.is_standard([1204.0, 1128.12, 1204.01]).tolist() == [True, True, False]


def test_upper_limits_hold_on_unseen_claims(claims):
    limits = sv.upper_limits(claims, 0.9)
    covered = (claims["ClaimAmount"] <= limits["conformal"]).mean()
    assert covered == pytest.approx(0.9, abs=0.025)


def test_conformal_shift_matches_the_definition():
    """The package must return the order statistic ceil((n + 1) · level) of the scores."""
    from pyconformal import ConformalizedQuantileRegressor

    rng = np.random.default_rng(3)
    y, upper = rng.normal(size=499), np.zeros(499)
    box = np.column_stack([np.full(499, -1e6), upper])
    cqr = ConformalizedQuantileRegressor(alpha=0.1).calibrate(quantiles=box, y=y)
    shift = np.asarray(cqr.predict_interval(quantiles=box[:1]))[0, 1]
    assert shift == pytest.approx(np.sort(y - upper)[int(np.ceil(500 * 0.9)) - 1])


def test_tail_shape_of_a_known_distribution():
    from scipy.stats import genpareto

    x = 1000 + genpareto.rvs(0.5, scale=1000, size=5000, random_state=0)
    row = sv.tail_table(x, thresholds=(1000,), n_boot=50).iloc[0]
    assert row["low"] < 0.5 < row["high"]
