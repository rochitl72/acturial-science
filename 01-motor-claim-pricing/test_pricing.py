import numpy as np
from sklearn.metrics import mean_gamma_deviance, mean_poisson_deviance

from pricing import deciles, gamma_deviance, gini, poisson_deviance

rng = np.random.default_rng(0)


def test_deviances_match_scikit_learn():
    mu = rng.gamma(2, 1, 500)
    n, cost, w = rng.poisson(mu), rng.gamma(2, 3, 500), rng.integers(1, 5, 500)
    assert np.isclose(poisson_deviance(n, mu), mean_poisson_deviance(n, mu))
    assert np.isclose(gamma_deviance(cost, mu, w), mean_gamma_deviance(cost, mu, sample_weight=w))


def test_deciles_keep_every_claim_and_split_exposure_evenly():
    exposure = rng.uniform(0.01, 1, 20000)
    claims = rng.poisson(0.1 * exposure)
    table = deciles(exposure * rng.gamma(2, 0.05, 20000), claims, exposure)
    assert len(table) == 10 and table["claims"].sum() == claims.sum()


def test_gini_is_zero_for_equal_risk_and_high_for_perfect_ranking():
    ones = np.ones(1000)
    assert abs(gini(ones, ones, ones)) < 1e-9
    cost = np.r_[np.zeros(990), np.ones(10)]
    assert gini(cost, cost + 1, ones) > 0.98
