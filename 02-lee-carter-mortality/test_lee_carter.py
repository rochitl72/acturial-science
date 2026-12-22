import numpy as np

from lee_carter import fit, forecast, life_expectancy, load


def test_recovers_known_parameters():
    ages, years = 60, 30
    a = np.linspace(-7, -1, ages)
    b = np.linspace(2, 0.5, ages)
    b /= b.sum()
    k = np.linspace(20, -20, years)
    exposure = np.full((ages, years), 1e5)
    m = fit(exposure * np.exp(a[:, None] + b[:, None] * k), exposure)
    assert np.allclose(m["a"], a) and np.allclose(m["b"], b) and np.allclose(m["k"], k)
    assert np.isclose(m["explained"][0], 1)


def test_fitted_deaths_match_recorded_deaths_each_year():
    deaths, exposure, _, _ = load()
    m = fit(deaths, exposure)
    fitted = exposure * np.exp(m["a"][:, None] + m["b"][:, None] * m["k"])
    assert np.allclose(fitted.sum(axis=0), deaths.sum(axis=0))
    assert np.isclose(m["b"].sum(), 1) and np.isclose(m["k"].sum(), 0, atol=1e-8)


def test_straight_line_index_is_continued():
    centre, se, drift, _ = forecast(np.arange(10.0), 3)
    assert np.allclose(centre, [10, 11, 12]) and np.allclose(se, 0) and drift == 1


def test_life_expectancy_with_constant_force():
    assert np.isclose(life_expectancy(np.full(101, 0.05)), 20, rtol=0.005)
