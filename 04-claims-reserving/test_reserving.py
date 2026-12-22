import numpy as np

from reserving import lognormal_interval, mack, upper

# Taylor and Ashe (1983), the triangle used in Mack's 1993 paper.
INCREMENTAL = [
    [357848, 766940, 610542, 482940, 527326, 574398, 146342, 139950, 227229, 67948],
    [352118, 884021, 933894, 1183289, 445745, 320996, 527804, 266172, 425046],
    [290507, 1001799, 926219, 1016654, 750816, 146923, 495992, 280405],
    [310608, 1108250, 776189, 1562400, 272482, 352053, 206286],
    [443160, 693190, 991983, 769488, 504851, 470639],
    [396132, 937085, 847498, 805037, 705960],
    [440832, 847631, 1131398, 1063269],
    [359480, 1061648, 1443370],
    [376686, 986608],
    [344014],
]


def test_reproduces_macks_published_result():
    tri = np.full((10, 10), np.nan)
    for i, row in enumerate(INCREMENTAL):
        tri[i, : len(row)] = np.cumsum(row)
    fit = mack(tri)
    assert round(fit["reserve"] / 1000) == 18681
    assert round(fit["se"] / 1000) == 2447


def test_upper_hides_every_later_payment():
    assert np.isfinite(upper(np.ones((10, 10)))).sum() == 55


def test_interval_has_the_right_probability():
    lo, hi = lognormal_interval(100, 30, 0.75)
    s2 = np.log1p(0.09)
    draws = np.random.default_rng(0).lognormal(np.log(100) - s2 / 2, np.sqrt(s2), 200_000)
    assert abs(np.mean((draws > lo) & (draws < hi)) - 0.75) < 0.005
