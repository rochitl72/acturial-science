import numpy as np
import pytest

from thiele import Basis, Policy, exact_reserve, premium, solve


@pytest.mark.parametrize("maturity", [0, 100_000])
def test_matches_textbook_formula_when_mortality_is_constant(maturity):
    """With constant mu every value has an elementary closed form, independent of quad()."""
    mu, basis, policy = 0.02, Basis(A=0.02, B=0), Policy(maturity=maturity)
    r = basis.delta + mu

    def annuity(n):
        return (1 - np.exp(-r * n)) / r

    def benefits(n):
        return 100_000 * mu * annuity(n) + maturity * np.exp(-r * n)

    p = benefits(20) / annuity(20)
    assert np.isclose(premium(policy, basis), p)
    t, v = solve(policy, basis, p, 12)
    assert np.allclose(v, [benefits(20 - s) - p * annuity(20 - s) for s in t], atol=1e-5)


def test_reserve_starts_at_zero_and_ends_at_maturity_value():
    policy, basis = Policy(), Basis()
    _, v = solve(policy, basis, premium(policy, basis), 12)
    assert abs(v[0]) < 1e-5 and v[-1] == policy.maturity


@pytest.mark.parametrize("method,order", [("euler", 1), ("rk4", 4)])
def test_order_of_convergence(method, order):
    policy, basis = Policy(), Basis()
    p = premium(policy, basis)
    err = [abs(solve(policy, basis, p, m, method)[1][10 * m] - exact_reserve(policy, basis, p, 10)) for m in (2, 4)]
    assert np.isclose(np.log2(err[0] / err[1]), order, atol=0.1)


def test_survival_agrees_with_published_table():
    """Standard Ultimate Survival Model: l(20) = 100,000 and l(40) = 99,338.3."""
    assert np.isclose(100_000 * Basis().survival(20, 20), 99_338.3, atol=0.1)
