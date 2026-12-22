"""Life policy reserves from Thiele's differential equation, by Euler and Runge-Kutta."""
import json
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad

HERE = Path(__file__).parent


@dataclass(frozen=True)
class Basis:
    """Makeham mortality mu(x) = A + B c^x and a constant yearly interest rate.

    The defaults are the Standard Ultimate Survival Model of Dickson, Hardy and Waters,
    "Actuarial Mathematics for Life Contingent Risks".
    """
    A: float = 0.00022
    B: float = 2.7e-6
    c: float = 1.124
    interest: float = 0.05
    mortality_factor: float = 1.0

    @property
    def delta(self):
        return np.log1p(self.interest)

    def mu(self, x):
        return self.mortality_factor * (self.A + self.B * self.c**x)

    def survival(self, x, t):
        """Probability that a life aged x survives t years."""
        g = self.A * t + self.B * self.c**x * np.expm1(t * np.log(self.c)) / np.log(self.c)
        return np.exp(-self.mortality_factor * g)


@dataclass(frozen=True)
class Policy:
    """Sum assured paid on death; `maturity` paid on survival. Premiums are continuous."""
    age: float = 40
    term: float = 20
    death_benefit: float = 100_000
    maturity: float = 100_000


def values(policy, basis, t):
    """Expected present value at time t of benefits, and of a premium of 1 a year."""
    x, n = policy.age + t, policy.term - t
    discount = lambda s: np.exp(-basis.delta * s) * basis.survival(x, s)
    tol = dict(epsabs=1e-13, epsrel=1e-13)
    death = quad(lambda s: discount(s) * basis.mu(x + s), 0, n, **tol)[0]
    annuity = quad(discount, 0, n, **tol)[0]
    return policy.death_benefit * death + policy.maturity * discount(n), annuity


def premium(policy, basis):
    """Equivalence principle: premiums and benefits have equal value at the start."""
    benefits, annuity = values(policy, basis, 0)
    return benefits / annuity


def exact_reserve(policy, basis, p, t):
    """Prospective reserve: value of future benefits less future premiums."""
    benefits, annuity = values(policy, basis, t)
    return benefits - p * annuity


def solve(policy, basis, p, steps_per_year, method="rk4"):
    """Integrate Thiele's equation backwards from the known value at maturity.

        dV/dt = delta V + P - mu (S - V)
    """
    n = round(policy.term * steps_per_year)
    h = policy.term / n
    t = np.linspace(0, policy.term, n + 1)
    v = np.empty(n + 1)
    v[-1] = policy.maturity
    slope = lambda s, y: basis.delta * y + p - basis.mu(policy.age + s) * (policy.death_benefit - y)
    for i in range(n, 0, -1):
        s, y = t[i], v[i]
        k1 = slope(s, y)
        if method == "euler":
            v[i - 1] = y - h * k1
        else:
            k2 = slope(s - h / 2, y - h / 2 * k1)
            k3 = slope(s - h / 2, y - h / 2 * k2)
            k4 = slope(s - h, y - h * k3)
            v[i - 1] = y - h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, v


def convergence(policy, basis, p):
    rows = []
    for m in (1, 2, 4, 8, 16, 32):
        row = {"steps_per_year": m}
        for method in ("euler", "rk4"):
            t, v = solve(policy, basis, p, m, method)
            exact = np.array([exact_reserve(policy, basis, p, s) for s in t[:: m]])
            row[method + "_max_error"] = np.abs(v[:: m] - exact).max()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    basis = Basis()
    products = {"endowment": Policy(), "term": Policy(maturity=0)}
    out = {"policy": "age 40, 20 years, sum assured 100,000, continuous premium", "interest": basis.interest}
    curves = {}
    for name, policy in products.items():
        p = premium(policy, basis)
        conv = convergence(policy, basis, p)
        conv.to_csv(HERE / f"results/convergence_{name}.csv", index=False, float_format="%.4g")
        order = lambda col: float(np.log2(conv[col].iloc[1] / conv[col].iloc[2]))
        base = exact_reserve(policy, basis, p, 10)
        tests = {"interest 1 point lower": replace(basis, interest=basis.interest - 0.01),
                 "interest 1 point higher": replace(basis, interest=basis.interest + 0.01),
                 "mortality 10% higher": replace(basis, mortality_factor=1.1),
                 "mortality 20% higher": replace(basis, mortality_factor=1.2),
                 "mortality 20% lower": replace(basis, mortality_factor=0.8)}
        stress = {}
        for label, b in tests.items():
            _, v = solve(policy, b, p, 12)  # the premium was fixed at outset and does not change
            stress[label] = {"reserve_at_10": v[120], "change": v[120] - base, "change_pct": 100 * (v[120] / base - 1)}
        t, v = solve(policy, basis, p, 12)
        curves[name] = (t, v, stress)
        out[name] = {"annual_premium": p, "reserve_at_10": base, "peak_reserve": float(v.max()),
                     "peak_time": float(t[v.argmax()]),
                     "euler_max_error_monthly_steps": float(np.abs(solve(policy, basis, p, 12, "euler")[1][::12] - [exact_reserve(policy, basis, p, s) for s in range(21)]).max()),
                     "rk4_max_error_monthly_steps": float(np.abs(v[::12] - [exact_reserve(policy, basis, p, s) for s in range(21)]).max()),
                     "euler_max_error_yearly_steps": conv.euler_max_error[0], "rk4_max_error_yearly_steps": conv.rk4_max_error[0],
                     "euler_observed_order": order("euler_max_error"), "rk4_observed_order": order("rk4_max_error"),
                     "stress": stress}
        print(name, "\n", conv.to_string())
    (HERE / "results/metrics.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(json.dumps(out, indent=2, default=float))
    plot(curves)


def plot(curves):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for a, name in zip(ax, ("endowment", "term")):
        t, v, _ = curves[name]
        a.plot(t, v / 1000, color="#1F5A8A")
        a.set(xlabel="Years since the policy began", ylabel="Reserve (thousands)",
              title=f"{name.capitalize()} policy: reserve", ylim=(0, None))
    conv = pd.read_csv(HERE / "results/convergence_endowment.csv")
    ax[2].loglog(conv.steps_per_year, conv.euler_max_error, "o-", color="#C4581A", label="Euler")
    ax[2].loglog(conv.steps_per_year, conv.rk4_max_error, "s-", color="#1F5A8A", label="Runge-Kutta (RK4)")
    ax[2].set_xticks(conv.steps_per_year, conv.steps_per_year.astype(str))
    ax[2].minorticks_off()
    ax[2].set(xlabel="Steps per year", ylabel="Largest error in reserve", title="Error against the exact reserve")
    ax[2].legend(frameon=False)
    fig.savefig(HERE / "results/reserves.png", dpi=200)


if __name__ == "__main__":
    main()
