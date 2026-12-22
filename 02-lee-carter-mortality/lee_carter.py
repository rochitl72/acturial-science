"""Lee-Carter mortality model fitted by singular value decomposition, with a backtest."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import t as student_t

HERE = Path(__file__).parent
HOLDOUT = 10


def load():
    """Deaths and exposures as age x year matrices."""
    df = pd.read_csv(HERE / "data/england_wales_males_1961_2011.csv")
    deaths = df.pivot(index="age", columns="year", values="deaths")
    exposure = df.pivot(index="age", columns="year", values="exposure")
    return deaths.to_numpy(), exposure.to_numpy(), deaths.index.to_numpy(), deaths.columns.to_numpy()


def fit(deaths, exposure):
    """Fit log m(x,t) = a(x) + b(x) k(t), with sum b = 1 and sum k = 0."""
    log_m = np.log(deaths / exposure)
    a = log_m.mean(axis=1)
    u, s, vt = np.linalg.svd(log_m - a[:, None], full_matrices=False)
    b = u[:, 0] / u[:, 0].sum()
    k_svd = s[0] * vt[0] * u[:, 0].sum()
    # SVD treats every log rate equally, including ages with few deaths. Lee and Carter's
    # second step moves each k(t) so that modelled deaths equal recorded deaths that year.
    k = np.array([brentq(lambda z: (exposure[:, j] * np.exp(a + b * z)).sum() - deaths[:, j].sum(), -500, 500)
                  for j in range(deaths.shape[1])])
    a = a + b * k.mean()
    k = k - k.mean()
    return {"a": a, "b": b, "k": k, "k_svd": k_svd, "explained": s**2 / (s**2).sum(), "log_m": log_m}


def forecast(k, horizon):
    """Random walk with drift. Returns the centre and standard error for each step ahead."""
    steps = np.diff(k)
    drift, sigma, n = steps.mean(), steps.std(ddof=1), len(steps)
    h = np.arange(1, horizon + 1)
    # h*sigma^2 is future noise; h^2*sigma^2/n is uncertainty about the drift itself.
    return k[-1] + drift * h, sigma * np.sqrt(h + h**2 / n), drift, n - 1


def life_expectancy(m, age=0):
    """Period life expectancy from central death rates at single ages, last age open-ended."""
    m = np.asarray(m)[age:]
    half = np.full(len(m), 0.5)
    if age == 0:
        half[0] = 0.1  # most infant deaths happen soon after birth
    q = np.minimum(m / (1 + (1 - half) * m), 1)
    alive = np.concatenate([[1], np.cumprod(1 - q[:-1])])
    years = alive * (1 - q * (1 - half))
    years[-1] = alive[-1] / m[-1]
    return years.sum()


def backtest(deaths, exposure, n_train, horizon):
    """Fit on the first n_train years and score the next `horizon` years."""
    model = fit(deaths[:, :n_train], exposure[:, :n_train])
    actual = np.log(deaths / exposure)[:, n_train:n_train + horizon]
    centre, se, drift, dof = forecast(model["k"], horizon)
    last = model["log_m"][:, -1]
    # Start from the last observed rates so that a poor fit in the final year is not
    # carried forward, then apply the forecast change in k.
    lc = last[:, None] + model["b"][:, None] * (centre - model["k"][-1])
    frozen = np.repeat(last[:, None], horizon, axis=1)
    half = student_t.ppf(0.975, dof) * model["b"][:, None] * se
    return {"model": model, "actual": actual, "lee_carter": lc, "no_improvement": frozen,
            "inside": np.abs(actual - lc) <= np.abs(half), "drift": drift}


def scores(result, name):
    err = result[name] - result["actual"]
    e0 = [life_expectancy(np.exp(result[name][:, j])) - life_expectancy(np.exp(result["actual"][:, j]))
          for j in range(err.shape[1])]
    e65 = [life_expectancy(np.exp(result[name][:, j]), 65) - life_expectancy(np.exp(result["actual"][:, j]), 65)
           for j in range(err.shape[1])]
    return {"rmse_log_rate": float(np.sqrt((err**2).mean())),
            "mean_abs_pct_error": float(np.abs(np.exp(err) - 1).mean()),
            "life_expectancy_error_final_year": e0[-1], "life_expectancy_65_error_final_year": e65[-1]}


def main():
    deaths, exposure, ages, years = load()
    split = len(years) - HOLDOUT
    bt = backtest(deaths, exposure, split, HOLDOUT)
    m = bt["model"]
    out = {
        "data": {"population": "England and Wales, males", "ages": [int(ages[0]), int(ages[-1])],
                 "years": [int(years[0]), int(years[-1])], "deaths": float(deaths.sum())},
        "fit": {"training_years": [int(years[0]), int(years[split - 1])],
                "variance_explained_first": m["explained"][0], "variance_explained_second": m["explained"][1],
                "drift_per_year": bt["drift"]},
        "backtest": {"test_years": [int(years[split]), int(years[-1])],
                     "lee_carter": scores(bt, "lee_carter"), "no_improvement": scores(bt, "no_improvement"),
                     "interval_coverage_95": float(bt["inside"].mean()),
                     "observed_life_expectancy_final_year": life_expectancy(np.exp(bt["actual"][:, -1])),
                     "observed_life_expectancy_65_final_year": life_expectancy(np.exp(bt["actual"][:, -1]), 65)}}

    # One backtest can be lucky, so repeat it from every starting point with 25+ years of data.
    rows = []
    for n in range(25, len(years) - HOLDOUT + 1):
        r = backtest(deaths, exposure, n, HOLDOUT)
        a, b = scores(r, "lee_carter"), scores(r, "no_improvement")
        rows.append({"last_training_year": int(years[n - 1]), "lee_carter_rmse": a["rmse_log_rate"],
                     "no_improvement_rmse": b["rmse_log_rate"],
                     "lee_carter_e0_error": a["life_expectancy_error_final_year"],
                     "no_improvement_e0_error": b["life_expectancy_error_final_year"],
                     "coverage_95": float(r["inside"].mean())})
    roll = pd.DataFrame(rows)
    roll.round(4).to_csv(HERE / "results/rolling_backtest.csv", index=False)
    out["rolling_backtest"] = {"origins": len(roll), **roll.drop(columns="last_training_year").mean().to_dict(),
                               "origins_where_lee_carter_wins": int((roll.lee_carter_rmse < roll.no_improvement_rmse).sum())}

    # Residuals by birth year show what a model with only age and period terms misses.
    full = fit(deaths, exposure)
    resid = full["log_m"] - (full["a"][:, None] + full["b"][:, None] * full["k"])
    cohort = (years[None, :] - ages[:, None])
    use = (ages[:, None] >= 40) & (ages[:, None] <= 90) & np.ones_like(cohort, bool)
    by_cohort = pd.Series(resid[use]).groupby(cohort[use]).agg(["mean", "size"])
    by_cohort = by_cohort[by_cohort["size"] >= 20]["mean"]
    out["cohort_residual"] = {"most_overpredicted_birth_year": int(by_cohort.idxmin()),
                              "mean_log_residual": float(by_cohort.min())}
    out["full_fit"] = {"variance_explained_first": full["explained"][0]}
    pd.DataFrame({"age": ages, "a": full["a"], "b": full["b"]}).round(6).to_csv(HERE / "results/age_parameters.csv", index=False)
    pd.DataFrame({"year": years, "k": full["k"]}).round(4).to_csv(HERE / "results/period_index.csv", index=False)
    (HERE / "results/metrics.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    plot(bt, years, split, ages, by_cohort)
    print(json.dumps(out, indent=2, default=float))
    print(roll.round(3).to_string())


def plot(bt, years, split, ages, by_cohort):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    k = bt["model"]["k"]
    centre, se, _, dof = forecast(k, HOLDOUT)
    half = student_t.ppf(0.975, dof) * se
    ax[0].plot(years[:split], k, color="#1F5A8A", label="Fitted")
    ax[0].plot(years[split:], centre, color="#C4581A", ls="--", label="Forecast")
    ax[0].fill_between(years[split:], centre - half, centre + half, color="#C4581A", alpha=0.2, lw=0, label="95% interval")
    ax[0].set(xlabel="Year", ylabel="Mortality index k(t)", title="Index and 10-year forecast")
    ax[0].legend(frameon=False)
    ax[1].plot(ages, np.exp(bt["actual"][:, -1]), color="black", lw=1.6, label="Observed 2011")
    ax[1].plot(ages, np.exp(bt["lee_carter"][:, -1]), color="#C4581A", ls="--", label="Lee-Carter forecast")
    ax[1].plot(ages, np.exp(bt["no_improvement"][:, -1]), color="0.55", ls=":", label="2001 rates unchanged")
    ax[1].set_yscale("log")
    ax[1].set(xlabel="Age", ylabel="Death rate (log scale)", title="Death rates in 2011")
    ax[1].legend(frameon=False)
    ax[2].plot(by_cohort.index, 100 * (np.exp(by_cohort) - 1), color="#1F5A8A")
    ax[2].axhline(0, color="0.45", lw=1, ls="--")
    ax[2].set(xlabel="Year of birth", ylabel="Observed minus fitted rate (%)", title="Pattern left over by birth year")
    fig.savefig(HERE / "results/lee_carter.png", dpi=200)


if __name__ == "__main__":
    main()
