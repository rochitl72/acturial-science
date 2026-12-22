"""Chain-ladder reserving with Mack's standard error, tested on what was later paid."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).parent
MIN_PREMIUM = 1000  # mean net earned premium a year, in thousands of dollars
LINES = {"ppauto": "Private motor", "comauto": "Commercial motor", "wkcomp": "Workers' compensation",
         "othliab": "Other liability", "medmal": "Medical malpractice", "prodliab": "Product liability"}


def upper(square):
    """Keep only what was known at the valuation date (the upper-left triangle)."""
    n = len(square)
    seen = np.add.outer(np.arange(n), np.arange(n)) < n
    return np.where(seen, square, np.nan)


def mack(tri):
    """Chain-ladder reserve and Mack (1993) standard error for a cumulative triangle."""
    n = len(tri)
    f, var = np.ones(n - 1), np.zeros(n - 1)
    for k in range(n - 1):
        rows = slice(0, n - 1 - k)
        c, d = tri[rows, k], tri[rows, k + 1]
        f[k] = d.sum() / c.sum()
        if n - 2 - k > 0:
            var[k] = (c * (d / c - f[k]) ** 2).sum() / (n - 2 - k)
    # One observation cannot give a variance, so Mack extrapolates the last one.
    if var[-3] > 0:
        var[-1] = min(var[-2] ** 2 / var[-3], var[-3], var[-2])
    full = tri.copy()
    for i in range(1, n):
        for k in range(n - 1 - i, n - 1):
            full[i, k + 1] = full[i, k] * f[k]
    ultimate = full[:, -1]
    latest = np.array([tri[i, n - 1 - i] for i in range(n)])
    col = np.array([tri[: n - 1 - k, k].sum() for k in range(n - 1)])
    mse = np.zeros(n)
    for i in range(1, n):
        for k in range(n - 1 - i, n - 1):
            mse[i] += var[k] / f[k] ** 2 * (1 / full[i, k] + 1 / col[k])
        mse[i] *= ultimate[i] ** 2
    total = mse.sum()
    for i in range(1, n):  # the same estimated factors are used for every later year
        shared = sum(2 * var[k] / f[k] ** 2 / col[k] for k in range(n - 1 - i, n - 1))
        total += ultimate[i] * ultimate[i + 1:].sum() * shared
    return {"factors": f, "ultimate": ultimate, "latest": latest,
            "reserve": (ultimate - latest).sum(), "se": np.sqrt(total)}


def cape_cod(tri, premium, fit):
    """Benchmark: expected unpaid claims from premium and one pooled loss ratio."""
    n = len(tri)
    to_ultimate = np.append(np.cumprod(fit["factors"][::-1])[::-1], 1)
    paid_share = np.array([1 / to_ultimate[n - 1 - i] for i in range(n)])
    loss_ratio = fit["latest"].sum() / (premium * paid_share).sum()
    return (loss_ratio * premium * (1 - paid_share)).sum()


def lognormal_interval(mean, se, level):
    """Interval for the unpaid amount, using a lognormal with the Mack mean and error."""
    s2 = np.log1p((se / mean) ** 2)
    z = norm.ppf(0.5 + level / 2)
    mid = np.log(mean) - s2 / 2
    return np.exp(mid - z * np.sqrt(s2)), np.exp(mid + z * np.sqrt(s2))


def triangles():
    """Yield company, line, premium and the full 10 x 10 paid square, with drop reasons."""
    df = pd.read_csv(HERE / "data/clrd2025.csv")
    df = df[df["DevelopmentLag"] <= 10]
    kept, dropped = [], {"incomplete": 0, "too_small": 0, "non_positive_paid": 0, "no_reserve_or_error": 0}
    for (code, line), g in df.groupby(["GRCODE", "LOB"]):
        sq = g.pivot(index="AccidentYear", columns="DevelopmentLag", values="CumPaidLoss")
        prem = g.groupby("AccidentYear")["EarnedPremNet"].first().to_numpy(float)
        if sq.shape != (10, 10) or sq.isna().any().any():
            dropped["incomplete"] += 1
        elif prem.min() <= 0 or prem.mean() < MIN_PREMIUM:
            dropped["too_small"] += 1
        elif np.nanmin(upper(sq.to_numpy(float))) <= 0:
            dropped["non_positive_paid"] += 1
        else:
            kept.append((code, line, prem, sq.to_numpy(float)))
    return kept, dropped


def main():
    kept, dropped = triangles()
    rows = []
    for code, line, prem, square in kept:
        tri = upper(square)
        fit = mack(tri)
        if not (fit["reserve"] > 0 and fit["se"] > 0):
            dropped["no_reserve_or_error"] += 1
            continue
        actual = square[:, -1].sum() - fit["latest"].sum()
        row = {"company": code, "line": line, "paid_to_date": fit["latest"].sum(), "actual": actual,
               "chain_ladder": fit["reserve"], "cape_cod": cape_cod(tri, prem, fit), "se": fit["se"]}
        for level in (75, 95):
            lo, hi = lognormal_interval(fit["reserve"], fit["se"], level / 100)
            row[f"in{level}"] = lo <= actual <= hi
            row[f"above{level}"] = actual > hi
            row[f"below{level}"] = actual < lo
        rows.append(row)
    r = pd.DataFrame(rows)
    r.round(2).to_csv(HERE / "results/triangle_results.csv", index=False)

    def summary(g):
        ultimate = g["paid_to_date"] + g["actual"]
        return pd.Series({
            "triangles": len(g), "actual_unpaid_musd": g["actual"].sum() / 1000,
            "chain_ladder_error_pct": 100 * (g["chain_ladder"].sum() / g["actual"].sum() - 1),
            "cape_cod_error_pct": 100 * (g["cape_cod"].sum() / g["actual"].sum() - 1),
            "median_abs_error_pct_of_ultimate": 100 * ((g["chain_ladder"] - g["actual"]).abs() / ultimate).median(),
            "cape_cod_median_abs_error_pct_of_ultimate": 100 * ((g["cape_cod"] - g["actual"]).abs() / ultimate).median(),
            "coverage_75": 100 * g["in75"].mean(), "coverage_95": 100 * g["in95"].mean(),
            "actual_below_95": 100 * g["below95"].mean(), "actual_above_95": 100 * g["above95"].mean()})

    table = pd.DataFrame({name: summary(r[r["line"] == key]) for key, name in LINES.items()}
                         | {"All lines": summary(r)}).T
    table["triangles"] = table["triangles"].astype(int)
    table.round(1).rename_axis("line").to_csv(HERE / "results/summary_by_line.csv")
    p = r["in95"].mean()
    out = {"valuation": "end of 2007; outcome is cumulative paid at development year 10",
           "dropped": dropped, "coverage_95_standard_error_points": 100 * np.sqrt(p * (1 - p) / len(r)),
           "summary": table.to_dict("index")}
    (HERE / "results/metrics.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "summary"}, indent=2, default=float))
    print(table.round(1).T.to_string())
    plot(r, table)


def plot(r, table):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.9), layout="constrained")
    ok = r[r["actual"] > 0]
    ax[0].loglog(ok["actual"] / 1000, ok["chain_ladder"] / 1000, "o", ms=3.5, alpha=0.5, color="#1F5A8A", mew=0)
    lims = [min(ok["actual"].min(), ok["chain_ladder"].min()) / 1000, max(ok["actual"].max(), ok["chain_ladder"].max()) / 1000]
    ax[0].plot(lims, lims, color="0.45", lw=1, ls="--")
    ax[0].set(xlabel="Actually paid later ($ million)", ylabel="Chain-ladder reserve ($ million)",
              title="Each point is one company and line")
    y = np.arange(len(table))
    ax[1].plot(table["coverage_75"], y, "s", color="#C4581A", label="75% interval")
    ax[1].plot(table["coverage_95"], y, "o", color="#1F5A8A", label="95% interval")
    ax[1].axvline(75, color="#C4581A", lw=1, ls="--")
    ax[1].axvline(95, color="#1F5A8A", lw=1, ls="--")
    ax[1].set_yticks(y, table.index)
    ax[1].invert_yaxis()
    ax[1].set(xlabel="Outcomes inside the interval (%); dashed = target", xlim=(0, 100),
              title="How often the interval was right")
    ax[1].legend(frameon=False, loc="lower left")
    fig.savefig(HERE / "results/reserving.png", dpi=200)


if __name__ == "__main__":
    main()
