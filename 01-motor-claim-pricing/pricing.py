"""Motor claim pricing on freMTPL2: Poisson and gamma GLMs against boosted trees."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadr
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

HERE = Path(__file__).parent
SEED = 2026
LARGE_CLAIM = 100_000  # euros; a single claim is capped here before the severity fit
RISK_COLUMNS = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "VehBrand",
                "VehGas", "Density", "Region"]
CATEGORICAL = ["VehBrand", "VehGas", "Region"]
FREQ_TERMS = ("C(age_band, Treatment('40-49')) + C(veh_age_band, Treatment('2-10')) + "
              "C(power_band) + bm + log_density + C(VehBrand) + C(VehGas) + C(Region)")
SEV_TERMS = "C(age_band, Treatment('40-49')) + C(veh_age_band, Treatment('2-10')) + bm + log_density"


def load():
    """One row per policy, with claim count, claim cost and rating factors."""
    freq = pyreadr.read_r(HERE / "data/freMTPL2freq.rda")["freMTPL2freq"]
    sev = pyreadr.read_r(HERE / "data/freMTPL2sev.rda")["freMTPL2sev"]
    for d in (freq, sev):  # some ids are stored as text such as "1e+05"
        d["IDpol"] = d["IDpol"].astype(str).astype(float).astype(int)
    sev["capped"] = sev["ClaimAmount"].clip(upper=LARGE_CLAIM)
    cost = sev.groupby("IDpol").agg(n_paid=("ClaimAmount", "size"), cost=("ClaimAmount", "sum"),
                                    capped_cost=("capped", "sum"))
    df = freq.merge(cost, how="left", left_on="IDpol", right_index=True)
    df[["n_paid", "cost", "capped_cost"]] = df[["n_paid", "cost", "capped_cost"]].fillna(0)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).astype("category")
    for c in ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density", "ClaimNb", "Exposure"]:
        df[c] = df[c].astype(float)

    # Standard corrections for this dataset: a policy year cannot exceed one year, and
    # the few policies with more than four claims in a year look like recording errors.
    counts = {"rows": len(df), "claim_records": len(sev),
              "exposure_capped": int((df["Exposure"] > 1).sum()),
              "claim_count_capped": int((df["ClaimNb"] > 4).sum())}
    df["Exposure"] = df["Exposure"].clip(upper=1)
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4)

    df["age_band"] = pd.cut(df["DrivAge"], [17, 20, 25, 30, 39, 49, 69, 120],
                            labels=["18-20", "21-25", "26-30", "31-39", "40-49", "50-69", "70+"]).astype(str)
    df["veh_age_band"] = pd.cut(df["VehAge"], [-1, 1, 10, 200], labels=["0-1", "2-10", "11+"]).astype(str)
    df["power_band"] = df["VehPower"].clip(upper=9).astype(int).astype(str)
    df["bm"] = np.log(df["BonusMalus"].clip(upper=150) / 50)
    df["log_density"] = np.log(df["Density"])
    # Rows with identical rating factors are probably the same policyholder recorded more
    # than once. They share a group so that they never sit on both sides of a split.
    df["group"] = df.groupby(RISK_COLUMNS, observed=True).ngroup()
    return df, sev, counts


def poisson_deviance(claims, expected):
    """Mean Poisson deviance per policy. Lower is better."""
    claims, expected = np.asarray(claims, float), np.asarray(expected, float)
    log_part = np.zeros_like(claims)
    hit = claims > 0
    log_part[hit] = claims[hit] * np.log(claims[hit] / expected[hit])
    return 2 * np.mean(log_part - claims + expected)


def gamma_deviance(average_cost, expected, weight):
    ratio = np.asarray(average_cost, float) / np.asarray(expected, float)
    return 2 * np.average(ratio - 1 - np.log(ratio), weights=weight)


def deciles(expected, claims, exposure):
    """Expected and observed claim frequency in ten groups of equal exposure, sorted by risk."""
    d = pd.DataFrame({"expected": np.asarray(expected), "claims": np.asarray(claims),
                      "exposure": np.asarray(exposure)})
    d = d.assign(rate=d["expected"] / d["exposure"]).sort_values("rate", kind="stable")
    share = (d["exposure"].cumsum() - d["exposure"] / 2) / d["exposure"].sum()
    t = d.groupby((share * 10).astype(int).clip(upper=9) + 1).sum()
    return pd.DataFrame({"predicted": t["expected"] / t["exposure"],
                         "observed": t["claims"] / t["exposure"],
                         "claims": t["claims"]}).rename_axis("decile")


def gini(actual_cost, premium, exposure):
    """Ranking power: 0 is random order. Policies are sorted from low to high premium rate."""
    order = np.argsort(np.asarray(premium) / np.asarray(exposure), kind="stable")
    x = np.insert(np.cumsum(np.asarray(exposure)[order]), 0, 0)
    y = np.insert(np.cumsum(np.asarray(actual_cost)[order]), 0, 0)
    return 1 - 2 * np.trapezoid(y / y[-1], x / x[-1])


def fit_trees(data, params):
    x = data[RISK_COLUMNS]
    model = HistGradientBoostingRegressor(loss="poisson", categorical_features="from_dtype",
                                          random_state=SEED, **params)
    return model.fit(x, data["ClaimNb"] / data["Exposure"], sample_weight=data["Exposure"])


def predict_trees(model, data):
    return model.predict(data[RISK_COLUMNS]) * data["Exposure"]


def tune_trees(train):
    """Choose tree settings by three-fold cross-validation inside the training data only."""
    grid = [dict(learning_rate=0.05, max_iter=n, max_leaf_nodes=l, min_samples_leaf=m)
            for n in (150, 300) for l in (8, 16, 32) for m in (200, 1000)]
    folds = list(GroupKFold(3).split(train, groups=train["group"]))
    scores = []
    for params in grid:
        s = [poisson_deviance(train.iloc[b]["ClaimNb"],
                              predict_trees(fit_trees(train.iloc[a], params), train.iloc[b]))
             for a, b in folds]
        scores.append(np.mean(s))
    return grid[int(np.argmin(scores))], float(min(scores))


def bootstrap_difference(claims, a, b, group, reps=2000):
    """95% interval for the relative fall in deviance from a to b, resampling whole groups."""
    claims, a, b = (np.asarray(v, float) for v in (claims, a, b))

    def unit(mu):
        return 2 * (np.where(claims > 0, claims * np.log(np.maximum(claims, 1) / mu), 0) - claims + mu)

    g = pd.DataFrame({"a": unit(a), "b": unit(b), "g": np.asarray(group)}).groupby("g").sum().to_numpy()
    rng = np.random.default_rng(SEED)
    draws = np.empty(reps)
    for i in range(reps):
        s = g[rng.integers(0, len(g), len(g))].sum(axis=0)
        draws[i] = 1 - s[1] / s[0]
    return np.percentile(draws, [2.5, 97.5])


def main():
    df, sev, counts = load()
    out = {"data": counts}
    out["data"]["rows_sharing_rating_factors"] = int(df.duplicated("group", keep=False).sum())

    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(df, groups=df["group"]))
    train, test = df.iloc[tr].copy(), df.iloc[te].copy()
    out["split"] = {"train_policies": len(train), "test_policies": len(test),
                    "train_claims": int(train["ClaimNb"].sum()), "test_claims": int(test["ClaimNb"].sum())}

    # 1. Frequency
    glm = smf.glm("ClaimNb ~ " + FREQ_TERMS, train, family=sm.families.Poisson(),
                  offset=np.log(train["Exposure"])).fit()
    params, cv_score = tune_trees(train)
    trees = fit_trees(train, params)
    flat_rate = train["ClaimNb"].sum() / train["Exposure"].sum()
    pred = {"Flat rate": flat_rate * test["Exposure"],
            "Poisson GLM": glm.predict(test, offset=np.log(test["Exposure"])),
            "Boosted trees": predict_trees(trees, test)}
    base = poisson_deviance(test["ClaimNb"], pred["Flat rate"])
    out["frequency"] = {"tree_settings": params, "tree_cv_deviance": cv_score, "models": {}}
    tables = {}
    for name, p in pred.items():
        dev = poisson_deviance(test["ClaimNb"], p)
        out["frequency"]["models"][name] = {
            "test_deviance": dev, "deviance_explained": 1 - dev / base,
            "predicted_over_observed": float(p.sum() / test["ClaimNb"].sum())}
        if name != "Flat rate":
            tables[name] = t = deciles(p, test["ClaimNb"], test["Exposure"])
            out["frequency"]["models"][name]["mean_abs_decile_error"] = float(
                (t["predicted"] / t["observed"] - 1).abs().mean())
            out["frequency"]["models"][name]["max_abs_decile_error"] = float(
                (t["predicted"] / t["observed"] - 1).abs().max())
    d_glm = out["frequency"]["models"]["Poisson GLM"]["test_deviance"]
    d_tree = out["frequency"]["models"]["Boosted trees"]["test_deviance"]
    lo, hi = bootstrap_difference(test["ClaimNb"], pred["Poisson GLM"], pred["Boosted trees"], test["group"])
    out["frequency"]["trees_vs_glm_deviance_reduction"] = {"estimate": 1 - d_tree / d_glm, "ci95": [lo, hi]}
    out["frequency"]["glm_pearson_dispersion"] = float(glm.pearson_chi2 / glm.df_resid)

    # How much would a careless random split have flattered the trees?
    rng = np.random.default_rng(SEED)
    is_test = rng.random(len(df)) < 0.2
    a, b = df[~is_test], df[is_test]
    leak_glm = smf.glm("ClaimNb ~ " + FREQ_TERMS, a, family=sm.families.Poisson(),
                       offset=np.log(a["Exposure"])).fit()
    r_glm = poisson_deviance(b["ClaimNb"], leak_glm.predict(b, offset=np.log(b["Exposure"])))
    r_tree = poisson_deviance(b["ClaimNb"], predict_trees(fit_trees(a, params), b))
    out["frequency"]["random_split_check"] = {
        "trees_vs_glm_deviance_reduction": 1 - r_tree / r_glm,
        "test_rows_with_twin_in_training": float(b["group"].isin(a["group"]).mean())}

    # 2. Severity, on policies with at least one recorded payment
    paid, paid_te = train[train["n_paid"] > 0].copy(), test[test["n_paid"] > 0].copy()
    for d in (paid, paid_te):
        d["avg"] = d["capped_cost"] / d["n_paid"]
    sev_glm = smf.glm("avg ~ " + SEV_TERMS, paid, family=sm.families.Gamma(sm.families.links.Log()),
                      var_weights=paid["n_paid"]).fit(scale="X2")
    flat_sev = np.average(paid["avg"], weights=paid["n_paid"])
    g_flat = gamma_deviance(paid_te["avg"], np.full(len(paid_te), flat_sev), paid_te["n_paid"])
    g_glm = gamma_deviance(paid_te["avg"], sev_glm.predict(paid_te), paid_te["n_paid"])
    amounts = sev["ClaimAmount"].sort_values(ascending=False)
    out["severity"] = {
        "train_policies_with_payment": len(paid), "test_policies_with_payment": len(paid_te),
        "flat_test_gamma_deviance": g_flat, "glm_test_gamma_deviance": g_glm,
        "deviance_explained": 1 - g_glm / g_flat,
        "claims_above_cap": int((amounts > LARGE_CLAIM).sum()),
        "share_of_cost_from_top_1pct_claims": float(amounts.iloc[:len(amounts) // 100].sum() / amounts.sum()),
        "median_claim": float(amounts.median()), "mean_claim": float(amounts.mean()),
        "largest_claim": float(amounts.max())}

    # 3. Pure premium = frequency x severity x loading for cost above the cap.
    # Payments per recorded claim corrects for claims that have no matching payment row.
    loading = train["cost"].sum() / train["capped_cost"].sum()
    link = train["n_paid"].sum() / train["ClaimNb"].sum()
    severity = sev_glm.predict(test) * loading * link
    prem_glm, prem_tree = pred["Poisson GLM"] * severity, pred["Boosted trees"] * severity
    out["pure_premium"] = {
        "large_claim_loading": loading, "payments_per_recorded_claim": link,
        "glm_total_predicted_over_actual": float(prem_glm.sum() / test["cost"].sum()),
        "glm_total_predicted_over_actual_capped": float((prem_glm / loading).sum() / test["capped_cost"].sum()),
        "average_annual_premium_glm": float(prem_glm.sum() / test["Exposure"].sum()),
        "gini_capped_cost_glm": gini(test["capped_cost"], prem_glm, test["Exposure"]),
        "gini_capped_cost_trees_frequency": gini(test["capped_cost"], prem_tree, test["Exposure"])}

    # Relativities: standard errors widened by the Pearson dispersion (quasi-Poisson).
    se = glm.bse * np.sqrt(max(out["frequency"]["glm_pearson_dispersion"], 1))
    rel = pd.DataFrame({"relativity": np.exp(glm.params), "low95": np.exp(glm.params - 1.96 * se),
                        "high95": np.exp(glm.params + 1.96 * se)}).rename_axis("term")
    rel.round(4).to_csv(HERE / "results/glm_relativities.csv")
    pd.concat(tables, names=["model"]).round(5).to_csv(HERE / "results/calibration_by_decile.csv")
    (HERE / "results/metrics.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    plot(tables, rel)
    print(json.dumps(out, indent=2, default=float))


def plot(tables, rel):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    top = 0
    for (name, t), color, marker in zip(tables.items(), ("#1F5A8A", "#C4581A"), ("o", "s")):
        ax[0].plot(100 * t["predicted"], 100 * t["observed"], marker=marker, color=color, lw=1, label=name)
        top = max(top, 100 * t.iloc[:, :2].to_numpy().max())
    ax[0].plot([0, top * 1.05], [0, top * 1.05], color="0.45", lw=1, ls="--", label="Perfect calibration")
    ax[0].set(xlabel="Predicted claims per 100 policy years", ylabel="Observed claims per 100 policy years",
              title="Test-set calibration in ten risk groups")
    ax[0].legend(frameon=False)
    order = ["18-20", "21-25", "26-30", "31-39", "50-69", "70+"]
    r = rel.loc[[f"C(age_band, Treatment('40-49'))[T.{b}]" for b in order]]
    y = np.arange(len(order))
    ax[1].errorbar(r["relativity"], y, xerr=[r["relativity"] - r["low95"], r["high95"] - r["relativity"]],
                   fmt="o", color="#1F5A8A", capsize=3)
    ax[1].axvline(1, color="0.45", lw=1, ls="--")
    ax[1].set_yticks(y, order)
    ax[1].invert_yaxis()
    ax[1].set(xlabel="Claim frequency relative to drivers aged 40-49 (95% interval)", ylabel="Driver age",
              title="GLM age effect, other factors held fixed")
    fig.savefig(HERE / "results/pricing.png", dpi=200)


if __name__ == "__main__":
    main()
