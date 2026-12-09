"""Do time-invariant district characteristics add information?

Census characteristics do not change from month to month. This script asks three questions,
fixed before looking at results, using the 28 police districts (PDQ) with a territory (the
metro unit, PDQ 50, has no residents):

  A. Between districts: how much of the difference in incidents per resident do five 2021
     census characteristics explain? (OLS on log rates, n = 28, HC3 standard errors.)
  B. Panel decomposition of log monthly counts (district x month): how much variation is
     between districts (time-invariant) and how much within districts over time (what a
     forecast must predict)? A district fixed effect absorbs any time-invariant variable, so
     the census variables are entered instead of the fixed effect, and in a random-intercept
     model, to see what share of the district effect they explain.
  C. Did the 2019-2023 vehicle theft surge grow more in districts with particular
     characteristics? (log growth on the same variables, n = 28.)

Pre-specified sensitivity: A and C without the two downtown districts (20 and 21), where
many incidents involve non-residents, so rates per resident are inflated. Added later: A and
C without PDQ 3, whose census areas were mostly assigned by incident location.

Census variables: population density (log), share below the poverty line (market basket
measure), share aged 25-64 without a high-school diploma, share of recent immigrants
(2016-2021), share of female lone-parent households. Sources and exclusions are documented
in src/district_census_prepare.py, which builds data/geo/pdq_census_2021.csv.

Outputs:
    results/census_between_districts.csv    question A, coefficients and fit
    results/census_panel_decomposition.csv  question B
    results/census_surge.csv                question C
    figures/fig6_district_census.png

Usage:
    python src/district_census.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from data import CATEGORY_LABELS, EXCLUDED_FROM_FORECASTS, PDQ_MERGERS, ROOT, frozen_snapshot

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

GEO = ROOT / "data" / "geo" / "pdq_census_2021.csv"
COVARIATES = ["log_density", "pct_low_income", "pct_no_diploma", "pct_recent_immigrants",
              "pct_lone_parent"]
DOWNTOWN = [20, 21]
# PDQ 3's boundary is truncated in the open data, so most of its areas were assigned by
# where their incidents fall (src/district_census_prepare.py). Checked by leaving it out.
FALLBACK_DISTRICT = [3]
FULL_YEARS = range(2015, 2026)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    geo = pd.read_csv(GEO)
    geo["log_density"] = np.log(geo["density_per_km2"])
    snap = pd.read_csv(frozen_snapshot()).dropna(subset=["pdq"])
    snap["category"] = snap["category"].map(CATEGORY_LABELS)
    snap = snap[~snap["category"].isin(EXCLUDED_FROM_FORECASTS)]
    snap["pdq"] = snap["pdq"].astype(int).replace(PDQ_MERGERS)
    snap = snap[snap["pdq"].isin(geo["pdq"])]
    snap = snap[snap["month"] < snap["month"].max()]  # drop the partial last month
    counts = snap.groupby(["pdq", "category", "month"])["count"].sum().reset_index()
    return geo, counts


def standardized(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[COVARIATES] = (out[COVARIATES] - out[COVARIATES].mean()) / out[COVARIATES].std()
    return out


def ols(df: pd.DataFrame, outcome: str) -> sm.regression.linear_model.RegressionResultsWrapper:
    return smf.ols(f"{outcome} ~ " + " + ".join(COVARIATES), data=standardized(df)).fit(cov_type="HC3")


def samples(geo: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    return [("all 28", geo["pdq"]),
            ("without downtown", geo.loc[~geo["pdq"].isin(DOWNTOWN), "pdq"]),
            ("without PDQ 3", geo.loc[~geo["pdq"].isin(FALLBACK_DISTRICT), "pdq"])]


def between_districts(geo: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    year = counts["month"].str[:4].astype(int)
    annual = (counts[year.isin(FULL_YEARS)].groupby(["pdq", "category"])["count"].sum()
              / len(FULL_YEARS)).unstack()
    annual["All five"] = annual.sum(axis=1)
    rows = []
    for sample, keep in samples(geo):
        for cat in annual.columns:
            df = geo[geo["pdq"].isin(keep)].merge(annual[[cat]].rename(columns={cat: "n"}),
                                                  left_on="pdq", right_index=True)
            df["log_rate"] = np.log(df["n"] / df["population"] * 1000)
            fit = ols(df, "log_rate")
            row = {"sample": sample, "category": cat, "n": int(fit.nobs),
                   "r_squared": round(fit.rsquared, 3), "adj_r_squared": round(fit.rsquared_adj, 3)}
            for v in COVARIATES:
                row[f"{v}_coef"] = round(fit.params[v], 3)
                row[f"{v}_p"] = round(fit.pvalues[v], 3)
            rows.append(row)
    return pd.DataFrame(rows)


def panel_decomposition(geo: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    total = counts.groupby(["pdq", "month"])["count"].sum().reset_index()
    total["y"] = np.log1p(total["count"])
    df = standardized(total.merge(geo, on="pdq"))
    r2 = {}
    r2["month"] = smf.ols("y ~ C(month)", data=df).fit().rsquared
    r2["month + district"] = smf.ols("y ~ C(month) + C(pdq)", data=df).fit().rsquared
    r2["month + census"] = smf.ols("y ~ C(month) + " + " + ".join(COVARIATES), data=df).fit().rsquared
    district_part = r2["month + district"] - r2["month"]
    census_part = r2["month + census"] - r2["month"]

    # Random intercept per district, after removing the citywide month effect.
    df["y_dm"] = df["y"] - df.groupby("month")["y"].transform("mean")
    null = smf.mixedlm("y_dm ~ 1", df, groups=df["pdq"]).fit(reml=True)
    full = smf.mixedlm("y_dm ~ " + " + ".join(COVARIATES), df, groups=df["pdq"]).fit(reml=True)
    var_null, var_full = float(null.cov_re.iloc[0, 0]), float(full.cov_re.iloc[0, 0])

    within = df["y_dm"] - df.groupby("pdq")["y_dm"].transform("mean")
    rows = [
        ("R2, month effects only", r2["month"]),
        ("R2, month + district fixed effects", r2["month + district"]),
        ("R2, month + five census variables", r2["month + census"]),
        ("Share of the district effect explained by census variables", census_part / district_part),
        ("Between-district variance, random intercept, no covariates", var_null),
        ("Between-district variance, random intercept, with census variables", var_full),
        ("Reduction in between-district variance", 1 - var_full / var_null),
        ("Residual (within-district, month-to-month) variance", float(null.scale)),
        ("Share of month-adjusted variance that is between districts",
         1 - float(within.var()) / float(df["y_dm"].var())),
    ]
    return pd.DataFrame(rows, columns=["measure", "value"]).round({"value": 3})


def surge(geo: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    vt = counts[counts["category"] == "Vehicle theft"].copy()
    vt["year"] = vt["month"].str[:4].astype(int)
    by_year = vt.groupby(["pdq", "year"])["count"].sum().unstack()
    growth = np.log(by_year[2023] / by_year[2019]).rename("log_growth")
    rows = []
    for sample, keep in samples(geo):
        df = geo[geo["pdq"].isin(keep)].merge(growth, left_on="pdq", right_index=True)
        fit = ols(df, "log_growth")
        row = {"sample": sample, "n": int(fit.nobs), "median_growth_factor": round(float(np.exp(df["log_growth"].median())), 2),
               "districts_that_grew": int((df["log_growth"] > 0).sum()),
               "r_squared": round(fit.rsquared, 3), "adj_r_squared": round(fit.rsquared_adj, 3)}
        for v in COVARIATES:
            row[f"{v}_coef"] = round(fit.params[v], 3)
            row[f"{v}_p"] = round(fit.pvalues[v], 3)
        rows.append(row)
    return pd.DataFrame(rows)


def figure(between: pd.DataFrame, panel: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    import figures

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    b = between[between["sample"] == "all 28"].set_index("category")
    order = ["All five", "Break and enter", "Mischief", "Robbery", "Theft from vehicle", "Vehicle theft"]
    axes[0].barh(order[::-1], b.loc[order[::-1], "adj_r_squared"], color=figures.MODEL_COLORS["AutoETS"])
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("Adjusted R2, 28 districts")
    axes[0].set_title("A. Census variables account for much of the difference in rates\nbetween districts, except for vehicle theft")
    axes[0].grid(axis="y", visible=False)

    p = panel.set_index("measure")["value"]
    share_between = p["Share of month-adjusted variance that is between districts"]
    explained = p["Reduction in between-district variance"]
    parts = {"Within districts over time": 1 - share_between,
             "Between districts, explained by census": share_between * explained,
             "Between districts, not explained": share_between * (1 - explained)}
    colors = [figures.GRID, figures.MODEL_COLORS["AutoETS"], "#9dc2ee"]
    left = 0.0
    for (label, val), col in zip(parts.items(), colors):
        axes[1].barh([0], [val], left=left, color=col, label=f"{label} ({val:.0%})")
        left += val
    axes[1].set_xlim(0, 1)
    axes[1].set_yticks([])
    axes[1].set_xlabel("Share of variance in log monthly counts, after citywide month effects")
    axes[1].set_title("B. A forecast must predict the within-district part")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False, fontsize=9)
    fig.tight_layout()
    figures.save(fig, "fig6_district_census.png")


def main() -> None:
    geo, counts = load()
    assert geo["pdq"].nunique() == 28 and counts["pdq"].nunique() == 28
    between = between_districts(geo, counts)
    panel = panel_decomposition(geo, counts)
    growth = surge(geo, counts)
    between.to_csv(RESULTS / "census_between_districts.csv", index=False)
    panel.to_csv(RESULTS / "census_panel_decomposition.csv", index=False)
    growth.to_csv(RESULTS / "census_surge.csv", index=False)
    figure(between, panel)
    pd.set_option("display.width", 250)
    cols = ["sample", "category", "n", "r_squared", "adj_r_squared"] + [c for c in between.columns if c.endswith("_coef") or c.endswith("_p")]
    print(between[cols].to_string(index=False))
    print("\n", panel.to_string(index=False))
    print("\n", growth.T.to_string())


if __name__ == "__main__":
    main()
