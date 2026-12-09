"""What does it cost when each district plans for itself?

District 90th percentiles do not add up to the city's 90th percentile: a busy month in one
district is partly offset by a quiet month in another. So if each district plans to its
own 90th percentile, the city as a whole carries more spare capacity than a city plan with
the same target. This script measures that gap, in both directions. The design below was
written and committed before it was run.

Plans, one month ahead, for each category:
    District plans   each district at the 90th percentile of its own forecast: the global
                     Poisson boosting point forecast with a negative binomial interval,
                     dispersion by category (the best district intervals, FINDINGS 9)
    City plan        the 90th percentile of the citywide ETS forecast (planning.py)
    City plan split  the city plan divided among districts in proportion to their point
                     forecasts, so the district plans add up to the city plan

Measures, as in planning.py: share of months short, spare capacity as % of actual, and
cost (shortfall weighted 9 to 1, scaled by the seasonal-naive error of the series; at
district level, total loss over total scale, since some sparse series have a scale of 0).
    At city level:     district plans summed, against the city plan
    At district level: district plans, against the split city plan

Scored on the months where every district interval exists (the dispersion needs earlier
outcomes, so the first origins are dropped).

Usage:
    python src/district_planning.py   # needs hierarchy_global_forecasts.parquet,
                                      # hierarchy_forecasts.parquet, backtest_forecasts.parquet
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from planning import TARGET, score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def district_score(d: pd.DataFrame, plan: pd.Series) -> dict:
    """As planning.score, but cost is total loss over total scale: some sparse district
    series have a seasonal-naive error of zero, so a per-row ratio can be infinite."""
    out = score(d, plan)
    short = (d["y"] - plan).clip(lower=0)
    spare = (plan - d["y"]).clip(lower=0)
    out["cost"] = (TARGET * short + (1 - TARGET) * spare).sum() / d["scale"].sum()
    # shortfall_rate counts district x category x month records; this counts category x
    # months in which at least one district was short.
    out["months_any_district_short"] = (d["y"] > plan).groupby(
        [d["category"], d["cutoff"]]).any().mean()
    return out


def main() -> None:
    g = pd.read_parquet(RESULTS / "hierarchy_global_forecasts.parquet")
    g = g[g["horizon"] == 1].dropna(subset=["hi_negbin_cat"])
    complete = g.groupby(["category", "cutoff"])["unique_id"].transform("size") == \
        g.groupby("category")["unique_id"].transform("nunique")
    g = g[complete]

    long = pd.read_parquet(RESULTS / "backtest_forecasts.parquet")
    city = long[(long["model"] == "AutoETS") & (long["horizon"] == 1)][
        ["unique_id", "cutoff", "y", "hi80", "scale"]].rename(columns={"unique_id": "category"})

    summed = g.groupby(["category", "cutoff"]).agg(y_bottom=("y", "sum"),
                                                   district_plans=("hi_negbin_cat", "sum"),
                                                   point_sum=("forecast", "sum")).reset_index()
    c = summed.merge(city, on=["category", "cutoff"], validate="one_to_one")
    mismatch = (c["y_bottom"] - c["y"]).abs().max()

    split = g.merge(c[["category", "cutoff", "hi80", "point_sum"]], on=["category", "cutoff"])
    split["split_plan"] = split["hi80"] * split["forecast"] / split["point_sum"]

    rows = []
    for cat in ["All five"] + sorted(c["category"].unique()):
        cc = c if cat == "All five" else c[c["category"] == cat]
        dd = split if cat == "All five" else split[split["category"] == cat]
        rows += [
            {"level": "City", "category": cat, "plan": "District plans summed",
             **score(cc, cc["district_plans"])},
            {"level": "City", "category": cat, "plan": "City plan", **score(cc, cc["hi80"])},
            {"level": "District", "category": cat, "plan": "District plans",
             **district_score(dd, dd["hi_negbin_cat"])},
            {"level": "District", "category": cat, "plan": "City plan split",
             **district_score(dd, dd["split_plan"])},
        ]
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "district_planning.csv", index=False)

    extra = (c.groupby("category")[["district_plans", "hi80"]].sum()
             .assign(extra_capacity_pct=lambda d: (d["district_plans"] / d["hi80"] - 1) * 100))
    extra.loc["All five"] = [c["district_plans"].sum(), c["hi80"].sum(),
                             (c["district_plans"].sum() / c["hi80"].sum() - 1) * 100]
    extra.round(2).to_csv(RESULTS / "district_planning_extra_capacity.csv")

    pd.set_option("display.width", 200)
    print(f"Months scored: {c['cutoff'].nunique()} origins, "
          f"{c['cutoff'].min():%Y-%m} to {c['cutoff'].max():%Y-%m}; "
          f"largest gap between summed district counts and city counts: {mismatch:.0f}\n")
    print(table.to_string(index=False))
    print("\nCapacity in district plans summed vs the city plan:\n", extra.round(1).to_string())


if __name__ == "__main__":
    main()
