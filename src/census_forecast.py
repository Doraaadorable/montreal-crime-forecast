"""Do census features make district forecasts more accurate?

district_census.py shows that census features explain much of the difference in levels
between districts. A model that already sees each district's history and identity may
learn that level anyway. This script tests the forecasting value directly. The design
below was committed before it was run.

Model: the pooled LightGBM of count_models.py, same settings and the same rolling
origins, on the 140 category x district series of the 28 districts with residents (the
metro unit, PDQ 50, has no census population and is left out of every arm).

    Baseline                    district ID, category, recent levels, seasonal lag,
                                category momentum (count_models.FEATURES)
    Baseline + census           the same plus the five census features
    Census instead of district  the district ID replaced by the five census features

Census features: log population density and the shares below the poverty line, without a
diploma, recent immigrants and lone-parent households (data/geo/pdq_census_2021.csv).

Timing. The 2021 census tables used here were published during 2022, so a forecaster
could have used them from January 2023. The main comparison uses origins from January
2023 on; all origins are reported as a secondary result.

Measures: MASE at horizons 1, 3 and 6 and over all six, and the error ratio of each arm
against the baseline with a moving-block bootstrap interval over origins (significance.py),
on exactly the same forecasts.

Usage:
    python src/census_forecast.py   # needs hierarchy_forecasts.parquet; about 10 minutes
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from count_models import FEATURES, LGB_PARAMS, feature_panel
from data import load_incidents, monthly_by_category_pdq
from hierarchy import HORIZON, MIN_TRAIN_MONTHS
from significance import block_bootstrap_ratio

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GEO = ROOT / "data" / "geo" / "pdq_census_2021.csv"
CENSUS = ["log_density", "pct_low_income", "pct_no_diploma", "pct_recent_immigrants",
          "pct_lone_parent"]
ARMS = {
    "Baseline": FEATURES,
    "Baseline + census": FEATURES + CENSUS,
    "Census instead of district": [f for f in FEATURES if f != "district"] + CENSUS,
}
FIRST_MAIN_ORIGIN = pd.Timestamp("2023-01-01")


def census_table() -> pd.DataFrame:
    geo = pd.read_csv(GEO)
    geo["log_density"] = np.log(geo["density_per_km2"])
    return geo.set_index("pdq")[CENSUS]


def forecasts(bottom: pd.DataFrame, census: pd.DataFrame) -> pd.DataFrame:
    origins = bottom.index[MIN_TRAIN_MONTHS - 1: len(bottom) - HORIZON]
    frames = []
    for h in range(1, HORIZON + 1):
        panel = feature_panel(bottom, h)
        panel["pdq"] = panel["district"].astype(int)
        panel = panel.merge(census, left_on="pdq", right_index=True, how="left")
        for cutoff in origins:
            train = panel[panel["ds"] <= cutoff]
            test = panel[panel["t"] == cutoff]
            out = test[["unique_id", "ds", "target"]].rename(columns={"target": "y"})
            out["cutoff"], out["horizon"] = cutoff, h
            for arm, features in ARMS.items():
                model = lgb.LGBMRegressor(**LGB_PARAMS).fit(train[features], train["target"])
                out[arm] = model.predict(test[features])
            frames.append(out)
        print(f"  horizon {h} done", flush=True)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    bottom = monthly_by_category_pdq(load_incidents())
    census = census_table()
    bottom = bottom.loc[:, bottom.columns.get_level_values(1).isin(census.index)]
    assert bottom.shape[1] == 140

    f = forecasts(bottom, census)
    rec = pd.read_parquet(RESULTS / "hierarchy_forecasts.parquet")
    scale = rec[rec["level"] == "Category x district"][["unique_id", "cutoff", "scale"]]
    f = f.merge(scale.drop_duplicates(), on=["unique_id", "cutoff"], validate="many_to_one")

    rows, ratios = [], []
    periods = {"Origins from 2023": f["cutoff"] >= FIRST_MAIN_ORIGIN,
               "All origins": f["cutoff"] > pd.Timestamp(0)}
    for period, mask in periods.items():
        for hz, mh in {"All horizons": f["horizon"] > 0, "1 month": f["horizon"] == 1,
                       "3 months": f["horizon"] == 3, "6 months": f["horizon"] == 6}.items():
            d = f[mask & mh]
            err = {arm: (d["y"] - d[arm]).abs() for arm in ARMS}
            for arm in ARMS:
                rows.append({"period": period, "horizon": hz, "arm": arm,
                             "MASE": err[arm].sum() / d["scale"].sum(), "forecasts": len(d)})
            # Some sparse series have a scale of 0, so errors are scaled per origin as a
            # total, as in the MASE above.
            origin_scale = d.groupby("cutoff")["scale"].sum()
            per_origin = {arm: (e.groupby(d["cutoff"]).sum() / origin_scale).sort_index()
                          for arm, e in err.items()}
            for arm in list(ARMS)[1:]:
                r, lo, hi = block_bootstrap_ratio(per_origin[arm].to_numpy(),
                                                  per_origin["Baseline"].to_numpy())
                ratios.append({"period": period, "horizon": hz, "comparison": f"{arm} / Baseline",
                               "error_ratio": round(r, 3), "ci_low": round(lo, 3),
                               "ci_high": round(hi, 3), "origins": len(per_origin[arm]),
                               "share_of_origins_arm_wins":
                                   round(float((per_origin[arm] < per_origin["Baseline"]).mean()), 2)})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "census_forecast_mase.csv", index=False)
    ratios = pd.DataFrame(ratios)
    ratios.to_csv(RESULTS / "census_forecast_ratios.csv", index=False)

    pd.set_option("display.width", 200)
    print(table.pivot_table(index=["period", "arm"], columns="horizon", values="MASE",
                            sort=False).round(3).to_string())
    print("\n", ratios.to_string(index=False))


if __name__ == "__main__":
    main()
