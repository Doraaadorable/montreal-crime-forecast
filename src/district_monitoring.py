"""Would watching districts have detected breaks earlier than watching the city?

monitoring.py runs a CUSUM chart on each citywide category. A break that starts in a few
districts might show there first. This script runs the same chart (same settings, not
tuned) on every category x district series and asks whether district alarms come before
citywide alarms, and at what cost in alarms that the city never confirms.

The design below was written and committed before any district chart was run.

Forecasts: the independent one-month-ahead ETS forecasts for the 145 category x district
series from hierarchy.py, with the error scaled by the standard deviation implied by the
model's 80% interval, as for the city.

District signal for a category: at least 3 districts alarm in the same direction within
3 months (the current month and the two before). A signal episode starts in the first
month the condition holds and ends when it stops holding.

Measures, per category and direction:
    lead          for each citywide alarm, months between the start of the earliest district
                  signal in the 6 months up to it and the city alarm (0 = same month,
                  missing = no district signal)
    single lead   the same with any single district alarm instead of a signal
    unconfirmed   district signal episodes with no citywide alarm in the same direction
                  within 6 months either side

The vehicle-theft surge is the case that matters most: the city's first upward alarm came
in April 2021.

Usage:
    python src/district_monitoring.py   # needs hierarchy_base_forecasts.parquet,
                                        # monitoring_alarms.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from monitoring import Z80, cusum_alarms

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MIN_DISTRICTS = 3
SIGNAL_MONTHS = 3
LOOKBACK = 6


def district_alarms() -> tuple[pd.DataFrame, int]:
    base = pd.read_parquet(RESULTS / "hierarchy_base_forecasts.parquet")
    base = base[base["unique_id"].str.contains(r" \| PDQ ")]
    one = base[base["ds"] == base["cutoff"] + pd.DateOffset(months=1)].copy()
    sigma = (one["AutoETS-hi-80"] - one["AutoETS-lo-80"]) / (2 * Z80)
    one["z"] = (one["y"] - one["AutoETS"]) / sigma.where(sigma > 0)
    rows = []
    for uid, g in one.groupby("unique_id"):
        a = cusum_alarms(g.set_index("ds").sort_index()["z"].dropna())
        if len(a):
            cat, pdq = uid.split(" | PDQ ")
            rows.append(a.assign(category=cat, pdq=int(pdq)))
    return pd.concat(rows, ignore_index=True), one["unique_id"].nunique()


def signals(alarms: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for (cat, direction), g in alarms.groupby(["category", "direction"]):
        active = pd.Series(False, index=months)
        for m in months:
            recent = g[(g["month"] <= m)
                       & (g["month"] > m - pd.DateOffset(months=SIGNAL_MONTHS))]
            active[m] = recent["pdq"].nunique() >= MIN_DISTRICTS
        starts = active & ~active.shift(1, fill_value=False)
        for start in active.index[starts]:
            later = active[start:]
            end = later.index[~later][0] - pd.DateOffset(months=1) if (~later).any() else later.index[-1]
            rows.append({"category": cat, "direction": direction, "start": start, "end": end})
    return pd.DataFrame(rows)


def main() -> None:
    alarms, n_series = district_alarms()
    months = pd.date_range(alarms["month"].min(), alarms["month"].max(), freq="MS")
    city = pd.read_csv(RESULTS / "monitoring_alarms.csv", parse_dates=["month"])
    sig = signals(alarms, months)

    leads = []
    for a in city.itertuples():
        window = (a.month - pd.DateOffset(months=LOOKBACK), a.month)
        same = lambda d, col: d[(d["category"] == a.category) & (d["direction"] == a.direction)
                                & d[col].between(*window)][col]
        s, single = same(sig, "start"), same(alarms, "month")
        months_between = lambda x: (a.month.year - x.year) * 12 + a.month.month - x.month
        leads.append({"category": a.category, "city_alarm": a.month.strftime("%Y-%m"),
                      "direction": a.direction,
                      "signal_lead_months": months_between(s.min()) if len(s) else np.nan,
                      "single_district_lead_months":
                          months_between(single.min()) if len(single) else np.nan})
    leads = pd.DataFrame(leads)

    def confirmed(row) -> bool:
        c = city[(city["category"] == row["category"]) & (city["direction"] == row["direction"])]
        return bool(((c["month"] - pd.Timestamp(row["start"])).abs() <= np.timedelta64(31 * LOOKBACK, "D")).any())
    sig["confirmed_by_city"] = sig.apply(confirmed, axis=1) if len(sig) else []

    summary = pd.Series({
        "district_series": n_series,
        "months_monitored": len(months),
        "district_alarms": len(alarms),
        "district_alarms_per_series_per_year": round(len(alarms) / n_series / (len(months) / 12), 3),
        "city_alarms": len(city),
        "city_alarms_preceded_by_signal": int(leads["signal_lead_months"].notna().sum()),
        "city_alarms_signal_earlier": int((leads["signal_lead_months"] > 0).sum()),
        "median_signal_lead_months": leads["signal_lead_months"].median(),
        "city_alarms_single_district_earlier": int((leads["single_district_lead_months"] > 0).sum()),
        "signal_episodes": len(sig),
        "signal_episodes_unconfirmed": int((~sig["confirmed_by_city"]).sum()) if len(sig) else 0,
    })

    out = alarms.assign(month=alarms["month"].dt.strftime("%Y-%m"))
    out[["category", "pdq", "month", "direction"]].sort_values(
        ["category", "month", "pdq"]).to_csv(RESULTS / "district_monitoring_alarms.csv", index=False)
    sig.assign(start=sig["start"].dt.strftime("%Y-%m"), end=sig["end"].dt.strftime("%Y-%m")).to_csv(
        RESULTS / "district_monitoring_signals.csv", index=False)
    leads.to_csv(RESULTS / "district_monitoring_leads.csv", index=False)
    summary.to_csv(RESULTS / "district_monitoring_summary.csv", header=["value"])

    pd.set_option("display.width", 200)
    print(summary.to_string(), "\n")
    print(leads.to_string(index=False), "\n")
    print(sig.to_string(index=False))
    theft = alarms[(alarms["category"] == "Vehicle theft") & (alarms["direction"] == "above forecast")
                   & (alarms["month"] <= "2021-12-01")].sort_values("month")
    print("\nVehicle theft, upward district alarms to end of 2021:\n", theft.to_string(index=False))


if __name__ == "__main__":
    main()
