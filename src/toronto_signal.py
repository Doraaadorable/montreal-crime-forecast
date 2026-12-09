"""Would Toronto's auto thefts have warned of Montréal's vehicle-theft surge?

Montréal's own series gave no warning of the 2021-2023 surge (FINDINGS 2 and 4). Auto theft
rose in several Canadian cities in the same years, so another city's series might carry
the signal earlier. This script tests Toronto, the only large city whose police publish
monthly auto theft records reachable from here. The design below was written and committed
before the Toronto data was downloaded.

Availability. Toronto's records are used only as they would have been available: a month
of Toronto data is assumed usable 3 months after it ends (1 month as a best case). The
last 2 months of the download are dropped, since late reports are still arriving.
Counts as published today may differ from those published at the time.

Question A, timing. The CUSUM chart of monitoring.py (same settings, one-month-ahead ETS
errors) is run on Toronto. Is its first upward alarm, plus the publication delay, earlier
than Montréal's first upward vehicle-theft alarm (April 2021)?

Question B, forecasts. Montréal vehicle theft, the same 77 origins and horizons 1-6 as the
backtest. Growth is the log ratio of the last 3 available months to the same 3 months a
year earlier.
    Same month last year         the seasonal-naive forecast
    Own growth                   seasonal naive x exp(Montréal growth to the origin)
    Toronto growth               seasonal naive x exp(Toronto growth to origin - delay)
    Average growth               seasonal naive x exp(mean of the two growths)
    ETS                          from the backtest
The main comparison is Toronto growth against own growth: does the other city add
anything to what Montréal's recent trend already says? Error ratios get a moving-block
bootstrap interval over origins (significance.py). MASE is also reported for target
months in 2020-2022 and 2023 on.

Usage:
    python src/toronto_signal.py   # needs data/external/toronto_auto_theft_monthly.csv
                                   # and results/backtest_forecasts.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS

from data import ROOT, frozen_snapshot
from monitoring import Z80, cusum_alarms
from significance import block_bootstrap_ratio

RESULTS = ROOT / "results"
TORONTO = ROOT / "data" / "external" / "toronto_auto_theft_monthly.csv"
DELAYS = {"3-month delay": 3, "1-month delay": 1}
DROP_LAST = 2
GROWTH_MONTHS = 3
MONTREAL_FIRST_UPWARD_ALARM = pd.Timestamp("2021-04-01")


def montreal_series() -> pd.Series:
    snap = pd.read_csv(frozen_snapshot())
    s = snap[snap["category"] == "Vol de véhicule à moteur"].groupby("month")["count"].sum()
    s.index = pd.to_datetime(s.index)
    return s.asfreq("MS", fill_value=0)


def toronto_series() -> pd.Series:
    t = pd.read_csv(TORONTO, parse_dates=["month"]).set_index("month")["occurred"]
    return t.loc["2015-01-01":].iloc[:-DROP_LAST].asfreq("MS")


def growth(s: pd.Series, end: pd.Timestamp) -> float:
    recent = s.loc[:end].tail(GROWTH_MONTHS)
    if len(recent) < GROWTH_MONTHS or recent.index[-1] != end:
        return np.nan
    before = s.reindex(recent.index - pd.DateOffset(years=1))
    return float(np.log(recent.sum() / before.sum()))


def toronto_alarms(tor: pd.Series, first_origin: pd.Timestamp) -> pd.DataFrame:
    df = pd.DataFrame({"unique_id": "Toronto", "ds": tor.index, "y": tor.to_numpy(float)})
    n_windows = int(((tor.index > first_origin)).sum())
    sf = StatsForecast(models=[AutoETS(season_length=12)], freq="MS", n_jobs=1)
    cv = sf.cross_validation(df=df, h=1, n_windows=n_windows, step_size=1, level=[80])
    sigma = (cv["AutoETS-hi-80"] - cv["AutoETS-lo-80"]) / (2 * Z80)
    z = ((cv["y"] - cv["AutoETS"]) / sigma).set_axis(cv["ds"]).sort_index()
    return cusum_alarms(z)


def main() -> None:
    mtl, tor = montreal_series(), toronto_series()
    long = pd.read_parquet(RESULTS / "backtest_forecasts.parquet")
    vt = long[long["unique_id"] == "Vehicle theft"]
    base = vt[vt["model"] == "SeasonalNaive"][["ds", "cutoff", "horizon", "y", "scale",
                                               "forecast"]].rename(columns={"forecast": "sn"})
    ets = vt[vt["model"] == "AutoETS"][["ds", "cutoff", "forecast"]].rename(
        columns={"forecast": "ets"})
    d = base.merge(ets, on=["ds", "cutoff"], validate="one_to_one")

    rows, ratios, timing = [], [], []
    alarms = toronto_alarms(tor, d["cutoff"].min())
    up = alarms[alarms["direction"] == "above forecast"]
    alarms.assign(month=alarms["month"].dt.strftime("%Y-%m")).to_csv(
        RESULTS / "toronto_alarms.csv", index=False)
    for label, delay in DELAYS.items():
        g_own = d["cutoff"].map(lambda t: growth(mtl, t))
        g_tor = d["cutoff"].map(lambda t: growth(tor, t - pd.DateOffset(months=delay)))
        f = {"Same month last year": d["sn"],
             "Own growth": d["sn"] * np.exp(g_own),
             "Toronto growth": d["sn"] * np.exp(g_tor),
             "Average growth": d["sn"] * np.exp((g_own + g_tor) / 2),
             "ETS": d["ets"]}
        ok = g_tor.notna()
        errors = {k: ((d["y"] - v).abs() / d["scale"])[ok] for k, v in f.items()}
        periods = {"All target months": d["ds"].dt.year > 0,
                   "2020 to 2022": d["ds"].dt.year.between(2020, 2022),
                   "2023 on": d["ds"].dt.year >= 2023}
        for period, mask in periods.items():
            for k, e in errors.items():
                rows.append({"delay": label, "period": period, "method": k,
                             "MASE": e[mask[ok]].mean(), "forecasts": int(mask[ok].sum())})
        per_origin = {k: e.groupby(d.loc[ok, "cutoff"]).sum().sort_index()
                      for k, e in errors.items()}
        for a, b in [("Toronto growth", "Own growth"), ("Toronto growth", "ETS"),
                     ("Average growth", "Own growth"), ("Own growth", "ETS")]:
            r, lo, hi = block_bootstrap_ratio(per_origin[a].to_numpy(), per_origin[b].to_numpy())
            ratios.append({"delay": label, "comparison": f"{a} / {b}", "error_ratio": round(r, 3),
                           "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                           "verdict": "A better" if hi < 1 else "B better" if lo > 1
                           else "not distinguishable"})
        first = up[up["month"] >= "2020-01-01"]["month"].min()
        timing.append({"delay": label,
                       "toronto_first_upward_alarm_from_2020":
                           first.strftime("%Y-%m") if pd.notna(first) else None,
                       "usable_in_montreal": (first + pd.DateOffset(months=delay)).strftime("%Y-%m")
                           if pd.notna(first) else None,
                       "montreal_first_upward_alarm": MONTREAL_FIRST_UPWARD_ALARM.strftime("%Y-%m"),
                       "months_earlier": (MONTREAL_FIRST_UPWARD_ALARM.year * 12
                                          + MONTREAL_FIRST_UPWARD_ALARM.month
                                          - (first.year * 12 + first.month + delay))
                           if pd.notna(first) else None})

    table = pd.DataFrame(rows).round(3)
    table.to_csv(RESULTS / "toronto_signal_mase.csv", index=False)
    pd.DataFrame(ratios).to_csv(RESULTS / "toronto_signal_ratios.csv", index=False)
    pd.DataFrame(timing).to_csv(RESULTS / "toronto_signal_timing.csv", index=False)

    yearly = pd.DataFrame({"Montréal": mtl, "Toronto": tor}).dropna()
    yearly = yearly.groupby(yearly.index.year).sum()
    yearly = yearly[yearly.index <= 2025]
    (yearly / yearly.loc[2019] * 100).round(0).to_csv(RESULTS / "toronto_yearly_index.csv")

    pd.set_option("display.width", 200)
    print(table.pivot_table(index=["delay", "method"], columns="period", values="MASE",
                            sort=False).to_string())
    print("\n", pd.DataFrame(ratios).to_string(index=False))
    print("\n", pd.DataFrame(timing).to_string(index=False))
    print("\nToronto alarms:\n", alarms.to_string(index=False))
    print("\nYearly counts, 2019 = 100:\n", (yearly / yearly.loc[2019] * 100).round(0).to_string())


if __name__ == "__main__":
    main()
