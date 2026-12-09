"""After a CUSUM alarm, should the capacity plan change?

monitoring.py raises an alarm when one-month-ahead errors drift in one direction.
planning.py plans to the 90th percentile of the ETS forecast. This script asks whether a
fixed response to an alarm lowers the planning cost. The design below was written and
committed before any response rule was scored.

Timing. An alarm for month m uses data up to m, so it can change plans made at forecast
origins m, m+1 and m+2 (a response window of 3 months, every horizon from those origins).
Overlapping windows in one category are merged; a later alarm restarts the window.

Candidate rules (no tuned constants):
    No response            plan = upper end of the 80% interval (the planning.py plan)
    Always raise           plan = upper end of the 95% interval, every month
    Wider after upward     after an upward alarm, plan = upper end of the 95% interval
    Shift after upward     after an upward alarm, plan = 80% upper end + the mean of the
                           last 3 one-month errors at the alarm (only if positive)
    Shift both ways        after any alarm, plan = 80% upper end + that mean error,
                           whatever its sign

Development and evaluation. Forecast origins up to December 2021 are the development
period (9 alarms, 4 upward); origins from January 2022 are the evaluation period (4 alarms,
all upward). The rule with the lowest cost in development is the one carried forward; it
is compared with "No response" and "Always raise" in evaluation. All rules are reported in
both periods so the choice can be checked.

Primary measure: one-month-ahead plans, cost as in planning.py (shortfall weighted 9 to 1
against spare capacity, scaled by the seasonal-naive error). Plans outside response
windows are identical under the alarm rules, so differences come only from the windows.
Each alarm episode is also reported separately: with this few alarms, how many episodes a
rule helps matters more than the pooled average.

Usage:
    python src/alarm_response.py   # needs backtest_forecasts.parquet, monitoring_alarms.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from planning import score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WINDOW = 3           # origins affected by an alarm, including the alarm month
ERROR_MONTHS = 3     # one-month errors averaged for the shift rules
LAST_DEV_ORIGIN = pd.Timestamp("2021-12-01")
RULES = ["No response", "Always raise", "Wider after upward", "Shift after upward",
         "Shift both ways"]


def response_windows(alarms: pd.DataFrame, one: pd.DataFrame) -> pd.DataFrame:
    """One row per (category, origin) inside a window, with the alarm that opened it."""
    rows = []
    for cat, g in alarms.groupby("category"):
        errors = one[one["unique_id"] == cat].set_index("ds").sort_index()
        errors = errors["y"] - errors["forecast"]
        g = g.sort_values("month")
        for i, alarm in enumerate(g.itertuples()):
            start = pd.Timestamp(alarm.month)
            end = start + pd.DateOffset(months=WINDOW - 1)
            if i + 1 < len(g):  # a later alarm restarts the window
                end = min(end, pd.Timestamp(g.iloc[i + 1]["month"]) - pd.DateOffset(months=1))
            shift = errors.loc[:start].tail(ERROR_MONTHS).mean()
            for origin in pd.date_range(start, end, freq="MS"):
                rows.append({"unique_id": cat, "cutoff": origin, "alarm": alarm.month,
                             "direction": alarm.direction, "shift": shift})
    return pd.DataFrame(rows)


def plans(ets: pd.DataFrame) -> dict[str, pd.Series]:
    upward = ets["direction"] == "above forecast"
    alarmed = ets["direction"].notna()
    shift = ets["shift"].fillna(0.0)
    return {
        "No response": ets["hi80"],
        "Always raise": ets["hi95"],
        "Wider after upward": ets["hi95"].where(upward, ets["hi80"]),
        "Shift after upward": ets["hi80"] + shift.clip(lower=0).where(upward, 0.0),
        "Shift both ways": ets["hi80"] + shift.where(alarmed, 0.0),
    }


def main() -> None:
    long = pd.read_parquet(RESULTS / "backtest_forecasts.parquet")
    ets = long[long["model"] == "AutoETS"].reset_index(drop=True)
    one = ets[ets["horizon"] == 1]
    alarms = pd.read_csv(RESULTS / "monitoring_alarms.csv")

    windows = response_windows(alarms, one)
    ets = ets.merge(windows, on=["unique_id", "cutoff"], how="left", validate="many_to_one")
    ets["period"] = np.where(ets["cutoff"] <= LAST_DEV_ORIGIN, "Development", "Evaluation")
    candidate = plans(ets)

    rows = []
    for horizons, mask_h in {"One month ahead": ets["horizon"] == 1,
                             "All horizons": ets["horizon"] > 0}.items():
        for period in ["Development", "Evaluation", "All origins"]:
            mask = mask_h & ((ets["period"] == period) | (period == "All origins"))
            for rule in RULES:
                rows.append({"horizons": horizons, "period": period, "rule": rule,
                             **score(ets[mask], candidate[rule][mask])})
    flat = pd.DataFrame(rows)
    table = flat.set_index(["horizons", "period", "rule"]).round(4)
    table.to_csv(RESULTS / "alarm_response.csv")
    pd.set_option("display.width", 200)
    print(table.to_string())

    dev = flat[(flat["horizons"] == "One month ahead")
               & (flat["period"] == "Development")].set_index("rule")
    alarm_rules = ["Wider after upward", "Shift after upward", "Shift both ways"]
    chosen = dev.loc[alarm_rules, "cost"].idxmin()
    print(f"\nChosen in development: {chosen}")

    # Episodes: summed cost inside each window, one month ahead, relative to no response.
    inside = ets[(ets["horizon"] == 1) & ets["alarm"].notna()]
    episodes = []
    for (cat, alarm), g in inside.groupby(["unique_id", "alarm"]):
        row = {"category": cat, "alarm": alarm, "direction": g["direction"].iloc[0],
               "period": g["period"].iloc[0], "months": len(g),
               "shift": round(float(g["shift"].iloc[0]), 1)}
        base = score(g, candidate["No response"][g.index])["cost"] * len(g)
        for rule in RULES[1:]:
            row[rule] = round(score(g, candidate[rule][g.index])["cost"] * len(g) - base, 3)
        episodes.append(row)
    episodes = pd.DataFrame(episodes).sort_values("alarm")
    episodes.to_csv(RESULTS / "alarm_response_episodes.csv", index=False)
    print("\nCost change inside each window, one month ahead (negative = rule helped):\n",
          episodes.to_string(index=False))

    summary = pd.DataFrame({
        rule: {"episodes_helped": int((episodes[rule] < 0).sum()),
               "episodes_hurt": int((episodes[rule] > 0).sum()),
               "episodes_helped_evaluation":
                   int((episodes.loc[episodes["period"] == "Evaluation", rule] < 0).sum()),
               "episodes_evaluation": int((episodes["period"] == "Evaluation").sum())}
        for rule in alarm_rules}).T
    summary["chosen_in_development"] = summary.index == chosen
    summary.to_csv(RESULTS / "alarm_response_summary.csv")
    print("\n", summary.to_string())


if __name__ == "__main__":
    main()
