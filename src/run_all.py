"""Run the whole study in order. About 30 minutes on 4 cores.

Usage:
    python src/run_all.py                  # download, then every analysis step
    python src/run_all.py --skip-download  # reuse data/raw/actes_criminels.csv, or rebuild
                                           # the data from the frozen snapshot if it is absent,
                                           # and the committed Toronto counts
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
# OpenBLAS picks its kernels by CPU. AVX-512 and AVX2 kernels round differently, which was
# enough to change one ARIMA order between an Intel and an AMD machine. Fixing the kernel
# makes the results the same on any x86-64 CPU with AVX2.
ENV = {**os.environ, "OPENBLAS_CORETYPE": "Haswell"}
STEPS = [
    "download_data.py",   # incident records from the open data API
    "download_toronto.py",  # Toronto auto theft counts, for toronto_signal.py
    "backtest.py",        # citywide rolling-origin forecasts
    "calibrate.py",       # conformal recalibration of intervals
    "hierarchy.py",       # district hierarchy and reconciliation
    "count_models.py",    # pooled Poisson model, count intervals, ablation
    "pooling_test.py",    # pooled vs separate training, same model
    "significance.py",    # bootstrap intervals and robustness checks
    "adaptation.py",      # short-memory ETS
    "planning.py",        # capacity plans
    "monitoring.py",      # CUSUM alarms on forecast errors
    "alarm_response.py",  # does changing the plan after an alarm help?
    "district_planning.py",  # district plans against one city plan
    "district_monitoring.py",  # do district alarms come before city alarms?
    "toronto_signal.py",  # would Toronto have warned of the vehicle-theft surge?
    "district_census.py", # 2021 census features by district
    "census_forecast.py", # do census features improve district forecasts?
    "figures.py",
    "build_page.py",
]

if __name__ == "__main__":
    steps = ([s for s in STEPS if not s.startswith("download")]
             if "--skip-download" in sys.argv else STEPS)
    for step in steps:
        start = time.time()
        print(f"== {step}", flush=True)
        subprocess.run([sys.executable, str(SRC / step)], check=True, env=ENV)
        print(f"   done in {time.time() - start:.0f}s", flush=True)
