"""Download Toronto Police auto theft occurrences and save monthly counts.

Source: Toronto Police Service Public Safety Data Portal, "Auto Theft Open Data"
(Open Government Licence - Toronto). One row per offence or vehicle, so several rows can
share an occurrence number; occurrences are counted once.

Only monthly counts are committed (data/external/toronto_auto_theft_monthly.csv), by month
of occurrence and by month of report, in Toronto local time. The raw rows are not kept.

Usage:
    python src/download_toronto.py
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from data import ROOT

LAYER = ("https://services.arcgis.com/S9th0jAJ7bqgIRjw/arcgis/rest/services/"
         "Auto_Theft_Open_Data/FeatureServer/0")
FIELDS = ["OBJECTID", "EVENT_UNIQUE_ID", "OCC_DATE", "REPORT_DATE"]
PAGE = 2000
OUT = ROOT / "data" / "external" / "toronto_auto_theft_monthly.csv"
USER_AGENT = "montreal-crime-forecast analysis"


def get(params: dict, retries: int = 4) -> dict:
    url = f"{LAYER}/query?" + urllib.parse.urlencode({**params, "f": "json"})
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)
            if "error" in out:
                raise RuntimeError(out["error"])
            return out
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError


def main() -> None:
    total = get({"where": "1=1", "returnCountOnly": "true"})["count"]
    rows = []
    for offset in range(0, total, PAGE):
        page = get({"where": "1=1", "outFields": ",".join(FIELDS), "orderByFields": "OBJECTID",
                    "resultOffset": offset, "resultRecordCount": PAGE,
                    "returnGeometry": "false"})
        rows += [f["attributes"] for f in page["features"]]
    df = pd.DataFrame(rows)
    assert len(df) == total, (len(df), total)

    events = df.drop_duplicates("EVENT_UNIQUE_ID").copy()
    for col in ["OCC_DATE", "REPORT_DATE"]:
        local = pd.to_datetime(events[col], unit="ms", utc=True).dt.tz_convert("America/Toronto")
        events[col] = local.dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    occurred = events.groupby("OCC_DATE").size().rename("occurred")
    reported = events.groupby("REPORT_DATE").size().rename("reported")
    monthly = pd.concat([occurred, reported], axis=1).fillna(0).astype(int)
    monthly = monthly.loc["2014-01-01":].asfreq("MS", fill_value=0)
    monthly.index.name = "month"
    monthly.index = monthly.index.strftime("%Y-%m")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(OUT)

    manifest = {
        "source": "https://data.torontopolice.on.ca/ (Auto Theft Open Data)",
        "layer": LAYER,
        "licence": "Open Government Licence - Toronto",
        "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": int(total),
        "occurrences": int(len(events)),
        "first_month": monthly.index[0],
        "last_month": monthly.index[-1],
        "sha256_monthly_csv": hashlib.sha256(OUT.read_bytes()).hexdigest(),
    }
    (OUT.parent / "toronto_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
