"""Build time-invariant district (PDQ) characteristics from the 2021 census, for
district_census.py. Needs network access and geopandas; its outputs are committed.

Sources (all open data, CC BY 4.0 or Open Government Licence - Canada):
  - Police district (PDQ) boundaries: Ville de Montréal, "Limite des secteurs de poste de
    quartier de police", CSV with WKT polygons in MTM zone 8 (EPSG:2950), read through the
    portal's datastore API.
  - 2021 census variables by dissemination area (DA): Ville de Montréal, "Indice d'équité
    des milieux de vie, 2026 - agglomération", datastore API. Only census variables are kept.
    The index's crime counts, its urban-safety dimension and the composite index are crime
    data and are excluded, as is the share of visible minorities or Indigenous identity (an
    ethical choice: the analysis does not explain crime with ethnic composition).
  - DA locations: Statistics Canada 2016 dissemination area boundary file, mirrored on
    ftp.maps.canada.ca (the 2021 file could not be downloaded from statcan.gc.ca). A 2021 DA
    is located by the 2016 DA with the same code; codes that changed are reported.

Each DA is assigned to the PDQ whose boundary contains its representative point. The
portal's datastore truncates long text at 65,535 characters, which cuts the boundary of
PDQ 3 (West Island), so DAs outside the 27 complete boundaries are assigned to the PDQ that
most incidents inside the DA belong to (incident points from the same portal; locations
are rounded to street intersections). The same incident vote checks the boundary-based
assignment. PDQ values are population-weighted means of DA shares; density is residents per
km2 of DA area from the Statistics Canada boundaries, so every PDQ is measured the same
way, including PDQ 3. These boundaries include some water along the shore (626 km2 in all),
so density is understated for shoreline districts.

Usage:
    pip install geopandas shapely pyogrio
    python src/district_census_prepare.py PATH/TO/dissemination_areas_en.gdb.zip [POINTS.csv]

POINTS.csv (optional): incident points already downloaded from the same resource, with
columns PDQ, LONGITUDE, LATITUDE; otherwise they are downloaded.
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import geopandas as gpd
import pandas as pd
from shapely import wkt
from shapely.errors import GEOSException

from data import PDQ_MERGERS, ROOT

OUT = ROOT / "data" / "geo"
API = "https://donnees.montreal.ca/api/3/action/datastore_search"
PDQ_RESOURCE = "d3836ea6-8a74-444c-8a82-a48dec91d8f0"
CENSUS_RESOURCE = "61954b72-c0f5-48dc-8d86-0b66db744170"
INCIDENT_RESOURCE = "c6f482bf-bf0f-4960-8b2f-9982c211addd"
USER_AGENT = "montreal-crime-forecast analysis"  # the portal refuses the default
DA_SOURCE = ("https://ftp.maps.canada.ca/pub/statcan_statcan/Census_Recensement/"
             "dissemination_areas/dissemination_areas_en.gdb.zip")

# Fixed before looking at any result.
CENSUS_VARIABLES = {
    "MPC21": "pct_low_income",                 # below the market basket measure poverty line
    "pct_sansdiplome25_64": "pct_no_diploma",  # aged 25-64 without a high-school diploma
    "pct_immigrantrecent": "pct_recent_immigrants",  # immigrated 2016-2021
    "pct_monoparentale": "pct_lone_parent",    # female lone-parent households
}
EXCLUDED = ["nb_atre_crimes", "nb_mefait", "Score_securite", "ACP_securite", "Indice_emv",
            "niveau", "nb_Collisions", "pct_identiteautoch_minorite"]


def parse(text: str):
    try:
        return wkt.loads(text)
    except GEOSException:  # truncated by the datastore
        return None


def datastore(resource: str, fields: str | None = None, page: int = 5000) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        params = {"resource_id": resource, "limit": page, "offset": offset, "sort": "_id"}
        if fields:
            params["fields"] = fields
        query = urllib.parse.urlencode(params)
        request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": USER_AGENT})
        result = json.load(urllib.request.urlopen(request, timeout=180))["result"]
        rows += result["records"]
        offset += len(result["records"])
        if not result["records"] or offset >= result["total"]:
            return pd.DataFrame(rows).drop(columns="_id", errors="ignore")


def district_table(assign: pd.DataFrame) -> pd.DataFrame:
    """Population-weighted district shares. Each variable uses its own denominator: the
    population of the areas where that variable is reported. The weights are total
    population, so the education, immigration and household shares are approximations
    (their true bases are adults 25-64, all residents, and households)."""
    a = assign.dropna(subset=["pdq"]).copy()
    a["pdq"] = a["pdq"].astype(int)
    shares = list(CENSUS_VARIABLES.values())
    numerator = a[shares].multiply(a["population"], axis=0).groupby(a["pdq"]).sum()
    denominator = a[shares].notna().multiply(a["population"], axis=0).groupby(a["pdq"]).sum()
    district = (numerator / denominator).join(a.groupby("pdq")[["population", "area_km2"]].sum())
    district["density_per_km2"] = district["population"] / district["area_km2"]
    return district.reset_index().round(3)


def main(gdb_zip: str, points_csv: str | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    raw = datastore(PDQ_RESOURCE)
    raw["geometry"] = raw["wkt"].map(parse)
    truncated = sorted(raw.loc[raw["geometry"].isna(), "PDQ"].astype(int))
    pdq = gpd.GeoDataFrame({"pdq": raw["PDQ"].astype(int)}, geometry=raw["geometry"],
                           crs="EPSG:2950").dropna(subset=["geometry"])

    census = datastore(CENSUS_RESOURCE)
    keep = ["ADIDU", "NOM", "TYPE", "tot_pop"] + list(CENSUS_VARIABLES)
    census = census[keep].rename(columns={"ADIDU": "dauid", "NOM": "territory", "TYPE": "type",
                                          "tot_pop": "population", **CENSUS_VARIABLES})
    census["dauid"] = census["dauid"].astype(str)
    for col in ["population", *CENSUS_VARIABLES.values()]:
        census[col] = pd.to_numeric(census[col], errors="coerce")

    da = gpd.read_file(f"/vsizip/{gdb_zip}/dissemination_areas_en.gdb", where="CDUID = '2466'")
    da = da[["DAUID", "geometry"]].rename(columns={"DAUID": "dauid"})
    da["area_km2"] = da.to_crs("EPSG:2950").geometry.area / 1e6  # MTM 8: little distortion here
    points = gpd.GeoDataFrame({"dauid": da["dauid"]},
                              geometry=da.geometry.representative_point(), crs=da.crs)
    points = points.to_crs("EPSG:2950")
    by_boundary = gpd.sjoin(points, pdq[["pdq", "geometry"]], how="left", predicate="within")
    by_boundary = by_boundary.drop_duplicates("dauid").set_index("dauid")["pdq"]

    inc = (pd.read_csv(points_csv) if points_csv
           else datastore(INCIDENT_RESOURCE, fields="PDQ,LONGITUDE,LATITUDE", page=50000))
    inc = inc.dropna(subset=["PDQ", "LONGITUDE", "LATITUDE"])
    inc["pdq"] = pd.to_numeric(inc["PDQ"]).astype(int).replace(PDQ_MERGERS)
    inc = gpd.GeoDataFrame({"pdq": inc["pdq"]}, crs="EPSG:4326", geometry=gpd.points_from_xy(
        pd.to_numeric(inc["LONGITUDE"]), pd.to_numeric(inc["LATITUDE"]))).to_crs(da.crs)
    inc = inc[inc["pdq"] != 50]  # the metro unit has no territory
    hits = gpd.sjoin(inc, da[["dauid", "geometry"]], how="inner", predicate="within")
    by_vote = (hits.groupby(["dauid", "pdq"]).size().rename("n").reset_index()
               .sort_values("n", ascending=False).drop_duplicates("dauid")
               .set_index("dauid")["pdq"])

    both = pd.concat([by_boundary.rename("boundary"), by_vote.rename("vote")], axis=1)
    checked = both.dropna()
    agreement = float((checked["boundary"] == checked["vote"]).mean())
    both["pdq"] = both["boundary"].fillna(both["vote"])
    both["method"] = both["boundary"].notna().map({True: "boundary", False: "incident vote"})
    both.loc[both["pdq"].isna(), "method"] = "unassigned"

    assign = census.merge(both[["pdq", "method"]], left_on="dauid", right_index=True, how="left")
    assign = assign.merge(da[["dauid", "area_km2"]], on="dauid", how="left")
    pop = assign["population"].fillna(0)
    report = {
        "das_2021": len(census), "population_2021": int(pop.sum()),
        "das_without_2016_code": int((~assign["dauid"].isin(points["dauid"])).sum()),
        "population_without_2016_code": int(pop[~assign["dauid"].isin(points["dauid"])].sum()),
        "pdq_boundaries_truncated": truncated,
        "das_by_method": assign["method"].fillna("no 2016 location").value_counts().to_dict(),
        "boundary_vs_incident_vote_agreement": round(agreement, 4),
        "das_compared": int(len(checked)),
        "population_assigned_share": round(float(pop[assign["pdq"].notna()].sum() / pop.sum()), 4),
        "da_area_km2_total": round(float(da["area_km2"].sum()), 1),
    }
    assign[["dauid", "territory", "type", "population", *CENSUS_VARIABLES.values(), "area_km2",
            "pdq", "method"]].to_csv(
        OUT / "census_da_2021.csv", index=False)

    district = district_table(assign)
    district.to_csv(OUT / "pdq_census_2021.csv", index=False)

    meta = {"created_utc": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}",
            "pdq_boundaries": f"donnees.montreal.ca datastore {PDQ_RESOURCE}",
            "census": f"donnees.montreal.ca datastore {CENSUS_RESOURCE} (2021 census by DA)",
            "da_locations": DA_SOURCE + " (2016 boundaries)",
            "incident_points": f"donnees.montreal.ca datastore {INCIDENT_RESOURCE}",
            "variables": CENSUS_VARIABLES, "excluded": EXCLUDED, **report}
    (OUT / "README.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(district.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
