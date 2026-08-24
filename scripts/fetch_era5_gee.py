"""Build the ERA5 monthly meteorology table from Google Earth Engine.

WHY THIS EXISTS ALONGSIDE fetch_era5.py
---------------------------------------
fetch_era5.py pulls ERA5 from the Copernicus CDS, which needs a personal
account, a licence acceptance and an API key. That is a hard blocker for
anyone without one.

MEASURED 2026-07-29: Earth Engine's ECMWF/ERA5_LAND/MONTHLY_AGGR carries 150
bands and includes every variable this project needs -- 2 m temperature,
2 m dewpoint, 10 m u/v wind, downward surface solar radiation, total
precipitation and surface pressure. Since the project is already authenticated
to Earth Engine for the Landsat work, this route needs no new credentials.

The CDS script is kept because ERA5-Land is LAND-ONLY. Over the Bay of Bengal
these fields are masked, so a sea-breeze analysis that needs the offshore wind
field must still go to CDS for plain ERA5. For AOI-mean monthly meteorology
driving Phase 3 features, land-only is the correct domain anyway -- the model
is fitted on land cells.

WATER VAPOUR FOR THE SPLIT-WINDOW ALGORITHM
-------------------------------------------
Specific Objective 1 needs the total precipitable water column, which is what
makes split-window preferable to single-channel retrieval above ~3 g/cm2.
ERA5-Land does NOT carry it. NCEP/NCAR Reanalysis `pr_wtr` does, at 2.5deg.

That coarseness is acceptable here and is standard practice in published
split-window implementations: total column water vapour is a smoothly varying
synoptic field, not a fine-scale urban one, so a 2.5deg sample is
representative over a 33 x 55 km AOI. It is emphatically NOT acceptable for
anything spatial -- do not resample pr_wtr onto the analysis grid and treat it
as a predictor.

Run from the repo root with the project venv active:
    .venv\\Scripts\\python.exe scripts\\fetch_era5_gee.py --project <ee-project>
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import load_config  # noqa: E402

OUT_PATH = Path(
    "C:/Users/you/Documents/Chennai_Urban_Heat_Project/"
    "01_Raw_Data/Meteorology/ERA5/Chennai_ERA5_Monthly.csv"
)

# ERA5-Land band -> output column. Units are preserved from source and named
# explicitly, because a column called "temp" that silently holds Kelvin is how
# a 273-degree error reaches a model.
BANDS = {
    "temperature_2m": "temp_2m_k",
    "dewpoint_temperature_2m": "dewpoint_2m_k",
    "u_component_of_wind_10m": "wind_u_10m_ms",
    "v_component_of_wind_10m": "wind_v_10m_ms",
    "surface_solar_radiation_downwards_sum": "solar_rad_down_jm2",
    "surface_net_solar_radiation_sum": "solar_rad_net_jm2",
    "total_precipitation_sum": "precip_m",
    "surface_pressure": "surface_pressure_pa",
    "potential_evaporation_sum": "potential_evap_m",
}


def _init_ee(project: str | None):
    import ee

    try:
        ee.Initialize(project=project) if project else ee.Initialize()
    except Exception as exc:  # noqa: BLE001
        print(f"Earth Engine init failed: {exc}")
        print("Pass --project <your-ee-project>, or set $EE_PROJECT.")
        sys.exit(1)
    return ee


def fetch_era5(ee, region, year_min: int, year_max: int) -> pd.DataFrame:
    coll = (
        ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
        .filterDate(f"{year_min}-01-01", f"{year_max + 1}-01-01")
        .select(list(BANDS))
    )

    def reduce_one(img):
        stats = img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=9000,  # ERA5-Land native ~9 km
            maxPixels=1e9,
            bestEffort=True,
        )
        return ee.Feature(None, stats.set("millis", img.date().millis()))

    feats = coll.map(reduce_one).getInfo()["features"]
    rows = []
    for f in feats:
        p = dict(f["properties"])
        ts = pd.to_datetime(p.pop("millis"), unit="ms")
        row = {"year": ts.year, "month": ts.month}
        for band, col in BANDS.items():
            row[col] = p.get(band)
        rows.append(row)
    return pd.DataFrame(rows)


def fetch_water_vapour(ee, region, year_min: int, year_max: int) -> pd.DataFrame:
    """Monthly mean precipitable water column, kg/m2 (== mm == 0.1 g/cm2)."""
    coll = ee.ImageCollection("NCEP_RE/surface_wv").filterDate(
        f"{year_min}-01-01", f"{year_max + 1}-01-01"
    )
    rows = []
    for year in range(year_min, year_max + 1):
        for month in range(1, 13):
            start = ee.Date.fromYMD(year, month, 1)
            sub = coll.filterDate(start, start.advance(1, "month"))
            val = (
                sub.mean()
                .reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=region,
                    scale=250000,  # NCEP is 2.5 deg; do not pretend otherwise
                    maxPixels=1e9,
                    bestEffort=True,
                )
                .get("pr_wtr")
            )
            rows.append({"year": year, "month": month, "_v": val})

    # One getInfo for the whole batch rather than 120 round trips.
    values = ee.List([r["_v"] for r in rows]).getInfo()
    for r, v in zip(rows, values, strict=True):
        r["precipitable_water_kgm2"] = v
        r.pop("_v")
    return pd.DataFrame(rows)


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived fields Phase 3 actually consumes."""
    t_c = df["temp_2m_k"] - 273.15
    td_c = df["dewpoint_2m_k"] - 273.15
    df["temp_2m_c"] = t_c.round(3)
    df["dewpoint_2m_c"] = td_c.round(3)

    # Magnus relative humidity from temperature and dewpoint.
    a, b = 17.625, 243.04
    e_td = 6.1094 * (a * td_c / (b + td_c)).apply(math.exp)
    e_t = 6.1094 * (a * t_c / (b + t_c)).apply(math.exp)
    df["relative_humidity_pct"] = (100 * e_td / e_t).clip(0, 100).round(2)
    df["vapour_pressure_hpa"] = e_td.round(3)

    u, v = df["wind_u_10m_ms"], df["wind_v_10m_ms"]
    df["wind_speed_10m_ms"] = ((u**2 + v**2) ** 0.5).round(3)
    # Meteorological convention: direction the wind blows FROM.
    df["wind_direction_deg"] = (
        (270 - (v.combine(u, math.atan2)) * 180 / math.pi) % 360
    ).round(1)

    df["precip_mm"] = (df["precip_m"] * 1000).round(3)
    # Convert kg/m2 to g/cm2 -- the unit split-window literature uses, and the
    # unit in which the ~3 g/cm2 threshold is quoted.
    if "precipitable_water_kgm2" in df.columns:
        df["precipitable_water_gcm2"] = (df["precipitable_water_kgm2"] / 10).round(4)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.environ.get("EE_PROJECT"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if OUT_PATH.exists() and not args.overwrite:
        print(f"[skip] {OUT_PATH} exists (use --overwrite)")
        return

    ee = _init_ee(args.project)
    cfg = load_config(startup_policy="warn")
    minx, miny, maxx, maxy = cfg.region.aoi.active.bbox_wgs84
    region = ee.Geometry.Rectangle([minx, miny, maxx, maxy])
    y0, y1 = cfg.region.time.year_min, cfg.region.time.year_max

    print(f"AOI {[minx, miny, maxx, maxy]}   years {y0}-{y1}")
    print("fetching ERA5-Land monthly aggregates ...")
    era = fetch_era5(ee, region, y0, y1)
    print(f"  {len(era)} months")

    print("fetching NCEP precipitable water (split-window input) ...")
    try:
        wv = fetch_water_vapour(ee, region, y0, y1)
        era = era.merge(wv, on=["year", "month"], how="left")
        print(f"  {wv['precipitable_water_kgm2'].notna().sum()} months with values")
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] water vapour fetch failed: {exc}")

    era = derive(era).sort_values(["year", "month"]).reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    era.to_csv(OUT_PATH, index=False)
    print(f"\n[ok] wrote {len(era)} rows x {len(era.columns)} cols -> {OUT_PATH}")

    miss = era.isna().sum()
    if miss.any():
        print("\ncolumns with missing values:")
        for c, n in miss[miss > 0].items():
            print(f"   {c}: {n}")

    print("\nsummer months (Mar-Jun) summary:")
    s = era[era["month"].isin(cfg.region.time.summer_months)]
    cols = [
        "temp_2m_c",
        "relative_humidity_pct",
        "wind_speed_10m_ms",
        "precipitable_water_gcm2",
    ]
    print(s[[c for c in cols if c in s.columns]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
