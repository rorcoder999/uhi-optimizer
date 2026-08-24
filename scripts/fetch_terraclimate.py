"""TerraClimate monthly water-balance and climate variables at ~4 km.

WHAT IT ADDS OVER ERA5
----------------------
ERA5-Land gives temperature, humidity, wind and radiation at ~9 km.
TerraClimate adds the WATER BALANCE, at ~4 km -- more than twice the spatial
detail over an AOI only 33 x 55 km, where ERA5 resolves barely 4 x 6 cells.

The variables that matter for this project:

  vpd   vapour pressure deficit (kPa)
        The direct physical driver of evapotranspiration. Cooling from trees
        and green roofs is largely latent-heat transfer, and VPD sets how hard
        the atmosphere pulls water out of a leaf. Phase 6 models an
        "evapotranspiration proxy" for the greening interventions; this is the
        variable that proxy should be built on, rather than temperature alone.

  aet   actual evapotranspiration (mm)      what the surface REALLY transpires
  pet   potential evapotranspiration (mm)   what it COULD given the energy
        The gap between them is moisture limitation. A greening intervention
        in a place where aet is already near pet has little headroom to cool
        further; where aet << pet, irrigation is as important as planting.

  soil  soil moisture (mm)     the store that sustains transpiration
  def   climatic water deficit (mm)
  pdsi  Palmer drought severity index
  srad  downward shortwave (W/m2), vs = wind speed (m/s)
  tmmn / tmmx  monthly min/max air temperature (degC)

COVERAGE CAVEAT
---------------
MEASURED: TerraClimate covers 2016-2024 over this AOI; 2025 is NOT yet
published. That is 9 of the 10 requested years. Any feature built on it must
either stop at 2024 or carry an explicit gap for 2025 -- silently
forward-filling the last year would fabricate a drought state.

Run:
    .venv\\Scripts\\python.exe scripts\\fetch_terraclimate.py --project <ee-project>
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import load_config  # noqa: E402

PROJECT_ROOT = Path("C:/Users/you/Documents/Chennai_Urban_Heat_Project")
CSV_PATH = "01_Raw_Data/Meteorology/TerraClimate/Chennai_TerraClimate_Monthly.csv"
RASTER_TEMPLATE = "01_Raw_Data/Meteorology/TerraClimate/Chennai_TerraClimate_{year}.tif"

LAST_YEAR_AVAILABLE = 2024  # measured; 2025 not yet published

# TerraClimate stores several variables as scaled integers.
SCALES = {
    "aet": 0.1,
    "def": 0.1,
    "pet": 0.1,
    "soil": 0.1,
    "vap": 0.001,
    "vpd": 0.01,
    "vs": 0.01,
    "tmmn": 0.1,
    "tmmx": 0.1,
    "pdsi": 0.01,
}

RASTER_BANDS = ["vpd", "aet", "pet", "soil", "srad"]
CSV_BANDS = [
    "vpd",
    "aet",
    "pet",
    "soil",
    "def",
    "pdsi",
    "srad",
    "vs",
    "tmmn",
    "tmmx",
    "pr",
]


def _init_ee(project: str | None):
    import ee

    try:
        ee.Initialize(project=project) if project else ee.Initialize()
    except Exception as exc:  # noqa: BLE001
        print(f"Earth Engine init failed: {exc}")
        sys.exit(1)
    return ee


def _scaled(ee, img, bands: list[str]):
    """Apply each band's documented scale factor.

    Skipping this silently returns integers 100x too large for VPD and 10x for
    the water-balance terms -- values that still look like plausible numbers,
    which is what makes the mistake dangerous.
    """
    out = []
    for b in bands:
        band = img.select(b)
        if b in SCALES:
            band = band.multiply(SCALES[b])
        out.append(band.rename(b))
    return ee.Image.cat(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.environ.get("EE_PROJECT"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-rasters", action="store_true")
    args = parser.parse_args()

    import geemap

    ee = _init_ee(args.project)
    cfg = load_config(startup_policy="warn")
    reg = cfg.region
    minx, miny, maxx, maxy = reg.aoi.active.bbox_wgs84
    region = ee.Geometry.Rectangle([minx, miny, maxx, maxy])
    months = reg.time.summer_months
    y0 = reg.time.year_min
    y1 = min(reg.time.year_max, LAST_YEAR_AVAILABLE)

    if y1 < reg.time.year_max:
        print(
            f"NOTE: config requests {reg.time.year_max} but TerraClimate ends at "
            f"{LAST_YEAR_AVAILABLE}. Fetching {y0}-{y1}; "
            f"{reg.time.year_max - y1} year(s) will be genuinely absent, not filled.\n"
        )

    coll = ee.ImageCollection("IDAHO_EPSCOR/TERRACLIMATE").filterDate(
        f"{y0}-01-01", f"{y1 + 1}-01-01"
    )

    # --- monthly AOI-mean table -------------------------------------------
    def reduce_one(img):
        stats = _scaled(ee, img, CSV_BANDS).reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=4000,
            maxPixels=1e9,
            bestEffort=True,
        )
        return ee.Feature(None, stats.set("millis", img.date().millis()))

    print(f"fetching TerraClimate monthly means {y0}-{y1} ...")
    feats = coll.map(reduce_one).getInfo()["features"]
    rows = []
    for f in feats:
        p = dict(f["properties"])
        ts = pd.to_datetime(p.pop("millis"), unit="ms")
        row = {"year": ts.year, "month": ts.month}
        row.update({b: p.get(b) for b in CSV_BANDS})
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["year", "month"]).reset_index(drop=True)

    out_csv = PROJECT_ROOT / CSV_PATH
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[ok] {len(df)} rows -> {out_csv}")

    # --- summer rasters, per year -----------------------------------------
    if not args.no_rasters:
        print(f"\nfetching summer composites, bands {RASTER_BANDS} ...")
        for year in range(y0, y1 + 1):
            out = PROJECT_ROOT / RASTER_TEMPLATE.format(year=year)
            if out.exists() and not args.overwrite:
                print(f"[skip]  {out.name} exists")
                continue
            start = ee.Date.fromYMD(year, months[0], 1)
            end = ee.Date.fromYMD(year, months[-1], 1).advance(1, "month")
            img = (
                coll.filterDate(start, end)
                .map(lambda i: _scaled(ee, i, RASTER_BANDS))
                .mean()
                .clip(region)
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            try:
                geemap.ee_export_image(
                    img,
                    filename=str(out),
                    scale=4000,
                    region=region,
                    file_per_band=False,
                )
                print(f"[ok]    {out.name}" if out.exists() else f"[FAIL]  {out.name}")
            except Exception as exc:  # noqa: BLE001
                print(f"[FAIL]  {out.name}: {exc}")

    # --- summary -----------------------------------------------------------
    s = df[df["month"].isin(months)]
    print(f"\nSUMMER means (months {months}), {y0}-{y1}:")
    for col, unit, label in [
        ("vpd", "kPa", "vapour pressure deficit"),
        ("aet", "mm", "actual evapotranspiration"),
        ("pet", "mm", "potential evapotranspiration"),
        ("soil", "mm", "soil moisture"),
        ("tmmx", "degC", "max air temperature"),
    ]:
        if col in s:
            print(f"  {label:<28} {s[col].mean():>8.2f} {unit}")

    if {"aet", "pet"}.issubset(s.columns) and s["pet"].mean():
        ratio = s["aet"].mean() / s["pet"].mean()
        print(f"\n  AET/PET ratio in summer: {ratio:.2f}")
        print(
            "  This is the moisture-limitation headroom. Near 1.0 means the"
            "\n  surface already transpires all the energy allows, so planting"
            "\n  alone buys little extra cooling; well below 1.0 means water,"
            "\n  not vegetation, is the binding constraint and irrigation"
            "\n  matters as much as canopy."
        )


if __name__ == "__main__":
    main()
