"""Sentinel-2 index stack at 10 m, for SO1 emissivity and SO2 downscaling.

WHAT THIS SUPPLIES
------------------
Specific Objective 1 wants emissivity from Sentinel-2 fractional vegetation
cover (the tracker records R-squared 0.78 for Fcover-based emissivity against
0.26 for standard products). Specific Objective 2 wants a 10 m predictor stack
to sharpen the thermal product to street scale.

Bands out: NDVI, NDBI, NDWI, FVC.
FVC is included here (unlike the Landsat fetch, where it was dropped as
derivable) because it is the direct emissivity input and its NDVI thresholds
are a modelling choice worth freezing alongside the data.

THE 2016-2018 PROBLEM, AND WHY TWO COLLECTIONS
----------------------------------------------
MEASURED 2026-07-29: Sentinel-2 L2A (surface reflectance) summer scene counts
over this AOI are 2016=2, 2017=0, 2018=1, then ~50/yr from 2019. L2A simply
cannot cover the first three years of the requested decade.

L1C (top-of-atmosphere) does: COPERNICUS/S2_HARMONIZED starts in 2015.

So this script uses L2A from 2019 and falls back to L1C for 2016-2018, and
records which was used per year. That is a real compromise, not a free lunch:
TOA reflectance carries atmospheric scattering that surface reflectance has
removed, so NDVI from L1C runs slightly LOWER than from L2A over the same
ground, and the two sub-periods are not strictly comparable. For a
threshold-based FVC and for relative downscaling predictors this is tolerable;
for an absolute NDVI trend across 2016-2025 it is NOT -- use the Landsat
indices series for trends, which is single-sensor across the whole decade.

Run:
    .venv\\Scripts\\python.exe scripts\\fetch_sentinel2.py --project <ee-project>
    .venv\\Scripts\\python.exe scripts\\fetch_sentinel2.py --project X --scale 20
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from gee_tiled_export import export_tiled  # noqa: E402

from app.core.config import load_config  # noqa: E402

PROJECT_ROOT = Path("C:/Users/you/Documents/Chennai_Urban_Heat_Project")
OUT_TEMPLATE = "01_Raw_Data/Satellite/Sentinel2/Chennai_S2_Indices_{year}.tif"

L2A_FROM_YEAR = 2019  # below this, L2A coverage over Chennai is unusable
NDVI_SOIL, NDVI_VEG = 0.2, 0.5
BAND_NAMES = ["NDVI", "NDBI", "NDWI", "FVC"]


def _init_ee(project: str | None):
    import ee

    try:
        ee.Initialize(project=project) if project else ee.Initialize()
    except Exception as exc:  # noqa: BLE001
        print(f"Earth Engine init failed: {exc}")
        sys.exit(1)
    return ee


def _mask_l2a(ee, img):
    """Scene Classification Layer mask: shadow, cloud, cirrus."""
    scl = img.select("SCL")
    bad = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10))
    return img.updateMask(bad.Not())


def _mask_l1c(ee, img):
    """QA60 opaque-cloud and cirrus bitmask. L1C has no SCL."""
    qa = img.select("QA60")
    cloud = qa.bitwiseAnd(1 << 10).eq(0)
    cirrus = qa.bitwiseAnd(1 << 11).eq(0)
    return img.updateMask(cloud.And(cirrus))


def _indices(ee, img):
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndbi = img.normalizedDifference(["B11", "B8"]).rename("NDBI")
    ndwi = img.normalizedDifference(["B3", "B8"]).rename("NDWI")
    fvc = (
        ndvi.subtract(NDVI_SOIL)
        .divide(NDVI_VEG - NDVI_SOIL)
        .clamp(0, 1)
        .pow(2)
        .rename("FVC")
    )
    return ee.Image.cat([ndvi, ndbi, ndwi, fvc])


def build_year(ee, year: int, region, months: list[int]):
    """Median summer index stack for one year. Returns (image, source, n)."""
    start = ee.Date.fromYMD(year, months[0], 1)
    end = ee.Date.fromYMD(year, months[-1], 1).advance(1, "month")

    if year >= L2A_FROM_YEAR:
        cid, masker, source = "COPERNICUS/S2_SR_HARMONIZED", _mask_l2a, "L2A"
    else:
        cid, masker, source = "COPERNICUS/S2_HARMONIZED", _mask_l1c, "L1C"

    coll = ee.ImageCollection(cid).filterBounds(region).filterDate(start, end)
    n = coll.size()
    stack = coll.map(lambda i: _indices(ee, masker(ee, i)))
    return stack.select(BAND_NAMES).median().clip(region), source, n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.environ.get("EE_PROJECT"))
    parser.add_argument("--years", type=int, nargs="+")
    parser.add_argument("--scale", type=float, default=10.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ee = _init_ee(args.project)
    cfg = load_config(startup_policy="warn")
    reg = cfg.region

    proj_crs = reg.crs.projected
    bounds_m = tuple(reg.aoi.effective.bbox_utm44n)
    minx, miny, maxx, maxy = reg.aoi.active.bbox_wgs84
    region = ee.Geometry.Rectangle([minx, miny, maxx, maxy])
    months = reg.time.summer_months
    years = args.years or list(range(reg.time.year_min, reg.time.year_max + 1))

    print(f"AOI (UTM) {bounds_m}   crs {proj_crs}   scale {args.scale:.0f} m")
    print(f"years {years[0]}-{years[-1]}   months {months}")
    print(f"bands {BAND_NAMES}\n")

    ok = failed = 0
    for year in years:
        image, source, n_ee = build_year(ee, year, region, months)
        n = n_ee.getInfo()
        note = "" if n >= 5 else "   <-- TOO FEW SCENES, composite unreliable"
        print(f"  {year}: {source}, {n} scenes{note}")
        if n == 0:
            print("          skipped: no imagery")
            failed += 1
            continue

        good = export_tiled(
            ee,
            image,
            PROJECT_ROOT / OUT_TEMPLATE.format(year=year),
            bounds_m=bounds_m,
            src_crs=proj_crs,
            scale_m=args.scale,
            n_bands=len(BAND_NAMES),
            band_names=BAND_NAMES,
            overwrite=args.overwrite,
        )
        ok += good
        failed += not good

    print(f"\n{ok} succeeded, {failed} failed/skipped")


if __name__ == "__main__":
    main()
