"""Sentinel-1 C-band SAR backscatter at 10 m, summer composites.

WHAT IT IS FOR
--------------
The tracker flags Sentinel-1 as an opportunity: it is cloud-penetrating, so it
works through the Chennai monsoon when optical and thermal sensors fail, and
it is used for Local Climate Zone classification -- but never, in the reviewed
set, to fill thermal-record gaps or map building morphology for a South Asian
city.

Two concrete uses here:
  * VV/VH backscatter is a strong urban-morphology predictor (double-bounce
    from building walls raises VV sharply), feeding the SO2 downscaling stack
    and SO3 driver set alongside the optical indices.
  * It is the only sensor in this project that sees through cloud, so it is
    the fallback when Oct-Dec optical coverage collapses.

ORBIT GEOMETRY -- WHY THIS IS FILTERED
--------------------------------------
SAR backscatter depends strongly on look geometry: incidence angle and orbit
direction change the returned power from the same ground. Compositing
ascending and descending passes together therefore averages measurements that
are not measuring the same thing, and over cities the difference is large
because building faces are illuminated from opposite sides.

MEASURED 2026-08-05 for summer 2023 over this AOI: 20 IW scenes, ALL
DESCENDING, zero ascending. So the hazard does not bite here -- but the filter
is applied explicitly rather than relied upon by luck, because a different
AOI or period could easily contain both.

UNITS
-----
COPERNICUS/S1_GRD is already terrain-corrected and expressed in dB (log
power). The median is used for compositing: it is rank-based, so it is valid
in dB, whereas an arithmetic MEAN in dB would be wrong -- averaging logarithms
is not the logarithm of the average, and speckle makes that error material.

Run:
    .venv\\Scripts\\python.exe scripts\\fetch_sentinel1.py --project <ee-project>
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
OUT_TEMPLATE = "01_Raw_Data/Satellite/Sentinel1/Chennai_S1_Backscatter_{year}.tif"

BAND_NAMES = ["VV", "VH"]
ORBIT_PASS = "DESCENDING"  # measured: the only pass available over this AOI
SPECKLE_RADIUS_M = 30.0  # focal median window; ~3 pixels at 10 m


def _init_ee(project: str | None):
    import ee

    try:
        ee.Initialize(project=project) if project else ee.Initialize()
    except Exception as exc:  # noqa: BLE001
        print(f"Earth Engine init failed: {exc}")
        sys.exit(1)
    return ee


def _despeckle(ee, img):
    """Focal-median speckle suppression.

    SAR speckle is multiplicative noise, not sensor error; a single pixel can
    be several dB off. A focal MEDIAN is used rather than a mean because it
    suppresses speckle without smearing the sharp edges -- building blocks,
    road corridors -- that make SAR useful for urban morphology in the first
    place.
    """
    return img.focal_median(SPECKLE_RADIUS_M, "circle", "meters").copyProperties(
        img, ["system:time_start"]
    )


def build_year(ee, year: int, region, months: list[int]):
    """Median VV/VH summer composite for one year."""
    start = ee.Date.fromYMD(year, months[0], 1)
    end = ee.Date.fromYMD(year, months[-1], 1).advance(1, "month")

    coll = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", ORBIT_PASS))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(BAND_NAMES)
    )
    n = coll.size()
    return coll.map(lambda i: _despeckle(ee, i)).median().clip(region), n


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

    print(f"orbit pass {ORBIT_PASS}   bands {BAND_NAMES}   scale {args.scale:.0f} m")
    print(f"years {years[0]}-{years[-1]}   months {months}\n")

    ok = failed = 0
    for year in years:
        image, n_ee = build_year(ee, year, region, months)
        n = n_ee.getInfo()
        note = "" if n >= 4 else "   <-- FEW SCENES, composite noisy"
        print(f"  {year}: {n} {ORBIT_PASS} IW scenes{note}")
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
