"""Fetch yearly LST and NDVI/NDBI/NDWI composites for the Chennai AOI via Google Earth Engine.

Fills the `lst_yearly` and `indices_yearly` series declared in
config/regions/chennai.yaml (20 optional datasets, 2016-2025). Both are
optional -- the pipeline is not blocked without them -- but Phase 8's
built-up/greening trend fit needs the full 10-year span to be worth anything.

This cannot run unattended: Earth Engine requires a Google account with GEE
access enabled, authenticated interactively once per machine.

ONE-TIME SETUP (you do this, not the pipeline):
  1. Sign up for Earth Engine access at https://earthengine.google.com/
     (free for research/nonprofit/education use, approval is usually instant)
  2. .venv\\Scripts\\python.exe -m pip install earthengine-api geemap
  3. .venv\\Scripts\\python.exe -c "import ee; ee.Authenticate()"
     This opens a browser once and caches a token locally; you will not need
     to repeat it on subsequent runs.
  4. Since ~2022, Earth Engine additionally requires every API call to be
     tied to a Google Cloud Project (this is SEPARATE from the login in step
     3 -- a valid token is not enough on its own). If you registered for EE
     via https://code.earthengine.google.com/register and picked the free
     "Unpaid usage" / noncommercial option, a project was created for you
     automatically, typically named "ee-<something>". Find your project id:
         - open https://code.earthengine.google.com/
         - the project id is shown in the Cloud Project dropdown, top bar
     If you don't have one yet, register a noncommercial project (free) at
     the URL above -- it takes under a minute.

THEN run, from the repo root with the project venv active:
    .venv\\Scripts\\python.exe scripts\\fetch_gee_yearly.py --project ee-yourproject
    .venv\\Scripts\\python.exe scripts\\fetch_gee_yearly.py --project X --only lst
    .venv\\Scripts\\python.exe scripts\\fetch_gee_yearly.py --project X --years 2024 2025

  Tip: set it once for the session instead of typing --project every time:
    $env:EE_PROJECT = "ee-yourprojectid"        (PowerShell)

WHAT IT COMPUTES
  LST     : Landsat Collection 2 Level 2 ST_B10, scaled to Celsius, cloud-
            masked via QA_PIXEL, median composite over the region's
            summer_months (Mar-Jun by default). Landsat 8 only through 2021;
            merged L8+L9 from late 2021 onward, matching the documented
            quirk in config/regions/chennai.yaml (landsat9_from_2021).
  indices : Sentinel-2 SR harmonized, cloud-masked via the SCL band, median
            composite over the same summer months. Bands: NDVI, NDBI, NDWI
            at 20 m (NDBI needs the SWIR band, which is native 20 m; NDVI/
            NDWI are resampled up to match rather than exporting a mixed-
            resolution stack).

Both write directly to local disk via geemap.ee_export_image -- no Google
Drive intermediate step, no manual download.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import load_config  # noqa: E402

PROJECT_ROOT = Path("C:/Users/you/Documents/Chennai_Urban_Heat_Project")
LST_TEMPLATE = "01_Raw_Data/Satellite/LST_Landsat/Yearly_Summer/Chennai_LST_{year}.tif"
INDICES_TEMPLATE = (
    "01_Raw_Data/Satellite/Vegetation_Indices/NDVI_NDBI_NDWI/"
    "Chennai_NDVI_NDBI_NDWI_{year}.tif"
)

LANDSAT8_FROM_YEAR = None  # L8 covers the whole 2016-2025 span
LANDSAT9_FROM_YEAR = 2021  # matches the quirk documented in chennai.yaml


def _init_ee(project: str | None) -> None:
    """Initialize Earth Engine, surfacing the REAL failure reason.

    Two distinct failures get conflated if this just prints one canned
    message: an unauthenticated session (no token) vs. an authenticated
    session with no Cloud Project attached (EE has required this since
    ~2022). They need different fixes, so they get different messages.
    """
    import ee

    try:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        return
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)

    if "no project found" in msg or "Initialize: no project" in msg:
        print("Earth Engine login is fine, but no Cloud Project was given.")
        print("Pass one explicitly:")
        print("  python scripts\\fetch_gee_yearly.py --project ee-yourprojectid")
        print("Find your project id at https://code.earthengine.google.com/")
        print("(shown in the Cloud Project dropdown, top bar). If you don't")
        print("have one, register free at https://code.earthengine.google.com/register")
    elif "credentials" in msg.lower() or "Authenticate" in msg:
        print("Earth Engine is not authenticated yet. Run once:")
        print('  .venv\\Scripts\\python.exe -c "import ee; ee.Authenticate()"')
    else:
        print(f"ee.Initialize() failed: {msg}")
    sys.exit(1)


def _mask_landsat_clouds(image):

    qa = image.select("QA_PIXEL")
    cloud_bit, shadow_bit = 1 << 3, 1 << 4
    mask = qa.bitwiseAnd(cloud_bit).eq(0).And(qa.bitwiseAnd(shadow_bit).eq(0))
    return image.updateMask(mask)


def _landsat_lst_celsius(image):

    lst_k = image.select("ST_B10").multiply(0.00341802).add(149.0)
    lst_c = lst_k.subtract(273.15).rename("LST")
    return image.addBands(lst_c, overwrite=True)


def build_lst_composite(year: int, region, summer_months: list[int]):
    """Median summer LST for one year, merging L8+L9 from 2021 onward."""
    import ee

    start = ee.Date.fromYMD(year, summer_months[0], 1)
    end = ee.Date.fromYMD(year, summer_months[-1], 1).advance(1, "month")

    def collection(collection_id: str):
        return (
            ee.ImageCollection(collection_id)
            .filterBounds(region)
            .filterDate(start, end)
            .map(_mask_landsat_clouds)
            .map(_landsat_lst_celsius)
        )

    l8 = collection("LANDSAT/LC08/C02/T1_L2")
    if year >= LANDSAT9_FROM_YEAR:
        l9 = collection("LANDSAT/LC09/C02/T1_L2")
        merged = l8.merge(l9)
    else:
        merged = l8

    return merged.select("LST").median().clip(region).rename("LST_Celsius")


def _s2_indices(image):

    scl = image.select("SCL")
    # SCL classes 3 (cloud shadow), 8/9 (cloud medium/high prob), 10 (cirrus)
    bad = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10))
    image = image.updateMask(bad.Not())

    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndbi = image.normalizedDifference(["B11", "B8"]).rename("NDBI")
    ndwi = image.normalizedDifference(["B3", "B8"]).rename("NDWI")
    return image.addBands([ndvi, ndbi, ndwi])


def _landsat_indices(image):
    """NDVI/NDBI/NDWI from Landsat C02 L2 surface reflectance.

    The SR bands are stored as scaled integers and MUST be converted to true
    reflectance before differencing. The offset (-0.2) does not cancel in a
    normalized difference -- (a*x1+b - a*x2-b)/(a*x1+b + a*x2+b) still carries
    b in the denominator -- so skipping the rescale silently biases every
    index. Official C02 L2 scaling: reflectance = DN*0.0000275 - 0.2.

    Band mapping (OLI, L8/L9):
        SR_B3 = Green, SR_B4 = Red, SR_B5 = NIR, SR_B6 = SWIR1
    """

    sr = image.select("SR_B.").multiply(0.0000275).add(-0.2)

    ndvi = sr.normalizedDifference(["SR_B5", "SR_B4"]).rename("NDVI")
    ndbi = sr.normalizedDifference(["SR_B6", "SR_B5"]).rename("NDBI")
    ndwi = sr.normalizedDifference(["SR_B3", "SR_B5"]).rename("NDWI")
    return image.addBands([ndvi, ndbi, ndwi])


def build_indices_composite_s2(year: int, region, summer_months: list[int]):
    """Median summer NDVI/NDBI/NDWI for one year from Sentinel-2 SR.

    CAVEAT: Sentinel-2 L2A does not cover Chennai before 2019 (measured
    2026-07-29: 2016=2 scenes, 2017=0, 2018=1, 2019+=~50/yr). Use only for
    years >= 2019, or the median collapses to an empty image.
    """
    import ee

    start = ee.Date.fromYMD(year, summer_months[0], 1)
    end = ee.Date.fromYMD(year, summer_months[-1], 1).advance(1, "month")

    coll = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start, end)
        .map(_s2_indices)
    )
    return coll.select(["NDVI", "NDBI", "NDWI"]).median().clip(region)


def build_indices_composite_landsat(year: int, region, summer_months: list[int]):
    """Median summer NDVI/NDBI/NDWI for one year from Landsat C02 L2.

    WHY LANDSAT IS THE DEFAULT rather than the Sentinel-2 the brief assumed:
    S2 L2A has effectively no Chennai coverage before 2019, so an S2-based
    series would be empty for 2016-2018 -- exactly the early anchor the
    Phase 8 trend fit depends on. Landsat 8/9 covers all ten years (7-16
    usable scenes per summer, measured 2026-07-29), giving a single-sensor
    homogeneous series with no mid-record instrument break, on the same 30 m
    grid as the LST composite. At the 100 m analysis grid the resolution
    difference versus S2's 20 m is immaterial.
    """
    import ee

    start = ee.Date.fromYMD(year, summer_months[0], 1)
    end = ee.Date.fromYMD(year, summer_months[-1], 1).advance(1, "month")

    def collection(collection_id: str):
        return (
            ee.ImageCollection(collection_id)
            .filterBounds(region)
            .filterDate(start, end)
            .map(_mask_landsat_clouds)
            .map(_landsat_indices)
        )

    l8 = collection("LANDSAT/LC08/C02/T1_L2")
    merged = (
        l8.merge(collection("LANDSAT/LC09/C02/T1_L2"))
        if year >= LANDSAT9_FROM_YEAR
        else l8
    )

    return merged.select(["NDVI", "NDBI", "NDWI"]).median().clip(region)


def export_image(image, out_path: Path, region, scale: int, overwrite: bool) -> None:
    import geemap

    if out_path.exists() and not overwrite:
        print(f"[skip]  {out_path.name} already exists")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] {out_path.name} (scale={scale}m) ...")
    try:
        geemap.ee_export_image(
            image,
            filename=str(out_path),
            scale=scale,
            region=region,
            file_per_band=False,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL]  {out_path.name}: {exc}")
        return
    if out_path.exists():
        print(f"[ok]    {out_path.name}")
    else:
        print(f"[FAIL]  {out_path.name}: export reported success but file not found")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=["lst", "indices"], help="Fetch only one series"
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        help="Subset of years, default is the full config range",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--project",
        default=os.environ.get("EE_PROJECT"),
        help="Google Cloud Project id registered for Earth Engine. Falls back to $EE_PROJECT.",
    )
    parser.add_argument(
        "--indices-source",
        choices=["landsat", "s2"],
        default="landsat",
        help=(
            "Sensor for the NDVI/NDBI/NDWI series. 'landsat' (default) covers all "
            "10 years homogeneously; 's2' has higher resolution but no Chennai "
            "coverage before 2019."
        ),
    )
    args = parser.parse_args()

    _init_ee(args.project)
    import ee

    cfg = load_config(startup_policy="warn")
    minx, miny, maxx, maxy = cfg.region.aoi.active.bbox_wgs84
    region = ee.Geometry.Rectangle([minx, miny, maxx, maxy])
    summer_months = cfg.region.time.summer_months

    years = args.years or list(
        range(cfg.region.time.year_min, cfg.region.time.year_max + 1)
    )
    print(
        f"AOI: {[minx, miny, maxx, maxy]}  years: {years}  summer_months: {summer_months}\n"
    )

    for year in years:
        if args.only in (None, "lst"):
            lst = build_lst_composite(year, region, summer_months)
            export_image(
                lst,
                PROJECT_ROOT / LST_TEMPLATE.format(year=year),
                region,
                scale=30,
                overwrite=args.overwrite,
            )
            time.sleep(1)  # be polite to the Earth Engine backend between requests

        if args.only in (None, "indices"):
            if args.indices_source == "s2":
                if year < 2019:
                    print(
                        f"[skip]  indices {year}: Sentinel-2 has no Chennai coverage before 2019"
                    )
                    continue
                idx = build_indices_composite_s2(year, region, summer_months)
                # 20 m x 3 bands over this AOI is ~70 MB, above GEE's 48 MB
                # direct-download cap, so S2 must be coarsened to fit.
                scale = 30
            else:
                idx = build_indices_composite_landsat(year, region, summer_months)
                scale = 30  # matches the LST grid; ~24 MB, within the cap

            export_image(
                idx,
                PROJECT_ROOT / INDICES_TEMPLATE.format(year=year),
                region,
                scale=scale,
                overwrite=args.overwrite,
            )
            time.sleep(1)


if __name__ == "__main__":
    main()
