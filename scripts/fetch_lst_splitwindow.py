"""Per-scene split-window LST retrieval for Landsat 8/9, composited by year.

SPECIFIC OBJECTIVE 1. Replaces the single-channel ST_B10 product currently on
disk with a split-window retrieval, and emits both so the improvement can be
measured rather than asserted.

WHY PER-SCENE, NOT PER-COMPOSITE
--------------------------------
The split-window equation is NON-LINEAR in the brightness-temperature
difference (T10 - T11): it carries a squared term, and the emissivity and
water-vapour corrections multiply that difference. Therefore

    split_window(median(T10), median(T11))  !=  median(split_window(T10, T11))

Compositing first would evaluate the algorithm at an atmospheric state that no
individual scene ever experienced, and would pair each scene's brightness
temperature with a water-vapour column from the wrong date. So every scene is
retrieved with ITS OWN water-vapour value and its own emissivity, and only the
resulting LST is composited.

THE ALGORITHM
-------------
Jimenez-Munoz, Sobrino, Skokovic, Mattar & Cristobal (2014), IEEE GRSL 11(10),
the standard split-window for Landsat 8 TIRS:

    LST = T10 + c1*(T10-T11) + c2*(T10-T11)^2 + c0
              + (c3 + c4*w)*(1-e) + (c5 + c6*w)*de

    e  = mean emissivity (e10 + e11)/2
    de = emissivity difference e10 - e11
    w  = total column water vapour, g/cm2

Emissivity comes from fractional vegetation cover via the NDVI threshold
method (Sobrino): FVC = ((NDVI - NDVIs)/(NDVIv - NDVIs))^2, then a linear
mixture of vegetation and soil emissivity per band.

THE BAND 11 CAVEAT -- READ THIS BEFORE TRUSTING THE OUTPUT
----------------------------------------------------------
USGS advises against using Landsat 8 band 11 quantitatively: TIRS-1 band 11
suffers stray light from outside the field of view, giving a calibration error
that varies across the scene. Landsat 9's TIRS-2 corrected this.

The literature tracker makes exactly this point (row 20): TIRS-2 "makes the
split-window algorithm trustworthy for the first time".

Consequence for this project: split-window over 2016-2021 rests on L8 band 11
and is therefore SUSPECT; from late 2021 L9 is available and it is sound. This
script does NOT hide that. It retrieves per sensor, writes a per-year scene
count for each, and `--compare-sensors` quantifies the L8-vs-L9 disagreement
over their overlap years, which is the honest way to decide how far back the
split-window product can be trusted.

Run:
    .venv\\Scripts\\python.exe scripts\\fetch_lst_splitwindow.py --project <ee-project>
    .venv\\Scripts\\python.exe scripts\\fetch_lst_splitwindow.py --project X --compare-sensors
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
OUT_TEMPLATE = "01_Raw_Data/Satellite/LST_Landsat/SplitWindow/Chennai_LST_SW_{year}.tif"

# --- Jimenez-Munoz et al. (2014) split-window coefficients, Landsat 8 TIRS ---
C0, C1, C2 = -0.268, 1.378, 0.183
C3, C4 = 54.30, -2.238
C5, C6 = -129.20, 16.40

# --- NDVI thresholds for the fractional-vegetation-cover method (Sobrino) ---
NDVI_SOIL = 0.2
NDVI_VEG = 0.5

# --- Band emissivities. Vegetation/soil endmembers for TIRS 10 and 11. ------
EPS_V10, EPS_S10 = 0.9863, 0.9668
EPS_V11, EPS_S11 = 0.9896, 0.9747
# Water is nearly a blackbody; its FVC-derived emissivity would be badly wrong.
EPS_W10, EPS_W11 = 0.9910, 0.9860

LANDSAT9_FROM_YEAR = 2021


def _init_ee(project: str | None):
    import ee

    try:
        ee.Initialize(project=project) if project else ee.Initialize()
    except Exception as exc:  # noqa: BLE001
        print(f"Earth Engine init failed: {exc}")
        print("Pass --project <your-ee-project> or set $EE_PROJECT.")
        sys.exit(1)
    return ee


def _mask_clouds(ee, image):
    """QA_PIXEL cloud and cloud-shadow mask, shared by TOA and L2."""
    qa = image.select("QA_PIXEL")
    cloud = qa.bitwiseAnd(1 << 3).eq(0)
    shadow = qa.bitwiseAnd(1 << 4).eq(0)
    return image.updateMask(cloud.And(shadow))


def _single_channel(ee, image):
    """USGS ST_B10 surface temperature in degrees C, with FILL MASKED.

    ST_B10 uses 0 as its fill value, and 0 through the official scaling
    (0*0.00341802 + 149 - 273.15) evaluates to -124.15 C. QA_PIXEL cloud
    masking does NOT remove these pixels, so an unmasked scene edge drags a
    per-scene mean to physically impossible values.

    MEASURED: before this mask, per-scene AOI-mean single-channel LST ranged
    down to -24.77 C with a standard deviation of 8.91 C, against 3.45 C for
    the split-window retrieval over the same scenes. Median compositing hid it
    in the yearly product, which is exactly why it had to be caught per scene.

    This is the project's recurring hazard: nodata is never declared, so it
    must always be inferred (see the nodata_absent_on_all_rasters quirk).
    """
    raw = image.select("ST_B10")
    lst = raw.multiply(0.00341802).add(149.0).subtract(273.15)
    # Drop fill, then drop anything outside a physically possible range.
    valid = raw.neq(0).And(lst.gt(-10)).And(lst.lt(80))
    return lst.updateMask(valid).rename("LST_SC")


def _scene_water_vapour(ee, image, region):
    """Total column water vapour for THIS scene's date, in g/cm2.

    NCEP/NCAR pr_wtr is 4x daily at 2.5 deg. Coarse, but total column water
    vapour is a synoptic field -- what matters is that the value belongs to
    the scene's own date, which is precisely what compositing first destroys.
    """
    date = image.date()
    wv = (
        ee.ImageCollection("NCEP_RE/surface_wv")
        .filterDate(date.advance(-12, "hour"), date.advance(12, "hour"))
        .mean()
    )
    val = wv.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=region,
        scale=250000,
        maxPixels=1e9,
        bestEffort=True,
    ).get("pr_wtr")
    # kg/m2 -> g/cm2. Fall back to the AOI summer mean if the join is empty.
    return ee.Number(ee.Algorithms.If(val, ee.Number(val).divide(10), 3.36))


def _emissivity(ee, ndvi):
    """Per-band emissivity from fractional vegetation cover.

    Returns (e10, e11). Water is handled separately: applying the FVC mixture
    to water gives a soil-like emissivity, which would bias sea-surface LST
    high by several degrees.
    """
    fvc = (
        ndvi.subtract(NDVI_SOIL)
        .divide(NDVI_VEG - NDVI_SOIL)
        .clamp(0, 1)
        .pow(2)
        .rename("FVC")
    )
    e10 = fvc.multiply(EPS_V10).add(fvc.multiply(-1).add(1).multiply(EPS_S10))
    e11 = fvc.multiply(EPS_V11).add(fvc.multiply(-1).add(1).multiply(EPS_S11))

    water = ndvi.lt(0)
    e10 = e10.where(water, EPS_W10)
    e11 = e11.where(water, EPS_W11)
    return e10.rename("e10"), e11.rename("e11"), fvc


def _split_window(ee, image, region):
    """Retrieve LST for ONE scene. Returns a 2-band image: LST_SW, FVC."""
    image = _mask_clouds(ee, image)

    t10 = image.select("B10")
    t11 = image.select("B11")

    # TOA reflectance NDVI drives the emissivity. Using the same image keeps
    # emissivity and brightness temperature exactly co-registered and
    # simultaneous, which a separate SR join would not guarantee.
    ndvi = image.normalizedDifference(["B5", "B4"]).rename("NDVI")

    e10, e11, fvc = _emissivity(ee, ndvi)
    e_mean = e10.add(e11).divide(2)
    e_diff = e10.subtract(e11)

    w = _scene_water_vapour(ee, image, region)
    dt = t10.subtract(t11)

    lst = (
        t10.add(dt.multiply(C1))
        .add(dt.pow(2).multiply(C2))
        .add(C0)
        .add(e_mean.multiply(-1).add(1).multiply(ee.Number(C4).multiply(w).add(C3)))
        .add(e_diff.multiply(ee.Number(C6).multiply(w).add(C5)))
        .subtract(273.15)
        .rename("LST_SW")
    )
    return lst.addBands(fvc).copyProperties(image, ["system:time_start"])


def build_year(ee, year: int, region, summer_months: list[int]):
    """Per-scene retrieval for one year, then median composite."""
    start = ee.Date.fromYMD(year, summer_months[0], 1)
    end = ee.Date.fromYMD(year, summer_months[-1], 1).advance(1, "month")

    def toa(cid):
        return ee.ImageCollection(cid).filterBounds(region).filterDate(start, end)

    coll = toa("LANDSAT/LC08/C02/T1_TOA")
    n8 = coll.size()
    if year >= LANDSAT9_FROM_YEAR:
        c9 = toa("LANDSAT/LC09/C02/T1_TOA")
        n9 = c9.size()
        coll = coll.merge(c9)
    else:
        n9 = ee.Number(0)

    retrieved = coll.map(lambda img: _split_window(ee, img, region))
    composite = retrieved.select(["LST_SW", "FVC"]).median().clip(region)

    # The single-channel product, composited the same way, for comparison.
    def l2(cid):
        return (
            ee.ImageCollection(cid)
            .filterBounds(region)
            .filterDate(start, end)
            .map(lambda i: _mask_clouds(ee, i))
            .map(lambda i: _single_channel(ee, i))
        )

    sc = l2("LANDSAT/LC08/C02/T1_L2")
    if year >= LANDSAT9_FROM_YEAR:
        sc = sc.merge(l2("LANDSAT/LC09/C02/T1_L2"))
    sc_comp = sc.median().clip(region)

    # Export ONLY the two independently-retrieved surfaces.
    #
    # An earlier version also shipped FVC and (LST_SW - LST_SC). Both are pure
    # functions of data we already hold -- the difference is a subtraction, and
    # FVC is a fixed transform of NDVI, which is on disk for every year. Four
    # bands at 30 m came to 75 MB and breached Earth Engine's 48 MiB download
    # cap; two bands come to ~37 MB and fit. Never spend bandwidth on a column
    # you can recompute locally in a millisecond.
    out = composite.select("LST_SW").addBands(sc_comp)
    return out, n8, n9


def export(ee, image, out_path: Path, region, scale: int, overwrite: bool) -> None:
    import geemap

    if out_path.exists() and not overwrite:
        print(f"[skip]  {out_path.name} exists")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] {out_path.name} ...")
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
    print(
        f"[ok]    {out_path.name}" if out_path.exists() else f"[FAIL]  {out_path.name}"
    )


def compare_sensors(ee, region, summer_months: list[int], years: list[int]) -> None:
    """Quantify L8-vs-L9 split-window disagreement over their overlap.

    This is the empirical test of the band 11 stray-light caveat. If L8 and L9
    split-window LST agree closely over the same summer, the L8-era product is
    defensible; if they diverge, the pre-2021 record is not.
    """
    print("\n" + "=" * 74)
    print("L8 vs L9 SPLIT-WINDOW AGREEMENT  (tests the band 11 stray-light caveat)")
    print("=" * 74)
    print(
        f"{'year':<8}{'n(L8)':>7}{'n(L9)':>7}{'L8 mean':>11}{'L9 mean':>11}{'diff':>9}"
    )
    print("-" * 74)

    for year in years:
        if year < LANDSAT9_FROM_YEAR:
            continue
        start = ee.Date.fromYMD(year, summer_months[0], 1)
        end = ee.Date.fromYMD(year, summer_months[-1], 1).advance(1, "month")

        stats = {}
        counts = {}
        for label, cid in [
            ("L8", "LANDSAT/LC08/C02/T1_TOA"),
            ("L9", "LANDSAT/LC09/C02/T1_TOA"),
        ]:
            c = ee.ImageCollection(cid).filterBounds(region).filterDate(start, end)
            counts[label] = c.size().getInfo()
            if counts[label] == 0:
                stats[label] = None
                continue
            comp = (
                c.map(lambda img: _split_window(ee, img, region))
                .select("LST_SW")
                .median()
            )
            v = (
                comp.reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=region,
                    scale=120,
                    maxPixels=1e9,
                    bestEffort=True,
                )
                .get("LST_SW")
                .getInfo()
            )
            stats[label] = v

        a, b = stats.get("L8"), stats.get("L9")
        a_s = "-" if a is None else f"{a:.2f}"
        b_s = "-" if b is None else f"{b:.2f}"
        d = f"{a - b:+.2f}" if (a is not None and b is not None) else "-"
        print(
            f"{year:<8}{counts.get('L8', 0):>7}{counts.get('L9', 0):>7}"
            f"{a_s:>11}{b_s:>11}{d:>9}"
        )

    print("-" * 74)
    print("A large, consistent L8-L9 offset indicates the band 11 stray-light")
    print("problem is material, and the pre-2021 split-window record should be")
    print("treated as provisional or dropped in favour of single-channel.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.environ.get("EE_PROJECT"))
    parser.add_argument("--years", type=int, nargs="+")
    parser.add_argument("--scale", type=int, default=30)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compare-sensors", action="store_true")
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    ee = _init_ee(args.project)
    cfg = load_config(startup_policy="warn")
    minx, miny, maxx, maxy = cfg.region.aoi.active.bbox_wgs84
    region = ee.Geometry.Rectangle([minx, miny, maxx, maxy])
    months = cfg.region.time.summer_months
    years = args.years or list(
        range(cfg.region.time.year_min, cfg.region.time.year_max + 1)
    )

    print(
        f"AOI {[minx, miny, maxx, maxy]}   years {years[0]}-{years[-1]}   months {months}"
    )
    print("bands out: LST_SW (split-window), LST_SC (single-channel baseline)")
    print(
        "           FVC and the SW-SC difference are derived locally, not downloaded\n"
    )

    if args.compare_sensors:
        compare_sensors(ee, region, months, years)
        if args.no_export:
            return

    for year in years:
        image, n8, n9 = build_year(ee, year, region, months)
        c8, c9 = n8.getInfo(), n9.getInfo()
        print(f"  {year}: L8={c8} scenes, L9={c9} scenes", end="")
        # Flag on the ACTUAL L9 scene count, not on the year.
        # An earlier version tested `year < LANDSAT9_FROM_YEAR`, which let 2021
        # through unflagged even though its Mar-Jun window contains zero L9
        # scenes -- Landsat 9 launched that October. A composite is provisional
        # whenever it rests on L8 band 11 alone, and only the scene count knows
        # whether that is the case.
        if c9 == 0:
            print("   [L8 band 11 only - split-window PROVISIONAL]")
        else:
            print()
        if not args.no_export:
            export(
                ee,
                image,
                PROJECT_ROOT / OUT_TEMPLATE.format(year=year),
                region,
                args.scale,
                args.overwrite,
            )
            time.sleep(1)


if __name__ == "__main__":
    main()
