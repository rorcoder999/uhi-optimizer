"""MODIS 8-day LST at 1 km, Terra and Aqua, day and night.

WHY THIS MATTERS MORE THAN "A COARSE TREND LAYER"
--------------------------------------------------
The literature tracker lists MODIS as the long-baseline trend layer and the
coarse input to a downscaling model, which it is. But it also carries
something no other dataset in this project currently has: NIGHT-TIME LST.

That is the crux of the tracker's strongest finding (rows 36-37): the Local
Climate Zone heat ranking INVERTS between day and night, so a Landsat-only
10:30 attribution mis-ranks compact built-up wards that store heat by day and
release it after sunset. ECOSTRESS at 70 m is the ideal instrument for this
and is NOT in Earth Engine (it needs a NASA Earthdata account). Until that
arrives, MODIS night LST is the only nocturnal surface temperature available
here, and Phase 6 requires day and night to be reported separately.

FOUR OVERPASS TIMES, NOT TWO
----------------------------
Terra and Aqua fly different orbits, so together they sample four times of day:

    Terra  ~10:30 local  day     ~22:30 local  night
    Aqua   ~13:30 local  day     ~01:30 local  night

Aqua's afternoon pass sits much closer to Chennai's actual thermal peak than
Terra's mid-morning one, and Aqua's pre-dawn pass captures the coolest point
of the diurnal cycle. Fetching only Terra, the obvious default, would miss
both extremes.

RESOLUTION HONESTY
------------------
1 km is far too coarse for ward-level intervention -- a single pixel spans
several wards. This layer is for TRENDS, for the DIURNAL signal, and as the
coarse input to downscaling. It must never be used to rank wards directly.

Run:
    .venv\\Scripts\\python.exe scripts\\fetch_modis_lst.py --project <ee-project>
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import load_config  # noqa: E402

PROJECT_ROOT = Path("C:/Users/you/Documents/Chennai_Urban_Heat_Project")
OUT_TEMPLATE = "01_Raw_Data/Satellite/MODIS_LST/Chennai_MODIS_LST_{year}.tif"
TS_PATH = "01_Raw_Data/Satellite/MODIS_LST/Chennai_MODIS_LST_Monthly.csv"

# MODIS LST is stored as scaled Kelvin.
LST_SCALE = 0.02

SENSORS = {
    "TERRA": ("MODIS/061/MOD11A2", "~10:30 / ~22:30 local"),
    "AQUA": ("MODIS/061/MYD11A2", "~13:30 / ~01:30 local"),
}
BAND_NAMES = ["TERRA_DAY", "TERRA_NIGHT", "AQUA_DAY", "AQUA_NIGHT"]


def _init_ee(project: str | None):
    import ee

    try:
        ee.Initialize(project=project) if project else ee.Initialize()
    except Exception as exc:  # noqa: BLE001
        print(f"Earth Engine init failed: {exc}")
        sys.exit(1)
    return ee


def _quality_masked(ee, img, which: str):
    """Keep only good-quality LST retrievals.

    QC bits 0-1 are the mandatory QA flag: 0 = good quality, 1 = other quality
    (produced but check other QA), 2/3 = not produced. Keeping <=1 retains
    usable retrievals while dropping the ones MODIS itself declines to stand
    behind. Skipping this admits cloud-contaminated pixels that look like real
    cold anomalies.
    """
    band = f"LST_{which}_1km"
    qc = img.select(f"QC_{which}")
    good = qc.bitwiseAnd(3).lte(1)
    return (
        img.select(band)
        .updateMask(good)
        .multiply(LST_SCALE)
        .subtract(273.15)
        .rename(f"LST_{which}")
    )


def build_year(ee, year: int, region, months: list[int]):
    """Four-band day/night composite for one summer."""
    start = ee.Date.fromYMD(year, months[0], 1)
    end = ee.Date.fromYMD(year, months[-1], 1).advance(1, "month")

    bands = []
    counts = {}
    for label, (cid, _) in SENSORS.items():
        coll = ee.ImageCollection(cid).filterBounds(region).filterDate(start, end)
        counts[label] = coll.size()
        for which in ("Day", "Night"):
            comp = (
                coll.map(lambda i, w=which: _quality_masked(ee, i, w))
                .median()
                .rename(f"{label}_{which.upper()}")
            )
            bands.append(comp)
    return ee.Image.cat(bands).clip(region), counts


def monthly_timeseries(ee, region, y0: int, y1: int):
    """AOI-mean day and night LST per month -- the long-baseline trend table."""
    import pandas as pd

    rows = []
    for label, (cid, _) in SENSORS.items():
        coll = ee.ImageCollection(cid).filterDate(f"{y0}-01-01", f"{y1 + 1}-01-01")

        def reduce_one(img, lbl=label):
            day = _quality_masked(ee, img, "Day")
            night = _quality_masked(ee, img, "Night")
            stats = day.addBands(night).reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=region,
                scale=1000,
                maxPixels=1e9,
                bestEffort=True,
            )
            return ee.Feature(None, stats.set("millis", img.date().millis()))

        feats = coll.map(reduce_one).getInfo()["features"]
        for f in feats:
            p = f["properties"]
            ts = pd.to_datetime(p.get("millis"), unit="ms")
            rows.append(
                {
                    "sensor": label,
                    "year": ts.year,
                    "month": ts.month,
                    "date": ts.date().isoformat(),
                    "lst_day_c": p.get("LST_Day"),
                    "lst_night_c": p.get("LST_Night"),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Diurnal range is the quantity the day/night inversion argument turns on.
    df["diurnal_range_c"] = df["lst_day_c"] - df["lst_night_c"]
    return df.sort_values(["sensor", "year", "month"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.environ.get("EE_PROJECT"))
    parser.add_argument("--years", type=int, nargs="+")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-timeseries", action="store_true")
    args = parser.parse_args()

    import geemap

    ee = _init_ee(args.project)
    cfg = load_config(startup_policy="warn")
    reg = cfg.region
    minx, miny, maxx, maxy = reg.aoi.active.bbox_wgs84
    region = ee.Geometry.Rectangle([minx, miny, maxx, maxy])
    months = reg.time.summer_months
    years = args.years or list(range(reg.time.year_min, reg.time.year_max + 1))

    for label, (cid, overpass) in SENSORS.items():
        print(f"  {label}: {cid}  {overpass}")
    print(f"\nyears {years[0]}-{years[-1]}   months {months}   bands {BAND_NAMES}\n")

    for year in years:
        image, counts = build_year(ee, year, region, months)
        n = {k: v.getInfo() for k, v in counts.items()}
        out = PROJECT_ROOT / OUT_TEMPLATE.format(year=year)
        print(f"  {year}: Terra={n['TERRA']} Aqua={n['AQUA']} 8-day composites")
        if out.exists() and not args.overwrite:
            print(f"[skip]  {out.name} exists")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            geemap.ee_export_image(
                image, filename=str(out), scale=1000, region=region, file_per_band=False
            )
            print(f"[ok]    {out.name}" if out.exists() else f"[FAIL]  {out.name}")
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL]  {out.name}: {exc}")

    if not args.no_timeseries:
        print("\nbuilding monthly day/night time series ...")
        df = monthly_timeseries(ee, region, reg.time.year_min, reg.time.year_max)
        if not df.empty:
            p = PROJECT_ROOT / TS_PATH
            p.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(p, index=False)
            print(f"[ok]    {len(df)} rows -> {p}")
            s = df[df["month"].isin(months)]
            print("\nsummer means by sensor (deg C):")
            print(
                s.groupby("sensor")[["lst_day_c", "lst_night_c", "diurnal_range_c"]]
                .mean()
                .round(2)
                .to_string()
            )


if __name__ == "__main__":
    main()
