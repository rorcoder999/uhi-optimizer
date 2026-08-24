"""ERA5-Land hourly, reduced to a month-by-hour diurnal climatology.

THE GAP THIS FILLS
------------------
Every meteorological input this project has so far is MONTHLY. But the system
is specified to model the diurnal cycle:

  * the UI carries an hour-of-day slider (0-23) "driving the diurnal model";
  * cooling scenarios must report day and night SEPARATELY, because tree
    canopy that shades by day also traps outgoing longwave at night;
  * the literature tracker's strongest finding is that Local Climate Zone heat
    ranking INVERTS between day and night.

None of that is answerable from a monthly mean. This builds the missing piece:
mean air temperature, humidity, wind and radiation for every (month, hour)
combination across 2016-2025 -- 288 rows describing the average day in each
month of the year.

WHY A CLIMATOLOGY RATHER THAN THE RAW HOURLY RECORD
---------------------------------------------------
The raw record is 87,600 hourly images. Reducing each one would be enormous
and would deliver mostly weather noise. What the diurnal model needs is the
SHAPE of the average day per month -- when heating starts, when the peak
lands, how fast the night cools -- and that is exactly what averaging over ten
years of the same (month, hour) slot recovers, while cancelling individual
weather events.

TIME ZONE -- READ BEFORE USING THE OUTPUT
------------------------------------------
ERA5 timestamps are UTC. Chennai is UTC+5:30, a HALF-hour offset, so local
solar time never aligns to a whole UTC hour. Both are emitted: `hour_utc` is
the raw ERA5 slot and `hour_local` is hour_utc + 5.5 wrapped to 24. Reading
hour_utc as local time would shift the entire diurnal curve by five and a half
hours and put the apparent temperature peak near sunrise.

Run:
    .venv\\Scripts\\python.exe scripts\\fetch_era5_diurnal.py --project <ee-project>
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import load_config  # noqa: E402

OUT_PATH = Path(
    "C:/Users/you/Documents/Chennai_Urban_Heat_Project/"
    "01_Raw_Data/Meteorology/ERA5/Chennai_ERA5_Diurnal_Climatology.csv"
)

UTC_OFFSET_HOURS = 5.5  # Asia/Kolkata

BANDS = {
    "temperature_2m": "temp_2m_k",
    "dewpoint_temperature_2m": "dewpoint_2m_k",
    "u_component_of_wind_10m": "wind_u_10m_ms",
    "v_component_of_wind_10m": "wind_v_10m_ms",
    "surface_solar_radiation_downwards": "solar_rad_down_jm2",
    "surface_net_solar_radiation": "solar_rad_net_jm2",
    "surface_pressure": "surface_pressure_pa",
}


def _init_ee(project: str | None):
    import ee

    try:
        ee.Initialize(project=project) if project else ee.Initialize()
    except Exception as exc:  # noqa: BLE001
        print(f"Earth Engine init failed: {exc}")
        sys.exit(1)
    return ee


def diurnal_climatology(
    ee,
    region,
    y0: int,
    y1: int,
    checkpoint: Path | None = None,
    skip_months: set[int] | None = None,
) -> pd.DataFrame:
    """Mean of each variable for every (month, hour-UTC) slot."""
    skip_months = skip_months or set()
    coll = (
        ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
        .filterDate(f"{y0}-01-01", f"{y1 + 1}-01-01")
        .select(list(BANDS))
    )

    # REDUCE EACH IMAGE FIRST, THEN AVERAGE THE SCALARS.
    #
    # Two formulations were tried and BOTH exceeded Earth Engine's memory
    # budget, on every single slot:
    #     ImageCollection.mean() then reduceRegion          -- FAILED
    #     the same, with each image clipped to the AOI      -- FAILED
    # A slot holds ~310 hourly images, and averaging that many rasters before
    # reducing them is what breaks, regardless of how small the output region is.
    #
    # Reducing each image to a scalar first and aggregating the scalars costs
    # ~20 s per slot and works. Sampling the AOI centroid instead of the region
    # was also tested: it agrees to 0.07 degC (ERA5's 9 km cells barely vary
    # across a 33 km AOI) but is SLOWER at 38 s, so the region is kept.
    def slot_means(sub) -> dict:
        fc = ee.FeatureCollection(
            sub.map(
                lambda i: ee.Feature(
                    None,
                    i.reduceRegion(
                        reducer=ee.Reducer.mean(),
                        geometry=region,
                        scale=9000,
                        maxPixels=1e9,
                        bestEffort=True,
                    ),
                )
            )
        )
        return {band: fc.aggregate_mean(band) for band in BANDS}

    rows: list[dict] = []
    for month in range(1, 13):
        if month in skip_months:
            print(f"  month {month:>2}: already present, skipping")
            continue
        monthly = coll.filter(ee.Filter.calendarRange(month, month, "month"))
        got = 0
        for hour in range(24):
            sub = monthly.filter(ee.Filter.calendarRange(hour, hour, "hour"))
            values = None
            for attempt in range(1, 4):
                try:
                    values = ee.Dictionary(slot_means(sub)).getInfo()
                    break
                except Exception as exc:  # noqa: BLE001
                    msg = str(exc)[:50]
                    if attempt < 3:
                        time.sleep(2**attempt)
                    else:
                        print(f"  month {month:>2} hour {hour:>2}: FAILED {msg}")
            if values is None:
                continue
            row = {"month": month, "hour_utc": hour}
            for band, col in BANDS.items():
                row[col] = values.get(band)
            rows.append(row)
            got += 1
        print(f"  month {month:>2}: {got}/24 slots", flush=True)

        # Persist after EVERY month. A previous run of this project lost hours
        # of downloading to a DNS drop; an in-memory-only result is one network
        # blip away from nothing.
        if rows and checkpoint is not None:
            _append_checkpoint(checkpoint, rows)
            rows = []

    return _load_checkpoint(checkpoint) if checkpoint else pd.DataFrame(rows)


def _append_checkpoint(path: Path, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def _load_checkpoint(path: Path) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def derive(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "hour_utc" not in df.columns:
        raise SystemExit(
            "No slots were retrieved -- nothing to derive. Check the Earth Engine "
            "errors above; a total failure here is a connectivity or quota "
            "problem, not a data problem."
        )
    df["hour_local"] = (df["hour_utc"] + UTC_OFFSET_HOURS) % 24

    t_c = df["temp_2m_k"] - 273.15
    td_c = df["dewpoint_2m_k"] - 273.15
    df["temp_2m_c"] = t_c.round(3)
    df["dewpoint_2m_c"] = td_c.round(3)

    a, b = 17.625, 243.04
    e_td = 6.1094 * (a * td_c / (b + td_c)).apply(math.exp)
    e_t = 6.1094 * (a * t_c / (b + t_c)).apply(math.exp)
    df["relative_humidity_pct"] = (100 * e_td / e_t).clip(0, 100).round(2)

    u, v = df["wind_u_10m_ms"], df["wind_v_10m_ms"]
    df["wind_speed_10m_ms"] = ((u**2 + v**2) ** 0.5).round(3)
    df["wind_direction_deg"] = (
        (270 - v.combine(u, math.atan2) * 180 / math.pi) % 360
    ).round(1)
    return df.sort_values(["month", "hour_utc"]).reset_index(drop=True)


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

    ckpt = OUT_PATH.with_suffix(".partial.csv")
    done = set()
    if ckpt.exists():
        prev = pd.read_csv(ckpt)
        done = {int(m) for m in prev["month"].unique()}
        print(f"resuming: {len(done)} month(s) already in {ckpt.name}")

    print(f"building {12 * 24} (month, hour) slots from {y0}-{y1} hourly ERA5-Land ...")
    print("~20 s per slot; expect roughly 1.5 h for a full build\n")
    df = derive(
        diurnal_climatology(ee, region, y0, y1, checkpoint=ckpt, skip_months=done)
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"\n[ok] {len(df)} rows x {len(df.columns)} cols -> {OUT_PATH}")

    summer = cfg.region.time.summer_months
    s = (
        df[df["month"].isin(summer)]
        .groupby("hour_local")[
            ["temp_2m_c", "relative_humidity_pct", "wind_speed_10m_ms"]
        ]
        .mean()
    )

    print(f"\nSUMMER DIURNAL CYCLE (months {summer}), by LOCAL hour:")
    print(f"{'local':>7}{'Ta degC':>10}{'RH %':>8}{'wind m/s':>10}   profile")
    lo, hi = s["temp_2m_c"].min(), s["temp_2m_c"].max()
    for h, r in s.iterrows():
        bar = "#" * int((r["temp_2m_c"] - lo) / max(hi - lo, 1e-6) * 34)
        print(
            f"{h:>7.1f}{r['temp_2m_c']:>10.2f}{r['relative_humidity_pct']:>8.1f}"
            f"{r['wind_speed_10m_ms']:>10.2f}   {bar}"
        )

    print(f"\n  diurnal air-temperature range: {hi - lo:.2f} degC")
    print(f"  warmest local hour: {s['temp_2m_c'].idxmax():.1f}")
    print(f"  coolest local hour: {s['temp_2m_c'].idxmin():.1f}")
    print(
        "\n  Landsat overpass is ~10:30 local (hour_utc 5). MODIS Terra ~10:30/22:30,"
        "\n  Aqua ~13:30/01:30 -- this table is what pairs air temperature to each."
    )


if __name__ == "__main__":
    main()
