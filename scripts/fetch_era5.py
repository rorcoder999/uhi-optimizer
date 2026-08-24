"""Fetch ERA5 monthly meteorology for the Chennai AOI via Copernicus CDS.

This is the LAST dataset blocking startup_policy=strict (see /health). It
cannot be run unattended: the Copernicus Climate Data Store requires a free
account and a personal API key, both of which only you can create.

ONE-TIME SETUP (you do this, not the pipeline):
  1. Register at https://cds.climate.copernicus.eu/  (free)
  2. Go to https://cds.climate.copernicus.eu/how-to-api and copy your API key
  3. Create a file at C:\\Users\\<you>\\.cdsapirc containing:

         url: https://cds.climate.copernicus.eu/api
         key: <your-uid>:<your-api-key>

  4. Accept the dataset licence once, in a browser, at the dataset page for
     "ERA5 monthly averaged data on single levels from 1979 to present"
     (the API will reject requests until this is accepted interactively).

THEN run, from the repo root with the project venv active:
    .venv\\Scripts\\python.exe -m pip install cdsapi
    .venv\\Scripts\\python.exe scripts\\fetch_era5.py

Variables pulled: 2m air temperature, 2m dewpoint temperature, 10m u/v wind
components, surface solar radiation downwards, total precipitation -- exactly
what config/regions/chennai.yaml's `era5_monthly` entry and Phase 3's WBGT/
UTCI proxies need. Output matches the CSV schema the loader in Phase 2
expects: one row per year-month, missing months are NOT emitted (rather than
written as -9999) since CDS does not have gaps in this range.
"""

from __future__ import annotations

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

VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_solar_radiation_downwards",
    "total_precipitation",
]


def main() -> None:
    try:
        import cdsapi
    except ImportError:
        print("cdsapi is not installed. Run:")
        print("  .venv\\Scripts\\python.exe -m pip install cdsapi")
        sys.exit(1)

    cfg = load_config(startup_policy="warn")
    minx, miny, maxx, maxy = cfg.region.aoi.active.bbox_wgs84
    # CDS wants [North, West, South, East].
    area = [maxy, minx, miny, maxx]

    years = [
        str(y) for y in range(cfg.region.time.year_min, cfg.region.time.year_max + 1)
    ]
    months = [f"{m:02d}" for m in range(1, 13)]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_nc = OUT_PATH.with_suffix(".nc")

    print(
        f"Requesting ERA5 monthly means, area={area}, years={years[0]}-{years[-1]} ..."
    )
    print("(this can take several minutes to queue on the CDS side)")

    client = cdsapi.Client()
    client.retrieve(
        "reanalysis-era5-single-levels-monthly-means",
        {
            "product_type": "monthly_averaged_reanalysis",
            "variable": VARIABLES,
            "year": years,
            "month": months,
            "time": "00:00",
            "area": area,
            "format": "netcdf",
        },
        str(raw_nc),
    )
    print(f"[ok] downloaded {raw_nc}")

    _netcdf_to_csv(raw_nc, OUT_PATH)


def _netcdf_to_csv(nc_path: Path, csv_path: Path) -> None:
    """Reduce the NetCDF grid to one AOI-mean row per year-month."""
    import xarray as xr

    ds = xr.open_dataset(nc_path)
    spatial_dims = [d for d in ("latitude", "longitude") if d in ds.dims]
    means = ds.mean(dim=spatial_dims)
    df = means.to_dataframe().reset_index()

    time_col = "valid_time" if "valid_time" in df.columns else "time"
    df["year"] = pd.to_datetime(df[time_col]).dt.year
    df["month"] = pd.to_datetime(df[time_col]).dt.month
    df = df.drop(columns=[time_col])

    rename = {
        "t2m": "temp_2m_k",
        "d2m": "dewpoint_2m_k",
        "u10": "wind_u_10m_ms",
        "v10": "wind_v_10m_ms",
        "ssrd": "solar_rad_jm2",
        "tp": "precip_m",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    cols = ["year", "month"] + [c for c in df.columns if c not in ("year", "month")]
    df = df[cols].sort_values(["year", "month"])
    df.to_csv(csv_path, index=False)
    print(f"[ok] wrote {len(df)} rows -> {csv_path}")


if __name__ == "__main__":
    main()
