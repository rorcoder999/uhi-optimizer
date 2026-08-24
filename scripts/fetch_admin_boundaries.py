"""Fetch Greater Chennai Corporation ward, zone and corporation boundaries from OSM.

WHY THIS MATTERS
The literature tracker flags this as a GAP: "no study in this set aggregates AI
heat output to the administrative unit that actually holds a budget. A model
that outputs pixels cannot be acted on; a model that outputs ranked wards can."
It also assumed the boundaries had to be sourced outside GEE, implying a manual
hunt for a Census or GCC shapefile.

MEASURED 2026-07-29: OpenStreetMap already carries them --
    admin_level=10  -> 199 features named "Ward N"  (GCC has 200 wards)
    admin_level=9   ->  15 features                 (GCC has 15 zones)
    admin_level=8   -> "Chennai Corporation"        (the GCC boundary itself)

So Specific Objective 4's aggregation unit is available at zero cost. The one
caveat is that OSM ward geometry is community-maintained and is NOT an official
GCC delimitation: ward counts and boundaries change after each delimitation
exercise, so the vintage is unverified. Treat it as fit for analysis and
prioritisation, but verify against an official GCC source before any output is
presented as authoritative to the corporation.

Run from the repo root with the project venv active:
    .venv\\Scripts\\python.exe scripts\\fetch_admin_boundaries.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import osmnx as ox

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

PROJECT_ROOT = Path("C:/Users/you/Documents/Chennai_Urban_Heat_Project")
OUT_DIR = PROJECT_ROOT / "01_Raw_Data" / "Administrative"

# Deliberately wider than the current effective AOI. Greater Chennai
# Corporation extends west of the existing spectral footprint, so clipping the
# query to that footprint would silently truncate the corporation.
BBOX = (79.95, 12.80, 80.36, 13.30)  # left, bottom, right, top

LAYERS = {
    "chennai_wards": {
        "tags": {"boundary": "administrative", "admin_level": "10"},
        "keep_admin_level": "10",
        "expect_min": 150,
        "note": "GCC wards -- the budget-holding unit for SO4",
    },
    "chennai_zones": {
        "tags": {"boundary": "administrative", "admin_level": "9"},
        "keep_admin_level": "9",
        "expect_min": 10,
        "note": "GCC zones (15) -- intermediate aggregation",
    },
    "chennai_corporation": {
        "tags": {"boundary": "administrative", "admin_level": "8"},
        "keep_admin_level": "8",
        "expect_min": 1,
        "note": "GCC outer boundary -- the core AOI",
    },
}

UTM44N = "EPSG:32644"


def fetch(name: str, spec: dict, overwrite: bool) -> None:
    out_path = OUT_DIR / f"{name}.gpkg"
    if out_path.exists() and not overwrite:
        print(f"[skip]  {name}: already exists")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[fetch] {name}: {spec['note']}")
    try:
        gdf = ox.features_from_bbox(BBOX, spec["tags"])
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL]  {name}: {exc}")
        return

    if gdf.empty:
        print(f"[FAIL]  {name}: no features returned")
        return

    # An admin_level query returns parents too (state, district). Keep only the
    # requested level, and only polygons -- boundary relations also surface as
    # the constituent ways, which are lines and would double-count.
    if "admin_level" in gdf.columns:
        gdf = gdf[gdf["admin_level"].astype(str) == spec["keep_admin_level"]]
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]

    if gdf.empty:
        print(f"[FAIL]  {name}: nothing left after filtering to polygons")
        return

    # Area in a metric CRS -- computing it in degrees would be meaningless.
    area_km2 = gdf.to_crs(UTM44N).geometry.area.sum() / 1e6

    gdf = gdf.reset_index()
    for col in gdf.columns:
        if col != "geometry" and gdf[col].apply(lambda v: isinstance(v, list)).any():
            gdf[col] = gdf[col].astype(str)

    gdf.to_file(out_path, driver="GPKG")

    flag = "" if len(gdf) >= spec["expect_min"] else "  <-- FEWER THAN EXPECTED"
    print(
        f"[ok]    {name}: {len(gdf)} polygons, {area_km2:,.1f} km2 -> {out_path}{flag}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    print(f"bbox (left, bottom, right, top): {BBOX}\n")
    for name, spec in LAYERS.items():
        fetch(name, spec, args.overwrite)

    print(
        "\nNOTE: OSM ward geometry is community-maintained, not an official GCC\n"
        "      delimitation. Verify against a GCC/CMDA source before presenting\n"
        "      ward rankings as authoritative."
    )


if __name__ == "__main__":
    main()
