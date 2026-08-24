"""Fetch OSM water bodies, green spaces and roads for the Chennai effective AOI.

Satisfies three of the four datasets that currently block startup under
startup_policy=strict: osm_water_bodies, osm_green_spaces, osm_roads (see
config/regions/chennai.yaml). osm_landuse and osm_buildings are pulled too
since they are declared in the registry and cost nothing extra once the
Overpass connection is open.

Run once, from the repo root, with the project venv active:
    .venv\\Scripts\\python.exe scripts\\fetch_osm_layers.py

Idempotent: re-running skips any output file that already exists unless
--overwrite is passed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import osmnx as ox

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import load_config  # noqa: E402

# Overpass wants (left, bottom, right, top) = (minx, miny, maxx, maxy).
# Pulled from the effective AOI in config/regions/chennai.yaml so this script
# never hardcodes a bbox that could drift out of sync with the region file.


def get_bbox() -> tuple[float, float, float, float]:
    cfg = load_config(startup_policy="warn")
    minx, miny, maxx, maxy = cfg.region.aoi.active.bbox_wgs84
    return (minx, miny, maxx, maxy)


LAYERS: dict[str, dict] = {
    "water_bodies": {
        "tags": {"natural": "water", "waterway": True, "landuse": "reservoir"},
        "out": "01_Raw_Data/LandCover/Water_Bodies/chennai_water_bodies.gpkg",
    },
    "green_spaces": {
        "tags": {"leisure": "park", "landuse": ["forest", "grass"], "natural": "wood"},
        "out": "01_Raw_Data/LandCover/Green_Infrastructure/chennai_green_spaces.gpkg",
    },
    "landuse": {
        "tags": {"landuse": True},
        "out": "01_Raw_Data/LandCover/LandUse_OSM/chennai_landuse.gpkg",
    },
    "buildings": {
        "tags": {"building": True},
        "out": "01_Raw_Data/Urban_Morphology/Buildings/OSM_Buildings/chennai_buildings.gpkg",
    },
}

PROJECT_ROOT = Path("C:/Users/you/Documents/Chennai_Urban_Heat_Project")


def fetch_features(
    name: str, spec: dict, bbox: tuple[float, ...], overwrite: bool
) -> None:
    out_path = PROJECT_ROOT / spec["out"]
    if out_path.exists() and not overwrite:
        print(f"[skip]  {name}: {out_path} already exists")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[fetch] {name}: tags={spec['tags']}")
    try:
        gdf = ox.features_from_bbox(bbox, spec["tags"])
    except Exception as exc:  # noqa: BLE001 - report and continue with other layers
        print(f"[FAIL]  {name}: {exc}")
        return

    if gdf.empty:
        print(f"[warn]  {name}: query returned 0 features, not writing an empty file")
        return

    # OSM query results mix geometry types (Point/Line/Polygon). Keep as-is;
    # downstream Phase 2 loaders are responsible for filtering to the geometry
    # types they need (documented quirk: utglobus_mixed_geometry applies the
    # same pattern to UT-GLOBUS).
    gdf = gdf.reset_index()
    # GeoPackage cannot store list-typed or non-scalar columns.
    for col in gdf.columns:
        if gdf[col].apply(lambda v: isinstance(v, list)).any():
            gdf[col] = gdf[col].astype(str)

    gdf.to_file(out_path, driver="GPKG")
    print(f"[ok]    {name}: {len(gdf)} features -> {out_path}")


def fetch_roads(bbox: tuple[float, ...], overwrite: bool) -> None:
    out_path = PROJECT_ROOT / "01_Raw_Data/Urban_Morphology/Roads/chennai_roads.gpkg"
    if out_path.exists() and not overwrite:
        print(f"[skip]  roads: {out_path} already exists")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[fetch] roads: drive network")
    try:
        graph = ox.graph_from_bbox(bbox, network_type="drive")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL]  roads: {exc}")
        return

    edges = ox.graph_to_gdfs(graph, nodes=False, edges=True)
    edges = edges.reset_index()
    for col in edges.columns:
        if edges[col].apply(lambda v: isinstance(v, list)).any():
            edges[col] = edges[col].astype(str)

    edges.to_file(out_path, driver="GPKG")
    print(f"[ok]    roads: {len(edges)} segments -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite", action="store_true", help="Refetch even if the output exists"
    )
    args = parser.parse_args()

    bbox = get_bbox()
    print(f"AOI bbox (left, bottom, right, top): {bbox}\n")

    for name, spec in LAYERS.items():
        fetch_features(name, spec, bbox, args.overwrite)
    fetch_roads(bbox, args.overwrite)


if __name__ == "__main__":
    main()
