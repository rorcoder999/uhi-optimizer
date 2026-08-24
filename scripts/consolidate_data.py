"""Copy the scattered original-bundle datasets into the project tree.

WHY
---
Phase 1 deliberately resolved datasets against an ORDERED list of data roots
rather than forcing a move, so work could start immediately against data that
was spread across Downloads. That was the right trade at the time.

It is the wrong state to keep. MEASURED: 26 datasets -- all of WorldPop, the
GHSL population/height/built-surface/SMOD epochs, SRTM terrain and ESA
WorldCover -- still resolve from Downloads. Downloads is volatile: browsers
overwrite it, cleanup tools empty it, and it already holds duplicates
(`Chennai_Buildings_Attributes(1).csv`, `Chennai_GHSL_SMOD_2025(1).tif`).
One tidy-up would break 26 dataset paths simultaneously, most of which feed
population exposure and building morphology.

Everything fetched later (split-window LST, Sentinel-1/2, MODIS, ERA5, wards)
already writes into the project tree. This closes the gap for the originals.

COPY, NOT MOVE
--------------
Files are COPIED and each copy is verified by size before the source is
considered satisfied. Downloads keeps its originals as a fallback. ~93 MB of
duplication against 6.6 GB already on disk is a trivial price for not being
one bad copy away from data loss.

Run:
    .venv\\Scripts\\python.exe scripts\\consolidate_data.py --dry-run
    .venv\\Scripts\\python.exe scripts\\consolidate_data.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import load_config  # noqa: E402

PROJECT_ROOT = Path("C:/Users/you/Documents/Chennai_Urban_Heat_Project")

# Where each dataset SHOULD live inside the project tree, keyed by dataset key
# prefix. Mirrors the folder layout in the original data inventory.
DESTINATIONS: dict[str, str] = {
    "worldpop_agesex": "01_Raw_Data/Population/WorldPop_AgeSex",
    "worldpop_": "01_Raw_Data/Population/WorldPop",
    "elderly_": "01_Raw_Data/Population/WorldPop_AgeSex",
    "children_": "01_Raw_Data/Population/WorldPop_AgeSex",
    "population_yearly_total": "01_Raw_Data/Population/Population_TimeSeries",
    "ghsl_pop_": "01_Raw_Data/Population/GHSL_Population",
    "ghsl_built_surface_": "01_Raw_Data/Urban_Morphology/GHSL/Built_Surface",
    "ghsl_height_": "01_Raw_Data/Urban_Morphology/GHSL/Built_Height",
    "ghsl_smod_": "01_Raw_Data/Urban_Morphology/GHSL/Settlement_Model",
    "ghsl_dem_": "01_Raw_Data/Urban_Morphology/GHSL/Built_Height",
    "srtm_terrain": "01_Raw_Data/Urban_Morphology/Terrain",
    "esa_worldcover_": "01_Raw_Data/LandCover/ESA_WorldCover",
    "worldcover_10m": "01_Raw_Data/LandCover/ESA_WorldCover",
    "buildings_attributes": "01_Raw_Data/Urban_Morphology/Buildings/OpenBuildings_GEE",
    "lst_full_aoi": "01_Raw_Data/Satellite/LST_Landsat/Yearly_Summer",
    "ndvi_full_aoi": "01_Raw_Data/Satellite/Vegetation_Indices",
}

# Roots considered "outside" the project and therefore worth consolidating.
EXTERNAL_ROOTS = {"downloads", "morphology_bundle", "population_bundle"}


def destination_for(key: str) -> str | None:
    """Longest matching prefix wins, so `worldpop_agesex` beats `worldpop_`."""
    best = None
    for prefix, dest in DESTINATIONS.items():
        if key.startswith(prefix) and (best is None or len(prefix) > len(best[0])):
            best = (prefix, dest)
    return best[1] if best else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(startup_policy="warn")
    registry = cfg.region.registry

    todo = []
    unmapped = []
    for key, ds in sorted(registry.items()):
        if ds.resolved_path is None or ds.root_id not in EXTERNAL_ROOTS:
            continue
        dest_dir = destination_for(key)
        if dest_dir is None:
            unmapped.append(key)
            continue
        todo.append(
            (key, ds.resolved_path, PROJECT_ROOT / dest_dir / ds.resolved_path.name)
        )

    print(f"{len(todo)} dataset(s) to consolidate from Downloads into the project tree")
    if unmapped:
        # Loud, not silent: an unmapped dataset would quietly stay in Downloads.
        print(
            f"\n{len(unmapped)} dataset(s) have NO destination mapping and will be LEFT:"
        )
        for k in unmapped:
            print(f"    {k}  (root={registry[k].root_id})")
    print()

    copied = skipped = failed = 0
    total_mb = 0.0
    for key, src, dst in todo:
        if dst.exists() and not args.overwrite:
            print(f"[skip]  {key:<28} already in project tree")
            skipped += 1
            continue
        size_mb = src.stat().st_size / 1e6
        if args.dry_run:
            print(
                f"[dry]   {key:<28} -> {dst.relative_to(PROJECT_ROOT)}  ({size_mb:.1f} MB)"
            )
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            # Verify before counting it as done. A truncated copy that nobody
            # checks is exactly how a "consolidated" dataset becomes corrupt.
            if dst.stat().st_size != src.stat().st_size:
                print(f"[FAIL]  {key:<28} size mismatch after copy")
                failed += 1
                continue
            print(
                f"[ok]    {key:<28} -> {dst.relative_to(PROJECT_ROOT)}  ({size_mb:.1f} MB)"
            )
            copied += 1
            total_mb += size_mb
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL]  {key:<28} {exc}")
            failed += 1

    print(
        f"\n{copied} copied ({total_mb:.1f} MB), {skipped} already present, {failed} failed"
    )
    if not args.dry_run and failed == 0:
        print(
            "\nNext: the project root now satisfies these datasets. The Downloads\n"
            "roots can stay in config as a fallback, or be removed once a run with\n"
            "the project root FIRST confirms every dataset still resolves."
        )


if __name__ == "__main__":
    main()
