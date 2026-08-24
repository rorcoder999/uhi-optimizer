"""Phase 2 orchestration: align every layer to the grid, mask, validate, cache.

WHAT THIS PRODUCES
------------------
    artifacts/aligned/<layer>.tif   one COG per layer on the analysis grid
    artifacts/aligned/masks.tif     water / wetland / valid / land as bands
    artifacts/qa/phase2_qa.json     machine-readable QA + provenance record

The stack is built once and cached. Every later phase reads the aligned COGs
rather than the raw sources, so the expensive reprojection happens exactly
once and every phase is guaranteed to be looking at identical pixels.

ORDER MATTERS: masks are built from layers that are already on the grid, and
the regression test runs after masking. Running the correlation check before
the mask exists would report the contaminated +0.45 and look like a pass if
nobody read the sign.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from app.core.logging import get_logger
from app.data.grid import AnalysisGrid
from app.data.loaders import load_dataset, load_on_grid
from app.data.masks import MaskSet, build_masks, correlation_check
from app.data.validators import LayerQA, print_qa_table, validate_layer

logger = get_logger(__name__)

# Which registry datasets become aligned layers, and how each is interpreted.
#   key          -> registry dataset key
#   band         -> 1-based band index in the source
#   range_key    -> entry in config.valid_ranges used for the physical check
#   nodata       -> override the dataset's declared nodata strategy
#
# GEE-exported rasters use 'zero_nan': Earth Engine pads outside the scene
# footprint with exact 0.0, and 0 is not a physically possible value for any
# of these quantities in this AOI.
LAYER_SPECS: list[dict[str, Any]] = [
    # --- from the pre-built 30 m stack (already EPSG:32644) ---
    {"name": "lst", "key": "phase1_stack_30m", "band": 1, "range_key": "lst_celsius"},
    {"name": "ndvi", "key": "phase1_stack_30m", "band": 2, "range_key": "ndvi"},
    {"name": "ndbi", "key": "phase1_stack_30m", "band": 3, "range_key": "ndbi"},
    {"name": "ndwi", "key": "phase1_stack_30m", "band": 4, "range_key": "ndwi"},
    {"name": "albedo", "key": "phase1_stack_30m", "band": 5, "range_key": "albedo"},
    {
        "name": "lst_p90",
        "key": "phase1_stack_30m",
        "band": 6,
        "range_key": "lst_celsius",
    },
    {"name": "lst_anom", "key": "phase1_stack_30m", "band": 7, "range_key": None},
    # --- morphology / terrain ---
    {"name": "built_m2", "key": "ghsl_dem_100m", "band": 1, "range_key": None},
    {
        "name": "building_height",
        "key": "ghsl_dem_100m",
        "band": 2,
        "range_key": "building_height_m",
    },
    {"name": "built_volume", "key": "ghsl_dem_100m", "band": 3, "range_key": None},
    {
        "name": "elevation",
        "key": "ghsl_dem_100m",
        "band": 5,
        "range_key": "elevation_m",
    },
    {"name": "slope", "key": "srtm_terrain", "band": 2, "range_key": "slope_deg"},
    {"name": "aspect", "key": "srtm_terrain", "band": 3, "range_key": "aspect_deg"},
    # --- population (density semantics -> sum-preserving resampling) ---
    {"name": "pop_elderly", "key": "elderly_65plus_2020", "band": 1, "range_key": None},
    {"name": "pop_children", "key": "children_0to4_2020", "band": 1, "range_key": None},
    {"name": "pop_total", "key": "worldpop_2020", "band": 1, "range_key": None},
]

# Yearly series aligned separately (one layer per year).
YEARLY_SPECS: list[dict[str, Any]] = [
    {
        "prefix": "lst",
        "series": "lst_yearly",
        "band": 1,
        "range_key": "lst_celsius",
        "nodata": "zero_nan",
    },
    {
        "prefix": "ndvi",
        "series": "indices_yearly",
        "band": 1,
        "range_key": "ndvi",
        "nodata": "zero_nan",
    },
    {
        "prefix": "ndbi",
        "series": "indices_yearly",
        "band": 2,
        "range_key": "ndbi",
        "nodata": "zero_nan",
    },
    {
        "prefix": "ndwi",
        "series": "indices_yearly",
        "band": 3,
        "range_key": "ndwi",
        "nodata": "zero_nan",
    },
    # --- Split-window LST (SO1 deliverable) and its single-channel baseline ---
    {
        "prefix": "lst_sw",
        "series": "lst_splitwindow_yearly",
        "band": 1,
        "range_key": "lst_celsius",
        "nodata": "zero_nan",
    },
    {
        "prefix": "lst_sc",
        "series": "lst_splitwindow_yearly",
        "band": 2,
        "range_key": "lst_celsius",
        "nodata": "zero_nan",
    },
    # --- Sentinel-2 10 m stack (SO2 downscaling predictors) ------------------
    # NOTE the nodata strategy: nan_only, NOT zero_nan like the Landsat series.
    # FVC is clamped to [0,1], so every bare, built-up and water cell is
    # legitimately exactly 0.0. Masking zeros here would delete precisely the
    # non-vegetated cells this project exists to find and cool.
    {
        "prefix": "s2_ndvi",
        "series": "sentinel2_indices_yearly",
        "band": 1,
        "range_key": "ndvi",
        "nodata": "nan_only",
    },
    {
        "prefix": "s2_ndbi",
        "series": "sentinel2_indices_yearly",
        "band": 2,
        "range_key": "ndbi",
        "nodata": "nan_only",
    },
    {
        "prefix": "s2_ndwi",
        "series": "sentinel2_indices_yearly",
        "band": 3,
        "range_key": "ndwi",
        "nodata": "nan_only",
    },
    {
        "prefix": "s2_fvc",
        "series": "sentinel2_indices_yearly",
        "band": 4,
        "range_key": "fvc",
        "nodata": "nan_only",
    },
    # --- Sentinel-1 SAR (urban morphology, cloud-independent) ---------------
    {
        "prefix": "s1_vv",
        "series": "sentinel1_backscatter_yearly",
        "band": 1,
        "range_key": "backscatter_db",
        "nodata": "nan_only",
    },
    {
        "prefix": "s1_vh",
        "series": "sentinel1_backscatter_yearly",
        "band": 2,
        "range_key": "backscatter_db",
        "nodata": "nan_only",
    },
    # --- MODIS day/night (the ONLY nocturnal layer; 1 km, trend use only) ----
    {
        "prefix": "modis_terra_day",
        "series": "modis_lst_yearly",
        "band": 1,
        "range_key": "lst_celsius",
        "nodata": "zero_nan",
    },
    {
        "prefix": "modis_terra_night",
        "series": "modis_lst_yearly",
        "band": 2,
        "range_key": "lst_celsius",
        "nodata": "zero_nan",
    },
    {
        "prefix": "modis_aqua_day",
        "series": "modis_lst_yearly",
        "band": 3,
        "range_key": "lst_celsius",
        "nodata": "zero_nan",
    },
    {
        "prefix": "modis_aqua_night",
        "series": "modis_lst_yearly",
        "band": 4,
        "range_key": "lst_celsius",
        "nodata": "zero_nan",
    },
]


def _write_cog(
    path: Path, array: np.ndarray, grid: AnalysisGrid, cog_cfg: dict
) -> None:
    """Write a single-band array as a Cloud-Optimized GeoTIFF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = grid.cog_profile(cog_cfg, dtype="float32", nodata=np.nan, count=1)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype("float32"), 1)
        dst.build_overviews(
            cog_cfg.get("overview_levels", [2, 4, 8, 16]),
            rasterio.enums.Resampling.average,
        )


def _write_masks(path: Path, masks: MaskSet, grid: AnalysisGrid, cog_cfg: dict) -> None:
    """Write the mask set as a 4-band uint8 raster."""
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = grid.cog_profile(cog_cfg, dtype="uint8", nodata=255, count=4)
    with rasterio.open(path, "w", **profile) as dst:
        for i, (name, arr) in enumerate(
            [
                ("water", masks.water),
                ("wetland", masks.wetland),
                ("valid", masks.valid),
                ("land", masks.land),
            ],
            start=1,
        ):
            dst.write(arr.astype("uint8"), i)
            dst.set_band_description(i, name)


def build_aligned_stack(
    cfg: Any,
    grid: AnalysisGrid | None = None,
    write: bool = True,
    include_yearly: bool = True,
) -> dict[str, Any]:
    """Run the full Phase 2 pipeline. Returns layers, masks, QA and provenance."""
    region = cfg.region
    grid = grid or AnalysisGrid.from_config(cfg)
    valid_ranges = cfg.valid_ranges
    min_valid = cfg.qa.get("min_valid_fraction", 0.6)
    cog_cfg = cfg.raster.get("cog", {})

    paths = cfg.paths.resolved()
    aligned_dir = paths["aligned"]
    qa_dir = paths["qa"]

    logger.info("=" * 78)
    logger.info("PHASE 2: aligning layers onto %s", grid)
    logger.info("=" * 78)

    layers: dict[str, np.ndarray] = {}
    qa_records: list[LayerQA] = []
    skipped: list[str] = []

    # ---------------------------------------------------------------- layers
    for spec in LAYER_SPECS:
        ds = region.registry.get(spec["key"])
        if ds is None or ds.resolved_path is None:
            skipped.append(f"{spec['name']} (source '{spec['key']}' missing)")
            continue

        try:
            array, meta = load_dataset(
                ds,
                grid,
                band=spec["band"],
                valid_ranges=valid_ranges,
                range_key=spec.get("range_key"),
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("failed to load %s: %s", spec["name"], exc)
            skipped.append(f"{spec['name']} ({exc})")
            continue

        rk = spec.get("range_key")
        vr = tuple(valid_ranges[rk]) if rk and rk in valid_ranges else None
        qa = validate_layer(
            array,
            grid,
            spec["name"],
            meta=meta,
            valid_range=vr,
            range_key=rk,
            min_valid_fraction=min_valid,
        )
        layers[spec["name"]] = array
        qa_records.append(qa)

        if write:
            _write_cog(aligned_dir / f"{spec['name']}.tif", array, grid, cog_cfg)

    # ------------------------------------------------------- yearly series
    yearly: dict[str, dict[int, np.ndarray]] = {}
    if include_yearly:
        for spec in YEARLY_SPECS:
            prefix, series = spec["prefix"], spec["series"]
            yearly.setdefault(prefix, {})
            for year in range(region.time.year_min, region.time.year_max + 1):
                ds = region.registry.get(f"{series}_{year}")
                if ds is None or ds.resolved_path is None:
                    continue
                try:
                    array, meta = load_on_grid(
                        ds.resolved_path,
                        grid,
                        band=spec["band"],
                        semantics="continuous",
                        nodata_strategy=spec.get("nodata", "nan_only"),
                        valid_range=(
                            tuple(valid_ranges[spec["range_key"]])
                            if spec.get("range_key") in valid_ranges
                            else None
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.error("failed yearly %s %d: %s", prefix, year, exc)
                    continue

                yearly[prefix][year] = array
                name = f"{prefix}_{year}"
                rk = spec.get("range_key")
                vr = tuple(valid_ranges[rk]) if rk and rk in valid_ranges else None
                qa_records.append(
                    validate_layer(
                        array,
                        grid,
                        name,
                        meta=meta,
                        valid_range=vr,
                        range_key=rk,
                        min_valid_fraction=min_valid,
                    )
                )
                if write:
                    _write_cog(aligned_dir / f"{name}.tif", array, grid, cog_cfg)

    # ----------------------------------------------------------------- masks
    # NDWI from every available year feeds the mask, so water that moved
    # across the record is still excluded.
    ndwi_layers = list(yearly.get("ndwi", {}).values())
    if "ndwi" in layers:
        ndwi_layers.append(layers["ndwi"])

    reference = {k: layers[k] for k in ("lst", "ndvi") if k in layers}
    masks = build_masks(cfg, grid, reference_layers=reference, ndwi_layers=ndwi_layers)

    min_land = cfg.masks.get("min_land_cells", 1000)
    if masks.n_land < min_land:
        raise RuntimeError(
            f"water mask left only {masks.n_land} land cells (minimum {min_land}). "
            f"The mask is almost certainly wrong -- check "
            f"masks.water_fraction_threshold and the NDWI threshold."
        )

    if write:
        _write_masks(aligned_dir / "masks.tif", masks, grid, cog_cfg)

    # ------------------------------------------------- the regression test
    corr: dict[str, float] = {}
    if "ndvi" in layers and "lst" in layers:
        corr = correlation_check(
            layers["ndvi"], layers["lst"], masks.land, ndbi=layers.get("ndbi")
        )

    # ------------------------------------------------------------ provenance
    report: dict[str, Any] = {
        "grid": grid.describe(),
        "layers": [asdict(r) for r in qa_records],
        "masks": masks.summary(),
        "correlation_check": corr,
        "skipped": skipped,
        "n_layers": len(layers),
        "n_yearly": {k: len(v) for k, v in yearly.items()},
    }

    if write:
        qa_dir.mkdir(parents=True, exist_ok=True)
        out = qa_dir / "phase2_qa.json"
        with out.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
        logger.info("QA report written to %s", out)

    return {
        "grid": grid,
        "layers": layers,
        "yearly": yearly,
        "masks": masks,
        "qa": qa_records,
        "report": report,
    }


def print_phase2_summary(result: dict[str, Any]) -> None:
    """Print the QA table, mask breakdown and the correlation regression test."""
    print_qa_table(result["qa"], title="Phase 2 -- aligned layer QA")

    masks: MaskSet = result["masks"]
    s = masks.summary()
    print("\nMask composition")
    print("-" * 60)
    print(f"  total cells   : {s['total_cells']:>10,}")
    print(f"  water         : {s['water_cells']:>10,}  ({s['water_pct']:>5.2f}%)")
    print(f"  wetland       : {s['wetland_cells']:>10,}  ({s['wetland_pct']:>5.2f}%)")
    print(f"  valid         : {s['valid_cells']:>10,}")
    print(f"  LAND (domain) : {s['land_cells']:>10,}  ({s['land_pct']:>5.2f}%)")

    print("\n  water mask contributions (union):")
    for name, info in s["provenance"]["components"].items():
        if "cells" in info:
            print(f"    {name:<22} {info['cells']:>9,} cells  ({info['pct']:>5.2f}%)")
        else:
            print(f"    {name:<22} {info.get('status', '?')}")

    corr = result["report"]["correlation_check"]
    if corr:
        print("\nRegression test: does water masking flip the NDVI-LST sign?")
        print("-" * 60)
        print(f"{'':<26}{'with water':>14}{'masked':>14}")
        print(
            f"{'corr(NDVI, LST)':<26}"
            f"{corr['ndvi_lst_with_water']:>+14.3f}"
            f"{corr['ndvi_lst_masked']:>+14.3f}"
        )
        if "ndbi_lst_masked" in corr:
            print(
                f"{'corr(NDBI, LST)':<26}"
                f"{corr['ndbi_lst_with_water']:>+14.3f}"
                f"{corr['ndbi_lst_masked']:>+14.3f}"
            )
        print(f"\n  n (all)  = {corr['n_all']:,}")
        print(f"  n (land) = {corr['n_land']:,}")

        passed = corr["ndvi_lst_masked"] < 0
        print(
            f"\n  VERDICT: {'PASS' if passed else 'FAIL'} -- "
            f"masked corr(NDVI, LST) is "
            f"{'negative as required' if passed else 'NOT negative; the mask is broken'}"
        )

    if result["report"]["skipped"]:
        print("\nSkipped layers:")
        for s_ in result["report"]["skipped"]:
            print(f"  - {s_}")
