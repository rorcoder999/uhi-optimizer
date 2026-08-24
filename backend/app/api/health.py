"""Health and region-metadata endpoints.

``/health`` is the contract that the system reports its own readiness honestly.
It returns HTTP 200 with ``status: degraded`` rather than an error when
datasets are missing: the service IS running and can answer questions about
itself, so a 5xx would be a lie. The distinction lives in the payload, where a
client can act on it.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from app.core.config import AppConfig, DatasetStatus, get_config
from app.data.inventory import build_inventory

router = APIRouter(tags=["health"])


@router.get("/health", summary="Service and data readiness")
def health(
    verbose: bool = Query(
        default=True,
        description="Include the full per-dataset table. Set false for a light poll.",
    ),
    cfg: AppConfig = Depends(get_config),
) -> dict[str, Any]:
    """Report service status and per-dataset OK/MISSING."""
    inv = build_inventory(cfg)
    summary = inv["summary"]

    # ok       -- everything declared is present
    # degraded -- optional data absent; core pipeline can still run
    # blocked  -- a required dataset is absent; core pipeline cannot run
    if summary["missing"] == 0:
        status = "ok"
    elif summary["pipeline_ready"]:
        status = "degraded"
    else:
        status = "blocked"

    payload: dict[str, Any] = {
        "status": status,
        "app": {
            "name": cfg.app.name,
            "version": cfg.app.version,
            "startup_policy": cfg.startup_policy.value,
        },
        "region": {
            "name": cfg.region.name,
            "display_name": cfg.region.display_name,
            "crs": cfg.region.crs.model_dump(),
            "aoi_in_use": cfg.region.aoi.use,
            "bbox_wgs84": cfg.region.aoi.active.bbox_wgs84,
            "grid_resolution_m": cfg.region.grid.resolution_m,
            "years": [cfg.region.time.year_min, cfg.region.time.year_max],
            "summer_months": cfg.region.time.summer_months,
        },
        "data": {
            "summary": summary,
            "by_family": inv["by_family"],
            "missing_required_keys": inv["missing_required_keys"],
            "data_roots": inv["data_roots"],
        },
        # Phases beyond 1 are not built yet. Reporting this explicitly avoids
        # a frontend guessing at capability from the absence of an endpoint.
        "pipeline": {
            "phase_1_scaffolding": "ready",
            "phase_2_alignment": "not_built",
            "phase_3_features": "not_built",
            "phase_4_hotspots": "not_built",
            "phase_5_model": "not_built",
        },
    }
    if verbose:
        payload["data"]["datasets"] = inv["datasets"]
    return payload


@router.get("/api/meta/region", summary="Region metadata for the map client")
def region_meta(cfg: AppConfig = Depends(get_config)) -> dict[str, Any]:
    """AOI bounds, CRS, temporal extent and priority zones."""
    reg = cfg.region
    return {
        "name": reg.name,
        "display_name": reg.display_name,
        "country": reg.country,
        "timezone": reg.timezone,
        "crs": reg.crs.model_dump(),
        "aoi": {
            "in_use": reg.aoi.use,
            "active_bbox_wgs84": reg.aoi.active.bbox_wgs84,
            "declared_bbox_wgs84": reg.aoi.declared.bbox_wgs84,
            "effective_bbox_wgs84": reg.aoi.effective.bbox_wgs84,
            "note": reg.aoi.effective.note,
        },
        "grid": reg.grid.model_dump(),
        "time": reg.time.model_dump(),
        "priority_zones": [z.model_dump() for z in reg.priority_zones],
    }


@router.get("/api/meta/datasets/{key}", summary="One dataset's status")
def dataset_detail(key: str, cfg: AppConfig = Depends(get_config)) -> dict[str, Any]:
    ds = cfg.region.registry.get(key)
    if ds is None:
        raise HTTPException(
            status_code=404,
            detail=f"unknown dataset '{key}'. See GET /health for the registry.",
        )
    payload = ds.model_dump(mode="json")
    payload["exists"] = ds.status is DatasetStatus.OK
    return payload
