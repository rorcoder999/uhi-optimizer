"""Shared test fixtures.

Phase 1 tests run entirely on SYNTHETIC configs written to tmp_path. Nothing
here touches the real Chennai data, so the suite passes on a machine with an
empty data directory -- which is the point: the scaffolding must be verifiable
independently of whether the inventory has been acquired.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


MINIMAL_APP_CONFIG: dict[str, Any] = {
    "app": {"name": "UHI-Optimizer-Test", "version": "0.0.1", "region": "testland"},
    "startup_policy": "warn",
    "server": {
        "host": "127.0.0.1",
        "port": 8000,
        "cors_origins": ["http://localhost:5173"],
    },
    "paths": {
        "artifacts": "artifacts",
        "logs": "logs",
        "aligned": "artifacts/aligned",
        "features": "artifacts/features",
        "models": "artifacts/models",
        "qa": "artifacts/qa",
        "cache": "artifacts/cache",
    },
    "logging": {"level": "WARNING", "rich_console": False},
    "valid_ranges": {"lst_celsius": [10.0, 65.0], "ndvi": [-1.0, 1.0]},
    "qa": {"min_valid_fraction": 0.6},
}


def _region_config(data_root: Path) -> dict[str, Any]:
    return {
        "name": "testland",
        "display_name": "Testland",
        "country": "Nowhere",
        "timezone": "UTC",
        "crs": {"geographic": "EPSG:4326", "projected": "EPSG:32644"},
        "aoi": {
            "declared": {"bbox_wgs84": [79.70, 12.75, 80.35, 13.35]},
            "effective": {"bbox_wgs84": [80.05, 12.85, 80.35, 13.35]},
            "use": "effective",
        },
        "grid": {"resolution_m": 100, "snap_to_multiple": True},
        "time": {
            "year_min": 2016,
            "year_max": 2025,
            "summer_months": [3, 4, 5, 6],
            "unreliable_months": [10, 11, 12],
        },
        "data_roots": [{"id": "test_root", "path": str(data_root)}],
        "priority_zones": [
            {
                "id": "hot_zone",
                "label": "Hot Zone",
                "role": "hot_reference",
                "centroid_wgs84": [80.287, 13.19],
                "radius_m": 4000,
            },
            {
                "id": "cool_zone",
                "label": "Cool Zone",
                "role": "cool_reference",
                "centroid_wgs84": [80.24, 13.006],
                "radius_m": 1500,
            },
        ],
        "datasets": {
            "present_required": {
                "family": "satellite",
                "kind": "raster",
                "required": True,
                "path": "present_required.tif",
                "description": "Exists on disk.",
            },
            "present_optional": {
                "family": "landcover",
                "kind": "raster",
                "required": False,
                "path": "nested/present_optional.tif",
                "categorical": True,
            },
            "absent_required": {
                "family": "meteorology",
                "kind": "tabular",
                "required": True,
                "path": "absent_required.csv",
                "acquire": "Copernicus CDS",
            },
            "absent_optional": {
                "family": "morphology",
                "kind": "vector",
                "required": False,
                "path": "absent_optional.gpkg",
            },
            "population_density_layer": {
                "family": "population",
                "kind": "raster",
                "required": False,
                "path": "pop.tif",
                "density": True,
            },
        },
        "series": {
            "yearly_thing": {
                "family": "satellite",
                "kind": "raster",
                "required": False,
                "years": [2020, 2021],
                "path_template": "series/thing_{year}.tif",
            }
        },
        "quirks": {"csv_missing_flag": -9999},
    }


@pytest.fixture
def synthetic_project(tmp_path: Path) -> dict[str, Path]:
    """A complete synthetic config tree plus a partially-populated data root."""
    repo = tmp_path / "repo"
    config_dir = repo / "config"
    regions_dir = config_dir / "regions"
    regions_dir.mkdir(parents=True)

    data_root = tmp_path / "data"
    (data_root / "nested").mkdir(parents=True)
    (data_root / "series").mkdir(parents=True)

    # Only SOME declared files exist -- this asymmetry is what the inventory
    # logic is being tested against.
    (data_root / "present_required.tif").write_bytes(b"\x00" * 2048)
    (data_root / "nested" / "present_optional.tif").write_bytes(b"\x00" * 1024)
    (data_root / "series" / "thing_2020.tif").write_bytes(b"\x00" * 512)
    # thing_2021.tif deliberately absent
    # pop.tif deliberately absent

    app_cfg = dict(MINIMAL_APP_CONFIG)
    app_path = config_dir / "config.yaml"
    app_path.write_text(yaml.safe_dump(app_cfg), encoding="utf-8")

    region_path = regions_dir / "testland.yaml"
    region_path.write_text(yaml.safe_dump(_region_config(data_root)), encoding="utf-8")

    return {
        "repo": repo,
        "config": app_path,
        "region": region_path,
        "regions_dir": regions_dir,
        "data_root": data_root,
    }


@pytest.fixture(autouse=True)
def _patch_config_dirs(monkeypatch, synthetic_project):
    """Point the config module at the synthetic tree, not the real repo."""
    from app.core import config as config_module

    monkeypatch.setattr(config_module, "REPO_ROOT", synthetic_project["repo"])
    monkeypatch.setattr(config_module, "CONFIG_DIR", synthetic_project["config"].parent)
    monkeypatch.setattr(config_module, "REGIONS_DIR", synthetic_project["regions_dir"])
    config_module.reset_config_cache()
    yield
    config_module.reset_config_cache()


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    """Stop the developer's own UHI_* env vars leaking into tests."""
    for var in ("UHI_CONFIG_FILE", "UHI_REGION", "UHI_STARTUP_POLICY"):
        monkeypatch.delenv(var, raising=False)
