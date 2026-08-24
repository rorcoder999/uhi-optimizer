"""Tests for the inventory report and the /health contract."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import health as health_router
from app.core.config import get_config, load_config
from app.data.inventory import build_inventory


@pytest.fixture
def cfg(synthetic_project):
    return load_config(config_file=synthetic_project["config"], region="testland")


# ---------------------------------------------------------------------------
# Inventory rollups
# ---------------------------------------------------------------------------
def test_summary_counts(cfg):
    inv = build_inventory(cfg)
    s = inv["summary"]

    # 5 explicit datasets + 2 expanded from the series block
    assert s["total"] == 7
    # present_required, present_optional, yearly_thing_2020
    assert s["ok"] == 3
    assert s["missing"] == 4
    assert s["required_total"] == 2
    assert s["required_missing"] == 1
    assert s["pipeline_ready"] is False


def test_pipeline_ready_flips_when_required_data_appears(cfg, synthetic_project):
    assert build_inventory(cfg)["summary"]["pipeline_ready"] is False

    (synthetic_project["data_root"] / "absent_required.csv").write_text("a,b\n1,2\n")
    reloaded = load_config(config_file=synthetic_project["config"], region="testland")

    s = build_inventory(reloaded)["summary"]
    assert s["required_missing"] == 0
    assert s["pipeline_ready"] is True


def test_missing_entries_carry_acquisition_hint(cfg):
    inv = build_inventory(cfg)
    row = next(d for d in inv["datasets"] if d["key"] == "absent_required")
    assert row["status"] == "MISSING"
    assert row["acquire"] == "Copernicus CDS"


def test_present_entries_omit_acquisition_hint(cfg):
    """Remediation advice on a dataset that is already present is noise."""
    inv = build_inventory(cfg)
    row = next(d for d in inv["datasets"] if d["key"] == "present_required")
    assert "acquire" not in row


def test_by_family_rollup(cfg):
    fam = build_inventory(cfg)["by_family"]
    # satellite: present_required OK, yearly_thing_2020 OK, yearly_thing_2021 MISSING
    assert fam["satellite"] == {"ok": 2, "missing": 1}
    assert fam["meteorology"] == {"ok": 0, "missing": 1}


def test_size_accounting(cfg):
    inv = build_inventory(cfg)
    # 2048 + 1024 + 512 bytes across the three present files
    assert inv["summary"]["bytes_on_disk"] == 3584


def test_data_roots_reported_with_existence(cfg):
    roots = build_inventory(cfg)["data_roots"]
    assert len(roots) == 1
    assert roots[0]["id"] == "test_root"
    assert roots[0]["exists"] is True


# ---------------------------------------------------------------------------
# API contract
# ---------------------------------------------------------------------------
@pytest.fixture
def client(cfg):
    """Test client with config injected via FastAPI's dependency override.

    Overriding the dependency is sufficient and is the supported mechanism;
    monkeypatching the module-level ``get_config`` as well would additionally
    clobber the lru_cache wrapper that teardown relies on.
    """
    app = FastAPI()
    app.dependency_overrides[get_config] = lambda: cfg
    app.include_router(health_router.router)
    return TestClient(app)


def test_health_returns_200_when_blocked(client):
    """A blocked pipeline is still a running service -- 200, not 5xx.

    The service can correctly answer questions about itself, so signalling a
    server error would misreport the situation. Readiness lives in the body.
    """
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "blocked"


def test_health_reports_per_dataset_status(client):
    body = client.get("/health").json()
    datasets = body["data"]["datasets"]
    by_key = {d["key"]: d for d in datasets}

    assert by_key["present_required"]["status"] == "OK"
    assert by_key["absent_required"]["status"] == "MISSING"
    assert set(by_key) == {
        "present_required",
        "present_optional",
        "absent_required",
        "absent_optional",
        "population_density_layer",
        "yearly_thing_2020",
        "yearly_thing_2021",
    }


def test_health_lists_missing_required_keys(client):
    body = client.get("/health").json()
    assert body["data"]["missing_required_keys"] == ["absent_required"]


def test_health_verbose_false_omits_table(client):
    body = client.get("/health?verbose=false").json()
    assert "datasets" not in body["data"]
    assert "summary" in body["data"]


def test_health_status_is_degraded_when_only_optional_missing(
    client, synthetic_project, cfg
):
    (synthetic_project["data_root"] / "absent_required.csv").write_text("x\n")
    reloaded = load_config(config_file=synthetic_project["config"], region="testland")

    app = FastAPI()
    app.dependency_overrides[get_config] = lambda: reloaded
    app.include_router(health_router.router)
    body = TestClient(app).get("/health").json()

    assert body["status"] == "degraded"
    assert body["data"]["summary"]["pipeline_ready"] is True


def test_region_meta_exposes_both_bboxes(client):
    body = client.get("/api/meta/region").json()
    assert body["aoi"]["in_use"] == "effective"
    assert body["aoi"]["declared_bbox_wgs84"] != body["aoi"]["effective_bbox_wgs84"]
    assert len(body["priority_zones"]) == 2


def test_dataset_detail_endpoint(client):
    body = client.get("/api/meta/datasets/present_required").json()
    assert body["exists"] is True
    assert body["status"] == "OK"


def test_unknown_dataset_404s(client):
    resp = client.get("/api/meta/datasets/no_such_thing")
    assert resp.status_code == 404
    assert "no_such_thing" in resp.json()["detail"]
