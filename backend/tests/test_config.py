"""Phase 1 acceptance tests for configuration loading and startup validation.

The central behaviour under test is the one the brief calls out: a wrong path
in the config must produce a clear startup error that NAMES the missing file.
An error that says only "file not found" is a failure of this test, because it
does not distinguish a config typo from data that was never downloaded.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from app.core.config import (
    ConfigError,
    DataInventoryError,
    DatasetStatus,
    StartupPolicy,
    load_config,
)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------
def test_loads_synthetic_config(synthetic_project):
    cfg = load_config(config_file=synthetic_project["config"], region="testland")
    assert cfg.app.name == "UHI-Optimizer-Test"
    assert cfg.region is not None
    assert cfg.region.name == "testland"
    assert cfg.region.crs.projected == "EPSG:32644"


def test_output_directories_are_created(synthetic_project):
    cfg = load_config(config_file=synthetic_project["config"], region="testland")
    for name, path in cfg.paths.resolved().items():
        assert path.exists(), f"path '{name}' was not created: {path}"


def test_active_aoi_follows_use_flag(synthetic_project):
    cfg = load_config(config_file=synthetic_project["config"], region="testland")
    assert cfg.region.aoi.use == "effective"
    assert cfg.region.aoi.active.bbox_wgs84 == cfg.region.aoi.effective.bbox_wgs84
    # The effective AOI must sit inside the declared one, never outside it.
    d = cfg.region.aoi.declared.bbox_wgs84
    e = cfg.region.aoi.effective.bbox_wgs84
    assert d[0] <= e[0] and d[1] <= e[1] and d[2] >= e[2] and d[3] >= e[3]


# ---------------------------------------------------------------------------
# Dataset resolution
# ---------------------------------------------------------------------------
def test_present_datasets_resolve(synthetic_project):
    cfg = load_config(config_file=synthetic_project["config"], region="testland")
    reg = cfg.region.registry

    ds = reg["present_required"]
    assert ds.status is DatasetStatus.OK
    assert ds.resolved_path is not None and ds.resolved_path.is_file()
    assert ds.root_id == "test_root"
    assert ds.size_bytes == 2048


def test_absent_datasets_are_reported_not_dropped(synthetic_project):
    """Absence must be recorded, not silently removed from the registry."""
    cfg = load_config(config_file=synthetic_project["config"], region="testland")
    reg = cfg.region.registry

    assert "absent_required" in reg
    assert reg["absent_required"].status is DatasetStatus.MISSING
    assert reg["absent_required"].resolved_path is None
    assert reg["absent_required"].acquire == "Copernicus CDS"


def test_series_expansion(synthetic_project):
    cfg = load_config(config_file=synthetic_project["config"], region="testland")
    reg = cfg.region.registry

    assert "yearly_thing_2020" in reg
    assert "yearly_thing_2021" in reg
    assert reg["yearly_thing_2020"].status is DatasetStatus.OK
    assert reg["yearly_thing_2021"].status is DatasetStatus.MISSING
    assert reg["yearly_thing_2020"].year == 2020
    assert reg["yearly_thing_2020"].series_id == "yearly_thing"


def test_resampling_semantics_are_derived_correctly(synthetic_project):
    """Categorical layers must never be flagged for interpolation.

    Interpolating a land-cover class code produces classes that do not exist
    (e.g. averaging 10 'tree' and 80 'water' yields 45, which is nothing).
    Averaging a population count destroys the total. Both are silent errors,
    so the semantics are asserted here rather than trusted.
    """
    cfg = load_config(config_file=synthetic_project["config"], region="testland")
    reg = cfg.region.registry

    assert reg["present_optional"].resampling_semantics == "categorical"
    assert reg["population_density_layer"].resampling_semantics == "density"
    assert reg["present_required"].resampling_semantics == "continuous"


# ---------------------------------------------------------------------------
# Failure modes -- the acceptance criterion
# ---------------------------------------------------------------------------
def test_missing_config_file_names_the_file(tmp_path: Path):
    bogus = tmp_path / "definitely" / "not" / "here.yaml"
    with pytest.raises(ConfigError) as exc:
        load_config(config_file=bogus, region="testland")
    assert "here.yaml" in str(exc.value)
    assert "not found" in str(exc.value).lower()


def test_unknown_region_names_the_region(synthetic_project):
    with pytest.raises(ConfigError) as exc:
        load_config(config_file=synthetic_project["config"], region="atlantis")
    msg = str(exc.value)
    assert "atlantis" in msg
    assert "atlantis.yaml" in msg


def test_bad_data_root_is_fatal_and_names_the_path(synthetic_project):
    """A data root that does not exist is a CONFIG fault, always fatal.

    This is the 'deliberately wrong path' criterion. The message must name the
    root id AND the path so a typo is distinguishable from absent data.
    """
    region_path = synthetic_project["region"]
    raw = yaml.safe_load(region_path.read_text(encoding="utf-8"))
    raw["data_roots"] = [{"id": "typo_root", "path": "C:/this/path/does/not/exist"}]
    region_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ConfigError) as exc:
        load_config(config_file=synthetic_project["config"], region="testland")

    msg = str(exc.value)
    assert "typo_root" in msg
    assert "does/not/exist" in msg.replace("\\", "/")
    assert "data_roots" in msg


def test_malformed_yaml_is_fatal(synthetic_project):
    synthetic_project["config"].write_text(
        "app: {name: 'unclosed\n  bad: [", encoding="utf-8"
    )
    with pytest.raises(ConfigError) as exc:
        load_config(config_file=synthetic_project["config"], region="testland")
    assert "not valid YAML" in str(exc.value)


def test_malformed_dataset_entry_names_the_dataset(synthetic_project):
    region_path = synthetic_project["region"]
    raw = yaml.safe_load(region_path.read_text(encoding="utf-8"))
    raw["datasets"]["broken_one"] = {
        "family": "satellite",
        "kind": "not_a_real_kind",
        "path": "x.tif",
    }
    region_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ConfigError) as exc:
        load_config(config_file=synthetic_project["config"], region="testland")
    assert "broken_one" in str(exc.value)


def test_degenerate_bbox_rejected(synthetic_project):
    region_path = synthetic_project["region"]
    raw = yaml.safe_load(region_path.read_text(encoding="utf-8"))
    raw["aoi"]["declared"]["bbox_wgs84"] = [80.35, 12.75, 79.70, 13.35]  # inverted x
    region_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ConfigError):
        load_config(config_file=synthetic_project["config"], region="testland")


def test_series_without_template_is_fatal(synthetic_project):
    region_path = synthetic_project["region"]
    raw = yaml.safe_load(region_path.read_text(encoding="utf-8"))
    raw["series"]["broken_series"] = {
        "family": "satellite",
        "kind": "raster",
        "years": [2020],
    }
    region_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ConfigError) as exc:
        load_config(config_file=synthetic_project["config"], region="testland")
    assert "broken_series" in str(exc.value)
    assert "path_template" in str(exc.value)


# ---------------------------------------------------------------------------
# Startup policy
# ---------------------------------------------------------------------------
def test_warn_policy_boots_with_missing_required(synthetic_project):
    cfg = load_config(
        config_file=synthetic_project["config"],
        region="testland",
        startup_policy="warn",
    )
    assert cfg.startup_policy is StartupPolicy.WARN
    assert cfg.region.registry["absent_required"].status is DatasetStatus.MISSING


def test_strict_policy_aborts_and_names_missing_files(synthetic_project):
    with pytest.raises(DataInventoryError) as exc:
        load_config(
            config_file=synthetic_project["config"],
            region="testland",
            startup_policy="strict",
        )
    msg = str(exc.value)
    assert "absent_required" in msg  # names the dataset
    assert "absent_required.csv" in msg  # names the file
    assert "Copernicus CDS" in msg  # tells you how to fix it
    assert "test_root" in msg  # shows which roots were searched
    # Optional missing datasets must NOT trigger a strict abort.
    assert "absent_optional" not in msg


def test_env_var_overrides_policy(synthetic_project, monkeypatch):
    monkeypatch.setenv("UHI_STARTUP_POLICY", "strict")
    with pytest.raises(DataInventoryError):
        load_config(config_file=synthetic_project["config"], region="testland")


def test_explicit_argument_beats_env_var(synthetic_project, monkeypatch):
    monkeypatch.setenv("UHI_STARTUP_POLICY", "strict")
    cfg = load_config(
        config_file=synthetic_project["config"],
        region="testland",
        startup_policy="warn",
    )
    assert cfg.startup_policy is StartupPolicy.WARN
