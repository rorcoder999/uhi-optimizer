"""Configuration loading, path resolution and startup validation.

WHAT THIS MODULE ENCODES
------------------------
The contract that the pipeline never runs on data it has not verified exists.

Two failure modes are distinguished, because conflating them is what makes
geospatial pipelines fail silently three phases later:

1. *Configuration* faults -- an unreadable or malformed YAML file, an
   undeclared region, a data root that does not exist. These are ALWAYS fatal.
   The application cannot reason about its own settings, so proceeding would
   mean guessing.

2. *Inventory* faults -- a declared dataset that is not on disk. Whether this
   is fatal depends on `startup_policy`. Under ``strict`` a missing REQUIRED
   dataset aborts startup naming the exact file and the roots searched. Under
   ``warn`` the server boots and ``/health`` reports the gap, which is the
   correct behaviour while data is still being acquired.

Datasets are resolved against an ORDERED list of data roots rather than a
single root, because the collected data is genuinely scattered across several
directories. Recording which root satisfied each dataset means consolidation
later is a config edit, not a code change.
"""

from __future__ import annotations

import os
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root: backend/app/core/config.py -> up 4 levels.
REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "config"
REGIONS_DIR = CONFIG_DIR / "regions"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class ConfigError(RuntimeError):
    """Raised when configuration itself is unusable. Always fatal."""


class DataInventoryError(RuntimeError):
    """Raised when required datasets are absent under a strict startup policy."""


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class DatasetStatus(StrEnum):
    OK = "OK"
    MISSING = "MISSING"


class DatasetKind(StrEnum):
    RASTER = "raster"
    VECTOR = "vector"
    TABULAR = "tabular"


class StartupPolicy(StrEnum):
    STRICT = "strict"
    WARN = "warn"


# ---------------------------------------------------------------------------
# Dataset registry models
# ---------------------------------------------------------------------------
class Dataset(BaseModel):
    """One declared dataset, resolved or not.

    A dataset that is absent is still a first-class object. Absence is data:
    it drives the acquisition checklist that ``/health`` renders.
    """

    model_config = ConfigDict(extra="allow")

    key: str
    family: str
    kind: DatasetKind
    required: bool = False
    path: str
    description: str | None = None

    # Optional descriptive metadata carried straight through from YAML.
    bands: list[str] | None = None
    units: dict[str, str] | None = None
    expect: dict[str, Any] | None = None
    measured: dict[str, Any] | None = None
    acquire: str | None = None
    caveat: str | None = None
    note: str | None = None
    categorical: bool = False
    density: bool = False
    chunked: bool = False
    nodata_flag: float | None = None

    # Populated by resolution against the data roots.
    resolved_path: Path | None = None
    root_id: str | None = None
    size_bytes: int | None = None
    status: DatasetStatus = DatasetStatus.MISSING

    # Set for datasets generated from a `series` block.
    year: int | None = None
    series_id: str | None = None

    @property
    def size_mb(self) -> float | None:
        if self.size_bytes is None:
            return None
        return round(self.size_bytes / (1024 * 1024), 2)

    @property
    def resampling_semantics(self) -> Literal["categorical", "density", "continuous"]:
        """Which resampling rule Phase 2 must use for this layer.

        Getting this wrong is a silent correctness bug, not a crash:
        interpolating a class code invents land-cover classes that do not
        exist, and averaging a population count destroys the total.
        """
        if self.categorical:
            return "categorical"
        if self.density:
            return "density"
        return "continuous"


class DataRoot(BaseModel):
    id: str
    path: Path

    @field_validator("path")
    @classmethod
    def _expand(cls, v: Path) -> Path:
        return Path(os.path.expandvars(str(v))).expanduser()


# ---------------------------------------------------------------------------
# Region models
# ---------------------------------------------------------------------------
class CRSConfig(BaseModel):
    geographic: str
    projected: str


class BBoxAOI(BaseModel):
    model_config = ConfigDict(extra="allow")
    bbox_wgs84: list[float]
    bbox_utm44n: list[float] | None = None
    note: str | None = None

    @field_validator("bbox_wgs84")
    @classmethod
    def _check_bbox(cls, v: list[float]) -> list[float]:
        if len(v) != 4:
            raise ValueError("bbox must be [minx, miny, maxx, maxy]")
        minx, miny, maxx, maxy = v
        if minx >= maxx or miny >= maxy:
            raise ValueError(f"degenerate or inverted bbox: {v}")
        return v


class AOIConfig(BaseModel):
    declared: BBoxAOI
    effective: BBoxAOI
    use: Literal["declared", "effective"] = "effective"

    @property
    def active(self) -> BBoxAOI:
        return self.declared if self.use == "declared" else self.effective


class GridConfig(BaseModel):
    resolution_m: float = Field(gt=0)
    snap_to_multiple: bool = True
    align_reference: str | None = None


class TimeConfig(BaseModel):
    year_min: int
    year_max: int
    summer_months: list[int]
    unreliable_months: list[int] = Field(default_factory=list)

    @field_validator("summer_months", "unreliable_months")
    @classmethod
    def _months(cls, v: list[int]) -> list[int]:
        bad = [m for m in v if not 1 <= m <= 12]
        if bad:
            raise ValueError(f"month values out of range 1-12: {bad}")
        return v


class PriorityZone(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    label: str
    role: Literal["hot_reference", "cool_reference", "out_of_aoi", "neutral"]
    centroid_wgs84: list[float]
    radius_m: float
    note: str | None = None


class RegionConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    display_name: str
    country: str | None = None
    timezone: str | None = None
    crs: CRSConfig
    aoi: AOIConfig
    grid: GridConfig
    time: TimeConfig
    data_roots: list[DataRoot]
    priority_zones: list[PriorityZone] = Field(default_factory=list)
    quirks: dict[str, Any] = Field(default_factory=dict)

    # Filled during load: the flat, fully-expanded dataset registry.
    registry: dict[str, Dataset] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# App models
# ---------------------------------------------------------------------------
class AppMeta(BaseModel):
    name: str
    version: str
    region: str


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    reload: bool = True
    cors_origins: list[str] = Field(default_factory=list)


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file: str = "logs/uhi.log"
    max_bytes: int = 10_485_760
    backup_count: int = 5
    rich_console: bool = True
    log_crs_assertions: bool = True


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    artifacts: str
    logs: str
    aligned: str
    features: str
    models: str
    qa: str
    cache: str

    def resolved(self) -> dict[str, Path]:
        return {k: REPO_ROOT / v for k, v in self.model_dump().items()}


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    app: AppMeta
    startup_policy: StartupPolicy = StartupPolicy.WARN
    server: ServerConfig = Field(default_factory=ServerConfig)
    paths: PathsConfig
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    raster: dict[str, Any] = Field(default_factory=dict)
    valid_ranges: dict[str, list[float]] = Field(default_factory=dict)
    qa: dict[str, Any] = Field(default_factory=dict)
    masks: dict[str, Any] = Field(default_factory=dict)

    # Populated after the region file is read.
    region: RegionConfig | None = None


# ---------------------------------------------------------------------------
# Environment overrides
# ---------------------------------------------------------------------------
class EnvSettings(BaseSettings):
    """Environment overrides, all prefixed ``UHI_``.

    Kept deliberately small. Config belongs in YAML where it is reviewable;
    environment variables exist only for the things that legitimately change
    per-invocation (which config file, which region, how strict).
    """

    model_config = SettingsConfigDict(env_prefix="UHI_", extra="ignore")

    config_file: Path | None = None
    region: str | None = None
    startup_policy: StartupPolicy | None = None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _read_yaml(path: Path, what: str) -> dict[str, Any]:
    """Read a YAML file, failing loudly and specifically."""
    if not path.exists():
        raise ConfigError(
            f"{what} not found: {path}\n"
            f"  Expected it at: {path.resolve()}\n"
            f"  Repository root resolved to: {REPO_ROOT}"
        )
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{what} at {path} is not valid YAML:\n{exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(
            f"{what} at {path} must be a YAML mapping, got {type(data).__name__}"
        )
    return data


def _expand_series(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Expand ``series`` blocks into one dataset entry per year.

    Keeps the region file readable: ten yearly LST rasters are one block here
    rather than ten near-identical stanzas that drift apart over time.
    """
    out: dict[str, dict[str, Any]] = {}
    for series_id, spec in (raw.get("series") or {}).items():
        spec = dict(spec)
        years = spec.pop("years", [])
        template = spec.pop("path_template", None)
        if not template:
            raise ConfigError(f"series '{series_id}' is missing 'path_template'")
        if not years:
            raise ConfigError(f"series '{series_id}' declares no years")
        for year in years:
            entry = dict(spec)
            entry["path"] = template.format(year=year)
            entry["year"] = year
            entry["series_id"] = series_id
            out[f"{series_id}_{year}"] = entry
    return out


def _resolve_dataset(ds: Dataset, roots: list[DataRoot]) -> Dataset:
    """Locate a dataset by searching the data roots in declared order.

    First match wins. The winning root is recorded so the health report can
    show *where* each file was actually found -- which matters when the same
    filename exists under more than one root.
    """
    rel = Path(ds.path)
    for root in roots:
        candidate = root.path / rel
        try:
            if candidate.is_file():
                ds.resolved_path = candidate
                ds.root_id = root.id
                ds.status = DatasetStatus.OK
                try:
                    ds.size_bytes = candidate.stat().st_size
                except OSError:
                    ds.size_bytes = None
                return ds
        except OSError:
            # An unreadable root (permissions, disconnected drive) must not
            # abort the whole scan -- it is reported as a missing dataset.
            continue
    ds.status = DatasetStatus.MISSING
    return ds


def _build_registry(raw: dict[str, Any], roots: list[DataRoot]) -> dict[str, Dataset]:
    entries: dict[str, dict[str, Any]] = dict(raw.get("datasets") or {})
    series_entries = _expand_series(raw)

    overlap = set(entries) & set(series_entries)
    if overlap:
        raise ConfigError(
            f"dataset key collision between 'datasets' and expanded 'series': {sorted(overlap)}"
        )
    entries.update(series_entries)

    registry: dict[str, Dataset] = {}
    for key, spec in entries.items():
        try:
            ds = Dataset(key=key, **spec)
        except Exception as exc:  # pydantic ValidationError and friends
            raise ConfigError(
                f"dataset '{key}' is malformed in the region file:\n{exc}"
            ) from exc
        registry[key] = _resolve_dataset(ds, roots)
    return registry


def _validate_roots(roots: list[DataRoot]) -> list[str]:
    """Check every declared data root exists. Returns human-readable problems."""
    problems: list[str] = []
    for root in roots:
        if not root.path.exists():
            problems.append(f"data root '{root.id}' does not exist: {root.path}")
        elif not root.path.is_dir():
            problems.append(f"data root '{root.id}' is not a directory: {root.path}")
    return problems


def load_config(
    config_file: Path | None = None,
    region: str | None = None,
    startup_policy: StartupPolicy | str | None = None,
) -> AppConfig:
    """Load app + region config, resolve the dataset registry, and validate.

    Explicit arguments beat environment variables, which beat the YAML values.
    """
    env = EnvSettings()

    cfg_path = Path(config_file or env.config_file or CONFIG_DIR / "config.yaml")
    raw_app = _read_yaml(cfg_path, "application config")

    # Region and policy overrides applied before model construction so that
    # validation sees the effective values.
    region_name = region or env.region or raw_app.get("app", {}).get("region")
    if not region_name:
        raise ConfigError(
            f"no region specified in {cfg_path} and none given via UHI_REGION"
        )
    raw_app.setdefault("app", {})["region"] = region_name

    policy = (
        startup_policy or env.startup_policy or raw_app.get("startup_policy", "warn")
    )
    raw_app["startup_policy"] = StartupPolicy(policy)

    try:
        cfg = AppConfig(**raw_app)
    except Exception as exc:
        raise ConfigError(
            f"application config at {cfg_path} failed validation:\n{exc}"
        ) from exc

    region_path = REGIONS_DIR / f"{region_name}.yaml"
    raw_region = _read_yaml(region_path, f"region config for '{region_name}'")

    # The dataset blocks are handled separately by _build_registry, which needs
    # the data roots to already be validated.
    region_fields = {
        k: v for k, v in raw_region.items() if k not in ("datasets", "series")
    }
    try:
        reg = RegionConfig(**region_fields)
    except Exception as exc:
        raise ConfigError(
            f"region config at {region_path} failed validation:\n{exc}"
        ) from exc

    root_problems = _validate_roots(reg.data_roots)
    if root_problems:
        # A bad data root is a CONFIG fault, not an inventory fault: it means
        # the config describes a machine layout that does not exist. Always fatal.
        detail = "\n".join(f"  - {p}" for p in root_problems)
        raise ConfigError(
            f"region '{region_name}' declares data roots that are not usable:\n{detail}\n"
            f"Fix the 'data_roots' block in {region_path}."
        )

    reg.registry = _build_registry(raw_region, reg.data_roots)
    cfg.region = reg

    _ensure_output_dirs(cfg)
    enforce_startup_policy(cfg)
    return cfg


def _ensure_output_dirs(cfg: AppConfig) -> None:
    """Create the artifact/log directories the pipeline writes to."""
    for path in cfg.paths.resolved().values():
        path.mkdir(parents=True, exist_ok=True)


def enforce_startup_policy(cfg: AppConfig) -> None:
    """Abort startup when policy is strict and required datasets are absent.

    The error names every missing file and every root searched, because the
    single most common cause is a data root typo -- and a message that says
    only "file not found" makes that indistinguishable from data that was
    never downloaded.
    """
    if cfg.startup_policy is not StartupPolicy.STRICT:
        return
    assert cfg.region is not None

    missing = [
        ds
        for ds in cfg.region.registry.values()
        if ds.required and ds.status is DatasetStatus.MISSING
    ]
    if not missing:
        return

    roots = "\n".join(f"    [{r.id}] {r.path}" for r in cfg.region.data_roots)
    lines = "\n".join(
        f"  - {ds.key:<28} {ds.path}"
        + (f"\n      acquire: {ds.acquire}" if ds.acquire else "")
        for ds in sorted(missing, key=lambda d: d.key)
    )
    raise DataInventoryError(
        f"startup_policy=strict and {len(missing)} REQUIRED dataset(s) are missing:\n"
        f"{lines}\n\n  Roots searched (in order):\n{roots}\n\n"
        f"  Either acquire the files, or set startup_policy: warn in config/config.yaml\n"
        f"  to boot anyway and use GET /health as the acquisition checklist."
    )


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Process-wide cached config. FastAPI dependencies use this."""
    return load_config()


def reset_config_cache() -> None:
    """Clear the cache. Tests use this to load alternative configs.

    Defensive by design: tests legitimately monkeypatch ``get_config`` with a
    plain callable that has no ``cache_clear``. A teardown helper must not be
    the thing that fails the test.
    """
    clear = getattr(get_config, "cache_clear", None)
    if callable(clear):
        clear()
