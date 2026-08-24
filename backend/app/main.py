"""FastAPI application entrypoint.

Startup order matters and is deliberate:

1. Load and validate configuration. A config fault aborts here, before a port
   is bound, so the failure is unambiguous.
2. Configure logging, using the settings just loaded.
3. Resolve and report the data inventory.
4. Enforce the startup policy -- under ``strict`` a missing required dataset
   aborts now rather than surfacing as a confusing 500 on first request.

The alternative -- boot first, discover problems on request -- turns a
configuration error into an intermittent runtime error, which is much harder
to diagnose.
"""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import health as health_router
from app.core.config import (
    ConfigError,
    DataInventoryError,
    get_config,
)
from app.core.logging import get_logger, setup_logging
from app.data.inventory import log_inventory, print_inventory_table

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    cfg = app.state.config
    logger.info("=" * 78)
    logger.info("%s v%s starting", cfg.app.name, cfg.app.version)
    logger.info(
        "region=%s  aoi=%s  grid=%dm  crs=%s",
        cfg.region.name,
        cfg.region.aoi.use,
        cfg.region.grid.resolution_m,
        cfg.region.crs.projected,
    )
    logger.info("=" * 78)

    inv = log_inventory(cfg)
    app.state.inventory = inv
    print_inventory_table(cfg)

    logger.info(
        "listening on http://%s:%d  (docs at /docs)",
        cfg.server.host,
        cfg.server.port,
    )
    yield
    logger.info("%s shutting down", cfg.app.name)


def create_app() -> FastAPI:
    """Build the application. Raises on unusable configuration."""
    cfg = get_config()

    setup_logging(
        level=cfg.logging.level,
        log_file=cfg.paths.resolved()["logs"] / "uhi.log",
        max_bytes=cfg.logging.max_bytes,
        backup_count=cfg.logging.backup_count,
        rich_console=cfg.logging.rich_console,
    )

    app = FastAPI(
        title=cfg.app.name,
        version=cfg.app.version,
        description=(
            "Urban Heat Mitigation & Cooling Optimization Platform. "
            "Phase 1: scaffolding, configuration and data inventory."
        ),
        lifespan=lifespan,
    )
    app.state.config = cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router.router)

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, Any]:
        return {
            "name": cfg.app.name,
            "version": cfg.app.version,
            "docs": "/docs",
            "health": "/health",
        }

    @app.exception_handler(DataInventoryError)
    async def _inventory_handler(
        _request: Request, exc: DataInventoryError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"error": "data_inventory", "detail": str(exc)},
        )

    return app


def _fatal(exc: Exception, kind: str) -> None:
    """Print a startup failure that names the problem, then exit non-zero."""
    banner = "=" * 78
    print(f"\n{banner}\n  STARTUP FAILED -- {kind}\n{banner}", file=sys.stderr)
    print(f"{exc}\n{banner}\n", file=sys.stderr)
    sys.exit(1)


try:
    app = create_app()
except ConfigError as exc:
    _fatal(exc, "configuration error")
except DataInventoryError as exc:
    _fatal(exc, "required data missing (startup_policy=strict)")
