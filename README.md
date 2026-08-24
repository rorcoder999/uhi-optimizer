# UHI-Optimizer

Urban Heat Mitigation & Cooling Optimization Platform — a geospatial decision-support
system that locates urban heat stress, attributes it to physical drivers, and generates
budget-constrained cooling interventions.

**Status: Phase 1 complete** (scaffolding, configuration, data inventory).
Phases 2–13 not yet built.

---

## Quick start (Windows)

```bash
setup_local.bat
```

```bash
run_local.bat
```

Then open <http://127.0.0.1:8000/docs>.

`setup_local.bat` creates `.venv` and installs `requirements.txt`.
`run_local.bat` validates the config, starts uvicorn on `127.0.0.1:8000`, and opens
the browser.

---

## Environment: why pip, not conda

The project brief specifies conda with Python 3.11. On the development machine conda
was not installed, and every dependency in the stack was verified to resolve as a
binary wheel on the existing Python 3.14. The historical reason for the conda mandate —
that `rasterio`/`geopandas` would not build on Windows from pip — no longer holds,
since both now ship wheels with GDAL bundled.

`environment.yml` is maintained alongside `requirements.txt` for machines that prefer
conda, so neither path is a dead end.

Two dependency substitutions were forced by Python 3.14 and are documented at their
call sites:

| Spec'd | Used | Reason |
|---|---|---|
| `fiona` | `pyogrio` | No cp314 wheel; source build needs system GDAL. GeoPandas 1.x uses pyogrio as its default vector engine anyway. |
| `rio-tiler` | *deferred* | Transitive dep `color-operations` has no cp314 wheel and needs MSVC Build Tools. Isolated to `requirements-tiling.txt`. The brief permits pre-baked XYZ tiles, which need only rasterio + matplotlib. Revisit at Phase 9. |

---

## Layout

```
uhi-optimizer/
├── backend/
│   ├── app/
│   │   ├── api/          # FastAPI routers
│   │   ├── core/         # config, logging, CRS constants + assertions
│   │   ├── data/         # inventory; loaders/masks/validators land in Phase 2
│   │   ├── features/     # Phase 3
│   │   ├── models/       # Phase 5
│   │   ├── physics/      # energy balance, constraints
│   │   ├── optimize/     # Phase 7 NSGA-II
│   │   └── services/     # orchestration
│   └── tests/
├── config/
│   ├── config.yaml           # region-independent settings
│   └── regions/chennai.yaml  # THE only city-specific file
├── artifacts/            # aligned COGs, features, models, QA plots, cache
├── logs/
└── frontend/             # Phase 10
```

### Generalisability

Nothing Chennai-specific lives in `backend/`. The AOI, CRS, grid resolution, temporal
extent, priority zones, dataset registry and data-quirk declarations are all in
`config/regions/chennai.yaml`. Running another city means writing another region file:

```bash
set UHI_REGION=mumbai && run_local.bat
```

---

## Configuration model

Two failure modes are deliberately kept distinct, because conflating them is what lets
geospatial pipelines fail silently several phases downstream.

**Configuration faults** — malformed YAML, unknown region, a data root that does not
exist — are *always fatal*. The app cannot reason about its own settings, so continuing
would mean guessing.

**Inventory faults** — a declared dataset absent from disk — are governed by
`startup_policy` in `config/config.yaml`:

- `warn` (current): server boots; `/health` reports OK/MISSING per dataset. Correct
  while data is still being acquired.
- `strict`: a missing **required** dataset aborts startup, naming every missing file,
  its acquisition source, and every root searched. Use in CI and before a demo.

Datasets resolve against an **ordered list of data roots**, because the collected data
is genuinely scattered. The winning root is recorded per dataset, so consolidating
later is a config edit rather than a code change.

---

## Endpoints (Phase 1)

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service status + per-dataset OK/MISSING. `?verbose=false` for a light poll. |
| `GET /api/meta/region` | AOI bounds, CRS, temporal extent, priority zones. |
| `GET /api/meta/datasets/{key}` | One dataset's full record. |
| `GET /docs` | OpenAPI. |

`/health` returns **200 even when blocked**. The service is running and can correctly
answer questions about itself; a 5xx would misreport that. Readiness lives in the body
as `status: ok | degraded | blocked`.

---

## Data status

**35 of 65 declared datasets present (632 MB). 4 required datasets missing → `blocked`.**

Blocking items, with acquisition sources:

| Dataset | Source |
|---|---|
| `era5_monthly` | Copernicus CDS (`reanalysis-era5-single-levels-monthly-means`) |
| `osm_water_bodies` | osmnx / Overpass — `natural=water`, `waterway`, `landuse=reservoir` |
| `osm_green_spaces` | osmnx — `leisure=park`, `landuse=forest/grass`, `natural=wood` |
| `osm_roads` | `osmnx.graph_from_bbox(network_type="drive")` |

`osm_water_bodies` is marked required rather than optional because it is one of three
inputs to the water mask, and unmasked water inverts the NDVI–LST correlation sign.

### Measured data findings

These were probed from the rasters, not assumed:

1. **Two incompatible footprints.** Layers split into a full-AOI group (EPSG:4326,
   79.70–80.35 E) and a reduced eastern group (EPSG:32644, **80.048**–80.351 E). The
   analysis-ready stack, WorldCover and GHSL-DEM cover only the eastern portion, so the
   western third of the declared AOI has no spectral or land-cover data. The region file
   therefore declares both a `declared` and an `effective` AOI and defaults to
   `effective` — the region where every layer has real data.

2. **No raster carries a nodata value.** All ten probed files report `nodata=None`.
   Nodata must be *inferred* per layer in Phase 2; `rasterio` masking cannot be trusted
   here.

3. **`chennai_phase1_stack_30m.tif` is an 8-band analysis-ready composite**
   (LST, NDVI, NDBI, NDWI, ALBEDO, LST_p90, LST_ANOM, N_OBS) already in EPSG:32644 at
   30 m — a substantial head start on Phase 3.

4. **IGCAR Kalpakkam (~12.56 N) falls outside both AOIs** and cannot be analysed
   without a fresh export. It is registered with `role: out_of_aoi` for traceability.

5. **UT-GLOBUS heights are unusable as delivered** — only the `.dbf` attribute table is
   present, with no `.shp`/`.shx`/`.prj`. Falls back to `ghsl_height_2018`.

6. **ESA WorldCover 2020/2021 are present but unextracted** inside
   `Downloads/drive-download-20260728T175906Z-1-001.zip`.

---

## Development

```bash
cd backend && ..\.venv\Scripts\python.exe -m pytest -q
```

```bash
cd backend && ..\.venv\Scripts\python.exe -m ruff check app tests
```

33 tests, all passing. The Phase 1 suite runs entirely on synthetic configs in
`tmp_path` — it passes on a machine with no Chennai data at all, which is the point:
scaffolding must be verifiable independently of data acquisition.

---

## Limitations

Stated up front, and expanded as later phases land:

- LST is **not** air temperature. Comfort indices in Phase 3 will be proxies, not full
  SOLWEIG radiative solutions.
- The effective AOI is smaller than the declared AOI (see above).
- Cost figures (Phase 7) will be parametric assumptions requiring local validation.
- UT-GLOBUS heights carry ~9 m RMSE and compress tall-building heights.
- Cloud cover in the NE monsoon (Oct–Dec) limits optical data availability.
