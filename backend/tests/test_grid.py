"""Tests for the analysis grid and the loaders' resampling semantics.

These run on SYNTHETIC rasters with analytically known answers. The point is
that a resampling bug must be caught by arithmetic, not by eyeballing a map:
a sum-preserving resample either conserves the total or it does not, and that
is checkable exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
import rasterio
from affine import Affine

from app.core.crs import CRSMismatchError
from app.data.grid import AnalysisGrid
from app.data.loaders import apply_nodata, load_on_grid, read_raster_band

UTM44N = "EPSG:32644"


def _write_raster(path, array, transform, crs=UTM44N, nodata=None, count=1):
    profile = {
        "driver": "GTiff",
        "height": array.shape[-2],
        "width": array.shape[-1],
        "count": count,
        "dtype": str(array.dtype),
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        if count == 1:
            dst.write(array, 1)
        else:
            dst.write(array)
    return path


# ---------------------------------------------------------------------------
# Grid construction
# ---------------------------------------------------------------------------
def test_grid_from_bbox_snaps_origin():
    grid = AnalysisGrid.from_bbox(
        (396_937.0, 1_420_631.0, 429_618.0, 1_476_042.0), UTM44N, 100.0, snap=True
    )
    left, bottom, right, top = grid.bounds
    assert left % 100 == 0 and bottom % 100 == 0
    assert right % 100 == 0 and top % 100 == 0
    # Snapping must never shrink the requested area.
    assert left <= 396_937.0 and top >= 1_476_042.0


def test_grid_snapping_is_idempotent():
    """Slightly different float bounds must yield an identical grid.

    This is what makes cached artifacts safe to reuse across runs.
    """
    a = AnalysisGrid.from_bbox(
        (396_910.0, 1_420_630.0, 429_620.0, 1_476_040.0), UTM44N, 100.0
    )
    b = AnalysisGrid.from_bbox(
        (396_910.4, 1_420_630.7, 429_619.6, 1_476_039.2), UTM44N, 100.0
    )
    assert a == b


def test_grid_geometry_is_consistent():
    grid = AnalysisGrid.from_bbox((0, 0, 1000, 2000), UTM44N, 100.0)
    assert grid.shape == (20, 10)
    assert grid.n_cells == 200
    assert grid.cell_area_m2 == 10_000
    left, bottom, right, top = grid.bounds
    assert (right - left) == 1000 and (top - bottom) == 2000


def test_grid_rejects_geographic_crs():
    """A metric grid in degrees is the classic silent disaster."""
    with pytest.raises(CRSMismatchError):
        AnalysisGrid.from_bbox((79.7, 12.75, 80.35, 13.35), "EPSG:4326", 100.0)


def test_grid_rejects_nonsquare_cells():
    bad = AnalysisGrid(
        crs=UTM44N, transform=Affine(100, 0, 0, 0, -50, 1000), width=10, height=10
    )
    with pytest.raises(ValueError, match="non-square"):
        bad.validate()


def test_grid_from_reference_raster(tmp_path):
    arr = np.ones((555, 328), dtype="float32")
    transform = Affine(100.0, 0.0, 396_900.0, 0.0, -100.0, 1_476_100.0)
    p = _write_raster(tmp_path / "ref.tif", arr, transform)

    grid = AnalysisGrid.from_reference_raster(p)
    assert grid.shape == (555, 328)
    assert grid.resolution_x == 100.0
    assert grid.bounds[0] == 396_900.0


# ---------------------------------------------------------------------------
# Nodata inference -- the documented quirk of this dataset
# ---------------------------------------------------------------------------
def test_nodata_zero_nan_strategy():
    """GEE pads outside-footprint with exact 0.0; it must not survive as data."""
    arr = np.array([[0.0, 25.0], [30.0, 0.0]], dtype="float32")
    out = apply_nodata(arr, strategy="zero_nan")
    assert np.isnan(out[0, 0]) and np.isnan(out[1, 1])
    assert out[0, 1] == 25.0 and out[1, 0] == 30.0


def test_nodata_flag_strategy():
    arr = np.array([[-9999.0, 12.0]], dtype="float32")
    out = apply_nodata(arr, strategy="flag", flag=-9999)
    assert np.isnan(out[0, 0]) and out[0, 1] == 12.0


def test_nodata_range_strategy():
    arr = np.array([[5.0, 40.0, 200.0]], dtype="float32")
    out = apply_nodata(arr, strategy="range", valid_range=(10.0, 65.0))
    assert np.isnan(out[0, 0]) and np.isnan(out[0, 2])
    assert out[0, 1] == 40.0


def test_nodata_always_returns_float():
    """An int array cannot hold NaN; silently keeping int would reintroduce
    the sentinel problem this function exists to remove."""
    arr = np.array([[0, 5]], dtype="int16")
    out = apply_nodata(arr, strategy="zero_nan")
    assert out.dtype == np.float32
    assert np.isnan(out[0, 0])


def test_declared_src_nodata_is_honoured(tmp_path):
    arr = np.array([[-999.0, 20.0]], dtype="float32")
    transform = Affine(100, 0, 0, 0, -100, 100)
    p = _write_raster(tmp_path / "nd.tif", arr, transform, nodata=-999.0)
    out, meta = read_raster_band(p)
    assert meta["src_nodata"] == -999.0
    assert np.isnan(out[0, 0]) and out[0, 1] == 20.0


# ---------------------------------------------------------------------------
# Resampling semantics -- the correctness core of Phase 2
# ---------------------------------------------------------------------------
def test_density_resampling_conserves_total(tmp_path):
    """Population must survive regridding with its total intact.

    Averaging instead of summing would silently divide the population by the
    cell-area ratio, and every per-capita number downstream would be wrong.
    """
    fine = np.full((20, 20), 4.0, dtype="float32")  # 1600 people total
    transform = Affine(50.0, 0.0, 0.0, 0.0, -50.0, 1000.0)  # 50 m cells
    p = _write_raster(tmp_path / "pop.tif", fine, transform)

    grid = AnalysisGrid.from_bbox((0, 0, 1000, 1000), UTM44N, 100.0)
    out, _ = load_on_grid(p, grid, semantics="density")

    total_in = float(fine.sum())
    total_out = float(np.nansum(out))
    assert total_out == pytest.approx(
        total_in, rel=0.02
    ), f"sum-preserving resample lost population: {total_in} -> {total_out}"


def test_categorical_resampling_invents_no_classes(tmp_path):
    """Nearest must return only codes that existed in the source."""
    codes = np.random.choice([10, 50, 80], size=(40, 40)).astype("float32")
    transform = Affine(25.0, 0.0, 0.0, 0.0, -25.0, 1000.0)
    p = _write_raster(tmp_path / "lc.tif", codes, transform)

    grid = AnalysisGrid.from_bbox((0, 0, 1000, 1000), UTM44N, 100.0)
    out, _ = load_on_grid(p, grid, semantics="categorical")

    present = set(np.unique(out[np.isfinite(out)]).tolist())
    assert present.issubset({10.0, 50.0, 80.0}), f"invented classes: {present}"


def test_bilinear_would_invent_classes(tmp_path):
    """Demonstrates WHY categorical must not be bilinear.

    This is the failure the categorical rule prevents; asserting it here
    documents the hazard rather than leaving it as folklore in a comment.
    """
    codes = np.random.choice([10, 80], size=(40, 40)).astype("float32")
    transform = Affine(25.0, 0.0, 0.0, 0.0, -25.0, 1000.0)
    p = _write_raster(tmp_path / "lc2.tif", codes, transform)

    grid = AnalysisGrid.from_bbox((0, 0, 1000, 1000), UTM44N, 100.0)
    out, _ = load_on_grid(
        p, grid, semantics="categorical", resampling_override="bilinear"
    )

    present = set(np.unique(out[np.isfinite(out)]).tolist())
    invented = present - {10.0, 80.0}
    assert invented, "expected bilinear to fabricate intermediate class codes"


def test_continuous_resampling_preserves_mean(tmp_path):
    fine = np.random.uniform(30, 45, size=(40, 40)).astype("float32")
    transform = Affine(25.0, 0.0, 0.0, 0.0, -25.0, 1000.0)
    p = _write_raster(tmp_path / "lst.tif", fine, transform)

    grid = AnalysisGrid.from_bbox((0, 0, 1000, 1000), UTM44N, 100.0)
    out, _ = load_on_grid(p, grid, semantics="continuous")

    assert float(np.nanmean(out)) == pytest.approx(float(fine.mean()), abs=0.6)
    assert np.nanmin(out) >= fine.min() - 0.1
    assert np.nanmax(out) <= fine.max() + 0.1


def test_reprojection_from_geographic_lands_on_grid(tmp_path):
    """A 4326 source (like the GEE exports) must arrive on the metric grid."""
    arr = np.full((100, 100), 40.0, dtype="float32")
    transform = Affine(0.001, 0.0, 80.10, 0.0, -0.001, 13.10)
    p = _write_raster(tmp_path / "geo.tif", arr, transform, crs="EPSG:4326")

    grid = AnalysisGrid.from_bbox(
        (400_000, 1_440_000, 410_000, 1_450_000), UTM44N, 100.0
    )
    out, meta = load_on_grid(p, grid, semantics="continuous")

    assert meta["crs"] == "EPSG:4326"
    assert out.shape == grid.shape
    assert np.isfinite(out).any(), "reprojection produced no valid pixels"
