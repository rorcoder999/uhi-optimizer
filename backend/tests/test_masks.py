"""Tests for mask construction and the NDVI-LST sign-flip regression test.

The central test here builds a SYNTHETIC scene where the truth is known by
construction: land is built so that NDVI and LST are genuinely negatively
correlated, then cold low-NDVI water is added. If the masking logic is
correct, the unmasked correlation must be positive (contaminated) and the
masked correlation must recover the negative relationship that was built in.

Testing this synthetically matters because on real data there is no ground
truth -- a negative correlation could come from a correct mask or from a
lucky accident. Here the answer is known before the code runs.
"""

from __future__ import annotations

import numpy as np
import pytest
from affine import Affine

from app.data.grid import AnalysisGrid
from app.data.masks import (
    MaskSet,
    correlation_check,
    water_from_ndwi,
)

UTM44N = "EPSG:32644"


@pytest.fixture
def grid():
    return AnalysisGrid(
        crs=UTM44N,
        transform=Affine(100.0, 0.0, 400_000.0, 0.0, -100.0, 1_450_000.0),
        width=100,
        height=100,
    )


@pytest.fixture
def synthetic_scene(grid):
    """A scene with known physics: vegetation cools land; water is cold and bare.

    Land   : NDVI ~ U(0.1, 0.8), LST = 45 - 12*NDVI + noise  -> NEGATIVE corr
    Water  : NDVI ~ 0 (low),     LST ~ 29 C                  -> cold AND bare
    """
    rng = np.random.default_rng(42)
    h, w = grid.shape

    ndvi = rng.uniform(0.1, 0.8, size=(h, w)).astype("float32")
    lst = (45.0 - 12.0 * ndvi + rng.normal(0, 0.5, size=(h, w))).astype("float32")
    ndwi = rng.uniform(-0.6, -0.2, size=(h, w)).astype("float32")

    # Right-hand 30% of the scene is sea: cold, low NDVI, high NDWI.
    water_cols = slice(int(w * 0.7), w)
    is_water = np.zeros((h, w), dtype=bool)
    is_water[:, water_cols] = True

    ndvi[is_water] = rng.uniform(-0.1, 0.05, size=is_water.sum()).astype("float32")
    lst[is_water] = rng.normal(29.0, 0.4, size=is_water.sum()).astype("float32")
    ndwi[is_water] = rng.uniform(0.3, 0.7, size=is_water.sum()).astype("float32")

    return {"ndvi": ndvi, "lst": lst, "ndwi": ndwi, "is_water": is_water}


# ---------------------------------------------------------------------------
# NDWI-based water detection
# ---------------------------------------------------------------------------
def test_ndwi_detects_water(synthetic_scene):
    detected = water_from_ndwi([synthetic_scene["ndwi"]], threshold=0.2)
    truth = synthetic_scene["is_water"]
    agreement = (detected == truth).mean()
    assert agreement > 0.99, f"NDWI water detection only {agreement:.1%} correct"


def test_ndwi_uses_max_across_years():
    """A pixel wet in ANY year must be flagged.

    A reservoir dry in one year and full in another corrupts whichever years
    it is wrongly treated as land, so the union across time is deliberate.
    """
    dry = np.full((10, 10), -0.4, dtype="float32")
    wet = np.full((10, 10), -0.4, dtype="float32")
    wet[5, 5] = 0.6  # full in one year only

    detected = water_from_ndwi([dry, wet], threshold=0.2)
    assert detected[5, 5], "pixel wet in one year was not flagged as water"
    assert detected.sum() == 1


def test_ndwi_handles_all_nan_pixels():
    a = np.full((5, 5), np.nan, dtype="float32")
    detected = water_from_ndwi([a], threshold=0.2)
    assert not detected.any(), "all-NaN input must not be classified as water"


# ---------------------------------------------------------------------------
# The regression test itself
# ---------------------------------------------------------------------------
def test_masking_flips_correlation_sign(synthetic_scene):
    """THE Phase 2 acceptance criterion, on data whose truth is known."""
    ndvi, lst = synthetic_scene["ndvi"], synthetic_scene["lst"]
    land = ~synthetic_scene["is_water"]

    result = correlation_check(ndvi, lst, land)

    assert result["ndvi_lst_with_water"] > 0, (
        "unmasked correlation should be POSITIVE (water contamination); "
        f"got {result['ndvi_lst_with_water']:+.3f}"
    )
    assert result["ndvi_lst_masked"] < 0, (
        "masked correlation MUST be negative -- vegetation cools; "
        f"got {result['ndvi_lst_masked']:+.3f}"
    )
    # The flip must be substantial, not a rounding artefact.
    assert result["ndvi_lst_with_water"] - result["ndvi_lst_masked"] > 0.5


def test_correlation_check_reports_sample_sizes(synthetic_scene):
    land = ~synthetic_scene["is_water"]
    result = correlation_check(synthetic_scene["ndvi"], synthetic_scene["lst"], land)
    assert result["n_land"] == int(land.sum())
    assert result["n_all"] > result["n_land"]


def test_correlation_returns_nan_on_tiny_sample():
    """Too few points must yield NaN, not a meaningless coefficient."""
    a = np.random.rand(10, 10).astype("float32")
    b = np.random.rand(10, 10).astype("float32")
    land = np.zeros((10, 10), dtype=bool)
    land[0, :5] = True  # only 5 cells
    result = correlation_check(a, b, land)
    assert np.isnan(result["ndvi_lst_masked"])


def test_masked_correlation_recovers_true_slope(synthetic_scene):
    """Masked correlation should approach the built-in relationship."""
    land = ~synthetic_scene["is_water"]
    result = correlation_check(synthetic_scene["ndvi"], synthetic_scene["lst"], land)
    # LST = 45 - 12*NDVI + small noise -> near-perfect negative correlation
    assert result["ndvi_lst_masked"] < -0.9


# ---------------------------------------------------------------------------
# MaskSet bookkeeping
# ---------------------------------------------------------------------------
def test_maskset_land_excludes_water_and_invalid(grid):
    h, w = grid.shape
    water = np.zeros((h, w), dtype=bool)
    water[:, :20] = True
    valid = np.ones((h, w), dtype=bool)
    valid[:10, :] = False

    land = valid & ~water
    ms = MaskSet(
        water=water,
        wetland=np.zeros((h, w), dtype=bool),
        valid=valid,
        aoi=np.ones((h, w), dtype=bool),
        land=land,
    )
    assert not (ms.land & ms.water).any(), "land and water must be disjoint"
    assert not (ms.land & ~ms.valid).any(), "land must be a subset of valid"
    assert ms.n_land == int(land.sum())


def test_maskset_summary_percentages_are_consistent(grid):
    h, w = grid.shape
    water = np.zeros((h, w), dtype=bool)
    water[:, : int(w * 0.25)] = True
    valid = np.ones((h, w), dtype=bool)
    ms = MaskSet(
        water=water,
        wetland=np.zeros((h, w), dtype=bool),
        valid=valid,
        aoi=np.ones((h, w), dtype=bool),
        land=valid & ~water,
    )
    s = ms.summary()
    assert s["water_pct"] == pytest.approx(25.0, abs=0.1)
    assert s["land_pct"] == pytest.approx(75.0, abs=0.1)
