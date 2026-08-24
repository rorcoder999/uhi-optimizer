"""CRS constants and assertion helpers.

WHAT THIS ENCODES
-----------------
The rule that geometry and rasters are never combined without proving they
share a coordinate reference system and, where relevant, a grid.

The distinction that matters physically:

* **Geographic CRS (EPSG:4326)** -- degrees. A degree of longitude at Chennai's
  latitude (~13 N) is about 108.4 km while a degree of latitude is about
  110.6 km, so degrees are ANISOTROPIC here. Any area, distance, buffer or
  kernel computed in degrees is wrong. 4326 is for I/O only: GeoJSON, the web
  map, and API arguments.

* **Projected CRS (EPSG:32644, UTM 44N)** -- metres. All morphometry
  (plan-area fraction, frontal area index), all buffers, all cost-per-square-
  metre arithmetic and the analysis grid itself live here.

The helpers below raise rather than warn. A CRS mismatch that is merely logged
becomes a silently misaligned raster stack, and misalignment is not visible in
summary statistics -- it only shows up as a model that mysteriously will not
fit.
"""

from __future__ import annotations

from typing import Any

# Canonical identifiers. Region files may override, but these are the defaults
# and the values every Chennai layer is expected to reconcile to.
GEOGRAPHIC_CRS = "EPSG:4326"
PROJECTED_CRS = "EPSG:32644"  # WGS84 / UTM zone 44N

# Web Mercator, used only for XYZ tile generation in Phase 9.
WEB_MERCATOR_CRS = "EPSG:3857"

# Tolerance for comparing affine transform coefficients, in the transform's
# own units. 1e-6 m is far below any meaningful positional accuracy while
# still catching genuine grid offsets.
TRANSFORM_TOLERANCE = 1e-6


class CRSMismatchError(ValueError):
    """Raised when two datasets do not share a CRS."""


class GridMismatchError(ValueError):
    """Raised when two rasters share a CRS but not a grid."""


def normalise_crs(crs: Any) -> str:
    """Reduce any CRS representation to a comparable ``AUTHORITY:CODE`` string.

    Accepts strings, pyproj/rasterio CRS objects, EPSG integers. Falls back to
    WKT comparison when no authority code is available.
    """
    if crs is None:
        raise ValueError("CRS is None -- a dataset without a CRS cannot be used")
    if isinstance(crs, int):
        return f"EPSG:{crs}"

    try:
        from pyproj import CRS as PyprojCRS

        parsed = PyprojCRS.from_user_input(crs)
        epsg = parsed.to_epsg()
        if epsg is not None:
            return f"EPSG:{epsg}"
        return parsed.to_wkt()
    except ImportError:
        return str(crs)


def assert_same_crs(a: Any, b: Any, *, label_a: str = "a", label_b: str = "b") -> str:
    """Assert two CRS values match. Returns the normalised CRS."""
    na, nb = normalise_crs(a), normalise_crs(b)
    if na != nb:
        raise CRSMismatchError(
            f"CRS mismatch: {label_a}={na} but {label_b}={nb}. "
            f"Reproject one before combining them -- do not assume they align."
        )
    return na


def assert_projected(crs: Any, *, operation: str) -> str:
    """Assert a CRS is metric before a metric operation.

    Guards the specific mistake of buffering or measuring area in degrees,
    which silently produces numbers that look plausible and are wrong by a
    factor of roughly 10^10 for areas.
    """
    normalised = normalise_crs(crs)
    if normalised == GEOGRAPHIC_CRS:
        raise CRSMismatchError(
            f"operation '{operation}' requires a projected CRS but got {normalised} "
            f"(degrees). Reproject to {PROJECTED_CRS} first: at 13 N a degree of "
            f"longitude is ~108.4 km and a degree of latitude ~110.6 km, so metric "
            f"results computed in degrees are not merely imprecise, they are wrong."
        )
    return normalised


def assert_same_grid(
    transform_a: Any,
    transform_b: Any,
    shape_a: tuple[int, int],
    shape_b: tuple[int, int],
    *,
    label_a: str = "a",
    label_b: str = "b",
    tolerance: float = TRANSFORM_TOLERANCE,
) -> None:
    """Assert two rasters share an affine transform and shape."""
    if shape_a != shape_b:
        raise GridMismatchError(
            f"shape mismatch: {label_a}={shape_a} but {label_b}={shape_b}"
        )
    coeffs_a = tuple(transform_a)[:6]
    coeffs_b = tuple(transform_b)[:6]
    deltas = [abs(x - y) for x, y in zip(coeffs_a, coeffs_b, strict=True)]
    if any(d > tolerance for d in deltas):
        raise GridMismatchError(
            f"transform mismatch between {label_a} and {label_b}\n"
            f"  {label_a}: {coeffs_a}\n  {label_b}: {coeffs_b}\n"
            f"  max delta: {max(deltas):.3e} (tolerance {tolerance:.1e})"
        )


def describe_crs(crs: Any) -> dict[str, Any]:
    """Human-readable CRS summary for QA reports and API responses."""
    try:
        from pyproj import CRS as PyprojCRS

        parsed = PyprojCRS.from_user_input(crs)
        return {
            "id": normalise_crs(crs),
            "name": parsed.name,
            "is_projected": parsed.is_projected,
            "is_geographic": parsed.is_geographic,
            "units": parsed.axis_info[0].unit_name if parsed.axis_info else None,
        }
    except Exception:
        return {
            "id": str(crs),
            "name": None,
            "is_projected": None,
            "is_geographic": None,
            "units": None,
        }
