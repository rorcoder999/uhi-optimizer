"""Tiled Earth Engine export, for products that exceed the direct-download cap.

WHY THIS EXISTS
---------------
Earth Engine's `getPixels` download is capped at 48 MiB. Over this AOI that
is not a marginal constraint at fine resolution:

    30 m   2.0M px/band ->   8 MB/band    fits
    20 m   4.5M px/band ->  18 MB/band    fits, 2 bands
    10 m  18.1M px/band ->  72 MB/band    EXCEEDS the cap on a single band

Specific Objective 2 targets a 10 m product, so the cap has to be solved
rather than worked around by coarsening. The two options are an Export task to
Drive/GCS (asynchronous, needs polling and a second download step) or tiling
the region and mosaicking locally. Tiling is chosen because it is synchronous,
needs no cloud storage, and fails loudly per tile instead of silently
producing a partial asset.

CORRECTNESS NOTE
----------------
Tiles are cut in the TARGET CRS on exact multiples of the pixel size, so tile
edges fall on pixel boundaries and the mosaic has no seams or half-pixel
offsets. Cutting in degrees and reprojecting per tile would misalign them.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import rasterio
from rasterio.merge import merge

# Earth Engine's documented direct-download ceiling, in bytes.
GEE_DOWNLOAD_CAP = 50_331_648
# Aim well under it: the cap counts the encoded payload, which varies.
SAFETY_FRACTION = 0.55


def estimate_tiles(
    bounds_m: tuple[float, float, float, float],
    scale_m: float,
    n_bands: int,
    bytes_per_px: int = 4,
) -> int:
    """How many tiles are needed to keep each request under the cap."""
    minx, miny, maxx, maxy = bounds_m
    px = ((maxx - minx) / scale_m) * ((maxy - miny) / scale_m)
    total = px * n_bands * bytes_per_px
    budget = GEE_DOWNLOAD_CAP * SAFETY_FRACTION
    if total <= budget:
        return 1
    # Square-ish grid.
    return int(math.ceil(math.sqrt(total / budget)) ** 2)


def tile_bounds(
    bounds_m: tuple[float, float, float, float],
    n_tiles: int,
    scale_m: float,
) -> list[tuple[float, float, float, float]]:
    """Split bounds into a grid, snapped to whole pixels in the target CRS."""
    minx, miny, maxx, maxy = bounds_m
    side = int(math.ceil(math.sqrt(n_tiles)))

    xs = [minx + i * (maxx - minx) / side for i in range(side + 1)]
    ys = [miny + j * (maxy - miny) / side for j in range(side + 1)]
    # Snap interior edges onto the pixel grid so tiles abut exactly.
    xs = (
        [minx]
        + [minx + round((x - minx) / scale_m) * scale_m for x in xs[1:-1]]
        + [maxx]
    )
    ys = (
        [miny]
        + [miny + round((y - miny) / scale_m) * scale_m for y in ys[1:-1]]
        + [maxy]
    )

    out = []
    for i in range(side):
        for j in range(side):
            out.append((xs[i], ys[j], xs[i + 1], ys[j + 1]))
    return out


def export_tiled(
    ee: Any,
    image: Any,
    out_path: Path,
    bounds_m: tuple[float, float, float, float],
    src_crs: str,
    scale_m: float,
    n_bands: int,
    band_names: list[str] | None = None,
    overwrite: bool = False,
    max_retries: int = 4,
) -> bool:
    """Export an image by tiles and mosaic them into one GeoTIFF.

    Returns True on success. A failed tile aborts the whole export rather than
    writing a mosaic with a hole in it -- a raster that is silently missing a
    quadrant is worse than no raster.
    """
    import geemap

    if out_path.exists() and not overwrite:
        print(f"[skip]  {out_path.name} exists")
        return True
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = estimate_tiles(bounds_m, scale_m, n_bands)
    if n == 1:
        region = ee.Geometry.Rectangle(
            list(bounds_m), proj=src_crs, evenOdd=True, geodesic=False
        )
        print(f"[fetch] {out_path.name} (single request, {scale_m:.0f} m) ...")
        try:
            geemap.ee_export_image(
                image,
                filename=str(out_path),
                scale=scale_m,
                region=region,
                file_per_band=False,
                crs=src_crs,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL]  {out_path.name}: {exc}")
            return False
        return out_path.exists()

    tiles = tile_bounds(bounds_m, n, scale_m)
    print(f"[fetch] {out_path.name} ({scale_m:.0f} m, {len(tiles)} tiles) ...")

    tmpdir = Path(tempfile.mkdtemp(prefix="gee_tiles_"))
    parts: list[Path] = []
    try:
        for k, tb in enumerate(tiles, start=1):
            region = ee.Geometry.Rectangle(
                list(tb), proj=src_crs, evenOdd=True, geodesic=False
            )
            part = tmpdir / f"tile_{k:03d}.tif"

            # RETRY, because tile failures here are usually transient.
            # MEASURED: tile 2 of 16 failed with geemap's generic "An error
            # occurred while downloading", yet the identical request produced a
            # valid download URL moments later, and every tile is 18.1 MB --
            # well inside the cap. The failure was the service, not the
            # request. A 16-tile x 10-year job is 160 requests, so without
            # retries a transient blip aborts hours of work.
            ok = False
            for attempt in range(1, max_retries + 1):
                try:
                    geemap.ee_export_image(
                        image,
                        filename=str(part),
                        scale=scale_m,
                        region=region,
                        file_per_band=False,
                        crs=src_crs,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"          tile {k} attempt {attempt} raised: {str(exc)[:70]}"
                    )
                if part.exists() and part.stat().st_size > 0:
                    ok = True
                    break
                if attempt < max_retries:
                    delay = 2**attempt
                    print(
                        f"          tile {k}/{len(tiles)} attempt {attempt} failed, "
                        f"retrying in {delay}s"
                    )
                    time.sleep(delay)

            if not ok:
                print(
                    f"[FAIL]  tile {k}/{len(tiles)} failed after {max_retries} attempts"
                )
                return False
            parts.append(part)
            print(f"          tile {k}/{len(tiles)} ok")

        srcs = [rasterio.open(p) for p in parts]
        try:
            mosaic, transform = merge(srcs)
            profile = srcs[0].profile
            profile.update(
                height=mosaic.shape[1],
                width=mosaic.shape[2],
                transform=transform,
                count=mosaic.shape[0],
                compress="DEFLATE",
                tiled=True,
            )
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(mosaic)
                if band_names:
                    for i, nm in enumerate(band_names[: mosaic.shape[0]], start=1):
                        dst.set_band_description(i, nm)
        finally:
            for s in srcs:
                s.close()

        print(f"[ok]    {out_path.name}  ({mosaic.shape[2]} x {mosaic.shape[1]} px)")
        return True
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
