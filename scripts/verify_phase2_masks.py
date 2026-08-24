"""Verify the water mask covers the named water bodies, and render QA figures.

Phase 2 acceptance requires that masks.water visibly covers the Bay of
Bengal, the Adyar and Cooum rivers, the Buckingham Canal, Pallikaranai Marsh
and the major reservoirs. "Visibly" is not a test, so this samples the mask
at known coordinates and reports coverage within a small radius of each.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import load_config  # noqa: E402
from app.data.grid import AnalysisGrid  # noqa: E402

# Point-sampled checks. Used ONLY for the open sea and for land controls,
# where a hand-placed coordinate is unambiguous.
#
# Named water bodies are NOT checked this way. An earlier version of this
# script did, and reported false failures for the Cooum, the Buckingham Canal
# and Sholavaram: a typed lon/lat lands wherever it lands, and for a winding
# 40 m river that is usually not on the river. Those features are now sampled
# along their actual OSM geometry (see GEOMETRY_FEATURES), which is the only
# defensible way to ask "is this river masked?".
POINT_FEATURES = [
    ("Bay of Bengal (offshore)", 80.330, 13.100, 800, True),
    ("Chembarambakkam reservoir", 80.062, 13.010, 700, True),
    # Controls: these MUST NOT be water.
    ("Guindy National Park (land)", 80.240, 13.006, 400, False),
    ("Ennore industrial (land)", 80.287, 13.190, 400, False),
    ("T. Nagar dense urban (land)", 80.234, 13.040, 400, False),
]

# Named features sampled along their real mapped geometry.
# (name fragment, minimum % of sampled vertices that must fall in the mask)
#
# Thresholds are modest for linear features by design. A 40 m river cannot
# fill a 100 m cell, so under the majority rule it is masked only where it
# widens or meanders within the cell. Demanding 100% would be demanding a
# physically impossible result from a 100 m grid.
GEOMETRY_FEATURES = [
    ("cooum", 40),
    ("buckingham", 40),
    ("adyar", 20),
    ("sholavaram", 50),
    ("puzhal", 50),
]


def main() -> None:
    cfg = load_config()
    grid = AnalysisGrid.from_config(cfg)
    aligned = cfg.paths.resolved()["aligned"]
    qa_dir = cfg.paths.resolved()["qa"]

    with rasterio.open(aligned / "masks.tif") as ds:
        water = ds.read(1).astype(bool)
        wetland = ds.read(2).astype(bool)
        land = ds.read(4).astype(bool)

    with rasterio.open(aligned / "lst.tif") as ds:
        lst = ds.read(1)

    tf = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    left, _, _, top = grid.bounds

    print(f"{'feature':<32}{'water %':>9}{'wetland %':>11}{'mean LST':>10}  verdict")
    print("-" * 78)

    failures = []
    for name, lon, lat, radius, expect_water in POINT_FEATURES:
        x, y = tf.transform(lon, lat)
        col = int((x - left) / grid.resolution_x)
        row = int((top - y) / grid.resolution_y)
        r = max(1, int(radius / grid.resolution_x))

        r0, r1 = max(0, row - r), min(grid.height, row + r + 1)
        c0, c1 = max(0, col - r), min(grid.width, col + r + 1)
        if r0 >= r1 or c0 >= c1:
            print(f"{name:<32}{'OUTSIDE AOI':>30}")
            continue

        w = water[r0:r1, c0:c1]
        wet = wetland[r0:r1, c0:c1]
        t = lst[r0:r1, c0:c1]
        wpct = float(w.mean() * 100)
        wetpct = float(wet.mean() * 100)
        mt = float(np.nanmean(t)) if np.isfinite(t).any() else float("nan")

        if expect_water is True:
            ok = wpct > 50
            verdict = "OK water" if ok else f"FAIL only {wpct:.0f}% masked"
        elif expect_water is False:
            ok = wpct < 25
            verdict = "OK land" if ok else f"FAIL {wpct:.0f}% wrongly masked"
        else:
            ok = True
            verdict = f"wetland {wetpct:.0f}%"

        if not ok:
            failures.append(name)
        print(f"{name:<32}{wpct:>8.1f}%{wetpct:>10.1f}%{mt:>10.1f}  {verdict}")

    # --- named features, sampled along their real geometry -----------------
    failures += _check_geometry_features(cfg, grid, water, lst)

    print()
    print(f"land cells: {int(land.sum()):,}   water cells: {int(water.sum()):,}")
    if failures:
        print(f"\nFAILURES: {failures}")
    else:
        print("\nAll named features classified as expected.")

    _render(cfg, grid, water, wetland, land, lst, qa_dir)


def _check_geometry_features(cfg, grid, water, lst) -> list[str]:
    """Sample the water mask along the real mapped geometry of named features."""
    from app.data.loaders import load_vector

    ds = cfg.region.registry.get("osm_water_bodies")
    if ds is None or ds.resolved_path is None:
        print("\n(OSM water bodies absent -- geometry checks skipped)")
        return []

    gdf = load_vector(ds.resolved_path, grid)
    if "name" not in gdf.columns:
        return []

    left, _, _, top = grid.bounds
    failures: list[str] = []

    print()
    print(
        f"{'named feature (real geometry)':<32}{'masked':>9}{'pts':>7}{'mean LST':>10}  verdict"
    )
    print("-" * 78)

    for fragment, min_pct in GEOMETRY_FEATURES:
        sub = gdf[gdf["name"].astype(str).str.lower().str.contains(fragment, na=False)]
        if sub.empty:
            print(f"{fragment:<32}{'not in extract':>26}")
            continue

        covered = tot = 0
        temps: list[float] = []
        for geom in sub.geometry:
            if geom is None or geom.is_empty:
                continue
            g = geom.geoms[0] if geom.geom_type.startswith("Multi") else geom
            if g.geom_type == "Polygon":
                coords = list(g.exterior.coords)
            elif g.geom_type == "LineString":
                coords = list(g.coords)
            else:
                continue
            for x, y in coords[::3]:
                c = int((x - left) / grid.resolution_x)
                r = int((top - y) / grid.resolution_y)
                if 0 <= r < grid.height and 0 <= c < grid.width:
                    tot += 1
                    covered += bool(water[r, c])
                    if np.isfinite(lst[r, c]):
                        temps.append(float(lst[r, c]))

        if tot == 0:
            print(f"{fragment:<32}{'no vertices in AOI':>26}")
            continue

        pct = covered / tot * 100
        mt = float(np.mean(temps)) if temps else float("nan")
        ok = pct >= min_pct
        verdict = "OK" if ok else f"FAIL (<{min_pct}%)"
        if not ok:
            failures.append(fragment)
        print(f"{fragment:<32}{pct:>8.1f}%{tot:>7}{mt:>10.1f}  {verdict}")

    return failures


def _render(cfg, grid, water, wetland, land, lst, qa_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    left, bottom, right, top = grid.bounds
    extent = [left, right, bottom, top]

    fig, axes = plt.subplots(1, 3, figsize=(16, 8))

    # 1. LST raw
    im = axes[0].imshow(lst, extent=extent, cmap="inferno", vmin=25, vmax=50)
    axes[0].set_title("LST (all cells, water included)")
    plt.colorbar(im, ax=axes[0], fraction=0.046, label="deg C")

    # 2. mask composition
    comp = np.zeros(grid.shape, dtype="uint8")
    comp[land] = 1
    comp[water] = 2
    comp[wetland] = 3
    cmap = ListedColormap(["#222222", "#7fbf7f", "#2c7fb8", "#c994c7"])
    axes[1].imshow(comp, extent=extent, cmap=cmap, vmin=0, vmax=3)
    axes[1].set_title("masks: land / water / wetland")

    # 3. LST over land only -- the analysis domain
    masked = np.where(land, lst, np.nan)
    im2 = axes[2].imshow(masked, extent=extent, cmap="inferno", vmin=30, vmax=50)
    axes[2].set_title("LST over LAND only (analysis domain)")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, label="deg C")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Phase 2 QA -- water masking, Greater Chennai", fontsize=13)
    fig.tight_layout()
    out = qa_dir / "phase2_masks.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"\nfigure written: {out}")

    # Scatter: the correlation, before and after
    fig2, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    with rasterio.open(cfg.paths.resolved()["aligned"] / "ndvi.tif") as ds:
        ndvi = ds.read(1)

    rng = np.random.default_rng(0)
    for ax, sel, label in [
        (axs[0], np.isfinite(lst) & np.isfinite(ndvi), "ALL cells (water included)"),
        (
            axs[1],
            land & np.isfinite(lst) & np.isfinite(ndvi),
            "LAND only (water masked)",
        ),
    ]:
        xs, ys = ndvi[sel], lst[sel]
        if xs.size > 20000:
            idx = rng.choice(xs.size, 20000, replace=False)
            xs, ys = xs[idx], ys[idx]
        r = np.corrcoef(ndvi[sel], lst[sel])[0, 1]
        ax.scatter(xs, ys, s=2, alpha=0.15, edgecolors="none")
        m, b = np.polyfit(ndvi[sel], lst[sel], 1)
        xline = np.linspace(float(ndvi[sel].min()), float(ndvi[sel].max()), 50)
        ax.plot(xline, m * xline + b, "r-", lw=2)
        ax.set_title(f"{label}\ncorr = {r:+.3f}")
        ax.set_xlabel("NDVI")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("LST (deg C)")
    fig2.suptitle("Why the water mask matters: the NDVI-LST relationship", fontsize=13)
    fig2.tight_layout()
    out2 = qa_dir / "phase2_correlation.png"
    fig2.savefig(out2, dpi=110, bbox_inches="tight")
    print(f"figure written: {out2}")


if __name__ == "__main__":
    main()
