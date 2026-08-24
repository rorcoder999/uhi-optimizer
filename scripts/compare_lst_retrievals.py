"""Compare split-window against single-channel LST on LAND ONLY.

Earlier comparisons ran on the raw 30 m products over the whole AOI, which
includes the Bay of Bengal. That was the best available at the time but it is
not the comparison that matters: 23% of this AOI is water, sea surface is
thermally uniform, and including it both dilutes the urban signal and lets a
sea-surface emissivity assumption drive the result.

Now that both retrievals sit on the common 100 m analysis grid with the Phase 2
water mask available, the comparison can be restricted to the land domain --
the cells the model will actually be fitted on and the interventions actually
applied to.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import load_config  # noqa: E402


def read(path: Path, band: int = 1) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(band).astype("float64")


def main() -> None:
    cfg = load_config(startup_policy="warn")
    aligned = cfg.paths.resolved()["aligned"]
    years = list(range(cfg.region.time.year_min, cfg.region.time.year_max + 1))

    with rasterio.open(aligned / "masks.tif") as ds:
        land = ds.read(4).astype(bool)

    print("SPLIT-WINDOW vs SINGLE-CHANNEL on the 100 m grid, LAND ONLY")
    print("=" * 84)
    print(
        f"{'year':<7}{'n land':>10}{'SW mean':>10}{'SC mean':>10}{'SW-SC':>9}{'sd':>7}{'corr':>8}"
    )
    print("-" * 84)

    rows = []
    for year in years:
        sw_p = aligned / f"lst_sw_{year}.tif"
        sc_p = aligned / f"lst_sc_{year}.tif"
        if not (sw_p.exists() and sc_p.exists()):
            print(f"{year:<7}{'MISSING':>10}")
            continue

        sw, sc = read(sw_p), read(sc_p)
        m = land & np.isfinite(sw) & np.isfinite(sc)
        if m.sum() < 1000:
            print(f"{year:<7}{'TOO FEW':>10}")
            continue

        d = sw[m] - sc[m]
        corr = float(np.corrcoef(sw[m], sc[m])[0, 1])
        rows.append(
            {
                "year": year,
                "sw": sw[m].mean(),
                "sc": sc[m].mean(),
                "diff": d.mean(),
                "sd": d.std(),
                "corr": corr,
                "n": int(m.sum()),
            }
        )
        print(
            f"{year:<7}{int(m.sum()):>10,}{sw[m].mean():>10.2f}{sc[m].mean():>10.2f}"
            f"{d.mean():>+9.2f}{d.std():>7.2f}{corr:>8.4f}"
        )

    if len(rows) < 3:
        return
    df = pd.DataFrame(rows)
    print("-" * 84)
    print(
        f"mean SW-SC over land : {df['diff'].mean():+.2f} degC "
        f"(range {df['diff'].min():+.2f} to {df['diff'].max():+.2f})"
    )
    print(f"mean spatial corr    : {df['corr'].mean():.4f}")
    print(f"SW spread across yrs : sd {df['sw'].std():.2f} degC")
    print(f"SC spread across yrs : sd {df['sc'].std():.2f} degC")

    # A retrieval that is better conditioned should show LESS year-to-year
    # scatter in its AOI mean, because interannual weather varies far less than
    # retrieval error does.
    if df["sw"].std() < df["sc"].std():
        print(
            "\n  SW is more stable year-to-year than SC, consistent with a"
            "\n  better-conditioned retrieval rather than a noisier one."
        )
    else:
        print(
            "\n  SW is NOT more stable than SC year-to-year -- worth checking"
            "\n  before treating it as the improved product."
        )

    # Trend: does either retrieval show decade warming over land?
    print("\nDecadal trend over land (OLS on annual means):")
    for col, label in (("sw", "split-window"), ("sc", "single-channel")):
        slope, _ = np.polyfit(df["year"], df[col], 1)
        print(f"  {label:<16} {slope * 10:+.2f} degC / decade")
    print(
        "\n  NOTE: 10 annual points is far too few to call a climate trend,"
        "\n  and summer composites confound weather with warming. Reported as"
        "\n  a descriptive slope only, not as evidence of warming."
    )


if __name__ == "__main__":
    main()
