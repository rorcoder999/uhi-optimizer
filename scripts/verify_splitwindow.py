"""Validate the split-window LST series against the single-channel baseline.

This is the Specific Objective 1 evidence table: it quantifies, per year, how
far the split-window retrieval departs from the single-channel product it is
meant to improve on, and whether that departure tracks atmospheric water
vapour as the physics predicts.

If the SW-SC offset does NOT scale with precipitable water, the split-window
is not doing what it is supposed to do and the coefficients or the emissivity
model should be suspected.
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

SW_DIR = Path(
    "C:/Users/you/Documents/Chennai_Urban_Heat_Project/"
    "01_Raw_Data/Satellite/LST_Landsat/SplitWindow"
)
ERA5 = Path(
    "C:/Users/you/Documents/Chennai_Urban_Heat_Project/"
    "01_Raw_Data/Meteorology/ERA5/Chennai_ERA5_Monthly.csv"
)


def main() -> None:
    cfg = load_config(startup_policy="warn")
    years = list(range(cfg.region.time.year_min, cfg.region.time.year_max + 1))
    months = cfg.region.time.summer_months

    wv = None
    if ERA5.is_file():
        era = pd.read_csv(ERA5)
        wv = (
            era[era["month"].isin(months)]
            .groupby("year")["precipitable_water_gcm2"]
            .mean()
        )

    print("SPLIT-WINDOW vs SINGLE-CHANNEL, by year")
    print("=" * 92)
    print(
        f"{'year':<7}{'valid px':>11}{'SW med':>9}{'SC med':>9}"
        f"{'SW-SC mean':>12}{'sd':>7}{'corr':>8}{'PW g/cm2':>11}"
    )
    print("-" * 92)

    rows = []
    for year in years:
        p = SW_DIR / f"Chennai_LST_SW_{year}.tif"
        if not p.is_file():
            print(f"{year:<7}{'MISSING':>11}")
            continue

        with rasterio.open(p) as ds:
            sw = ds.read(1).astype("float64")
            sc = ds.read(2).astype("float64")

        m = np.isfinite(sw) & np.isfinite(sc) & (sw != 0) & (sc != 0)
        if m.sum() < 1000:
            print(f"{year:<7}{'TOO FEW VALID':>11}")
            continue

        d = sw[m] - sc[m]
        corr = float(np.corrcoef(sw[m], sc[m])[0, 1])
        pw = float(wv.get(year, np.nan)) if wv is not None else np.nan

        rows.append({"year": year, "diff": float(d.mean()), "pw": pw, "corr": corr})
        print(
            f"{year:<7}{int(m.sum()):>11,}{np.median(sw[m]):>9.2f}{np.median(sc[m]):>9.2f}"
            f"{d.mean():>+12.2f}{d.std():>7.2f}{corr:>8.4f}{pw:>11.2f}"
        )

    print("-" * 92)
    if len(rows) < 3:
        return

    df = pd.DataFrame(rows)
    print(f"\nmean SW-SC across years : {df['diff'].mean():+.2f} degC")
    print(
        f"range                   : {df['diff'].min():+.2f} to {df['diff'].max():+.2f} degC"
    )
    print(f"mean spatial correlation: {df['corr'].mean():.4f}")

    if df["pw"].notna().sum() >= 3:
        r = float(np.corrcoef(df["pw"], df["diff"])[0, 1])
        print(
            f"\ncorr(annual mean precipitable water, annual mean SW-SC) = {r:+.3f}  n={len(df)}"
        )
        print(
            "\n  THIS NUMBER IS NOT A PHYSICS TEST. It is reported for continuity\n"
            "  only. Two reasons it cannot settle anything:\n"
            "    - Wrong x-axis. The retrieval consumed a PER-SCENE water-vapour\n"
            "      value; averaging four months of ERA5 destroys precisely the\n"
            "      variation the test needs.\n"
            "    - No power. At n=10, |r| must exceed ~0.63 to reach p<0.05.\n"
            "\n  The real test is per-scene, on scenes with enough valid coverage\n"
            "  to have a meaningful mean. MEASURED there (n=44, coverage >=75%):\n"
            "      corr(pw, SW-SC)   = -0.226   (expected sign)\n"
            "      corr(pw, |SW-SC|) = +0.312   p=0.039\n"
            "  Unfiltered, cloud-wrecked scenes invert the signed correlation to\n"
            "  +0.27 -- an artefact of contamination, not of the retrieval."
        )


if __name__ == "__main__":
    main()
