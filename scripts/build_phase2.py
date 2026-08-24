"""Build the Phase 2 aligned stack, masks and QA report from the real data.

Run from the repo root with the project venv active:
    .venv\\Scripts\\python.exe scripts\\build_phase2.py
    .venv\\Scripts\\python.exe scripts\\build_phase2.py --no-write   # dry run
    .venv\\Scripts\\python.exe scripts\\build_phase2.py --no-yearly  # skip series

Outputs land in artifacts/aligned/ (COGs) and artifacts/qa/phase2_qa.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import load_config  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.data.grid import AnalysisGrid  # noqa: E402
from app.services.alignment import (
    build_aligned_stack,
    print_phase2_summary,
)  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-write", action="store_true", help="Compute but do not write COGs"
    )
    parser.add_argument(
        "--no-yearly", action="store_true", help="Skip the yearly series"
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    cfg = load_config()
    setup_logging(
        level=args.log_level,
        log_file=cfg.paths.resolved()["logs"] / "phase2.log",
        rich_console=True,
        force=True,
    )

    grid = AnalysisGrid.from_config(cfg)
    print(f"\nAnalysis grid: {grid}")
    d = grid.describe()
    print(f"  cells      : {d['n_cells']:,}  ({d['width']} x {d['height']})")
    print(f"  extent     : {d['extent_km'][0]} x {d['extent_km'][1]} km")
    print(f"  cell area  : {d['cell_area_m2']:,.0f} m2\n")

    result = build_aligned_stack(
        cfg, grid=grid, write=not args.no_write, include_yearly=not args.no_yearly
    )
    print_phase2_summary(result)

    corr = result["report"]["correlation_check"]
    if corr and not (corr["ndvi_lst_masked"] < 0):
        print("\nFAILED: masked corr(NDVI, LST) is not negative.")
        sys.exit(1)


if __name__ == "__main__":
    main()
