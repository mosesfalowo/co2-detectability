"""Phase 6 grid writer: runs the energy/matched/mismatched Monte Carlo
grid and writes results/detection_grid.csv (the committed regeneration
path for the headline grid).

Run: .venv/bin/python -m src.run_phase6_grid
"""

from __future__ import annotations

from src.detect import RESULTS_DIR, NoiseScales, build_signal_library, run_grid


def main() -> None:
    lib = build_signal_library(path=RESULTS_DIR / "signals1d" / "signal_library.npz")
    scales = NoiseScales.load_or_calibrate(lib)
    grid = run_grid(lib, scales)
    grid.to_csv(RESULTS_DIR / "detection_grid.csv", index=False)
    print(f"wrote detection_grid.csv ({len(grid)} rows)")


if __name__ == "__main__":
    main()
