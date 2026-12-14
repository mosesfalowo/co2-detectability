"""Model the 2D transfer-subset sections (Phase 6, torch-free OpenMP run).

Models each representative (thickness, saturation) cell's monitor
section EXACTLY ONCE (the data-domain architecture) plus the shared
baseline, and stores the windowed sections used by the 2D detection
tier. Run BEFORE the Phase 6 transfer detection step:

    .venv/bin/python -m src.run_transfer_modeling
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.config import QUICK_RUN, configure_devito_openmp

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
# QUICK_RUN writes a separate npz so the full-study transfer sections
# (slow to remodel) are never overwritten by a smoke-test run.
OUT_NPZ = RESULTS_DIR / "sections2d" / (
    "transfer_sections_quick.npz" if QUICK_RUN else "transfer_sections.npz")

TRANSFER_CELLS: tuple[tuple[float, float], ...] = (
    ((2.0, 0.8), (10.0, 0.8), (10.0, 0.4)) if QUICK_RUN else
    ((1.0, 0.8), (2.0, 0.8), (3.0, 0.8), (5.0, 0.8), (10.0, 0.8),
     (15.0, 0.8), (25.0, 0.8), (10.0, 0.4))
)
# Includes cells straddling the 1D minimum-detectable thickness
# (2-4.5 m at S=0.8 for the energy detector at NRMS 40-60%): a transfer
# check on uniformly easy cells would be degenerate (first attempt gave
# AUC = 1.0 everywhere).
F_DOM_HZ = 30.0
SPACING_M = 2.5
T_MAX_S = 1.4
SRC_X_M = 2000.0
REC_X_M = np.arange(200.0, 3800.0 + 1e-9, 10.0)


def main() -> None:
    configure_devito_openmp()
    from src.earthmodels import build_plume_fields, reference_fluids
    from src.modeling2d import simulate_shot

    fluids = reference_fluids()
    out: dict = {"rec_x_m": REC_X_M, "f_dom_hz": np.array([F_DOM_HZ])}
    t0 = time.perf_counter()
    base_fields = build_plume_fields(SPACING_M, 0.0, 0.0, "reuss",
                                     fluids=fluids)
    res = simulate_shot(base_fields, F_DOM_HZ, T_MAX_S, SRC_X_M, REC_X_M)
    out["baseline"] = res.data
    out["t_s"] = res.t_s
    print(f"baseline: {time.perf_counter()-t0:.0f} s "
          f"(ppw_min={res.ppw_min:.2f}, CFL={res.cfl_ratio:.3f})", flush=True)
    for h, s in TRANSFER_CELLS:
        mon_fields = build_plume_fields(SPACING_M, h, s, "reuss",
                                        fluids=fluids)
        res = simulate_shot(mon_fields, F_DOM_HZ, T_MAX_S, SRC_X_M, REC_X_M)
        out[f"mon_{h:g}_{s:g}"] = res.data
        print(f"monitor h={h:g} S={s:g}: {time.perf_counter()-t0:.0f} s "
              f"(ppw_min={res.ppw_min:.2f})", flush=True)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, **out)
    print(f"wrote {OUT_NPZ}")


if __name__ == "__main__":
    main()
