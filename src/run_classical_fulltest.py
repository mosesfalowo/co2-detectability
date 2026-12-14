"""Classical-detector n=150 robustness check (Phase 9).

The grid evaluates every detector on the 40-realization held-out test
block for like-for-like comparability with the CNN (src/detect.py,
N_SIGNAL docstring). The energy and matched detectors are training-free,
so nothing stops them being evaluated on all 150 signal realizations per
cell; this script does exactly that on the headline slice (30 Hz,
S = 0.8, all thicknesses and NRMS levels) and compares the resulting
P_D >= 0.9 thickness crossings against the 40-split values, answering
the natural referee question of whether the headline thresholds are an
artifact of the small test block.

The 40-split statistics recomputed here are asserted to reproduce
results/detection_grid.csv exactly (same seeded streams), so the
comparison is internally cross-validated.

Run: ``.venv/bin/python -m src.run_classical_fulltest``
Writes: results/classical_fulltest_30hz.csv (per-cell P_D pairs)
        results/classical_fulltest_summary.csv (threshold crossings)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.detect import (NRMS_TARGETS, SPLIT_TEST, THICKNESSES_M, NoiseScales,
                        build_signal_library, clean_template,
                        detection_probability, generate_cell_signal_diffs,
                        generate_null_stats, min_detectable, threshold_at_pfa)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

F_DOM_HZ: float = 30.0
S_CO2: float = 0.8
P_FA: float = 0.05


def main() -> None:
    lib = build_signal_library()
    scales = NoiseScales.load_or_calibrate(lib)
    grid = pd.read_csv(RESULTS_DIR / "detection_grid.csv")
    rows = []
    for nrms in NRMS_TARGETS:
        null_diffs, null_energy = generate_null_stats(lib, F_DOM_HZ, nrms,
                                                      scales)
        for h in THICKNESSES_M:
            sig = generate_cell_signal_diffs(lib, F_DOM_HZ, nrms, h, S_CO2,
                                             scales)
            template = clean_template(lib, F_DOM_HZ, h, S_CO2)
            tn = np.linalg.norm(template)
            stats = {
                "energy": (np.sqrt(np.mean(sig**2, axis=1)), null_energy),
                "matched": (sig @ template / tn, null_diffs @ template / tn),
            }
            for det, (sig_stat, null_stat) in stats.items():
                thr = threshold_at_pfa(null_stat, P_FA)
                pd40 = detection_probability(sig_stat[SPLIT_TEST], thr)
                pd150 = detection_probability(sig_stat, thr)
                ref = grid[(grid.detector == det)
                           & (grid.f_dom_hz == F_DOM_HZ)
                           & (grid.nrms_target == nrms)
                           & (grid.thickness_m == h)
                           & (grid.s_co2 == S_CO2)]["pd_pfa0.05"].iloc[0]
                assert pd40 == ref, (det, nrms, h, pd40, ref)
                rows.append({"detector": det, "f_dom_hz": F_DOM_HZ,
                             "nrms_target": nrms, "thickness_m": h,
                             "s_co2": S_CO2, "pd_test40": pd40,
                             "pd_all150": pd150})
        print(f"NRMS {nrms:.0f}% done")
    cells = pd.DataFrame(rows)
    cells.to_csv(RESULTS_DIR / "classical_fulltest_30hz.csv", index=False)

    summary = []
    for det in ("energy", "matched"):
        for nrms in NRMS_TARGETS:
            sub = cells[(cells.detector == det)
                        & (cells.nrms_target == nrms)]
            h40 = min_detectable(sub.thickness_m.to_numpy(),
                                 sub.pd_test40.to_numpy())
            h150 = min_detectable(sub.thickness_m.to_numpy(),
                                  sub.pd_all150.to_numpy())
            summary.append({"detector": det, "nrms_target": nrms,
                            "min_h_test40_m": h40, "min_h_all150_m": h150,
                            "delta_m": h150 - h40})
    out = pd.DataFrame(summary)
    out.to_csv(RESULTS_DIR / "classical_fulltest_summary.csv", index=False)
    print(out.to_string(index=False))
    print(f"max |delta|: {out.delta_m.abs().max():.3f} m")


if __name__ == "__main__":
    main()
