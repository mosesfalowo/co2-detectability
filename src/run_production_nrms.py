"""Achieved NRMS of the PRODUCTION null ensembles (Phase 9 check).

The Phase 6 master scales were calibrated on a 100-realization
calibration stream (`results/noise_calibration_phase6.csv`); the
detection thresholds, however, rest on the 1,200-realization seeded
production null ensembles (``cell_rng('null', f, NRMS)``), whose
achieved NRMS differs (same physics, different stream and ensemble
size). This script records the production ensembles' achieved NRMS -
median and 10-90% percentiles per (frequency, nominal target) over all
1,200 realizations, measured on the same deep calibration window as
Phase 5/6 - so the manuscript can state the actual operating repeatability
behind every nominal NRMS label.

Run: ``.venv/bin/python -m src.run_production_nrms``
Writes: results/achieved_nrms_production.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.detect import (FREQUENCIES_HZ, N_NULL, NRMS_TARGETS, NoiseScales,
                        build_signal_library, cell_rng, noise_reference_rms)
from src.earthmodels import build_wedge, reference_fluids
from src.modeling1d import DT_S, time_axis
from src.noise import make_survey_pair, nrms_percent

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    lib = build_signal_library()
    scales = NoiseScales.load_or_calibrate(lib)
    bw = build_wedge(0.0, 0.0, fluids=reference_fluids())
    t = time_axis()
    win = (t >= bw.t_deep_s - 0.1) & (t <= bw.t_deep_s + 0.1)
    rows = []
    for f_dom in FREQUENCIES_HZ:
        base = lib[f"base_{int(f_dom)}"]
        ref = noise_reference_rms(lib, f_dom)
        for nrms in NRMS_TARGETS:
            params = scales.params(f_dom, nrms)
            rng = cell_rng("null", f_dom, nrms)
            vals = np.empty(N_NULL)
            for i in range(N_NULL):
                a, b = make_survey_pair(base, base, DT_S, f_dom, params,
                                        rng, signal_rms_ref=ref)
                vals[i] = nrms_percent(a[win], b[win])
            rows.append({
                "f_dom_hz": f_dom,
                "nominal_nrms_percent": nrms,
                "n_realizations": N_NULL,
                "achieved_median": float(np.median(vals)),
                "achieved_p10": float(np.percentile(vals, 10)),
                "achieved_p90": float(np.percentile(vals, 90)),
            })
            print(f"{f_dom:4.0f} Hz  nominal {nrms:4.0f}%  "
                  f"median {rows[-1]['achieved_median']:6.2f}%  "
                  f"[{rows[-1]['achieved_p10']:.1f}, "
                  f"{rows[-1]['achieved_p90']:.1f}]")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "achieved_nrms_production.csv", index=False)
    print(f"wrote {RESULTS_DIR / 'achieved_nrms_production.csv'}")


if __name__ == "__main__":
    main()
