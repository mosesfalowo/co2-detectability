"""Phase 6 two-tier transfer check: do 1D-derived thresholds transfer to 2D?

For each representative (thickness, saturation) cell modeled in 2D
(src.run_transfer_modeling, model-once), runs the SAME data-domain
Monte Carlo (energy detector; 100 signal + 1200 null realizations per
cell at NRMS 20/40/60%) on the 2D difference sections and compares the
per-cell AUC and P_D at P_FA = 0.05 against the corresponding 1D grid
cells. Writes results/transfer_1d2d.csv.

Comparison caveats: the 2D tier pools ~120
traces per realization (section-pooled effective NRMS is ~1.2x the
per-trace-pair calibration) and contains interbed
multiples/transmission effects the 1D tier omits,
so exact equality is not expected; the test is whether cell ORDERING
and threshold-level conclusions agree.

Run: .venv/bin/python -m src.run_transfer_detection
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.detect import (
    RESULTS_DIR,
    NoiseScales,
    auc_mannwhitney,
    build_signal_library,
    detection_probability,
    threshold_at_pfa,
)
from src.modeling1d import DT_S
from src.noise import make_survey_pair, rms

from src.config import QUICK_RUN

TRANSFER_NPZ = RESULTS_DIR / "sections2d" / (
    "transfer_sections_quick.npz" if QUICK_RUN else "transfer_sections.npz")
NRMS_LEVELS = (20.0, 40.0, 60.0)
F_DOM = 30.0
N_SIG_2D = 30 if QUICK_RUN else 100   # QUICK_RUN: notebook smoke test
N_NULL_2D = 240 if QUICK_RUN else 1200


def main() -> None:
    z = np.load(TRANSFER_NPZ)
    t = z["t_s"]
    rx = z["rec_x_m"]
    base = z["baseline"]
    cells = [k.removeprefix("mon_").split("_") for k in z.files
             if k.startswith("mon_")]
    cells = [(float(h), float(s)) for h, s in cells]

    # 2D windows: reservoir interval x plume-footprint traces; NRMS
    # reference from the deep window on null traces (like-for-like with
    # the calibration; see F7).
    t_det = (t >= 0.808 - 1.2 / F_DOM + 1.0 / F_DOM) & (
        t <= 0.808 + 0.075 + 1.2 / F_DOM + 1.0 / F_DOM
    )  # detection window shifted by the source delay t0 = 1/f0
    x_det = np.abs(rx - 2000.0) <= 600.0
    t_ref = (t >= 1.05 + 1.0 / F_DOM) & (t <= 1.25 + 1.0 / F_DOM)
    x_ref = ((rx >= 1200.0) & (rx <= 1450.0)) | (
        (rx >= 2550.0) & (rx <= 2800.0)
    )
    # Fixed 2D background geology, same construct and level as the 1D
    # chain (BACKGROUND_REL x deep-window reference, src.detect): without
    # it, non-repeatability is inert in the (reflectivity-free) 2D
    # detection window and the 2D tier is artificially easy (first
    # attempt: AUC = 1.0 for every cell incl. 1 m at NRMS 60).
    # Per-trace independent backgrounds; the
    # per-trace shift draws make residuals trace-independent regardless
    # of lateral coherence.
    from src.detect import BACKGROUND_REL
    from src.modeling1d import ricker_spectrum

    ref0 = rms(base[np.ix_(t_ref, x_ref)])
    from src.config import SEED
    rng_bg = np.random.default_rng((SEED, 77))
    white = rng_bg.standard_normal(base.shape)
    f_axis = np.fft.rfftfreq(base.shape[0], DT_S)
    bg2d = np.fft.irfft(
        np.fft.rfft(white, axis=0) * ricker_spectrum(f_axis, F_DOM)[:, None],
        base.shape[0], axis=0,
    )
    bg2d *= BACKGROUND_REL * ref0 / rms(bg2d[np.ix_(t_det, x_det)])
    base = base + bg2d
    ref = rms(base[np.ix_(t_ref, x_ref)])
    i_trace = int(np.argmin(np.abs(rx - 2000.0)))  # per-trace tier

    lib = build_signal_library()
    scales = NoiseScales.load_or_calibrate(lib)
    grid_1d = pd.read_csv(RESULTS_DIR / "detection_grid.csv")

    rows = []
    for nrms in NRMS_LEVELS:
        params = scales.params(F_DOM, nrms)
        rng = np.random.default_rng((SEED, 78, int(nrms)))
        null_sec = np.empty(N_NULL_2D)
        null_trc = np.empty(N_NULL_2D)
        for i in range(N_NULL_2D):
            a, b = make_survey_pair(base, base, DT_S, F_DOM, params, rng,
                                    signal_rms_ref=ref)
            d = b - a
            null_sec[i] = rms(d[np.ix_(t_det, x_det)])
            null_trc[i] = rms(d[t_det, i_trace])
        thr_sec = threshold_at_pfa(null_sec, 0.05)
        thr_trc = threshold_at_pfa(null_trc, 0.05)
        for h, s in cells:
            mon = z[f"mon_{h:g}_{s:g}"] + bg2d
            sig_sec = np.empty(N_SIG_2D)
            sig_trc = np.empty(N_SIG_2D)
            for i in range(N_SIG_2D):
                a, b = make_survey_pair(base, mon, DT_S, F_DOM, params, rng,
                                        signal_rms_ref=ref)
                d = b - a
                sig_sec[i] = rms(d[np.ix_(t_det, x_det)])
                sig_trc[i] = rms(d[t_det, i_trace])
            row_1d = grid_1d[
                (grid_1d.detector == "energy")
                & (grid_1d.f_dom_hz == F_DOM)
                & (grid_1d.nrms_target == nrms)
                & (grid_1d.thickness_m == h)
                & (grid_1d.s_co2 == s)
            ].iloc[0]
            rows.append({
                "thickness_m": h, "s_co2": s, "nrms_target": nrms,
                "detector": "energy",
                "auc_1d": row_1d["auc"],
                "auc_2d_trace": auc_mannwhitney(sig_trc, null_trc),
                "auc_2d_section": auc_mannwhitney(sig_sec, null_sec),
                "pd_pfa005_1d": row_1d["pd_pfa0.05"],
                "pd_pfa005_2d_trace": detection_probability(sig_trc, thr_trc),
                "pd_pfa005_2d_section": detection_probability(sig_sec,
                                                              thr_sec),
                "n_signal_2d": N_SIG_2D, "n_null_2d": N_NULL_2D,
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "transfer_1d2d.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
