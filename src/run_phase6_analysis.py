"""Phase 6 analysis driver: threshold curves with Monte Carlo uncertainty.

Regenerates the deterministic detector statistics (cheap; the signals
are stored and the noise streams are seed-keyed), then computes:

- results/min_detectable.csv: minimum detectable thickness at the
  representative S = 0.8 column and minimum detectable mass-per-area
  over the full (h, S) grid, per (detector, frequency, NRMS), at
  P_FA = 0.05 and 0.01, with bootstrap percentile bands (B = 200;
  joint resampling: one null resample per ensemble per replicate -
  shared by all cells, preserving the common-threshold correlation -
  plus per-cell signal resampling).
- results/raw_stats_representative.npz: detector statistics at
  representative cells for figures F8 (ROC) and F12 (distributions).

CNN minimum-detectable values are computed from the per-seed cell
P_D tables (results/detection_cnn_per_seed.csv) as mean +/- std across
training seeds (the study's CNN uncertainty measure).

Run AFTER the CNN campaign:
    .venv/bin/python -m src.run_phase6_analysis
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.detect import (
    FREQUENCIES_HZ,
    N_NULL,
    NRMS_TARGETS,
    REFERENCE_CELL,
    RESULTS_DIR,
    SATURATIONS,
    SPLIT_TEST,
    THICKNESSES_M,
    NoiseScales,
    build_signal_library,
    clean_template,
    detection_probability,
    generate_cell_signal_diffs,
    generate_null_stats,
    mass_per_area_kg_m2,
    min_detectable,
    threshold_at_pfa,
)

from src.config import QUICK_RUN

B_BOOT = 50 if QUICK_RUN else 200  # QUICK_RUN: master-notebook smoke test
P_FAS = (0.05, 0.01)
S_REPRESENTATIVE = 0.8
REPRESENTATIVE_CELLS = ((1.0, 0.8), (2.0, 0.8), (6.0, 0.8))
"""(h, S) cells for F8/F12 at 30 Hz, NRMS 30%: P_D(energy) = 0.32 /
0.92 / 1.00 -> hard / marginal / easy (from detection_grid.csv)."""


def collect_stats(lib: dict, scales: NoiseScales) -> dict:
    """All detector statistics, keyed (f, nrms) -> dict of arrays."""
    out = {}
    for f_dom in FREQUENCIES_HZ:
        ref_template = clean_template(lib, f_dom, *REFERENCE_CELL)
        ref_template /= np.linalg.norm(ref_template)
        for nrms in NRMS_TARGETS:
            null_diffs, null_energy = generate_null_stats(
                lib, f_dom, nrms, scales
            )
            ens = {
                "null": {
                    "energy": null_energy,
                    "mismatched": null_diffs @ ref_template,
                },
                "signal": {},  # (h, s) -> {detector: stats}
                "null_matched": {},  # (h, s) -> stats (cell template)
            }
            for h in THICKNESSES_M:
                for s in SATURATIONS:
                    sig = generate_cell_signal_diffs(
                        lib, f_dom, nrms, h, s, scales
                    )[SPLIT_TEST]
                    tem = clean_template(lib, f_dom, h, s)
                    tem = tem / np.linalg.norm(tem)
                    ens["signal"][(h, s)] = {
                        "energy": np.sqrt(np.mean(sig**2, axis=1)),
                        "matched": sig @ tem,
                        "mismatched": sig @ ref_template,
                    }
                    ens["null_matched"][(h, s)] = null_diffs @ tem
            out[(f_dom, nrms)] = ens
    return out


def _null_stats_for(ens: dict, det: str, cell: tuple) -> np.ndarray:
    if det == "matched":
        return ens["null_matched"][cell]
    return ens["null"][det]


def min_detectable_tables(stats: dict) -> pd.DataFrame:
    """Point estimates + bootstrap bands for the headline curves."""
    rng = np.random.default_rng(987654321)
    rows = []
    for (f_dom, nrms), ens in stats.items():
        for det in ("energy", "matched", "mismatched"):
            for p_fa in P_FAS:
                # point estimates
                pd_grid = {}
                for cell, sig_stats in ens["signal"].items():
                    nulls = _null_stats_for(ens, det, cell)
                    thr = threshold_at_pfa(nulls, p_fa)
                    pd_grid[cell] = detection_probability(
                        sig_stats[det], thr
                    )
                h_arr = np.array(THICKNESSES_M)
                pd_curve = np.array(
                    [pd_grid[(h, S_REPRESENTATIVE)] for h in h_arr]
                )
                min_h = min_detectable(h_arr, pd_curve)
                masses = [mass_per_area_kg_m2(h, s)
                          for (h, s), p in pd_grid.items() if p >= 0.9]
                min_mass = float(min(masses)) if masses else float("nan")

                # bootstrap: joint null resample per replicate
                boot_h, boot_m = [], []
                n_null = len(ens["null"]["energy"])
                for _ in range(B_BOOT):
                    null_idx = rng.integers(0, n_null, n_null)
                    pd_b = {}
                    for cell, sig_stats in ens["signal"].items():
                        nulls = _null_stats_for(ens, det, cell)[null_idx]
                        thr = threshold_at_pfa(nulls, p_fa)
                        sig = sig_stats[det]
                        sig_b = sig[rng.integers(0, len(sig), len(sig))]
                        pd_b[cell] = detection_probability(sig_b, thr)
                    curve_b = np.array(
                        [pd_b[(h, S_REPRESENTATIVE)] for h in h_arr]
                    )
                    boot_h.append(min_detectable(h_arr, curve_b))
                    m_b = [mass_per_area_kg_m2(h, s)
                           for (h, s), p in pd_b.items() if p >= 0.9]
                    boot_m.append(min(m_b) if m_b else np.nan)
                boot_h = np.array(boot_h, dtype=float)
                boot_m = np.array(boot_m, dtype=float)
                rows.append({
                    "detector": det, "f_dom_hz": f_dom,
                    "nrms_target": nrms, "p_fa": p_fa,
                    "s_co2_for_thickness_curve": S_REPRESENTATIVE,
                    "min_thickness_m": min_h,
                    "min_thickness_p10": float(np.nanpercentile(boot_h, 10)),
                    "min_thickness_p90": float(np.nanpercentile(boot_h, 90)),
                    "min_mass_kg_m2": min_mass,
                    "min_mass_p10": float(np.nanpercentile(boot_m, 10)),
                    "min_mass_p90": float(np.nanpercentile(boot_m, 90)),
                    "boot_frac_undetectable_thickness": float(
                        np.mean(np.isnan(boot_h))
                    ),
                    "n_boot": B_BOOT,
                })
    return pd.DataFrame(rows)


def cnn_min_detectable() -> pd.DataFrame:
    """CNN minimum-detectable values: mean +/- std across training seeds."""
    per_seed = pd.read_csv(RESULTS_DIR / "detection_cnn_per_seed.csv")
    rows = []
    h_arr = np.array(THICKNESSES_M)
    for (f_dom, nrms), grp in per_seed.groupby(["f_dom_hz", "nrms_target"]):
        for p_fa, col in ((0.05, "pd_pfa0.05"), (0.01, "pd_pfa0.01")):
            seed_h, seed_m = [], []
            for seed, g in grp.groupby("train_seed"):
                curve = (g[g.s_co2 == S_REPRESENTATIVE]
                         .set_index("thickness_m")[col]
                         .reindex(h_arr).to_numpy())
                seed_h.append(min_detectable(h_arr, curve))
                det = g[g[col] >= 0.9]
                seed_m.append(
                    min(mass_per_area_kg_m2(r.thickness_m, r.s_co2)
                        for r in det.itertuples())
                    if len(det) else np.nan
                )
            rows.append({
                "detector": "cnn", "f_dom_hz": f_dom, "nrms_target": nrms,
                "p_fa": p_fa,
                "s_co2_for_thickness_curve": S_REPRESENTATIVE,
                "min_thickness_m": float(np.nanmean(seed_h)),
                "min_thickness_seed_std": float(np.nanstd(seed_h)),
                "min_mass_kg_m2": float(np.nanmean(seed_m)),
                "min_mass_seed_std": float(np.nanstd(seed_m)),
                "n_seeds": len(seed_h),
            })
    return pd.DataFrame(rows)


def save_representative_raw(stats: dict) -> None:
    """Raw statistics for F8/F12 at the representative cells (30 Hz)."""
    out = {}
    for nrms in NRMS_TARGETS:
        ens = stats[(30.0, nrms)]
        out[f"null_energy_{int(nrms)}"] = ens["null"]["energy"]
        for (h, s) in REPRESENTATIVE_CELLS:
            out[f"sig_energy_{int(nrms)}_{h:g}_{s:g}"] = (
                ens["signal"][(h, s)]["energy"]
            )
            out[f"sig_matched_{int(nrms)}_{h:g}_{s:g}"] = (
                ens["signal"][(h, s)]["matched"]
            )
            out[f"null_matched_{int(nrms)}_{h:g}_{s:g}"] = (
                ens["null_matched"][(h, s)]
            )
    np.savez_compressed(
        RESULTS_DIR / "raw_stats_representative.npz", **out
    )


def main() -> None:
    lib = build_signal_library()
    scales = NoiseScales.load_or_calibrate(lib)
    stats = collect_stats(lib, scales)
    table = min_detectable_tables(stats)
    cnn_table = cnn_min_detectable()
    combined = pd.concat([table, cnn_table], ignore_index=True)
    combined.to_csv(RESULTS_DIR / "min_detectable.csv", index=False)
    save_representative_raw(stats)
    print(combined[(combined.f_dom_hz == 30.0) & (combined.p_fa == 0.05)]
          [["detector", "nrms_target", "min_thickness_m",
            "min_mass_kg_m2"]].to_string(index=False))


if __name__ == "__main__":
    main()
