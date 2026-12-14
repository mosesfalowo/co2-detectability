"""Phase 7 sensitivity analysis: assumption sweeps.

One-at-a-time (OAT) sweeps over five core axes - fluid mixing
law, noise spectral shape, dry-frame stiffness case, detector mismatch,
wavelet phase perturbation - plus one further assumption (the
background-reflectivity level, added in Phase 6), and a small factorial
(mixing law x dry frame). Wavelet dominant frequency is NOT swept here
(core Phase 6 grid axis).

Metric: minimum detectable thickness (P_D >= 0.9 at P_FA = 0.05, energy
detector unless the axis IS the detector) on the S_CO2 = 0.8 thickness
column at 30 Hz, at NRMS 30% and 60%, with bootstrap 10-90% bands
(B = 200, joint null + per-cell signal resampling as in Phase 6).

Variance reduction: all variants REUSE the baseline's deterministic
realization streams (common random numbers) - identical perturbation
draws are applied to each variant's signals, so threshold DIFFERENCES
are paired comparisons, not confounded by Monte Carlo noise. The
baseline slice therefore reproduces the Phase 6 grid values exactly
(unit-tested).

NRMS is HELD FIXED across variants: variants that alter the null chain
(noise spectral shape, phase share, background level, rock case)
re-calibrate the master scale to the target NRMS on the variant's own
null trace; signal-side variants (mixing law, detector template) reuse
the baseline calibration because their null chain is unchanged.

Rock-case geometry note: changing the host sand changes every interface
time, and the consolidated host coincides with the deep reference unit.
The variant chain therefore (a) uses a per-variant trace start time so
all events stay inside the synthesis window, and (b) fixes the deep
reflector's REFLECTION COEFFICIENT to the baseline value (the deep unit
only enters the trace through r_deep, so for the Utsira host this
reproduces the baseline bit-for-bit while keeping the NRMS calibration
chain structurally identical across rock cases).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import QUICK_RUN, SEED
from src.detect import (
    N_NULL,
    N_SIGNAL,
    SPLIT_TEST,
    THICKNESSES_M,
    NoiseScales,
    _background_trace,
    auc_mannwhitney,
    cell_rng,
    detection_probability,
    mass_per_area_kg_m2,
    min_detectable,
    threshold_at_pfa,
)
from src.earthmodels import (
    THICKNESS_MAX_M,
    Z_DEEP_M,
    Z_TOP_M,
    build_wedge,
    reference_fluids,
    sand_layer,
)
from src.modeling1d import DT_S, N_SAMPLES, synthesize
from src.noise import NoiseParams, calibrate_master_scale, make_survey_pair, rms
from src.rockphysics import (
    CARCIONE_SOFT_SAND,
    CONSOLIDATED_SAND,
    UTSIRA_SAND,
    RockCase,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

F_DOM_HZ: float = 30.0
S_COLUMN: float = 0.8
NRMS_LEVELS: tuple[float, ...] = (30.0, 60.0)
P_FA: float = 0.05
B_BOOT: int = 50 if QUICK_RUN else 200  # QUICK_RUN: notebook smoke test
REFERENCE_TEMPLATE_H: float = 20.0  # mismatched-filter template cell


@dataclass(frozen=True)
class Variant:
    """One sensitivity variant (axis + chain modifications)."""

    name: str
    axis: str
    rock: RockCase = UTSIRA_SAND
    mixing_law: str = "reuss"
    base_params: NoiseParams = NoiseParams()
    background_rel: float = 0.5
    detector: str = "energy"
    needs_recalibration: bool = False


BASELINE = Variant(name="baseline", axis="baseline")

OAT_VARIANTS: tuple[Variant, ...] = (
    BASELINE,
    # mixing law (signal-side; baseline calibration reused)
    Variant(name="law_brie", axis="mixing law", mixing_law="brie"),
    Variant(name="law_hill", axis="mixing law", mixing_law="hill"),
    Variant(name="law_voigt", axis="mixing law", mixing_law="voigt"),
    # dry-frame stiffness case (full-chain change; recalibrated)
    Variant(name="frame_soft_carcione", axis="dry frame",
            rock=CARCIONE_SOFT_SAND, needs_recalibration=True),
    Variant(name="frame_consolidated", axis="dry frame",
            rock=CONSOLIDATED_SAND, needs_recalibration=True),
    # noise spectral shape (null-side; recalibrated to hold NRMS)
    Variant(name="noise_red", axis="noise spectral shape",
            base_params=NoiseParams(noise_spectral_exp=-1.0),
            needs_recalibration=True),
    Variant(name="noise_blue", axis="noise spectral shape",
            base_params=NoiseParams(noise_spectral_exp=+1.0),
            needs_recalibration=True),
    # wavelet phase perturbation share (null-side; recalibrated)
    Variant(name="phase_none", axis="wavelet phase",
            base_params=NoiseParams(phase_deg=0.0),
            needs_recalibration=True),
    Variant(name="phase_double", axis="wavelet phase",
            base_params=NoiseParams(phase_deg=6.0),
            needs_recalibration=True),
    # detector mismatch (statistic-side; baseline chain)
    Variant(name="detector_matched", axis="detector mismatch",
            detector="matched"),
    Variant(name="detector_mismatched", axis="detector mismatch",
            detector="mismatched"),
    # background reflectivity level (the further assumption, added in Phase 6)
    Variant(name="background_half", axis="background level",
            background_rel=0.25, needs_recalibration=True),
    Variant(name="background_double", axis="background level",
            background_rel=1.0, needs_recalibration=True),
)

FACTORIAL_LAWS = ("reuss", "brie", "hill", "voigt")
FACTORIAL_ROCKS = (UTSIRA_SAND, CARCIONE_SOFT_SAND, CONSOLIDATED_SAND)


# --------------------------------------------------------------------------- #
# Variant slice chain
# --------------------------------------------------------------------------- #

_BASE_R_DEEP: float = build_wedge(0.0, 0.0).r_deep
"""Baseline deep-reflector coefficient, held fixed across rock cases."""


@dataclass
class SliceChain:
    """Everything needed to run one variant's Monte Carlo slice."""

    base_trace: np.ndarray
    monitors: dict          # h -> clean monitor trace (S = S_COLUMN)
    t_start: float
    det_window: np.ndarray  # bool mask
    ref_rms: float          # NRMS-calibration window RMS (bg-bearing)
    deep_window: np.ndarray


def build_chain(variant: Variant) -> SliceChain:
    """Build the variant's clean traces, windows, and reference RMS."""
    from src.modeling1d import T_START_S

    fluids = reference_fluids()
    rock = variant.rock
    base_w = build_wedge(0.0, 0.0, variant.mixing_law, rock=rock,
                         fluids=fluids)
    # Trace start: the STANDARD Phase 6 axis whenever events fit (so the
    # baseline and all Utsira-host variants reproduce the Phase 6 chain
    # bit-for-bit, including the sample-aligned background); only hosts
    # whose t_top moves out of the standard window (the fast
    # consolidated case) get a shifted start, rounded to the sample grid.
    if base_w.t_top_s - 0.30 >= T_START_S:
        t_start = T_START_S
    else:
        t_start = np.floor((base_w.t_top_s - 0.30) / DT_S) * DT_S
    t = t_start + DT_S * np.arange(N_SAMPLES)

    base_clean = synthesize(
        np.array([base_w.t_deep_s]), np.array([_BASE_R_DEEP]), F_DOM_HZ,
        t_start=t_start,
    )
    # NRMS calibration window: deep event +/- 0.1 s (Phase 5 convention),
    # SHRUNK for fast hosts whose compressed geometry would otherwise let
    # the fixed +/-0.1 s window reach into the detection window (caught
    # by the window-disjointness test on the consolidated case;
    # min(0.1, 0.45 (t_deep - t_top)) leaves the Utsira chain unchanged).
    half = min(0.1, 0.45 * (base_w.t_deep_s - base_w.t_top_s))
    deep_win = (t >= base_w.t_deep_s - half) & (t <= base_w.t_deep_s + half)
    ref0 = rms(base_clean[deep_win])
    # detection window: wedge interval. Utsira-host variants use the
    # EXACT Phase 6 constant (75 ms base allowance) so the baseline
    # reproduces the Phase 6 statistics bit-for-bit and mixing-law
    # variants differ only through the signal; other hosts compute the
    # allowance from their own CO2-sand velocity (10% margin).
    breadth = 1.2 / F_DOM_HZ
    if rock is UTSIRA_SAND:
        base_allow = 0.075
    else:
        co2 = sand_layer(rock, S_COLUMN, variant.mixing_law, fluids)
        base_allow = 1.1 * 2.0 * THICKNESS_MAX_M / co2.vp_m_s
    det_win = (t >= base_w.t_top_s - breadth) & (
        t <= base_w.t_top_s + base_allow + breadth
    )
    # Direct mask-disjointness guard: the previous time-comparison guard
    # (det end vs t_deep - breadth) tolerated up to ~30 ms of overlap
    # whenever the adaptive calibration half-window exceeds the wavelet
    # breadth (found on the consolidated host).
    if np.any(det_win & deep_win):
        raise ValueError(
            f"{variant.name}: detection and calibration windows overlap"
        )
    bg = _background_trace(F_DOM_HZ, ref0, det_win)
    bg = bg * (variant.background_rel / 0.5)  # scale the standard construct
    base_trace = base_clean + bg
    monitors = {}
    for h in THICKNESSES_M:
        w = build_wedge(float(h), S_COLUMN, variant.mixing_law, rock=rock,
                        fluids=fluids)
        monitors[h] = synthesize(
            np.array([w.t_top_s, w.t_base_s, w.t_deep_s]),
            np.array([w.r_top, w.r_base, _BASE_R_DEEP]),
            F_DOM_HZ, t_start=t_start,
        ) + bg
    return SliceChain(
        base_trace=base_trace, monitors=monitors, t_start=t_start,
        det_window=det_win, ref_rms=rms(base_trace[deep_win]),
        deep_window=deep_win,
    )


def variant_scale(variant: Variant, chain: SliceChain, nrms: float,
                  baseline_scales: NoiseScales) -> tuple[float, float]:
    """(master scale, achieved median NRMS) holding NRMS fixed.

    The achieved value is RECORDED in the output CSV, so calibration
    slack of up to +/-2.5 points can be told apart from variant effects
    in the saved outputs.
    """
    if not variant.needs_recalibration:
        return float(baseline_scales.table[(F_DOM_HZ, nrms)]), float("nan")
    scale, achieved = calibrate_master_scale(
        nrms, chain.base_trace, DT_S, F_DOM_HZ, rng_seed=SEED,
        base_params=variant.base_params, window=chain.deep_window,
        n_realizations=100,
    )
    if abs(achieved - nrms) > 2.5:
        raise RuntimeError(
            f"{variant.name}: recalibration missed target "
            f"({achieved:.1f}% vs {nrms:.0f}%)"
        )
    return scale, achieved


def run_slice(variant: Variant, nrms: float,
              baseline_scales: NoiseScales,
              rng_boot: np.random.Generator) -> dict:
    """Min detectable thickness (+bootstrap band) for one variant/NRMS."""
    chain = build_chain(variant)
    scale, achieved_nrms = variant_scale(variant, chain, nrms,
                                         baseline_scales)
    params = variant.base_params.scaled(scale)
    w = chain.det_window

    # shared nulls (common random numbers: baseline-keyed streams)
    rng = cell_rng("null", F_DOM_HZ, nrms)
    null_diffs = np.empty((N_NULL, int(w.sum())))
    for i in range(N_NULL):
        a, b = make_survey_pair(chain.base_trace, chain.base_trace, DT_S,
                                F_DOM_HZ, params, rng,
                                signal_rms_ref=chain.ref_rms)
        null_diffs[i] = (b - a)[w]

    # per-thickness signal test blocks (baseline-keyed streams)
    sig_by_h = {}
    for h in THICKNESSES_M:
        rng = cell_rng("signal", F_DOM_HZ, nrms, h, S_COLUMN)
        diffs = np.empty((N_SIGNAL, int(w.sum())))
        for i in range(N_SIGNAL):
            a, b = make_survey_pair(chain.base_trace, chain.monitors[h],
                                    DT_S, F_DOM_HZ, params, rng,
                                    signal_rms_ref=chain.ref_rms)
            diffs[i] = (b - a)[w]
        sig_by_h[h] = diffs[SPLIT_TEST]

    # detector statistics
    def stats_for(h: float) -> tuple[np.ndarray, np.ndarray]:
        if variant.detector == "energy":
            return (np.sqrt(np.mean(sig_by_h[h] ** 2, axis=1)),
                    np.sqrt(np.mean(null_diffs**2, axis=1)))
        if variant.detector == "matched":
            tem = (chain.monitors[h] - chain.base_trace)[w]
        else:  # mismatched: fixed reference template
            tem = (chain.monitors[REFERENCE_TEMPLATE_H]
                   - chain.base_trace)[w]
        tem = tem / np.linalg.norm(tem)
        return sig_by_h[h] @ tem, null_diffs @ tem

    h_arr = np.array(THICKNESSES_M)
    per_h = {h: stats_for(h) for h in THICKNESSES_M}
    pd_curve = np.array([
        detection_probability(
            per_h[h][0], threshold_at_pfa(per_h[h][1], P_FA)
        )
        for h in THICKNESSES_M
    ])
    min_h = min_detectable(h_arr, pd_curve)
    auc_marginal = auc_mannwhitney(*per_h[2.0])

    boot = np.empty(B_BOOT)
    for bidx in range(B_BOOT):
        null_idx = rng_boot.integers(0, N_NULL, N_NULL)
        curve_b = np.empty(len(h_arr))
        for k, h in enumerate(THICKNESSES_M):
            sig, nul = per_h[h]
            thr = threshold_at_pfa(nul[null_idx], P_FA)
            sig_b = sig[rng_boot.integers(0, len(sig), len(sig))]
            curve_b[k] = detection_probability(sig_b, thr)
        boot[bidx] = min_detectable(h_arr, curve_b)
    # Censoring bookkeeping: a percentile band
    # over the few FINITE replicates of a mostly-censored bootstrap is
    # actively misleading next to a censored point estimate. Bands are
    # reported only when the point estimate is finite AND at most half
    # the replicates are censored; the censored fraction is recorded.
    frac_cens = float(np.mean(np.isnan(boot)))
    if np.isfinite(min_h) and frac_cens <= 0.5 and not np.all(np.isnan(boot)):
        p10 = float(np.nanpercentile(boot, 10))
        p90 = float(np.nanpercentile(boot, 90))
    else:
        p10 = p90 = float("nan")
    return {
        "variant": variant.name,
        "axis": variant.axis,
        "detector": variant.detector,
        "mixing_law": variant.mixing_law,
        "rock_case": variant.rock.name,
        "background_rel": variant.background_rel,
        "nrms_target": nrms,
        "master_scale": scale,
        "achieved_nrms_recalibration": achieved_nrms,
        "min_thickness_m": min_h,
        "min_thickness_p10": p10,
        "min_thickness_p90": p90,
        "boot_frac_censored": frac_cens,
        "min_mass_kg_m2": (mass_per_area_kg_m2(min_h, S_COLUMN)
                           if np.isfinite(min_h) else float("nan")),
        "auc_h2": auc_marginal,
        "pd_curve": ";".join(f"{v:.4f}" for v in pd_curve),
    }


def run_oat() -> pd.DataFrame:
    """All OAT variants at both NRMS levels; deltas vs baseline."""
    lib_scales = NoiseScales(
        pd.read_csv(RESULTS_DIR / "noise_calibration_phase6.csv")
        .set_index(["f_dom_hz", "target_nrms_percent"])["master_scale"]
        .to_dict()
    )
    rng_boot = np.random.default_rng((SEED, 700))
    rows = [run_slice(v, nrms, lib_scales, rng_boot)
            for v in OAT_VARIANTS for nrms in NRMS_LEVELS]
    df = pd.DataFrame(rows)
    base = df[df.variant == "baseline"].set_index("nrms_target")[
        "min_thickness_m"]
    df["delta_vs_baseline_m"] = df.apply(
        lambda r: r.min_thickness_m - base[r.nrms_target], axis=1
    )
    return df


def run_factorial() -> pd.DataFrame:
    """Mixing law x dry frame factorial at NRMS 30% (energy detector)."""
    lib_scales = NoiseScales(
        pd.read_csv(RESULTS_DIR / "noise_calibration_phase6.csv")
        .set_index(["f_dom_hz", "target_nrms_percent"])["master_scale"]
        .to_dict()
    )
    rng_boot = np.random.default_rng((SEED, 701))
    rows = []
    for rock in FACTORIAL_ROCKS:
        for law in FACTORIAL_LAWS:
            v = Variant(
                name=f"fact_{rock.name}_{law}", axis="factorial",
                rock=rock, mixing_law=law,
                needs_recalibration=(rock is not UTSIRA_SAND),
            )
            rows.append(run_slice(v, 30.0, lib_scales, rng_boot))
    return pd.DataFrame(rows)


def main() -> None:
    oat = run_oat()
    oat.to_csv(RESULTS_DIR / "sensitivity_oat.csv", index=False)
    fact = run_factorial()
    fact.to_csv(RESULTS_DIR / "sensitivity_factorial.csv", index=False)
    show = oat[["variant", "axis", "nrms_target", "min_thickness_m",
                "delta_vs_baseline_m"]]
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
