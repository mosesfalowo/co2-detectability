"""Detectors, ROC machinery, and the Phase 6 Monte Carlo grid (1D chain).

Compute architecture: the noise-free 4D
signal is modeled exactly ONCE per physical cell (thickness, saturation,
frequency; Reuss mixing and the Utsira sand are the fixed primary case).
All Monte Carlo variability comes from data-domain noise and
non-repeatability (src.noise) applied to the stored signals. The wave
equation / synthesis chain is never re-run per realization.

Detectors (in increasing use of signal knowledge):
1. Energy detector: RMS of the difference trace in the fixed detection
   window. No signal knowledge.
2. Matched filter: T(d) = <d, s> / ||s|| with s the cell's exact clean
   difference signature - the Neyman-Pearson optimal statistic for a
   known signal in additive Gaussian noise, hence the THEORETICAL UPPER
   BOUND on detectability here (Kay, Fundamentals of Statistical Signal
   Processing, Volume II: Detection Theory, 1998, ch. 4).
3. Mismatched filter (realistic variant): same statistic but with a
   FIXED reference signature per frequency (the h=20 m, S=0.8 cell),
   scaled to unit norm - the practitioner's generic template.
(The CNN detector lives in src.cnn.) EXPECTED bracket: energy <= CNN <=
matched. EMPIRICAL caveat (a core finding of Phase 6): the
matched filter's optimality premise - a DETERMINISTIC known signal in
additive noise - is violated by non-repeatability, which randomly
shifts and reshapes the plume signature itself. At NRMS >= 40-50% the
shift-invariant energy detector and the CNN OVERTAKE the clean-template
matched filter (by > 0.02 AUC: energy in 226/1728 cells, CNN in
281/1728; a 0.01 margin gives 325 CNN cells); the "upper bound"
framing holds only in the additive-noise idealization and is reported
with that caveat.

Detection window: the wedge-interval window of the Phase 3 chain
(t_top - 1.2/f to t_top + 0.075 + 1.2/f), i.e. the reservoir interval
only. The deep-reflector push-down difference is deliberately NOT used
by the detectors (real interpretation targets the reservoir interval;
push-down enters the study via the Phase 3 attributes instead).

Null ensembles: detector thresholds are EMPIRICAL quantiles of >= 1000
shared null realizations per (NRMS, frequency) ensemble; the null DATA
are shared across (thickness, saturation) cells at fixed (NRMS, f) - the
null hypothesis does not depend on the plume - while cell-specific
statistics (matched filter) are evaluated per cell on that shared data.
No parametric null fit is used.

Reproducibility: every realization is generated from a deterministic
numpy SeedSequence keyed by (global seed, kind, frequency index, NRMS
index, cell indices), so any subset of the grid can be regenerated
bit-identically without storing realizations. Train/validation/test
splits (for the CNN) are disjoint by realization index within each
cell's deterministic stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import P_REF_PA, QUICK_RUN, SALINITY_REF, SEED, T_REF_K
from src.earthmodels import build_wedge, reference_fluids
from src.fluids import co2_properties
from src.modeling1d import DT_S, synthesize, time_axis
from src.noise import NoiseParams, make_survey_pair, rms
from src.rockphysics import UTSIRA_SAND

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# --------------------------------------------------------------------------- #
# Study grid (primary case: Reuss mixing, Utsira sand)
# --------------------------------------------------------------------------- #

THICKNESSES_M: tuple[float, ...] = (
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0,
    15.0, 20.0, 25.0, 30.0, 40.0, 50.0,
)
SATURATIONS: tuple[float, ...] = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
FREQUENCIES_HZ: tuple[float, ...] = (15.0, 30.0, 45.0)
NRMS_TARGETS: tuple[float, ...] = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)

N_SIGNAL: int = 36 if QUICK_RUN else 150
"""Plume-present realizations generated per cell (at least 100 in a full run).

Split by realization index: 0-89 CNN training, 90-109 CNN validation,
110-149 held-out TEST. ALL reported per-cell metrics - for every
detector, not just the CNN - are computed on the 40-realization test
block so the classical and CNN results are apples-to-apples; the
manuscript states n_test = 40 per cell (P_D resolution 0.025) with
bootstrap/seed uncertainty quantifying it.

QUICK_RUN (master notebook only; src.config): 36 realizations split
20/6/10 - deliberately below the full-run minimum; smoke test, not
science."""

N_NULL: int = 240 if QUICK_RUN else 1200
"""Shared null realizations per (NRMS, frequency) ensemble (>= 1000
required at P_FA = 0.01). These are the threshold/test nulls; the CNN
draws its own disjoint train/validation null blocks (src.cnn).
QUICK_RUN: 240 (see N_SIGNAL note)."""

SPLIT_TRAIN: slice = slice(0, 20) if QUICK_RUN else slice(0, 90)
SPLIT_VAL: slice = slice(20, 26) if QUICK_RUN else slice(90, 110)
SPLIT_TEST: slice = slice(26, 36) if QUICK_RUN else slice(110, 150)

REFERENCE_CELL = (20.0, 0.8)
"""(thickness m, saturation) of the fixed mismatched-filter template."""

MASS_RHO_CO2_KG_M3: float = float(
    co2_properties(P_REF_PA, T_REF_K)[0][0]
)
"""Free-phase CO2 density at reference conditions [kg/m^3] (Phase 1)."""

BACKGROUND_REL: float = 0.5
"""Background-reflectivity strength: RMS of the fixed background geology
in the detection window, relative to the deep-event reference RMS.

WHY THIS EXISTS (a study-defining modeling decision): in a model
with a reflectivity-free reservoir interval, non-repeatability (shifts,
amplitude scalars, wavelet changes) produces ZERO null difference energy
in the detection window - only the additive-noise share of the NRMS
budget survives there, making even 1 m / S=0.1 plumes detectable at
NRMS 60% (AUC 0.78; caught by a sanity test). Real 4D null energy is
dominated by non-repeatability acting on background geology. The fix is
a FIXED, seeded random reflectivity sequence added identically to
baseline and monitor signals (it is part of the earth, so it cancels in
clean difference templates) whose perturbation residuals populate the
null. The 0.5 level is a modeling choice - deliberately weak, in line
with the massive clean Utsira sand (the reason Sleipner 4D is so clean)
- and is a Phase 7 sensitivity axis."""


def mass_per_area_kg_m2(thickness_m: float, s_co2: float) -> float:
    """CO2 mass-per-area proxy [kg/m^2]: h * phi * S * rho_CO2.

    Counts FREE-PHASE CO2 only; dissolved CO2 is excluded.
    Uses the Utsira porosity and the reference-condition CO2
    density from the Phase 1 chain.
    """
    return thickness_m * UTSIRA_SAND.porosity * s_co2 * MASS_RHO_CO2_KG_M3


# --------------------------------------------------------------------------- #
# Signal library (model once per cell) and detection windows
# --------------------------------------------------------------------------- #


def detection_window(f_dom_hz: float) -> np.ndarray:
    """Boolean mask of the detection window on the standard time axis."""
    fluids = reference_fluids()
    base = build_wedge(0.0, 0.0, fluids=fluids)
    t = time_axis()
    breadth = 1.2 / f_dom_hz
    return (t >= base.t_top_s - breadth) & (t <= base.t_top_s + 0.075 + breadth)


def noise_reference_rms(lib: dict, f_dom: float) -> float:
    """Additive-noise reference RMS: the NRMS calibration (deep) window.

    Anchored to the deep-reflector geology window on which NRMS is
    defined and calibrated, NOT to the detection window: an early
    version referenced rms(base[detection window]), which in the
    background-free model was ~1e-6 and made the additive noise vanish
    (AUC = 1.0 even for 1 m, S = 0.1 cells; caught by a sanity test
    in Phase 6). See BACKGROUND_REL for the companion fix.
    """
    return float(lib[f"ref_{int(f_dom)}"][0])


def _background_trace(f_dom: float, ref_rms: float, w: np.ndarray) -> np.ndarray:
    """Fixed background-geology trace for one frequency (seeded, earth-fixed).

    White Gaussian reflectivity on the sample grid, band-limited by the
    survey wavelet (multiplication by the analytic Ricker spectrum), and
    scaled so its RMS in the detection window equals
    BACKGROUND_REL * ref_rms. ONE realization per frequency (seed keyed
    only by frequency): the background is part of the earth and is
    identical in baseline and monitor, every cell, every realization.
    """
    from src.modeling1d import N_SAMPLES, ricker_spectrum

    # NOTE: the background is REDRAWN per frequency, so the
    # 15/30/45 Hz chains use different background-earth realizations
    # (internally consistent per frequency; keep this in mind when
    # comparing across frequency).
    rng = np.random.default_rng(np.random.SeedSequence((SEED, 99, int(f_dom))))
    white = rng.standard_normal(N_SAMPLES)
    f_axis = np.fft.rfftfreq(N_SAMPLES, DT_S)
    shaped = np.fft.irfft(
        np.fft.rfft(white) * ricker_spectrum(f_axis, f_dom), N_SAMPLES
    )
    return shaped * (BACKGROUND_REL * ref_rms / rms(shaped[w]))


def build_signal_library(
    path: Path | None = None,
) -> dict:
    """Synthesize every cell's clean baseline/monitor pair exactly once.

    Returns a dict with the baseline trace per frequency (INCLUDING the
    fixed background geology), the background-free deep-event reference
    RMS per frequency, and the monitor trace per (frequency, thickness,
    saturation), all on the standard Phase 3 time axis; optionally saves
    to a compressed npz (used by the Colab bootstrap path).
    """
    fluids = reference_fluids()
    base_w = build_wedge(0.0, 0.0, fluids=fluids)
    t = time_axis()
    deep_mask = (t >= base_w.t_deep_s - 0.1) & (t <= base_w.t_deep_s + 0.1)
    lib: dict = {"f_hz": np.array(FREQUENCIES_HZ),
                 "thickness_m": np.array(THICKNESSES_M),
                 "s_co2": np.array(SATURATIONS)}
    for f_dom in FREQUENCIES_HZ:
        trace_base = synthesize(
            np.array([base_w.t_deep_s]), np.array([base_w.r_deep]), f_dom
        )
        ref = rms(trace_base[deep_mask])
        bg = _background_trace(f_dom, ref, detection_window(f_dom))
        lib[f"base_{int(f_dom)}"] = trace_base + bg
        lib[f"ref_{int(f_dom)}"] = np.array([rms((trace_base + bg)[deep_mask])])
        for h in THICKNESSES_M:
            for s in SATURATIONS:
                w = build_wedge(float(h), float(s), "reuss", fluids=fluids)
                lib[f"mon_{int(f_dom)}_{h:g}_{s:g}"] = synthesize(
                    np.array([w.t_top_s, w.t_base_s, w.t_deep_s]),
                    np.array([w.r_top, w.r_base, w.r_deep]),
                    f_dom,
                ) + bg
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **lib)
    return lib


def cell_rng(kind: str, f_dom: float, nrms: float,
             h: float = -1.0, s: float = -1.0) -> np.random.Generator:
    """Deterministic generator for one cell's realization stream.

    Keys: global SEED + a kind tag ('signal', 'null', 'cnn-null-train',
    'cnn-null-val') + integer-scaled cell coordinates. Realizations are
    drawn sequentially, so index-based splits are well defined.
    """
    kind_id = {"signal": 1, "null": 2,
               "cnn-null-train": 3, "cnn-null-val": 4}[kind]
    key = (SEED, kind_id, int(f_dom * 10), int(nrms * 10),
           int(h * 100) if h >= 0 else 0, int(s * 1000) if s >= 0 else 0)
    return np.random.default_rng(np.random.SeedSequence(key))


# --------------------------------------------------------------------------- #
# Detector statistics
# --------------------------------------------------------------------------- #


def energy_stat(diff_w: np.ndarray) -> float:
    """Windowed RMS-amplitude energy statistic of a difference trace."""
    return rms(diff_w)


def matched_stat(diff_w: np.ndarray, template_w: np.ndarray) -> float:
    """Matched-filter statistic <d, s>/||s|| (Kay 1998, ch. 4)."""
    return float(np.dot(diff_w, template_w) / np.linalg.norm(template_w))


# --------------------------------------------------------------------------- #
# ROC machinery (empirical nulls)
# --------------------------------------------------------------------------- #


def auc_mannwhitney(signal_stats: np.ndarray, null_stats: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic (ties counted 1/2)."""
    s = np.asarray(signal_stats, dtype=float)
    n = np.asarray(null_stats, dtype=float)
    order = np.concatenate([s, n])
    ranks = pd.Series(order).rank(method="average").to_numpy()
    r_s = ranks[: len(s)].sum()
    u = r_s - len(s) * (len(s) + 1) / 2.0
    return float(u / (len(s) * len(n)))


def threshold_at_pfa(null_stats: np.ndarray, p_fa: float) -> float:
    """Empirical detection threshold: the (1 - p_fa) null quantile.

    Uses numpy's 'higher' quantile (the order statistic at 0-based index
    ceil((1-p_fa)(N-1)), one rank more conservative than ceil((1-p_fa)N)),
    which together with the strict '>' in detection_probability
    guarantees empirical false-alarm rate <= p_fa on the null sample
    (checked: zero excess over 2000 random ensembles).
    """
    return float(np.quantile(np.asarray(null_stats, dtype=float),
                             1.0 - p_fa, method="higher"))


def detection_probability(signal_stats: np.ndarray, threshold: float) -> float:
    """Fraction of plume-present statistics exceeding the threshold."""
    s = np.asarray(signal_stats, dtype=float)
    return float(np.mean(s > threshold))


def roc_curve(signal_stats: np.ndarray, null_stats: np.ndarray,
              n_points: int = 200) -> pd.DataFrame:
    """Empirical ROC curve (P_FA, P_D) on a quantile grid of the nulls."""
    pfa_grid = np.linspace(0.0, 1.0, n_points)
    rows = []
    nulls = np.asarray(null_stats, dtype=float)
    for p_fa in pfa_grid:
        thr = (np.inf if p_fa == 0.0
               else float(np.quantile(nulls, 1.0 - p_fa, method="higher")))
        rows.append({"p_fa": p_fa,
                     "p_d": detection_probability(signal_stats, thr)})
    return pd.DataFrame(rows)


def min_detectable(
    values: np.ndarray, p_d: np.ndarray, p_d_required: float = 0.9
) -> float:
    """Smallest value (e.g. thickness) achieving P_D >= p_d_required.

    Linear interpolation onto the first up-crossing of the requirement;
    returns nan if never reached, the smallest grid value if always
    above. P_D need not be globally monotone (tuning!): the FIRST
    up-crossing from below is used.
    """
    v = np.asarray(values, dtype=float)
    p = np.asarray(p_d, dtype=float)
    order = np.argsort(v)
    v, p = v[order], p[order]
    if p[0] >= p_d_required:
        return float(v[0])
    above = np.nonzero(p >= p_d_required)[0]
    if len(above) == 0:
        return float("nan")
    i = int(above[0])
    # interpolate between (i-1, i)
    frac = (p_d_required - p[i - 1]) / (p[i] - p[i - 1])
    return float(v[i - 1] + frac * (v[i] - v[i - 1]))


# --------------------------------------------------------------------------- #
# Monte Carlo grid driver (energy + matched + mismatched detectors)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NoiseScales:
    """Calibrated master scale per (frequency, NRMS target) - Phase 6 chain.

    The Phase 5 table (results/noise_calibration.csv) calibrated the
    30 Hz background-free chain. The Phase 6 grid requires (a) the
    background-bearing null trace and (b) PER-FREQUENCY calibration
    (the same time-shift sigma produces NRMS roughly proportional to
    frequency), so the scales are re-solved here per (f, target) on the
    Phase 6 null signal and cached in
    results/noise_calibration_phase6.csv (regenerable).
    """

    table: dict

    @classmethod
    def load_or_calibrate(cls, lib: dict) -> "NoiseScales":
        from src.noise import calibrate_master_scale

        path = RESULTS_DIR / "noise_calibration_phase6.csv"
        if path.exists():
            df = pd.read_csv(path)
            return cls({(r.f_dom_hz, r.target_nrms_percent): r.master_scale
                        for r in df.itertuples()})
        fluids = reference_fluids()
        base_w = build_wedge(0.0, 0.0, fluids=fluids)
        t = time_axis()
        deep_mask = (t >= base_w.t_deep_s - 0.1) & (t <= base_w.t_deep_s + 0.1)
        rows = []
        for f_dom in FREQUENCIES_HZ:
            signal = lib[f"base_{int(f_dom)}"]
            for target in NRMS_TARGETS:
                scale, achieved = calibrate_master_scale(
                    target, signal, DT_S, f_dom, rng_seed=SEED,
                    window=deep_mask, n_realizations=100,
                )
                rows.append({"f_dom_hz": f_dom,
                             "target_nrms_percent": target,
                             "master_scale": scale,
                             "achieved_median_calibration": achieved})
        df = pd.DataFrame(rows)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return cls({(r.f_dom_hz, r.target_nrms_percent): r.master_scale
                    for r in df.itertuples()})

    def params(self, f_dom: float, nrms: float) -> NoiseParams:
        return NoiseParams().scaled(float(self.table[(f_dom, nrms)]))


def generate_null_stats(
    lib: dict,
    f_dom: float,
    nrms: float,
    scales: NoiseScales,
    n_null: int = N_NULL,
) -> tuple[np.ndarray, np.ndarray]:
    """Null difference traces (windowed) and energy stats for one ensemble.

    Returns (diffs_w [n_null, n_window], energy_stats [n_null]). The
    windowed null differences are kept so cell-specific matched/CNN
    statistics can be evaluated on the SAME shared null data.
    """
    base = lib[f"base_{int(f_dom)}"]
    w = detection_window(f_dom)
    ref = noise_reference_rms(lib, f_dom)
    params = scales.params(f_dom, nrms)
    rng = cell_rng("null", f_dom, nrms)
    diffs = np.empty((n_null, int(w.sum())))
    for i in range(n_null):
        a, b = make_survey_pair(base, base, DT_S, f_dom, params, rng,
                                signal_rms_ref=ref)
        diffs[i] = (b - a)[w]
    return diffs, np.sqrt(np.mean(diffs**2, axis=1))


def generate_cell_signal_diffs(
    lib: dict,
    f_dom: float,
    nrms: float,
    h: float,
    s: float,
    scales: NoiseScales,
    n_signal: int = N_SIGNAL,
) -> np.ndarray:
    """Windowed plume-present difference traces for one cell [n, n_window].

    The full 150-realization stream is generated deterministically; CNN
    splits index into it (train 0-89, val 90-109, test 110-149). The
    energy/matched grid uses the TEST block only, so every reported
    P_D/AUC - for every detector - is a held-out value on realizations
    never seen by the CNN during training.
    """
    base = lib[f"base_{int(f_dom)}"]
    mon = lib[f"mon_{int(f_dom)}_{h:g}_{s:g}"]
    w = detection_window(f_dom)
    ref = noise_reference_rms(lib, f_dom)
    params = scales.params(f_dom, nrms)
    rng = cell_rng("signal", f_dom, nrms, h, s)
    diffs = np.empty((n_signal, int(w.sum())))
    for i in range(n_signal):
        a, b = make_survey_pair(base, mon, DT_S, f_dom, params, rng,
                                signal_rms_ref=ref)
        diffs[i] = (b - a)[w]
    return diffs


def clean_template(lib: dict, f_dom: float, h: float, s: float) -> np.ndarray:
    """The cell's noise-free windowed difference signature (matched filter)."""
    w = detection_window(f_dom)
    return (lib[f"mon_{int(f_dom)}_{h:g}_{s:g}"] - lib[f"base_{int(f_dom)}"])[w]


def run_grid(
    lib: dict,
    scales: NoiseScales,
    p_fas: tuple[float, ...] = (0.05, 0.01),
) -> pd.DataFrame:
    """Run the full energy/matched/mismatched Monte Carlo grid.

    Returns the per-cell results table (one row per cell x detector):
    AUC, P_D at each P_FA (held-out test block), threshold values, and
    ensemble sizes. Nulls are shared per (NRMS, f); signal statistics
    use the test block (40 realizations) of each cell's stream.
    """
    rows = []
    for f_dom in FREQUENCIES_HZ:
        ref_template = clean_template(lib, f_dom, *REFERENCE_CELL)
        for nrms in NRMS_TARGETS:
            null_diffs, null_energy = generate_null_stats(
                lib, f_dom, nrms, scales
            )
            for h in THICKNESSES_M:
                for s in SATURATIONS:
                    sig_diffs = generate_cell_signal_diffs(
                        lib, f_dom, nrms, h, s, scales
                    )[SPLIT_TEST]
                    template = clean_template(lib, f_dom, h, s)
                    stats = {
                        "energy": (
                            np.sqrt(np.mean(sig_diffs**2, axis=1)),
                            null_energy,
                        ),
                        "matched": (
                            sig_diffs @ template / np.linalg.norm(template),
                            null_diffs @ template / np.linalg.norm(template),
                        ),
                        "mismatched": (
                            sig_diffs @ ref_template
                            / np.linalg.norm(ref_template),
                            null_diffs @ ref_template
                            / np.linalg.norm(ref_template),
                        ),
                    }
                    for det, (sig_stat, null_stat) in stats.items():
                        row = {
                            "detector": det,
                            "f_dom_hz": f_dom,
                            "nrms_target": nrms,
                            "thickness_m": h,
                            "s_co2": s,
                            "mass_kg_m2": mass_per_area_kg_m2(h, s),
                            "auc": auc_mannwhitney(sig_stat, null_stat),
                            "n_signal_test": len(sig_stat),
                            "n_null": len(null_stat),
                        }
                        for p_fa in p_fas:
                            thr = threshold_at_pfa(null_stat, p_fa)
                            row[f"threshold_pfa{p_fa:g}"] = thr
                            row[f"pd_pfa{p_fa:g}"] = detection_probability(
                                sig_stat, thr
                            )
                        rows.append(row)
    return pd.DataFrame(rows)
