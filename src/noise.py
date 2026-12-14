"""4D noise and non-repeatability model; NRMS and predictability metrics.

All perturbations operate in the DATA DOMAIN on stored noise-free signals
(the Phase 6 compute architecture): wave-equation modeling is never
re-run per realization. Source/receiver position perturbations require
re-modeling and are therefore EXCLUDED from this module and from the
Monte Carlo chain.

Components:
- additive band-limited Gaussian noise with exact target RMS;
- per-trace static time shifts (sub-sample, frequency-domain phase ramp,
  same convention as src.modeling1d synthesis);
- per-trace amplitude scalars;
- a wavelet perturbation between baseline and monitor surveys,
  parameterized as a Ricker dominant-frequency change (Gaussian spectral
  re-weighting) plus a constant phase rotation, band-limited;
- a master-scale calibration so the null-region (no 4D signal) NRMS hits
  target levels spanning the realistic field range ~10-60% (good
  OBN-class to poor legacy-streamer repeatability).

Repeatability metrics (Kragh and Christie, 2002, The Leading Edge,
21(7), 640-647, "Seismic repeatability, normalized rms, and
predictability"):

    NRMS(%) = 200 * RMS(a - b) / (RMS(a) + RMS(b))

over a defined window (the caller supplies windowed traces), and

    PRED(%) = 100 * sum_tau phi_ab(tau)^2 /
                    sum_tau [ phi_aa(tau) * phi_bb(tau) ]

with phi the (cross-)correlations over the analysis window. NRMS is
sensitive to time shifts and amplitude scalars; predictability is
insensitive to both (their diagnostic value is in the contrast).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# --------------------------------------------------------------------------- #
# Repeatability metrics (Kragh and Christie, 2002)
# --------------------------------------------------------------------------- #


def rms(x: np.ndarray) -> float:
    """Root-mean-square of an array [same units as x]."""
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=float)))))


def nrms_percent(a: np.ndarray, b: np.ndarray) -> float:
    """NRMS repeatability metric [%], Kragh and Christie (2002).

    NRMS = 200 * RMS(a - b) / (RMS(a) + RMS(b)). Ranges from 0 (identical
    traces) through 141.4% (uncorrelated equal-energy traces, sqrt(2)*100)
    to 200% (equal traces of opposite polarity).

    Parameters
    ----------
    a, b : numpy.ndarray
        Windowed traces (1D) or sections (any shape; flattened metric).

    Returns
    -------
    float
        NRMS [%].
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = rms(a) + rms(b)
    if denom == 0.0:
        return 0.0
    return 200.0 * rms(a - b) / denom


def predictability_percent(
    a: np.ndarray, b: np.ndarray, dt_s: float = 0.0005,
    max_lag_s: float = 0.025,
) -> float:
    """Predictability metric [%], Kragh and Christie (2002).

    PRED = 100 * sum(phi_ab^2) / sum(phi_aa * phi_bb), with the
    correlation sums restricted to lags |tau| <= max_lag_s.

    The lag restriction is ESSENTIAL, not cosmetic: summed over ALL lags
    the two sums are identical by Parseval's theorem
    (sum_tau phi_ab^2 = integral |A|^2 |B|^2 df = sum_tau phi_aa phi_bb),
    so the unwindowed metric is identically 100% for any pair of traces.
    Kragh and Christie's metric discriminates precisely because the
    sums run over a finite correlation-lag window. 100% for traces
    differing only by an amplitude scalar; insensitive to small static
    shifts; decreases with additive noise. NOTE: the windowed metric is
    NOT bounded by 100% (mild exceedance is possible; checked numerically) and
    the +/-25 ms default lag half-window is THIS STUDY'S parameter
    choice - the literature documents the lag count as an unstandardized
    parameter, not a K&C-prescribed value (reported as such in the
    manuscript).

    Parameters
    ----------
    a, b : numpy.ndarray
        Windowed traces (1D).
    dt_s : float, optional
        Sample interval [s].
    max_lag_s : float, optional
        Correlation-lag half-window [s] (default 25 ms).

    Returns
    -------
    float
        Predictability [%].
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    n = len(a)
    phi_ab = np.correlate(a, b, mode="full")
    phi_aa = np.correlate(a, a, mode="full")
    phi_bb = np.correlate(b, b, mode="full")
    lags = np.arange(-(n - 1), n)
    keep = np.abs(lags) * dt_s <= max_lag_s
    denom = float(np.sum(phi_aa[keep] * phi_bb[keep]))
    if denom == 0.0:
        return 0.0
    return 100.0 * float(np.sum(phi_ab[keep] ** 2)) / denom


# --------------------------------------------------------------------------- #
# Noise and non-repeatability operators (data domain)
# --------------------------------------------------------------------------- #


def bandlimited_noise(
    n_samples: int,
    dt_s: float,
    rms_target: float,
    rng: np.random.Generator,
    f_lo_hz: float,
    f_hi_hz: float,
    n_traces: int = 1,
    spectral_exp: float = 0.0,
) -> np.ndarray:
    """Gaussian noise band-limited to [f_lo, f_hi] with EXACT target RMS.

    White Gaussian noise is shaped in the frequency domain by a boxcar
    band with raised-cosine edges (10% of band width per edge), then
    rescaled so each trace's RMS equals ``rms_target`` exactly. The
    band edges and the flat in-band spectrum are the baseline noise
    model; ``spectral_exp`` tilts the in-band amplitude spectrum as
    (f / f_center)^spectral_exp (the Phase 7 spectral-shape axis:
    -1 = red/low-frequency-weighted, +1 = blue/high-frequency-weighted;
    0 = flat, bit-identical to the pre-Phase-7 behavior).

    Parameters
    ----------
    n_samples : int
        Trace length [samples].
    dt_s : float
        Sample interval [s].
    rms_target : float
        Target RMS amplitude per trace [trace units].
    rng : numpy.random.Generator
        Seeded generator (for reproducibility).
    f_lo_hz, f_hi_hz : float
        Band edges [Hz].
    n_traces : int, optional
        Number of independent traces.

    Returns
    -------
    numpy.ndarray
        Noise, shape (n_samples, n_traces) (squeezed to 1D if n_traces=1).
    """
    nyquist = 0.5 / dt_s
    if not 0.0 <= f_lo_hz < f_hi_hz <= nyquist:
        raise ValueError(
            f"noise band [{f_lo_hz}, {f_hi_hz}] Hz must satisfy "
            f"0 <= f_lo < f_hi <= Nyquist ({nyquist:.0f} Hz)"
        )
    f = np.fft.rfftfreq(n_samples, dt_s)
    width = f_hi_hz - f_lo_hz
    edge = 0.1 * width
    taper = np.zeros_like(f)
    flat = (f >= f_lo_hz + edge) & (f <= f_hi_hz - edge)
    taper[flat] = 1.0
    lo_ramp = (f >= f_lo_hz) & (f < f_lo_hz + edge)
    taper[lo_ramp] = 0.5 * (1 - np.cos(np.pi * (f[lo_ramp] - f_lo_hz) / edge))
    hi_ramp = (f > f_hi_hz - edge) & (f <= f_hi_hz)
    taper[hi_ramp] = 0.5 * (1 + np.cos(np.pi * (f[hi_ramp] - (f_hi_hz - edge)) / edge))

    if spectral_exp != 0.0:
        f_center = 0.5 * (f_lo_hz + f_hi_hz)
        tilt = np.ones_like(f)
        pos = f > 0.0
        tilt[pos] = (f[pos] / f_center) ** spectral_exp
        taper = taper * tilt
    white = rng.standard_normal((n_samples, n_traces))
    shaped = np.fft.irfft(np.fft.rfft(white, axis=0) * taper[:, None], n_samples, axis=0)
    current = np.sqrt(np.mean(shaped**2, axis=0, keepdims=True))
    current[current == 0.0] = 1.0
    out = shaped * (rms_target / current)
    return out[:, 0] if n_traces == 1 else out


def apply_static_shift(
    traces: np.ndarray, dt_s: float, shifts_s: np.ndarray | float
) -> np.ndarray:
    """Delay traces by per-trace static shifts (sub-sample, periodic FFT).

    Positive shift delays the trace (consistent with src.modeling1d:
    multiplication by exp(-2 pi i f shift) under numpy's FFT kernel).
    The construction is circular; callers keep events away from trace
    edges (enforced upstream by the Phase 3 synthesis guard).

    Parameters
    ----------
    traces : numpy.ndarray
        Shape (n_samples,) or (n_samples, n_traces).
    dt_s : float
        Sample interval [s].
    shifts_s : array_like
        Scalar or per-trace shifts [s].

    Returns
    -------
    numpy.ndarray
        Shifted traces, same shape.
    """
    x = np.asarray(traces, dtype=float)
    one_d = x.ndim == 1
    if one_d:
        x = x[:, None]
    shifts = np.broadcast_to(np.asarray(shifts_s, dtype=float), (x.shape[1],))
    f = np.fft.rfftfreq(x.shape[0], dt_s)
    phase = np.exp(-2j * np.pi * f[:, None] * shifts[None, :])
    out = np.fft.irfft(np.fft.rfft(x, axis=0) * phase, x.shape[0], axis=0)
    return out[:, 0] if one_d else out


def apply_wavelet_perturbation(
    traces: np.ndarray,
    dt_s: float,
    f_dom_hz: float,
    df_frac: float,
    phase_deg: float,
) -> np.ndarray:
    """Survey-wide wavelet perturbation: dominant-frequency change + phase.

    Models the monitor survey's effective wavelet as a Ricker with
    dominant frequency f_d' = f_d (1 + df_frac) and a constant phase
    rotation. The applied filter is the analytic Ricker spectral ratio

        F(f) = (f_d / f_d')^3 * exp(-f^2 (1/f_d'^2 - 1/f_d^2))

    times a constant phase rotation, tapered to zero above 3.5 f_d: the
    ratio DIVERGES at high f for f_d' > f_d (positive df_frac boosts the
    high-frequency tail; checked numerically, e.g. ratio ~1.7e3 at 200 Hz for
    df = +0.10) while signal energy there is negligible (~0.1% of peak),
    so the taper truncates a physically irrelevant boost.

    Parameters
    ----------
    traces : numpy.ndarray
        Shape (n_samples,) or (n_samples, n_traces).
    dt_s : float
        Sample interval [s].
    f_dom_hz : float
        Nominal (baseline) Ricker dominant frequency [Hz].
    df_frac : float
        Fractional dominant-frequency change [-] (e.g. 0.03 = +3%).
    phase_deg : float
        Constant phase rotation [degrees].

    Returns
    -------
    numpy.ndarray
        Perturbed traces, same shape. df_frac = 0 and phase_deg = 0 is
        the identity to machine precision.
    """
    x = np.asarray(traces, dtype=float)
    if df_frac == 0.0 and phase_deg == 0.0:
        return x.copy()  # exact identity (skip the band-edge taper)
    one_d = x.ndim == 1
    if one_d:
        x = x[:, None]
    n = x.shape[0]
    f = np.fft.rfftfreq(n, dt_s)
    f_new = f_dom_hz * (1.0 + df_frac)
    f_cut = 3.5 * f_dom_hz
    taper = np.ones_like(f)
    ramp = (f >= f_cut) & (f <= 1.2 * f_cut)
    taper[ramp] = 0.5 * (1 + np.cos(np.pi * (f[ramp] - f_cut) / (0.2 * f_cut)))
    taper[f > 1.2 * f_cut] = 0.0
    # Evaluate the ratio ONLY inside the taper support: for df_frac > 0
    # the exponent grows as +f^2 toward Nyquist and overflows float64
    # (exp(>709)) for large df at low f_dom - the resulting inf * 0 = NaN
    # silently poisoned whole traces at 15 Hz, master scale >= 5
    # (seen in Phase 6 runs). Within the support (f <= 4.2 f_dom) the
    # exponent is O(10) and safe for every study parameter.
    support = taper > 0.0
    ratio = np.zeros_like(f)
    ratio[support] = (f_dom_hz / f_new) ** 3 * np.exp(
        -(f[support] ** 2) * (1.0 / f_new**2 - 1.0 / f_dom_hz**2)
    )
    # Constant phase rotation: multiply positive frequencies by e^{-i phi}
    # (a rotation of the analytic signal; -i sign pairs with the forward
    # kernel so that +90 deg turns a peak into a trailing zero crossing).
    phase = np.exp(-1j * np.deg2rad(phase_deg))
    spec = np.fft.rfft(x, axis=0) * (ratio * taper)[:, None] * phase
    out = np.fft.irfft(spec, n, axis=0)
    return out[:, 0] if one_d else out


# --------------------------------------------------------------------------- #
# Combined non-repeatability model and calibration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NoiseParams:
    """Non-repeatability parameter set (all magnitudes at master scale 1).

    The MIX below is a modeling choice (varied in Phase 7):
    at master scale s the individual magnitudes are s times these. The
    defaults are chosen so each component contributes the same order of
    NRMS at small s.

    Attributes
    ----------
    sigma_shift_s : float
        Std of per-trace static time shifts [s].
    sigma_amp : float
        Std of per-trace relative amplitude perturbations [-].
    df_frac : float
        Survey-wide wavelet dominant-frequency change [-] (sign drawn
        randomly per realization).
    phase_deg : float
        Survey-wide wavelet phase rotation [deg] (sign drawn randomly).
    noise_rel_rms : float
        Additive band-limited noise RMS per survey, relative to the RMS
        of the noise-free baseline in the analysis window [-].
    f_lo_hz, f_hi_hz : float
        Additive-noise band [Hz].
    noise_spectral_exp : float
        In-band spectral tilt exponent (0 = flat baseline; Phase 7 axis).
    """

    sigma_shift_s: float = 0.5e-3
    sigma_amp: float = 0.03
    df_frac: float = 0.02
    phase_deg: float = 3.0
    noise_rel_rms: float = 0.03
    f_lo_hz: float = 6.0
    f_hi_hz: float = 80.0
    noise_spectral_exp: float = 0.0

    def scaled(self, s: float) -> "NoiseParams":
        """Return the parameter set at master scale ``s``."""
        return replace(
            self,
            sigma_shift_s=self.sigma_shift_s * s,
            sigma_amp=self.sigma_amp * s,
            df_frac=self.df_frac * s,
            phase_deg=self.phase_deg * s,
            noise_rel_rms=self.noise_rel_rms * s,
        )


def make_survey_pair(
    signal_base: np.ndarray,
    signal_mon: np.ndarray,
    dt_s: float,
    f_dom_hz: float,
    params: NoiseParams,
    rng: np.random.Generator,
    signal_rms_ref: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build one noisy (baseline, monitor) realization in the data domain.

    baseline = signal_base + n_b
    monitor  = Shift(Scale(WaveletPerturb(signal_mon))) + n_m

    with independent additive noise n_b, n_m of equal RMS, per-trace
    shifts ~ N(0, sigma_shift), per-trace scalars ~ 1 + N(0, sigma_amp),
    and a survey-wide wavelet perturbation whose SIGNS are drawn per
    realization (magnitudes fixed by ``params``).

    Parameters
    ----------
    signal_base, signal_mon : numpy.ndarray
        Noise-free stored signals, shape (n_samples,) or
        (n_samples, n_traces). Pass the same array twice for a null
        (no-plume) realization.
    dt_s : float
        Sample interval [s].
    f_dom_hz : float
        Survey wavelet dominant frequency [Hz].
    params : NoiseParams
        Perturbation magnitudes.
    rng : numpy.random.Generator
        Seeded generator.
    signal_rms_ref : float, optional
        Reference RMS for the additive-noise level; defaults to the RMS
        of ``signal_base`` (callers pass the analysis-window RMS so the
        noise level does not depend on trace padding).

    Returns
    -------
    (baseline, monitor) : tuple of numpy.ndarray
        Noisy surveys, same shape as the inputs.
    """
    base = np.asarray(signal_base, dtype=float)
    mon = np.asarray(signal_mon, dtype=float)
    one_d = base.ndim == 1
    n = base.shape[0]
    n_traces = 1 if one_d else base.shape[1]
    ref = rms(base) if signal_rms_ref is None else float(signal_rms_ref)

    # survey-wide wavelet perturbation (random signs per realization)
    sign_df = rng.choice((-1.0, 1.0))
    sign_ph = rng.choice((-1.0, 1.0))
    mon_p = apply_wavelet_perturbation(
        mon, dt_s, f_dom_hz, sign_df * params.df_frac, sign_ph * params.phase_deg
    )
    # per-trace amplitude scalars and static shifts
    scalars = 1.0 + params.sigma_amp * rng.standard_normal(n_traces)
    shifts = params.sigma_shift_s * rng.standard_normal(n_traces)
    if one_d:
        mon_p = mon_p * scalars[0]
    else:
        mon_p = mon_p * scalars[None, :]
    mon_p = apply_static_shift(mon_p, dt_s, shifts if not one_d else shifts[0])
    # independent additive noise on both surveys
    noise_rms = params.noise_rel_rms * ref
    n_b = bandlimited_noise(n, dt_s, noise_rms, rng, params.f_lo_hz,
                            params.f_hi_hz, n_traces,
                            spectral_exp=params.noise_spectral_exp)
    n_m = bandlimited_noise(n, dt_s, noise_rms, rng, params.f_lo_hz,
                            params.f_hi_hz, n_traces,
                            spectral_exp=params.noise_spectral_exp)
    return base + n_b, mon_p + n_m


def achieved_null_nrms(
    signal: np.ndarray,
    dt_s: float,
    f_dom_hz: float,
    params: NoiseParams,
    rng: np.random.Generator,
    window: np.ndarray | None = None,
    n_realizations: int = 100,
) -> np.ndarray:
    """NRMS of null (no 4D signal) realizations under the given params.

    Parameters
    ----------
    signal : numpy.ndarray
        Noise-free signal trace (1D) used for both surveys (null case).
    dt_s, f_dom_hz : float
        Sampling [s] and wavelet dominant frequency [Hz].
    params : NoiseParams
        Perturbation magnitudes.
    rng : numpy.random.Generator
        Seeded generator.
    window : numpy.ndarray of bool, optional
        Analysis-window mask (defaults to the full trace).
    n_realizations : int, optional
        Ensemble size.

    Returns
    -------
    numpy.ndarray
        Achieved NRMS [%] per realization, shape (n_realizations,).
    """
    w = np.ones(signal.shape[0], dtype=bool) if window is None else window
    ref = rms(np.asarray(signal)[w])
    out = np.empty(n_realizations)
    for i in range(n_realizations):
        a, b = make_survey_pair(
            signal, signal, dt_s, f_dom_hz, params, rng, signal_rms_ref=ref
        )
        out[i] = nrms_percent(a[w], b[w])
    return out


def calibrate_master_scale(
    target_nrms_percent: float,
    signal: np.ndarray,
    dt_s: float,
    f_dom_hz: float,
    rng_seed: int,
    base_params: NoiseParams = NoiseParams(),
    window: np.ndarray | None = None,
    n_realizations: int = 100,
    tol_percent: float = 1.0,
    max_iter: int = 40,
) -> tuple[float, float]:
    """Solve for the master scale that achieves a target null-region NRMS.

    Bisection on the master scale s (NRMS is monotone increasing in s):
    the objective is the MEDIAN achieved NRMS over a fixed-seed
    realization ensemble, so the solve is deterministic.

    Parameters
    ----------
    target_nrms_percent : float
        Target NRMS [%] (study range 10-60).
    signal : numpy.ndarray
        Noise-free 1D reference trace (null case).
    dt_s, f_dom_hz : float
        Sampling [s] and wavelet dominant frequency [Hz].
    rng_seed : int
        Seed for the calibration ensembles (same seed per iteration so
        the bisection objective is a deterministic function of s).
    base_params : NoiseParams, optional
        Unit-mix parameter set scaled by s.
    window : numpy.ndarray of bool, optional
        Analysis window.
    n_realizations : int, optional
        Ensemble size per iteration.
    tol_percent : float, optional
        Convergence tolerance on the median NRMS [%-points].
    max_iter : int, optional
        Bisection iteration cap.

    Returns
    -------
    (scale, achieved_median) : tuple of float
        Calibrated master scale and its median achieved NRMS [%].
    """

    def median_nrms(s: float) -> float:
        rng = np.random.default_rng(rng_seed)
        vals = achieved_null_nrms(
            signal, dt_s, f_dom_hz, base_params.scaled(s), rng,
            window=window, n_realizations=n_realizations,
        )
        return float(np.median(vals))

    lo, hi = 0.0, 1.0
    while median_nrms(hi) < target_nrms_percent:
        hi *= 2.0
        if hi > 1e3:
            raise RuntimeError("calibration failed to bracket the target")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        val = median_nrms(mid)
        if abs(val - target_nrms_percent) <= tol_percent:
            return mid, val
        if val < target_nrms_percent:
            lo = mid
        else:
            hi = mid
    mid = 0.5 * (lo + hi)
    return mid, median_nrms(mid)
