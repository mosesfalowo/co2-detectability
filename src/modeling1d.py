"""1D convolutional modeling: Ricker wavelet, exact-time synthesis, tuning
and 4D wedge attributes (Phase 3).

Conventions (stated once here and used everywhere)
--------------------------------------------------
- Ricker wavelet (dominant frequency f_d, zero phase):
      w(t) = (1 - 2 pi^2 f_d^2 t^2) exp(-pi^2 f_d^2 t^2)
  Its amplitude spectrum peaks at f_d:
      W(f) = (2 / sqrt(pi)) * (f^2 / f_d^3) * exp(-f^2 / f_d^2)
  (continuous Fourier transform with kernel exp(-2 pi i f t); W is real
  and nonnegative because w is zero-phase and symmetric).
- Polarity: SEG positive standard - an increase in acoustic impedance
  downward produces a POSITIVE reflection amplitude (a peak in a
  zero-phase wavelet). Reference: Sheriff, Encyclopedic Dictionary of
  Applied Geophysics, 4th ed., SEG, polarity entry.
- Fourier transform: as implemented by numpy.fft - forward DFT kernel
  exp(-2 pi i m n / N) with no scaling, inverse kernel
  exp(+2 pi i m n / N) scaled by 1/N (numpy's default "backward"
  normalization). Synthesis multiplies the analytic wavelet spectrum by
  exp(-2 pi i f t_k) phase terms, i.e. a delay by t_k, consistent with
  that forward-kernel sign.

Tuning theory anchors
---------------------
For a thin bed bounded by equal-magnitude, opposite-polarity reflections
(this study's CO2 wedge), the composite amplitude maximizes when the bed's
two-way time separation equals the peak-to-trough time of the wavelet
(Kallweit and Wood, 1982, Geophysics 47(7); Widess, 1973, Geophysics
38(6)). For the Ricker wavelet the peak-to-trough time is

    T_pt = sqrt(6) / (2 pi f_d)

(side-lobe extrema of w at t = +/- sqrt(3/2)/(pi f_d)). The classical
lambda/4 rule (two-way time 1/(2 f_d)) overestimates this by a factor
pi/sqrt(6) ~ 1.28 and is treated as the approximation it is; both are
overlaid in figure F4.

Definitional caveat (verified against the original texts in
Phase 3): the ~28% over-prediction holds when the dominant frequency f_d
is defined as the SPECTRAL PEAK (this study's convention, stated above).
Widess (1973) builds his lambda from the wavelet's time-domain
predominant period (trough-to-trough = sqrt(6)/(pi f_d) for a Ricker),
under which lambda/4 equals the peak-to-trough time exactly and there is
no discrepancy. The two statements are consistent; only the frequency
definition differs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.earthmodels import Wedge1D, build_wedge, reference_fluids

WAVELET_FREQUENCIES_HZ: tuple[float, ...] = (15.0, 30.0, 45.0)
"""Study wavelet dominant frequencies [Hz]; 30 Hz is the primary case."""

DT_S: float = 0.0005
"""Trace sample interval [s] (0.5 ms)."""

T_START_S: float = 0.5
"""Trace start time [s] (two-way)."""

N_SAMPLES: int = 1600
"""Trace length in samples (0.5 s to 1.3 s at 0.5 ms)."""


def time_axis(
    t_start: float = T_START_S, n: int = N_SAMPLES, dt: float = DT_S
) -> np.ndarray:
    """Two-way time axis [s] of the standard study trace."""
    return t_start + dt * np.arange(n)


def ricker(t_s: np.ndarray | float, f_dom_hz: float) -> np.ndarray:
    """Zero-phase Ricker wavelet w(t) (formula in the module docstring).

    Parameters
    ----------
    t_s : array_like
        Time relative to the wavelet center [s].
    f_dom_hz : float
        Dominant (spectral-peak) frequency [Hz].

    Returns
    -------
    numpy.ndarray
        Wavelet amplitude [-] (peak value 1 at t = 0).
    """
    a = (np.pi * f_dom_hz * np.asarray(t_s, dtype=float)) ** 2
    return np.asarray((1.0 - 2.0 * a) * np.exp(-a))


def ricker_spectrum(f_hz: np.ndarray, f_dom_hz: float) -> np.ndarray:
    """Analytic Ricker amplitude spectrum W(f) (module docstring formula).

    Parameters
    ----------
    f_hz : numpy.ndarray
        Frequency axis [Hz] (nonnegative).
    f_dom_hz : float
        Dominant frequency [Hz].

    Returns
    -------
    numpy.ndarray
        Real, nonnegative spectrum [s] (continuous-FT units).
    """
    f = np.asarray(f_hz, dtype=float)
    return (
        2.0
        / np.sqrt(np.pi)
        * (f**2 / f_dom_hz**3)
        * np.exp(-((f / f_dom_hz) ** 2))
    )


def ricker_tuning_time_s(f_dom_hz: float) -> float:
    """Ricker-specific tuning two-way time T_pt = sqrt(6)/(2 pi f_d) [s].

    Peak-to-trough time of the Ricker wavelet; the tuning separation for
    an equal-magnitude opposite-polarity reflection pair (Kallweit and
    Wood, 1982; module docstring).
    """
    return np.sqrt(6.0) / (2.0 * np.pi * f_dom_hz)


def quarter_wavelength_time_s(f_dom_hz: float) -> float:
    """Classical lambda/4 tuning prediction in two-way time: 1/(2 f_d) [s].

    A bed of thickness lambda/4 = v/(4 f_d) has two-way time
    2 (lambda/4) / v = 1/(2 f_d). Approximation only (module docstring).
    """
    return 1.0 / (2.0 * f_dom_hz)


def synthesize(
    reflector_times_s: np.ndarray,
    reflector_coeffs: np.ndarray,
    f_dom_hz: float,
    t_start: float = T_START_S,
    n: int = N_SAMPLES,
    dt: float = DT_S,
) -> np.ndarray:
    """Synthesize a zero-phase trace with EXACT (sub-sample) spike times.

    Frequency-domain construction: the trace spectrum is the analytic
    Ricker spectrum times sum_k r_k exp(-2 pi i f (t_k - t_start)),
    inverted with numpy.fft.irfft (conventions in the module docstring).
    This avoids quantizing reflector times to the sample grid, which
    would corrupt tuning curves.

    Parameters
    ----------
    reflector_times_s : numpy.ndarray
        Two-way times of the reflectivity spikes [s].
    reflector_coeffs : numpy.ndarray
        Reflection coefficients [-] (same length as the times).
    f_dom_hz : float
        Ricker dominant frequency [Hz].
    t_start, n, dt : float, int, float, optional
        Trace start [s], length [samples], sample interval [s].

    Returns
    -------
    numpy.ndarray
        Trace samples on `time_axis(t_start, n, dt)` [-].
    """
    t_k = np.asarray(reflector_times_s, dtype=float)
    r_k = np.asarray(reflector_coeffs, dtype=float)
    # Guard against circular wraparound: the construction is periodic with
    # period n*dt, so a wavelet whose support crosses a trace edge would
    # silently wrap to the other end.
    margin = 1.5 / f_dom_hz
    if np.any(t_k - margin < t_start) or np.any(
        t_k + margin > t_start + n * dt
    ):
        raise ValueError(
            "reflector wavelet support extends past the trace edge; "
            "energy would wrap around (extend the trace or move the event)"
        )
    f = np.fft.rfftfreq(n, dt)
    phase = np.exp(-2j * np.pi * f[:, None] * (t_k - t_start)[None, :])
    spectrum = ricker_spectrum(f, f_dom_hz) * (phase @ r_k) / dt
    return np.fft.irfft(spectrum, n)


# --------------------------------------------------------------------------- #
# Tuning analysis
# --------------------------------------------------------------------------- #


def wedge_window_amplitude(trace: np.ndarray, t: np.ndarray,
                           t_top_s: float, f_dom_hz: float) -> float:
    """Max |amplitude| in a window around the wedge response.

    Window: one wavelet breadth before the layer top to one breadth after
    the deepest possible base. Breadth 1.2/f_d: the full Ricker amplitude
    |w| has decayed to ~2e-5 of its peak at |t| = 1.2/f_d (the polynomial
    factor matters: |w(1/f_d)| is ~1e-3, not the 5e-5 of the Gaussian
    envelope alone). The 75 ms base allowance covers the deepest study
    base: 2 h_max / min_S v_CO2 = 100 m / 1405.9 m/s = 71.1 ms (Reuss
    velocity minimum at S ~ 0.77). The window stays clear of the deep
    reference reflector for all study frequencies (unit-tested).
    """
    breadth = 1.2 / f_dom_hz
    mask = (t >= t_top_s - breadth) & (t <= t_top_s + 0.075 + breadth)
    return float(np.max(np.abs(trace[mask])))


def tuning_curve(
    thicknesses_m: np.ndarray,
    s_co2: float,
    f_dom_hz: float,
    mixing_law: str = "reuss",
    fluids: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Composite wedge amplitude vs thickness (top/base reflections only).

    Parameters
    ----------
    thicknesses_m : numpy.ndarray
        CO2 layer thicknesses [m].
    s_co2 : float
        CO2 saturation [-].
    f_dom_hz : float
        Ricker dominant frequency [Hz].
    mixing_law : str, optional
        Fluid mixing law (default 'reuss').
    fluids : dict, optional
        Precomputed reference fluids.

    Returns
    -------
    pandas.DataFrame
        Columns: thickness_m, amplitude (max |trace|), t_top_s, t_base_s.
    """
    if fluids is None:
        fluids = reference_fluids()
    t = time_axis()
    rows = []
    for h in thicknesses_m:
        w = build_wedge(float(h), s_co2, mixing_law, fluids=fluids)
        trace = synthesize(
            np.array([w.t_top_s, w.t_base_s]),
            np.array([w.r_top, w.r_base]),
            f_dom_hz,
        )
        rows.append(
            {
                "thickness_m": float(h),
                "amplitude": wedge_window_amplitude(trace, t, w.t_top_s, f_dom_hz),
                "t_top_s": w.t_top_s,
                "t_base_s": w.t_base_s,
            }
        )
    return pd.DataFrame(rows)


def measure_tuning_thickness_m(curve: pd.DataFrame) -> float:
    """Thickness at the tuning-curve amplitude maximum [m].

    Sub-grid refinement by parabolic interpolation through the discrete
    maximum and its neighbors.
    """
    i = int(curve["amplitude"].idxmax())
    if i == 0 or i == len(curve) - 1:
        return float(curve["thickness_m"].iloc[i])
    h = curve["thickness_m"].to_numpy()
    a = curve["amplitude"].to_numpy()
    denom = a[i - 1] - 2.0 * a[i] + a[i + 1]
    if denom == 0.0:
        return float(h[i])
    delta = 0.5 * (a[i - 1] - a[i + 1]) / denom
    return float(h[i] + delta * (h[i + 1] - h[i]))


# --------------------------------------------------------------------------- #
# 4D attributes (monitor minus baseline)
# --------------------------------------------------------------------------- #


def time_shift_s(
    a: np.ndarray,
    b: np.ndarray,
    dt: float,
    max_lag_s: float = 0.04,
) -> float:
    """Time shift of trace `b` relative to `a` by cross-correlation [s].

    Positive value: `b` is delayed relative to `a`. The integer-lag
    cross-correlation peak is refined to sub-sample precision by
    parabolic interpolation through the peak and its two neighbors.

    The default 40 ms search range covers the study's largest push-down
    (23.6 ms at h = 50 m, S ~ 0.77 - the Reuss velocity minimum is at
    interior saturation, not S = 1) with margin; a 20 ms cap was observed
    to clamp the correlation peak at the boundary and bias the largest
    shifts.

    Parameters
    ----------
    a, b : numpy.ndarray
        Equal-length windowed traces.
    dt : float
        Sample interval [s].
    max_lag_s : float, optional
        Maximum |lag| searched [s].

    Returns
    -------
    float
        Sub-sample time shift [s].
    """
    n = len(a)
    max_lag = int(round(max_lag_s / dt))
    lags = np.arange(-max_lag, max_lag + 1)
    cc = np.array(
        [
            float(
                np.dot(a[max(0, -k): n - max(0, k)], b[max(0, k): n + min(0, k)])
            )
            for k in lags
        ]
    )
    i = int(np.argmax(cc))
    if 0 < i < len(cc) - 1:
        denom = cc[i - 1] - 2.0 * cc[i] + cc[i + 1]
        delta = 0.5 * (cc[i - 1] - cc[i + 1]) / denom if denom != 0.0 else 0.0
    else:
        delta = 0.0
    return float((lags[i] + delta) * dt)


def wedge_4d_attributes(
    thicknesses_m: np.ndarray,
    saturations: np.ndarray,
    f_dom_hz: float,
    mixing_law: str = "reuss",
    fluids: dict[str, float] | None = None,
) -> pd.DataFrame:
    """4D wedge attributes over a (thickness x saturation) grid.

    For each cell: synthesize baseline (no CO2) and monitor traces
    INCLUDING the deep reference reflector; compute the difference trace
    (monitor - baseline) and extract:
    - difference amplitude metrics (max |d|, RMS) in the wedge window;
    - measured push-down of the deep reflector (cross-correlation of a
      window around the deep arrival) vs the analytic value
      2 h (1/v_CO2 - 1/v_brine).

    Returns
    -------
    pandas.DataFrame
        One row per (thickness, saturation) with all attributes (SI).
    """
    if fluids is None:
        fluids = reference_fluids()
    t = time_axis()
    base = build_wedge(0.0, 0.0, mixing_law, fluids=fluids)
    trace_base = synthesize(
        np.array([base.t_deep_s]), np.array([base.r_deep]), f_dom_hz
    )
    # Window breadth 1.2/f_d (full Ricker amplitude ~2e-5 of peak there):
    # keeps the deep-reflector correlation window clear of the wedge-base
    # response even at 15 Hz and the maximum 50 m thickness. Tightest
    # margin in the system: at 45 Hz the pushed-down monitor event ends
    # ~3 ms inside the window end (23.6 ms max push-down < 26.7 ms
    # breadth); revisit if frequencies above 45 Hz are ever added.
    breadth = 1.2 / f_dom_hz
    deep_mask = (t >= base.t_deep_s - breadth) & (t <= base.t_deep_s + 2.0 * breadth)
    rows = []
    for s in saturations:
        for h in thicknesses_m:
            w = build_wedge(float(h), float(s), mixing_law, fluids=fluids)
            trace_mon = synthesize(
                np.array([w.t_top_s, w.t_base_s, w.t_deep_s]),
                np.array([w.r_top, w.r_base, w.r_deep]),
                f_dom_hz,
            )
            diff = trace_mon - trace_base
            wedge_mask = (t >= w.t_top_s - breadth) & (t <= w.t_base_s + breadth)
            # Wedge and deep windows are disjoint for every study frequency
            # and thickness (Z_DEEP_M chosen for this; unit-tested), so the
            # difference amplitude is wedge-only signal.
            pushdown_meas = time_shift_s(
                trace_base[deep_mask], trace_mon[deep_mask], DT_S
            )
            rows.append(
                {
                    "mixing_law": mixing_law,
                    "f_dom_hz": f_dom_hz,
                    "thickness_m": float(h),
                    "s_co2": float(s),
                    "diff_amp_max": float(np.max(np.abs(diff[wedge_mask]))),
                    "diff_amp_rms": float(np.sqrt(np.mean(diff[wedge_mask] ** 2))),
                    "pushdown_measured_s": pushdown_meas,
                    "pushdown_analytic_s": w.pushdown_s,
                    "r_top": w.r_top,
                }
            )
    return pd.DataFrame(rows)
