"""Phase 5 tests: NRMS/predictability known answers, noise operators,
calibration.

Analytically known NRMS cases (exact closed forms, no simulation):
- identical traces: NRMS = 0;
- pure amplitude scalar g: NRMS = 200 |1 - g| / (1 + g);
- orthogonal additive component (sin vs cos over integer periods):
  NRMS = 200 eps / (1 + sqrt(1 + eps^2)) exactly;
- pure time shift of a sinusoid over integer periods:
  NRMS = 200 |sin(pi f dt_shift)| exactly.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import SEED
from src.modeling1d import ricker, synthesize, time_axis
from src.noise import (
    NoiseParams,
    achieved_null_nrms,
    apply_static_shift,
    apply_wavelet_perturbation,
    bandlimited_noise,
    calibrate_master_scale,
    make_survey_pair,
    nrms_percent,
    predictability_percent,
    rms,
)

DT = 0.0005
F30 = 30.0


def _sinusoid(f_hz: float, n_periods: int = 30) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(0.0, n_periods / f_hz, DT)
    return t, np.sin(2.0 * np.pi * f_hz * t)


# --------------------------------------------------------------------------- #
# NRMS known answers
# --------------------------------------------------------------------------- #


def test_nrms_identical_traces_is_zero() -> None:
    _, a = _sinusoid(F30)
    assert nrms_percent(a, a) == 0.0


def test_nrms_amplitude_scalar_closed_form() -> None:
    """NRMS(a, g a) = 200 |1-g| / (1+g) exactly, any signal."""
    _, a = _sinusoid(F30)
    for g in (0.8, 0.9, 1.1, 1.25, 2.0):
        expected = 200.0 * abs(1.0 - g) / (1.0 + g)
        np.testing.assert_allclose(nrms_percent(a, g * a), expected, rtol=1e-12)


def test_nrms_orthogonal_component_closed_form() -> None:
    """b = a + eps*c with c orthogonal, RMS(c) = RMS(a):
    NRMS = 200 eps / (1 + sqrt(1 + eps^2)) exactly."""
    t, a = _sinusoid(F30)
    c = np.cos(2.0 * np.pi * F30 * t)  # orthogonal over integer periods
    for eps in (0.05, 0.1, 0.3, 0.6):
        b = a + eps * c
        expected = 200.0 * eps / (1.0 + np.sqrt(1.0 + eps**2))
        np.testing.assert_allclose(nrms_percent(a, b), expected, rtol=1e-9)


def test_nrms_time_shift_closed_form() -> None:
    """Shifted sinusoid over integer periods: NRMS = 200 |sin(pi f dt)|."""
    t, a = _sinusoid(F30)
    for shift_ms in (0.5, 1.0, 2.0, 4.0):
        shift = shift_ms * 1e-3
        b = np.sin(2.0 * np.pi * F30 * (t - shift))
        expected = 200.0 * abs(np.sin(np.pi * F30 * shift))
        np.testing.assert_allclose(nrms_percent(a, b), expected, rtol=1e-9)


def test_nrms_symmetry_and_anticorrelated_limit() -> None:
    _, a = _sinusoid(F30)
    b = 0.7 * a + 0.1
    assert nrms_percent(a, b) == pytest.approx(nrms_percent(b, a), rel=1e-14)
    np.testing.assert_allclose(nrms_percent(a, -a), 200.0, rtol=1e-12)


# --------------------------------------------------------------------------- #
# Predictability
# --------------------------------------------------------------------------- #


def test_predictability_invariances() -> None:
    """PRED = 100% under amplitude scaling and static shifts (its point)."""
    t = time_axis()
    trace = synthesize(np.array([0.9]), np.array([0.3]), F30)
    assert predictability_percent(trace, 1.5 * trace) == pytest.approx(100.0, abs=1e-9)
    shifted = apply_static_shift(trace, DT, 2.0e-3)
    assert predictability_percent(trace, shifted) == pytest.approx(100.0, abs=0.1)


def test_predictability_decreases_with_noise() -> None:
    rng = np.random.default_rng(SEED)
    trace = synthesize(np.array([0.9]), np.array([0.3]), F30)
    noisy = trace + bandlimited_noise(
        len(trace), DT, 0.3 * rms(trace), rng, 6.0, 80.0
    )
    pred = predictability_percent(trace, noisy)
    assert pred < 99.0
    assert pred > 50.0


# --------------------------------------------------------------------------- #
# Operators
# --------------------------------------------------------------------------- #


def test_bandlimited_noise_rms_exact_and_band_confined() -> None:
    rng = np.random.default_rng(SEED)
    n, target = 4000, 0.123
    x = bandlimited_noise(n, DT, target, rng, 6.0, 80.0, n_traces=8)
    np.testing.assert_allclose(np.sqrt(np.mean(x**2, axis=0)), target, rtol=1e-12)
    spec = np.abs(np.fft.rfft(x, axis=0)).mean(axis=1)
    f = np.fft.rfftfreq(n, DT)
    in_band = spec[(f > 15.0) & (f < 70.0)].mean()
    out_band = spec[f > 120.0].max()
    assert out_band < 1e-10 * in_band  # FFT-domain shaping: hard band edge


def test_static_shift_measured_by_crosscorrelation() -> None:
    from src.modeling1d import time_shift_s

    trace = synthesize(np.array([0.9]), np.array([0.3]), F30)
    for shift in (0.4e-3, 1.7e-3, -2.3e-3):
        shifted = apply_static_shift(trace, DT, shift)
        measured = time_shift_s(trace, shifted, DT)
        assert abs(measured - shift) < 5e-5, f"{shift=} {measured=}"


def test_wavelet_perturbation_identity_and_effect() -> None:
    trace = synthesize(np.array([0.9]), np.array([0.3]), F30)
    same = apply_wavelet_perturbation(trace, DT, F30, 0.0, 0.0)
    np.testing.assert_allclose(same, trace, atol=1e-12 * np.abs(trace).max())
    # +df shifts the spectral peak up; phase rotation keeps energy
    pert = apply_wavelet_perturbation(trace, DT, F30, 0.05, 0.0)
    f = np.fft.rfftfreq(len(trace), DT)
    peak0 = f[int(np.argmax(np.abs(np.fft.rfft(trace))))]
    peak1 = f[int(np.argmax(np.abs(np.fft.rfft(pert))))]
    assert peak1 > peak0
    rot = apply_wavelet_perturbation(trace, DT, F30, 0.0, 30.0)
    np.testing.assert_allclose(rms(rot), rms(trace), rtol=1e-6)
    # exact closed form: a constant phase rotation phi gives
    # NRMS = 200 sin(phi/2) (energy-preserving rotation of the analytic
    # signal; derived analytically and pinned here)
    np.testing.assert_allclose(
        nrms_percent(trace, rot), 200.0 * np.sin(np.deg2rad(15.0)), rtol=1e-3
    )


def test_wavelet_perturbation_matches_repeak_ricker() -> None:
    """Applying the df filter to a Ricker must give the re-peaked Ricker."""
    t = time_axis()
    trace = synthesize(np.array([0.9]), np.array([0.5]), F30)
    pert = apply_wavelet_perturbation(trace, DT, F30, 0.10, 0.0)
    expected = synthesize(np.array([0.9]), np.array([0.5]), F30 * 1.10)
    np.testing.assert_allclose(pert, expected, atol=2e-4 * np.abs(expected).max())
    assert t.shape == trace.shape


def test_wavelet_perturbation_finite_at_large_positive_df() -> None:
    """No overflow/NaN for large +df at low f_dom (15 Hz, scale-5 case).

    The spectral-ratio exponent grows as +f^2 toward Nyquist for
    df_frac > 0 and overflowed float64 before the in-support evaluation
    fix (inf * taper(0) = NaN poisoned whole traces).
    """
    trace = synthesize(np.array([0.9]), np.array([0.3]), 15.0)
    for df in (0.10, 0.30, 0.60):
        out = apply_wavelet_perturbation(trace, DT, 15.0, df, 10.0)
        assert np.all(np.isfinite(out)), f"non-finite output at df={df}"
        assert rms(out) > 0.0


def test_survey_pair_null_without_perturbations_is_identical() -> None:
    rng = np.random.default_rng(SEED)
    trace = synthesize(np.array([0.9]), np.array([0.3]), F30)
    zero = NoiseParams().scaled(0.0)
    a, b = make_survey_pair(trace, trace, DT, F30, zero, rng)
    np.testing.assert_allclose(a, trace, atol=1e-15)
    np.testing.assert_allclose(b, trace, atol=1e-12 * np.abs(trace).max())


def test_reproducibility_same_seed_same_noise() -> None:
    trace = synthesize(np.array([0.9]), np.array([0.3]), F30)
    p = NoiseParams().scaled(1.0)
    a1, b1 = make_survey_pair(trace, trace, DT, F30, p, np.random.default_rng(7))
    a2, b2 = make_survey_pair(trace, trace, DT, F30, p, np.random.default_rng(7))
    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(b1, b2)


# --------------------------------------------------------------------------- #
# Calibration across the 10-60% target range
# --------------------------------------------------------------------------- #


def test_calibration_hits_targets_across_field_range() -> None:
    """Median achieved null NRMS within +/-2%-points of every target."""
    from src.earthmodels import build_wedge, reference_fluids

    fluids = reference_fluids()
    base = build_wedge(0.0, 0.0, fluids=fluids)
    signal = synthesize(np.array([base.t_deep_s]), np.array([base.r_deep]), F30)
    t = time_axis()
    window = (t >= base.t_deep_s - 0.1) & (t <= base.t_deep_s + 0.1)
    for target in (10.0, 30.0, 60.0):  # full table in the figure script
        scale, achieved = calibrate_master_scale(
            target, signal, DT, F30, rng_seed=SEED, window=window,
            n_realizations=60,
        )
        assert abs(achieved - target) <= 2.0, (
            f"target {target}%: achieved {achieved:.2f}% at scale {scale:.3f}"
        )
        # independent ensemble (different seed) must land near the target
        rng = np.random.default_rng(SEED + 1)
        fresh = achieved_null_nrms(
            signal, DT, F30, NoiseParams().scaled(scale), rng,
            window=window, n_realizations=120,
        )
        assert abs(float(np.median(fresh)) - target) <= 0.15 * target, (
            f"independent ensemble median {np.median(fresh):.2f}% vs {target}%"
        )