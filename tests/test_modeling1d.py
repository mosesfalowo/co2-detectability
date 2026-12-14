"""Phase 3 tests: wedge models, Ricker synthesis, tuning, push-down.

Phase 3 checks:
- tuning thickness vs the lambda/4 prediction, treating lambda/4 as an
  approximation: the pass criterion is agreement within ~10% of the
  WAVELET-SPECIFIC expected value (Ricker peak-to-trough time
  sqrt(6)/(2 pi f_d); Kallweit and Wood 1982, Widess 1973), with the
  lambda/4 deviation reported;
- push-down scales with thickness and velocity change as predicted
  analytically (second known-answer validation).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.earthmodels import (
    THICKNESS_MAX_M,
    Z_DEEP_M,
    Z_TOP_M,
    build_wedge,
    reference_fluids,
    sand_layer,
)
from src.modeling1d import (
    DT_S,
    WAVELET_FREQUENCIES_HZ,
    measure_tuning_thickness_m,
    quarter_wavelength_time_s,
    ricker,
    ricker_spectrum,
    ricker_tuning_time_s,
    synthesize,
    time_axis,
    tuning_curve,
    wedge_4d_attributes,
)
from src.rockphysics import UTSIRA_SAND

FLUIDS = reference_fluids()


# --------------------------------------------------------------------------- #
# Wavelet and synthesis known answers
# --------------------------------------------------------------------------- #


def test_ricker_unit_peak_symmetry_zero_mean() -> None:
    """w(0) = 1, even symmetry, and (numerically) zero mean."""
    t = np.linspace(-0.2, 0.2, 4001)
    w = ricker(t, 30.0)
    assert float(ricker(0.0, 30.0)) == 1.0
    np.testing.assert_allclose(w, w[::-1], atol=1e-15)
    assert abs(float(np.trapezoid(w, t))) < 1e-12


def test_ricker_spectrum_peaks_at_dominant_frequency() -> None:
    """The amplitude spectrum must peak at f_d (analytic and via FFT)."""
    f = np.linspace(1.0, 120.0, 4000)
    for f_dom in WAVELET_FREQUENCIES_HZ:
        spec = ricker_spectrum(f, f_dom)
        assert abs(f[int(np.argmax(spec))] - f_dom) < 0.1
    # cross-check analytic spectrum against numpy FFT of the sampled wavelet
    dt = 1e-4
    t = np.arange(-2.0, 2.0, dt)
    w = ricker(t, 30.0)
    fft_f = np.fft.rfftfreq(len(t), dt)
    fft_amp = np.abs(np.fft.rfft(w)) * dt  # continuous-FT scaling
    np.testing.assert_allclose(
        fft_amp[fft_f < 150.0],
        ricker_spectrum(fft_f[fft_f < 150.0], 30.0),
        atol=2e-6,
    )


def test_synthesis_single_spike_known_answer() -> None:
    """A single spike must synthesize to r * ricker(t - t_k) exactly."""
    t = time_axis()
    for f_dom in WAVELET_FREQUENCIES_HZ:
        trace = synthesize(np.array([0.9]), np.array([0.5]), f_dom)
        expected = 0.5 * ricker(t - 0.9, f_dom)
        np.testing.assert_allclose(trace, expected, atol=1e-9)


def test_polarity_seg_positive_standard() -> None:
    """Impedance increase downward -> positive (peak) amplitude at t_k."""
    t = time_axis()
    trace = synthesize(np.array([0.9]), np.array([0.2]), 30.0)
    i_peak = int(np.argmax(trace))
    assert trace[i_peak] > 0.0
    assert abs(t[i_peak] - 0.9) <= DT_S
    # The deep reflector (brine sand over stiffer consolidated sand) must
    # therefore be a peak, and the CO2-layer top a trough.
    w = build_wedge(20.0, 0.8, fluids=FLUIDS)
    assert w.r_deep > 0.0
    assert w.r_top < 0.0
    assert w.r_base == pytest.approx(-w.r_top, rel=1e-12)


# --------------------------------------------------------------------------- #
# Tuning (Phase 3 check 1)
# --------------------------------------------------------------------------- #


def test_tuning_thickness_matches_ricker_specific_value() -> None:
    """Measured tuning within ~10% of v_layer * T_pt / 2, T_pt = sqrt(6)/(2 pi f).

    Also documents the lambda/4 comparison: for a Ricker wavelet the true
    tuning sits at T_pt / (1/(2f)) = sqrt(6)/pi ~ 0.78 of the lambda/4
    prediction (Widess 1973; Kallweit and Wood 1982), so the measured /
    lambda4 ratio must fall near 0.78, NOT near 1.
    """
    s_co2 = 0.8
    layer = sand_layer(UTSIRA_SAND, s_co2, "reuss", FLUIDS)
    thicknesses = np.arange(0.25, 50.0, 0.25)
    for f_dom in WAVELET_FREQUENCIES_HZ:
        curve = tuning_curve(thicknesses, s_co2, f_dom, fluids=FLUIDS)
        measured = measure_tuning_thickness_m(curve)
        expected = layer.vp_m_s * ricker_tuning_time_s(f_dom) / 2.0
        lambda4 = layer.vp_m_s * quarter_wavelength_time_s(f_dom) / 2.0
        assert abs(measured - expected) / expected < 0.10, (
            f"{f_dom} Hz: measured {measured:.2f} m vs Ricker-specific "
            f"{expected:.2f} m"
        )
        ratio = measured / lambda4
        assert 0.70 < ratio < 0.88, (
            f"{f_dom} Hz: measured/lambda4 = {ratio:.3f}, expected ~0.78 "
            "(lambda/4 is a documented over-prediction for Ricker)"
        )


def test_thin_bed_widess_linearity() -> None:
    """Far below tuning, composite amplitude grows linearly with thickness."""
    curve = tuning_curve(np.array([0.5, 1.0, 2.0]), 0.8, 30.0, fluids=FLUIDS)
    a = curve["amplitude"].to_numpy()
    assert a[1] / a[0] == pytest.approx(2.0, rel=0.05)
    assert a[2] / a[1] == pytest.approx(2.0, rel=0.05)


# --------------------------------------------------------------------------- #
# Push-down (Phase 3 check 2) and 4D attributes
# --------------------------------------------------------------------------- #


def test_pushdown_matches_analytic() -> None:
    """Measured deep-reflector shift = 2 h (1/v_CO2 - 1/v_brine) to < 0.2 ms."""
    thicknesses = np.array([5.0, 10.0, 20.0, 35.0, 50.0])
    saturations = np.array([0.2, 0.5, 0.8, 1.0])
    for f_dom in WAVELET_FREQUENCIES_HZ:
        att = wedge_4d_attributes(
            thicknesses, saturations, f_dom, "reuss", fluids=FLUIDS
        )
        err = (att["pushdown_measured_s"] - att["pushdown_analytic_s"]).abs()
        assert float(err.max()) < 2e-4, (
            f"{f_dom} Hz: max push-down error {float(err.max())*1e3:.3f} ms"
        )
        # push-down must be positive (CO2 slows the layer) and increase
        # with thickness at fixed saturation
        for s in saturations:
            sub = att[att["s_co2"] == s].sort_values("thickness_m")
            assert np.all(sub["pushdown_analytic_s"] > 0.0)
            assert np.all(np.diff(sub["pushdown_measured_s"]) > 0.0)


def test_zero_thickness_and_zero_saturation_give_null_4d_signal() -> None:
    """h = 0 or S = 0 must produce a (numerically) zero difference trace."""
    att_h0 = wedge_4d_attributes(
        np.array([0.0]), np.array([0.8]), 30.0, "reuss", fluids=FLUIDS
    )
    att_s0 = wedge_4d_attributes(
        np.array([25.0]), np.array([0.0]), 30.0, "reuss", fluids=FLUIDS
    )
    assert float(att_h0["diff_amp_max"].iloc[0]) < 1e-12
    assert float(att_s0["diff_amp_max"].iloc[0]) < 1e-12
    assert abs(float(att_h0["pushdown_measured_s"].iloc[0])) < 1e-6
    assert abs(float(att_s0["pushdown_measured_s"].iloc[0])) < 1e-6


def test_analysis_windows_disjoint_at_all_frequencies() -> None:
    """Wedge and deep-reflector windows must not overlap (any f, any S, max h).

    The latest wedge-base time occurs at the Reuss VELOCITY MINIMUM
    (interior saturation ~0.77), not at S = 1; scan saturations to find
    the true extremal case rather than assuming an endpoint.
    """
    base = build_wedge(0.0, 0.0, fluids=FLUIDS)
    t_base_worst = max(
        build_wedge(THICKNESS_MAX_M, float(s), fluids=FLUIDS).t_base_s
        for s in np.linspace(0.05, 1.0, 39)
    )
    for f_dom in WAVELET_FREQUENCIES_HZ:
        breadth = 1.2 / f_dom
        wedge_end = t_base_worst + breadth
        deep_start = base.t_deep_s - breadth
        assert wedge_end < deep_start, (
            f"{f_dom} Hz: wedge window ends {wedge_end:.3f} s, deep window "
            f"starts {deep_start:.3f} s"
        )
    # geometry sanity
    assert Z_DEEP_M - Z_TOP_M > 2.0 * THICKNESS_MAX_M


def test_difference_amplitude_increases_with_saturation_when_thin() -> None:
    """Below tuning, |diff| grows with S (stronger contrast) under Reuss."""
    att = wedge_4d_attributes(
        np.array([5.0]),
        np.array([0.1, 0.3, 0.5, 0.8]),
        30.0,
        "reuss",
        fluids=FLUIDS,
    )
    amps = att.sort_values("s_co2")["diff_amp_max"].to_numpy()
    assert np.all(np.diff(amps) > 0.0)
