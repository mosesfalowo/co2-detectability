"""Phase 6 tests: detector statistics, ROC machinery, MC grid components.

Known answers:
- Gaussian location shift d': AUC = Phi(d'/sqrt(2)) (binormal ROC);
- matched filter is optimal for a known signal in white Gaussian noise
  (Kay 1998): its AUC must exceed the energy detector's on that case;
- empirical threshold gives false-alarm rate <= P_FA on the null sample;
- min_detectable interpolation on a synthetic P_D curve.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from src.detect import (
    REFERENCE_CELL,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    auc_mannwhitney,
    build_signal_library,
    cell_rng,
    clean_template,
    detection_probability,
    detection_window,
    generate_cell_signal_diffs,
    generate_null_stats,
    mass_per_area_kg_m2,
    min_detectable,
    threshold_at_pfa,
)
from src.rockphysics import UTSIRA_SAND


def test_auc_gaussian_known_answer() -> None:
    """AUC for N(d',1) vs N(0,1) equals Phi(d'/sqrt(2))."""
    rng = np.random.default_rng(123)
    for d_prime in (0.5, 1.0, 2.0):
        nulls = rng.standard_normal(20000)
        signals = rng.standard_normal(20000) + d_prime
        auc = auc_mannwhitney(signals, nulls)
        expected = norm.cdf(d_prime / np.sqrt(2.0))
        assert abs(auc - expected) < 0.01, f"{d_prime=}: {auc=} vs {expected=}"


def test_threshold_controls_false_alarms() -> None:
    """Empirical FA rate on the null sample must be <= P_FA."""
    rng = np.random.default_rng(7)
    nulls = rng.standard_normal(1200)
    for p_fa in (0.05, 0.01):
        thr = threshold_at_pfa(nulls, p_fa)
        assert np.mean(nulls > thr) <= p_fa


def test_matched_filter_beats_energy_on_gaussian_case() -> None:
    """Matched filter is NP-optimal for known signal in WGN (Kay 1998)."""
    rng = np.random.default_rng(11)
    n, n_real = 200, 3000
    template = np.sin(2 * np.pi * 5 * np.arange(n) / n) * np.exp(
        -((np.arange(n) - 100) ** 2) / 800.0
    )
    template /= np.linalg.norm(template)
    amp = 0.35
    noise_null = rng.standard_normal((n_real, n)) * 0.5
    noise_sig = rng.standard_normal((n_real, n)) * 0.5
    sig = noise_sig + amp * template
    # energy detector
    auc_e = auc_mannwhitney(
        np.sqrt(np.mean(sig**2, axis=1)),
        np.sqrt(np.mean(noise_null**2, axis=1)),
    )
    # matched filter
    auc_m = auc_mannwhitney(sig @ template, noise_null @ template)
    assert auc_m > auc_e + 0.05
    # matched AUC matches the analytic Phi(d'/sqrt(2)), d' = A||s||/sigma
    d_prime = amp / 0.5
    assert abs(auc_m - norm.cdf(d_prime / np.sqrt(2.0))) < 0.02


def test_min_detectable_interpolation() -> None:
    v = np.array([1.0, 2.0, 4.0, 8.0])
    p = np.array([0.1, 0.5, 0.9, 1.0])
    assert min_detectable(v, p) == pytest.approx(4.0)
    p2 = np.array([0.1, 0.5, 0.7, 1.0])
    # crossing between 4 and 8: 0.7 + frac*(1.0-0.7) = 0.9 -> frac=2/3
    assert min_detectable(v, p2) == pytest.approx(4.0 + (2.0 / 3.0) * 4.0)
    assert np.isnan(min_detectable(v, np.array([0.1, 0.2, 0.3, 0.4])))
    assert min_detectable(v, np.array([0.95, 0.99, 1.0, 1.0])) == 1.0


def test_mass_per_area_formula() -> None:
    """m/A = h * phi * S * rho_CO2 (free phase only)."""
    from src.detect import MASS_RHO_CO2_KG_M3

    got = mass_per_area_kg_m2(10.0, 0.5)
    assert got == pytest.approx(
        10.0 * UTSIRA_SAND.porosity * 0.5 * MASS_RHO_CO2_KG_M3
    )
    assert 600.0 < MASS_RHO_CO2_KG_M3 < 700.0  # Phase 1 check range


def test_splits_are_disjoint_and_cover_stream() -> None:
    idx = np.arange(150)
    tr, va, te = idx[SPLIT_TRAIN], idx[SPLIT_VAL], idx[SPLIT_TEST]
    assert len(tr) == 90 and len(va) == 20 and len(te) == 40
    assert len(np.intersect1d(tr, va)) == 0
    assert len(np.intersect1d(tr, te)) == 0
    assert len(np.intersect1d(va, te)) == 0


def test_cell_streams_are_deterministic_and_distinct() -> None:
    a1 = cell_rng("signal", 30.0, 30.0, 10.0, 0.8).standard_normal(8)
    a2 = cell_rng("signal", 30.0, 30.0, 10.0, 0.8).standard_normal(8)
    b = cell_rng("signal", 30.0, 30.0, 12.0, 0.8).standard_normal(8)
    c = cell_rng("null", 30.0, 30.0).standard_normal(8)
    np.testing.assert_array_equal(a1, a2)
    assert not np.allclose(a1, b)
    assert not np.allclose(a1, c)


@pytest.fixture(scope="module")
def small_lib() -> dict:
    return build_signal_library()


def test_signal_library_and_separability(small_lib: dict) -> None:
    """Sanity: a large plume at low NRMS must be nearly perfectly detectable
    and the matched filter must dominate the energy detector."""
    from src.detect import NoiseScales

    scales = NoiseScales.load_or_calibrate(small_lib)
    f_dom, nrms, h, s = 30.0, 10.0, 25.0, 0.8
    null_diffs, null_energy = generate_null_stats(
        small_lib, f_dom, nrms, scales, n_null=300
    )
    sig = generate_cell_signal_diffs(
        small_lib, f_dom, nrms, h, s, scales, n_signal=60
    )
    template = clean_template(small_lib, f_dom, h, s)
    auc_e = auc_mannwhitney(
        np.sqrt(np.mean(sig**2, axis=1)), null_energy
    )
    auc_m = auc_mannwhitney(
        sig @ template / np.linalg.norm(template),
        null_diffs @ template / np.linalg.norm(template),
    )
    assert auc_e > 0.99
    assert auc_m >= auc_e - 1e-9
    # tiny plume at high NRMS must be near chance for the energy detector
    sig_small = generate_cell_signal_diffs(
        small_lib, 30.0, 60.0, 1.0, 0.1, scales, n_signal=60
    )
    null_diffs60, null_energy60 = generate_null_stats(
        small_lib, 30.0, 60.0, scales, n_null=300
    )
    auc_small = auc_mannwhitney(
        np.sqrt(np.mean(sig_small**2, axis=1)), null_energy60
    )
    assert auc_small < 0.75


def test_reference_cell_exists_in_grid(small_lib: dict) -> None:
    h, s = REFERENCE_CELL
    assert f"mon_30_{h:g}_{s:g}" in small_lib
    w = detection_window(30.0)
    assert 200 < int(w.sum()) < 500  # window is a sensible size