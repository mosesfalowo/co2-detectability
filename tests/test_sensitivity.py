"""Phase 7 tests: sensitivity machinery.

Checks: the baseline variant reproduces the Phase 6 grid value exactly
(common-random-numbers design); directional physics expectations hold;
the noise spectral-shape extension behaves and its default is the
legacy flat band; chain-safety guards (window disjointness across rock
cases) hold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import SEED
from src.noise import NoiseParams, bandlimited_noise
from src.sensitivity import (
    BASELINE,
    NRMS_LEVELS,
    OAT_VARIANTS,
    RESULTS_DIR,
    Variant,
    build_chain,
    run_slice,
)
from src.detect import NoiseScales
from src.rockphysics import CARCIONE_SOFT_SAND, CONSOLIDATED_SAND


@pytest.fixture(scope="module")
def scales() -> NoiseScales:
    df = pd.read_csv(RESULTS_DIR / "noise_calibration_phase6.csv")
    return NoiseScales(
        df.set_index(["f_dom_hz", "target_nrms_percent"])["master_scale"]
        .to_dict()
    )


def test_noise_spectral_exponent_default_and_tilt() -> None:
    """exp=0 is the flat legacy band; +/-1 tilt the spectrum as specified."""
    rng = np.random.default_rng(SEED)
    flat = bandlimited_noise(4000, 0.0005, 1.0, rng, 6.0, 80.0, 16)
    rng = np.random.default_rng(SEED)
    flat0 = bandlimited_noise(4000, 0.0005, 1.0, rng, 6.0, 80.0, 16,
                              spectral_exp=0.0)
    np.testing.assert_array_equal(flat, flat0)  # default == exp 0 exactly
    f = np.fft.rfftfreq(4000, 0.0005)
    lo_band = (f > 10.0) & (f < 25.0)
    hi_band = (f > 55.0) & (f < 70.0)
    for exp, expect_hi_over_lo in ((-1.0, "lt"), (+1.0, "gt")):
        rng = np.random.default_rng(SEED)
        x = bandlimited_noise(4000, 0.0005, 1.0, rng, 6.0, 80.0, 16,
                              spectral_exp=exp)
        spec = np.abs(np.fft.rfft(x, axis=0)).mean(axis=1)
        ratio = spec[hi_band].mean() / spec[lo_band].mean()
        if expect_hi_over_lo == "lt":
            assert ratio < 0.7, f"red noise: hi/lo ratio {ratio:.2f}"
        else:
            assert ratio > 1.4, f"blue noise: hi/lo ratio {ratio:.2f}"


def test_noise_params_scaled_preserves_spectral_exp() -> None:
    p = NoiseParams(noise_spectral_exp=-1.0).scaled(3.0)
    assert p.noise_spectral_exp == -1.0
    assert p.sigma_amp == pytest.approx(0.09)


def test_baseline_slice_reproduces_phase6_exactly(scales: NoiseScales) -> None:
    """Common-random-numbers design: baseline == Phase 6 grid bit-for-bit."""
    rng = np.random.default_rng((SEED, 700))
    row = run_slice(BASELINE, 30.0, scales, rng)
    md = pd.read_csv(RESULTS_DIR / "min_detectable.csv")
    ref = md[(md.detector == "energy") & (md.f_dom_hz == 30.0)
             & (md.nrms_target == 30.0) & (md.p_fa == 0.05)
             ].min_thickness_m.iloc[0]
    assert row["min_thickness_m"] == pytest.approx(ref, abs=1e-12)


def test_variant_chains_keep_windows_disjoint() -> None:
    """Every OAT AND factorial chain must keep its windows disjoint
    (the factorial chains were previously untested)."""
    from src.sensitivity import FACTORIAL_LAWS, FACTORIAL_ROCKS

    chains = list(OAT_VARIANTS) + [
        Variant(name=f"f_{r.name}_{law}", axis="factorial", rock=r,
                mixing_law=law,
                needs_recalibration=(r.name != "utsira_unconsolidated"))
        for r in FACTORIAL_ROCKS for law in FACTORIAL_LAWS
    ]
    for variant in chains:
        chain = build_chain(variant)  # raises on overlap by construction
        assert chain.det_window.sum() > 100
        assert not np.any(chain.det_window & chain.deep_window), variant.name


def test_directional_physics_expectations(scales: NoiseScales) -> None:
    """Signal-side physics must move thresholds in the expected direction.

    - Voigt mixing weakens the low/mid-saturation signal relative to
      Reuss at S = 0.8 -> min detectable thickness must not DEcrease.
    - The consolidated frame mutes the fluid effect -> harder detection.
    - The soft Carcione frame amplifies it -> not harder than baseline.
    """
    rng = np.random.default_rng((SEED, 700))
    base = run_slice(BASELINE, 30.0, scales, rng)["min_thickness_m"]
    voigt = run_slice(
        Variant(name="v", axis="mixing law", mixing_law="voigt"),
        30.0, scales, rng)["min_thickness_m"]
    cons = run_slice(
        Variant(name="c", axis="dry frame", rock=CONSOLIDATED_SAND,
                needs_recalibration=True),
        30.0, scales, rng)["min_thickness_m"]
    soft = run_slice(
        Variant(name="s", axis="dry frame", rock=CARCIONE_SOFT_SAND,
                needs_recalibration=True),
        30.0, scales, rng)["min_thickness_m"]
    assert voigt >= base - 1e-9
    assert (np.isnan(cons)) or cons >= base - 1e-9
    assert soft <= base + 0.5  # soft frame must not be substantially harder


def test_oat_covers_all_core_axes() -> None:
    axes = {v.axis for v in OAT_VARIANTS}
    for required in ("mixing law", "noise spectral shape", "dry frame",
                     "detector mismatch", "wavelet phase"):
        assert required in axes, f"missing core axis: {required}"
    assert len(NRMS_LEVELS) >= 2