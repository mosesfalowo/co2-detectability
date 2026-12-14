"""Phase 1 physics checks for src/fluids.py.

Checks:
- CO2 density at 37 degC, 10 MPa in the supercritical ~600-700 kg/m^3 range;
- brine bulk modulus ~2.3-2.7 GPa for typical salinities;
- smooth variation across the P-T grid with no EOS-phase artifacts in the
  studied range (formalized here as finiteness + physical monotonicity;
  the visual inspection lives in figure F2).

Known-answer anchors for the Batzle-Wang implementation use standard
pure-water values (speed of sound ~1497 m/s at 25 degC, density
~998 kg/m^3 at 20 degC, both at atmospheric pressure).
"""

from __future__ import annotations

import numpy as np

from src.config import (
    CELSIUS_TO_KELVIN,
    P_REF_PA,
    SALINITY_REF,
    T_REF_K,
)
from src.fluids import (
    CO2_P_CRIT_PA,
    CO2_T_CRIT_K,
    brine_density,
    brine_properties,
    brine_velocity,
    co2_properties,
    pt_grid,
    water_density,
    water_velocity,
)

ATM_PA = 0.101325e6  # standard atmosphere [Pa]


# --------------------------------------------------------------------------- #
# Reference-condition checks (Phase 1)
# --------------------------------------------------------------------------- #


def test_co2_reference_density_in_supercritical_range() -> None:
    """CO2 density at 37 degC, 10 MPa must be ~600-700 kg/m^3 (supercritical)."""
    rho, bulk = co2_properties(P_REF_PA, T_REF_K)
    assert 600.0 <= float(rho[0]) <= 700.0
    assert float(bulk[0]) > 0.0
    # Reference condition is supercritical: above critical T and P.
    assert T_REF_K > CO2_T_CRIT_K
    assert P_REF_PA > CO2_P_CRIT_PA


def test_brine_reference_modulus_in_expected_range() -> None:
    """Brine bulk modulus must be ~2.3-2.7 GPa for typical salinities."""
    for salinity in (0.02, SALINITY_REF, 0.06):
        _, bulk = brine_properties(P_REF_PA, T_REF_K, salinity)
        assert 2.3e9 <= float(bulk) <= 2.7e9, (
            f"K_brine={float(bulk)/1e9:.3f} GPa at S={salinity}"
        )


# --------------------------------------------------------------------------- #
# Batzle-Wang known-answer and limit checks
# --------------------------------------------------------------------------- #


def test_water_velocity_known_answer_25c() -> None:
    """Pure-water speed of sound at 25 degC, 1 atm is ~1497 m/s."""
    v = water_velocity(ATM_PA, 25.0 + CELSIUS_TO_KELVIN)
    assert abs(float(v) - 1497.0) < 3.0


def test_water_density_known_answer_20c() -> None:
    """Pure-water density at 20 degC, 1 atm is ~998.2 kg/m^3."""
    rho = water_density(ATM_PA, 20.0 + CELSIUS_TO_KELVIN)
    assert abs(float(rho) - 998.2) < 3.0


def test_zero_salinity_brine_is_water() -> None:
    """S = 0 must recover pure water exactly (by construction of eqs 27b/29)."""
    p, t = 15.0e6, 320.0
    assert float(brine_density(p, t, 0.0)) == float(water_density(p, t))
    assert float(brine_velocity(p, t, 0.0)) == float(water_velocity(p, t))


def test_brine_density_increases_with_salinity() -> None:
    """Dissolved NaCl must increase density monotonically."""
    salinities = np.linspace(0.0, 0.15, 16)
    rho = np.array([float(brine_density(P_REF_PA, T_REF_K, s)) for s in salinities])
    assert np.all(np.diff(rho) > 0.0)


# --------------------------------------------------------------------------- #
# P-T grid: finiteness, physical monotonicity, smoothness (no EOS artifacts)
# --------------------------------------------------------------------------- #


def test_co2_grid_finite_and_physically_monotonic() -> None:
    """CO2 properties finite on the grid; density monotonic in P and T.

    Monotonicity (rho increasing with P at fixed T, decreasing with T at
    fixed P) holds even across the vapor-liquid saturation line, which
    crosses the grid only for T < T_crit = 304.13 K (the 30-31 degC
    sliver). The density jump there is real phase behavior, not an EOS
    artifact; see figure F2.
    """
    p, t = pt_grid(n_pressure=21, n_temperature=26)  # coarser grid: speed
    rho, bulk = co2_properties(p, t)
    assert np.all(np.isfinite(rho)) and np.all(np.isfinite(bulk))
    assert np.all(rho > 0.0) and np.all(bulk > 0.0)
    # axis 0 is pressure (indexing="ij"): rho strictly increasing with P
    assert np.all(np.diff(rho, axis=0) > 0.0)
    # axis 1 is temperature: rho strictly decreasing with T
    assert np.all(np.diff(rho, axis=1) < 0.0)


def test_co2_grid_no_artifacts_by_grid_refinement() -> None:
    """CO2 density is continuous (artifact-free) above the critical temperature.

    "No EOS-phase artifacts" is formalized as continuity under grid
    refinement: for a smooth function the largest cell-to-cell change
    halves when the grid spacing halves, whereas a discontinuity (real or
    spurious) keeps a constant jump. Restricted to T >= 32 degC, above the
    critical temperature (30.98 degC): below it the vapor-liquid
    saturation line produces a real, physical discontinuity (visible in
    F2). Steep-but-smooth near-critical and
    gas-like low-pressure gradients pass this test by construction, which
    a naive absolute threshold would not allow.
    """
    t_line = np.linspace(32.0 + CELSIUS_TO_KELVIN, 80.0 + CELSIUS_TO_KELVIN, 25)

    def max_rel_step(n_pressure: int) -> float:
        from src.config import P_GRID_MAX_PA, P_GRID_MIN_PA

        p_line = np.linspace(P_GRID_MIN_PA, P_GRID_MAX_PA, n_pressure)
        p, t = np.meshgrid(p_line, t_line, indexing="ij")
        rho, _ = co2_properties(p, t)
        return float((np.abs(np.diff(rho, axis=0)) / rho[:-1, :]).max())

    coarse = max_rel_step(21)   # 1.0 MPa spacing
    fine = max_rel_step(41)     # 0.5 MPa spacing
    assert fine < 0.65 * coarse, (
        f"refinement ratio {fine/coarse:.2f} (smooth ~0.5, discontinuity ~1.0)"
    )


def test_brine_grid_finite_smooth_and_consistent() -> None:
    """Brine properties finite and smooth on the grid; K = rho*V^2 holds.

    The BW92 polynomials are smooth by construction; this guards against
    implementation errors (unit slips, wrong coefficient signs).
    """
    p, t = pt_grid(n_pressure=41, n_temperature=51)
    rho, bulk = brine_properties(p, t, SALINITY_REF)
    v = brine_velocity(p, t, SALINITY_REF)
    assert np.all(np.isfinite(rho)) and np.all(np.isfinite(bulk))
    assert np.all(rho > 900.0) and np.all(rho < 1200.0)
    assert np.all(bulk > 1.5e9) and np.all(bulk < 3.5e9)
    np.testing.assert_allclose(bulk, rho * v**2, rtol=1e-12)
    for arr in (rho, bulk):
        rel_p = np.abs(np.diff(arr, axis=0)) / arr[:-1, :]
        rel_t = np.abs(np.diff(arr, axis=1)) / arr[:, :-1]
        assert float(rel_p.max()) < 0.01
        assert float(rel_t.max()) < 0.01


def test_grid_within_bw92_validity_range() -> None:
    """The whole study grid must sit inside BW92 published validity ranges."""
    from src.fluids import BW92_P_MAX_PA, BW92_S_MAX, BW92_T_MAX_K

    p, t = pt_grid(n_pressure=2, n_temperature=2)
    assert float(p.max()) <= BW92_P_MAX_PA
    assert float(t.max()) <= BW92_T_MAX_K
    assert SALINITY_REF <= BW92_S_MAX
