"""Phase 4 tests: 2D variable-density acoustic modeling.

Checks:
- discretization: points-per-minimum-wavelength and CFL numbers reported
  (asserted and printed here);
- absorbing boundaries: no visible edge reflections in a homogeneous test;
- known answers: direct-arrival traveltime matches distance/velocity to
  <1%; a flat reflector appears at the analytically predicted two-way
  time.

Measurement note: in 2D the line-source Green's
function has a causal tail, so the PEAK of the direct arrival lags the
geometric traveltime r/v by a small constant (~2.5 ms at 30 Hz here).
Velocity is therefore validated from the moveout slope across offsets
(which cancels constant delays); the absolute peak-time check uses the
far offset where the same lag is <1% of traveltime. Both pass <1%.

These tests run Devito's default single-threaded C backend so they can
coexist with torch in one pytest process; production
sections use OpenMP in a torch-free process.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.earthmodels import (
    Fields2D,
    Z_DEEP_M,
    Z_TOP_M,
    build_plume_fields,
    deep_unit_layer,
    reference_fluids,
    sand_layer,
)
from src.modeling2d import (
    PPW_MIN_REQUIRED,
    ShotResult,
    simulate_shot,
    source_peak_delay_s,
)
from src.rockphysics import UTSIRA_SAND

FLUIDS = reference_fluids()
BRINE = sand_layer(UTSIRA_SAND, 0.0, "reuss", FLUIDS)
DEEP = deep_unit_layer(FLUIDS)


def _homogeneous_fields(dx: float = 5.0, width: float = 1600.0,
                        depth: float = 600.0) -> Fields2D:
    x = np.arange(0.0, width + dx / 2, dx)
    z = np.arange(0.0, depth + dx / 2, dx)
    vp = np.full((len(x), len(z)), BRINE.vp_m_s)
    rho = np.full_like(vp, BRINE.rho_kg_m3)
    return Fields2D(x, z, vp, rho, np.zeros_like(vp, bool), np.zeros_like(x))


@pytest.fixture(scope="module")
def homogeneous_shot() -> ShotResult:
    """One homogeneous-model shot reused by several checks (module-scoped)."""
    fields = _homogeneous_fields()
    return simulate_shot(
        fields,
        f_dom_hz=30.0,
        t_max_s=0.8,
        src_x_m=300.0,
        rec_x_m=np.array([300.0, 500.0, 700.0, 900.0, 1100.0, 1300.0]),
    )


def _peak_time(res: ShotResult, j: int, t_after_s: float = 0.0) -> float:
    """Sub-sample (parabolic) |amplitude|-peak time of trace j."""
    tr = np.abs(res.data[:, j])
    mask = res.t_s >= t_after_s
    i0 = int(np.argmax(mask))
    i = i0 + int(np.argmax(tr[mask]))
    if 0 < i < len(tr) - 1:
        denom = tr[i - 1] - 2.0 * tr[i] + tr[i + 1]
        delta = 0.5 * (tr[i - 1] - tr[i + 1]) / denom if denom != 0 else 0.0
    else:
        delta = 0.0
    return float(res.t_s[i] + delta * (res.t_s[1] - res.t_s[0]))


def test_discretization_and_cfl_reported_and_satisfied(
    homogeneous_shot: ShotResult,
) -> None:
    """ppw and CFL numbers must be reported and within requirements."""
    res = homogeneous_shot
    assert res.ppw_min >= PPW_MIN_REQUIRED
    assert res.cfl_ratio <= 1.0 + 1e-12
    assert res.dt_used_s <= res.dt_critical_s * (1.0 + 1e-12)
    # Printed so the discretization values can be checked:
    print(
        f"\n[discretization] ppw_min={res.ppw_min:.2f} (>= {PPW_MIN_REQUIRED}),"
        f" ppw_dominant={res.ppw_dominant:.2f},"
        f" dt={res.dt_used_s*1e3:.4f} ms, dt_crit={res.dt_critical_s*1e3:.4f} ms,"
        f" CFL ratio={res.cfl_ratio:.3f}"
    )


def test_direct_arrival_velocity_within_one_percent(
    homogeneous_shot: ShotResult,
) -> None:
    """Moveout slope across offsets must give v within 1% (known answer 1).

    The slope-based estimate cancels the source peak delay and the
    constant 2D line-source tail lag (module docstring).
    """
    res = homogeneous_shot
    offsets = np.abs(res.rec_x_m - 300.0)
    picks = np.array([_peak_time(res, j) for j in range(len(offsets))])
    use = offsets >= 200.0  # exclude the zero-offset trace
    slope = np.polyfit(offsets[use], picks[use], 1)[0]  # s per m
    v_est = 1.0 / slope
    assert abs(v_est - BRINE.vp_m_s) / BRINE.vp_m_s < 0.01, (
        f"moveout velocity {v_est:.1f} m/s vs model {BRINE.vp_m_s:.1f} m/s"
    )
    # Absolute far-offset check: peak time within 1% of r/v + source delay.
    j_far = int(np.argmax(offsets))
    t_meas = picks[j_far] - source_peak_delay_s(30.0)
    t_pred = offsets[j_far] / BRINE.vp_m_s
    assert abs(t_meas - t_pred) / t_pred < 0.01


def test_absorbing_boundaries_quiet_after_direct(
    homogeneous_shot: ShotResult,
) -> None:
    """No visible edge reflections: late-window amplitude << direct peak."""
    res = homogeneous_shot
    for j, rx in enumerate(res.rec_x_m):
        offset = abs(rx - 300.0)
        t_direct = offset / BRINE.vp_m_s + source_peak_delay_s(30.0)
        direct_peak = float(np.abs(res.data[:, j]).max())
        late = res.t_s > t_direct + 0.12  # well past the wavelet duration
        residual = float(np.abs(res.data[late, j]).max())
        assert residual < 0.02 * direct_peak, (
            f"receiver at {rx} m: residual {residual:.2e} vs direct "
            f"{direct_peak:.2e} ({100*residual/direct_peak:.2f}%)"
        )


def test_flat_reflector_at_analytic_two_way_time() -> None:
    """A flat reflector must image at the predicted TWT (known answer 2)."""
    dx = 5.0
    z_refl = 400.0
    x = np.arange(0.0, 1200.0 + dx / 2, dx)
    z = np.arange(0.0, 700.0 + dx / 2, dx)
    vp = np.full((len(x), len(z)), BRINE.vp_m_s)
    rho = np.full_like(vp, BRINE.rho_kg_m3)
    below = z[None, :] >= z_refl
    vp[np.broadcast_to(below, vp.shape)] = DEEP.vp_m_s
    rho[np.broadcast_to(below, rho.shape)] = DEEP.rho_kg_m3
    fields = Fields2D(x, z, vp, rho, np.zeros_like(vp, bool), np.zeros_like(x))
    src_x, rec_x = 600.0, 650.0
    src_z = rec_z = 10.0
    res = simulate_shot(
        fields, 30.0, 0.8, src_x_m=src_x, rec_x_m=np.array([rec_x]),
        src_depth_m=src_z, rec_depth_m=rec_z,
    )
    # Analytic reflection traveltime by the image-source construction:
    # path = sqrt(offset^2 + (2 z_refl - z_src - z_rec)^2). The first
    # version of this test forgot the 10 m source/receiver depths and
    # mis-predicted by 9.6 ms.
    path = np.sqrt(
        (rec_x - src_x) ** 2 + (2.0 * z_refl - src_z - rec_z) ** 2
    )
    t_pred = path / BRINE.vp_m_s
    t0 = source_peak_delay_s(30.0)
    t_direct = abs(rec_x - src_x) / BRINE.vp_m_s + t0
    t_meas = _peak_time(res, 0, t_after_s=t_direct + 0.08) - t0
    assert abs(t_meas - t_pred) / t_pred < 0.01, (
        f"reflector at {t_meas*1e3:.1f} ms vs predicted {t_pred*1e3:.1f} ms"
    )
    # SEG positive polarity: impedance increases downward -> peak (positive)
    i = int(np.argmin(np.abs(res.t_s - (t_pred + t0))))
    window = res.data[max(0, i - 20): i + 21, 0]
    assert window[np.argmax(np.abs(window))] > 0.0


def test_ppw_guard_rejects_coarse_grid() -> None:
    """The points-per-wavelength guard must refuse under-resolved runs."""
    fields = _homogeneous_fields(dx=20.0, width=800.0, depth=400.0)
    with pytest.raises(ValueError, match="points per minimum wavelength"):
        simulate_shot(fields, 45.0, 0.2, 400.0, np.array([600.0]))


def test_plume_fields_geometry_and_baseline_identity() -> None:
    """Plume builder: geometry, property values, and exact baseline limits."""
    mon = build_plume_fields(5.0, 20.0, 0.8, width_m=2000.0, depth_m=1300.0)
    base = build_plume_fields(5.0, 0.0, 0.8, width_m=2000.0, depth_m=1300.0)
    base2 = build_plume_fields(5.0, 20.0, 0.0, width_m=2000.0, depth_m=1300.0)
    # baseline limits: zero thickness and zero saturation are identical
    np.testing.assert_array_equal(base.vp_m_s, base2.vp_m_s)
    np.testing.assert_array_equal(base.rho_kg_m3, base2.rho_kg_m3)
    assert not base.plume_mask.any()
    # outside the lens, monitor == baseline exactly
    np.testing.assert_array_equal(
        mon.vp_m_s[~mon.plume_mask], base.vp_m_s[~mon.plume_mask]
    )
    # plume cells carry the CO2-sand properties
    co2 = sand_layer(UTSIRA_SAND, 0.8, "reuss", FLUIDS)
    assert np.allclose(mon.vp_m_s[mon.plume_mask], co2.vp_m_s)
    # thickness profile: max at center, zero beyond the half-width
    i_center = int(np.argmax(mon.thickness_profile_m))
    assert abs(mon.x_m[i_center] - 1000.0) <= 5.0
    assert mon.thickness_profile_m.max() == pytest.approx(20.0, abs=1e-9)
    far = np.abs(mon.x_m - 1000.0) > 500.0
    assert np.all(mon.thickness_profile_m[far] == 0.0)
    # plume occupies the depth band [Z_TOP, Z_TOP + T(x)]
    iz_in_plume = np.where(mon.plume_mask.any(axis=0))[0]
    assert mon.z_m[iz_in_plume.min()] >= Z_TOP_M
    assert mon.z_m[iz_in_plume.max()] <= Z_TOP_M + 20.0
    assert Z_DEEP_M > Z_TOP_M + 20.0


def test_difference_section_localized_to_plume_response() -> None:
    """Monitor minus baseline: signal near plume TWT, quiet before arrivals.

    Run at 15 Hz so the test grid (dx = 5 m) satisfies the ppw guard;
    the production sections use 30 Hz on a finer OpenMP grid.
    """
    kwargs = dict(width_m=2000.0, depth_m=1300.0)
    mon = build_plume_fields(5.0, 20.0, 0.8, **kwargs)
    base = build_plume_fields(5.0, 0.0, 0.0, **kwargs)
    rec_x = np.array([950.0, 1000.0, 1050.0])
    shot_kw = dict(f_dom_hz=15.0, t_max_s=1.2, src_x_m=1000.0, rec_x_m=rec_x)
    res_m = simulate_shot(mon, **shot_kw)
    res_b = simulate_shot(base, **shot_kw)
    diff = res_m.data - res_b.data
    t0 = source_peak_delay_s(15.0)
    t_plume = 2.0 * Z_TOP_M / BRINE.vp_m_s + t0
    pre = res_b.t_s < t_plume - 0.15
    around = (res_b.t_s > t_plume - 0.1) & (res_b.t_s < t_plume + 0.25)
    scale = float(np.abs(res_b.data).max())
    assert float(np.abs(diff[around, :]).max()) > 50.0 * float(
        np.abs(diff[pre, :]).max() + 1e-30
    )
    assert float(np.abs(diff[around, :]).max()) > 1e-4 * scale