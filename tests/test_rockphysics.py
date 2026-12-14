"""Phase 2 physics-limit tests for src/rockphysics.py.

Checks:
1. S_CO2 = 0 recovers the brine-saturated baseline exactly;
2. Gassmann with identical fluids is an identity;
3. saturated modulus bounded by Reuss <= result <= Voigt;
4. shear modulus unchanged by fluid substitution;
5. velocity decreases monotonically with CO2 saturation under Wood mixing
   at these conditions - implemented in its physically correct form: Vp is
   unimodal with a single density-driven minimum (the well-known high-
   saturation velocity recovery, Mavko et al. 2009 sec. 6.17: the fluid-
   modulus effect saturates while bulk density keeps falling), strictly
   decreasing before the minimum and below the brine baseline everywhere;
   acoustic impedance is strictly decreasing for ALL saturations. The
   strict monotonic decrease of Vp fails at high S for physical
   reasons, not implementation ones.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import P_REF_PA, SALINITY_REF, T_REF_K
from src.fluids import brine_properties, co2_properties
from src.rockphysics import (
    CONSOLIDATED_SAND,
    ROCK_CASES,
    UTSIRA_SAND,
    gassmann_k_dry,
    gassmann_k_sat,
    mix_brie,
    mix_density,
    mix_hill,
    mix_reuss,
    mix_voigt,
    saturated_rock,
)

# Reference-condition fluid end members (computed once; SI).
_RHO_CO2, _K_CO2 = (float(x[0]) for x in co2_properties(P_REF_PA, T_REF_K))
_RHO_BRINE, _K_BRINE = (
    float(x) for x in brine_properties(P_REF_PA, T_REF_K, SALINITY_REF)
)
_S = np.linspace(0.0, 1.0, 101)
_LAWS = ("reuss", "voigt", "brie", "hill")


def test_s0_recovers_brine_baseline_exactly() -> None:
    """At S_CO2 = 0 every mixing law must give the brine-saturated rock exactly."""
    for rock in ROCK_CASES:
        k_sat_brine = float(
            gassmann_k_sat(rock.k_dry_pa, rock.k_mineral_pa, _K_BRINE, rock.porosity)
        )
        for law in _LAWS:
            r = saturated_rock(
                rock, 0.0, _K_CO2, _RHO_CO2, _K_BRINE, _RHO_BRINE, law
            )
            assert float(r["k_fluid_pa"][0]) == _K_BRINE
            assert float(r["k_sat_pa"][0]) == k_sat_brine
            assert float(r["rho_kg_m3"][0]) == (
                (1.0 - rock.porosity) * rock.rho_mineral_kg_m3
                + rock.porosity * _RHO_BRINE
            )


def test_gassmann_identical_fluids_is_identity() -> None:
    """Substituting a fluid for itself must change nothing (round trip exact)."""
    for rock in ROCK_CASES:
        k_sat = gassmann_k_sat(
            rock.k_dry_pa, rock.k_mineral_pa, _K_BRINE, rock.porosity
        )
        # invert to the dry frame, then substitute the SAME fluid back
        k_dry_rec = gassmann_k_dry(k_sat, rock.k_mineral_pa, _K_BRINE, rock.porosity)
        k_sat_rec = gassmann_k_sat(
            k_dry_rec, rock.k_mineral_pa, _K_BRINE, rock.porosity
        )
        np.testing.assert_allclose(float(k_dry_rec), rock.k_dry_pa, rtol=1e-12)
        np.testing.assert_allclose(float(k_sat_rec), float(k_sat), rtol=1e-12)


def test_mixed_fluid_and_saturated_moduli_bounded_by_reuss_and_voigt() -> None:
    """Reuss <= result <= Voigt, with the Brie exception pinned, not hidden.

    Hill satisfies the bounds for all S by construction. Brie (e = 3) is
    an empirical interpolation NOT constrained by the Reuss bound: near
    full gas saturation it approaches K_gas as (1-S)^3 while Reuss
    approaches it linearly, so it must dip below Reuss for
    1 - S < ~sqrt(K_gas/K_brine) (S > ~0.84 here). This test asserts the
    bounds where they rigorously apply AND pins the known Brie violation
    region so any implementation change that silently alters the law's
    published behavior fails loudly.
    """
    k_r = mix_reuss(_S, _K_CO2, _K_BRINE)
    k_v = mix_voigt(_S, _K_CO2, _K_BRINE)
    tol = 1e-9  # relative; endpoints are exactly equal

    # Hill: bounded everywhere.
    k_hill = mix_hill(_S, _K_CO2, _K_BRINE)
    assert np.all(k_hill >= k_r * (1.0 - tol))
    assert np.all(k_hill <= k_v * (1.0 + tol))

    # Brie: bounded above everywhere; bounded below only outside the
    # predicted high-S region. Crossover at 1 - S ~ sqrt(K_gas/K_brine).
    k_b = mix_brie(_S, _K_CO2, _K_BRINE)
    assert np.all(k_b <= k_v * (1.0 + tol))
    s_cross = 1.0 - np.sqrt(_K_CO2 / _K_BRINE)
    below = _S <= s_cross - 0.02
    above = _S >= s_cross + 0.02
    assert np.all(k_b[below] >= k_r[below] * (1.0 - tol))
    assert np.any(k_b[above] < k_r[above]), (
        "expected (published) Brie dip below Reuss at high S has vanished"
    )
    # The dip is small: bounded by ~10% relative at these end members.
    assert float(((k_r - k_b) / k_r)[above].max()) < 0.10

    # Saturated modulus: same structure propagates through Gassmann
    # (K_sat is monotone in K_fluid).
    for rock in ROCK_CASES:
        sat = {
            law: saturated_rock(rock, _S, _K_CO2, _RHO_CO2, _K_BRINE, _RHO_BRINE, law)
            for law in _LAWS
        }
        assert np.all(
            sat["hill"]["k_sat_pa"] >= sat["reuss"]["k_sat_pa"] * (1.0 - tol)
        )
        for law in ("brie", "hill"):
            assert np.all(
                sat[law]["k_sat_pa"] <= sat["voigt"]["k_sat_pa"] * (1.0 + tol)
            )
        assert np.all(
            sat["brie"]["k_sat_pa"][below]
            >= sat["reuss"]["k_sat_pa"][below] * (1.0 - tol)
        )


def test_shear_modulus_unchanged_by_fluid_substitution() -> None:
    """G must be identical to the dry-frame value for every S and law."""
    for rock in ROCK_CASES:
        for law in _LAWS:
            r = saturated_rock(rock, _S, _K_CO2, _RHO_CO2, _K_BRINE, _RHO_BRINE, law)
            np.testing.assert_array_equal(r["g_pa"], rock.g_pa)


def test_vp_decreases_with_saturation_under_wood_mixing() -> None:
    """Wood-mixing Vp: steep monotonic drop to a single physical minimum.

    Asserts (a) strictly decreasing from S = 0 to the minimum, (b) at most
    one sign change in dVp/dS (unimodal: any post-minimum rise is the
    density-driven recovery, never a second dip), (c) Vp below the brine
    baseline for all S > 0, and (d) acoustic impedance strictly
    decreasing everywhere.
    """
    for rock in ROCK_CASES:
        r = saturated_rock(rock, _S, _K_CO2, _RHO_CO2, _K_BRINE, _RHO_BRINE, "reuss")
        vp = r["vp_m_s"]
        imin = int(np.argmin(vp))
        assert imin > 0
        assert np.all(np.diff(vp[: imin + 1]) < 0.0), "not decreasing to the minimum"
        sign_changes = int(np.sum(np.diff(np.sign(np.diff(vp))) != 0.0))
        assert sign_changes <= 1, "Vp(S) is not unimodal"
        assert np.all(vp[1:] < vp[0]), "Vp must stay below the brine baseline"
        assert np.all(np.diff(r["ai_pa_s_m"]) < 0.0), "AI must strictly decrease"


def test_brie_exponent_one_equals_voigt() -> None:
    """Brie with e = 1 must reduce exactly to the Voigt average."""
    np.testing.assert_allclose(
        mix_brie(_S, _K_CO2, _K_BRINE, exponent=1.0),
        mix_voigt(_S, _K_CO2, _K_BRINE),
        rtol=1e-14,
    )


def test_full_co2_endpoint_and_modulus_ranges() -> None:
    """At S = 1 all laws give K_CO2; K_sat within (K_dry, K_mineral)."""
    for law_fn in (mix_reuss, mix_voigt, mix_brie, mix_hill):
        np.testing.assert_allclose(
            float(law_fn(1.0, _K_CO2, _K_BRINE)), _K_CO2, rtol=1e-14
        )
    for rock in ROCK_CASES:
        for law in _LAWS:
            r = saturated_rock(rock, _S, _K_CO2, _RHO_CO2, _K_BRINE, _RHO_BRINE, law)
            assert np.all(r["k_sat_pa"] > rock.k_dry_pa)
            assert np.all(r["k_sat_pa"] < rock.k_mineral_pa)


def test_mixture_density_is_exact_mass_balance() -> None:
    """Fluid-mixture density must be the linear mass balance at any S."""
    rho = mix_density(_S, _RHO_CO2, _RHO_BRINE)
    np.testing.assert_allclose(
        rho, _S * _RHO_CO2 + (1.0 - _S) * _RHO_BRINE, rtol=1e-15
    )


def test_saturation_out_of_range_raises() -> None:
    """Saturations outside [0, 1] are rejected, not silently clipped."""
    with pytest.raises(ValueError):
        saturated_rock(
            UTSIRA_SAND, -0.01, _K_CO2, _RHO_CO2, _K_BRINE, _RHO_BRINE, "reuss"
        )
    with pytest.raises(ValueError):
        saturated_rock(
            CONSOLIDATED_SAND, 1.01, _K_CO2, _RHO_CO2, _K_BRINE, _RHO_BRINE, "reuss"
        )


def test_invalid_inputs_raise_descriptive_errors() -> None:
    """Unknown mixing law and nonphysical Gassmann inputs raise ValueError."""
    with pytest.raises(ValueError, match="unknown mixing_law"):
        saturated_rock(
            UTSIRA_SAND, 0.5, _K_CO2, _RHO_CO2, _K_BRINE, _RHO_BRINE, "patchy"
        )
    k_min = UTSIRA_SAND.k_mineral_pa
    with pytest.raises(ValueError):  # K_dry >= K_mineral
        gassmann_k_sat(k_min * 1.1, k_min, _K_BRINE, 0.37)
    with pytest.raises(ValueError):  # K_fluid <= 0
        gassmann_k_sat(UTSIRA_SAND.k_dry_pa, k_min, -1.0, 0.37)
    with pytest.raises(ValueError):  # porosity out of range
        gassmann_k_sat(UTSIRA_SAND.k_dry_pa, k_min, _K_BRINE, 1.0)
