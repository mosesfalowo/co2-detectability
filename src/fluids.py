"""Fluid properties: CO2 (Span-Wagner via CoolProp) and Batzle-Wang brine.

All public interfaces are SI: pressure in Pa, temperature in K, density in
kg/m^3, bulk modulus in Pa, velocity in m/s, salinity as NaCl weight
fraction (dimensionless, e.g. 0.035 = 35,000 ppm). The Batzle-Wang
correlations are written in degC / MPa / g/cm^3 / m/s internally, exactly
as published; conversions happen inside the functions.

References
----------
- Span, R., and Wagner, W. (1996). A new equation of state for carbon
  dioxide covering the fluid region from the triple-point temperature to
  1100 K at pressures up to 800 MPa. J. Phys. Chem. Ref. Data, 25(6),
  1509-1596. [CO2 equation of state]
- Bell, I. H., Wronski, J., Quoilin, S., and Lemort, V. (2014). Pure and
  pseudo-pure fluid thermophysical property evaluation and the open-source
  thermophysical property library CoolProp. Ind. Eng. Chem. Res., 53(6),
  2498-2508. [implementation used for the Span-Wagner EOS]
- Batzle, M., and Wang, Z. (1992). Seismic properties of pore fluids.
  Geophysics, 57(11), 1396-1408. [brine correlations; equation numbers
  below refer to this paper]

Bulk moduli here are adiabatic (isentropic), K_S = rho * a^2 with a the
speed of sound, which is the modulus governing seismic wave propagation.
"""

from __future__ import annotations

import numpy as np
from CoolProp.CoolProp import PropsSI

from src.config import (
    CELSIUS_TO_KELVIN,
    P_GRID_MAX_PA,
    P_GRID_MIN_PA,
    T_GRID_MAX_K,
    T_GRID_MIN_K,
)

# CO2 critical point per the CoolProp Span-Wagner implementation, used to
# flag the physical vapor-liquid boundary inside the P-T grid.
CO2_T_CRIT_K: float = PropsSI("Tcrit", "CO2")
CO2_P_CRIT_PA: float = PropsSI("pcrit", "CO2")

# Batzle-Wang (1992) Table 1: coefficients w[i][j] of the pure-water
# velocity polynomial, eq. (28): Vw = sum_{i=0..4} sum_{j=0..3}
# w[i][j] * T^i * P^j, with T in degC, P in MPa, Vw in m/s.
_BW92_WATER_VELOCITY_W = np.array(
    [
        [1402.85, 1.524, 3.437e-3, -1.197e-5],
        [4.871, -1.11e-2, 1.739e-4, -1.628e-6],
        [-0.04783, 2.747e-4, -2.135e-6, 1.237e-8],
        [1.487e-4, -6.503e-7, -1.455e-8, 1.327e-10],
        [-2.197e-7, 7.987e-10, 5.230e-11, -4.614e-13],
    ]
)

# Published validity ranges for the Batzle-Wang correlations, scoped per
# property (checked against Batzle's SPE Petroleum Engineering Handbook
# chapter, 2026-06-09):
# - density (eqs 27a/27b): to ~100 MPa, ~350 degC, NaCl to ~0.32 wt frac
#   (halite saturation);
# - pure-water velocity (eq 28, fitted to Wilson 1959 data): to ~100 MPa
#   and ~100 degC;
# - brine-velocity salinity terms (eq 29): data-supported to ~100 degC and
#   ~0.15 NaCl weight fraction (150,000 ppm).
# The most conservative (velocity) bounds are exported and tested; the
# study grid (5-25 MPa, 30-80 degC, S = 0.032) sits inside all of them.
BW92_P_MAX_PA: float = 100.0e6
BW92_T_MAX_K: float = 100.0 + CELSIUS_TO_KELVIN
BW92_S_MAX: float = 0.15


def co2_properties(
    pressure_pa: np.ndarray | float, temperature_k: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """CO2 density and adiabatic bulk modulus from the Span-Wagner EOS.

    Uses CoolProp's reference implementation (Bell et al., 2014) of the
    Span and Wagner (1996) equation of state. The bulk modulus is the
    adiabatic K_S = rho * a^2 (a = speed of sound), appropriate for
    seismic wave propagation.

    Parameters
    ----------
    pressure_pa : array_like
        Pressure [Pa].
    temperature_k : array_like
        Temperature [K].

    Returns
    -------
    density : numpy.ndarray
        CO2 density [kg/m^3].
    bulk_modulus : numpy.ndarray
        CO2 adiabatic bulk modulus [Pa].

    Notes
    -----
    For temperatures below the critical temperature (304.13 K), the
    vapor-liquid saturation line lies inside the study's P-T grid; density
    and modulus are discontinuous across it. That is real CO2 phase
    behavior, not an EOS artifact.
    """
    p = np.atleast_1d(np.asarray(pressure_pa, dtype=float))
    t = np.atleast_1d(np.asarray(temperature_k, dtype=float))
    p, t = np.broadcast_arrays(p, t)
    density = np.empty(p.shape)
    bulk = np.empty(p.shape)
    for idx in np.ndindex(p.shape):
        rho = PropsSI("D", "P", p[idx], "T", t[idx], "CO2")
        a = PropsSI("A", "P", p[idx], "T", t[idx], "CO2")
        density[idx] = rho
        bulk[idx] = rho * a**2
    return density, bulk


def water_density(
    pressure_pa: np.ndarray | float, temperature_k: np.ndarray | float
) -> np.ndarray:
    """Pure-water density, Batzle and Wang (1992) eq. (27a).

    Parameters
    ----------
    pressure_pa : array_like
        Pressure [Pa].
    temperature_k : array_like
        Temperature [K].

    Returns
    -------
    numpy.ndarray
        Water density [kg/m^3].
    """
    t = np.asarray(temperature_k, dtype=float) - CELSIUS_TO_KELVIN  # degC
    p = np.asarray(pressure_pa, dtype=float) / 1.0e6  # MPa
    rho_g_cm3 = 1.0 + 1.0e-6 * (
        -80.0 * t
        - 3.3 * t**2
        + 0.00175 * t**3
        + 489.0 * p
        - 2.0 * t * p
        + 0.016 * t**2 * p
        - 1.3e-5 * t**3 * p
        - 0.333 * p**2
        - 0.002 * t * p**2
    )
    return np.asarray(rho_g_cm3 * 1000.0)  # kg/m^3


def water_velocity(
    pressure_pa: np.ndarray | float, temperature_k: np.ndarray | float
) -> np.ndarray:
    """Pure-water acoustic velocity, Batzle and Wang (1992) eq. (28).

    Polynomial in T [degC] and P [MPa] with the Table 1 coefficients.

    Parameters
    ----------
    pressure_pa : array_like
        Pressure [Pa].
    temperature_k : array_like
        Temperature [K].

    Returns
    -------
    numpy.ndarray
        Water velocity [m/s].
    """
    t = np.asarray(temperature_k, dtype=float) - CELSIUS_TO_KELVIN  # degC
    p = np.asarray(pressure_pa, dtype=float) / 1.0e6  # MPa
    v = np.zeros(np.broadcast(t, p).shape)
    for i in range(5):
        for j in range(4):
            v = v + _BW92_WATER_VELOCITY_W[i, j] * t**i * p**j
    return np.asarray(v)


def brine_density(
    pressure_pa: np.ndarray | float,
    temperature_k: np.ndarray | float,
    salinity: float,
) -> np.ndarray:
    """NaCl-brine density, Batzle and Wang (1992) eq. (27b).

    Parameters
    ----------
    pressure_pa : array_like
        Pressure [Pa].
    temperature_k : array_like
        Temperature [K].
    salinity : float
        NaCl weight fraction [-] (e.g. 0.035 = 35,000 ppm). Valid to ~0.32.

    Returns
    -------
    numpy.ndarray
        Brine density [kg/m^3].
    """
    t = np.asarray(temperature_k, dtype=float) - CELSIUS_TO_KELVIN  # degC
    p = np.asarray(pressure_pa, dtype=float) / 1.0e6  # MPa
    s = float(salinity)
    rho_w_g_cm3 = water_density(pressure_pa, temperature_k) / 1000.0
    rho_b_g_cm3 = rho_w_g_cm3 + s * (
        0.668
        + 0.44 * s
        + 1.0e-6
        * (
            300.0 * p
            - 2400.0 * p * s
            + t * (80.0 + 3.0 * t - 3300.0 * s - 13.0 * p + 47.0 * p * s)
        )
    )
    return np.asarray(rho_b_g_cm3 * 1000.0)  # kg/m^3


def brine_velocity(
    pressure_pa: np.ndarray | float,
    temperature_k: np.ndarray | float,
    salinity: float,
) -> np.ndarray:
    """NaCl-brine (gas-free) acoustic velocity, Batzle and Wang (1992) eq. (29).

    Gas-free brine is assumed throughout the study (no dissolved gas
    correction); this is a modeling assumption.

    Parameters
    ----------
    pressure_pa : array_like
        Pressure [Pa].
    temperature_k : array_like
        Temperature [K].
    salinity : float
        NaCl weight fraction [-]. Valid to ~0.32.

    Returns
    -------
    numpy.ndarray
        Brine velocity [m/s].
    """
    t = np.asarray(temperature_k, dtype=float) - CELSIUS_TO_KELVIN  # degC
    p = np.asarray(pressure_pa, dtype=float) / 1.0e6  # MPa
    s = float(salinity)
    v_w = water_velocity(pressure_pa, temperature_k)
    v_b = (
        v_w
        + s
        * (
            1170.0
            - 9.6 * t
            + 0.055 * t**2
            - 8.5e-5 * t**3
            + 2.6 * p
            - 0.0029 * t * p
            - 0.0476 * p**2
        )
        + s**1.5 * (780.0 - 10.0 * p + 0.16 * p**2)
        # -820 S^2 as printed in the original 1992 paper. The Rock Physics
        # Handbook (2nd ed., sec. 6.21) and some reproductions print -1820,
        # asserting -820 is a typo, but -820 matches measured NaCl sound
        # speeds (Kleis and Sanchez 1990 fit) within ~3 m/s to halite
        # saturation, while -1820 deviates by up to ~65 m/s; the as-published
        # coefficient is retained. At the study salinity
        # (S = 0.032) the two variants differ by ~0.08%.
        - 820.0 * s**2
    )
    return np.asarray(v_b)


def brine_properties(
    pressure_pa: np.ndarray | float,
    temperature_k: np.ndarray | float,
    salinity: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Brine density and adiabatic bulk modulus via Batzle-Wang (1992).

    K_brine = rho_brine * V_brine^2 (adiabatic, from the acoustic velocity).

    Parameters
    ----------
    pressure_pa : array_like
        Pressure [Pa].
    temperature_k : array_like
        Temperature [K].
    salinity : float
        NaCl weight fraction [-].

    Returns
    -------
    density : numpy.ndarray
        Brine density [kg/m^3].
    bulk_modulus : numpy.ndarray
        Brine adiabatic bulk modulus [Pa].
    """
    rho = brine_density(pressure_pa, temperature_k, salinity)
    v = brine_velocity(pressure_pa, temperature_k, salinity)
    return rho, np.asarray(rho * v**2)


def pt_grid(
    n_pressure: int = 41, n_temperature: int = 51
) -> tuple[np.ndarray, np.ndarray]:
    """Regular P-T grid over the study range (5-25 MPa, 30-80 degC).

    Bounds come from src.config.

    Parameters
    ----------
    n_pressure : int, optional
        Number of pressure samples (default 41 -> 0.5 MPa spacing).
    n_temperature : int, optional
        Number of temperature samples (default 51 -> 1 degC spacing).

    Returns
    -------
    pressure_pa : numpy.ndarray, shape (n_pressure, n_temperature)
        Pressure mesh [Pa].
    temperature_k : numpy.ndarray, shape (n_pressure, n_temperature)
        Temperature mesh [K].
    """
    p = np.linspace(P_GRID_MIN_PA, P_GRID_MAX_PA, n_pressure)
    t = np.linspace(T_GRID_MIN_K, T_GRID_MAX_K, n_temperature)
    return tuple(np.meshgrid(p, t, indexing="ij"))


def co2_saturation_pressure_pa(temperature_k: np.ndarray | float) -> np.ndarray:
    """CO2 vapor-liquid saturation pressure for T below the critical point.

    Used to overlay the physical phase boundary on P-T grid figures.

    Parameters
    ----------
    temperature_k : array_like
        Temperature [K]; entries must satisfy T < CO2_T_CRIT_K.

    Returns
    -------
    numpy.ndarray
        Saturation pressure [Pa].
    """
    t = np.atleast_1d(np.asarray(temperature_k, dtype=float))
    p_sat = np.empty(t.shape)
    for idx in np.ndindex(t.shape):
        p_sat[idx] = PropsSI("P", "T", t[idx], "Q", 0.0, "CO2")
    return p_sat
