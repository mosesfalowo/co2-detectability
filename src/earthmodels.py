"""Earth models: 1D wedge builder (Phase 3) and 2D plume builder (Phase 4).

Geometry (Sleipner-like, SI): a brine-saturated Utsira-type sand hosts a
CO2 layer whose top is fixed at ``Z_TOP_M`` and whose thickness varies
(the wedge axis). A deeper, stiffer unit below ``Z_DEEP_M`` provides the
fixed reference reflector used to measure push-down (the monitor-survey
traveltime delay accumulated through the slower CO2 layer). The
overburden above the sand is treated as homogeneous brine sand for
traveltime purposes (no extra reflectors; this is a controlled synthetic,
not a stratigraphic model).

Layer stack (monitor):           Layer stack (baseline):
  0 .......... Z_TOP_M  brine sand        0 .......... Z_DEEP_M  brine sand
  Z_TOP_M .... +h       CO2 sand          Z_DEEP_M ... inf       deep unit
  +h ......... Z_DEEP_M brine sand
  Z_DEEP_M ... inf      deep unit

All depths in m, velocities in m/s, densities in kg/m^3, times in s
(two-way time, TWT).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import P_REF_PA, SALINITY_REF, T_REF_K
from src.fluids import brine_properties, co2_properties
from src.rockphysics import (
    CONSOLIDATED_SAND,
    UTSIRA_SAND,
    RockCase,
    saturated_rock,
)

Z_TOP_M: float = 850.0
"""Depth of the CO2 layer top [m] (Sleipner-like Utsira depth range)."""

Z_DEEP_M: float = 1150.0
"""Depth of the deep reference reflector [m].

Chosen 300 m below the wedge top so that the wedge-response and
deep-reflector analysis windows (breadth 1.2/f_d, src/modeling1d.py) are
disjoint at the lowest study frequency (15 Hz) and maximum thickness
(50 m): with 1050 m they would overlap by ~40 ms at 15 Hz and the
push-down difference signal would leak ~7% into the wedge amplitude.
Disjointness is enforced by a unit test.
"""

THICKNESS_MAX_M: float = 50.0
"""Maximum CO2 wedge thickness [m] (Phase 3 wedge models)."""


@dataclass(frozen=True)
class Layer:
    """One homogeneous layer: P-velocity, density, acoustic impedance (SI)."""

    vp_m_s: float
    rho_kg_m3: float

    @property
    def ai(self) -> float:
        """Acoustic impedance rho*Vp [kg m^-2 s^-1]."""
        return self.vp_m_s * self.rho_kg_m3


@dataclass(frozen=True)
class Wedge1D:
    """A 1D wedge realization: interface TWTs and reflection coefficients.

    Attributes
    ----------
    thickness_m : float
        CO2 layer thickness [m].
    s_co2 : float
        CO2 saturation [-] in the layer.
    t_top_s, t_base_s, t_deep_s : float
        Two-way times [s] of the layer top, layer base, and deep
        reference reflector (the latter includes the push-down).
    r_top, r_base, r_deep : float
        Normal-incidence reflection coefficients (SEG positive standard:
        impedance increase downward gives positive amplitude).
    pushdown_s : float
        Analytic two-way push-down of the deep reflector relative to the
        baseline survey [s].
    """

    thickness_m: float
    s_co2: float
    t_top_s: float
    t_base_s: float
    t_deep_s: float
    r_top: float
    r_base: float
    r_deep: float
    pushdown_s: float


def _reflection_coefficient(upper: Layer, lower: Layer) -> float:
    """Normal-incidence reflection coefficient between two layers.

    R = (AI_lower - AI_upper) / (AI_lower + AI_upper); SEG positive
    standard (Sheriff, Encyclopedic Dictionary of Applied Geophysics:
    an increase in impedance gives a positive reflection amplitude).
    """
    return (lower.ai - upper.ai) / (lower.ai + upper.ai)


def reference_fluids() -> dict[str, float]:
    """CO2 and brine end members at the study reference condition (SI)."""
    rho_co2, k_co2 = (float(x[0]) for x in co2_properties(P_REF_PA, T_REF_K))
    rho_brine, k_brine = (
        float(x) for x in brine_properties(P_REF_PA, T_REF_K, SALINITY_REF)
    )
    return {
        "k_co2_pa": k_co2,
        "rho_co2_kg_m3": rho_co2,
        "k_brine_pa": k_brine,
        "rho_brine_kg_m3": rho_brine,
    }


def sand_layer(
    rock: RockCase, s_co2: float, mixing_law: str, fluids: dict[str, float]
) -> Layer:
    """Saturated-sand layer properties via the Phase 2 rock-physics chain.

    Parameters
    ----------
    rock : RockCase
        Dry-frame rock case.
    s_co2 : float
        CO2 saturation [-].
    mixing_law : str
        Fluid mixing law name ('reuss', 'voigt', 'brie', 'hill').
    fluids : dict
        Output of `reference_fluids`.

    Returns
    -------
    Layer
        Vp and density of the saturated rock.
    """
    r = saturated_rock(
        rock,
        s_co2,
        fluids["k_co2_pa"],
        fluids["rho_co2_kg_m3"],
        fluids["k_brine_pa"],
        fluids["rho_brine_kg_m3"],
        mixing_law,
    )
    return Layer(vp_m_s=float(r["vp_m_s"][0]), rho_kg_m3=float(r["rho_kg_m3"][0]))


def deep_unit_layer(fluids: dict[str, float]) -> Layer:
    """Deep reference unit: brine-saturated consolidated sand (Phase 2 case)."""
    return sand_layer(CONSOLIDATED_SAND, 0.0, "reuss", fluids)


def build_wedge(
    thickness_m: float,
    s_co2: float,
    mixing_law: str = "reuss",
    rock: RockCase = UTSIRA_SAND,
    fluids: dict[str, float] | None = None,
) -> Wedge1D:
    """Build one monitor-survey wedge realization (interface TWTs and Rs).

    The baseline survey is the same geometry with zero CO2 (no top/base
    contrast; deep reflector at the un-pushed-down time): obtain it with
    ``thickness_m=0`` or ``s_co2=0``.

    Parameters
    ----------
    thickness_m : float
        CO2 layer thickness [m], 0 <= h <= THICKNESS_MAX_M.
    s_co2 : float
        CO2 saturation [-] in the layer.
    mixing_law : str, optional
        Fluid mixing law (default 'reuss' - the study's primary case).
    rock : RockCase, optional
        Host-sand rock case (default Utsira).
    fluids : dict, optional
        Precomputed `reference_fluids()` output (recomputed if omitted).

    Returns
    -------
    Wedge1D
        Interface two-way times and reflection coefficients.
    """
    if not 0.0 <= thickness_m <= THICKNESS_MAX_M:
        raise ValueError(f"thickness must lie in [0, {THICKNESS_MAX_M}] m")
    if fluids is None:
        fluids = reference_fluids()
    brine_sand = sand_layer(rock, 0.0, mixing_law, fluids)
    co2_sand = sand_layer(rock, s_co2, mixing_law, fluids)
    deep = deep_unit_layer(fluids)

    v_b, v_c = brine_sand.vp_m_s, co2_sand.vp_m_s
    t_top = 2.0 * Z_TOP_M / v_b
    t_base = t_top + 2.0 * thickness_m / v_c
    t_deep = t_base + 2.0 * (Z_DEEP_M - Z_TOP_M - thickness_m) / v_b
    pushdown = 2.0 * thickness_m * (1.0 / v_c - 1.0 / v_b)

    r_top = _reflection_coefficient(brine_sand, co2_sand)
    r_base = _reflection_coefficient(co2_sand, brine_sand)
    r_deep = _reflection_coefficient(brine_sand, deep)
    return Wedge1D(
        thickness_m=thickness_m,
        s_co2=s_co2,
        t_top_s=t_top,
        t_base_s=t_base,
        t_deep_s=t_deep,
        r_top=r_top,
        r_base=r_base,
        r_deep=r_deep,
        pushdown_s=pushdown,
    )


# --------------------------------------------------------------------------- #
# 2D plume model (Phase 4)
# --------------------------------------------------------------------------- #

PLUME_HALF_WIDTH_M: float = 500.0
"""Default lateral half-width L of the plume lens [m]."""

DOMAIN_WIDTH_M: float = 4000.0
"""Default 2D model width [m]."""

DOMAIN_DEPTH_M: float = 1500.0
"""Default 2D model depth [m]."""


@dataclass(frozen=True)
class Fields2D:
    """2D velocity/density fields on a regular grid (devito axis order).

    Attributes
    ----------
    x_m, z_m : numpy.ndarray
        Grid axes [m]; arrays are indexed ``[ix, iz]`` (x first, matching
        the devito grid convention).
    vp_m_s, rho_kg_m3 : numpy.ndarray
        P-velocity [m/s] and density [kg/m^3], shape (len(x), len(z)).
    plume_mask : numpy.ndarray of bool
        True inside the CO2 lens (all False for the baseline).
    thickness_profile_m : numpy.ndarray
        Lens thickness vs x [m] (zeros for the baseline).
    """

    x_m: np.ndarray
    z_m: np.ndarray
    vp_m_s: np.ndarray
    rho_kg_m3: np.ndarray
    plume_mask: np.ndarray
    thickness_profile_m: np.ndarray


def build_plume_fields(
    spacing_m: float,
    thickness_m: float,
    s_co2: float,
    mixing_law: str = "reuss",
    width_m: float = DOMAIN_WIDTH_M,
    depth_m: float = DOMAIN_DEPTH_M,
    half_width_m: float = PLUME_HALF_WIDTH_M,
    rock: RockCase = UTSIRA_SAND,
    fluids: dict[str, float] | None = None,
) -> Fields2D:
    """Build 2D Vp/density fields with an embedded lens-shaped CO2 plume.

    Geometry: host brine sand from the surface to ``Z_DEEP_M``; stiffer
    deep unit below (same stack as the 1D study). The plume has a FLAT TOP
    at ``Z_TOP_M`` (buoyant CO2 ponding under a flat intra-reservoir
    seal, Sleipner-style) and a parabolic base:

        T(x) = thickness_m * max(0, 1 - ((x - x0)/L)^2),  x0 = width/2.

    ``thickness_m = 0`` or ``s_co2 = 0`` gives the baseline model exactly.

    Parameters
    ----------
    spacing_m : float
        Grid spacing [m] (dx = dz).
    thickness_m : float
        Maximum lens thickness [m] (at the lens center).
    s_co2 : float
        CO2 saturation [-] inside the lens (uniform).
    mixing_law : str, optional
        Fluid mixing law (default 'reuss').
    width_m, depth_m : float, optional
        Domain extents [m].
    half_width_m : float, optional
        Lens half-width L [m].
    rock : RockCase, optional
        Host-sand rock case.
    fluids : dict, optional
        Precomputed `reference_fluids()` output.

    Returns
    -------
    Fields2D
        Velocity/density fields and plume geometry.
    """
    if fluids is None:
        fluids = reference_fluids()
    x = np.arange(0.0, width_m + spacing_m / 2, spacing_m)
    z = np.arange(0.0, depth_m + spacing_m / 2, spacing_m)
    brine = sand_layer(rock, 0.0, mixing_law, fluids)
    deep = deep_unit_layer(fluids)

    vp = np.full((len(x), len(z)), brine.vp_m_s)
    rho = np.full((len(x), len(z)), brine.rho_kg_m3)
    zz = z[None, :]
    deep_mask = zz >= Z_DEEP_M
    vp[np.broadcast_to(deep_mask, vp.shape)] = deep.vp_m_s
    rho[np.broadcast_to(deep_mask, rho.shape)] = deep.rho_kg_m3

    profile = thickness_m * np.clip(
        1.0 - ((x - width_m / 2.0) / half_width_m) ** 2, 0.0, None
    )
    plume_mask = (zz >= Z_TOP_M) & (zz < Z_TOP_M + profile[:, None])
    if thickness_m > 0.0 and s_co2 > 0.0:
        co2 = sand_layer(rock, s_co2, mixing_law, fluids)
        vp[plume_mask] = co2.vp_m_s
        rho[plume_mask] = co2.rho_kg_m3
    else:
        plume_mask = np.zeros_like(plume_mask)
        profile = np.zeros_like(profile)
    return Fields2D(
        x_m=x,
        z_m=z,
        vp_m_s=vp,
        rho_kg_m3=rho,
        plume_mask=plume_mask,
        thickness_profile_m=profile,
    )
