"""Rock physics: Gassmann fluid substitution and fluid mixing laws.

All public interfaces are SI: moduli in Pa, densities in kg/m^3,
velocities in m/s, porosity and saturation as dimensionless fractions.

Gassmann assumptions (Gassmann 1951; Mavko
et al., The Rock Physics Handbook, 2nd ed., sec. 6.3):
- isotropic, homogeneous rock;
- monomineralic frame approximation (single effective mineral modulus);
- low-frequency limit (pore pressure equilibrated across pores, valid for
  seismic frequencies);
- no chemical alteration of the frame by the pore fluid;
- shear modulus unaffected by the pore fluid.

Fluid mixing for partial CO2 saturation (the choice of mixing law is a
first-class uncertainty in this study, not a default):
- Reuss/Wood (Wood 1955; Reuss isostress bound): uniform, fine-scale
  mixing; lower bound on the mixed-fluid modulus.
- Voigt: upper bound; conventional shortcut for patchy saturation. The
  rigorous patchy end-member is Gassmann-Hill (apply Gassmann per fluid
  patch, then Hill-average the saturated rocks; Mavko et al. sec. 6.17);
  the Voigt-fluid shortcut is used here.
- Brie et al. (1995), exponent e = 3 by default: empirical interpolation.
- Hill average: arithmetic mean of the Reuss and Voigt fluid moduli,
  reported as an AD HOC midpoint only - it is not a standard fluid
  mixing law.

References
----------
- Gassmann, F. (1951). Ueber die Elastizitaet poroeser Medien.
  Vierteljahrsschrift der Naturforschenden Gesellschaft in Zuerich, 96,
  1-23. [fluid substitution]
- Wood, A. B. (1955). A Textbook of Sound. G. Bell and Sons, London.
  [uniform fluid mixing / isostress average]
- Brie, A., Pampuri, F., Marsala, A. F., and Meazza, O. (1995). Shear
  sonic interpretation in gas-bearing sands. SPE Annual Technical
  Conference and Exhibition, SPE-30595-MS. [empirical fluid mixing]
- Mavko, G., Mukerji, T., and Dvorkin, J. (2009). The Rock Physics
  Handbook, 2nd ed. Cambridge University Press. [general reference,
  bounds, Gassmann-Hill discussion]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------- #
# Rock cases
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RockCase:
    """Dry-frame parameterization of one rock case (SI units).

    Attributes
    ----------
    name : str
        Identifier used in results CSVs and figure legends.
    porosity : float
        Total porosity [-].
    k_dry_pa : float
        Dry-frame (drained) bulk modulus [Pa].
    g_pa : float
        Shear modulus [Pa] (fluid-independent under Gassmann).
    k_mineral_pa : float
        Effective mineral (grain) bulk modulus [Pa].
    rho_mineral_kg_m3 : float
        Mineral (grain) density [kg/m^3].
    """

    name: str
    porosity: float
    k_dry_pa: float
    g_pa: float
    k_mineral_pa: float
    rho_mineral_kg_m3: float


# Quartz grain properties (clean-sand monomineralic approximation), used
# for the consolidated contrast case: K = 36.6 GPa, rho = 2650 kg/m^3
# (Mavko et al. 2009, Table A.4.1, p. 459, quartz row after Simmons 1965,
# Mason 1943 and Koga et al. 1958; checked in full text 2026-12-13).
QUARTZ_K_PA: float = 36.6e9
QUARTZ_RHO_KG_M3: float = 2650.0

#: Utsira Sand (Sleipner), published parameterization: porosity 0.37,
#: dry-frame K_D = 2.56 GPa, G_D = 0.84 GPa (Dupuy et al. 2017,
#: Interpretation 5(4), SS23-SS42, Table 3, derived from Boait et al.
#: 2012 / Lindeberg 2013 / Furre et al. 2015); effective mineral modulus
#: K_s = 39.29 GPa and grain density 2664 kg/m^3 (ibid., Table 1,
#: Hashin-Shtrikman over the 7-mineral Utsira composition - this single
#: effective value IS the monomineralic frame approximation stated in the
#: module docstring). Observable check: this set
#: forward-models to brine-saturated Vp = 2051 m/s with the fluid moduli
#: of Williams and Chadwick (2012, Table 1: log Vp = 2050 m/s), and to
#: ~2104 m/s with this study's own Batzle-Wang brine (stiffer modulus).
UTSIRA_SAND = RockCase(
    name="utsira_unconsolidated",
    porosity=0.37,
    k_dry_pa=2.56e9,
    g_pa=0.84e9,
    k_mineral_pa=39.29e9,
    rho_mineral_kg_m3=2664.0,
)

#: Stiffer consolidated clean-sandstone contrast case: representative of
#: clean consolidated sandstone at phi ~ 0.20 (cf. Han 1986 velocity-
#: porosity trends; representative values, not a specific field).
CONSOLIDATED_SAND = RockCase(
    name="consolidated_sand",
    porosity=0.20,
    k_dry_pa=14.0e9,
    g_pa=12.0e9,
    k_mineral_pa=QUARTZ_K_PA,
    rho_mineral_kg_m3=QUARTZ_RHO_KG_M3,
)

#: Soft-frame Utsira variant: the literature LOW end of the dry-frame
#: spread (Carcione, Picotti, Gei, and Rossi, 2006, Pure and Applied
#: Geophysics 163, 175-207: K_dry = 1.37 GPa, mu = 0.82 GPa, phi = 0.36,
#: mixed-mineralogy K_s = 40 GPa, rho_s = 2600 kg/m^3; verified against
#: the full text). Used
#: ONLY by the Phase 7 sensitivity analysis; the Dupuy et al. (2017)
#: parameterization remains the study's primary case.
CARCIONE_SOFT_SAND = RockCase(
    name="carcione_soft",
    porosity=0.36,
    k_dry_pa=1.37e9,
    g_pa=0.82e9,
    k_mineral_pa=40.0e9,
    rho_mineral_kg_m3=2600.0,
)

ROCK_CASES: tuple[RockCase, ...] = (UTSIRA_SAND, CONSOLIDATED_SAND)


# --------------------------------------------------------------------------- #
# Gassmann fluid substitution
# --------------------------------------------------------------------------- #


def gassmann_k_sat(
    k_dry_pa: np.ndarray | float,
    k_mineral_pa: float,
    k_fluid_pa: np.ndarray | float,
    porosity: float,
) -> np.ndarray:
    """Saturated bulk modulus from the dry frame via Gassmann (1951).

    K_sat = K_dry + (1 - K_dry/K_min)^2 /
            [ phi/K_fl + (1 - phi)/K_min - K_dry/K_min^2 ]

    The shear modulus is unchanged by fluid substitution (Gassmann);
    callers keep G_sat = G_dry.

    Parameters
    ----------
    k_dry_pa : array_like
        Dry-frame bulk modulus [Pa].
    k_mineral_pa : float
        Mineral bulk modulus [Pa].
    k_fluid_pa : array_like
        Pore-fluid bulk modulus [Pa].
    porosity : float
        Porosity [-], 0 < phi < 1.

    Returns
    -------
    numpy.ndarray
        Saturated bulk modulus [Pa].
    """
    k_dry = np.asarray(k_dry_pa, dtype=float)
    k_fl = np.asarray(k_fluid_pa, dtype=float)
    if not 0.0 < porosity < 1.0:
        raise ValueError("porosity must lie in (0, 1)")
    if np.any(k_dry >= k_mineral_pa) or np.any(k_fl <= 0.0) or np.any(
        k_fl > k_mineral_pa
    ):
        raise ValueError(
            "Gassmann requires 0 < K_fluid <= K_mineral and K_dry < K_mineral"
        )
    numer = (1.0 - k_dry / k_mineral_pa) ** 2
    denom = (
        porosity / k_fl
        + (1.0 - porosity) / k_mineral_pa
        - k_dry / k_mineral_pa**2
    )
    return np.asarray(k_dry + numer / denom)


def gassmann_k_dry(
    k_sat_pa: np.ndarray | float,
    k_mineral_pa: float,
    k_fluid_pa: np.ndarray | float,
    porosity: float,
) -> np.ndarray:
    """Dry-frame bulk modulus from the saturated modulus (inverse Gassmann).

    Algebraic inversion of `gassmann_k_sat` (Mavko et al. 2009, sec. 6.3):

    K_dry = [ K_sat (phi K_min / K_fl + 1 - phi) - K_min ] /
            [ phi K_min / K_fl + K_sat / K_min - 1 - phi ]

    Parameters
    ----------
    k_sat_pa : array_like
        Saturated bulk modulus [Pa].
    k_mineral_pa : float
        Mineral bulk modulus [Pa].
    k_fluid_pa : array_like
        Pore-fluid bulk modulus [Pa].
    porosity : float
        Porosity [-], 0 < phi < 1.

    Returns
    -------
    numpy.ndarray
        Dry-frame bulk modulus [Pa].
    """
    k_sat = np.asarray(k_sat_pa, dtype=float)
    k_fl = np.asarray(k_fluid_pa, dtype=float)
    a = porosity * k_mineral_pa / k_fl
    numer = k_sat * (a + 1.0 - porosity) - k_mineral_pa
    denom = a + k_sat / k_mineral_pa - 1.0 - porosity
    return np.asarray(numer / denom)


# --------------------------------------------------------------------------- #
# Fluid mixing laws (modulus of a brine-CO2 mixture)
# --------------------------------------------------------------------------- #

BRIE_EXPONENT_DEFAULT: float = 3.0
"""Default Brie et al. (1995) exponent (e = 3, the conventional choice)."""


def mix_reuss(
    s_co2: np.ndarray | float, k_co2_pa: float, k_brine_pa: float
) -> np.ndarray:
    """Reuss/Wood isostress fluid mixing (uniform saturation; lower bound).

    1/K_fl = S/K_CO2 + (1 - S)/K_brine   (Wood 1955; Reuss bound)

    Parameters
    ----------
    s_co2 : array_like
        CO2 saturation [-], 0 <= S <= 1.
    k_co2_pa, k_brine_pa : float
        End-member fluid bulk moduli [Pa].

    Returns
    -------
    numpy.ndarray
        Mixed-fluid bulk modulus [Pa].
    """
    s = np.asarray(s_co2, dtype=float)
    return np.asarray(1.0 / (s / k_co2_pa + (1.0 - s) / k_brine_pa))


def mix_voigt(
    s_co2: np.ndarray | float, k_co2_pa: float, k_brine_pa: float
) -> np.ndarray:
    """Voigt fluid mixing (upper bound; conventional patchy shortcut).

    K_fl = S K_CO2 + (1 - S) K_brine

    See module docstring: the rigorous patchy end-member is Gassmann-Hill;
    the Voigt-fluid average is the shortcut used in this study.

    Parameters
    ----------
    s_co2 : array_like
        CO2 saturation [-], 0 <= S <= 1.
    k_co2_pa, k_brine_pa : float
        End-member fluid bulk moduli [Pa].

    Returns
    -------
    numpy.ndarray
        Mixed-fluid bulk modulus [Pa].
    """
    s = np.asarray(s_co2, dtype=float)
    return np.asarray(s * k_co2_pa + (1.0 - s) * k_brine_pa)


def mix_brie(
    s_co2: np.ndarray | float,
    k_co2_pa: float,
    k_brine_pa: float,
    exponent: float = BRIE_EXPONENT_DEFAULT,
) -> np.ndarray:
    """Brie et al. (1995) empirical fluid mixing.

    K_fl = (K_brine - K_CO2) (1 - S)^e + K_CO2

    e = 1 reduces to the Voigt average; larger e approaches Reuss-like
    behavior at low gas saturation. Default e = 3 (conventional choice;
    treated as a sensitivity axis in Phase 7).

    Known property (not a bug): being an empirical interpolation, Brie is
    NOT constrained by the Reuss lower bound. Near full gas saturation it
    approaches K_gas as (1-S)^e while Reuss approaches it linearly in
    (1-S), so for any e > 1 Brie dips below Reuss once
    1 - S < ~r^(1/(e-1)) with r = K_gas/K_brine (general form; for the
    default e = 3 this is sqrt(r), i.e. S > ~0.84 at this study's end
    members, where the dip reaches ~6%). Pinned for e = 3 by a unit test.

    Parameters
    ----------
    s_co2 : array_like
        CO2 saturation [-], 0 <= S <= 1.
    k_co2_pa, k_brine_pa : float
        End-member fluid bulk moduli [Pa].
    exponent : float, optional
        Brie exponent e [-].

    Returns
    -------
    numpy.ndarray
        Mixed-fluid bulk modulus [Pa].
    """
    s = np.asarray(s_co2, dtype=float)
    return np.asarray((k_brine_pa - k_co2_pa) * (1.0 - s) ** exponent + k_co2_pa)


def mix_hill(
    s_co2: np.ndarray | float, k_co2_pa: float, k_brine_pa: float
) -> np.ndarray:
    """Hill-average fluid mixing: AD HOC midpoint, not a standard law.

    K_fl = [Reuss(S) + Voigt(S)] / 2

    Reported as an ad hoc midpoint between the bounds; it
    is the arithmetic mean of the Reuss and Voigt fluid moduli, NOT a
    physically derived fluid mixing law.

    Parameters
    ----------
    s_co2 : array_like
        CO2 saturation [-], 0 <= S <= 1.
    k_co2_pa, k_brine_pa : float
        End-member fluid bulk moduli [Pa].

    Returns
    -------
    numpy.ndarray
        Mixed-fluid bulk modulus [Pa].
    """
    return np.asarray(
        0.5
        * (
            mix_reuss(s_co2, k_co2_pa, k_brine_pa)
            + mix_voigt(s_co2, k_co2_pa, k_brine_pa)
        )
    )


MIXING_LAWS = {
    "reuss": mix_reuss,
    "voigt": mix_voigt,
    "brie": mix_brie,
    "hill": mix_hill,
}
"""Mixing-law registry; 'reuss' (Wood) is the primary-case law."""


def mix_density(
    s_co2: np.ndarray | float, rho_co2_kg_m3: float, rho_brine_kg_m3: float
) -> np.ndarray:
    """Density of a brine-CO2 mixture (exact mass balance, law-independent).

    rho_fl = S rho_CO2 + (1 - S) rho_brine

    Parameters
    ----------
    s_co2 : array_like
        CO2 saturation [-], 0 <= S <= 1.
    rho_co2_kg_m3, rho_brine_kg_m3 : float
        End-member fluid densities [kg/m^3].

    Returns
    -------
    numpy.ndarray
        Mixture density [kg/m^3].
    """
    s = np.asarray(s_co2, dtype=float)
    return np.asarray(s * rho_co2_kg_m3 + (1.0 - s) * rho_brine_kg_m3)


# --------------------------------------------------------------------------- #
# Saturated-rock properties
# --------------------------------------------------------------------------- #


def saturated_rock(
    rock: RockCase,
    s_co2: np.ndarray | float,
    k_co2_pa: float,
    rho_co2_kg_m3: float,
    k_brine_pa: float,
    rho_brine_kg_m3: float,
    mixing_law: str = "reuss",
    brie_exponent: float = BRIE_EXPONENT_DEFAULT,
) -> dict[str, np.ndarray]:
    """Vp, Vs, density, moduli, and impedance of a partially CO2-saturated rock.

    Chains the selected fluid mixing law into Gassmann substitution on the
    given rock case. Shear modulus is fluid-independent (Gassmann).

    Parameters
    ----------
    rock : RockCase
        Dry-frame parameterization.
    s_co2 : array_like
        CO2 saturation [-], 0 <= S <= 1.
    k_co2_pa, rho_co2_kg_m3 : float
        CO2 bulk modulus [Pa] and density [kg/m^3] at reservoir conditions.
    k_brine_pa, rho_brine_kg_m3 : float
        Brine bulk modulus [Pa] and density [kg/m^3] at reservoir conditions.
    mixing_law : {'reuss', 'voigt', 'brie', 'hill'}, optional
        Fluid mixing law (default 'reuss' = Wood uniform, the primary case).
    brie_exponent : float, optional
        Brie exponent, used only when ``mixing_law='brie'``.

    Returns
    -------
    dict of numpy.ndarray
        Keys: ``s_co2`` [-], ``k_fluid_pa``, ``k_sat_pa``, ``g_pa`` [Pa],
        ``rho_kg_m3`` [kg/m^3], ``vp_m_s``, ``vs_m_s`` [m/s],
        ``ai_pa_s_m`` (acoustic impedance rho*Vp [Pa s/m = kg m^-2 s^-1]).
    """
    s = np.atleast_1d(np.asarray(s_co2, dtype=float))
    if np.any((s < 0.0) | (s > 1.0)):
        raise ValueError("CO2 saturation must lie in [0, 1].")
    if mixing_law not in MIXING_LAWS:
        raise ValueError(
            f"unknown mixing_law {mixing_law!r}; expected one of "
            f"{sorted(MIXING_LAWS)}"
        )
    if mixing_law == "brie":
        k_fl = mix_brie(s, k_co2_pa, k_brine_pa, exponent=brie_exponent)
    else:
        k_fl = MIXING_LAWS[mixing_law](s, k_co2_pa, k_brine_pa)
    k_sat = gassmann_k_sat(rock.k_dry_pa, rock.k_mineral_pa, k_fl, rock.porosity)
    g = np.full_like(k_sat, rock.g_pa)  # unchanged by fluid substitution
    rho_fl = mix_density(s, rho_co2_kg_m3, rho_brine_kg_m3)
    rho = (1.0 - rock.porosity) * rock.rho_mineral_kg_m3 + rock.porosity * rho_fl
    vp = np.sqrt((k_sat + 4.0 / 3.0 * g) / rho)
    vs = np.sqrt(g / rho)
    return {
        "s_co2": s,
        "k_fluid_pa": k_fl,
        "k_sat_pa": k_sat,
        "g_pa": g,
        "rho_kg_m3": rho,
        "vp_m_s": vp,
        "vs_m_s": vs,
        "ai_pa_s_m": rho * vp,
    }
