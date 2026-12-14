"""2D variable-density acoustic finite-difference modeling with Devito.

Why acoustic is acceptable here (and what it omits)
---------------------------------------------------
This study quantifies AMPLITUDE DIFFERENCES and TRAVELTIME SHIFTS of
near-vertical-incidence reflections between baseline and monitor
surveys. The CO2-induced changes enter through the P-impedance contrast
(both Vp and density are modeled; the variable-density acoustic equation
reproduces normal-incidence reflectivity exactly) and through the P-wave
slowdown that produces push-down. Acoustic modeling captures both.
It OMITS: elastic AVO effects (offset-dependent reflectivity governed by
Vs contrasts), mode-converted (P-S) waves, and attenuation/dispersion
(Q). These omissions are limitations of the study.

Governing equation (second-order pressure formulation, e.g. as used in
the Devito seismic examples extended to variable density):

    (1 / (rho v^2)) d^2 p / dt^2 = div( (1/rho) grad p ) + s(t) d(x-xs)

with a sponge/damping absorbing layer (Devito ``bcs="damp"``) on the
lateral and bottom edges. Discretization: 2nd order in time, 8th order
in space; the source is a zero-phase-shifted Ricker (Devito
RickerSource, peak delayed by 1/f0).

Units: this module's PUBLIC interface is SI (m, s, Hz, kg/m^3). Devito's
seismic examples convention (km/s, ms, kHz) is converted to internally
and documented at each conversion.

Process constraint: production runs should enable
OpenMP by calling ``src.config.configure_devito_openmp()`` BEFORE this
module is imported, in a torch-free process. Under pytest this module
runs with Devito's default single-threaded C backend so it can coexist
with torch in one process.

References
----------
- Louboutin, M., Lange, M., Luporini, F., Kukreja, N., Witte, P. A.,
  Herrmann, F. J., Velesko, P., and Gorman, G. J. (2019). Devito (v3.1.0):
  an embedded domain-specific language for finite differences and
  geophysical exploration. Geoscientific Model Development, 12(3),
  1165-1187. [Devito DSL]
- Luporini, F., Louboutin, M., Lange, M., Kukreja, N., Witte, P.,
  Huckelheim, J., Yount, C., Kelly, P. H. J., Herrmann, F. J., and
  Gorman, G. J. (2020). Architecture and performance of Devito, a system
  for automated stencil computation. ACM Transactions on Mathematical
  Software, 46(1), 6. [Devito compiler/performance]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from devito import Eq, Function, Operator, TimeFunction, solve
from devito.builtins import initialize_function
from examples.seismic import Model, Receiver, RickerSource, TimeAxis

from src.earthmodels import Fields2D

SPACE_ORDER: int = 8
"""Finite-difference space order (2nd order in time)."""

PPW_MIN_REQUIRED: float = 5.0
"""Minimum grid points per minimum wavelength for the 8th-order scheme.

The 5-10 points-per-wavelength rule depends on scheme order:
high-order (8th) spatial stencils resolve ~5 ppw with
negligible dispersion; 2nd-order schemes need ~10.
"""

F_MAX_FACTOR: float = 2.5
"""Effective maximum frequency as a multiple of the Ricker dominant
frequency: |W(2.5 f_d)| is ~3% of the spectral peak, a standard cutoff
for dispersion analysis."""

NBL_POINTS: int = 80
"""Absorbing (damping) boundary layer width in grid points."""

DT_REC_S: float = 0.0005
"""Receiver-output sample interval [s] (matches the 1D study, 0.5 ms)."""


@dataclass(frozen=True)
class ShotResult:
    """One modeled shot gather plus discretization metadata.

    Attributes
    ----------
    data : numpy.ndarray
        Shot gather resampled to ``DT_REC_S``, shape (nt, n_receivers).
    t_s : numpy.ndarray
        Receiver time axis [s], starting at 0 (source ignition).
    rec_x_m : numpy.ndarray
        Receiver x positions [m].
    dt_used_s : float
        Modeling time step [s] (= Devito's stable critical dt).
    dt_critical_s : float
        Devito critical (CFL-stable) time step [s].
    ppw_min : float
        Grid points per MINIMUM wavelength (v_min / (F_MAX_FACTOR f_d) / dx).
    ppw_dominant : float
        Grid points per dominant wavelength (v_min / f_d / dx).
    cfl_ratio : float
        dt_used / dt_critical (must be <= 1). Note: devito's critical_dt
        coefficient is derived for its collocated high-order Laplacian;
        the staggered first-derivative pair used here has a ~6% LARGER
        true von Neumann limit, so running at cfl_ratio = 1.0 carries an
        incidental stability margin (verified by a 6000-step white-noise
        stress test on a heterogeneous model).
    """

    data: np.ndarray
    t_s: np.ndarray
    rec_x_m: np.ndarray
    dt_used_s: float
    dt_critical_s: float
    ppw_min: float
    ppw_dominant: float
    cfl_ratio: float


def source_peak_delay_s(f_dom_hz: float) -> float:
    """Source wavelet peak time [s]: Devito's RickerSource peaks at 1/f0."""
    return 1.0 / f_dom_hz


def simulate_shot(
    fields: Fields2D,
    f_dom_hz: float,
    t_max_s: float,
    src_x_m: float,
    rec_x_m: np.ndarray,
    src_depth_m: float = 10.0,
    rec_depth_m: float = 10.0,
) -> ShotResult:
    """Model one shot over the given 2D fields (variable-density acoustic).

    Parameters
    ----------
    fields : Fields2D
        Velocity/density model from `src.earthmodels.build_plume_fields`
        (or a hand-built instance for validation tests).
    f_dom_hz : float
        Ricker dominant frequency [Hz].
    t_max_s : float
        Record length [s] after source ignition.
    src_x_m : float
        Source x position [m].
    rec_x_m : numpy.ndarray
        Receiver x positions [m].
    src_depth_m, rec_depth_m : float, optional
        Source/receiver depths [m].

    Returns
    -------
    ShotResult
        Gather (resampled to 0.5 ms) and discretization metadata.

    Raises
    ------
    ValueError
        If the grid violates the points-per-wavelength requirement.
    """
    spacing = float(fields.x_m[1] - fields.x_m[0])
    v_min = float(fields.vp_m_s.min())
    v_max = float(fields.vp_m_s.max())
    ppw_min = v_min / (F_MAX_FACTOR * f_dom_hz) / spacing
    ppw_dom = v_min / f_dom_hz / spacing
    if ppw_min < PPW_MIN_REQUIRED:
        raise ValueError(
            f"grid too coarse: {ppw_min:.2f} points per minimum wavelength "
            f"(v_min={v_min:.0f} m/s, f_max={F_MAX_FACTOR * f_dom_hz:.0f} Hz, "
            f"dx={spacing} m) < required {PPW_MIN_REQUIRED}"
        )

    # --- Devito seismic-examples unit conventions: km/s, ms, kHz -------- #
    model = Model(
        vp=fields.vp_m_s / 1000.0,  # m/s -> km/s
        origin=(0.0, 0.0),
        shape=fields.vp_m_s.shape,
        spacing=(spacing, spacing),
        space_order=SPACE_ORDER,
        nbl=NBL_POINTS,
        bcs="damp",
    )
    dt_ms = model.critical_dt  # CFL-stable step [ms], incl. safety factor
    t_max_ms = t_max_s * 1000.0
    time_range = TimeAxis(start=0.0, stop=t_max_ms, step=dt_ms)

    # Density on the padded grid; edge-extended into the absorbing layer
    # so the sponge region carries no artificial impedance contrast.
    rho = Function(name="rho", grid=model.grid, space_order=SPACE_ORDER)
    initialize_function(rho, fields.rho_kg_m3, model.padsizes)
    byn = Function(name="byn", grid=model.grid, space_order=SPACE_ORDER)
    initialize_function(byn, 1.0 / fields.rho_kg_m3, model.padsizes)

    src = RickerSource(
        name="src", grid=model.grid, f0=f_dom_hz / 1000.0,  # Hz -> kHz
        npoint=1, time_range=time_range,
    )
    src.coordinates.data[0, :] = (src_x_m, src_depth_m)
    rec = Receiver(
        name="rec", grid=model.grid, npoint=len(rec_x_m),
        time_range=time_range,
    )
    rec.coordinates.data[:, 0] = rec_x_m
    rec.coordinates.data[:, 1] = rec_depth_m

    p = TimeFunction(
        name="p", grid=model.grid, time_order=2, space_order=SPACE_ORDER
    )
    from devito import div, grad  # symbolic operators

    # Variable-density PDE multiplied through by rho:
    #   m p_tt - rho div((1/rho) grad p) + damp p_t = 0,  m = 1/v^2
    # The gradient/divergence pair is evaluated with half-cell shifts
    # (devito's staggered idiom for variable density). Plain centered
    # first derivatives applied twice have a null space at the grid
    # Nyquist (odd-even decoupling): sharp density/velocity interfaces
    # then radiate sawtooth noise at the scheme's grid speed (~30 km/s),
    # observed as an ACAUSAL wavelet at ~0.5-2% of the direct amplitude
    # arriving the moment the wavefront touches the plume. The half-cell
    # shifts remove it to machine zero.
    pde = (
        model.m * p.dt2
        - rho * div(byn * grad(p, shift=0.5), shift=-0.5)
        + model.damp * p.dt
    )
    stencil = Eq(p.forward, solve(pde, p.forward))
    src_term = src.inject(field=p.forward, expr=src * dt_ms**2 / model.m)
    rec_term = rec.interpolate(expr=p)
    op = Operator([stencil] + src_term + rec_term, subs=model.spacing_map)
    # time=num-1 (the devito tutorial convention): num-2 was observed to
    # stop one step early and leave the final receiver row unwritten
    # (zeros), slightly biasing the last resampled samples.
    op.apply(time=time_range.num - 1, dt=dt_ms)

    # Resample to the study's 0.5 ms receiver sampling (linear interp).
    t_raw_s = time_range.time_values / 1000.0
    t_out = np.arange(0.0, t_max_s + DT_REC_S / 2, DT_REC_S)
    data = np.empty((len(t_out), len(rec_x_m)))
    raw = np.asarray(rec.data)
    for j in range(len(rec_x_m)):
        data[:, j] = np.interp(t_out, t_raw_s, raw[:, j])
    return ShotResult(
        data=data,
        t_s=t_out,
        rec_x_m=np.asarray(rec_x_m, dtype=float),
        dt_used_s=dt_ms / 1000.0,
        dt_critical_s=model.critical_dt / 1000.0,
        ppw_min=ppw_min,
        ppw_dominant=ppw_dom,
        cfl_ratio=dt_ms / model.critical_dt,
    )
