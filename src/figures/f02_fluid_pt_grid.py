"""Manuscript figure F2: CO2 and brine properties over the P-T grid.

Four panels: (a) CO2 density, (b) CO2 adiabatic bulk modulus (log color
scale; it spans ~2 orders of magnitude from gas-like to liquid-like CO2),
(c) brine density, (d) brine bulk modulus, each over the study P-T grid
(5-25 MPa, 30-80 degC) with the Sleipner-like reference condition marked.
The CO2 vapor-liquid saturation line (Span-Wagner) is overlaid up to the
critical point: the density/modulus discontinuity across it (T < 30.98
degC only) is real phase behavior, not an EOS artifact.

Also checks (writing only if absent) the quantitative results behind
the figure:
- results/fluid_properties_pt_grid.csv (long format, SI units)
- results/fluid_properties_reference.csv (reference-condition values)

Run: ``.venv/bin/python -m src.figures.f02_fluid_pt_grid``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from src.config import CELSIUS_TO_KELVIN, P_REF_PA, SALINITY_REF, T_REF_K
from src.figures.style import (FIG_WIDTH_IN, apply_style, keep_results_csv,
                               panel_title, save_manuscript)
from src.fluids import (
    CO2_P_CRIT_PA,
    CO2_T_CRIT_K,
    brine_properties,
    co2_properties,
    co2_saturation_pressure_pa,
    pt_grid,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def compute_grid(
    n_pressure: int = 41, n_temperature: int = 51
) -> dict[str, np.ndarray]:
    """Compute all four property fields on the study P-T grid (SI units).

    The default 41 x 51 resolution is the canonical results grid (CSV).
    The figure is rendered from a denser grid purely for display
    smoothness (the underlying EOS fields are smooth; the coarse grid
    shows stair-step pixelation along the steep near-critical transition).
    """
    p, t = pt_grid(n_pressure=n_pressure, n_temperature=n_temperature)
    co2_rho, co2_k = co2_properties(p, t)
    brine_rho, brine_k = brine_properties(p, t, SALINITY_REF)
    return {
        "p_pa": p,
        "t_k": t,
        "co2_rho": co2_rho,
        "co2_k": co2_k,
        "brine_rho": brine_rho,
        "brine_k": brine_k,
    }


def write_results_csvs(grid: dict[str, np.ndarray]) -> None:
    """Check the P-T grid and reference values against results/ (SI).

    Each CSV is written only if absent (figure regeneration never alters
    the study results).
    """
    keep_results_csv(pd.DataFrame(
        {
            "pressure_pa": grid["p_pa"].ravel(),
            "temperature_k": grid["t_k"].ravel(),
            "co2_density_kg_m3": grid["co2_rho"].ravel(),
            "co2_bulk_modulus_pa": grid["co2_k"].ravel(),
            "brine_density_kg_m3": grid["brine_rho"].ravel(),
            "brine_bulk_modulus_pa": grid["brine_k"].ravel(),
        }
    ), RESULTS_DIR / "fluid_properties_pt_grid.csv")

    co2_rho_ref, co2_k_ref = co2_properties(P_REF_PA, T_REF_K)
    brine_rho_ref, brine_k_ref = brine_properties(P_REF_PA, T_REF_K, SALINITY_REF)
    keep_results_csv(pd.DataFrame(
        {
            "quantity": [
                "co2_density_kg_m3",
                "co2_bulk_modulus_pa",
                "brine_density_kg_m3",
                "brine_bulk_modulus_pa",
                "pressure_pa",
                "temperature_k",
                "salinity_weight_fraction",
            ],
            "value": [
                float(co2_rho_ref[0]),
                float(co2_k_ref[0]),
                float(brine_rho_ref),
                float(brine_k_ref),
                P_REF_PA,
                T_REF_K,
                SALINITY_REF,
            ],
        }
    ), RESULTS_DIR / "fluid_properties_reference.csv")


def _overlay_phase_markers(ax: plt.Axes, t_sat_c: np.ndarray,
                           p_sat_mpa: np.ndarray) -> None:
    """Draw the CO2 saturation line and critical point on one axes."""
    ax.plot(t_sat_c, p_sat_mpa, "w--", lw=1.2, zorder=3)
    ax.plot(CO2_T_CRIT_K - CELSIUS_TO_KELVIN, CO2_P_CRIT_PA / 1e6,
            "wo", ms=3, mec="black", mew=0.5, zorder=2)


def make_figure(grid: dict[str, np.ndarray]) -> plt.Figure:
    """Render F2 from precomputed grid fields.

    Panel (a) carries an inset zoom of the 30-33 degC / 6-9 MPa corner:
    the CO2 vapor-liquid saturation line exists only below the critical
    temperature (30.98 degC), i.e. within ~1 degC of the grid edge, and is
    invisible at full-panel scale.
    """
    apply_style()
    t_c = grid["t_k"][0, :] - CELSIUS_TO_KELVIN  # degC, x-axis
    p_mpa = grid["p_pa"][:, 0] / 1e6  # MPa, y-axis

    # CO2 saturation line up to the critical point (physical phase boundary)
    t_sat_k = np.linspace(grid["t_k"].min(), CO2_T_CRIT_K - 1e-3, 60)
    p_sat_mpa = co2_saturation_pressure_pa(t_sat_k) / 1e6
    t_sat_c = t_sat_k - CELSIUS_TO_KELVIN

    panels = [
        ("co2_rho", "CO$_2$ density", "$\\rho$ (kg/m³)", "viridis",
         None, 1.0),
        ("co2_k", "CO$_2$ bulk modulus", "$K$ (GPa), log scale", "cividis",
         "log", 1e9),
        ("brine_rho", "Brine density", "$\\rho$ (kg/m³)", "viridis",
         None, 1.0),
        ("brine_k", "Brine bulk modulus", "$K$ (GPa)", "cividis", None,
         1e9),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH_IN, 4.3), sharex=True,
                             sharey=True)
    for ax, letter, (key, title, label, cmap, scale, divisor) in zip(
        axes.ravel(), "abcd", panels
    ):
        field = grid[key] / divisor
        norm = (LogNorm(vmin=field.min(), vmax=field.max())
                if scale == "log" else None)
        mesh = ax.pcolormesh(t_c, p_mpa, field, cmap=cmap, norm=norm,
                             shading="gouraud", rasterized=True)
        cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
        cbar.set_label(label)
        if scale == "log":
            ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
            shown = [v for v in ticks if field.min() <= v <= field.max()]
            cbar.set_ticks(shown)
            cbar.set_ticklabels([f"{v:g}" for v in shown])
            cbar.ax.yaxis.set_minor_locator(mticker.NullLocator())
        if key == "co2_rho":
            # panel (a) only, where the zoom box and inset give the
            # saturation line and critical point context (caption); in
            # (b) they sat on the left frame as a half-clipped blob
            _overlay_phase_markers(ax, t_sat_c, p_sat_mpa)
        ax.plot(T_REF_K - CELSIUS_TO_KELVIN, P_REF_PA / 1e6, "*",
                color="#D55E00", ms=8, mec="white", mew=0.5, zorder=4)
        ax.set_xlim(t_c.min(), t_c.max())
        ax.set_ylim(p_mpa.min(), p_mpa.max())
        panel_title(ax, letter, title)

    # Inset zoom (panel a): make the saturation line and critical point
    # findable; they occupy <1 degC of the full temperature axis.
    ax_a = axes[0, 0]
    # right edge at 0.93, not 0.97: the "33" tick label, centered on the
    # inset's right edge, ran over the right frame of panel (a)
    axins = ax_a.inset_axes([0.36, 0.42, 0.57, 0.55])
    axins.pcolormesh(t_c, p_mpa, grid["co2_rho"], cmap="viridis",
                     shading="gouraud", rasterized=True)
    _overlay_phase_markers(axins, t_sat_c, p_sat_mpa)
    axins.set_xlim(30.0, 33.0)
    axins.set_ylim(6.0, 9.0)
    axins.set_xticks([30, 31, 32, 33])
    axins.set_yticks([6, 7, 8, 9])
    axins.tick_params(length=2, pad=1)
    # inset tick labels sit over the image of panel (a): a white halo
    # keeps them legible on both the dark and the bright colors
    import matplotlib.patheffects as pe
    for lab in axins.get_xticklabels() + axins.get_yticklabels():
        lab.set_path_effects([pe.withStroke(linewidth=1.8,
                                            foreground="white")])
    axins.annotate("Saturation\nline", xy=(t_sat_c[40], p_sat_mpa[40]),
                   xytext=(30.15, 8.85), color="white", va="top",
                   linespacing=1.0,
                   arrowprops=dict(arrowstyle="-", color="white", lw=0.6))
    axins.annotate("Critical\npoint", xy=(CO2_T_CRIT_K - CELSIUS_TO_KELVIN,
                                          CO2_P_CRIT_PA / 1e6),
                   xytext=(31.6, 6.15), color="white", va="bottom",
                   linespacing=1.0,
                   arrowprops=dict(arrowstyle="-", color="white", lw=0.6))
    ax_a.indicate_inset_zoom(axins, edgecolor="white", lw=0.8)

    for ax in axes[1, :]:
        ax.set_xlabel("Temperature (\N{DEGREE SIGN}C)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Pressure (MPa)")
        ax.set_yticks([5, 10, 15, 20, 25])
    return fig


def main() -> None:
    """Compute the grids, check the CSVs, render and export F2."""
    grid = compute_grid()  # canonical 41 x 51 results grid -> CSVs
    write_results_csvs(grid)
    display_grid = compute_grid(n_pressure=81, n_temperature=101)  # figure only
    fig = make_figure(display_grid)
    pdf, png = save_manuscript(fig, "F02_fluid_pt_grid")
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
