"""Manuscript figure F4: wedge seismic panels and tuning curves per frequency.

Top row: wedge seismic sections (trace amplitude vs CO2-layer thickness
and two-way time) at S_CO2 = 0.8, Reuss mixing, for 15/30/45 Hz Ricker
wavelets, with the layer top/base times overlaid. Bottom row: tuning
curves (max |amplitude| vs thickness) with three markers: the measured
tuning thickness, the Ricker-specific prediction h = v T_pt / 2 with
T_pt = sqrt(6)/(2 pi f_d) (Kallweit and Wood 1982; Widess 1973), and the
classical lambda/4 prediction, which over-predicts Ricker tuning by
~28% and is shown as the approximation it is.

Writes results/wedge_tuning_curves.csv and results/wedge_tuning_summary.csv
only if absent; otherwise the recomputed tables are checked against them.

Run: ``.venv/bin/python -m src.figures.f04_wedge_tuning``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.earthmodels import build_wedge, reference_fluids, sand_layer
from src.figures.style import (FIG_WIDTH_IN, apply_style, keep_results_csv,
                               panel_title, save_manuscript)
from src.modeling1d import (
    WAVELET_FREQUENCIES_HZ,
    measure_tuning_thickness_m,
    quarter_wavelength_time_s,
    ricker_tuning_time_s,
    synthesize,
    time_axis,
    tuning_curve,
)
from src.rockphysics import UTSIRA_SAND

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

S_CO2_DISPLAY: float = 0.8
THICKNESSES_FINE = np.arange(0.25, 50.0, 0.25)
THICKNESSES_SECTION = np.arange(0.0, 50.5, 0.5)


def compute() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Wedge sections, tuning curves, and the tuning summary table."""
    fluids = reference_fluids()
    layer = sand_layer(UTSIRA_SAND, S_CO2_DISPLAY, "reuss", fluids)
    t = time_axis()
    sections: dict[float, np.ndarray] = {}
    curves = []
    summary = []
    for f_dom in WAVELET_FREQUENCIES_HZ:
        sec = np.zeros((len(t), len(THICKNESSES_SECTION)))
        for j, h in enumerate(THICKNESSES_SECTION):
            w = build_wedge(float(h), S_CO2_DISPLAY, "reuss", fluids=fluids)
            sec[:, j] = synthesize(
                np.array([w.t_top_s, w.t_base_s]),
                np.array([w.r_top, w.r_base]),
                f_dom,
            )
        sections[f_dom] = sec
        curve = tuning_curve(THICKNESSES_FINE, S_CO2_DISPLAY, f_dom, fluids=fluids)
        curve.insert(0, "f_dom_hz", f_dom)
        curves.append(curve)
        measured = measure_tuning_thickness_m(curve)
        expected = layer.vp_m_s * ricker_tuning_time_s(f_dom) / 2.0
        lambda4 = layer.vp_m_s * quarter_wavelength_time_s(f_dom) / 2.0
        summary.append(
            {
                "f_dom_hz": f_dom,
                "tuning_measured_m": measured,
                "tuning_ricker_specific_m": expected,
                "tuning_lambda4_m": lambda4,
                "measured_over_ricker": measured / expected,
                "measured_over_lambda4": measured / lambda4,
                "layer_vp_m_s": layer.vp_m_s,
                "s_co2": S_CO2_DISPLAY,
                "mixing_law": "reuss",
            }
        )
    return sections, pd.concat(curves, ignore_index=True), pd.DataFrame(summary)


def make_figure(
    sections: dict, curves: pd.DataFrame, summary: pd.DataFrame
) -> plt.Figure:
    """Render F4 (Figure 3)."""
    apply_style()
    fluids = reference_fluids()
    t = time_axis()
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 4.45))
    # a narrow 4th column holds the colorbar of the section row, so both
    # rows keep identical panel widths
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.06])
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)]
                     for r in range(2)])
    letters = iter("abcdef")
    t_min, t_max = 0.78, 0.92
    vmax = max(float(np.abs(s).max()) for s in sections.values())
    tops, bases = [], []
    for h in THICKNESSES_SECTION:
        w = build_wedge(float(h), S_CO2_DISPLAY, "reuss", fluids=fluids)
        tops.append(w.t_top_s)
        bases.append(w.t_base_s)
    for j, f_dom in enumerate(WAVELET_FREQUENCIES_HZ):
        ax = axes[0, j]
        mesh = ax.pcolormesh(
            THICKNESSES_SECTION,
            t,
            sections[f_dom],
            cmap="RdBu_r",  # signed seismic amplitudes
            vmin=-vmax,
            vmax=vmax,
            shading="nearest",
            rasterized=True,
        )
        ax.plot(THICKNESSES_SECTION, tops, "k--", lw=0.7,
                label="Layer top" if j == 0 else None)
        ax.plot(THICKNESSES_SECTION, bases, "k:", lw=0.8,
                label="Layer base" if j == 0 else None)
        ax.set_xlim(0, 50)
        ax.set_xticks([0, 20, 40])
        ax.set_ylim(t_max, t_min)  # time increases downward
        panel_title(ax, next(letters), f"{f_dom:.0f} Hz")
        ax.set_xlabel("Thickness (m)")
        if j == 0:
            ax.set_ylabel("Two-way time (s)")
            ax.legend(loc="lower left", framealpha=1.0, edgecolor="none")
        else:
            ax.set_yticklabels([])
    cbar = fig.colorbar(mesh, cax=fig.add_subplot(gs[0, 3]))
    cbar.set_label("Amplitude (–)")

    amp_max = float(curves["amplitude"].max()) * 1.06
    for j, f_dom in enumerate(WAVELET_FREQUENCIES_HZ):
        ax = axes[1, j]
        sub = curves[curves["f_dom_hz"] == f_dom]
        row = summary[summary["f_dom_hz"] == f_dom].iloc[0]
        ax.plot(sub["thickness_m"], sub["amplitude"], color="#0072B2",
                label="Maximum absolute amplitude")
        # names as in the caption and the Results text
        ax.axvline(row["tuning_ricker_specific_m"], color="#009E73", lw=1.0,
                   ls="--", label="Ricker-specific prediction")
        ax.axvline(row["tuning_lambda4_m"], color="#D55E00", lw=1.0, ls=":",
                   label="$\\lambda/4$ rule")
        ax.plot(row["tuning_measured_m"], sub["amplitude"].max(), "v",
                color="black", ms=4.5, label="Measured tuning thickness")
        ax.set_xlabel("Thickness (m)")
        panel_title(ax, next(letters), f"{f_dom:.0f} Hz")
        if j == 0:
            ax.set_ylabel("Max. |amplitude| (–)")
        else:
            ax.set_yticklabels([])
        ax.set_xlim(0, 50)
        ax.set_xticks([0, 20, 40])
        ax.set_ylim(0.0, amp_max)  # shared scale for cross-frequency reading
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2,
               frameon=False, columnspacing=1.2)
    return fig


def main() -> None:
    """Compute, check against the stored CSVs, render and export F4."""
    sections, curves, summary = compute()
    keep_results_csv(curves, RESULTS_DIR / "wedge_tuning_curves.csv")
    keep_results_csv(summary, RESULTS_DIR / "wedge_tuning_summary.csv")
    fig = make_figure(sections, curves, summary)
    pdf, png = save_manuscript(fig, "F04_wedge_tuning")
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
