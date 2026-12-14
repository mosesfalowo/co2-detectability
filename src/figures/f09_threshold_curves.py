"""Manuscript figure F9 (HEADLINE): minimum detectable thickness and CO2
mass-per-area vs NRMS, per detector and frequency, with uncertainty.

Panels: (a) minimum detectable thickness (S_CO2 = 0.8 column) and
(b) minimum detectable mass-per-area (over the full thickness x
saturation grid) vs NRMS at the primary 30 Hz, per detector, at
P_FA = 0.05; (c, d) the same two quantities for the energy detector
across the three wavelet frequencies. Uncertainty: bootstrap 10-90
percentile bands (B = 200, joint null + signal resampling) for the
energy/matched/mismatched detectors; mean +/- std across >= 3 training
seeds for the CNN (all CNN values are held-out test results).

Data: results/min_detectable.csv (src.run_phase6_analysis).

Run: ``.venv/bin/python -m src.figures.f09_threshold_curves``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import matplotlib.ticker as mticker

from src.figures.style import (DETECTOR_COLORS, DETECTOR_NAMES, FIG_WIDTH_IN,
                               apply_style, panel_title, save_manuscript)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

# Legend names as in the manuscript: the matched filter correlates with
# the exact noise-free signature (an oracle template, see Methods); the
# generic-template filter is "Generic template" (style.DETECTOR_NAMES).
DET_LABELS = {
    "matched": "Matched filter (oracle template)",
    "cnn": DETECTOR_NAMES["cnn"],
    "energy": DETECTOR_NAMES["energy"],
    "mismatched": DETECTOR_NAMES["mismatched"],
}
DET_COLORS = DETECTOR_COLORS  # shared across figures
FREQ_STYLES = {15.0: ":", 30.0: "-", 45.0: "--"}
FREQ_COLORS = {15.0: "#CC79A7", 30.0: "#009E73", 45.0: "#56B4E9"}
GRID_FLOOR_THICKNESS_M = 1.0
# grid minimum of m_A: 1 m x porosity x S_CO2 = 0.1 x rho_CO2
GRID_FLOOR_MASS_KG_M2 = 25.29
MASS_TICKS = [25, 50, 100, 200, 400, 800, 1600]
# horizontal offsets (NRMS points) that keep coincident series apart, so
# censored open markers at the grid floor are not hidden under another
# series' marker (the caption states the offset)
DET_OFFSET = {"energy": -1.8, "matched": -0.6, "cnn": 0.6, "mismatched": 1.8}
FREQ_OFFSET = {15.0: -1.2, 30.0: 0.0, 45.0: 1.2}


def _log_mass_axis(ax: plt.Axes) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.FixedLocator(MASS_TICKS))
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.yaxis.set_minor_locator(mticker.NullLocator())


def _censored(ax: plt.Axes, sub: pd.DataFrame, ycol: str, floor: float,
              color: str, dx: float = 0.0) -> None:
    """Open markers on values at the grid floor (censored)."""
    cens = sub[sub[ycol] <= floor * 1.0001]
    ax.plot(cens.nrms_target + dx, cens[ycol], "o", ms=4.0, mfc="white",
            mec=color, mew=0.9, zorder=5)


def make_figure(table: pd.DataFrame) -> plt.Figure:
    apply_style()
    t05 = table[table.p_fa == 0.05] if "p_fa" in table else table
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH_IN, 4.6))
    quantities = (
        ("min_thickness_m", "min_thickness_p10", "min_thickness_p90",
         "Min. detectable $h$ (m)", GRID_FLOOR_THICKNESS_M),
        ("min_mass_kg_m2", "min_mass_p10", "min_mass_p90",
         "Min. detectable mass (kg/m²)", GRID_FLOOR_MASS_KG_M2),
    )
    titles = {
        (0, 0): ("a", "Thickness, $S_{\\mathrm{CO_2}}$ = 0.8, 30 Hz"),
        (0, 1): ("b", "Mass per area, 30 Hz"),
        (1, 0): ("c", "Energy detector, thickness"),
        (1, 1): ("d", "Energy detector, mass"),
    }
    for col, (ycol, lo_col, hi_col, ylabel, floor) in enumerate(quantities):
        ax = axes[0, col]
        for det, label in DET_LABELS.items():
            sub = t05[(t05.detector == det) & (t05.f_dom_hz == 30.0)]
            sub = sub.sort_values("nrms_target")
            x = sub.nrms_target + DET_OFFSET[det]
            if det == "cnn":
                std_col = ("min_thickness_seed_std" if col == 0
                           else "min_mass_seed_std")
                ax.errorbar(x, sub[ycol], yerr=sub[std_col],
                            color=DET_COLORS[det], label=label, marker="o",
                            ms=3, capsize=2, lw=1.1)
            else:
                ax.plot(x, sub[ycol], color=DET_COLORS[det],
                        label=label, marker="o", ms=3, lw=1.1)
                ax.fill_between(x, sub[lo_col], sub[hi_col],
                                color=DET_COLORS[det], alpha=0.18, lw=0)
            _censored(ax, sub, ycol, floor, DET_COLORS[det],
                      DET_OFFSET[det])
        ax.set_xlabel("NRMS (%)")
        ax.set_ylabel(ylabel)
        if col == 1:
            _log_mass_axis(ax)
        else:
            ax.set_ylim(bottom=0.0)  # shows the 1 m grid floor
        panel_title(ax, *titles[(0, col)])

        ax = axes[1, col]
        for f_dom, ls in FREQ_STYLES.items():
            sub = t05[(t05.detector == "energy") & (t05.f_dom_hz == f_dom)]
            sub = sub.sort_values("nrms_target")
            x = sub.nrms_target + FREQ_OFFSET[f_dom]
            ax.plot(x, sub[ycol], color=FREQ_COLORS[f_dom],
                    ls=ls, marker="o", ms=3, lw=1.1,
                    label=f"{f_dom:.0f} Hz")
            ax.fill_between(x, sub[lo_col], sub[hi_col],
                            color=FREQ_COLORS[f_dom], alpha=0.15, lw=0)
            _censored(ax, sub, ycol, floor, FREQ_COLORS[f_dom],
                      FREQ_OFFSET[f_dom])
        ax.set_xlabel("NRMS (%)")
        ax.set_ylabel(ylabel)
        if col == 0:
            ax.legend(loc="upper left", frameon=False)
            ax.set_ylim(bottom=0.0)
        else:
            _log_mass_axis(ax)
        panel_title(ax, *titles[(1, col)])
    for ax in axes.ravel():
        ax.set_xticks([10, 20, 30, 40, 50, 60])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2,
               frameon=False, columnspacing=1.2)
    return fig


def main() -> None:
    table = pd.read_csv(RESULTS_DIR / "min_detectable.csv")
    # CNN rows have no p_fa=0.01 duplicates issue: they carry p_fa column too
    fig = make_figure(table)
    pdf, png = save_manuscript(fig, "F09_threshold_curves")
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
