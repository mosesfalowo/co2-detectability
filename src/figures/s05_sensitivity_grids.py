"""Supplementary figure S05: full sensitivity grids underlying F10.

Panel (a): minimum detectable thickness for every OAT variant at both
NRMS levels (slope chart; censored values shown at the 50 m grid
maximum with open markers). Panel (b): the mixing-law x dry-frame
factorial at NRMS 30% (table heatmap; the consolidated row is censored
- no thickness on the 1-50 m grid reaches P_D >= 0.9).

Data: results/sensitivity_oat.csv, results/sensitivity_factorial.csv.

Run: ``.venv/bin/python -m src.figures.s05_sensitivity_grids``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from src.figures.style import (FIG_WIDTH_IN, apply_style, panel_title,
                               save_manuscript)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
GRID_MAX_M = 50.0


# variant names as in the manuscript (Sensitivity design)
NAMES = {
    "baseline": "Baseline", "law_brie": "Brie mixing",
    "law_hill": "Hill mixing", "law_voigt": "Voigt mixing",
    "frame_soft_carcione": "Soft frame",
    "frame_consolidated": "Consolidated frame",
    "noise_red": "Noise tilted low", "noise_blue": "Noise tilted high",
    "phase_none": "Phase rotation removed",
    "phase_double": "Phase rotation doubled",
    "detector_matched": "Matched filter",
    "detector_mismatched": "Generic template",
    "background_half": "Background halved",
    "background_double": "Background doubled",
}


def make_figure() -> plt.Figure:
    apply_style()
    oat = pd.read_csv(RESULTS_DIR / "sensitivity_oat.csv")
    fact = pd.read_csv(RESULTS_DIR / "sensitivity_factorial.csv")
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 5.0))
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.0, 1.0])
    ax = top.subplots()

    variants = [v for v in oat.variant.unique()]
    y = np.arange(len(variants))
    for k, nrms in enumerate((30.0, 60.0)):
        dodge = -0.16 if k == 0 else 0.16  # double-censored rows: both
        # series at exactly x = 50 would overplot
        sub = oat[oat.nrms_target == nrms].set_index("variant").loc[variants]
        vals = sub.min_thickness_m.to_numpy()
        cens = np.isnan(vals)
        floor = vals <= 1.0001  # grid-floor censoring, marked like F10
        shown = np.where(cens, GRID_MAX_M, vals)
        color = "#0072B2" if k == 0 else "#D55E00"
        solid = ~cens & ~floor
        ax.plot(shown[solid], y[solid] + dodge, "o", ms=3.5, color=color,
                label=f"NRMS {nrms:.0f}%")
        open_pts = cens | floor
        ax.plot(shown[open_pts], y[open_pts] + dodge, "o", ms=4,
                mfc="white", mec=color, mew=1.0)
        lo = sub.min_thickness_p10.to_numpy()
        hi = sub.min_thickness_p90.to_numpy()
        ok = ~np.isnan(lo) & ~np.isnan(hi)
        ax.hlines(y[ok] + dodge, lo[ok], hi[ok], color=color, lw=2.0,
                  alpha=0.35)
    ax.plot([], [], "o", ms=4, mfc="white", mec="0.3", mew=1.0,
            label="Censored (grid floor or maximum)")
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES.get(v, v) for v in variants])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.85, 70)  # censored markers at 50 must sit inside
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "≥50"])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Min. detectable $h$ (m)")
    # upper right is empty; lower right hid the censored doubled-
    # background marker at 50 m
    ax.legend(loc="upper right", frameon=True, framealpha=1.0,
              edgecolor="none")
    panel_title(ax, "a", "One-at-a-time variants (bands: bootstrap "
                "10th–90th percentiles)")

    ax = bottom.subplots()
    cell = fact.pivot(index="rock_case", columns="mixing_law",
                      values="min_thickness_m")
    cell = cell.reindex(index=["carcione_soft", "utsira_unconsolidated",
                               "consolidated_sand"],
                        columns=["reuss", "brie", "hill", "voigt"])
    data = cell.to_numpy()
    shown = np.where(np.isnan(data), GRID_MAX_M, data)
    # log color scale: on a linear 0-50 m scale every uncensored cell
    # (1.75-2.88 m) shared one dark color; censored cells are drawn at
    # the 50 m grid maximum, a lower bound (labeled "≥50")
    mesh = ax.pcolormesh(np.arange(5), np.arange(4), shown, cmap="viridis",
                         norm=LogNorm(vmin=1.0, vmax=GRID_MAX_M),
                         shading="flat", rasterized=True)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            txt = "≥50" if np.isnan(data[i, j]) else f"{data[i, j]:.2f}"
            # luminance-aware text: white on the bright viridis maximum
            # is unreadable
            bright = shown[i, j] > 0.6 * GRID_MAX_M
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center",
                    color="black" if bright else "white")
    ax.set_xticks(np.arange(4) + 0.5)
    ax.set_xticklabels(["Reuss–Wood", "Brie", "Hill", "Voigt"])
    ax.set_yticks(np.arange(3) + 0.5)
    ax.set_yticklabels(["Soft", "Utsira-like", "Consolidated"])
    ax.invert_yaxis()
    ax.set_xlabel("Mixing law")
    ax.set_ylabel("Frame")
    cbar = bottom.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Min. detectable $h$ (m)")
    cbar.set_ticks([1, 2, 5, 10, 20, 50])
    cbar.set_ticklabels(["1", "2", "5", "10", "20", "≥50"])
    cbar.ax.yaxis.set_minor_locator(mticker.NullLocator())
    panel_title(ax, "b", "Frame × mixing law, NRMS 30%")
    return fig


def main() -> None:
    fig = make_figure()
    pdf, png = save_manuscript(fig, "S05_sensitivity_grids")
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
