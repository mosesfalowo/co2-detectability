"""Manuscript figure F5: 4D attribute maps vs (thickness x saturation).

Two attribute rows - deep-reflector push-down (measured, ms) and maximum
|difference amplitude| in the wedge window - over the (CO2 thickness x
saturation) grid, one column per fluid mixing law, at the primary 30 Hz
wavelet. Also checks the full attribute table over all study frequencies
and mixing laws against results/wedge_attributes_4d.csv (written only if
absent; the truth-vs-attribute table used by later phases).

Run: ``.venv/bin/python -m src.figures.f05_wedge_4d_attributes``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.earthmodels import reference_fluids
from src.figures.style import (FIG_WIDTH_IN, apply_style, keep_results_csv,
                               panel_title, save_manuscript)
from src.modeling1d import WAVELET_FREQUENCIES_HZ, wedge_4d_attributes

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

THICKNESSES_M = np.arange(0.0, 51.0, 1.0)
SATURATIONS = np.arange(0.05, 1.0001, 0.05)
# mixing-law names as in the manuscript (Reuss-Wood, Brie, Hill, Voigt)
LAW_TITLES = {
    "reuss": "Reuss–Wood",
    "brie": "Brie",
    "hill": "Hill",
    "voigt": "Voigt",
}
F_PRIMARY_HZ = 30.0


def compute_full_table() -> pd.DataFrame:
    """4D attributes for all laws and frequencies (long format, SI)."""
    fluids = reference_fluids()
    frames = []
    for law in LAW_TITLES:
        for f_dom in WAVELET_FREQUENCIES_HZ:
            frames.append(
                wedge_4d_attributes(
                    THICKNESSES_M, SATURATIONS, f_dom, law, fluids=fluids
                )
            )
    return pd.concat(frames, ignore_index=True)


def make_figure(table: pd.DataFrame) -> plt.Figure:
    """Render F5 from the full attribute table (30 Hz subset)."""
    apply_style()
    sub30 = table[table["f_dom_hz"] == F_PRIMARY_HZ]
    attrs = [
        ("pushdown_measured_s", "Push-down (ms)", 1e-3),
        ("diff_amp_max", "Max. |difference| (–)", 1.0),
    ]
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 3.9))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.07])
    letters = iter("abcdefgh")
    for i, (key, label, divisor) in enumerate(attrs):
        vmax = float((sub30[key] / divisor).max())
        mesh = None
        for j, (law, title) in enumerate(LAW_TITLES.items()):
            ax = fig.add_subplot(gs[i, j])
            cell = sub30[sub30["mixing_law"] == law].pivot(
                index="thickness_m", columns="s_co2", values=key
            )
            mesh = ax.pcolormesh(
                cell.columns.to_numpy(),
                cell.index.to_numpy(),
                cell.to_numpy() / divisor,
                cmap="viridis",
                vmin=0.0,
                vmax=vmax,
                shading="nearest",
                rasterized=True,
            )
            panel_title(ax, next(letters), title)
            ax.set_xticks([0.5, 1.0])
            ax.set_xticklabels(["0.5", "1"])
            ax.set_yticks([0, 25, 50])
            if i == 1:
                ax.set_xlabel(r"$S_{\mathrm{CO_2}}$ (–)")
            else:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel("Thickness (m)")
            else:
                ax.set_yticklabels([])
        cbar = fig.colorbar(mesh, cax=fig.add_subplot(gs[i, 4]))
        cbar.set_label(label)
    fig.suptitle(f"$f_d$ = {F_PRIMARY_HZ:.0f} Hz")
    return fig


def main() -> None:
    """Compute the table, check the CSV, render and export F5."""
    table = compute_full_table()
    keep_results_csv(table, RESULTS_DIR / "wedge_attributes_4d.csv")
    fig = make_figure(table)
    pdf, png = save_manuscript(fig, "F05_wedge_4d_attributes")
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
