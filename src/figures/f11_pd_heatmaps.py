"""Manuscript figure F11: P_D heatmaps over (thickness x saturation).

Rows = detectors (energy, matched, CNN mean over seeds), columns = the
six NRMS levels, at the primary 30 Hz wavelet and P_FA = 0.05, with the
P_D = 0.9 threshold contour overlaid (the F9 curves are extracted from
these maps). 15 and 45 Hz versions go to the supplement (S06/S07).

Data: results/detection_grid.csv + results/detection_cnn.csv.

Run: ``.venv/bin/python -m src.figures.f11_pd_heatmaps``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from src.figures.style import (FIG_WIDTH_IN, apply_style, panel_label,
                               save_manuscript)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
DETECTOR_ROWS = ("energy", "matched", "cnn")
NRMS_LEVELS = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
PD_TARGET = 0.9   # detection criterion (ledger key pd_target)
PFA = 0.05        # headline false-alarm probability (pfa_headline)


def load_pd_tables() -> pd.DataFrame:
    grid = pd.read_csv(RESULTS_DIR / "detection_grid.csv")
    grid = grid.rename(columns={"pd_pfa0.05": "pd"})
    grid = grid[["detector", "f_dom_hz", "nrms_target", "thickness_m",
                 "s_co2", "pd"]]
    cnn = pd.read_csv(RESULTS_DIR / "detection_cnn.csv")
    cnn = cnn.rename(columns={"pd_pfa005": "pd"})
    cnn = cnn[["detector", "f_dom_hz", "nrms_target", "thickness_m",
               "s_co2", "pd"]]
    return pd.concat([grid, cnn], ignore_index=True)


ROW_LABELS = {"energy": "Energy detector", "matched": "Matched filter",
              "cnn": "CNN"}


def make_figure(table: pd.DataFrame, f_dom_hz: float = 30.0) -> plt.Figure:
    """P_D map grid at one wavelet frequency (30 Hz = F11; 15/45 Hz =
    the supplement figures S06/S07)."""
    apply_style()
    t30 = table[table.f_dom_hz == f_dom_hz]
    fig, axes = plt.subplots(len(DETECTOR_ROWS), len(NRMS_LEVELS),
                             figsize=(FIG_WIDTH_IN, 3.9), sharex=True,
                             sharey=True)
    mesh = None
    for i, det in enumerate(DETECTOR_ROWS):
        for j, nrms in enumerate(NRMS_LEVELS):
            ax = axes[i, j]
            sub = t30[(t30.detector == det) & (t30.nrms_target == nrms)]
            cell = sub.pivot(index="thickness_m", columns="s_co2",
                             values="pd")
            h = cell.index.to_numpy()
            s = cell.columns.to_numpy()
            mesh = ax.pcolormesh(s, h, cell.to_numpy(), cmap="viridis",
                                 vmin=0.0, vmax=1.0, shading="nearest",
                                 rasterized=True)
            # contour a hair below the target: P_D sits exactly at the
            # target along some rows (a quantized proportion, 36/40), and
            # a contour AT the level then traces collapsed loops that
            # render as solid bars or isolated dashes
            ax.contour(s, h, cell.to_numpy(), levels=[PD_TARGET - 1e-6],
                       colors="white", linewidths=0.9, linestyles="--")
            # panel letters in reading order, (a)-(r), so single panels
            # can be cited from the captions. No white backing: a box hid
            # parts of the P_D contour in (e), (f), (k), (l) and (r), and
            # the top-left cells under the letter have P_D >= 0.65 in
            # every panel at 15, 30 and 45 Hz (light viridis), so black
            # letters read without one.
            panel_label(ax, "abcdefghijklmnopqr"[i * len(NRMS_LEVELS) + j],
                        inside=True)
            if i == 0:
                ax.set_title(f"NRMS {nrms:.0f}%")
            if i == len(DETECTOR_ROWS) - 1:
                ax.set_xlabel("$S_{\\mathrm{CO_2}}$ (–)")
            if j == 0:
                ax.set_ylabel(f"{ROW_LABELS[det]}\n$h$ (m)")
            ax.set_yscale("log")
            ax.set_yticks([1, 2, 5, 10, 20, 50])
            ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            ax.set_xticks([0.5, 1.0])
            ax.set_xticklabels(["0.5", "1"])
    cbar = fig.colorbar(mesh, ax=axes, location="right", pad=0.015,
                        shrink=0.85, aspect=25)
    cbar.set_label(f"$P_D$ at $P_{{\\mathrm{{FA}}}}$ = {PFA:g} (–)")
    fig.suptitle(f"$f_d$ = {f_dom_hz:.0f} Hz")
    return fig


def main() -> None:
    fig = make_figure(load_pd_tables())
    pdf, png = save_manuscript(fig, "F11_pd_heatmaps")
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
