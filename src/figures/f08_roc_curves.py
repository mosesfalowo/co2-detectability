"""Manuscript figure F8: ROC curves per detector at representative cells.

Panels (a-c): ROC curves for the energy detector, matched filter, and
CNN (seed 0, retrained here for its logits; held-out test data) at
hard/marginal/easy cells (1/2/6 m, S = 0.8) at NRMS 30%, 30 Hz, with
per-detector AUC values annotated (near-perfect curves overplot along
the axes). Panel (d): the energy detector's ROC for the
marginal 2 m cell across NRMS levels 10/30/60%.

Data: results/raw_stats_representative.npz + a seed-0 CNN retrain per
NRMS level (deterministically seeded; ~1 min on MPS).

Run: ``.venv/bin/python -m src.figures.f08_roc_curves``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.detect import auc_mannwhitney, roc_curve
from src.figures.style import (DETECTOR_COLORS, DETECTOR_NAMES, FIG_WIDTH_IN,
                               apply_style, panel_title, save_manuscript)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
CELLS = ((1.0, 0.8, "hard"), (2.0, 0.8, "marginal"), (6.0, 0.8, "easy"))
NRMS_SHOW = 30
NRMS_PANEL_D = (10, 30, 60)


def cnn_logits_for(nrms_levels: tuple[int, ...]) -> dict:
    """Retrain the seed-0 CNN per NRMS level and collect test logits."""
    from src.cnn import _logits, build_ensemble_data, train_one
    from src.config import get_torch_device, set_seeds
    from src.detect import NoiseScales, build_signal_library

    set_seeds()
    device = get_torch_device()
    lib = build_signal_library()
    scales = NoiseScales.load_or_calibrate(lib)
    out = {}
    for nrms in nrms_levels:
        data = build_ensemble_data(lib, 30.0, float(nrms), scales)
        model, _ = train_one(data, seed=0, device=device)
        out[nrms] = {
            "null": _logits(model, data.null_test, device),
            "cells": {
                (h, s): _logits(model, data.sig_test_by_cell[(h, s)], device)
                for (h, s, _) in CELLS
            },
        }
    return out


def make_figure() -> plt.Figure:
    apply_style()
    z = np.load(RESULTS_DIR / "raw_stats_representative.npz")
    cnn = cnn_logits_for((NRMS_SHOW,))
    fig, axs = plt.subplots(2, 2, figsize=(FIG_WIDTH_IN, 4.7), sharex=True,
                            sharey=True)
    axes = axs.ravel()
    letters = iter("abcd")
    det_colors = DETECTOR_COLORS  # shared across figures
    det_styles = {"energy": "-", "matched": "--", "cnn": ":"}

    for j, (h, s, tag) in enumerate(CELLS):
        ax = axes[j]
        curves = {
            "energy": (z[f"sig_energy_{NRMS_SHOW}_{h:g}_{s:g}"],
                       z[f"null_energy_{NRMS_SHOW}"]),
            "matched": (z[f"sig_matched_{NRMS_SHOW}_{h:g}_{s:g}"],
                        z[f"null_matched_{NRMS_SHOW}_{h:g}_{s:g}"]),
            "cnn": (cnn[NRMS_SHOW]["cells"][(h, s)],
                    cnn[NRMS_SHOW]["null"]),
        }
        for k, (det, (sig, nul)) in enumerate(curves.items()):
            roc = roc_curve(sig, nul)
            ax.plot(roc.p_fa, roc.p_d, color=det_colors[det], lw=1.2,
                    ls=det_styles[det], label=DETECTOR_NAMES[det])
            ax.text(0.97, 0.36 - 0.12 * k,
                    f"AUC {auc_mannwhitney(sig, nul):.3f}",
                    transform=ax.transAxes, ha="right",
                    color=det_colors[det])
        ax.plot([0, 1], [0, 1], color="0.75", lw=0.6, zorder=0)
        panel_title(ax, next(letters),
                    f"$h$ = {h:g} m, NRMS {NRMS_SHOW}%")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("$P_D$ (–)")
    axes[2].set_ylabel("$P_D$ (–)")
    # legend in the empty middle of (c), clear of the AUC column
    axes[2].legend(loc="center right", bbox_to_anchor=(1.0, 0.68),
                   framealpha=1.0, edgecolor="none")

    ax = axes[3]
    h, s = 2.0, 0.8  # marginal cell: spans P_D ~1.0 to ~0.25 across NRMS
    # one hue, the energy-detector green of panels a-c, in three
    # lightness levels (pink and light blue mean 15 and 45 Hz in
    # Figure 7); NRMS 10% dashed: its near-perfect ROC is otherwise fully
    # overplotted by the NRMS 30% curve
    nrms_colors = {10: "#7FCFB9", 30: DETECTOR_COLORS["energy"],
                   60: "#00402F"}
    nrms_styles = {10: "--", 30: "-", 60: "-"}
    for nrms in NRMS_PANEL_D:
        roc = roc_curve(z[f"sig_energy_{nrms}_{h:g}_{s:g}"],
                        z[f"null_energy_{nrms}"])
        ax.plot(roc.p_fa, roc.p_d, color=nrms_colors[nrms], lw=1.2,
                ls=nrms_styles[nrms], label=f"NRMS {nrms}%")
    ax.plot([0, 1], [0, 1], color="0.75", lw=0.6, zorder=0)
    panel_title(ax, next(letters), "Energy detector, $h$ = 2 m")
    ax.legend(loc="lower right", frameon=False)
    for ax in axes[2:]:
        ax.set_xlabel("$P_{\\mathrm{FA}}$ (–)")
    fig.suptitle("$S_{\\mathrm{CO_2}}$ = 0.8, $f_d$ = 30 Hz")
    return fig


def main() -> None:
    fig = make_figure()
    pdf, png = save_manuscript(fig, "F08_roc_curves")
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
