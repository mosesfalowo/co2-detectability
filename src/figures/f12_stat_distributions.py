"""Manuscript figure F12: detector-statistic distributions (null vs plume).

Rows: energy detector (top) and matched filter (bottom); columns: hard /
marginal / easy representative cells (1 / 2 / 6 m at S_CO2 = 0.8, NRMS
30%, 30 Hz; ordering matches F8). Null (1200 realizations) and plume (40
held-out test realizations) histograms with the P_FA = 0.05 decision
threshold marked - the figure that makes the ROC results interpretable.

Data: results/raw_stats_representative.npz (src.run_phase6_analysis).

Run: ``.venv/bin/python -m src.figures.f12_stat_distributions``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from src.detect import threshold_at_pfa
from src.figures.style import (FIG_WIDTH_IN, apply_style, panel_title,
                               save_manuscript)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
NRMS_SHOW = 30
CELLS = ((1.0, 0.8, "hard"), (2.0, 0.8, "marginal"),
         (6.0, 0.8, "easy"))  # ordering matches F8


STAT_LABELS = {
    "energy": "Energy statistic $\\Lambda_E$ (–)",
    "matched": "Matched statistic $\\Lambda_M$ (–)",
}


def make_figure() -> plt.Figure:
    apply_style()
    z = np.load(RESULTS_DIR / "raw_stats_representative.npz")
    fig, axes = plt.subplots(2, 3, figsize=(FIG_WIDTH_IN, 3.85))
    letters = iter("abcdef")
    for i, det in enumerate(("energy", "matched")):
        for j, (h, s, tag) in enumerate(CELLS):
            ax = axes[i, j]
            if det == "energy":
                nulls = z[f"null_energy_{NRMS_SHOW}"]
            else:
                nulls = z[f"null_matched_{NRMS_SHOW}_{h:g}_{s:g}"]
            sig = z[f"sig_{det}_{NRMS_SHOW}_{h:g}_{s:g}"]
            thr = threshold_at_pfa(nulls, 0.05)
            lo = min(nulls.min(), sig.min())
            hi = max(nulls.max(), sig.max())
            bins = np.linspace(lo, hi, 26)  # 40 plume samples: fewer bins
            n_null, _, _ = ax.hist(nulls, bins=bins, density=True,
                                   alpha=0.65, color="0.55", label="Null")
            n_sig, _, _ = ax.hist(sig, bins=bins, density=True, alpha=0.65,
                                  color="#D55E00", label="Plume (held out)")
            # headroom above the tallest bar, so the white-backed P_D
            # label never hides a bar top (at the default limit, about
            # 8.9 in (d), the label covered the tallest plume bar, 8.46,
            # from about 7.6 up)
            ax.set_ylim(0.0, 1.3 * max(n_null.max(), n_sig.max()))
            ax.axvline(thr, color="black", lw=1.0, ls="--",
                       label="Threshold at $P_{\\mathrm{FA}}$ = 0.05")
            pd_val = float(np.mean(sig > thr))
            # white backing keeps the value legible over a bar
            ax.text(0.97, 0.95, f"$P_D$ = {pd_val:.2f}",
                    transform=ax.transAxes, ha="right", va="top",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
            panel_title(ax, next(letters), f"$h$ = {h:g} m")
            if j == 0:
                ax.set_ylabel("Probability density (–)")
            ax.set_xlabel(STAT_LABELS[det])
            ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
            ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3,
               frameon=False, columnspacing=1.2)
    # one x position for the two y labels: the narrow 0-9 ticks of (d)
    # otherwise push its label 9 pt right of the (a) label
    fig.align_ylabels(axes[:, 0])
    return fig


def main() -> None:
    fig = make_figure()
    pdf, png = save_manuscript(fig, "F12_stat_distributions")
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
