"""Manuscript figure F7: noise/repeatability calibration.

Panels (a-c): the representative 2D difference section (monitor minus
baseline, Phase 4 stored sections) under calibrated noise and
non-repeatability at low/medium/high NRMS (10/30/60%), using the
production master scales of the detection runs, each annotated with two
measures of the null NRMS in the dashed windows: the median over trace
pairs (the measure the calibration sets) and the section-pooled value
(about 1.2x higher for the same noise). Panel (d): achieved-vs-target
null NRMS of the production null ensembles at 30 Hz (median and
10th-90th percentiles over the realizations of each ensemble) with the
1:1 line.

Reads results/noise_calibration_phase6.csv (production master scale per
frequency and target NRMS) and results/achieved_nrms_production.csv
(achieved NRMS of the production null ensembles). The figure never
recalibrates and never writes to results/.

Run: ``.venv/bin/python -m src.figures.f07_noise_calibration``
(Requires results/sections2d/representative_sections.npz from Phase 4;
regenerate with ``python -m src.figures.f06_sections2d`` if absent.)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import SEED
from src.figures.f06_sections2d import SECTIONS_NPZ
from src.figures.style import (FIG_WIDTH_IN, apply_style, panel_title,
                               save_manuscript)
from src.noise import NoiseParams, make_survey_pair, nrms_percent, rms

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

DISPLAY_TARGETS = (10.0, 30.0, 60.0)
F_DOM_HZ = 30.0
DT_S = 0.0005
# null-NRMS measurement windows of panels a-c (receiver x [m], time [s])
X_NULL_M = ((1200.0, 1450.0), (2550.0, 2800.0))
T_NULL_S = (1.05, 1.25)


def make_figure(scales: pd.DataFrame, prod: pd.DataFrame) -> plt.Figure:
    """Render F7 from the production scales, the production achieved
    NRMS, and the stored 2D sections."""
    apply_style()
    z = np.load(SECTIONS_NPZ)
    base2d, mon2d = z["baseline"], z["monitor"]
    t2d, rx = z["t_s"], z["rec_x_m"]
    t_win = (t2d >= 0.7) & (t2d <= 1.3)
    # Null-NRMS measurement, like-for-like with the 1D calibration: the
    # deep-reflector window on near-offset traces OUTSIDE the plume
    # footprint (1500-2500 m) and free of the direct arrival. A window
    # containing the direct wave inflates NRMS (static shifts act on the
    # ~50x larger direct amplitude) and would also corrupt the additive-
    # noise reference RMS - observed in the first render as 41/48/71%
    # annotations against 10/30/60% targets.
    t_null = (t2d >= T_NULL_S[0]) & (t2d <= T_NULL_S[1])
    x_null = np.zeros_like(rx, dtype=bool)
    for x0, x1 in X_NULL_M:
        x_null |= (rx >= x0) & (rx <= x1)
    ref = rms(base2d[np.ix_(t_null, x_null)])

    fig = plt.figure(figsize=(FIG_WIDTH_IN, 2.95))
    # (a-c) share one horizontal colorbar beneath them; (d) spans both
    # gridspec rows
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.045],
                          width_ratios=[1, 1, 1, 1.35])
    axes = [fig.add_subplot(gs[0, k]) for k in range(3)]
    axes.append(fig.add_subplot(gs[:, 3]))
    vmax = None
    mesh = None
    for k, target in enumerate(DISPLAY_TARGETS):
        ax = axes[k]
        row = scales[(scales.f_dom_hz == F_DOM_HZ)
                     & (scales.target_nrms_percent == target)].iloc[0]
        params = NoiseParams().scaled(float(row["master_scale"]))
        rng = np.random.default_rng(SEED + 10 + k)
        a, b = make_survey_pair(
            base2d, mon2d, DT_S, F_DOM_HZ, params, rng, signal_rms_ref=ref
        )
        diff = b - a
        # Annotation: two measures of the null NRMS over an ensemble of
        # true null pairs (no plume in either survey). The median over
        # all trace pairs is the measure the 1D calibration sets (the
        # K&C metric is per trace pair; the manuscript reports NRMS as the
        # trace-pair median). Section pooling samples the RMS of the
        # per-trace draw distribution and runs ~1.2x higher for the same
        # noise. Showing both lets the reader see
        # that the panels sit on target and why the pooled value does
        # not. Both come from the same draws.
        rng_null = np.random.default_rng(SEED + 20 + k)
        pooled_vals = []
        pair_vals = []
        for _ in range(40):
            a0, b0 = make_survey_pair(
                base2d, base2d, DT_S, F_DOM_HZ, params, rng_null,
                signal_rms_ref=ref,
            )
            wa = a0[np.ix_(t_null, x_null)]
            wb = b0[np.ix_(t_null, x_null)]
            pooled_vals.append(nrms_percent(wa, wb))
            pair_vals.extend(nrms_percent(wa[:, j], wb[:, j])
                             for j in range(wa.shape[1]))
        pooled2d = float(np.median(pooled_vals))
        pair2d = float(np.median(pair_vals))
        print(f"target {target:.0f}%: trace-pair median {pair2d:.2f}%, "
              f"pooled median {pooled2d:.2f}%")
        if vmax is None:
            vmax = 0.5 * float(np.abs(diff[t_win, :]).max())
        # normalized by the shared clip level (half the peak of panel a
        # in the display window), so the colorbar reads -1 to 1
        mesh = ax.pcolormesh(rx / 1e3, t2d, diff / vmax, cmap="RdBu_r",
                             vmin=-1.0, vmax=1.0, shading="nearest",
                             rasterized=True)
        ax.set_ylim(1.3, 0.7)
        ax.set_xticks([1, 2, 3])
        panel_title(ax, "abc"[k], f"Target {target:.0f}%")
        ax.set_xlabel("Receiver $x$ (km)")
        # null NRMS of the plume-free windows (caption wording), at the
        # top of the panel, above the reservoir events, so the dashed
        # measurement windows near the bottom stay fully visible
        ax.text(0.5, 0.975,
                f"Trace-pair {pair2d:.0f}%\nPooled {pooled2d:.0f}%",
                transform=ax.transAxes, ha="center", va="top",
                linespacing=1.1,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        if k == 0:
            # mark the null-NRMS measurement windows (a reader must see
            # what region the annotation refers to)
            for x0, x1 in X_NULL_M:
                ax.add_patch(plt.Rectangle((x0 / 1e3, T_NULL_S[0]),
                                           (x1 - x0) / 1e3,
                                           T_NULL_S[1] - T_NULL_S[0],
                                           fill=False,
                                           edgecolor="black", ls="--",
                                           lw=0.7))
            ax.set_ylabel("Two-way time (s)")
        else:
            ax.set_yticklabels([])
    cbar = fig.colorbar(mesh, cax=fig.add_subplot(gs[1, 0:3]),
                        orientation="horizontal")
    cbar.set_label("Normalized difference amplitude (–), clipped at ±1")
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])

    ax = axes[3]
    p30 = prod[prod.f_dom_hz == F_DOM_HZ].sort_values("nominal_nrms_percent")
    targets = p30.nominal_nrms_percent.to_numpy()
    med = p30.achieved_median.to_numpy()
    lo = p30.achieved_p10.to_numpy()
    hi = p30.achieved_p90.to_numpy()
    ax.plot([0, 150], [0, 150], color="0.6", lw=0.8, zorder=1,
            label="1:1 line")
    ax.errorbar(targets, med, yerr=[med - lo, hi - med], fmt="o",
                color="#0072B2", ms=3.5, capsize=2.5, lw=0.9, zorder=2,
                label="Median and\n10th–90th pct.")
    ax.set_xlabel("Target NRMS (%)")
    ax.set_ylabel("Achieved NRMS (%)")
    # y range covers the largest p90 (about 120% at target 60%); the
    # spread is asymmetric, a property of single-trace-pair draws
    ax.set_xlim(0, 70)
    ax.set_ylim(0, 150)  # headroom keeps the legend above the whiskers
    ax.set_yticks([0, 25, 50, 75, 100, 125, 150])
    ax.set_xticks([0, 20, 40, 60])
    # the realization count is in the caption (\nNNull), so the legend
    # carries no title and its second entry clears the 60% whisker cap
    panel_title(ax, "d", f"{F_DOM_HZ:.0f} Hz")
    ax.legend(loc="upper left", frameon=False)
    return fig


def main() -> None:
    """Read the stored production calibration and achieved NRMS; render."""
    scales = pd.read_csv(RESULTS_DIR / "noise_calibration_phase6.csv")
    prod = pd.read_csv(RESULTS_DIR / "achieved_nrms_production.csv")
    print(scales[scales.f_dom_hz == F_DOM_HZ].to_string(index=False))
    fig = make_figure(scales, prod)
    pdf, png = save_manuscript(fig, "F07_noise_calibration")
    print(f"wrote {pdf}\nwrote {png}")

if __name__ == "__main__":
    main()
