"""Supplementary figures S1-S4 (Phase 6; journal-supplement standard).

S1: CNN training and validation curves per seed (30 Hz, NRMS 10/30/60).
S2: per-seed variability of CNN minimum-detectable thickness.
S3: matched vs mismatched filter performance comparison.
S4: achieved NRMS distributions across all Monte Carlo null realizations
    (per frequency and NRMS level, calibration window).

One script generates all four (each still regenerable in one command).

Run: ``.venv/bin/python -m src.figures.s_phase6_supplement``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.figures.f09_threshold_curves import FREQ_COLORS, FREQ_STYLES
from src.figures.style import (DETECTOR_COLORS, DETECTOR_NAMES, FIG_WIDTH_IN,
                               OKABE_ITO, apply_style, panel_title,
                               save_manuscript)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def s1_training_curves() -> None:
    curves = pd.read_csv(RESULTS_DIR / "cnn_training_curves.csv")
    apply_style()
    show = (10.0, 30.0, 60.0)
    fig, axes = plt.subplots(2, 3, figsize=(FIG_WIDTH_IN, 3.7), sharex=True)
    letters = iter("abcdef")
    for j, nrms in enumerate(show):
        sub = curves[(curves.f_dom_hz == 30.0) & (curves.nrms_target == nrms)]
        for seed, g in sub.groupby("seed"):
            axes[0, j].plot(g.epoch, g.train_loss, color=OKABE_ITO[seed],
                            label=f"Seed {seed}", lw=1.0)
            axes[1, j].plot(g.epoch, g.val_auc, color=OKABE_ITO[seed], lw=1.0)
        panel_title(axes[0, j], next(letters), f"Loss, NRMS {nrms:.0f}%")
        axes[1, j].set_xlabel("Epoch (–)")
    for j, nrms in enumerate(show):
        panel_title(axes[1, j], next(letters), f"AUC, NRMS {nrms:.0f}%")
    # fixed tick counts: the default 'auto' locator depends on the
    # rendered axis size, and gave the PNG and PDF exports different
    # ticks in panel (e)
    for ax in axes.ravel():
        ax.yaxis.set_major_locator(
            plt.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    axes[0, 0].set_ylabel("Training loss (–)")
    axes[1, 0].set_ylabel("Validation AUC (–)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # no figure title: the caption gives the frequency and the
    # early-stopping rule
    fig.legend(handles, labels, loc="outside lower center", ncols=3,
               frameon=False)
    save_manuscript(fig, "S01_cnn_training_curves")
    plt.close(fig)


def s2_seed_variability() -> None:
    table = pd.read_csv(RESULTS_DIR / "min_detectable.csv")
    cnn = table[(table.detector == "cnn") & (table.p_fa == 0.05)]
    apply_style()
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 2.9))
    for k, f_dom in enumerate((15.0, 30.0, 45.0)):
        sub = cnn[cnn.f_dom_hz == f_dom].sort_values("nrms_target")
        x = sub.nrms_target + (k - 1) * 0.8
        ax.errorbar(x, sub.min_thickness_m,
                    yerr=sub.min_thickness_seed_std, fmt="o", ms=3,
                    ls=FREQ_STYLES[f_dom], capsize=2, lw=1.0,
                    color=FREQ_COLORS[f_dom], label=f"{f_dom:.0f} Hz")
        # thresholds at the 1 m grid floor are censored: open markers,
        # as in Figures 7, S9 and S10
        cens = sub.min_thickness_m <= 1.0 * 1.0001
        ax.plot(x[cens], sub.min_thickness_m[cens], "o", ms=4.0,
                mfc="white", mec=FREQ_COLORS[f_dom], mew=0.9, zorder=5)
    ax.set_xlabel("NRMS (%)")
    ax.set_ylabel("CNN min. detectable $h$ (m)")
    ax.set_xticks([10, 20, 30, 40, 50, 60])
    ax.set_ylim(bottom=0.0)
    # no title: the caption gives the seed count, S_CO2 and P_FA
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", ms=4.0, mfc="white",
                              mec="0.3", ls="none"))
    labels.append("Censored at 1-m grid floor")
    ax.legend(handles, labels, loc="upper left", frameon=False)
    save_manuscript(fig, "S02_cnn_seed_variability")
    plt.close(fig)


def s3_matched_vs_mismatched() -> None:
    table = pd.read_csv(RESULTS_DIR / "min_detectable.csv")
    t = table[table.p_fa == 0.05]
    grid = pd.read_csv(RESULTS_DIR / "detection_grid.csv")
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH_IN, 2.8))
    for det in ("matched", "mismatched"):
        color = DETECTOR_COLORS[det]
        sub = t[(t.detector == det) & (t.f_dom_hz == 30.0)].sort_values(
            "nrms_target")
        axes[0].plot(sub.nrms_target, sub.min_thickness_m, "o-", ms=3,
                     color=color, label=DETECTOR_NAMES[det])
        # open markers: censored at the 1 m grid floor (as in Figure 7)
        cens = sub[sub.min_thickness_m <= 1.0001]
        axes[0].plot(cens.nrms_target, cens.min_thickness_m, "o", ms=4,
                     mfc="white", mec=color, mew=0.9, zorder=5)
        axes[0].fill_between(sub.nrms_target, sub.min_thickness_p10,
                             sub.min_thickness_p90, color=color, alpha=0.18,
                             lw=0)
    axes[0].set_xlabel("NRMS (%)")
    axes[0].set_ylabel("Min. detectable $h$ (m)")
    axes[0].set_xticks([10, 20, 30, 40, 50, 60])
    axes[0].set_ylim(bottom=0.0)
    # 5-m steps, as in Figure 7a, which shows the same two curves
    axes[0].yaxis.set_major_locator(plt.MultipleLocator(5.0))
    panel_title(axes[0], "a", "Thresholds, 30 Hz, $S_{\\mathrm{CO_2}}$ = 0.8")
    axes[0].legend(loc="upper left", frameon=False)
    g30 = grid[(grid.f_dom_hz == 30.0)]
    m = g30[g30.detector == "matched"].set_index(
        ["nrms_target", "thickness_m", "s_co2"])["auc"]
    mm = g30[g30.detector == "mismatched"].set_index(
        ["nrms_target", "thickness_m", "s_co2"])["auc"]
    mm = mm.loc[m.index]
    # one series, so a neutral color: green means the energy detector
    # in the other figures, and the energy detector is not plotted here
    axes[1].scatter(m, mm, s=4, alpha=0.35, color="black", lw=0)
    # range covers every cell: the signed generic-template AUC falls to
    # ~0.41, below one half (the Results text)
    lo = 0.95 * min(float(m.min()), float(mm.min()), 0.5)
    axes[1].plot([lo, 1.0], [lo, 1.0], color="0.5", lw=0.7, label="1:1 line")
    axes[1].axhline(0.5, color="0.5", lw=0.6, ls=":", label="AUC = 0.5")
    # equal limits keep the 1:1 line on the diagonal; 1.03, not 1.01,
    # so the column of cells at matched AUC = 1 (black dots) stands
    # clear of the right spine instead of reading as a doubled frame
    axes[1].set_xlim(lo, 1.03)
    axes[1].set_ylim(lo, 1.03)
    axes[1].set_xlabel("Matched-filter AUC (–)")
    axes[1].set_ylabel("Generic-template AUC (–)")
    axes[1].legend(loc="upper left", frameon=False)  # empty triangle
    panel_title(axes[1], "b", "All 30 Hz cells")
    save_manuscript(fig, "S03_matched_vs_mismatched")
    plt.close(fig)


def s4_achieved_nrms() -> None:
    """Achieved NRMS per null realization, calibration window, all cells."""
    from src.detect import (FREQUENCIES_HZ, NRMS_TARGETS, NoiseScales,
                            build_signal_library, cell_rng,
                            noise_reference_rms)
    from src.earthmodels import build_wedge, reference_fluids
    from src.modeling1d import DT_S, time_axis
    from src.noise import make_survey_pair, nrms_percent

    lib = build_signal_library()
    scales = NoiseScales.load_or_calibrate(lib)
    fluids = reference_fluids()
    bw = build_wedge(0.0, 0.0, fluids=fluids)
    t = time_axis()
    win = (t >= bw.t_deep_s - 0.1) & (t <= bw.t_deep_s + 0.1)
    from src.config import QUICK_RUN

    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH_IN, 2.7), sharey=True)
    n_show = 120 if QUICK_RUN else 400  # QUICK_RUN: notebook smoke test
    for k, f_dom in enumerate(FREQUENCIES_HZ):
        ax = axes[k]
        base = lib[f"base_{int(f_dom)}"]
        ref = noise_reference_rms(lib, f_dom)
        meds = []
        for nrms in NRMS_TARGETS:
            params = scales.params(f_dom, nrms)
            rng = cell_rng("null", f_dom, nrms)
            vals = np.empty(n_show)
            for i in range(n_show):
                a, b = make_survey_pair(base, base, DT_S, f_dom, params,
                                        rng, signal_rms_ref=ref)
                vals[i] = nrms_percent(a[win], b[win])
            parts = ax.violinplot([vals], positions=[nrms], widths=7,
                                  showmedians=True)
            for part in ("cmedians",):
                parts[part].set_linewidth(1.0)
            for body in parts["bodies"]:
                body.set_facecolor(OKABE_ITO[0])
                body.set_alpha(0.5)
            parts["cmedians"].set_color("black")
            # neutral range bars: the default property cycle painted each
            # violin's min/max bars a different, meaningless color
            for part in ("cbars", "cmins", "cmaxes"):
                if part in parts:
                    parts[part].set_color("0.45")
                    parts[part].set_linewidth(0.9)
            meds.append(float(np.median(vals)))
        ax.plot([5, 65], [5, 65], color="0.6", lw=0.8, zorder=0)
        panel_title(ax, "abc"[k], f"{f_dom:.0f} Hz")
        ax.set_xlabel("Target NRMS (%)")
        ax.set_xticks([10, 30, 50])
        if k == 0:
            ax.set_ylabel("Achieved NRMS (%)")
    fig.suptitle(f"Per-realization NRMS, first {n_show} null "
                 "realizations per ensemble")
    save_manuscript(fig, "S04_achieved_nrms_distributions")
    plt.close(fig)


def main() -> None:
    s1_training_curves()
    s2_seed_variability()
    s3_matched_vs_mismatched()
    s4_achieved_nrms()
    print("wrote S01-S04")


if __name__ == "__main__":
    main()
