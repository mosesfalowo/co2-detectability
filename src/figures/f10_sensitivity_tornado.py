"""Manuscript figure F10: sensitivity ranking (tornado chart).

Horizontal bars: per assumption axis, the shift of the minimum
detectable thickness (energy detector, S_CO2 = 0.8, 30 Hz, P_FA = 0.05,
P_D >= 0.9) across that axis's variants, relative to the Phase 6
baseline, at NRMS 30% (a) and 60% (b). Axes sorted by influence.

Censoring is drawn explicitly: variants whose threshold exceeds the 50 m
grid maximum (consolidated frame; doubled background at NRMS 60%) get
hatched bars (the caption states the censoring); variants at the 1 m grid floor are
annotated "(<= 1 m)". Figure 9 of the manuscript, placed at 0.9 of the
text width, so it is authored at that width. The detector axis compares the matched
and generic-template (mismatched) filters against the energy-detector
baseline.

Data: results/sensitivity_oat.csv (src.sensitivity).

Run: ``.venv/bin/python -m src.figures.f10_sensitivity_tornado``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.figures.style import (FIG_WIDTH_NARROW_IN, apply_style, panel_title,
                               save_manuscript)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
C_LO = "#56B4E9"   # variant that lowers the threshold most
C_HI = "#D55E00"   # variant that raises it most
GRID_MAX_M = 50.0
GRID_FLOOR_M = 1.0

# Axis and variant names as in the manuscript (Sensitivity design): the
# mixing law (Brie, Hill, Voigt), the frame (soft, consolidated), the
# noise spectrum (tilted low or high), the wavelet phase rotation
# (removed or doubled), the detector (matched filter, generic template),
# and the background level (halved, doubled).
AXIS_LABELS = {
    "dry frame": "Frame",
    "detector mismatch": "Detector",
    "background level": "Background",
    "mixing law": "Mixing law",
    "wavelet phase": "Phase rotation",
    "noise spectral shape": "Noise spectrum",
}
VARIANT_SHORT = {
    "law_brie": "Brie", "law_hill": "Hill", "law_voigt": "Voigt",
    "frame_soft_carcione": "Soft", "frame_consolidated": "Consolidated",
    "noise_red": "Low tilt", "noise_blue": "High tilt",
    "phase_none": "Removed", "phase_double": "Doubled",
    "detector_matched": "Matched",
    "detector_mismatched": "Generic template",
    "background_half": "Halved", "background_double": "Doubled",
}


def axis_extremes(oat: pd.DataFrame, nrms: float) -> pd.DataFrame:
    """Per axis: most-negative and most-positive delta (censoring-aware)."""
    sub = oat[(oat.nrms_target == nrms) & (oat.axis != "baseline")].copy()
    base = float(oat[(oat.variant == "baseline")
                     & (oat.nrms_target == nrms)].min_thickness_m.iloc[0])
    # censored-at-grid-max variants: delta lower bound
    sub["censored_high"] = sub.min_thickness_m.isna()
    sub.loc[sub.censored_high, "delta_vs_baseline_m"] = GRID_MAX_M - base
    rows = []
    for axis, grp in sub.groupby("axis"):
        lo = grp.loc[grp.delta_vs_baseline_m.idxmin()]
        hi = grp.loc[grp.delta_vs_baseline_m.idxmax()]
        rows.append({
            "axis": axis,
            "delta_lo": float(lo.delta_vs_baseline_m),
            "lo_variant": lo.variant,
            "lo_at_floor": lo.min_thickness_m <= GRID_FLOOR_M * 1.0001,
            "delta_hi": float(hi.delta_vs_baseline_m),
            "hi_variant": hi.variant,
            "hi_censored": bool(hi.censored_high),
            "influence": max(abs(float(lo.delta_vs_baseline_m)),
                             abs(float(hi.delta_vs_baseline_m))),
            # variants that are neither extreme (only the mixing-law axis
            # has three): drawn as markers so all variants appear
            "middle": [(m.variant, {"variant": m.variant,
                                    "delta": float(m.delta_vs_baseline_m)})
                       for _, m in grp.iterrows()
                       if m.variant not in (lo.variant, hi.variant)],
        })
    return pd.DataFrame(rows).sort_values("influence")


def make_figure(oat: pd.DataFrame) -> plt.Figure:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH_NARROW_IN, 3.25),
                             sharey=True)
    order = axis_extremes(oat, 30.0).axis.tolist()  # rank by NRMS-30
    middle_variants = set()  # diamonds drawn; the legend names them
    for k, nrms in enumerate((30.0, 60.0)):
        ax = axes[k]
        ext = axis_extremes(oat, nrms).set_index("axis").loc[order]
        base = float(oat[(oat.variant == "baseline")
                         & (oat.nrms_target == nrms)
                         ].min_thickness_m.iloc[0])
        y = np.arange(len(ext))
        for i, (axis, row) in enumerate(ext.iterrows()):
            # Longer bar first, shorter bar second: when both extremes
            # share a sign the shorter bar must stay visible ON TOP of
            # the longer one (either sign). Hatching renders in the EDGE
            # color, so censored bars get a white edge (the hatch alone
            # encodes censoring).
            hi_bar = dict(width=row.delta_hi, height=0.55, color=C_HI,
                          edgecolor="white" if row.hi_censored else "none",
                          lw=0.0, hatch="//////" if row.hi_censored else None)
            lo_bar = dict(width=row.delta_lo, height=0.55, color=C_LO,
                          edgecolor="none")
            if abs(row.delta_hi) >= abs(row.delta_lo):
                ax.barh(i, **hi_bar)
                ax.barh(i, **lo_bar)
            else:
                ax.barh(i, **lo_bar)
                ax.barh(i, **hi_bar)
            lo_txt = VARIANT_SHORT.get(row.lo_variant, row.lo_variant)
            if row.lo_at_floor:
                lo_txt += f"\n(≤{GRID_FLOOR_M:.0f} m)"
            hi_txt = VARIANT_SHORT.get(row.hi_variant, row.hi_variant)
            below = dict(facecolor="white", edgecolor="none", pad=0.5)
            if row.delta_lo > 0.0 and row.delta_hi > 0.0:
                # same-sign positive extremes: the lo bar overlaps the hi
                # bar, so its label sits just below the bar
                ax.text(max(row.delta_lo, 0.5), i - 0.31, lo_txt,
                        va="top", ha="left", bbox=below)
            else:
                # wider gap when a diamond sits near zero (Hill next to
                # Brie at +0.00 m)
                gap = 1.8 if row.middle else 0.8
                ax.text(min(row.delta_lo, 0.0) - gap, i, lo_txt,
                        va="center", ha="right", linespacing=1.0)
            if row.hi_censored:
                # label inside the bar on a solid backing: outside it ran
                # past the spine; without backing the hatch broke it up
                ax.text(row.delta_hi - 1.0, i, hi_txt,
                        va="center", ha="right", color="white",
                        bbox=dict(facecolor=C_HI, edgecolor="none",
                                  pad=1.0))
            elif row.delta_hi < 0.0:
                # same-sign negative extremes: the variant that lowers the
                # threshold least is labeled below the bar on the negative
                # side, never to the right of zero
                ax.text(min(row.delta_hi, -0.5), i - 0.31, hi_txt,
                        va="top", ha="right", bbox=below)
            else:
                # 0.8 m right of the bar end, and at least 2.4 m right of
                # any diamond, which leaves the same ~3-pt gap as the
                # label on its left: Hill at +0.60 m touched "Voigt" at
                # NRMS 30%
                x_txt = max([row.delta_hi + 0.8]
                            + [mid["delta"] + 2.4 for _, mid in row.middle])
                ax.text(x_txt, i, hi_txt, va="center", ha="left")
            # intermediate variants (e.g. Hill between Brie and Voigt):
            # a black diamond at their shift, labeled below the bar
            for _, mid in row.middle:
                middle_variants.add(mid["variant"])
                ax.plot(mid["delta"], i, marker="D", ms=3.2, color="black",
                        zorder=5)
                ax.text(mid["delta"] + 0.8, i - 0.31,
                        VARIANT_SHORT.get(mid["variant"], mid["variant"]),
                        va="top", ha="left", bbox=below)
            small = max(abs(row.delta_lo), abs(row.delta_hi))
            if small < 0.7:  # bars narrower than ~2 px at print size
                ax.text(0.97, i, f"|Shift| ≤ {small:.2f} m",
                        transform=ax.get_yaxis_transform(), va="center",
                        ha="right", color="0.35")
        ax.axvline(0.0, color="black", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([AXIS_LABELS[a] for a in ext.index])
        ax.set_ylim(-0.75, len(ext) - 0.4)
        ax.set_xlabel("Threshold shift (m)")
        panel_title(ax, "ab"[k],
                    f"NRMS {nrms:.0f}%, baseline {base:.3g} m")
        ax.set_xlim(-21, 52)  # room for left labels inside the spine
        ax.set_xticks([-10, 0, 10, 20, 30, 40, 50])
    from matplotlib.patches import Patch
    from src.config import QUICK_RUN
    # the only intermediate variant is Hill mixing, as the caption says; the
    # reduced QUICK_RUN smoke test can order the variants differently
    if not QUICK_RUN:
        assert middle_variants == {"law_hill"}, middle_variants
    mid_label = ("Hill mixing" if middle_variants == {"law_hill"}
                 else "Intermediate variant")
    handles = [Patch(color=C_LO, label="Lowest-threshold variant"),
               Patch(color=C_HI, label="Highest-threshold variant"),
               plt.Line2D([], [], marker="D", ms=3.2, color="black",
                          ls="none", label=mid_label)]
    fig.legend(handles=handles, loc="outside lower center", ncols=3,
               frameon=False, handlelength=1.2, columnspacing=1.2)
    return fig


def main() -> None:
    oat = pd.read_csv(RESULTS_DIR / "sensitivity_oat.csv")
    fig = make_figure(oat)
    pdf, png = save_manuscript(fig, "F10_sensitivity_tornado",
                               width_in=FIG_WIDTH_NARROW_IN)
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
