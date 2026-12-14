"""Manuscript figure F13: field anchor against published Sleipner data.

Consistency check, NOT validation (the synthetic geometry, wavelet,
noise model, and detection criterion all differ from the field case);
all predictions lie within a factor of 1.41 of the published values
(ledger key anchor_factor_max), so the check is not an
order-of-magnitude one.

(a) Predicted cumulative push-down vs CO2-saturated column thickness
    (Reuss and Voigt mixing at S_CO2 = 0.8 bound the law spread), with
    the two published PAIRED Sleipner observations overlaid and the
    published per-vintage push-down observations (which carry no
    thickness pairing) shown as a vertical range at the right edge.
(b) Predicted-vs-published log-log scatter across all paired observables
    (each point pairs one quantity in its own units) with the 1:1 line
    and a factor-of-two band. Colors follow the Results grouping: six
    rock-physics observables follow from the rock-physics model alone;
    five seismic observables (travel times, tuning, detection threshold)
    depend on it less directly.

Data: results/field_anchor_predictions.csv,
results/field_anchor_comparison.csv, results/sleipner_literature.csv
(all from src.field_anchor; published values checked against the sources,
see report/references.bib and results/sleipner_literature_verification.json).

Run: ``.venv/bin/python -m src.figures.f13_field_anchor``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from src.figures.style import (FIG_WIDTH_IN, apply_style, panel_title,
                               save_manuscript)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

# Two groups, as the Results text sorts the 11 observables (Okabe-Ito
# blue / vermillion): six rock-physics observables that follow from the
# rock-physics model alone (|R_top| included: an interface contrast,
# hence not "rock property"), and five seismic observables (travel
# times, tuning, detection threshold) that depend on it less directly.
C_ROCK = "#0072B2"
C_SEIS = "#D55E00"
GROUP_LABELS = {C_ROCK: "Rock-physics observable",
                C_SEIS: "Seismic observable"}

POINT_STYLE = {
    # observable -> (short label, category color)
    "vp_co2_sand_m_s": ("$V_P$, CO$_2$ sand", C_ROCK),
    "vp_reduction_pct": ("$\\Delta V_P$", C_ROCK),
    "ai_brine_sand_si": ("Impedance, brine sand", C_ROCK),
    "ai_co2_sand_si": ("Impedance, CO$_2$ sand", C_ROCK),
    "ai_plume_over_virgin": ("Impedance ratio", C_ROCK),
    "r_top_abs": ("$|R_{\\mathrm{top}}|$", C_ROCK),
    "tuning_thickness_m": ("Tuning", C_SEIS),
    "pushdown_rate_ms_per_net_m": ("Push-down rate", C_SEIS),
    "pushdown_over_60m_ms": ("Push-down, 60 m", C_SEIS),
    "pushdown_over_90m_S1_ms": ("Push-down, 90 m", C_SEIS),
    "min_detectable_thickness_m": ("Min. detectable $h$", C_SEIS),
}
# label placement (offsets in points from the marker, alignment), tuned
# by inspection at print size so no label touches a marker, an error
# bar, the 1:1 line, the band, or another label
# Labels of the three isolated high-value points sit beside them; the
# eight points packed into 0.1-50 are labeled from a column in the empty
# region below the 1:1 line, in the same top-to-bottom order as the
# points, with thin leader lines (beside the points they overran the
# axis and each other at 8 pt).
LABEL_POS = {
    "vp_co2_sand_m_s": ((7, -2), "left", "center"),
    # one label for the two adjacent impedance points (the brine-sand
    # label collided with the legend), below the band with a leader; a
    # white-backed label on the band hid ~30 pt of the 1:1 line
    "ai_co2_sand_si": ((19, -38), "right", "top"),
}
LABEL_TEXT = {"ai_co2_sand_si": "Impedance,\nbrine and\nCO$_2$ sands"}
COLUMN_ORDER = [
    "pushdown_over_90m_S1_ms", "vp_reduction_pct", "pushdown_over_60m_ms",
    "tuning_thickness_m", "min_detectable_thickness_m",
    "pushdown_rate_ms_per_net_m", "ai_plume_over_virgin", "r_top_abs",
]
COLUMN_X = 10 ** 2.7          # left edge of the label column
COLUMN_Y_TOP = 10 ** 2.2      # first label; then one per 0.45 decade
COLUMN_STEP_DEC = 0.45


def panel_pushdown(ax: plt.Axes, pred: pd.DataFrame,
                   lit: pd.DataFrame) -> None:
    h = np.linspace(0.0, 120.0, 2)

    def rate(law: str) -> float:
        r = pred[(pred.mixing_law == law) & (np.isclose(pred.s_co2, 0.8))]
        return float(r.pushdown_ms_per_m.iloc[0])

    ax.fill_between(h, rate("voigt") * h, rate("reuss") * h,
                    color=C_SEIS, alpha=0.18, lw=0,
                    label="Voigt–Reuss spread")
    ax.plot(h, rate("reuss") * h, color=C_SEIS, lw=1.2,
            label=f"Reuss ({rate('reuss'):.2f} ms/m)")
    ax.plot(h, rate("voigt") * h, color=C_SEIS, lw=1.0, ls="--",
            label=f"Voigt ({rate('voigt'):.2f} ms/m)")

    # published paired observations (Chadwick et al. 2004; Arts et al.
    # 2008); the 60 m value sits between the Reuss and Voigt lines
    ax.plot(60.0, 22.0, "o", color="black", ms=4.5, zorder=5)
    # label in the free space below the Voigt line
    ax.annotate("22 ms, ~60 m\n(1999)", (60.0, 22.0),
                xytext=(76, 2.5), ha="right", va="bottom",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
    ax.plot(90.0, 30.0, "s", mfc="white", mec="black", ms=4.5, zorder=5)
    # both coordinates are lower bounds (">30 ms", ">90 m"): arrows point
    # toward the allowed region; ">" not ">=": the source prints "more
    # than"
    ax.annotate("", xytext=(90.0, 30.0), xy=(101.0, 30.0),
                arrowprops=dict(arrowstyle="->", lw=0.8, color="black"))
    ax.annotate("", xytext=(90.0, 30.0), xy=(90.0, 35.0),
                arrowprops=dict(arrowstyle="->", lw=0.8, color="black"))
    # plain ">" characters: mathtext "$>$" adds relation spacing, which
    # left a wider gap before the second bound than before the first
    ax.annotate(">30 ms, >90 m,\n$S_{\\mathrm{CO_2}}$ = 1 (1999)",
                (90.0, 30.0), xytext=(4, 36), ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))

    # per-vintage push-down values carry no thickness pairing: range
    # only; both endpoints are published lower bounds
    vint = lit[lit.key == "pushdown_total_per_vintage_ms"].iloc[0]
    mid = 0.5 * (vint.lo + vint.hi)
    ax.errorbar(114.0, mid, yerr=[[mid - vint.lo], [vint.hi - mid]],
                fmt="none", ecolor="0.35", elinewidth=1.0, capsize=3)
    ax.text(118.0, 17.5, "Per vintage,\nno thickness:\n"
            f">{vint.lo:.0f} to >{vint.hi:.0f} ms",
            ha="right", va="top", color="0.25", linespacing=1.1)

    ax.set_xlim(0, 120)
    ax.set_ylim(0, 62)
    ax.set_xlabel("Column thickness (m)")
    ax.set_ylabel("Cumulative push-down (ms)")
    ax.legend(loc="upper left", frameon=False)


def panel_scatter(ax: plt.Axes, comp: pd.DataFrame) -> None:
    lim = (0.05, 5e7)
    g = np.geomspace(*lim, 2)
    ax.fill_between(g, g / 2.0, g * 2.0, color="0.85", alpha=0.6, lw=0,
                    label="Factor-of-two band")
    ax.plot(g, g, color="black", lw=0.7, label="1:1 line")

    for _, row in comp.iterrows():
        label, color = POINT_STYLE[row.observable]
        x = np.sqrt(row.published_lo * row.published_hi)
        is_bound = row.qualifier in ("upper bound", "lower bound")
        if is_bound:
            # published "up to"/"more than": plot AT the bound; the
            # marker direction encodes the bound, no error bar
            x = row.published_hi if row.qualifier == "upper bound" \
                else row.published_lo
        y = row.predicted
        xerr = None
        if not is_bound and row.published_hi > row.published_lo:
            xerr = [[x - row.published_lo], [row.published_hi - x]]
        yerr = None
        if np.isfinite(row.get("predicted_hi", np.nan)):
            y = np.sqrt(row.predicted * row.predicted_hi)
            yerr = [[y - row.predicted], [row.predicted_hi - y]]
        marker = {"upper bound": "<", "lower bound": ">"}.get(
            row.qualifier, "o")
        mfc = "white" if (is_bound or row.qualifier == "derived") else color
        # open bound markers above the filled ones (the Delta V_P
        # triangle was half hidden behind the push-down (60 m) circle)
        # but below the leader lines (zorder 6): at 7 the triangle's
        # white fill cut off the end of the push-down (60 m) leader
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=marker, ms=4.5,
                    mfc=mfc, mec=color, color=color, elinewidth=0.9,
                    capsize=2, zorder=5.5 if is_bound else 5)
        if row.observable == "ai_brine_sand_si":
            pass  # labeled jointly with the CO2-sand impedance
        elif row.observable in LABEL_POS:
            (dx, dy), ha, va = LABEL_POS[row.observable]
            # the joint impedance label sits below the band, so it gets
            # a leader from the top middle of the text
            leader = (dict(arrowstyle="-", lw=0.4, color=color, shrinkA=1,
                           shrinkB=3, relpos=(0.5, 1.0))
                      if row.observable == "ai_co2_sand_si" else None)
            ax.annotate(LABEL_TEXT.get(row.observable, label), (x, y),
                        xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va=va,
                        color=color, zorder=6, arrowprops=leader)
        else:
            k = COLUMN_ORDER.index(row.observable)
            y_txt = COLUMN_Y_TOP * 10 ** (-COLUMN_STEP_DEC * k)
            # leaders leave each label at its left middle; from the
            # default centre the 90 m leader cut through the Delta V_P
            # label below it
            ax.annotate(label, (x, y), xytext=(COLUMN_X, y_txt),
                        ha="left", va="center", color=color, zorder=6,
                        arrowprops=dict(arrowstyle="-", lw=0.4,
                                        color=color, shrinkA=1,
                                        shrinkB=3, relpos=(0.0, 0.5)))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.xaxis.set_major_locator(mticker.LogLocator(numticks=10))
    ax.yaxis.set_major_locator(mticker.LogLocator(numticks=10))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xticks([1e-1, 1e1, 1e3, 1e5, 1e7])
    ax.set_yticks([1e-1, 1e1, 1e3, 1e5, 1e7])
    ax.set_xlabel("Published value (units of each observable)")
    ax.set_ylabel("Predicted value (units of each observable)")
    handles, labels = ax.get_legend_handles_labels()
    for color, text in GROUP_LABELS.items():
        handles.append(plt.Line2D([], [], marker="o", color=color,
                                  ls="none", ms=4.5))
        labels.append(text)
    handles.append(plt.Line2D([], [], marker="<", mfc="white", mec="0.2",
                              ls="none", ms=4.5))
    labels.append("Published bound")
    handles.append(plt.Line2D([], [], marker="o", mfc="white", mec="0.2",
                              ls="none", ms=4.5))
    labels.append("Derived published value")
    # legend in the empty triangle above the 1:1 line
    ax.legend(handles, labels, loc="upper left", frameon=False,
              handletextpad=0.3, borderaxespad=0.3)


def make_figure() -> plt.Figure:
    apply_style()
    pred = pd.read_csv(RESULTS_DIR / "field_anchor_predictions.csv")
    comp = pd.read_csv(RESULTS_DIR / "field_anchor_comparison.csv")
    lit = pd.read_csv(RESULTS_DIR / "sleipner_literature.csv")
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH_IN, 3.3),
                             width_ratios=[0.9, 1.1])
    panel_pushdown(axes[0], pred, lit)
    panel_scatter(axes[1], comp)
    panel_title(axes[0], "a", "Push-down versus thickness")
    panel_title(axes[1], "b", "Predicted versus published")
    return fig


def main() -> None:
    fig = make_figure()
    pdf, png = save_manuscript(fig, "F13_field_anchor")
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
