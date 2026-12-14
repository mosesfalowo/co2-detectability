"""Manuscript figure F3: rock properties vs CO2 saturation per mixing law.

Eight panels: rows = rock cases (Utsira-like unconsolidated sand;
consolidated sand), columns = Vp, Vs, bulk density, acoustic impedance,
each vs S_CO2 for the four fluid-mixing treatments (Reuss-Wood, Brie,
Hill midpoint, Voigt patchy). Fluid end members are evaluated at the
Sleipner-like reference condition (Phase 1). Vs and density are
mixing-law independent (shear modulus unchanged by fluid substitution;
mixture density is exact mass balance) - their curves coincide by
construction, which the figure makes visible.

Writes results/rockphysics_vs_saturation.csv (long format, SI) only if
it is absent; otherwise the recomputed table is checked against it.

Run: ``.venv/bin/python -m src.figures.f03_rockphysics_saturation``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

from src.config import P_REF_PA, SALINITY_REF, T_REF_K
from src.figures.style import (FIG_WIDTH_IN, OKABE_ITO, apply_style,
                               keep_results_csv, panel_title,
                               save_manuscript)
from src.fluids import brine_properties, co2_properties
from src.rockphysics import ROCK_CASES, saturated_rock

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

# Legend tags use the words of the manuscript (Rock physics): Reuss-Wood
# the uniform-mixing case, the empirical Brie law, Hill the mean
# (midpoint) of the Reuss and Voigt values, deliberately
# labeled as such, and Voigt the patchy-saturation case. Judgments such
# as "ad hoc" or "shortcut" stay out of the legend.
LAW_LABELS = {
    "reuss": "Reuss–Wood (uniform)",
    "brie": "Brie (empirical)",
    "hill": "Hill (midpoint)",
    "voigt": "Voigt (patchy)",
}
LAW_COLORS = dict(zip(LAW_LABELS, OKABE_ITO[:4]))
# Distinct linestyles so the laws stay distinguishable in grayscale print.
LAW_STYLES = dict(zip(LAW_LABELS, ["-", "--", "-.", ":"]))

# Host names as in the manuscript text.
CASE_TITLES = {
    "utsira_unconsolidated": "Utsira-like sand",
    "consolidated_sand": "Consolidated sandstone",
}

# (column, panel title, y label, divisor)
QUANTITIES = [
    ("vp_m_s", "P-velocity", r"$V_P$ (m/s)", 1.0),
    ("vs_m_s", "S-velocity", r"$V_S$ (m/s)", 1.0),
    ("rho_kg_m3", "Density", r"$\rho$ (kg/m$^3$)", 1.0),
    ("ai_pa_s_m", "Impedance", r"Impedance (10$^6$ kg/(m$^2$ s))", 1e6),
]


def compute_table() -> pd.DataFrame:
    """All quantities vs S_CO2 per rock case and mixing law (long format, SI)."""
    rho_co2, k_co2 = (float(x[0]) for x in co2_properties(P_REF_PA, T_REF_K))
    rho_brine, k_brine = (
        float(x) for x in brine_properties(P_REF_PA, T_REF_K, SALINITY_REF)
    )
    s = np.linspace(0.0, 1.0, 101)
    rows = []
    for rock in ROCK_CASES:
        for law in LAW_LABELS:
            r = saturated_rock(rock, s, k_co2, rho_co2, k_brine, rho_brine, law)
            rows.append(
                pd.DataFrame(
                    {
                        "rock_case": rock.name,
                        "mixing_law": law,
                        "s_co2": r["s_co2"],
                        "k_fluid_pa": r["k_fluid_pa"],
                        "k_sat_pa": r["k_sat_pa"],
                        "vp_m_s": r["vp_m_s"],
                        "vs_m_s": r["vs_m_s"],
                        "rho_kg_m3": r["rho_kg_m3"],
                        "ai_pa_s_m": r["ai_pa_s_m"],
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def make_figure(table: pd.DataFrame) -> plt.Figure:
    """Render F3 (Figure 2) from the computed table."""
    apply_style()
    # No shared y-axes: the two rock cases differ by ~2x in velocity and
    # the per-law variation in the stiff case is small; a shared scale
    # squashes it into near-flat lines.
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 4.55))
    # one grid for both rock cases, so constrained layout gives the two
    # rows the same column positions (as two subfigures they were laid
    # out apart and (b)/(f) sat 1.1 mm out of line). Each rock-case
    # heading gets a thin grid row, held open by an empty axes in one
    # cell; the text is centred on the figure and kept out of the
    # layout. (A heading axes spanning all four columns makes
    # constrained layout match every inner margin to the widest one,
    # which narrowed the panels by 13%.)
    gs = fig.add_gridspec(4, 4, height_ratios=[0.07, 1.0, 0.07, 1.0])
    letters = iter("abcdefgh")
    for i, rock in enumerate(ROCK_CASES):
        head = fig.add_subplot(gs[2 * i, 0])
        head.axis("off")
        head_text = head.text(
            0.5, 0.5, CASE_TITLES[rock.name], fontweight="bold",
            ha="center", va="center",
            transform=mtransforms.blended_transform_factory(
                fig.transFigure, head.transAxes))
        head_text.set_in_layout(False)
        axes = [fig.add_subplot(gs[2 * i + 1, j]) for j in range(4)]
        sub_case = table[table["rock_case"] == rock.name]
        for j, (key, title, ylabel, divisor) in enumerate(QUANTITIES):
            ax = axes[j]
            if key in ("vs_m_s", "rho_kg_m3"):
                # G and the mixture density do not depend on the mixing
                # law: the four curves coincide exactly, so one neutral
                # curve is drawn and annotated.
                sub = sub_case[sub_case["mixing_law"] == "reuss"]
                ax.plot(sub["s_co2"], sub[key] / divisor, color="0.3")
                # in the corner the monotone curve leaves empty
                x_txt = 0.68 if key == "vs_m_s" else 0.32
                ax.text(x_txt, 0.08, "All laws\ncoincide", ha="center",
                        transform=ax.transAxes, color="0.3")
            else:
                for law, label in LAW_LABELS.items():
                    sub = sub_case[sub_case["mixing_law"] == law]
                    ax.plot(sub["s_co2"], sub[key] / divisor,
                            color=LAW_COLORS[law],
                            linestyle=LAW_STYLES[law],
                            label=label if (i, j) == (0, 0) else None)
            panel_title(ax, next(letters), title)
            ax.set_ylabel(ylabel)
            ax.set_xlabel(r"$S_{\mathrm{CO_2}}$ (–)")
            ax.set_xlim(0.0, 1.0)
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_xticklabels(["0", "0.5", "1"])
            # round tick steps only (1, 2, 2.5 or 5 times a power of
            # ten); the default step list also allows 6, which gave
            # 642/648/654 m/s in (b) and 3660/3720 m/s in (e)
            ax.yaxis.set_major_locator(
                mticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
    fig.legend(loc="outside lower center", ncols=4, frameon=False,
               columnspacing=1.0, handlelength=1.8)
    return fig


def main() -> None:
    """Compute the table, check it against the CSV, render F3."""
    table = compute_table()
    keep_results_csv(table, RESULTS_DIR / "rockphysics_vs_saturation.csv")
    fig = make_figure(table)
    pdf, png = save_manuscript(fig, "F03_rockphysics_saturation")
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
