"""Manuscript figure F1 (Figure 1): workflow schematic of the study chain.

One column, read top to bottom: fluid properties -> rock physics ->
Earth models -> seismic modeling -> nonrepeatability -> detection ->
outputs. Each stage is a plain black box with a run-in bold heading,
and each arrow names what passes to the next stage (wording follows
the Methods section). Black only: no color would carry meaning here.

Every number shown is read from the manuscript ledger
(manuscript/numbers.json, written by scripts/build_numbers.py), so the
schematic cannot drift from the text. The figure is drawn at one
journal column (90 mm) with all text at the house 8 pt.

Run: ``python3 -m src.figures.f01_workflow``
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from src.figures.style import (FIG_WIDTH_COLUMN_IN, FONT_PT, apply_style,
                               save_manuscript)

LEDGER = Path(__file__).resolve().parents[2] / "manuscript" / "numbers.json"

W = FIG_WIDTH_COLUMN_IN
MARGIN = 0.02          # figure edge to box edge (in)
PAD_X = 0.07           # box edge to text (in)
PAD_Y = 0.10           # box height = 2 PAD_Y + (lines - 1) LINE (in)
LINE = 1.32 * FONT_PT / 72.0   # line pitch (in)
GAP = 0.22             # vertical gap between boxes, holds one arrow (in)
LW = 0.6               # line width (pt)
NBSP = " "


def _ledger() -> dict[str, str]:
    """Display strings of the ledger keys used in the schematic."""
    data = json.loads(LEDGER.read_text())
    return {k: v["display"] for k, v in data.items()}


def stages() -> list[tuple[str, str, str | None]]:
    """(heading, body, label of the arrow leaving the box), in flow order.

    Symbols are named in the figure, so the caption need not define them.
    Non-breaking spaces (s) keep a symbol with its name and value, and a
    value with its unit; math is never split.
    """
    n = _ledger()
    s = NBSP
    freqs = f"{n['f_dom_lo']}, {n['f_dom_mid']}, and{s}{n['f_dom_hi']}{s}Hz"
    return [
        ("Fluid properties.",
         f"CO$_2$ from Span–Wagner, brine from Batzle–Wang, at "
         f"{n['t_ref_c']}{s}\N{DEGREE SIGN}C, {n['p_ref_mpa']}{s}MPa, "
         f"and salinity {n['salinity']}",
         "fluid moduli and densities"),
        ("Rock physics.",
         "Gassmann substitution in an Utsira-like sand, with "
         "Reuss–Wood, Brie, Hill, and Voigt fluid mixing",
         "P-velocity and density"),
        ("Earth models.",
         f"1D layers of thickness{s}$h${s}={s}{n['h_min_grid']}–{n['h_max']}{s}m "
         f"and CO$_2${s}saturation{s}$S_{{\\mathrm{{CO2}}}}${s}={s}"
         f"{n['s_min_grid']}–{n['s_max_grid']}; a{s}2D{s}lens as a "
         "transfer check",
         "baseline and monitor models"),
        ("Seismic modeling.",
         f"1D frequency-domain synthesis of primaries with a{s}Ricker "
         f"wavelet of dominant frequency{s}$f_d${s}={s}{freqs}; "
         "2D acoustic FD (Devito); background reflectivity in every trace",
         "noise-free traces, once per cell"),
        ("Nonrepeatability.",
         "Band-limited noise, statics, and amplitude and wavelet "
         f"changes, scaled to NRMS {n['nrms_lo']}–{n['nrms_hi']}%",
         "noisy differences at each NRMS"),
        ("Detection.",
         "Energy detector, matched filter, generic-template filter, and "
         f"convolutional neural network; detected if detection "
         f"probability{s}$P_D${s}\N{GREATER-THAN OR EQUAL TO}{s}{n['pd_target']} "
         f"at false-alarm probability{s}$P_{{\\mathrm{{FA}}}}${s}={s}"
         f"{n['pfa_headline']}",
         "detection probability per cell"),
        ("Outputs.",
         "Minimum detectable thickness and mass per area, sensitivity "
         "to modeling assumptions, and comparison with Sleipner",
         None),
    ]


def _tokens(text: str) -> list[str]:
    """Split on spaces outside $...$, so math is never broken."""
    out, cur, math = [], "", False
    for ch in text:
        if ch == "$":
            math = not math
        if ch == " " and not math:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return [t for t in out if t]


def _width(ax, renderer, text: str, **kw) -> float:
    """Printed width of text in inches."""
    t = ax.text(0, 0, text, **kw)
    w = t.get_window_extent(renderer).width / ax.figure.dpi
    t.remove()
    return w


def _wrap(ax, renderer, first_room: float, room: float,
          body: str) -> list[str]:
    """Greedy wrap; the first line has less room (it follows the heading)."""
    lines, cur = [], ""
    for tok in _tokens(body):
        trial = tok if not cur else cur + " " + tok
        limit = first_room if not lines else room
        if cur and _width(ax, renderer, trial) > limit:
            lines.append(cur)
            cur = tok
        else:
            cur = trial
    lines.append(cur)
    return lines


def _arrow(ax, x: float, y0: float, y1: float) -> None:
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                                 mutation_scale=6.5, color="black", lw=LW,
                                 shrinkA=0, shrinkB=0))


def make_figure() -> plt.Figure:
    apply_style()
    # 600 dpi so measured text widths are not rounded to 0.01 in.
    fig = plt.figure(figsize=(W, 5.0), dpi=600, layout="none")
    fig.set_layout_engine("none")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.axis("off")
    renderer = fig.canvas.get_renderer()

    box_w = W - 2 * MARGIN
    x_text = MARGIN + PAD_X
    room = box_w - 2 * PAD_X
    space = _width(ax, renderer, "a a") - _width(ax, renderer, "aa")

    # Lay out top-down, in inches from the top edge.
    laid, y = [], MARGIN
    for head, body, label in stages():
        head_w = _width(ax, renderer, head, fontweight="bold")
        lines = _wrap(ax, renderer, room - head_w - space, room, body)
        h = 2 * PAD_Y + (len(lines) - 1) * LINE
        laid.append((y, h, head, head_w, lines, label))
        y += h + GAP
    height = y - GAP + MARGIN

    fig.set_size_inches(W, height)
    ax.set_xlim(0, W)
    ax.set_ylim(height, 0)          # y grows downward, in inches

    x_mid = W / 2
    for i, (top, h, head, head_w, lines, label) in enumerate(laid):
        ax.add_patch(Rectangle((MARGIN, top), box_w, h, facecolor="white",
                               edgecolor="black", lw=LW))
        y0 = top + PAD_Y + 0.04        # first baseline, about 0.06 in below cap tops
        ax.text(x_text, y0, head, fontweight="bold", va="baseline", ha="left")
        for k, line in enumerate(lines):
            x = x_text + (head_w + space if k == 0 else 0.0)
            ax.text(x, y0 + k * LINE, line, va="baseline", ha="left")
        if label is not None:
            _arrow(ax, x_mid, top + h, laid[i + 1][0])
            ax.text(x_mid + 0.07, top + h + GAP / 2, label, va="center",
                    ha="left", style="italic", color="black")
    return fig


def check_layout(fig: plt.Figure) -> list[str]:
    """Every text sits inside the figure, and no two texts overlap."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    boxes = [(t.get_text(), t.get_window_extent(r))
             for t in fig.findobj(plt.Text) if t.get_text().strip()]
    bad = [f"{s!r} leaves the figure" for s, b in boxes
           if b.x0 < fb.x0 or b.x1 > fb.x1 or b.y0 < fb.y0 or b.y1 > fb.y1]
    for i, (s1, b1) in enumerate(boxes):
        for s2, b2 in boxes[i + 1:]:
            dx = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            dy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if dx > 0.5 and dy > 0.5:
                bad.append(f"{s1!r} overlaps {s2!r}")
    return bad


def main() -> None:
    fig = make_figure()
    bad = check_layout(fig)
    if bad:
        raise SystemExit("F01 layout:\n  " + "\n  ".join(bad))
    pdf, png = save_manuscript(fig, "F01_workflow",
                               width_in=FIG_WIDTH_COLUMN_IN)
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
