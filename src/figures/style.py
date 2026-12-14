"""Shared Matplotlib style for all manuscript and supplementary figures.

Conventions enforced here and used by every figure script in src/figures:

- One sans-serif font for every label, tick, legend, colorbar label,
  annotation, and panel letter: Arial (fallbacks Helvetica, then
  DejaVu Sans). Mathtext is mapped onto the same font, so symbols and
  subscripts do not switch typeface.
- One size: 8 pt at the printed size. Figures are authored at their
  printed width: the manuscript places each figure at 0.95 (the
  sensitivity figure: 0.90) of the 390-pt text width of the manuscript,
  so the
  \\includegraphics scale factor is 1.0 and 8 pt in the file is 8 pt on
  the page. Supplementary figures use the same width.
  `save_manuscript` refuses to write a figure with any visible text at
  another size or in another face.
- Fonts are embedded as TrueType (pdf.fonttype 42), not Type 3.
- Perceptually uniform colormaps for scalar fields (viridis/cividis);
  `RdBu_r` reserved for signed seismic amplitudes; colorblind-safe
  Okabe-Ito line palette; constrained layout.
- Every figure is exported twice (vector PDF + 600 dpi PNG) into
  figures/manuscript/. One script writes each figure.
- Figure scripts never alter results/: `keep_results_csv` writes a
  results table only when it is absent.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
MANUSCRIPT_DIR = ROOT / "figures" / "manuscript"
VENUE_MIRROR_DIR = ROOT / "figures" / "manuscript_venue"

#: Printed text width of the manuscript: 390 TeX pt.
TEXT_WIDTH_IN: float = 390.0 / 72.27
#: Figure width for \includegraphics[width=0.95\linewidth] (scale 1.0).
FIG_WIDTH_IN: float = 0.95 * TEXT_WIDTH_IN
#: Figure width for \includegraphics[width=0.9\linewidth] (scale 1.0).
FIG_WIDTH_NARROW_IN: float = 0.90 * TEXT_WIDTH_IN
#: One journal column (Elsevier artwork sizing, 90 mm), for Figure 1.
FIG_WIDTH_COLUMN_IN: float = 90.0 / 25.4

#: The single label size required by the venue (points, printed).
FONT_PT: float = 8.0
#: Preferred font order; the first one installed is used.
FONT_CANDIDATES: tuple[str, ...] = ("Arial", "Helvetica", "DejaVu Sans")

#: Okabe-Ito colorblind-safe palette (Wong, 2011, Nature Methods 8:441).
OKABE_ITO: list[str] = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#E69F00",  # orange
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]

#: Shared detector -> color mapping (consistent across all figures).
DETECTOR_COLORS: dict[str, str] = {
    "matched": OKABE_ITO[0],
    "cnn": OKABE_ITO[1],
    "energy": OKABE_ITO[2],
    "mismatched": OKABE_ITO[3],
}

#: Detector names as the manuscript uses them. The generic-template
#: filter is "Generic template" in every legend and in Table 1, as in
#: the text (Methods, Detectors); "mismatched" stays a code key only.
DETECTOR_NAMES: dict[str, str] = {
    "energy": "Energy detector",
    "matched": "Matched filter",
    "cnn": "CNN",
    "mismatched": "Generic template",
}


def font_name() -> str:
    """Name of the sans-serif font actually used (first installed)."""
    for name in FONT_CANDIDATES:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    return "DejaVu Sans"


def _tune_script_offsets(font: str) -> None:
    """Script placement for mathtext set in a non-DejaVu text font.

    Matplotlib's generic mathtext constants raise superscripts in Arial
    almost to cap height plus a gap ("m  ^3" read as a separate token at
    8 pt) and drop subscripts low. These constants (fractions of the
    x-height) restore conventional placement. Uses the private
    matplotlib._mathtext table (pinned matplotlib 3.10); a missing table
    leaves the defaults in place.
    """
    try:
        from matplotlib import _mathtext
    except ImportError:  # pragma: no cover
        return
    if font.startswith("DejaVu") or not hasattr(
            _mathtext, "_font_constant_mapping"):
        return
    consts = type("SansTextFontConstants", (_mathtext.FontConstantsBase,),
                  {"sup1": 0.45, "sub1": 0.2, "sub2": 0.35,
                   "delta": 0.0, "script_space": 0.02})
    _mathtext._font_constant_mapping[font] = consts


def apply_style() -> None:
    """Apply the shared venue style to Matplotlib's global rcParams."""
    # The macOS GUI backend snaps figure sizes to whole screen pixels
    # (5.127 in became 5.120 in); the print width must be exact.
    if mpl.get_backend().lower() == "macosx":
        plt.switch_backend("Agg")
    font = font_name()
    _tune_script_offsets(font)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font, *FONT_CANDIDATES],
            # mathtext in the same face as the text
            "mathtext.fontset": "custom",
            "mathtext.rm": font,
            "mathtext.sf": font,
            "mathtext.it": f"{font}:italic",
            "mathtext.bf": f"{font}:bold",
            "mathtext.fallback": "stixsans",
            "font.size": FONT_PT,
            "axes.titlesize": FONT_PT,
            "axes.labelsize": FONT_PT,
            "xtick.labelsize": FONT_PT,
            "ytick.labelsize": FONT_PT,
            "legend.fontsize": FONT_PT,
            "legend.title_fontsize": FONT_PT,
            "figure.titlesize": FONT_PT,
            "figure.labelsize": FONT_PT,
            "axes.titleweight": "normal",
            "axes.unicode_minus": True,
            "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": 0.02,
            "figure.constrained_layout.w_pad": 0.02,
            "image.cmap": "viridis",
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "axes.labelpad": 2.0,
            "axes.titlepad": 3.0,
            "lines.linewidth": 1.1,
            "lines.markersize": 3.5,
            "legend.handlelength": 1.8,
            "legend.borderaxespad": 0.3,
            "legend.borderpad": 0.3,
            "legend.labelspacing": 0.3,
            "legend.handletextpad": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "standard",  # keep the authored print width
        }
    )


def panel_label(ax: plt.Axes, letter: str, inside: bool = False,
                backed: bool = False) -> None:
    """Place a bold 8-pt panel letter, e.g. '(a)'.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    letter : str
        Single letter, e.g. ``"a"``.
    inside : bool
        Top-left inside corner instead of the outside corner.
    backed : bool
        White backing box (for letters over image data).
    """
    kw = dict(transform=ax.transAxes, fontweight="bold", fontsize=FONT_PT)
    if backed:
        kw["bbox"] = dict(facecolor="white", edgecolor="none", pad=0.8)
    if inside:
        ax.text(0.04, 0.96, f"({letter})", ha="left", va="top", **kw)
    else:
        ax.text(0.0, 1.0, f"({letter})", ha="right", va="bottom", **kw)


def panel_title(ax: plt.Axes, letter: str, title: str = "",
                loc: str = "left") -> None:
    """Title line that starts with the bold panel letter: '(a) Title'.

    Keeps letter and title on one baseline, so narrow multi-panel rows
    have no separate letter competing with the title for space.
    """
    text = rf"$\mathbf{{({letter})}}$"
    if title:
        text += f" {title}"
    ax.set_title(text, loc=loc)


def check_fonts(fig: plt.Figure) -> list[str]:
    """Return every visible text whose size or face breaks the style."""
    fig.canvas.draw()
    want = font_name().replace(" ", "")
    bad = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        size = t.get_fontsize()
        face = Path(font_manager.findfont(t.get_fontproperties())).stem
        if abs(size - FONT_PT) > 1e-6 or not face.startswith(want):
            bad.append(f"{t.get_text()!r}: {size} pt, {face}")
    return bad


def main_text_figures() -> set[str]:
    """Figure stems that the main text includes (Figures 1 and 2 sit in
    methods.tex, the other eight in results.tex)."""
    import re

    pat = re.compile(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")
    stems: set[str] = set()
    for name in ("methods.tex", "results.tex"):
        tex = ROOT / "manuscript" / "src-tex" / name
        if tex.exists():
            stems |= {Path(m).stem for m in pat.findall(tex.read_text())}
    return stems


def save_manuscript(fig: plt.Figure, name: str,
                    width_in: float = FIG_WIDTH_IN) -> tuple[Path, Path]:
    """Save a figure as vector PDF and 600 dpi PNG (and mirror it).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    name : str
        Base filename without extension, e.g. ``"F02_fluid_pt_grid"``.
    width_in : float
        Printed width; a mismatch with the figure width raises.

    Returns
    -------
    (pdf_path, png_path) : tuple of pathlib.Path
        Written file locations under figures/manuscript/.
    """
    width = fig.get_figwidth()
    if abs(width - width_in) > 1e-3:
        raise ValueError(f"{name}: width {width:.3f} in, expected "
                         f"{width_in:.3f} in")
    bad = check_fonts(fig)
    if bad:
        raise ValueError(f"{name}: off-style text:\n  " + "\n  ".join(bad))
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = MANUSCRIPT_DIR / f"{name}.pdf"
    png = MANUSCRIPT_DIR / f"{name}.png"
    fig.savefig(pdf, dpi=600, metadata={"CreationDate": None})
    fig.savefig(png, dpi=600)
    if name in main_text_figures():
        VENUE_MIRROR_DIR.mkdir(parents=True, exist_ok=True)
        for src in (pdf, png):
            shutil.copy2(src, VENUE_MIRROR_DIR / src.name)
    print(f"{name}: {width:.3f} x {fig.get_figheight():.3f} in, "
          f"{font_name()} {FONT_PT:g} pt")
    return pdf, png


def keep_results_csv(table, path: Path) -> None:
    """Write a results CSV only if it does not exist yet.

    Figure regeneration must never alter the study results. When the
    file exists, the recomputed table is compared with it and the file
    is left untouched; a mismatch is reported, never written.
    """
    import numpy as np
    import pandas as pd

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        print(f"wrote {path} (was absent)")
        return
    old = pd.read_csv(path)
    new = table.reset_index(drop=True)
    same = list(old.columns) == list(new.columns) and len(old) == len(new)
    if same:
        for col in old.columns:
            a, b = old[col], new[col]
            if pd.api.types.is_numeric_dtype(a) and \
                    pd.api.types.is_numeric_dtype(b):
                if not np.allclose(a.to_numpy(float), b.to_numpy(float),
                                   rtol=1e-9, atol=1e-12, equal_nan=True):
                    same = False
                    break
            elif not (a.astype(str).to_numpy()
                      == b.astype(str).to_numpy()).all():
                same = False
                break
    status = "matches" if same else "DIFFERS FROM"
    print(f"recomputed table {status} {path.name}; file left unchanged")
