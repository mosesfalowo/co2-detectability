"""Supplementary figures S06/S07: P_D heatmaps at 15 and 45 Hz.

The 15 and 45 Hz versions of F11 go to the supplement to keep the
panel count manageable. Same
layout, data, and machinery as F11 (src.figures.f11_pd_heatmaps),
evaluated at the secondary wavelet frequencies.

Run: ``.venv/bin/python -m src.figures.s06_s07_pd_heatmaps_supplement``
"""

from __future__ import annotations

from src.figures.f11_pd_heatmaps import load_pd_tables, make_figure
from src.figures.style import save_manuscript


def main() -> None:
    table = load_pd_tables()
    for name, f_dom in (("S06_pd_heatmaps_15hz", 15.0),
                        ("S07_pd_heatmaps_45hz", 45.0)):
        fig = make_figure(table, f_dom_hz=f_dom)
        pdf, png = save_manuscript(fig, name)
        print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
