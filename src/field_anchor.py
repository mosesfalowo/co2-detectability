"""Phase 8: field anchor - synthetic predictions at Utsira-like parameters.

Order-of-magnitude consistency check (NOT validation) of the study's
forward chain against published Sleipner 4D observations. Two synthetic
prediction products, both SI:

1. ``prediction_table`` - per (mixing law, S_CO2): saturated-sand Vp,
   top-of-layer reflection coefficient, and push-down rate per meter of
   CO2-saturated sand column, from the Phase 2/3 chain at the reference
   Sleipner-like condition (37 degC, 10 MPa, salinity 0.032).
2. ``thickness_sweep`` - tuned 4D difference amplitude and deep-reflector
   push-down vs CO2 layer thickness (Phase 3 ``wedge_4d_attributes``).

The published Sleipner values these are compared against live in
``SLEIPNER_LITERATURE`` (each row carries its verified citation key and
the verbatim source quote).

Run: ``.venv/bin/python -m src.field_anchor``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.earthmodels import build_wedge, reference_fluids, sand_layer
from src.modeling1d import wedge_4d_attributes
from src.rockphysics import UTSIRA_SAND

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

MIXING_LAWS: tuple[str, ...] = ("reuss", "brie", "hill", "voigt")

# --------------------------------------------------------------------------- #
# Published Sleipner observations (verified 2026-06-10)
# --------------------------------------------------------------------------- #
# Each row: value EXACTLY as printed in the cited source (verbatim excerpt
# in `quote`), with the bibliographic key from report/references.bib and
# the verification route. lo/hi bound the printed value/range for plotting.
# Sources were read in full from open author-deposited manuscripts (BGS
# NORA repository / publisher PDFs) unless noted.
SLEIPNER_LITERATURE: tuple[dict, ...] = (
    {
        "key": "vp_co2_sand_m_s",
        "lo": 1464.0, "hi": 1474.0, "units": "m/s",
        "vintage": "2006 high-res 2D",
        "source": "williams2012",
        "quote": ("CO2 saturations of 0.9 and 0.8 give ... VP values for "
                  "the CO2-saturated sand of 1474 and 1464 ms-1"),
        "status": "verified-full-text",
    },
    {
        "key": "vp_reduction_pct",
        "lo": 0.0, "hi": 30.0, "units": "%",
        "vintage": "1994-2006 vintages",
        "source": "arts2008",
        "quote": ("Substitution of water by CO2 induces a reduction in Vp "
                  "of up to 30%, even for moderate saturations"),
        "status": "verified-full-text",
    },
    {
        "key": "ai_brine_sand_si",
        "lo": 4.20e6, "hi": 4.20e6, "units": "m/s kg/m3",
        "vintage": "well logs",
        "source": "williams2012",
        "quote": "A3 = 4.20 x 10^6 ms-1.kgm-3 (water-saturated sand)",
        "status": "verified-full-text",
    },
    {
        "key": "ai_co2_sand_si",
        "lo": 2.85e6, "hi": 2.85e6, "units": "m/s kg/m3",
        "vintage": "2006 high-res 2D",
        "source": "williams2012",
        "quote": ("the acoustic impedance of the CO2-saturated sand is "
                  "given by ... A2 = 2.85 x 10^6 ms-1.kgm-3"),
        "status": "verified-full-text",
    },
    {
        "key": "ai_plume_over_virgin",
        # "locally to less than 2500 ... compared with around 4000
        # m.s-1.g.cm-3": ratio bound 2500/4000
        "lo": 2500.0 / 4000.0, "hi": 2500.0 / 4000.0, "units": "-",
        "vintage": "1994 vs 2006 inversion",
        "source": "chadwick2010tle",
        "quote": ("strong reduction in P-wave impedances, locally to less "
                  "than 2500 m.s-1.g.cm-3, compared with around 4000 "
                  "m.s-1.g.cm-3 in the virgin aquifer"),
        "status": "verified-full-text",
    },
    {
        "key": "tuning_thickness_m",
        "lo": 7.5, "hi": 8.0, "units": "m",
        "vintage": "AVO modeling / convolutional modeling",
        "source": "chadwick2010tle; arts2008",
        "quote": ("minimum value at a thickness of 7.5 m (Chadwick et al. "
                  "2010); Maximum reflection amplitude corresponds to a "
                  "CO2 thickness of about 8 m (Arts et al. 2008)"),
        "status": "verified-full-text",
    },
    {
        "key": "layer_thickness_m",
        "lo": 0.0, "hi": 8.0, "units": "m",
        "vintage": "1994-2010 vintages",
        "source": "chadwick2010tle; chadwick2013",
        "quote": ("plume reflections arise from thin (mostly < 8 m thick) "
                  "CO2 layers"),
        "status": "verified-full-text",
    },
    {
        "key": "plume_layer_count",
        "lo": 9.0, "hi": 9.0, "units": "-",
        "vintage": "up to 2006/2008",
        "source": "chadwicknoy2010; boait2012",
        "quote": ("up to nine individual CO2 layers have been identified "
                  "in the plume"),
        "status": "verified-full-text",
    },
    {
        "key": "nrms_pct",
        # raw (pre-enhancement) survey-pair NRMS at Sleipner; the 0.65
        # pre-cross-equalization 1994-1999 value of singh2025
        # (abstract-only) corroborates the upper end
        "lo": 45.0, "hi": 53.0, "units": "%",
        "vintage": "1994 vs 2001 / 1994 vs 2006",
        "source": "jun2022",
        "quote": ("The average value of NRMS(b,m01) is 0.45, and that of "
                  "NRMS(b,m06) is 0.53."),
        "status": "verified-full-text",
    },
    {
        "key": "min_detectable_thickness_m",
        "lo": 0.5, "hi": 2.0, "units": "m",
        "vintage": "1994 vs 1999 difference data",
        "source": "chadwick2014",
        "quote": ("Very thin layers (< 0.5 m) are difficult to detect "
                  "irrespective of area ... whereas layers > 2 m thick "
                  "are highly detectable irrespective of area"),
        "status": "verified-full-text",
    },
    {
        "key": "min_detectable_mass_t",
        # ~2100 t at top Utsira (chadwick2014); as small as ~500 t under
        # favourable conditions (chadwick2006)
        "lo": 500.0, "hi": 2100.0, "units": "t CO2",
        "vintage": "1994 vs 1999 difference data",
        "source": "chadwick2014; chadwick2006",
        "quote": ("a pore-volume of 3000 m3 equates to a CO2 mass of "
                  "around 2100 tonnes (Chadwick et al. 2014); accumulations "
                  "of CO2 as small as 500 tonnes may be detectable under "
                  "favourable conditions (Chadwick et al. 2006)"),
        "status": "verified-full-text",
    },
    {
        "key": "pushdown_factor_ms_per_net_m",
        # "net metre of CO2" = the pure-CO2 column equivalent (h phi S);
        # value at HIGH saturations (the regime of the anchor cell)
        "lo": 1.0, "hi": 2.0, "units": "ms per net m CO2",
        "vintage": "1999 vs 1994 analysis",
        "source": "chadwick2004",
        "quote": ("the Pushdown Factor varies from over 25 milliseconds "
                  "per net metre of CO2 at very low saturations of CO2, "
                  "to only 1 - 2 milliseconds per net metre of CO2 at "
                  "high saturations"),
        "status": "verified-full-text",
    },
    {
        "key": "pushdown_chimney_pair",
        # paired (interval thickness, push-down): 22 ms over ~60 m of
        # reservoir sand; implies ~1450 m/s inside the chimney
        "lo": 22.0, "hi": 22.0, "units": "ms over ~60 m",
        "vintage": "1999 vs 1994",
        "source": "chadwick2004",
        "quote": ("a total pushdown of 22 ms develops over an estimated "
                  "60 m section of reservoir sand. This requires a seismic "
                  "velocity of about 1450 ms-1 within the chimney"),
        "status": "verified-full-text",
    },
    {
        "key": "pushdown_saturated_column_pair",
        # paired (column, push-down), both lower bounds: >30 ms <-> >90 m
        # of 100% CO2-saturated rock column
        "lo": 30.0, "hi": 30.0, "units": "ms over >90 m at S=1",
        "vintage": "1999 vs 1994",
        "source": "arts2008",
        "quote": ("time shifts of more than 30 ms ... would correspond to "
                  "a local 100% CO2 saturated rock column of more than "
                  "90 m"),
        "status": "verified-full-text",
    },
    {
        "key": "pushdown_total_per_vintage_ms",
        # per-vintage maxima of the total push-down beneath the plume:
        # 1999 >20 widely / locally >40 (chadwick2004), >30 (arts2008);
        # 2001 up to ~40; 2006 >50 (bergmann2015)
        "lo": 20.0, "hi": 50.0, "units": "ms",
        "vintage": "1999/2001/2006 vs 1994",
        "source": "chadwick2004; arts2008; bergmann2015",
        "quote": ("time-lags in excess of 20 ms widely observed ... and "
                  "locally in excess of 40 ms (1999); measured increases "
                  "in interval transit-time ... range up to about 40 ms "
                  "(2001); changes in transit-time ... in excess of 50 ms "
                  "(2006)"),
        "status": "verified-full-text",
    },
)

# Sand-over-CO2-sand reflection coefficient implied by the printed
# impedances of williams2012 (A2 vs A3) - derived here, not printed there.
_A2 = 2.85e6
_A3 = 4.20e6
R_SAND_SAND_DERIVED: float = (_A2 - _A3) / (_A2 + _A3)

# Phase 6 primary-case anchor cell: Reuss mixing, S_CO2 = 0.8, 30 Hz
# (30 Hz lies inside the published Sleipner signal band; stated on F13).
ANCHOR_LAW: str = "reuss"
ANCHOR_S_CO2: float = 0.8
ANCHOR_F_HZ: float = 30.0


def prediction_table(saturations: np.ndarray | None = None) -> pd.DataFrame:
    """Predicted Utsira-sand 4D observables per (mixing law, S_CO2).

    Parameters
    ----------
    saturations : numpy.ndarray, optional
        CO2 saturations [-] (default 0.05..1.0 step 0.05).

    Returns
    -------
    pandas.DataFrame
        Columns: mixing_law, s_co2, vp_brine_sand_m_s, vp_co2_sand_m_s,
        r_top, pushdown_ms_per_m. Push-down rate is the analytic
        two-way value 2 (1/v_co2 - 1/v_brine) per meter of CO2 column,
        in ms/m (the `build_wedge` analytic push-down divided by h).
    """
    if saturations is None:
        saturations = np.arange(0.05, 1.0001, 0.05)
    fluids = reference_fluids()
    brine = sand_layer(UTSIRA_SAND, 0.0, "reuss", fluids)
    rows = []
    for law in MIXING_LAWS:
        for s in saturations:
            w = build_wedge(1.0, float(s), law, fluids=fluids)
            co2 = sand_layer(UTSIRA_SAND, float(s), law, fluids)
            rows.append(
                {
                    "mixing_law": law,
                    "s_co2": float(s),
                    "vp_brine_sand_m_s": brine.vp_m_s,
                    "vp_co2_sand_m_s": co2.vp_m_s,
                    "r_top": w.r_top,
                    "pushdown_ms_per_m": 1e3 * w.pushdown_s / 1.0,
                }
            )
    return pd.DataFrame(rows)


def thickness_sweep(
    f_dom_hz: float = ANCHOR_F_HZ,
    mixing_law: str = ANCHOR_LAW,
    s_co2: float = ANCHOR_S_CO2,
) -> pd.DataFrame:
    """4D attributes vs thickness at the anchor cell (Phase 3 chain)."""
    h = np.arange(1.0, 50.0 + 0.5, 1.0)
    return wedge_4d_attributes(h, np.array([s_co2]), f_dom_hz, mixing_law)


def comparison_table() -> pd.DataFrame:
    """Predicted-vs-published pairs for the F13 consistency check.

    Each row pairs one predicted quantity (Phase 2/3/6 chain at the
    Utsira-like anchor cell) with the published Sleipner value/range from
    ``SLEIPNER_LITERATURE``. `qualifier` records inequality semantics of
    the printed value ('upper bound' = source says "up to"/"less than").
    This is an order-of-magnitude consistency check, NOT validation: the
    synthetic geometry, wavelet, and detection criterion all differ from
    the field case.
    """
    fluids = reference_fluids()
    b = sand_layer(UTSIRA_SAND, 0.0, "reuss", fluids)
    c8 = sand_layer(UTSIRA_SAND, ANCHOR_S_CO2, "reuss", fluids)
    w8 = build_wedge(1.0, ANCHOR_S_CO2, "reuss", fluids=fluids)
    sweep = thickness_sweep()
    h_tune = float(sweep.thickness_m[sweep.diff_amp_max.idxmax()])
    lit = {row["key"]: row for row in SLEIPNER_LITERATURE}

    # Phase 6 minimum detectable thickness at the NRMS level closest to
    # the published Sleipner survey-pair NRMS (45-53% -> 50% grid level);
    # range spans the energy/matched/CNN detectors (mismatched excluded:
    # it models a deliberately wrong template, not a field workflow).
    md = pd.read_csv(RESULTS_DIR / "min_detectable.csv")
    md = md[(md.f_dom_hz == ANCHOR_F_HZ)
            & (md.s_co2_for_thickness_curve == ANCHOR_S_CO2)
            & (md.nrms_target == 50.0) & (md.p_fa == 0.05)
            & (md.detector.isin(["energy", "matched", "cnn"]))]

    def row(key: str, predicted: float, qualifier: str = "value") -> dict:
        L = lit[key]
        return {
            "observable": key, "predicted": predicted,
            "published_lo": L["lo"], "published_hi": L["hi"],
            "qualifier": qualifier, "units": L["units"],
            "source": L["source"], "status": L["status"],
        }

    rows = [
        row("vp_co2_sand_m_s", c8.vp_m_s),
        row("vp_reduction_pct",
            100.0 * (b.vp_m_s - c8.vp_m_s) / b.vp_m_s, "upper bound"),
        row("ai_brine_sand_si", b.vp_m_s * b.rho_kg_m3),
        row("ai_co2_sand_si", c8.vp_m_s * c8.rho_kg_m3),
        row("ai_plume_over_virgin",
            (c8.vp_m_s * c8.rho_kg_m3) / (b.vp_m_s * b.rho_kg_m3),
            "upper bound"),
        row("tuning_thickness_m", h_tune),
        {
            # |R| between brine sand and CO2 sand: published side DERIVED
            # from the printed A2/A3 impedances of williams2012
            "observable": "r_top_abs", "predicted": abs(w8.r_top),
            "published_lo": abs(R_SAND_SAND_DERIVED),
            "published_hi": abs(R_SAND_SAND_DERIVED),
            "qualifier": "derived", "units": "-",
            "source": "williams2012 (derived from printed impedances)",
            "status": "verified-full-text",
        },
        {
            "observable": "min_detectable_thickness_m",
            "predicted": float(md.min_thickness_m.min()),
            "predicted_hi": float(md.min_thickness_m.max()),
            "published_lo": lit["min_detectable_thickness_m"]["lo"],
            "published_hi": lit["min_detectable_thickness_m"]["hi"],
            "qualifier": "range", "units": "m",
            "source": lit["min_detectable_thickness_m"]["source"],
            "status": "verified-full-text",
        },
        {
            # Chadwick et al. (2004) normalize push-down per NET metre of
            # CO2 (the pure-CO2 column equivalent, h phi S); our per-gross-
            # metre analytic rate converts via /(phi S). Their own numbers
            # close under this reading (22 ms / [60 m x phi x S~0.5-0.8]
            # ~ 1-2 ms/net-m), and are inconsistent with a per-gross-metre
            # reading (60 m x 1-2 ms/m would be 60-120 ms, not 22 ms).
            "observable": "pushdown_rate_ms_per_net_m",
            "predicted": (1e3 * build_wedge(1.0, ANCHOR_S_CO2, "reuss",
                                            fluids=fluids).pushdown_s
                          / (UTSIRA_SAND.porosity * ANCHOR_S_CO2)),
            "published_lo": lit["pushdown_factor_ms_per_net_m"]["lo"],
            "published_hi": lit["pushdown_factor_ms_per_net_m"]["hi"],
            "qualifier": "range", "units": "ms per net m CO2",
            "source": lit["pushdown_factor_ms_per_net_m"]["source"],
            "status": "verified-full-text",
        },
        {
            # paired field observation: 22 ms over an estimated 60 m
            # reservoir section (saturation unstated); predicted = our
            # rate at the anchor saturation x 60 m
            "observable": "pushdown_over_60m_ms",
            "predicted": 60.0 * 1e3 * build_wedge(
                1.0, ANCHOR_S_CO2, "reuss", fluids=fluids).pushdown_s,
            "published_lo": lit["pushdown_chimney_pair"]["lo"],
            "published_hi": lit["pushdown_chimney_pair"]["hi"],
            "qualifier": "value", "units": "ms",
            "source": lit["pushdown_chimney_pair"]["source"],
            "status": "verified-full-text",
        },
        {
            # paired field observation, both sides lower bounds:
            # >30 ms <-> >90 m of 100% CO2-saturated column; predicted =
            # our S=1 rate x 90 m
            "observable": "pushdown_over_90m_S1_ms",
            "predicted": 90.0 * 1e3 * build_wedge(
                1.0, 1.0, "reuss", fluids=fluids).pushdown_s,
            "published_lo": lit["pushdown_saturated_column_pair"]["lo"],
            "published_hi": lit["pushdown_saturated_column_pair"]["hi"],
            "qualifier": "lower bound", "units": "ms",
            "source": lit["pushdown_saturated_column_pair"]["source"],
            "status": "verified-full-text",
        },
    ]
    return pd.DataFrame(rows)


def main() -> None:
    pred = prediction_table()
    pred.to_csv(RESULTS_DIR / "field_anchor_predictions.csv", index=False)
    sweep = thickness_sweep()
    sweep.to_csv(RESULTS_DIR / "field_anchor_thickness_sweep.csv", index=False)
    lit = pd.DataFrame(SLEIPNER_LITERATURE)
    lit.to_csv(RESULTS_DIR / "sleipner_literature.csv", index=False)
    comp = comparison_table()
    comp.to_csv(RESULTS_DIR / "field_anchor_comparison.csv", index=False)
    a = pred[(pred.mixing_law == ANCHOR_LAW)
             & (np.isclose(pred.s_co2, ANCHOR_S_CO2))].iloc[0]
    print(f"anchor cell ({ANCHOR_LAW}, S={ANCHOR_S_CO2}):")
    print(f"  vp brine sand   {a.vp_brine_sand_m_s:7.1f} m/s")
    print(f"  vp CO2 sand     {a.vp_co2_sand_m_s:7.1f} m/s")
    print(f"  r_top           {a.r_top:+.3f}")
    print(f"  push-down rate  {a.pushdown_ms_per_m:.3f} ms per m of CO2 column")
    print()
    print(comp[["observable", "predicted", "published_lo", "published_hi",
                "qualifier"]].to_string(index=False))


if __name__ == "__main__":
    main()
