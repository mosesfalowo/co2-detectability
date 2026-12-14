"""Phase 8 field-anchor tests: prediction consistency and physics limits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.earthmodels import build_wedge, reference_fluids
from src.field_anchor import (
    ANCHOR_F_HZ,
    ANCHOR_LAW,
    ANCHOR_S_CO2,
    prediction_table,
    thickness_sweep,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture(scope="module")
def pred() -> pd.DataFrame:
    return prediction_table()


def test_pushdown_rate_is_linear_in_thickness(pred: pd.DataFrame) -> None:
    """Per-meter rate x h reproduces the analytic wedge push-down."""
    fluids = reference_fluids()
    row = pred[(pred.mixing_law == ANCHOR_LAW)
               & (np.isclose(pred.s_co2, ANCHOR_S_CO2))].iloc[0]
    for h in (5.0, 12.0, 37.5):
        w = build_wedge(h, ANCHOR_S_CO2, ANCHOR_LAW, fluids=fluids)
        assert 1e3 * w.pushdown_s == pytest.approx(
            row.pushdown_ms_per_m * h, rel=1e-12
        )


def test_co2_softens_rock_for_all_laws(pred: pd.DataFrame) -> None:
    """CO2 lowers Vp and makes the layer-top reflection negative."""
    assert (pred.vp_co2_sand_m_s < pred.vp_brine_sand_m_s).all()
    assert (pred.r_top < 0.0).all()
    assert (pred.pushdown_ms_per_m > 0.0).all()


def test_bound_ordering_reuss_hill_voigt(pred: pd.DataFrame) -> None:
    """Reuss <= Hill <= Voigt fluid mixing => same Vp ordering.

    Brie is excluded: it crosses below Reuss for S_CO2 > ~0.84 (see
    src.rockphysics.mix_brie), so it carries no bound guarantee.
    """
    by = pred.set_index(["mixing_law", "s_co2"]).vp_co2_sand_m_s
    for s in pred.s_co2.unique():
        assert by["reuss", s] <= by["hill", s] + 1e-9
        assert by["hill", s] <= by["voigt", s] + 1e-9


def test_literature_sources_resolve_to_bib_entries() -> None:
    """Every cited source key in the anchor tables exists in references.bib."""
    from src.field_anchor import SLEIPNER_LITERATURE

    bib = (Path(__file__).resolve().parents[1]
           / "report" / "references.bib").read_text()
    keys = {ln.split("{", 1)[1].rstrip(",\n")
            for ln in bib.splitlines() if ln.startswith("@")}
    for row in SLEIPNER_LITERATURE:
        for src in row["source"].split(";"):
            key = src.split("(")[0].strip()
            assert key in keys, f"{row['key']}: '{key}' not in references.bib"
        assert row["quote"].strip(), f"{row['key']}: empty quote"
        assert row["status"].startswith("verified"), row["key"]


def test_thickness_sweep_reproduces_phase3_grid() -> None:
    """The anchor sweep equals the committed Phase 3 attribute rows."""
    sweep = thickness_sweep()
    ref = pd.read_csv(RESULTS_DIR / "wedge_attributes_4d.csv")
    ref = ref[(ref.mixing_law == ANCHOR_LAW)
              & (ref.f_dom_hz == ANCHOR_F_HZ)
              & (np.isclose(ref.s_co2, ANCHOR_S_CO2))
              & (ref.thickness_m >= 1.0)]
    merged = sweep.merge(
        ref, on="thickness_m", suffixes=("", "_ref"), validate="1:1"
    )
    assert len(merged) == len(sweep)
    for col in ("diff_amp_max", "pushdown_measured_s", "pushdown_analytic_s",
                "r_top"):
        np.testing.assert_allclose(
            merged[col], merged[f"{col}_ref"], rtol=1e-10,
            err_msg=f"{col} drifted from the Phase 3 grid",
        )
