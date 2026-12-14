"""Build the manuscript numbers ledger.

Extracts every quantitative value the manuscript states
from `results/` artifacts and `src/` constants into:

- ``manuscript/numbers.json``  — the ledger: one entry per key with the
  raw value, display string, units, source artifact, and note;
- ``manuscript/src-tex/numbers.tex`` — one LaTeX macro per ledger key,
  so no number is ever hand-typed into the manuscript;
- ``manuscript/src-tex/table1.tex`` — the Results threshold table body,
  generated from ``results/min_detectable.csv``.

Every derived quantity is recomputed here from the committed FULL_RUN
artifacts (never copied from prose); headline invariants are asserted so
any drift between artifacts and the manuscript fails this build loudly.

Run:  .venv/bin/python scripts/build_numbers.py
"""

from __future__ import annotations

import inspect
import json
import math
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src import earthmodels, modeling1d, noise, rockphysics  # noqa: E402
from src import detect  # noqa: E402
from src import cnn as cnn_mod  # noqa: E402

RES = ROOT / "results"
OUT_JSON = ROOT / "manuscript" / "numbers.json"
OUT_TEX = ROOT / "manuscript" / "src-tex" / "numbers.tex"
OUT_TABLE = ROOT / "manuscript" / "src-tex" / "table1.tex"

LEDGER: dict[str, dict] = {}


def _fmt(value, fmt: str) -> str:
    """Format with ROUND_HALF_UP for fixed-point specs (14.25 -> 14.3),
    matching the manuscript's display convention (format() rounds
    half-even and would print 14.2)."""
    m = re.fullmatch(r"([+]?)\.(\d)f", fmt)
    if m and isinstance(value, (int, float, np.floating, np.integer)):
        q = Decimal(1).scaleb(-int(m.group(2)))
        d = Decimal(repr(float(value))).quantize(q, rounding=ROUND_HALF_UP)
        s = f"{d:f}"
        if m.group(1) == "+" and not s.startswith("-"):
            s = "+" + s
        return s
    return format(value, fmt) if fmt else str(value)


def E(key: str, macro: str, value, fmt: str, units: str, source: str,
      note: str = "") -> str:
    """Add a ledger entry; return the display string."""
    if key in LEDGER:
        raise KeyError(f"duplicate ledger key: {key}")
    if not re.fullmatch(r"[A-Za-z]+", macro):
        raise ValueError(f"macro must be letters only: {macro}")
    display = _fmt(value, fmt)
    LEDGER[key] = {"value": value if not isinstance(value, (np.floating, np.integer))
                   else value.item(),
                   "display": display, "units": units, "source": source,
                   "macro": macro, "note": note}
    return display


def ceil1(x: float) -> float:
    """Ceil to one decimal (used for conservative 'within/up to' bounds)."""
    return math.ceil(x * 10.0) / 10.0


# --------------------------------------------------------------------------- #
# Load artifacts
# --------------------------------------------------------------------------- #
md = pd.read_csv(RES / "min_detectable.csv")
dg = pd.read_csv(RES / "detection_grid.csv")
dc = pd.read_csv(RES / "detection_cnn.csv")
tun = pd.read_csv(RES / "wedge_tuning_summary.csv")
wa = pd.read_csv(RES / "wedge_attributes_4d.csv")
ncal6 = pd.read_csv(RES / "noise_calibration_phase6.csv")
nprod = pd.read_csv(RES / "achieved_nrms_production.csv")
tr = pd.read_csv(RES / "transfer_1d2d.csv")
soat = pd.read_csv(RES / "sensitivity_oat.csv")
sfac = pd.read_csv(RES / "sensitivity_factorial.csv")
fac = pd.read_csv(RES / "field_anchor_comparison.csv")
fap = pd.read_csv(RES / "field_anchor_predictions.csv")
fat = pd.read_csv(RES / "field_anchor_thickness_sweep.csv")
slit = pd.read_csv(RES / "sleipner_literature.csv")
flu = pd.read_csv(RES / "fluid_properties_reference.csv").set_index("quantity")["value"]
rvs = pd.read_csv(RES / "rockphysics_vs_saturation.csv")
m2d = pd.read_csv(RES / "sections2d_metadata.csv")
ptg = pd.read_csv(RES / "fluid_properties_pt_grid.csv")
cft = pd.read_csv(RES / "classical_fulltest_summary.csv")

# --------------------------------------------------------------------------- #
# Reference conditions and fluids (results/fluid_properties_reference.csv,
# src/config.py)
# --------------------------------------------------------------------------- #
SRC_FLU = "results/fluid_properties_reference.csv"
E("t_ref_c", "TRefC", config.T_REF_K - config.CELSIUS_TO_KELVIN, ".0f", "degC",
  "src/config.py")
E("t_ref_k", "TRefK", config.T_REF_K, ".2f", "K", "src/config.py")
E("p_ref_mpa", "PRefMPa", config.P_REF_PA / 1e6, ".0f", "MPa", "src/config.py")
E("salinity", "Salinity", config.SALINITY_REF, ".3f", "weight fraction",
  "src/config.py")
E("rho_co2", "RhoCoTwo", flu["co2_density_kg_m3"], ".1f", "kg/m3", SRC_FLU)
E("k_co2_gpa", "KCoTwo", flu["co2_bulk_modulus_pa"] / 1e9, ".4f", "GPa", SRC_FLU)
E("rho_brine", "RhoBrine", flu["brine_density_kg_m3"], ".1f", "kg/m3", SRC_FLU)
E("k_brine_gpa", "KBrine", flu["brine_bulk_modulus_pa"] / 1e9, ".3f", "GPa", SRC_FLU)
k_contrast = flu["brine_bulk_modulus_pa"] / flu["co2_bulk_modulus_pa"]
E("k_contrast", "KContrast", round(k_contrast), ".0f", "x", SRC_FLU,
  note=f"unrounded {k_contrast:.1f}")
# P-T grid
E("pt_grid_pmin", "PtPMin", config.P_GRID_MIN_PA / 1e6, ".0f", "MPa", "src/config.py")
E("pt_grid_pmax", "PtPMax", config.P_GRID_MAX_PA / 1e6, ".0f", "MPa", "src/config.py")
E("pt_grid_tmin", "PtTMin", config.T_GRID_MIN_K - 273.15, ".0f", "degC", "src/config.py")
E("pt_grid_tmax", "PtTMax", config.T_GRID_MAX_K - 273.15, ".0f", "degC", "src/config.py")
E("pt_grid_np", "PtNP", ptg["pressure_pa"].nunique(), "d", "-",
  "results/fluid_properties_pt_grid.csv")
E("pt_grid_nt", "PtNT", ptg["temperature_k"].nunique(), "d", "-",
  "results/fluid_properties_pt_grid.csv")

# --------------------------------------------------------------------------- #
# Rock cases (src/rockphysics.py) and rock-physics observables
# --------------------------------------------------------------------------- #
for case, tag in ((rockphysics.UTSIRA_SAND, "Utsira"),
                  (rockphysics.CONSOLIDATED_SAND, "Consolidated"),
                  (rockphysics.CARCIONE_SOFT_SAND, "Soft")):
    E(f"phi_{tag.lower()}", f"Phi{tag}", case.porosity, ".2f", "-",
      "src/rockphysics.py")
    E(f"kdry_{tag.lower()}", f"KDry{tag}", case.k_dry_pa / 1e9, ".2f", "GPa",
      "src/rockphysics.py")
    E(f"g_{tag.lower()}", f"GShear{tag}", case.g_pa / 1e9, ".2f", "GPa",
      "src/rockphysics.py")
    E(f"ks_{tag.lower()}", f"KMineral{tag}", case.k_mineral_pa / 1e9, ".2f", "GPa",
      "src/rockphysics.py")
    E(f"rhos_{tag.lower()}", f"RhoGrain{tag}", case.rho_mineral_kg_m3, ".0f", "kg/m3",
      "src/rockphysics.py")

u0 = rvs[(rvs.rock_case == "utsira_unconsolidated") & (rvs.mixing_law == "reuss")
         & (rvs.s_co2 == 0.0)].iloc[0]
E("vp_brine_sand", "VpBrineSand", u0.vp_m_s, ".0f", "m/s",
  "results/rockphysics_vs_saturation.csv")
E("rho_brine_sand", "RhoBrineSand", u0.rho_kg_m3, ".0f", "kg/m3",
  "results/rockphysics_vs_saturation.csv")
# published log agreement (published values cited in text: williams2012)
dev_vp = abs(u0.vp_m_s - 2050.0) / 2050.0 * 100
dev_rho = abs(u0.rho_kg_m3 - 2050.0) / 2050.0 * 100
E("log_agreement_pct", "LogAgreePct", ceil1(max(dev_vp, dev_rho)), ".0f", "%",
  "results/rockphysics_vs_saturation.csv vs williams2012 Table 1",
  note=f"vp dev {dev_vp:.2f}%, rho dev {dev_rho:.2f}%; display is ceil bound")

# CO2-sand velocities at S = 0.8 per mixing law (field_anchor_predictions)
for law, mac in (("reuss", "Reuss"), ("brie", "Brie"), ("hill", "Hill"),
                 ("voigt", "Voigt")):
    row = fap[(fap.mixing_law == law) & (np.isclose(fap.s_co2, 0.8))].iloc[0]
    E(f"vp_co2_{law}", f"VpCoTwo{mac}", row.vp_co2_sand_m_s, ".0f", "m/s",
      "results/field_anchor_predictions.csv")
r8 = fap[(fap.mixing_law == "reuss") & (np.isclose(fap.s_co2, 0.8))].iloc[0]
E("vp_drop_pct", "VpDropPct",
  (1 - r8.vp_co2_sand_m_s / r8.vp_brine_sand_m_s) * 100, ".1f", "%",
  "results/field_anchor_predictions.csv")
E("r_top", "RTop", r8.r_top, ".3f", "-", "results/field_anchor_predictions.csv")
E("pushdown_rate_col", "PushRateCol", r8.pushdown_ms_per_m, ".3f",
  "ms per m of CO2 column", "results/field_anchor_predictions.csv")
rate_net = r8.pushdown_ms_per_m / (rockphysics.UTSIRA_SAND.porosity * 0.8)
E("pushdown_rate_net", "PushRateNet", rate_net, ".2f", "ms per net m CO2",
  "results/field_anchor_predictions.csv (rate / (phi*S))")
# impedances (anchor comparison rows carry the predictions)
ai_b = fac[fac.observable == "ai_brine_sand_si"].iloc[0].predicted
ai_c = fac[fac.observable == "ai_co2_sand_si"].iloc[0].predicted
E("ai_brine", "AiBrine", ai_b / 1e6, ".2f", "1e6 kg m-2 s-1",
  "results/field_anchor_comparison.csv")
E("ai_co2", "AiCoTwo", ai_c / 1e6, ".2f", "1e6 kg m-2 s-1",
  "results/field_anchor_comparison.csv")
# Brie-Reuss vp crossing bracket
uts = rvs[(rvs.rock_case == "utsira_unconsolidated")]
piv = uts.pivot_table(index="s_co2", columns="mixing_law", values="vp_m_s")
diff = (piv["brie"] - piv["reuss"]).dropna()
sign_change = diff[(diff.shift(1) > 0) & (diff <= 0)]
s_hi = sign_change.index[0]
s_lo = diff.index[diff.index.get_loc(s_hi) - 1]
E("brie_cross_lo", "BrieCrossLo", s_lo, ".2f", "-",
  "results/rockphysics_vs_saturation.csv")
E("brie_cross_hi", "BrieCrossHi", s_hi, ".2f", "-",
  "results/rockphysics_vs_saturation.csv")

# --------------------------------------------------------------------------- #
# Geometry, sampling, conventions (src constants)
# --------------------------------------------------------------------------- #
E("z_top", "ZTop", earthmodels.Z_TOP_M, ".0f", "m", "src/earthmodels.py")
E("z_deep", "ZDeep", earthmodels.Z_DEEP_M, ".0f", "m", "src/earthmodels.py")
E("h_max", "HMax", earthmodels.THICKNESS_MAX_M, ".0f", "m", "src/earthmodels.py")
E("plume_halfwidth", "PlumeHalfWidth", earthmodels.PLUME_HALF_WIDTH_M, ".0f", "m",
  "src/earthmodels.py")
E("domain_w", "DomainW", earthmodels.DOMAIN_WIDTH_M, ".0f", "m", "src/earthmodels.py")
E("domain_d", "DomainD", earthmodels.DOMAIN_DEPTH_M, ".0f", "m", "src/earthmodels.py")
E("dt_ms", "DtMs", modeling1d.DT_S * 1e3, ".1f", "ms", "src/modeling1d.py")
E("n_samples", "NSamples", modeling1d.N_SAMPLES, "d", "-", "src/modeling1d.py")
E("t_start", "TStart", modeling1d.T_START_S, ".1f", "s", "src/modeling1d.py")
E("seed", "GlobalSeed", config.SEED, "d", "-", "src/config.py")
E("background_rel", "BackgroundRel", detect.BACKGROUND_REL, ".1f", "-",
  "src/detect.py")
E("ref_cell_h", "RefCellH", detect.REFERENCE_CELL[0], ".0f", "m",
  "src/detect.py (REFERENCE_CELL - mismatched-filter template cell)")
E("ref_cell_s", "RefCellS", detect.REFERENCE_CELL[1], ".1f", "-",
  "src/detect.py (REFERENCE_CELL - mismatched-filter template cell)")

# 2D discretization (results/sections2d_metadata.csv; production 30 Hz run)
prod2d = m2d[m2d.f_dom_hz == 30.0].iloc[0] if (m2d.f_dom_hz == 30.0).any() else m2d.iloc[0]
E("dx_2d", "DxTwoD", prod2d.spacing_m, ".1f", "m", "results/sections2d_metadata.csv")
E("ppw_2d", "PpwTwoD", prod2d.ppw_min, ".1f", "points/wavelength",
  "results/sections2d_metadata.csv", note=f"unrounded {prod2d.ppw_min:.3f}")
E("dt_2d_ms", "DtTwoDMs", prod2d.dt_used_ms, ".4f", "ms",
  "results/sections2d_metadata.csv")
E("cfl_2d", "CflTwoD", prod2d.cfl_ratio, ".3f", "-",
  "results/sections2d_metadata.csv")
E("space_order_2d", "SpaceOrderTwoD", int(prod2d.space_order), "d", "-",
  "results/sections2d_metadata.csv")

# Noise model parameters (src/noise.py NoiseParams defaults, master scale 1)
np0 = noise.NoiseParams()
E("sigma_shift_ms", "SigShiftMs", np0.sigma_shift_s * 1e3, ".1f", "ms",
  "src/noise.py (NoiseParams default)")
E("sigma_amp_pct", "SigAmpPct", np0.sigma_amp * 100, ".0f", "%",
  "src/noise.py (NoiseParams default)")
E("sigma_df_pct", "SigDfPct", np0.df_frac * 100, ".0f", "%",
  "src/noise.py (NoiseParams default)")
E("sigma_phase_deg", "SigPhaseDeg", np0.phase_deg, ".0f", "deg",
  "src/noise.py (NoiseParams default)")
E("band_lo", "BandLo", np0.f_lo_hz, ".0f", "Hz",
  "src/noise.py (NoiseParams default)")
E("band_hi", "BandHi", np0.f_hi_hz, ".0f", "Hz",
  "src/noise.py (NoiseParams default)")
pred_lag = inspect.signature(noise.predictability_percent).parameters["max_lag_s"].default
E("pred_lag_ms", "PredLagMs", pred_lag * 1e3, ".0f", "ms",
  "src/noise.py (predictability_percent default)")

# Calibration accuracy (Phase 6 calibration ensemble: achieved median vs
# target; expected: within 1.0 point, worst 0.93)
worst_cal = (ncal6["achieved_median_calibration"]
             - ncal6["target_nrms_percent"]).abs().max()
assert worst_cal < 1.5, f"calibration deviation implausible: {worst_cal}"
E("cal_worst", "CalWorst", ceil1(worst_cal), ".1f", "NRMS points",
  "results/noise_calibration_phase6.csv", note=f"unrounded {worst_cal:.2f}")
dev = nprod["achieved_median"] - nprod["nominal_nrms_percent"]
E("prod_dev_max", "ProdDevMax", dev.max(), ".1f", "NRMS points",
  "results/achieved_nrms_production.csv")
imax = dev.idxmax()
E("prod_dev_max_at", "ProdDevMaxAt", nprod.loc[imax, "achieved_median"], ".1f", "%",
  "results/achieved_nrms_production.csv",
  note=f"nominal {nprod.loc[imax,'nominal_nrms_percent']:.0f} at {nprod.loc[imax,'f_dom_hz']:.0f} Hz")
E("prod_dev_min", "ProdDevMin", dev.min(), ".1f", "NRMS points",
  "results/achieved_nrms_production.csv")
w60 = nprod[(nprod.f_dom_hz == 30.0) & (nprod.nominal_nrms_percent == 60.0)].iloc[0]
E("prod_p10_at60", "ProdPTenAtSixty", w60.achieved_p10, ".0f", "%",
  "results/achieved_nrms_production.csv")
E("prod_p90_at60", "ProdPNinetyAtSixty", w60.achieved_p90, ".0f", "%",
  "results/achieved_nrms_production.csv")

# --------------------------------------------------------------------------- #
# Monte Carlo design
# --------------------------------------------------------------------------- #
E("n_signal", "NSignal", detect.N_SIGNAL, "d", "realizations", "src/detect.py")
n_test = detect.SPLIT_TEST.stop - detect.SPLIT_TEST.start
E("n_test", "NTest", n_test, "d", "realizations", "src/detect.py")
E("n_train", "NTrain", detect.SPLIT_TRAIN.stop - detect.SPLIT_TRAIN.start, "d",
  "realizations", "src/detect.py")
E("n_val", "NVal", detect.SPLIT_VAL.stop - detect.SPLIT_VAL.start, "d",
  "realizations", "src/detect.py")
E("n_null", "NNull", detect.N_NULL, "d", "realizations", "src/detect.py")
assert dg.n_signal_test.unique().tolist() == [n_test]
assert dg.n_null.unique().tolist() == [detect.N_NULL]
E("n_thick", "NThick", dg.thickness_m.nunique(), "d", "-", "results/detection_grid.csv")
E("n_sat", "NSat", dg.s_co2.nunique(), "d", "-", "results/detection_grid.csv")
E("n_freq", "NFreq", dg.f_dom_hz.nunique(), "d", "-", "results/detection_grid.csv")
E("n_nrms", "NNrms", dg.nrms_target.nunique(), "d", "-", "results/detection_grid.csv")
cells = dg.thickness_m.nunique() * dg.s_co2.nunique() * dg.f_dom_hz.nunique() * dg.nrms_target.nunique()
assert cells == 1728 and len(dg) == 3 * cells
E("n_cells", "NCells", cells, "d", "cells per detector", "results/detection_grid.csv")
E("h_min_grid", "HMinGrid", dg.thickness_m.min(), ".0f", "m", "results/detection_grid.csv")
E("s_min_grid", "SMinGrid", dg.s_co2.min(), ".1f", "-", "results/detection_grid.csv")
E("s_max_grid", "SMaxGrid", dg.s_co2.max(), ".1f", "-", "results/detection_grid.csv")
# Grid levels listed in Methods: a fine run of uniform steps, then coarse levels.
_th = sorted(dg.thickness_m.unique().tolist())
_step = _th[1] - _th[0]
_k = 1
while _k < len(_th) and abs(_th[_k] - _th[_k - 1] - _step) < 1e-9:
    _k += 1
_coarse = _th[_k:]
assert _th[0] == dg.thickness_m.min() and _coarse[-1] == earthmodels.THICKNESS_MAX_M
assert len(_coarse) - 1 <= 26
E("h_fine_step", "HFineStep", _step, ".0f", "m", "results/detection_grid.csv")
E("h_fine_end", "HFineEnd", _th[_k - 1], ".0f", "m", "results/detection_grid.csv")
for _i, _v in enumerate(_coarse[:-1]):
    E(f"h_level_coarse_{_i + 1}", "HLevelCoarse" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[_i],
      _v, ".0f", "m", "results/detection_grid.csv")
_sat = sorted(dg.s_co2.unique().tolist())
for _i, _v in enumerate(_sat[1:-1]):
    E(f"s_level_inner_{_i + 1}", "SLevelInner" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[_i],
      _v, ".1f", "-", "results/detection_grid.csv")
E("n_boot", "NBoot", int(md.n_boot.dropna().unique()[0]), "d", "resamples",
  "results/min_detectable.csv")
E("cnn_params", "CnnParams", 23361 if False else
  sum(p.numel() for p in cnn_mod.SmallCNN().parameters()), "d", "parameters",
  "src/cnn.py (SmallCNN parameter count)")
E("cnn_epochs", "CnnEpochs", cnn_mod.EPOCHS, "d", "epochs", "src/cnn.py")
E("cnn_seeds", "CnnSeeds", len(cnn_mod.TRAIN_SEEDS), "d", "training seeds",
  "src/cnn.py")

# --------------------------------------------------------------------------- #
# Tuning and 4D attributes
# --------------------------------------------------------------------------- #
for _, row in tun.iterrows():
    f = int(row.f_dom_hz)
    tag = {15: "Fifteen", 30: "Thirty", 45: "FortyFive"}[f]
    E(f"tuning_meas_{f}", f"TunMeas{tag}", row.tuning_measured_m, ".2f", "m",
      "results/wedge_tuning_summary.csv")
    E(f"tuning_pred_{f}", f"TunPred{tag}", row.tuning_ricker_specific_m, ".2f", "m",
      "results/wedge_tuning_summary.csv")
    E(f"tuning_l4_{f}", f"TunLFour{tag}", row.tuning_lambda4_m, ".2f", "m",
      "results/wedge_tuning_summary.csv")
tun_dev = (1 - tun.measured_over_ricker).abs().max() * 100
assert tun_dev < 0.6
E("tuning_dev_bound", "TunDevBound", ceil1(tun_dev), ".1f", "%",
  "results/wedge_tuning_summary.csv", note=f"worst unrounded {tun_dev:.2f}%")
E("lambda4_factor", "LFourFactor", math.pi / math.sqrt(6.0), ".3f", "-",
  "analytic: pi/sqrt(6) (Ricker peak-to-trough vs lambda/4)")
# push-down maximum over the Reuss primary grid (column is measured
# push-down in SECONDS - convert to ms; expected value 23.6 ms
# at h = 50 m, S = 0.75)
war = wa[(wa.mixing_law == "reuss")]
imaxpd = war["pushdown_measured_s"].idxmax()
pd_max_ms = war.loc[imaxpd, "pushdown_measured_s"] * 1e3
assert 20.0 < pd_max_ms < 30.0, f"push-down max implausible: {pd_max_ms} ms"
E("pushdown_max", "PushMax", pd_max_ms, ".1f", "ms",
  "results/wedge_attributes_4d.csv (pushdown_measured_s x 1e3)")
E("pushdown_max_h", "PushMaxH", war.loc[imaxpd, "thickness_m"], ".0f", "m",
  "results/wedge_attributes_4d.csv")
E("pushdown_max_s", "PushMaxS", war.loc[imaxpd, "s_co2"], ".2f", "-",
  "results/wedge_attributes_4d.csv")

# --------------------------------------------------------------------------- #
# Headline thresholds (min_detectable.csv), 30 Hz, S = 0.8
# --------------------------------------------------------------------------- #
SLICE = (md.f_dom_hz == 30.0) & (md.s_co2_for_thickness_curve == 0.8)
m05 = md[SLICE & (md.p_fa == 0.05)].set_index(["detector", "nrms_target"])
m01 = md[SLICE & (md.p_fa == 0.01)].set_index(["detector", "nrms_target"])
NW = {10: "Ten", 20: "Twenty", 30: "Thirty", 40: "Forty", 50: "Fifty", 60: "Sixty"}
DETS = ["energy", "matched", "cnn", "mismatched"]
DMAC = {"energy": "Energy", "matched": "Matched", "cnn": "Cnn",
        "mismatched": "Mismatched"}
for det in DETS:
    for nr in sorted(NW):
        h = m05.loc[(det, float(nr)), "min_thickness_m"]
        E(f"h_{det}_{nr}", f"H{DMAC[det]}{NW[nr]}", h, ".1f", "m",
          "results/min_detectable.csv (30 Hz, S=0.8, P_FA=0.05)")
# masses (minimum over full grid; energy at extremes + all detectors at 60)
E("mass_energy_10", "MassEnergyTen", m05.loc[("energy", 10.0), "min_mass_kg_m2"],
  ".0f", "kg/m2", "results/min_detectable.csv")
for det in ("energy", "cnn", "matched"):
    E(f"mass_{det}_60", f"Mass{DMAC[det]}Sixty",
      m05.loc[(det, 60.0), "min_mass_kg_m2"], ".0f", "kg/m2",
      "results/min_detectable.csv")
# frequency effect, energy, NRMS 60, P_FA 0.05
mfe = md[(md.p_fa == 0.05) & (md.s_co2_for_thickness_curve == 0.8)
         & (md.detector == "energy") & (md.nrms_target == 60.0)].set_index("f_dom_hz")
for f, tag in ((15.0, "Fifteen"), (30.0, "Thirty"), (45.0, "FortyFive")):
    E(f"h_energy_60_f{int(f)}", f"HEnergySixtyF{tag}",
      mfe.loc[f, "min_thickness_m"], ".1f", "m", "results/min_detectable.csv")
# P_FA = 0.01 effect (energy, 30 Hz)
d01 = (m01.loc["energy"].min_thickness_m - m05.loc["energy"].min_thickness_m)
E("pfa01_delta_max", "PfaOneDeltaMax", ceil1(d01.max()), ".1f", "m",
  "results/min_detectable.csv", note=f"unrounded {d01.max():.2f}")
E("h_energy_60_pfa01", "HEnergySixtyPfaOne", m01.loc[("energy", 60.0), "min_thickness_m"],
  ".1f", "m", "results/min_detectable.csv")
# bootstrap bands
mm05 = md[SLICE & (md.p_fa == 0.05)]
core = mm05[mm05.detector.isin(["energy", "matched", "cnn"])]
half = np.maximum(core.min_thickness_m - core.min_thickness_p10,
                  core.min_thickness_p90 - core.min_thickness_m)
half = half[(core.min_thickness_m > core.min_thickness_m.min())].dropna()
# "typical" band = min to 75th percentile of the non-censored bootstrap
# half-widths (CNN rows carry seed spreads, not bootstrap bands -> NaN,
# dropped); the one wide outlier (matched, NRMS 60%) is quoted separately.
E("band_typ_lo", "BandTypLo", float(half.min()), ".1f", "m",
  "results/min_detectable.csv (p10/p90 half-widths, non-censored)")
E("band_typ_hi", "BandTypHi", float(np.percentile(half, 75)), ".1f", "m",
  "results/min_detectable.csv (p10/p90 half-widths, non-censored, 75th pct)")
mrow = m05.loc[("matched", 60.0)]
E("band_matched60_lo", "BandMatchedSixtyLo", mrow.min_thickness_m - mrow.min_thickness_p10,
  ".1f", "m", "results/min_detectable.csv")
E("band_matched60_hi", "BandMatchedSixtyHi", mrow.min_thickness_p90 - mrow.min_thickness_m,
  ".1f", "m", "results/min_detectable.csv")
mmrow = m05.loc[("mismatched", 50.0)]
E("band_mism50_lo", "BandMismFiftyLo", mmrow.min_thickness_m - mmrow.min_thickness_p10,
  ".1f", "m", "results/min_detectable.csv")
# the text names these as the widest bands among bands WITHOUT censored
# bootstrap replicates (generic template at NRMS 60% has some): check it
nc = m05[(m05.boot_frac_undetectable_thickness.fillna(0) == 0)
         & m05.min_thickness_p10.notna()].copy()
nc["lo_hw"] = nc.min_thickness_m - nc.min_thickness_p10
nc["hi_hw"] = nc.min_thickness_p90 - nc.min_thickness_m
nc["width"] = nc.min_thickness_p90 - nc.min_thickness_p10
top2 = nc.width.sort_values(ascending=False).index[:2].tolist()
assert top2 == [("mismatched", 50.0), ("matched", 60.0)], top2
assert nc.lo_hw.sort_values(ascending=False).index[:2].tolist() == top2
# CNN seed spread
cnn05 = md[(md.p_fa == 0.05) & (md.detector == "cnn")
           & (md.s_co2_for_thickness_curve == 0.8)]
E("cnn_seedstd_max30", "CnnSeedStdMaxThirty",
  cnn05[cnn05.f_dom_hz == 30.0].min_thickness_seed_std.max(), ".2f", "m",
  "results/min_detectable.csv")
E("cnn_seedstd_max", "CnnSeedStdMax", cnn05.min_thickness_seed_std.max(), ".2f",
  "m", "results/min_detectable.csv")
cnn01 = md[(md.p_fa == 0.01) & (md.detector == "cnn")
           & (md.s_co2_for_thickness_curve == 0.8)]
i = cnn01.min_thickness_seed_std.idxmax()
E("cnn_seedstd_max01", "CnnSeedStdMaxPfaOne", cnn01.loc[i, "min_thickness_seed_std"],
  ".2f", "m", "results/min_detectable.csv",
  note=f"at {cnn01.loc[i,'f_dom_hz']:.0f} Hz, NRMS {cnn01.loc[i,'nrms_target']:.0f}%")

# --------------------------------------------------------------------------- #
# Bracket analysis (energy/CNN vs matched)
# --------------------------------------------------------------------------- #
cl = dg.pivot_table(index=["f_dom_hz", "nrms_target", "thickness_m", "s_co2"],
                    columns="detector", values="auc")
cnn_auc = dc.groupby(["f_dom_hz", "nrms_target", "thickness_m", "s_co2"])["auc"].mean() \
    if "train_seed" in dc.columns else \
    dc.set_index(["f_dom_hz", "nrms_target", "thickness_m", "s_co2"])["auc"]
cl = cl.join(cnn_auc.rename("cnn"))
assert len(cl) == 1728 and not cl.isna().any().any()
# AUC margin for "beats" / ordering exceptions: one analysis parameter,
# used in every comparison below and stated in the text (\nAucMargin)
AUC_MARGIN = 0.02
n_e = int((cl.energy - cl.matched > AUC_MARGIN).sum())
n_c = int((cl.cnn - cl.matched > AUC_MARGIN).sum())
assert (n_e, n_c) == (226, 281), (n_e, n_c)
E("exceed_energy", "ExceedEnergy", n_e, "d", "cells",
  "recomputed: results/detection_grid.csv")
E("exceed_cnn", "ExceedCnn", n_c, "d", "cells",
  "recomputed: results/detection_grid.csv + detection_cnn.csv")
epos = cl.energy - cl.matched > 0
n_epos = int(epos.sum())
n_epos_hi = int(epos[epos.index.get_level_values("nrms_target") >= 40].sum())
assert (n_epos, n_epos_hi) == (372, 366)
E("exceed_energy_pos", "ExceedEnergyPos", n_epos, "d", "cells",
  "recomputed: results/detection_grid.csv")
E("exceed_energy_pos_hi", "ExceedEnergyPosHi", n_epos_hi, "d", "cells",
  "recomputed: results/detection_grid.csv")
lo = cl[cl.index.get_level_values("nrms_target") <= 30]
exc = ((lo.energy > lo.cnn + AUC_MARGIN) | (lo.cnn > lo.matched + AUC_MARGIN)
       | (lo.energy > lo.matched + AUC_MARGIN))
assert len(lo) == 864 and int(exc.sum()) == 4
E("bracket_exceptions", "BracketExceptions", int(exc.sum()), "d", "cells",
  "recomputed: detection_grid + detection_cnn (NRMS <= 30%)")
E("bracket_cells_lo", "BracketCellsLo", len(lo), "d", "cells", "recomputed")
# the cell with the largest gap: argmax of energy-minus-matched AUC, which
# must also be the argmax of CNN-minus-matched (the text says so)
ex_idx = (cl.energy - cl.matched).idxmax()
assert ex_idx == (cl.cnn - cl.matched).idxmax(), ex_idx
ex = cl.loc[ex_idx]
E("ex_cell_matched", "ExCellMatched", ex.matched, ".2f", "AUC", "recomputed")
E("ex_cell_energy", "ExCellEnergy", ex.energy, ".2f", "AUC", "recomputed")
E("ex_cell_cnn", "ExCellCnn", ex.cnn, ".2f", "AUC", "recomputed")
# mismatched ratios at 30 Hz, S = 0.8, P_FA 0.05
r_mm = (m05.loc["mismatched"].min_thickness_m / m05.loc["matched"].min_thickness_m)
r_me = (m05.loc["mismatched"].min_thickness_m / m05.loc["energy"].min_thickness_m)
E("mm_over_matched_lo", "MmOverMatchedLo", math.floor(r_mm.min()), "d", "x",
  "results/min_detectable.csv", note=f"unrounded {r_mm.min():.2f}")
E("mm_over_matched_hi", "MmOverMatchedHi", math.ceil(r_mm.max()), "d", "x",
  "results/min_detectable.csv", note=f"unrounded {r_mm.max():.2f}")
E("mm_over_energy_lo", "MmOverEnergyLo", math.floor(r_me.min()), "d", "x",
  "results/min_detectable.csv", note=f"unrounded {r_me.min():.2f}")
E("mm_over_energy_hi", "MmOverEnergyHi", math.ceil(r_me.max()), "d", "x",
  "results/min_detectable.csv", note=f"unrounded {r_me.max():.2f}")
mm30 = cl.xs(30.0, level="f_dom_hz")
n_mm = int((mm30_mm := dg[(dg.detector == "mismatched") & (dg.f_dom_hz == 30.0)]
            .set_index(["nrms_target", "thickness_m", "s_co2"]).auc)
           .gt(dg[(dg.detector == "matched") & (dg.f_dom_hz == 30.0)]
               .set_index(["nrms_target", "thickness_m", "s_co2"]).auc).sum())
assert n_mm == 12, n_mm
E("mm_gt_matched", "MmGtMatched", n_mm, "d", "cells",
  "recomputed: results/detection_grid.csv (30 Hz)")
E("cells_30hz", "CellsThirtyHz", len(mm30), "d", "cells", "recomputed")

# --------------------------------------------------------------------------- #
# Transfer 1D -> 2D
# --------------------------------------------------------------------------- #
from scipy.stats import spearmanr  # noqa: E402
E("tr_cells", "TrCells", len(tr), "d", "cells", "results/transfer_1d2d.csv")
E("tr_mean_dauc", "TrMeanDauc", (tr.auc_2d_trace - tr.auc_1d).mean(), "+.3f",
  "AUC", "results/transfer_1d2d.csv")
E("tr_spearman", "TrSpearman", spearmanr(tr.auc_1d, tr.auc_2d_trace).statistic,
  ".3f", "-", "results/transfer_1d2d.csv")
worst = tr[(tr.thickness_m == 1.0) & (tr.nrms_target == 60.0)].iloc[0]
E("tr_worst_1d", "TrWorstOneD", worst.auc_1d, ".2f", "AUC",
  "results/transfer_1d2d.csv")
E("tr_worst_2d", "TrWorstTwoD", worst.auc_2d_trace, ".2f", "AUC",
  "results/transfer_1d2d.csv")
assert (tr.auc_2d_section == 1.0).all()
E("tr_n_sig_2d", "TrNSigTwoD", int(tr.n_signal_2d.unique()[0]), "d",
  "realizations", "results/transfer_1d2d.csv")
doc = (ROOT / "src" / "run_transfer_detection.py").read_text()
mfoot = re.search(r"~\s*(\d+)\s*(?:plume-footprint\s*)?traces", doc)
n_foot = int(mfoot.group(1))
E("pool_traces", "PoolTraces", n_foot, "d", "traces",
  "src/run_transfer_detection.py (docstring)")
E("pool_gain", "PoolGain", math.sqrt(n_foot), ".0f", "x",
  "sqrt(pool_traces), incoherent-stationary-noise idealization",
  note=f"unrounded {math.sqrt(n_foot):.2f}")

# --------------------------------------------------------------------------- #
# Sensitivity
# --------------------------------------------------------------------------- #
s = soat.set_index(["variant", "nrms_target"])
def sdelta(variant, nr):
    return s.loc[(variant, float(nr)), "delta_vs_baseline_m"]
E("sens_baseline_30", "SensBaseThirty", s.loc[("baseline", 30.0), "min_thickness_m"],
  ".2f", "m", "results/sensitivity_oat.csv")
E("sens_baseline_60", "SensBaseSixty", s.loc[("baseline", 60.0), "min_thickness_m"],
  ".1f", "m", "results/sensitivity_oat.csv")
VAR = {v: v for v in soat.variant.unique()}
def find_variant(*frags):
    hits = [v for v in VAR if all(f in v for f in frags)]
    if len(hits) != 1:
        raise KeyError(f"variant lookup {frags} -> {hits}; have {sorted(VAR)}")
    return hits[0]
v_voigt = find_variant("law_voigt"); v_hill = find_variant("law_hill")
v_brie = find_variant("law_brie"); v_soft = find_variant("frame_soft")
v_cons = find_variant("frame_consolidated")
v_matched = find_variant("detector_matched")
v_generic = find_variant("detector_mismatched")
v_bg2 = find_variant("background_double"); v_bg05 = find_variant("background_half")
E("d_voigt_30", "DVoigtThirty", sdelta(v_voigt, 30), "+.2f", "m",
  "results/sensitivity_oat.csv")
E("d_voigt_60", "DVoigtSixty", sdelta(v_voigt, 60), "+.1f", "m",
  "results/sensitivity_oat.csv")
E("d_hill_30", "DHillThirty", sdelta(v_hill, 30), "+.2f", "m",
  "results/sensitivity_oat.csv")
E("d_brie_30", "DBrieThirty", sdelta(v_brie, 30), "+.2f", "m",
  "results/sensitivity_oat.csv")
E("d_soft_30", "DSoftThirty", sdelta(v_soft, 30), "+.2f", "m",
  "results/sensitivity_oat.csv")
E("d_soft_60", "DSoftSixty", sdelta(v_soft, 60), "+.2f", "m",
  "results/sensitivity_oat.csv")
E("d_matched_30", "DMatchedThirty", sdelta(v_matched, 30), "+.2f", "m",
  "results/sensitivity_oat.csv")
E("d_generic_30", "DGenericThirty", sdelta(v_generic, 30), "+.2f", "m",
  "results/sensitivity_oat.csv")
E("d_generic_60", "DGenericSixty", sdelta(v_generic, 60), "+.1f", "m",
  "results/sensitivity_oat.csv")
E("d_bg2_30", "DBgTwoThirty", sdelta(v_bg2, 30), "+.2f", "m",
  "results/sensitivity_oat.csv")
E("d_bg05_30", "DBgHalfThirty", sdelta(v_bg05, 30), "+.2f", "m",
  "results/sensitivity_oat.csv")
cons30 = s.loc[(v_cons, 30.0)]
E("cons_censored", "ConsCensored",
  bool(cons30.boot_frac_censored == 1.0 or np.isnan(cons30.min_thickness_m)), "",
  "-", "results/sensitivity_oat.csv",
  note="consolidated frame censored beyond 50 m grid at NRMS 30 and 60")
E("cons_auc_h2_30", "ConsAucHTwoThirty", cons30.auc_h2, ".2f", "AUC",
  "results/sensitivity_oat.csv")
E("cons_auc_h2_60", "ConsAucHTwoSixty", s.loc[(v_cons, 60.0), "auc_h2"], ".2f",
  "AUC", "results/sensitivity_oat.csv")
phase_max30 = soat[(soat.axis == "wavelet phase") & (soat.nrms_target == 30.0)
                   ].delta_vs_baseline_m.abs().max()
spec_max30 = soat[(soat.axis == "noise spectral shape") & (soat.nrms_target == 30.0)
                  ].delta_vs_baseline_m.abs().max()
sub_max60 = soat[soat.axis.isin(["wavelet phase", "noise spectral shape"])
                 & (soat.nrms_target == 60.0)].delta_vs_baseline_m.abs().max()
E("d_phase_max30", "DPhaseMaxThirty", phase_max30, ".2f", "m",
  "results/sensitivity_oat.csv")
E("d_spec_max30", "DSpecMaxThirty", spec_max30, ".2f", "m",
  "results/sensitivity_oat.csv")
E("d_subgrid_max60", "DSubgridMaxSixty", sub_max60, ".2f", "m",
  "results/sensitivity_oat.csv")
# factorial interaction
f30 = sfac[sfac.nrms_target == 30.0] if "nrms_target" in sfac.columns else sfac
def fmin(rock, law):
    r = f30[(f30.rock_case.str.contains(rock)) & (f30.mixing_law == law)]
    return r.min_thickness_m.iloc[0]
pen_uts = fmin("utsira", "voigt") - fmin("utsira", "reuss")
pen_soft = fmin("carcione", "voigt") - fmin("carcione", "reuss")
E("fact_pen_utsira", "FactPenUtsira", pen_uts, ".2f", "m",
  "results/sensitivity_factorial.csv")
E("fact_pen_soft", "FactPenSoft", pen_soft, ".2f", "m",
  "results/sensitivity_factorial.csv")
E("sens_n_variants", "SensNVariants", soat.variant.nunique() - 1, "d",
  "variants (excl. baseline)", "results/sensitivity_oat.csv")

# --------------------------------------------------------------------------- #
# Field anchor
# --------------------------------------------------------------------------- #
assert len(fac) == 11
E("anchor_n", "AnchorN", len(fac), "d", "observables",
  "results/field_anchor_comparison.csv")
def row_factor(r):
    """Ratio of the prediction to the NEAREST published endpoint (Phase 8
    convention, F13): for a range, 1.0 if inside, else the ratio to the
    nearest endpoint; for a single value or a bound, the ratio to that
    value (bounds included as endpoints, so exceeding a lower bound still
    counts toward the max factor - the conservative reading)."""
    p = r.predicted
    lo, hi = r.published_lo, r.published_hi
    if r.qualifier == "range" and lo <= p <= hi:
        return 1.0
    ref = hi if p > hi else (lo if p < lo else p)
    if ref == 0 or p == 0:
        return 1.0
    return max(p / ref, ref / p)
factors = fac.apply(row_factor, axis=1)
E("anchor_factor_max", "AnchorFactorMax", factors.max(), ".2f", "x",
  "results/field_anchor_comparison.csv (recomputed max pred/published factor)")
def fac_row(obs):
    return fac[fac.observable == obs].iloc[0]
E("anchor_vp_pred", "AnchorVpPred", fac_row("vp_co2_sand_m_s").predicted, ".0f",
  "m/s", "results/field_anchor_comparison.csv")
E("anchor_vp_pub_lo", "AnchorVpPubLo", fac_row("vp_co2_sand_m_s").published_lo,
  ".0f", "m/s", "results/field_anchor_comparison.csv (williams2012)")
E("anchor_vp_pub_hi", "AnchorVpPubHi", fac_row("vp_co2_sand_m_s").published_hi,
  ".0f", "m/s", "results/field_anchor_comparison.csv (williams2012)")
_vr = fac_row("vp_reduction_pct")
assert _vr.qualifier == "upper bound" and _vr.source == "arts2008", (_vr.qualifier, _vr.source)
E("anchor_vp_red_pub", "AnchorVpRedPub", _vr.published_hi, ".0f", "%",
  "results/field_anchor_comparison.csv (arts2008)")
E("anchor_ratio_pred", "AnchorRatioPred", fac_row("ai_plume_over_virgin").predicted,
  ".3f", "-", "results/field_anchor_comparison.csv")
E("anchor_ratio_pub", "AnchorRatioPub", fac_row("ai_plume_over_virgin").published_hi,
  ".3f", "-", "results/field_anchor_comparison.csv (chadwick2010tle, derived)")
E("anchor_rtop_pub", "AnchorRTopPub", fac_row("r_top_abs").published_lo, ".3f",
  "-", "results/field_anchor_comparison.csv (derived from williams2012)")
E("anchor_tuning_pred", "AnchorTuningPred", fac_row("tuning_thickness_m").predicted,
  ".1f", "m", "results/field_anchor_comparison.csv")
E("anchor_tuning_pub_lo", "AnchorTuningPubLo", fac_row("tuning_thickness_m").published_lo,
  ".1f", "m", "results/field_anchor_comparison.csv")
E("anchor_tuning_pub_hi", "AnchorTuningPubHi", fac_row("tuning_thickness_m").published_hi,
  ".1f", "m", "results/field_anchor_comparison.csv")
E("anchor_pd60_pred", "AnchorPdSixtyPred", fac_row("pushdown_over_60m_ms").predicted,
  ".1f", "ms", "results/field_anchor_comparison.csv")
E("anchor_pd60_pub", "AnchorPdSixtyPub", fac_row("pushdown_over_60m_ms").published_lo,
  ".0f", "ms", "results/field_anchor_comparison.csv (chadwick2004)")
E("anchor_pd90_pred", "AnchorPdNinetyPred", fac_row("pushdown_over_90m_S1_ms").predicted,
  ".1f", "ms", "results/field_anchor_comparison.csv")
E("anchor_pd90_pub", "AnchorPdNinetyPub", fac_row("pushdown_over_90m_S1_ms").published_lo,
  ".0f", "ms", "results/field_anchor_comparison.csv (chadwick2004/arts2008)")
def lit(key):
    return slit[slit.key == key].iloc[0]
E("sleipner_nrms_lo", "SleipnerNrmsLo", lit("nrms_pct").lo, ".0f", "%",
  "results/sleipner_literature.csv (jun2022)")
E("sleipner_nrms_hi", "SleipnerNrmsHi", lit("nrms_pct").hi, ".0f", "%",
  "results/sleipner_literature.csv (jun2022)")
E("sleipner_h_easy", "SleipnerHEasy", lit("min_detectable_thickness_m").hi, ".0f",
  "m", "results/sleipner_literature.csv (chadwick2014)")
E("sleipner_h_hard", "SleipnerHHard", lit("min_detectable_thickness_m").lo, ".1f",
  "m", "results/sleipner_literature.csv (chadwick2014)")
E("sleipner_mass_lo", "SleipnerMassLo", lit("min_detectable_mass_t").lo, ".0f",
  "t", "results/sleipner_literature.csv (chadwick2006)")
E("sleipner_mass_hi", "SleipnerMassHi", lit("min_detectable_mass_t").hi, ".0f",
  "t", "results/sleipner_literature.csv (chadwick2014)")
ver = json.loads((RES / "sleipner_literature_verification.json").read_text())
vtxt = json.dumps(ver)
assert "0.6508" in vtxt and "0.5581" in vtxt, "singh2025 cross-eq values not found"
E("sleipner_xeq_before", "SleipnerXeqBefore", 65.08, ".0f", "%",
  "results/sleipner_literature_verification.json (singh2025: NRMS 0.6508)")
E("sleipner_xeq_after", "SleipnerXeqAfter", 55.81, ".0f", "%",
  "results/sleipner_literature_verification.json (singh2025: NRMS 0.5581)")
# anchor-cell tuning argmax (1 m sweep)
amp_col = next(c for c in fat.columns if "amp" in c.lower())
E("anchor_tuning_argmax", "AnchorTuningArgmax",
  fat.loc[fat[amp_col].idxmax(), "thickness_m"], ".1f", "m",
  "results/field_anchor_thickness_sweep.csv")

# robustness: n = 150 full test
E("fulltest_max_shift", "FulltestMaxShift", cft.delta_m.abs().max(), ".2f", "m",
  "results/classical_fulltest_summary.csv")

# --------------------------------------------------------------------------- #
# Design constants: detection criterion and 2D validation tolerances
# --------------------------------------------------------------------------- #
pfas = sorted(md.p_fa.unique(), reverse=True)
assert pfas == [0.05, 0.01]
E("pfa_headline", "PfaHeadline", pfas[0], ".2f", "-",
  "results/min_detectable.csv (p_fa levels)")
E("pfa_strict", "PfaStrict", pfas[1], ".2f", "-",
  "results/min_detectable.csv (p_fa levels)")
src_an = (ROOT / "src" / "run_phase6_analysis.py").read_text()
assert ">= 0.9" in src_an
E("pd_target", "PdTarget", 0.9, ".1f", "-",
  "src/run_phase6_analysis.py (P_D >= 0.9 criterion)")
tests2d = (ROOT / "tests" / "test_modeling2d.py").read_text()
assert "< 0.01" in tests2d and "0.02 * direct_peak" in tests2d
E("val_arrival_pct", "ValArrivalPct", 1, "d", "%",
  "tests/test_modeling2d.py (direct-arrival tolerance 0.01)")
E("val_reflector_pct", "ValReflectorPct", 1, "d", "%",
  "tests/test_modeling2d.py (flat-reflector tolerance 0.01)")
E("val_boundary_pct", "ValBoundaryPct", 2, "d", "%",
  "tests/test_modeling2d.py (boundary residual bound 0.02 of direct peak)")
E("null_expected_fa", "NullExpectedFa", detect.N_NULL * pfas[1], ".0f",
  "expected false alarms", "N_NULL x P_FA (src/detect.py, min_detectable p_fa)")

# --------------------------------------------------------------------------- #
# Methods constants formerly stated qualitatively: Brie
# exponent, additive-noise level, master-scale range, detection-window
# padding, CNN training settings, 2D monitor sampling, shot geometry.
# Module-level constants are read directly; literals that live inside a
# function body (detection window) or in a devito-importing module
# (src/modeling2d.py, which must not share a process with torch) are read
# from the source text with ast/regex and asserted to be unique.
# --------------------------------------------------------------------------- #
import ast  # noqa: E402

assert not config.QUICK_RUN, "ledger must be built from FULL_RUN settings"

# Brie exponent: the default, and no caller in src/ overrides it
E("brie_exponent", "BrieExponent", rockphysics.BRIE_EXPONENT_DEFAULT, ".0f", "-",
  "src/rockphysics.py (BRIE_EXPONENT_DEFAULT)")
for p in sorted((ROOT / "src").rglob("*.py")):
    if p.name == "rockphysics.py":
        continue
    assert not re.search(r"\b(brie_)?exponent\s*=", p.read_text()), \
        f"Brie exponent overridden in {p.relative_to(ROOT)}"

# additive-noise level (unit mix), percent of the reference rms
E("noise_rel_rms_pct", "NoiseRelRmsPct", np0.noise_rel_rms * 100, ".0f", "%",
  "src/noise.py (NoiseParams default noise_rel_rms)")

# master-scale range over the production calibration grid
ms_min = ncal6.loc[ncal6.master_scale.idxmin()]
ms_max = ncal6.loc[ncal6.master_scale.idxmax()]
E("master_scale_min", "MasterScaleMin", float(ms_min.master_scale), "g", "-",
  "results/noise_calibration_phase6.csv (min master_scale)",
  note=f"at {ms_min.f_dom_hz:.0f} Hz, NRMS {ms_min.target_nrms_percent:.0f}%")
E("master_scale_max", "MasterScaleMax", float(ms_max.master_scale), "g", "-",
  "results/noise_calibration_phase6.csv (max master_scale)",
  note=f"at {ms_max.f_dom_hz:.0f} Hz, NRMS {ms_max.target_nrms_percent:.0f}%")

# detection window: t_top - k/f  to  t_top + allow + k/f
win_src = inspect.getsource(detect.detection_window)
m_pad = re.findall(r"breadth\s*=\s*([0-9.]+)\s*/\s*f_dom_hz", win_src)
m_allow = re.findall(r"t_top_s\s*\+\s*([0-9.]+)\s*\+\s*breadth", win_src)
assert len(m_pad) == 1 and len(m_allow) == 1, (m_pad, m_allow)
win_pad = float(m_pad[0])
win_allow_s = float(m_allow[0])
E("win_pad_periods", "WinPadPeriods", win_pad, ".1f", "dominant periods",
  "src/detect.py (detection_window: breadth = k / f_dom)")
E("win_base_allow_ms", "WinBaseAllowMs", win_allow_s * 1e3, ".0f", "ms",
  "src/detect.py (detection_window: base allowance after t_top)")
# NRMS (noise-reference) window: deep event +/- half, in the signal
# library and in the noise-scale calibration
lib_src = inspect.getsource(detect.build_signal_library)
m_half = re.findall(r"t_deep_s\s*-\s*([0-9.]+)\)", lib_src)
m_half_hi = re.findall(r"t_deep_s\s*\+\s*([0-9.]+)\)", lib_src)
assert len(m_half) == 1 and m_half_hi == m_half, (m_half, m_half_hi)
ns_src = inspect.getsource(detect.NoiseScales)
assert re.findall(r"t_deep_s\s*-\s*([0-9.]+)\)", ns_src) == m_half, ns_src
E("nrms_half_win_ms", "NrmsHalfWinMs", float(m_half[0]) * 1e3, ".0f", "ms",
  "src/detect.py (build_signal_library: NRMS window = deep event +/- half)")
# the allowance must cover the latest base arrival of the primary grid
# (thickest layer at the slowest Reuss CO2-sand velocity)
v_slow = uts[uts.mixing_law == "reuss"].vp_m_s.min()
t_base_max = 2.0 * dg.thickness_m.max() / v_slow
assert t_base_max < win_allow_s, (t_base_max, win_allow_s)

# CNN training settings and architecture (FULL_RUN values)
E("cnn_batch", "CnnBatch", cnn_mod.BATCH, "d", "examples", "src/cnn.py (BATCH)")
E("cnn_lr", "CnnLr", cnn_mod.LR, ".3f", "-", "src/cnn.py (LR, Adam)")
E("cnn_patience", "CnnPatience", cnn_mod.PATIENCE, "d", "epochs",
  "src/cnn.py (PATIENCE, early stopping on validation AUC)")
convs = [mod for mod in cnn_mod.SmallCNN().modules()
         if isinstance(mod, cnn_mod.nn.Conv1d)]
pools = [mod for mod in cnn_mod.SmallCNN().modules()
         if isinstance(mod, cnn_mod.nn.MaxPool1d)]
assert len(convs) == 3 and len({c.kernel_size[0] for c in convs}) == 1
assert len(pools) == 2 and len({p.kernel_size for p in pools}) == 1
E("cnn_kernel", "CnnKernel", convs[0].kernel_size[0], "d", "samples",
  "src/cnn.py (SmallCNN Conv1d kernel_size)")
for c, tag in zip(convs, ("One", "Two", "Three")):
    E(f"cnn_channels_{tag.lower()}", f"CnnChannels{tag}", c.out_channels, "d",
      "channels", "src/cnn.py (SmallCNN Conv1d out_channels)")
E("cnn_pool", "CnnPool", int(pools[0].kernel_size), "d", "samples",
  "src/cnn.py (SmallCNN MaxPool1d kernel_size)")
cnn_curves = pd.read_csv(RES / "cnn_training_curves.csv")
assert cnn_curves.epoch.max() + 1 <= cnn_mod.EPOCHS
# Figure S2 caption: at 30 Hz, NRMS 30% and 60%, every seed ran all epochs
_last = cnn_curves[(cnn_curves.f_dom_hz == 30.0)
                   & cnn_curves.nrms_target.isin([30.0, 60.0])
                   ].groupby(["nrms_target", "seed"]).epoch.max()
assert (_last + 1 == cnn_mod.EPOCHS).all(), _last

# 2D monitor sampling (F06 monitor run) and the enforced minimum
mon2d = m2d[m2d.run == "monitor"]
assert len(mon2d) == 1
mon2d = mon2d.iloc[0]
E("ppw_2d_monitor", "PpwTwoDMonitor", mon2d.ppw_min, ".1f", "points/wavelength",
  "results/sections2d_metadata.csv (monitor run)",
  note=f"unrounded {mon2d.ppw_min:.3f}; h={mon2d.thickness_m:g} m, S={mon2d.s_co2:g}")
# The representative lens of Figures 4a-c and 8 (the F06 monitor run;
# f07_noise_calibration reuses the same stored sections).
E("sec2d_thickness", "SecTwoDThick", mon2d.thickness_m, ".0f", "m",
  "results/sections2d_metadata.csv (monitor run)")
E("sec2d_s_co2", "SecTwoDSat", mon2d.s_co2, ".1f", "-",
  "results/sections2d_metadata.csv (monitor run)")
E("sec2d_f_dom", "SecTwoDFreq", mon2d.f_dom_hz, ".0f", "Hz",
  "results/sections2d_metadata.csv (monitor run)")


def _ast_const(path: Path, name: str):
    """Module-level constant from source text (no import)."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {path}")


def _ast_default(path: Path, func: str, arg: str):
    """Keyword default of a module-level function from source text."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == func:
            a = node.args
            names = [x.arg for x in a.args]
            defaults = dict(zip(names[len(names) - len(a.defaults):], a.defaults))
            return ast.literal_eval(defaults[arg])
    raise KeyError(f"{func}({arg}) not found in {path}")


SRC_M2D = ROOT / "src" / "modeling2d.py"
ppw_req = _ast_const(SRC_M2D, "PPW_MIN_REQUIRED")
assert mon2d.ppw_min >= ppw_req and prod2d.ppw_min >= ppw_req
E("ppw_required", "PpwRequired", ppw_req, ".0f", "points/wavelength",
  "src/modeling2d.py (PPW_MIN_REQUIRED, enforced in simulate_shot)")

# 2D shot geometry (src/run_transfer_modeling.py; same count as F06 run)
from src import run_transfer_modeling as rtm  # noqa: E402
rec_x = np.asarray(rtm.REC_X_M)
rec_dx = np.unique(np.round(np.diff(rec_x), 9))
assert len(rec_dx) == 1
assert len(rec_x) == int(mon2d.n_receivers) == int(prod2d.n_receivers)
assert math.isclose(rtm.SRC_X_M, earthmodels.DOMAIN_WIDTH_M / 2.0)
E("rec_n", "RecN", len(rec_x), "d", "receivers",
  "src/run_transfer_modeling.py (REC_X_M)")
E("rec_x_min", "RecXMin", rec_x.min(), ".0f", "m",
  "src/run_transfer_modeling.py (REC_X_M)")
E("rec_x_max", "RecXMax", rec_x.max(), ".0f", "m",
  "src/run_transfer_modeling.py (REC_X_M)")
E("rec_dx", "RecDx", float(rec_dx[0]), ".0f", "m",
  "src/run_transfer_modeling.py (REC_X_M spacing)")
E("src_x", "SrcX", rtm.SRC_X_M, ".0f", "m",
  "src/run_transfer_modeling.py (SRC_X_M, lens center)")
E("rec_depth", "RecDepth", _ast_default(SRC_M2D, "simulate_shot", "rec_depth_m"),
  ".0f", "m", "src/modeling2d.py (simulate_shot rec_depth_m default)")
E("src_depth", "SrcDepth", _ast_default(SRC_M2D, "simulate_shot", "src_depth_m"),
  ".0f", "m", "src/modeling2d.py (simulate_shot src_depth_m default)")

# --------------------------------------------------------------------------- #
# Further additions (2026-11-01): values behind sentences that were
# qualitative, comparative claims without a tag,
# the AUC margin, the AUC standard error, the operating static magnitude,
# design-grid levels, and the largest-gap cell coordinates.
# --------------------------------------------------------------------------- #
E("auc_margin", "AucMargin", AUC_MARGIN, ".2f", "AUC",
  "scripts/build_numbers.py (AUC_MARGIN, exceedance and ordering margin)")

# design-grid levels (the cell coordinates used throughout the text)
freqs = sorted(dg.f_dom_hz.unique())
assert freqs == [15.0, 30.0, 45.0], freqs
for f, tag in zip(freqs, ("Lo", "Mid", "Hi")):
    E(f"f_dom_{tag.lower()}", f"FDom{tag}", f, ".0f", "Hz",
      "results/detection_grid.csv (f_dom_hz levels)")
nrms_lv = sorted(dg.nrms_target.unique())
E("nrms_lo", "NrmsLo", nrms_lv[0], ".0f", "%",
  "results/detection_grid.csv (lowest nrms_target)")
E("nrms_hi", "NrmsHi", nrms_lv[-1], ".0f", "%",
  "results/detection_grid.csv (highest nrms_target)")
s_op = md.s_co2_for_thickness_curve.unique()
assert len(s_op) == 1
E("s_operating", "SOperating", float(s_op[0]), ".1f", "-",
  "results/min_detectable.csv (s_co2_for_thickness_curve)")
E("tr_n_pairs", "TrNPairs", int(tr[["thickness_m", "s_co2"]].drop_duplicates().shape[0]),
  "d", "thickness-saturation pairs", "results/transfer_1d2d.csv")
assert len(tr) == LEDGER["tr_n_pairs"]["value"] * tr.nrms_target.nunique()

# largest-gap cell coordinates (selected by argmax above)
for name, macro, val, fmt, unit in zip(
        ("ex_cell_f", "ex_cell_nrms", "ex_cell_h", "ex_cell_s"),
        ("ExCellF", "ExCellNrms", "ExCellH", "ExCellS"), ex_idx,
        (".0f", ".0f", ".0f", ".1f"), ("Hz", "%", "m", "-")):
    E(name, macro, float(val), fmt, unit,
      "recomputed: argmax of energy-minus-matched AUC (detection_grid.csv)")

# sensitivity: width of the baseline bootstrap band at NRMS 30%; the two
# NRMS-60% shifts that were stated qualitatively
b30 = s.loc[("baseline", 30.0)]
band_w30 = b30.min_thickness_p90 - b30.min_thickness_p10
assert max(phase_max30, spec_max30) < band_w30
E("sens_band_width_30", "SensBandWidthThirty", band_w30, ".2f", "m",
  "results/sensitivity_oat.csv (baseline p90 - p10, NRMS 30%)")
E("d_matched_60", "DMatchedSixty", sdelta(v_matched, 60), "+.1f", "m",
  "results/sensitivity_oat.csv")
E("d_bg05_60", "DBgHalfSixty", sdelta(v_bg05, 60), "+.1f", "m",
  "results/sensitivity_oat.csv")
assert sdelta(v_matched, 60) > 0 > sdelta(v_matched, 30)

# rock physics: share of the Reuss Vp drop (to S = 0.8) reached at low
# saturation; consolidated-sandstone Vp drop at S = 0.8
def _vp(rock, law, s_):
    r = rvs[(rvs.rock_case == rock) & (rvs.mixing_law == law)]
    return float(r.iloc[(r.s_co2 - s_).abs().argmin()].vp_m_s)
U = "utsira_unconsolidated"
drop08 = _vp(U, "reuss", 0.0) - _vp(U, "reuss", 0.8)
for s_, tag in ((0.1, "One"), (0.2, "Two")):
    E(f"vp_drop_frac_s0{int(round(s_ * 10))}", f"VpDropFracS{tag}",
      100.0 * (_vp(U, "reuss", 0.0) - _vp(U, "reuss", s_)) / drop08, ".0f", "%",
      "results/rockphysics_vs_saturation.csv (share of the S=0.8 Reuss drop)")
C = "consolidated_sand"
E("cons_vp_drop_pct", "ConsVpDropPct",
  100.0 * (1.0 - _vp(C, "reuss", 0.8) / _vp(C, "reuss", 0.0)), ".0f", "%",
  "results/rockphysics_vs_saturation.csv (consolidated sandstone, Reuss)")

# matched-filter P_D curves (30 Hz) that fall back below the target after
# first crossing it; the sub-target plateau before the NRMS-60% crossing
PD_T = 0.9
mf30 = dg[(dg.detector == "matched") & (dg.f_dom_hz == 30.0)]
def n_dropback(nr):
    n = 0
    for _, g in mf30[mf30.nrms_target == nr].groupby("s_co2"):
        pdv = g.sort_values("thickness_m")["pd_pfa0.05"].to_numpy()
        ok = np.flatnonzero(pdv >= PD_T)
        n += int(len(ok) > 0 and (pdv[ok[0]:] < PD_T).any())
    return n
E("matched_dropback_60", "MatchedDropbackSixty", n_dropback(60.0), "d", "curves",
  "recomputed: results/detection_grid.csv (matched, 30 Hz)")
E("matched_dropback_50", "MatchedDropbackFifty", n_dropback(50.0), "d", "curves",
  "recomputed: results/detection_grid.csv (matched, 30 Hz)")
E("matched_curves", "MatchedCurves", mf30.s_co2.nunique(), "d", "curves",
  "results/detection_grid.csv (one P_D curve per saturation)")
pc = mf30[(mf30.nrms_target == 60.0) & (mf30.s_co2 == 0.8)].sort_values("thickness_m")
first = pc[pc["pd_pfa0.05"] >= PD_T].thickness_m.min()
assert math.isclose(first, m05.loc[("matched", 60.0)].min_thickness_m)
plateau = pc[(pc.thickness_m < first) & (pc.thickness_m > dg.thickness_m.min())]
assert (plateau["pd_pfa0.05"] < PD_T).all() and (plateau["pd_pfa0.05"] >= 0.7).all()
E("matched_plateau_h_lo", "MatchedPlateauHLo", plateau.thickness_m.min(), ".0f", "m",
  "recomputed: results/detection_grid.csv (matched, 30 Hz, NRMS 60%, S=0.8)")
E("matched_plateau_h_hi", "MatchedPlateauHHi", plateau.thickness_m.max(), ".0f", "m",
  "recomputed: results/detection_grid.csv")
E("matched_plateau_pd_lo", "MatchedPlateauPdLo", plateau["pd_pfa0.05"].min(), ".2f",
  "-", "recomputed: results/detection_grid.csv")
E("matched_plateau_pd_hi", "MatchedPlateauPdHi", plateau["pd_pfa0.05"].max(), ".2f",
  "-", "recomputed: results/detection_grid.csv")

# mass minimum at the lowest tested saturation (classical detectors; CNN
# masses are seed means of per-seed minima, so they are not counted)
n_comb = n_smin = 0
for (det_, f_, nr_), g in dg.groupby(["detector", "f_dom_hz", "nrms_target"]):
    okc = g[g["pd_pfa0.05"] >= PD_T]
    mn = okc.mass_kg_m2.min()
    ref = md[(md.p_fa == 0.05) & (md.detector == det_) & (md.f_dom_hz == f_)
             & (md.nrms_target == nr_)].min_mass_kg_m2.iloc[0]
    assert math.isclose(mn, ref, rel_tol=1e-9), (det_, f_, nr_)
    n_comb += 1
    n_smin += int((okc[np.isclose(okc.mass_kg_m2, mn)].s_co2
                   == dg.s_co2.min()).any())
E("mass_min_at_smin", "MassMinAtSmin", n_smin, "d", "combinations",
  "recomputed: results/detection_grid.csv (energy, matched, generic)")
E("mass_min_combos", "MassMinCombos", n_comb, "d", "combinations",
  "results/detection_grid.csv (classical detector x frequency x NRMS)")

# exceedance structure: by frequency, CNN at NRMS 60%, agreement with P_D
exc_e = cl.energy - cl.matched > AUC_MARGIN
by_f = exc_e.groupby(level="f_dom_hz").sum()
for f, tag in zip(freqs, ("Fifteen", "Thirty", "FortyFive")):
    E(f"exceed_energy_f{int(f)}", f"ExceedEnergyF{tag}", int(by_f.loc[f]), "d",
      "cells", "recomputed: results/detection_grid.csv")
c60 = cl.xs(60.0, level="nrms_target")
E("exceed_cnn_60", "ExceedCnnSixty", int((c60.cnn - c60.matched > AUC_MARGIN).sum()),
  "d", "cells", "recomputed: detection_grid.csv + detection_cnn.csv")
E("cells_per_nrms", "CellsPerNrms", len(c60), "d", "cells",
  "results/detection_grid.csv (cells at one NRMS level)")
# CNN-over-matched exceedances at NRMS 60% split by frequency: the abstract
# says "most cells at 30 and 45 Hz but rarely at 15 Hz", so the split and
# that wording are asserted here.
exc_c60 = (c60.cnn - c60.matched > AUC_MARGIN).groupby(level="f_dom_hz").sum()
cells_f60 = c60.groupby(level="f_dom_hz").size()
assert int(exc_c60.sum()) == LEDGER["exceed_cnn_60"]["value"]
for f, tag in zip(freqs, ("Fifteen", "Thirty", "FortyFive")):
    E(f"exceed_cnn_60_f{int(f)}", f"ExceedCnnSixtyF{tag}", int(exc_c60.loc[f]), "d",
      "cells", "recomputed: detection_grid.csv + detection_cnn.csv (NRMS 60%, "
      f"{int(f)} Hz)")
assert exc_c60.loc[freqs[0]] < 0.1 * cells_f60.loc[freqs[0]]
assert all(exc_c60.loc[f] > 0.5 * cells_f60.loc[f] for f in freqs[1:])
pdp = dg.pivot_table(index=["f_dom_hz", "nrms_target", "thickness_m", "s_co2"],
                     columns="detector", values="pd_pfa0.05")
pe = pdp[exc_e]
E("pd_agree_exceed", "PdAgreeExceed", int((pe.energy >= pe.matched).sum()), "d",
  "cells", "recomputed: energy P_D >= matched P_D at P_FA 0.05 in the "
  "energy-exceedance cells")

# AUC standard error (Hanley and McNeil, 1982) for n_test signal and
# n_null null realizations
def auc_se(a_, n1=n_test, n0=detect.N_NULL):
    q1 = a_ / (2.0 - a_)
    q2 = 2.0 * a_ * a_ / (1.0 + a_)
    return np.sqrt((a_ * (1 - a_) + (n1 - 1) * (q1 - a_ * a_)
                    + (n0 - 1) * (q2 - a_ * a_)) / (n1 * n0))
E("auc_se_median", "AucSeMedian", float(np.median(auc_se(cl.matched[exc_e].to_numpy()))),
  ".2f", "AUC", "hanley1982 SE of the matched AUC, median over the "
  "energy-exceedance cells")
E("auc_se_chance", "AucSeChance", float(auc_se(0.5)), ".2f", "AUC",
  "hanley1982 SE at AUC = 0.5 (n_test signal, n_null null)")

# 2D transfer: mean AUC difference without the 1 m cells; call changes
tr_x1 = tr[tr.thickness_m > dg.thickness_m.min()]
E("tr_dauc_excl1m", "TrDaucExclOne", (tr_x1.auc_2d_trace - tr_x1.auc_1d).mean(),
  "+.3f", "AUC", "results/transfer_1d2d.csv (thickness > 1 m)")
call1, call2 = tr.pd_pfa005_1d >= PD_T, tr.pd_pfa005_2d_trace >= PD_T
dis = tr[call1 != call2]
E("tr_call_disagree", "TrCallDisagree", len(dis), "d", "cells",
  "results/transfer_1d2d.csv (P_D >= 0.9 in one domain only)")
assert sorted(zip(dis.thickness_m, dis.nrms_target, call2[dis.index])) == [
    (1.0, 20.0, True), (3.0, 60.0, True)]
assert call2[dis.index].all()  # both disagreeing cells: detected in 2D only
# "where quantization thickens the lens ... agree in every cell whose
# thickness the grid represents": center-column lens thickness of the
# production 2D model (src/earthmodels.py build_plume_fields)


def h_center_2d(h):
    f_ = earthmodels.build_plume_fields(prod2d.spacing_m, float(h), 0.8)
    return prod2d.spacing_m * int(f_.plume_mask[len(f_.x_m) // 2].sum())


_hc = {h: h_center_2d(h) for h in sorted(tr.thickness_m.unique())}
_exact = tr.thickness_m.map(lambda h: math.isclose(_hc[h], h))
assert not _exact[dis.index].any()  # every disagreeing cell is thickened in 2D
assert (call1 == call2)[_exact].all()  # calls agree in every exact cell
assert _hc[3.0] == _hc[5.0] and _hc[1.0] == _hc[2.0] == prod2d.spacing_m
# the 1 m / NRMS 60% cell is the worst cell in both domains
assert tr.auc_1d.idxmin() == worst.name == tr.auc_2d_trace.idxmin()
# "comes mostly from the 1-m cells"
assert 0 < LEDGER["tr_dauc_excl1m"]["value"] < 0.5 * LEDGER["tr_mean_dauc"]["value"]

# thresholds behind the comparative sentences (Discussion, Conclusion)
def hthr(det_, f_, nr_):
    return md[(md.p_fa == 0.05) & (md.detector == det_) & (md.f_dom_hz == f_)
              & (md.s_co2_for_thickness_curve == 0.8)
              & (md.nrms_target == nr_)].min_thickness_m.iloc[0]
E("h_energy_30_f45", "HEnergyThirtyFFortyFive", hthr("energy", 45.0, 30.0), ".1f",
  "m", "results/min_detectable.csv")
E("h_cnn_60_f45", "HCnnSixtyFFortyFive", hthr("cnn", 45.0, 60.0), ".1f", "m",
  "results/min_detectable.csv")
E("h_cnn_60_f15", "HCnnSixtyFFifteen", hthr("cnn", 15.0, 60.0), ".1f", "m",
  "results/min_detectable.csv")
E("h_matched_60_f15", "HMatchedSixtyFFifteen", hthr("matched", 15.0, 60.0), ".1f",
  "m", "results/min_detectable.csv")
E("h_matched_60_f45", "HMatchedSixtyFFortyFive", hthr("matched", 45.0, 60.0), ".1f",
  "m", "results/min_detectable.csv")
# 30 Hz: repeatability gain (60 -> 30%) exceeds the best detector change
# at NRMS 60%; at 45 Hz it does not; halving f_d moves the NRMS-60%
# threshold more than either; CNN beats matched at 30/45 Hz, not 15 Hz
def best60(f_):
    return min(hthr(d_, f_, 60.0) for d_ in ("matched", "cnn", "mismatched"))
for f_, rep_wins in ((30.0, True), (45.0, False)):
    rep_gain = hthr("energy", f_, 60.0) - hthr("energy", f_, 30.0)
    det_gain = hthr("energy", f_, 60.0) - best60(f_)
    assert (rep_gain > det_gain) == rep_wins, (f_, rep_gain, det_gain)
f_gain = hthr("energy", 15.0, 60.0) - hthr("energy", 30.0, 60.0)
assert f_gain > hthr("energy", 30.0, 60.0) - hthr("energy", 30.0, 30.0)
assert f_gain > hthr("energy", 30.0, 60.0) - best60(30.0)
assert hthr("cnn", 30.0, 60.0) < hthr("matched", 30.0, 60.0)
assert hthr("cnn", 45.0, 60.0) < hthr("matched", 45.0, 60.0)
assert hthr("cnn", 15.0, 60.0) > hthr("matched", 15.0, 60.0)

# per-frequency deviation of production null medians from nominal
nd = nprod.assign(dev=nprod.achieved_median - nprod.nominal_nrms_percent)
d15 = nd[(nd.f_dom_hz == 15.0) & (nd.nominal_nrms_percent >= 20.0)].dev
dhi = nd[(nd.f_dom_hz > 15.0) & (nd.nominal_nrms_percent >= 40.0)].dev
assert d15.max() < 0 < dhi.min()
assert math.isclose(d15.min(), dev.min()) and math.isclose(dhi.max(), dev.max())
E("prod_dev_f15_max", "ProdDevFFifteenMax", d15.max(), ".1f", "NRMS points",
  "results/achieved_nrms_production.csv (15 Hz, nominal >= 20%)")
E("prod_dev_hi_min", "ProdDevHiMin", dhi.min(), "+.1f", "NRMS points",
  "results/achieved_nrms_production.csv (30 and 45 Hz, nominal >= 40%)")

# operating static shift at NRMS 60%: sigma_shift x master scale, as a
# share of the dominant period 1/f_d
for f, tag in zip(freqs, ("Fifteen", "Thirty", "FortyFive")):
    ms60 = ncal6[(ncal6.f_dom_hz == f)
                 & (ncal6.target_nrms_percent == 60.0)].master_scale.iloc[0]
    E(f"static_frac_60_f{int(f)}", f"StaticFracSixtyF{tag}",
      100.0 * np0.sigma_shift_s * ms60 * f, ".0f", "% of dominant period",
      "src/noise.py sigma_shift_s x results/noise_calibration_phase6.csv "
      "master_scale (NRMS 60%) x f_d")

# 2D shot depths: no caller overrides the simulate_shot defaults
for caller in ("run_transfer_modeling.py", "figures/f06_sections2d.py"):
    txt = (ROOT / "src" / caller).read_text()
    assert not re.search(r"\b(src|rec)_depth_m\s*=", txt), caller

# --------------------------------------------------------------------------- #
# Background-draw replication (background_replicates/summary/, committed;
# written by scripts/preprint_background/summarize.py). Values are read,
# never recomputed; they are cross-checked against the reported run here.
# "rep0": 50 replicate earths with the reported noise seeds; "iid": earths
# 20-49 of that set re-run with redrawn noise; "all" = rep0 + iid (80
# realizations of 50 distinct earths); "cnn": 10 earths, CNN retrained.
# --------------------------------------------------------------------------- #
BGS = ROOT / "background_replicates" / "summary"


def load_background():
    """Return get(path) over summary/numbers.json ("A/b/c" walks dicts)."""
    j = json.loads((BGS / "numbers.json").read_text())
    assert not j.get("partial", False) and all(j["complete"].values()), j["complete"]
    num = j["numbers"]

    def get(path: str):
        head, *rest = path.split("/")
        v = num[head]["value"]
        for p in rest:
            v = v[p]
        return v, num[head]["source"]
    return get


bg = load_background()
BG_N = {"rep0": bg("n_rep0")[0], "iid": bg("n_iid")[0], "all": bg("n_all")[0],
        "cnn": bg("n_cnn_earths")[0]}
assert BG_N == {"rep0": 50, "iid": 30, "all": 80, "cnn": 10}, BG_N
assert BG_N["all"] == BG_N["rep0"] + BG_N["iid"]
# (key, macro, numbers.json path, fmt, units, set whose size n a "/k" count has)
BG_KEYS = [
    ("bg_n_earths", "BgNEarths", "n_rep0", "d", "earths", ""),
    ("bg_n_iid", "BgNIid", "n_iid", "d", "earths re-run with redrawn noise", ""),
    ("bg_n_all", "BgNAll", "n_all", "d", "realizations", ""),
    ("bg_n_cnn_earths", "BgNCnnEarths", "n_cnn_earths", "d", "earths", ""),
    ("bg_band_ratio_30_min", "BgBandRatioThirtyMin", "band_ratio_energy_by_f/30/min", ".1f", "x", ""),
    ("bg_band_ratio_30_max", "BgBandRatioThirtyMax", "band_ratio_energy_by_f/30/max", ".1f", "x", ""),
    ("bg_band_ratio_45_min", "BgBandRatioFortyFiveMin", "band_ratio_energy_by_f/45/min", ".1f", "x", ""),
    ("bg_band_ratio_45_max", "BgBandRatioFortyFiveMax", "band_ratio_energy_by_f/45/max", ".1f", "x", ""),
    ("bg_band_ratio_15_min", "BgBandRatioFifteenMin", "band_ratio_energy_by_f/15/min", ".1f", "x", ""),
    ("bg_band_ratio_15_max", "BgBandRatioFifteenMax", "band_ratio_energy_by_f/15/max", ".1f", "x", ""),
    ("bg_sign_pattern_k", "BgSignPatternK", "R05_sign_pattern_rep0/k", "d", "earths", "rep0"),
    ("bg_overshoot_45_k", "BgOvershootFortyFiveK", "R37_overshoot_at_45_60/rep0/k", "d", "earths", "rep0"),
    ("bg_15_below_30_k", "BgFifteenBelowThirtyK", "R05_15_below_30_at_nominal60/k", "d", "realizations", "all"),
    ("bg_dropback_median", "BgDropbackMedian", "R76_dropback60/median", ".0f", "curves", ""),
    ("bg_dropback_any_k", "BgDropbackAnyK", "R76_dropback60/at_least_one/k", "d", "realizations", "all"),
    ("bg_mono_energy_k", "BgMonoEnergyK", "R08_monotone_30hz_rep0/energy/k", "d", "earths", "rep0"),
    ("bg_mono_matched_k", "BgMonoMatchedK", "R08_monotone_30hz_rep0/matched/k", "d", "earths", "rep0"),
    ("bg_mono_generic_k", "BgMonoGenericK", "R08_monotone_30hz_rep0/mismatched/k", "d", "earths", "rep0"),
    ("bg_matched60_median", "BgMatchedSixtyMedian", "R39_matched_30_60_iid_m/median", ".1f", "m", ""),
    ("bg_matched60_p10", "BgMatchedSixtyPTen", "R39_matched_30_60_iid_m/p10", ".1f", "m", ""),
    ("bg_matched60_p90", "BgMatchedSixtyPNinety", "R39_matched_30_60_iid_m/p90", ".1f", "m", ""),
    ("bg_generic60_median", "BgGenericSixtyMedian", "R39_generic_30_60_iid_m/median", ".1f", "m", ""),
    ("bg_mass_order_cnn_k", "BgMassOrderCnnK", "R41_three_way_order_cnn/k", "d", "earths", "cnn"),
    ("bg_mass_order_cnn_ties", "BgMassOrderCnnTies", "R41_three_way_order_cnn/ties", "d", "earths", ""),
    ("bg_mass_matched_below_k", "BgMassMatchedBelowK", "R41_matched_below_energy/k", "d", "realizations", "all"),
    ("bg_order_thresh_k", "BgOrderThreshK", "R10_order/k", "d", "realizations", "all"),
    ("bg_h60_f15_median", "BgHSixtyFifteenMedian", "R10_iid_medians_m/15", ".1f", "m", ""),
    ("bg_h60_f30_median", "BgHSixtyThirtyMedian", "R10_iid_medians_m/30", ".1f", "m", ""),
    ("bg_h60_f45_median", "BgHSixtyFortyFiveMedian", "R10_iid_medians_m/45", ".1f", "m", ""),
    ("bg_h60_f15_min", "BgHSixtyFifteenMin", "R10_h15_range_all_m/min", ".1f", "m", ""),
    ("bg_h60_f15_max", "BgHSixtyFifteenMax", "R10_h15_range_all_m/max", ".1f", "m", ""),
    ("bg_pfa_raise_k", "BgPfaRaiseK", "R11_raise_at_60/k", "d", "realizations", "all"),
    ("bg_pfa_largest_k", "BgPfaLargestK", "R11_largest_at_60/k", "d", "realizations", "all"),
    ("bg_seed_sd_min", "BgSeedSdMin", "R13_max_seed_sd_30hz_m/min", ".2f", "m", ""),
    ("bg_seed_sd_max", "BgSeedSdMax", "R13_max_seed_sd_30hz_m/max", ".2f", "m", ""),
    ("bg_fulltest_max", "BgFulltestMax", "R25_fulltest_max_shift_m/max", ".1f", "m", ""),
    ("bg_fulltest_outside_k", "BgFulltestOutsideK", "R25_some_shift_outside_band/k", "d", "earths", "rep0"),
    ("bg_auc_order_k", "BgAucOrderK", "R14_45hz_lost/k", "d", "realizations", "all"),
    ("bg_30_matched_ahead_k", "BgThirtyMatchedAheadK", "mdiff_f30_n60_positive/k", "d", "realizations", "all"),
    ("bg_30_lost_count_k", "BgThirtyLostCountK", "R14_30hz_lost_by_count/k", "d", "realizations", "all"),
    ("bg_exceed_f15", "BgExceedFifteen", "R47_iid_exceedance_medians/15", "g", "cells", ""),
    ("bg_exceed_f30", "BgExceedThirty", "R47_iid_exceedance_medians/30", "g", "cells", ""),
    ("bg_exceed_f45", "BgExceedFortyFive", "R47_iid_exceedance_medians/45", "g", "cells", ""),
    ("bg_cnn_lower_45_k", "BgCnnLowerFortyFiveK", "R78_cnn_lower_45/k", "d", "earths", "cnn"),
    ("bg_matched_lower_15_k", "BgMatchedLowerFifteenK", "R78_matched_lower_15/k", "d", "earths", "cnn"),
    ("bg_ratio_matched_min", "BgRatioMatchedMin", "R16_ratio_over_matched/min", ".1f", "x", ""),
    ("bg_ratio_matched_max", "BgRatioMatchedMax", "R16_ratio_over_matched/max", ".1f", "x", ""),
    ("bg_ratio_energy_min", "BgRatioEnergyMin", "R16_ratio_over_energy/min", ".1f", "x", ""),
    ("bg_ratio_energy_max", "BgRatioEnergyMax", "R16_ratio_over_energy/max", ".1f", "x", ""),
    ("bg_half_floor_k", "BgHalfFloorK", "R57_background_half_at_floor/k", "d", "earths", "rep0"),
    ("bg_half_shift_median", "BgHalfShiftMedian", "R57_d_bg05_30_m/median", "+.2f", "m", ""),
    ("bg_generic_shift_median", "BgGenericShiftMedian", "R28_d_generic_60_m/median", "+.1f", "m", ""),
    ("bg_voigt_shift_median", "BgVoigtShiftMedian", "R28_d_voigt_60_m/median", "+.1f", "m", ""),
    ("bg_reversal_k", "BgReversalK", "R60_matched_reversal/k", "d", "earths", "rep0"),
    ("bg_anchor_factor_max", "BgAnchorFactorMax", "R21_anchor_factor_max/max", ".2f", "x", ""),
    ("bg_span50_lo", "BgSpanFiftyLo", "A04_h_matched_50_m/rep0/median", ".1f", "m", ""),
    ("bg_span50_hi", "BgSpanFiftyHi", "A04_h_energy_50_m/rep0/median", ".1f", "m", ""),
    ("bg_d16_k", "BgDSixteenK", "D16_cnn/k", "d", "earths", "cnn"),
    ("bg_d16_margin_min", "BgDSixteenMarginMin", "D16_margin_m/min", ".2f", "m", ""),
    ("bg_fgain_k", "BgFGainK", "D05_fgain_gt_repgain/k", "d", "realizations", "all"),
    ("bg_fgain_cnn_k", "BgFGainCnnK", "D05_cnn/k", "d", "earths", "cnn"),
    ("bg_fdrop_median", "BgFDropMedian", "f_drop_iid_m/median", ".1f", "m", ""),
    ("bg_fdrop_p10", "BgFDropPTen", "f_drop_iid_m/p10", ".1f", "m", ""),
    ("bg_fdrop_p90", "BgFDropPNinety", "f_drop_iid_m/p90", ".1f", "m", ""),
    ("bg_fdrop_pub", "BgFDropPub", "f_drop_published_m", ".1f", "m", ""),
    ("bg_fdrop50_pub", "BgFDropFiftyPub", "f_drop50_published_m", ".1f", "m", ""),
    ("bg_fdrop50_pct", "BgFDropFiftyPct", "f_drop50_published_pct_iid", ".0f", "%", ""),
    ("bg_sd_earth_15", "BgSdEarthFifteen", "anova_h_energy_f15_n60/sd_earth", ".1f", "m", ""),
    ("bg_sd_earth_30", "BgSdEarthThirty", "anova_h_energy_f30_n60/sd_earth", ".1f", "m", ""),
    ("bg_sd_earth_45", "BgSdEarthFortyFive", "anova_h_energy_f45_n60/sd_earth", ".1f", "m", ""),
]
for key, macro, path, fmt, units, set_ in BG_KEYS:
    v, src = bg(path)
    if path.endswith("/k"):
        n_ = bg(path[:-1] + "n")[0]
        assert set_ and n_ == BG_N[set_] and 0 <= v <= n_, (key, v, n_, set_)
    else:
        assert not set_, key
    v = int(v) if fmt == "d" else float(v)
    assert math.isfinite(v), (key, v)
    E(key, macro, v, fmt, units,
      f"background_replicates/summary/numbers.json ({path}; {src})")


# D18: the matched-filter reversal (matched threshold below the energy
# detector's at 30 Hz and NRMS 30%, above it at NRMS 60%) counted on the
# grid thresholds of the committed realizations.csv; on the 50 replicate
# earths it reproduces the sensitivity-run count bg_reversal_k
_rz = pd.read_csv(BGS / "realizations.csv")


def _reversal(d_):
    return int(((d_.h_matched_f30_n60 > d_.h_energy_f30_n60)
                & (d_.h_matched_f30_n30 < d_.h_energy_f30_n30)).sum())


_iid = _rz[_rz.set == "iid"]
assert len(_iid) == BG_N["iid"] and (_rz.set == "rep0").sum() == BG_N["rep0"]
assert _reversal(_rz[_rz.set == "rep0"]) == LEDGER["bg_reversal_k"]["value"]
E("bg_reversal_iid_k", "BgReversalIidK", _reversal(_iid), "d", "realizations",
  "background_replicates/summary/realizations.csv (set iid; matched above energy "
  "at 30 Hz NRMS 60% and below it at NRMS 30%)")
# "depends mainly on the noise draw": common with the reported noise, rare redrawn
assert (LEDGER["bg_reversal_iid_k"]["value"] < BG_N["iid"] / 2
        and LEDGER["bg_reversal_k"]["value"] > BG_N["rep0"] / 2)
# the crossed set (earths x noise draws) behind bg_sd_earth_*
_ax = pd.read_csv(BGS / "anova_crossed.csv").set_index("key")
assert _ax.loc[["h_energy_f15_n60", "h_energy_f30_n60", "h_energy_f45_n60"],
               ["n_earths", "n_noise"]].nunique().eq(1).all()
E("bg_cross_earths", "BgCrossEarths", int(_ax.loc["h_energy_f30_n60", "n_earths"]), "d",
  "earths", "background_replicates/summary/anova_crossed.csv (n_earths)")
E("bg_cross_draws", "BgCrossDraws", int(_ax.loc["h_energy_f30_n60", "n_noise"]), "d",
  "noise draws per earth", "background_replicates/summary/anova_crossed.csv (n_noise)")
# The reported matched-filter NRMS-60% value is high for its noise
assert LEDGER["h_matched_60"]["value"] > LEDGER["bg_matched60_p90"]["value"]
# "Nearly a tie" at 30 Hz although energy wins more cells on most draws
assert LEDGER["bg_30_lost_count_k"]["value"] > BG_N["all"] / 2


def bgk(path):
    """(k, n) of a count in summary/numbers.json."""
    c = bg(path)[0]
    return c["k"], c["n"]


# ties to the reported run (this ledger's own thresholds)
assert math.isclose(bg("f_drop_published_m")[0],
                    hthr("energy", 15.0, 60.0) - hthr("energy", 30.0, 60.0))
assert math.isclose(bg("f_drop50_published_m")[0],
                    hthr("energy", 15.0, 50.0) - hthr("energy", 30.0, 50.0))
assert math.isclose(bg("gate_published_m")[0], LEDGER["h_energy_20"]["value"])
# qualitative words the text uses for the replicate results
for sub in bg("orderings_all_realizations")[0]:  # "every frequency ordering"
    assert bgk(f"orderings_all_realizations/{sub}") == (BG_N["all"],) * 2, sub
for p in ("R14_15hz_kept", "R14_45hz_lost", "R10_order", "R47_order",
          "R11_raise_at_60", "R16_generic_highest_every_nrms"):  # "in all"
    assert bgk(p) == (BG_N["all"],) * 2, p
for s_ in ("rep0", "iid"):  # A05 "usually"
    k_, n_ = bgk(f"A05_minima_at_lowest_s/{s_}")
    assert n_ == BG_N[s_] and k_ > n_ / 2, (s_, k_, n_)
loc = bg("R25_max_shift_location")[0]  # R25 "mostly matched at NRMS 60%"
assert sum(loc.values()) == BG_N["rep0"] and loc["matched/60"] > BG_N["rep0"] / 2
assert max(loc, key=loc.get) == "matched/60"
k_, n_ = bgk("D05_fgain_gt_repgain")  # C03 "in most realizations"
assert n_ / 2 < k_ < n_
k_, n_ = bgk("mdiff_f30_n60_positive")  # R14 30 Hz "close to a tie"
assert 0.3 * n_ < k_ < 0.7 * n_
assert bg("R78_tie_15")[0] == 1  # R78 "one 15-Hz tie"
assert (LEDGER["bg_cnn_lower_45_k"]["value"] == BG_N["cnn"]
        and LEDGER["bg_matched_lower_15_k"]["value"] + 1 == BG_N["cnn"])
assert LEDGER["bg_half_floor_k"]["value"] < BG_N["rep0"] / 2  # R57 "only"
assert LEDGER["bg_d16_k"]["value"] == BG_N["cnn"]  # D16 "all 10"
# ranges quoted low-high are ordered
for lo, hi in (("bg_band_ratio_30_min", "bg_band_ratio_30_max"),
               ("bg_band_ratio_45_min", "bg_band_ratio_45_max"),
               ("bg_band_ratio_15_min", "bg_band_ratio_15_max"),
               ("bg_matched60_p10", "bg_matched60_p90"),
               ("bg_h60_f15_min", "bg_h60_f15_max"),
               ("bg_seed_sd_min", "bg_seed_sd_max"),
               ("bg_ratio_matched_min", "bg_ratio_matched_max"),
               ("bg_ratio_energy_min", "bg_ratio_energy_max"),
               ("bg_span50_lo", "bg_span50_hi"),
               ("bg_fdrop_p10", "bg_fdrop_p90")):
    assert LEDGER[lo]["value"] < LEDGER[hi]["value"], (lo, hi)
assert (LEDGER["bg_h60_f15_median"]["value"] > LEDGER["bg_h60_f30_median"]["value"]
        > LEDGER["bg_h60_f45_median"]["value"])
assert (LEDGER["bg_exceed_f15"]["value"] < LEDGER["bg_exceed_f30"]["value"]
        < LEDGER["bg_exceed_f45"]["value"])
# the text's fix category follows the committed per-claim review
vrd = pd.read_csv(BGS / "per_claim_verdicts.csv").set_index("id").verdict_recorded
for cid in ("R05", "R37", "R76", "R12", "R25", "R16", "R57"):
    assert vrd[cid].startswith("does_not_hold"), (cid, vrd[cid])
for cid in ("R08", "R11", "R41", "R13", "R28"):
    assert vrd[cid].startswith("fragile"), (cid, vrd[cid])
# agreement with summarize.py's own macro file (its roundings differ for
# some keys, e.g. 1.9 vs 1.88; agreement is within its display rounding)
bg_paths = {path: key for key, _, path, *_ in BG_KEYS}
n_xc = 0
for line in (BGS / "numbers_background.tex").read_text().splitlines():
    m = re.match(r"\\newcommand\{\\n\w+\}\{([-+]?\d+(?:\.(\d+))?)\} % [^:]+: (\S+)$",
                 line)
    if not m or m.group(3) not in bg_paths:
        continue
    disp, dec = m.group(1), len(m.group(2) or "")
    val = LEDGER[bg_paths[m.group(3)]]["value"]
    assert abs(val - float(disp)) <= 0.5 * 10.0 ** -dec + 1e-9, (m.group(3), val, disp)
    n_xc += 1
assert n_xc >= 60, n_xc
# three-way mass order on the CNN earths, recounted with ties set apart
# (the matched and CNN masses come from different tables)
_cv = pd.read_csv(BGS / "cnn_values.csv")
_cv = _cv[_cv.tag != "published"].assign(earth=lambda d: d.tag.str[6:].astype(str))
_rz = pd.read_csv(BGS / "realizations.csv", dtype={"earth": str})
_mo = _cv.merge(_rz[_rz.set == "rep0"][["earth", "mass_matched_n60", "mass_energy_n60"]], on="earth")
_tied = np.isclose(_mo.mass_cnn60, _mo.mass_matched_n60, rtol=1e-9, atol=0)
_held = (~_tied) & (_mo.mass_matched_n60 < _mo.mass_cnn60) & (_mo.mass_cnn60 < _mo.mass_energy_n60)
assert int(_held.sum()) == LEDGER["bg_mass_order_cnn_k"]["value"]
assert int(_tied.sum()) == LEDGER["bg_mass_order_cnn_ties"]["value"]
# generic-template ratio ranges, recounted with censored cells left out
_b80 = _rz[_rz.set.isin(["rep0", "iid"])]
assert len(_b80) == LEDGER["bg_n_all"]["value"]
_col = lambda d: _b80[[f"h_{d}_f30_n{n}" for n in (10, 20, 30, 40, 50, 60)]].to_numpy(float)
_hg, _hm, _he = _col("mismatched"), _col("matched"), _col("energy")
for _den, _lo, _hi in ((_hm, "bg_ratio_matched_min", "bg_ratio_matched_max"),
                       (_he, "bg_ratio_energy_min", "bg_ratio_energy_max")):
    _ok = np.isfinite(_hg) & (_den > 1.0)
    assert math.isclose((_hg[_ok] / _den[_ok]).min(), LEDGER[_lo]["value"], abs_tol=1e-9), _lo
    assert math.isclose((_hg[_ok] / _den[_ok]).max(), LEDGER[_hi]["value"], abs_tol=1e-9), _hi
# results/transfer_1d2d.csv is the regenerated one the summary records
tre = json.loads((BGS / "transfer_regenerated.json").read_text())["regenerated"]
for k_ in ("tr_cells", "tr_mean_dauc", "tr_spearman", "tr_worst_1d", "tr_worst_2d",
           "tr_dauc_excl1m", "tr_call_disagree"):
    assert math.isclose(LEDGER[k_]["value"], tre[k_], rel_tol=0, abs_tol=1e-12), (
        k_, LEDGER[k_]["value"], tre[k_])
assert sorted((r.thickness_m, r.nrms_target, "2D" if call2[i] else "1D")
              for i, r in dis.iterrows()) == sorted(
    (c["thickness_m"], c["nrms_target"], c["detected_in"])
    for c in tre["tr_disagree_cells"])
# other 2D backgrounds, 1D held fixed (scripts/preprint_background/transfer_backgrounds.py)
trb = json.loads((BGS / "transfer_backgrounds.json").read_text())
TRB_SRC = "background_replicates/summary/transfer_backgrounds.json"
assert trb["control_reproduces_results_csv"]
assert trb["mean_dauc_negative_k"] == 0
E("tr_bg_n", "TrBgN", trb["n_backgrounds"], "d", "realizations", TRB_SRC)
E("tr_bg_disagree_min", "TrBgDisagreeMin", trb["disagree_min"], "d", "cells", TRB_SRC)
E("tr_bg_disagree_max", "TrBgDisagreeMax", trb["disagree_max"], "d", "cells", TRB_SRC)
E("tr_bg_dauc_min", "TrBgDaucMin", trb["mean_dauc_min"], "+.3f", "AUC", TRB_SRC)
E("tr_bg_dauc_max", "TrBgDaucMax", trb["mean_dauc_max"], "+.3f", "AUC", TRB_SRC)
E("tr_bg_thin_only_k", "TrBgThinOnlyK", trb["only_2d_in_thin_cells_k"], "d", "realizations", TRB_SRC)
E("tr_bg_five_oned_k", "TrBgFiveOneDK", trb["with_5m_n60_only_1d_k"], "d", "realizations", TRB_SRC)
E("tr_bg_twentyfive_oned_k", "TrBgTwentyFiveOneDK", trb["with_25m_n60_only_1d_k"], "d", "realizations", TRB_SRC)
E("tr_bg_dauc_thick_min", "TrBgDaucThickMin", trb["dauc_5m_up_min"], "+.3f", "AUC", TRB_SRC)
E("tr_bg_dauc_thick_max", "TrBgDaucThickMax", trb["dauc_5m_up_max"], "+.3f", "AUC", TRB_SRC)
assert trb["dauc_5m_up_min"] < 0 < trb["dauc_5m_up_max"]
assert trb["only_2d_in_thin_cells_k"] + trb["with_5m_n60_only_1d_k"] == trb["n_backgrounds"]

# --------------------------------------------------------------------------- #
# Emit outputs
# --------------------------------------------------------------------------- #
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps(LEDGER, indent=1, default=float) + "\n")

macros = set()
lines = ["% AUTO-GENERATED by scripts/build_numbers.py - DO NOT EDIT BY HAND.",
         "% One macro per ledger key in manuscript/numbers.json."]
for key, e in LEDGER.items():
    if e["macro"] in macros:
        raise KeyError(f"duplicate macro {e['macro']}")
    macros.add(e["macro"])
    lines.append(f"\\newcommand{{\\n{e['macro']}}}{{{e['display']}}}"
                 f" % {key} [{e['units']}] <- {e['source']}")
OUT_TEX.write_text("\n".join(lines) + "\n")

# Table 1: minimum detectable thickness, 30 Hz, S = 0.8, P_FA = 0.05
rows = []
for nr in sorted(NW):
    vals = [_fmt(m05.loc[(det, float(nr))].min_thickness_m, ".1f") for det in DETS]
    floor = [v == "1.0" for v in vals]
    cells_ = [v + ("$^{\\dagger}$" if fl else "") for v, fl in zip(vals, floor)]
    rows.append(f"{nr} & " + " & ".join(cells_) + r" \\")
OUT_TABLE.write_text(
    "% AUTO-GENERATED by scripts/build_numbers.py - DO NOT EDIT BY HAND.\n"
    "% Source: results/min_detectable.csv (30 Hz, S_CO2 = 0.8, P_FA = 0.05).\n"
    "\\begin{tabular}{r c c c c}\n\\hline\n"
    "NRMS (\\%) & Energy & Matched & CNN & Generic template \\\\\n\\hline\n"
    + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")

# --------------------------------------------------------------------------- #
# Manuscript copy of the bibliography: strip internal `note` fields (they
# hold the study's verification remarks - with _, <, > characters - and
# must not print in a journal bibliography).
# --------------------------------------------------------------------------- #
def strip_notes(bib: str) -> str:
    out, i = [], 0
    while True:
        m = re.search(r",\s*\n\s*note\s*=\s*\{", bib[i:])
        if not m:
            out.append(bib[i:])
            break
        start = i + m.start()
        j = i + m.end()  # first char inside the brace
        depth = 1
        while depth and j < len(bib):
            if bib[j] == "{":
                depth += 1
            elif bib[j] == "}":
                depth -= 1
            j += 1
        out.append(bib[i:start])
        i = j
    return "".join(out)


src_bib = (ROOT / "report" / "references.bib").read_text()
clean = strip_notes(src_bib)
assert "note" not in re.sub(r"%.*", "", clean).replace("notfoo", "")
OUT_BIB = ROOT / "manuscript" / "src-tex" / "references.bib"
OUT_BIB.write_text(
    "% AUTO-GENERATED by scripts/build_numbers.py from report/references.bib\n"
    "% with `note` fields stripped - DO NOT EDIT.\n"
    + clean)

print(f"ledger entries: {len(LEDGER)}")
print(f"wrote {OUT_JSON.relative_to(ROOT)}, {OUT_TEX.relative_to(ROOT)}, "
      f"{OUT_TABLE.relative_to(ROOT)}, {OUT_BIB.relative_to(ROOT)}")
print("all cross-check assertions passed")
