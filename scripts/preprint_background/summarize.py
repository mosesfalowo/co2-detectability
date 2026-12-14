"""Summaries, per-claim verdicts and the numbers file of the background-draw
replication.

Reads the run directories written by run_replicates.py and writes, into
background_replicates/summary/:
  realizations.csv          one row per realization (metrics.py), sets pub
                            (published backgrounds, noise reps 0-3), rep0
                            (earths 0-49), cross (earths 0-9 x noise reps
                            1-2) and iid (earths 20-49, noise redrawn)
  tests_by_set.csv          k/n, Wilson and Clopper-Pearson 95% intervals
                            of every 'T.' test per set (rep0, iid, crossed
                            10 x 3, pub x 4). The achieved-NRMS tests (R05*,
                            R37*) and ach_* quantities of the cross and pubx4
                            sets use only the runs that include nrms (n = 24
                            and 1); no verdict or quoted number uses them
  quantities_by_set.csv     median, P10, P90, min, max of the key quantities
  per_run_values.csv        manuscript-ledger ('L.') and claim ('C.') values
                            of every core-parts run (run_set recal = the rep0
                            runs, pubscale = the published-scales bracket)
  cnn_dependent_keys.json   ledger keys that move with the CNN inputs
  claims_summary.csv, claims_keys_summary.csv, cross_frequency.csv,
  band_vs_earth.csv         per-claim holding fractions and key statistics
                            over the recal and pubscale earths, paired
                            cross-frequency contrasts, between-earth spread
                            against the bootstrap band
  subclaim_checks.json      sub-claims tested from the stacked run CSVs
                            (overshoot location, grid-floor bounds, full-test
                            shift location, anchor worst observable, ...)
  anova_crossed.csv         two-way decomposition (earth x noise, 10 x 3)
  cnn_control_check.json, cnn_values.csv, cnn_ledger_values.csv
                            CNN control retrain against results/, CNN claim
                            values per retrained earth, CNN-dependent ledger
                            keys on the hybrid per-seed table
  per_claim_verdicts.csv    holding fractions per claim (rep0; iid; CNN),
                            the verdict from the rule below, and
                            verdict_recorded: the verdict assigned in the
                            claim-by-claim review of these results (November
                            2026), which also weighed how far the stated
                            number moves; this column (VERDICTS below) is
                            the committed record of those verdicts. 'agree'
                            compares the leading verdict word
  numbers.json              every number quoted in the proposed journal text
                            and the decomposition paragraph, with its
                            source, plus the CNN statistics of the verdict
                            table ('cnn_table')
  numbers_background.tex    one LaTeX macro per quoted number (macros.py),
                            rounded as quoted, for the journal text to input
  method_checks.json        (a) the pubkey:K runs of the checks set at f = K
                            against results/, (b) background-independent
                            columns of every run against results/, (c)
                            harness.py selfcheck (what install() patches)
  transfer_regenerated.json the transfer ledger values of the optional
                            transfer run against results/transfer_1d2d.csv
                            (only when runs/transfer/published exists)

Completeness: every run of the sets rep0, iid, pub, crossed, pubscale and
cnn (run_replicates.REQUIRED_SETS) must be finished before anything is
written; otherwise it stops. --allow-incomplete summarises what exists, but
only into an --out other than the committed summary/, and stamps
numbers.json "partial": true. --out may be outside the repository or inside
background_replicates/ (not runs/).

Verdict rule (applied the same way to every claim): holds = the stated
content holds on at least 95% of every set tested; holds_with_spread = at
least 80% of every set, or at least 95% with the published value outside the
replicate P10-P90; fragile = 50-80% in some set; does_not_hold = under 50%.
CNN claims use the retrained earths; sensitivity claims exist only in rep0.

Run from the repository root:
      .venv/bin/python -I -B scripts/preprint_background/summarize.py
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import cnn as CN  # noqa: E402
import harness as HZ  # noqa: E402
import ledger as LG  # noqa: E402
import macros as MC  # noqa: E402
import metrics as MT  # noqa: E402
import run_replicates as RR  # noqa: E402

RUNS = REPO / "background_replicates" / "runs"
OUT = REPO / "background_replicates" / "summary"
OUT_ALLOWED = REPO / "background_replicates"
PUB_LEDGER = REPO / "manuscript" / "numbers.json"
INF = float("inf")
FREQS = (15, 30, 45)
NRMS = (10, 20, 30, 40, 50, 60)


# =========================================================================== #
# 1. Realization table (one row per realization)
# =========================================================================== #


def realization_specs(runs: Path) -> list[tuple]:
    """(set, earth, rep, dir) in the table's row order."""
    s = [("pub", "pub", 0, runs / "rep0" / "published")]
    s += [("pub", "pub", r, runs / "pub" / f"pub_r{r}") for r in RR.PUB_NOISE_REPS]
    s += [("rep0", e, 0, runs / "rep0" / f"earth_{e}") for e in range(RR.N_EARTHS)]
    s += [("cross", e, r, runs / "crossed" / f"earth_{e}_r{r}")
          for e in RR.CROSSED_EARTHS for r in RR.CROSSED_REPS]
    s += [("iid", e, RR.IID_REP_OFFSET + e,
           runs / "iid" / f"earth_{e}_r{RR.IID_REP_OFFSET + e}") for e in RR.IID_EARTHS]
    return s


def realization_table(runs: Path, out: Path) -> pd.DataFrame:
    rows = []
    for set_name, earth, rep, d in realization_specs(runs):
        r = MT.realization_row(d, set_name, earth, rep)
        if r is not None:
            rows.append(r)
    pd.DataFrame(rows).to_csv(out / "realizations.csv", index=False)
    # the summaries below read the table back
    return pd.read_csv(out / "realizations.csv")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def clopper_pearson(k, n, a=0.05):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fgain"] = df.h_energy_f15_n60 - df.h_energy_f30_n60
    df["repgain"] = df.h_energy_f30_n60 - df.h_energy_f30_n30
    df["fgain50"] = df.h_energy_f15_n50 - df.h_energy_f30_n50
    df["m3045"] = df.h_matched_f30_n60 - df.h_matched_f45_n60
    df["rep45"] = df.h_energy_f45_n60 - df.h_energy_f45_n30
    return df


def set_frames(df: pd.DataFrame) -> dict:
    cross = pd.concat([df[(df.set == "rep0") & (df.earth.astype(str).isin(
        [str(i) for i in RR.CROSSED_EARTHS]))], df[df.set == "cross"]])
    return {"rep0": df[df.set == "rep0"], "iid": df[df.set == "iid"],
            "cross": cross, "pubx4": df[df.set == "pub"]}


QUANTITIES = [
    "h_energy_f30_n20", "h_energy_f30_n30", "h_energy_f30_n50", "h_energy_f30_n60",
    "h_energy_f15_n60", "h_energy_f45_n60", "h_energy_f15_n50", "h_matched_f30_n50",
    "h_matched_f30_n60", "h_matched_f45_n60", "h_matched_f15_n60",
    "h_mismatched_f30_n60", "h01_energy_f30_n60", "fgain", "fgain50", "repgain",
    "rep45", "m3045", "mdiff_f15_n60", "mdiff_f30_n60", "mdiff_f45_n60",
    "exceed_energy_f15", "exceed_energy_f30", "exceed_energy_f45", "exceed_energy",
    "exceed_energy_pos_hi", "exceed_energy_pos", "pd_agree_exceed", "mass_energy_n60",
    "mm_over_matched_min", "mm_over_energy_min", "dropback_60", "mm_gt_matched",
    "ach_f15_n60", "ach_f30_n60", "ach_f45_n60"]


def tests_and_quantities(df: pd.DataFrame, out: Path) -> None:
    sets = set_frames(df)
    rows = []
    for t in [c for c in df.columns if c.startswith("T.")]:
        for s, d in sets.items():
            x = d[t].dropna().astype(bool)
            k, n = int(x.sum()), len(x)
            lo, hi = wilson(k, n) if n else (np.nan, np.nan)
            cl, ch = clopper_pearson(k, n) if n else (np.nan, np.nan)
            rows.append(dict(test=t[2:], set=s, k=k, n=n, wilson_lo=lo, wilson_hi=hi,
                             cp_lo=cl, cp_hi=ch))
    pd.DataFrame(rows).to_csv(out / "tests_by_set.csv", index=False)
    rows = []
    for c in QUANTITIES:
        for s, d in sets.items():
            if c in d and d[c].notna().any():
                x = d[c].astype(float)
                rows.append(dict(quantity=c, set=s, n=int(x.notna().sum()),
                                 median=x.median(), p10=x.quantile(.1),
                                 p90=x.quantile(.9), min=x.min(), max=x.max()))
    pd.DataFrame(rows).to_csv(out / "quantities_by_set.csv", index=False)


# --------------------------------------------------------------------------- #
# Crossed decomposition (earths 0-9 x noise reps 0-2, energy detector)
# --------------------------------------------------------------------------- #

ANOVA_KEYS = ["h_energy_f15_n60", "h_energy_f30_n60", "h_energy_f45_n60",
              "h_energy_f15_n50", "h_energy_f30_n50", "h_energy_f30_n20", "fgain",
              "repgain", "h_matched_f30_n60", "h_matched_f45_n60", "h_matched_f15_n60",
              "mdiff_f30_n60", "mdiff_f15_n60", "mdiff_f45_n60", "exceed_energy_f30"]


def anova_crossed(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Two-way random-effects decomposition without replication."""
    from scipy.stats import f as fdist
    cross = set_frames(df)["cross"]
    rows = []
    for c in ANOVA_KEYS:
        Mx = cross.pivot_table(index="earth", columns="rep", values=c,
                               aggfunc="first").astype(float).to_numpy()
        if not np.all(np.isfinite(Mx)):
            rows.append(dict(key=c, note="censored"))
            continue
        a, b = Mx.shape
        gm = Mx.mean()
        ee = Mx.mean(1) - gm
        nn = Mx.mean(0) - gm
        res = Mx - gm - ee[:, None] - nn[None, :]
        mse = b * np.sum(ee ** 2) / (a - 1)
        msn = a * np.sum(nn ** 2) / (b - 1)
        msr = np.sum(res ** 2) / ((a - 1) * (b - 1))
        ve = max((mse - msr) / b, 0)
        vn = max((msn - msr) / a, 0)
        rows.append(dict(key=c, n_earths=a, n_noise=b, sd_earth=math.sqrt(ve),
                         sd_noise_main=math.sqrt(vn), sd_inter=math.sqrt(msr),
                         F_earth=mse / msr, df_earth=a - 1, df_resid=(a - 1) * (b - 1),
                         p_earth=float(1 - fdist.cdf(mse / msr, a - 1, (a - 1) * (b - 1)))))
    r = pd.DataFrame(rows)
    r.to_csv(out / "anova_crossed.csv", index=False)
    return r


# =========================================================================== #
# 2. Per-run ledger values and the per-claim tests over earths
# =========================================================================== #


def per_run_values(runs: Path, out: Path) -> tuple[pd.DataFrame, dict]:
    pub_dir = runs / "rep0" / "published"
    dep = LG.cnn_dependency(pub_dir)
    (out / "cnn_dependent_keys.json").write_text(json.dumps(dep, indent=1))
    print("CNN-dependent ledger keys:", len(dep["cnn_any"]),
          "; outside headline cells:", len(dep["cnn_outside_headline"]), flush=True)
    rows = []
    for run_set, root in (("recal", runs / "rep0"), ("pubscale", runs / "pubscale")):
        if not root.exists():
            continue
        for r in sorted(p for p in root.iterdir() if (p / "timing.json").exists()):
            rows.append(LG.run_values(run_set, r))
            if rows[-1]["n_ledger_errors"]:
                print(run_set, rows[-1]["mode"], "ledger errors",
                      rows[-1]["n_ledger_errors"], flush=True)
    pd.DataFrame(rows).to_csv(out / "per_run_values.csv", index=False)
    return pd.read_csv(out / "per_run_values.csv", low_memory=False), dep


def H(r, k):
    """threshold value, NaN (censored) -> +inf"""
    x = r.get(k, np.nan)
    try:
        x = float(x)
    except (TypeError, ValueError):
        return x
    return INF if math.isnan(x) else x


def L(r, k):
    return H(r, "L." + k)


def C(r, k):
    return H(r, "C." + k)


def mono_up(vals):
    return all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


def mono_down(vals):
    return all(b <= a + 1e-9 for a, b in zip(vals, vals[1:]))


def cens(r, var, n):
    return C(r, f"sens_{var}_n{n}_cens") >= 0.5 or C(r, f"sens_{var}_n{n}_h") == INF


def hh(r, det, f, n):
    return C(r, f"h_{det}_f{f}_n{n}")


# (id, [keys to summarise], test(row) -> bool | None, description of test)
CL = []


def claim(cid, keys, test=None, desc="", cnn_part=False):
    CL.append(dict(id=cid, keys=keys, test=test, desc=desc, cnn_part=cnn_part))


def voigt_ratio(r):
    return (L(r, "sens_baseline_60") + L(r, "d_voigt_60")) / L(r, "sens_baseline_60")


def mass_t(r):
    return (L(r, "mass_energy_60") > L(r, "mass_energy_10") and C(r, "mass_s_at_min_n10") == 0.1
            and C(r, "mass_s_at_min_n60") == 0.1 and C(r, "mass_h_at_min_n10") == 1.0)


def a06(r):
    t1 = all(mono_up([C(r, f"exc_e_f{f}_n{n}") for n in (40, 50, 60)]) and
             C(r, f"exc_e_f{f}_n60") > C(r, "exc_e_f15_n60") for f in (30, 45))
    return t1 and C(r, "mdiff_f15_n60") > 0


def r14(r):
    keeps15 = all(C(r, f"mbeat_f15_n{n}") > C(r, f"exc_e_f15_n{n}") for n in NRMS)
    loses = all(C(r, f"exc_e_f{f}_n60") > C(r, f"mbeat_f{f}_n60") and
                C(r, f"mbeat_f{f}_n10") >= C(r, f"exc_e_f{f}_n10") for f in (30, 45))
    return keeps15 and loses


def fgain(r):
    return L(r, "h_energy_60_f15") - L(r, "h_energy_60_f30")


def repg(r):
    return L(r, "h_energy_60") - L(r, "h_energy_30")


claim("A02", ["L.h_energy_10", "L.h_energy_60", "L.d_voigt_60", "L.sens_baseline_60", "X.voigt_ratio_60"],
      lambda r: L(r, "h_energy_10") == 1.0 and 1.5 <= voigt_ratio(r) <= 2.5,
      "h_energy_10 at 1-m floor AND Voigt/Reuss NRMS-60 threshold ratio in [1.5, 2.5]")
claim("A05", ["L.mass_energy_10", "L.mass_energy_60", "C.mass_s_at_min_n60"], mass_t,
      "mass rises 10->60%, both minima at S=0.1, NRMS-10 minimum at the h=1 grid corner")
claim("A06", ["L.exceed_energy_pos_hi", "L.exceed_energy_f15", "L.exceed_energy_f30", "L.exceed_energy_f45",
              "C.exc_e_f30_n60", "C.exc_e_f45_n60", "C.exc_e_f15_n60", "C.mdiff_f15_n60", "C.mdiff_f30_n60", "C.mdiff_f45_n60"],
      a06, "energy part: at 30 and 45 Hz exceedances non-decreasing over NRMS 40/50/60 and above the 15-Hz count at 60; mean matched-minus-energy AUC at 15 Hz, NRMS 60 > 0", cnn_part=True)
claim("A07", ["L.d_bg2_30", "L.d_soft_30", "C.sens_frame_consolidated_n30_cens"],
      lambda r: L(r, "d_bg2_30") > 0 and L(r, "d_soft_30") < 0 and cens(r, "frame_consolidated", 30) and cens(r, "frame_consolidated", 60),
      "d_bg2_30 > 0, d_soft_30 < 0, consolidated host censored at NRMS 30 and 60")
claim("A04", ["L.h_matched_50", "L.h_energy_50", "L.anchor_factor_max"],
      lambda r: L(r, "h_matched_50") < L(r, "h_energy_50"),
      "non-CNN part: matched filter is the low end and energy the high end at NRMS 50 (30 Hz)", cnn_part=True)
claim("M56", ["L.master_scale_min", "L.master_scale_max"],
      lambda r: r["C.ms_min_at"] == "45/10" and r["C.ms_max_at"] == "15/60",
      "extremes at (45 Hz, NRMS 10) and (15 Hz, NRMS 60)")
claim("M17", ["L.cal_worst"], lambda r: L(r, "cal_worst") <= 1.0, "calibration medians within 1.0 point")
claim("R05", ["L.prod_dev_hi_min", "L.prod_dev_max", "L.prod_dev_min", "L.prod_dev_f15_max"],
      lambda r: L(r, "prod_dev_f15_max") < 0 < L(r, "prod_dev_hi_min"),
      "15-Hz medians below nominal (NRMS>=20) and 30/45-Hz medians above nominal (NRMS>=40)")
claim("R38", ["L.prod_p10_at60", "L.prod_p90_at60"])
claim("R06", ["C.pd_energy_30_30_h2_s08"], lambda r: C(r, "pd_energy_30_30_h2_s08") >= 0.9,
      "energy P_D at (30 Hz, NRMS 30, h=2, S=0.8) >= 0.9")
claim("R07", [], lambda r: all(mono_up([hh(r, "energy", f, n) for n in NRMS]) for f in FREQS),
      "proxy: S=0.8 energy threshold non-decreasing with NRMS at all three frequencies (matched is non-monotone at 45 Hz even in the published run)", cnn_part=True)
claim("R76", ["L.matched_dropback_60", "L.matched_dropback_50"], lambda r: L(r, "matched_dropback_60") == 6,
      "all 6 matched curves at NRMS 60 drop back")
claim("R08", ["L.h_energy_10", "L.h_energy_60"],
      lambda r: L(r, "h_energy_10") == 1.0 and all(mono_up([hh(r, d, 30, n) for n in NRMS]) for d in ("energy", "matched", "mismatched")),
      "energy at floor at 10%, and 30-Hz energy/matched/generic thresholds non-decreasing in NRMS", cnn_part=True)
claim("R39", ["L.h_matched_60", "L.h_mismatched_60", "X.lo_matched_f30_n60"],
      lambda r: L(r, "h_matched_60") < L(r, "h_mismatched_60"),
      "non-CNN part: generic template above matched at NRMS 60", cnn_part=True)
claim("R09", ["L.mass_energy_10", "L.mass_energy_60"], mass_t, "as A05")
claim("R40", ["L.mass_min_at_smin"], lambda r: L(r, "mass_min_at_smin") >= 49, "mass minimum at S=0.1 in >= 49 of 54 (about 90%)")
claim("R41", ["L.mass_matched_60", "L.mass_energy_60"], lambda r: L(r, "mass_matched_60") < L(r, "mass_energy_60"),
      "non-CNN part: matched mass below energy mass at NRMS 60", cnn_part=True)
claim("R10", ["L.h_energy_60_f15", "L.h_energy_60_f30", "L.h_energy_60_f45"],
      lambda r: L(r, "h_energy_60_f15") > L(r, "h_energy_60_f30") > L(r, "h_energy_60_f45"),
      "15 > 30 > 45 Hz energy threshold at NRMS 60 (paired, same earth)")
claim("R11", ["L.h_energy_60_pfa01", "L.pfa01_delta_max"],
      lambda r: C(r, "pfa01_argmax_nrms") == 60 and L(r, "h_energy_60_pfa01") > L(r, "h_energy_60"),
      "largest P_FA-0.01 increase at NRMS 60")
claim("R12", ["L.band_typ_lo", "L.band_typ_hi", "L.band_mism50_lo", "L.band_matched60_lo", "L.band_matched60_hi"],
      lambda r: r["C.widest2"] == "mismatched@50;matched@60", "two widest non-censored bands are generic@50 then matched@60")
claim("R25", ["L.fulltest_max_shift"], lambda r: L(r, "fulltest_max_shift") <= 0.52, "max shift <= 0.52 m")
claim("TAB01", [f"L.h_{d}_{n}" for d in ("energy", "matched", "mismatched") for n in NRMS], None, "", cnn_part=True)
claim("F09-cap", ["L.mass_min_at_smin"], lambda r: L(r, "mass_min_at_smin") >= 49, "as R40")
claim("R14", [f"C.mbeat_f15_n{n}" for n in NRMS] + [f"C.mbeat_f45_n{n}" for n in NRMS] + ["C.mbeat_f30_n60", "C.exc_e_f30_n60", "C.e_gt_m_lo"],
      r14, "non-CNN: at 15 Hz matched wins more >0.02 cells than energy at every NRMS; at 30 and 45 Hz energy wins more at NRMS 60 (not at NRMS 10)", cnn_part=True)
claim("R45", ["L.exceed_energy", "L.exceed_energy_pos", "L.exceed_energy_pos_hi"],
      lambda r: L(r, "exceed_energy_pos_hi") / L(r, "exceed_energy_pos") >= 0.95, "energy part: >=95% of energy wins at NRMS>=40", cnn_part=True)
claim("R47", ["L.exceed_energy_f15", "L.exceed_energy_f30", "L.exceed_energy_f45", "L.pd_agree_exceed"],
      lambda r: L(r, "exceed_energy_f15") < L(r, "exceed_energy_f30") < L(r, "exceed_energy_f45")
      and L(r, "pd_agree_exceed") >= 0.9 * L(r, "exceed_energy"),
      "energy part: exceedances 15 < 30 < 45 Hz and P_D agrees in >= 90% of them", cnn_part=True)
claim("R15", ["C.argmax_matched", "C.argmax_energy", "L.static_frac_60_f15", "L.static_frac_60_f45"],
      lambda r: C(r, "argmax_f") == 45 and C(r, "argmax_nrms") == 60 and L(r, "static_frac_60_f45") > L(r, "static_frac_60_f15"),
      "largest energy-minus-matched gap at 45 Hz NRMS 60 (any h, S) and static fraction grows 15->45 Hz", cnn_part=True)
claim("R72", ["L.matched_plateau_pd_lo", "L.matched_plateau_pd_hi", "C.matched60_pd_h2_5_min", "C.matched60_pd_h2_5_max", "L.band_matched60_lo"],
      lambda r: 0.7 <= C(r, "matched60_pd_h2_5_min") and C(r, "matched60_pd_h2_5_max") < 0.9,
      "non-CNN: matched P_D at 30 Hz NRMS 60 S=0.8 stays in [0.7, 0.9) for h = 2-5 m", cnn_part=True)
claim("R78", ["L.h_matched_60_f45", "L.h_matched_60_f15"], None, "CNN comparison in CNN table", cnn_part=True)
claim("R16", ["L.mm_over_matched_lo", "L.mm_over_matched_hi", "L.mm_over_energy_lo", "L.mm_over_energy_hi"],
      lambda r: L(r, "mm_over_matched_lo") >= 2 and L(r, "mm_over_energy_lo") >= 2, "generic >= 2x matched and >= 2x energy at every NRMS (30 Hz)")
claim("R49", ["L.mm_gt_matched"], lambda r: L(r, "mm_gt_matched") <= 29, "generic beats matched AUC in <= 5% of 576 cells")
claim("R19", ["C.sens_frame_consolidated_n30_cens", "C.sens_frame_consolidated_n60_cens"],
      lambda r: cens(r, "frame_consolidated", 30) and cens(r, "frame_consolidated", 60), "consolidated censored at 30 and 60")
claim("R53", ["L.cons_auc_h2_30", "L.cons_auc_h2_60"],
      lambda r: abs(L(r, "cons_auc_h2_30") - 0.5) <= 2 * L(r, "auc_se_chance") and abs(L(r, "cons_auc_h2_60") - 0.5) <= 2 * L(r, "auc_se_chance"),
      "consolidated AUC at h=2 within 2 SE (0.10) of 0.5 at both NRMS")
claim("R54", ["L.sens_baseline_30", "L.sens_baseline_60", "L.d_soft_30", "L.d_soft_60"],
      lambda r: L(r, "d_soft_30") < 0 and L(r, "d_soft_60") < 0, "soft frame lowers threshold at both NRMS")
claim("R27", ["L.d_generic_30", "L.d_bg2_30", "L.d_matched_30", "L.d_bg05_30"],
      lambda r: L(r, "d_generic_30") > L(r, "d_bg2_30") > 0 and L(r, "d_matched_30") < 0 and L(r, "d_bg05_30") < 0,
      "NRMS-30 ranking: generic > bg x2 > 0 > matched, bg x0.5")
claim("R58", ["L.d_voigt_30", "L.d_hill_30", "L.d_brie_30", "L.d_phase_max30", "L.d_spec_max30", "L.sens_band_width_30"],
      lambda r: L(r, "d_voigt_30") > L(r, "d_hill_30") > L(r, "d_brie_30") and abs(L(r, "d_brie_30")) <= 0.1
      and max(L(r, "d_phase_max30"), L(r, "d_spec_max30")) < L(r, "sens_band_width_30"),
      "Voigt > Hill > Brie~0 and phase/spectrum shifts below the 30% band width")
claim("R28", ["L.d_generic_60", "L.d_voigt_60", "C.sens_background_double_n60_cens"],
      lambda r: L(r, "d_generic_60") > L(r, "d_voigt_60") > 0 and cens(r, "background_double", 60),
      "NRMS 60: generic > Voigt > 0 and bg x2 censored")
claim("R60", ["L.d_matched_60", "L.d_bg05_60", "L.d_subgrid_max60"],
      lambda r: L(r, "d_matched_60") > 0 and L(r, "d_bg05_60") < 0 and L(r, "d_subgrid_max60") < abs(L(r, "d_bg05_60")),
      "matched swap raises at 60, bg x0.5 lowers, sub-grid variants smaller than bg x0.5")
claim("R20", ["L.fact_pen_utsira", "L.fact_pen_soft"], lambda r: L(r, "fact_pen_utsira") > L(r, "fact_pen_soft"),
      "Voigt penalty larger in Utsira frame than soft frame")
claim("R21", ["L.anchor_factor_max", "L.anchor_n"], lambda r: L(r, "anchor_factor_max") <= 1.41,
      "factor <= 1.41 (energy+matched range only on earths)", cnn_part=True)
claim("R24", ["L.h_matched_50", "L.h_energy_50"], lambda r: L(r, "h_matched_50") < L(r, "h_energy_50"), "as A04", cnn_part=True)
claim("D15", ["L.h_matched_50", "L.h_energy_50"], lambda r: L(r, "h_matched_50") < L(r, "h_energy_50"), "as A04", cnn_part=True)
claim("D13", ["L.d_voigt_60"], lambda r: L(r, "d_voigt_60") > 0, "Voigt adds at NRMS 60")
claim("D02", ["L.h_energy_60", "L.h_energy_30"], None, "needs CNN; see CNN table", cnn_part=True)
claim("D16", ["L.h_energy_60_f45", "L.h_energy_30_f45", "L.h_matched_60_f45"], None, "needs CNN; see CNN table", cnn_part=True)
claim("D05", ["L.h_energy_60_f30", "L.h_energy_60_f15", "X.f_gain", "X.rep_gain30"],
      lambda r: fgain(r) > repg(r), "non-CNN part: frequency gain (15 vs 30 Hz) > repeatability gain (60 vs 30%) at 30 Hz", cnn_part=True)
claim("C03", ["L.h_energy_60_f15", "L.h_energy_60", "L.h_energy_30", "L.h_energy_60_pfa01"],
      lambda r: fgain(r) > repg(r) and L(r, "h_energy_60_pfa01") > L(r, "h_energy_60"),
      "frequency gain > repeatability gain and P_FA 0.01 raises threshold")
claim("D-L49", [], lambda r: all(mono_up([hh(r, "energy", f, n) for n in NRMS]) for f in FREQS)
      and all(mono_down([hh(r, "energy", f, n) for f in FREQS]) for n in NRMS),
      "energy threshold non-decreasing in NRMS at each f and non-increasing in f at each NRMS")
claim("D18", ["L.d_matched_60", "L.d_matched_30"], lambda r: L(r, "d_matched_60") > 0 > L(r, "d_matched_30"), "matched reversal 30 vs 60")
claim("D19", ["L.d_bg2_30", "L.master_scale_max"],
      lambda r: L(r, "d_bg2_30") > 0 and cens(r, "background_double", 60) and cens(r, "frame_consolidated", 30) and cens(r, "frame_consolidated", 60),
      "bg x2 raises at 30 and censors at 60; consolidated censored at both")
claim("D-L106", ["L.d_brie_30", "L.d_hill_30", "L.d_voigt_30", "L.d_voigt_60", "C.sens_law_hill_n60_d", "C.sens_law_brie_n60_d"],
      lambda r: abs(L(r, "d_brie_30")) <= 0.1 and abs(C(r, "sens_law_brie_n60_d")) <= 0.1 and L(r, "d_hill_30") > 0
      and L(r, "d_voigt_30") > 0 and C(r, "sens_law_hill_n60_d") > 0 and L(r, "d_voigt_60") > 0,
      "Reuss ~ Brie lowest at both NRMS")
claim("D-L109", ["L.d_bg2_30", "L.d_bg05_30", "L.d_bg05_60"],
      lambda r: L(r, "d_bg2_30") >= 1.0 and L(r, "d_bg05_60") <= -1.0, "bg x2 >= +1 m at 30%, bg x0.5 <= -1 m at 60%")
claim("M-L405", ["L.d_bg2_30", "L.d_bg05_30", "L.d_bg05_60"],
      lambda r: L(r, "d_bg2_30") >= 1.0 and L(r, "d_bg05_60") <= -1.0, "as D-L109")
claim("C01", ["L.h_energy_60"], lambda r: L(r, "h_energy_10") == 1.0 and L(r, "h_energy_60") > 3.0, "floor at 10% and >3 m at 60%")
claim("C04", ["L.mm_over_matched_lo"], lambda r: r14(r) and all(hh(r, "mismatched", 30, n) >= max(hh(r, "matched", 30, n), hh(r, "energy", 30, n)) for n in NRMS),
      "non-CNN: R14 test and generic threshold the highest of the classical detectors at every NRMS (30 Hz)", cnn_part=True)
claim("C-L26", ["L.d_bg2_30", "L.d_soft_30"],
      lambda r: L(r, "d_bg2_30") > 0 and L(r, "d_soft_30") < 0 and cens(r, "frame_consolidated", 30), "as A07")
claim("C02", ["L.anchor_factor_max"], lambda r: L(r, "anchor_factor_max") <= 1.41, "as R21", cnn_part=True)


def xval(r, k):
    if k == "X.voigt_ratio_60":
        return voigt_ratio(r)
    if k == "X.f_gain":
        return fgain(r)
    if k == "X.rep_gain30":
        return repg(r)
    if k == "X.lo_matched_f30_n60":
        return C(r, "lo_matched_f30_n60")
    return H(r, k)


def stats(x):
    x = np.array([v for v in x], float)
    fin = x[np.isfinite(x)]
    if len(fin) == 0:
        return dict(n=len(x), n_censored=int(np.sum(~np.isfinite(x))))
    return dict(n=len(x), n_censored=int(np.sum(~np.isfinite(x))),
                median=float(np.median(x)), p10=float(np.percentile(x, 10)),
                p90=float(np.percentile(x, 90)), min=float(np.min(x)), max=float(np.max(x)))


def earth_rows(df, set_name):
    return df[(df.run_set == set_name) & df["mode"].str.startswith("earth:")]


def pub_row(df):
    return df[(df.run_set == "recal") & (df["mode"] == "published")].iloc[0]


def summarize_claims(df, set_name, cnndep, pub_ledger):
    sub = earth_rows(df, set_name)
    pub = pub_row(df)
    out_c, out_k = [], []
    for c in CL:
        rows = [r for _, r in sub.iterrows()]
        if c["test"] is not None:
            res = [bool(c["test"](r)) for r in rows]
            hf = float(np.mean(res))
            pub_ok = bool(c["test"](pub))
        else:
            hf, pub_ok = np.nan, None
        out_c.append(dict(id=c["id"], run_set=set_name, n_earths=len(rows), test=c["desc"],
                          holds_fraction=hf, holds_on_published=pub_ok, cnn_part=c["cnn_part"]))
        for k in c["keys"]:
            st = stats([xval(r, k) for r in rows])
            pv = xval(pub, k)
            kk = k[2:] if k.startswith("L.") else k
            out_k.append(dict(id=c["id"], run_set=set_name, key=k, published_rerun=pv,
                              published_ledger=pub_ledger.get(kk, {}).get("value") if k.startswith("L.") else None,
                              cnn_dependent=(kk in cnndep) if k.startswith("L.") else False, **st))
    return pd.DataFrame(out_c), pd.DataFrame(out_k)


def cross_frequency(df, set_name):
    sub = earth_rows(df, set_name)
    pub = pub_row(df)
    rows = []
    qty = {f"h_energy_n{n}": (lambda r, f, n=n: hh(r, "energy", f, n)) for n in NRMS}
    qty.update({f"h_matched_n{n}": (lambda r, f, n=n: hh(r, "matched", f, n)) for n in (50, 60)})
    qty.update({"exc_e_n60": lambda r, f: C(r, f"exc_e_f{f}_n60"),
                "mdiff_n60": lambda r, f: C(r, f"mdiff_f{f}_n60"),
                "h01_energy_n60": lambda r, f: C(r, f"h01_energy_f{f}_n60"),
                "master_scale_n60": lambda r, f: C(r, f"ms_f{f}_n60"),
                "achieved_nrms_n60": lambda r, f: C(r, f"achieved_f{f}_n60")})
    for q, fn in qty.items():
        M = np.array([[fn(r, f) for f in FREQS] for _, r in sub.iterrows()], float)
        P = np.array([fn(pub, f) for f in FREQS], float)
        Mf = np.where(np.isfinite(M), M, np.nan)
        # two-way decomposition on finite rows
        ok = np.all(np.isfinite(M), axis=1)
        Z = M[ok]
        if len(Z) > 2:
            gm = Z.mean()
            fe = Z.mean(0) - gm
            ee = Z.mean(1) - gm
            resid = Z - gm - fe[None, :] - ee[:, None]
            var_f, var_e, var_r = float(np.mean(fe ** 2)), float(np.var(ee, ddof=1)), float(np.var(resid, ddof=1))
        else:
            var_f = var_e = var_r = np.nan
        for (i, fa), (j, fb) in (((0, 15), (1, 30)), ((1, 30), (2, 45)), ((0, 15), (2, 45))):
            d = M[:, i] - M[:, j]
            dfin = d[np.isfinite(d)]
            # unpaired: earth a at fa with a different earth b at fb (one draw per frequency)
            un = np.array([M[a, i] - M[b, j] for a in range(len(M)) for b in range(len(M)) if a != b])
            unf = un[np.isfinite(un)]
            rows.append(dict(run_set=set_name, quantity=q, pair=f"{fa}-{fb}",
                             published_diff=float(P[i] - P[j]),
                             paired_median=float(np.median(dfin)) if len(dfin) else np.nan,
                             paired_p10=float(np.percentile(dfin, 10)) if len(dfin) else np.nan,
                             paired_p90=float(np.percentile(dfin, 90)) if len(dfin) else np.nan,
                             paired_sd=float(np.std(dfin, ddof=1)) if len(dfin) > 1 else np.nan,
                             paired_frac_pos=float(np.mean(d > 0)),
                             paired_frac_ge_published=float(np.mean(d >= P[i] - P[j] - 1e-9)),
                             unpaired_sd=float(np.std(unf, ddof=1)) if len(unf) > 1 else np.nan,
                             unpaired_frac_pos=float(np.mean(un > 0)),
                             sd_fa=float(np.nanstd(Mf[:, i], ddof=1)), sd_fb=float(np.nanstd(Mf[:, j], ddof=1)),
                             median_fa=float(np.nanmedian(Mf[:, i])), median_fb=float(np.nanmedian(Mf[:, j])),
                             pub_fa=float(P[i]), pub_fb=float(P[j]),
                             n_censored=int(np.sum(~np.isfinite(d))),
                             var_freq_effect=var_f, var_earth_effect=var_e, var_interaction=var_r))
    return pd.DataFrame(rows)


def band_vs_earth(df, set_name):
    """Between-earth spread of each threshold vs the within-draw bootstrap band."""
    sub = earth_rows(df, set_name)
    pub = pub_row(df)
    rows = []
    for det in ("energy", "matched", "mismatched"):
        for f in FREQS:
            for n in NRMS:
                x = np.array([hh(r, det, f, n) for _, r in sub.iterrows()], float)
                fin = x[np.isfinite(x)]
                bw = (sub[f"C.hi_{det}_f{f}_n{n}"] - sub[f"C.lo_{det}_f{f}_n{n}"]).to_numpy(float)
                pbw = float(pub[f"C.hi_{det}_f{f}_n{n}"] - pub[f"C.lo_{det}_f{f}_n{n}"])
                ew = float(np.percentile(fin, 90) - np.percentile(fin, 10)) if len(fin) > 2 else np.nan
                rows.append(dict(run_set=set_name, detector=det, f_dom_hz=f, nrms=n,
                                 published=float(hh(pub, det, f, n)), pub_boot_lo=float(pub[f"C.lo_{det}_f{f}_n{n}"]),
                                 pub_boot_hi=float(pub[f"C.hi_{det}_f{f}_n{n}"]),
                                 earth_median=float(np.median(fin)) if len(fin) else np.nan,
                                 earth_p10=float(np.percentile(fin, 10)) if len(fin) else np.nan,
                                 earth_p90=float(np.percentile(fin, 90)) if len(fin) else np.nan,
                                 earth_min=float(fin.min()) if len(fin) else np.nan,
                                 earth_max=float(fin.max()) if len(fin) else np.nan,
                                 n_censored=int(np.sum(~np.isfinite(x))),
                                 earth_p10_p90_width=ew, pub_boot_width=pbw,
                                 median_boot_width=float(np.nanmedian(bw)),
                                 ratio_earth_to_boot=ew / float(np.nanmedian(bw)) if np.nanmedian(bw) > 0 else np.nan,
                                 pub_rank_pct=float(np.mean(x < hh(pub, det, f, n)) * 100)))
    return pd.DataFrame(rows)


def claims_outputs(pv: pd.DataFrame, dep: dict, out: Path) -> dict:
    pub_ledger = json.loads(PUB_LEDGER.read_text())
    cnndep = set(dep["cnn_any"])
    sets = [s for s in ("recal", "pubscale") if (pv.run_set == s).any()]
    bs = pd.concat([band_vs_earth(pv, s) for s in sets])
    bs.to_csv(out / "band_vs_earth.csv", index=False)
    cs, ks, xs = [], [], []
    for s in sets:
        c, k = summarize_claims(pv, s, cnndep, pub_ledger)
        cs.append(c)
        ks.append(k)
        xs.append(cross_frequency(pv, s))
    cs, ks, xs = pd.concat(cs), pd.concat(ks), pd.concat(xs)
    cs.to_csv(out / "claims_summary.csv", index=False)
    ks.to_csv(out / "claims_keys_summary.csv", index=False)
    xs.to_csv(out / "cross_frequency.csv", index=False)
    return {"claims": cs, "keys": ks, "cross": xs, "band": bs}


# --------------------------------------------------------------------------- #
# Sub-claims tested from the stacked run CSVs
# --------------------------------------------------------------------------- #


def stacked(root: Path, name: str) -> pd.DataFrame:
    frames = []
    for r in sorted(p for p in root.iterdir() if (p / "timing.json").exists()):
        if (r / name).exists():
            df = pd.read_csv(r / name)
            df.insert(0, "mode", json.loads((r / "meta.json").read_text())["mode"])
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    return df[df["mode"].str.startswith("earth")]


def subclaim_checks(root: Path) -> dict:
    """R37, F12/R06, R57, R61, R25 and R07 sub-claims over one pool of earths."""
    res = REPO / "results"
    o = {}
    # R37: farthest production-NRMS deviation at NRMS >= 40 among 30/45 Hz
    a = stacked(root, "achieved_nrms_production.csv")
    a = a.assign(dev=a.achieved_median - a.nominal_nrms_percent)
    hi = a[(a.f_dom_hz > 15) & (a.nominal_nrms_percent >= 40)]
    arg = hi.loc[hi.groupby("mode").dev.idxmax()]
    o["R37_argmax_cell_counts"] = {f"{f:g}/{n:g}": int(k) for (f, n), k in
                                   arg.groupby(["f_dom_hz", "nominal_nrms_percent"]).size().items()}
    s60 = a[a.nominal_nrms_percent == 60].pivot(index="mode", columns="f_dom_hz", values="dev")
    o["R37_dev60_30_gt_45"] = {"k": int((s60[30.0] > s60[45.0]).sum()), "n": len(s60)}
    # F12/R06: NRMS 30, 30 Hz, S = 0.8; overlap at h = 1 m and the 2-m energy cell
    g = stacked(root, "detection_grid.csv")
    c = g[(g.f_dom_hz == 30) & (g.nrms_target == 30) & (np.isclose(g.s_co2, 0.8))]
    p = c.pivot_table(index=["mode", "thickness_m"], columns="detector", values="auc").reset_index()
    h1 = p[p.thickness_m == 1.0]
    o["F12_h1_auc_energy_lt_matched"] = {"k": int((h1.energy < h1.matched).sum()), "n": len(h1)}
    pd2 = c[(c.thickness_m == 2.0) & (c.detector == "energy")]["pd_pfa0.05"]
    o["R06_h2_energy_pd"] = {"median": float(pd2.median()), "min": float(pd2.min()),
                             "max": float(pd2.max()), "k_ge_0.9": int((pd2 >= 0.9).sum()),
                             "n": len(pd2)}
    # R57: matched and halved background at NRMS 30 reach the 1-m grid floor
    s = stacked(root, "sensitivity_oat.csv")
    floor = {}
    for v in ("detector_matched", "background_half"):
        x = s[(s.variant == v) & (s.nrms_target == 30)].set_index("mode").min_thickness_m
        floor[v] = x
        o[f"R57_{v}_at_floor"] = {"k": int(np.isclose(x, 1.0).sum()), "n": len(x),
                                  "median_h": float(x.median())}
    both = np.isclose(floor["detector_matched"], 1.0) & np.isclose(
        floor["background_half"].reindex(floor["detector_matched"].index), 1.0)
    o["R57_both_at_floor"] = {"k": int(both.sum()), "n": int(len(both))}
    # R61 / RC11: which observable sets the anchor's worst factor
    f = stacked(root, "field_anchor_comparison.csv")

    def score(r):
        lo, hi_, v = r.published_lo, r.published_hi, r.predicted
        if lo <= v <= hi_ and lo != hi_:
            return 1.0
        ref = lo if abs(v - lo) <= abs(v - hi_) else hi_
        return max(v / ref, ref / v)
    f = f.assign(score=f.apply(score, axis=1))
    worst = f.loc[f.groupby("mode").score.idxmax()]
    o["R61_worst_observable_counts"] = {k: int(v) for k, v in worst.observable.value_counts().items()}
    # R25: location of the largest full-test shift, and inside the bootstrap band
    ft = stacked(root, "classical_fulltest_summary.csv")
    ft = ft.assign(ad=ft.delta_m.abs())
    w = ft.loc[ft.groupby("mode").ad.idxmax()]
    o["R25_max_shift_location_counts"] = {f"{d}/{n:g}": int(k) for (d, n), k in
                                          w.groupby(["detector", "nrms_target"]).size().items()}
    md = stacked(root, "min_detectable.csv")
    md = md[(md.f_dom_hz == 30) & (md.p_fa == 0.05) & (md.s_co2_for_thickness_curve == 0.8)][
        ["mode", "detector", "nrms_target", "min_thickness_p10", "min_thickness_p90"]]
    m = ft.merge(md, on=["mode", "detector", "nrms_target"])
    inside = ((m.min_h_all150_m >= m.min_thickness_p10 - 1e-9)
              & (m.min_h_all150_m <= m.min_thickness_p90 + 1e-9))
    per = inside.groupby(m["mode"]).all()
    o["R25_all_inside_band"] = {"k": int(per.sum()), "n": len(per),
                                "cells_outside": int((~inside).sum()), "cells": len(m)}
    # R07: energy first-crossing thickness spread across S >= 0.2, 30 Hz
    gg = g[(g.detector == "energy") & (g.f_dom_hz == 30)]

    def hmin(dfc):
        ok = dfc.sort_values("thickness_m")
        ok = ok[ok["pd_pfa0.05"] >= 0.9]
        return ok.thickness_m.min() if len(ok) else np.nan
    fr = gg.groupby(["mode", "nrms_target", "s_co2"]).apply(hmin, include_groups=False).rename("h").reset_index()
    sp_ = fr[fr.s_co2 >= 0.2].groupby(["mode", "nrms_target"]).h.agg(lambda v: v.max() - v.min()).reset_index()
    o["R07_s_spread_by_nrms"] = {str(int(k)): {"median": float(v.median()), "max": float(v.max())}
                                 for k, v in sp_.groupby("nrms_target").h}
    pub = pd.read_csv(res / "achieved_nrms_production.csv")
    pub = pub.assign(dev=pub.achieved_median - pub.nominal_nrms_percent)
    ph = pub[(pub.f_dom_hz > 15) & (pub.nominal_nrms_percent >= 40)]
    r = ph.loc[ph.dev.idxmax()]
    o["R37_published_argmax"] = f"{r.f_dom_hz:g}/{r.nominal_nrms_percent:g}"
    return o


# =========================================================================== #
# 3. CNN
# =========================================================================== #


def cnn_outputs(runs: Path, dep: dict, out: Path) -> pd.DataFrame | None:
    cdir = runs / "cnn"
    if not (cdir / "published" / "timing.json").exists():
        print("CNN: no published control run; CNN outputs skipped", flush=True)
        return None
    check = CN.control_check(cdir / "published")
    (out / "cnn_control_check.json").write_text(json.dumps(check, indent=1))
    print("CNN control", check, flush=True)
    tags = [("published", "published")] + [(f"earth_{e}", f"earth_{e}") for e in RR.CNN_EARTHS]
    rows, lrows = [], []
    for tag, recal in tags:
        if not (cdir / tag / "timing.json").exists():
            continue
        rows.append(CN.values_one(tag, cdir / tag, runs / "rep0" / recal))
        lrows.append(CN.ledger_values_one(tag, cdir / tag, runs / "rep0" / recal, dep))
    df = pd.DataFrame(rows)
    df.to_csv(out / "cnn_values.csv", index=False)
    pd.DataFrame(lrows).to_csv(out / "cnn_ledger_values.csv", index=False)
    return pd.read_csv(out / "cnn_values.csv")


# =========================================================================== #
# 4. Per-claim verdicts
# =========================================================================== #

# (id, claim, tests, published-value check, verdict recorded in the claim-by-claim
# review of these results, November 2026; this list is the committed record)
# test specs: ("T", name) realization-table test on rep0 and iid; ("CL", id)
# claims_summary test on the rep0 (recal) earths; ("CNN", column) on the
# retrained earths; ("SC", key) subclaim check on rep0; ("IID", name) a
# realization-table expression on iid only.
# value check: (published, set, column) -> downgrade 'holds' to
# 'holds_with_spread' when the published value is outside the set's P10-P90.
VERDICTS = [
    ("A02", "30 Hz energy floor at NRMS 10 to 4.5 m at 60; Voigt roughly doubles", [("CL", "A02")], None, "holds_with_spread"),
    ("TAB01", "Table 1, 30 Hz", [], None, "holds_with_spread"),
    ("A05/R09", "mass 25 to 253 kg/m2, both at the lowest saturation", [("T", "A05_minima_S01")], None, "fragile"),
    ("A06", "30/45 Hz energy and CNN increasingly beat matched; 15 Hz matched keeps advantage", [("T", "A06_energy"), ("CNN", "C04_cnn_majority")], None, "holds"),
    ("A07/C-L26", "reflectivity and stiffness move the 30-Hz threshold; consolidated host suppresses", [("CL", "A07")], None, "holds"),
    ("A04/R24/D15", "NRMS 50, 30 Hz thresholds span 1.8-3.0 m, CNN interior", [("T", "A04_matched_lt_energy_50"), ("CNN", "A04_interior")], (3.0, "iid", "h_energy_f30_n50"), "holds_with_spread"),
    ("M19/M-L380/D-L132", "disclosures: one draw per frequency; bands omit the background", [], None, "holds (accurate, now quantifiable)"),
    ("M56", "master scale 0.75-7.125", [("CL", "M56")], None, "holds_with_spread"),
    ("M17", "calibration within 1.0 point", [("CL", "M17")], None, "holds"),
    ("M-L405/D-L109", "background level is first order", [("CL", "M-L405")], None, "holds"),
    ("R05", "15-Hz medians below nominal, 30/45 Hz above", [("T", "R05_signs")], None, "does_not_hold (pattern); inference holds"),
    ("R37", "overshoot farthest at 60% and 30 Hz", [("T", "R37_at_30_60")], None, "does_not_hold"),
    ("R38", "single-realization P10-P90 39-120%", [], None, "holds"),
    ("R06", "marginal 2-m cell just clears 0.9", [("T", "R06_pd_ge_09")], None, "holds_with_spread (text already calls it fragile)"),
    ("R07/F12-cap", "frontier thickens with NRMS", [("CL", "R07")], None, "holds"),
    ("R76", "all 6 matched curves drop back at NRMS 60", [("T", "R76_all6")], None, "does_not_hold (count); drop-back itself holds"),
    ("R08", "thresholds rise with NRMS for every detector", [("T", "R08_mono30")], None, "fragile"),
    ("R39", "NRMS 60: matched 6.0, CNN 3.1, generic 15.0", [("CL", "R39"), ("CNN", "R39_cnn_lt_matched30")], None, "holds_with_spread"),
    ("R40/F09-cap", "mass minimum at S=0.1 in 51 of 54", [("T", "R40_ge49")], None, "holds"),
    ("R41", "NRMS 60 mass: matched < CNN < energy", [("T", "R41_matched_lt_energy"), ("CNN", "R41")], None, "fragile"),
    ("R10", "energy threshold 10.0 > 4.5 > 2.7 m at 15/30/45 Hz, NRMS 60", [("T", "R10_order")], (2.6923076923076925, "rep0", "h_energy_f45_n60"), "holds (ordering); values with spread"),
    ("R11", "P_FA 0.01 raises most at NRMS 60", [("T", "R11_argmax60")], None, "fragile (location); raise holds"),
    ("R12", "widest bands generic@50 then matched@60", [("CL", "R12")], None, "does_not_hold (order); half-widths hold"),
    ("R13", "CNN seed SD <= 0.14 m at 30 Hz", [("CNN", "R13_sd30_le_014")], None, "fragile (3-seed SD has 2 df; not a background effect)"),
    ("R25", "full-test shift <= 0.52 m, always inside band", [("CL", "R25"), ("SC", "R25_all_inside_band")], None, "does_not_hold"),
    ("R14", "matched loses AUC advantage at 30 and 45 Hz, keeps it at 15 Hz", [("T", "R14_nonCNN")], None, "holds_with_spread (30-Hz part is a near tie)"),
    ("R45", "226 energy wins; 366 of 372 at NRMS >= 40", [("T", "R45_share95")], None, "holds_with_spread"),
    ("R47/R77", "exceedances 2/90/134 by frequency", [("T", "R47_order")], None, "holds_with_spread"),
    ("R15/R80", "largest gap at 45 Hz/NRMS 60", [("T", "R15_argmax_45_60")], None, "holds_with_spread"),
    ("R72", "ordering at 30 Hz/60 not resolved; matched plateau 2-5 m", [("CL", "R72"), ("CNN", "R72_cnn_lowest")], None, "holds_with_spread"),
    ("R78", "45 Hz CNN < matched; 15 Hz matched < CNN", [("CNN", "R78_45"), ("CNN", "R78_15")], None, "holds_with_spread (margins larger than published)"),
    ("R16", "generic 2-8x matched, 2-5x energy", [("T", "R16_ratio2")], None, "does_not_hold (ratios); 'weakest' holds"),
    ("R49", "generic beats matched AUC in 12 of 576", [("T", "R49_le29")], None, "holds_with_spread"),
    ("R17/R51/R81/R18", "1D-2D transfer", [], None, "not_tested"),
    ("R19/SC10/D19", "consolidated host censored", [("CL", "R19")], None, "holds"),
    ("R53", "consolidated AUC within ~2 SE of chance", [("CL", "R53")], None, "fragile (borderline at 30%)"),
    ("R54", "soft frame -0.21 / -1.75", [("CL", "R54")], None, "holds"),
    ("R27", "NRMS 30 ranking generic > bg x2 > 0 > matched, bg x0.5", [("CL", "R27")], None, "holds"),
    ("R57", "matched and halved-background shifts are bounds (grid floor)", [("SC", "R57_both_at_floor")], None, "does_not_hold"),
    ("R58/R59", "Voigt > Hill > Brie; phase/spectrum shifts below band", [("CL", "R58")], None, "fragile (band comparison); mixing order holds"),
    ("R28", "NRMS 60: generic +10.5, Voigt +4.8, bg x2 censors", [("CL", "R28")], None, "fragile"),
    ("R60/R79/D18", "matched swap raises at 60; bg x0.5 lowers", [("CL", "D18")], None, "fragile"),
    ("R20", "Voigt penalty Utsira > soft", [("CL", "R20")], None, "holds_with_spread"),
    ("R21/C02/RC11/R61", "within a factor of 1.41 on 11 observables", [("CL", "R21")], None, "holds_with_spread"),
    ("D13", "Voigt adds +4.8 m at NRMS 60", [("CL", "D13")], None, "holds_with_spread"),
    ("D02", "30 Hz: repeatability gain > best detector change", [("CNN", "D02")], None, "holds"),
    ("D16", "45 Hz: repeatability gain no longer exceeds detector change", [("CNN", "D16")], None, "holds_with_spread (small margin)"),
    ("D05", "15 vs 30 Hz moves 4.5 to 10.0 m, more than either", [("T", "D05_fgain_gt_repgain"), ("CNN", "D05")], None, "holds_with_spread"),
    ("C03", "halving frequency moved threshold more than halving NRMS; P_FA 0.01 raised it", [("T", "C03_full")], None, "holds_with_spread"),
    ("D-L49", "undetected rim widens with NRMS and lower frequency", [("T", "D-L49_mono")], None, "holds_with_spread"),
    ("D-L80", "field transition at or below the single-trace range at NRMS 50", [("SC", "DL80_span_upper_ge_2")], None, "holds"),
    ("D-L106", "Reuss and Brie lowest", [("CL", "D-L106")], None, "holds"),
    ("C01", "30 Hz floor to 4.5 m at NRMS 60", [("CL", "C01"), ("IID", "C01")], None, "holds"),
    ("C04", "matched lost advantage at higher f, kept at 15 Hz; CNN often best; generic weakest", [("T", "R14_nonCNN"), ("CNN", "C04_cnn_majority"), ("T", "R16_weakest30")], None, "holds_with_spread"),
    ("SC02", "every seed ran 30 epochs", [], None, "not_tested (mostly)"),
    ("framing/figures", "I-L71, M-L177, M-L421, D07, D-L150, C-L6, S04, S05, SC06-SC09, F07, F10", [], None, "not_tested"),
]


def verdict_rule(fracs: list[float], value_outside: bool) -> str:
    if not fracs:
        return "n/a"
    m = min(fracs)
    if m >= 0.95:
        return "holds_with_spread" if value_outside else "holds"
    if m >= 0.80:
        return "holds_with_spread"
    if m >= 0.50:
        return "fragile"
    return "does_not_hold"


def verdicts(real: pd.DataFrame, claims: pd.DataFrame, cnnv: pd.DataFrame | None,
             sc_rep0: dict, pv: pd.DataFrame, out: Path) -> pd.DataFrame:
    rep0, iid = real[real.set == "rep0"], real[real.set == "iid"]
    cs = claims[claims.run_set == "recal"].set_index("id")
    cnn_e = cnnv[cnnv.tag != "published"] if cnnv is not None else None
    if cnn_e is not None:
        cnn_e = cnn_e.assign(R13_sd30_le_014=np.maximum(cnn_e.sd_30_60, cnn_e.sd_30_50) <= 0.14)
    earths = earth_rows(pv, "recal")
    sc = dict(sc_rep0)
    upper = np.maximum(earths["L.h_matched_50"].astype(float).fillna(INF),
                       earths["L.h_energy_50"].astype(float).fillna(INF))
    sc["DL80_span_upper_ge_2"] = {"k": int((upper >= 2.0).sum()), "n": len(upper)}
    iid_tests = {"C01": (iid.h_energy_f30_n10 == 1.0) & (iid.h_energy_f30_n60 > 3.0)}
    rows = []
    for cid, text, specs, vcheck, recorded in VERDICTS:
        parts, fracs = [], []

        def add(label, k, n):
            parts.append(f"{label} {k}/{n}")
            fracs.append(k / n)
        for kind, name in specs:
            if kind == "T":
                for lab, d in (("rep0", rep0), ("iid", iid)):
                    x = d["T." + name].dropna().astype(bool)
                    if len(x):
                        add(f"{lab} {name}", int(x.sum()), len(x))
            elif kind == "CL":
                n = int(cs.loc[name, "n_earths"])
                add(f"rep0 {name}", int(round(cs.loc[name, "holds_fraction"] * n)), n)
            elif kind == "CNN" and cnn_e is not None and len(cnn_e):
                add(f"cnn {name}", int(cnn_e[name].astype(bool).sum()), len(cnn_e))
            elif kind == "SC":
                add(f"rep0 {name}", sc[name]["k"], sc[name]["n"])
            elif kind == "IID":
                x = iid_tests[name]
                add(f"iid {name}", int(x.sum()), len(x))
        outside = False
        if vcheck is not None:
            pubv, s, col = vcheck
            x = (rep0 if s == "rep0" else iid)[col].astype(float)
            outside = not (x.quantile(.1) <= pubv <= x.quantile(.9))
        rule = verdict_rule(fracs, outside) if specs else ("numeric" if cid in ("TAB01", "R38") else "not_tested")
        rows.append(dict(id=cid, claim=text, holds="; ".join(parts),
                         min_fraction=min(fracs) if fracs else np.nan,
                         published_outside_p10_p90=outside if vcheck else None,
                         verdict_rule=rule, verdict_recorded=recorded,
                         agree=(rule == recorded.split()[0]) if rule not in ("numeric", "not_tested", "n/a") else None))
    r = pd.DataFrame(rows)
    r.to_csv(out / "per_claim_verdicts.csv", index=False)
    return r


# =========================================================================== #
# 5. Numbers quoted in the proposed journal text
# =========================================================================== #


def qstats(x) -> dict:
    x = pd.Series(np.asarray(x, float))
    return {"median": float(x.median()), "p10": float(x.quantile(.1)),
            "p90": float(x.quantile(.9)), "min": float(x.min()), "max": float(x.max()),
            "n": int(len(x)), "n_censored": int((~np.isfinite(x)).sum())}


def pvstats(earths: pd.DataFrame, key: str) -> dict:
    """Ledger-value statistics as in claims_keys_summary.csv (censored -> +inf)."""
    return stats([H(r, key) for _, r in earths.iterrows()])


def count(mask) -> dict:
    # untested realizations (NaN) are left out of n, not counted as passes
    m = pd.Series(mask).dropna().astype(bool)
    return {"k": int(m.sum()), "n": int(len(m))}


def pct_at_or_below(x, v) -> float:
    return float(np.mean(np.asarray(x, float) <= v + 1e-9) * 100)


def numbers(real, pv, parts, anova, cnnv, sc_rep0, out: Path, partial: bool = False) -> dict:
    d = add_derived(real)
    pub = d[(d.set == "pub") & (d.rep == 0)].iloc[0]
    pubx4 = d[d.set == "pub"]
    rep0, iid = d[d.set == "rep0"], d[d.set == "iid"]
    both = pd.concat([rep0, iid])
    earths = earth_rows(pv, "recal")
    band = parts["band"]
    band = band[(band.run_set == "recal") & (band.detector == "energy")]
    an = anova.set_index("key")
    cnn_e = cnnv[cnnv.tag != "published"] if cnnv is not None else None
    mono = (lambda xs: all(b >= a - 1e-9 for a, b in zip(xs, xs[1:])))
    N = {}

    def clean(v):
        # censored thresholds are +inf; JSON has no infinity, so write "inf"
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (float, np.floating)):
            return float(v) if math.isfinite(v) else ("inf" if v > 0 else "-inf" if v < 0 else None)
        if isinstance(v, np.integer):
            return int(v)
        return v

    def put(key, value, source):
        N[key] = {"value": clean(value), "source": source}

    RT = "realizations.csv"
    PV = "per_run_values.csv (rep0 earths)"
    put("n_rep0", int(len(rep0)), RT)
    put("n_iid", int(len(iid)), RT)
    put("n_all", int(len(both)), RT)
    put("n_cnn_earths", int(len(cnn_e)) if cnn_e is not None else 0, "cnn_values.csv")
    put("n_cnn_ensembles", 4, "cnn.py HEADLINE_CELLS")
    # (b) headline thresholds
    put("gate_published_m", float(pub.h_energy_f30_n20), RT + " pub rep 0, energy 30 Hz NRMS 20")
    put("gate_rep0_m", qstats(rep0.h_energy_f30_n20), RT)
    put("gate_iid_m", qstats(iid.h_energy_f30_n20), RT)
    put("h_energy_f30_n60_rep0_m", qstats(rep0.h_energy_f30_n60), RT)
    put("h_energy_f30_n60_iid_m", qstats(iid.h_energy_f30_n60), RT)
    # M-L380: between-earth P10-P90 width over the median bootstrap width (energy)
    put("band_ratio_energy_by_f", {str(int(f)): {"min": float(g.ratio_earth_to_boot.min()),
                                                 "max": float(g.ratio_earth_to_boot.max())}
                                   for f, g in band.groupby("f_dom_hz")},
        "band_vs_earth.csv (recal, energy, NRMS 10-60)")
    # D-L132
    put("orderings_all_realizations", {
        "threshold_15_30_45_nrms60": count(both["T.R10_order"]),
        "exceedances_rise_with_f": count(both["T.R47_order"]),
        "matched_keeps_auc_15hz_nrms60": count(both.mdiff_f15_n60 > 0),
        "matched_loses_auc_45hz_nrms60": count(both.mdiff_f45_n60 < 0)}, RT + " rep0 + iid")
    put("f_drop_published_m", float(pub.fgain), RT + " energy NRMS 60, 15 minus 30 Hz")
    put("f_drop_iid_m", qstats(iid.fgain), RT)
    put("f_drop_rep0_m", qstats(rep0.fgain), RT)
    put("f_drop50_published_m", float(pub.fgain50), RT + " energy NRMS 50, 15 minus 30 Hz")
    put("f_drop50_published_pct_iid", pct_at_or_below(iid.fgain50, pub.fgain50),
        RT + " percentage of iid realizations at or below the published value")
    for f in FREQS:
        k = f"h_energy_f{f}_n60"
        if k in an.index and "sd_earth" in an.columns and not pd.isna(an.loc[k, "sd_earth"]):
            put(f"anova_{k}", {c: float(an.loc[k, c]) for c in
                               ("sd_earth", "sd_noise_main", "sd_inter", "F_earth", "p_earth",
                                "df_earth", "df_resid")}, "anova_crossed.csv (10 earths x 3 noise draws)")
    put("mdiff_f30_n60_positive", count(both.mdiff_f30_n60 > 0), RT + " rep0 + iid")
    # R05/R37
    put("R05_sign_pattern_rep0", count(rep0["T.R05_signs"]), RT)
    put("R05_sign_pattern_iid", count(iid["T.R05_signs"]), RT)
    put("R37_overshoot_at_45_60", {"rep0": count(rep0.prod_dev_max_at == "45/60"),
                                   "iid": count(iid.prod_dev_max_at == "45/60")}, RT)
    put("R37_overshoot_at_30_60", {"rep0": count(rep0["T.R37_at_30_60"]),
                                   "iid": count(iid["T.R37_at_30_60"])}, RT)
    put("R05_15_below_30_at_nominal60", count(both["T.R05_15_below_30_at60"]), RT + " rep0 + iid")
    # R76
    put("R76_dropback60", {**qstats(both.dropback_60), "at_least_one": count(both.dropback_60 >= 1)},
        RT + " rep0 + iid")
    # R08
    put("R08_monotone_30hz_rep0", {det: count([mono([r[f"h_{det}_f30_n{n}"] for n in NRMS])
                                               for _, r in rep0.iterrows()])
                                   for det in ("energy", "matched", "mismatched")}, RT)
    # R13
    if cnn_e is not None and len(cnn_e):
        sd30 = np.maximum(cnn_e.sd_30_60, cnn_e.sd_30_50)
        put("R13_max_seed_sd_30hz_m", {"min": float(sd30.min()), "max": float(sd30.max()),
                                       "k_le_0.14": int((sd30 <= 0.14).sum()), "n": len(sd30)},
            "cnn_values.csv, max of the NRMS 50 and 60 ensembles per earth")
    # R25
    put("R25_fulltest_max_shift_m", pvstats(earths, "L.fulltest_max_shift"), PV)
    put("R25_max_shift_location", sc_rep0["R25_max_shift_location_counts"], "subclaim_checks.json (rep0)")
    ib = sc_rep0["R25_all_inside_band"]
    put("R25_some_shift_outside_band", {"k": ib["n"] - ib["k"], "n": ib["n"]}, "subclaim_checks.json (rep0)")
    # R16
    hg = np.array([[r[f"h_mismatched_f30_n{n}"] for n in NRMS] for _, r in both.iterrows()])
    hm = np.array([[r[f"h_matched_f30_n{n}"] for n in NRMS] for _, r in both.iterrows()])
    he = np.array([[r[f"h_energy_f30_n{n}"] for n in NRMS] for _, r in both.iterrows()])
    rm = hg[np.isfinite(hg) & (hm > 1.0)] / hm[np.isfinite(hg) & (hm > 1.0)]
    re_ = hg[np.isfinite(hg) & (he > 1.0)] / he[np.isfinite(hg) & (he > 1.0)]
    put("R16_generic_highest_every_nrms", count(both["T.R16_weakest30"]), RT + " rep0 + iid")
    put("R16_ratio_over_matched", {"min": float(rm.min()), "max": float(rm.max())},
        RT + " rep0 + iid, 30 Hz, every NRMS (generic finite, denominator above the 1-m floor)")
    put("R16_ratio_over_energy", {"min": float(re_.min()), "max": float(re_.max())},
        RT + " rep0 + iid, 30 Hz, every NRMS (generic finite, denominator above the 1-m floor)")
    # R57
    put("R57_background_half_at_floor", sc_rep0["R57_background_half_at_floor"], "subclaim_checks.json (rep0)")
    put("R57_both_at_floor", sc_rep0["R57_both_at_floor"], "subclaim_checks.json (rep0)")
    put("R57_d_bg05_30_m", pvstats(earths, "L.d_bg05_30"), PV)
    # A04, A05
    put("A04_h_matched_50_m", {"rep0": qstats(rep0.h_matched_f30_n50), "iid": qstats(iid.h_matched_f30_n50)}, RT)
    put("A04_h_energy_50_m", {"rep0": qstats(rep0.h_energy_f30_n50), "iid": qstats(iid.h_energy_f30_n50)}, RT)
    put("A04_h_energy_50_published_pct_iid", pct_at_or_below(iid.h_energy_f30_n50, pub.h_energy_f30_n50),
        RT + " percentage of iid realizations at or below the published 3.0 m")
    if cnn_e is not None and len(cnn_e):
        put("A04_cnn_30_50_m", qstats(cnn_e.cnn_30_50), "cnn_values.csv")
        put("A04_span_with_cnn_m", {"lo": qstats(cnn_e.A04_lo), "hi": qstats(cnn_e.A04_hi)}, "cnn_values.csv")
    put("A05_minima_at_lowest_s", {"rep0": count(rep0["T.A05_minima_S01"]), "iid": count(iid["T.A05_minima_S01"])}, RT)
    # R10
    put("R10_order", count(both["T.R10_order"]), RT + " rep0 + iid")
    put("R10_iid_medians_m", {str(f): float(iid[f"h_energy_f{f}_n60"].median()) for f in FREQS}, RT)
    put("R10_h15_range_all_m", {"min": float(both.h_energy_f15_n60.min()), "max": float(both.h_energy_f15_n60.max())},
        RT + " rep0 + iid")
    # R11
    put("R11_raise_at_60", count(both.h01_energy_f30_n60 > both.h_energy_f30_n60), RT + " rep0 + iid")
    put("R11_largest_at_60", count(both["T.R11_argmax60"]), RT + " rep0 + iid")
    # R39
    put("R39_matched_30_60_iid_m", qstats(iid.h_matched_f30_n60), RT)
    put("R39_generic_30_60_iid_m", qstats(iid.h_mismatched_f30_n60), RT)
    # R41
    if cnn_e is not None and len(cnn_e):
        put("R41_three_way_order_cnn", {**count(cnn_e.R41), "ties": int(cnn_e.R41_tie.sum())},
            "cnn_values.csv")
    put("R41_matched_below_energy", count(both["T.R41_matched_lt_energy"]), RT + " rep0 + iid")
    # R14
    put("R14_45hz_lost", count(both["T.R14_45lost"]), RT + " rep0 + iid")
    put("R14_15hz_kept", count(both["T.R14_keeps15"]), RT + " rep0 + iid")
    put("R14_30hz_lost_by_count", count(both["T.R14_30lost"]), RT + " rep0 + iid")
    # R47
    put("R47_iid_exceedance_medians", {str(f): float(iid[f"exceed_energy_f{f}"].median()) for f in FREQS}, RT)
    put("R47_order", count(both["T.R47_order"]), RT + " rep0 + iid")
    # R78
    if cnn_e is not None and len(cnn_e):
        put("R78_cnn_lower_45", count(cnn_e.R78_45), "cnn_values.csv")
        put("R78_matched_lower_15", count(cnn_e.R78_15), "cnn_values.csv")
        put("R78_tie_15", int((cnn_e.cnn_15_60 == cnn_e.m15).sum()), "cnn_values.csv")
        put("R78_margin_45_m", qstats(cnn_e.m45 - cnn_e.cnn_45_60), "cnn_values.csv")
    # R28/R60
    put("R28_d_generic_60_m", pvstats(earths, "L.d_generic_60"), PV)
    put("R28_d_voigt_60_m", pvstats(earths, "L.d_voigt_60"), PV)
    cs = parts["claims"]
    d18 = cs[(cs.run_set == "recal") & (cs.id == "D18")].iloc[0]
    put("R60_matched_reversal", {"k": int(round(d18.holds_fraction * d18.n_earths)), "n": int(d18.n_earths)},
        "claims_summary.csv D18 (recal)")
    # D05, D16, R21
    put("D05_fgain_gt_repgain", count(both["T.D05_fgain_gt_repgain"]), RT + " rep0 + iid")
    if cnn_e is not None and len(cnn_e):
        put("D05_cnn", count(cnn_e.D05), "cnn_values.csv")
        put("D16_cnn", count(cnn_e.D16), "cnn_values.csv")
        put("D16_margin_m", qstats(cnn_e.D16_margin), "cnn_values.csv")
        put("D02_cnn", count(cnn_e.D02), "cnn_values.csv")
    put("R21_anchor_factor_max", pvstats(earths, "L.anchor_factor_max"), PV)
    put("R61_worst_observable", sc_rep0["R61_worst_observable_counts"], "subclaim_checks.json (rep0)")
    # decomposition paragraph: the published backgrounds under four noise draws
    put("pub_x4_h_energy_f45_n60_m", qstats(pubx4.h_energy_f45_n60), RT + " set pub")
    put("pub_x4_h_energy_f15_n60_m", qstats(pubx4.h_energy_f15_n60), RT + " set pub")
    put("iid_h_energy_f45_n60_m", qstats(iid.h_energy_f45_n60), RT)
    # verdict rule: CNN claims rest on 10 earths; 10/10 has this interval
    n_cnn = int(len(cnn_e)) if cnn_e is not None else 0
    if n_cnn:
        lo, hi = clopper_pearson(n_cnn, n_cnn)
        put("verdict_rule_cp_all_cnn_earths", {"k": n_cnn, "n": n_cnn, "lo": lo, "hi": hi},
            "Clopper-Pearson 95% interval for k = n = number of CNN earths")
        # CNN statistics of the verdict table, over the retrained earths
        put("cnn_table", {
            "A06_exc_cnn_60": qstats(cnn_e.exc_cnn_60),
            "R39_cnn_30_60_m": qstats(cnn_e.cnn_30_60),
            "R78_cnn_45_60_m": qstats(cnn_e.cnn_45_60),
            "R78_matched_45_60_m": qstats(cnn_e.m45),
            "R78_margin_15_m": qstats(cnn_e.cnn_15_60 - cnn_e.m15),
            "D02_cnn_gain_30_m": qstats(cnn_e.det30),
            "D02_rep_gain_30_m": qstats(cnn_e.rep30),
            "D16_cnn_gain_45_m": qstats(cnn_e.det45),
            "D16_rep_gain_45_m": qstats(cnn_e.rep45),
            "D16_margin_m": qstats(cnn_e.D16_margin)},
            "cnn_values.csv (retrained earths; median, P10, P90, min, max)")
    complete = {"rep0": len(rep0) == RR.N_EARTHS, "iid": len(iid) == len(RR.IID_EARTHS),
                "pub": len(pubx4) == 1 + len(RR.PUB_NOISE_REPS),
                "cross": int((d.set == "cross").sum()) == len(RR.CROSSED_EARTHS) * len(RR.CROSSED_REPS),
                "pubscale": int((pv.run_set == "pubscale").sum()) == RR.N_EARTHS,
                "cnn": cnn_e is not None and len(cnn_e) == len(RR.CNN_EARTHS)}
    doc = {"_about": "Background-draw replication of the preprint: every number quoted in the "
                     "proposed journal text and the decomposition paragraph, written by "
                     "scripts/preprint_background/summarize.py. Stats dicts are median, P10, P90 "
                     "(linear interpolation), min, max over realizations; counts are k of n.",
           "complete": complete, "numbers": N}
    if partial:
        doc = {"partial": True, **doc}
    (out / "numbers.json").write_text(json.dumps(doc, indent=1) + "\n")
    return doc


# =========================================================================== #
# 6. Method checks and the optional transfer run
# =========================================================================== #

# columns that do not depend on the background or noise draw
INVARIANT_COLS = {
    "detection_grid.csv": ["detector", "f_dom_hz", "nrms_target", "thickness_m", "s_co2",
                           "mass_kg_m2", "n_signal_test", "n_null"],
    "min_detectable.csv": ["detector", "f_dom_hz", "nrms_target", "p_fa",
                           "s_co2_for_thickness_curve", "n_boot"],
    "noise_calibration_phase6.csv": ["f_dom_hz", "target_nrms_percent"],
    "sensitivity_oat.csv": ["variant", "axis", "detector", "mixing_law", "rock_case",
                            "background_rel", "nrms_target"],
    "sensitivity_factorial.csv": None, "classical_fulltest_summary.csv": None,
    "achieved_nrms_production.csv": None,
}
PUBKEY_FILES = ("detection_grid.csv", "min_detectable.csv",
                "noise_calibration_phase6.csv", "achieved_nrms_production.csv")
SELFCHECK_MODES = (("published", 0), ("earth:0", 0), ("pubkey:30", 0), ("earth:20", 120))


def _same_col(x: pd.Series, y: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
        return bool(np.array_equal(x.to_numpy(float), y.to_numpy(float), equal_nan=True))
    return x.astype(str).tolist() == y.astype(str).tolist()


def _ref(name: str) -> pd.DataFrame:
    y = pd.read_csv(REPO / "results" / name)
    return y[y.detector != "cnn"].reset_index(drop=True) if "detector" in y and name == "min_detectable.csv" else y


def method_checks(runs: Path, out: Path) -> dict:
    rep = {}
    # (a) pubkey:K at f = K equals the published chain
    pk = {}
    for name in sorted(p.name for p in (runs / "checks").glob("*pubkey_*")
                       if (p / "timing.json").exists()) if (runs / "checks").exists() else []:
        d = runs / "checks" / name
        k = float(name.rsplit("_", 1)[1])
        r = {}
        for f in PUBKEY_FILES:
            a, b = pd.read_csv(d / f), _ref(f)
            if f == "min_detectable.csv":
                a = a[a.detector != "cnn"]
            a = a[a.f_dom_hz == k].reset_index(drop=True)
            b = b[b.f_dom_hz == k].reset_index(drop=True)
            # earth and pubkey modes drop the CNN rows and their seed columns
            b = b[[c for c in b.columns if c in a.columns]]
            if len(a) != len(b) or list(a.columns) != list(b.columns):
                r[f] = {"ok": False, "rows": [len(a), len(b)]}
                continue
            if not all(_same_col(a[c], b[c]) for c in a.columns
                       if not pd.api.types.is_numeric_dtype(a[c])):
                r[f] = {"ok": False, "note": "label columns differ"}
                continue
            num = a.select_dtypes("number").columns
            u, v = a[num].to_numpy(float), b[num].to_numpy(float)
            nan_mm = int((np.isnan(u) != np.isnan(v)).sum())
            m = ~(np.isnan(u) | np.isnan(v))
            dmax = float(np.max(np.abs(u[m] - v[m]), initial=0.0))
            r[f] = {"rows": len(a), "max_abs_diff": dmax, "nan_mismatch": nan_mm,
                    "ok": dmax == 0.0 and nan_mm == 0}
        pk[name] = r
    rep["pubkey_at_own_frequency"] = pk or "checks set not run"
    rep["pubkey_ok"] = bool(pk) and all(x["ok"] for r in pk.values() for x in r.values())
    # (b) background-independent columns of every finished run
    bad, n = [], 0
    refs = {f: _ref(f) for f in INVARIANT_COLS}
    for d in sorted(p.parent for p in runs.glob("*/*/timing.json")):
        if d.parent.name in ("cnn", "transfer"):
            continue
        n += 1
        for f, cols in INVARIANT_COLS.items():
            if not (d / f).exists():
                continue
            x, y = pd.read_csv(d / f), refs[f]
            if f == "min_detectable.csv":
                x = x[x.detector != "cnn"].reset_index(drop=True)
            if len(x) != len(y):
                bad.append([str(d.relative_to(runs)), f, "rows"])
                continue
            use = cols or [c for c in x.columns if x[c].dtype == object
                           or c in ("nrms_target", "target_nrms_percent", "f_dom_hz")]
            bad += [[str(d.relative_to(runs)), f, c] for c in use
                    if c not in x or c not in y or not _same_col(x[c], y[c])]
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("scales_mode") == "published":
            x = pd.read_csv(d / "noise_calibration_phase6.csv")
            if not _same_col(x.master_scale, refs["noise_calibration_phase6.csv"].master_scale):
                bad.append([str(d.relative_to(runs)), "noise_calibration_phase6.csv",
                            "master_scale (published scales)"])
    rep["invariants"] = {"runs_checked": n, "violations": bad, "ok": not bad}
    # (c) what the harness patches, in fresh processes
    sc = []
    for mode, nrep in SELFCHECK_MODES:
        p = subprocess.run([sys.executable, "-I", "-B", str(HERE / "harness.py"), "selfcheck",
                            "--mode", mode, "--noise-rep", str(nrep)], cwd=str(REPO),
                           capture_output=True, text=True)
        sc.append(json.loads(p.stdout) if p.returncode == 0 else
                  {"mode": mode, "noise_rep": nrep, "ok": False, "error": p.stderr[-500:]})
    rep["selfcheck"] = sc
    rep["ok"] = bool(rep["invariants"]["ok"] and all(x["ok"] for x in sc)
                     and (rep["pubkey_ok"] or not pk))
    (out / "method_checks.json").write_text(json.dumps(rep, indent=1) + "\n")
    print("method checks:", "ok" if rep["ok"] else "FAIL",
          f"(pubkey runs {len(pk)}, invariant runs {n}, selfcheck modes {len(sc)})", flush=True)
    return rep


def transfer_values(tr: pd.DataFrame) -> dict:
    """The transfer ledger keys of scripts/build_numbers.py on one table."""
    from scipy.stats import spearmanr
    worst = tr[(tr.thickness_m == 1.0) & (tr.nrms_target == 60.0)].iloc[0]
    x1 = tr[tr.thickness_m > tr.thickness_m.min()]
    c1, c2 = tr.pd_pfa005_1d >= 0.9, tr.pd_pfa005_2d_trace >= 0.9
    dis = tr[c1 != c2]
    return {"tr_cells": int(len(tr)),
            "tr_mean_dauc": float((tr.auc_2d_trace - tr.auc_1d).mean()),
            "tr_spearman": float(spearmanr(tr.auc_1d, tr.auc_2d_trace).statistic),
            "tr_worst_1d": float(worst.auc_1d), "tr_worst_2d": float(worst.auc_2d_trace),
            "tr_dauc_excl1m": float((x1.auc_2d_trace - x1.auc_1d).mean()),
            "tr_call_disagree": int(len(dis)),
            "tr_disagree_cells": [{"thickness_m": float(r.thickness_m),
                                   "nrms_target": float(r.nrms_target),
                                   "detected_in": "2D" if r.pd_pfa005_2d_trace >= 0.9 else "1D"}
                                  for _, r in dis.iterrows()]}


def transfer_regenerated(runs: Path, out: Path) -> dict | None:
    d = runs / "transfer" / "published"
    if not (d / "timing.json").exists():
        return None
    new = transfer_values(pd.read_csv(d / "transfer_1d2d.csv"))
    old = transfer_values(pd.read_csv(REPO / "results" / "transfer_1d2d.csv"))
    rep = {"_about": "results/transfer_1d2d.csv against the published-mode transfer part "
                     "re-run with the current code (runs/transfer/published); same "
                     "definitions as scripts/build_numbers.py",
           "regenerated": new, "results_csv": old,
           "identical": (d / "transfer_1d2d.csv").read_bytes()
           == (REPO / "results" / "transfer_1d2d.csv").read_bytes()}
    (out / "transfer_regenerated.json").write_text(json.dumps(rep, indent=1) + "\n")
    print("transfer regenerated:", {k: new[k] for k in ("tr_mean_dauc", "tr_spearman",
                                                       "tr_worst_2d", "tr_call_disagree")}, flush=True)
    return rep


def incomplete_runs(runs: Path) -> list[str]:
    """Required runs (REQUIRED_SETS) not finished under the run root."""
    miss = []
    for j in RR.build_jobs(list(RR.REQUIRED_SETS)):
        d = runs / j["out"].relative_to(RR.RUNS)
        if not (d / "timing.json").exists():
            miss.append(f"{j['set']}/{j['name']}")
    return miss


# =========================================================================== #


def main() -> None:
    import warnings
    # censored thresholds are +inf; differences of two censored values warn
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default=str(RUNS), help="run root (default background_replicates/runs)")
    ap.add_argument("--out", default=str(OUT),
                    help="summary directory (default background_replicates/summary; "
                         "outside the repository or inside background_replicates/)")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="summarise unfinished sets anyway (not into the committed summary/; "
                         "numbers.json is stamped partial)")
    a = ap.parse_args()
    runs = Path(a.runs).resolve()
    out = HZ.check_write(Path(a.out), OUT_ALLOWED)
    if HZ._same(out, RUNS) or any(HZ._same(p, RUNS) for p in out.parents):
        raise SystemExit(f"refusing to write summaries into the run root: {out}")
    default_out = HZ._same(out, OUT)
    missing = incomplete_runs(runs)
    if missing and not a.allow_incomplete:
        raise SystemExit(f"{len(missing)} required runs unfinished (e.g. {', '.join(missing[:5])}); "
                         "finish them with run_replicates.py or pass --allow-incomplete "
                         "with a scratch --out")
    if missing and default_out:
        raise SystemExit("--allow-incomplete would overwrite the committed summary/ "
                         "with partial results; pass a scratch --out")
    if missing:
        print(f"PARTIAL: {len(missing)} required runs unfinished; outputs stamped partial",
              flush=True)
    out.mkdir(parents=True, exist_ok=True)

    real = realization_table(runs, out)
    print("realizations:", real.groupby("set").size().to_dict(), flush=True)
    tests_and_quantities(add_derived(real), out)
    anova = anova_crossed(add_derived(real), out)
    pv, dep = per_run_values(runs, out)
    parts = claims_outputs(pv, dep, out)
    sc = {"recal": subclaim_checks(runs / "rep0")}
    if (runs / "pubscale").exists():
        sc["pubscale"] = subclaim_checks(runs / "pubscale")
    (out / "subclaim_checks.json").write_text(json.dumps(sc, indent=1))
    cnnv = cnn_outputs(runs, dep, out)
    v = verdicts(real, parts["claims"], cnnv, sc["recal"], pv, out)
    print("verdicts: rule agrees with the recorded verdict on",
          int(v.agree.fillna(False).astype(bool).sum()), "of", int(v.agree.notna().sum()), flush=True)
    doc = numbers(real, pv, parts, anova, cnnv, sc["recal"], out, partial=bool(missing))
    print("complete:", doc["complete"], flush=True)
    if not missing:
        n = MC.write_tex(doc["numbers"], out / "numbers_background.tex")
        print(f"numbers_background.tex: {n} macros", flush=True)
    method_checks(runs, out)
    transfer_regenerated(runs, out)

if __name__ == "__main__":
    main()
