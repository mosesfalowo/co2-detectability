"""Per-realization claim metrics for the background-draw replication.

One realization is one harness run directory (a background earth plus a
noise stream). metrics() reads its min_detectable.csv, detection_grid.csv
and, when present, achieved_nrms_production.csv, and returns one flat
dict: thresholds per detector, frequency and NRMS (censored -> +inf),
matched-minus-energy AUC exceedance counts, mass and drop-back counts,
achieved-NRMS deviations. tests() turns that dict into the per-claim
pass/fail flags (prefixed 'T.' in the table). Definitions follow
scripts/build_numbers.py. The CNN is not involved (cnn.py covers it).

Inputs: a run directory written by harness.py.
Outputs: none on disk; realization_row() is called by summarize.py, which
writes background_replicates/summary/realizations.csv (one row per
realization).

Run:  imported by summarize.py; for one directory,
      .venv/bin/python -I -B scripts/preprint_background/metrics.py RUN_DIR
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

INF = float("inf")
FREQS = (15.0, 30.0, 45.0)
NRMS = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
M = 0.02  # AUC margin for an exceedance


def metrics(d: Path) -> dict:
    d = Path(d)
    v = {}
    md = pd.read_csv(d / "min_detectable.csv")
    md = md[md.detector != "cnn"]
    dg = pd.read_csv(d / "detection_grid.csv")

    def h(det, f, n, pfa=0.05):
        r = md[(md.detector == det) & (md.f_dom_hz == f) & (md.nrms_target == n)
               & (md.p_fa == pfa)].iloc[0]
        x = r.min_thickness_m
        return INF if pd.isna(x) else float(x)

    def mass(det, f, n):
        r = md[(md.detector == det) & (md.f_dom_hz == f) & (md.nrms_target == n)
               & (md.p_fa == 0.05)].iloc[0]
        x = r.min_mass_kg_m2
        return INF if pd.isna(x) else float(x)

    for det in ("energy", "matched", "mismatched"):
        for f in FREQS:
            for n in NRMS:
                v[f"h_{det}_f{f:g}_n{n:g}"] = h(det, f, n)
    for n in NRMS:
        v[f"h01_energy_f30_n{n:g}"] = h("energy", 30.0, n, 0.01)

    au = dg.pivot_table(index=["f_dom_hz", "nrms_target", "thickness_m", "s_co2"],
                        columns="detector", values="auc")
    dme = au.matched - au.energy
    for f in FREQS:
        for n in NRMS:
            x = dme.xs((f, n), level=("f_dom_hz", "nrms_target"))
            v[f"exc_e_f{f:g}_n{n:g}"] = int((x < -M).sum())
            v[f"mbeat_f{f:g}_n{n:g}"] = int((x > M).sum())
            v[f"mdiff_f{f:g}_n{n:g}"] = float(x.mean())
    exc = (au.energy - au.matched > M)
    byf = exc.groupby(level="f_dom_hz").sum()
    for f in FREQS:
        v[f"exceed_energy_f{f:g}"] = int(byf.loc[f])
    v["exceed_energy"] = int(exc.sum())
    epos = au.energy - au.matched > 0
    v["exceed_energy_pos"] = int(epos.sum())
    v["exceed_energy_pos_hi"] = int(epos[epos.index.get_level_values("nrms_target") >= 40].sum())
    pdp = dg.pivot_table(index=["f_dom_hz", "nrms_target", "thickness_m", "s_co2"],
                         columns="detector", values="pd_pfa0.05")
    pe = pdp[exc]
    v["pd_agree_exceed"] = int((pe.energy >= pe.matched).sum())
    idx = (au.energy - au.matched).idxmax()
    v.update(argmax_f=idx[0], argmax_nrms=idx[1],
             argmax_matched=float(au.loc[idx, "matched"]),
             argmax_energy=float(au.loc[idx, "energy"]))
    # generic template beats matched at 30 Hz
    a30 = au.xs(30.0, level="f_dom_hz")
    v["mm_gt_matched"] = int((a30.mismatched > a30.matched).sum())
    # threshold ratios at 30 Hz
    rmm = [h("mismatched", 30.0, n) / h("matched", 30.0, n) for n in NRMS]
    rme = [h("mismatched", 30.0, n) / h("energy", 30.0, n) for n in NRMS]
    v["mm_over_matched_min"] = min(rmm)
    v["mm_over_energy_min"] = min(rme)
    # matched drop-back after first crossing, 30 Hz
    mf = dg[(dg.detector == "matched") & (dg.f_dom_hz == 30.0)]
    for nr in (50.0, 60.0):
        k = 0
        for _, g in mf[mf.nrms_target == nr].groupby("s_co2"):
            p = g.sort_values("thickness_m")["pd_pfa0.05"].to_numpy()
            ok = np.flatnonzero(p >= 0.9)
            k += int(len(ok) > 0 and (p[ok[0]:] < 0.9).any())
        v[f"dropback_{nr:g}"] = k
    # mass minimum at S = 0.1
    nsm = 0
    for (_, _, _), g in dg.groupby(["detector", "f_dom_hz", "nrms_target"]):
        okc = g[g["pd_pfa0.05"] >= 0.9]
        if len(okc) == 0:
            continue
        mn = okc.mass_kg_m2.min()
        nsm += int((okc[np.isclose(okc.mass_kg_m2, mn)].s_co2 == dg.s_co2.min()).any())
    v["mass_min_at_smin"] = nsm
    for n in (10.0, 60.0):
        g = dg[(dg.detector == "energy") & (dg.f_dom_hz == 30.0) & (dg.nrms_target == n)
               & (dg["pd_pfa0.05"] >= 0.9)]
        v[f"mass_s_at_min_n{n:g}"] = float(g.loc[g.mass_kg_m2.idxmin(), "s_co2"])
        v[f"mass_energy_n{n:g}"] = mass("energy", 30.0, n)
    v["mass_matched_n60"] = mass("matched", 30.0, 60.0)
    e = dg[(dg.detector == "energy") & (dg.f_dom_hz == 30.0) & (dg.nrms_target == 30.0)
           & (dg.thickness_m == 2.0) & np.isclose(dg.s_co2, 0.8)]
    v["pd_energy_30_30_h2"] = float(e["pd_pfa0.05"].iloc[0])
    d01 = {n: v[f"h01_energy_f30_n{n:g}"] - v[f"h_energy_f30_n{n:g}"] for n in NRMS}
    v["pfa01_argmax_nrms"] = max(d01, key=lambda k: (-9 if math.isnan(d01[k]) else d01[k]))
    ap = d / "achieved_nrms_production.csv"
    if ap.exists():
        a = pd.read_csv(ap)
        a["dev"] = a.achieved_median - a.nominal_nrms_percent
        for f in FREQS:
            for n in NRMS:
                v[f"ach_f{f:g}_n{n:g}"] = float(
                    a[(a.f_dom_hz == f) & (a.nominal_nrms_percent == n)].achieved_median.iloc[0])
        hi = a[(a.f_dom_hz != 15.0) & (a.nominal_nrms_percent >= 40)]
        lo15 = a[(a.f_dom_hz == 15.0) & (a.nominal_nrms_percent >= 20)]
        v["prod_dev_hi_min"] = float(hi.dev.min())
        v["prod_dev_f15_max"] = float(lo15.dev.max())
        im = a.dev.idxmax()
        v["prod_dev_max_at"] = f"{a.f_dom_hz[im]:g}/{a.nominal_nrms_percent[im]:g}"
    return v


def tests(v: dict) -> dict:
    """Per-claim pass/fail flags from one metrics() dict (None = not testable)."""
    def H(det, f, n):
        return v[f"h_{det}_f{f}_n{n}"]

    fg = H("energy", 15, 60) - H("energy", 30, 60)
    rg = H("energy", 30, 60) - H("energy", 30, 30)

    def mono(xs):
        return all(b >= a - 1e-9 for a, b in zip(xs, xs[1:]))

    keeps15 = all(v[f"mbeat_f15_n{n}"] > v[f"exc_e_f15_n{n}"] for n in (10, 20, 30, 40, 50, 60))
    loses = all(v[f"exc_e_f{f}_n60"] > v[f"mbeat_f{f}_n60"]
                and v[f"mbeat_f{f}_n10"] >= v[f"exc_e_f{f}_n10"] for f in (30, 45))
    t = {
        "R10_order": H("energy", 15, 60) > H("energy", 30, 60) > H("energy", 45, 60),
        "D05_fgain_gt_repgain": fg > rg,
        "C03_full": fg > rg and v["h01_energy_f30_n60"] > H("energy", 30, 60),
        "R14_nonCNN": keeps15 and loses,
        "R14_keeps15": keeps15,
        "R14_45lost": v["exc_e_f45_n60"] > v["mbeat_f45_n60"],
        "R14_30lost": v["exc_e_f30_n60"] > v["mbeat_f30_n60"],
        "mdiff15_pos": v["mdiff_f15_n60"] > 0, "mdiff30_neg": v["mdiff_f30_n60"] < 0,
        "mdiff45_neg": v["mdiff_f45_n60"] < 0,
        "A06_energy": all(mono([v[f"exc_e_f{f}_n{n}"] for n in (40, 50, 60)])
                          and v[f"exc_e_f{f}_n60"] > v["exc_e_f15_n60"] for f in (30, 45))
        and v["mdiff_f15_n60"] > 0,
        "R47_order": v["exceed_energy_f15"] < v["exceed_energy_f30"] < v["exceed_energy_f45"],
        "R45_share95": v["exceed_energy_pos_hi"] / max(v["exceed_energy_pos"], 1) >= 0.95,
        "R15_argmax_45_60": v["argmax_f"] == 45 and v["argmax_nrms"] == 60,
        "A04_matched_lt_energy_50": H("matched", 30, 50) < H("energy", 30, 50),
        "D-L49_mono": all(mono([H("energy", f, n) for n in (10, 20, 30, 40, 50, 60)])
                          for f in (15, 30, 45))
        and all(H("energy", 15, n) >= H("energy", 30, n) >= H("energy", 45, n)
                for n in (10, 20, 30, 40, 50, 60)),
        "R08_mono30": all(mono([H(d, 30, n) for n in (10, 20, 30, 40, 50, 60)])
                          for d in ("energy", "matched", "mismatched")),
        "R16_ratio2": math.floor(v["mm_over_matched_min"]) >= 2
        and math.floor(v["mm_over_energy_min"]) >= 2,
        "R16_weakest30": all(H("mismatched", 30, n) >= max(H("matched", 30, n), H("energy", 30, n))
                             for n in (10, 20, 30, 40, 50, 60)),
        "R76_all6": v["dropback_60"] == 6,
        "R40_ge49": v["mass_min_at_smin"] >= 49,
        "R41_matched_lt_energy": v["mass_matched_n60"] < v["mass_energy_n60"],
        "A05_minima_S01": v["mass_s_at_min_n10"] == 0.1 and v["mass_s_at_min_n60"] == 0.1
        and v["mass_energy_n60"] > v["mass_energy_n10"],
        "R11_argmax60": v["pfa01_argmax_nrms"] == 60.0,
        "R06_pd_ge_09": v["pd_energy_30_30_h2"] >= 0.9,
        "R49_le29": v["mm_gt_matched"] <= 29,
        "R78_matched15_lt_matched45?": None,
        "D16_rep45": None,
    }
    if "prod_dev_hi_min" in v:
        t["R05_signs"] = v["prod_dev_f15_max"] < 0 < v["prod_dev_hi_min"]
        t["R37_at_30_60"] = v["prod_dev_max_at"] == "30/60"
        t["R05_15_below_30_at60"] = v["ach_f15_n60"] < v["ach_f30_n60"]
    return {k: x for k, x in t.items() if x is not None}


def realization_row(d: Path, set_name: str, earth, rep: int) -> dict | None:
    """One row of the realization table, or None if the run is unfinished."""
    d = Path(d)
    if not (d / "min_detectable.csv").exists() or not (d / "detection_grid.csv").exists():
        return None
    if not (d / "timing.json").exists():
        return None
    v = metrics(d)
    v.update({"T." + k: x for k, x in tests(v).items()})
    v.update(set=set_name, earth=earth, rep=rep)
    return v


if __name__ == "__main__":
    out = metrics(Path(sys.argv[1]))
    out.update({"T." + k: x for k, x in tests(out).items()})
    print(json.dumps(out, indent=1, default=str))
