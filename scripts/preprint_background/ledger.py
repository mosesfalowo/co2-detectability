"""Manuscript-ledger values for one harness run, read-only.

ledger() evaluates the repository's own ledger code
(scripts/build_numbers.py) against an arbitrary results directory without
writing anything: the source is parsed, every `assert` becomes `pass` (the
asserts encode the published invariants, which another earth may break),
RES is pointed at the given directory, OUT_JSON/OUT_TEX/OUT_TABLE/OUT_BIB
are rebound to a throwaway path, each top-level statement runs inside
try/except so one failing key does not lose the rest, and execution stops
before the "Emit outputs" block (an error if that block's first statement
or the RES assignment is not found).

run_values() builds a composite results directory for one run (symlinks to
results/ for background-independent files, the run's own CSVs for the
background-dependent ones, and a CNN per-seed table chosen by the caller),
evaluates the ledger on it (keys prefixed 'L.') and adds claim-specific
metrics from the run's CSVs (prefixed 'C.'). cnn_dependency() finds the
ledger keys that move when the CNN inputs are perturbed, in all cells or
only outside the four retrained headline ensembles.

Inputs: scripts/build_numbers.py (read, never run as a script), results/
(symlinked), a core-parts harness run directory.
Outputs: composite directories under background_replicates/runs/_ledger/
(removed after use). Callers write the values (summarize.py:
background_replicates/summary/per_run_values.csv, cnn_dependent_keys.json).

Run:  imported by summarize.py and cnn.py; check against the published ledger
      .venv/bin/python -I -B scripts/preprint_background/ledger.py [RES_DIR]
"""

from __future__ import annotations

import ast
import json
import math
import os
import shutil
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SRC = REPO / "scripts" / "build_numbers.py"
RES = REPO / "results"
COMP = REPO / "background_replicates" / "runs" / "_ledger"
EARTH_FILES = ("min_detectable.csv", "detection_grid.csv",
               "noise_calibration_phase6.csv", "achieved_nrms_production.csv",
               "sensitivity_oat.csv", "sensitivity_factorial.csv",
               "field_anchor_comparison.csv", "classical_fulltest_summary.csv")
FREQS = (15.0, 30.0, 45.0)
NRMS = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
CNN_CELLS = ((15.0, 60.0), (30.0, 60.0), (45.0, 60.0), (30.0, 50.0))


# --------------------------------------------------------------------------- #
# Ledger runner
# --------------------------------------------------------------------------- #


class _NoAssert(ast.NodeTransformer):
    def visit_Assert(self, node):
        return ast.copy_location(ast.Pass(), node)


# build_numbers.py writes these in its "Emit outputs" block; they are
# rebound to a throwaway path as a second line of defence
OUT_NAMES = ("OUT_JSON", "OUT_TEX", "OUT_TABLE", "OUT_BIB")
EMIT_MARKER = "OUT_JSON.parent.mkdir"


def _compiled():
    text = SRC.read_text()
    tree = ast.parse(text)
    body = []
    hit_marker = rebound_res = False
    for st in tree.body:
        seg = ast.get_source_segment(text, st) or ""
        if seg.startswith(EMIT_MARKER):
            hit_marker = True
            break
        if isinstance(st, ast.Assign) and seg.startswith("RES = "):
            st = ast.parse("RES = __RES__").body[0]
            rebound_res = True
        if (isinstance(st, ast.Assign) and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name) and st.targets[0].id in OUT_NAMES):
            name = st.targets[0].id
            st = ast.parse(f"{name} = __SINK__ / {name!r}").body[0]
        if isinstance(st, ast.ImportFrom) and st.module == "__future__":
            continue
        if isinstance(st, ast.Expr) and isinstance(getattr(st, "value", None), ast.Constant):
            continue
        st = _NoAssert().visit(st)
        if isinstance(st, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            body.append(st)
            continue
        handler = ast.parse(
            "try:\n    pass\nexcept Exception as _e:\n"
            f"    __ERRS__.append(({st.lineno}, repr(_e)[:200]))").body[0]
        handler.body = [st]
        body.append(handler)
    # without the marker the emit statements would run and write manuscript/
    if not hit_marker:
        raise RuntimeError(f"{SRC.name}: emit marker {EMIT_MARKER!r} not found; "
                           "refusing to evaluate the ledger")
    if not rebound_res:
        raise RuntimeError(f"{SRC.name}: no top-level 'RES = ' assignment to rebind")
    mod = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(mod)
    return compile(mod, str(SRC), "exec")


_CODE = None


def ledger(res_dir) -> tuple[dict, list]:
    """(key -> value, [(line, error)]) of build_numbers.py on res_dir."""
    global _CODE
    if _CODE is None:
        _CODE = _compiled()
    ns = {"__file__": str(SRC), "__name__": "ledger_eval",
          "__RES__": Path(res_dir), "__ERRS__": [], "__SINK__": COMP / "_sink"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(_CODE, ns)
    vals = {k: v["value"] for k, v in ns["LEDGER"].items()}
    return vals, ns["__ERRS__"]


# --------------------------------------------------------------------------- #
# Composite results directories and per-run values
# --------------------------------------------------------------------------- #


def pub_per_seed() -> pd.DataFrame:
    return pd.read_csv(RES / "detection_cnn_per_seed.csv")


def cnn_tables(per_seed: pd.DataFrame):
    """detection_cnn.csv aggregate and CNN min_detectable rows, computed with
    the repo's own code paths from a per-seed table."""
    import src.run_phase6_analysis as A
    agg = per_seed.groupby(["detector", "f_dom_hz", "nrms_target",
                            "thickness_m", "s_co2"]).agg(
        auc=("auc", "mean"), auc_std=("auc", "std"),
        pd_pfa005=("pd_pfa0.05", "mean"), pd_pfa005_std=("pd_pfa0.05", "std"),
        pd_pfa001=("pd_pfa0.01", "mean"), pd_pfa001_std=("pd_pfa0.01", "std"),
        n_seeds=("train_seed", "nunique")).reset_index()
    tmp = COMP / f"_cnn_tmp_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(tmp / "detection_cnn_per_seed.csv", index=False)
    old = A.RESULTS_DIR
    A.RESULTS_DIR = tmp
    try:
        rows = A.cnn_min_detectable()
    finally:
        A.RESULTS_DIR = old
        shutil.rmtree(tmp)
    return agg, rows


def perturbed(per_seed, only_outside=False, seed=7):
    """Per-seed CNN table with random metrics (all cells, or only outside the
    headline ensembles), to find the ledger keys that depend on them."""
    p = per_seed.copy()
    rng = np.random.default_rng(seed)
    m = np.ones(len(p), bool)
    if only_outside:
        inside = np.zeros(len(p), bool)
        for f, n in CNN_CELLS:
            inside |= (p.f_dom_hz == f).to_numpy() & (p.nrms_target == n).to_numpy()
        m = ~inside
    k = m.sum()
    p.loc[m, "auc"] = rng.uniform(0.5, 1.0, k)
    p.loc[m, "pd_pfa0.05"] = rng.choice(np.arange(41) / 40, k)
    p.loc[m, "pd_pfa0.01"] = rng.choice(np.arange(41) / 40, k)
    return p


def composite(run_dir: Path, tag: str, per_seed: pd.DataFrame) -> Path:
    d = COMP / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for f in RES.iterdir():
        if f.is_file() and f.name not in EARTH_FILES and f.name not in (
                "detection_cnn.csv", "detection_cnn_per_seed.csv"):
            os.symlink(f, d / f.name)
    for f in EARTH_FILES:
        if f != "min_detectable.csv":
            os.symlink(Path(run_dir).resolve() / f, d / f)
    agg, cnn_rows = cnn_tables(per_seed)
    agg.to_csv(d / "detection_cnn.csv", index=False)
    per_seed.to_csv(d / "detection_cnn_per_seed.csv", index=False)
    md = pd.read_csv(run_dir / "min_detectable.csv")
    md = md[md.detector != "cnn"]
    pd.concat([md, cnn_rows], ignore_index=True).to_csv(
        d / "min_detectable.csv", index=False)
    return d


def custom(run_dir: Path) -> dict:
    """Claim-specific metrics from a core-parts run's own CSVs (non-CNN)."""
    v = {}
    dg = pd.read_csv(run_dir / "detection_grid.csv")
    md = pd.read_csv(run_dir / "min_detectable.csv")
    md = md[md.detector != "cnn"]
    au = dg.pivot_table(index=["f_dom_hz", "nrms_target", "thickness_m", "s_co2"],
                        columns="detector", values="auc")
    dme = au.matched - au.energy
    for f in FREQS:
        for n in NRMS:
            x = dme.xs((f, n), level=("f_dom_hz", "nrms_target"))
            v[f"exc_e_f{f:g}_n{n:g}"] = int((x < -0.02).sum())
            v[f"mbeat_f{f:g}_n{n:g}"] = int((x > 0.02).sum())
            v[f"mdiff_f{f:g}_n{n:g}"] = float(x.mean())
            for det in ("energy", "matched", "mismatched"):
                for pfa in (0.05, 0.01):
                    r = md[(md.detector == det) & (md.f_dom_hz == f)
                           & (md.nrms_target == n) & (md.p_fa == pfa)].iloc[0]
                    tag = "h" if pfa == 0.05 else "h01"
                    v[f"{tag}_{det}_f{f:g}_n{n:g}"] = float(r.min_thickness_m)
                    if pfa == 0.05:
                        v[f"lo_{det}_f{f:g}_n{n:g}"] = float(r.min_thickness_p10)
                        v[f"hi_{det}_f{f:g}_n{n:g}"] = float(r.min_thickness_p90)
                        v[f"mass_{det}_f{f:g}_n{n:g}"] = float(r.min_mass_kg_m2)
    lo = au[au.index.get_level_values("nrms_target") <= 30]
    v["e_gt_m_lo"] = int((lo.energy > lo.matched + 0.02).sum())
    idx = (au.energy - au.matched).idxmax()
    v.update(argmax_f=idx[0], argmax_nrms=idx[1], argmax_h=idx[2], argmax_s=idx[3],
             argmax_matched=au.loc[idx, "matched"], argmax_energy=au.loc[idx, "energy"])
    e = dg[(dg.detector == "energy") & (dg.f_dom_hz == 30.0) & (dg.nrms_target == 30.0)
           & (dg.thickness_m == 2.0) & np.isclose(dg.s_co2, 0.8)]
    v["pd_energy_30_30_h2_s08"] = float(e["pd_pfa0.05"].iloc[0])
    # S at the energy mass minimum, 30 Hz, NRMS 10 and 60
    for n in (10.0, 60.0):
        g = dg[(dg.detector == "energy") & (dg.f_dom_hz == 30.0) & (dg.nrms_target == n)
               & (dg["pd_pfa0.05"] >= 0.9)]
        v[f"mass_s_at_min_n{n:g}"] = float(g.loc[g.mass_kg_m2.idxmin(), "s_co2"])
        v[f"mass_h_at_min_n{n:g}"] = float(g.loc[g.mass_kg_m2.idxmin(), "thickness_m"])
    # matched 30 Hz NRMS 60 S=0.8 P_D at h = 2..5
    mf = dg[(dg.detector == "matched") & (dg.f_dom_hz == 30.0) & (dg.nrms_target == 60.0)
            & np.isclose(dg.s_co2, 0.8)].set_index("thickness_m")["pd_pfa0.05"]
    v["matched60_pd_h2_5_min"] = float(mf.loc[2.0:5.0].min())
    v["matched60_pd_h2_5_max"] = float(mf.loc[2.0:5.0].max())
    # P_FA 0.01 shift argmax NRMS (energy, 30 Hz)
    d01 = {n: v[f"h01_energy_f30_n{n:g}"] - v[f"h_energy_f30_n{n:g}"] for n in NRMS}
    v["pfa01_argmax_nrms"] = max(d01, key=lambda k: (np.nan_to_num(d01[k], nan=-9)))
    # widest non-censored bootstrap bands at 30 Hz (energy/matched/mismatched)
    m05 = md[(md.f_dom_hz == 30.0) & (md.p_fa == 0.05)].copy()
    nc = m05[(m05.boot_frac_undetectable_thickness.fillna(0) == 0)
             & m05.min_thickness_p10.notna()].copy()
    nc["w"] = nc.min_thickness_p90 - nc.min_thickness_p10
    top = nc.sort_values("w", ascending=False).head(2)
    v["widest2"] = ";".join(f"{a}@{b:g}" for a, b in zip(top.detector, top.nrms_target))
    # noise calibration: location of master scale extremes
    nc6 = pd.read_csv(run_dir / "noise_calibration_phase6.csv")
    a, b = nc6.master_scale.idxmin(), nc6.master_scale.idxmax()
    v["ms_min_at"] = f"{nc6.f_dom_hz[a]:g}/{nc6.target_nrms_percent[a]:g}"
    v["ms_max_at"] = f"{nc6.f_dom_hz[b]:g}/{nc6.target_nrms_percent[b]:g}"
    for f in FREQS:
        for n in NRMS:
            r = nc6[(nc6.f_dom_hz == f) & (nc6.target_nrms_percent == n)].iloc[0]
            v[f"ms_f{f:g}_n{n:g}"] = float(r.master_scale)
    ap = pd.read_csv(run_dir / "achieved_nrms_production.csv")
    for f in FREQS:
        for n in NRMS:
            r = ap[(ap.f_dom_hz == f) & (ap.nominal_nrms_percent == n)].iloc[0]
            v[f"achieved_f{f:g}_n{n:g}"] = float(r.achieved_median)
    so = pd.read_csv(run_dir / "sensitivity_oat.csv").set_index(["variant", "nrms_target"])
    for var in so.index.get_level_values(0).unique():
        for n in (30.0, 60.0):
            r = so.loc[(var, n)]
            v[f"sens_{var}_n{n:g}_h"] = float(r.min_thickness_m)
            v[f"sens_{var}_n{n:g}_cens"] = float(r.boot_frac_censored)
            v[f"sens_{var}_n{n:g}_d"] = float(r.delta_vs_baseline_m)
            v[f"sens_{var}_n{n:g}_lo"] = float(r.min_thickness_p10)
            v[f"sens_{var}_n{n:g}_hi"] = float(r.min_thickness_p90)
    return v


def run_values(run_set: str, run_dir: Path, per_seed: pd.DataFrame | None = None,
               tag: str | None = None) -> dict:
    """Ledger ('L.') and custom ('C.') values of one core-parts run."""
    per_seed = pub_per_seed() if per_seed is None else per_seed
    mode = json.loads((run_dir / "meta.json").read_text())["mode"]
    tag = tag or f"{run_set}__{mode.replace(':', '_')}"
    d = composite(run_dir, tag, per_seed)
    vals, errs = ledger(d)
    vals = {f"L.{k}": v for k, v in vals.items()}
    vals.update({f"C.{k}": v for k, v in custom(run_dir).items()})
    vals.update(run_set=run_set, mode=mode, n_ledger_errors=len(errs),
                ledger_errors=" | ".join(f"{a}:{b}" for a, b in errs)[:2000])
    shutil.rmtree(d)
    return vals


def cnn_dependency(pub_dir: Path) -> dict:
    """Ledger keys that move when CNN inputs move (all cells / non-headline)."""
    ps = pub_per_seed()
    base = run_values("dep", pub_dir, ps, "dep_base")
    allp = run_values("dep", pub_dir, perturbed(ps), "dep_all")
    outp = run_values("dep", pub_dir, perturbed(ps, True), "dep_out")

    def moved(a, b):
        out = []
        for k in a:
            if not k.startswith("L."):
                continue
            x, y = a.get(k), b.get(k)
            same = (x == y) or (isinstance(x, float) and isinstance(y, float)
                                and (math.isnan(x) and math.isnan(y)))
            if not same:
                out.append(k[2:])
        return sorted(out)
    return {"cnn_any": moved(base, allp), "cnn_outside_headline": moved(base, outp)}


if __name__ == "__main__":
    v, e = ledger(sys.argv[1] if len(sys.argv) > 1 else RES)
    pub = json.loads((REPO / "manuscript" / "numbers.json").read_text())
    bad = [k for k in pub if k not in v or v[k] != pub[k]["value"]]
    print(len(v), "keys;", len(e), "errors;", "mismatch vs numbers.json:", bad[:20])
    for x in e[:10]:
        print(x)
