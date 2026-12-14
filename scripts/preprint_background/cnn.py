"""CNN retrain at the four headline ensembles on replicate earths, and the
CNN claim values.

train(): retrains the repository's CNN (src.cnn.run_cnn_grid, unmodified)
for one background mode at selected (f, NRMS) ensembles only, by default
the four headline ensembles 15/30/45 Hz at NRMS 60 and 30 Hz at NRMS 50,
three training seeds each. The master scales are copied from the classical
run of the same mode, so the CNN and the classical detectors share their
calibration. The published-mode retrain is the control: its per-seed table
must equal results/detection_cnn_per_seed.csv on those ensembles.

control_check(), values(), ledger_values(): read the retrained per-seed
tables with the classical run of the same earth and return (1) the control
comparison, (2) one row per earth of CNN thresholds, seed SDs, AUC
exceedances over the matched filter and the D02/D16/D05/R78/R39/R72/A04/
R41/C04 tests, and (3) the ledger keys that depend on the CNN only through
the retrained ensembles, evaluated on the published per-seed table with
those ensembles swapped in.

Inputs: src/ (imported), results/detection_cnn_per_seed.csv, the classical
run directory of the same mode (noise_calibration_phase6.csv,
min_detectable.csv, detection_grid.csv).
Outputs (train): OUT/detection_cnn_per_seed.csv, cnn_training_curves.csv,
noise_calibration_phase6.csv, meta.json, timing.json (written last).
values() and friends write nothing; summarize.py writes
background_replicates/summary/cnn_values.csv, cnn_ledger_values.csv and
cnn_control_check.json.

The CNN trains on torch's default device (src.config.get_torch_device);
src/cnn.py notes that bitwise determinism is not guaranteed on MPS.

Run from the repository root:
      .venv/bin/python -I -B scripts/preprint_background/cnn.py train \
          --mode earth:3 --out background_replicates/runs/cnn/earth_3 \
          --scales-csv background_replicates/runs/rep0/earth_3/noise_calibration_phase6.csv
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import harness as H  # noqa: E402  (sets thread env before numpy)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ledger as LG  # noqa: E402

HEADLINE_CELLS = "15:60,30:60,45:60,30:50"
SEEDS = "0,1,2"
KEY = ["f_dom_hz", "nrms_target", "train_seed", "thickness_m", "s_co2"]


# --------------------------------------------------------------------------- #
# Retrain
# --------------------------------------------------------------------------- #


def train(mode: str, out: Path, scales_csv: Path, cells: str = HEADLINE_CELLS,
          seeds: str = SEEDS) -> Path:
    out = H.check_out(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = H.install(mode, out, "published")
    # install() copied the repo scales; use the classical run's instead
    shutil.copy(scales_csv, out / "noise_calibration_phase6.csv")
    import src.cnn as CN
    import src.detect as D
    CN.RESULTS_DIR = out
    lib = D.build_signal_library()
    scales = D.NoiseScales.load_or_calibrate(lib)
    seed_t = tuple(int(s) for s in seeds.split(","))
    rows, curves, timing = [], [], {}
    for c in cells.split(","):
        f, n = (float(x) for x in c.split(":"))
        t0 = time.perf_counter()
        r, cu = CN.run_cnn_grid(lib, scales, (f,), (n,), seeds=seed_t)
        timing[c] = round(time.perf_counter() - t0, 1)
        print(f"[cnn] {mode} {c}: {timing[c]} s", flush=True)
        rows.append(r)
        curves.append(cu)
    pd.concat(rows).to_csv(out / "detection_cnn_per_seed.csv", index=False)
    pd.concat(curves).to_csv(out / "cnn_training_curves.csv", index=False)
    meta.update(scales_mode="from classical run", cells=cells,
                seeds=list(seed_t), scales_csv=str(Path(scales_csv).resolve().relative_to(H.REPO))
                if H.REPO in Path(scales_csv).resolve().parents else str(scales_csv),
                git_head=H.git_head())
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    return out


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def control_check(cnn_pub_dir: Path) -> dict:
    """Retrained published ensembles vs the repo's per-seed table."""
    ctrl = pd.read_csv(Path(cnn_pub_dir) / "detection_cnn_per_seed.csv")
    pub_ps = LG.pub_per_seed()
    m = ctrl.merge(pub_ps, on=KEY + ["detector"], suffixes=("_re", "_pub"))
    return {"rows": len(m),
            "max_abs_auc_diff": float((m.auc_re - m.auc_pub).abs().max()),
            "max_abs_pd05_diff": float((m["pd_pfa0.05_re"] - m["pd_pfa0.05_pub"]).abs().max()),
            "max_abs_pd01_diff": float((m["pd_pfa0.01_re"] - m["pd_pfa0.01_pub"]).abs().max())}


def values_one(tag: str, cnn_dir: Path, run_dir: Path) -> dict:
    """CNN claim values for one retrained earth (one row of cnn_values.csv)."""
    new = pd.read_csv(Path(cnn_dir) / "detection_cnn_per_seed.csv")
    agg, mdc = LG.cnn_tables(new)
    md = pd.read_csv(run_dir / "min_detectable.csv")
    md = md[(md.detector != "cnn") & (md.p_fa == 0.05)]
    dg = pd.read_csv(run_dir / "detection_grid.csv")

    def h(det, f, n):
        if det == "cnn":
            x = mdc[(mdc.f_dom_hz == f) & (mdc.nrms_target == n)
                    & (mdc.p_fa == 0.05)].min_thickness_m.iloc[0]
        else:
            x = md[(md.detector == det) & (md.f_dom_hz == f)
                   & (md.nrms_target == n)].min_thickness_m.iloc[0]
        return np.inf if pd.isna(x) else float(x)

    o = {"tag": tag}
    for f, n in ((15., 60.), (30., 60.), (45., 60.), (30., 50.)):
        o[f"cnn_{f:g}_{n:g}"] = h("cnn", f, n)
        o[f"sd_{f:g}_{n:g}"] = float(mdc[(mdc.f_dom_hz == f) & (mdc.nrms_target == n)
                                         & (mdc.p_fa == 0.05)].min_thickness_seed_std.iloc[0])
        a = agg[(agg.f_dom_hz == f) & (agg.nrms_target == n)].set_index(["thickness_m", "s_co2"]).auc
        mt = dg[(dg.detector == "matched") & (dg.f_dom_hz == f)
                & (dg.nrms_target == n)].set_index(["thickness_m", "s_co2"]).auc
        o[f"exc_cnn_{f:g}_{n:g}"] = int((a - mt > 0.02).sum())

    def best(f):
        return min(h(d, f, 60.) for d in ("matched", "cnn", "mismatched"))

    o["rep30"] = h("energy", 30., 60.) - h("energy", 30., 30.)
    o["det30"] = h("energy", 30., 60.) - best(30.)
    o["rep45"] = h("energy", 45., 60.) - h("energy", 45., 30.)
    o["det45"] = h("energy", 45., 60.) - best(45.)
    o["fgain"] = h("energy", 15., 60.) - h("energy", 30., 60.)
    o["D02"] = o["rep30"] > o["det30"]
    o["D16"] = not (o["rep45"] > o["det45"])
    o["D16_margin"] = o["det45"] - o["rep45"]
    o["D05"] = o["fgain"] > o["rep30"] and o["fgain"] > o["det30"]
    o["R78_45"] = h("cnn", 45., 60.) < h("matched", 45., 60.)
    o["R78_15"] = h("cnn", 15., 60.) > h("matched", 15., 60.)
    o["m45"] = h("matched", 45., 60.)
    o["m15"] = h("matched", 15., 60.)
    o["m30"] = h("matched", 30., 60.)
    o["R39_cnn_lt_matched30"] = o["cnn_30_60"] < o["m30"]
    o["R72_cnn_lowest"] = o["cnn_30_60"] < min(o["m30"], h("energy", 30., 60.))
    trio = [h("energy", 30., 50.), h("matched", 30., 50.), o["cnn_30_50"]]
    o["A04_lo"], o["A04_hi"] = min(trio), max(trio)
    o["A04_interior"] = min(trio) < trio[2] < max(trio)

    def mm(d):
        return float(md[(md.detector == d) & (md.f_dom_hz == 30.)
                        & (md.nrms_target == 60.)].min_mass_kg_m2.iloc[0])

    mc = float(mdc[(mdc.f_dom_hz == 30.) & (mdc.nrms_target == 60.)
                   & (mdc.p_fa == 0.05)].min_mass_kg_m2.iloc[0])
    # equal grid cells differ in the last bits across the two mass tables
    tie = (math.isclose(mc, mm("matched"), rel_tol=1e-9)
           or math.isclose(mc, mm("energy"), rel_tol=1e-9))
    o["R41"] = not tie and mm("matched") < mc < mm("energy")
    o["R41_tie"] = tie
    o["mass_cnn60"] = mc
    o["exc_cnn_60"] = sum(o[f"exc_cnn_{f:g}_60"] for f in (15, 30, 45))
    o["C04_cnn_majority"] = o["exc_cnn_60"] > 144
    return o


def hybrid(new: pd.DataFrame) -> pd.DataFrame:
    """Published per-seed table with the retrained ensembles swapped in."""
    pub_ps = LG.pub_per_seed()
    cells = set(map(tuple, new[["f_dom_hz", "nrms_target"]].drop_duplicates().to_numpy()))
    keep = ~pub_ps.set_index(["f_dom_hz", "nrms_target"]).index.isin(list(cells))
    return pd.concat([pub_ps[keep], new[pub_ps.columns]], ignore_index=True)


def ledger_values_one(tag: str, cnn_dir: Path, run_dir: Path, dep: dict) -> dict:
    """Ledger keys that depend on the CNN only through the retrained
    ensembles, on the hybrid per-seed table."""
    ok_keys = sorted(set(dep["cnn_any"]) - set(dep["cnn_outside_headline"]))
    new = pd.read_csv(Path(cnn_dir) / "detection_cnn_per_seed.csv")
    v = LG.run_values("cnn", run_dir, hybrid(new), tag=f"cnn_{tag}")
    out = {"tag": tag, "mode": v["mode"]}
    out.update({k: v.get("L." + k) for k in ok_keys})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--mode", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--scales-csv", required=True)
    t.add_argument("--cells", default=HEADLINE_CELLS)
    t.add_argument("--seeds", default=SEEDS)
    a = ap.parse_args()
    train(a.mode, Path(a.out), Path(a.scales_csv), a.cells, a.seeds)


if __name__ == "__main__":
    main()
