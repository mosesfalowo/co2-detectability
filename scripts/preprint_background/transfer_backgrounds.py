#!/usr/bin/env python3
"""2D-background replicates of the 1D-2D transfer check.

src.run_transfer_detection draws one fixed 2D background, keyed
(SEED, 77), so its per-trace tier rests on one realization. This script
re-runs that module on other draws, keyed (SEED, 77, 1000 + B), with the
noise keys, the 2D sections and the 1D grid unchanged. src/ is imported
unchanged: only the background key, the output directory and the path of
the (gitignored) sections are replaced in-process. It is a post-processing
of the stored sections, so the 2D modelling is not repeated.

  run        B = -1 is the control (published key) and must reproduce
             results/transfer_1d2d.csv; each run writes
             runs/transfer_bg/bg_<B>/transfer_1d2d.csv (about 20 min each).
  summarize  background_replicates/summary/transfer_backgrounds.csv (one row
             per background: the transfer ledger values) and
             transfer_backgrounds.json (the counts the manuscript quotes).

Run: .venv/bin/python scripts/preprint_background/transfer_backgrounds.py
         run --sections <results/sections2d/transfer_sections.npz> [--n 20]
     .venv/bin/python scripts/preprint_background/transfer_backgrounds.py summarize
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
RUNS = ROOT / "runs" / "transfer_bg"
SUMMARY = ROOT / "background_replicates" / "summary"
# Thicknesses the 2.5-m grid represents at the lens center (src/run_transfer_modeling.py,
# src/earthmodels.py build_plume_fields); 1, 2 and 3 m become 2.5, 2.5 and 5 m.
EXACT_M = (5.0, 10.0, 15.0, 25.0)


def run_one(b: int, sections: str) -> None:
    import src.run_transfer_detection as T
    from src.config import SEED
    out = RUNS / f"bg_{b}"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "results" / "detection_grid.csv", out / "detection_grid.csv")
    T.TRANSFER_NPZ = Path(sections)
    T.RESULTS_DIR = out
    if b >= 0:
        real = np.random.default_rng
        np.random.default_rng = lambda k=None: (
            real((SEED, 77, 1000 + b)) if k == (SEED, 77) else real(k))
    T.main()


def run(n: int, workers: int, sections: str) -> None:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1"}

    def job(b: int) -> None:
        d = RUNS / f"bg_{b}"
        if (d / "done").exists():
            return
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "log.txt", "w") as log:
            subprocess.run([sys.executable, __file__, "one", "--b", str(b),
                            "--sections", sections], env=env, check=True,
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        (d / "done").touch()
        print(f"bg {b} done", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, range(-1, n)))


def summarize() -> None:
    from summarize import transfer_values
    rows, repro = [], None
    for d in sorted(RUNS.glob("bg_*"), key=lambda p: int(p.name[3:])):
        b = int(d.name[3:])
        tr = pd.read_csv(d / "transfer_1d2d.csv")
        if b < 0:
            repro = tr.equals(pd.read_csv(ROOT / "results" / "transfer_1d2d.csv"))
            continue
        v = transfer_values(tr)
        v["dauc_5m_up"] = float((tr.auc_2d_trace - tr.auc_1d)[tr.thickness_m >= 5.0].mean())
        cells = v.pop("tr_disagree_cells")
        v.pop("tr_cells", None)
        rows.append({
            "background": b, **v,
            "n_only_1d": sum(c["detected_in"] == "1D" for c in cells),
            "n_only_2d": sum(c["detected_in"] == "2D" for c in cells),
            "n_disagree_exact": sum(c["thickness_m"] in EXACT_M for c in cells),
            "cells": ";".join(f'{c["thickness_m"]:g}m/{c["nrms_target"]:g}/{c["detected_in"]}'
                              for c in cells),
        })
    df = pd.DataFrame(rows)
    df.to_csv(SUMMARY / "transfer_backgrounds.csv", index=False)
    q = df.tr_mean_dauc.quantile([.1, .5, .9])
    out = {
        "_about": "Other 2D background draws of the 1D-2D transfer check, noise keys "
                  "and sections unchanged; scripts/preprint_background/transfer_backgrounds.py.",
        "control_reproduces_results_csv": bool(repro),
        "n_backgrounds": len(df),
        "mean_dauc_min": float(df.tr_mean_dauc.min()),
        "mean_dauc_max": float(df.tr_mean_dauc.max()),
        "mean_dauc_median": float(q[.5]),
        "mean_dauc_negative_k": int((df.tr_mean_dauc < 0).sum()),
        "spearman_min": float(df.tr_spearman.min()),
        "spearman_max": float(df.tr_spearman.max()),
        "disagree_min": int(df.tr_call_disagree.min()),
        "disagree_max": int(df.tr_call_disagree.max()),
        "disagree_median": float(df.tr_call_disagree.median()),
        "with_1d_only_k": int((df.n_only_1d > 0).sum()),
        "with_2d_only_k": int((df.n_only_2d > 0).sum()),
        "with_exact_cell_disagreement_k": int((df.n_disagree_exact > 0).sum()),
        "only_2d_in_thin_cells_k": int(((df.n_only_1d == 0) & (df.n_disagree_exact == 0)).sum()),
        "with_5m_n60_only_1d_k": int(df.cells.str.contains("(?:^|;)5m/60/1D").sum()),
        "with_25m_n60_only_1d_k": int(df.cells.str.contains("(?:^|;)25m/60/1D").sum()),
        "dauc_5m_up_min": float(df.dauc_5m_up.min()),
        "dauc_5m_up_max": float(df.dauc_5m_up.max()),
        "dauc_5m_up_negative_k": int((df.dauc_5m_up < 0).sum()),
    }
    (SUMMARY / "transfer_backgrounds.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("run", "one", "summarize"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b", type=int)
    ap.add_argument("--sections")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.n, a.workers, str(Path(a.sections).resolve()))
    elif a.cmd == "one":
        run_one(a.b, a.sections)
    else:
        summarize()
