"""Driver for the background-draw replication: builds the job list, runs
each job as its own harness.py / cnn.py process, skips finished runs.

Sets (--sets, comma list; default all but transfer, run in this order)
  rep0      published run (core parts, gated against results/) and 50
            frequency-independent earths E = 0-49, published noise streams,
            master scales recalibrated, core parts.
  iid       earths 20-49 with the noise redrawn as well: noise rep 100 + E,
            i.e. tag 5000 + 100 + E on every cell_rng key; calib, grid,
            analysis, nrms.
  pub       the published per-frequency backgrounds under noise reps 1-3
            (rep 0 is rep0/published); calib, grid, analysis.
  crossed   earths 0-9 x noise reps 1-2 (rep 0 is the rep0 run of the same
            earth); calib, grid, analysis, plus nrms on earths 3-9 (earths
            0-2 were run first without it; kept so the realization table
            reproduces the original replication row for row). The
            achieved-NRMS rows of tests_by_set.csv and quantities_by_set.csv
            for this set (and for pubx4) therefore use only the runs that
            include nrms; no verdict or quoted number uses them.
  pubscale  earths 0-49 with the published master scales (bracket), core.
  checks    method check: pubkey:15/30/45 (one frequency-independent draw
            keyed like the published draw at f = K), core parts, under
            recalibrated and under published scales. At f = K these runs
            must equal results/ (summarize.py, method_checks.json).
  cnn       CNN retrain at the four headline ensembles x 3 seeds for the
            published control and earths 0-9, using the rep0 run's scales;
            runs after the classical jobs, one at a time by default.
  transfer  optional, never in the default: the published-mode 1D-2D
            transfer part, with the calib and grid parts it reads (about
            20 min). Needs the gitignored
            results/sections2d/transfer_sections.npz from the 2D modelling.

Every run directory is background_replicates/runs/<set>/<name>/ with
<name>.log beside it. Resume: a run whose timing.json exists is skipped if
its meta.json matches the job (mode, parts, scales, noise rep; for the CNN
cells, seeds and scales file); a mismatch is reported and the run is not
reused (delete the directory to redo it). A directory without timing.json
(a run that failed or was interrupted) is moved aside to <name>.incomplete
before the job runs again, so no partial file is read back.

Gate: the published run goes first and must pass harness.py gate before any
other job starts; when rep0 is not among --sets the existing
runs/rep0/published/gate.json must exist and record a PASS. --force-gate
re-evaluates it. The driver exits 1 if the gate fails or any run is
unfinished, failed or mismatched.

Memory and disk: every classical worker holds the full grid in memory. On
the 24 GB development machine with desktop applications open, 10 workers
pushed swap to about 22 GB and filled the disk (ENOSPC); the default is 6.
--dry-run lists the jobs.

Inputs: src/ and results/ through harness.py and cnn.py.
Outputs: background_replicates/runs/ (gitignored), including
runs/rep0/published/gate.json and runs/pool_timing.json (wall time per set).

Run from the repository root:
      .venv/bin/python -I -B scripts/preprint_background/run_replicates.py
      (then scripts/preprint_background/summarize.py)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = REPO / "background_replicates" / "runs"
PY = sys.executable
THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
              "VECLIB_MAXIMUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "NUMEXPR_NUM_THREADS": "1"}
DEFAULT_WORKERS = 6   # see "Memory and disk" above
MAX_WORKERS = 10      # hard cap (12-core machine; leave headroom)

SET_ORDER = ("rep0", "iid", "pub", "crossed", "pubscale", "checks", "cnn", "transfer")
DEFAULT_SETS = tuple(s for s in SET_ORDER if s != "transfer")
# the sets every summary and quoted number is built from
REQUIRED_SETS = ("rep0", "iid", "pub", "crossed", "pubscale", "cnn")
N_EARTHS = 50
IID_EARTHS = range(20, 50)
IID_REP_OFFSET = 100
PUB_NOISE_REPS = (1, 2, 3)
CROSSED_EARTHS = range(10)
CROSSED_REPS = (1, 2)
CROSSED_NRMS_EARTHS = range(3, 10)
CNN_EARTHS = range(10)
PUBKEYS = (15, 30, 45)
NOISE_PARTS_NRMS = "calib,grid,analysis,nrms"
NOISE_PARTS = "calib,grid,analysis"


def job(set_name, name, mode, parts="core", scales="recalibrate", noise_rep=0,
        kind="classical", scales_from=None):
    return {"set": set_name, "name": name, "mode": mode, "parts": parts,
            "scales": scales, "noise_rep": noise_rep, "kind": kind,
            "out": RUNS / set_name / name, "scales_from": scales_from}


def build_jobs(sets: list[str]) -> list[dict]:
    jobs = []
    for s in sets:
        if s == "rep0":
            jobs.append(job(s, "published", "published"))
            jobs += [job(s, f"earth_{e}", f"earth:{e}") for e in range(N_EARTHS)]
        elif s == "iid":
            jobs += [job(s, f"earth_{e}_r{IID_REP_OFFSET + e}", f"earth:{e}",
                         NOISE_PARTS_NRMS, noise_rep=IID_REP_OFFSET + e)
                     for e in IID_EARTHS]
        elif s == "pub":
            jobs += [job(s, f"pub_r{r}", "published", NOISE_PARTS, noise_rep=r)
                     for r in PUB_NOISE_REPS]
        elif s == "crossed":
            jobs += [job(s, f"earth_{e}_r{r}", f"earth:{e}",
                         NOISE_PARTS_NRMS if e in CROSSED_NRMS_EARTHS else NOISE_PARTS,
                         noise_rep=r)
                     for e in CROSSED_EARTHS for r in CROSSED_REPS]
        elif s == "pubscale":
            jobs += [job(s, f"earth_{e}", f"earth:{e}", scales="published")
                     for e in range(N_EARTHS)]
        elif s == "checks":
            jobs += [job(s, f"pubkey_{k}", f"pubkey:{k}") for k in PUBKEYS]
            jobs += [job(s, f"pubscale_pubkey_{k}", f"pubkey:{k}", scales="published")
                     for k in PUBKEYS]
        elif s == "cnn":
            jobs.append(job(s, "published", "published", kind="cnn",
                            scales_from=RUNS / "rep0" / "published"))
            jobs += [job(s, f"earth_{e}", f"earth:{e}", kind="cnn",
                         scales_from=RUNS / "rep0" / f"earth_{e}")
                     for e in CNN_EARTHS]
        elif s == "transfer":
            # the transfer part reads OUT/detection_grid.csv
            jobs.append(job(s, "published", "published", "calib,grid,transfer"))
        else:
            raise SystemExit(f"unknown set {s!r} (one of {', '.join(SET_ORDER)})")
    return jobs


def command(j: dict) -> list[str]:
    if j["kind"] == "cnn":
        return [PY, "-I", "-B", str(HERE / "cnn.py"), "train", "--mode", j["mode"],
                "--out", str(j["out"]), "--scales-csv",
                str(j["scales_from"] / "noise_calibration_phase6.csv")]
    return [PY, "-I", "-B", str(HERE / "harness.py"), "run", "--mode", j["mode"],
            "--out", str(j["out"]), "--parts", j["parts"], "--scales", j["scales"],
            "--noise-rep", str(j["noise_rep"])]


def expected_meta(j: dict) -> dict:
    """The meta.json fields a finished run of this job must carry."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    if j["kind"] == "cnn":
        import cnn as CN
        sc = (j["scales_from"] / "noise_calibration_phase6.csv").resolve()
        # as cnn.train() records it: repository-relative when inside it
        sc = str(sc.relative_to(REPO)) if REPO in sc.parents else str(sc)
        return {"mode": j["mode"], "noise_rep": 0, "cells": CN.HEADLINE_CELLS,
                "seeds": [int(x) for x in CN.SEEDS.split(",")], "scales_csv": sc}
    import harness as H
    return {"mode": j["mode"], "parts": H.expand_parts(j["parts"]),
            "scales_mode": j["scales"], "noise_rep": j["noise_rep"]}


def meta_mismatch(j: dict) -> list[str]:
    p = j["out"] / "meta.json"
    if not p.exists():
        return ["meta.json missing"]
    meta = json.loads(p.read_text())
    return [f"{k}={meta.get(k)!r} (job {v!r})" for k, v in expected_meta(j).items()
            if meta.get(k) != v]


def finished(j: dict) -> bool:
    return (j["out"] / "timing.json").exists() and not meta_mismatch(j)


def set_aside(out: Path) -> str | None:
    """Move an unfinished run directory to <name>.incomplete (replacing an
    older one) so that the rerun starts empty. src.detect.NoiseScales, for
    one, reads OUT/noise_calibration_phase6.csv whenever it exists."""
    if out.is_symlink():
        return f"unfinished run at symlink {out}; remove it by hand"
    aside = out.with_name(out.name + ".incomplete")
    if aside.exists():
        shutil.rmtree(aside)
    out.rename(aside)
    print(f"[run] moved unfinished {out.relative_to(RUNS)} to {aside.name}", flush=True)
    return None


def run_one(j: dict) -> tuple[dict, str, float]:
    if (j["out"] / "timing.json").exists():
        bad = meta_mismatch(j)
        return j, ("meta mismatch: " + "; ".join(bad)) if bad else "skip", 0.0
    if j["kind"] == "cnn" and not (j["scales_from"] / "timing.json").exists():
        return j, "missing classical run " + str(j["scales_from"].relative_to(REPO)), 0.0
    if j["out"].exists() or j["out"].is_symlink():
        err = set_aside(j["out"])
        if err:
            return j, err, 0.0
    j["out"].parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **THREAD_ENV)
    env.pop("CO2_QUICK_RUN", None)
    t0 = time.perf_counter()
    with open(j["out"].parent / f"{j['name']}.log", "w") as log:
        rc = subprocess.run(command(j), cwd=str(REPO), env=env, stdout=log,
                            stderr=subprocess.STDOUT).returncode
    return j, f"rc={rc}", time.perf_counter() - t0


def run_pool(jobs: list[dict], workers: int) -> tuple[float, list[str]]:
    """Run jobs; return the wall time and the jobs that did not end well."""
    t0 = time.perf_counter()
    bad = []
    with ThreadPoolExecutor(workers) as ex:
        for j, status, dt in ex.map(run_one, jobs):
            print(f"[run] {j['set']}/{j['name']}: {status} {dt:.0f} s", flush=True)
            if status not in ("skip", "rc=0"):
                bad.append(f"{j['set']}/{j['name']} ({status})")
    return time.perf_counter() - t0, bad


def gate_published(force: bool) -> None:
    """Stop unless rep0/published exists, matches its job and passes the gate."""
    pj = build_jobs(["rep0"])[0]
    out = pj["out"]
    if not (out / "timing.json").exists():
        raise SystemExit("published run did not finish; gate not evaluated "
                         "(run --sets rep0 first)")
    bad = meta_mismatch(pj)
    if bad:
        raise SystemExit("rep0/published does not match its job: " + "; ".join(bad))
    if force or not (out / "gate.json").exists():
        subprocess.run([PY, "-I", "-B", str(HERE / "harness.py"), "gate", "--out",
                        str(out)], cwd=str(REPO), env=dict(os.environ, **THREAD_ENV),
                       stdout=subprocess.DEVNULL)
    if not (out / "gate.json").exists():
        raise SystemExit("gate.json was not written; see harness.py gate")
    rep = json.loads((out / "gate.json").read_text())
    produced = {k: v for k, v in rep.items() if not k.startswith("_") and v.get("ok") is not None}
    n_bytes = sum(bool(v.get("bytes_equal")) for v in produced.values())
    print(f"[gate] published rerun vs results/: {'PASS' if rep.get('_pass') else 'FAIL'}"
          f" ({len(produced)} files compared, {n_bytes} byte-identical)", flush=True)
    if not rep.get("_pass"):
        raise SystemExit("published gate failed; the replicate runs are not comparable")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sets", default=",".join(DEFAULT_SETS),
                    help=f"comma list of {', '.join(SET_ORDER)} "
                         f"(default: all but transfer)")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help=f"parallel classical runs (default {DEFAULT_WORKERS}, "
                         f"capped at {MAX_WORKERS}); lower it if swap grows")
    ap.add_argument("--cnn-workers", type=int, default=1,
                    help="parallel CNN retrains (default 1)")
    ap.add_argument("--dry-run", action="store_true",
                    help="list the jobs (done / todo / mismatch) and exit")
    ap.add_argument("--force-gate", action="store_true",
                    help="re-evaluate the published gate even if gate.json exists")
    a = ap.parse_args()
    unknown = set(a.sets.split(",")) - set(SET_ORDER)
    if unknown:
        raise SystemExit(f"unknown set(s) {sorted(unknown)}")
    sets = [s for s in SET_ORDER if s in a.sets.split(",")]
    workers = max(1, min(a.workers, MAX_WORKERS))
    jobs = build_jobs(sets)
    if a.dry_run:
        for j in jobs:
            if (j["out"] / "timing.json").exists():
                bad = meta_mismatch(j)
                tag = "MISMATCH " if bad else "done "
            else:
                tag = "todo "
            print(tag + " ".join(command(j)[3:]))
        return
    timing_path = RUNS / "pool_timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    classical = [j for j in jobs if j["kind"] == "classical"]
    cnn = [j for j in jobs if j["kind"] == "cnn"]
    failed = []
    # the published run first: it is the gate for everything else
    first = [j for j in classical if j["set"] == "rep0" and j["name"] == "published"]
    if first:
        _, bad = run_pool(first, 1)
        if bad:
            raise SystemExit("published run failed: " + "; ".join(bad))
    gate_published(a.force_gate)
    for s in sets:
        js = [j for j in classical if j["set"] == s and j not in first]
        if js:
            todo = sum(not (j["out"] / "timing.json").exists() for j in js)
            wall, bad = run_pool(js, workers)
            failed += bad
            if todo:
                timing[s] = {"runs": len(js), "ran": todo, "workers": workers,
                             "wall_s": round(wall)}
    if cnn:
        todo = sum(not (j["out"] / "timing.json").exists() for j in cnn)
        cw = max(1, min(a.cnn_workers, MAX_WORKERS))
        wall, bad = run_pool(cnn, cw)
        failed += bad
        if todo:
            timing["cnn"] = {"runs": len(cnn), "ran": todo, "workers": cw,
                             "wall_s": round(wall)}
    RUNS.mkdir(parents=True, exist_ok=True)
    timing_path.write_text(json.dumps(timing, indent=1))
    missing = [f"{j['set']}/{j['name']}" for j in jobs if not finished(j)]
    print(f"[run] {len(jobs) - len(missing)}/{len(jobs)} runs finished"
          + (f"; unfinished or mismatched: {', '.join(missing[:10])}" if missing else ""))
    if failed:
        print("[run] failed: " + "; ".join(failed[:10]), flush=True)
    if failed or missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
