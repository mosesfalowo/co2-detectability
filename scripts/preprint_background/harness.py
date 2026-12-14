"""Background-draw harness: the preprint's classical chain on a chosen
background earth and noise stream, with src/ imported unchanged.

The preprint (src/detect.py _background_trace) draws its band-limited
background reflectivity once per frequency, keyed
SeedSequence((SEED, 99, int(f_dom))), so the 15, 30 and 45 Hz chains sit
on different random earths. This module re-runs the background-dependent
parts of the chain with the background generator, the noise-stream keys
and the output directory replaced in-process. Nothing under src/ or
results/ is written.

Background modes (--mode)
  published   src.detect._background_trace unchanged (the published chain).
  earth:E     one frequency-independent white reflectivity draw keyed
              SeedSequence((SEED, 99, 1000 + E)), band-limited by each
              frequency's Ricker spectrum and scaled as the original (RMS in
              the detection window = BACKGROUND_REL x deep-window reference
              RMS).
  pubkey:K    frequency-independent draw keyed SeedSequence((SEED, 99, K));
              pubkey:30 is the published 30 Hz earth seen at all three
              frequencies.

Noise stream (--noise-rep)
  0           the published src.detect.cell_rng keys.
  R > 0       every cell_rng key gets a trailing tag 5000 + R (signal, null
              and CNN-null streams alike). Only calib, grid, analysis and
              nrms are allowed with R > 0.

Noise scales (--scales)
  recalibrate (default) NoiseScales.load_or_calibrate() re-solves the
              per-(f, NRMS) master scale on this background's null trace;
              written to OUT/noise_calibration_phase6.csv.
  published   copy results/noise_calibration_phase6.csv and reuse those
              scales (NRMS then drifts with the background).

Parts (--parts, comma list; "core" = calib,grid,analysis,fulltest,nrms,
sens,anchor; "all" = core,transfer)
  calib     noise_calibration_phase6.csv   (NoiseScales.load_or_calibrate)
  grid      detection_grid.csv [+ signals1d/signal_library.npz in published
            mode]                          (src.run_phase6_grid.main)
  analysis  min_detectable.csv, raw_stats_representative.npz
                                           (src.run_phase6_analysis.main)
  fulltest  classical_fulltest_30hz.csv, classical_fulltest_summary.csv
  nrms      achieved_nrms_production.csv   (src.run_production_nrms.main)
  sens      sensitivity_oat.csv, sensitivity_factorial.csv
  anchor    field_anchor_comparison.csv    (src.field_anchor.comparison_table)
  transfer  transfer_1d2d.csv (30 Hz 2D sections, about 15 min; not in core;
            reads OUT/detection_grid.csv, so run it with calib,grid).
            results/transfer_1d2d.csv is the table regenerated from the
            current code for Version 2 of the preprint.
  cnn       full src.run_phase6_cnn.main (explicit only, never in core or
            all, not exercised by the pipeline; the headline-ensemble
            retrain is cnn.py).
CNN rows of min_detectable.csv: published mode reads the repo's
detection_cnn_per_seed.csv, so the file reproduces in full; earth and pubkey
modes drop the CNN rows and the field-anchor detectable-thickness range then
spans the energy detector and matched filter only.

Output directory: inside the repository only below
background_replicates/runs/ (checked by inode identity, so a case variant
of the repository path is refused too); anywhere outside the repository.

Gate (gate command): OUT against results/. The nine tracked CSVs above
must be produced and equal (max relative difference <= 1e-9, no NaN or
string mismatch). The two NPZs are compared with the local file in
results/ when it exists, else with the content digests committed in
background_replicates/gate_reference_digests.json (digests command, run
on a machine that has them). transfer_1d2d.csv is reported, never gated.
Exits 1 on FAIL.

Self-check (selfcheck command, one mode per process): the module-level
names install() changes against the intended set, and the replacement
backgrounds (pubkey:K equals the published draw at f = K; every mode
keeps the detection-window RMS). summarize.py runs it for
method_checks.json.

Inputs: src/ (imported), results/noise_calibration_phase6.csv (published
scales), results/detection_cnn_per_seed.csv (published-mode CNN rows),
results/sections2d/transfer_sections.npz (transfer part; gitignored, so
only on a machine that has run the 2D modelling).
Outputs: OUT/<the files above>, OUT/meta.json (mode, noise rep, versions,
git HEAD) and OUT/timing.json (wall seconds per part; written last, so its
presence marks a finished run). OUT/gate.json from the gate command.

Run from the repository root:
      .venv/bin/python -I -B scripts/preprint_background/harness.py run \
          --mode published --out background_replicates/runs/rep0/published
      .venv/bin/python -I -B scripts/preprint_background/harness.py gate \
          --out background_replicates/runs/rep0/published
      (normally both through run_replicates.py)
"""

from __future__ import annotations

import os

# one BLAS/FFT thread per process: the driver parallelises across runs
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.pop("CO2_QUICK_RUN", None)  # never the smoke-test sizes

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_RESULTS = REPO / "results"
# harness and CNN runs write only below background_replicates/runs/
WRITABLE = REPO / "background_replicates" / "runs"
# content digests of the two reference NPZs (used when a local file is missing)
REF_DIGESTS = REPO / "background_replicates" / "gate_reference_digests.json"
CORE_PARTS = ("calib", "grid", "analysis", "fulltest", "nrms", "sens",
              "anchor")
ALL_PARTS = CORE_PARTS + ("transfer",)
PART_ORDER = ("calib", "grid", "cnn", "analysis", "fulltest", "nrms", "sens",
              "anchor", "transfer")
NOISE_REP_PARTS = ("calib", "grid", "analysis", "nrms")
NOISE_REP_TAG = 5000


# --------------------------------------------------------------------------- #
# Background and noise-stream replacements
# --------------------------------------------------------------------------- #


def parse_mode(mode: str) -> tuple[str, int | None]:
    if mode == "published":
        return "published", None
    kind, _, val = mode.partition(":")
    if kind in ("earth", "pubkey") and val.lstrip("-").isdigit():
        return kind, int(val)
    raise SystemExit(f"bad --mode {mode!r} (published | earth:E | pubkey:K)")


def make_background(kind: str, val: int | None):
    """Return a drop-in replacement for src.detect._background_trace."""
    import src.detect as D

    if kind == "published":
        return D._background_trace  # untouched original

    from src.config import SEED
    from src.modeling1d import DT_S, N_SAMPLES, ricker_spectrum
    from src.noise import rms

    key = (SEED, 99, 1000 + int(val)) if kind == "earth" else (SEED, 99, int(val))

    def _background_trace(f_dom: float, ref_rms: float,
                          w: np.ndarray) -> np.ndarray:
        # identical to src.detect._background_trace except the seed key,
        # which no longer contains the frequency
        rng = np.random.default_rng(np.random.SeedSequence(key))
        white = rng.standard_normal(N_SAMPLES)
        f_axis = np.fft.rfftfreq(N_SAMPLES, DT_S)
        shaped = np.fft.irfft(
            np.fft.rfft(white) * ricker_spectrum(f_axis, f_dom), N_SAMPLES
        )
        return shaped * (D.BACKGROUND_REL * ref_rms / rms(shaped[w]))

    _background_trace.seed_key = key
    return _background_trace


def make_cell_rng(noise_rep: int):
    """src.detect.cell_rng with a trailing replicate tag on every key."""
    import src.detect as D
    from src.config import SEED

    if noise_rep == 0:
        return D.cell_rng  # untouched original

    def cell_rng(kind, f_dom, nrms, h=-1.0, s=-1.0):
        kind_id = {"signal": 1, "null": 2, "cnn-null-train": 3,
                   "cnn-null-val": 4}[kind]
        key = (SEED, kind_id, int(f_dom * 10), int(nrms * 10),
               int(h * 100) if h >= 0 else 0, int(s * 1000) if s >= 0 else 0,
               NOISE_REP_TAG + noise_rep)
        return np.random.default_rng(np.random.SeedSequence(key))

    return cell_rng


# --------------------------------------------------------------------------- #
# Monkeypatching (in-process only; the repository's src/ and results/ are
# never written)
# --------------------------------------------------------------------------- #


def _same(a: Path, b: Path) -> bool:
    """Same directory on disk. macOS volumes are case-insensitive and
    Path.resolve() keeps the spelling it is given, so compare inode
    identity where both exist and case-folded text otherwise."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(str(a)).casefold() == os.path.normcase(str(b)).casefold()


def check_write(path: Path, allowed: Path) -> Path:
    """Resolve path and refuse it if it lies inside the repository but not
    strictly inside allowed (results/, manuscript/, src/ ... stay unwritten)."""
    path = Path(path).resolve()
    chain = [path, *path.parents]
    if any(_same(p, REPO) for p in chain) and not any(_same(p, allowed) for p in chain[1:]):
        raise SystemExit(f"refusing to write {path}: inside the repository "
                         f"but outside {allowed.relative_to(REPO)}/")
    return path


def check_out(out: Path) -> Path:
    return check_write(out, WRITABLE)


def install(mode: str, out: Path, scales_mode: str = "recalibrate",
            noise_rep: int = 0) -> dict:
    kind, val = parse_mode(mode)
    out = check_out(out)
    out.mkdir(parents=True, exist_ok=True)

    import src.detect as D
    import src.field_anchor as F
    import src.run_classical_fulltest as C
    import src.run_phase6_analysis as A
    import src.run_phase6_grid as G
    import src.run_production_nrms as P
    import src.run_transfer_detection as T
    import src.sensitivity as S

    bg = make_background(kind, val)
    D._background_trace = bg
    S._background_trace = bg          # imported by name in src.sensitivity

    rng = make_cell_rng(noise_rep)
    D.cell_rng = rng
    P.cell_rng = rng                  # imported by name in run_production_nrms

    for mod in (D, A, C, P, S, T, F, G):
        mod.RESULTS_DIR = out
    # the 2D sections are model-once inputs: read them from the repo
    T.TRANSFER_NPZ = REPO_RESULTS / "sections2d" / "transfer_sections.npz"

    if scales_mode == "published":
        shutil.copy(REPO_RESULTS / "noise_calibration_phase6.csv",
                    out / "noise_calibration_phase6.csv")

    _orig_cnn = A.cnn_min_detectable

    def cnn_rows():
        # a retrained CNN in OUT wins; else published mode reads the repo's
        # per-seed table and other modes drop the CNN rows
        if (out / "detection_cnn_per_seed.csv").exists():
            return _orig_cnn()
        if kind != "published":
            return pd.DataFrame()
        A.RESULTS_DIR = REPO_RESULTS
        try:
            return _orig_cnn()
        finally:
            A.RESULTS_DIR = out
    A.cnn_min_detectable = cnn_rows

    if kind != "published":
        # do not write a 3.6 MB signal library per earth
        _orig_lib = D.build_signal_library
        G.build_signal_library = lambda path=None: _orig_lib(None)

    # sanity: the patched functions are what every consumer resolves
    assert D._background_trace is bg and S._background_trace is bg
    assert D.cell_rng is rng and P.cell_rng is rng
    return {"mode": mode, "kind": kind, "value": val,
            "seed_key": list(getattr(bg, "seed_key", ())) or
            "SeedSequence((SEED, 99, int(f_dom)))",
            "scales_mode": scales_mode, "noise_rep": noise_rep,
            "noise_key_tag": NOISE_REP_TAG + noise_rep if noise_rep else None}


def run_parts(parts: list[str], out: Path) -> dict:
    import src.detect as D
    import src.field_anchor as F
    import src.run_classical_fulltest as C
    import src.run_phase6_analysis as A
    import src.run_phase6_grid as G
    import src.run_production_nrms as P
    import src.run_transfer_detection as T
    import src.sensitivity as S

    timing = {}

    def timed(name, fn):
        t0 = time.perf_counter()
        fn()
        timing[name] = round(time.perf_counter() - t0, 2)
        print(f"[harness] {name}: {timing[name]:.1f} s", flush=True)

    if "calib" in parts:
        timed("calib", lambda: D.NoiseScales.load_or_calibrate(
            D.build_signal_library()))
    if "grid" in parts:
        timed("grid", G.main)
    if "cnn" in parts:
        import src.run_phase6_cnn as N   # torch import only when asked
        N.RESULTS_DIR = out
        timed("cnn", N.main)
    if "analysis" in parts:
        timed("analysis", A.main)
    if "fulltest" in parts:
        timed("fulltest", C.main)
    if "nrms" in parts:
        timed("nrms", P.main)
    if "sens" in parts:
        timed("sens", S.main)
    if "anchor" in parts:
        timed("anchor", lambda: F.comparison_table().to_csv(
            out / "field_anchor_comparison.csv", index=False))
    if "transfer" in parts:
        timed("transfer", T.main)
    return timing


def expand_parts(spec: str) -> list[str]:
    out = []
    for p in spec.split(","):
        p = p.strip()
        if p == "core":
            out += list(CORE_PARTS)
        elif p == "all":
            out += list(ALL_PARTS)
        elif p in PART_ORDER:
            out.append(p)
        else:
            raise SystemExit(f"unknown part {p!r}")
    return [p for p in PART_ORDER if p in out]


def git_head() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def run(mode: str, out: Path, parts: str = "core",
        scales: str = "recalibrate", noise_rep: int = 0) -> Path:
    out = check_out(out)
    plist = expand_parts(parts)
    if noise_rep and set(plist) - set(NOISE_REP_PARTS):
        raise SystemExit(f"noise rep {noise_rep}: parts limited to "
                         f"{','.join(NOISE_REP_PARTS)}")
    meta = install(mode, out, scales, noise_rep)
    meta.update(parts=plist, numpy=np.__version__, pandas=pd.__version__,
                git_head=git_head(), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    t0 = time.perf_counter()
    timing = run_parts(plist, out)
    timing["total"] = round(time.perf_counter() - t0, 2)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    print(f"[harness] done {mode} rep {noise_rep} in {timing['total']:.1f} s"
          f" -> {out}", flush=True)
    return out


# --------------------------------------------------------------------------- #
# Gate: compare an output directory with the repo's results/
# --------------------------------------------------------------------------- #

# the nine tracked CSVs must be produced and equal for the gate to pass
GATE_REQUIRED = (
    "noise_calibration_phase6.csv", "detection_grid.csv",
    "min_detectable.csv", "classical_fulltest_30hz.csv",
    "classical_fulltest_summary.csv", "achieved_nrms_production.csv",
    "sensitivity_oat.csv", "sensitivity_factorial.csv",
    "field_anchor_comparison.csv",
)
# compared with the local file in results/ when it exists, else with the
# committed content digest in REF_DIGESTS
GATE_NPZ = ("raw_stats_representative.npz", "signals1d/signal_library.npz")
# reported only: an optional part that needs
# results/sections2d/transfer_sections.npz (see the module docstring)
GATE_INFO = ("transfer_1d2d.csv",)
GATE_FILES = GATE_REQUIRED + GATE_INFO + GATE_NPZ


def npz_digest(path: Path) -> str:
    """SHA-256 over the arrays of an NPZ (names, dtypes, shapes, bytes);
    independent of the zip container."""
    import hashlib
    h = hashlib.sha256()
    with np.load(path) as z:
        for k in sorted(z.files):
            a = np.ascontiguousarray(z[k])
            h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode())
            h.update(a.tobytes())
    return h.hexdigest()


def write_reference_digests() -> dict:
    """Record the digests of the local results/ reference NPZs."""
    d = {f: npz_digest(REPO_RESULTS / f) for f in GATE_NPZ}
    REF_DIGESTS.write_text(json.dumps(d, indent=1) + "\n")
    return d


def compare_csv(a: Path, b: Path) -> dict:
    x, y = pd.read_csv(a), pd.read_csv(b)
    rep = {"rows": [len(x), len(y)], "cols_equal": list(x.columns) == list(y.columns)}
    if len(x) != len(y) or set(x.columns) != set(y.columns):
        rep["ok"] = False
        return rep
    y = y[x.columns]
    maxabs, maxrel, nan_mismatch, str_mismatch = 0.0, 0.0, 0, 0
    worst_col = None
    for c in x.columns:
        if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
            u, v = x[c].to_numpy(float), y[c].to_numpy(float)
            nan_mismatch += int(np.sum(np.isnan(u) != np.isnan(v)))
            m = ~(np.isnan(u) | np.isnan(v))
            if m.any():
                d = float(np.max(np.abs(u[m] - v[m])))
                r = float(np.max(np.abs(u[m] - v[m]) /
                                 np.maximum(np.abs(v[m]), 1e-300)))
                if d > maxabs:
                    maxabs, worst_col = d, c
                maxrel = max(maxrel, r)
        else:
            str_mismatch += int(np.sum(x[c].astype(str).to_numpy()
                                       != y[c].astype(str).to_numpy()))
    rep.update(max_abs_diff=maxabs, max_rel_diff=maxrel, worst_col=worst_col,
               nan_mismatch=nan_mismatch, str_mismatch=str_mismatch,
               ok=(nan_mismatch == 0 and str_mismatch == 0 and maxrel <= 1e-9))
    return rep


def compare_npz(a: Path, b: Path) -> dict:
    x, y = np.load(a), np.load(b)
    keys_ok = sorted(x.files) == sorted(y.files)
    maxabs = 0.0
    if keys_ok:
        for k in x.files:
            if x[k].shape != y[k].shape:
                return {"ok": False, "shape_mismatch": k}
            if x[k].dtype.kind in "fc":
                maxabs = max(maxabs, float(np.max(np.abs(x[k] - y[k]), initial=0)))
    return {"keys_equal": keys_ok, "n_keys": len(x.files),
            "max_abs_diff": maxabs, "ok": keys_ok and maxabs <= 1e-12}


def gate(out: Path) -> dict:
    """Value comparison (and byte equality) of OUT against results/."""
    out = Path(out).resolve()
    digests = json.loads(REF_DIGESTS.read_text()) if REF_DIGESTS.exists() else {}
    report = {}
    for f in GATE_FILES:
        mine, ref = out / f, REPO_RESULTS / f
        if not mine.exists():
            report[f] = {"ok": None, "note": "not produced"}
        elif ref.exists():
            report[f] = (compare_npz if f.endswith(".npz") else compare_csv)(mine, ref)
            report[f]["bytes_equal"] = mine.read_bytes() == ref.read_bytes()
        elif f in digests:
            report[f] = {"ok": npz_digest(mine) == digests[f],
                         "note": "reference not in checkout (gitignored); compared "
                                 "with the committed content digest"}
        else:
            report[f] = {"ok": None, "note": "reference not in checkout (gitignored)"}
        if f in GATE_INFO:
            report[f]["informational"] = True
    # the nine CSVs and both NPZs must be produced; an NPZ without any
    # reference (no local file, no digest) is the only allowed 'ok: None'
    must = GATE_REQUIRED + GATE_NPZ
    missing = [f for f in must if report[f].get("note") == "not produced"]
    report["_pass"] = (not missing and all(report[f].get("ok") for f in GATE_REQUIRED)
                       and all(report[f]["ok"] is not False for f in GATE_NPZ))
    report["_required_missing"] = missing
    (out / "gate.json").write_text(json.dumps(report, indent=1))
    return report


# --------------------------------------------------------------------------- #
# Self-check: what install() changes, and the replacement backgrounds
# --------------------------------------------------------------------------- #


def selfcheck(mode: str, noise_rep: int = 0) -> dict:
    """Run in a fresh process (install() patches it). Snapshot every
    module-level name of the loaded src.* modules, install into a scratch
    directory under runs/, and report (1) the names that changed against
    the intended set, (2) for pubkey:K, that the background at f = K is the
    published one bit for bit and differs at the other frequencies, and (3)
    the detection-window RMS ratio."""
    import types
    import src.detect as D
    import src.field_anchor  # noqa: F401
    import src.run_classical_fulltest  # noqa: F401
    import src.run_phase6_analysis  # noqa: F401
    import src.run_phase6_grid  # noqa: F401
    import src.run_production_nrms  # noqa: F401
    import src.run_transfer_detection  # noqa: F401
    import src.sensitivity  # noqa: F401
    from src.earthmodels import build_wedge, reference_fluids
    from src.modeling1d import synthesize, time_axis
    from src.noise import rms

    mods = {n: m for n, m in sys.modules.items()
            if n.startswith("src") and isinstance(m, types.ModuleType)}

    def snap():
        s = {}
        for n, m in mods.items():
            for k, v in vars(m).items():
                if k.startswith("__"):
                    continue
                if isinstance(v, (int, float, str, bool, tuple, Path)) or v is None:
                    s[f"{n}.{k}"] = repr(v)
                elif isinstance(v, np.ndarray):
                    s[f"{n}.{k}"] = v.tobytes()
                else:
                    s[f"{n}.{k}"] = id(v)
        return s

    kind, val = parse_mode(mode)
    orig_bg = D._background_trace
    before = snap()
    tmp = WRITABLE / "_ledger" / f"_selfcheck_{os.getpid()}"
    try:
        install(mode, tmp, "recalibrate", noise_rep)
        after = snap()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    res_dirs = {f"src.{m}.RESULTS_DIR" for m in (
        "detect", "run_phase6_analysis", "run_classical_fulltest", "run_production_nrms",
        "sensitivity", "run_transfer_detection", "field_anchor", "run_phase6_grid")}
    required = res_dirs | {"src.run_phase6_analysis.cnn_min_detectable"}
    if kind != "published":
        required |= {"src.detect._background_trace", "src.sensitivity._background_trace",
                     "src.run_phase6_grid.build_signal_library"}
    if noise_rep:
        required |= {"src.detect.cell_rng", "src.run_production_nrms.cell_rng"}
    allowed = required | {"src.run_transfer_detection.TRANSFER_NPZ"}
    rep = {"mode": mode, "noise_rep": noise_rep, "changed": changed,
           "unexpected": sorted(set(changed) - allowed),
           "missing": sorted(required - set(changed))}
    base = build_wedge(0.0, 0.0, fluids=reference_fluids())
    t = time_axis()
    deep = (t >= base.t_deep_s - 0.1) & (t <= base.t_deep_s + 0.1)
    bgs = {}
    for f in (15.0, 30.0, 45.0):
        ref = rms(synthesize(np.array([base.t_deep_s]), np.array([base.r_deep]), f)[deep])
        w = D.detection_window(f)
        new, old = D._background_trace(f, ref, w), orig_bg(f, ref, w)
        r = {"window_rms_over_ref": float(rms(new[w]) / ref),
             "equals_published": bool(np.array_equal(new, old))}
        bgs[f"{f:g}"] = r
    rep["background"] = bgs
    ok = not rep["unexpected"] and not rep["missing"] and all(
        abs(r["window_rms_over_ref"] - D.BACKGROUND_REL) < 1e-9 for r in bgs.values())
    if kind == "published":
        ok &= all(r["equals_published"] for r in bgs.values())
    elif kind == "pubkey":
        ok &= all(r["equals_published"] == (float(k) == float(val)) for k, r in bgs.items())
    rep["ok"] = bool(ok)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run parts of the chain into OUT")
    r.add_argument("--mode", default="published")
    r.add_argument("--out", required=True)
    r.add_argument("--parts", default="core")
    r.add_argument("--scales", choices=("recalibrate", "published"),
                   default="recalibrate")
    r.add_argument("--noise-rep", type=int, default=0)
    g = sub.add_parser("gate", help="compare OUT with results/; writes OUT/gate.json")
    g.add_argument("--out", required=True)
    c = sub.add_parser("selfcheck", help="report what install() changes (JSON on stdout)")
    c.add_argument("--mode", default="published")
    c.add_argument("--noise-rep", type=int, default=0)
    sub.add_parser("digests", help="record the results/ NPZ digests in "
                   "background_replicates/gate_reference_digests.json")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.mode, Path(a.out), a.parts, a.scales, a.noise_rep)
    elif a.cmd == "selfcheck":
        print(json.dumps(selfcheck(a.mode, a.noise_rep)))
    elif a.cmd == "digests":
        print(json.dumps(write_reference_digests(), indent=1))
    else:
        rep = gate(Path(a.out))
        for f, x in rep.items():
            if not f.startswith("_"):
                print(f"{f:40s} {x}")
        print("GATE", "PASS" if rep["_pass"] else "FAIL")
        if not rep["_pass"]:
            sys.exit(1)

if __name__ == "__main__":
    main()
