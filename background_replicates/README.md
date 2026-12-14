# Background-draw replication

The preprint draws its band-limited background reflectivity once per frequency
(`src/detect.py` `_background_trace`, keyed `SeedSequence((42, 99, int(f_dom)))`), so its
15, 30 and 45 Hz chains sit on different random earths. This folder holds the replication
of every background-dependent claim: the classical chain (and the CNN at its four headline
ensembles) re-run on replicate background earths and noise streams, and the summaries and
numbers built from those runs.

`src/` is imported unchanged. `scripts/preprint_background/harness.py` replaces the
background generator, the noise-stream keys (`cell_rng`) and the output directory in-process
(monkeypatching), so nothing under `src/` or `results/` is written; inside the repository the
harness writes only below `runs/`. The published-mode rerun (`runs/rep0/published`) is gated
against `results/`: the nine tracked core CSVs and the two core NPZs are byte-identical.

## Sets

| Set | Background | Noise streams | Scales | Parts | Runs |
|---|---|---|---|---|---|
| `rep0` | published, plus earths E = 0-49: one frequency-independent white series `SeedSequence((42, 99, 1000 + E))`, band-limited by each frequency's Ricker | published | recalibrated | calib, grid, analysis, fulltest, nrms, sens, anchor | 1 + 50 |
| `iid` | earths 20-49 | redrawn: tag 5000 + 100 + E on every `cell_rng` key | recalibrated | calib, grid, analysis, nrms | 30 |
| `pub` | published (per frequency) | noise reps 1-3 (tag 5000 + rep); rep 0 is `rep0/published` | recalibrated | calib, grid, analysis | 3 |
| `crossed` | earths 0-9 | noise reps 1-2; rep 0 is the `rep0` run | recalibrated | calib, grid, analysis (+ nrms on earths 3-9) | 20 |
| `pubscale` | earths 0-49 | published | published `results/` scales (bracket) | core, as `rep0` | 50 |
| `checks` | `pubkey:15/30/45`: one frequency-independent draw keyed like the published draw at f = K | published | recalibrated, and published | core | 6 |
| `cnn` | published (control) and earths 0-9 | published | from the `rep0` run | CNN retrain, 15/30/45 Hz at NRMS 60 and 30 Hz at NRMS 50, 3 seeds | 11 |
| `transfer` (optional) | published | published | recalibrated | calib, grid, transfer (1D-2D; about 20 min) | 1 |
| `transfer_bg` | 2D background keys (42, 77, 1000 + B), B = 0-19; B = -1 is the published key (control) | published | published | transfer only, 1D grid held fixed (`scripts/preprint_background/transfer_backgrounds.py`; about 20 min each) | 1 + 20 |

The crossed set runs nrms only on earths 3-9 because earths 0-2 were first run without it.
The split is kept so that `summary/realizations.csv` reproduces the original replication row
for row. As a result the achieved-NRMS tests (`R05*`, `R37*`) and `ach_*` quantities that
`tests_by_set.csv` and `quantities_by_set.csv` report for the `cross` and `pubx4` sets use only
the runs that include nrms (n = 24, with earths 0-2 once and 3-9 three times, and n = 1). No
verdict or quoted number uses them.

The `checks` set is a method check, not a replicate: at f = K a `pubkey:K` run sees the
published background, so its rows at that frequency must equal `results/`
(`summary/method_checks.json`). The `transfer` set re-runs the published 1D-2D transfer part
with the current code; it needs `results/sections2d/transfer_sections.npz` (gitignored, written
by the 2D modelling) and is therefore never in the default run.

## Run order

```bash
# from the repository root
# 1. All runs except transfer (resumable; --sets selects, --dry-run lists). The published
#    run goes first and must pass the gate before any other job starts.
.venv/bin/python -I -B scripts/preprint_background/run_replicates.py
#    optional: the transfer regeneration
.venv/bin/python -I -B scripts/preprint_background/run_replicates.py --sets transfer
# 2. Summaries, verdicts, numbers and macros
.venv/bin/python -I -B scripts/preprint_background/summarize.py
# 3. Optional: the 2D-background replicates of the transfer check (about 20 min per
#    background; needs the 2D transfer sections that `python -m src.run_transfer_modeling` writes)
.venv/bin/python scripts/preprint_background/transfer_backgrounds.py run \
    --sections results/sections2d/transfer_sections.npz
.venv/bin/python scripts/preprint_background/transfer_backgrounds.py summarize
```

Resume and failures. A run whose `timing.json` exists is skipped when its `meta.json` matches
the job (mode, parts, scales, noise rep; for the CNN cells, seeds and scales file). A mismatch
is reported and the run is not reused; delete that directory to redo it. A directory without
`timing.json` (a failed or interrupted run) is moved to `<name>.incomplete` before the job runs
again, so no partial file is read back. The driver exits 1 if the gate fails or any run is
unfinished, failed or mismatched. `summarize.py` stops unless every run of rep0, iid, pub,
crossed, pubscale and cnn is finished; `--allow-incomplete` summarises what exists, but only
into a scratch `--out`, and stamps `numbers.json` `"partial": true`.

Memory and disk. Every classical worker holds the full detection grid in memory. On the
24 GB, 12-core development machine with desktop applications open, 10 workers pushed swap to
about 22 GB, which filled the shared disk (ENOSPC) and failed the pubscale and CNN runs. The
driver default is therefore 6 workers (`--workers`, capped at 10). Keep about 25 GB free for
swap plus the 150 MB of run outputs, watch free disk and swap during step 1, and if a run
fails with ENOSPC, resume with fewer workers (for example `--workers 4`).

Wall times measured with 10 workers: `rep0` about 22 min, `iid` + `pub` + `crossed` about
13 min, `pubscale` about 21 min; with the default 6 the classical sets take roughly 1.6 times
as long. `checks` takes about 6 min with 4 workers, and `cnn` 15-40 min (one run at a time on
the default torch device, 1.5-3.5 min per earth). A single core-parts run takes about 2.5 min
alone. `summarize.py` takes a few minutes.

The CNN trains on torch's default device (MPS here). `src/cnn.py` notes that bitwise
run-to-run determinism is not guaranteed there. The published control retrain is checked
against `results/detection_cnn_per_seed.csv` in `summary/cnn_control_check.json`.

## Fresh clone

The gate's nine CSV references are tracked in `results/`, and so is the NPZ reference
`results/raw_stats_representative.npz`. The other NPZ reference,
`results/signals1d/signal_library.npz`, exists only after the main pipeline has run; without
it the gate compares the rerun's NPZ with the content digest in
`gate_reference_digests.json` (written by `harness.py digests` on a machine that has the
references). The transfer set additionally
needs `results/sections2d/transfer_sections.npz`.

## Committed and ignored

- `runs/` (gitignored): one directory per run with the harness output CSVs and NPZs,
  `meta.json` and `timing.json`, plus a `.log` per run and `pool_timing.json`. Regenerable by step 1.
- `runs/transfer_bg/` at the repository root (gitignored): one directory per 2D background from
  step 3, read by `transfer_backgrounds.py summarize`.
- `gate_reference_digests.json` (committed): content digests of the two NPZ references. The gate
  uses a digest when the local file is missing, as `results/signals1d/signal_library.npz` (not
  tracked) is in a fresh clone.
- `summary/` (committed, small CSV/JSON/TeX), written by step 2:
  - `realizations.csv`: one row per realization (pub, rep0, cross, iid; metrics and `T.` tests).
  - `tests_by_set.csv` (k/n with Wilson and Clopper-Pearson 95% intervals),
    `quantities_by_set.csv`, `anova_crossed.csv`.
  - `per_run_values.csv`: manuscript-ledger `L.` and claim `C.` values per core run.
  - `cnn_dependent_keys.json`.
  - `claims_summary.csv`, `claims_keys_summary.csv`, `cross_frequency.csv`, `band_vs_earth.csv`,
    `subclaim_checks.json`.
  - `cnn_control_check.json`, `cnn_values.csv`, `cnn_ledger_values.csv`.
  - `per_claim_verdicts.csv`: the rule-based verdict per claim and `verdict_recorded`, the
    verdict assigned in the claim-by-claim review of these results (November 2026); that column
    is the committed record of those verdicts.
  - `numbers.json`: every number quoted in the proposed journal text, each with its source, plus
    the CNN statistics of the verdict table (`cnn_table`).
  - `numbers_background.tex`: one `\nBg...` macro per quoted number, rounded as quoted
    (`scripts/preprint_background/macros.py`), for the journal text to `\input`, as the
    manuscript does with `manuscript/src-tex/numbers.tex`.
  - `method_checks.json`: the `checks` set at f = K against `results/`, the
    background-independent columns of every run against `results/`, and `harness.py selfcheck`
    (the module-level names `install()` patches, and the replacement backgrounds).
  - `transfer_regenerated.json` (only after the transfer set): the transfer ledger values
    (`tr_mean_dauc`, `tr_spearman`, `tr_worst_2d`, `tr_call_disagree`, ...) of the rerun
    against `results/transfer_1d2d.csv`.
  - `transfer_backgrounds.csv` (one row per 2D background) and `transfer_backgrounds.json` (the
    counts the manuscript quotes): written by step 3, not by step 2.

## Scratch analyses not carried over

The original replication also had exploratory scripts on the per-run table (correlations
between claims, joint ranks, calibration spread, unpaired contrasts, wavelet correlation, and
the first noise-replicate analyses). They feed no verdict or quoted number; their quantities
that are quoted are computed here (`cross_frequency.csv` for the unpaired contrasts,
`anova_crossed.csv` for the noise decomposition, `subclaim_checks.json` for the sub-claims).
The pubkey runs, the invariants check, the patch audit and the Clopper-Pearson intervals were
carried over (`checks` set, `method_checks.json`, `tests_by_set.csv`).
