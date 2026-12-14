# Detection thresholds for time-lapse seismic CO₂ monitoring

Code, result tables and figures for the manuscript "Repeatability-dependent
detection thresholds for time-lapse seismic CO₂ monitoring" by Moses Falowo
(submitted).

The study is a Sleipner-like synthetic experiment. Gassmann fluid substitution
under four mixing treatments feeds one-dimensional layer models, checked
against two-dimensional finite-difference gathers. Survey nonrepeatability is
calibrated to normalized root-mean-square (NRMS) differences from 10% to 60%.
Four detectors (windowed energy, a clean-template matched filter, a
generic-template filter and a convolutional neural network) are run as
hypothesis tests at a false-alarm probability of 0.05 in each of 1728 cells,
giving the smallest detectable CO₂ layer as a function of repeatability.
Published Sleipner observables serve as a consistency check.

## Contents

| Path | What it holds |
|------|---------------|
| `src/` | Fluid, rock-physics, modelling, noise, detection and analysis modules |
| `src/figures/` | One script per figure |
| `tests/` | pytest suite (physics and environment checks) |
| `results/` | Every result table the paper uses (CSV), plus the two intermediate arrays (`.npz`) that four figure scripts read |
| `figures/manuscript/` | The figures as vector PDF and 600 dpi PNG |
| `manuscript/` | Only what `scripts/build_numbers.py` writes: the number ledger (`numbers.json`, `numbers.tex`), Table 1 (`table1.tex`) and the reference list (`references.bib`). The manuscript text is not included |
| `background_replicates/` | Replication over replicate background earths and noise draws: `summary/` holds its outputs, `README.md` explains the runs |
| `scripts/` | `build_numbers.py` and the replication pipeline (`preprint_background/`) |
| `notebooks/` | The master notebook that runs the whole study (outputs cleared) and the script that generates it |
| `report/references.bib` | Sources of the literature values used in the code |

## Setup

Python 3.12. The primary environment is macOS on Apple silicon; Devito's
multithreading there needs `libomp` (`brew install libomp`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

`requirements.txt` pins the direct dependencies; `requirements-frozen.txt`
lists the full environment used to build and check this release. The
notebook expects a Jupyter kernel named `co2-detectability`:

```bash
python -m ipykernel install --user --name co2-detectability --display-name "Python (co2-detectability)"
```

## Reproduce the numbers

```bash
python scripts/build_numbers.py
git status --short manuscript/
```

`build_numbers.py` recomputes every value the manuscript quotes from the
tables in `results/` and `background_replicates/summary/`, asserts the
headline invariants, and rewrites the four files in `manuscript/`. No output
from `git status` means the numbers reproduce.

## Reproduce the figures

Each command rebuilds one figure from the committed files and writes it to
`figures/manuscript/`, in seconds (Figures 4 and S5 take up to half a minute).
The scripts for Figures 2, 3, S1 and S3 also recompute their results table;
they compare it with the committed one and report any mismatch rather than
overwriting it. Figure 8 reads the saved 2D sections. With `--recompute` it
reruns the finite-difference modelling instead, and then rewrites
`results/sections2d/representative_sections.npz` and
`results/sections2d_metadata.csv`.

| Paper figure | File | Command |
|---|---|---|
| 1 | `F01_workflow` | `python -m src.figures.f01_workflow` |
| 2 | `F03_rockphysics_saturation` | `python -m src.figures.f03_rockphysics_saturation` |
| 3 | `F04_wedge_tuning` | `python -m src.figures.f04_wedge_tuning` |
| 4 | `F07_noise_calibration` | `python -m src.figures.f07_noise_calibration` |
| 5 | `F12_stat_distributions` | `python -m src.figures.f12_stat_distributions` |
| 6 | `F11_pd_heatmaps` | `python -m src.figures.f11_pd_heatmaps` |
| 7 | `F09_threshold_curves` | `python -m src.figures.f09_threshold_curves` |
| 8 | `F06_sections2d` | `python -m src.figures.f06_sections2d` |
| 9 | `F10_sensitivity_tornado` | `python -m src.figures.f10_sensitivity_tornado` |
| 10 | `F13_field_anchor` | `python -m src.figures.f13_field_anchor` |
| S1 | `F02_fluid_pt_grid` | `python -m src.figures.f02_fluid_pt_grid` |
| S2 | `S01_cnn_training_curves` | `python -m src.figures.s_phase6_supplement` (writes S01 to S04) |
| S3 | `F05_wedge_4d_attributes` | `python -m src.figures.f05_wedge_4d_attributes` |
| S4 | `S04_achieved_nrms_distributions` | `python -m src.figures.s_phase6_supplement` |
| S5 | `F08_roc_curves` | `python -m src.figures.f08_roc_curves` |
| S6 | `S06_pd_heatmaps_15hz` | `python -m src.figures.s06_s07_pd_heatmaps_supplement` (writes S06 and S07) |
| S7 | `S07_pd_heatmaps_45hz` | `python -m src.figures.s06_s07_pd_heatmaps_supplement` |
| S8 | `S02_cnn_seed_variability` | `python -m src.figures.s_phase6_supplement` |
| S9 | `S03_matched_vs_mismatched` | `python -m src.figures.s_phase6_supplement` |
| S10 | `S05_sensitivity_grids` | `python -m src.figures.s05_sensitivity_grids` |

Figure S5 retrains one neural network to get its scores, so on a different
machine or torch device its curves can differ slightly from the committed file.
The PNG of Figure 2 can differ from run to run in about 100 edge pixels,
by at most 2 of 255, from floating-point noise below the precision of the
PDF; its PDF is identical every time.

## Run the study from scratch

`notebooks/00_full_study.ipynb` runs the whole study in order. Open it in
Jupyter or VS Code with the `co2-detectability` kernel, or run it headless:

```bash
jupyter execute --kernel_name=co2-detectability notebooks/00_full_study.ipynb
```

Set
`FULL_RUN = True` for the full-size study, which takes hours on a laptop; the
neural network trains on Apple MPS or CUDA when available. The default,
`QUICK_RUN`, is a reduced Monte Carlo smoke test (about 6 minutes on an
Apple M4 Pro) that regenerates every figure with fewer samples. It
overwrites committed files in `results/` and `figures/manuscript/`, so
restore them afterwards with `git restore results figures/manuscript`. The
notebook reuses the saved 2D sections for Figure 8; delete
`results/sections2d/representative_sections.npz` first to rerun that
modelling.

The background-earth replication is described in
`background_replicates/README.md`. `run_replicates.py` writes about 150 MB of
runs to `background_replicates/runs/` (not included; one to two hours with
several workers), and `summarize.py` turns them into `summary/`. The ten
transfer values in `summary/transfer_backgrounds.*` come from
`scripts/preprint_background/transfer_backgrounds.py`, which reads the 2D
transfer sections that `python -m src.run_transfer_modeling` writes
(`results/sections2d/transfer_sections.npz`, 54 MB, not included).

## Reproducibility notes

The global seed and seeding utility are in `src/config.py` (`set_seeds()`).
On Apple's MPS backend, neural-network training is not bitwise deterministic
run to run, even when seeded.

## Differences from the working repository

This release is a snapshot of the code at the version used for the submitted
manuscript. Against the working repository:

- Only the master notebook is included, with outputs cleared. The per-phase
  notebooks were exploratory records that no longer match the final code.
  In the master notebook, the pointer to them is removed, the `QUICK_RUN`
  time is the measured one, and the text of the Colab setup, Phase 4,
  Phase 5 and wrap-up cells matches what those cells read and write.
- Three files that the working repository does not track are added: the two
  `.npz` arrays in `results/` and `background_replicates/gate_reference_digests.json`.
- `report/references.bib` has its verification notes removed, and
  `results/sleipner_literature_verification.json` has its log of failed
  download attempts removed, with the two notes that referred to it
  reworded.
- The replication scripts no longer contain two hooks into a separate
  project that is not part of this release (a cross-check in
  `harness.py selfcheck` and an extra output of `summarize.py`). Their
  run instructions now start from the repository root, their comments on
  which `.npz` files are tracked are corrected, and
  `background_replicates/README.md` is updated to match, including the
  transfer-background step.
- Five files in `background_replicates/summary/` are regenerated from the
  replicate runs with this code. `per_run_values.csv`,
  `cnn_ledger_values.csv` and `cnn_dependent_keys.json` predated later
  ledger keys; `transfer_regenerated.json` predated the revised transfer
  table in `results/transfer_1d2d.csv`; `method_checks.json` no longer
  records the removed cross-check. The values the manuscript uses are
  unchanged.
- Comments and docstrings in `src/figures/style.py`,
  `src/figures/f06_sections2d.py` and `scripts/build_numbers.py` that
  pointed to manuscript files not in this release, or described a shipped
  `.npz` as untracked, are corrected. `build_numbers.py` no longer writes a
  stale comment line into the header of `manuscript/src-tex/references.bib`.
- In `src/figures/f10_sensitivity_tornado.py`, one consistency assertion now
  applies only to the full-size results, so the notebook's `QUICK_RUN`
  completes. Figure 9 is unchanged.
- `F01_workflow` is re-rendered in the environment of
  `requirements-frozen.txt` (pixel-identical; the earlier file came from
  another Matplotlib build), so rerunning its script leaves it unchanged.

## License

MIT; see `LICENSE`. To cite this code, see `CITATION.cff`.
