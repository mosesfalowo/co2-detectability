"""Phase 6 CNN campaign writer: trains one CNN per (NRMS, frequency) x
TRAIN_SEEDS and writes results/detection_cnn_per_seed.csv,
results/detection_cnn.csv (seed-aggregated), and
results/cnn_training_curves.csv (the committed regeneration path).
~6 min on MPS.

Run: .venv/bin/python -m src.run_phase6_cnn
"""

from __future__ import annotations

from src.cnn import RESULTS_DIR, run_cnn_grid
from src.detect import FREQUENCIES_HZ, NRMS_TARGETS, NoiseScales, build_signal_library


def main() -> None:
    lib = build_signal_library()
    scales = NoiseScales.load_or_calibrate(lib)
    results, curves = run_cnn_grid(lib, scales, FREQUENCIES_HZ, NRMS_TARGETS)
    results.to_csv(RESULTS_DIR / "detection_cnn_per_seed.csv", index=False)
    curves.to_csv(RESULTS_DIR / "cnn_training_curves.csv", index=False)
    agg = results.groupby(
        ["detector", "f_dom_hz", "nrms_target", "thickness_m", "s_co2"]
    ).agg(
        auc=("auc", "mean"), auc_std=("auc", "std"),
        pd_pfa005=("pd_pfa0.05", "mean"), pd_pfa005_std=("pd_pfa0.05", "std"),
        pd_pfa001=("pd_pfa0.01", "mean"), pd_pfa001_std=("pd_pfa0.01", "std"),
        n_seeds=("train_seed", "nunique"),
    ).reset_index()
    agg.to_csv(RESULTS_DIR / "detection_cnn.csv", index=False)
    print("wrote detection_cnn_per_seed.csv, detection_cnn.csv, "
          "cnn_training_curves.csv")


if __name__ == "__main__":
    main()
