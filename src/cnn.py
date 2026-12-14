"""CNN detector for the Phase 6 grid (PyTorch; CUDA > MPS > CPU).

Design: ONE CNN per (NRMS level, frequency) - not
per cell - trained jointly across all (thickness, saturation) cells
with balanced classes, and evaluated CELL-WISE on strictly held-out
realizations. Train/validation/test splits are disjoint by realization
index within each cell's deterministic stream (src.detect:
realizations 0-89 train, 90-109 validation, 110-149 test); null
training/validation data come from dedicated seed streams disjoint
from the 1200 threshold/test nulls. Every reported CNN metric is a
held-out test value. Results are reported across >= 3 training seeds
(mean and standard deviation).

Inputs are windowed difference traces scaled by a per-(NRMS, f)
constant (the median null energy statistic), NOT per-trace normalized:
per-trace normalization would erase the amplitude cue that carries most
of the detectability. The detection statistic for ROC purposes is the
network's logit.

Determinism note: all RNGs are seeded per training seed,
but bitwise run-to-run determinism is NOT guaranteed on the MPS
backend; the >= 3-seed spread is the reported variability measure. For
an exactly deterministic rerun, set the device to CPU (slower) or run
the notebook on Colab CUDA where src.config.set_seeds applies the
deterministic cuDNN flags.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.detect import (
    SATURATIONS,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    THICKNESSES_M,
    NoiseScales,
    auc_mannwhitney,
    cell_rng,
    detection_probability,
    detection_window,
    generate_cell_signal_diffs,
    generate_null_stats,
    noise_reference_rms,
    threshold_at_pfa,
)
from src.modeling1d import DT_S
from src.noise import make_survey_pair

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# QUICK_RUN (master notebook smoke test, src.config): shorter training,
# two seeds (S02 needs >= 2 for a seed spread). Full run: 30/5/(0,1,2).
from src.config import QUICK_RUN

EPOCHS: int = 8 if QUICK_RUN else 30
BATCH: int = 256
LR: float = 1e-3
PATIENCE: int = 3 if QUICK_RUN else 5
TRAIN_SEEDS: tuple[int, ...] = (0, 1) if QUICK_RUN else (0, 1, 2)


class SmallCNN(nn.Module):
    """Three-block 1D CNN -> global average pool -> linear logit (23,361 par)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 9, padding=4), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _null_block(lib: dict, f_dom: float, nrms: float, scales: NoiseScales,
                kind: str, n: int) -> np.ndarray:
    """Dedicated null difference block (train or val), disjoint seeds."""
    base = lib[f"base_{int(f_dom)}"]
    w = detection_window(f_dom)
    ref = noise_reference_rms(lib, f_dom)
    params = scales.params(f_dom, nrms)
    rng = cell_rng(kind, f_dom, nrms)
    out = np.empty((n, int(w.sum())))
    for i in range(n):
        a, b = make_survey_pair(base, base, DT_S, f_dom, params, rng,
                                signal_rms_ref=ref)
        out[i] = (b - a)[w]
    return out


@dataclass
class EnsembleData:
    """All data for one (NRMS, frequency) CNN; float32 inputs, scaled."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    sig_test_by_cell: dict   # (h, s) -> [40, n_w]
    null_test: np.ndarray    # the canonical 1200 threshold nulls (scaled)
    scale: float


def build_ensemble_data(lib: dict, f_dom: float, nrms: float,
                        scales: NoiseScales) -> EnsembleData:
    """Generate train/val/test data for one (NRMS, f) ensemble."""
    sig_train, sig_val = [], []
    sig_test_by_cell: dict = {}
    for h in THICKNESSES_M:
        for s in SATURATIONS:
            d = generate_cell_signal_diffs(lib, f_dom, nrms, h, s, scales)
            sig_train.append(d[SPLIT_TRAIN])
            sig_val.append(d[SPLIT_VAL])
            sig_test_by_cell[(h, s)] = d[SPLIT_TEST]
    sig_train = np.concatenate(sig_train)
    sig_val = np.concatenate(sig_val)
    # balanced classes: one training/validation null per signal example
    null_train = _null_block(lib, f_dom, nrms, scales, "cnn-null-train",
                             len(sig_train))
    null_val = _null_block(lib, f_dom, nrms, scales, "cnn-null-val",
                           len(sig_val))
    null_test, _ = generate_null_stats(lib, f_dom, nrms, scales)
    # Input scale from the TRAINING nulls (not the held-out threshold
    # nulls): one ensemble constant either way, but it keeps strict
    # train/test hygiene.
    scale = float(np.median(np.sqrt(np.mean(null_train**2, axis=1))))
    x_train = np.concatenate([sig_train, null_train]).astype(np.float32)
    y_train = np.concatenate(
        [np.ones(len(sig_train)), np.zeros(len(null_train))]
    ).astype(np.float32)
    x_val = np.concatenate([sig_val, null_val]).astype(np.float32)
    y_val = np.concatenate(
        [np.ones(len(sig_val)), np.zeros(len(null_val))]
    ).astype(np.float32)
    return EnsembleData(
        x_train / scale, y_train, x_val / scale, y_val,
        {k: (v / scale).astype(np.float32)
         for k, v in sig_test_by_cell.items()},
        (null_test / scale).astype(np.float32), scale,
    )


def _logits(model: nn.Module, x: np.ndarray,
            device: torch.device) -> np.ndarray:
    model.train(False)  # inference mode
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 2048):
            t = torch.from_numpy(x[i:i + 2048]).float()[:, None, :].to(device)
            out.append(model(t).cpu().numpy())
    return np.concatenate(out)


def train_one(data: EnsembleData, seed: int,
              device: torch.device) -> tuple[nn.Module, pd.DataFrame]:
    """Train one CNN; early stopping on validation AUC; returns curves."""
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()
    n = len(data.x_train)
    best_auc, best_state, best_epoch, wait = -1.0, None, -1, 0
    curves = []
    for epoch in range(EPOCHS):
        model.train(True)
        perm = np_rng.permutation(n)
        ep_loss = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            xb = torch.from_numpy(data.x_train[idx]).float()[:, None, :].to(device)
            yb = torch.from_numpy(data.y_train[idx]).float().to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(idx)
        val_logits = _logits(model, data.x_val, device)
        val_auc = auc_mannwhitney(val_logits[data.y_val == 1],
                                  val_logits[data.y_val == 0])
        curves.append({"epoch": epoch, "train_loss": ep_loss / n,
                       "val_auc": val_auc, "seed": seed})
        if val_auc > best_auc:
            best_auc, best_epoch, wait = val_auc, epoch, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.to(device)
    df = pd.DataFrame(curves)
    df["best_epoch"] = best_epoch
    return model, df


def evaluate_cellwise(model: nn.Module, data: EnsembleData,
                      device: torch.device,
                      p_fas: tuple[float, ...] = (0.05, 0.01)) -> pd.DataFrame:
    """Held-out cell-wise AUC and P_D at fixed P_FA from test logits."""
    null_logits = _logits(model, data.null_test, device)
    thresholds = {p: threshold_at_pfa(null_logits, p) for p in p_fas}
    rows = []
    for (h, s), x in data.sig_test_by_cell.items():
        logits = _logits(model, x, device)
        row = {"thickness_m": h, "s_co2": s,
               "auc": auc_mannwhitney(logits, null_logits)}
        for p, thr in thresholds.items():
            row[f"pd_pfa{p:g}"] = detection_probability(logits, thr)
        rows.append(row)
    return pd.DataFrame(rows)


def run_cnn_grid(lib: dict, scales: NoiseScales,
                 frequencies: tuple[float, ...],
                 nrms_levels: tuple[float, ...],
                 seeds: tuple[int, ...] = TRAIN_SEEDS
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/evaluate one CNN per (NRMS, f) x seed; results + curves."""
    from src.config import get_torch_device, set_seeds

    set_seeds()
    device = get_torch_device()
    print(f"[cnn] device: {device}", flush=True)
    all_rows, all_curves = [], []
    for f_dom in frequencies:
        for nrms in nrms_levels:
            data = build_ensemble_data(lib, f_dom, nrms, scales)
            for seed in seeds:
                model, curves = train_one(data, seed, device)
                res = evaluate_cellwise(model, data, device)
                res["f_dom_hz"] = f_dom
                res["nrms_target"] = nrms
                res["train_seed"] = seed
                res["detector"] = "cnn"
                curves["f_dom_hz"] = f_dom
                curves["nrms_target"] = nrms
                all_rows.append(res)
                all_curves.append(curves)
            print(f"[cnn] f={f_dom:.0f} Hz NRMS={nrms:.0f}%: "
                  f"{len(seeds)} seeds done", flush=True)
    return (pd.concat(all_rows, ignore_index=True),
            pd.concat(all_curves, ignore_index=True))
