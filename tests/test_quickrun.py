"""QUICK_RUN consistency (master notebook smoke-test mode, src.config).

The reduced Monte Carlo constants are import-time bindings gated on the
CO2_QUICK_RUN environment variable, so they are checked in a fresh
subprocess; the in-process test suite continues to exercise the default
full-size constants (tests/test_detect.py pins those).
"""

from __future__ import annotations

import os
import subprocess
import sys

CHECK = r"""
import numpy as np
from src.config import QUICK_RUN
from src.detect import N_NULL, N_SIGNAL, SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL
from src.cnn import TRAIN_SEEDS
from src.run_transfer_detection import N_NULL_2D, N_SIG_2D, TRANSFER_NPZ
from src.run_transfer_modeling import OUT_NPZ, TRANSFER_CELLS

assert QUICK_RUN
assert N_SIGNAL < 150 and N_NULL < 1200
idx = np.arange(N_SIGNAL)
tr, va, te = idx[SPLIT_TRAIN], idx[SPLIT_VAL], idx[SPLIT_TEST]
assert len(tr) and len(va) and len(te)
assert len(tr) + len(va) + len(te) == N_SIGNAL  # disjoint cover
assert len(np.intersect1d(tr, va)) == 0
assert len(np.intersect1d(tr, te)) == 0
assert len(np.intersect1d(va, te)) == 0
assert len(TRAIN_SEEDS) >= 2  # S02 needs a seed spread
# quick transfer run must never overwrite the full-study npz
assert OUT_NPZ.name == TRANSFER_NPZ.name == "transfer_sections_quick.npz"
assert N_SIG_2D < 100 and N_NULL_2D < 1200
assert all((h, s) in
           ((1.0, 0.8), (2.0, 0.8), (3.0, 0.8), (5.0, 0.8), (10.0, 0.8),
            (15.0, 0.8), (25.0, 0.8), (10.0, 0.4))
           for h, s in TRANSFER_CELLS)  # subset of the full cells
print("quick-run constants consistent")
"""


def test_quick_run_constants_consistent() -> None:
    env = dict(os.environ, CO2_QUICK_RUN="1")
    res = subprocess.run(
        [sys.executable, "-c", CHECK], env=env, capture_output=True,
        text=True, timeout=120,
    )
    assert res.returncode == 0, res.stderr
    assert "consistent" in res.stdout
