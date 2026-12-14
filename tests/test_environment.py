"""Phase 0 environment tests: imports, seeding, device availability, Devito JIT.

These are the Phase 0 verification checks: pytest runs, all
imports succeed, torch device availability is checked and logged, and Devito
can JIT-compile and run an operator (multithreaded via libomp where available).
"""

from __future__ import annotations

import platform

import numpy as np
import pytest
import torch

from src.config import SEED, get_torch_device, set_seeds


def test_all_direct_dependencies_import() -> None:
    """Every direct dependency in requirements.txt must import."""
    import CoolProp  # noqa: F401
    import matplotlib  # noqa: F401
    import pandas  # noqa: F401
    import scipy  # noqa: F401
    import sklearn  # noqa: F401

    import devito  # noqa: F401  # slow first import (compiler probe)


def test_seeding_is_reproducible() -> None:
    """Two identically seeded runs must produce identical numpy/torch/random draws."""
    import random

    set_seeds(SEED)
    np_a = np.random.standard_normal(16)
    torch_a = torch.randn(16)
    py_a = [random.random() for _ in range(16)]

    set_seeds(SEED)
    np_b = np.random.standard_normal(16)
    torch_b = torch.randn(16)
    py_b = [random.random() for _ in range(16)]

    np.testing.assert_array_equal(np_a, np_b)
    assert torch.equal(torch_a, torch_b)
    assert py_a == py_b


def test_torch_device_detection_and_tensor_op() -> None:
    """Log device availability and verify a tensor op runs on the detected device."""
    cuda = torch.cuda.is_available()
    mps = torch.backends.mps.is_available()
    device = get_torch_device()
    # Printed for the record (visible with pytest -s / in captured output on failure).
    print(
        f"\n[device] platform={platform.platform()} cuda={cuda} mps={mps} "
        f"selected={device}"
    )
    x = torch.ones(8, device=device)
    assert float((x + x).sum().item()) == 16.0
    # On Apple Silicon (the primary execution environment) MPS must be present.
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert mps, "MPS expected on Apple Silicon but not available"


def test_devito_operator_jit_and_run() -> None:
    """Devito must JIT-compile and correctly run a trivial operator."""
    from devito import Eq, Function, Grid, Operator, configuration

    print(f"\n[devito] language={configuration['language']} "
          f"compiler={configuration['compiler']} platform={configuration['platform']}")
    grid = Grid(shape=(11, 11), extent=(10.0, 10.0))
    u = Function(name="u", grid=grid)
    u.data[:] = 1.0
    Operator([Eq(u, u + 2.0)])()
    np.testing.assert_allclose(np.asarray(u.data), 3.0)


# Runs in a subprocess because configure_devito_openmp() must act before
# Devito's first import, and the tests above already import devito here.
_OPENMP_SUBPROCESS_SCRIPT = """
import numpy as np
from src.config import configure_devito_openmp
assert configure_devito_openmp(), "configure_devito_openmp() returned False"
from devito import Eq, Function, Grid, Operator, configuration
assert configuration["language"] == "openmp", configuration["language"]
grid = Grid(shape=(11, 11), extent=(10.0, 10.0))
u = Function(name="u", grid=grid)
u.data[:] = 0.0
Operator([Eq(u, u + 1.0)])()
np.testing.assert_allclose(np.asarray(u.data), 1.0)
print(f"[devito-openmp] OK language={configuration['language']} "
      f"platform={configuration['platform']}")
"""


def test_devito_openmp_threading() -> None:
    """Devito must JIT-compile and run with OpenMP (libomp) threading.

    Skips (with the reason in the test log) only where the OpenMP toolchain
    is genuinely unavailable; the skip then marks a single-threaded
    Devito fallback rather than a silent pass.
    """
    import subprocess
    import sys
    from pathlib import Path

    from src.config import configure_devito_openmp

    if not configure_devito_openmp():
        pytest.skip("No Apple Silicon libomp: single-threaded Devito fallback")
    result = subprocess.run(
        [sys.executable, "-c", _OPENMP_SUBPROCESS_SCRIPT],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
        timeout=300,
    )
    print(f"\n{result.stdout.strip()}")
    assert result.returncode == 0, (
        f"OpenMP Devito subprocess failed:\n{result.stderr[-2000:]}"
    )
