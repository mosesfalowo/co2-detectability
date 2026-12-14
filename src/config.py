"""Global configuration: random seed, seeding utility, and physical constants.

All quantities are SI unless explicitly suffixed otherwise. Pressures in Pa,
temperatures in K. Figures may report MPa / degrees Celsius where conventional,
but every stored constant here is SI.

Reference conditions are Sleipner-like (Utsira Sand): ~37 degrees C, ~10 MPa,
as used throughout the study. The P-T grid bounds support the sensitivity work.
"""

from __future__ import annotations

import os
import platform as _platform
import random
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # torch is imported lazily; see note in set_seeds()
    import torch

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #

SEED: int = 42
"""Global random seed used by every stochastic component of the study."""

QUICK_RUN: bool = os.environ.get("CO2_QUICK_RUN", "") == "1"
"""Reduced-Monte-Carlo smoke-test mode for the master notebook.

Set CO2_QUICK_RUN=1 BEFORE the first ``src`` import (several modules
freeze counts into function defaults at import time) and it propagates
to subprocess stages automatically. Consumed by: src.detect (ensemble
sizes and realization splits), src.cnn (epochs, patience, seeds),
src.run_phase6_analysis / src.sensitivity (bootstrap replicates),
src.run_transfer_modeling / src.run_transfer_detection (transfer cells,
counts, npz path), src.figures.f07_noise_calibration (verification
count), src.figures.s_phase6_supplement (S04 sample count). QUICK_RUN
falls below the study's Phase 6 minimum Monte Carlo counts BY DESIGN
(it verifies wiring and reproduces every figure quickly, not the
science); all headline numbers come from the default full-size run.
Used only by notebooks/00_full_study.ipynb."""


def set_seeds(seed: int = SEED) -> None:
    """Seed all random number generators used in the study.

    Seeds Python's ``random``, NumPy's legacy global RNG, and PyTorch. If a
    CUDA device is detected, also seeds all CUDA devices and enables
    deterministic cuDNN behavior (``torch.backends.cudnn.deterministic =
    True``, ``benchmark = False``). These CUDA flags are applied only when
    CUDA is present.

    Determinism caveat: on the Apple MPS backend,
    seeding controls the random streams but bitwise run-to-run determinism is
    not guaranteed. Experiments requiring exact determinism must run on CPU
    or on a CUDA device.

    Torch is imported lazily here (not at module top) because torch bundles
    its own OpenMP runtime on macOS: loading it in the same process as
    Devito's OpenMP-compiled kernels (which link Homebrew libomp) aborts
    with OMP Error #15 (duplicate OpenMP runtimes). Modeling processes must
    therefore stay torch-free; the Phase 6 compute architecture never
    needs both in one process.

    Parameters
    ----------
    seed : int, optional
        Seed value applied to every generator. Defaults to the global
        ``SEED``.
    """
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_torch_device() -> torch.device:
    """Return the preferred torch device: CUDA > MPS > CPU.

    Auto-detection lets the notebook run unmodified locally on
    Apple Silicon and on Colab.

    Returns
    -------
    torch.device
        The highest-priority available device.
    """
    import torch  # lazy: see torch/OpenMP note in set_seeds()

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Devito JIT toolchain (Apple Silicon OpenMP)
# --------------------------------------------------------------------------- #

_LIBOMP_PREFIX = "/opt/homebrew/opt/libomp"
"""Homebrew libomp keg location on Apple Silicon (`brew install libomp`)."""


def configure_devito_openmp() -> bool:
    """Configure environment so Devito JIT-compiles with OpenMP on this Mac.

    Must be called BEFORE the first ``import devito`` (Devito reads these
    environment variables at import / compiler-instantiation time).

    Background (verified against devito 4.8.21 sources): Devito's CPU
    registry knows Apple M1-M3 but not the M4, so this machine is detected
    as generic ``cpu64`` and handed to a gcc-flavoured compiler that neither
    finds Homebrew's ``omp.h`` nor passes OpenMP flags Apple clang accepts.
    The fix sets ``DEVITO_PLATFORM=m3`` (closest AppleArm entry, selecting
    Devito's ClangCompiler base) and injects the standard Apple-clang +
    Homebrew-libomp flags via ``CFLAGS``/``LDFLAGS``, which Devito's default
    CustomCompiler honours. Existing environment values are never
    overridden (``os.environ.setdefault``).

    WARNING: processes running OpenMP Devito kernels must not import torch
    (duplicate OpenMP runtime, OMP Error #15); see set_seeds(). Devito will
    print a benign "openmp libraries not found ... brew install llvm"
    warning at import; the flags injected here supersede that detection.

    Returns
    -------
    bool
        True if OpenMP was configured; False if not on Apple Silicon or
        libomp is missing, in which case Devito runs single-threaded.
    """
    if not (_platform.system() == "Darwin" and _platform.machine() == "arm64"):
        return False
    if not os.path.exists(os.path.join(_LIBOMP_PREFIX, "lib", "libomp.dylib")):
        return False
    os.environ.setdefault("DEVITO_PLATFORM", "m3")
    os.environ.setdefault("DEVITO_LANGUAGE", "openmp")
    os.environ.setdefault(
        "CFLAGS", f"-Xclang -fopenmp -mcpu=native -I{_LIBOMP_PREFIX}/include"
    )
    os.environ.setdefault("LDFLAGS", f"-L{_LIBOMP_PREFIX}/lib -lomp")
    return True


# --------------------------------------------------------------------------- #
# Physical constants and reference conditions (SI)
# --------------------------------------------------------------------------- #

CELSIUS_TO_KELVIN: float = 273.15
"""Additive offset converting degrees Celsius to kelvin [K]."""

T_REF_K: float = 37.0 + CELSIUS_TO_KELVIN
"""Reference temperature [K] (37 degrees C, Sleipner-like Utsira Sand)."""

P_REF_PA: float = 10.0e6
"""Reference pore pressure [Pa] (10 MPa, Sleipner-like Utsira Sand)."""

SALINITY_REF: float = 0.032
"""Reference brine salinity [NaCl weight fraction] (32,000 ppm).

Utsira formation-water salinity: "A low salinity value of 32 g/l is
assumed for the formation of water" (Audigane et al., 2007, Am. J. Sci.
307, p. 989); consistent with ~seawater salinity per Portier and
Rochelle (2005). Note: no porewater samples exist from the Utsira
reservoir at Sleipner itself; the published value derives from nearby
wells and the Synthetic Utsira Porewater. See report/references.bib.
"""

# P-T grid bounds for the fluid-property sensitivity grid (Phase 1):
# 5-25 MPa, 30-80 degrees C.
P_GRID_MIN_PA: float = 5.0e6
"""Lower pressure bound of the fluid-property P-T grid [Pa]."""

P_GRID_MAX_PA: float = 25.0e6
"""Upper pressure bound of the fluid-property P-T grid [Pa]."""

T_GRID_MIN_K: float = 30.0 + CELSIUS_TO_KELVIN
"""Lower temperature bound of the fluid-property P-T grid [K]."""

T_GRID_MAX_K: float = 80.0 + CELSIUS_TO_KELVIN
"""Upper temperature bound of the fluid-property P-T grid [K]."""
