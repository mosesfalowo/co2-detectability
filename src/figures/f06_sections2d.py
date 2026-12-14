"""Manuscript figure F6: 2D models and baseline/monitor/difference sections.

Top row: baseline and monitor earth models (Vp and density, zoomed so the
plume lens is visible by its property contrast). Bottom row: baseline,
monitor, and difference (monitor - baseline, amplified) shot gathers for
the representative plume, with the plume outline converted to two-way
time overlaid on the difference (exact at zero offset; approximate away
from the source, noted in the caption). The color scale is anchored to
the deep-reflector amplitude, so the much stronger direct arrival
entering the panel corners is intentionally clipped (for the caption).

Also writes:
- results/sections2d/representative_sections.npz (gathers; shipped with
  this release, rewritten only with --recompute or when absent)
- results/sections2d_metadata.csv (geometry, discretization, CFL)

IMPORTANT (process constraint): this script enables
OpenMP for Devito and therefore must run torch-free. All Devito-dependent
imports happen inside main() AFTER configure_devito_openmp().

Run: ``.venv/bin/python -m src.figures.f06_sections2d`` (renders from the
stored gathers in results/sections2d/representative_sections.npz; add
``--recompute`` to rerun the Devito shots and rewrite the npz and
results/sections2d_metadata.csv).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from src.config import configure_devito_openmp
from src.figures.style import (FIG_WIDTH_IN, apply_style, panel_title,
                               save_manuscript)

# NOTE: src.modeling2d (and hence devito) must NOT be imported at module
# level: devito reads DEVITO_LANGUAGE at import time, so importing here
# would defeat configure_devito_openmp() inside compute_sections() and
# silently fall back to the single-threaded C backend (observed: 3.3 s
# OpenMP run became 9 s).

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SECTIONS_NPZ = RESULTS_DIR / "sections2d" / "representative_sections.npz"

# Representative plume (Phase 4 / F6): above 30 Hz tuning,
# strong saturation, primary mixing law.
THICKNESS_M: float = 15.0
S_CO2: float = 0.8
F_DOM_HZ: float = 30.0
SPACING_M: float = 2.5
T_MAX_S: float = 1.4
SRC_X_M: float = 2000.0
REC_X_M = np.arange(200.0, 3800.0 + 1e-9, 10.0)


def compute_sections() -> dict:
    """Run baseline and monitor shots (OpenMP, torch-free) and save them."""
    configure_devito_openmp()
    from src.earthmodels import build_plume_fields, reference_fluids
    from src.modeling2d import NBL_POINTS, SPACE_ORDER, simulate_shot

    fluids = reference_fluids()
    mon_fields = build_plume_fields(
        SPACING_M, THICKNESS_M, S_CO2, "reuss", fluids=fluids
    )
    base_fields = build_plume_fields(SPACING_M, 0.0, 0.0, "reuss", fluids=fluids)
    runs = {}
    for name, fields in (("baseline", base_fields), ("monitor", mon_fields)):
        t_start = time.perf_counter()
        res = simulate_shot(
            fields, F_DOM_HZ, T_MAX_S, SRC_X_M, REC_X_M
        )
        runs[name] = res
        print(
            f"{name}: {time.perf_counter() - t_start:.1f} s wall; "
            f"ppw_min={res.ppw_min:.2f}, ppw_dom={res.ppw_dominant:.2f}, "
            f"dt={res.dt_used_s*1e3:.4f} ms, CFL ratio={res.cfl_ratio:.3f}"
        )
    base, mon = runs["baseline"], runs["monitor"]
    SECTIONS_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SECTIONS_NPZ,
        baseline=base.data,
        monitor=mon.data,
        t_s=base.t_s,
        rec_x_m=base.rec_x_m,
        thickness_m=THICKNESS_M,
        s_co2=S_CO2,
        f_dom_hz=F_DOM_HZ,
    )
    meta = pd.DataFrame(
        [
            {
                "run": name,
                "f_dom_hz": F_DOM_HZ,
                "thickness_m": THICKNESS_M if name == "monitor" else 0.0,
                "s_co2": S_CO2 if name == "monitor" else 0.0,
                "spacing_m": SPACING_M,
                "nbl_points": NBL_POINTS,
                "space_order": SPACE_ORDER,
                "ppw_min": r.ppw_min,
                "ppw_dominant": r.ppw_dominant,
                "dt_used_ms": r.dt_used_s * 1e3,
                "dt_critical_ms": r.dt_critical_s * 1e3,
                "cfl_ratio": r.cfl_ratio,
                "t_max_s": T_MAX_S,
                "n_receivers": len(REC_X_M),
            }
            for name, r in runs.items()
        ]
    )
    meta.to_csv(RESULTS_DIR / "sections2d_metadata.csv", index=False)
    return {
        "baseline": base.data,
        "monitor": mon.data,
        "t_s": base.t_s,
        "rec_x_m": base.rec_x_m,
        "mon_fields": mon_fields,
        "base_fields": base_fields,
    }


def _shot_depths_m() -> tuple[float, float]:
    """Source and receiver depths: simulate_shot keyword defaults, read
    from the source text (importing src.modeling2d loads devito)."""
    import ast

    path = Path(__file__).resolve().parents[1] / "modeling2d.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == "simulate_shot":
            names = [a.arg for a in node.args.args]
            defaults = dict(zip(names[len(names) - len(node.args.defaults):],
                                node.args.defaults))
            return (float(ast.literal_eval(defaults["src_depth_m"])),
                    float(ast.literal_eval(defaults["rec_depth_m"])))
    raise KeyError("simulate_shot not found")


def _lens_top_time(rec_x_m: np.ndarray, mon_fields
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Lens-top reflection time in the common-shot geometry.

    The overburden is homogeneous brine sand and the lens top is flat, so
    the reflection time is exact: straight rays from the source to the
    specular point midway between source and receiver and back up to the
    receiver. Returned only for receivers whose specular point lies under
    the lens (H > 0). The parabolic base would need ray tracing through
    the lens, so it is not drawn.
    """
    from src.earthmodels import DOMAIN_WIDTH_M, Z_TOP_M, reference_fluids, \
        sand_layer
    from src.rockphysics import UTSIRA_SAND

    brine = sand_layer(UTSIRA_SAND, 0.0, "reuss", reference_fluids())
    src_z, rec_z = _shot_depths_m()
    src_x = DOMAIN_WIDTH_M / 2.0     # shot above the lens center
    dz = (Z_TOP_M - src_z) + (Z_TOP_M - rec_z)
    t_top = np.hypot(rec_x_m - src_x, dz) / brine.vp_m_s
    mid = 0.5 * (rec_x_m + src_x)
    h_mid = np.interp(mid, mon_fields.x_m, mon_fields.thickness_profile_m)
    inside = h_mid > 0.0
    return rec_x_m[inside], t_top[inside]


def load_sections() -> dict:
    """Stored gathers plus the (cheap, deterministic) model fields."""
    from src.earthmodels import build_plume_fields, reference_fluids

    z = np.load(SECTIONS_NPZ)
    fluids = reference_fluids()
    return {
        "baseline": z["baseline"],
        "monitor": z["monitor"],
        "t_s": z["t_s"],
        "rec_x_m": z["rec_x_m"],
        "mon_fields": build_plume_fields(
            SPACING_M, float(z["thickness_m"]), float(z["s_co2"]), "reuss",
            fluids=fluids),
        "base_fields": build_plume_fields(SPACING_M, 0.0, 0.0, "reuss",
                                          fluids=fluids),
    }


def make_figure(data: dict) -> plt.Figure:
    """Render F6 (Figure 8) from the sections and model fields."""
    apply_style()
    import matplotlib.patheffects as pe

    from src.modeling2d import source_peak_delay_s

    mon_f = data["mon_fields"]
    base_f = data["base_fields"]
    t0 = source_peak_delay_s(F_DOM_HZ)
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 5.7))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.75])

    # --- model panels (zoom on the lens and the deep reflector) ---------- #
    x_zoom = (1.0, 3.0)      # km
    z_zoom = (750.0, 1250.0)  # m
    gs = top.add_gridspec(1, 6, width_ratios=[1, 1, 0.07, 1, 1, 0.07])
    model_panels = [
        ("a", "Baseline $V_P$", base_f.vp_m_s, "viridis", 0),
        ("b", "Monitor $V_P$", mon_f.vp_m_s, "viridis", 1),
        ("c", "Baseline $\\rho$", base_f.rho_kg_m3, "cividis", 3),
        ("d", "Monitor $\\rho$", mon_f.rho_kg_m3, "cividis", 4),
    ]
    vlims = {
        "viridis": (mon_f.vp_m_s.min(), mon_f.vp_m_s.max()),
        "cividis": (mon_f.rho_kg_m3.min(), mon_f.rho_kg_m3.max()),
    }
    meshes = {}
    for letter, title, field, cmap, col in model_panels:
        ax = top.add_subplot(gs[0, col])
        vmin, vmax = vlims[cmap]
        meshes[cmap] = ax.pcolormesh(
            mon_f.x_m / 1e3, mon_f.z_m, field.T, cmap=cmap, vmin=vmin,
            vmax=vmax, shading="nearest", rasterized=True,
        )
        ax.set_xlim(*x_zoom)
        ax.set_ylim(z_zoom[1], z_zoom[0])  # depth downward
        ax.set_xticks([1.5, 2.5])
        panel_title(ax, letter, title)
        ax.set_xlabel("$x$ (km)")
        if col == 0:
            ax.set_ylabel("Depth (m)")
        else:
            ax.set_yticklabels([])
    for cmap, col, label in (("viridis", 2, "$V_P$ (m/s)"),
                             ("cividis", 5, "$\\rho$ (kg/m³)")):
        cbar = top.colorbar(meshes[cmap], cax=top.add_subplot(gs[0, col]))
        cbar.set_label(label)
        cbar.ax.yaxis.set_major_locator(mticker.MaxNLocator(4))

    # --- gathers ---------------------------------------------------------- #
    base, mon = data["baseline"], data["monitor"]
    diff = mon - base
    t = data["t_s"]
    rx = data["rec_x_m"] / 1e3
    t_lim = (0.7, 1.3)
    # Color scale anchored to the deep-reflector event, not the direct
    # wave (whose amplitude is ~50x larger and would hide all
    # reflections); amplitudes are shown normalized to that clip level.
    deep_win = (t >= 1.05) & (t <= 1.25)
    clip = float(np.abs(base[deep_win, :]).max()) * 0.9
    amp_factor = 3.0
    gs2 = bottom.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.06])
    sections = [
        ("e", "Baseline", base, 1.0),
        ("f", "Monitor", mon, 1.0),
        ("g", f"Difference $\\times${amp_factor:.0f}", diff, amp_factor),
    ]
    mesh = None
    for k, (letter, title, sec, factor) in enumerate(sections):
        ax = bottom.add_subplot(gs2[0, k])
        mesh = ax.pcolormesh(
            rx, t, sec * factor / clip, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
            shading="nearest", rasterized=True,
        )
        ax.set_ylim(t_lim[1], t_lim[0])  # time downward
        ax.set_xticks([1, 2, 3])
        panel_title(ax, letter, title)
        ax.set_xlabel("Receiver $x$ (km)")
        if k == 0:
            ax.set_ylabel("Two-way time (s)")
        else:
            ax.set_yticklabels([])
        if k == 2:
            # white outline with a thin dark casing: visible both over the
            # saturated core and over the near-white background
            stroke = [pe.withStroke(linewidth=2.0, foreground="0.25")]
            x_out, t_top = _lens_top_time(data["rec_x_m"], mon_f)
            # keyed by the caption ("dashed: predicted lens-top reflection
            # time"); no in-panel key, whose filled gray box sat over the
            # gather between the two events
            ax.plot(x_out / 1e3, t_top + t0, "w--", lw=1.0,
                    path_effects=stroke)
    cbar = bottom.colorbar(mesh, cax=bottom.add_subplot(gs2[0, 3]))
    cbar.set_label("Normalized amplitude (–), clipped at ±1")
    return fig


def main() -> None:
    """Render F6 from the stored gathers (or compute them if absent)."""
    if SECTIONS_NPZ.exists() and "--recompute" not in sys.argv:
        # figure regeneration reads the stored gathers; the Devito runs
        # (and the npz + metadata CSV they write) happen only on request
        # or when the stored gathers are absent
        data = load_sections()
    else:
        data = compute_sections()
    fig = make_figure(data)
    pdf, png = save_manuscript(fig, "F06_sections2d")
    print(f"wrote {pdf}\nwrote {png}")


if __name__ == "__main__":
    main()
