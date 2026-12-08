"""
Memory-capacity experiment (mc_0_1 operating point): linear AND nonlinear recall.
================================================================================

Goal
----
Same mechanism story as scripts/41_memory_capacity_experiment.py, but at the
`mc_input_scaling_0_1` operating point the thesis actually uses for the property
space, and extended to BOTH memory-capacity tasks:

  * linear MC     - reconstruct the delayed input        u(t-k)
  * nonlinear MC  - reconstruct the squared delayed input u(t-k)^2

A connectome is the recurrent weight matrix of an echo-state reservoir; a random
U[0,1] signal is fed in, and a linear readout reconstructs the (linear or
nonlinear) target delayed by k steps. The reservoir reconstructs the recent past
almost perfectly and forgets the distant past - the **forgetting curve** r2(k).
Its area is the **total memory capacity** (MC / MC_nl).

What "mc_0_1" means
-------------------
In src/analysis/metric_calculators.py the property is computed by the
`mc_input_scaling_0_1` / `mc_nonlinear_input_scaling_0_1` branches, whose ESN
hyperparameters differ from the `mc_original` branch. The "0_1" is the
input_scaling = 0.1 used there (NOT a [0,1] rescaling). This script mirrors that
exact configuration:

    spectral_radius = 0.9   input_scaling = 0.1   leak_rate = 0.3
    bias = 0   regression_method = pinv   n_transient = 100

The same fixed input/target arrays the thesis uses are loaded from
data/tasks/esn/ (X_*, y_*_linear, y_*_nonlinear; 40 lags), fed to an
`echoes.ESNRegressor` with W = the binarised connectome; MC = sum of r2 across
lags (`forgetting` in src/analysis/utils_kayson_damicelli.py).

As in script 41 the static topology barely moves MC at fixed dynamics; the knob
is the spectral radius rho (reservoir gain / edge of chaos). MC peaks as rho->1
and collapses into chaos, which is why the thesis stands at rho = 0.9.

Produces SIX figures in figures/experiments/ - the three figures of script 41,
once for the linear task (suffix _linear) and once for the nonlinear task
(suffix _nonlinear):
  1. memory_capacity_0_1_intuition_{linear,nonlinear}
  2. memory_capacity_0_1_edge_of_chaos_{linear,nonlinear}
  3. memory_capacity_0_1_scatter_{linear,nonlinear}

Run:  conda activate ma_thesis && python scripts/42_memory_capacity_mc_0_1_experiment.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import echoes
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.analysis.utils_kayson_damicelli import forgetting  # noqa: E402

# ----------------------------------------------------------------------------
# Palette (project): sky / alice / earth-yellow / charcoal / vermilion
# ----------------------------------------------------------------------------
SKY = "#74BDCB"
ALICE = "#E7F2F8"
EARTH = "#DBA159"
CHARCOAL = "#2A3D45"
VERMILION = "#EF3E36"
FRAG_GREY = "#C2C9CC"

CM = 1 / 2.54
RHO_REF = 0.9                       # thesis operating point (mc_input_scaling_0_1)

DATA = "/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/preprocessed"
TASK = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/tasks/esn")

# Fixed ESN hyperparameters except spectral_radius (swept) - the mc_0_1 config
# (metric_calculators.py: mc_input_scaling_0_1 / mc_nonlinear_input_scaling_0_1).
H = dict(input_scaling=0.1, leak_rate=0.3, bias=0.0,
         regression_method="pinv", n_transient=100)

# Fixed input/target tasks (same arrays the thesis uses; U[0,1] input, 40 lags).
X_TRAIN = np.load(TASK / "X_train.npy")
X_TEST = np.load(TASK / "X_test.npy")

# Two recall tasks: linear target u(t-k) and nonlinear target u(t-k)^2.
TASKS = {
    "linear": dict(
        y_train=np.load(TASK / "y_train_linear.npy"),
        y_test=np.load(TASK / "y_test_linear.npy"),
        target_tex=r"$u(t-k)$",
        word="linear",
    ),
    "nonlinear": dict(
        y_train=np.load(TASK / "y_train_nonlinear.npy"),
        y_test=np.load(TASK / "y_test_nonlinear.npy"),
        target_tex=r"$u(t-k)^2$",
        word="nonlinear",
    ),
}
N_LAGS = TASKS["linear"]["y_train"].shape[1]

# One representative reservoir for the mechanism figures (homogeneous, high MC).
RESERVOIR_NAME = "Diffusion"
RESERVOIR_FILE = f"{DATA}/kaysons_generated_networks_diffusion/01_connectomes/diffusion_10_percent.npy"

EMPIRICAL_FILES = {
    "HCP (empirical)": f"{DATA}/hcp_schaefer_100_dataset/01_connectomes/00_connectomes_density10.npy",
    "MaMI":            f"{DATA}/suarez_MaMI_dataset/01_connectomes/00_connectomes_50_bin.npy",
}
DATASET_COLOR = {"HCP (empirical)": "#4BAE6A", "MaMI": "#799372"}


def load_adj(A):
    A_bin = ((A + A.T) > 0).astype(float)
    np.fill_diagonal(A_bin, 0)
    return A_bin


def load_one(path):
    arr = np.load(path)
    return load_adj(arr[0] if arr.ndim == 3 else arr)


def load_stack(path):
    arr = np.load(path)
    if arr.ndim == 2:
        arr = arr[None]
    return [load_adj(arr[i]) for i in range(arr.shape[0])]


# ============================================================================
# Memory-capacity readout  (echoes ESN + forgetting; thesis pipeline)
# ============================================================================
def mc_run(A, y_train, y_test, rho, random_state):
    esn = echoes.ESNRegressor(W=A, spectral_radius=rho, random_state=random_state, **H)
    y_pred = esn.fit(X_TRAIN, y_train).predict(X_TEST)
    nt = H["n_transient"]
    r2s, total = forgetting(y_test[nt:], y_pred[nt:])
    return np.asarray(r2s), float(total), y_pred


def mc_eval(A, y_train, y_test, rho=RHO_REF, seeds=(42,)):
    """Average forgetting curve + MC over random input-weight realisations."""
    curves, totals = [], []
    for s in seeds:
        r2s, total, _ = mc_run(A, y_train, y_test, rho, s)
        curves.append(r2s); totals.append(total)
    return np.mean(curves, axis=0), float(np.mean(totals))


# ============================================================================
# Figure 1 - intuition: reconstruction fidelity at short vs long lag
# ============================================================================
def figure_intuition(A, task, out_dir):
    y_train, y_test, tgt = task["y_train"], task["y_test"], task["target_tex"]
    r2s, total, y_pred = mc_run(A, y_train, y_test, RHO_REF, 42)
    nt = H["n_transient"]
    k_short, k_long = 1, 8
    sub = slice(0, 400)

    # symmetric limits adapted to the target range (nonlinear u^2 lives in [0,1])
    yt = y_test[nt:]
    lim = float(np.percentile(np.abs(yt - yt.mean(0)), 99)) * 1.6 + 1e-3
    cen = float(yt.mean())

    fig = plt.figure(figsize=(18 * CM, 7.4 * CM))
    gs = fig.add_gridspec(1, 3, wspace=0.34)

    for ax, k, c in ((fig.add_subplot(gs[0, 0]), k_short, SKY),
                     (fig.add_subplot(gs[0, 1]), k_long, VERMILION)):
        true = y_test[nt:][sub, k - 1]
        pred = y_pred[nt:][sub, k - 1]
        lo, hi = cen - lim, cen + lim
        ax.plot([lo, hi], [lo, hi], color=FRAG_GREY, lw=1, zorder=1)
        ax.scatter(true, pred, s=10, color=c, alpha=0.5, linewidths=0, zorder=2)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_title(f"delay k = {k}      r$^2$ = {r2s[k - 1]:.2f}", fontsize=9)
        ax.set_xlabel(f"true target  {tgt}")
        ax.set_ylabel("reconstruction" if k == k_short else "")
        ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(gs[0, 2])
    lags = np.arange(1, N_LAGS + 1)
    ax.fill_between(lags, r2s, color=EARTH, alpha=0.5, lw=0,
                    label=f"total MC = {total:.1f}")
    ax.plot(lags, r2s, color=CHARCOAL, lw=1.8)
    ax.scatter([k_short], [r2s[k_short - 1]], color=SKY, s=34, zorder=5)
    ax.scatter([k_long], [r2s[k_long - 1]], color=VERMILION, s=34, zorder=5)
    ax.set_xlim(0, 25); ax.set_ylim(0, 1.02)
    ax.set_xlabel("delay  k"); ax.set_ylabel("reconstruction  r$^2$(k)")
    ax.set_title("forgetting curve", fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"{task['word'].capitalize()} memory capacity: a {RESERVOIR_NAME} "
                 f"reservoir (rho=0.9) reconstructs {tgt} from the recent past",
                 fontsize=10, fontweight="bold", y=1.0)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.16)
    _save(fig, out_dir, f"memory_capacity_0_1_intuition_{task['word']}")


# ============================================================================
# Figure 2 - edge of chaos: forgetting curves as spectral radius is swept
# ============================================================================
def figure_edge_of_chaos(A, task, out_dir, seeds):
    y_train, y_test = task["y_train"], task["y_test"]
    rhos = [0.3, 0.7, 0.9, 1.0, 1.3]
    lags = np.arange(1, N_LAGS + 1)
    fig, axes = plt.subplots(1, len(rhos), figsize=(18 * CM, 6 * CM), sharey=True)
    for ax, rho in zip(axes, rhos):
        curve, mc = mc_eval(A, y_train, y_test, rho=rho, seeds=seeds)
        is_ref = abs(rho - RHO_REF) < 1e-9
        col = VERMILION if is_ref else CHARCOAL
        ax.fill_between(lags, curve, color=EARTH, alpha=0.5, lw=0)
        ax.plot(lags, curve, color=col, lw=2.0 if is_ref else 1.6)
        ax.set_xlim(0, 25); ax.set_ylim(0, 1.02)
        regime = ("damped" if rho < 0.7 else "near-critical" if rho <= 1.0
                  else "chaotic")
        line2 = "thesis optimum" if is_ref else regime
        ax.set_title(f"rho = {rho:g}\n{line2}", fontsize=8, color=col,
                     fontweight="bold" if is_ref else "normal")
        ax.set_xlabel("delay  k", fontsize=8.5)
        ax.text(0.95, 0.95, f"MC = {mc:.1f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5, fontweight="bold", color=col)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("reconstruction  r$^2$(k)")
    fig.suptitle(f"{task['word'].capitalize()} memory capacity peaks at the edge of chaos",
                 fontsize=10, y=1.0)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.74, bottom=0.20, wspace=0.16)
    _save(fig, out_dir, f"memory_capacity_0_1_edge_of_chaos_{task['word']}")


# ============================================================================
# Figure 3 - the governing law: total MC vs spectral radius + real brains
# ============================================================================
def figure_scatter(A, task, clouds, out_dir, seeds):
    y_train, y_test = task["y_train"], task["y_test"]
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(13 * CM, 11 * CM))

    # edge-of-chaos law on the representative reservoir
    rho_grid = np.round(np.arange(0.1, 1.55, 0.1), 2)
    mc_grid = [mc_eval(A, y_train, y_test, rho=r, seeds=seeds)[1] for r in rho_grid]
    ax.plot(rho_grid, mc_grid, color=CHARCOAL, lw=2.0, zorder=4,
            label=f"{RESERVOIR_NAME} reservoir (sweep)")
    peak_rho = rho_grid[int(np.argmax(mc_grid))]
    ax.axvline(RHO_REF, color=VERMILION, lw=1.2, ls="--", zorder=2)
    ax.text(RHO_REF + 0.02, ax.get_ylim()[0] + 0.3,
            "thesis rho = 0.9", color=VERMILION, fontsize=8, rotation=90,
            va="bottom")

    # real brains placed at the operating point rho = 0.9 (slight x jitter)
    brain_means = {}
    for ds, stack in clouds.items():
        mcs = [mc_eval(Ai, y_train, y_test, rho=RHO_REF)[1] for Ai in stack]
        brain_means[ds] = float(np.mean(mcs))
        xj = RHO_REF + rng.uniform(-0.03, 0.03, size=len(mcs))
        ax.scatter(xj, mcs, s=22, color=DATASET_COLOR[ds], alpha=0.30,
                   linewidths=0, zorder=3, label=f"{ds}  (n={len(mcs)})")

    ax.set_xlabel("spectral radius  rho  (reservoir gain)")
    ax.set_ylabel(f"total {task['word']} memory capacity  MC")
    ax.set_title(f"{task['word'].capitalize()} memory capacity peaks at the edge of chaos",
                 fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", labelspacing=0.3)
    fig.tight_layout()
    _save(fig, out_dir, f"memory_capacity_0_1_scatter_{task['word']}")
    return peak_rho, brain_means


def _save(fig, out_dir, stem):
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"saved {path}")
    plt.close(fig)


# ============================================================================
def main():
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                           "figures", "experiments"))
    os.makedirs(out_dir, exist_ok=True)

    A = load_one(RESERVOIR_FILE)
    seeds = tuple(range(8))

    clouds = {}
    for ds, path in EMPIRICAL_FILES.items():
        clouds[ds] = load_stack(path)
        print(f"loaded {ds}: {len(clouds[ds])} networks")

    for name, task in TASKS.items():
        print(f"\n=== {name} memory capacity (mc_0_1) ===")
        figure_intuition(A, task, out_dir)
        figure_edge_of_chaos(A, task, out_dir, seeds)
        peak_rho, brain_means = figure_scatter(A, task, clouds, out_dir, seeds)

        print(f"Edge-of-chaos peak on the {RESERVOIR_NAME} reservoir: "
              f"rho = {peak_rho:g}  (thesis uses {RHO_REF})")
        print(f"Mean total {name} MC of real brains at rho = 0.9:")
        for ds, m in brain_means.items():
            print(f"  {ds:<18} MC = {m:.2f}")


if __name__ == "__main__":
    main()
