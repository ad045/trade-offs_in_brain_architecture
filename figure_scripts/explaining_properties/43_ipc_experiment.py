"""
Information-processing-capacity (IPC) experiment: linear AND nonlinear computation.
================================================================================

Goal
----
Make the `ipc` property legible, as scripts/41_memory_capacity_experiment.py does
for memory capacity. IPC generalises memory capacity: instead of asking only how
well the reservoir reconstructs the delayed input u(t-k) (a degree-1, *linear*
function of the past), IPC asks how well it reconstructs ANY polynomial function
of the recent input history, decomposed by polynomial degree:

  * degree 1  - linear terms          u(t-k)              -> linear IPC  (= linear MC)
  * degree 2  - quadratic cross-terms u(t-k) u(t-l), ...  -> nonlinear IPC
  * degree 3  - cubic terms                               -> nonlinear IPC

Total IPC = sum over degrees. Linear IPC = degree 1. Nonlinear IPC = degrees 2+3.
A linearly bounded reservoir can only echo its input; nonlinear reservoir
dynamics are what create degree-2 and degree-3 capacity, so the linear/nonlinear
split is a fingerprint of how the network *computes*, not just remembers.

Mirrors the thesis computation (`evaluate_information_processing_capacity` in
src/analysis/metric_calculators.py, the `ipc` branch). Each target is an
orthogonal polynomial of the U[0,1] input built by Gram-Schmidt
(src/ipc/utils/polynomials.py); the admissible (degree, delay) combinations come
from the cached degree-delay sets (src/ipc/utils/degdelaysets.py). The reservoir
is an `echoes.ESNRegressor` with W = the binarised connectome, driven by the same
fixed X arrays the thesis uses; states are collected train+test, a pseudo-inverse
linear readout is fit on the TRAIN states and scored OUT-OF-SAMPLE (squared
Pearson r) on the held-out TEST states - the same estimator as memory capacity,
so degree-1 IPC reduces exactly to linear MC. Capacity is summed over all
degree-delay sets and averaged over n_runs random input-weight realisations.

Hyperparameters (the `ipc` branch):
    spectral_radius = 0.9   n_lags = 40 (degree-k uses 40 // k)   ipc_max_degree = 3
    input_scaling = 0.1   leak_rate = 0.3   bias = 0   pinv   n_transient = 100

As with MC, the governing knob is the reservoir's spectral radius rho (gain /
edge of chaos), which is why the thesis fixes rho = 0.9.

NB: the IPC machinery (polynomials.py, degdelaysets.py) and the degree-delay
cache live only in the 14_4D_lab_code repo; src/ipc/ in this repo is empty. The
two helper modules have no internal cross-imports, so they are loaded directly by
file path (importlib) to avoid clashing with this repo's empty `src.ipc` package.

Produces THREE figures in figures/experiments/:
  1. ipc_intuition       - one reservoir: reconstruction of a linear (degree-1)
     vs a nonlinear (degree-2) target, plus the IPC-by-degree spectrum
  2. ipc_edge_of_chaos   - IPC degree spectrum as the spectral radius is swept
     from damped to chaotic
  3. ipc_scatter         - the governing law: total / linear / nonlinear IPC vs
     spectral radius, with HCP + MaMI connectomes at the rho = 0.9 operating point

Run:  conda activate ma_thesis && python scripts/43_ipc_experiment.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from pathlib import Path

import echoes
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# ----------------------------------------------------------------------------
# Palette (project): sky / alice / earth-yellow / charcoal / vermilion
# ----------------------------------------------------------------------------
SKY = "#74BDCB"
ALICE = "#E7F2F8"
EARTH = "#DBA159"
CHARCOAL = "#2A3D45"
VERMILION = "#EF3E36"
FRAG_GREY = "#C2C9CC"

# Degree colours: linear (deg1) sky, quadratic (deg2) earth, cubic (deg3) vermilion
DEG_COLOR = {1: SKY, 2: EARTH, 3: VERMILION}
DEG_LABEL = {1: "degree 1 (linear)", 2: "degree 2 (quadratic)", 3: "degree 3 (cubic)"}

CM = 1 / 2.54
RHO_REF = 0.9                       # thesis operating point

DATA = "/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/preprocessed"
TASK = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/tasks/esn")
IPC_UTILS = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/src/ipc/utils")
IPC_CACHE = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/ipc_cache")


# ----------------------------------------------------------------------------
# Load the IPC helpers directly by file path (this repo's src/ipc/ is empty)
# ----------------------------------------------------------------------------
def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_poly = _load_module("ipc_polynomials", IPC_UTILS / "polynomials.py")
_dds = _load_module("ipc_degdelaysets", IPC_UTILS / "degdelaysets.py")
ipc_univariate_polynomials = _poly.ipc_univariate_polynomials
single_input_degdelaysets = _dds.single_input_degdelaysets

# ----------------------------------------------------------------------------
# Fixed ESN / IPC hyperparameters (the `ipc` branch of metric_calculators.py)
# ----------------------------------------------------------------------------
H = dict(input_scaling=0.1, leak_rate=0.3, bias=0.0, regression_method="pinv")
N_TRANSIENT = 100
N_LAGS = 40
MAX_DEGREE = 3
SR_FALLBACKS = (RHO_REF, 0.7, 0.5, 0.3)   # used only by the per-run state builder

# Fixed input/target task (same arrays the thesis uses; U[0,1] input, 40 lags).
X_TRAIN = np.load(TASK / "X_train.npy")
X_TEST = np.load(TASK / "X_test.npy")
Y_TRAIN_LINEAR = np.load(TASK / "y_train_linear.npy")   # only drives the reservoir

# ----------------------------------------------------------------------------
# Precompute everything that does not depend on the network or rho
# ----------------------------------------------------------------------------
X_FULL = np.concatenate([X_TRAIN.flatten(), X_TEST.flatten()])
T_FULL = len(X_FULL)
MAX_DELAY = {d: max(1, N_LAGS // d) for d in range(1, MAX_DEGREE + 1)}   # {1:40,2:20,3:13}
TWO = max(N_TRANSIENT, max(MAX_DELAY.values()))                          # IPC washout
T_EFF = T_FULL - TWO
T_TRAIN_FULL = len(X_TRAIN.flatten())
SPLIT = T_TRAIN_FULL - TWO                  # train length inside the washed window
TEST_START = SPLIT + N_TRANSIENT            # cold-start transient of the test segment
assert 0 < SPLIT < TEST_START < T_EFF, "train/test split outside effective window"

# Gram-Schmidt orthogonal polynomial bases of the full input (degrees 0..MAX_DEGREE)
BASES = ipc_univariate_polynomials(X_FULL, MAX_DEGREE, "gramschmidt").bases
# Admissible (degree, delay) sets, cached as .pkl under data/ipc_cache/...
_DDS_LOADER = single_input_degdelaysets(zerobased=True, basedir=str(IPC_CACHE))
DDSETS = {d: _DDS_LOADER.load(d, MAX_DELAY[d]) for d in range(1, MAX_DEGREE + 1)}

RESERVOIR_NAME = "Diffusion"
RESERVOIR_FILE = f"{DATA}/kaysons_generated_networks_diffusion/01_connectomes/diffusion_10_percent.npy"

EMPIRICAL_FILES = {
    "HCP (empirical)": f"{DATA}/hcp_schaefer_100_dataset/01_connectomes/00_connectomes_density10.npy",
    "MaMI":            f"{DATA}/suarez_MaMI_dataset/01_connectomes/00_connectomes_50_bin.npy",
}
DATASET_COLOR = {"HCP (empirical)": "#4BAE6A", "MaMI": "#799372"}

# IPC is far heavier than MC; subsample the empirical clouds for the scatter.
N_BRAINS = 30
SEEDS_SWEEP = (0, 1, 2)        # random W_in realisations for sweeps / panels
SEEDS_BRAIN = (0,)             # per-connectome realisations at the operating point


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
# IPC readout  (echoes ESN states + Gram-Schmidt targets; thesis pipeline)
# ============================================================================
def _states(A, rho, run_idx):
    """Reservoir states (N x T_full) for one random W_in; None if it blows up.

    Tries rho, then damped fallbacks, so a chaotic run does not produce NaN/Inf
    states - mirroring evaluate_information_processing_capacity.
    """
    for sr in (rho,) + tuple(s for s in SR_FALLBACKS if s != rho):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                esn = echoes.ESNRegressor(
                    W=np.asarray(A, dtype=np.float64), spectral_radius=sr,
                    n_transient=0, random_state=run_idx,
                    store_states_train=True, store_states_pred=True, **H)
                esn.fit(X_TRAIN, Y_TRAIN_LINEAR)
                esn.predict(X_TEST)
                cand = np.vstack([esn.states_train_, esn.states_pred_]).T
            except Exception:
                continue
        if not (np.any(np.isnan(cand)) or np.any(np.isinf(cand))):
            return cand, sr
    return None, float("nan")


def _build_readout(states):
    """Design matrices + train-side pseudo-inverse for the out-of-sample readout."""
    A = states[:, TWO:].T                          # (T_eff, N)
    A = np.hstack([A, np.ones((A.shape[0], 1))])   # + intercept column
    A_tr, A_te = A[:SPLIT], A[TEST_START:]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        Pinv_tr = np.linalg.pinv(A_tr)             # same estimator as MC
    return A_te, Pinv_tr


def _target(ddset):
    """Gram-Schmidt polynomial target for one degree-delay set, over the eff. window."""
    return np.prod(np.stack([
        BASES[d, TWO - dl: TWO + T_EFF - dl] for d, dl in ddset
    ]), axis=0)


def _recon(A_te, Pinv_tr, ddset):
    """Out-of-sample (z_test, prediction, r^2) for one polynomial target."""
    z = _target(ddset)
    z_tr, z_te = z[:SPLIT], z[TEST_START:]
    if z_tr.std() < 1e-12 or z_te.std() < 1e-12:
        return z_te, np.zeros_like(z_te), 0.0
    # Rank-deficient readout raises benign overflow/NaN flags at chaotic rho; the
    # corrcoef guard turns any blow-up into r2 = 0, so mute the spam (thesis code does too).
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        w = Pinv_tr @ z_tr
        pred = A_te @ w
    if pred.std() < 1e-12:
        return z_te, pred, 0.0
    r = np.corrcoef(z_te, pred)[0, 1]
    return z_te, pred, (0.0 if np.isnan(r) else float(r ** 2))


def _ipc_for_degree(A_te, Pinv_tr, deg):
    """Sum of out-of-sample r^2 over all degree-delay sets of a degree; deg-1 per-lag."""
    total, per_lag = 0.0, {}
    # Reservoir state columns are highly collinear (effective rank << N), so the
    # readout matmuls raise benign overflow/NaN flags at chaotic rho; results are
    # guarded by corrcoef (nan -> 0), so suppress the spam (as the thesis code does).
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for ddset in DDSETS[deg]:
            _, _, r2 = _recon(A_te, Pinv_tr, ddset)
            total += r2
            if deg == 1:
                per_lag[ddset[0][1]] = r2     # [[1, lag]] -> lag
    return total, per_lag


def ipc_eval(A, rho=RHO_REF, seeds=SEEDS_SWEEP):
    """Average IPC over random W_in realisations.

    Returns dict: deg{1,2,3}, linear, nonlinear, total (capacity in bits-equiv.),
    and per_lag (degree-1 IPC vs delay = the linear memory function).
    """
    per_deg = {d: [] for d in range(1, MAX_DEGREE + 1)}
    per_lag_runs = []
    for s in seeds:
        states, _ = _states(A, rho, s)
        if states is None:
            for d in range(1, MAX_DEGREE + 1):
                per_deg[d].append(0.0)
            per_lag_runs.append({})
            continue
        with np.errstate(all="ignore"):
            A_te, Pinv_tr = _build_readout(states)
            for d in range(1, MAX_DEGREE + 1):
                tot, pl = _ipc_for_degree(A_te, Pinv_tr, d)
                per_deg[d].append(tot)
                if d == 1:
                    per_lag_runs.append(pl)
    out = {d: float(np.mean(per_deg[d])) for d in range(1, MAX_DEGREE + 1)}
    out["linear"] = out[1]
    out["nonlinear"] = float(sum(out[d] for d in range(2, MAX_DEGREE + 1)))
    out["total"] = float(sum(out[d] for d in range(1, MAX_DEGREE + 1)))
    lags = sorted({lag for d in per_lag_runs for lag in d})
    out["per_lag"] = {lag: float(np.mean([d.get(lag, 0.0) for d in per_lag_runs]))
                      for lag in lags}
    return out


# ============================================================================
# Figure 1 - intuition: reconstruct a linear vs a nonlinear target
# ============================================================================
def figure_intuition(A, out_dir):
    states, _ = _states(A, RHO_REF, 0)
    A_te, Pinv_tr = _build_readout(states)
    res = ipc_eval(A, rho=RHO_REF, seeds=(0,))

    # representative single-delay targets: a degree-1 (linear) and a degree-2
    # (pure quadratic) term at the same short delay
    k = 1
    dd_lin = [[1, k]]
    dd_quad = [[2, k]]
    sub = slice(0, 400)

    fig = plt.figure(figsize=(18 * CM, 7.4 * CM))
    gs = fig.add_gridspec(1, 3, wspace=0.36)

    for col, (ax, dd, c, name) in enumerate((
            (fig.add_subplot(gs[0, 0]), dd_lin, SKY, "degree 1 (linear)"),
            (fig.add_subplot(gs[0, 1]), dd_quad, EARTH, "degree 2 (quadratic)"))):
        z_te, pred, r2 = _recon(A_te, Pinv_tr, dd)
        true, pr = z_te[sub], pred[sub]
        m = float(np.mean(np.concatenate([true, pr])))
        lim = float(np.percentile(np.abs(np.concatenate([true, pr]) - m), 99)) * 1.5 + 1e-3
        lo, hi = m - lim, m + lim
        ax.plot([lo, hi], [lo, hi], color=FRAG_GREY, lw=1, zorder=1)
        ax.scatter(true, pr, s=10, color=c, alpha=0.5, linewidths=0, zorder=2)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_title(f"{name},  delay k = {k}\nr$^2$ = {r2:.2f}", fontsize=9, color=c)
        ax.set_xlabel("true target  (orthogonal polynomial)")
        ax.set_ylabel("reconstruction" if col == 0 else "")
        ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(gs[0, 2])
    degs = list(range(1, MAX_DEGREE + 1))
    vals = [res[d] for d in degs]
    ax.bar(degs, vals, color=[DEG_COLOR[d] for d in degs], width=0.62)
    for d, v in zip(degs, vals):
        ax.text(d, v + max(vals) * 0.02, f"{v:.1f}", ha="center", va="bottom",
                fontsize=8.5, color=DEG_COLOR[d], fontweight="bold")
    ax.set_xticks(degs)
    ax.set_xticklabels(["linear\n(1)", "quad.\n(2)", "cubic\n(3)"], fontsize=8.5)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_ylabel("information processing capacity")
    ax.set_title(f"IPC spectrum   total = {res['total']:.1f}", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Information processing capacity: a {RESERVOIR_NAME} reservoir "
                 f"(rho=0.9) reconstructs linear and nonlinear functions of its past",
                 fontsize=10, fontweight="bold", y=1.0)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.16)
    _save(fig, out_dir, "ipc_intuition")


# ============================================================================
# Figure 2 - edge of chaos: IPC degree spectrum as spectral radius is swept
# ============================================================================
def figure_edge_of_chaos(A, out_dir, seeds):
    # Cap at 1.1: beyond the chaos onset the reservoir blows up and the
    # spectral-radius fallback silently substitutes a damped rho, which would
    # corrupt the sweep. 1.1 is the chaotic endpoint where capacity has collapsed.
    rhos = [0.3, 0.7, 0.9, 1.0, 1.1]
    degs = list(range(1, MAX_DEGREE + 1))
    evals = [ipc_eval(A, rho=r, seeds=seeds) for r in rhos]
    ymax = max(e["total"] for e in evals) * 1.18

    fig, axes = plt.subplots(1, len(rhos), figsize=(18 * CM, 6.4 * CM), sharey=True)
    for ax, rho, e in zip(axes, rhos, evals):
        is_ref = abs(rho - RHO_REF) < 1e-9
        bottom = 0.0
        for d in degs:                           # stacked degree spectrum
            ax.bar(0, e[d], bottom=bottom, width=0.7, color=DEG_COLOR[d],
                   edgecolor="white", lw=0.6)
            bottom += e[d]
        col = VERMILION if is_ref else CHARCOAL
        regime = ("damped" if rho < 0.7 else "near-critical" if rho <= 1.0
                  else "chaotic")
        line2 = "thesis optimum" if is_ref else regime
        ax.set_title(f"rho = {rho:g}\n{line2}", fontsize=8, color=col,
                     fontweight="bold" if is_ref else "normal")
        ax.text(0, e["total"] + ymax * 0.02, f"{e['total']:.1f}", ha="center",
                va="bottom", fontsize=8.5, fontweight="bold", color=col)
        ax.set_xlim(-0.7, 0.7); ax.set_ylim(0, ymax)
        ax.set_xticks([])
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    axes[0].set_ylabel("information processing capacity")
    handles = [Patch(facecolor=DEG_COLOR[d], label=DEG_LABEL[d]) for d in degs]
    fig.legend(handles=handles, frameon=False, fontsize=8, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("IPC and its nonlinear share peak at the edge of chaos",
                 fontsize=10, y=1.0)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.74, bottom=0.16, wspace=0.16)
    _save(fig, out_dir, "ipc_edge_of_chaos")


# ============================================================================
# Figure 3 - the governing law: total / linear / nonlinear IPC vs rho + brains
# ============================================================================
def figure_scatter(A, clouds, out_dir, seeds):
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(13 * CM, 11 * CM))

    # Cap at 1.1 (chaos onset): past it the reservoir blows up and the
    # spectral-radius fallback would silently plot damped-rho values here.
    rho_grid = np.round(np.arange(0.1, 1.15, 0.1), 2)
    sweep = [ipc_eval(A, rho=r, seeds=seeds) for r in rho_grid]
    tot = [e["total"] for e in sweep]
    lin = [e["linear"] for e in sweep]
    nl = [e["nonlinear"] for e in sweep]
    ax.plot(rho_grid, tot, color=CHARCOAL, lw=2.2, zorder=4, label="total IPC")
    ax.plot(rho_grid, lin, color=SKY, lw=1.8, zorder=4, label="linear IPC (deg 1)")
    ax.plot(rho_grid, nl, color=EARTH, lw=1.8, zorder=4, label="nonlinear IPC (deg 2+3)")
    peak_rho = float(rho_grid[int(np.argmax(tot))])

    ax.axvline(RHO_REF, color=VERMILION, lw=1.2, ls="--", zorder=2)
    ax.text(RHO_REF + 0.02, ax.get_ylim()[0] + 0.3, "thesis rho = 0.9",
            color=VERMILION, fontsize=8, rotation=90, va="bottom")

    # real brains placed at the operating point rho = 0.9 by total IPC
    brain_means = {}
    for ds, stack in clouds.items():
        totals = [ipc_eval(Ai, rho=RHO_REF, seeds=SEEDS_BRAIN)["total"] for Ai in stack]
        brain_means[ds] = float(np.mean(totals))
        xj = RHO_REF + rng.uniform(-0.03, 0.03, size=len(totals))
        ax.scatter(xj, totals, s=22, color=DATASET_COLOR[ds], alpha=0.35,
                   linewidths=0, zorder=3, label=f"{ds}  (n={len(totals)})")

    ax.set_xlabel("spectral radius  rho  (reservoir gain)")
    ax.set_ylabel("information processing capacity")
    ax.set_title("IPC peaks at the edge of chaos", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", labelspacing=0.3)
    fig.tight_layout()
    _save(fig, out_dir, "ipc_scatter")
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

    clouds = {}
    rng = np.random.default_rng(11)
    for ds, path in EMPIRICAL_FILES.items():
        stack = load_stack(path)
        if len(stack) > N_BRAINS:
            idx = rng.choice(len(stack), N_BRAINS, replace=False)
            stack = [stack[i] for i in idx]
            print(f"loaded {ds}: subsampled to {len(stack)} networks (IPC is heavy)")
        else:
            print(f"loaded {ds}: {len(stack)} networks")
        clouds[ds] = stack

    figure_intuition(A, out_dir)
    figure_edge_of_chaos(A, out_dir, SEEDS_SWEEP)
    peak_rho, brain_means = figure_scatter(A, clouds, out_dir, SEEDS_SWEEP)

    print(f"\nEdge-of-chaos peak on the {RESERVOIR_NAME} reservoir: "
          f"rho = {peak_rho:g}  (thesis uses {RHO_REF})")
    print("Mean total IPC of real brains at rho = 0.9:")
    for ds, m in brain_means.items():
        print(f"  {ds:<18} IPC = {m:.2f}")


if __name__ == "__main__":
    main()
