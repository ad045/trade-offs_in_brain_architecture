"""
Repertoire-sweep figure, but AVERAGED over many runs per network.

Background
----------
`repertoire_sweep_weighted_by_distances` (src/analysis/from_francisco_newer.py)
sweeps a coupling threshold T and, at each T, runs a *stochastic* cellular
automaton (random initial condition + spontaneous activation/recovery noise)
to measure the size and diversity of the dynamical repertoire. The original
appendix figure (figures/appendix/repertoire.pdf) plotted the result of a
SINGLE run per connectome, so each curve is jagged with simulation noise.

This script instead runs the experiment N_RUNS times per network and averages
the size/diversity curves over runs before plotting, which smooths out the
per-run CA noise while preserving the real across-network spread.

Layout follows figures/appendix/metastability_repertoire_sweep.pdf:
    2 rows  (Repertoire diversity / Repertoire size)
    3 cols  (Empirical / Communication optimized / Reference networks)
Per-network critical thresholds (T at peak repertoire size of each underlying
averaged curve) are drawn as faint vertical lines, and each subplot carries a
legend in its top-right corner.

Run:
    conda activate ma_thesis
    python 15_2_repertoire_sweep_averaged.py
    python 15_2_repertoire_sweep_averaged.py --recompute      # ignore cache
    python 15_2_repertoire_sweep_averaged.py --runs 30 --nets 8
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code")
PREP = BASE / "data" / "preprocessed"
REPO = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_property_space")
THESIS_FIG = Path("/Users/adrian/Desktop/MA Thesis_/figures/appendix")
CACHE = REPO / "figure_scripts" / "_repertoire_sweep_averaged_cache.npz"
OUT_PDF = THESIS_FIG / "repertoire_averaged.pdf"

# ── Import the experiment function from the project source ───────────────────
_spec = importlib.util.spec_from_file_location(
    "from_francisco_newer", REPO / "src" / "analysis" / "from_francisco_newer.py"
)
_ff = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ff)
repertoire_sweep_weighted_by_distances = _ff.repertoire_sweep_weighted_by_distances


@njit
def _seed_numba_rng(seed):
    """Seed numba's internal PRNG (numpy's seed does not reach @njit code)."""
    np.random.seed(seed)


# ── Dataset definitions ──────────────────────────────────────────────────────
# (connectome file, distance-matrix file) under data/preprocessed/<dataset>/...
# Distance matrices may be a single (N,N) matrix shared by all networks, or a
# per-network stack (n_networks, N, N) — handled in `pick_distance` below.
DATASETS = {
    # Empirical
    "suarez_MaMI_dataset": (
        "00_connectomes_50_bin.npy", "distance_matrix_50_scaled_to_schaeffer.npy"),
    "lexis_data_developing": (
        "00_individual_connectomes_bin.npy", "distance_matrix_100.npy"),
    "lexis_data_young": (
        "00_individual_connectomes_bin.npy", "distance_matrix_100.npy"),
    # Communication optimised
    "kaysons_generated_networks_diffusion": (
        "diffusion_10_percent.npy", "distance_matrix_100.npy"),
    "kaysons_generated_networks_propagation": (
        "propagation_10_percent.npy", "distance_matrix_100.npy"),
    "kaysons_generated_networks_routing": (
        "routing_10_percent.npy", "distance_matrix_100.npy"),
    # Reference networks
    "ring_lattice_networks": (
        "ring_lattice_10_percent.npy", "distance_matrix_100.npy"),
    "erdos_renyi_networks": (
        "erdos_renyi_10_percent.npy", "distance_matrix_100.npy"),
}

# Columns of the figure: (title, [datasets])
COLUMNS = [
    ("Empirical",
     ["suarez_MaMI_dataset", "lexis_data_developing", #  "lexis_data_young"
     ]),
    ("Communication\noptimized",
     ["kaysons_generated_networks_diffusion",
      "kaysons_generated_networks_propagation",
      "kaysons_generated_networks_routing"]),
    ("Reference\nnetworks",
     ["ring_lattice_networks", "erdos_renyi_networks"]),
]
ROW_LABELS = ["Repertoire diversity", "Repertoire size"]  # 0 = divs, 1 = sizes
ROW_YLIM = [(0, 0.6), (0, 50)]

# From visualization_for_thesis/config.py (kept here so the script is standalone)
COLOR_SCHEME = {
    "suarez_MaMI_dataset":                    "#799372",
    "lexis_data_developing":                  "#C74800",
    "lexis_data_young":                       "#BD3B1A",
    "kaysons_generated_networks_diffusion":   "#F7BE18",
    "kaysons_generated_networks_propagation": "#262F3F",
    "kaysons_generated_networks_routing":     "#6E3AA3",
    "ring_lattice_networks":                  "#1a1f1f",
    "erdos_renyi_networks":                   "#B8B8B8",
}
SHORT_LABEL = {
    "suarez_MaMI_dataset":                    "MaMI",
    "lexis_data_developing":                  "HCP-D",
    "lexis_data_young":                       "Young",
    "kaysons_generated_networks_diffusion":   "Diff",
    "kaysons_generated_networks_propagation": "Prop",
    "kaysons_generated_networks_routing":     "Rout",
    "ring_lattice_networks":                  "RL",
    "erdos_renyi_networks":                   "ER",
}


def cm_to_inch(t):
    return tuple(v / 2.54 for v in t)


def pick_distance(dist, idx):
    """Return the 2D distance matrix for network `idx`."""
    if dist.ndim == 3 and dist.shape[0] > 1:
        return dist[idx]          # per-network stack
    if dist.ndim == 3:
        return dist[0]            # single matrix stored as (1, N, N)
    return dist                   # plain (N, N)


def averaged_sweep(A, D, n_runs):
    """Run the repertoire sweep `n_runs` times and average size/diversity curves."""
    sizes_runs, divs_runs, T_vec = [], [], None
    for _ in range(n_runs):
        res = repertoire_sweep_weighted_by_distances(A, D)
        T_vec = np.asarray(res["T_vec"], dtype=float)
        sizes_runs.append(np.asarray(res["sizes"], dtype=float))
        divs_runs.append(np.asarray(res["diversities"], dtype=float))
    return (T_vec,
            np.mean(sizes_runs, axis=0),
            np.mean(divs_runs, axis=0))


def compute(n_runs, n_nets):
    """Compute averaged per-network curves for every dataset. Returns a dict."""
    out = {}
    for ds, (conn_file, dist_file) in DATASETS.items():
        conn = np.load(PREP / ds / "01_connectomes" / conn_file)
        dist = np.load(PREP / ds / "02_distance_matrices" / dist_file)
        n_take = min(n_nets, conn.shape[0])
        print(f"  {ds:42s} {n_take} network(s) x {n_runs} runs")

        T_ref, sizes_nets, divs_nets, tcrit_nets = None, [], [], []
        for i in range(n_take):
            # Deterministic seed per (dataset, network) -> reproducible runs.
            _seed_numba_rng((abs(hash(ds)) % 100000) + i)
            A = conn[i].astype(np.float64)
            D = pick_distance(dist, i)
            T_vec, sizes_avg, divs_avg = averaged_sweep(A, D, n_runs)
            T_ref = T_vec
            sizes_nets.append(sizes_avg)
            divs_nets.append(divs_avg)
            # critical threshold = T at peak of the averaged size curve
            tcrit_nets.append(T_vec[int(np.argmax(sizes_avg))])

        out[f"{ds}__T"] = T_ref
        out[f"{ds}__sizes"] = np.array(sizes_nets)     # (n_nets, n_T)
        out[f"{ds}__divs"] = np.array(divs_nets)       # (n_nets, n_T)
        out[f"{ds}__tcrit"] = np.array(tcrit_nets)     # (n_nets,)
    return out


def load_or_compute(recompute, n_runs, n_nets):
    if CACHE.exists() and not recompute:
        data = np.load(CACHE, allow_pickle=True)
        cached_ds = set(k.rsplit("__", 1)[0] for k in data.files if "__" in k)
        if (int(data.get("n_runs", -1)) == n_runs
                and int(data.get("n_nets", -1)) == n_nets
                and set(DATASETS).issubset(cached_ds)):
            print(f"Loaded cached curves from {CACHE}")
            return {k: data[k] for k in data.files}
        print("Cache parameters/datasets differ -> recomputing.")
    print(f"Computing averaged repertoire sweeps (runs={n_runs}, nets/dataset={n_nets}) ...")
    out = compute(n_runs, n_nets)
    out["n_runs"] = np.array(n_runs)
    out["n_nets"] = np.array(n_nets)
    np.savez(CACHE, **out)
    print(f"Cached curves -> {CACHE}")
    return out


def plot(data, n_runs):
    ALPHA_TRACE = 0.30   # per-network averaged traces
    ALPHA_VLINE = 0.20   # per-network critical-threshold lines
    n_cols = len(COLUMNS)
    fig, axes = plt.subplots(
        2, n_cols, figsize=cm_to_inch((18, 9)), sharex=True
    )
    for col_idx, (title, datasets) in enumerate(COLUMNS):
        for row_idx in range(2):  # 0 = diversity, 1 = size
            ax = axes[row_idx, col_idx]
            ax.set_xscale("log")
            ax.set_ylim(*ROW_YLIM[row_idx])

            for ds in datasets:
                color = COLOR_SCHEME[ds]
                T = data[f"{ds}__T"]
                vals = data[f"{ds}__sizes"] if row_idx == 1 else data[f"{ds}__divs"]

                # faint vertical line at every underlying critical threshold
                for tc in data[f"{ds}__tcrit"]:
                    ax.axvline(tc, color=color, lw=0.8, alpha=ALPHA_VLINE,
                               zorder=0, label="_nolegend_")
                # per-network averaged traces
                for v in vals:
                    ax.plot(T, v, color=color, alpha=ALPHA_TRACE, lw=0.8,
                            label="_nolegend_")
                # dataset mean (bold)
                ax.plot(T, vals.mean(axis=0), color=color, lw=1.8,
                        label=SHORT_LABEL[ds])

            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="upper right", fontsize=6, framealpha=0.9)

            if col_idx == 0:
                ax.set_ylabel(ROW_LABELS[row_idx])
            else:
                ax.set_yticklabels([])
            if row_idx == 1:
                ax.set_xlabel("Threshold $T$")

        axes[0, col_idx].set_title(title)

    print(f"Dynamical repertoire sweep, averaged over {n_runs} runs per network")
    # fig.suptitle(f"Dynamical repertoire sweep, averaged over {n_runs} runs per network",
    #              fontsize=9)
    fig.tight_layout()
    THESIS_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved figure -> {OUT_PDF}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=20, help="CA runs to average per network")
    p.add_argument("--nets", type=int, default=5, help="networks to sample per dataset")
    p.add_argument("--recompute", action="store_true", help="ignore the cache")
    args = p.parse_args()

    data = load_or_compute(args.recompute, args.runs, args.nets)
    plot(data, args.runs)


if __name__ == "__main__":
    main()
