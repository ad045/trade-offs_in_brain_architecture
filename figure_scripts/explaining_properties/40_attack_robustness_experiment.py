"""
Attack robustness experiment: targeted (hub-first) vs random node removal.
================================================================================

Goal
----
Show *why* and *how* network robustness to attacks depends on topology: degree
heterogeneity creates a trade-off - hub-dominated networks tolerate random
failure beautifully yet shatter under targeted (high-degree-first) attack,
while homogeneous networks degrade the same way whoever you remove.

Uses the *actual thesis networks* (all N=100, ~10% density on Schaefer-100):
  - Grid (ring lattice)        - wiring-economy anchor (nearest neighbours)
  - Erdos-Renyi                - random baseline, homogeneous degrees
  - Communication-optimised    - YANAT routing / diffusion / propagation
  - HCP (empirical, n=100) and MaMI (n=224) connectomes for the cloud scatter

The attack procedure is identical to the thesis property
`targeted_attack_robustness` (src/analysis/further_measures.py): nodes removed
sequentially, tracking the fraction of nodes in the largest connected component
(LCC) relative to original N; targeted = static high-degree-first order; random
= averaged over permutations; R-index = area under LCC(f); vulnerability gap =
R_random - R_targeted. LCC is evaluated with scipy.csgraph for speed (identical
to networkx connected_components).

Reference: Albert, Jeong & Barabasi (2000), Nature 406:378-382.

Produces THREE figures in figures/experiments/:
  1. attack_robustness_intuition  - the routing network, 30% removed by hubs vs
                                     at random (full 18 cm width, legend below)
  2. attack_robustness_curves     - LCC(f) curves for all reference networks (18x6)
  3. attack_robustness_scatter    - degree heterogeneity vs vulnerability gap,
                                     dots coloured by dataset; HCP + MaMI clouds

Run:  conda activate ma_thesis && python scripts/40_attack_robustness_experiment.py
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# ----------------------------------------------------------------------------
# Palette (clean four-colour set): amber / sky / ink / cream + derived greys.
# Two accents (sky = intact, amber = under stress) on a warm paper background;
# the greys are ink blended into cream so nothing falls off-palette.
# ----------------------------------------------------------------------------
ORANGE = "#FF961F" # orange
SKY = "#3FA5C4" # blue
INK = "#232324"
CREAM = "#FFFCF2"

CHARCOAL = INK          # alias: text / structural ink
FRAG_GREY = "#ABAAA4"   # fragmented-off nodes (ink blended into cream)
EDGE_GREY = "#D3D1C9"   # network edges (lighter blend)

C_RANDOM = INK          # random failure (neutral baseline)
C_TARGET = SKY # ORANGE        # targeted (hub) attack
C_GAP = SKY # ORANGE           # vulnerability gap fill (warm = danger)
C_LCC = INK # SKY             # nodes in the largest connected component

plt.rcParams.update({
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.titlecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})

CM = 1 / 2.54
RNG = np.random.default_rng(7)

# try:
#     import visual_config as vc
#     vc.set_visual_style()
# except Exception:
#     pass

DATA = "/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/preprocessed"

# Reference networks used throughout the thesis.
NETWORK_FILES = {
    "Grid (lattice)":  f"{DATA}/ring_lattice_networks/01_connectomes/ring_lattice_10_percent.npy",
    "Erdos-Renyi":     f"{DATA}/erdos_renyi_networks/01_connectomes/erdos_renyi_10_percent.npy",
    "Diffusion":       f"{DATA}/kaysons_generated_networks_diffusion/01_connectomes/diffusion_10_percent.npy",
    "Propagation":     f"{DATA}/kaysons_generated_networks_propagation/01_connectomes/propagation_10_percent.npy",
    "Routing":         f"{DATA}/kaysons_generated_networks_routing/01_connectomes/routing_10_percent.npy",
}
COMM_OPTIMISED = {"Diffusion", "Propagation", "Routing"}

# Empirical datasets (per-subject connectomes) for the cloud scatter.
EMPIRICAL_FILES = {
    "HCP (empirical)": f"{DATA}/hcp_schaefer_100_dataset/01_connectomes/00_connectomes_density10.npy",
    "MaMI":            f"{DATA}/suarez_MaMI_dataset/01_connectomes/00_connectomes_50_bin_wo_idx_95.npy",
}

# Dataset colours (from visualization_for_thesis/00_1_morphospace_pca.ipynb).
DATASET_COLOR = {
    "Grid (lattice)":  "#1a1f1f",
    "Erdos-Renyi":     "#B8B8B8",
    "Diffusion":       "#F7BE18",
    "Propagation":     "#262F3F",
    "Routing":         "#6E3AA3",
    "HCP (empirical)": "#4BAE6A",
    "MaMI":            "#799372",
}


def load_adj(A) -> np.ndarray:
    """Binarize + symmetrize a single adjacency matrix."""
    A_bin = ((A + A.T) > 0).astype(float)
    np.fill_diagonal(A_bin, 0)
    return A_bin


def load_one(path: str) -> np.ndarray:
    arr = np.load(path)
    return load_adj(arr[0] if arr.ndim == 3 else arr)


def load_stack(path: str):
    """Return a list of binarised adjacency matrices from an (N, n, n) file."""
    arr = np.load(path)
    if arr.ndim == 2:
        arr = arr[None]
    return [load_adj(arr[i]) for i in range(arr.shape[0])]


# ============================================================================
# Attack mechanics  (mirrors src/analysis/further_measures.py; scipy LCC)
# ============================================================================
def lcc_fraction(adj: np.ndarray, n_original: int) -> float:
    if adj.shape[0] == 0:
        return 0.0
    _, labels = connected_components(csr_matrix(adj), directed=False)
    return np.bincount(labels).max() / n_original


def attack_curve(adj: np.ndarray, order: np.ndarray) -> np.ndarray:
    n = adj.shape[0]
    remaining = list(range(n))
    cur = adj.copy()
    fracs = [lcc_fraction(cur, n)]
    for node in order:
        if node not in remaining:
            continue
        idx = remaining.index(node)
        cur = np.delete(np.delete(cur, idx, axis=0), idx, axis=1)
        remaining.pop(idx)
        fracs.append(lcc_fraction(cur, n) if cur.shape[0] else 0.0)
    return np.asarray(fracs)


def robustness(A_bin: np.ndarray, n_random: int = 20, curves: bool = True):
    n = A_bin.shape[0]
    deg = A_bin.sum(axis=1)
    targeted = attack_curve(A_bin, np.argsort(-deg))
    r_targeted = float(np.trapz(targeted, dx=1.0 / n))
    rnd = [attack_curve(A_bin, RNG.permutation(n)) for _ in range(n_random)]
    random_mean = np.mean(rnd, axis=0)
    r_random = float(np.trapz(random_mean, dx=1.0 / n))
    cv = float(deg.std() / deg.mean()) if deg.mean() > 0 else 0.0
    out = dict(r_targeted=r_targeted, r_random=r_random,
               gap=r_random - r_targeted, cv=cv)
    if curves:
        out.update(f=np.arange(n + 1) / n, targeted=targeted, random=random_mean)
    return out


# ============================================================================
# Figure 1 - intuition (full page width, legend below)
# ============================================================================
def draw_state(ax, G_full, pos, removed: set, hubs: set, title: str, show_hubs: bool):
    n_orig = G_full.number_of_nodes()
    G = G_full.copy()
    G.remove_nodes_from(removed)
    lcc = max(nx.connected_components(G), key=len) if G.number_of_nodes() else set()
    lcc_frac = len(lcc) / n_orig

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=EDGE_GREY, width=0.7, alpha=0.9)
    deg = dict(G_full.degree())
    nx.draw_networkx_nodes(
        G, pos, nodelist=list(G.nodes()), ax=ax,
        node_color=[C_LCC if v in lcc else FRAG_GREY for v in G.nodes()],
        node_size=[6 + 2.2 * deg[v] for v in G.nodes()],
        edgecolors="white", linewidths=0.2)
    if show_hubs and hubs:
        hx = np.array([pos[v] for v in hubs])
        ax.scatter(hx[:, 0], hx[:, 1], s=[28 + 3 * deg[v] for v in hubs],
                   facecolors="none", edgecolors=C_TARGET, linewidths=1.2, zorder=6)
    ax.set_title(title, fontsize=9)
    ax.text(0.5, -0.02, f"LCC = {lcc_frac:.0%}", transform=ax.transAxes,
            ha="center", va="top", fontsize=11, fontweight="bold",
            color=(C_TARGET if lcc_frac < 0.5 else CHARCOAL))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)


def figure_intuition(adjs, out_dir):
    A_demo = adjs["Routing"]
    G_demo = nx.from_numpy_array(A_demo)
    pos = nx.spring_layout(G_demo, seed=4, k=0.30, iterations=300)
    n = G_demo.number_of_nodes()
    n_remove = int(round(0.30 * n))
    hubs = set(np.argsort(-A_demo.sum(axis=1))[:n_remove].tolist())
    rnd = set(RNG.choice(n, size=n_remove, replace=False).tolist())

    fig, axes = plt.subplots(1, 3, figsize=(18 * CM, 9.2 * CM))
    draw_state(axes[0], G_demo, pos, set(), hubs,
               "Communication-optimised (routing)\nintact - hubs circled", True)
    draw_state(axes[1], G_demo, pos, hubs, hubs,
               f"Targeted: remove top {n_remove} hubs\n(30% of nodes)", False)
    draw_state(axes[2], G_demo, pos, rnd, hubs,
               f"Random: remove {n_remove} nodes\n(30% of nodes)", False)
    fig.suptitle("Same removal budget, opposite outcome",
                 fontsize=11, fontweight="bold", y=0.99)

    leg = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_LCC,
               markersize=9, label="node in largest component"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=FRAG_GREY,
               markersize=9, label="node fragmented off"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
               markeredgecolor=C_TARGET, markersize=11, label="hub (attack target)"),
    ]
    fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.12, wspace=0.05)
    _save(fig, out_dir, "attack_robustness_intuition")


# ============================================================================
# Figure 2 - robustness curves (18 x 6)
# ============================================================================
def figure_curves(results, order, out_dir):
    n_net = len(order)
    fig, axes = plt.subplots(1, n_net, figsize=(18 * CM, 6 * CM), sharey=True)
    for ax, name in zip(axes, order):
        res = results[name]
        f, t, r = res["f"], res["targeted"], res["random"]
        ax.fill_between(f, t, r, color=C_GAP, alpha=0.35, lw=0)
        ax.plot(f, r, color=C_RANDOM, lw=1.8)
        ax.plot(f, t, color=C_TARGET, lw=1.8, ls="--")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        tag = "  (comm.-opt.)" if name in COMM_OPTIMISED else ""
        ax.set_title(f"{name}{tag}\nCV={res['cv']:.2f}", fontsize=8.5)
        ax.set_xlabel("fraction removed, f", fontsize=8.5)
        ax.text(0.95, 0.95,
                f"$R_{{rand}}$={res['r_random']:.2f}\n$R_{{tgt}}$={res['r_targeted']:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                color=CHARCOAL)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("largest component  S(f)")

    handles = [
        Line2D([0], [0], color=C_RANDOM, lw=1.8, label="random failure"),
        Line2D([0], [0], color=C_TARGET, lw=1.8, ls="--", label="targeted attack"),
        Line2D([0], [0], color=C_GAP, lw=6, alpha=0.6, label="vulnerability gap"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.30, wspace=0.12)
    _save(fig, out_dir, "attack_robustness_curves")


# ============================================================================
# Figure 3 - heterogeneity vs vulnerability, dataset-coloured + empirical clouds
# ============================================================================
def figure_scatter(results, order, clouds, out_dir):
    fig, ax = plt.subplots(figsize=(13 * CM, 11 * CM))

    all_cv, all_gap = [], []

    # empirical clouds first (behind), high transparency
    for ds, pts in clouds.items():
        cv = [p[0] for p in pts]; gap = [p[1] for p in pts]
        ax.scatter(cv, gap, s=26, color=DATASET_COLOR[ds], alpha=0.22,
                   linewidths=0, zorder=2, label=f"{ds}  (n={len(pts)})")
        all_cv += cv; all_gap += gap

    # reference networks on top, solid
    for name in order:
        res = results[name]
        ax.scatter(res["cv"], res["gap"], s=130, color=DATASET_COLOR[name],
                   edgecolors="white", linewidths=1.0, zorder=4,
                   label=name.split(" ")[0])
        ax.annotate(name.split(" ")[0], (res["cv"], res["gap"]), fontsize=7.5,
                    xytext=(6, 4), textcoords="offset points", zorder=5)
        all_cv.append(res["cv"]); all_gap.append(res["gap"])

    # trend over all points
    all_cv = np.array(all_cv); all_gap = np.array(all_gap)
    coef = np.polyfit(all_cv, all_gap, 1)
    xx = np.linspace(all_cv.min(), all_cv.max(), 50)
    ax.plot(xx, np.polyval(coef, xx), color=CHARCOAL, lw=1.3, ls=":", zorder=3)
    r = np.corrcoef(all_cv, all_gap)[0, 1]
    ax.text(0.04, 0.96, f"Pearson r = {r:.2f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color=CHARCOAL)

    ax.axhline(0, color=FRAG_GREY, lw=0.7, zorder=0)
    ax.set_xlabel("degree heterogeneity  (CV of degree)")
    ax.set_ylabel("vulnerability gap   $R_{rand}-R_{tgt}$")
    ax.set_title("Degree heterogeneity drives attack-vulnerability", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="lower right", ncol=1,
              handletextpad=0.3, labelspacing=0.3)
    fig.tight_layout()
    _save(fig, out_dir, "attack_robustness_scatter")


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

    adjs = {name: load_one(path) for name, path in NETWORK_FILES.items()}
    results = {name: robustness(A, n_random=30) for name, A in adjs.items()}
    order = sorted(results, key=lambda n: results[n]["cv"])  # homogeneous -> hubs

    # empirical clouds: cv + gap per subject (no curves stored)
    clouds = {}
    for ds, path in EMPIRICAL_FILES.items():
        stack = load_stack(path)
        print(f"computing robustness for {ds}: {len(stack)} networks ...")
        clouds[ds] = [(r["cv"], r["gap"])
                      for r in (robustness(A, n_random=15, curves=False)
                                for A in stack)]

    figure_intuition(adjs, out_dir)
    figure_curves(results, order, out_dir)
    figure_scatter(results, order, clouds, out_dir)

    print("\nReference networks (R = area under S(f); higher = more robust):")
    print(f"{'network':<18}{'CV deg':>8}{'R_rand':>9}{'R_tgt':>8}{'gap':>8}")
    for n in order:
        r = results[n]
        print(f"{n:<18}{r['cv']:>8.2f}{r['r_random']:>9.2f}"
              f"{r['r_targeted']:>8.2f}{r['gap']:>8.2f}")


if __name__ == "__main__":
    main()
