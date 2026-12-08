"""
Shared scaffolding for the "how does this graph distance work" explainer scripts.
================================================================================

Scripts 46-53 each explain one of the eight distance measures that survive the
plausibility + redundancy filter in the benchmarking paper:

  46  DeltaCon                       (the original, self-contained script)
  47  Frobenius
  48  spectral (adjacency)
  49  spectral (non-backtracking)
  50  communicability correlation
  51  portrait divergence
  52  NetSimile
  53  KS-based energy (Betzel et al. 2016)

Every one of them produces the same THREE figures, in the same graphical style
as 46_deltacon_experiment.py:

  1. <measure>_mechanism    - a small graph and a rewired copy pushed through
                              the measure's own intermediate representation,
                              ending in the one number it returns
  2. <measure>_sensitivity  - (a) the measure vs Hamming as a real thesis
                              network is progressively rewired; (b) the
                              edge-importance test: deleting a high-betweenness
                              bridge vs a redundant intra-cluster edge
  3. <measure>_matrix       - pairwise distances between the reference networks
                              and HCP / MaMI subjects

Figures 2 and 3 are identical in construction for every measure, so they live
here and are driven by two callbacks per script:

    signature(A) -> whatever the measure precomputes per graph
    compare(s1, s2) -> float distance

This module holds the palette, the loaders, the perturbations and those two
generic figures. Each measure script holds only its own mechanism figure, its
signature/compare pair and its self-check.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

# ----------------------------------------------------------------------------
# Palette - same four-colour set as the other explaining_properties scripts.
# ----------------------------------------------------------------------------
AMBER = "#FF961F"
SKY = "#3FA5C4"
INK = "#232324"
BONE_WHITE = "#FFFCF2"

CHARCOAL = INK
GREY = "#ABAAA4"
EDGE_GREY = "#D3D1C9"

AFF_CMAP = LinearSegmentedColormap.from_list("aff", ["#EDE9DD", SKY, INK])
DIF_CMAP = LinearSegmentedColormap.from_list("dif", ["#EDE9DD", AMBER, "#7A3E00"])

plt.rcParams.update({
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.titlecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})

CM = 1 / 2.54

DATA = "/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/preprocessed"

NETWORK_FILES = {
    "Grid (lattice)":  f"{DATA}/ring_lattice_networks/01_connectomes/ring_lattice_10_percent.npy",
    "Erdos-Renyi":     f"{DATA}/erdos_renyi_networks/01_connectomes/erdos_renyi_10_percent.npy",
    "Diffusion":       f"{DATA}/kaysons_generated_networks_diffusion/01_connectomes/diffusion_10_percent.npy",
    "Propagation":     f"{DATA}/kaysons_generated_networks_propagation/01_connectomes/propagation_10_percent.npy",
    "Routing":         f"{DATA}/kaysons_generated_networks_routing/01_connectomes/routing_10_percent.npy",
}

EMPIRICAL_FILES = {
    "HCP (empirical)": f"{DATA}/hcp_schaefer_100_dataset/01_connectomes/00_connectomes_density10.npy",
    "MaMI":            f"{DATA}/suarez_MaMI_dataset/01_connectomes/00_connectomes_50_bin_wo_idx_95.npy",
}

DISTANCE_MATRIX = f"{DATA}/hcp_schaefer_100_dataset/02_distance_matrices/distance_matrix_100.npy"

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
    A_bin = ((A + A.T) > 0).astype(float)
    np.fill_diagonal(A_bin, 0)
    return A_bin


def load_one(path: str) -> np.ndarray:
    arr = np.load(path)
    return load_adj(arr[0] if arr.ndim == 3 else arr)


def load_stack(path: str, n_max: int | None = None):
    arr = np.load(path)
    if arr.ndim == 2:
        arr = arr[None]
    n = arr.shape[0] if n_max is None else min(n_max, arr.shape[0])
    return [load_adj(arr[i]) for i in range(n)]


def out_dir_for(script_file: str) -> str:
    d = os.path.abspath(os.path.join(os.path.dirname(script_file), "..",
                                     "figures", "experiments"))
    os.makedirs(d, exist_ok=True)
    return d


# ============================================================================
# Perturbations (identical to 46_deltacon_experiment.py)
# ============================================================================
def rewire(A: np.ndarray, frac: float, rng) -> np.ndarray:
    """Randomly relocate a fraction of edges, preserving the edge count."""
    B = A.copy()
    iu = np.triu_indices_from(B, k=1)
    present = np.flatnonzero(B[iu] > 0)
    absent = np.flatnonzero(B[iu] == 0)
    k = int(round(frac * len(present)))
    if k == 0:
        return B
    drop = rng.choice(present, size=k, replace=False)
    add = rng.choice(absent, size=k, replace=False)
    for idx in drop:
        B[iu[0][idx], iu[1][idx]] = B[iu[1][idx], iu[0][idx]] = 0.0
    for idx in add:
        B[iu[0][idx], iu[1][idx]] = B[iu[1][idx], iu[0][idx]] = 1.0
    return B


def drop_edge(A: np.ndarray, u: int, v: int) -> np.ndarray:
    B = A.copy()
    B[u, v] = B[v, u] = 0.0
    return B


def extreme_betweenness_edges(A: np.ndarray):
    """Return ((u,v) of highest edge betweenness, (u,v) of lowest, all values)."""
    G = nx.from_numpy_array(A)
    eb = nx.edge_betweenness_centrality(G)
    return max(eb, key=eb.get), min(eb, key=eb.get), eb


def hamming(A1: np.ndarray, A2: np.ndarray) -> float:
    """Number of edges that differ - the naive baseline every measure is against."""
    return float(np.abs(A1 - A2)[np.triu_indices_from(A1, k=1)].sum())


# ============================================================================
# The small demo pair used by every mechanism figure
# ============================================================================
def demo_pair(n: int = 24, kring: int = 3, frac: float = 0.15,
              seed_graph: int = 3, seed_rewire: int = 11):
    """Ring lattice G1 and a copy with `frac` of its edges relocated."""
    G1 = nx.watts_strogatz_graph(n, 2 * kring, 0.0, seed=seed_graph)
    A1 = nx.to_numpy_array(G1)
    A2 = rewire(A1, frac, np.random.default_rng(seed_rewire))
    G2 = nx.from_numpy_array(A2)
    return G1, A1, G2, A2, nx.circular_layout(G1)


def pair_figure(n_right_cols: int = 1, figsize=(18 * CM, 9.5 * CM),
                width_ratios=None, frac: float = 0.15, bottom: float = 0.17,
                wspace: float = 0.35, **pair_kw):
    """Figure whose first two columns are the demo pair (graph + A).

    Styled after figures/appendix/deltacon_explaination.pdf: white background,
    bold row labels above each row, a rule between the two rows, bare matrix
    panels, and grey flow arrows into the panel that produces the number.

    Returns (fig, gs, pair, axes) where `gs` is the 2 x (2 + n_right_cols)
    gridspec the calling script fills with its own intermediate representation,
    and `axes` maps "graph" / "adj" to the two rows' left-hand axes.
    """
    if width_ratios is None:
        width_ratios = [1, 1] + [1.05] * n_right_cols
    G1, A1, G2, A2, pos = demo_pair(frac=frac, **pair_kw)

    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2 + n_right_cols, width_ratios=width_ratios,
                          hspace=0.45, wspace=wspace,
                          left=0.06, right=0.97, top=0.88, bottom=bottom)

    axes = {"graph": [], "adj": []}
    pct = int(round(100 * frac))
    for row, (G, A, label, accent) in enumerate([
        (G1, A1, r"$\bf{G_1}$: Ring lattice", SKY),
        (G2, A2, r"$\bf{G_2}$: " + f"{pct}% of edges rewired", AMBER),
    ]):
        ax = fig.add_subplot(gs[row, 0])
        ax.set_facecolor("white")
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=EDGE_GREY, width=1.0)
        if row == 1:  # mark the edges that G1 does not have
            new = [(u, v) for u, v in G.edges() if A1[u, v] == 0]
            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=new,
                                   edge_color=accent, width=1.8)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=36,
                               node_color=CHARCOAL, linewidths=0)
        ax.text(-0.12, 1.10, label, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=9, color=INK)
        ax.set_axis_off()
        axes["graph"].append(ax)

        ax = bare(fig.add_subplot(gs[row, 1]))
        ax.imshow(A, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title("$A$", fontsize=9)
        axes["adj"].append(ax)

    return fig, gs, (G1, A1, G2, A2, pos), axes


def add_row_separator(fig, axes, x_end_ax=None, x0: float = 0.02):
    """The rule that divides the two rows, drawn above the second row's label.

    `axes` is the dict returned by pair_figure. The rule runs from the left edge
    to the right edge of `x_end_ax` (by default the first row's A panel).
    """
    p_bot = axes["graph"][1].get_position()
    if x_end_ax is None:
        x_end_ax = axes["adj"][0]
    x1 = x_end_ax.get_position().x1
    y = p_bot.y1 + 0.06
    fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure,
                          color=INK, lw=0.9))


def flow_arrow(fig, ax_from, ax_to, y_from: float = 0.5, y_to: float = 0.5,
               pad: float = 0.008, pad_to: float | None = None):
    """Grey arrow from the right edge of one panel to the left edge of another.

    Call after tight_layout(), which is when the axes positions are final.
    """
    p1, p2 = ax_from.get_position(), ax_to.get_position()
    start = (p1.x1 + pad, p1.y0 + y_from * p1.height)
    if pad_to is None:
        # stop short of the target panel's y-label, if it has one
        fig.canvas.draw()
        label = ax_to.yaxis.label
        if label.get_text():
            bb = label.get_window_extent().transformed(fig.transFigure.inverted())
            end_x = bb.x0 - 0.008
        else:
            end_x = p2.x0 - pad
    else:
        end_x = p2.x0 - pad_to
    end = (end_x, p2.y0 + y_to * p2.height)
    fig.add_artist(FancyArrowPatch(
        start, end, transform=fig.transFigure, arrowstyle="-|>",
        mutation_scale=11, color="#8C8C8C", lw=1.1, shrinkA=0, shrinkB=0))


def result_text(fig, ax, text: str, dy: float = 0.09, y: float | None = None,
                fontsize: float = 12):
    """The measure's value, set below a panel in the target figure's style.

    `y` overrides the default placement for panels that carry axis labels,
    which would otherwise collide with the text.
    """
    p = ax.get_position()
    fig.text(0.5 * (p.x0 + p.x1), p.y0 - dy if y is None else y, text,
             ha="center", va="top", fontsize=fontsize, color=INK)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


# ============================================================================
# Figure 2 - sensitivity + the edge-importance axiom  (generic)
# ============================================================================
def fig_sensitivity(out_dir: str, A: np.ndarray, net_name: str, stem: str,
                    signature, compare, measure_label: str,
                    sensitivity_title: str, importance_title: str,
                    n_rep: int = 5, n_frac: int = 11, value_fmt: str = "{:.4f}"):
    """Distance vs amount of rewiring, and one deleted edge in two places."""
    fracs = np.linspace(0.0, 0.5, n_frac)
    dist = np.zeros((len(fracs), n_rep))
    hm = np.zeros_like(dist)
    sig_A = signature(A)
    for i, f in enumerate(fracs):
        for r in range(n_rep):
            B = rewire(A, f, np.random.default_rng(1000 * r + i))
            dist[i, r] = compare(sig_A, signature(B))
            hm[i, r] = hamming(A, B)

    bridge, redundant, eb = extreme_betweenness_edges(A)
    d_bridge = compare(sig_A, signature(drop_edge(A, *bridge)))
    d_red = compare(sig_A, signature(drop_edge(A, *redundant)))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(18 * CM, 7 * CM),
                                  gridspec_kw=dict(width_ratios=[1.5, 1]))
    fig.patch.set_facecolor(BONE_WHITE)

    for vals, color, lab in [(dist, SKY, measure_label),
                             (hm, GREY, "Hamming (edges differing)")]:
        norm = vals.mean(axis=1).max()
        norm = norm if norm > 0 else 1.0
        m = vals.mean(axis=1) / norm
        s = vals.std(axis=1) / norm
        ax.plot(fracs, m, color=color, lw=1.6, marker="o", ms=3.5, label=lab)
        ax.fill_between(fracs, m - s, m + s, color=color, alpha=0.18, lw=0)
    ax.set_xlabel("fraction of edges rewired")
    ax.set_ylabel("distance (normalised)")
    ax.set_title(f"{sensitivity_title}\n({net_name}, N={A.shape[0]}, "
                 f"mean $\\pm$ sd over {n_rep} rewirings)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)

    ax2.bar([0, 1], [d_bridge, d_red], color=[AMBER, SKY], width=0.6)
    for x, val in [(0, d_bridge), (1, d_red)]:
        ax2.text(x, val, value_fmt.format(val), ha="center", va="bottom",
                 fontsize=8, color=CHARCOAL)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([f"bridge\nedge betw.\n{eb[bridge]:.3f}",
                         f"redundant\nedge betw.\n{eb[redundant]:.4f}"],
                        fontsize=8)
    ax2.set_xlim(-0.6, 1.6)
    ax2.set_ylabel(f"{measure_label} after one deletion")
    ax2.set_title(importance_title, fontsize=9)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(w_pad=2.5)
    save(fig, out_dir, stem)
    return d_bridge, d_red


# ============================================================================
# Figure 3 - pairwise distances across the thesis networks  (generic)
# ============================================================================
def fig_matrix(out_dir: str, stem: str, signature, compare, measure_label: str,
               title: str, n_subjects: int = 5, cmap=AFF_CMAP):
    graphs, labels, colors = [], [], []
    for name, path in NETWORK_FILES.items():
        graphs.append(load_one(path))
        labels.append(name)
        colors.append(DATASET_COLOR[name])
    for ds, path in EMPIRICAL_FILES.items():
        for i, A in enumerate(load_stack(path, n_subjects)):
            graphs.append(A)
            labels.append(f"{ds.split(' ')[0]} {i + 1}")
            colors.append(DATASET_COLOR[ds])

    k = len(graphs)
    sigs = [signature(A) for A in graphs]        # each graph reduced once
    M = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            M[i, j] = M[j, i] = compare(sigs[i], sigs[j])

    fig, ax = plt.subplots(figsize=(13 * CM, 11 * CM))
    fig.patch.set_facecolor(BONE_WHITE)
    im = ax.imshow(M, cmap=cmap, interpolation="nearest")
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(labels, rotation=90, fontsize=6.5)
    ax.set_yticklabels(labels, fontsize=6.5)
    for tick, c in zip(ax.get_xticklabels(), colors):
        tick.set_color(c)
    for tick, c in zip(ax.get_yticklabels(), colors):
        tick.set_color(c)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(measure_label, fontsize=8)
    cb.ax.tick_params(labelsize=6)

    for b in (len(NETWORK_FILES) - 0.5, len(NETWORK_FILES) + n_subjects - 0.5):
        ax.axhline(b, color=BONE_WHITE, lw=1.2)
        ax.axvline(b, color=BONE_WHITE, lw=1.2)

    ax.set_title(title, fontsize=9.5)
    fig.tight_layout()
    save(fig, out_dir, stem)
    return M, labels


def save(fig, out_dir, stem):
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(path, dpi=200, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"saved {path}")
    plt.close(fig)


# ============================================================================
# Self-check helpers: the axioms every measure in this set must satisfy
# ============================================================================
def check_metric_basics(compare, signature, atol: float = 1e-9,
                        monotone: bool = True, n: int = 40, k: int = 6,
                        p: float = 0.0):
    """Identity of indiscernibles, symmetry, and monotonicity under rewiring.

    `p` is the Watts-Strogatz rewiring probability of the test graph. The
    default 0.0 gives an exactly regular ring lattice; measures whose value
    depends on tie-breaking between degenerate eigenvalues need p > 0.
    """
    A = nx.to_numpy_array(nx.watts_strogatz_graph(n, k, p, seed=1))
    sig_A = signature(A)

    assert abs(compare(sig_A, signature(A))) < atol, \
        "identical graphs must have distance 0"

    B = rewire(A, 0.2, np.random.default_rng(0))
    sig_B = signature(B)
    d_ab, d_ba = compare(sig_A, sig_B), compare(sig_B, sig_A)
    assert abs(d_ab - d_ba) < 1e-8 * max(1.0, abs(d_ab)), "must be symmetric"

    if monotone:
        means = [np.mean([compare(sig_A, signature(rewire(A, f, np.random.default_rng(r))))
                          for r in range(4)]) for f in (0.05, 0.2, 0.45)]
        assert means[0] < means[1] < means[2], f"not monotone in rewiring: {means}"
    return A
