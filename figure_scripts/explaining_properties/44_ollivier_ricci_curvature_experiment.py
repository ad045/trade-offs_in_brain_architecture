"""
Ollivier-Ricci curvature experiment: which edges are bridges, which are redundant.
================================================================================

Goal
----
Make Ollivier-Ricci curvature (ORC) legible. ORC assigns every *edge* a local
geometric label by comparing how cheaply the two endpoints' neighbourhoods can
be transported into one another (Wasserstein-1 cost) against the edge length:

    kappa(x, y) = 1 - W1(mu_x, mu_y) / d(x, y),   mu_x = alpha-lazy random walk.

  - positive kappa  -> endpoints share many neighbours: a redundant, well-
                       clustered region with parallel paths.
  - negative kappa  -> endpoints share few neighbours: a bottleneck / bridge
                       whose removal lengthens local routes.
  - near zero       -> tree-like local structure.

The structural knob that moves the ORC distribution is therefore *triangle
participation* / clustering: the more an edge sits inside triangles, the more
positive its curvature. Networks rich in triangles (e.g. the ring lattice) have
strongly positive mean ORC; networks built from shortcuts and bridges push the
distribution negative.

Mirrors the thesis computation exactly
--------------------------------------
src/analysis/further_measures.py: ollivier_ricci_curvature(A)
  - symmetrise, drop isolates, OllivierRicci(G, alpha=0.5)
  - per-network summary kept by the thesis: orc_mean, orc_min, orc_skewness
We reuse the very same OllivierRicci backend (src/analysis/ollivier_ricci_curvature)
and alpha = 0.5, and recompute the identical Fisher-Pearson skewness.

Uses the *actual thesis networks* (all N=100, ~10% density on Schaefer-100):
  Grid (ring lattice), Erdos-Renyi, YANAT routing/diffusion/propagation, plus
  the HCP (n=100) and MaMI (n=225) empirical connectomes for the cloud scatter.

Produces THREE figures in figures/experiments/:
  1. orc_intuition  - routing network, every edge coloured by curvature, with two
                      local-neighbourhood insets explaining the most negative
                      (bridge) and most positive (cluster) edge (18 cm width)
  2. orc_distributions - per-edge ORC histogram for each reference network,
                      ordered by clustering (18 x 6)
  3. orc_scatter    - clustering (transitivity) vs mean ORC, dataset-coloured
                      dots + HCP/MaMI clouds (13 x 11)

Run:  conda activate ma_thesis && python scripts/44_ollivier_ricci_curvature_experiment.py
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.analysis.ollivier_ricci_curvature import OllivierRicci  # thesis backend

# ----------------------------------------------------------------------------
# Palette (clean four-colour set): amber / sky / ink / cream + derived greys.
# Two accents (sky = redundant, amber = bridge) on a warm paper background;
# the greys are ink blended into cream so nothing falls off-palette.
# ----------------------------------------------------------------------------
AMBER = "#FF961F"
SKY = "#3FA5C4"
INK = "#232324"
BONE_WHITE = "#FFFCF2"

CHARCOAL = INK      # alias: text / structural ink
EARTH = AMBER       # shared-neighbour highlight (warm)
GREY = "#ABAAA4"    # de-emphasised nodes / zero line (ink blended into cream)
EDGE_GREY = "#D3D1C9"  # local-subgraph edges (lighter blend)

C_NEG = AMBER       # negative curvature = bottleneck / bridge
C_POS = SKY         # positive curvature = redundant / clustered

# Diverging map for per-edge curvature: amber (negative) -> light -> sky (positive)
ORC_CMAP = LinearSegmentedColormap.from_list("orc_div", [C_NEG, "#EDE9DD", C_POS])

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
ALPHA = 0.5         # lazy-random-walk parameter, identical to the thesis

DATA = "/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/preprocessed"

NETWORK_FILES = {
    "Grid (lattice)":  f"{DATA}/ring_lattice_networks/01_connectomes/ring_lattice_10_percent.npy",
    "Erdos-Renyi":     f"{DATA}/erdos_renyi_networks/01_connectomes/erdos_renyi_10_percent.npy",
    "Diffusion":       f"{DATA}/kaysons_generated_networks_diffusion/01_connectomes/diffusion_10_percent.npy",
    "Propagation":     f"{DATA}/kaysons_generated_networks_propagation/01_connectomes/propagation_10_percent.npy",
    "Routing":         f"{DATA}/kaysons_generated_networks_routing/01_connectomes/routing_10_percent.npy",
}
COMM_OPTIMISED = {"Diffusion", "Propagation", "Routing"}

EMPIRICAL_FILES = {
    "HCP (empirical)": f"{DATA}/hcp_schaefer_100_dataset/01_connectomes/00_connectomes_density10.npy",
    "MaMI":            f"{DATA}/suarez_MaMI_dataset/01_connectomes/00_connectomes_50_bin_wo_idx_95.npy",
}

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


def load_stack(path: str):
    arr = np.load(path)
    if arr.ndim == 2:
        arr = arr[None]
    return [load_adj(arr[i]) for i in range(arr.shape[0])]


# ============================================================================
# ORC computation  (identical to src/analysis/further_measures.py)
# ============================================================================
def _skewness(x: np.ndarray) -> float:
    mu = np.mean(x)
    std = np.std(x, ddof=1)
    n = len(x)
    if std > 0 and n > 2:
        return float((n / ((n - 1) * (n - 2))) * np.sum(((x - mu) / std) ** 3))
    return 0.0


def clean_graph(A_bin: np.ndarray) -> nx.Graph:
    """Build the graph, drop isolates, relabel to contiguous integers.

    Relabelling leaves every edge (and thus every curvature value) untouched; it
    only keeps the backend's all-pairs-distance matrix indexable after isolate
    removal. Mirrors the thesis isolate removal in further_measures.py.
    """
    G = nx.from_numpy_array(A_bin)
    G.remove_nodes_from(list(nx.isolates(G)))
    return nx.convert_node_labels_to_integers(G)


def compute_orc(A_bin: np.ndarray):
    """Return (summary dict, graph with per-edge curvature). alpha = 0.5."""
    G = clean_graph(A_bin)
    orc = OllivierRicci(G, alpha=ALPHA, verbose="ERROR")
    orc.compute_ricci_curvature()
    curv = np.array([d.get("ricciCurvature", 0.0)
                     for _, _, d in orc.G.edges(data=True)])
    summary = dict(
        mean=float(np.mean(curv)),
        omin=float(np.min(curv)),
        skew=_skewness(curv),
        frac_neg=float(np.mean(curv < 0)),
        transitivity=float(nx.transitivity(G)),
        curv=curv,
    )
    return summary, orc.G


# ============================================================================
# Figure 1 - intuition: edges coloured by curvature + two explanatory insets
# ============================================================================
def _shared(G, u, v):
    return set(G[u]) & set(G[v])


def _draw_neighbourhood(ax, G, u, v, kappa, accent, title):
    """Draw the local subgraph around edge (u, v); highlight shared neighbours."""
    nodes = {u, v} | set(G[u]) | set(G[v])
    H = G.subgraph(nodes)
    shared = _shared(G, u, v)
    pos = nx.spring_layout(H, seed=2, k=0.9, iterations=200)

    nx.draw_networkx_edges(H, pos, ax=ax, edge_color=EDGE_GREY, width=0.5, alpha=0.8)
    # the focal edge, drawn thick in its accent colour
    nx.draw_networkx_edges(H, pos, ax=ax, edgelist=[(u, v)],
                           edge_color=accent, width=2.6)
    colours, sizes = [], []
    for w in H.nodes():
        if w in (u, v):
            colours.append(CHARCOAL); sizes.append(150)
        elif w in shared:
            colours.append(EARTH); sizes.append(95)
        else:
            colours.append(GREY); sizes.append(45)
    nx.draw_networkx_nodes(H, pos, ax=ax, node_color=colours, node_size=sizes,
                           edgecolors="white", linewidths=0.6)
    ax.set_title(f"{title}\n{len(shared)} shared neighbours   "
                 r"$\kappa$ = " + f"{kappa:+.2f}",
                 fontsize=8.5, color=accent)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)


def figure_intuition(out_dir):
    A = load_one(NETWORK_FILES["Routing"])
    G = clean_graph(A)
    orc = OllivierRicci(G, alpha=ALPHA, verbose="ERROR")
    orc.compute_ricci_curvature()
    Gc = orc.G

    edges = list(Gc.edges())
    kappa = np.array([Gc[u][v]["ricciCurvature"] for u, v in edges])
    shared = np.array([len(_shared(Gc, u, v)) for u, v in edges])

    # Pick the two illustrative edges by their *mechanism* (shared-neighbour
    # count), not by raw curvature, so each inset's caption is honest:
    #   bridge  = fewest shared neighbours, most negative kappa among those;
    #   cluster = most shared neighbours (triangle-embedded), positive kappa.
    neg_pool = np.where(shared == shared.min())[0]
    i_min = neg_pool[int(np.argmin(kappa[neg_pool]))]
    i_max = int(np.lexsort((kappa, shared))[-1])  # max shared, tie-break kappa
    e_min, e_max = edges[i_min], edges[i_max]
    k_min, k_max = kappa[i_min], kappa[i_max]

    pos = nx.spring_layout(G, seed=4, k=0.30, iterations=300)
    vext = max(abs(k_min), abs(k_max))
    norm = TwoSlopeNorm(vmin=-vext, vcenter=0.0, vmax=vext)
    cmap = ORC_CMAP  # sky (positive / redundant) -> light -> amber (negative / bridge)

    fig = plt.figure(figsize=(18 * CM, 9.4 * CM))
    gs = fig.add_gridspec(2, 3, width_ratios=[2.0, 1.0, 1.0],
                          height_ratios=[1, 1], wspace=0.10, hspace=0.35)
    ax_main = fig.add_subplot(gs[:, 0])
    ax_neg = fig.add_subplot(gs[0, 1:])
    ax_pos = fig.add_subplot(gs[1, 1:])

    # main panel: every edge coloured by curvature
    ec = [cmap(norm(Gc[u][v]["ricciCurvature"])) for u, v in edges]
    nx.draw_networkx_edges(G, pos, ax=ax_main, edgelist=edges,
                           edge_color=ec, width=1.1)
    deg = dict(G.degree())
    nx.draw_networkx_nodes(G, pos, ax=ax_main, node_color=CHARCOAL,
                           node_size=[5 + 1.6 * deg[v] for v in G.nodes()],
                           edgecolors="white", linewidths=0.2)
    # mark the two example edges
    for (u, v), acc in [(e_min, C_NEG), (e_max, C_POS)]:
        ax_main.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                     color=acc, lw=3.2, zorder=5)
        mx, my = (pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2
        ax_main.scatter([mx], [my], s=70, facecolors="none",
                        edgecolors=acc, linewidths=1.6, zorder=6)
    ax_main.set_title("Routing network - every edge coloured by its "
                      "Ollivier-Ricci curvature", fontsize=9)
    ax_main.set_xticks([]); ax_main.set_yticks([]); ax_main.set_aspect("equal")
    for s in ax_main.spines.values():
        s.set_visible(False)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax_main, fraction=0.045, pad=0.02)
    cb.set_label(r"edge curvature  $\kappa$", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.ax.text(0.5, 1.02, "redundant", transform=cb.ax.transAxes,
               ha="center", va="bottom", fontsize=6.5, color=C_POS)
    cb.ax.text(0.5, -0.02, "bottleneck", transform=cb.ax.transAxes,
               ha="center", va="top", fontsize=6.5, color=C_NEG)

    _draw_neighbourhood(ax_neg, Gc, e_min[0], e_min[1], k_min, C_NEG,
                        "Bridge edge: fewest shared neighbours")
    _draw_neighbourhood(ax_pos, Gc, e_max[0], e_max[1], k_max, C_POS,
                        "Cluster edge: most shared neighbours")

    fig.suptitle("Ollivier-Ricci curvature labels every edge: "
                 "bridge (negative) vs redundant (positive)",
                 fontsize=10.5, fontweight="bold", y=1.0)
    fig.subplots_adjust(left=0.01, right=0.96, top=0.86, bottom=0.04)
    _save(fig, out_dir, "orc_intuition")


# ============================================================================
# Figure 2 - per-edge ORC distribution for each reference network
# ============================================================================
def figure_distributions(results, order, out_dir):
    n_net = len(order)
    fig, axes = plt.subplots(1, n_net, figsize=(18 * CM, 6 * CM), sharey=True)
    bins = np.linspace(-0.6, 1.0, 33)
    for ax, name in zip(axes, order):
        res = results[name]
        c = res["curv"]
        ax.hist(c[c >= 0], bins=bins, color=C_POS, alpha=0.85, lw=0)
        ax.hist(c[c < 0], bins=bins, color=C_NEG, alpha=0.85, lw=0)
        ax.axvline(0, color=GREY, lw=0.8)
        ax.axvline(res["mean"], color=CHARCOAL, lw=1.6, ls="--")
        ax.axvline(res["omin"], color=C_NEG, lw=1.2, ls=":")
        tag = "  (comm.-opt.)" if name in COMM_OPTIMISED else ""
        ax.set_title(f"{name}{tag}\nC = {res['transitivity']:.2f}", fontsize=8.5)
        ax.set_xlabel(r"edge curvature  $\kappa$", fontsize=8.5)
        ax.text(0.96, 0.95,
                f"mean={res['mean']:.2f}\nmin={res['omin']:.2f}\n"
                f"skew={res['skew']:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7,
                color=CHARCOAL)
        ax.set_xlim(-0.6, 1.0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("number of edges")

    handles = [
        Line2D([0], [0], color=C_POS, lw=6, alpha=0.85, label=r"$\kappa>0$ redundant"),
        Line2D([0], [0], color=C_NEG, lw=6, alpha=0.85, label=r"$\kappa<0$ bridge"),
        Line2D([0], [0], color=CHARCOAL, lw=1.6, ls="--", label="mean"),
        Line2D([0], [0], color=C_NEG, lw=1.2, ls=":", label="min (worst bottleneck)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.32, wspace=0.12)
    _save(fig, out_dir, "orc_distributions")


# ============================================================================
# Figure 3 - clustering vs mean ORC, dataset-coloured + empirical clouds
# ============================================================================
def figure_scatter(results, order, clouds, out_dir):
    fig, ax = plt.subplots(figsize=(13 * CM, 11 * CM))
    all_x, all_y = [], []

    for ds, pts in clouds.items():
        x = [p[0] for p in pts]; y = [p[1] for p in pts]
        ax.scatter(x, y, s=26, color=DATASET_COLOR[ds], alpha=0.22,
                   linewidths=0, zorder=2, label=f"{ds}  (n={len(pts)})")
        all_x += x; all_y += y

    for name in order:
        res = results[name]
        ax.scatter(res["transitivity"], res["mean"], s=130,
                   color=DATASET_COLOR[name], edgecolors="white",
                   linewidths=1.0, zorder=4, label=name.split(" ")[0])
        ax.annotate(name.split(" ")[0], (res["transitivity"], res["mean"]),
                    fontsize=7.5, xytext=(6, 4), textcoords="offset points",
                    zorder=5)
        all_x.append(res["transitivity"]); all_y.append(res["mean"])

    all_x = np.array(all_x); all_y = np.array(all_y)
    coef = np.polyfit(all_x, all_y, 1)
    xx = np.linspace(all_x.min(), all_x.max(), 50)
    ax.plot(xx, np.polyval(coef, xx), color=CHARCOAL, lw=1.3, ls=":", zorder=3)
    r = np.corrcoef(all_x, all_y)[0, 1]
    ax.text(0.04, 0.96, f"Pearson r = {r:.2f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color=CHARCOAL)

    ax.axhline(0, color=GREY, lw=0.7, zorder=0)
    ax.set_xlabel("clustering  (transitivity)")
    ax.set_ylabel(r"mean edge curvature  $\overline{\kappa}$")
    ax.set_title("Triangle-rich wiring makes edges positively curved", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="lower right", ncol=1,
              handletextpad=0.3, labelspacing=0.3)
    fig.tight_layout()
    _save(fig, out_dir, "orc_scatter")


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

    print("computing ORC for reference networks ...")
    results = {}
    for name, path in NETWORK_FILES.items():
        summ, _ = compute_orc(load_one(path))
        results[name] = summ
    order = sorted(results, key=lambda n: results[n]["transitivity"])  # low -> high C

    # empirical clouds: (transitivity, mean ORC) per subject
    clouds = {}
    for ds, path in EMPIRICAL_FILES.items():
        stack = load_stack(path)
        print(f"computing ORC for {ds}: {len(stack)} networks ...")
        pts, skipped = [], 0
        for A in stack:
            try:
                s, _ = compute_orc(A)
            except Exception:
                skipped += 1   # rare backend indexing quirk on a single subject
                continue
            pts.append((s["transitivity"], s["mean"]))
        clouds[ds] = pts
        if skipped:
            print(f"  skipped {skipped} subject(s) with backend errors")

    figure_intuition(out_dir)
    figure_distributions(results, order, out_dir)
    figure_scatter(results, order, clouds, out_dir)

    print("\nReference networks (ordered by clustering):")
    print(f"{'network':<18}{'C':>7}{'meanORC':>9}{'minORC':>9}"
          f"{'skew':>7}{'fneg':>7}")
    for n in order:
        r = results[n]
        print(f"{n:<18}{r['transitivity']:>7.2f}{r['mean']:>9.3f}"
              f"{r['omin']:>9.3f}{r['skew']:>7.2f}{r['frac_neg']:>7.2f}")


if __name__ == "__main__":
    main()
