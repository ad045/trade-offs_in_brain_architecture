
# FINAL version (used potentially for thesis)

"""
Ternary (triangle) trade-off plots — fixed.

WHY THE OLD TRIANGLE ONLY TOUCHED ONE EDGE
-------------------------------------------
A point lands on the triangle edge *opposite* a vertex only when that vertex's
barycentric coordinate is ~0, i.e. when one of the three metrics sits at its
global MINIMUM while the other two do not. With min-max + closure normalization,
each *column* spans [0, 1], but that does NOT mean each *network* can reach a
vertex: reaching a vertex needs one metric to dominate while the other two
collapse to their minima simultaneously. Correlated brain metrics almost never
do that, so the cloud piles up near the centroid and only the edge belonging to
the one metric that *can* dominate (economy / 1-f_LR, via sparse lattice-like
nets) gets populated. (Diagnostic on the real data: 130 GNM points reach the
economy edge, but only 1 and 4 reach the other two — it is real structure, not
hidden translucency.)

THE FIX
-------
Two switches:
  NORM_MODE = "minmax"  -> faithful absolute scaling (old behaviour, kept honest)
  NORM_MODE = "rank"    -> per-axis empirical-CDF (quantile) normalization on the
                           pooled sample. Each axis becomes uniform on [0,1], so
                           the cloud spreads across the simplex and reaches the
                           left/right vertices and all three edges. Axes that
                           genuinely never dominate (e.g. IPC) still won't reach
                           their vertex — that is real signal worth keeping.
Plus rendering fixes so sparse edge points are actually visible (higher GNM
alpha, optional 2D density, reference markers drawn last).
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from vizman import viz

from config import COLOR_SCHEME, LABEL_MAP, PROPERTY_NAMES


# CHANGE THIS! ──────────────────────────────────────────────────────────────────
PAPER_COLORS = True # False # True # Blue color scheme 
# ───────────────────────────────────────────────────────────────────────────────
if PAPER_COLORS: 
    from utils import get_combined_colors
else: 
    from utils import get_combined_colors_square_colors as get_combined_colors


# ── Config ────────────────────────────────────────────────────────────────────
NORM_MODE = "rank" # minmax" # rank"        # "rank" (spreads to edges) or "minmax" (faithful, old)
GNM_ALPHA = 0.5 # 0.06          # density of the 25k cloud
SHOW_DENSITY = False      # if True, draw GNM as a 2D histogram instead of scatter


# print("USES OLD DATA - for MC_0_1")
# base_path = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/output")
# with open(base_path / "00_trade_off_analysis/all_datasets_precise_categories.pkl", "rb") as f:
#     dict_with_all_datasets = pickle.load(f)

print("USES NEW DATA - for IPC...")
from config import DATA_PATH, ETA_GAMMA_PKL  # canonical manuscript paths
base_path = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/output_thesis")  # figure-output root only
with open(DATA_PATH, "rb") as f:
    dict_with_all_datasets = pickle.load(f)
print(DATA_PATH)

output_folder = base_path / ("trade_off_analysis/03_trade_offs_triangle_colors_" + ("rainbow" if not PAPER_COLORS else "blue"))
output_folder.mkdir(parents=True, exist_ok=True)

datasets_to_plot = [
    "hcp_schaefer_100_dataset_gnm",
    "suarez_MaMI_dataset",
    "lexis_data_developing",
    "kaysons_generated_networks_diffusion",
    "kaysons_generated_networks_propagation",
    "kaysons_generated_networks_routing",
    "ring_lattice_networks",
    "erdos_renyi_networks",
]

# ── Derived efficiency columns ────────────────────────────────────────────────
for ds in dict_with_all_datasets:
    df = dict_with_all_datasets[ds]
    df["economic_efficiency_lr"] = 1 - df["proportion_long_range_connections_0.3956"]
    mx, mn = df["wiring_cost"].max(), df["wiring_cost"].min()
    df["economic_efficiency_wc"] = 1 - (df["wiring_cost"] - mn) / (mx - mn)

PROPERTY_NAMES["economic_efficiency_lr"] = "Economic efficiency\n(1 - f_LR)"
PROPERTY_NAMES["economic_efficiency_wc"] = "Economic efficiency\n(flipped wiring cost)"

df_gnm = dict_with_all_datasets["hcp_schaefer_100_dataset_gnm"]

# This pkl dropped eta/gamma from the GNM entry; restore from the dedicated file
# (row-aligned, both 25000 rows) so the eta/gamma colouring works.
if "eta" not in df_gnm.columns or "gamma" not in df_gnm.columns:
    with open(ETA_GAMMA_PKL, "rb") as f:
        _eg = pickle.load(f)
    df_gnm["eta"] = _eg["eta"].values
    df_gnm["gamma"] = _eg["gamma"].values

combined_colors = get_combined_colors(df_gnm)

# ── Ternary geometry ──────────────────────────────────────────────────────────
_TRI = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # left, right, top


def _bary_to_cart(a, b, c):
    xy = np.column_stack([a, b, c]) @ _TRI
    return xy[:, 0], xy[:, 1]


def _draw_frame(ax, left_label, right_label, top_label):
    tri = np.vstack([_TRI, _TRI[0]])
    ax.plot(tri[:, 0], tri[:, 1], color="black", lw=0.8, zorder=5)
    for f in [0.2, 0.4, 0.6, 0.8]:
        for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
            p0, p1 = (1 - f) * _TRI[i] + f * _TRI[j], (1 - f) * _TRI[i] + f * _TRI[k]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#d0d0d0", lw=0.4, zorder=1)
    fs, off = 5, 0.04
    for f in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        px = (1 - f) * _TRI[0] + f * _TRI[1]
        ax.text(px[0], px[1] - off, f"{1-f:.0%}", ha="center", va="top", fontsize=fs, color="#888")
        pl = (1 - f) * _TRI[0] + f * _TRI[2]
        ax.text(pl[0] - off * 0.8, pl[1], f"{f:.0%}", ha="right", va="center", fontsize=fs, color="#888", rotation=60)
        pr = (1 - f) * _TRI[1] + f * _TRI[2]
        ax.text(pr[0] + off * 0.8, pr[1], f"{1-f:.0%}", ha="left", va="center", fontsize=fs, color="#888", rotation=-60)
    lo = 0.09
    ax.text(_TRI[0][0], _TRI[0][1] - lo * 1.8, left_label, ha="center", va="top", fontsize=6.5)
    ax.text(_TRI[1][0], _TRI[1][1] - lo * 1.8, right_label, ha="center", va="top", fontsize=6.5)
    ax.text(_TRI[2][0], _TRI[2][1] + lo * 0.8, top_label, ha="center", va="bottom", fontsize=6.5)
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.22, _TRI[2][1] + 0.18)
    ax.set_aspect("equal")
    ax.axis("off")


# ── Normalizers ───────────────────────────────────────────────────────────────
def _minmax_scalers(cols):
    """GNM min/max per column -> functions mapping raw value to [0,1]."""
    sub = df_gnm[cols].dropna()
    lo = sub.min().values
    hi = sub.max().values
    rng = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return lambda v: np.clip((v - lo) / rng, 0.0, 1.0)


def _rank_scalers(cols):
    """Empirical-CDF over the pooled plotted sample -> uniform [0,1] per column."""
    pooled = pd.concat([dict_with_all_datasets[ds][cols].dropna()
                        for ds in datasets_to_plot], ignore_index=True)
    sorted_ref = {c: np.sort(pooled[c].values) for c in cols}

    def scale(v_matrix):
        out = np.empty_like(v_matrix, dtype=float)
        for j, c in enumerate(cols):
            ref = sorted_ref[c]
            out[:, j] = np.searchsorted(ref, v_matrix[:, j], side="right") / len(ref)
        return out
    return scale


def triangle(left, right, top, norm_mode=NORM_MODE, fname=None):
    cols = [left, right, top]
    fig, ax = plt.subplot_mosaic("A", figsize=viz.cm_to_inch((9, 9)), layout="constrained")
    ax = ax["A"]
    _draw_frame(ax, PROPERTY_NAMES.get(left, left),
                PROPERTY_NAMES.get(right, right), PROPERTY_NAMES.get(top, top))

    if norm_mode == "rank":
        scale_matrix = _rank_scalers(cols)
    else:
        f = _minmax_scalers(cols)
        scale_matrix = lambda m: f(m)

    for dataset in datasets_to_plot:
        df = dict_with_all_datasets[dataset]
        if not all(c in df.columns for c in cols):
            continue
        raw = df[cols].dropna()
        if len(raw) == 0:
            continue

        stack = scale_matrix(raw.values.astype(float))
        rs = stack.sum(1, keepdims=True)
        rs[rs < 1e-12] = 1.0
        stack = stack / rs
        x, y = _bary_to_cart(stack[:, 0], stack[:, 1], stack[:, 2])

        is_gnm = dataset == "hcp_schaefer_100_dataset_gnm"
        is_kay = "kaysons" in dataset
        is_ref = dataset in ("ring_lattice_networks", "erdos_renyi_networks")

        if is_gnm and SHOW_DENSITY:
            ax.hexbin(x, y, gridsize=60, cmap="Blues", mincnt=1, zorder=1, linewidths=0)
            continue

        ax.scatter(
            x, y,
            color=combined_colors if is_gnm else COLOR_SCHEME[dataset],
            edgecolor="none" if is_gnm else "black",
            linewidth=0.4 if is_ref else 0.2 if not is_gnm else 0,
            s=12 if is_ref else 10 if is_kay else 5,
            marker="D" if is_ref else "o",
            alpha=GNM_ALPHA if is_gnm else 0.7 if is_ref else 1.0,
            label=LABEL_MAP[dataset],
            zorder=5 if is_ref else 4 if is_kay else 1 if is_gnm else 3,
            rasterized=is_gnm,
        )

    if fname is None:
        fname = f"ternary_{norm_mode}_{left}_{right}_{top}.pdf"
    fig.savefig(output_folder / fname, bbox_inches="tight", dpi=300)
    print(output_folder / fname)
    plt.close(fig)


if __name__ == "__main__":

    # run with new data
    # The IPC example, both ways, so you can compare side by side:
    triangle("economic_efficiency_lr", "global_efficiency", "ipc_ipc_deg1_mean", norm_mode="minmax")
    triangle("economic_efficiency_lr", "global_efficiency", "ipc_ipc_deg1_mean", norm_mode="rank")

    # run with new data
    # This are a few others 
    triangle("global_efficiency", "diffusion_efficiency", "propagation_efficiency", norm_mode="rank")
    triangle("proportion_long_range_connections_0.3956", "ipc_ipc_deg1_mean", "targeted_attack_robustness_rob_targeted_auc", norm_mode="rank")
    triangle("economic_efficiency_lr", "ipc_ipc_deg1_mean", "targeted_attack_robustness_rob_targeted_auc", norm_mode="rank")
    triangle("proportion_long_range_connections_0.3956", "ipc_ipc_deg1_mean", "targeted_attack_robustness_rob_targeted_auc", norm_mode="minmax")


    # run with old data 
    # This is the plot that is currently in the thesis.
    # triangle("economic_efficiency_lr", "global_efficiency", "mc_input_scaling_0_1_mc_mean", norm_mode="rank")
