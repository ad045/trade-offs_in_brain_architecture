"""
Main-text trade-off figure (3 panels), rebuilt with an honest Panel B.

Panel A : Modularity vs Global efficiency        (integration <-> segregation front)
Panel B : Economy (1 - f_LR) vs Global efficiency (cost <-> integration front)   [NEW]
Panel C : Ternary  Economy / Global efficiency / Memory capacity (rank-normalised)

The previous Panel B (memory capacity vs targeted-attack robustness) was removed:
its sign FLIPS between the GNM cloud (r=+0.78) and empirical connectomes (r=-0.57),
so it is not a single Pareto front. That model-vs-biology decoupling now lives in
the appendix. Panel B is replaced by the canonical cost-efficiency trade-off
(Bullmore & Sporns 2012), which is a clean negative front in BOTH GNM (-0.53) and
empirical (-0.57) data.

Run:
    /opt/miniconda3/envs/ma_thesis/bin/python fixed_trade_off_main_figure.py
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
from pathlib import Path
from vizman import viz

from config import COLOR_SCHEME, LABEL_MAP, PROPERTY_NAMES
from utils import get_combined_colors, get_combined_colors_square_colors

# ── Config ────────────────────────────────────────────────────────────────────
GNM_ALPHA = 0.12
from config import DATA_PATH, ETA_GAMMA_PKL, THESIS_FIG_DIR as _FIG_ROOT  # canonical manuscript paths
THESIS_FIG_DIR = _FIG_ROOT / "main"

with open(DATA_PATH, "rb") as f:
    D = pickle.load(f)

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

for ds in D:
    D[ds]["economic_efficiency_lr"] = 1 - D[ds]["proportion_long_range_connections_0.3956"]

PROPERTY_NAMES["economic_efficiency_lr"] = "Economic Efficiency (1 - $f_\\mathrm{LR}$)"

df_gnm = D["hcp_schaefer_100_dataset_gnm"]
if "eta" not in df_gnm.columns or "gamma" not in df_gnm.columns:
    with open(ETA_GAMMA_PKL, "rb") as f:
        _eg = pickle.load(f)
    df_gnm["eta"] = _eg["eta"].values
    df_gnm["gamma"] = _eg["gamma"].values

combined_colors = get_combined_colors_square_colors(df_gnm) # get_combined_colors(df_gnm)


# ── Square scatter panel ──────────────────────────────────────────────────────
def scatter_panel(ax, x_col, y_col):
    coords = {}
    for dataset in datasets_to_plot:
        df = D[dataset]
        if x_col not in df.columns or y_col not in df.columns:
            continue
        xy = df[[x_col, y_col]].dropna()
        coords[dataset] = (xy[x_col].values, xy[y_col].values)
        is_gnm = dataset == "hcp_schaefer_100_dataset_gnm"
        is_kay = "kaysons" in dataset
        is_ref = dataset in ("ring_lattice_networks", "erdos_renyi_networks")
        ax.scatter(
            df[x_col], df[y_col],
            color=combined_colors if is_gnm else COLOR_SCHEME[dataset],
            edgecolor="none" if is_gnm else "black",
            linewidth=0.4 if is_ref else 0.25 if not is_gnm else 0,
            s=14 if is_ref else 11 if is_kay else 5,
            marker="D" if is_ref else "o",
            alpha=GNM_ALPHA if is_gnm else 0.6 if is_ref else 1.0 if is_kay else 0.45,
            zorder=5 if is_ref else 4 if is_kay else 1 if is_gnm else 3,
            rasterized=is_gnm,
        )
    ax.set_xlabel(PROPERTY_NAMES.get(x_col, x_col), fontsize=7)
    ax.set_ylabel(PROPERTY_NAMES.get(y_col, y_col), fontsize=7)
    ax.tick_params(labelsize=6)
    sns.despine(ax=ax)
    return coords


# ── Ternary panel ─────────────────────────────────────────────────────────────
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
    lo = 0.09
    ax.text(_TRI[0][0], _TRI[0][1] - lo * 1.6, left_label, ha="center", va="top", fontsize=7)
    ax.text(_TRI[1][0], _TRI[1][1] - lo * 1.6, right_label, ha="center", va="top", fontsize=7)
    ax.text(_TRI[2][0], _TRI[2][1] + lo * 0.6, top_label, ha="center", va="bottom", fontsize=7)
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.22, _TRI[2][1] + 0.18)
    ax.set_aspect("equal")
    ax.axis("off")


def _rank_scalers(cols):
    pooled = pd.concat([D[ds][cols].dropna() for ds in datasets_to_plot], ignore_index=True)
    sorted_ref = {c: np.sort(pooled[c].values) for c in cols}

    def scale(m):
        out = np.empty_like(m, dtype=float)
        for j, c in enumerate(cols):
            ref = sorted_ref[c]
            out[:, j] = np.searchsorted(ref, m[:, j], side="right") / len(ref)
        return out
    return scale


def ternary_panel(ax, left, right, top):
    cols = [left, right, top]
    _draw_frame(ax, "Economic\nEfficiency", "Global\nEfficiency", "Memory\nCapacity")
    scale = _rank_scalers(cols)
    coords = {}
    for dataset in datasets_to_plot:
        df = D[dataset]
        if not all(c in df.columns for c in cols):
            continue
        raw = df[cols].dropna()
        if len(raw) == 0:
            continue
        stack = scale(raw.values.astype(float))
        rs = stack.sum(1, keepdims=True)
        rs[rs < 1e-12] = 1.0
        stack = stack / rs
        x, y = _bary_to_cart(stack[:, 0], stack[:, 1], stack[:, 2])
        coords[dataset] = (x, y)
        is_gnm = dataset == "hcp_schaefer_100_dataset_gnm"
        is_kay = "kaysons" in dataset
        is_ref = dataset in ("ring_lattice_networks", "erdos_renyi_networks")
        ax.scatter(
            x, y,
            color=combined_colors if is_gnm else COLOR_SCHEME[dataset],
            edgecolor="none" if is_gnm else "black",
            linewidth=0.4 if is_ref else 0.2 if not is_gnm else 0,
            s=14 if is_ref else 11 if is_kay else 5,
            marker="D" if is_ref else "o",
            alpha=GNM_ALPHA if is_gnm else 0.7 if is_ref else 1.0,
            zorder=5 if is_ref else 4 if is_kay else 1 if is_gnm else 3,
            rasterized=is_gnm,
        )
    return coords


# ── Position reporting ─────────────────────────────────────────────────────────
# Datasets whose every datapoint is printed individually. erdos_renyi is excluded
# (100 points — reported via its medoid only, in the gravitation-point section).
SPECIAL_NETWORKS = (
    "ring_lattice_networks",
    "kaysons_generated_networks_diffusion",
    "kaysons_generated_networks_propagation",
    "kaysons_generated_networks_routing",
)


def _medoid(x, y):
    """Return the (x, y) of the actual datapoint minimizing the summed Euclidean
    distance to all other points — the cloud's 'gravitation point' as a real
    member of the dataset (unlike the centroid, which can fall in empty space)."""
    pts = np.column_stack([x, y])
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).sum(1)
    return pts[d.argmin()], int(d.argmin())


def _report(panel, coords):
    """Print per-point positions of the special networks and the 'gravitation
    point' (medoid — the datapoint closest to all others; centroid shown too)
    of every multi-datapoint dataset.

    `coords` maps dataset -> (x, y) arrays already in the panel's plotted units
    (data units for scatter panels, ternary cartesian units for panel C).
    """
    print(f"\n=== Panel {panel} ===")
    print("  Special networks (precise positions):")
    for ds in SPECIAL_NETWORKS:
        if ds not in coords:
            continue
        x, y = coords[ds]
        for i, (xi, yi) in enumerate(zip(x, y)):
            print(f"    {ds}[{i}]: x={xi:.6f}  y={yi:.6f}")
    print("  Gravitation points (medoid of multi-datapoint datasets):")
    for ds, (x, y) in coords.items():
        if len(x) < 2:
            continue
        (mx, my), mi = _medoid(x, y)
        print(f"    {ds}: medoid[{mi}] x={mx:.6f} y={my:.6f}  "
              f"| centroid x̄={np.mean(x):.6f} ȳ={np.mean(y):.6f}  (n={len(x)})")


# ── Legend ────────────────────────────────────────────────────────────────────
def build_legend(fig):
    def h(label, color, marker="o"):
        return mlines.Line2D([], [], color=color, marker=marker, linestyle="none",
                             markersize=6, markeredgecolor="black", markeredgewidth=0.4, label=label)
    handles = [
        h("MaMI", COLOR_SCHEME["suarez_MaMI_dataset"]),
        h("Developing", COLOR_SCHEME["lexis_data_developing"]),
        h("Routing", COLOR_SCHEME["kaysons_generated_networks_routing"]),
        h("Propagation", COLOR_SCHEME["kaysons_generated_networks_propagation"]),
        h("Diffusion", COLOR_SCHEME["kaysons_generated_networks_diffusion"]),
        h("Ring Lattice", COLOR_SCHEME["ring_lattice_networks"], marker="D"),
        h("Erdős-Rényi", COLOR_SCHEME["erdos_renyi_networks"], marker="D"),
        h("GNM", "#2C7D8F"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=8, fontsize=6.5,
               frameon=False, handletextpad=0.2, columnspacing=1.0,
               bbox_to_anchor=(0.5, -0.12))


# ── Assemble ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    fig, axes = plt.subplot_mosaic("ABC", figsize=viz.cm_to_inch((18, 6.5)),
                                   layout="constrained")
    coords_A = scatter_panel(axes["A"], "modularity", "global_efficiency")
    coords_B = scatter_panel(axes["B"], "economic_efficiency_lr", "global_efficiency")
    # coords_C = ternary_panel(axes["C"], "economic_efficiency_lr", "global_efficiency", "ipc_ipc_deg1_mean")
    _report("A (modularity vs global_efficiency)", coords_A)
    _report("B (economic_efficiency_lr vs global_efficiency)", coords_B)
    # _report("C (ternary cartesian coords)", coords_C)
    for k, lab in zip("ABC", "ABC"):
        axes[k].set_title(lab, loc="left", fontweight="bold", fontsize=10)
    build_legend(fig)

    THESIS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = THESIS_FIG_DIR / "trade_off_results_tiny_v2.pdf"
    out_png = THESIS_FIG_DIR / "trade_off_results_tiny_v2.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(out_png, bbox_inches="tight", dpi=140)
    print("saved:", out_pdf)
    print("saved:", out_png)



# """
# Main-text trade-off figure (3 panels), rebuilt with an honest Panel B.

# Panel A : Modularity vs Global efficiency        (integration <-> segregation front)
# Panel B : Economy (1 - f_LR) vs Global efficiency (cost <-> integration front)   [NEW]
# Panel C : Ternary  Economy / Global efficiency / Memory capacity (rank-normalised)

# The previous Panel B (memory capacity vs targeted-attack robustness) was removed:
# its sign FLIPS between the GNM cloud (r=+0.78) and empirical connectomes (r=-0.57),
# so it is not a single Pareto front. That model-vs-biology decoupling now lives in
# the appendix. Panel B is replaced by the canonical cost-efficiency trade-off
# (Bullmore & Sporns 2012), which is a clean negative front in BOTH GNM (-0.53) and
# empirical (-0.57) data.

# Run:
#     /opt/miniconda3/envs/ma_thesis/bin/python fixed_trade_off_main_figure.py
# """

# import pickle
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import matplotlib.lines as mlines
# import seaborn as sns
# from pathlib import Path
# from vizman import viz

# from config import COLOR_SCHEME, LABEL_MAP, PROPERTY_NAMES
# from utils import get_combined_colors, get_combined_colors_square_colors

# # ── Config ────────────────────────────────────────────────────────────────────
# GNM_ALPHA = 0.12
# THESIS_FIG_DIR = Path("/Users/adrian/Desktop/MA Thesis_/figures/main")

# base_path = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/output_thesis")
# with open(base_path / "00_trade_off_analysis_fixed_ipc/all_datasets_precise_categories.pkl", "rb") as f:
#     D = pickle.load(f)

# datasets_to_plot = [
#     "hcp_schaefer_100_dataset_gnm",
#     "suarez_MaMI_dataset",
#     "lexis_data_developing",
#     "kaysons_generated_networks_diffusion",
#     "kaysons_generated_networks_propagation",
#     "kaysons_generated_networks_routing",
#     "ring_lattice_networks",
#     "erdos_renyi_networks",
# ]

# for ds in D:
#     D[ds]["economic_efficiency_lr"] = 1 - D[ds]["proportion_long_range_connections_0.3956"]

# PROPERTY_NAMES["economic_efficiency_lr"] = "Economic Efficiency (1 - $f_\\mathrm{LR}$)"

# # ── Empirical HCP connectomes (the REAL data, NOT the GNM sweep) ────────────────
# # These 100 "true connectomes" live OUTSIDE the trade-off pickle (which only holds
# # the 25k-point GNM sweep keyed "hcp_schaefer_100_dataset_gnm"). They are the actual
# # HCP networks the GNM was fit to. NOTE: the true-connectome metric tables carry
# # modularity + global_efficiency but NOT the long-range fraction or IPC, so only
# # Panel A's axes exist here — B/C get no empirical-HCP medoid.
# HCP_EMP_CSV = (base_path.parent / "output" / "gnm" / "hcp_schaefer_100_dataset"
#                / "11_mst_2500_animal_0" / "metrics_2_all_true_connectomes.csv")
# df_hcp_emp = pd.read_csv(HCP_EMP_CSV) if HCP_EMP_CSV.exists() else None
# if df_hcp_emp is not None and "proportion_long_range_connections_0.3956" in df_hcp_emp.columns:
#     df_hcp_emp["economic_efficiency_lr"] = 1 - df_hcp_emp["proportion_long_range_connections_0.3956"]


# def _hcp_emp_xy(x_col, y_col):
#     """Empirical-HCP (x, y) arrays for a scatter panel, or None if either axis is
#     absent from the true-connectome table (e.g. LR fraction / IPC)."""
#     if df_hcp_emp is None or x_col not in df_hcp_emp.columns or y_col not in df_hcp_emp.columns:
#         return None
#     xy = df_hcp_emp[[x_col, y_col]].dropna()
#     return (xy[x_col].values, xy[y_col].values) if len(xy) else None


# df_gnm = D["hcp_schaefer_100_dataset_gnm"]
# if "eta" not in df_gnm.columns or "gamma" not in df_gnm.columns:
#     with open(base_path / "00_trade_off_analysis/hcp_schaefer_100_dataset_gnm_eta_and_gamma.pkl", "rb") as f:
#         _eg = pickle.load(f)
#     df_gnm["eta"] = _eg["eta"].values
#     df_gnm["gamma"] = _eg["gamma"].values

# combined_colors = get_combined_colors_square_colors(df_gnm) # get_combined_colors(df_gnm)


# # ── Square scatter panel ──────────────────────────────────────────────────────
# def scatter_panel(ax, x_col, y_col):
#     coords = {}
#     for dataset in datasets_to_plot:
#         df = D[dataset]
#         if x_col not in df.columns or y_col not in df.columns:
#             continue
#         xy = df[[x_col, y_col]].dropna()
#         coords[dataset] = (xy[x_col].values, xy[y_col].values)
#         is_gnm = dataset == "hcp_schaefer_100_dataset_gnm"
#         is_kay = "kaysons" in dataset
#         is_ref = dataset in ("ring_lattice_networks", "erdos_renyi_networks")
#         ax.scatter(
#             df[x_col], df[y_col],
#             color=combined_colors if is_gnm else COLOR_SCHEME[dataset],
#             edgecolor="none" if is_gnm else "black",
#             linewidth=0.4 if is_ref else 0.25 if not is_gnm else 0,
#             s=14 if is_ref else 11 if is_kay else 5,
#             marker="D" if is_ref else "o",
#             alpha=GNM_ALPHA if is_gnm else 0.6 if is_ref else 1.0 if is_kay else 0.45,
#             zorder=5 if is_ref else 4 if is_kay else 1 if is_gnm else 3,
#             rasterized=is_gnm,
#         )
#     ax.set_xlabel(PROPERTY_NAMES.get(x_col, x_col), fontsize=7)
#     ax.set_ylabel(PROPERTY_NAMES.get(y_col, y_col), fontsize=7)
#     ax.tick_params(labelsize=6)
#     sns.despine(ax=ax)
#     return coords


# # ── Ternary panel ─────────────────────────────────────────────────────────────
# _TRI = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # left, right, top


# def _bary_to_cart(a, b, c):
#     xy = np.column_stack([a, b, c]) @ _TRI
#     return xy[:, 0], xy[:, 1]


# def _draw_frame(ax, left_label, right_label, top_label):
#     tri = np.vstack([_TRI, _TRI[0]])
#     ax.plot(tri[:, 0], tri[:, 1], color="black", lw=0.8, zorder=5)
#     for f in [0.2, 0.4, 0.6, 0.8]:
#         for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
#             p0, p1 = (1 - f) * _TRI[i] + f * _TRI[j], (1 - f) * _TRI[i] + f * _TRI[k]
#             ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#d0d0d0", lw=0.4, zorder=1)
#     lo = 0.09
#     ax.text(_TRI[0][0], _TRI[0][1] - lo * 1.6, left_label, ha="center", va="top", fontsize=7)
#     ax.text(_TRI[1][0], _TRI[1][1] - lo * 1.6, right_label, ha="center", va="top", fontsize=7)
#     ax.text(_TRI[2][0], _TRI[2][1] + lo * 0.6, top_label, ha="center", va="bottom", fontsize=7)
#     ax.set_xlim(-0.15, 1.15)
#     ax.set_ylim(-0.22, _TRI[2][1] + 0.18)
#     ax.set_aspect("equal")
#     ax.axis("off")


# def _rank_scalers(cols):
#     pooled = pd.concat([D[ds][cols].dropna() for ds in datasets_to_plot], ignore_index=True)
#     sorted_ref = {c: np.sort(pooled[c].values) for c in cols}

#     def scale(m):
#         out = np.empty_like(m, dtype=float)
#         for j, c in enumerate(cols):
#             ref = sorted_ref[c]
#             out[:, j] = np.searchsorted(ref, m[:, j], side="right") / len(ref)
#         return out
#     return scale


# def ternary_panel(ax, left, right, top):
#     cols = [left, right, top]
#     _draw_frame(ax, "Economic\nEfficiency", "Global\nEfficiency", "Memory\nCapacity")
#     scale = _rank_scalers(cols)
#     coords = {}
#     for dataset in datasets_to_plot:
#         df = D[dataset]
#         if not all(c in df.columns for c in cols):
#             continue
#         raw = df[cols].dropna()
#         if len(raw) == 0:
#             continue
#         stack = scale(raw.values.astype(float))
#         rs = stack.sum(1, keepdims=True)
#         rs[rs < 1e-12] = 1.0
#         stack = stack / rs
#         x, y = _bary_to_cart(stack[:, 0], stack[:, 1], stack[:, 2])
#         coords[dataset] = (x, y)
#         is_gnm = dataset == "hcp_schaefer_100_dataset_gnm"
#         is_kay = "kaysons" in dataset
#         is_ref = dataset in ("ring_lattice_networks", "erdos_renyi_networks")
#         ax.scatter(
#             x, y,
#             color=combined_colors if is_gnm else COLOR_SCHEME[dataset],
#             edgecolor="none" if is_gnm else "black",
#             linewidth=0.4 if is_ref else 0.2 if not is_gnm else 0,
#             s=14 if is_ref else 11 if is_kay else 5,
#             marker="D" if is_ref else "o",
#             alpha=GNM_ALPHA if is_gnm else 0.7 if is_ref else 1.0,
#             zorder=5 if is_ref else 4 if is_kay else 1 if is_gnm else 3,
#             rasterized=is_gnm,
#         )
#     return coords


# # ── Position reporting ─────────────────────────────────────────────────────────
# # Datasets whose every datapoint is printed individually. erdos_renyi is excluded
# # (100 points — reported via its medoid only, in the gravitation-point section).
# SPECIAL_NETWORKS = (
#     "ring_lattice_networks",
#     "kaysons_generated_networks_diffusion",
#     "kaysons_generated_networks_propagation",
#     "kaysons_generated_networks_routing",
# )


# def _medoid(x, y):
#     """Return the (x, y) of the actual datapoint minimizing the summed Euclidean
#     distance to all other points — the cloud's 'gravitation point' as a real
#     member of the dataset (unlike the centroid, which can fall in empty space)."""
#     pts = np.column_stack([x, y])
#     d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).sum(1)
#     return pts[d.argmin()], int(d.argmin())


# def _report(panel, coords, hcp_emp_xy=None):
#     """Print per-point positions of the special networks and the 'gravitation
#     point' (medoid — the datapoint closest to all others; centroid shown too)
#     of every multi-datapoint dataset.

#     `coords` maps dataset -> (x, y) arrays already in the panel's plotted units
#     (data units for scatter panels, ternary cartesian units for panel C).

#     The GNM sweep ("hcp_schaefer_100_dataset_gnm") is intentionally skipped: its
#     25k points make the O(N^2) medoid infeasible and it is not wanted here.
#     `hcp_emp_xy`, if given, is the (x, y) of the EMPIRICAL HCP true connectomes
#     (the real data, not the GNM sweep) in this panel's units — its medoid is
#     printed separately.
#     """
#     print(f"\n=== Panel {panel} ===")
#     print("  Special networks (precise positions):")
#     for ds in SPECIAL_NETWORKS:
#         if ds not in coords:
#             continue
#         x, y = coords[ds]
#         for i, (xi, yi) in enumerate(zip(x, y)):
#             print(f"    {ds}[{i}]: x={xi:.6f}  y={yi:.6f}")
#     print("  Gravitation points (medoid of multi-datapoint datasets):")
#     for ds, (x, y) in coords.items():
#         if ds == "hcp_schaefer_100_dataset_gnm":
#             continue  # GNM sweep: 25k pts, medoid skipped (and not wanted)
#         if len(x) < 2:
#             continue
#         (mx, my), mi = _medoid(x, y)
#         print(f"    {ds}: medoid[{mi}] x={mx:.6f} y={my:.6f}  "
#               f"| centroid x̄={np.mean(x):.6f} ȳ={np.mean(y):.6f}  (n={len(x)})")
#     print("  Empirical HCP medoid (true connectomes — the real data, NOT the GNM):")
#     if hcp_emp_xy is not None:
#         hx, hy = hcp_emp_xy
#         (mx, my), mi = _medoid(hx, hy)
#         print(f"    hcp_schaefer_100_dataset: medoid[{mi}] x={mx:.6f} y={my:.6f}  "
#               f"| centroid x̄={np.mean(hx):.6f} ȳ={np.mean(hy):.6f}  (n={len(hx)})")
#     else:
#         print("    unavailable (this panel's axis is absent for the true connectomes)")


# # ── Legend ────────────────────────────────────────────────────────────────────
# def build_legend(fig):
#     def h(label, color, marker="o"):
#         return mlines.Line2D([], [], color=color, marker=marker, linestyle="none",
#                              markersize=6, markeredgecolor="black", markeredgewidth=0.4, label=label)
#     handles = [
#         h("MaMI", COLOR_SCHEME["suarez_MaMI_dataset"]),
#         h("Developing", COLOR_SCHEME["lexis_data_developing"]),
#         h("Routing", COLOR_SCHEME["kaysons_generated_networks_routing"]),
#         h("Propagation", COLOR_SCHEME["kaysons_generated_networks_propagation"]),
#         h("Diffusion", COLOR_SCHEME["kaysons_generated_networks_diffusion"]),
#         h("Ring Lattice", COLOR_SCHEME["ring_lattice_networks"], marker="D"),
#         h("Erdős-Rényi", COLOR_SCHEME["erdos_renyi_networks"], marker="D"),
#         h("GNM", "#2C7D8F"),
#     ]
#     fig.legend(handles=handles, loc="lower center", ncol=8, fontsize=6.5,
#                frameon=False, handletextpad=0.2, columnspacing=1.0,
#                bbox_to_anchor=(0.5, -0.12))


# # ── Assemble ──────────────────────────────────────────────────────────────────
# if __name__ == "__main__":
#     fig, axes = plt.subplot_mosaic("ABC", figsize=viz.cm_to_inch((18, 6.5)),
#                                    layout="constrained")
#     coords_A = scatter_panel(axes["A"], "modularity", "global_efficiency")
#     coords_B = scatter_panel(axes["B"], "economic_efficiency_lr", "global_efficiency")
#     coords_C = ternary_panel(axes["C"], "economic_efficiency_lr", "global_efficiency", "ipc_ipc_deg1_mean")
#     _report("A (modularity vs global_efficiency)", coords_A,
#             hcp_emp_xy=_hcp_emp_xy("modularity", "global_efficiency"))
#     _report("B (economic_efficiency_lr vs global_efficiency)", coords_B,
#             hcp_emp_xy=_hcp_emp_xy("economic_efficiency_lr", "global_efficiency"))
#     # Panel C is ternary on (economy, efficiency, IPC); empirical HCP lacks IPC, so
#     # its medoid cannot be placed in the ternary units -> None.
#     _report("C (ternary cartesian coords)", coords_C, hcp_emp_xy=None)
#     for k, lab in zip("ABC", "ABC"):
#         axes[k].set_title(lab, loc="left", fontweight="bold", fontsize=10)
#     build_legend(fig)

#     THESIS_FIG_DIR.mkdir(parents=True, exist_ok=True)
#     out_pdf = THESIS_FIG_DIR / "trade_off_results_tiny_v2.pdf"
#     out_png = THESIS_FIG_DIR / "trade_off_results_tiny_v2.png"
#     fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
#     fig.savefig(out_png, bbox_inches="tight", dpi=140)
#     print("saved:", out_pdf)
#     print("saved:", out_png)
