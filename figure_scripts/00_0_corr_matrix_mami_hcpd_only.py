"""
Clustered correlation matrix of the 29 properties - EMPIRICAL ONLY.

Same figure as the "Clustered Correlation Matrix" cell of the Figure 1 PCA
notebook, but the Pearson correlations are computed over ONLY the two empirical
datasets:
    - suarez_MaMI_dataset   (MaMI,  n=224)
    - lexis_data_developing (HCP-D, n=629)
instead of all pooled datasets (GNM grid, reference networks, etc.).

Faithful to the reference cell:
    - selected columns are sign-inverted (COLS_TO_INVERT) so all properties point
      the "same" way; inverted rows get a "- " label prefix and a bold tick label
    - within-category ordering uses hierarchical clustering on 1 - |r|
    - category brackets + coloured labels are drawn on the left axis
    - RdBu_r heatmap (auto-scaled), colorbar ticks at [-0.5, 0, 0.5]

Run:  conda activate ma_thesis && python 00_corr_matrix_mami_hcpd_only.py
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

from scheme_option_c import CATEGORY_COLOURS, CHOSEN_CLUSTERS

from vizman import viz
cm_to_inch = viz.cm_to_inch


# ── Property display names (as in the reference notebook) ──────────────────────
SELECTED_PROPERTIES_NAMES = {
    "wiring_cost":                                               "Wiring Cost",
    "proportion_long_range_connections_0.3956":                 r"$f_{{\rm LR\,(39.56\%)}}$",
    "ollivier_ricci_curvature_orc_min":                         "ORC (min)",
    "ollivier_ricci_curvature_orc_skewness":                    "ORC (skewness)",
    "rich_club_coefficient_rc_k_at_max":                        "Rich-Club Coeff.: k at Max",
    "global_efficiency":                                        r"$E_{{Global}}$",
    "omega":                                                    "Omega",
    "modularity":                                               "Modularity",
    "directed_simplices_count":                                 "Directed Simplices Count",
    "directed_simplices_max_size":                              "Max Size of Clique",
    "participation_coefficient_pc_frac_connector":              "Connector Hubs",
    "participation_coefficient_n_communities":                  "N Communities",
    "participation_coefficient_pc_std":                         "Participation Coeff. (std)",
    "diffusion_efficiency":                                     "Diffusion Eff.",
    "propagation_efficiency":                                   r"$E_{{Prop}}$",
    "nct_control_std":                                          "Controllability (std)",
    "spectral_gap":                                             "Spectral Gap",
    "synchronizability_eigenratio_eigenratio":                  "Synchronizability: Eigenratio",
    "spectral_radius":                                          "Spectral Radius",
    "ipc_ipc_deg1_mean":                                        "MC Linear",
    "ipc_ipc_deg2_mean":                                        "MC Non-Linear",
    "departure_from_normality_schur":                           "Departure from Normality",
    "repertoire_sweep_weighted_by_distances_T_critical":        "Metastability (crit. T)",
    "repertoire_sweep_weighted_by_distances_size_critical":     "Metastability (crit. size)",
    "repertoire_sweep_weighted_by_distances_diversity_critical": "Metastability (crit. diversity)",
    "targeted_attack_robustness_rob_targeted_auc":              "Robustness (Targeted)",
    "targeted_attack_robustness_rob_ratio":                     "Robustness: Ratio Targeted vs. Random",
    "algebraic_connectivity_fiedler_value":                     "Fiedler Value",
    "algebraic_connectivity_laplacian_spectral_gap":            "Laplacian Spectral Gap",
}

CATEGORY_ORDER = list(CHOSEN_CLUSTERS.keys())

# Columns that get sign-inverted so all properties point the same way
COLS_TO_INVERT = [
    # "repertoire_sweep_weighted_by_distances_diversity_critical",
    "repertoire_sweep_weighted_by_distances_T_critical", 
    "repertoire_sweep_weighted_by_distances_size_critical", 
    "directed_simplices_count",
    "participation_coefficient_pc_frac_connector",
    # "participation_coefficient_pc_std", 
    # "participation_coefficient_n_communities",
    "omega",
    "algebraic_connectivity_laplacian_spectral_gap",
    "algebraic_connectivity_fiedler_value",
]

# ── Configuration ──────────────────────────────────────────────────────────────
from config import OUTPUT_FOLDER, DATA_PATH  # canonical manuscript paths

# Only the two empirical datasets (MaMI + HCP-D).
EMPIRICAL_DATASETS = ["suarez_MaMI_dataset", "lexis_data_developing"]

appendix = "mami_and_hcpd_only"

# var -> category, and the ordered active-feature list (the 29 properties)
var_to_category = {
    var: category
    for category, vars_ in CHOSEN_CLUSTERS.items()
    for var in vars_
}
meta = pd.DataFrame(
    {"var": list(var_to_category.keys()), "Category": list(var_to_category.values())}
).set_index("var")

active_features = []
for cols in CHOSEN_CLUSTERS.values():
    active_features.extend(cols)


# ── Data loading (empirical only) ──────────────────────────────────────────────
def load_empirical(dataset_names, data_path):
    with open(data_path, "rb") as f:
        datasets_dict = pickle.load(f)
    huge_df = pd.DataFrame()
    for dataset_name in dataset_names:
        if dataset_name not in datasets_dict:
            print(f"  WARNING - {dataset_name} not in pickle, skipping")
            continue
        df = datasets_dict[dataset_name].copy()
        df["dataset"] = dataset_name
        huge_df = pd.concat([huge_df, df], ignore_index=True)
    return huge_df


print("Loading empirical datasets (MaMI + HCP-D)...")
huge_df = load_empirical(EMPIRICAL_DATASETS, DATA_PATH)
print(f"Total empirical networks: {len(huge_df)}")
for name in EMPIRICAL_DATASETS:
    print(f"  {name}: {(huge_df['dataset'] == name).sum()}")

missing = [f for f in active_features if f not in huge_df.columns]
print(f"Active features: {len(active_features)}")
if missing:
    print(f"WARNING - missing from huge_df: {missing}")
    active_features = [f for f in active_features if f in huge_df.columns]
else:
    print("All features present in huge_df.")


# ── Sign inversions ────────────────────────────────────────────────────────────
def sort_key(col):
    cat = meta.loc[col, "Category"] if col in meta.index else "ZZZ"
    cat_idx = CATEGORY_ORDER.index(cat) if cat in CATEGORY_ORDER else len(CATEGORY_ORDER)
    return (cat_idx,)


cols_sorted_by_cat = sorted(active_features, key=sort_key)
df_to_use = huge_df[active_features].copy().replace([np.inf, -np.inf], np.nan)
for col_to_invert in COLS_TO_INVERT:
    if col_to_invert in df_to_use.columns:
        df_to_use[col_to_invert] = df_to_use[col_to_invert] * (-1)


# ── Clustered correlation matrix ───────────────────────────────────────────────
corr_full = df_to_use.corr()

final_order = []
for cat in CATEGORY_ORDER:
    cat_cols = [c for c in cols_sorted_by_cat if meta.loc[c, "Category"] == cat]
    if not cat_cols:
        continue
    if len(cat_cols) == 1:
        final_order.extend(cat_cols)
        continue
    sub_corr = corr_full.loc[cat_cols, cat_cols]
    dist = 1 - abs(sub_corr.values)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="average")
    final_order.extend([cat_cols[i] for i in leaves_list(Z)])
final_order.extend([c for c in active_features if c not in final_order])

reduced_corr = corr_full.loc[final_order, final_order]
new_labels = [
    (("- " if c in COLS_TO_INVERT else "") + SELECTED_PROPERTIES_NAMES.get(c, c))
    for c in final_order
]
n = len(final_order)

fig = plt.figure(figsize=cm_to_inch((18, 12)))
gs = gridspec.GridSpec(1, 1, left=0.22, right=0.97, top=0.97, bottom=0.12)
ax = fig.add_subplot(gs[0])
im = ax.imshow(reduced_corr.values, cmap="RdBu_r",
               aspect="equal", interpolation="nearest")

# White dividers between categories
boundaries, prev_cat = [0], meta.loc[final_order[0], "Category"]
for i, c in enumerate(final_order[1:], start=1):
    curr_cat = meta.loc[c, "Category"] if c in meta.index else None
    if curr_cat != prev_cat:
        boundaries.append(i)
        prev_cat = curr_cat
boundaries.append(n)
for b in boundaries[1:-1]:
    ax.axhline(b - 0.5, color="white", linewidth=1.2, alpha=0.85)
    ax.axvline(b - 0.5, color="white", linewidth=1.2, alpha=0.85)

ax.set_yticks(np.arange(n))
ax.set_yticklabels(new_labels, fontsize=8)

# turn inverted rows bold
for tick_label, c in zip(ax.get_yticklabels(), final_order):
    if c in COLS_TO_INVERT:
        tick_label.set_fontweight("bold")
ax.tick_params(axis="both", which="both", length=0)
ax.set_xticks([])

# ── Category brackets (left side) ──────────────────────────────────────────────
moving_stuff = -0.5
BRACKET_X = -0.20 + moving_stuff
SERIF_W = 0.005
LABEL_X = -0.21 + moving_stuff
trans = ax.transAxes

cat_row_spans = {}
for row_i, c in enumerate(final_order):
    cat = meta.loc[c, "Category"] if c in meta.index else "Other"
    cat_row_spans.setdefault(cat, [row_i, row_i])[1] = row_i


def row_to_y(row_i, n):
    return 1.0 - (row_i + 0.5) / n


for cat, (r0, r1) in cat_row_spans.items():
    colour = CATEGORY_COLOURS.get(cat, "#444444")
    weird_adapter = 0  # 0.00085
    y_top = row_to_y(r0, n) + 0.5 / n + weird_adapter
    y_bot = row_to_y(r1, n) - 0.5 / n - weird_adapter
    y_mid = (y_top + y_bot) / 2
    kw = dict(xycoords=trans, textcoords=trans, annotation_clip=False,
              arrowprops=dict(arrowstyle="-", color=colour, lw=1.5))
    ax.annotate("", xy=(BRACKET_X, y_bot), xytext=(BRACKET_X, y_top), **kw)
    ax.annotate("", xy=(BRACKET_X, y_top), xytext=(BRACKET_X + SERIF_W, y_top), **kw)
    ax.annotate("", xy=(BRACKET_X, y_bot), xytext=(BRACKET_X + SERIF_W, y_bot), **kw)
    ax.text(LABEL_X, y_mid, cat, transform=trans,
            ha="right", va="center", fontsize=8, fontweight="bold",
            color=colour, clip_on=False)

cbar = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.01)
cbar.set_label("Pearson r", fontsize=9)
cbar.set_ticks([-0.5, 0, 0.5])

print(f"{n} properties - MaMI + HCP-D only (n={len(huge_df)})")
print("Highest correlations:", np.sort(abs(reduced_corr.values.reshape(-1, 1)))[:5])

out_pdf = OUTPUT_FOLDER / f"corr_matrix_categorised_{appendix}.pdf"
plt.savefig(out_pdf, bbox_inches="tight")
plt.show()
print(out_pdf)
