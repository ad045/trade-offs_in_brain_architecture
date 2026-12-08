"""
Two-panel clustered correlation matrix of the 29 properties.

LEFT  : Pearson r computed over ONLY the two empirical datasets
        (suarez_MaMI_dataset + lexis_data_developing).   -> "Only empirical datasets"
RIGHT : Pearson r computed over ALL datasets in the pickle (GNM grid,
        reference networks, generated networks, etc.).   -> "All datasets"

Both panels:
    - invert the exact same properties (COLS_TO_INVERT)
    - share the same row/column ordering (clustering done on the EMPIRICAL panel,
      so the two matrices are directly comparable cell-by-cell)
    - share the SAME colour scale / magnitude (symmetric, common vmax), with a
      single shared "Pearson r" colorbar on the right.

Run:  conda activate ma_thesis && python 00_0_corr_matrix_empirical_vs_all.py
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
    "repertoire_sweep_weighted_by_distances_T_critical",
    "repertoire_sweep_weighted_by_distances_size_critical",
    "directed_simplices_count",
    "participation_coefficient_pc_frac_connector",
    "omega",
    "algebraic_connectivity_laplacian_spectral_gap",
    "algebraic_connectivity_fiedler_value",
]

# ── Configuration ──────────────────────────────────────────────────────────────
from config import OUTPUT_FOLDER, DATA_PATH  # canonical manuscript paths

# Only the two empirical datasets (MaMI + HCP-D) for the left panel.
EMPIRICAL_DATASETS = ["suarez_MaMI_dataset", "lexis_data_developing"]

appendix = "empirical_vs_all"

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


# ── Data loading ───────────────────────────────────────────────────────────────
def load_datasets(data_path, dataset_names=None):
    """Concatenate the requested datasets (all keys if dataset_names is None)."""
    with open(data_path, "rb") as f:
        datasets_dict = pickle.load(f)
    if dataset_names is None:
        dataset_names = list(datasets_dict.keys())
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
emp_df = load_datasets(DATA_PATH, EMPIRICAL_DATASETS)
print(f"  empirical networks: {len(emp_df)}")
for name in EMPIRICAL_DATASETS:
    print(f"    {name}: {(emp_df['dataset'] == name).sum()}")

print("Loading ALL datasets...")
all_df = load_datasets(DATA_PATH, None)
print(f"  all networks: {len(all_df)}")
for name, cnt in all_df["dataset"].value_counts().items():
    print(f"    {name}: {cnt}")

# keep only features present in both
active_features = [
    f for f in active_features if f in emp_df.columns and f in all_df.columns
]
print(f"Active features: {len(active_features)}")


# ── Correlation (with inversions) ──────────────────────────────────────────────
def corr_with_inversions(df):
    d = df[active_features].copy().replace([np.inf, -np.inf], np.nan)
    for col in COLS_TO_INVERT:
        if col in d.columns:
            d[col] = d[col] * (-1)
    return d.corr()


corr_emp = corr_with_inversions(emp_df)
corr_all = corr_with_inversions(all_df)


# ── Ordering: cluster on the EMPIRICAL panel, reuse on both ────────────────────
def sort_key(col):
    cat = meta.loc[col, "Category"] if col in meta.index else "ZZZ"
    return (CATEGORY_ORDER.index(cat) if cat in CATEGORY_ORDER else len(CATEGORY_ORDER),)


cols_sorted_by_cat = sorted(active_features, key=sort_key)

final_order = []
for cat in CATEGORY_ORDER:
    cat_cols = [c for c in cols_sorted_by_cat if meta.loc[c, "Category"] == cat]
    if not cat_cols:
        continue
    if len(cat_cols) == 1:
        final_order.extend(cat_cols)
        continue
    sub_corr = corr_emp.loc[cat_cols, cat_cols]
    dist = 1 - abs(sub_corr.values)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="average")
    final_order.extend([cat_cols[i] for i in leaves_list(Z)])
final_order.extend([c for c in active_features if c not in final_order])

reduced_emp = corr_emp.loc[final_order, final_order]
reduced_all = corr_all.loc[final_order, final_order]
n = len(final_order)

new_labels = [
    (("- " if c in COLS_TO_INVERT else "") + SELECTED_PROPERTIES_NAMES.get(c, c))
    for c in final_order
]

# ── Shared colour scale (symmetric, off-diagonal magnitude across BOTH) ────────
def off_diag_absmax(mat):
    m = mat.values.copy()
    np.fill_diagonal(m, np.nan)
    return np.nanmax(np.abs(m))


vabs = max(off_diag_absmax(reduced_emp), off_diag_absmax(reduced_all))
vabs = float(np.ceil(vabs * 10) / 10)  # round up to nice 0.1 step
print(f"Shared colour magnitude: +/- {vabs:.2f}")

# colorbar ticks: -vabs, -vabs/2, 0, vabs/2, vabs (kept to 1 decimal)
half = round(vabs / 2, 2)
cbar_ticks = sorted({-vabs, -half, 0.0, half, vabs})

# category boundaries (shared between panels)
boundaries, prev_cat = [], meta.loc[final_order[0], "Category"]
for i, c in enumerate(final_order[1:], start=1):
    curr_cat = meta.loc[c, "Category"] if c in meta.index else None
    if curr_cat != prev_cat:
        boundaries.append(i)
        prev_cat = curr_cat

cat_row_spans = {}
for row_i, c in enumerate(final_order):
    cat = meta.loc[c, "Category"] if c in meta.index else "Other"
    cat_row_spans.setdefault(cat, [row_i, row_i])[1] = row_i


def row_to_y(row_i):
    return 1.0 - (row_i + 0.5) / n


# ── Figure: two heatmaps + one shared colorbar ─────────────────────────────────
fig = plt.figure(figsize=cm_to_inch((18, 10)))
gs = gridspec.GridSpec(
    1, 3, width_ratios=[1, 1, 0.045],
    left=0.255, right=0.93, top=0.93, bottom=0.06, wspace=0.06,
)
ax_emp = fig.add_subplot(gs[0])
ax_all = fig.add_subplot(gs[1])
cax = fig.add_subplot(gs[2])

imshow_kw = dict(cmap="RdBu_r", aspect="equal",
                 interpolation="nearest", vmin=-vabs, vmax=vabs)
im_emp = ax_emp.imshow(reduced_emp.values, **imshow_kw)
im_all = ax_all.imshow(reduced_all.values, **imshow_kw)

for ax in (ax_emp, ax_all):
    for b in boundaries:
        ax.axhline(b - 0.5, color="white", linewidth=1.2, alpha=0.85)
        ax.axvline(b - 0.5, color="white", linewidth=1.2, alpha=0.85)
    ax.tick_params(axis="both", which="both", length=0)
    ax.set_xticks([])

# y labels only on the left panel
ax_emp.set_yticks(np.arange(n))
ax_emp.set_yticklabels(new_labels, fontsize=8)
for tick_label, c in zip(ax_emp.get_yticklabels(), final_order):
    if c in COLS_TO_INVERT:
        tick_label.set_fontweight("bold")
ax_all.set_yticks([])

ax_emp.set_title("Only empirical datasets", fontsize=10, pad=6)
ax_all.set_title("All datasets", fontsize=10, pad=6)

# ── Category brackets + coloured labels (left axis of the left panel) ──────────
moving_stuff = -0.5
BRACKET_X = -0.20 + moving_stuff
SERIF_W = 0.005
LABEL_X = -0.21 + moving_stuff
trans = ax_emp.transAxes

for cat, (r0, r1) in cat_row_spans.items():
    colour = CATEGORY_COLOURS.get(cat, "#444444")
    y_top = row_to_y(r0) + 0.5 / n
    y_bot = row_to_y(r1) - 0.5 / n
    y_mid = (y_top + y_bot) / 2
    kw = dict(xycoords=trans, textcoords=trans, annotation_clip=False,
              arrowprops=dict(arrowstyle="-", color=colour, lw=1.5))
    ax_emp.annotate("", xy=(BRACKET_X, y_bot), xytext=(BRACKET_X, y_top), **kw)
    ax_emp.annotate("", xy=(BRACKET_X, y_top), xytext=(BRACKET_X + SERIF_W, y_top), **kw)
    ax_emp.annotate("", xy=(BRACKET_X, y_bot), xytext=(BRACKET_X + SERIF_W, y_bot), **kw)
    ax_emp.text(LABEL_X, y_mid, cat, transform=trans,
                ha="right", va="center", fontsize=8, fontweight="bold",
                color=colour, clip_on=False)

# ── Single shared colorbar ─────────────────────────────────────────────────────
cbar = fig.colorbar(im_all, cax=cax)
cbar.set_label("Pearson r", fontsize=9)
cbar.set_ticks(cbar_ticks)

print(f"{n} properties.  empirical n={len(emp_df)},  all n={len(all_df)}")

out_pdf = OUTPUT_FOLDER / f"corr_matrix_categorised_{appendix}.pdf"
plt.savefig(out_pdf, bbox_inches="tight")
plt.show()
print(out_pdf)
