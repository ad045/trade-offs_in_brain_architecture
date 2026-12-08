"""
PCA loading bars, coloured by the NEW Option C categorisation scheme.

Standalone rewrite of `plot_pca_loadings_topn` from 00_1_morphospace_pca.ipynb.
Two differences:
  1. Bars are coloured by the Option C scheme (3 goals + 3 mechanisms + 2 bridges)
     using a property->category map defined HERE (so it does not depend on the
     possibly-stale `meta["Category"]` Excel column).
  2. In addition to the top-n plot, it produces a FULL-loadings plot showing every
     property's loading on PC1-PC3.

Same property-space PCA as the arrow figures (29 properties, z-scored, fit on the
pooled networks) so the loadings match 00_panel_d_arrows_option_c.py.

Outputs (PDF) -> OUT_DIR:
    pca_loadings_topn.pdf   top-n most negative + most positive per PC (n=5)
    pca_loadings_full.pdf   all 29 properties per PC

Run:  conda activate ma_thesis && python 00_pca_loadings_new_categories.py
"""

import textwrap
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ==========================================================================
# Config (mirrors the arrow scripts)
# ==========================================================================

# NOTE: standardized onto the canonical fixed_ipc folder (was output/00_trade_off_analysis).
from config import OUTPUT_FOLDER, DATA_PATH_ALL as DATA_PATH
OUT_DIR = OUTPUT_FOLDER / "pca_loadings_new_categories"

ORDERED_DATASETS = [
    "hcp_schaefer_100_dataset_gnm",
    "suarez_MaMI_dataset",
    "lexis_data_developing",
    "kaysons_generated_networks_diffusion",
    "kaysons_generated_networks_propagation",
    "kaysons_generated_networks_routing",
    "ring_lattice_networks",
    "erdos_renyi_networks",
]

# Option C scheme (2026-06-17): 3 goals + 3 mechanisms + 2 bridges.
CHOSEN_CLUSTERS = {
    "Economy": [
        "wiring_cost",
        "proportion_long_range_connections_0.3956",
    ],
    "Capability": [
        "ipc_ipc_deg1_mean",
        "ipc_ipc_deg2_mean",
        "departure_from_normality_schur",
        "repertoire_sweep_weighted_by_distances_T_critical",
        "repertoire_sweep_weighted_by_distances_size_critical",
        "repertoire_sweep_weighted_by_distances_diversity_critical",
    ],
    "Robustness": [
        "targeted_attack_robustness_rob_targeted_auc",
        "targeted_attack_robustness_rob_ratio",
    ],
    "Reach": [
        "ollivier_ricci_curvature_orc_min",
        "ollivier_ricci_curvature_orc_skewness",
    ],
    "Centralization": [
        "rich_club_coefficient_rc_k_at_max",
        "participation_coefficient_pc_frac_connector",
        "nct_control_std",
    ],
    "Segregation": [
        "modularity",
        "omega",
        "directed_simplices_count",
        "directed_simplices_max_size",
        "participation_coefficient_n_communities",
        "participation_coefficient_pc_std",
    ],
    "Communication": [
        "global_efficiency",
        "diffusion_efficiency",
        "propagation_efficiency",
    ],
    "Near-criticality": [
        "spectral_radius",
        "spectral_gap",
        "synchronizability_eigenratio_eigenratio",
        "algebraic_connectivity_fiedler_value",
        "algebraic_connectivity_laplacian_spectral_gap",
    ],
}

CATEGORY_COLOURS = {
    "Economy": "#022FE6",
    "Capability": "#0E7902",
    "Robustness": "#8D5853",
    "Reach": "#56B4E9",
    "Centralization": "#E08DCD",
    "Segregation": "#413F4B",
    "Communication": "#D4A550",
    "Near-criticality": "#621ACC",
}

# Display names for the y-axis labels ($...$ entries are left unwrapped).
SELECTED_PROPERTIES_NAMES = {
    "wiring_cost": "Wiring Cost",
    "proportion_long_range_connections_0.3956": r"$f_{\mathrm{LR}}$",
    "ipc_ipc_deg1_mean": "Memory Capacity (linear)",
    "ipc_ipc_deg2_mean": "Memory Capacity (nonlinear)",
    "departure_from_normality_schur": "Departure from Normality",
    "repertoire_sweep_weighted_by_distances_T_critical": "Metastability (critical T)",
    "repertoire_sweep_weighted_by_distances_size_critical": "Metastability (size)",
    "repertoire_sweep_weighted_by_distances_diversity_critical": "Metastability (diversity)",
    "targeted_attack_robustness_rob_targeted_auc": "Targeted-Attack Robustness",
    "targeted_attack_robustness_rob_ratio": "Robustness Ratio",
    "ollivier_ricci_curvature_orc_min": "Ollivier-Ricci Curvature (min)",
    "ollivier_ricci_curvature_orc_skewness": "Ollivier-Ricci Curvature (skew)",
    "rich_club_coefficient_rc_k_at_max": "Rich-Club Coefficient (k at max)",
    "participation_coefficient_pc_frac_connector": "Connector Hub Fraction",
    "nct_control_std": "Control Heterogeneity (std)",
    "modularity": "Modularity",
    "omega": "Small-Worldness (omega)",
    "directed_simplices_count": "Directed Simplices (count)",
    "directed_simplices_max_size": "Max Clique Size",
    "participation_coefficient_n_communities": "Number of Communities",
    "participation_coefficient_pc_std": "Participation Coefficient (std)",
    "global_efficiency": "Global Efficiency",
    "diffusion_efficiency": "Diffusion Efficiency",
    "propagation_efficiency": "Propagation Efficiency",
    "spectral_radius": "Spectral Radius",
    "spectral_gap": "Spectral Gap",
    "synchronizability_eigenratio_eigenratio": "Synchronizability",
    "algebraic_connectivity_fiedler_value": "Fiedler Value",
    "algebraic_connectivity_laplacian_spectral_gap": "Laplacian Spectral Gap",
}

PROPERTY_TO_CATEGORY = {
    prop: cat for cat, props in CHOSEN_CLUSTERS.items() for prop in props
}
ALL_PROPERTIES = list(PROPERTY_TO_CATEGORY.keys())


def cm_to_inch(t):
    return tuple(v / 2.54 for v in t)


def bar_colour(prop):
    return CATEGORY_COLOURS.get(PROPERTY_TO_CATEGORY.get(prop), "#AAAAAA")


# ==========================================================================
# Data + PCA (identical pipeline to the arrow scripts)
# ==========================================================================

def load_pooled(data_path, dataset_names, properties):
    with open(data_path, "rb") as f:
        datasets = pickle.load(f)
    frames = []
    for name in dataset_names:
        if name not in datasets:
            continue
        df = datasets[name]
        if [p for p in properties if p not in df.columns]:
            continue
        frames.append(df[properties].copy())
    return pd.concat(frames, ignore_index=True)


def fit_pca(pooled, properties):
    X = pooled[properties].replace([np.inf, -np.inf], np.nan).dropna(axis=0)
    pca = PCA(n_components=10)
    pca.fit(StandardScaler().fit_transform(X.values))
    print("  PCA explained variance:",
          ", ".join(f"PC{i+1}={v*100:.2f}%" for i, v in enumerate(pca.explained_variance_ratio_[:3])))
    return pca


# ==========================================================================
# Shared label drawing
# ==========================================================================

def _draw_labels(ax, y_pos, vals, names_long, colours, fontsize, max_len, pad=0.02):
    for j, val, name, colour in zip(y_pos, vals, names_long, colours):
        wrapped = textwrap.fill(name, width=max_len) if name and name[0] != "$" else name
        if val >= 0:
            ax.text(-pad, j, wrapped, ha="right", va="center", color=colour, fontsize=fontsize)
        else:
            ax.text(pad, j, wrapped, ha="left", va="center", color=colour, fontsize=fontsize)


def _category_legend(fig):
    handles = [Patch(facecolor=c, label=cat) for cat, c in CATEGORY_COLOURS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6,
               frameon=False, bbox_to_anchor=(0.5, -0.04))


# ==========================================================================
# Plot 1: top-n loadings (n most negative + n most positive per PC)
# ==========================================================================

def plot_loadings_topn(pca, features, output_path, n=5):
    loadings = pca.components_.T
    names = np.array(features)
    fig, axs = plt.subplots(1, 3, figsize=cm_to_inch((18, 9)), sharex=False)

    for i in range(3):
        order = np.argsort(loadings[:, i])
        if 2 * n < len(order):
            idx = np.concatenate([order[:n], order[-n:]])
            gap = 2
            y_pos = list(range(n)) + [y + gap for y in range(n, 2 * n)]
            has_gap = True
        else:
            idx = order
            y_pos = list(range(len(idx)))
            has_gap = False

        vals = loadings[idx, i]
        names_sorted = names[idx]
        names_long = [SELECTED_PROPERTIES_NAMES.get(m, m) for m in names_sorted]
        colours = [bar_colour(m) for m in names_sorted]

        axs[i].barh(y_pos, vals, color=colours)
        axs[i].axvline(0, color="black", linewidth=0.6)
        axs[i].set_title(f"PC{i+1}")
        axs[i].set_yticks([])
        _draw_labels(axs[i], y_pos, vals, names_long, colours, fontsize=6, max_len=18)

        if has_gap:
            mid = (y_pos[n - 1] + y_pos[n]) / 2.0
            axs[i].text(0.1, mid, "⋮", ha="center", va="center", fontsize=10, color="#888888")

        for s in ("top", "right", "left"):
            axs[i].spines[s].set_visible(False)
        axs[i].set_xticks([np.floor(vals.min() * 10) / 10, 0, np.ceil(vals.max() * 10) / 10])

    _category_legend(fig)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {output_path}")


# ==========================================================================
# Plot 2: full loadings (every property per PC)
# ==========================================================================

def plot_loadings_full(pca, features, output_path):
    loadings = pca.components_.T
    names = np.array(features)
    n_feat = len(names)
    fig, axs = plt.subplots(1, 3, figsize=cm_to_inch((20, max(0.55 * n_feat, 8))),
                            sharex=False)

    for i in range(3):
        order = np.argsort(loadings[:, i])
        vals = loadings[order, i]
        names_sorted = names[order]
        names_long = [SELECTED_PROPERTIES_NAMES.get(m, m) for m in names_sorted]
        colours = [bar_colour(m) for m in names_sorted]
        y_pos = list(range(n_feat))

        axs[i].barh(y_pos, vals, color=colours)
        axs[i].axvline(0, color="black", linewidth=0.6)
        axs[i].set_title(f"PC{i+1}")
        axs[i].set_yticks([])
        axs[i].set_ylim(-0.6, n_feat - 0.4)
        _draw_labels(axs[i], y_pos, vals, names_long, colours, fontsize=5, max_len=20)

        for s in ("top", "right", "left"):
            axs[i].spines[s].set_visible(False)
        axs[i].set_xticks([np.floor(vals.min() * 10) / 10, 0, np.ceil(vals.max() * 10) / 10])

    _category_legend(fig)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {output_path}")


# ==========================================================================
# Main
# ==========================================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading {DATA_PATH.name} ...")
    pooled = load_pooled(DATA_PATH, ORDERED_DATASETS, ALL_PROPERTIES)
    print(f"Pooled: {len(pooled)} networks x {len(ALL_PROPERTIES)} properties")
    print("Fitting PCA ...")
    pca = fit_pca(pooled, ALL_PROPERTIES)

    print("Drawing loading bars (coloured by Option C scheme) ...")
    plot_loadings_topn(pca, ALL_PROPERTIES, OUT_DIR / "pca_loadings_topn.pdf", n=5)
    plot_loadings_full(pca, ALL_PROPERTIES, OUT_DIR / "pca_loadings_full.pdf")
    print("Done.")


if __name__ == "__main__":
    main()
