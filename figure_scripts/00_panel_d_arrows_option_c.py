"""
Panel D - property-group direction arrows in PC1-PC2 space ("Option C" scheme).

Clean, self-contained rewrite of the quiver part of
`00_final_pca_spiders_quivers_gradients_new_categories.ipynb`, which did not run
because it loaded `all_datasets_precise_categories.pkl` (missing the capability
properties + the 0.3956 long-range column). This script loads `all_datasets.pkl`,
which contains every property.

Each arrow = the L2-aggregated biplot loading vector of all properties in one
group (goal / mechanism / bridge). The PCA is unchanged from the thesis property
space: 29 properties, z-scored, fit on the pooled networks.

Outputs (PDF) -> OUTPUT_FOLDER / "quivers_option_c":
    arrows_all.pdf          all 8 groups
    arrows_goals.pdf        Economy / Capability / Robustness
    arrows_mechanisms.pdf   Reach / Centralization / Segregation
    arrows_bridges.pdf      Communication / Near-criticality
Assemble panel D manually from the split files.

Run:  conda activate ma_thesis && python 00_panel_d_arrows_option_c.py
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ==========================================================================
# Config - everything inline (no config.py / vizman needed)
# ==========================================================================

# NOTE: standardized onto the canonical fixed_ipc folder (was output/00_trade_off_analysis).
from config import OUTPUT_FOLDER, DATA_PATH_ALL as DATA_PATH  # all_datasets.pkl (29 properties)
OUT_DIR = OUTPUT_FOLDER / "quivers_option_c"

# Datasets pooled to fit the property-space PCA (same set as the notebook).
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

# Sign of the PCA axes is arbitrary; flip here to match the thesis orientation.
FLIP_PC1 = False
FLIP_PC2 = False

# Option C scheme (2026-06-17): 3 goals + 3 mechanisms + 2 bridges.
CHOSEN_CLUSTERS = {
    # ---- adaptive goals (goal-readouts) ----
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
    # ---- architectural mechanisms (structural knobs) ----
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
    # ---- bridges to capability (emergent, NOT mechanisms) ----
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
    # adaptive goals
    "Economy": "#022FE6",
    "Capability": "#0E7902",
    "Robustness": "#8D5853",
    # architectural mechanisms
    "Reach": "#56B4E9",
    "Centralization": "#E08DCD",
    "Segregation": "#413F4B",
    # bridges to capability
    "Communication": "#D4A550",
    "Near-criticality": "#621ACC",
}

GOAL_CATEGORIES = ["Economy", "Capability", "Robustness"]
MECHANISM_CATEGORIES = ["Reach", "Centralization", "Segregation"]
BRIDGE_CATEGORIES = ["Communication", "Near-criticality"]

# Short labels for the per-property build-up figure.
PROPERTY_LABELS = {
    "wiring_cost": "Wiring Cost",
    "proportion_long_range_connections_0.3956": r"$f_{\mathrm{LR}}$",
    "ipc_ipc_deg1_mean": "MC Linear",
    "ipc_ipc_deg2_mean": "MC Nonlinear",
    "departure_from_normality_schur": "Dep. Normality",
    "repertoire_sweep_weighted_by_distances_T_critical": "Metast. (T)",
    "repertoire_sweep_weighted_by_distances_size_critical": "Metast. (size)",
    "repertoire_sweep_weighted_by_distances_diversity_critical": "Metast. (div.)",
    "targeted_attack_robustness_rob_targeted_auc": "Rob. Targeted",
    "targeted_attack_robustness_rob_ratio": "Rob. Ratio",
    "ollivier_ricci_curvature_orc_min": "ORC (min)",
    "ollivier_ricci_curvature_orc_skewness": "ORC (skew)",
    "rich_club_coefficient_rc_k_at_max": "Rich-Club k",
    "participation_coefficient_pc_frac_connector": "Connector Hubs",
    "nct_control_std": "Control (std)",
    "modularity": "Modularity",
    "omega": "Omega",
    "directed_simplices_count": "Simplices (count)",
    "directed_simplices_max_size": "Max Clique",
    "participation_coefficient_n_communities": "N Communities",
    "participation_coefficient_pc_std": "Participation (std)",
    "global_efficiency": "Global Eff.",
    "diffusion_efficiency": "Diffusion Eff.",
    "propagation_efficiency": "Propagation Eff.",
    "spectral_radius": "Spectral Radius",
    "spectral_gap": "Spectral Gap",
    "synchronizability_eigenratio_eigenratio": "Synchroniz.",
    "algebraic_connectivity_fiedler_value": "Fiedler",
    "algebraic_connectivity_laplacian_spectral_gap": "Laplacian Gap",
}

# property -> group lookup
PROPERTY_TO_CATEGORY = {
    prop: cat for cat, props in CHOSEN_CLUSTERS.items() for prop in props
}
ALL_PROPERTIES = list(PROPERTY_TO_CATEGORY.keys())


def cm_to_inch(t):
    return tuple(v / 2.54 for v in t)


# ==========================================================================
# Data + PCA
# ==========================================================================

def load_pooled(data_path, dataset_names, properties):
    with open(data_path, "rb") as f:
        datasets = pickle.load(f)
    frames = []
    for name in dataset_names:
        if name not in datasets:
            print(f"  [skip] {name} not in pickle")
            continue
        df = datasets[name]
        missing = [p for p in properties if p not in df.columns]
        if missing:
            print(f"  [skip] {name} missing {len(missing)} props, e.g. {missing[:3]}")
            continue
        sub = df[properties].copy()
        sub["dataset"] = name
        frames.append(sub)
        print(f"  [ok]   {name:45s} n={len(sub)}")
    return pd.concat(frames, ignore_index=True)


def fit_pca(pooled, properties):
    X = pooled[properties].replace([np.inf, -np.inf], np.nan)
    before = len(X)
    X = X.dropna(axis=0)
    if len(X) != before:
        print(f"  dropped {before - len(X)} rows with NaN/inf")
    scaler = StandardScaler()
    pca = PCA(n_components=10)
    pca.fit(scaler.fit_transform(X.values))
    print("  PCA explained variance:",
          ", ".join(f"PC{i+1}={v*100:.2f}%" for i, v in enumerate(pca.explained_variance_ratio_[:3])))
    return pca


def biplot_loadings(pca, properties):
    """Biplot-scaled loadings (loading * sqrt(eigenvalue)), columns PC1, PC2."""
    biplot = pca.components_.T * np.sqrt(pca.explained_variance_)
    pc1 = biplot[:, 0] * (-1 if FLIP_PC1 else 1)
    pc2 = biplot[:, 1] * (-1 if FLIP_PC2 else 1)
    return pd.DataFrame({"PC1": pc1, "PC2": pc2}, index=properties)


# ==========================================================================
# Quiver plot (L2 aggregation: magnitude = L2 norm of group loadings,
# direction = mean loading direction) - same as the notebook.
# ==========================================================================

def group_vectors(loadings, categories):
    vectors = {}
    for cat in categories:
        members = [p for p in loadings.index if PROPERTY_TO_CATEGORY.get(p) == cat]
        if not members:
            continue
        sub = loadings.loc[members]
        magnitude = np.sqrt((sub["PC1"] ** 2).sum() + (sub["PC2"] ** 2).sum())
        mean_dir = np.array([sub["PC1"].mean(), sub["PC2"].mean()])
        norm = np.linalg.norm(mean_dir)
        unit = mean_dir / norm if norm > 1e-10 else np.array([1.0, 0.0])
        vectors[cat] = unit * magnitude
    return vectors


def plot_arrows(loadings, categories, output_path, with_labels=True):
    vectors = group_vectors(loadings, categories)

    fig, ax = plt.subplots(figsize=cm_to_inch((6, 6)), dpi=150)
    ax.axhline(0, color="grey", lw=0.5, alpha=0.4)
    ax.axvline(0, color="grey", lw=0.5, alpha=0.4)
    ax.scatter([0], [0], color="black", s=20, zorder=6)

    for cat, (vx, vy) in vectors.items():
        colour = CATEGORY_COLOURS[cat]
        ax.quiver(0, 0, vx, vy, angles="xy", scale_units="xy", scale=1,
                  color=colour, width=0.018, headwidth=4, headlength=5,
                  headaxislength=5, zorder=5)
        if with_labels:
            nudge = 1.3
            ax.text(vx * nudge, vy * nudge, cat.replace(" ", "\n"),
                    ha="center", va="center", color=colour, fontsize=8)

    # max_val = max(max(abs(vx), abs(vy)) for vx, vy in vectors.values())
    max_val = 2
    ax.set_xlim(-max_val, max_val)
    ax.set_ylim(-max_val, max_val)
    ax.set_aspect("equal", adjustable="box")
    ticks = np.arange(-int(max_val) - 1, int(max_val) + 2)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("PC1", fontsize=9)
    ax.set_ylabel("PC2", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {output_path}")


def _shade(hex_colour, factor):
    """Lighten a hex colour toward white by `factor` in [0, 1]."""
    h = hex_colour.lstrip("#")
    rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)
    rgb = rgb + (255 - rgb) * factor
    return tuple(rgb / 255.0)


def plot_vector_buildup(loadings, categories, output_path, ncols=4):
    """
    Explain how each group arrow is built from its property loading vectors.

    For each group, the member property loadings are drawn head-to-tail (vector
    addition). The resultant (their sum) sets the direction of the group's panel-D
    arrow; the panel-D arrow itself is overlaid (same direction, length = L2
    magnitude). One subplot per group.
    """
    cats = [c for c in categories
            if any(PROPERTY_TO_CATEGORY.get(p) == c for p in loadings.index)]
    nrows = (len(cats) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=cm_to_inch((ncols * 6.0, nrows * 6.0)),
                             squeeze=False)

    for idx, cat in enumerate(cats):
        ax = axes[idx // ncols][idx % ncols]
        colour = CATEGORY_COLOURS[cat]
        members = [p for p in loadings.index if PROPERTY_TO_CATEGORY.get(p) == cat]
        vecs = loadings.loc[members, ["PC1", "PC2"]].values  # (k, 2)

        # Head-to-tail chain of the per-property loading vectors.
        cursor = np.zeros(2)
        pts = [cursor.copy()]
        for j, (vx, vy) in enumerate(vecs):
            shade = _shade(colour, 0.55 - 0.45 * j / max(len(vecs) - 1, 1))
            ax.annotate("", xy=cursor + (vx, vy), xytext=cursor,
                        arrowprops=dict(arrowstyle="-|>", color=shade, lw=1.4,
                                        shrinkA=0, shrinkB=0))
            mid = cursor + np.array([vx, vy]) / 2
            ax.text(mid[0], mid[1], PROPERTY_LABELS.get(members[j], members[j]),
                    fontsize=5.5, color=shade, ha="center", va="center")
            cursor = cursor + (vx, vy)
            pts.append(cursor.copy())

        resultant = vecs.sum(axis=0)               # plain sum (= chain end)
        l2_mag = np.sqrt((vecs ** 2).sum())        # length used in panel D
        norm = np.linalg.norm(resultant)
        panel_d = resultant / norm * l2_mag if norm > 1e-10 else resultant

        # Resultant (sum) - thick, group colour.
        ax.annotate("", xy=resultant, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=2.6,
                                    shrinkA=0, shrinkB=0))
        # Panel-D arrow (same direction, L2 length) - dashed for reference.
        ax.annotate("", xy=panel_d, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.2,
                                    ls="--", alpha=0.7, shrinkA=0, shrinkB=0))

        ax.scatter([0], [0], color="black", s=12, zorder=6)
        ax.axhline(0, color="grey", lw=0.4, alpha=0.3)
        ax.axvline(0, color="grey", lw=0.4, alpha=0.3)

        allpts = np.array(pts + [panel_d])
        m = np.abs(allpts).max() * 1.25 + 1e-6
        ax.set_xlim(-m, m)
        ax.set_ylim(-m, m)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=6)
        ax.set_title(cat, color=colour, fontsize=9, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)

    for idx in range(len(cats), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle("How each group arrow is built from its property loadings "
                 "(head-to-tail sum sets the direction; dashed = panel-D arrow, "
                 "length = L2 magnitude)", fontsize=8, y=1.005)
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
    loadings = biplot_loadings(pca, ALL_PROPERTIES)

    print("Drawing arrows ...")
    plot_arrows(loadings, list(CATEGORY_COLOURS.keys()), OUT_DIR / "arrows_all.pdf")
    plot_arrows(loadings, GOAL_CATEGORIES,      OUT_DIR / "arrows_goals.pdf")
    plot_arrows(loadings, MECHANISM_CATEGORIES, OUT_DIR / "arrows_mechanisms.pdf")
    plot_arrows(loadings, BRIDGE_CATEGORIES,    OUT_DIR / "arrows_bridges.pdf")

    print("Drawing per-property build-up (vector addition) ...")
    plot_vector_buildup(loadings, list(CATEGORY_COLOURS.keys()),
                        OUT_DIR / "arrows_buildup_all.pdf", ncols=4)
    print("Done.")


if __name__ == "__main__":
    main()
