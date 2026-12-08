"""
Shared definitions for the Option C scheme figures (2026-06-17):
3 goals + 3 mechanisms + 2 bridges, 29 properties.

Single source of truth for category membership, colours, display names, and the
pooled-data / PCA loaders used by the corr-matrix and auto-grouping scripts.
Mirrors the inline definitions in 00_panel_d_arrows_option_c.py.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ANALYSIS_OUT = Path(
    "/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/output/00_trade_off_analysis"
)
DATA_PATH = ANALYSIS_OUT / "all_datasets.pkl"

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

CATEGORY_ORDER = [
    "Economy", "Capability", "Robustness",          # goals
    "Reach", "Centralization", "Segregation",        # mechanisms
    "Communication", "Near-criticality",             # bridges
]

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

GOAL_CATEGORIES = ["Economy", "Capability", "Robustness"]
MECHANISM_CATEGORIES = ["Reach", "Centralization", "Segregation"]
BRIDGE_CATEGORIES = ["Communication", "Near-criticality"]

PROPERTY_TO_CATEGORY = {p: cat for cat, props in CHOSEN_CLUSTERS.items() for p in props}
ALL_PROPERTIES = [p for props in CHOSEN_CLUSTERS.values() for p in props]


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


def fit_pca(pooled, properties, n_components=10):
    X = pooled[properties].replace([np.inf, -np.inf], np.nan).dropna(axis=0)
    pca = PCA(n_components=n_components)
    pca.fit(StandardScaler().fit_transform(X.values))
    return pca
