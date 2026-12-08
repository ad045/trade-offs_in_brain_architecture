import os
from pathlib import Path

from vizman import viz

# ==========================================
# Canonical data & output paths
# ==========================================
# Single source of truth for the paths that generated the SUBMITTED thesis figures.
# Verified 2026-07-06 against the files on disk. Override the two roots with env vars
# to relocate the analysis without touching any script:
#   FOURD_LAB_ROOT       -> the pipeline repo that physically holds data/ + output/
#   FOURD_THESIS_FIG_DIR -> where the LaTeX/PDF pulls finished figures from
#
# Import from scripts as:  from config import OUTPUT_FOLDER, DATA_PATH, ...

LAB_ROOT = Path(os.environ.get(
    "FOURD_LAB_ROOT",
    "/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code",
))

# Trade-off analysis folder that produced the manuscript figures ("fixed_ipc" variant).
OUTPUT_FOLDER = LAB_ROOT / "output_thesis" / "00_trade_off_analysis_fixed_ipc"

# Pooled dataset: all 29 properties + the precise 8-category taxonomy (manuscript).
DATA_PATH = OUTPUT_FOLDER / "all_datasets_precise_categories.pkl"

# Older pooled dataset (no precise-category column). A few scripts read this instead;
# kept as its own constant so repointing them to the canonical folder is behaviour-
# preserving at the filename level. Prefer DATA_PATH for new work.
DATA_PATH_ALL = OUTPUT_FOLDER / "all_datasets.pkl"

# HCP GNM (eta, gamma) fits used to place the empirical cloud in the (omega, epsilon) grid.
ETA_GAMMA_PKL = OUTPUT_FOLDER / "hcp_schaefer_100_dataset_gnm_eta_and_gamma.pkl"

# Saved PCA model + scores. APPENDIX tags the manuscript variant of the property space.
APPENDIX = "main_selected_props_with_mc"
PCA_OBJECT_PKL          = OUTPUT_FOLDER / f"pca_object_{APPENDIX}.pkl"
PCA_OBJECT_PKL_INVERTED = OUTPUT_FOLDER / f"pca_object_{APPENDIX}_inverted.pkl"
PCA_SCORES_CSV          = OUTPUT_FOLDER / f"pca_scores_{APPENDIX}.csv"

# Correlation-matrix artifacts (Fig A.4).
CORR_MATRIX_CSV    = OUTPUT_FOLDER / "correlation_matrix_all_properties.csv"
CORR_TOP_PAIRS_CSV = OUTPUT_FOLDER / "correlation_top_pairs.csv"

# 8-category taxonomy assignment saved alongside the datasets.
SELECTED_CATEGORIES_PKL = OUTPUT_FOLDER / "selected_categories.pkl"

# --- Age / phylogeny figure (Fig A.9) ---
# NOTE: the age-consensus pooled pkl exists ONLY in the non-fixed_ipc folder, so it
# gets its own root; do not fold it into OUTPUT_FOLDER.
AGE_ANALYSIS_FOLDER = LAB_ROOT / "output_thesis" / "00_trade_off_analysis"
AGE_CONSENSUS_PKL   = AGE_ANALYSIS_FOLDER / "all_datasets_precise_categories_age_consensus.pkl"
AGES_PATH           = LAB_ROOT / "data" / "preprocessed" / "lexis_data_developing" / "04_further_info" / "00_ages.npy"

# --- Metadata ---
MAMI_META = (LAB_ROOT / "data" / "preprocessed" / "suarez_MaMI_dataset" / "04_further_info"
             / "names_of_animals_with_preprocessed_connectomes_50_processed.csv")

# --- Where the thesis PDF pulls finished figures from (local, not shipped in repo) ---
THESIS_FIG_DIR = Path(os.environ.get(
    "FOURD_THESIS_FIG_DIR",
    "/Users/adrian/Desktop/MA Thesis_/figures",
))

# ==========================================
# Palette
# ==========================================

COLORS = {
    "neutrals": {
        "BONE_WHITE": "#FFFCF2",
        "ALL_WHITE":  "#FFFFFF",
        "GRAY":       "#b8b8b8",
        "OLIVE_GRAY": "#6A7870",
        "HALF_BLACK": "#232324",
    },
    "colds": {
        "INK_BLUE":  "#0F14F7",
        "NIGHT_BLUE":"#394D73",
        "DEEP_BLUE": "#006685",
        "LAKE_BLUE": "#3FA5C4",
        "TEAL":      "#44cfcf",
    },
    "warms": {
        "SAND":       "#E1C5A2",
        "YELLOW":     "#E6B213",
        "ORANGE":     "#F99465",
        "LECKER_RED": "#E84653",
        "DEEP_RED":   "#BF003F",
    },
    "purples": {
        "PINK":     "#EFBBD3",
        "PURPLE":   "#A6587C",
        "PURPLER":  "#591154",
        "PURPLEST": "#260126",
    },
    "greens": {
        "GRASS_GREEN":  "#5DC400",
        "SLOW_GREEN":   "#a1d4ca",
        "JUST_GREEN":   "#4BAE6A",
        "LUXUARY_GREEN":"#275036",
        "ULTRA_GREEN":  "#52FF94",
    },
}

gray_cmap  = viz.give_colormaps()["bw_hb"]
bone_white = COLORS["neutrals"]["BONE_WHITE"]
half_black = COLORS["neutrals"]["HALF_BLACK"]

# ==========================================
# 2-D morphospace gradient corners
# ==========================================

CORNERS_OF_2D_SPACE = {
    "HEX_BOTTOM_LEFT":  "#5D5C55",
    "HEX_BOTTOM_RIGHT": "#2C7D8F",
    "HEX_TOP_LEFT":     "#E5E4E4",
    "HEX_TOP_RIGHT":    "#A3FFFF",
}

# ==========================================
# Dataset colors and labels
# ==========================================

COLOR_SCHEME = {
    "hcp_schaefer_100_dataset_gnm":              "#232324",
    "hcp_schaefer_100_dataset":                  "#4BAE6A",
    "kaysons_generated_networks_diffusion":       "#F7BE18",
    "kaysons_generated_networks_propagation":     "#262F3F",
    "kaysons_generated_networks_routing":         "#6E3AA3",
    "kaysons_generated_networks_topology":        "#394D73",
    "ring_lattice_networks":                      "#1a1f1f",
    "erdos_renyi_networks":                       "#B8B8B8",
    "suarez_MaMI_dataset":                        "#799372",
    "lexis_data_young":                           "#BD3B1A",
    "lexis_data_aging":                           "#5E1E0C",
    "lexis_data_developing":                      "#C74800",
    "lexis_data_developing_consensus_per_age_1_year": "#A6587C",
    "lexis_data_young_consensus_per_age_1_year":      "#5DC400",
    "lexis_data_aging_consensus_per_age_1_year":      "#E8D43C",
    "lexis_data_all_consensus_per_age_1_year":        "#4BAE6A",
    "lexis_data_all_consensus_per_age_2_year":        "#4BAE6A",
}

# NOTE: 00_1_morphospace_pca.ipynb uses "Developing" for lexis_data_developing;
#       config uses the standard abbreviation "HCP-D".  Align notebooks if needed.
LABEL_MAP = {
    "hcp_schaefer_100_dataset_gnm":           "HCP (GNM)",
    "hcp_schaefer_100_dataset":               "HCP (Empirical)",
    "kaysons_generated_networks_diffusion":   "Diffusion",
    "kaysons_generated_networks_propagation": "Propagation",
    "kaysons_generated_networks_routing":     "Routing",
    "kaysons_generated_networks_resistance":  "Resistance",
    "kaysons_generated_networks_topology":    "Topology",
    "ring_lattice_networks":                  "Minimum-Wiring Network", # Ring Lattice",
    "erdos_renyi_networks":                   "Erdős-Rényi",
    "suarez_MaMI_dataset":                    "MaMI",
    "lexis_data_young":                       "Young",
    "lexis_data_aging":                       "Aging",
    "lexis_data_developing":                  "HCP-D",
    "lexis_data_developing_consensus_per_age_1_year": "HCP-D (Consensus, 1 Year)",
    "lexis_data_young_consensus_per_age_1_year":      "Young (Consensus, 1 Year)",
    "lexis_data_aging_consensus_per_age_1_year":      "Aging (Consensus, 1 Year)",
    "lexis_data_all_consensus_per_age_1_year":        "All (Consensus, 1 Year)",
    "lexis_data_all_consensus_per_age_2_year":        "All (Consensus, 2 Year)",
}

emp_dataset_and_experiment_pairs = {
    "hcp_schaefer_100_dataset_gnm":           "11_mst_2500_animal_0",
    "hcp_schaefer_100_dataset":               "05_mst_animal_0_compared_with_hcp_schaefer_100",
    "kaysons_generated_networks_diffusion":   "05_mst_animal_0_compared_with_diffusion",
    "kaysons_generated_networks_propagation": "05_mst_animal_0_compared_with_propagation",
    "kaysons_generated_networks_routing":     "05_mst_animal_0_compared_with_routing",
    "kaysons_generated_networks_topology":    "05_mst_animal_0_compared_with_topology",
    "ring_lattice_networks":                  "05_mst_animal_0_compared_with_ring_lattice_networks",
    "erdos_renyi_networks":                   "05_mst_animal_0_compared_with_erdos_renyi_networks",
    "suarez_MaMI_dataset":                    "05_mst_animal_0_compared_with_mami",
    "lexis_data_developing":                  "05_mst_animal_0_compared_with_lexis_data_developing",
    "lexis_data_young":                       "05_mst_animal_0_compared_with_lexis_data_young",
    "lexis_data_aging":                       "05_mst_animal_0_compared_with_lexis_data_aging",
    "lexis_data_developing_consensus_per_age_1_year": "00_pca",
    "lexis_data_young_consensus_per_age_1_year":      "00_pca",
    "lexis_data_aging_consensus_per_age_1_year":      "00_pca",
    "lexis_data_all_consensus_per_age_1_year":        "00_pca",
    "lexis_data_all_consensus_per_age_2_year":        "00_pca",
}

# ==========================================
# Feature clusters (the 6-category taxonomy)
# ==========================================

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
        "participation_coefficient_pc_frac_connector",  # connector hubs
        "nct_control_std",  # controllability heterogeneity
    ],
    "Segregation": [
        "modularity",
        "omega",
        "directed_simplices_count",
        "directed_simplices_max_size",
        "participation_coefficient_n_communities",
        "participation_coefficient_pc_std",
    ],
    # ---- bridges to capability (emergent, not mechanisms) ----
    "Communication": [
        "global_efficiency",  # routing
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

CHOSEN_CLUSTER_PROPERTIES = {col for cols in CHOSEN_CLUSTERS.values() for col in cols}

CATEGORY_COLOURS = {
    # adaptive goals
    "Economy":          "#022FE6",
    "Capability":       "#0E7902",
    "Robustness":       "#8D5853",
    # architectural mechanisms
    "Reach":            "#56B4E9",
    "Centralization":   "#E08DCD",
    "Segregation":      "#413F4B",
    # bridges to capability
    "Communication":    "#D4A550",
    "Near-criticality": "#621ACC",
}

CATEGORY_ORDER = list(CHOSEN_CLUSTERS.keys())

# ==========================================
# Three-level taxonomy ("Option C", locked 2026-06-17)
# ==========================================
# Three adaptive goals (intrinsic value; selection targets these directly):
#   economy (be cheap), capability (be able), robustness (be durable).
# Three architectural mechanisms (structural knobs; instrumental, no intrinsic value):
#   Reach, Centralization, Segregation.
# Two bridges (emergent structure->capability outputs; NOT mechanisms):
#   Communication (signalling), Near-criticality (dynamical).
GOAL_CATEGORIES      = ["Economy", "Capability", "Robustness"]
MECHANISM_CATEGORIES = ["Reach", "Centralization", "Segregation"]
BRIDGE_CATEGORIES    = ["Communication", "Near-criticality"]
# Backwards-compat alias (old name used by some scripts):
OBJECTIVE_CATEGORIES = GOAL_CATEGORIES

# property -> category (authoritative, derived from CHOSEN_CLUSTERS)
PROPERTY_TO_CATEGORY = {col: cat for cat, cols in CHOSEN_CLUSTERS.items() for col in cols}

# ==========================================
# Property display names
# ==========================================

PROPERTY_NAMES = {
    "algebraic_connectivity_fiedler_bipartition_balance": "Fiedler Bipartition Balance",
    "algebraic_connectivity_fiedler_value":               "Fiedler Value",
    "algebraic_connectivity_fiedler_value_norm":          "Fiedler Value (Normalized)",
    "algebraic_connectivity_laplacian_spectral_gap":      "Laplacian Spectral Gap",
    "algebraic_connectivity_nx":                          "Algebraic Connectivity",
    "avg_clustering":                                     "Clustering",
    "avg_communicability":                                "Communicability",
    "avg_edge_distance":                                  "Average Edge Distance",
    "char_path_length":                                   "Characteristic Path Length",
    "community_synchronization_vulnerability_n_communities": "Sync. Vulnerability: N Communities",
    "community_synchronization_vulnerability_value":      "Synchronization Vulnerability",
    "computational_capacity_cross_capacity_total":        "Cross Capacity",
    "computational_capacity_cubic_capacity_total":        "Cubic Capacity",
    "computational_capacity_lyapunov_exponent":           "Lyapunov Exponent",
    "computational_capacity_memory_capacity_total":       "Memory Capacity",
    "computational_capacity_memory_nonlinear_ratio":      "Memory to Nonlinear Ratio",
    "computational_capacity_memory_timescale":            "Memory Timescale",
    "computational_capacity_nonlinear_capacity_total":    "Nonlinear Capacity",
    "computational_capacity_separation_ratio":            "Separation Ratio",
    "computational_capacity_state_dimensionality":        "State Dimensionality",
    "computational_capacity_state_entropy":               "State Entropy",
    "computational_capacity_state_rank":                  "State Rank",
    "computational_capacity_total_capacity":              "Total Computational Capacity",
    "degree_assortativity":                               "Degree Assortativity",
    "degree_gini":                                        "Degree Gini Coefficient",
    "departure_from_normality_schur":                     "Departure from Normality",
    "diffusion_efficiency":                               "Diffusion Efficiency",
    "directed_simplices_count":                           "Directed Simplices Count",
    "directed_simplices_max_size":                        "Directed Simplices Max Size",
    "effective_dimensionality":                           "Effective Dimensionality",
    "energy":                                             "Energy",
    "eta":                                                r"$\eta$",
    "gamma":                                              r"$\gamma$",
    "global_efficiency":                                  "Global Efficiency",
    "gromov_hyperbolicity":                               "Gromov Hyperbolicity",
    "ipc_ipc_deg1_mean":                                  "IPC: Deg 1 (Mean)",
    "ipc_ipc_deg1_std":                                   "IPC: Deg 1 (Std)",
    "ipc_ipc_deg2_mean":                                  "IPC: Deg 2 (Mean)",
    "ipc_ipc_deg2_std":                                   "IPC: Deg 2 (Std)",
    "ipc_ipc_total_mean":                                 "IPC: Total (Mean)", 
    "kernel_rank_max":                                    "Kernel Rank (Max)",
    "kernel_rank_phase_diff_of_lambda_max_and_2nd":       "Kernel Rank: Phase Diff (λ_max vs 2nd)",
    "kernel_rank_thresholded_and_summed_0.01":            "Kernel Rank (Thresholded, 0.01)",
    "kuramoto_averaged_synchronization_r_final":          "Kuramoto Avg. Sync. r (Final)",
    "kuramoto_averaged_synchronization_r_mean":           "Kuramoto Avg. Sync. r (Mean)",
    "kuramoto_averaged_synchronization_r_mean_se":        "Kuramoto Avg. Sync. r (Mean SE)",
    "kuramoto_averaged_synchronization_r_std":            "Kuramoto Avg. Sync. r (Std)",
    "kuramoto_averaged_synchronization_r_std_se":         "Kuramoto Avg. Sync. r (Std SE)",
    "kuramoto_synchronization_r_final":                   "Kuramoto Sync. r (Final)",
    "kuramoto_synchronization_r_mean":                    "Kuramoto Sync. r (Mean)",
    "kuramoto_synchronization_r_std":                     "Kuramoto Sync. r (Std)",
    "local_efficiency_stats_max":                         "Local Eff. (Max)",
    "local_efficiency_stats_mean":                        "Local Eff. (Mean)",
    "local_efficiency_stats_min":                         "Local Eff. (Min)",
    "local_efficiency_stats_std":                         "Local Eff. (Std)",
    "betweenness_centrality_stats_gini":                  "Betweenness Centrality (Gini)",
    "betweenness_centrality_stats_max":                   "Betweenness Centrality (Max)",
    "betweenness_centrality_stats_mean":                  "Betweenness Centrality (Mean)",
    "betweenness_centrality_stats_std":                   "Betweenness Centrality (Std)",
    "mc_input_scaling_0_1_mc_mean":                       "MC Input Scaling 0.1 (Mean)",
    "mc_input_scaling_0_1_mc_std":                        "MC Input Scaling 0.1 (Std)",
    "mc_nonlinear_input_scaling_0_1_mc_mean":             "MC Non-Linear Input Scaling 0.1 (Mean)",
    "mc_nonlinear_input_scaling_0_1_mc_std":              "MC Non-Linear Input Scaling 0.1 (Std)",
    "mc_lin_cut40":                                       "MC Linear Cut 40",
    "mc_nonlin_cut40":                                    "MC Non-Linear Cut 40",
    **{f"mc_{i}": f"MC (Lag {i})" for i in range(1, 50)},
    "mc_mean":                                            "MC (Mean)",
    "mc_std":                                             "MC (Std)",
    "mc_nonlinear_original_mc_mean":                      "Non-Linear (Mean)",
    "mc_nonlinear_original_mc_std":                       "Non-Linear (Std)",
    "neurogym_perceptual_decision_accuracy_mean":         "Perceptual Decision (Mean Acc.)",
    "neurogym_perceptual_decision_accuracy_std":          "Perceptual Decision (Acc. Std)",
    "neurogym_perceptual_decision_accuracy_max":          "Perceptual Decision (Max Acc.)",
    "neurogym_delay_comparison_accuracy_mean":            "Delay Comparison (Mean Acc.)",
    "neurogym_delay_comparison_accuracy_std":             "Delay Comparison (Acc. Std)",
    "neurogym_delay_comparison_accuracy_max":             "Delay Comparison (Max Acc.)",
    "modularity":                                         "Modularity",
    "nct_control_avg":                                    "NCT: Average Controllability",
    "nct_control_max":                                    "NCT: Max Controllability",
    "nct_control_n_nodes_10_percent":                     "NCT: N Nodes (Top 10%)",
    "nct_control_n_nodes_50_percent":                     "NCT: N Nodes (Top 50%)",
    "nct_control_n_nodes_90_percent":                     "NCT: N Nodes (Top 90%)",
    "nct_control_std":                                    "NCT: Controllability Std",
    "nct_energies_max":                                   "NCT: Max Control Energy",
    "nct_energies_n_nodes_10_percent":                    "NCT: Energy N Nodes (Top 10%)",
    "nct_energies_n_nodes_50_percent":                    "NCT: Energy N Nodes (Top 50%)",
    "nct_energies_n_nodes_90_percent":                    "NCT: Energy N Nodes (Top 90%)",
    "nct_energies_std":                                   "NCT: Control Energy Std",
    "nct_energies_total":                                 "NCT: Total Control Energy",
    "ollivier_ricci_curvature_orc_frac_neg":              "Ollivier-Ricci Curvature: Fraction Negative",
    "ollivier_ricci_curvature_orc_max":                   "Ollivier-Ricci Curvature: Max",
    "ollivier_ricci_curvature_orc_mean":                  "Ollivier-Ricci Curvature: Mean",
    "ollivier_ricci_curvature_orc_median":                "Ollivier-Ricci Curvature: Median",
    "ollivier_ricci_curvature_orc_min":                   "Ollivier-Ricci Curvature: Min",
    "ollivier_ricci_curvature_orc_skewness":              "Ollivier-Ricci Curvature: Skewness",
    "ollivier_ricci_curvature_orc_std":                   "Ollivier-Ricci Curvature: Std",
    "omega":                                              "Omega (Small-World Index)",
    "participation_coefficient_n_communities":            "Participation Coeff.: N Communities",
    "participation_coefficient_n_communities_further":    "Participation Coeff.: N Communities ",
    "participation_coefficient_pc_frac_connector":        "Participation Coeff.: Fraction Connector Hubs",
    "participation_coefficient_pc_frac_connector_further":"Participation Coeff.: Fraction Connector Hubs ",
    "participation_coefficient_pc_mean":                  "Participation Coeff.: Mean",
    "participation_coefficient_pc_mean_further":          "Participation Coeff.: Mean ",
    "participation_coefficient_pc_median":                "Participation Coeff.: Median",
    "participation_coefficient_pc_median_further":        "Participation Coeff.: Median ",
    "participation_coefficient_pc_std":                   "Participation Coeff.: Std",
    "participation_coefficient_pc_std_further":           "Participation Coeff.: Std ",
    "participation_coefficient_wmd_mean":                 "Within-Module Degree (Mean)",
    "participation_coefficient_wmd_mean_further":         "Within-Module Degree (Mean, Further)",
    "participation_coefficient_wmd_std":                  "Within-Module Degree (Std)",
    "participation_coefficient_wmd_std_further":          "Within-Module Degree (Std, Further)",
    "persistent_homology_ph_h1_entropy":                  "Persistent Homology H1: Entropy",
    "persistent_homology_ph_h1_n_features":               "Persistent Homology H1: N Features",
    "persistent_homology_ph_h1_persistence_mean":         "Persistent Homology H1: Mean Persistence",
    "persistent_homology_ph_total_persistence":           "Persistent Homology: Total Persistence",
    "propagation_efficiency":                             "Propagation Efficiency",
    "proportion_long_range_connections_0.1":   r"$f_{{\rm LR\,(10\%)}}$",
    "proportion_long_range_connections_0.3":   r"$f_{{\rm LR\,(30\%)}}$",
    "proportion_long_range_connections_0.356": r"$f_{{\rm LR\,(35.6\%)}}$",
    "proportion_long_range_connections_0.365": r"$f_{{\rm LR\,(36.5\%)}}$",
    "proportion_long_range_connections_0.3956":r"$f_{{\rm LR\,(39.56\%)}}$",
    "proportion_long_range_connections_0.5":   r"$f_{{\rm LR\,(50\%)}}$",
    "repertoire_sweep_weighted_by_distances_T_critical":         "Metastability: Crit. T",
    "repertoire_sweep_weighted_by_distances_diversity_critical": "Metastability: Crit. Diversity",
    "repertoire_sweep_weighted_by_distances_size_critical":      "Metastability: Crit. Size",
    "rich_club_coefficient_rc_k_at_max":        "Rich-Club Coeff.: k at Max",
    "rich_club_coefficient_rc_max_norm":        "Rich-Club Coeff.: Max (Normalized)",
    "rich_club_coefficient_rc_mean_norm":       "Rich-Club Coeff.: Mean (Normalized)",
    "rich_club_coefficient_rc_regime_frac":     "Rich-Club Coeff.: Regime Fraction",
    "rich_club_coefficient_rc_weighted_auc":    "Rich-Club Coeff.: Weighted AUC",
    "richclub_avg_length":                      "Rich-Club: Average Path Length",
    "richclub_n_edges":                         "Rich-Club: N Edges",
    "resistance_distance_mean":                 "Resistance Distance (Mean)",
    "resistance_distance_std":                  "Resistance Distance (Std)",
    "spectral_gap":                             "Spectral Gap",
    "spectral_gap_fatemeh":                     "Spectral Gap",
    "spectral_radius":                          "Spectral Radius",
    "structural_complexity":                    "Structural Complexity",
    "synchronizability_eigenratio_eigenratio":  "Synchronizability: Eigenratio",
    "synchronizability_eigenratio_lambda_2":    "Synchronizability: λ₂ (Fiedler)",
    "synchronizability_eigenratio_lambda_N":    "Synchronizability: λ_N (Largest)",
    "targeted_attack_robustness_rob_random_auc":  "Robustness (Random, AUC)",
    "targeted_attack_robustness_rob_random_half": "Robustness: Random Attack Half",
    "targeted_attack_robustness_rob_ratio":       "Robustness: Targeted/Random Ratio",
    "targeted_attack_robustness_rob_targeted_auc":"Robustness (Targeted, AUC)",
    "targeted_attack_robustness_rob_targeted_half":"Robustness: Targeted Attack Half",
    "topological_distance_mean":                "Topological Distance (Mean)",
    "topological_distance_std":                 "Topological Distance (Std)",
    "transitivity":                             "Transitivity",
    "wiring_cost":                              "Wiring Cost",
}

# Shorter / display-optimised names used in spider/quiver/gradient plots.
# Merged with PROPERTY_NAMES (this dict wins on overlap) to give MERGED_PROPERTIES_NAMES.
SELECTED_PROPERTIES_NAMES = {
    "algebraic_connectivity_fiedler_bipartition_balance": "Fiedler Bipartition Balance",
    "algebraic_connectivity_fiedler_value":               "Fiedler Value",
    "algebraic_connectivity_fiedler_value_norm":          "Fiedler Value (Normalized)",
    "algebraic_connectivity_laplacian_spectral_gap":      "Laplacian Spectral Gap",
    "algebraic_connectivity_nx":                          "Algebraic Connectivity",
    "avg_clustering":                                     "Clustering",
    "avg_communicability":                                "Communicability",
    "avg_edge_distance":                                  "Edge Distance (Mean)",
    "char_path_length":                                   "Char. Path Length",
    "community_synchronization_vulnerability_n_communities": "Number Communities",
    "departure_from_normality_schur":                     "Departure from Normality",
    "diffusion_efficiency":                               "Diffusion Eff.",
    "directed_simplices_count":                           "Directed Simplices Count",
    "directed_simplices_max_size":                        "Directed Simplices Max Size",
    "effective_dimensionality":                           "Effective Dimensionality",
    "global_efficiency":                                  "Global Efficiency",
    "ipc_ipc_deg1_mean":                                  "MC Linear",
    "ipc_ipc_deg2_mean":                                  "MC Non-Linear",
    "mc_input_scaling_0_1_mc_mean":                       "MC Linear",
    "mc_nonlinear_input_scaling_0_1_mc_mean":             "MC Non-Linear",
    "modularity":                                         "Modularity",
    "nct_control_std":                                    "Controllability (std)",
    "ollivier_ricci_curvature_orc_frac_neg":              "ORC (fraction negative)",
    "ollivier_ricci_curvature_orc_max":                   "ORC (max)",
    "ollivier_ricci_curvature_orc_mean":                  "ORC (mean)",
    "ollivier_ricci_curvature_orc_median":                "ORC (median)",
    "ollivier_ricci_curvature_orc_min":                   "ORC (min)",
    "ollivier_ricci_curvature_orc_skewness":              "ORC (skewness)",
    "ollivier_ricci_curvature_orc_std":                   "ORC (std)",
    "omega":                                              "Omega",
    "participation_coefficient_n_communities":            "N Communities",
    "participation_coefficient_n_communities_further":    "N Communities",
    "participation_coefficient_pc_frac_connector":        "Fraction Connector Hubs",
    "participation_coefficient_pc_frac_connector_further":"Fraction Connector Hubs",
    "participation_coefficient_pc_mean":                  "Participation Coeff. (mean)",
    "participation_coefficient_pc_mean_further":          "Participation Coeff. (mean)",
    "participation_coefficient_pc_median":                "Participation Coeff. (median)",
    "participation_coefficient_pc_median_further":        "Participation Coeff. (median)",
    "participation_coefficient_pc_std":                   "Participation Coeff. (std)",
    "participation_coefficient_pc_std_further":           "Participation Coeff. (std)",
    "participation_coefficient_wmd_mean":                 "Within-Module Degree (mean)",
    "participation_coefficient_wmd_mean_further":         "Within-Module Degree (mean, further)",
    "participation_coefficient_wmd_std":                  "Within-Module Degree (std)",
    "participation_coefficient_wmd_std_further":          "Within-Module Degree (std, further)",
    "persistent_homology_ph_h1_entropy":                  "Persistent Homology H1: Entropy",
    "persistent_homology_ph_h1_n_features":               "Persistent Homology H1: N Features",
    "persistent_homology_ph_h1_persistence_mean":         "Persistent Homology H1: Mean Persistence",
    "persistent_homology_ph_total_persistence":           "Persistent Homology: Total Persistence",
    "propagation_efficiency":                             "Propagation Eff.",
    "proportion_long_range_connections_0.3956":           r"$f_{{\rm LR\,(39.56\%)}}$",
    "repertoire_sweep_weighted_by_distances_T_critical":         "Metastability (critical T)",
    "repertoire_sweep_weighted_by_distances_diversity_critical": "Metastability (critical diversity)",
    "repertoire_sweep_weighted_by_distances_size_critical":      "Metastability (critical size)",
    "rich_club_coefficient_rc_k_at_max":        "Rich-Club Coeff.: k at Max",
    "rich_club_coefficient_rc_max_norm":        "Rich-Club Coeff.: Max (Normalized)",
    "rich_club_coefficient_rc_mean_norm":       "Rich-Club Coeff.: Mean (Normalized)",
    "rich_club_coefficient_rc_regime_frac":     "Rich-Club Coeff.: Regime Fraction",
    "rich_club_coefficient_rc_weighted_auc":    "Rich-Club Coeff.: Weighted AUC",
    "richclub_avg_length":                      "Rich-Club: Average Path Length",
    "richclub_n_edges":                         "Rich-Club: N Edges",
    "spectral_gap":                             "Spectral Gap",
    "spectral_gap_fatemeh":                     "Spectral Gap",
    "spectral_radius":                          "Spectral Radius",
    "structural_complexity":                    "Structural Complexity",
    "synchronizability_eigenratio_eigenratio":  "Synchronizability: Eigenratio",
    "synchronizability_eigenratio_lambda_2":    "Synchronizability: λ₂ (Fiedler)",
    "synchronizability_eigenratio_lambda_N":    "Synchronizability: λ_N (Largest)",
    "targeted_attack_robustness_rob_random_auc":  "Robustness (Random)",
    "targeted_attack_robustness_rob_random_half": "Robustness: Random Attack Half",
    "targeted_attack_robustness_rob_ratio":       "Robustness: Targeted/Random Ratio",
    "targeted_attack_robustness_rob_targeted_auc":"Robustness (Targeted)",
    "targeted_attack_robustness_rob_targeted_half":"Robustness: Targeted Attack Half",
    "topological_distance_mean":                "Topological Distance (Mean)",
    "topological_distance_std":                 "Topological Distance (Std)",
    "transitivity":                             "Transitivity",
    "wiring_cost":                              "Wiring Cost",
    "kuramoto_synchronization_r_std":           "Kuramoto Sync. r (Std)",
    "kuramoto_averaged_synchronization_r_final":"Kuramoto Avg. Sync. r (Final)",
    "kuramoto_averaged_synchronization_r_mean": "Kuramoto Avg. Sync. r (Mean)",
    "kuramoto_averaged_synchronization_r_mean_se":"Kuramoto Avg. Sync. r (Mean SE)",
    "kuramoto_averaged_synchronization_r_std":  "Kuramoto Avg. Sync. r (Std)",
    "kuramoto_averaged_synchronization_r_std_se":"Kuramoto Avg. Sync. r (Std SE)",
}

MERGED_PROPERTIES_NAMES = {**PROPERTY_NAMES, **SELECTED_PROPERTIES_NAMES}
