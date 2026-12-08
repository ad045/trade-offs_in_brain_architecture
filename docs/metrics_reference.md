# Network Metrics Reference

Complete reference for the 60 network metrics used in the connectome comparison pipeline.

---

## Key files

| File | Purpose |
|------|---------|
| `metrics_overview.csv` | 60 rows × 17 cols — documentation table for all metrics |
| `metrics_descriptions.tex` | LaTeX paragraphs + `\citep{}` + verbatim quote for all 60 metrics |
| `config_selected_properties.py` | Python lists of exact DataFrame column names (`ALL_RECOMMENDED_FEATURES`, `PCA_FEATURES`) |
| `src/analysis/metric_calculators.py` | Four calculator classes; each has `implemented_metrics` set and `calculate_metric()` |
| `src/analysis/evaluate_further_metrics_utils.py` | Pipeline that loops over networks and calls calculators; stores results in CSVs |
| `src/analysis/structural_measures.py` | Static metric implementations |
| `src/analysis/dynamic_measures.py` | Dynamic metric implementations |
| `src/analysis/computational_capacity_measures.py` | Computational metric implementations |
| `src/analysis/further_measures.py` | Further metric implementations (ORC, rich-club, PC, PH, robustness, AC, BC, LE, IPC) |

---

## CSV column schema (`metrics_overview.csv`)

`metric_name` · `category` · `code_location` · `how_computed_in_code` · `statistical_features_extracted` · `scientific_source` · `library_used` · `library_call_correct` · `why_useful` · `latex_formula` · `implementation_correct` · `redundant_features` · `duplicates_with` · `notes` · `pca_include` · `pca_include_reason` · `recommended_features`

---

## Column naming convention (output DataFrames)

```python
# In evaluate_further_metrics_utils.py line 421–426:
if isinstance(result, dict):
    for key, value in result.items():
        results[category][f"{metric}_{key}"] = value   # → metric_key
else:
    results[category][metric] = result                 # → metric
```

**Scalar return** → column = `metric_name`  
**Dict return** → column = `metric_name_key`

---

## All 60 metrics

### Static (17)

| metric_name | recommended column(s) | PCA |
|---|---|---|
| density | `density` | ✗ |
| avg_clustering | `avg_clustering` | ✓ |
| avg_degree | `avg_degree` | ✗ |
| degree_assortativity | `degree_assortativity` | ✓ |
| modularity | `modularity` | ✓ |
| characteristic_path_length | `characteristic_path_length` | ✗ |
| transitivity | `transitivity` | ✗ |
| wiring_cost | `wiring_cost` | ✓ |
| shortest_path_distance | *(returns raw N×N matrix — unusable as scalar)* | ✗ |
| structural_complexity | `structural_complexity` | ✓ |
| n_connected_components | `n_connected_components` | ✗ |
| omega | `omega` | ✗ |
| topological_distance | `topological_distance_mean` | ✗ |
| resistance_distance | `resistance_distance_mean` | ✓ |
| degree_gini | `degree_gini` | ✓ |
| proportion_long_range_connections | `proportion_long_range_connections_0.5` | ✗ |
| directed_simplices | `directed_simplices_count` | ✓ |

**Notes:**
- `density`, `avg_degree` are constant at fixed-density experiments → uninformative
- `characteristic_path_length` ≈ 1/`global_efficiency` → redundant with it
- `transitivity` ≈ `avg_clustering` → redundant
- `proportion_long_range_connections` keys are stringified floats: `'0.1'`, `'0.3'`, `'0.3956'`, `'0.5'`
- `directed_simplices` dict keys: `count`, `max_size`
- `topological_distance` / `resistance_distance` dict keys: `mean`, `std`

### Dynamic (17)

| metric_name | recommended column(s) | PCA |
|---|---|---|
| spectral_radius | `spectral_radius` | ✓ |
| spectral_gap | `spectral_gap` | ✓ |
| spectral_gap_fatemeh | `spectral_gap_fatemeh` | ✗ |
| global_efficiency | `global_efficiency` | ✓ |
| diffusion_efficiency | `diffusion_efficiency` | ✗ |
| propagation_efficiency | `propagation_efficiency` | ✗ |
| nct_control | `nct_control_avg`, `nct_control_std` | ✓ |
| nct_energies | `nct_energies_total`, `nct_energies_std` | ✗ |
| novel_metastability | `novel_metastability_optimal_value` | ✓ |
| synchronizability_eigenratio | `synchronizability_eigenratio_eigenratio` | ✓ |
| algebraic_connectivity_nx | `algebraic_connectivity_nx` | ✗ |
| kuramoto_synchronization | `kuramoto_synchronization_r_mean`, `kuramoto_synchronization_r_std` | ✗ |
| kuramoto_averaged_synchronization | `kuramoto_averaged_synchronization_r_mean`, `kuramoto_averaged_synchronization_r_std` | ✗ |
| community_synchronization_vulnerability | `community_synchronization_vulnerability_value` | ✓ |
| participation_coefficient_dynamic | `participation_coefficient_dynamic_mean` | ✗ |
| departure_from_normality | `departure_from_normality` | ✗ |
| departure_from_normality_schur | `departure_from_normality_schur` | ✓ |

**Notes:**
- `spectral_gap_fatemeh` is exact duplicate of `spectral_gap`
- `algebraic_connectivity_nx` = `synchronizability_eigenratio_lambda_2` → duplicate
- `nct_control` dict keys: `avg`, `std`, `max`, `n_nodes_90_percent`, `n_nodes_50_percent`, `n_nodes_10_percent`
- `nct_energies` dict keys: `total`, `std`, `max`, `n_nodes_90_percent`, `n_nodes_50_percent`, `n_nodes_10_percent`
- `novel_metastability` dict keys: `optimal_K`, `optimal_value`, `history`
- `synchronizability_eigenratio` dict keys: `eigenratio`, `lambda_2`, `lambda_N`
- `kuramoto_*` dict keys: `r_final`, `r_mean`, `r_std` (+ `r_mean_se`, `r_std_se` for averaged version)
- `community_synchronization_vulnerability` dict keys: `value`, `n_communities`
- `participation_coefficient_dynamic` dict keys: `mean`, `std`

### Computational (16)

| metric_name | recommended column(s) | PCA |
|---|---|---|
| kernel_rank | `kernel_rank_thresholded_and_summed_0.01` | ✗ |
| kernel_rank_fatemeh | `kernel_rank_fatemeh` | ✗ |
| effective_dimensionality | `effective_dimensionality` | ✓ |
| multifunctionality | `multifunctionality` | ✗ |
| computational_capacity | `computational_capacity_memory_capacity_total`, `computational_capacity_nonlinear_capacity_total`, `computational_capacity_total_capacity` | ✗ |
| computational_capacity_notebook | `computational_capacity_notebook_memory_capacity_total_notebook`, `computational_capacity_notebook_nonlinear_capacity_total_notebook` | ✗ |
| computational_capacity_notebook_damicelli | `computational_capacity_notebook_damicelli_memory_capacity_total_notebook`, `computational_capacity_notebook_damicelli_nonlinear_capacity_total_notebook` | ✗ |
| computational_capacity_supplementary_kayson | `computational_capacity_supplementary_kayson_mc_mean`, `computational_capacity_supplementary_kayson_mc_nonlinear_mean` | ✓ |
| mc_original | `mc_original_mc_mean` | ✗ |
| mc_nonlinear_original | `mc_nonlinear_original_mc_mean` | ✗ |
| mc_lin_cut40 | `mc_lin_cut40_mc_mean` | ✗ |
| mc_nonlin_cut40 | `mc_nonlin_cut40_mc_mean` | ✗ |
| mc_input_scaling_0_1 | `mc_input_scaling_0_1_mc_mean` | ✗ |
| mc_nonlinear_input_scaling_0_1 | `mc_nonlinear_input_scaling_0_1_mc_mean` | ✗ |
| repertoire_sweep_weighted_by_distances | `repertoire_sweep_weighted_by_distances_size_critical`, `repertoire_sweep_weighted_by_distances_diversity_critical` | ✓ |
| ipc | `ipc_ipc_total_mean`, `ipc_ipc_nonlinear_mean` | ✓ |

**Notes:**
- `kernel_rank` dict keys: `thresholded_and_summed_0.01`, `max`, `phase_of_lambda_max`, `phase_diff_of_lambda_max_and_2nd`
- `computational_capacity` dict keys: `memory_capacity_total`, `nonlinear_capacity_total`, `cross_capacity_total`, `memory_nonlinear_ratio`, `total_capacity`, `state_dimensionality`, `state_entropy`, `state_rank`, `separation_ratio`, `lyapunov_exponent`
- `computational_capacity_notebook` dict keys: `memory_capacity_total_notebook`, `nonlinear_capacity_total_notebook`, `memory_capacity_profile_notebook` (array), `nonlinear_capacity_profile_notebook` (array)
- `computational_capacity_supplementary_kayson` dict keys: `mc_mean`, `mc_std`, `mc_nonlinear_mean`, `mc_nonlinear_std`, `mc_0`…`mc_49`, `mc_nonlin_0`…`mc_nonlin_49`
- `ipc` dict keys already prefixed with `ipc_`, so columns become `ipc_ipc_total_mean`, `ipc_ipc_nonlinear_mean`, `ipc_ipc_linear_mean`, `ipc_ipc_deg1_mean`, `ipc_ipc_deg2_mean`, `ipc_ipc_deg3_mean`, `ipc_ipc_deg{d}_std`, `ipc_ipc_linear_lag_0`…`ipc_ipc_linear_lag_39`
- `repertoire_sweep_weighted_by_distances` dict keys: `T_critical`, `size_critical`, `diversity_critical`, `T_vec` (array), `sizes` (array), `diversities` (array)
- All MC variants (`mc_original`, `mc_lin_cut40`, `mc_input_scaling_0_1`, nonlinear counterparts) return `mc_mean`, `mc_std`, plus per-lag values

### Further (10)

| metric_name | recommended column(s) | PCA |
|---|---|---|
| ollivier_ricci_curvature | `ollivier_ricci_curvature_orc_mean`, `ollivier_ricci_curvature_orc_std`, `ollivier_ricci_curvature_orc_frac_neg` | ✓ |
| rich_club_coefficient | `rich_club_coefficient_rc_weighted_auc`, `rich_club_coefficient_rc_max_norm` | ✓ |
| participation_coefficient_further | `participation_coefficient_further_pc_mean`, `participation_coefficient_further_pc_frac_connector` | ✓ |
| persistent_homology | `persistent_homology_ph_h1_persistence_mean`, `persistent_homology_ph_h1_entropy` | ✓ |
| targeted_attack_robustness | `targeted_attack_robustness_rob_ratio` | ✓ |
| algebraic_connectivity_further | `algebraic_connectivity_further_fiedler_value_norm`, `algebraic_connectivity_further_laplacian_spectral_gap` | ✗ |
| basic_measures | `basic_measures_avg_communicability` | ✗ |
| gromov_hyperbolicity | `gromov_hyperbolicity` *(scalar)* | ✗ |
| betweenness_centrality_stats | `betweenness_centrality_stats_mean`, `betweenness_centrality_stats_gini` | ✓ |
| local_efficiency_stats | `local_efficiency_stats_mean` | ✓ |

**Notes:**
- `ollivier_ricci_curvature` dict keys: `orc_mean`, `orc_std`, `orc_min`, `orc_max`, `orc_median`, `orc_skewness`, `orc_frac_neg`
- `rich_club_coefficient` dict keys: `rc_max_norm`, `rc_k_at_max`, `rc_mean_norm`, `rc_weighted_auc`, `rc_regime_frac`
- `participation_coefficient_further` dict keys: `pc_mean`, `pc_std`, `pc_median`, `pc_frac_connector`, `wmd_mean`, `wmd_std`, `n_communities`
- `persistent_homology` dict keys: `ph_h0_n_features`, `ph_h0_persistence_mean`, `ph_h0_persistence_std`, `ph_h0_entropy`, `ph_h1_n_features`, `ph_h1_persistence_mean`, `ph_h1_persistence_std`, `ph_h1_entropy`, `ph_total_persistence`
- `targeted_attack_robustness` dict keys: `rob_targeted_auc`, `rob_random_auc`, `rob_ratio`, `rob_targeted_half`, `rob_random_half`
- `algebraic_connectivity_further` dict keys: `fiedler_value`, `fiedler_value_norm`, `laplacian_spectral_gap`, `fiedler_bipartition_balance`
- `betweenness_centrality_stats` dict keys: `mean`, `std`, `max`, `gini`
- `local_efficiency_stats` dict keys: `mean`, `std`, `min`, `max`
- `basic_measures` wraps `analyze_connectomes()` and returns many keys that are already computed elsewhere; `avg_communicability` is the only unique one
- `gromov_hyperbolicity` requires SageMath (BCCM algorithm); returns a single scalar

---

## PCA feature list (34 features)

Defined in `config_selected_properties.py` as `PCA_FEATURES`. Selection excludes:
- Constants at fixed density (`density`, `avg_degree`)
- Near-duplicates (`spectral_gap_fatemeh`, `algebraic_connectivity_nx`, `characteristic_path_length`)
- Redundant MC variants (keep only `computational_capacity_supplementary_kayson`)

```
avg_clustering, degree_assortativity, modularity, wiring_cost, structural_complexity,
resistance_distance_mean, degree_gini, directed_simplices_count,
spectral_radius, spectral_gap, global_efficiency,
nct_control_avg, nct_control_std, novel_metastability_optimal_value,
synchronizability_eigenratio_eigenratio, community_synchronization_vulnerability_value,
departure_from_normality_schur,
effective_dimensionality,
computational_capacity_supplementary_kayson_mc_mean,
computational_capacity_supplementary_kayson_mc_nonlinear_mean,
repertoire_sweep_weighted_by_distances_size_critical,
repertoire_sweep_weighted_by_distances_diversity_critical,
ipc_ipc_total_mean, ipc_ipc_nonlinear_mean,
ollivier_ricci_curvature_orc_mean, ollivier_ricci_curvature_orc_frac_neg,
rich_club_coefficient_rc_weighted_auc,
participation_coefficient_further_pc_mean,
persistent_homology_ph_h1_persistence_mean,
targeted_attack_robustness_rob_ratio,
betweenness_centrality_stats_mean, betweenness_centrality_stats_gini,
local_efficiency_stats_mean
```

---

## LaTeX citation keys used in `metrics_descriptions.tex`

| Key | Paper |
|-----|-------|
| `watts_1998_collective` | Watts & Strogatz 1998 (small-world) |
| `rubinov_2010_complex` | Rubinov & Sporns 2010 (Brain Connectivity Toolbox) |
| `bullmore_2009_complex` | Bullmore & Sporns 2009 (complex brain networks review) |
| `bullmore_2012_economy` | Bullmore & Sporns 2012 (economy/wiring cost) |
| `latora_2001_efficient` | Latora & Marchiori 2001 (global/local efficiency) |
| `girvan_2002_community` | Girvan & Newman 2002 (modularity / community detection) |
| `guimera_2005_functional` | Guimerà & Amaral 2005 (participation coefficient) |
| `haimovici_2013_brain` | Haimovici et al. 2013 (critical dynamics / Ising model) |
| `dambre_2012_information` | Dambre et al. 2012 (IPC / information processing capacity) |
| `ni_2019_community` | Ni et al. 2019 (Ollivier-Ricci curvature / community detection) |
| `gu_2015_controllability` | Gu et al. 2015 (network control theory / average controllability) |
| `estrada_2008_communicability` | Estrada & Hatano 2008 (communicability) |
| `busing_2010_connectivity` | Büsing et al. 2010 (connectivity and dynamics in recurrent nets) |
| `jaeger_2001_short` | Jaeger 2001 (echo state networks / memory capacity) |
| `tognoli_2014_metastable` | Tognoli & Kelso 2014 (metastability in the brain) |
| `monnig_2017_resistance` | Mönnig & Guillemot 2017 (resistance distance) |
| `giusti_2016_twos` | Giusti et al. 2016 (clique topology / persistent homology in neural data) |
| `artime_2024_robustness` | Artime et al. 2024 (robustness of complex networks) |
| `damicelli_2022_braina` | Damicelli et al. 2022 (brain-inspired reservoir computing) |
| `avena-koenigsberger_2018_communication` | Avena-Koenigsberger et al. 2018 (communication in brain networks) |
| `avena-koenigsberger_2019_spectrum` | Avena-Koenigsberger et al. 2019 (spectrum / propagation) |
| `farkas_2016_computationala` | Farkas et al. 2016 (computational properties of networks) |
| `mousley_2025_topological` | Mousley et al. 2025 (topological turning points across lifespan) |
| `mousley_2025_premature` | Mousley et al. 2025 (premature birth / neonatal connectomes) |
| `newman_2002_assortative` | Newman 2002 (assortative mixing / degree assortativity) |
| `vandenheuvel_2011_rich` | van den Heuvel & Sporns 2011 (rich-club organisation) |

---

## Obsidian vault for paper quotes

Path: `/Users/adrian/Documents/02_books/02_obsidian_neuroai_claude/papers/`  
Format: `citekey.md` files with YAML frontmatter and `> [!quote]` highlight blocks.  
Used as source of verbatim quotes in `metrics_descriptions.tex`.








