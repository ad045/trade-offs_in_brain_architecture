import numpy as np 
import networkx as nx
from pathlib import Path
import echoes

from abc import ABC, abstractmethod   

from src.analysis.kayson_utils import (compute_structural_complexity, 
                                        compute_omega, 
                                        resistance_distance, # from kayson, but changed to use distance matrix instead of coordinates. 
                                        shortest_path_distance,
                                        propagation_distance,
                                        topological_distance,
                                        check_density,
                                        calculate_wiring_cost,
                                        # calculate_endpoint_similarity,
                                        # evaluate_adjacency
                                       )     

from src.analysis.structural_measures import (
                                              calculate_modularity, 
                                              calculate_avg_degree,
                                              calculate_avg_clustering,
                                              calculate_degree_assortativity,
                                              calculate_transitivity,
                                            #   calculate_wiring_cost,  -> I'm using Kaysons 
                                              calculate_char_path_length, 
                                              calculate_degree_gini, 
                                              calculate_proportion_long_range_connections,
                                              calculate_directed_simplices
                                             )

              
from src.analysis.dynamic_measures import (
                                            spectral_radius, 
                                            spectral_gap,
                                            calculate_global_efficiency, 
                                            calculate_diffusion_efficiency, 
                                        #    average_controllability, 
                                            compute_spectral_gap_fatemeh, 
                                            calculate_nct_control, 
                                            calculate_nct_energies, 
                                            calculate_metastability, 
                                            # 
                                            compute_synchronizability_eigenratio, 
                                            algebraic_connectivity_nx,
                                            kuramoto_synchronization, 
                                            kuramoto_averaged_synchronization,
                                            community_synchronization_vulnerability,
                                            participation_coefficient, 
                                            departure_from_normality_schur
)

import src.analysis.utils_kayson_damicelli as ut

     
from src.analysis.computational_measures import (
                                                kernel_rank,
                                                effective_dimensionality,
                                                multifunctionality,
                                                compute_kernel_rank_fatemeh,
                                                )

from src.analysis.my_attempt_at_metastability import calculate_metastability as calculate_metastability_2

from src.analysis.computational_capacity_measures import (computational_capacity, 
                                                            evaluate_memory_capacities_notebook, 
                                                            evaluate_memory_capacities_notebook_damicelli,
                                                            evaluate_supplementary_kayson)

from src.analysis.further_measures import (ollivier_ricci_curvature,
                                           rich_club_coefficient,
                                           participation_coefficient,
                                           persistent_homology,
                                           targeted_attack_robustness,
                                           algebraic_connectivity,
                                           basic_measures,
                                           gromov_hyperbolicity,
                                           betweenness_centrality_stats,
                                           local_efficiency_stats)

from src.analysis.from_fatemeh import departure_from_normality # , # kernel_rank_esn, compute_spectral_gap_fatemeh
from src.analysis.from_francisco_newer import repertoire_sweep_weighted_by_distances # repertoire, repertoire_sweep,


# Cached NeuroGym task stimulus (fixed input/target stream reused for every network).
# Generated once by scripts/generate_neurogym_task_data.py. Loaded lazily and cached at
# MODULE level so each worker process loads it only once -- not per network -- and so a
# missing cache file doesn't break the other computational metrics at calculator init.
_NEUROGYM_DATA_DIR = Path(
    "/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/tasks/neurogym"
)
_neurogym_cache = {}

def _load_neurogym_task_data(prefix):
    """Load (and cache) the cached NeuroGym stream for `prefix` (e.g. 'pdm').

    Returns dict with X_train, Y_train, X_test, gt_test, meta. Raises FileNotFoundError
    with a clear hint if the generator hasn't been run yet.
    """
    if prefix in _neurogym_cache:
        return _neurogym_cache[prefix]

    required = ["X_train", "Y_train", "X_test", "gt_test"]
    paths = {k: _NEUROGYM_DATA_DIR / f"{prefix}_{k}.npy" for k in required}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"NeuroGym task cache missing {missing} in {_NEUROGYM_DATA_DIR}. "
            f"Run: python scripts/generate_neurogym_task_data.py"
        )

    meta_path = _NEUROGYM_DATA_DIR / f"{prefix}_meta.npy"
    data = {
        "X_train": np.load(paths["X_train"]),
        "Y_train": np.load(paths["Y_train"]),
        "X_test": np.load(paths["X_test"]),
        "gt_test": np.load(paths["gt_test"]),
        "meta": np.load(meta_path, allow_pickle=True).item() if meta_path.exists() else {},
    }
    _neurogym_cache[prefix] = data
    return data



class MetricCalculator(ABC):
    def __init__(self, A=None, distance_matrix=None):
        self.A = A
        self.G = nx.from_numpy_array(A) # A should be binary! 
        self.distance_matrix = distance_matrix
        self.implemented_metrics = set()  # To be defined in subclasses
    
    @abstractmethod
    def calculate_metric(self, metric_name):
        """Calculate the specified metric. Must be implemented by subclasses."""
        pass
    
    def _validate_inputs(self):
        """Common validation logic"""
        if self.A is None:
            raise ValueError("Adjacency matrix A is required")


class StaticMetricCalculator(MetricCalculator):

    def __init__(self, A=None, distance_matrix=None):
        super().__init__(A=A, distance_matrix=distance_matrix)
        self.implemented_metrics = {
            "density",
            "avg_clustering",
            "avg_degree", 
            "degree_assortativity",
            "modularity",
            "characteristic_path_length",
            "transitivity",
            "wiring_cost",
            "shortest_path_distance",
            "structural_complexity",
            "n_connected_components",
            "omega",
            "topological_distance",
            "resistance_distance", 
            "degree_gini",
            "proportion_long_range_connections",
            "directed_simplices"

        } # TODO: Check if the list is complete or if I already implemented more than that.  
    # Kayson: 
        # "density", "wiring_cost", "shortest_path_distance", "compute_structural_complexity",
        #  "n_connected_components", "omega", "topological_distance", "resistance_distance", 
        #  "propagation_distance", "propagation_efficiency"

    # nx: 
        # global_efficiency, modularity, transitivity, avg_clustering, degree_assortativity

    # Adrian:  
        # avg_degree (with nx) 
        # char_path_length (with nx) (of biggest component -> is this sensible??) 
        
    def calculate_metric(self, metric_name):
        
        # if metric_name == "density": # Kayson
        #     return nx.density(nx.from_numpy_array(self.A))
        
        if metric_name == "density":  # Kayson
            return check_density(self.A)
        
        if metric_name == "avg_clustering":  # nx
            return calculate_avg_clustering(self.G)
        
        if metric_name == "degree_assortativity":  # nx
            return calculate_degree_assortativity(self.G)

        if metric_name == "modularity":  
            return calculate_modularity(self.G)

        if metric_name == "avg_degree":  
            return calculate_avg_degree(self.G)
        
        if metric_name == "characteristic_path_length":
            return calculate_char_path_length(self.G)
        
        if metric_name == "transitivity":
            return calculate_transitivity(self.G)
        
        if metric_name == "wiring_cost":  # Kayson -> similar enough to avg_wiring_cost 
            return calculate_wiring_cost(self.A, self.distance_matrix)
        
        if metric_name == "shortest_path_distance": # Kayson
            # shortest_path_distance_matrix = shortest_path_distance(self.A)
            # return {"mean": np.nanmean(shortest_path_distance_matrix),
            #         "std": np.nanstd(shortest_path_distance_matrix)}
            return shortest_path_distance(self.A)
        
        elif metric_name == "structural_complexity": # Kayson
            return compute_structural_complexity(self.A)

        elif metric_name == "n_connected_components": # nx
            n_components = nx.number_connected_components(self.G)
            return n_components
        
        elif metric_name == "omega": # Kayson, basically average clustering
            return compute_omega(self.A)
        
        elif metric_name == "topological_distance": # Kayson
            topological_distance_matrix = topological_distance(self.A)
            return {"mean": np.nanmean(topological_distance_matrix),
                    "std": np.nanstd(topological_distance_matrix)}

        elif metric_name == "resistance_distance": # Kayson ## "diffusion_distance"
            resistance_distance_matrix = resistance_distance(self.A, self.distance_matrix)
            return {"mean": np.nanmean(resistance_distance_matrix),
                    "std": np.nanstd(resistance_distance_matrix)}

        elif metric_name == "degree_gini": 
            return calculate_degree_gini(self.A) 
        
        elif metric_name == "directed_simplices":
            return calculate_directed_simplices(self.A)
        
        elif metric_name == "proportion_long_range_connections":
            return calculate_proportion_long_range_connections(self.A, self.distance_matrix)

        else:
            raise ValueError(f"Unknown metric: {metric_name}")


# # # #     [ ] Modularity (Consensus of N Louvain from netneurotools)
# # # #     [ ] avg wiring cost (Euclidean distance)
# # # #     [ ] Rich club (with k, and looking for maximum → look for library)
# # # #     [ ] Average length
# # # #     [ ] Entropy of matrix



class DynamicMetricCalculator(MetricCalculator):
    
    def __init__(self, A=None, distance_matrix=None):
        super().__init__(A=A, distance_matrix=distance_matrix)
        self.implemented_metrics = {
            "spectral_radius",
            "spectral_gap",
            "global_efficiency",
            "diffusion_efficiency",
            # "propagation_distance", # Does not make sense, maybe? 
            "propagation_efficiency",
            "spectral_gap_fatemeh", 
            "kernel_rank_esn", # Fatemeh's version of kernel rank based on ESNs. War schon ausgeklammert... 
            "departure_from_normality", # also fatemeh
            "departure_from_normality_schur", 
            "nct_control",
            "nct_energies",
            "novel_metastability", # previously: metastability... but this is for testing now 
            # "average_controllability",
            "synchronizability_eigenratio",
            "algebraic_connectivity_nx",
            "kuramoto_synchronization",
            "kuramoto_averaged_synchronization",
            "community_synchronization_vulnerability",
        }
        
    def calculate_metric(self, metric_name):
        
        if metric_name == "spectral_radius": 
            return spectral_radius(self.A)
        
        elif metric_name == "spectral_gap":
            return spectral_gap(self.A)
        
        elif metric_name == "spectral_gap_fatemeh":
            return compute_spectral_gap_fatemeh(self.A)

        elif metric_name == "global_efficiency":  
            return calculate_global_efficiency(self.G)

        elif metric_name == "diffusion_efficiency": 
            return calculate_diffusion_efficiency(self.A)
            
        elif metric_name == "propagation_efficiency": # based on Kayson. but there could also be a netneurotools way?
            return 1/(propagation_distance(self.A).mean())

        elif metric_name == "nct_control":
            return calculate_nct_control(self.A)

        elif metric_name == "nct_energies":
            return calculate_nct_energies(self.A)

        elif metric_name == "novel_metastability": # metastability_2": 
            return calculate_metastability_2(self.A, distance_matrix=self.distance_matrix, save_debug_path="/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/output/metastability_debug_nov_19") # calculate_metastability(self.A)
 
        elif metric_name == "synchronizability_eigenratio":
            return compute_synchronizability_eigenratio(self.A)
            # R, lambda_2, lambda_N = compute_synchronizability_eigenratio(self.A)
            # return {"eigenratio": R, "lambda_2": lambda_2, "lambda_N": lambda_N}
        
        elif metric_name == "algebraic_connectivity_nx":
            return algebraic_connectivity_nx(self.A)
        
        elif metric_name == "kuramoto_synchronization":
            return kuramoto_synchronization(self.A) 
        
        elif metric_name == "kuramoto_averaged_synchronization":
            return kuramoto_averaged_synchronization(self.A)
        
        elif metric_name == "community_synchronization_vulnerability":
            return community_synchronization_vulnerability(self.A)

        elif metric_name == "computational_capacity":
            return computational_capacity(self.A)

        elif metric_name == "kernel_rank_esn":
            return kernel_rank_esn(self.A)
        
        elif metric_name == "departure_from_normality":
            return departure_from_normality(self.A)
        
        elif metric_name == "departure_from_normality_schur": 
            return departure_from_normality_schur(self.A)

        elif metric_name == "participation_coefficient": 
            return participation_coefficient(self.A) 

        else:
            raise ValueError(f"Unknown metric: {metric_name}")

        # TODO 
        # Different implementation for dynamic networks

    #     [ ] PID (priesemann papers)
    # [ ] Spectral radius
    # [ ] normalized Entropy of the eigenspectrum (I have code)
    # [ ] Spectral gap
    # [ ] Maximum metastability and the corresponding coupling
    # [ ] Propagation efficiency (avg communicability)
    # [ ] Global efficiency (avg shortest path length)
    # [ ] Diffusion efficiency (avg effective distance)
    # [ ] avg controllability
        # if metric_name == "density":
        #     return self._calculate_temporal_density()


class ComputationMetricCalculator(MetricCalculator):
    
    def __init__(self, A=None, distance_matrix=None):
        super().__init__(A=A, distance_matrix=distance_matrix)
        self.implemented_metrics = {
            "kernel_rank",
            "kernel_rank_fatemeh",
            "effective_dimensionality",
            "multifunctionality",
            "computational_capacity",
            "computational_capacity",
            "computational_capacity_notebook",
            "computational_capacity_notebook_damicelli",
            "computational_capacity_supplementary_kayson",
            "mc_original", "mc_nonlinear_original",
            "mc_lin_cut40",
            "mc_nonlin_cut40",
            "repertoire", "repertoire_sweep", "repertoire_sweep_weighted_by_distances",
            "ipc",
            "neurogym_perceptual_decision",
            "neurogym_delay_comparison",
        }
        
        # Load the esn data for the memory capacity evaluation. This is currently hardcoded, but it could be made more flexible if needed. 
        # self.X_train, self.X_test, self.y_train_linear, self.y_test_linear, self.y_train_nonlinear, self.y_test_nonlinear = self._load_esn_data()
        self.X_train_cut40, self.X_test_cut40, self.y_train_linear_cut40, self.y_test_linear_cut40, self.y_train_nonlinear_cut40, self.y_test_nonlinear_cut40 = self._load_esn_data_cut40()
        self.X_train, self.X_test, self.y_train_linear, self.y_test_linear, self.y_train_nonlinear, self.y_test_nonlinear = self._load_esn_data()


    def _load_esn_data_cut40(self):
        # Load the data for the memory capacity evaluation. This is currently hardcoded, but it could be made more flexible if needed. 
        base_path = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/tasks/esn")
        # X_train = np.load(base_path / "X_train.npy")
        # X_test = np.load(base_path / "X_test.npy")
        # y_train_linear = np.load(base_path / "y_train_linear.npy")
        # y_test_linear = np.load(base_path / "y_test_linear.npy")
        # y_train_nonlinear = np.load(base_path / "y_train_nonlinear.npy")
        # y_test_nonlinear = np.load(base_path / "y_test_nonlinear.npy")
        
        # cut40 version:
        X_train_cut40 = np.load(base_path / "X_train_cut40.npy")
        X_test_cut40 = np.load(base_path / "X_test_cut40.npy")
        y_train_linear_cut40 = np.load(base_path / "y_train_linear_cut40.npy")
        y_test_linear_cut40 = np.load(base_path / "y_test_linear_cut40.npy")
        y_train_nonlinear_cut40 = np.load(base_path / "y_train_nonlinear_cut40.npy")
        y_test_nonlinear_cut40 = np.load(base_path / "y_test_nonlinear_cut40.npy")

        return X_train_cut40, X_test_cut40, y_train_linear_cut40, y_test_linear_cut40, y_train_nonlinear_cut40, y_test_nonlinear_cut40

    def _load_esn_data(self):
        # Load the data for the memory capacity evaluation. This is currently hardcoded, but it could be made more flexible if needed. 
        base_path = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/tasks/esn")
        X_train = np.load(base_path / "X_train.npy")
        X_test = np.load(base_path / "X_test.npy")
        y_train_linear = np.load(base_path / "y_train_linear.npy")
        y_test_linear = np.load(base_path / "y_test_linear.npy")
        y_train_nonlinear = np.load(base_path / "y_train_nonlinear.npy")
        y_test_nonlinear = np.load(base_path / "y_test_nonlinear.npy")
        
        # cut40 version:
        # X_train_cut40 = np.load(base_path / "X_train_cut40.npy")
        # X_test_cut40 = np.load(base_path / "X_test_cut40.npy")
        # y_train_linear_cut40 = np.load(base_path / "y_train_linear_cut40.npy")
        # y_test_linear_cut40 = np.load(base_path / "y_test_linear_cut40.npy")
        # y_train_nonlinear_cut40 = np.load(base_path / "y_train_nonlinear_cut40.npy")
        # y_test_nonlinear_cut40 = np.load(base_path / "y_test_nonlinear_cut40.npy")

        return X_train, X_test, y_train_linear, y_test_linear, y_train_nonlinear, y_test_nonlinear



    def evaluate_esn_memory_capacity(self, h_params, X_train, X_test, y_train, y_test):

        from scipy.stats import pearsonr

        # Collect per-lag MC values across all runs (each run uses different random ESN weights)
        all_runs_per_lag = []  # shape: (n_runs, n_lags)
        all_runs_total_mc = []  # shape: (n_runs,)

        for run in range(h_params["n_runs"]):
            esn = echoes.ESNRegressor(W=np.array(self.A, dtype=np.float64),
                               spectral_radius=h_params["spectral_radius"],
                               input_scaling=h_params["input_scaling"],
                               leak_rate=h_params["leak_rate"],
                               bias=h_params["bias"],
                               regression_method=h_params["regression_method"],
                               n_transient=h_params["n_transient"],
                               random_state=h_params["random_state"]
                               )
            y_pred = esn.fit(X_train, y_train).predict(X_test)

            # evaluated[0]: list of R^2 values per lag, evaluated[1]: sum across lags
            evaluated = ut.forgetting(y_test[h_params["n_transient"]:], y_pred[h_params["n_transient"]:])

            all_runs_per_lag.append(evaluated[0])
            all_runs_total_mc.append(evaluated[1])

        # Average across runs
        all_runs_per_lag = np.array(all_runs_per_lag)   # (n_runs, n_lags)
        mean_per_lag = np.mean(all_runs_per_lag, axis=0)  # (n_lags,)

        return {
            "mc_mean": float(np.mean(all_runs_total_mc)),
            "mc_std": float(np.std(all_runs_total_mc)),
            "mc_values_for_indiv_lags": mean_per_lag.tolist()
        }


    def evaluate_information_processing_capacity(self, h_params):
        """
        Compute IPC decomposed by polynomial degree (linear=1, quadratic=2, cubic=3).
        Uses Gram-Schmidt orthogonalization so it works for any input distribution.
        Averaged over n_runs ESN initializations (different random W_in each run).

        State sequence: ESN driven by X_train then X_test (reservoir state carries over).
        Washout (Two) is applied inside IPC, so no states are discarded before passing in.
        Capacity is estimated OUT-OF-SAMPLE: the linear readout is fit on the train
        portion of the states and scored on the held-out test portion (same as
        evaluate_esn_memory_capacity), so degree-1 IPC reduces to linear MC.

        Returns: ipc_total_mean/std, ipc_linear_mean (deg1), ipc_nonlinear_mean (deg2+3),
                 ipc_deg1/2/3_mean/std, and per-lag linear IPC (ipc_linear_lag_0, ...).
        """
        from src.ipc.utils.polynomials import ipc_univariate_polynomials
        from src.ipc.utils.degdelaysets import single_input_degdelaysets

        n_transient = h_params["n_transient"]   # used as IPC washout (Two)
        n_lags      = h_params["n_lags"]         # max delay for degree-1 terms
        max_degree  = h_params.get("ipc_max_degree", 3)

        # Full input: train + test (reservoir state carries over between them)
        X_full = np.concatenate([self.X_train.flatten(), self.X_test.flatten()])
        T_full = len(X_full)

        # IPC washout must be >= max delay for any degree
        max_delay_per_deg = {deg: max(1, n_lags // deg) for deg in range(1, max_degree + 1)}
        Two = max(n_transient, max(max_delay_per_deg.values()))
        T_eff = T_full - Two   # effective timesteps after washout

        # Gram-Schmidt polynomial bases on the full input (works for U[0,1])
        univariate_polys = ipc_univariate_polynomials(X_full, max_degree, 'gramschmidt')
        bases = univariate_polys.bases   # shape: (max_degree+1, T_full)

        # Cache dir for degree-delay set .npz files (generated once, reused)
        cache_dir = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/ipc_cache")
        ddsets_loader = single_input_degdelaysets(zerobased=True, basedir=str(cache_dir))

        # --- Out-of-sample readout setup ---
        # Split the effective window [Two, T_full) at the original train/test
        # boundary so the readout is fit on TRAIN states and scored on held-out
        # TEST states — mirroring evaluate_esn_memory_capacity. The previous
        # implementation projected each target onto the SVD subspace of the SAME
        # sequence (in-sample), which saturates at the reservoir's effective rank
        # and tracks dimensionality rather than retained memory.
        T_train_full = len(self.X_train.flatten())
        split = T_train_full - Two              # train length inside the washed window
        # echoes resets the reservoir to zero at predict(), so the test segment has
        # its own cold-start transient — discard the first n_transient test states
        # (exactly what ut.forgetting does via y_test[n_transient:]).
        test_start = split + n_transient
        assert 0 < split < test_start < T_eff, "train/test split outside effective window"

        def build_readout(states):
            """Design matrices + train-side pseudo-inverse for an OOS linear readout."""
            A = states[:, Two:].T                          # (T_eff, N)
            A = np.hstack([A, np.ones((A.shape[0], 1))])   # + intercept column
            A_tr, A_te = A[:split], A[test_start:]
            Pinv_tr = np.linalg.pinv(A_tr)                 # (N+1, T_tr); same estimator as MC
            return A_te, Pinv_tr

        def ipc_for_degree(A_te, Pinv_tr, deg, delay):
            """Sum of out-of-sample R^2 across all degree-delay sets for (deg, max_delay=delay).

            For each polynomial target the readout is fit on the train states and
            scored by squared Pearson correlation on the held-out test states —
            identical scoring to ut.forgetting, so degree-1 reduces to linear MC.
            """
            ddsets = ddsets_loader.load(deg, delay)
            total = 0.0
            per_delay = {}
            for ddset in ddsets:
                z = np.prod(np.stack([
                    bases[d, Two - dl : Two + T_eff - dl] for d, dl in ddset
                ]), axis=0)
                z_tr, z_te = z[:split], z[test_start:]
                if z_tr.std() < 1e-12 or z_te.std() < 1e-12:
                    continue
                w = Pinv_tr @ z_tr                          # train-fit readout
                pred = A_te @ w                             # predict held-out test
                if pred.std() < 1e-12:
                    val = 0.0
                else:
                    r = np.corrcoef(z_te, pred)[0, 1]
                    val = 0.0 if np.isnan(r) else float(r ** 2)
                total += val
                # Track per-lag for degree-1 (memory function)
                if deg == 1:
                    lag = ddset[0][1]   # [[1, lag]] → lag
                    per_delay[lag] = val
            return total, per_delay

        # --- Average over n_runs (different random W_in) ---
        results_by_deg = {deg: [] for deg in range(1, max_degree + 1)}
        per_lag_runs = []   # collect per-lag linear IPC across runs
        sr_used_runs = []   # track which spectral radius was actually stable per run

        # Fallback spectral radii when reservoir dynamics blow up (overflow/NaN)
        _sr_fallbacks = [h_params["spectral_radius"], 0.7, 0.5, 0.3]

        import warnings
        for run_idx in range(h_params["n_runs"]):
            states = None
            for sr in _sr_fallbacks:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    with np.errstate(all="ignore"):
                        try:
                            esn = echoes.ESNRegressor(
                                W=np.array(self.A, dtype=np.float64),
                                spectral_radius=sr,
                                input_scaling=h_params["input_scaling"],
                                leak_rate=h_params["leak_rate"],
                                bias=h_params["bias"],
                                regression_method=h_params["regression_method"],
                                n_transient=0,
                                random_state=run_idx if h_params["random_state"] is None else h_params["random_state"] + run_idx,
                                store_states_train=True,
                                store_states_pred=True,
                            )
                            esn.fit(self.X_train, self.y_train_linear)
                            esn.predict(self.X_test)
                            candidate = np.vstack([esn.states_train_, esn.states_pred_]).T
                        except Exception:
                            continue
                if not (np.any(np.isnan(candidate)) or np.any(np.isinf(candidate))):
                    states = candidate
                    sr_used_runs.append(sr)
                    break  # stable run found
            else:
                sr_used_runs.append(float("nan"))

            if states is None:
                # All fallbacks produced NaN/Inf — skip this run gracefully
                for deg in range(1, max_degree + 1):
                    results_by_deg[deg].append(0.0)
                per_lag_runs.append({})
                continue

            # Build OOS readout: train-fit pseudo-inverse + held-out test states.
            # Reservoir state columns are highly collinear (effective rank << N), so
            # A_tr is rank-deficient and the pinv/matmuls raise benign FP flags; the
            # results are guarded by corrcoef (nan -> 0), so suppress the spam.
            with np.errstate(all="ignore"):
                A_te, Pinv_tr = build_readout(states)
                for deg in range(1, max_degree + 1):
                    delay = max_delay_per_deg[deg]
                    total, per_delay = ipc_for_degree(A_te, Pinv_tr, deg, delay)
                    results_by_deg[deg].append(total)
                    if deg == 1:
                        per_lag_runs.append(per_delay)

        # --- Aggregate ---
        result = {}
        for deg in range(1, max_degree + 1):
            vals = results_by_deg[deg]
            result[f"ipc_deg{deg}_mean"] = float(np.mean(vals))
            result[f"ipc_deg{deg}_std"]  = float(np.std(vals))

        result["ipc_linear_mean"]    = result["ipc_deg1_mean"]
        result["ipc_nonlinear_mean"] = float(sum(
            result[f"ipc_deg{deg}_mean"] for deg in range(2, max_degree + 1)
        ))
        result["ipc_total_mean"] = float(sum(
            result[f"ipc_deg{deg}_mean"] for deg in range(1, max_degree + 1)
        ))
        result["ipc_total_std"] = float(np.std([
            sum(results_by_deg[deg][i] for deg in range(1, max_degree + 1))
            for i in range(h_params["n_runs"])
        ]))

        # Per-lag linear IPC (averaged across runs)
        all_lags = sorted(set(lag for d in per_lag_runs for lag in d))
        for lag in all_lags:
            vals = [d.get(lag, 0.0) for d in per_lag_runs]
            result[f"ipc_linear_lag_{lag}"] = float(np.mean(vals))

        valid_sr = [s for s in sr_used_runs if not np.isnan(s)]
        result["ipc_sr_used_mean"] = float(np.mean(valid_sr)) if valid_sr else float("nan")
        result["ipc_sr_used_min"]  = float(np.min(valid_sr))  if valid_sr else float("nan")

        return result


    def evaluate_neurogym_task(self, h_params, prefix="pdm"):
        """Score the network (used as an ESN reservoir) on a cached NeuroGym task.

        The task stimulus (observation stream + per-timestep ground-truth action) is
        generated ONCE by scripts/generate_neurogym_task_data.py and reused for every
        network, so the only per-network cost is the reservoir simulation + a linear
        (pinv) readout -- same fast profile as evaluate_esn_memory_capacity.

        Procedure (averaged over h_params['n_runs'] random W_in draws, like MC/IPC):
          1. Drive the reservoir with the train observation stream; fit a linear
             readout to the one-hot ground-truth action at every timestep.
          2. Predict on the held-out test stream; at each decision timestep
             (ground truth != 0) take argmax of the readout -> predicted choice.
          3. Accuracy = fraction of decision timesteps classified correctly.

        Returns: accuracy_mean / accuracy_std / accuracy_max over runs, plus
        chance_level for reference.
        """
        data = _load_neurogym_task_data(prefix)
        X_train, Y_train = data["X_train"], data["Y_train"]
        X_test, gt_test = data["X_test"], data["gt_test"]
        n_cls = Y_train.shape[1]

        # Decision timesteps = where ground truth is a choice (non-fixation). Drop any
        # that fall inside the test-stream washout: echoes resets the reservoir to zero
        # at predict(), so the first n_transient test states are a cold-start transient.
        n_transient = h_params["n_transient"]
        decision_idx = np.where(gt_test != 0)[0]
        decision_idx = decision_idx[decision_idx >= n_transient]
        true_labels = gt_test[decision_idx]

        # Scoring mode. With score_choices_only the argmax is restricted to the actual
        # non-fixation choice classes, so a readout that fails to fire a choice falls
        # back to a coin flip among the valid options (chance = 1/n_choices) rather
        # than wrongly defaulting to the fixation class -- essential for harder tasks
        # (e.g. delay comparison) that would otherwise collapse toward 0 accuracy.
        score_choices_only = h_params.get("score_choices_only", False)
        if score_choices_only:
            gt_train = np.argmax(Y_train, axis=1)
            choices = np.array(sorted(
                set(np.unique(gt_train[gt_train != 0])) |
                set(np.unique(gt_test[gt_test != 0]))
            ))
            chance_level = 1.0 / len(choices) if len(choices) else float("nan")
        else:
            chance_level = 1.0 / (n_cls - 1) if n_cls > 1 else float("nan")

        import warnings
        accuracies = []
        for run in range(h_params["n_runs"]):
            # Vary W_in across runs; reproducible when random_state is an int.
            rs = (run if h_params["random_state"] is None
                  else h_params["random_state"] + run)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with np.errstate(all="ignore"):
                    try:
                        esn = echoes.ESNRegressor(
                            W=np.array(self.A, dtype=np.float64),
                            spectral_radius=h_params["spectral_radius"],
                            input_scaling=h_params["input_scaling"],
                            leak_rate=h_params["leak_rate"],
                            bias=h_params["bias"],
                            regression_method=h_params["regression_method"],
                            n_transient=n_transient,
                            random_state=rs,
                        )
                        pred = esn.fit(X_train, Y_train).predict(X_test)
                    except Exception:
                        continue
            if pred is None or not np.all(np.isfinite(pred)):
                continue
            if score_choices_only:
                pred_labels = choices[np.argmax(pred[decision_idx][:, choices], axis=1)]
            else:
                pred_labels = np.argmax(pred[decision_idx], axis=1)
            accuracies.append(float(np.mean(pred_labels == true_labels)))

        if not accuracies:
            return {
                "accuracy_mean": float("nan"),
                "accuracy_std": float("nan"),
                "accuracy_max": float("nan"),
                "chance_level": chance_level,
            }

        return {
            "accuracy_mean": float(np.mean(accuracies)),
            "accuracy_std": float(np.std(accuracies)),
            "accuracy_max": float(np.max(accuracies)),
            "chance_level": chance_level,
        }


    def calculate_metric(self, metric_name):
        # [ ] Memory capacity

        if metric_name == "kernel_rank":
            return kernel_rank(self.A)
        
        if metric_name == "effective_dimensionality":
            return effective_dimensionality(self.A)
        
        if metric_name == "multifunctionality":
            return multifunctionality(self.A)
        
        elif metric_name == "kernel_rank_fatemeh":
            return compute_kernel_rank_fatemeh(np.float64(self.A)) # , dtype=np.float32))
        
        elif metric_name == "computational_capacity":
            return computational_capacity(self.A)
            
        elif metric_name == "computational_capacity_notebook":
            return evaluate_memory_capacities_notebook(self.A)
        
        elif metric_name == "computational_capacity_notebook_damicelli":
            return evaluate_memory_capacities_notebook_damicelli(self.A)
            
        elif metric_name == "computational_capacity_supplementary_kayson":
            base_path = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/data/tasks/esn")
            X_train = np.load(base_path / "X_train.npy")
            X_test = np.load(base_path / "X_test.npy")
            y_train_linear = np.load(base_path / "y_train_linear.npy")
            y_test_linear = np.load(base_path / "y_test_linear.npy")
            y_train_nonlinear = np.load(base_path / "y_train_nonlinear.npy")
            y_test_nonlinear = np.load(base_path / "y_test_nonlinear.npy")
            
            result = evaluate_supplementary_kayson(
                self.A, 
                X_train, X_test, 
                y_train_linear, y_test_linear, 
                y_train_nonlinear, y_test_nonlinear,
                spectral_radius=0.9, 
                input_scaling=1e-5, 
                leak_rate=1.0, 
                bias=0, 
                n_transient=100, 
                n_trials=100
            )
            
            # Flatten per-lag MC values into individual keys (mc_0, mc_1, ..., mc_49)
            flat_result = {
                "mc_mean": result["mc_mean"],
                "mc_std": result["mc_std"],
                "mc_nonlinear_mean": result["mc_nonlinear_mean"],
                "mc_nonlinear_std": result["mc_nonlinear_std"]
            }
            
            mc_per_lag = result.get("mc_values_for_indiv_lags", [])
            for i, val in enumerate(mc_per_lag):
                flat_result[f"mc_{i}"] = float(val)

            mc_per_lag_nl = result.get("mc_nonlinear_values_for_indiv_lags", [])
            for i, val in enumerate(mc_per_lag_nl):
                flat_result[f"mc_nonlin_{i}"] = float(val)

            return flat_result
        
        elif metric_name == "repertoire": 
            return repertoire(self.A, T=0.1)

        elif metric_name == "repertoire_sweep": 
            return repertoire_sweep(self.A) # np.logspace(-2, 0, 201), for denser thing

        elif metric_name == "repertoire_sweep_weighted_by_distances": 
            return repertoire_sweep_weighted_by_distances(self.A, self.distance_matrix) # np.logspace(-2, 0, 201), for denser thing
        
        elif metric_name == "mc_original" or metric_name == "mc_nonlinear_original":
            
            # TODO: Get hyperparameters for the memory capacity evaluation. These can be adjusted as needed, but for now I'm using the same ones as in the original script.
            # Currently just hardcoded 
            # h_params = {
            #     "spectral_radius": 0.9,
            #     "n_lags": 50,
            #     "train_len": 5000,
            #     "test_len": 1000,
            #     "n_runs": 50,
            #     "input_scaling": 1.0,
            #     "regression_method": "pinv",
            #     "n_transient": 0, # 100,
            #     "leak_rate": 1.0,
            #     "bias": 0.0,
            #     "random_state": 42
            # }
            
            from scipy.stats import pearsonr
            
            h_params = {
                "spectral_radius": 0.99, # 0.9
                "n_lags": 40, 
                # "train_len": 5000,
                # "test_len": 1000,
                "n_runs": 10, 
                "input_scaling": 1e-5, 
                "regression_method": "pinv", # ridge", # pinv",
                "n_transient": 100, # 100,
                "leak_rate": 1, # default. 0.3, #3, # 5, # 1.0,
                "bias": 1, # default. 0.5, # 1.0,
                "random_state": None
            }
            
            if metric_name == "mc_original": 
                X_train = self.X_train
                X_test = self.X_test
                y_train = self.y_train_linear
                y_test = self.y_test_linear
                
                result = self.evaluate_esn_memory_capacity(h_params=h_params, 
                                                           X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
                
            elif metric_name == "mc_nonlinear_original":
                X_train = self.X_train
                X_test = self.X_test
                y_train = self.y_train_nonlinear
                y_test = self.y_test_nonlinear

                result = self.evaluate_esn_memory_capacity(h_params=h_params, 
                                                           X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

            # Flatten per-lag MC values into individual keys (mc_0, mc_1, ..., mc_49)
            flat_result = {
                "mc_mean": result["mc_mean"],
                "mc_std": result["mc_std"],
                # "mc_values_for_indiv_lags": result["mc_values_for_indiv_lags"]
            }
            
            if metric_name == "mc_original": 
                mc_per_lag = result.get("mc_values_for_indiv_lags", [])
                for i, val in enumerate(mc_per_lag):
                    flat_result[f"mc_{i}"] = float(val)

            return flat_result
        


        # elif metric_name == "mc_lin_cut40" or metric_name == "mc_nonlin_cut40":

        #     # TODO: Get hyperparameters for the memory capacity evaluation. These can be adjusted as needed, but for now I'm using the same ones as in the original script.
        #     # Currently just hardcoded 
        #     # h_params = {
        #     #     "spectral_radius": 0.9,
        #     #     "n_lags": 50,
        #     #     "train_len": 5000,
        #     #     "test_len": 1000,
        #     #     "n_runs": 50,
        #     #     "input_scaling": 1.0,
        #     #     "regression_method": "pinv",
        #     #     "n_transient": 0, # 100,
        #     #     "leak_rate": 1.0,
        #     #     "bias": 0.0,
        #     #     "random_state": 42
        #     # }
            
        #     from scipy.stats import pearsonr
            
        #     h_params = {
        #         "spectral_radius": 0.95, # 0.9
        #         "n_lags": 40, 
        #         # "train_len": 5000,
        #         # "test_len": 1000,
        #         "n_runs": 1000, 
        #         "input_scaling": 0.1, # 1e-5, 
        #         "regression_method": "pinv", # ridge", # pinv",
        #         "n_transient": 100, # 100,
        #         "leak_rate": 1, # default. 0.3, #3, # 5, # 1.0,
        #         "bias": 1, # default. 
        #         "random_state": None
        #     }
            
        #     if metric_name == "mc_lin_cut40": 
        #         X_train = self.X_train_cut40
        #         X_test = self.X_test_cut40
        #         y_train = self.y_train_linear_cut40
        #         y_test = self.y_test_linear_cut40

        #         result = self.evaluate_esn_memory_capacity(h_params=h_params, 
        #                                                    X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

        #     elif metric_name == "mc_nonlin_cut40":
        #         X_train = self.X_train_cut40
        #         X_test = self.X_test_cut40
        #         y_train = self.y_train_nonlinear_cut40
        #         y_test = self.y_test_nonlinear_cut40

        #         result = self.evaluate_esn_memory_capacity(h_params=h_params, 
        #                                                    X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

        #     # Flatten per-lag MC values into individual keys (mc_0, mc_1, ..., mc_49)
        #     flat_result = {
        #         "mc_mean": result["mc_mean"],
        #         "mc_std": result["mc_std"],
        #         # "mc_values_for_indiv_lags": result["mc_values_for_indiv_lags"]
        #     }
            
        #     if metric_name == "mc_lin_cut40": 
        #         mc_per_lag = result.get("mc_values_for_indiv_lags", [])
        #         for i, val in enumerate(mc_per_lag):
        #             flat_result[f"mc_{i}"] = float(val)

        #     return flat_result
        
        

        elif metric_name == "mc_input_scaling_0_1" or metric_name == "mc_nonlinear_input_scaling_0_1":
            
            # TODO: Get hyperparameters for the memory capacity evaluation. These can be adjusted as needed, but for now I'm using the same ones as in the original script.
            # Currently just hardcoded 
            # h_params = {
            #     "spectral_radius": 0.9,
            #     "n_lags": 50,
            #     "train_len": 5000,
            #     "test_len": 1000,
            #     "n_runs": 50,
            #     "input_scaling": 1.0,
            #     "regression_method": "pinv",
            #     "n_transient": 0, # 100,
            #     "leak_rate": 1.0,
            #     "bias": 0.0,
            #     "random_state": 42
            # }
            
            from scipy.stats import pearsonr
            
            h_params = {
                "spectral_radius": 0.9, # 0.9
                "n_lags": 40, 
                # "train_len": 5000,
                # "test_len": 1000,
                "n_runs": 500, # 10, 
                "input_scaling": 0.1, #  1e-5, 
                "regression_method": "pinv", # ridge", # pinv",
                "n_transient": 100, # 100,
                "leak_rate": 0.3, # default. 0.3, #3, # 5, # 1.0,
                "bias": 0, # 1, # default. 0.5, # 1.0,
                "random_state": None
            }
            
            if metric_name == "mc_input_scaling_0_1": # "mc_original": 
                X_train = self.X_train
                X_test = self.X_test
                y_train = self.y_train_linear
                y_test = self.y_test_linear
                
                result = self.evaluate_esn_memory_capacity(h_params=h_params, 
                                                           X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

            elif metric_name == "mc_nonlinear_input_scaling_0_1": # "mc_nonlinear_original":
                X_train = self.X_train
                X_test = self.X_test
                y_train = self.y_train_nonlinear
                y_test = self.y_test_nonlinear

                result = self.evaluate_esn_memory_capacity(h_params=h_params, 
                                                           X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

            # Flatten per-lag MC values into individual keys (mc_0, mc_1, ..., mc_49)
            flat_result = {
                "mc_mean": result["mc_mean"],
                "mc_std": result["mc_std"],
                "mc_values_for_indiv_lags": result["mc_values_for_indiv_lags"]
            }
            
            if metric_name == "mc_input_scaling_0_1": 
                mc_per_lag = result.get("mc_values_for_indiv_lags", [])
                for i, val in enumerate(mc_per_lag):
                    flat_result[f"mc_{i}"] = float(val)

            return flat_result

        elif metric_name == "ipc":
            h_params = {
                "spectral_radius": 0.9,
                "n_lags": 40,          # max delay for degree-1 terms; degree-k uses n_lags//k
                "n_runs": 20,          # average over random W_in initializations
                "input_scaling": 0.1,
                "regression_method": "pinv",
                "n_transient": 100,    # washout (Two in IPC terminology)
                "leak_rate": 0.3,
                "bias": 0,
                "random_state": None,
                "ipc_max_degree": 3,   # compute degrees 1 (linear), 2 (quadratic), 3 (cubic)
            }
            return self.evaluate_information_processing_capacity(h_params=h_params)

        elif metric_name == "neurogym_perceptual_decision":
            # Functional task performance on PerceptualDecisionMakingDelayResponse-v0
            # (2AFC with a delay before the response). input_scaling ~ 1.0 and
            # spectral_radius ~ 0.9 put the reservoir in a nonlinear, integrating
            # regime (unlike the tiny input_scaling used for linear MC); the task must
            # integrate noisy evidence, HOLD the decision across the delay, then act --
            # the delay is what makes the score depend on the network (the no-delay
            # variant saturated at ~0.85 for every topology).
            h_params = {
                "spectral_radius": 0.9,
                "n_runs": 10,          # average over random W_in initializations
                "input_scaling": 1.0,  # observations are already O(1)
                "regression_method": "pinv",
                "n_transient": 50,     # washout (also drops test decisions inside it)
                "leak_rate": 0.7,
                "bias": 0,
                "random_state": None,
            }
            return self.evaluate_neurogym_task(h_params=h_params, prefix="pdm")

        elif metric_name == "neurogym_delay_comparison":
            # Relational working memory on DelayComparison-v0 (Romo-style): hold analog
            # magnitude f1 across a delay, then decide f2 vs f1. Chosen as the metric
            # MAXIMALLY DIFFERENT from memory capacity and the perceptual-decision metric
            # -- its per-network score is ~orthogonal to both (|r| ~ 0). It is harder /
            # noisier per run than the decision task, so it uses choice-only scoring
            # (chance 0.5, not 0 on failure) and more runs to average down W_in noise.
            h_params = {
                "spectral_radius": 0.9,
                "n_runs": 15,          # more runs: per-run W_in noise > across-net spread
                "input_scaling": 1.0,
                "regression_method": "pinv",
                "n_transient": 50,
                "leak_rate": 0.7,
                "bias": 0,
                "random_state": None,
                "score_choices_only": True,
            }
            return self.evaluate_neurogym_task(h_params=h_params, prefix="dcomp")

        else:
            raise ValueError(f"Unknown metric: {metric_name}")


class FurtherMetricCalculator(MetricCalculator):
    
    def __init__(self, A=None, distance_matrix=None):
        super().__init__(A=A, distance_matrix=distance_matrix)
        self.implemented_metrics = {
            "ollivier_ricci_curvature",
            "rich_club_coefficient",
            "participation_coefficient",
            "persistent_homology",
            "targeted_attack_robustness",
            "algebraic_connectivity",
            "basic_measures",
            "gromov_hyperbolicity",
            "betweenness_centrality_stats",
            "local_efficiency_stats",
        }
        
        
    def calculate_metric(self, metric_name):
        if metric_name == "basic_measures":
            return basic_measures(self.A, self.distance_matrix)
        
        if metric_name == "ollivier_ricci_curvature":
            return ollivier_ricci_curvature(self.A)

        if metric_name == "rich_club_coefficient":
            return rich_club_coefficient(self.A)

        if metric_name == "participation_coefficient":
            return participation_coefficient(self.A)

        if metric_name == "persistent_homology":
            return persistent_homology(self.A)

        if metric_name == "targeted_attack_robustness":
            return targeted_attack_robustness(self.A)

        if metric_name == "algebraic_connectivity":
            return algebraic_connectivity(self.A)

        if metric_name == "gromov_hyperbolicity":
            return gromov_hyperbolicity(self.A)

        if metric_name == "betweenness_centrality_stats":
            return betweenness_centrality_stats(self.G)

        if metric_name == "local_efficiency_stats":
            return local_efficiency_stats(self.G)

        else:
            raise ValueError(f"Unknown metric: {metric_name}")



