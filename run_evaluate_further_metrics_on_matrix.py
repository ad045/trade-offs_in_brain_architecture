#!/usr/bin/env python3
"""
Evaluate network metrics from a single numpy array containing multiple networks.
Networks are stored as shape (n_networks, n_nodes, n_nodes).
Network index corresponds to row in results dataframe.

IMPROVED: Better error handling, memory management, and graceful degradation
"""


import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import Pool, cpu_count
import gc
import os
import traceback
from datetime import datetime
import sys
import psutil


def _worker_init():
    """Seed numpy RNG uniquely per worker so forked processes don't share state."""
    np.random.seed(os.getpid() % (2**31))

# Import your metric calculators
from src.analysis.metric_calculators import (
    StaticMetricCalculator, 
    DynamicMetricCalculator, 
    ComputationMetricCalculator,
    FurtherMetricCalculator
)

# Global variable to cache distance matrix per worker process
_worker_distance_matrix = None
_worker_distance_matrix_path = None

# Memory management constants
MAX_DATAFRAME_MEMORY_MB = 2000  # Maximum memory for a single DataFrame
MAX_MERGE_ATTEMPTS = 3  # Number of attempts for merging operations


def get_dataframe_memory_mb(df):
    """Calculate approximate memory usage of a DataFrame in MB."""
    return df.memory_usage(deep=True).sum() / (1024 * 1024)


def _load_distance_matrix_once(network_index, distance_matrix_path):
    """Load distance matrix once per worker process and cache it."""
    global _worker_distance_matrix, _worker_distance_matrix_path
    
    if _worker_distance_matrix is None or _worker_distance_matrix_path != distance_matrix_path:
        # _worker_distance_matrix = np.load(distance_matrix_path)
        # _worker_distance_matrix_path = distance_matrix_path
        
        distance_matrix = np.load(distance_matrix_path)
        
        # Handle different matrix dimensions
        if distance_matrix.ndim == 3 and distance_matrix.shape[0] > 1:
            # If 3D with first dimension > 1, take the network_index entry
            _worker_distance_matrix = distance_matrix[network_index]  # Assuming network_index is defined in the scope of the worker
        elif distance_matrix.ndim == 3 and distance_matrix.shape[0] == 1:
            # If 3D with first dimension == 1, squeeze it to 2D
            _worker_distance_matrix = distance_matrix[0]
        else:
            # If already 2D (or other cases), use as-is
            _worker_distance_matrix = distance_matrix
            
        _worker_distance_matrix_path = distance_matrix_path
    
    return _worker_distance_matrix


def convert_to_python_types(obj):
    """Recursively convert NumPy types to Python native types for pickling."""
    if isinstance(obj, dict):
        return {k: convert_to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(convert_to_python_types(item) for item in obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        if obj.size == 1:
            return convert_to_python_types(obj.item())
        return obj.tolist()
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    else:
        return obj


def process_single_network(args):
    """
    Process a single network and calculate metrics.
    
    Args:
        args: Tuple of (network_idx, adjacency_matrix, distance_matrix_path, metric_categories)
    
    Returns:
        dict: {'static': {...}, 'dynamic': {...}, 'computational': {...}}
    """
    network_idx, A, distance_matrix_path, metric_categories = args
    
    try:
        # Load distance matrix once per worker (cached). 
        distance_matrix = _load_distance_matrix_once(network_idx, distance_matrix_path)
        
        # Initialize calculators
        static_calc = StaticMetricCalculator(A=A, distance_matrix=distance_matrix)
        dynamic_calc = DynamicMetricCalculator(A=A, distance_matrix=distance_matrix)
        computation_calc = ComputationMetricCalculator(A=A, distance_matrix=distance_matrix)
        further_calc = FurtherMetricCalculator(A=A, distance_matrix=distance_matrix)
        
        # Calculate metrics by category
        results = {
            'static': {"network_idx": network_idx},
            'dynamic': {"network_idx": network_idx},
            'computational': {"network_idx": network_idx},
            'further': {"network_idx": network_idx}
        }

        for category, calculator in [
            ('static', static_calc),
            ('dynamic', dynamic_calc),
            ('computational', computation_calc),
            ('further', further_calc)
        ]:
            for metric in metric_categories.get(category, []):
                try:
                    result = calculator.calculate_metric(metric)
                    
                    # Convert to Python native types for pickling
                    result = convert_to_python_types(result)
                    
                    # Handle dict results by unpacking with prefix
                    if isinstance(result, dict):
                        for key, value in result.items():
                            results[category][f"{metric}_{key}"] = value
                    else:
                        results[category][metric] = result
                        
                except Exception as e:
                    print(f"Error calculating {metric} for network {network_idx}: {e}")
                    results[category][metric] = np.nan
        
        # Clean up
        del static_calc, dynamic_calc, computation_calc
        gc.collect()
        
        if (network_idx + 1) % 50 == 0:
            print(f"Processed network {network_idx + 1}")
        
        return results
    
    except Exception as e:
        print(f"Error processing network {network_idx}: {e}")
        print(traceback.format_exc())
        return None


def save_checkpoint(results_list, output_dir, checkpoint_num):
    """Save accumulated results to checkpoint CSVs by category."""
    if not results_list:
        print("No results to save")
        return
    
    # Organize results by category
    results_by_category = {
        'static': [],
        'dynamic': [],
        'computational': [], 
        'further': []
    }
    
    for result in results_list:
        if result is None:
            continue
        for category in ['static', 'dynamic', 'computational', 'further']:
            if result[category] and len(result[category]) > 1:  # More than just network_idx
                results_by_category[category].append(result[category])
    
    # Save each category separately
    temp_dir = output_dir / "temp_2"
    temp_dir.mkdir(parents=True, exist_ok=True)

    for category in ['static', 'dynamic', 'computational', 'further']:
        if not results_by_category[category]:
            continue
        
        results_df = pd.DataFrame(results_by_category[category])
        
        checkpoint_path = temp_dir / f"result_{category}_{checkpoint_num:04d}.csv"
        results_df.to_csv(checkpoint_path, index=False)
        print(f"Saved {category} checkpoint: {checkpoint_path.name} ({len(results_df)} networks)")


def merge_checkpoint_files_with_memory_management(output_dir, metric_categories, logger=None):
    """
    Merge all checkpoint files into final CSVs by category with memory safety.
    Returns (success: bool, results: dict, error_message: str)
    """
    temp_dir = output_dir / "temp_2"
    
    def log(msg, level="INFO"):
        if logger:
            logger.log(msg, level)
        else:
            print(f"[{level}] {msg}")
    
    if not temp_dir.exists():
        log("No temp directory found - nothing to merge", "WARNING")
        return True, None, None
    
    # Collect checkpoint files by category
    checkpoint_files = {
        'static': sorted(temp_dir.glob('result_static_*.csv')),
        'dynamic': sorted(temp_dir.glob('result_dynamic_*.csv')),
        'computational': sorted(temp_dir.glob('result_computational_*.csv')),
        'further': sorted(temp_dir.glob('result_further_*.csv'))
    }
    
    results = {}

    for category in ['static', 'dynamic', 'computational', 'further']:
        files = checkpoint_files[category]
        
        if not files:
            log(f"No {category} checkpoint files found")
            results[category] = pd.DataFrame(columns=['network_idx'])
            continue
        
        log(f"Merging {len(files)} {category} checkpoint files...")
        
        try:
            # Build a master dictionary: network_idx -> {metric: value}
            master_data = {}
            
            # FIRST: Load existing file if it exists
            output_file = output_dir / f'metrics_2_{category}.csv'
            if output_file.exists():
                log(f"  Loading existing file...")
                
                # Memory check before loading
                file_size_mb = output_file.stat().st_size / (1024 * 1024)
                log(f"  Existing file size: {file_size_mb:.1f} MB")
                
                if file_size_mb > MAX_DATAFRAME_MEMORY_MB:
                    error_msg = (
                        f"Existing {category} CSV file is too large ({file_size_mb:.1f} MB > "
                        f"{MAX_DATAFRAME_MEMORY_MB} MB limit). Cannot safely merge."
                    )
                    log(error_msg, "ERROR")
                    return False, None, error_msg
                
                try:
                    existing_df = pd.read_csv(output_file)
                    df_memory = get_dataframe_memory_mb(existing_df)
                    log(f"  DataFrame memory usage: {df_memory:.1f} MB")
                    
                    if df_memory > MAX_DATAFRAME_MEMORY_MB:
                        error_msg = (
                            f"{category} DataFrame too large in memory ({df_memory:.1f} MB > "
                            f"{MAX_DATAFRAME_MEMORY_MB} MB limit)"
                        )
                        log(error_msg, "ERROR")
                        return False, None, error_msg
                    
                    for _, row in existing_df.iterrows():
                        network_idx = row['network_idx']
                        master_data[network_idx] = row.to_dict()
                    log(f"  ✓ Loaded {len(existing_df)} existing networks")
                    
                    del existing_df
                    gc.collect()
                    
                except MemoryError as e:
                    error_msg = f"MemoryError loading existing {category} file: {str(e)}"
                    log(error_msg, "ERROR")
                    return False, None, error_msg
            
            # THEN: Load and merge checkpoint files
            for file in files:
                try:
                    # Check file size before loading
                    file_size_mb = file.stat().st_size / (1024 * 1024)
                    if file_size_mb > MAX_DATAFRAME_MEMORY_MB / 2:  # Conservative limit for checkpoints
                        log(f"  Warning: {file.name} is large ({file_size_mb:.1f} MB)", "WARNING")
                    
                    df = pd.read_csv(file)
                    log(f"  Loading {file.name}: {len(df)} rows")
                    
                    for _, row in df.iterrows():
                        network_idx = row['network_idx']
                        
                        if network_idx not in master_data:
                            # New network - add all data
                            master_data[network_idx] = row.to_dict()
                        else:
                            # Existing network - update only non-NaN values
                            for col, val in row.items():
                                if pd.notna(val):  # Only update if not NaN
                                    master_data[network_idx][col] = val
                    
                    del df
                    gc.collect()
                    
                except MemoryError as e:
                    error_msg = f"MemoryError reading {file.name}: {str(e)}"
                    log(error_msg, "ERROR")
                    return False, None, error_msg
                except Exception as e:
                    log(f"  Error reading {file.name}: {e}", "WARNING")
                    # Continue with other files
            
            # Convert back to DataFrame with memory monitoring
            if master_data:
                try:
                    log(f"  Converting {len(master_data)} networks to DataFrame...")
                    merged_df = pd.DataFrame.from_dict(master_data, orient='index')
                    
                    # Check memory before proceeding
                    df_memory = get_dataframe_memory_mb(merged_df)
                    log(f"  DataFrame memory: {df_memory:.1f} MB")
                    
                    if df_memory > MAX_DATAFRAME_MEMORY_MB:
                        error_msg = (
                            f"Merged {category} DataFrame too large ({df_memory:.1f} MB > "
                            f"{MAX_DATAFRAME_MEMORY_MB} MB limit)"
                        )
                        log(error_msg, "ERROR")
                        
                        # Save partial results before failing
                        partial_file = output_dir / f'metrics_2_{category}_PARTIAL.csv'
                        merged_df.to_csv(partial_file, index=False)
                        log(f"  Saved partial results to: {partial_file}", "WARNING")
                        
                        return False, None, error_msg
                    
                    merged_df = merged_df.reset_index(drop=True)
                    merged_df = merged_df.sort_values('network_idx').reset_index(drop=True)
                    
                    # Ensure network_idx is first column
                    cols = ['network_idx'] + [c for c in merged_df.columns if c != 'network_idx']
                    merged_df = merged_df[cols]
                    
                    log(f"✓ Final dataset: {len(merged_df)} networks, {len(merged_df.columns)-1} metrics")
                    
                except MemoryError as e:
                    error_msg = f"MemoryError creating final {category} DataFrame: {str(e)}"
                    log(error_msg, "ERROR")
                    return False, None, error_msg
            else:
                merged_df = pd.DataFrame(columns=['network_idx'])
            
            # Save final file
            try:
                merged_df.to_csv(output_file, index=False)
                log(f"✓ Saved to: {output_file}")
            except Exception as e:
                error_msg = f"Error saving {category} CSV: {str(e)}"
                log(error_msg, "ERROR")
                return False, None, error_msg
            
            results[category] = merged_df
            
            # Clean up checkpoint files
            for file in files:
                try:
                    file.unlink()
                except Exception as e:
                    log(f"  Error deleting {file.name}: {e}", "WARNING")
        
        except Exception as e:
            error_msg = f"Unexpected error processing {category}: {str(e)}\n{traceback.format_exc()}"
            log(error_msg, "ERROR")
            return False, None, error_msg
    
    # Remove temp directory if empty
    try:
        if not any(temp_dir.iterdir()):
            temp_dir.rmdir()
            log("✓ Deleted temp directory")
    except Exception as e:
        log(f"  Error deleting temp directory: {e}", "WARNING")
    
    return True, results, None


def merge_checkpoint_files(output_dir, metric_categories):
    """
    Backward compatible wrapper for merge_checkpoint_files_with_memory_management.
    """
    success, results, error_msg = merge_checkpoint_files_with_memory_management(
        output_dir, metric_categories
    )
    
    if not success:
        print(f"\n⚠️  MERGE FAILED: {error_msg}")
        return None
    
    return results


def create_combined_csv(output_dir, df_dict):
    """Create a combined CSV with all metrics from all categories."""
    print("\n" + "=" * 60)
    print("CREATING COMBINED CSV FILE")
    print("=" * 60)
    
    try:
        # Start with network_idx
        df_combined = df_dict['static'][['network_idx']].copy()
        
        # Check initial memory
        combined_memory = get_dataframe_memory_mb(df_combined)
        print(f"Initial memory: {combined_memory:.1f} MB")
        
        # Merge each category
        for category in ['static', 'dynamic', 'computational', 'further']:
            if df_dict[category].empty:
                continue
            
            # Get metric columns (exclude network_idx)
            metric_cols = [col for col in df_dict[category].columns if col != 'network_idx']
            
            if metric_cols:
                # Check memory before merge
                category_memory = get_dataframe_memory_mb(df_dict[category])
                estimated_combined = combined_memory + category_memory
                
                print(f"Merging {len(metric_cols)} {category} metrics...")
                print(f"  Category memory: {category_memory:.1f} MB")
                print(f"  Estimated combined: {estimated_combined:.1f} MB")
                
                if estimated_combined > MAX_DATAFRAME_MEMORY_MB:
                    print(f"⚠️  Warning: Combined CSV would exceed memory limit!")
                    print(f"  Skipping combined CSV creation")
                    return None
                
                df_combined = df_combined.merge(
                    df_dict[category][['network_idx'] + metric_cols],
                    on='network_idx',
                    how='outer'
                )
                
                combined_memory = get_dataframe_memory_mb(df_combined)
                print(f"✓ Merged. New total: {combined_memory:.1f} MB")
        
        # Final memory check
        if combined_memory > MAX_DATAFRAME_MEMORY_MB:
            print(f"⚠️  Combined CSV too large ({combined_memory:.1f} MB)")
            print(f"  Saving to separate category files only")
            return None
        
        # Save combined file
        combined_file = output_dir / 'metrics_2_all.csv'
        df_combined.to_csv(combined_file, index=False)
        
        print(f"✓ Saved combined CSV to: {combined_file}")
        print(f"  Shape: {df_combined.shape}")
        print(f"  Memory: {combined_memory:.1f} MB")
        
        return df_combined
        
    except MemoryError as e:
        print(f"⚠️  MemoryError creating combined CSV: {e}")
        print(f"  Results available in separate category files")
        return None
    except Exception as e:
        print(f"⚠️  Error creating combined CSV: {e}")
        print(traceback.format_exc())
        return None


def evaluate_metrics_from_array(
    networks_array,
    distance_matrix_path,
    output_dir,
    metric_categories,
    n_processes=None,
    save_interval=50,
    create_combined=True
):
    """
    Evaluate metrics for networks stored in a single numpy array.
    
    Args:
        networks_array: np.ndarray of shape (n_networks, n_nodes, n_nodes)
        distance_matrix_path: Path to distance matrix file
        output_dir: Directory to save results
        metric_categories: Dict with keys 'static', 'dynamic', 'computational', 'further'
        n_processes: Number of processes (None = cpu_count - 1)
        save_interval: Save checkpoint every N networks
        create_combined: Whether to create combined CSV at the end
    
    Returns:
        dict: DataFrames for each category, or None if failed
    """
    # Validate input
    assert networks_array.ndim == 3, "networks_array must be 3D (n_networks, n_nodes, n_nodes)"
    n_networks = networks_array.shape[0]
    
    print("=" * 60)
    print("NETWORK METRICS EVALUATION")
    print("=" * 60)
    print(f"Number of networks: {n_networks}")
    print(f"Network size: {networks_array.shape[1]} x {networks_array.shape[2]}")
    print(f"Distance matrix: {distance_matrix_path}")
    print(f"Output directory: {output_dir}")
    print(f"Metrics to calculate:")
    for category, metrics in metric_categories.items():
        print(f"  {category}: {len(metrics)} metrics")
    print("=" * 60)
    
    # Setup output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine number of processes
    if n_processes is None:
        n_processes = max(1, cpu_count() - 1)
    print(f"\nUsing {n_processes} processes")
    
    # Prepare tasks
    tasks = [
        (idx, networks_array[idx], distance_matrix_path, metric_categories)
        for idx in range(n_networks)
    ]
    
    # Process networks
    print("\nStarting processing...")
    print("-" * 60)
    
    accumulated_results = []
    checkpoint_counter = 0
    
    try:
        with Pool(processes=n_processes, maxtasksperchild=50, initializer=_worker_init) as pool:
            for i, result in enumerate(pool.imap(
                process_single_network,
                tasks,
                chunksize=10
            )):
                if result is not None:
                    accumulated_results.append(result)
                
                # Save checkpoint
                if (i + 1) % save_interval == 0:
                    save_checkpoint(accumulated_results, output_dir, checkpoint_counter)
                    checkpoint_counter += 1
                    accumulated_results = []
                    print(f"Progress: {i+1}/{n_networks} networks processed")
                    gc.collect()
        
        # Save final results
        if accumulated_results:
            print("\nSaving final results...")
            save_checkpoint(accumulated_results, output_dir, checkpoint_counter)
    
    except KeyboardInterrupt:
        print("\n\nInterrupted! Saving progress...")
        if accumulated_results:
            save_checkpoint(accumulated_results, output_dir, checkpoint_counter)
        gc.collect()
        raise
    
    finally:
        gc.collect()
    
    # Merge checkpoint files
    print("\n" + "=" * 60)
    print("MERGING CHECKPOINT FILES")
    print("=" * 60)
    
    final_dfs = merge_checkpoint_files(output_dir, metric_categories)
    
    if final_dfs is None:
        print("\n⚠️  Merge failed - see errors above")
        return None
    
    if final_dfs is not None:
        print(f"\n✓ Processing complete!")
        for category in ['static', 'dynamic', 'computational', 'further']:
            print(f"  {category}: {len(final_dfs[category])} networks")
        
        # Create combined CSV
        if create_combined:
            create_combined_csv(output_dir, final_dfs)
    
    return final_dfs


def fill_missing_metric_values(
    networks_array,
    distance_matrix_path,
    output_dir,
    metric_categories,
    n_processes=4,
):
    """
    Recompute metrics ONLY for networks where values are NaN in the existing CSVs.
    Does not touch rows that already have valid values.

    Parameters
    ----------
    networks_array       : np.ndarray, shape (n_networks, N, N)
    distance_matrix_path : path to the distance matrix .npy file
    output_dir           : directory containing metrics_2_<category>.csv files
    metric_categories    : dict  {category: [metric_name, ...]}  — same format as ALL_METRICS
    n_processes          : number of parallel worker processes
    """
    output_dir = Path(output_dir)

    # ---- 1. Find which network indices have missing values ----
    missing_indices = set()

    for category, metrics in metric_categories.items():
        if not metrics:
            continue
        csv_path = output_dir / f"metrics_2_{category}.csv"
        if not csv_path.exists():
            print(f"[fill] No CSV found for {category} at {csv_path} — skipping.")
            continue

        df = pd.read_csv(csv_path)

        for metric in metrics:
            # Dict-returning metrics expand to <metric>_<key> columns; scalar metrics
            # use the metric name itself.
            metric_cols = [c for c in df.columns
                           if c == metric or c.startswith(f"{metric}_")]

            if not metric_cols:
                # Metric was never computed for any row → all indices are missing
                missing_indices.update(df["network_idx"].astype(int).tolist())
            else:
                nan_mask = df[metric_cols].isna().any(axis=1)
                missing_indices.update(
                    df.loc[nan_mask, "network_idx"].astype(int).tolist()
                )

    if not missing_indices:
        print("[fill] No missing values found — nothing to recompute.")
        return

    missing_indices = sorted(missing_indices)
    valid_indices = [i for i in missing_indices if i < len(networks_array)]
    print(f"[fill] {len(valid_indices)} networks have missing values — recomputing.")
    if len(valid_indices) < len(missing_indices):
        oob = set(missing_indices) - set(valid_indices)
        print(f"[fill] WARNING: {len(oob)} indices out of array bounds, skipped: {sorted(oob)[:10]}")

    # ---- 2. Reprocess only those networks ----
    tasks = [
        (idx, networks_array[idx], distance_matrix_path, metric_categories)
        for idx in valid_indices
    ]

    new_results = []
    with Pool(processes=n_processes, maxtasksperchild=50, initializer=_worker_init) as pool:
        for i, result in enumerate(pool.imap(process_single_network, tasks, chunksize=5)):
            if result is not None:
                new_results.append(result)
            if (i + 1) % 20 == 0:
                print(f"[fill]   {i+1}/{len(tasks)} done")

    print(f"[fill] Recomputed {len(new_results)} networks. Merging into CSVs...")

    # ---- 3. Merge new values back into existing CSVs ----
    for category in metric_categories:
        csv_path = output_dir / f"metrics_2_{category}.csv"
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        df = df.set_index("network_idx")

        for result in new_results:
            cat_result = result.get(category, {})
            net_idx = cat_result.get("network_idx")
            if net_idx is None:
                continue
            row_data = {k: v for k, v in cat_result.items() if k != "network_idx"}

            if net_idx not in df.index:
                # New row entirely
                df.loc[net_idx] = np.nan
            for col, val in row_data.items():
                if col not in df.columns:
                    df[col] = np.nan
                # Only overwrite if currently NaN
                if pd.isna(df.at[net_idx, col]):
                    df.at[net_idx, col] = val

        df = df.reset_index().sort_values("network_idx")
        df.to_csv(csv_path, index=False)
        print(f"[fill]   Updated {csv_path.name}")

    print("[fill] Done.")


# def main(networks_path, distance_matrix_path, output_dir):
#     """Example usage."""
    
#     # Define metrics to calculate
#     metric_categories = {
#         "static": [
#             "density",
#             "avg_clustering",
#             "avg_degree",
#             "degree_assortativity",
#             "modularity",
#             "transitivity",
#         ],
#         "dynamic": [
#             "spectral_radius",
#             "spectral_gap",
#             "global_efficiency",
#             "propagation_efficiency",
#         ],
#         "computational": [
#             "kernel_rank",
#             "effective_dimensionality",
#         ]
#         "further": [
#             # TODO! 
#         ]
#     }
    
#     # Load networks
#     print("Loading networks...")
#     networks_array = np.load(networks_path)
#     print(f"Loaded {networks_array.shape[0]} networks")
    
#     # Process
#     results = evaluate_metrics_from_array(
#         networks_array=networks_array,
#         distance_matrix_path=distance_matrix_path,
#         output_dir=output_dir,
#         metric_categories=metric_categories,
#         n_processes=10,
#         save_interval=50,
#         create_combined=True
#     )
    
#     if results is not None:
#         print("\n✓ All done!")
#     else:
#         print("\n⚠️  Processing completed with errors")
#         return 1
    
#     return 0


# if __name__ == "__main__":
    
#     # IS NOT SUPPOSED TO RUN HERE! 
    
#     base_path = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code")
    
#     dataset_experiment_datafile_name = {
#         "hcp_schaefer_100_dataset": ["05_mst_animal_0_compared_with_hcp_schaefer_100", "00_connectomes_density10.npy"],
#         "suarez_MaMI_dataset": ["05_mst_animal_0_compared_with_mami", "00_connectomes_50.npy"],
#         "kaysons_generated_networks_diffusion": ["05_mst_animal_0_compared_with_diffusion", "diffusion_10_percent.npy"],
#         "kaysons_generated_networks_propagation": ["05_mst_animal_0_compared_with_propagation", "propagation_10_percent.npy"],
#         "kaysons_generated_networks_routing": ["05_mst_animal_0_compared_with_routing", "routing_density10.npy"]
#     }

#     # (would run only one dataset at a time, so we can just take the first item from the dict)
#     dataset_name, (experiment_name, datafile_name) = list(dataset_experiment_datafile_name.items())[0]
    
#     experiment_path = base_path / "output" / "gnm" / dataset_name / experiment_name

#     network_array_path = base_path / f"data/preprocessed/{dataset_name}/01_connectomes/{datafile_name}"
#     # Get distance matrix path
#     if dataset_name == "hcp_schaefer_100_dataset" or dataset_name=="lexis_data":
#         distance_matrix_filename = "distance_matrix_100.npy"
#     elif dataset_name == "suarez_MaMI_dataset": 
#         distance_matrix_filename="distance_matrix_50.npy"
#     else: 
#         print("Error loading distance matrix (in evaluate_further_metrics_utils.py)") 
#     distance_matrix_path = base_path / "data/preprocessed" / dataset_name / "02_distance_matrices" / distance_matrix_filename
    
#     sys.exit(main(networks_path=network_array_path, 
#                   distance_matrix_path=distance_matrix_path, 
#                   output_dir=experiment_path))
