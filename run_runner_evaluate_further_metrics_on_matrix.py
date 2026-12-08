#!/usr/bin/env python3

# Run with sage environment such that gromov hyperbolicity can be calculated. 
"""
Robust overnight runner for metric calculations from a single numpy array.
Processes metrics in small batches to ensure failures don't block everything.

IMPROVED: Comprehensive error handling with graceful continuation through datasets
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'

import sys
import json
import time
from pathlib import Path
from datetime import datetime
import traceback
import numpy as np

from run_evaluate_further_metrics_on_matrix import (
    evaluate_metrics_from_array,
    merge_checkpoint_files_with_memory_management,
    fill_missing_metric_values,
)


# Configuration
DEBUG = False # True # False
CREATE_COMBINED_CSV = True
MAX_RETRY_ATTEMPTS = 2  # Number of retries per batch if it fails

# Define all metrics organized by category
ALL_METRICS = {
    "static": [
        "wiring_cost", 
        "proportion_long_range_connections", # maybe a wiring-cost replacement? 
        "n_connected_components",
        "density",
        "avg_clustering",
        "avg_degree",
        "degree_assortativity",
        "modularity",
        "transitivity",
        "topological_distance",
        "degree_gini",
        "structural_complexity",
        "omega",
        "directed_simplices", 
        "resistance_distance"
    ],
    "dynamic": [
        "spectral_radius",
        "spectral_gap",
        "global_efficiency",
        "diffusion_efficiency",
        "propagation_efficiency",
        "nct_control",
        "nct_energies",
        "synchronizability_eigenratio",
            "algebraic_connectivity_nx",
        "spectral_gap_fatemeh",  # Calculated now new, not sure if it differs from "mine".
        # "kernel_rank_esn", # Fatemeh's version of kernel rank based on ESNs
        "departure_from_normality", # also fatemeh - numerically unstable; use schur 
        "departure_from_normality_schur",
        "kuramoto_synchronization", 
        "kuramoto_averaged_synchronization",

        "participation_coefficient", 
        "community_synchronization_vulnerability", 
    ],
    "computational": [
        # "computational_capacity", # all the good new stuff
        "kernel_rank",
        "effective_dimensionality",
        # "mc_original", 
        # "mc_nonlinear_original", 
        # "mc_lin_cut40", 
        # "mc_nonlin_cut40",

        "mc_input_scaling_0_1", 
        "mc_nonlinear_input_scaling_0_1",

        # "kernel_rank_esn", # Fatemeh's version of kernel rank based on ESNs
            # "repertoire", # I think this is actually old and outdated? As it does not check different coupling strengths and select the best one. 
            # "repertoire_sweep", # This is trash, as we need a weighted version.  
        "repertoire_sweep_weighted_by_distances",

        # "computational_capacity_notebook",
        # "computational_capacity_notebook_damicelli", 
        # "computational_capacity_supplementary_kayson", 
        "ipc", 
        
        "neurogym_perceptual_decision",
        "neurogym_delay_comparison", 
        
    ], 
    
    "further": [
        "ollivier_ricci_curvature", # Works! !!! DO AGAIN!!!
        "rich_club_coefficient",
        "participation_coefficient",
        "persistent_homology",
        "targeted_attack_robustness",
        "algebraic_connectivity",
        "gromov_hyperbolicity",
        "betweenness_centrality_stats", 
        "local_efficiency_stats",

        "basic_measures" # Works! The measures used in the GNM pipeline
    ],

}

# ── Fill-missing mode ────────────────────────────────────────────────────────
# Set FILL_MISSING_MODE = True to recompute ONLY the networks that currently
# have NaN values for the listed metrics, without touching anything else.
# Leave FORCE_RECALCULATE_* as-is; fill mode runs instead of the normal loop.
FILL_MISSING_MODE = False
FILL_MISSING_METRICS = {
    # "computational": ["repertoire_sweep_weighted_by_distances"],
    # "further": ["ollivier_ricci_curvature"],
}
# ─────────────────────────────────────────────────────────────────────────────

# Force recalculation settings
FORCE_RECALCULATE_ALL = False # Set to True to recalculate ALL metrics
FORCE_RECALCULATE_SPECIFIC = [ # List specific metrics to recalculate (format: "category:metric_name")
    # "computational:repertoire_sweep_weighted_by_distances",
    # "further:ollivier_ricci_curvature",  
    # "further:rich_club_coefficient", 
    # "further:participation_coefficient", 
    # "further:persistent_homology", 
    # "further:targeted_attack_robustness", 
    # "further:algebraic_connectivity", 
    # "further:basic_measures"
    # "static:wiring_cost",
    # "static:proportion_long_range_connections", 
    # "static:omega",
    # "computational:mc_original",
    # "dynamic:spectral_radius",
    # "computational:mc_nonlinear_original", 
    # "computational:mc_original", 
    # "computational:computational_capacity_notebook",
    # "computational:mc_input_scaling_0_1", 
    # "computational:mc_nonlinear_input_scaling_0_1", 
    # "further:gromov_hyperbolicity", # activate conda env "sage" for that. 
    # "static:resistance_distance", 
    # "dynamic:kuramoto_synchronization",

    # "dynamic:participation_coefficient", 
    # "dynamic:community_synchronization_vulnerability", 
    # "dynamic:departure_from_normality",
    # "computational:ipc",
]   

class RobustMetricRunner:
    """Manages robust metric calculation with logging and error recovery."""
    
    def __init__(self, networks_array, distance_matrix_path, output_dir, 
             n_processes, batch_size, dataset_name="unknown",
             force_recalculate_all=False, force_recalculate_specific=None):
        
        self.networks_array = networks_array
        self.distance_matrix_path = distance_matrix_path
        self.output_dir = Path(output_dir)
        self.n_processes = n_processes
        self.batch_size = batch_size
        self.dataset_name = dataset_name
        
        # Force recalculation settings
        self.force_recalculate_all = force_recalculate_all
        self.force_recalculate_specific = force_recalculate_specific or []
        
        self.log_dir = self.output_dir / "processing_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.status_file = self.log_dir / "metric_processing_status.json"
        self.log_file = self.log_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        self.status = self._load_status()
        
        # Track critical failures
        self.critical_failure = False
        self.critical_failure_reason = None
    
    def _load_status(self):
        """Load processing status from file."""
        if self.status_file.exists():
            with open(self.status_file, 'r') as f:
                return json.load(f)
        return {
            "completed_metrics": [],
            "failed_metrics": [],
            "in_progress": None,
            "last_updated": None,
            "dataset_name": self.dataset_name
        }
        
    
    def _save_status(self):
        """Save current status to file."""
        self.status["last_updated"] = datetime.now().isoformat()
        self.status["dataset_name"] = self.dataset_name
        with open(self.status_file, 'w') as f:
            json.dump(self.status, f, indent=2)
            
            
    def _should_skip_metric(self, category, metric):
        """Determine if a metric should be skipped based on completion status and force flags."""
        metric_id = f"{category}:{metric}"
        
        # If forcing all recalculations, never skip
        if self.force_recalculate_all:
            return False
        
        # If this specific metric is in the force recalculate list, don't skip
        if metric_id in self.force_recalculate_specific:
            return False
        
        # Otherwise, skip if already completed
        return metric_id in self.status["completed_metrics"]
    
    
    def log(self, message, level="INFO"):
        """Log message to both console and file."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_msg = f"[{timestamp}] [{level}] [{self.dataset_name}] {message}"
        print(log_msg)
        with open(self.log_file, 'a') as f:
            f.write(log_msg + "\n")
    
    def _create_metric_batches(self, metrics_dict):
        """Split metrics into batches."""
        batches = []
        for category, metrics in metrics_dict.items():
            # # Filter out already completed metrics
            # remaining_metrics = [
            #     m for m in metrics 
            #     if f"{category}:{m}" not in self.status["completed_metrics"]
            # ]
            
            # Filter out already completed metrics (unless forcing recalculation)
            remaining_metrics = []
            forced_metrics = []

            for m in metrics:
                if self._should_skip_metric(category, m):
                    continue
                
                remaining_metrics.append(m)
                
                # Track which metrics are being forced
                metric_id = f"{category}:{m}"
                if (metric_id in self.status["completed_metrics"] and 
                    (self.force_recalculate_all or metric_id in self.force_recalculate_specific)):
                    forced_metrics.append(metric_id)
            
            
            # Create batches
            for i in range(0, len(remaining_metrics), self.batch_size):
                batch = remaining_metrics[i:i + self.batch_size]
                batches.append({
                    category: batch
                })
        
        # Log forced recalculations
        if forced_metrics:
            self.log(f"Forcing recalculation of {len(forced_metrics)} metrics:", "WARNING")
            for metric_id in forced_metrics:
                self.log(f"  - {metric_id}", "WARNING")
                    
        return batches
    
    
    def _process_batch(self, batch_metrics, attempt=1):
        """Process a single batch of metrics with retry logic."""
        batch_name = ", ".join([
            f"{cat}:{','.join(mets)}" 
            for cat, mets in batch_metrics.items()
        ])
        
        attempt_msg = f" (attempt {attempt}/{MAX_RETRY_ATTEMPTS})" if attempt > 1 else ""
        self.log(f"Starting batch: {batch_name}{attempt_msg}")
        self.status["in_progress"] = batch_name
        self._save_status()
        
        try:
            # Create full metric dict with only this batch's metrics
            metric_categories = {
                "static": batch_metrics.get("static", []),
                "dynamic": batch_metrics.get("dynamic", []),
                "computational": batch_metrics.get("computational", []),
                "further": batch_metrics.get("further", [])
            }
            
            # Run the evaluation
            start_time = time.time()
            result = evaluate_metrics_from_array(
                networks_array=self.networks_array,
                distance_matrix_path=self.distance_matrix_path,
                output_dir=self.output_dir,
                metric_categories=metric_categories,
                n_processes=self.n_processes,
                save_interval=100,
                create_combined=False  # Only create at the end
            )
            
            # Check if evaluation failed
            if result is None:
                raise RuntimeError("evaluate_metrics_from_array returned None")
            
            elapsed = time.time() - start_time
            self.log(f"Batch completed in {elapsed:.1f}s: {batch_name}", "SUCCESS")
            
            # Mark metrics as completed
            for category, metrics in batch_metrics.items():
                for metric in metrics:
                    metric_id = f"{category}:{metric}"
                    if metric_id not in self.status["completed_metrics"]:
                        self.status["completed_metrics"].append(metric_id)
            
            self.status["in_progress"] = None
            self._save_status()
            return True
            
        except MemoryError as e:
            self.log(f"MemoryError in batch: {batch_name}", "ERROR")
            self.log(f"Error: {str(e)}", "ERROR")
            
            # Memory errors are often not recoverable by retry
            if attempt >= MAX_RETRY_ATTEMPTS:
                self.log(f"Max retries reached. Marking batch as failed.", "ERROR")
                for category, metrics in batch_metrics.items():
                    for metric in metrics:
                        metric_id = f"{category}:{metric}"
                        if metric_id not in self.status["failed_metrics"]:
                            self.status["failed_metrics"].append(metric_id)
                
                self.status["in_progress"] = None
                self._save_status()
                return False
            else:
                self.log(f"Retrying after memory cleanup...", "WARNING")
                import gc
                gc.collect()
                time.sleep(5)  # Give system time to free memory
                return self._process_batch(batch_metrics, attempt + 1)
            
        except Exception as e:
            self.log(f"Batch FAILED: {batch_name}", "ERROR")
            self.log(f"Error: {str(e)}", "ERROR")
            self.log(traceback.format_exc(), "ERROR")
            
            # Retry logic for non-memory errors
            if attempt < MAX_RETRY_ATTEMPTS:
                self.log(f"Retrying batch...", "WARNING")
                time.sleep(2)
                return self._process_batch(batch_metrics, attempt + 1)
            
            # Mark metrics as failed after all retries
            self.log(f"Max retries reached. Marking batch as failed.", "ERROR")
            for category, metrics in batch_metrics.items():
                for metric in metrics:
                    metric_id = f"{category}:{metric}"
                    if metric_id not in self.status["failed_metrics"]:
                        self.status["failed_metrics"].append(metric_id)
            
            self.status["in_progress"] = None
            self._save_status()
            return False
    
    def run(self):
        """Main run loop with comprehensive error handling."""
        self.log("=" * 80)
        self.log(f"Starting robust metric processing for {self.dataset_name}")
        self.log(f"Networks array shape: {self.networks_array.shape}")
        self.log(f"Batch size: {self.batch_size} metrics per batch")
        # Log force recalculation settings
        if self.force_recalculate_all:
            self.log("FORCE RECALCULATE: ALL metrics will be recalculated", "WARNING")
        elif self.force_recalculate_specific:
            self.log(f"FORCE RECALCULATE: {len(self.force_recalculate_specific)} specific metrics", "WARNING")
        self.log("=" * 80)
        
        try:
            # Create batches
            batches = self._create_metric_batches(ALL_METRICS)
            
            if not batches:
                self.log("No remaining metrics to process!", "SUCCESS")
                self._create_final_csv()
                return True
            
            self.log(f"Total batches to process: {len(batches)}")
            self.log(f"Already completed: {len(self.status['completed_metrics'])} metrics")
            self.log(f"Previously failed: {len(self.status['failed_metrics'])} metrics")
            
            # Process each batch
            successful_batches = 0
            failed_batches = 0
            
            for i, batch in enumerate(batches, 1):
                self.log("-" * 80)
                self.log(f"Batch {i}/{len(batches)}")
                
                try:
                    if self._process_batch(batch):
                        successful_batches += 1
                    else:
                        failed_batches += 1
                        self.log(f"Continuing despite failure...", "WARNING")
                    
                    # Small delay between batches
                    time.sleep(2)
                    
                except KeyboardInterrupt:
                    self.log("Interrupted by user during batch processing", "WARNING")
                    raise
                except Exception as e:
                    self.log(f"Unexpected error in batch loop: {e}", "ERROR")
                    self.log(traceback.format_exc(), "ERROR")
                    failed_batches += 1
                    continue
            
            # Final summary
            self.log("=" * 80)
            self.log("PROCESSING COMPLETE", "SUCCESS")
            self.log(f"Successful batches: {successful_batches}/{len(batches)}")
            self.log(f"Failed batches: {failed_batches}/{len(batches)}")
            self.log(f"Total completed metrics: {len(self.status['completed_metrics'])}")
            self.log(f"Total failed metrics: {len(self.status['failed_metrics'])}")
            
            if self.status['failed_metrics']:
                self.log("Failed metrics:", "WARNING")
                for metric in self.status['failed_metrics']:
                    self.log(f"  - {metric}", "WARNING")
            
            self.log("=" * 80)
            
            # Create final combined CSV
            if CREATE_COMBINED_CSV:
                try:
                    self._create_final_csv()
                except Exception as e:
                    self.log(f"Error creating final CSV (non-critical): {e}", "WARNING")
                    self.log(traceback.format_exc(), "WARNING")
            
            return True
            
        except MemoryError as e:
            self.critical_failure = True
            self.critical_failure_reason = f"MemoryError: {str(e)}"
            self.log(f"CRITICAL: Memory exhausted for dataset {self.dataset_name}", "ERROR")
            self.log(f"Error: {str(e)}", "ERROR")
            return False
            
        except Exception as e:
            self.critical_failure = True
            self.critical_failure_reason = str(e)
            self.log(f"CRITICAL: Unexpected error in run(): {e}", "ERROR")
            self.log(traceback.format_exc(), "ERROR")
            return False
    
    def _create_final_csv(self):
        """Create the final combined CSV file from the already-merged category CSV files."""
        self.log("Creating final combined CSV file...")

        try:
            import pandas as pd
            from run_evaluate_further_metrics_on_matrix import create_combined_csv

            # evaluate_metrics_from_array already merged checkpoints into metrics_2_<category>.csv
            # and deleted the temp directory, so we read directly from those files.
            final_dfs = {}
            for category in ['static', 'dynamic', 'computational', 'further']:
                csv_path = self.output_dir / f"metrics_2_{category}.csv"
                if csv_path.exists():
                    final_dfs[category] = pd.read_csv(csv_path)
                else:
                    final_dfs[category] = pd.DataFrame(columns=['network_idx'])

            if all(df.empty for df in final_dfs.values()):
                self.log("No category CSV files found — nothing to combine", "WARNING")
                return

            result = create_combined_csv(self.output_dir, final_dfs)
            
            if result is not None:
                self.log("✓ Combined CSV created successfully", "SUCCESS")
            else:
                self.log("Combined CSV too large - using category files only", "WARNING")
            
        except MemoryError as e:
            self.log(f"MemoryError creating final CSV: {e}", "ERROR")
            self.log("Results available in category-specific CSV files", "WARNING")
        except Exception as e:
            self.log(f"Failed to create combined CSV: {e}", "ERROR")
            self.log(traceback.format_exc(), "ERROR")


class DatasetLoopRunner:
    """Manages running the metric calculation across multiple datasets."""
    
    # def __init__(self, dataset_configs, base_path, n_processes, batch_size):
    def __init__(self, dataset_configs, base_path, n_processes, batch_size,
             force_recalculate_all=False, force_recalculate_specific=None):
        self.dataset_configs = dataset_configs
        self.base_path = Path(base_path)
        self.n_processes = n_processes
        self.batch_size = batch_size
        self.force_recalculate_all = force_recalculate_all
        self.force_recalculate_specific = force_recalculate_specific or []

        # Create master log
        self.master_log_dir = self.base_path / "output" / "gnm" / "_master_logs"
        self.master_log_dir.mkdir(parents=True, exist_ok=True)
        self.master_log_file = self.master_log_dir / f"master_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        self.results_summary = {
            "start_time": datetime.now().isoformat(),
            "datasets": {}
        }
    
    def log(self, message, level="INFO"):
        """Log to master log file."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_msg = f"[{timestamp}] [{level}] {message}"
        print(log_msg)
        with open(self.master_log_file, 'a') as f:
            f.write(log_msg + "\n")
    
    def _save_summary(self):
        """Save summary JSON."""
        summary_file = self.master_log_dir / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        self.results_summary["end_time"] = datetime.now().isoformat()
        with open(summary_file, 'w') as f:
            json.dump(self.results_summary, f, indent=2)
        self.log(f"Saved summary to: {summary_file}")
    
    def run(self):
        """Run metric calculation for all datasets."""
        self.log("=" * 80)
        self.log("STARTING MULTI-DATASET METRIC CALCULATION")
        self.log(f"Total datasets: {len(self.dataset_configs)}")
        # Log force recalculation settings
        if self.force_recalculate_all:
            self.log("FORCE RECALCULATE: ALL metrics for ALL datasets", "WARNING")
        elif self.force_recalculate_specific:
            self.log(f"FORCE RECALCULATE: {self.force_recalculate_specific}", "WARNING")
        self.log("=" * 80)
        
        for dataset_name, (experiment_name, datafile_name) in self.dataset_configs.items():
            dataset_start = time.time()
            
            self.log("\n" + "=" * 80)
            self.log(f"DATASET: {dataset_name}")
            self.log(f"Experiment: {experiment_name}")
            self.log(f"Data file: {datafile_name}")
            self.log("=" * 80)
            
            try:
                # Setup paths
                output_dir = self.base_path / "output" / "gnm" / dataset_name / experiment_name
                networks_path = self.base_path / f"data/preprocessed/{dataset_name}/01_connectomes/{datafile_name}"
                
                # Get distance matrix path
                if dataset_name in ["kaysons_generated_networks_propagation",
                                   "kaysons_generated_networks_diffusion",
                                   "kaysons_generated_networks_routing",
                                   "kaysons_generated_networks_resistance",
                                   "kaysons_generated_networks_topology",
                                   "kaysons_generated_networks_heat",
                                   "hcp_schaefer_100_dataset",
                                   "ring_lattice_networks",
                                   "erdos_renyi_networks",
                                #    "lexis_data"
                                   ] or "lexis_data" in dataset_name: 
                    distance_matrix_filename = "distance_matrix_100.npy"
                elif dataset_name == "suarez_MaMI_dataset": 
                    distance_matrix_filename = "distance_matrix_50_scaled_to_schaeffer.npy" # "distance_matrix_50.npy"
                else: 
                    raise ValueError(f"Unknown distance matrix configuration for dataset: {dataset_name}")
                
                distance_matrix_path = self.base_path / "data/preprocessed" / dataset_name / "02_distance_matrices" / distance_matrix_filename
                
                # Validate paths
                if not networks_path.exists():
                    raise FileNotFoundError(f"Networks file not found: {networks_path}")
                if not distance_matrix_path.exists():
                    raise FileNotFoundError(f"Distance matrix not found: {distance_matrix_path}")
                
                # Load networks
                self.log(f"Loading networks from: {networks_path}")
                networks_array = np.load(networks_path)
                self.log(f"Loaded array with shape: {networks_array.shape}")
                
                if DEBUG:
                    self.log("DEBUG mode: Using only first 10 networks", "WARNING")
                    networks_array = networks_array[:12]
                
                # Create and run processor
                runner = RobustMetricRunner(
                    networks_array=networks_array,
                    distance_matrix_path=distance_matrix_path,
                    output_dir=output_dir,
                    n_processes=self.n_processes,
                    batch_size=self.batch_size,
                    dataset_name=dataset_name,
                    force_recalculate_all=self.force_recalculate_all,
                    force_recalculate_specific=self.force_recalculate_specific
                )
                
                success = runner.run()
                
                elapsed = time.time() - dataset_start
                
                # Record results
                self.results_summary["datasets"][dataset_name] = {
                    "success": success,
                    "elapsed_seconds": elapsed,
                    "completed_metrics": len(runner.status.get("completed_metrics", [])),
                    "failed_metrics": len(runner.status.get("failed_metrics", [])),
                    "critical_failure": runner.critical_failure,
                    "critical_failure_reason": runner.critical_failure_reason
                }
                
                if success:
                    self.log(f"✓ Dataset {dataset_name} completed successfully in {elapsed:.1f}s", "SUCCESS")
                else:
                    self.log(f"⚠ Dataset {dataset_name} completed with errors in {elapsed:.1f}s", "WARNING")
                    if runner.critical_failure:
                        self.log(f"  Critical failure: {runner.critical_failure_reason}", "ERROR")
                
                # Cleanup
                del networks_array, runner
                import gc
                gc.collect()
                
            except FileNotFoundError as e:
                self.log(f"✗ Dataset {dataset_name} SKIPPED: {e}", "ERROR")
                self.results_summary["datasets"][dataset_name] = {
                    "success": False,
                    "error": "FileNotFoundError",
                    "error_message": str(e)
                }
                
            except MemoryError as e:
                self.log(f"✗ Dataset {dataset_name} FAILED: MemoryError", "ERROR")
                self.log(f"  {str(e)}", "ERROR")
                self.results_summary["datasets"][dataset_name] = {
                    "success": False,
                    "error": "MemoryError",
                    "error_message": str(e)
                }
                
                # Force garbage collection
                import gc
                gc.collect()
                
            except KeyboardInterrupt:
                self.log(f"✗ Dataset {dataset_name} INTERRUPTED by user", "WARNING")
                self.results_summary["datasets"][dataset_name] = {
                    "success": False,
                    "error": "KeyboardInterrupt"
                }
                self._save_summary()
                raise
                
            except Exception as e:
                self.log(f"✗ Dataset {dataset_name} FAILED: {e}", "ERROR")
                self.log(traceback.format_exc(), "ERROR")
                self.results_summary["datasets"][dataset_name] = {
                    "success": False,
                    "error": type(e).__name__,
                    "error_message": str(e),
                    "traceback": traceback.format_exc()
                }
            
            self.log(f"Continuing to next dataset...")
            time.sleep(3)  # Brief pause between datasets
        
        # Final summary
        self.log("\n" + "=" * 80)
        self.log("ALL DATASETS PROCESSED")
        self.log("=" * 80)
        
        successful = sum(1 for d in self.results_summary["datasets"].values() if d.get("success", False))
        failed = len(self.results_summary["datasets"]) - successful
        
        self.log(f"Successful: {successful}/{len(self.dataset_configs)}")
        self.log(f"Failed: {failed}/{len(self.dataset_configs)}")
        
        for dataset_name, result in self.results_summary["datasets"].items():
            status = "✓" if result.get("success", False) else "✗"
            self.log(f"  {status} {dataset_name}: {result.get('error', 'OK')}")
        
        self._save_summary()
        self.log("=" * 80)



def main():
    
    # Configuration datasets
    dataset_experiment_datafile_name = {
        # "hcp_schaefer_100_dataset": ["05_mst_animal_0_compared_with_hcp_schaefer_100", "00_connectomes_density10.npy"],
        
        "suarez_MaMI_dataset": ["05_mst_animal_0_compared_with_mami", "00_connectomes_50_bin.npy"], # 00_connectomes_50.npy"],
        "kaysons_generated_networks_diffusion": ["05_mst_animal_0_compared_with_diffusion", "diffusion_10_percent.npy"],
        "kaysons_generated_networks_propagation": ["05_mst_animal_0_compared_with_propagation", "propagation_10_percent.npy"],
        "kaysons_generated_networks_routing": ["05_mst_animal_0_compared_with_routing", "routing_10_percent.npy"],
        
            # "kaysons_generated_networks_topology": ["05_mst_animal_0_compared_with_topology", "topology_10_percent.npy"],
        
        "ring_lattice_networks": ["05_mst_animal_0_compared_with_ring_lattice", "ring_lattice_10_percent.npy"],
        "erdos_renyi_networks": ["05_mst_animal_0_compared_with_erdos_renyi", "erdos_renyi_10_percent.npy"],
        
            # "lexis_data": ["12_mst_25_animal_0", "00_individual_connectomes_bin.npy"] # Connectomes!] # -> wanted to use this for GNMs, but just noticed that I have my alternative script "run_evaluate_further_metrics.py" for that...
            # "lexis_data_aging": ["05_mst_animal_0_compared_with_lexis_data_aging", "00_individual_connectomes_bin.npy"], # Connectomes!] ???
        
        "lexis_data_developing": ["05_mst_animal_0_compared_with_lexis_data_developing", "00_individual_connectomes_bin.npy"], # Connectomes!] ???
        
        # "lexis_data_young": ["05_mst_animal_0_compared_with_lexis_data_young", "00_individual_connectomes_bin.npy"], # Connectomes!] ???
        
        "lexis_data_developing_consensus_per_age_1_year": ["00_pca", "00_individual_connectomes_bin.npy"], # Connectomes!] ???
        
            # "lexis_data_young_consensus_per_age_1_year": ["00_pca", "00_individual_connectomes_bin.npy"], # Connectomes!] ???
            # "lexis_data_aging_consensus_per_age_1_year": ["00_pca", "00_individual_connectomes_bin.npy"], # Connectomes!] ???
            # "lexis_data_all_consensus_per_age_1_year": ["00_pca", "00_individual_connectomes_bin.npy"], # Connectomes!] ???
            # "lexis_data_all_consensus_per_age_2_year": ["00_pca", "00_individual_connectomes_bin.npy"], # Connectomes!] ???
    }
    
    # Generate output folders for age-grouped consensus datasets
    for dataset_name in dataset_experiment_datafile_name.keys():
        if "consensus_per_age" in dataset_name:
            # Generate output folder
            output_folder = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/output/gnm") / dataset_name / dataset_experiment_datafile_name[dataset_name][0]
            output_folder.mkdir(parents=True, exist_ok=True)


    base_path = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code")

    # Processing parameters
    n_processes = 6  # Number of parallel processes
    batch_size = 2    # Number of metrics to process together
    
    # ============================================================================
    
    # Create and run the dataset loop runner
    loop_runner = DatasetLoopRunner(
        dataset_configs=dataset_experiment_datafile_name,
        base_path=base_path,
        n_processes=n_processes,
        batch_size=batch_size, 
        force_recalculate_all=FORCE_RECALCULATE_ALL,
        force_recalculate_specific=FORCE_RECALCULATE_SPECIFIC
    )
    
    if FILL_MISSING_MODE:
        print("=" * 80)
        print("FILL-MISSING MODE — recomputing only NaN rows for selected metrics")
        print(f"Metrics: {FILL_MISSING_METRICS}")
        print("=" * 80)
        for dataset_name, (experiment_name, datafile_name) in dataset_experiment_datafile_name.items():
            output_dir = base_path / "output" / "gnm" / dataset_name / experiment_name
            networks_path = base_path / f"data/preprocessed/{dataset_name}/01_connectomes/{datafile_name}"

            if dataset_name in [
                                "kaysons_generated_networks_propagation",
                                 "kaysons_generated_networks_diffusion",
                                 "kaysons_generated_networks_routing",
                                 "kaysons_generated_networks_resistance",
                                 "kaysons_generated_networks_topology",
                                 "kaysons_generated_networks_heat",
                                 "hcp_schaefer_100_dataset",
                                 "ring_lattice_networks",
                                 "erdos_renyi_networks"] or "lexis_data" in dataset_name:

                distance_matrix_filename = "distance_matrix_100.npy"
            elif dataset_name == "suarez_MaMI_dataset":
                distance_matrix_filename = "distance_matrix_50_scaled_to_schaeffer.npy"
            else:
                print(f"Unknown distance matrix config for {dataset_name}, skipping.")
                continue

            distance_matrix_path = base_path / "data/preprocessed" / dataset_name / "02_distance_matrices" / distance_matrix_filename
            print(distance_matrix_path)
            if not networks_path.exists() or not distance_matrix_path.exists():
                print(f"Missing files for {dataset_name}, skipping.")
                continue

            print(f"\nDataset: {dataset_name}")
            networks_array = np.load(networks_path)
            try:
                fill_missing_metric_values(
                    networks_array=networks_array,
                    distance_matrix_path=distance_matrix_path,
                    output_dir=output_dir,
                    metric_categories=FILL_MISSING_METRICS,
                    n_processes=n_processes,
                )
            except Exception as e:
                print(f"Fill failed for {dataset_name}: {e}")
                print(traceback.format_exc())
            del networks_array
        return 0

    try:
        loop_runner.run()
        return 0
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user")
        return 1
    except Exception as e:
        print(f"\n\nUnexpected error: {e}")
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
