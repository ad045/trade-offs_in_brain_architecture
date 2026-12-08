#!/usr/bin/env python3
"""
Robust overnight runner for metric calculations.
Processes metrics in small batches to ensure failures don't block everything.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'

import sys
import json
import time
from pathlib import Path
from datetime import datetime
import traceback

import pandas as pd

from src.analysis.evaluate_further_metrics_utils import multiprocess_networks, create_combined_csv

         
            
# Configuration
DEBUG = False
CREATE_BIG_CSV = True

# Define all metrics organized by category
ALL_METRICS = {
    "computational": [
        # "computational_capacity", # the new one 
        # "kernel_rank",
        # "effective_dimensionality",
    ], 
        
    "static": [
    #     "wiring_cost", # not sure if it does what it should? 
    # #     # ! wiring cost for not gnm networks!!
    # #     # ! MC  
    # #     # communicability 
    #     "n_connected_components",

    #     "density", # works # done
    #     "avg_clustering", # works # done
    #     "avg_degree", # works # done
    #     "degree_assortativity", # works # done
        
    #     "modularity", # works # done
    #     "transitivity", # works # done
        
    #     "topological_distance",
    #     "degree_gini",
        
    #     # "wiring_cost", # no shortest_path_distance - this does not work. 
    #     "structural_complexity",
    #     # "n_connected_components",
        
        "proportion_long_range_connections", 
        "resistance_distance",
        
        # "omega",
        
        # "directed_simplices"
    ],
    "dynamic": [
        # "spectral_radius",
        # "spectral_gap",
        #     # "spectral_gap_fatemeh",
        
        # "global_efficiency",
        # "diffusion_efficiency",
        
        # "propagation_efficiency",
        # "nct_control",
        # "nct_energies",
        
        #     # "metastability", # this is now replaced... (soon - see line below)
        #     # "novel_metastability", # THIS COULD WORK, BUT I DID NOT CHECK IT YET... 
        
        # "synchronizability_eigenratio",
            "algebraic_connectivity_nx",
        # # "kuramoto_synchronization",
        "spectral_gap_fatemeh",
        "departure_from_normality", # also fatemeh
        "departure_from_normality_schur",
        "kuramoto_synchronization",
        "kuramoto_averaged_synchronization",

        "participation_coefficient",
        "community_synchronization_vulnerability",

    ],
    "computational": [
    #     "kernel_rank",
    #         # "kernel_rank_fatemeh",
    #     "effective_dimensionality",
    #         # "multifunctionality",
        "kernel_rank_esn",
        # "repertoire", # I think this is actually old and outdated? As it does not check different coupling strengths and select the best one. 
        # "repertoire_sweep", # This is trash, as we need a weighted version.  
        "repertoire_sweep_weighted_by_distances",
        "mc_nonlinear_original", 
        # "mc_original", # not sure if it still works, or if I broke it... 
        
        # "mc_input_scaling_0_1", 
        # "mc_nonlinear_input_scaling_0_1",
        # "mc_lin_cut40", 
        # "mc_nonlin_cut40",

        # "computational_capacity_notebook",
        # "computational_capacity_notebook_damicelli",
        # "computational_capacity_supplementary_kayson",

        "ipc",  # Information Processing Capacity: linear + quadratic + cubic, 20 runs

        # NeuroGym functional task: PerceptualDecisionMakingDelayResponse-v0 (2AFC w/ delay).
        # Fixed cached stimulus (scripts/generate_neurogym_task_data.py) reused for every
        # network -> per-network cost is just reservoir sim + pinv readout (~1s, 25k-scale OK).
        # Returns accuracy_mean/std/max + chance_level. Run the generator once first.
        "neurogym_perceptual_decision",

        # NeuroGym DelayComparison-v0 (Romo-style relational working memory): hold f1
        # across a delay, decide f2 vs f1. Picked as the computational metric MAXIMALLY
        # DIFFERENT from memory capacity and the perceptual-decision task (per-network
        # score ~orthogonal to both). Same cached-stimulus design -> ~1s/network.
        "neurogym_delay_comparison",
    ],

    "further": [
        # "ollivier_ricci_curvature",
        # "rich_club_coefficient",
        # "participation_coefficient",
        # "persistent_homology",
        # "targeted_attack_robustness",
        # "algebraic_connectivity",
        "gromov_hyperbolicity",
        "betweenness_centrality_stats",
        "local_efficiency_stats",
            # "basic_measures" -> Not needed, because this is already evaluated in GNM pipeline
    ]

}




# Force recalculation settings
FORCE_RECALCULATE_ALL = False  # Set to True to recalculate ALL metrics
FORCE_RECALCULATE_SPECIFIC = [
    # "computational:mc_nonlinear_original",
    # "computational:mc_original",

    # "computational:mc_input_scaling_0_1",
    # "computational:mc_nonlinear_input_scaling_0_1",
    # "computational:mc_lin_cut40",
    # "computational:mc_nonlin_cut40",

    # "computational:computational_capacity_notebook",
    
    # "computational:mc_input_scaling_0_1",  # re-run: only NaN/missing networks get computed (existing values preserved)
    # "computational:mc_nonlinear_input_scaling_0_1",  # results already in temp/temp_copy, will be merged
   
    # "computational:ipc", 
    # "computational:repertoire_sweep_weighted_by_distances",
    # "dynamic:participation_coefficient", 
    # "dynamic:community_synchronization_vulnerability", 
    # "further:ollivier_ricci_curvature",  
    # "further:rich_club_coefficient", 
    # "further:participation_coefficient", 
    # "further:persistent_homology", 
    # "further:targeted_attack_robustness", 
    # "further:algebraic_connectivity", 
    # "further:basic_measures"
    # "static:wiring_cost",
    # "static:omega",
    # "static:proportion_long_range_connections", 
    # "computational:mc_original", -> Not in use, as mc is already calculated... 
    # "dynamic:spectral_radius",
    # "further:gromov_hyperbolicity", # activate conda env "sage" for that. 
    # "static:resistance_distance", 
]   # List specific metrics to recalculate (format: "category:metric_name")






class RobustMetricRunner:
    """Manages robust metric calculation with logging and error recovery."""
    
    def __init__(self, experiment, dataset, base_path, n_processes, number_parallel_metrics,
                 force_recalculate_all=False, force_recalculate_specific=None):
        self.n_processes = n_processes
        self.number_parallel_metrics = number_parallel_metrics
        self.experiment = experiment
        self.dataset = dataset
        self.base_path = base_path
                
        # Force recalculation settings
        self.force_recalculate_all = force_recalculate_all
        self.force_recalculate_specific = force_recalculate_specific or []
        
        self.log_dir = base_path / "output" / "gnm" / dataset / experiment / "processing_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.status_file = self.log_dir / "metric_processing_status.json"
        self.log_file = self.log_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        self.status = self._load_status()

    
    def _load_status(self):
        """Load processing status from file."""
        if self.status_file.exists():
            with open(self.status_file, 'r') as f:
                return json.load(f)
        return {
            "completed_metrics": [],
            "failed_metrics": [],
            "in_progress": None,
            "last_updated": None
        }
    
    def _save_status(self):
        """Save current status to file."""
        self.status["last_updated"] = datetime.now().isoformat()
        with open(self.status_file, 'w') as f:
            json.dump(self.status, f, indent=2)
    
    
    def _should_skip_metric(self, category, metric):
        """Determine if a metric should be skipped based on completion status and force flags."""
        metric_id = f"{category}:{metric}"
        if self.force_recalculate_all:
            return False
        if metric_id in self.force_recalculate_specific:
            return False
        return metric_id in self.status["completed_metrics"]


    def log(self, message, level="INFO"):
        """Log message to both console and file."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_msg = f"[{timestamp}] [{level}] {message}"
        print(log_msg)
        with open(self.log_file, 'a') as f:
            f.write(log_msg + "\n")
    
    def _create_metric_batches(self, metrics_dict):
        """Split metrics into batches."""
        batches = []
        for category, metrics in metrics_dict.items():
            # Filter out already completed metrics
            # remaining_metrics = [
            #     m for m in metrics 
            #     if f"{category}:{m}" not in self.status["completed_metrics"]
            # ]
            remaining_metrics = [
                m for m in metrics
                if not self._should_skip_metric(category, m)
            ]
            
            # Create batches
            for i in range(0, len(remaining_metrics), self.number_parallel_metrics):
                batch = remaining_metrics[i:i + self.number_parallel_metrics]
                batches.append({
                    category: batch
                })
        
        return batches
    
    def _process_batch(self, batch_metrics):
        """Process a single batch of metrics."""
        batch_name = ", ".join([
            f"{cat}:{','.join(mets)}" 
            for cat, mets in batch_metrics.items()
        ])
        
        self.log(f"Starting batch: {batch_name}")
        self.status["in_progress"] = batch_name
        self._save_status()
        
        try:
            # Create full metric dict with only this batch's metrics
            interesting_metrics = {
                "static": batch_metrics.get("static", []),
                "dynamic": batch_metrics.get("dynamic", []),
                "computational": batch_metrics.get("computational", []), 
                "further": batch_metrics.get("further", [])
            }
            
            # Run the multiprocessing
            start_time = time.time()
            result = multiprocess_networks(
                n_processes=self.n_processes, 
                experiment=self.experiment,
                dataset=self.dataset,
                base_path=self.base_path,
                interesting_metrics=interesting_metrics,
                save_interval=100, 
                debug=DEBUG,
                create_big_update_csv=False  # Only create at the end
            )
            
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
            
        except Exception as e:
            self.log(f"Batch FAILED: {batch_name}", "ERROR")
            self.log(f"Error: {str(e)}", "ERROR")
            self.log(traceback.format_exc(), "ERROR")
            
            # Mark metrics as failed
            for category, metrics in batch_metrics.items():
                for metric in metrics:
                    metric_id = f"{category}:{metric}"
                    if metric_id not in self.status["failed_metrics"]:
                        self.status["failed_metrics"].append(metric_id)
            
            self.status["in_progress"] = None
            self._save_status()
            return False
    
    
    def run(self):
        """Main run loop."""
        self.log("=" * 80)
        self.log(f"Starting robust metric processing for {self.experiment}")
        self.log(f"Batch size: {self.number_parallel_metrics} metrics per batch")
        self.log("=" * 80)
        
        # Create batches
        batches = self._create_metric_batches(ALL_METRICS)
        
        if not batches:
            self.log("No remaining metrics to process!", "SUCCESS")
            self._create_final_csv()
            return
        
        self.log(f"Total batches to process: {len(batches)}")
        self.log(f"Already completed: {len(self.status['completed_metrics'])} metrics")
        self.log(f"Previously failed: {len(self.status['failed_metrics'])} metrics")
        
        # Process each batch
        successful_batches = 0
        failed_batches = 0
        
        for i, batch in enumerate(batches, 1):
            self.log("-" * 80)
            self.log(f"Batch {i}/{len(batches)}")
            
            if self._process_batch(batch):
                successful_batches += 1
            else:
                failed_batches += 1
                self.log(f"Continuing despite failure...", "WARNING")
            
            # Small delay between batches
            time.sleep(2)
        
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
        if CREATE_BIG_CSV:
            self._create_final_csv()
    
    def _create_final_csv(self):
        """Create the final combined CSV file."""
        self.log("Creating final combined CSV file...")
        try:
            
            output_path = self.base_path / "output" / "gnm" / self.dataset / self.experiment
            
            # Load all category CSVs
            df_dict = {}
            for category in ['static', 'dynamic', 'computational', 'further']:
                csv_path = output_path / f'all_{category}_metrics_for_{self.experiment}_updated.csv'
                if csv_path.exists():
                    df_dict[category] = pd.read_csv(csv_path)
                else:
                    df_dict[category] = pd.DataFrame(columns=['eta', 'gamma', 'id'])
            
            # Create combined CSV
            create_combined_csv(output_path, self.experiment, df_dict)
            self.log("✓ Combined CSV created successfully", "SUCCESS")
            
        except Exception as e:
            self.log(f"Failed to create combined CSV: {e}", "ERROR")


def main(experiment_name: str, 
         dataset_name: str, 
         base_path: Path | str, 
         n_processes: int, 
         number_parallel_metrics: int, 
         force_recalculate_all=False, force_recalculate_specific=None):
    """Main entry point."""
    runner = RobustMetricRunner(experiment_name, dataset_name, base_path,
                                 n_processes=n_processes,
                                 number_parallel_metrics=number_parallel_metrics,
                                 force_recalculate_all=force_recalculate_all,
                                 force_recalculate_specific=force_recalculate_specific)

    try:
        runner.run()
    except KeyboardInterrupt:
        runner.log("Process interrupted by user", "WARNING")
        runner.log(f"Progress saved. Run again to continue.", "INFO")
        sys.exit(1)
    except Exception as e:
        runner.log(f"Unexpected error: {e}", "ERROR")
        runner.log(traceback.format_exc(), "ERROR")
        sys.exit(1)


if __name__ == "__main__":
        
    # experiment_name = "03_no_ring_sweeps_animal_0" # "02_ring_sweeps_animal_0" # 95_ring_seed_100_sweep_animal_206" # 94_ring_seed_testing_animal_206" # 90_ring_seed_animal_206" # 81_all_animals_10_000_animal_15" # 07_high_res_90_000_plot" 
    # 05_second_big_overnight_run_10201" # 02_test" # 07_high_res_90_000_plot" # 
    # experiment_name = "02_test" # 01_first_bigger_run_animal_0" # 00_default_animal_0" # 75_10000_samples_hopefully_no_lost_entries_gamma_-0p1_to_1_animal_206"  # 
    # For testing: "73_testing_animal_206"
    # Typical: 75_10000_samples_hopefully_no_lost_entries_gamma_-0p1_to_1_animal_206" 
    # # 75_10000_samples_hopefully_no_lost_entries_gamma_-0p1_to_1_animal_0" 
    # # "73_testing_animal_0"
    
    # dataset_name = "lexis_data" # suarez_MaMI_dataset" # hcp_schaefer_100_dataset"  # suarez_MaMI_dataset"
    # experiment_name = "12_mst_25_animal_0" 
    dataset_name = "hcp_schaefer_100_dataset" # lexis_data" # "suarez_MaMI_dataset"
    experiment_name = "11_mst_2500_animal_0" # 05_mst_animal_0_compared_with_hcp_schaefer_100" # 105_distance_metrics_mst_animal_0" # 05_mst_animal_0" # 02_ring_sweeps_animal_0" # 05_mst_animal_0" # 

    base_path = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code")
    n_processes = 8 # 10 # None # 10 # None # 12  # 12 -> not sure if this really makes things faster? # 2 # Or None, for (maximum-1) available.

    # Batch size - how many metrics to process together
    # Smaller = more robust but slower, Larger = faster but one failure affects more
    number_parallel_metrics = 2  # Process 4 metrics at a time


    main(experiment_name=experiment_name, 
         dataset_name=dataset_name, 
         base_path=base_path,
         n_processes=n_processes,
         number_parallel_metrics=number_parallel_metrics,   
         force_recalculate_all=FORCE_RECALCULATE_ALL, 
         force_recalculate_specific=FORCE_RECALCULATE_SPECIFIC
         )