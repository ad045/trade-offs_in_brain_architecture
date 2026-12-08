#!/usr/bin/env python3
"""
Compute all network metrics for the two reference network types, such that not all networks need to be re-run:
  • ring_lattice_networks   (spatially-nearest-neighbour graph, 1 instance)
  • erdos_renyi_networks    (G(100, 495) random graph, 100 instances)

Run this after generating the networks with:
  python src/preprocessing/05_generate_ring_lattice_networks.py
  python src/preprocessing/06_generate_erdos_renyi_networks.py

Once this script completes, re-run notebook_00_data_prep.py to update
all_datasets_precise_categories.pkl and include the new datasets in figures.
"""

import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import traceback
import numpy as np
from pathlib import Path

from run_runner_evaluate_further_metrics_on_matrix import (
    RobustMetricRunner,
    ALL_METRICS,
)

BASE = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code")

DATASET_CONFIGS = {
    "ring_lattice_networks": {
        "experiment_name": "05_mst_animal_0_compared_with_ring_lattice",
        "datafile":        "ring_lattice_10_percent.npy",
        "distance_matrix": "distance_matrix_100.npy",
    },
    "erdos_renyi_networks": {
        "experiment_name": "05_mst_animal_0_compared_with_erdos_renyi",
        "datafile":        "erdos_renyi_10_percent.npy",
        "distance_matrix": "distance_matrix_100.npy",
    },
}

N_PROCESSES  = 6   # parallel processes per metric batch
BATCH_SIZE   = 2   # metrics processed together
FORCE_ALL    = False


def run_dataset(dataset_name, cfg):
    networks_path = BASE / f"data/preprocessed/{dataset_name}/01_connectomes/{cfg['datafile']}"
    dist_path     = BASE / f"data/preprocessed/{dataset_name}/02_distance_matrices/{cfg['distance_matrix']}"
    output_dir    = BASE / f"output/gnm/{dataset_name}/{cfg['experiment_name']}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not networks_path.exists():
        print(f"[SKIP] Networks file not found: {networks_path}")
        return False
    if not dist_path.exists():
        print(f"[SKIP] Distance matrix not found: {dist_path}")
        return False

    networks_array = np.load(networks_path)
    print(f"\n{'='*70}")
    print(f"Dataset : {dataset_name}")
    print(f"Networks: {networks_array.shape}")
    print(f"Output  : {output_dir}")
    print(f"{'='*70}")

    runner = RobustMetricRunner(
        networks_array=networks_array,
        distance_matrix_path=dist_path,
        output_dir=output_dir,
        n_processes=N_PROCESSES,
        batch_size=BATCH_SIZE,
        dataset_name=dataset_name,
        force_recalculate_all=FORCE_ALL,
    )
    return runner.run()


if __name__ == "__main__":
    results = {}
    for ds_name, ds_cfg in DATASET_CONFIGS.items():
        try:
            ok = run_dataset(ds_name, ds_cfg)
            results[ds_name] = "OK" if ok else "FAILED"
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
            sys.exit(1)
        except Exception as e:
            print(f"[ERROR] {ds_name}: {e}")
            print(traceback.format_exc())
            results[ds_name] = f"ERROR: {e}"

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for ds, status in results.items():
        print(f"  {ds}: {status}")
    print("\nNext step: re-run notebook_00_data_prep.py to update the pkl.")
