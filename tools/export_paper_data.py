"""Export the data that underlies every figure in the paper into `paper_data/`.

This is the provenance record for the published data: it reads the local analysis
output (which lives outside this repo, see FOURD_LAB_ROOT) and writes small,
self-describing files that ship with the repository.

Run from the repository root:

    python tools/export_paper_data.py

Outputs (see paper_data/README.md for the full description):

    paper_data/properties/*.csv.gz   property tables, one per dataset
    paper_data/networks/*.npz        the networks themselves
"""

from __future__ import annotations

import gzip
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.utils.extract_params_from_filenames import get_eta_gamma_id_from_filename  # noqa: E402

LAB_ROOT = Path(os.environ.get(
    "FOURD_LAB_ROOT",
    "/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code",
))

TRADE_OFF = LAB_ROOT / "output_thesis" / "00_trade_off_analysis_fixed_ipc"
AGE_FOLDER = LAB_ROOT / "output_thesis" / "00_trade_off_analysis"
PREP = LAB_ROOT / "data" / "preprocessed"

GNM_EXPERIMENT = "11_mst_2500_animal_0"
GNM_RUN = LAB_ROOT / "output" / "gnm" / "hcp_schaefer_100_dataset" / GNM_EXPERIMENT

OUT = REPO / "paper_data"
PROPS = OUT / "properties"
NETS = OUT / "networks"

# Dataset key in the pooled pickle -> file stem in paper_data/properties/
DATASET_FILES = {
    "hcp_schaefer_100_dataset_gnm": "gnm_hcp_mst_2500",
    "suarez_MaMI_dataset": "mami",
    "erdos_renyi_networks": "reference_erdos_renyi",
    "ring_lattice_networks": "reference_ring_lattice",
    "kaysons_generated_networks_routing": "reference_routing",
    "kaysons_generated_networks_diffusion": "reference_diffusion",
    "kaysons_generated_networks_propagation": "reference_propagation",
}


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  {path.relative_to(REPO)}  ({df.shape[0]} x {df.shape[1]}, "
          f"{path.stat().st_size / 1e6:.1f} MB)")


def gnm_eta_gamma_id() -> pd.DataFrame:
    """The (eta, gamma, id) key of the 25,000 GNM rows, in pooled-pickle row order.

    The pooled pickle drops these three columns, but they are the merge key of the
    five source metric CSVs, so re-running that merge recovers them in the same
    row order. `verify_gnm_key` checks that row-for-row.
    """
    files = {
        "fundamental": f"all_metrics_for_{GNM_EXPERIMENT}.csv",
        "static": f"all_static_metrics_for_{GNM_EXPERIMENT}_updated.csv",
        "dynamic": f"all_dynamic_metrics_for_{GNM_EXPERIMENT}_updated.csv",
        "computational": f"all_computational_metrics_for_{GNM_EXPERIMENT}_updated.csv",
        "further": f"all_further_metrics_for_{GNM_EXPERIMENT}_updated.csv",
    }
    dfs = {k: pd.read_csv(GNM_RUN / f) for k, f in files.items()}
    df = dfs["fundamental"]
    for key in ("static", "dynamic", "computational", "further"):
        df = df.merge(dfs[key], on=["eta", "gamma", "id"], how="left",
                      suffixes=("", f"_{key}"))
    return df.loc[:, ~df.columns.duplicated()]


def verify_gnm_key(merged: pd.DataFrame, pooled: pd.DataFrame) -> None:
    """Assert the re-merged CSVs are the pooled GNM table row-for-row."""
    assert len(merged) == len(pooled), f"{len(merged)} != {len(pooled)}"
    shared = [c for c in pooled.columns if c in merged.columns]
    assert len(shared) == len(pooled.columns), "pooled table has unexpected columns"
    for c in shared:
        assert np.allclose(merged[c].to_numpy(float), pooled[c].to_numpy(float),
                           equal_nan=True, rtol=1e-9), f"column {c} differs"
    print(f"  verified: all {len(shared)} GNM property columns match row-for-row")


def export_properties() -> pd.DataFrame:
    """Write one property table per dataset. Returns the GNM (eta, gamma, id) key."""
    print("Property tables:")
    pooled = pd.read_pickle(TRADE_OFF / "all_datasets_precise_categories.pkl")

    merged = gnm_eta_gamma_id()
    gnm = pooled["hcp_schaefer_100_dataset_gnm"]
    verify_gnm_key(merged[gnm.columns.tolist()], gnm)
    key = merged[["eta", "gamma", "id"]].reset_index(drop=True)

    for dataset, stem in DATASET_FILES.items():
        df = pooled[dataset].copy()
        if dataset == "hcp_schaefer_100_dataset_gnm":
            df = pd.concat([key, df.reset_index(drop=True)], axis=1)
        elif dataset == "suarez_MaMI_dataset":
            meta = pd.read_csv(
                PREP / "suarez_MaMI_dataset" / "04_further_info"
                / "names_of_animals_with_preprocessed_connectomes_50_processed.csv"
            ).reset_index(drop=True)
            meta = meta if len(meta) == len(df) else meta.iloc[df.index].reset_index(drop=True)
            cols = ["animal", "common_name", "species", "family", "order",
                    "brain_weight_g", "brain_volume_cm3"]
            df.insert(0, "animal_row", df.index)
            df = pd.concat([df.reset_index(drop=True), meta[cols]], axis=1)
        _write(df, PROPS / f"{stem}.csv.gz")

    return key


def pack(stack: np.ndarray) -> np.ndarray:
    """Bit-pack the upper triangle of a stack of symmetric binary adjacency matrices."""
    n = stack.shape[-1]
    iu = np.triu_indices(n, k=1)
    flat = (stack[:, iu[0], iu[1]] > 0).astype(np.uint8)
    return np.packbits(flat, axis=1)


def export_gnm_networks(key: pd.DataFrame) -> None:
    """Bit-pack the 25,000 GNM networks in the same row order as the property table."""
    print("GNM networks:")
    by_key = {}
    for f in (GNM_RUN / "generated_networks").glob("*.npy"):
        eta, gamma, net_id = get_eta_gamma_id_from_filename(f.name)
        by_key[(round(eta, 6), round(gamma, 6), net_id)] = f
    print(f"  found {len(by_key)} network files")

    wanted = [(round(e, 6), round(g, 6), int(i))
              for e, g, i in key.itertuples(index=False, name=None)]
    missing = [k for k in wanted if k not in by_key]
    assert not missing, f"{len(missing)} property rows have no network file, e.g. {missing[:3]}"

    first = np.load(by_key[wanted[0]]).reshape(-1, 100, 100)[0]
    assert np.array_equal(first, first.T), "GNM networks are expected to be symmetric"

    packed = np.empty((len(wanted), int(np.ceil(100 * 99 / 2 / 8))), dtype=np.uint8)
    for i, k in enumerate(wanted):
        packed[i] = pack(np.load(by_key[k]).reshape(-1, 100, 100))[0]
        if (i + 1) % 5000 == 0:
            print(f"  packed {i + 1}/{len(wanted)}")

    out = NETS / "gnm_networks.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, packed_upper_triangle=packed, n_nodes=np.int64(100),
        eta=key["eta"].to_numpy(float), gamma=key["gamma"].to_numpy(float),
        replicate=key["id"].to_numpy(int),
    )
    print(f"  {out.relative_to(REPO)}  ({packed.shape[0]} networks, "
          f"{out.stat().st_size / 1e6:.1f} MB)")


def export_other_networks() -> None:
    """Reference networks, the GNM seed and the Schaefer-100 distance matrix.

    No HCP-D data is exported. HCP-D is distributed by the Human Connectome Project
    under its own data use terms, so neither the individual connectomes nor the
    per-age consensus networks are redistributed from this repository.
    """
    print("Reference and consensus networks:")
    refs = {
        "routing": "kaysons_generated_networks_routing/01_connectomes/routing_10_percent.npy",
        "diffusion": "kaysons_generated_networks_diffusion/01_connectomes/diffusion_10_percent.npy",
        "propagation": "kaysons_generated_networks_propagation/01_connectomes/propagation_10_percent.npy",
        "topology": "kaysons_generated_networks_topology/01_connectomes/topology_10_percent.npy",
        "ring_lattice": "ring_lattice_networks/01_connectomes/ring_lattice_10_percent.npy",
        "erdos_renyi": "erdos_renyi_networks/01_connectomes/erdos_renyi_10_percent.npy",
    }
    arrays = {}
    for name, rel in refs.items():
        a = np.load(PREP / rel).reshape(-1, 100, 100)
        arrays[name] = pack(a)
        arrays[f"{name}_n"] = np.int64(a.shape[0])
    out = NETS / "reference_networks.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, n_nodes=np.int64(100), **arrays)
    print(f"  {out.relative_to(REPO)}  ({out.stat().st_size / 1e6:.2f} MB)")

    out = NETS / "gnm_seed_and_distances.npz"
    np.savez_compressed(
        out,
        seed_mst=pack(np.load(PREP / "seeds" / "mst_schaeffer.npy").reshape(-1, 100, 100)),
        n_nodes=np.int64(100),
        # Euclidean distances between Schaefer-100 parcel centroids. This is atlas
        # geometry, identical for every subject, and carries no HCP-D subject data,
        # despite living under the HCP-D folder.
        distance_matrix=np.load(
            PREP / "lexis_data_developing" / "02_distance_matrices" / "distance_matrix_100.npy"
        ).astype(np.float32),
    )
    print(f"  {out.relative_to(REPO)}  ({out.stat().st_size / 1e3:.0f} kB)")


def export_mami_networks() -> None:
    """The 224 preprocessed MaMI connectomes and their distance matrices.

    Row order matches `paper_data/properties/mami.csv.gz`: both drop animal 95,
    the one connectome that was not fully connected after thresholding, so row i
    here is row i there (`animal_row` records the original 0-224 index).
    """
    print("MaMI networks:")
    mami = PREP / "suarez_MaMI_dataset"
    nets = np.load(mami / "01_connectomes" / "00_connectomes_50_bin_wo_idx_95.npy")
    nets = nets.reshape(-1, 100, 100)
    assert np.array_equal(nets, np.transpose(nets, (0, 2, 1))), "MaMI networks must be symmetric"
    assert set(np.unique(nets)) <= {0, 1}, "MaMI networks must be binary"

    props = pd.read_csv(PROPS / "mami.csv.gz", usecols=["animal_row"])
    assert len(props) == nets.shape[0], f"{len(props)} property rows vs {nets.shape[0]} networks"

    dist = np.load(mami / "02_distance_matrices"
                   / "distance_matrix_50_scaled_to_schaeffer_wo_idx_95.npy").copy()
    dist_native = np.load(mami / "02_distance_matrices" / "distance_matrix_50_wo_idx_95.npy")
    # The z-rescaling to the Schaefer-100 distribution was applied to the whole matrix,
    # so it mapped the zero diagonal to a constant offset. Nothing in the analysis reads
    # the diagonal (no self-loops), but a published distance matrix should have d_ii = 0.
    dist[:, np.arange(100), np.arange(100)] = 0.0

    out = NETS / "mami_networks.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        packed_upper_triangle=pack(nets),
        n_nodes=np.int64(100),
        animal_row=props["animal_row"].to_numpy(int),
        distance_matrix_rescaled=dist.astype(np.float32),
        distance_matrix_native=dist_native.astype(np.float32),
    )
    print(f"  {out.relative_to(REPO)}  ({nets.shape[0]} networks, "
          f"{out.stat().st_size / 1e6:.1f} MB)")


def demo() -> None:
    """Round-trip check: packing then unpacking reproduces a binary network."""
    rng = np.random.default_rng(0)
    a = (rng.random((3, 100, 100)) < 0.1).astype(np.uint8)
    a = np.triu(a, 1)
    a = a + np.transpose(a, (0, 2, 1))
    packed = pack(a)
    iu = np.triu_indices(100, k=1)
    bits = np.unpackbits(packed, axis=1)[:, : len(iu[0])]
    back = np.zeros_like(a)
    back[:, iu[0], iu[1]] = bits
    back = back + np.transpose(back, (0, 2, 1))
    assert np.array_equal(a, back), "pack/unpack round trip failed"
    print("demo: pack/unpack round trip ok")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo()
        raise SystemExit(0)
    demo()
    OUT.mkdir(exist_ok=True)
    key = export_properties()
    export_other_networks()
    export_mami_networks()
    export_gnm_networks(key)
    print("\nDone.")
