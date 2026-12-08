"""Read the bit-packed networks in `paper_data/networks/*.npz`.

Each network is a binary, symmetric, 100-node adjacency matrix at 10% density. Only
the upper triangle is stored, bit-packed with `numpy.packbits`, which is why a raw
`np.load` gives you `uint8` rows rather than matrices.

    from paper_data.unpack import unpack_npz

    gnm  = unpack_npz("paper_data/networks/gnm_networks.npz")    # (25000, 100, 100)
    mami = unpack_npz("paper_data/networks/mami_networks.npz")   # (224, 100, 100)

Row i of each stack is row i of the matching table in `paper_data/properties/`.

`reference_networks.npz` holds one packed array per reference network type
(`routing`, `diffusion`, `propagation`, `topology`, `ring_lattice`, `erdos_renyi`),
so pass the key you want:

    rings = unpack_npz("paper_data/networks/reference_networks.npz", key="ring_lattice")

The float arrays in these archives (the distance matrices, and `distance_matrix`
in `gnm_seed_and_distances.npz`) are not packed - read them with `np.load`.

Run this file to self-check every archive in paper_data/:

    python paper_data/unpack.py
"""

from __future__ import annotations

import numpy as np


def unpack(packed: np.ndarray, n_nodes: int) -> np.ndarray:
    """Expand bit-packed upper triangles into full symmetric adjacency matrices."""
    iu = np.triu_indices(n_nodes, k=1)
    bits = np.unpackbits(np.atleast_2d(packed), axis=1)[:, : len(iu[0])]
    out = np.zeros((bits.shape[0], n_nodes, n_nodes), dtype=np.uint8)
    out[:, iu[0], iu[1]] = bits
    return out + np.transpose(out, (0, 2, 1))


def unpack_npz(path, key: str = "packed_upper_triangle") -> np.ndarray:
    """Load one packed array from an .npz in `paper_data/networks/` and expand it."""
    with np.load(path) as z:
        return unpack(z[key], int(z["n_nodes"]))


def _check(name: str, nets: np.ndarray, expected_rows: int) -> None:
    assert nets.shape == (expected_rows, 100, 100), f"{name}: {nets.shape}"
    assert set(np.unique(nets)) <= {0, 1}, f"{name}: must be binary"
    assert np.array_equal(nets, np.transpose(nets, (0, 2, 1))), f"{name}: must be symmetric"
    assert np.all(nets[:, np.arange(100), np.arange(100)] == 0), f"{name}: no self-loops"
    edges = nets.sum(axis=(1, 2)) // 2
    assert edges.min() == edges.max() == 495, f"{name}: edges {edges.min()}-{edges.max()}"
    print(f"  ok  {name:24s} {nets.shape[0]:6d} networks, 495 edges each")


def main() -> None:
    from pathlib import Path

    here = Path(__file__).resolve().parent
    nets = here / "networks"

    print("networks:")
    _check("gnm_networks", unpack_npz(nets / "gnm_networks.npz"), 25_000)
    _check("mami_networks", unpack_npz(nets / "mami_networks.npz"), 224)
    with np.load(nets / "reference_networks.npz") as z:
        for key in ("routing", "diffusion", "propagation", "topology",
                    "ring_lattice", "erdos_renyi"):
            n = unpack(np.atleast_2d(z[key]), int(z["n_nodes"]))
            assert n.shape[0] == int(z[f"{key}_n"]), key
            assert set(np.unique(n)) <= {0, 1}, key
            assert np.array_equal(n, np.transpose(n, (0, 2, 1))), key
            print(f"  ok  reference/{key:14s} {n.shape[0]:6d} networks, "
                  f"{int(n.sum(axis=(1, 2)).mean()) // 2} edges (mean)")
    with np.load(nets / "gnm_seed_and_distances.npz") as z:
        seed = unpack(np.atleast_2d(z["seed_mst"]), int(z["n_nodes"]))
        assert seed.sum() // 2 == 99, "MST seed must have 99 edges"
        d = z["distance_matrix"]
        assert np.allclose(d, d.T) and np.allclose(np.diag(d), 0), "distance matrix"
        print("  ok  gnm seed (99 edges) and Schaefer-100 distance matrix")

    print("row alignment with properties/:")
    import pandas as pd

    props = here / "properties"
    gnm = pd.read_csv(props / "gnm_hcp_mst_2500.csv.gz", usecols=["eta", "gamma", "id"])
    with np.load(nets / "gnm_networks.npz") as z:
        assert np.allclose(gnm["eta"], z["eta"]) and np.allclose(gnm["gamma"], z["gamma"])
        assert np.array_equal(gnm["id"].to_numpy(), z["replicate"])
    print(f"  ok  gnm_networks       <-> gnm_hcp_mst_2500.csv.gz ({len(gnm)} rows)")

    mami = pd.read_csv(props / "mami.csv.gz", usecols=["animal_row"])
    with np.load(nets / "mami_networks.npz") as z:
        assert np.array_equal(mami["animal_row"].to_numpy(), z["animal_row"])
        for key in ("distance_matrix_rescaled", "distance_matrix_native"):
            d = z[key]
            assert d.shape == (224, 100, 100), key
            assert np.allclose(d, np.transpose(d, (0, 2, 1))), key
            assert np.allclose(d[:, np.arange(100), np.arange(100)], 0), key
    print(f"  ok  mami_networks      <-> mami.csv.gz ({len(mami)} rows, 2 distance matrices)")
    print("\nall checks passed")


if __name__ == "__main__":
    main()
