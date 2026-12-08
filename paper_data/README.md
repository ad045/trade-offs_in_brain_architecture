# paper_data

All generated networks, and the networks derived from the empirical MaMI connectomes (the MaMI connectomes are derived from are version their owners distributed on Zenodo (https://zenodo.org/records/7143143) under CC BY 4.0, so the preprocessed versions are included
here) HCP-D is distributed by the Human Connectome Project subject to its data use
terms, so no HCP-D data is included in any form - neither individual connectomes nor
the per-age consensus networks. Obtain HCP-D from the HCP and preprocess it with this
repository's pipeline to reproduce the HCP-D analyses.


## networks/

Binary, symmetric, 100-node adjacency matrices at 10% density. Only the upper triangle
is stored, bit-packed with `numpy.packbits`. Expand them with the helper (`python paper_data/unpack.py`):

```python
from paper_data.unpack import unpack_npz

nets = unpack_npz("paper_data/networks/gnm_networks.npz")   # (25000, 100, 100), 0/1
```

| Network type | File | Contents |
|---|---|---|
| The generated GNM networks | `gnm_networks.npz` | the 25,000 synthetic networks, plus the `eta`, `gamma` and `replicate` arrays. Row *i* of this file is row *i* of `properties/gnm_hcp_mst_2500.csv.gz`. |
| MaMI networks | `mami_networks.npz` | the 224 preprocessed MaMI connectomes, plus `animal_row` (index into the original 225), `distance_matrix_rescaled` (float32, the one used in the paper) and `distance_matrix_native` (float32, before rescaling). Row *i* of this file is row *i* of `properties/mami.csv.gz`. |
| Reference networks | `reference_networks.npz` | the reference networks, one packed array per key: `routing`, `diffusion`, `propagation`, `topology` (communication-optimised, YANAT), `ring_lattice`, `erdos_renyi` (100 realisations). Pass the key: `unpack_npz(path, key="ring_lattice")`. |
| GNM seed and distances | `gnm_seed_and_distances.npz` | the minimum-spanning-tree seed every GNM run starts from (`seed_mst`, packed) and the Schaefer-100 Euclidean `distance_matrix` the GNM and all distance-dependent properties use (float32, not packed). |


## How the GNM networks were generated

A 50 x 50 grid over `eta` in [-8, 3] and `gamma` in [-0.1, 1], 10 replicates per cell,
under the matching-index rule, grown from the MST seed to 495 edges (10% density) on the
Schaefer-100 geometry. The full configuration is
`configs/config_gnm_paper_sweep.yaml`.


## properties/

Properties of the derived networks, where in each CVS one row represents one network.
146-147 property columns are present for the fully processed datasets; the reference
networks have fewer because a few properties are undefined for them. 

| Network type | File | Rows | Row identifier |
|---|---|---|---|
| The generated GNM networks | `gnm_hcp_mst_2500.csv.gz` | 25,000 | `eta`, `gamma`, `id` (replicate 0-9) |
| MaMI networks | `mami.csv.gz` | 224 | `animal_row`, plus `animal`, `common_name`, `species`, `family`, `order`, `brain_weight_g`, `brain_volume_cm3` |
| Reference networks (except for ER networks) | `reference_routing.csv.gz`, `reference_diffusion.csv.gz`, `reference_propagation.csv.gz`, `reference_ring_lattice.csv.gz` | 1 each | - |
| Reference ER networks | `reference_erdos_renyi.csv.gz` | 100 | row index = realisation |

MaMI has 224 rather than 225 rows because one animal was not fully connected after
thresholding and was excluded; `animal_row` records record which original rows survived.


<!-- ### Sources
This folder was produced by `tools/export_paper_data.py`
from the analysis output; re-running it
regenerates this directory byte for byte. -->