"""Figure: empirical and reference connectomes embedded in the GNM morphospace (DeltaCon).

Produces DeltaCon_combined_mosaic_not_meaned.pdf (Fig. 6 of the manuscript).
Extracted verbatim from 00_final_deltacon.ipynb (cells 1, 2, 3, 7, 10) so that one script
makes the final artefact. Only change: the per-panel medoid marker, added 2026-09-10 in
response to reviewer feedback ("I would indicate the medoid of each group in the plot").

Run:  conda activate ma_thesis && python 00_final_deltacon_mosaic.py
"""
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path

from vizman import viz

from config import emp_dataset_and_experiment_pairs, LABEL_MAP, PROPERTY_NAMES, COLOR_SCHEME
from config import COLOR_SCHEME

from vizman import viz
viz.set_visual_style()


# CONFIG

# distance_measure = "energy" # 
distance_measure = "delta_con" # energy" # "hamming" # delta_con

base_dir = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/output/gnm")
output_path = Path(f"/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/output/trade_off_analysis/00_{distance_measure}_results")
output_path.mkdir(parents=True, exist_ok=True)

# η / γ normalisation bounds (same as original script)
ETA_MIN, ETA_MAX     = -3, 8
GAMMA_MIN, GAMMA_MAX = -0.1, 1

distance_name_in_csv_dict = {
    "hamming": "HammingDist", 
    "delta_con": "DeltaCon", 
    "energy": "MaxCrit"
}
distance_name_in_csv = distance_name_in_csv_dict[distance_measure]

csv_files = {}

datasets_to_look_at = { # emp_dataset_and_experiment_pairs
                    "suarez_MaMI_dataset": "05_mst_animal_0_compared_with_mami", 
                    
                    "lexis_data_developing": "05_mst_animal_0_compared_with_lexis_data_developing", 
                    # "lexis_data_young": "05_mst_animal_0_compared_with_lexis_data_young",
                    # "lexis_data_aging": "05_mst_animal_0_compared_with_lexis_data_aging",
                    
                    # "hcp_schaefer_100_dataset_gnm": "11_mst_2500_animal_0", 
                    # "hcp_schaefer_100_dataset": "05_mst_animal_0_compared_with_hcp_schaefer_100",
                     
                    "kaysons_generated_networks_diffusion": "05_mst_animal_0_compared_with_diffusion", 
                    "kaysons_generated_networks_propagation": "05_mst_animal_0_compared_with_propagation", 
                    #  "kaysons_generated_networks_resistance": "05_mst_animal_0_compared_with_resistance", 
                    "kaysons_generated_networks_routing": "05_mst_animal_0_compared_with_routing", 
                    # "kaysons_generated_networks_topology": "05_mst_animal_0_compared_with_topology", 
                    
                    # "lexis_data_developing_consensus_per_age_1_year": "00_pca",
                    # "lexis_data_young_consensus_per_age_1_year": "00_pca",
                    # "lexis_data_aging_consensus_per_age_1_year": "00_pca",
                    # "lexis_data_all_consensus_per_age_1_year": "00_pca",
                    # "lexis_data_all_consensus_per_age_2_year": "00_pca",

                    "ring_lattice_networks": "05_mst_animal_0_compared_with_ring_lattice_networks",
                    "erdos_renyi_networks": "05_mst_animal_0_compared_with_erdos_renyi_networks",
                }


if distance_measure == "energy": 
    datasets_to_look_at = { # emp_dataset_and_experiment_pairs
                        "suarez_MaMI_dataset": "05_mst_animal_0_compared_with_mami", 
                        
                        "lexis_data_developing": "05_mst_animal_0_compared_with_lexis_data_developing", 
                        # "lexis_data_young": "05_mst_animal_0_compared_with_lexis_data_young",
                        # "lexis_data_aging": "05_mst_animal_0_compared_with_lexis_data_aging",
                        
                        # "hcp_schaefer_100_dataset_gnm": "11_mst_2500_animal_0", 
                        # "hcp_schaefer_100_dataset": "05_mst_animal_0_compared_with_hcp_schaefer_100",
                        
                        "kaysons_generated_networks_diffusion": "05_mst_animal_0_compared_with_diffusion", 
                        "kaysons_generated_networks_propagation": "05_mst_animal_0_compared_with_propagation", 
                        #  "kaysons_generated_networks_resistance": "05_mst_animal_0_compared_with_resistance", 
                        "kaysons_generated_networks_routing": "05_mst_animal_0_compared_with_routing", 
                        # "kaysons_generated_networks_topology": "05_mst_animal_0_compared_with_topology", 
                        
                        # "lexis_data_developing_consensus_per_age_1_year": "00_pca",
                        # "lexis_data_young_consensus_per_age_1_year": "00_pca",
                        # "lexis_data_aging_consensus_per_age_1_year": "00_pca",
                        # "lexis_data_all_consensus_per_age_1_year": "00_pca",
                        # "lexis_data_all_consensus_per_age_2_year": "00_pca",
                    }


for dataset_name in datasets_to_look_at: # emp_dataset_and_experiment_pairs
    dataset_folder = dataset_name
    experiment_name = emp_dataset_and_experiment_pairs[dataset_name]
    if dataset_name == "hcp_schaefer_100_dataset_gnm": 
        # dataset_folder = "hcp_schaefer_100_dataset"
        continue
    # if "ring" in dataset_name or "erdos" in dataset_name:
    #     csv_files[dataset_name] = base_dir / f"{dataset_folder}/{experiment_name}_networks/summary_indiv_{distance_measure}_for_exp_{experiment_name}.csv" # _networks.csv"
    # else:
    csv_files[dataset_name] = base_dir / f"{dataset_folder}/{experiment_name}/summary_indiv_{distance_measure}_for_exp_{experiment_name}.csv"
    # if dataset_name == "hcp_schaefer_100_dataset_gnm":
    #     csv_files[dataset_name] = base_dir / f"{dataset_folder}/{experiment_name}/summary_indiv_{distance_measure}_for_exp_{experiment_name}.csv"

# csv_files = {
#     'humans': base_dir / f"hcp_schaefer_100_dataset/05_mst_animal_0_compared_with_hcp_schaefer_100/summary_indiv_{distance_measure}_for_exp_05_mst_animal_0_compared_with_hcp_schaefer_100.csv",
#     'diffusion': base_dir / f"kaysons_generated_networks_diffusion/05_mst_animal_0_compared_with_diffusion/summary_indiv_{distance_measure}_for_exp_05_mst_animal_0_compared_with_diffusion.csv",
#     'propagation': base_dir / f"kaysons_generated_networks_propagation/05_mst_animal_0_compared_with_propagation/summary_indiv_{distance_measure}_for_exp_05_mst_animal_0_compared_with_propagation.csv",
#     'routing': base_dir / f"kaysons_generated_networks_routing/05_mst_animal_0_compared_with_routing/summary_indiv_{distance_measure}_for_exp_05_mst_animal_0_compared_with_routing.csv",
#     'mami': base_dir / f"suarez_MaMI_dataset/05_mst_animal_0_compared_with_mami/summary_indiv_{distance_measure}_for_exp_05_mst_animal_0_compared_with_mami.csv"
# }


from mpl_toolkits.axes_grid1 import make_axes_locatable


datasets_to_look_at = { # emp_dataset_and_experiment_pairs
                    "lexis_data_developing": "05_mst_animal_0_compared_with_lexis_data_developing", # 0 
                    "suarez_MaMI_dataset": "05_mst_animal_0_compared_with_mami",  # 1
                     
                    "erdos_renyi_networks": "05_mst_animal_0_compared_with_erdos_renyi_networks", # 2
                    "ring_lattice_networks": "05_mst_animal_0_compared_with_ring_lattice_networks", # 3
                    
                    "kaysons_generated_networks_diffusion": "05_mst_animal_0_compared_with_diffusion", # 4
                    "kaysons_generated_networks_propagation": "05_mst_animal_0_compared_with_propagation", # 5
                    "kaysons_generated_networks_routing": "05_mst_animal_0_compared_with_routing", # 6
                }


new_label_dict = { # emp_dataset_and_experiment_pairs
                    "lexis_data_developing": "HCP-D", # Dev.", # "05_mst_animal_0_compared_with_lexis_data_developing", # 0 
                    "suarez_MaMI_dataset": "MaMI",  # "05_mst_animal_0_compared_with_mami",  # 1
                     
                    "erdos_renyi_networks": "ER", # "05_mst_animal_0_compared_with_erdos_renyi_networks", # 2
                    "ring_lattice_networks": "RL", # Econ.", # "05_mst_animal_0_compared_with_ring_lattice_networks", # 3

                    "kaysons_generated_networks_diffusion": "Diff.", # "05_mst_animal_0_compared_with_diffusion", # 4
                    "kaysons_generated_networks_propagation": "Prop.", # "05_mst_animal_0_compared_with_propagation", # 5
                    "kaysons_generated_networks_routing": "Rout.", # "05_mst_animal_0_compared_with_routing", # 6
                }

# new_labels = ["Dev.", "MaMI", "ER", "Econ.", "Diff.", "Prop.", "Rout."]


# INDIVIDUAL 

# network_names = list(csv_files.keys())   # 7 entries expected
network_names = list(datasets_to_look_at.keys())
new_labels = [new_label_dict[name] for name in network_names]

mosaic = [
    [network_names[0], network_names[2], network_names[4]],
    [network_names[1], network_names[3], network_names[5]],
    ['boxplot',        'boxplot',        network_names[6]],
]

fig, axs = plt.subplot_mosaic(
    mosaic,
    figsize=viz.cm_to_inch((18, 16)),
    dpi=100,
)

# ── 1. Heatmap panels ─────────────────────────────────────────────────────────
all_minima = {}
medoids = {}

for pos_idx, network_name in enumerate(network_names):
    csv_path = csv_files[network_name]
    
    print(f"Processing {network_name}...")
    ax = axs[network_name]

    # ── Load & deduplicate columns ────────────────────────────────────────────
    df = pd.read_csv(csv_path)
    all_keys = set(df.keys())
    keys = set([k.replace("_x","").replace("_y","").replace("_z","") for k in all_keys])
    keys -= {'eta', 'filename', 'id', 'gamma', 'network_index'}
    first_versions = []
    for key in keys:
        for suffix in ["", "_x", "_y", "_z"]:
            candidate = key + suffix
            if candidate in all_keys:
                first_versions.append(candidate)
                break
    df = df[first_versions + ['eta', 'id', 'gamma', 'network_index']]
    print(f"  {len(df.keys())} columns retained")

    # df_mean = df # 
    df_mean_2 = df.groupby(["eta", "gamma"]).mean().reset_index()

    # Update shared axis limits
    # if X_MIN is None:
    X_MIN, X_MAX = df_mean_2["eta"].min(),   df_mean_2["eta"].max()
    Y_MIN, Y_MAX = df_mean_2["gamma"].min(), df_mean_2["gamma"].max()

    # ── Per-subject minima ────────────────────────────────────────────────────
    distance_measure_columns = [c for c in df_mean_2.columns if f"{distance_name_in_csv}_subject_" in c]
    df_mean_2[f"{distance_name_in_csv}_mean"] = df_mean_2[distance_measure_columns].mean(axis=1)

    minima_eta, minima_gamma, minima_distances = [], [], []
    for col in distance_measure_columns:
        min_idx = df[col].idxmin()
        minima_eta.append(df.loc[min_idx, "eta"])
        minima_gamma.append(df.loc[min_idx, "gamma"])
        minima_distances.append(df.loc[min_idx, col])

    # Medoid: the actual best-fit point minimising total distance to the others.
    # Raw (eta, gamma) Euclidean distance, matching the medoid table in the manuscript.
    # ponytail: eta spans 11 units and gamma only 1.1, so eta dominates this metric;
    # switch to normalised units here AND in the manuscript table if that ever matters.
    _pts = np.column_stack([minima_eta, minima_gamma])
    _d = np.linalg.norm(_pts[:, None] - _pts[None], axis=-1)
    _medoid = _pts[_d.sum(axis=1).argmin()]
    medoids[network_name] = _medoid

    all_minima[network_name] = {
        'eta': minima_eta, 'gamma': minima_gamma, 'medoid': _medoid,
        'df_mean': df_mean_2, # .loc[min_idx, "eta"],
        'minima_distances': minima_distances
    }
    print(f"  Found {len(minima_eta)} minima")

    # ── Heatmap ───────────────────────────────────────────────────────────────
    pivot = df_mean_2.pivot(index="gamma", columns="eta", values=f"{distance_name_in_csv}_mean")
    im = ax.imshow(
        pivot,
        extent=(df_mean_2["eta"].min(), df_mean_2["eta"].max(),
                df_mean_2["gamma"].min(), df_mean_2["gamma"].max()),
        origin='lower', aspect='auto', cmap="Grays",
    )
    ax.set_title(LABEL_MAP[network_name])

    # Determine grid position for axis-label / tick decisions
    col_idx = mosaic[pos_idx // 3][pos_idx % 3]   # same as network_name
    row = pos_idx // 3
    col = pos_idx % 3

    if pos_idx == 0 or pos_idx == 1: # left column
        ax.set_ylabel(PROPERTY_NAMES["gamma"])
        ax.set_yticks([-0.1, 0, 1])
    else:
        ax.set_yticks([])

    if pos_idx in [6]: # , 3, 4]:                         # bottom row (only Routing here)
        ax.set_xlabel(PROPERTY_NAMES["eta"])
        ax.set_xticks([-8, 0, 3])
    else:
        ax.set_xticks([])

    # Colorbar on right column panels only
    # if col == 2:
    if pos_idx in [4, 5, 6]: 
        plt.colorbar(im, ax=ax, label=f"Mean {distance_name_in_csv.capitalize()}")
    else:
        plt.colorbar(im, ax=ax)

    # MINIMA Scatter
    ax.scatter(minima_eta, minima_gamma,
               color=COLOR_SCHEME[network_name],
               s=20, label='Minima', edgecolor="none", # 'black', 
               alpha=1 if "kayson" in network_name else 0.2
               )
    # Get unique minima points (since some subjects might share the same minima)
    unique_points = set(zip(minima_eta, minima_gamma))
    ax.scatter(*zip(*unique_points),
               color="none", # COLOR_SCHEME[network_name],
               s=20, label='Minima', 
               edgecolor='black', 
               alpha=1)
    
    
    # LIGHT GREEN DOT SHOWING WHERE DEVELOPING CLUSTERS APPROXIMATELY
    # # plot point (-4, 0.5) in light green to indicate the location of the minima for the developing dataset, which is not included in this plot but serves as a reference point.
    # x_pos = -4
    # y_pos = -0.05  # just inside the bottom of the gamma range
    # ax.scatter([x_pos], [y_pos], color="lightgreen", s=40, edgecolor="black")

    # if "kayson" in network_name:
    print(network_name, "Min eta:", np.round(np.mean(minima_eta), 2), 
                            "Min gamma:", np.round(np.mean(minima_gamma), 2),
                            "Min distance:", np.round(np.mean(minima_distances), 2))
    # MEDOID marker: larger point with a white halo so it reads on the grey surface
    MARKER = "x" # "o"
    SIZE_MARKER = 100 # 110
    ax.scatter(*_medoid, 
                marker=MARKER,
                s=SIZE_MARKER*1.1,
                zorder=5,
                color="white", # COLOR_SCHEME[network_name],
                edgecolor='white', 
                linewidth=5 # 1.6
                )
    ax.scatter(*_medoid, 
                marker=MARKER,
                s=SIZE_MARKER,
                zorder=6,
                color=COLOR_SCHEME[network_name],
                edgecolor='white', 
                linewidth=4 # 1.6
                )
    print(f"  medoid: eta={_medoid[0]:.2f}, gamma={_medoid[1]:.2f}")

    # Enforce shared limits
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    




# ── 2. Boxplot panel ──────────────────────────────────────────────────────────
ax_box = axs['boxplot']

boxplot_data, labels, colors_list = [], [], []

for network_name in network_names: # all_minima:
    df_mean = all_minima[network_name]['df_mean']
    if f'{distance_name_in_csv}_mean' not in df_mean.columns:
        dcols = [c for c in df_mean.columns if f"{distance_name_in_csv}_subject_" in c]
        df_mean[f'{distance_name_in_csv}_mean'] = df_mean[dcols].mean(axis=1)

    lowest_100 = df_mean[f'{distance_name_in_csv}_mean'].nsmallest(100).values
    boxplot_data.append(lowest_100)
    labels.append(LABEL_MAP[network_name])
    colors_list.append(COLOR_SCHEME[network_name])

# Scatter jitter
for i, data in enumerate(boxplot_data):
    x = np.random.normal(i + 1, 0.1, size=len(data))
    ax_box.scatter(x, data, color=colors_list[i],
                   s=5, alpha=0.6, edgecolor='black', linewidth=0)

bp = ax_box.boxplot(
    boxplot_data, labels=labels,
    patch_artist=True, showfliers=False,
    medianprops=dict(color='black', linewidth=1),
)
for patch, color in zip(bp['boxes'], colors_list):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)

ax_box.set_ylabel(f'{distance_name_in_csv.capitalize()} Mean')
# ax_box.set_title(f'100 Lowest {distance_name_in_csv.capitalize()} Values') #  per Network Type')
ax_box.set_title(f'DeltaCon values of 100 best fitting GNMs') #  per Network Type')
ax_box.grid(axis='y', alpha=0.3, linestyle='--')

# Print x ticks and new_labels 
print("Original x-ticks:", ax_box.get_xticks())
print(labels)
print("New labels:", new_labels)

ax_box.set_xticklabels(new_labels, ha='center') # rotation=45,
# Stagger every other x-tick label slightly lower to avoid overlap
# for j, tick in enumerate(ax_box.get_xticklabels()):
#     if j % 2 == 0:
#         tick.set_y(tick.get_position()[1] - 0.05)
line_min_max = ax_box.get_ylim()
ax_box.vlines(2.5, line_min_max[0], line_min_max[1], colors='gray', linestyles='dashed', alpha=0.5)
ax_box.vlines(4.5, line_min_max[0], line_min_max[1], colors='gray', linestyles='dashed', alpha=0.5)

# After building the boxplot, balance its width to match heatmap columns:
# divider = make_axes_locatable(ax_box)
# cax_dummy = divider.append_axes("right", size="5%", pad=0.05)
# cax_dummy.set_visible(False) 

# ── Final touches ─────────────────────────────────────────────────────────────
# plt.suptitle("   ") # distance_name_in_csv.capitalize())
plt.tight_layout()
plt.savefig(output_path / f"{distance_name_in_csv}_combined_mosaic_not_meaned.pdf", bbox_inches="tight")
print(output_path / f"{distance_name_in_csv}_combined_mosaic_not_meaned.pdf")
# plt.show()  # headless


# Print mean and std for each boxplot group 
for label, data in zip(labels, boxplot_data):
    mean = np.mean(data)
    std = np.std(data)
    print(f"{label}: ${mean:.2f} \\pm {std:.3f}$")
