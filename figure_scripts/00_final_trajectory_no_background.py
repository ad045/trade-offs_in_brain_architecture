"""Developmental trajectory panel, GNM background scatter removed.

Same PCA, consensus networks, smoothing spline and styling as cell 10 of
00_final_age_and_phylogeny_inserting_consensuses.ipynb - only the grey 25k GNM
cloud is dropped. The Pareto / PERMANOVA blocks of that notebook are not needed
for this panel and are not rerun.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection
from pathlib import Path
from scipy.interpolate import make_smoothing_spline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from vizman import viz

BASE       = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code")
OUTPUT_DIR = BASE / "output/trade_off_analysis/04_age_and_phylogeny"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PKL_PATH           = BASE / "output_thesis/00_trade_off_analysis/all_datasets_precise_categories.pkl"
PKL_PATH_CONSENSUS = BASE / "output_thesis/00_trade_off_analysis/all_datasets_precise_categories_age_consensus.pkl"

AGE_CMAP = LinearSegmentedColormap.from_list("age", ["#E6B212", "#C74800", "#BF003F"])
width_of_figure = 18 / 4

CHOSEN_CLUSTERS = {
    "Wiring Economy": [
        "wiring_cost",
        "proportion_long_range_connections_0.3956",
    ],
    "Global Integration": [
        "ollivier_ricci_curvature_orc_min",
        "ollivier_ricci_curvature_orc_skewness",
        "rich_club_coefficient_rc_k_at_max",
        "global_efficiency",
        "omega",
    ],
    "Local Segregation": [
        "modularity",
        "directed_simplices_count",
        "directed_simplices_max_size",
        "participation_coefficient_pc_frac_connector",
        "participation_coefficient_n_communities",
        "participation_coefficient_pc_std",
    ],
    "Communication Efficiency": [
        "diffusion_efficiency",
        "propagation_efficiency",
        "nct_control_std",
        "spectral_gap",
        "synchronizability_eigenratio_eigenratio",
        "spectral_radius",
    ],
    "Computational Capacity": [
        "ipc_ipc_deg1_mean",
        "ipc_ipc_deg2_mean",
        "departure_from_normality_schur",
        "repertoire_sweep_weighted_by_distances_T_critical",
        "repertoire_sweep_weighted_by_distances_size_critical",
        "repertoire_sweep_weighted_by_distances_diversity_critical",
    ],
    "Robustness": [
        "targeted_attack_robustness_rob_targeted_auc",
        "targeted_attack_robustness_rob_ratio",
        "algebraic_connectivity_fiedler_value",
        "algebraic_connectivity_laplacian_spectral_gap",
    ],
}
selected_property_list = [p for v in CHOSEN_CLUSTERS.values() for p in v]

ages = np.array([i for i in range(6, 22 + 1)])

# ── PCA fitted on the 25k GNM networks, consensus networks transformed into it ──
with open(PKL_PATH, "rb") as f:
    datasets = pickle.load(f)
with open(PKL_PATH_CONSENSUS, "rb") as f:
    dataset_consensus = pickle.load(f)

df_gnm  = datasets["hcp_schaefer_100_dataset_gnm"]
df_mami = datasets["suarez_MaMI_dataset"]

common_cols = set(df_gnm.columns).intersection(df_mami.columns)
gnm_sub = df_gnm[list(common_cols)].replace([np.inf, -np.inf], np.nan)
valid_cols = gnm_sub.columns[gnm_sub.notna().all()].tolist()
valid_cols = list(set(selected_property_list).intersection(set(valid_cols)))
gnm_sub = gnm_sub[valid_cols]
print(f"Common valid features: {len(valid_cols)}")

scaler = StandardScaler()
gnm_scaled = scaler.fit_transform(gnm_sub)
pca = PCA(n_components=10, random_state=42)
pca.fit(gnm_scaled)
ev = pca.explained_variance_ratio_ * 100
print(f"PC1: {ev[0]:.1f}%  PC2: {ev[1]:.1f}%  PC3: {ev[2]:.1f}%")


def embed(df):
    sub = df[valid_cols].replace([np.inf, -np.inf], np.nan)
    arr = sub.values.astype(float)
    for j, col_mean in enumerate(scaler.mean_):
        mask = np.isnan(arr[:, j])
        arr[mask, j] = col_mean
    return pca.transform(scaler.transform(arr))


consensus_pca = embed(dataset_consensus["lexis_data_developing_consensus_per_age_1_year"])
assert len(consensus_pca) == len(ages), (len(consensus_pca), len(ages))
assert len(valid_cols) == 29, len(valid_cols)

# ── Plot ──────────────────────────────────────────────────────────────────────
t_dense = np.linspace(ages.min(), ages.max(), 300)
lam = 10
smooth_pc1 = make_smoothing_spline(ages, consensus_pca[:, 0], lam=lam)(t_dense)
smooth_pc2 = make_smoothing_spline(ages, consensus_pca[:, 1], lam=lam)(t_dense)

norm_age = plt.Normalize(ages.min(), ages.max())

fig, ax = plt.subplots(figsize=viz.cm_to_inch((width_of_figure, width_of_figure)), layout="constrained")

sc = ax.scatter(consensus_pca[:, 0], consensus_pca[:, 1],
                c=ages, cmap=AGE_CMAP, norm=norm_age,
                s=20, zorder=2,
                edgecolors="white", linewidths=1)

points   = np.array([smooth_pc1, smooth_pc2]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)
lc = LineCollection(segments, cmap=AGE_CMAP, norm=norm_age,
                    linewidth=4, alpha=1, zorder=11)
lc.set_array(t_dense)
ax.add_collection(lc)

for i, age_label in enumerate([t_dense[0], t_dense[-1]]):
    x = smooth_pc1[0] if i == 0 else smooth_pc1[-1]
    y = smooth_pc2[0] if i == 0 else smooth_pc2[-1]
    dot_color = AGE_CMAP(norm_age(age_label))
    ax.scatter(x, y, color=dot_color, s=40, zorder=12, edgecolors="white", linewidths=0.8)
    ax.annotate(f"{age_label:.0f}y", xy=(x, y), xytext=(-4, -14),
                textcoords="offset points", color="black", style="italic")

ax.autoscale()
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
rect_age_x = [-3.5, -2]
rect_age_y = [-2, -0.5]
ax.set_xlim(rect_age_x)
ax.set_ylim(rect_age_y)
ax.set_xticks(rect_age_x)
ax.set_yticks(rect_age_y)
ax.spines[["top", "right"]].set_visible(False)

out_path = OUTPUT_DIR / "developmental_trajectory_no_background.pdf"
fig.savefig(out_path, bbox_inches="tight", dpi=200)
fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight", dpi=200)
print(out_path)
