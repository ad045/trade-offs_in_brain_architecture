"""
Poster plot, rebuilt: PC1-PC2 property space coloured by the magnitude of one
property (the poster's panel B), plus a stacked column of the same scatter
coloured by f_LR, global efficiency and modularity - one colourbar per panel.

Same PCA as 00_pca_loadings_new_categories.py / 00_panel_d_arrows_option_c.py
(29 properties, z-scored, fit on the pooled networks), so PC1/PC2 match the
manuscript figures.

Colour map is the project's blue-to-grey ramp (LAKE_BLUE -> HALF_BLACK),
replacing the poster's `managua_r`.

Run:  conda activate ma_thesis && python 00_pca_colored_by_property_panel.py
"""

import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from config import OUTPUT_FOLDER, DATA_PATH_ALL as DATA_PATH
from importlib import import_module

_loadings = import_module("00_pca_loadings_new_categories")
ALL_PROPERTIES = _loadings.ALL_PROPERTIES
NAMES = _loadings.SELECTED_PROPERTIES_NAMES
ORDERED_DATASETS = _loadings.ORDERED_DATASETS

OUT_DIR = OUTPUT_FOLDER / "pca_colored_by_property"

# Big left panel (the poster one) and the stacked column to its right.
LEFT_PROPERTY = "proportion_long_range_connections_0.3956"
RIGHT_PROPERTIES = [
    "proportion_long_range_connections_0.3956",
    "global_efficiency",
    "modularity",
]

# Blue -> grey, from the project palette (LAKE_BLUE, OLIVE_GRAY, HALF_BLACK).
CMAP = LinearSegmentedColormap.from_list(
    "lake_to_ink", ["#D6EAF1", "#3FA5C4", "#6A7870", "#232324"]
)

GNM = "hcp_schaefer_100_dataset_gnm"

# Axis orientation: this script fits the properties in their native (non-inverted)
# direction, which is the orientation Fig. 1A uses as well (00_panel_a_property_space.py).
# The older "_inverted" PCA (00_1_morphospace_pca_added_inverted.ipynb) sign-flips 7
# properties before the fit; sklearn's svd_flip then returns PC1 negated. Scores are
# otherwise identical (r = -1.000 on PC1, +1.000 on PC2). Keep False to match Fig. 1A.
FLIP_PC1 = False


def cm_to_inch(t):
    return tuple(v / 2.54 for v in t)


def load_pooled(data_path, dataset_names, properties):
    """Pooled frame keeping `dataset`, rows aligned with the PCA scores."""
    with open(data_path, "rb") as f:
        datasets = pickle.load(f)
    frames = []
    for name in dataset_names:
        if name not in datasets:
            continue
        df = datasets[name]
        if [p for p in properties if p not in df.columns]:
            continue
        sub = df[properties].copy()
        sub["dataset"] = name
        frames.append(sub)
    pooled = pd.concat(frames, ignore_index=True)
    return pooled.replace([np.inf, -np.inf], np.nan).dropna(subset=properties)


def fit_pca(pooled, properties):
    X = StandardScaler().fit_transform(pooled[properties].values)
    pca = PCA(n_components=10)
    scores = pca.fit_transform(X)
    print("  PCA explained variance:",
          ", ".join(f"PC{i+1}={v*100:.2f}%" for i, v in enumerate(pca.explained_variance_ratio_[:3])))
    return pca, scores


def draw(ax, scores, pooled, prop):
    """Poster styling: GNM cloud faint and edgeless, empirical points on top."""
    vals = pooled[prop].values
    norm = Normalize(np.nanmin(vals), np.nanmax(vals))
    is_gnm = (pooled["dataset"] == GNM).values

    for mask, kw in (
        (is_gnm, dict(alpha=0.3, s=2, edgecolors="none", linewidths=0, zorder=1,
                      rasterized=True)),
        (~is_gnm, dict(alpha=0.8, s=3, edgecolors="black", linewidths=0.2, zorder=2,
                       rasterized=True)),
    ):
        ax.scatter(scores[mask, 0], scores[mask, 1], c=vals[mask],
                   cmap=CMAP, norm=norm, **kw)

    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    return plt.cm.ScalarMappable(cmap=CMAP, norm=norm)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading pooled dataset ...")
    pooled = load_pooled(DATA_PATH, ORDERED_DATASETS, ALL_PROPERTIES)
    print(f"Pooled: {len(pooled)} networks x {len(ALL_PROPERTIES)} properties")
    pca, scores = fit_pca(pooled, ALL_PROPERTIES)
    if FLIP_PC1:
        scores[:, 0] *= -1

    n = len(RIGHT_PROPERTIES)
    fig = plt.figure(figsize=cm_to_inch((18, 6 * n / 2)), dpi=150)
    gs = fig.add_gridspec(n, 2, width_ratios=[1.9, 1], wspace=0.25, hspace=0.3)

    ax_left = fig.add_subplot(gs[:, 0])
    sm = draw(ax_left, scores, pooled, LEFT_PROPERTY)
    fig.colorbar(sm, ax=ax_left, orientation="vertical", pad=0.02, shrink=0.85,
                 label=NAMES.get(LEFT_PROPERTY, LEFT_PROPERTY))

    for i, prop in enumerate(RIGHT_PROPERTIES):
        ax = fig.add_subplot(gs[i, 1])
        sm = draw(ax, scores, pooled, prop)
        cb = fig.colorbar(sm, ax=ax, orientation="vertical", pad=0.03, shrink=0.9)
        cb.set_label(NAMES.get(prop, prop), fontsize=7)
        cb.ax.tick_params(labelsize=6)

    out = OUT_DIR / "pca_colored_panel.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=300)
    print(out)

    # One standalone copy per property, colourbar on the right.
    for prop in dict.fromkeys([LEFT_PROPERTY] + RIGHT_PROPERTIES):
        f, ax = plt.subplots(figsize=cm_to_inch((6,4)), dpi=150)
        sm = draw(ax, scores, pooled, prop)
        f.colorbar(sm, ax=ax, orientation="vertical", pad=0.02,
                   label=NAMES.get(prop, prop))
        f.savefig(OUT_DIR / f"pca_colored_by_{prop}.pdf", bbox_inches="tight")
        plt.close(f)
    print(f"Single panels -> {OUT_DIR}")


if __name__ == "__main__":
    main()
