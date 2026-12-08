"""
Appendix figure: 3x3 grid of the PC1-PC2 property space, each panel coloured by one
property, grayscale, horizontal colourbar under each panel.

Rebuilds figures/appendix/colored_pcas.pdf (hand-exported June version, old inverted
PCA) from the current pooled data, reusing load_pooled / fit_pca / draw from
00_pca_colored_by_property_panel.py so it cannot drift from Fig. 1A.

Run:  conda activate ma_thesis && python 00_pca_colored_grid.py
"""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from importlib import import_module

from config import OUTPUT_FOLDER, THESIS_FIG_DIR

_panel = import_module("00_pca_colored_by_property_panel")

# Grayscale ramp, dark = low (HALF_BLACK -> BONE_WHITE from the project palette).
_panel.CMAP = LinearSegmentedColormap.from_list("ink_to_bone", ["#232324", "#FFFCF2"])

PROPERTIES = {
    "avg_clustering": "Clustering",
    "repertoire_sweep_weighted_by_distances_diversity_critical": "Metastability (crit. diversity)",
    "spectral_radius": "Spectral Radius",
    "algebraic_connectivity_fiedler_value": "Fiedler Value",
    "targeted_attack_robustness_rob_targeted_auc": "Robustness (Targeted)",
    "diffusion_efficiency": "Diffusion Eff.",
    "ipc_ipc_deg1_mean": "MC Linear",
    "ipc_ipc_deg2_mean": "MC Non-Linear",
    "synchronizability_eigenratio_eigenratio": "Synchronizability: Eigenratio",
}

OUT_DIR = OUTPUT_FOLDER / "pca_colored_grid"
THESIS_OUT = THESIS_FIG_DIR / "appendix" / "colored_pcas.pdf"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Colour properties are not all among the 29, so load the union; the PCA itself
    # still runs on ALL_PROPERTIES only. The assert catches a row dropped by the extra
    # columns, which would move the scores away from Fig. 1A.
    columns = list(dict.fromkeys(_panel.ALL_PROPERTIES + list(PROPERTIES)))
    pooled = _panel.load_pooled(_panel.DATA_PATH, _panel.ORDERED_DATASETS, columns)
    reference = _panel.load_pooled(_panel.DATA_PATH, _panel.ORDERED_DATASETS, _panel.ALL_PROPERTIES)
    assert len(pooled) == len(reference), (
        f"colour columns dropped {len(reference) - len(pooled)} rows; PCA would differ from Fig. 1A")
    print(f"Pooled: {len(pooled)} networks x {len(_panel.ALL_PROPERTIES)} properties")
    _, scores = _panel.fit_pca(pooled, _panel.ALL_PROPERTIES)

    fig, axes = plt.subplots(3, 3, figsize=_panel.cm_to_inch((18, 18)), dpi=150)
    for ax, (prop, label), letter in zip(axes.ravel(), PROPERTIES.items(), "ABCDEFGHI"):
        sm = _panel.draw(ax, scores, pooled, prop)
        ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=9,
                fontweight="bold", ha="right", va="bottom")
        cb = fig.colorbar(sm, ax=ax, orientation="horizontal", pad=0.06,
                          fraction=0.07, aspect=28)
        cb.set_label(label, fontsize=7)
        cb.ax.tick_params(labelsize=6)
    fig.subplots_adjust(hspace=0.35, wspace=0.2)

    for out in (OUT_DIR / "colored_pcas.pdf", THESIS_OUT):
        fig.savefig(out, bbox_inches="tight", dpi=300)  # dots are rasterized, axes stay vector
        print(out)
    fig.savefig(OUT_DIR / "colored_pcas.png", bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    main()
