"""
Figure 1A: the PC1-PC2 property space, GNM cloud coloured by the (eta, gamma)
gradient, empirical and reference networks on top.

Replaces the hand-exported July version (figures/main/pca_and_spiders.pdf), which
came from 00_1_morphospace_pca_added_inverted.ipynb - that notebook sign-flips 7
properties before the fit, and sklearn's svd_flip then returns PC1 negated. Scores
are otherwise identical (r = -1.000 on PC1, +1.000 on PC2 against the native fit),
so the only visible effect was a mirrored x-axis that no longer matched panels B-D.

This script fits the properties in their native direction, sharing load_pooled /
fit_pca with 00_pca_colored_by_property_panel.py, so A and B-D cannot drift apart.

Highlighted networks (large outlined markers) and their radars are the same set as
the July figure: the three corners of the full cloud, the three corners of the
empirical cloud, one Erdos-Renyi network, and the four single reference networks.
Radars are ported from 00_1_morphospace_pca_added_inverted.ipynb - eight axes, one
representative property per category, z-scored across all pooled networks. None of
the eight is among the seven properties that notebook sign-flipped, so the radars
are unchanged by the orientation fix; only their anchor points move.

The radars are placed by hand on top of this scatter; panel_a_anchors.csv lists each
highlighted network's PC1/PC2 position and the radar file that belongs to it.

Run:  conda activate ma_thesis && python 00_panel_a_property_space.py
"""

import pickle
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from importlib import import_module
from sklearn.metrics import pairwise_distances

from config import OUTPUT_FOLDER, COLOR_SCHEME, LABEL_MAP
from utils import get_combined_colors

_panel = import_module("00_pca_colored_by_property_panel")
load_pooled, fit_pca, cm_to_inch = _panel.load_pooled, _panel.fit_pca, _panel.cm_to_inch
ALL_PROPERTIES = _panel.ALL_PROPERTIES
ORDERED_DATASETS = _panel.ORDERED_DATASETS
DATA_PATH = _panel.DATA_PATH
GNM = _panel.GNM

OUT_DIR = OUTPUT_FOLDER / "panel_a_property_space"
ETA_GAMMA_PATH = OUTPUT_FOLDER / "hcp_schaefer_100_dataset_gnm_eta_and_gamma.pkl"

# Single-network datasets: drawn as large outlined markers, not as a cloud.
SINGLE_DATASETS = [
    "kaysons_generated_networks_routing",
    "kaysons_generated_networks_propagation",
    "kaysons_generated_networks_diffusion",
    "ring_lattice_networks",
]

# Datasets with a cloud that still get one highlighted representative (its first
# network), because no corner of the cloud falls inside them.
EXTRA_HIGHLIGHTS = ["erdos_renyi_networks"]

# Radar axes: one representative property per category, in category order. The
# angles run anticlockwise from east, so this order puts economy right, robustness
# top, centralization left, communication bottom - as in the July figure.
RADAR_AXES = {
    "economy": ("wiring_cost", "Wiring cost"),
    "capability": ("ipc_ipc_deg1_mean", "Memory capacity (IPC, linear)"),
    "robustness": ("targeted_attack_robustness_rob_targeted_auc", "Robustness (targeted)"),
    "reach": ("ollivier_ricci_curvature_orc_min", "ORC (min)"),
    "centralization": ("rich_club_coefficient_rc_k_at_max", "Rich club (k at max)"),
    "segregation": ("modularity", "Modularity"),
    "communication": ("global_efficiency", "Global efficiency"),
    "near-criticality": ("spectral_radius", "Spectral radius"),
}
RADAR_PROPERTIES = [p for p, _ in RADAR_AXES.values()]
RADAR_LABELS = [lbl for _, lbl in RADAR_AXES.values()]
RING_VALS = [-4, -2, 0, 2, 4]
N_NEIGHBOURS = 5


def gnm_colors(pooled):
    """(eta, gamma) bilinear gradient for the GNM rows, in pooled row order."""
    with open(ETA_GAMMA_PATH, "rb") as f:
        eta_gamma = pickle.load(f)
    n = int((pooled["dataset"] == GNM).sum())
    if len(eta_gamma) != n:
        raise ValueError(f"eta/gamma rows ({len(eta_gamma)}) != GNM rows in pooled ({n})")
    return get_combined_colors(eta_gamma[["eta", "gamma"]])


def find_corners(scores_2d):
    """Extreme networks of the cloud - same three corners as the spider notebook."""
    return {
        "top": int(np.argmax(scores_2d[:, 1])),
        "left": int(np.argmax(-scores_2d[:, 0] - scores_2d[:, 1])),
        "right": int(np.argmax(scores_2d[:, 0] - scores_2d[:, 1])),
    }


def highlights(scores, datasets, colors_gnm):
    """The networks that get a large marker and a radar, one entry per type.

    Corners of the full cloud all fall inside the GNM sweep, so the empirical
    corners are taken a second time from the empirical rows alone, and the
    datasets that no corner lands in contribute their first network.
    """
    gnm_rows = np.where(datasets == GNM)[0]
    gnm_color = {int(row): colors_gnm[i] for i, row in enumerate(gnm_rows)}
    picks = []

    for name, idx in find_corners(scores[:, :2]).items():
        picks.append(("corner (all networks)", name, idx))

    empirical = np.isin(datasets, ["lexis_data_developing", "suarez_MaMI_dataset"])
    emp_rows = np.where(empirical)[0]
    for name, i in find_corners(scores[empirical, :2]).items():
        picks.append(("corner (empirical only)", name, int(emp_rows[i])))

    for ds in EXTRA_HIGHLIGHTS + SINGLE_DATASETS:
        picks.append(("reference network", "", int(np.where(datasets == ds)[0][0])))

    rows = []
    for kind, corner, idx in picks:
        ds = datasets[idx]
        label = LABEL_MAP.get(ds, ds)
        name = f"{label} ({corner})" if corner else label
        rows.append({
            "kind": kind,
            "network": name,
            "row": idx,
            "PC1": scores[idx, 0],
            "PC2": scores[idx, 1],
            "color": gnm_color.get(idx, COLOR_SCHEME.get(ds, "#000000")),
            # Corner radars show their 5 nearest neighbours as faint outlines; a
            # single reference network has no cloud to compare against.
            "neighbours": N_NEIGHBOURS if kind.startswith("corner") else 0,
            "exclude_gnm": kind == "corner (empirical only)",
            "radar": "radar_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".pdf",
        })
    return pd.DataFrame(rows)


def draw(ax, scores, pooled, colors_gnm, marks):
    datasets = pooled["dataset"].values

    is_gnm = datasets == GNM
    ax.scatter(scores[is_gnm, 0], scores[is_gnm, 1], c=colors_gnm,
               s=2, alpha=0.3, edgecolors="none", linewidths=0, zorder=1)

    for ds in ORDERED_DATASETS:
        mask = datasets == ds
        if ds == GNM or ds in SINGLE_DATASETS or not mask.any():
            continue
        ax.scatter(scores[mask, 0], scores[mask, 1], c=COLOR_SCHEME.get(ds, "#000000"),
                   s=3, alpha=0.8, edgecolors="black", linewidths=0.2,
                   label=LABEL_MAP.get(ds, ds), zorder=2)

    ax.scatter(marks["PC1"], marks["PC2"], c=list(marks["color"]),
               s=55, edgecolors="black", linewidths=0.8, zorder=4)

    ax.spines[["top", "right"]].set_visible(False)
    # ax.set_xticks([-5,0,5])


def radar_values(pooled):
    """The eight radar properties, z-scored across all pooled networks."""
    raw = pooled[RADAR_PROPERTIES].replace([np.inf, -np.inf], np.nan)
    return ((raw - raw.mean()) / raw.std()).values


def make_radar(values, color, ylim, filepath, neighbour_vals=None, show_labels=False):
    """Ported from make_spider_standalone in 00_1_morphospace_pca_added_inverted.ipynb."""
    values = np.where(np.isnan(values), ylim[0], values)
    angles = np.linspace(0, 2 * np.pi, len(values), endpoint=False).tolist()
    angles_closed = angles + angles[:1]
    vals_closed = list(values) + [values[0]]

    max_val = np.nanmax(values)
    if max_val > 2:
        ring_colors = ["gray"] * len(RING_VALS)
        tick_labels = RING_VALS
    else:
        ring_colors = ["gray"] * 4 + ["white"] * (len(RING_VALS) - 4)
        tick_labels = RING_VALS[:-1] + [""]

    fig, ax = plt.subplots(figsize=cm_to_inch((5, 5)), subplot_kw=dict(polar=True), dpi=100)
    ax.set_ylim(*ylim)
    ax.spines["polar"].set_visible(False)
    ax.yaxis.grid(False)
    ax.xaxis.grid(False)
    theta_ring = np.linspace(0, 2 * np.pi, 300)
    alpha_fill = 0.05 if neighbour_vals else 0.25
    main_line_color = color if not neighbour_vals else "black"

    # Pass 1: opaque white fill, so the polygon masks the grid underneath it.
    for nb in neighbour_vals or []:
        nb_closed = list(nb) + [nb[0]]
        ax.fill(angles_closed, nb_closed, color="white", alpha=1, zorder=3)
        ax.plot(angles_closed, nb_closed, color=color, linewidth=0.5, zorder=4)
    ax.fill(angles_closed, vals_closed, color="white", alpha=1, zorder=3)
    ax.plot(angles_closed, vals_closed, color=main_line_color, linewidth=1.0, zorder=4)

    for r_val, r_color in zip(RING_VALS, ring_colors):
        ax.plot(theta_ring, np.full(300, r_val), color=r_color, linewidth=0.5,
                linestyle="--", zorder=10)
    ax.plot(theta_ring, np.zeros(300), color="gray", linewidth=1, linestyle="-", zorder=10)
    visible_rings = [r for r, c in zip(RING_VALS, ring_colors) if c != "white" and r <= ylim[1]]
    spoke_outer = (max(visible_rings) + 0.5) if visible_rings else ylim[1]
    for angle in angles:
        ax.plot([angle, angle], [ylim[0], spoke_outer], color="gray", linewidth=0.5,
                linestyle="--", zorder=10)

    ax.set_yticks(RING_VALS)
    ax.set_rlabel_position(270)
    ax.yaxis.set_ticklabels(labels=tick_labels,
                            fontdict={"verticalalignment": "center",
                                      "horizontalalignment": "center"})
    ax.tick_params(axis="y", pad=15, labelcolor="gray", labelsize=6, zorder=12)

    # Pass 2: the same polygons again, now coloured and transparent, on top of the grid.
    for nb in neighbour_vals or []:
        nb_closed = list(nb) + [nb[0]]
        ax.plot(angles_closed, nb_closed, color=color, linewidth=0.5, zorder=12)
        ax.fill(angles_closed, nb_closed, color=color, alpha=alpha_fill, zorder=11)
    ax.fill(angles_closed, vals_closed, color=color, alpha=alpha_fill, zorder=11)
    ax.plot(angles_closed, vals_closed, color=main_line_color, linewidth=1.0, zorder=12)

    if show_labels:
        for angle, lbl in zip(angles, RADAR_LABELS):
            ha = "right" if np.pi / 2 < angle < 3 * np.pi / 2 else "left"
            if abs(np.sin(angle)) < 0.15:
                ha = "center"
            va = "top" if np.pi < angle < 2 * np.pi else "bottom"
            if abs(np.cos(angle)) < 0.15:
                va = "center"
            ax.text(angle, ylim[1] * 1.3, lbl.replace(" ", "\n"), ha=ha, va=va,
                    fontsize=6, color="gray", zorder=20)

    ax.set_thetagrids([])
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_radars(marks, scores, datasets, values, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    ylim = (np.nanmin(values), max(4.0, np.nanmax(values[marks["row"].values])))

    for _, mark in marks.iterrows():
        row = int(mark["row"])
        neighbour_vals = None
        if mark["neighbours"]:
            dists = pairwise_distances(scores[row:row + 1, :2], scores[:, :2])[0]
            dists[row] = np.inf
            if mark["exclude_gnm"]:
                dists[datasets == GNM] = np.inf
            neighbour_vals = [values[i] for i in np.argsort(dists)[:int(mark["neighbours"])]]
        make_radar(values[row], mark["color"], ylim, out_dir / mark["radar"],
                   neighbour_vals=neighbour_vals)

    # The empty template carrying the axis labels (the inset in the July figure).
    make_radar(np.full(len(RADAR_LABELS), np.nan), "gray", ylim,
               out_dir / "radar_axes_template.pdf", show_labels=True)
    print(f"Radars ({len(marks) + 1}) -> {out_dir}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading pooled dataset ...")
    pooled = load_pooled(DATA_PATH, ORDERED_DATASETS, ALL_PROPERTIES)
    print(f"Pooled: {len(pooled)} networks x {len(ALL_PROPERTIES)} properties")
    pca, scores = fit_pca(pooled, ALL_PROPERTIES)
    evr = pca.explained_variance_ratio_ * 100

    datasets = pooled["dataset"].values
    colors_gnm = gnm_colors(pooled)
    marks = highlights(scores, datasets, colors_gnm)

    fig, ax = plt.subplots(figsize=cm_to_inch((12, 9)), dpi=150)
    draw(ax, scores, pooled, colors_gnm, marks)
    ax.set_xlabel(f"PC1 ({evr[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({evr[1]:.1f}% variance)")

    out = OUT_DIR / "panel_a_property_space.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=300)
    print(out)

    write_radars(marks, scores, datasets, radar_values(pooled), OUT_DIR / "radars")

    table = marks[["kind", "network", "PC1", "PC2", "radar"]]
    table.to_csv(OUT_DIR / "panel_a_anchors.csv", index=False)
    print("\nHighlighted networks (non-inverted orientation):")
    print(table.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))


if __name__ == "__main__":
    main()
