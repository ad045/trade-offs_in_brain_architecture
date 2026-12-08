
# 3D extension of fixed_trade_off_triangle.py

"""
Triangular-prism trade-off plot — adds a 4th, orthogonal dimension to the
ternary trade-off triangle.

THE IDEA
--------
The ternary plot in `fixed_trade_off_triangle.py` places each network at
barycentric coordinates (a, b, c) with a + b + c = 1, i.e. it normalizes away
the *overall magnitude* of the three (rank-scaled) metrics and keeps only
their *relative* trade-off. That magnitude — how high the three rank scores
are *together*, before being squashed onto the simplex — is exactly the
information the 2D plot throws away.

Here we put it back as a height axis that is, by construction, orthogonal to
the triangle's plane: for every point we keep its 2D ternary position
(its trade-off "shape") and stack a third axis z = a + b + c (its trade-off
"size", i.e. the summed per-axis rank of the three metrics, range [0, 3]).
The triangle is then literally the floor of a triangular prism, and each
point floats at the height given by its summed rank.
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
from vizman import viz

from config import COLOR_SCHEME, LABEL_MAP, PROPERTY_NAMES


# CHANGE THIS! ──────────────────────────────────────────────────────────────────
PAPER_COLORS = True  # False = rainbow scheme, True = blue (paper) scheme
# ───────────────────────────────────────────────────────────────────────────────
if PAPER_COLORS:
    from utils import get_combined_colors
else:
    from utils import get_combined_colors_square_colors as get_combined_colors


# ── Config ────────────────────────────────────────────────────────────────────
NORM_MODE = "rank"        # only "rank" makes the height axis meaningful (see module docstring)
GNM_ALPHA = 0.5
ELEV, AZIM = 10, 180-15       # camera angle of the static 3D view: For gloabal efficiency 
# ELEV, AZIM = 10, -30 #-15       # camera angle of the static 3D view: For robustness 

# base_path = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/output")
# with open(base_path / "00_trade_off_analysis/all_datasets_precise_categories.pkl", "rb") as f:
#     dict_with_all_datasets = pickle.load(f)

# Only this pkl carries the 0.3956 long-range column plus the mc_/ipc_ columns.
from config import DATA_PATH, ETA_GAMMA_PKL  # canonical manuscript paths
base_path = Path("/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/output_thesis")  # figure-output root only
with open(DATA_PATH, "rb") as f:
    dict_with_all_datasets = pickle.load(f)

output_folder = base_path / ("trade_off_analysis/03_trade_offs_triangle_3d_colors_" + ("rainbow" if not PAPER_COLORS else "blue"))
output_folder.mkdir(parents=True, exist_ok=True)

datasets_to_plot = [
    "hcp_schaefer_100_dataset_gnm",
    "suarez_MaMI_dataset",
    "lexis_data_developing",
    "kaysons_generated_networks_diffusion",
    "kaysons_generated_networks_propagation",
    "kaysons_generated_networks_routing",
    "ring_lattice_networks",
    "erdos_renyi_networks",
]

# ── Derived efficiency columns ────────────────────────────────────────────────
for ds in dict_with_all_datasets:
    df = dict_with_all_datasets[ds]
    df["economic_efficiency_lr"] = 1 - df["proportion_long_range_connections_0.3956"]
    mx, mn = df["wiring_cost"].max(), df["wiring_cost"].min()
    df["economic_efficiency_wc"] = 1 - (df["wiring_cost"] - mn) / (mx - mn)

PROPERTY_NAMES["economic_efficiency_lr"] = "Economic efficiency\n(1 - f_LR)"
PROPERTY_NAMES["economic_efficiency_wc"] = "Economic efficiency\n(flipped wiring cost)"

df_gnm = dict_with_all_datasets["hcp_schaefer_100_dataset_gnm"]

# This pkl dropped eta/gamma from the GNM entry; restore from the dedicated file
# (row-aligned, both 25000 rows) so the eta/gamma colouring works.
if "eta" not in df_gnm.columns or "gamma" not in df_gnm.columns:
    with open(ETA_GAMMA_PKL, "rb") as f:
        _eg = pickle.load(f)
    df_gnm["eta"] = _eg["eta"].values
    df_gnm["gamma"] = _eg["gamma"].values

combined_colors = get_combined_colors(df_gnm)

# ── Ternary geometry (= floor of the prism) ──────────────────────────────────
_TRI = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # left, right, top


def _bary_to_cart(a, b, c):
    # macOS's Accelerate BLAS backend spuriously raises "divide by zero"/
    # "overflow"/"invalid value" RuntimeWarnings on small matmul shapes (e.g.
    # the 1x3 @ 3x2 hit by single-row datasets) even though the result is
    # finite and correct — silence just that noise.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        xy = np.column_stack([a, b, c]) @ _TRI
    return xy[:, 0], xy[:, 1]


def _draw_prism_frame(ax, left_label, right_label, top_label, z_lo, z_hi):
    """Draw the triangular floor, a matching ceiling outline, and the three
    vertical edges connecting them — i.e. the wireframe of the prism."""
    tri = np.vstack([_TRI, _TRI[0]])

    for z, lw, color in [(z_lo, 0.9, "black"), (z_hi, 0.6, "#aaaaaa")]:
        ax.plot(tri[:, 0], tri[:, 1], zs=z, zdir="z", color=color, lw=lw, zorder=5)

    for v in _TRI:
        ax.plot([v[0], v[0]], [v[1], v[1]], [z_lo, z_hi], color="#aaaaaa", lw=0.6, zorder=4)

    # Floor gridlines (same 20% ternary grid as the 2D version, but flat on z_lo)
    for f in [0.2, 0.4, 0.6, 0.8]:
        for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
            p0, p1 = (1 - f) * _TRI[i] + f * _TRI[j], (1 - f) * _TRI[i] + f * _TRI[k]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], zs=z_lo, zdir="z",
                    color="#d0d0d0", lw=0.4, zorder=1)

    lo = 0.09
    ax.text(_TRI[0][0], _TRI[0][1] - lo * 1.8, z_lo, left_label, ha="center", va="top", fontsize=6.5)
    ax.text(_TRI[1][0], _TRI[1][1] - lo * 1.8, z_lo, right_label, ha="center", va="top", fontsize=6.5)
    ax.text(_TRI[2][0], _TRI[2][1] + lo * 0.8, z_lo, top_label, ha="center", va="bottom", fontsize=6.5)

    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.22, _TRI[2][1] + 0.18)
    ax.set_zlim(z_lo, z_hi)
    ax.set_box_aspect((1.3, 1.3, 1.0))
    ax.set_axis_off()
    ax.view_init(elev=ELEV, azim=AZIM)


# ── Normalizers (identical to the 2D version) ────────────────────────────────
def _minmax_scalers(cols):
    sub = df_gnm[cols].dropna()
    lo = sub.min().values
    hi = sub.max().values
    rng = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return lambda v: np.clip((v - lo) / rng, 0.0, 1.0)


def _rank_scalers(cols):
    pooled = pd.concat([dict_with_all_datasets[ds][cols].dropna()
                        for ds in datasets_to_plot], ignore_index=True)
    sorted_ref = {c: np.sort(pooled[c].values) for c in cols}

    def scale(v_matrix):
        out = np.empty_like(v_matrix, dtype=float)
        for j, c in enumerate(cols):
            ref = sorted_ref[c]
            out[:, j] = np.searchsorted(ref, v_matrix[:, j], side="right") / len(ref)
        return out
    return scale


def _build_prism_figure(left, right, top, norm_mode, figsize_cm=(11, 11)):
    """Build the 3D prism figure + axes and populate it with the point cloud.
    Shared by the static plot and the rotating animation so both show exactly
    the same scene — only the camera (`ax.view_init`) differs."""
    cols = [left, right, top]
    fig = plt.figure(figsize=viz.cm_to_inch(figsize_cm), layout="constrained")
    ax = fig.add_subplot(111, projection="3d")

    if norm_mode == "rank":
        scale_matrix = _rank_scalers(cols)
    else:
        f = _minmax_scalers(cols)
        scale_matrix = lambda m: f(m)

    # First pass: compute (x, y, z) for every dataset so we know the z-range
    # before drawing the frame (the prism's floor/ceiling need it).
    plotted = []
    z_all = []
    for dataset in datasets_to_plot:
        df = dict_with_all_datasets[dataset]
        if not all(c in df.columns for c in cols):
            continue
        raw = df[cols].dropna()
        if len(raw) == 0:
            continue

        scaled = scale_matrix(raw.values.astype(float))   # each column in [0, 1]
        z = scaled.sum(1)                                  # 4th, orthogonal dim: total rank, range [0, 3]

        rs = z.copy()
        rs[rs < 1e-12] = 1.0
        bary = scaled / rs[:, None]                        # project onto the simplex (= the 2D ternary position)
        x, y = _bary_to_cart(bary[:, 0], bary[:, 1], bary[:, 2])

        # dropna may drop GNM rows (e.g. an MC axis has NaNs where IPC did not),
        # so subset the per-network GNM colours to the rows that survived.
        if dataset == "hcp_schaefer_100_dataset_gnm":
            point_color = np.asarray(combined_colors)[raw.index.values]
        else:
            point_color = COLOR_SCHEME[dataset]

        plotted.append((dataset, x, y, z, point_color))
        z_all.append(z)

    z_all = np.concatenate(z_all)
    z_lo, z_hi = float(z_all.min()), float(z_all.max())
    pad = 0.04 * (z_hi - z_lo)
    z_lo, z_hi = z_lo - pad, z_hi + pad

    _draw_prism_frame(ax, PROPERTY_NAMES.get(left, left),
                      PROPERTY_NAMES.get(right, right), PROPERTY_NAMES.get(top, top),
                      z_lo, z_hi)

    for dataset, x, y, z, point_color in plotted:
        is_gnm = dataset == "hcp_schaefer_100_dataset_gnm"
        is_kay = "kaysons" in dataset
        is_ref = dataset in ("ring_lattice_networks", "erdos_renyi_networks")

        ax.scatter(
            x, y, z,
            color=point_color,
            edgecolor="none" if is_gnm else "black",
            linewidth=0.4 if is_ref else 0.2 if not is_gnm else 0,
            s=12 if is_ref else 10 if is_kay else 5,
            marker="D" if is_ref else "o",
            alpha=GNM_ALPHA if is_gnm else 0.7 if is_ref else 1.0,
            label=LABEL_MAP[dataset],
            depthshade=False,
            rasterized=is_gnm,
        )

    return fig, ax


def triangle_3d(left, right, top, norm_mode=NORM_MODE, fname=None):
    """Like `triangle()`, but lifts each point along a 4th, orthogonal axis
    z = sum of the three (rank-)normalized scores — the "total rank" the
    ternary projection normalizes away. The triangle becomes the floor of a
    triangular prism and the cloud becomes a 3D point cloud inside it."""
    fig, ax = _build_prism_figure(left, right, top, norm_mode)
    ax.view_init(elev=ELEV, azim=AZIM)

    if fname is None:
        fname = f"ternary_prism_{norm_mode}_{left}_{right}_{top}.pdf"
    fig.savefig(output_folder / fname, bbox_inches="tight", dpi=300)
    print(output_folder / fname)
    plt.close(fig)


def triangle_3d_animation(left, right, top, norm_mode=NORM_MODE, fname=None,
                          n_frames=120, fps=20, elev=ELEV, dpi=110):
    """Same scene as `triangle_3d`, but spinning: the camera does a full
    360° turn around the prism (azimuth sweep at fixed elevation) so the
    3D structure — trade-off "shape" on the floor, total-rank "height" above
    it — becomes visible through motion/parallax. Saved as a looping GIF
    (no ffmpeg available in this env, so we use matplotlib's Pillow writer)."""
    fig, ax = _build_prism_figure(left, right, top, norm_mode)

    azimuths = np.linspace(0, 360, n_frames, endpoint=False)

    def _update(frame_idx):
        ax.view_init(elev=elev, azim=azimuths[frame_idx])
        return ()

    anim = animation.FuncAnimation(fig, _update, frames=n_frames, blit=False)

    if fname is None:
        fname = f"ternary_prism_spin_{norm_mode}_{left}_{right}_{top}.gif"
    else: 
        fname = fname + f"_{norm_mode}_{left}_{right}_{top}.gif"
    out_path = output_folder / fname
    anim.save(out_path, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    print(out_path)
    plt.close(fig)


if __name__ == "__main__":
    triangle_3d("economic_efficiency_lr", "global_efficiency", "mc_input_scaling_0_1_mc_mean", norm_mode="rank")
    triangle_3d_animation("economic_efficiency_lr", "global_efficiency",
                        "mc_input_scaling_0_1_mc_mean", norm_mode="rank", 
                         fname="high_res", # None,
                        n_frames=240, 
                        fps=10, elev=ELEV, dpi=110)

    # triangle_3d("economic_efficiency_lr", 
    #             # "global_efficiency", 
    #             "targeted_attack_robustness_rob_targeted_auc", 
    #             "mc_input_scaling_0_1_mc_mean", 
    #             norm_mode="rank")
    # triangle_3d_animation("economic_efficiency_lr", 
    #             # "global_efficiency",
    #             "targeted_attack_robustness_rob_targeted_auc", 
    #             "mc_input_scaling_0_1_mc_mean",
    #             norm_mode="rank", 
    #             fname="high_res", # None,
    #             n_frames=240, 
    #             fps=10, elev=ELEV, dpi=110)
