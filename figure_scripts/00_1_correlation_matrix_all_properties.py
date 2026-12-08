"""
Correlation matrix over ALL float properties, pooled across ALL datasets.

Reuses the exact data loaders from `00_0_get_df_and_scatter.py` (GNM + empirical
+ reference networks), concatenates every dataset row-wise into one table, keeps
only the numeric/float property columns (string and array-valued columns are
ignored), and computes a Pearson correlation matrix.

Outputs (to both the analysis output folder and the thesis figures folder):
  - correlation_matrix_all_properties.csv     the full matrix
  - correlation_matrix_all_properties.pdf     clustered heatmap
  - correlation_top_pairs.csv                 strongest |r| pairs (sorted)

Run:
    python 00_1_correlation_matrix_all_properties.py
"""

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Import the sibling loader module (filename starts with a digit, so it
#    cannot be imported normally -> load it by path with importlib).
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_LOADER_PATH = _HERE / "00_0_get_df_and_scatter.py"

_spec = importlib.util.spec_from_file_location("get_df_and_scatter", _LOADER_PATH)
_loader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_loader)

OUTPUT_FOLDER = _loader.OUTPUT_FOLDER
OUTPUT_FOLDER_DESKTOP = _loader.OUTPUT_FOLDER_DESKTOP

# Columns that are parameters / identifiers / constants, never "properties".
_NON_PROPERTY_COLS = {
    "eta", "gamma", "id", "network_idx", "network_index", "dataset",
    *getattr(_loader, "_GNM_CONSTANT_COLUMNS", []),
}

# Patterns for columns that are NOT distinct properties:
#  - identifier columns (with any merge suffix)
#  - merge-duplicate columns: load_*_data() merges CSVs with these suffixes, so
#    e.g. `global_efficiency_dynamic` is a copy of `global_efficiency`. Keep the
#    base column, drop the suffixed duplicate.
_DROP_PATTERNS = [
    re.compile(r"^(network_idx|network_index|id)(_.*)?$"),
    re.compile(r"_(static|dynamic|computational|further|fatemeh)$"),
]

try:
    from config import LABEL_MAP
except Exception:
    LABEL_MAP = {}


# ---------------------------------------------------------------------------
# 2. Load every dataset and pool them into one row-wise table.
# ---------------------------------------------------------------------------
def load_all_datasets():
    print("Loading GNM data...")
    df_gnm = _loader.load_gnm_data()
    print(f"  GNM: {df_gnm.shape}")

    print("Loading empirical / reference datasets...")
    datasets = _loader.load_empirical_data()
    datasets["hcp_schaefer_100_dataset_gnm"] = df_gnm

    frames = []
    for name, df in datasets.items():
        df = df.copy()
        df["dataset"] = name
        frames.append(df)
        print(f"  {name}: {df.shape}")

    pooled = pd.concat(frames, axis=0, ignore_index=True, sort=False)
    print(f"Pooled table: {pooled.shape[0]} rows x {pooled.shape[1]} columns")
    return pooled


# ---------------------------------------------------------------------------
# 3. Keep only numeric/float property columns. String and array-valued columns
#    (stored as object dtype, e.g. "[0.1, 0.2, ...]") are ignored. Object
#    columns that are in fact fully numeric are rescued.
# ---------------------------------------------------------------------------
def select_float_properties(df):
    keep = {}
    dropped_non_numeric = []
    dropped_artifact = []
    for col in df.columns:
        if col in _NON_PROPERTY_COLS:
            continue
        if any(p.search(col) for p in _DROP_PATTERNS):
            dropped_artifact.append(col)
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            keep[col] = s.astype(float)
            continue
        # Try to rescue an object column that is actually numeric. Skip anything
        # that looks array-like (contains brackets) -> that is not a float.
        if s.dtype == object:
            sample = s.dropna().astype(str)
            if sample.str.contains(r"[\[\]]", regex=True).any():
                dropped_non_numeric.append(col)
                continue
            coerced = pd.to_numeric(s, errors="coerce")
            frac_ok = coerced.notna().mean()
            if frac_ok > 0.95:                 # essentially numeric
                keep[col] = coerced.astype(float)
            else:
                dropped_non_numeric.append(col)
        else:
            dropped_non_numeric.append(col)

    num = pd.DataFrame(keep, index=df.index)

    # Drop columns that are all-NaN or have zero variance (correlation undefined).
    all_nan = [c for c in num.columns if num[c].notna().sum() == 0]
    const = [c for c in num.columns
             if c not in all_nan and num[c].nunique(dropna=True) <= 1]
    num = num.drop(columns=all_nan + const)

    print(f"\nKept {num.shape[1]} float properties.")
    if dropped_artifact:
        print(f"Dropped {len(dropped_artifact)} identifier/merge-duplicate columns.")
    if dropped_non_numeric:
        print(f"Ignored {len(dropped_non_numeric)} non-numeric/array/string columns:")
        for c in sorted(dropped_non_numeric):
            print(f"    - {c}")
    if all_nan:
        print(f"Dropped {len(all_nan)} all-NaN columns: {sorted(all_nan)}")
    if const:
        print(f"Dropped {len(const)} zero-variance columns: {sorted(const)}")
    return num


# ---------------------------------------------------------------------------
# 4. Correlation + clustered heatmap.
# ---------------------------------------------------------------------------
def cluster_order(corr):
    """Order rows/cols by hierarchical clustering on correlation distance."""
    try:
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import squareform
    except Exception:
        print("  (scipy unavailable - leaving matrix unordered)")
        return list(corr.columns)
    dist = 1.0 - corr.fillna(0.0).values
    dist = (dist + dist.T) / 2.0           # enforce symmetry for squareform
    dist = np.clip(dist, 0.0, None)        # kill tiny fp negatives (r just above 1)
    np.fill_diagonal(dist, 0.0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
    return [corr.columns[i] for i in order]


def plot_heatmap(corr, out_paths):
    order = cluster_order(corr)
    corr = corr.loc[order, order]
    labels = [LABEL_MAP.get(c, c) for c in corr.columns]

    n = len(corr)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.22), max(8, n * 0.22)), dpi=200)
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=3.5)
    ax.set_yticklabels(labels, fontsize=3.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Pearson r", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    ax.set_title(f"Correlation of all float properties, pooled over all datasets "
                 f"(n={n} properties)", fontsize=8)
    fig.tight_layout()
    for p in out_paths:
        fig.savefig(p, bbox_inches="tight")
        print(f"  Saved: {p}")
    plt.close(fig)


def top_pairs(corr, k=40):
    m = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = (m.stack()
               .rename("r").reset_index()
               .rename(columns={"level_0": "property_a", "level_1": "property_b"}))
    pairs["abs_r"] = pairs["r"].abs()
    pairs = pairs.sort_values("abs_r", ascending=False).drop(columns="abs_r")
    return pairs.head(k).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main():
    pooled = load_all_datasets()
    num = select_float_properties(pooled)

    # Pairwise-complete Pearson correlation over the pooled rows.
    corr = num.corr(method="pearson", min_periods=2)

    for folder in (OUTPUT_FOLDER, OUTPUT_FOLDER_DESKTOP):
        folder.mkdir(parents=True, exist_ok=True)

    csv_paths = [f / "correlation_matrix_all_properties.csv"
                 for f in (OUTPUT_FOLDER, OUTPUT_FOLDER_DESKTOP)]
    pdf_paths = [f / "correlation_matrix_all_properties.pdf"
                 for f in (OUTPUT_FOLDER, OUTPUT_FOLDER_DESKTOP)]
    pairs_paths = [f / "correlation_top_pairs.csv"
                   for f in (OUTPUT_FOLDER, OUTPUT_FOLDER_DESKTOP)]

    for p in csv_paths:
        corr.to_csv(p)
        print(f"  Saved: {p}")

    pairs = top_pairs(corr, k=40)
    for p in pairs_paths:
        pairs.to_csv(p, index=False)
        print(f"  Saved: {p}")

    plot_heatmap(corr, pdf_paths)

    print("\nStrongest 15 property correlations (pooled over all datasets):")
    with pd.option_context("display.max_colwidth", 50, "display.width", 120):
        print(pairs.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
