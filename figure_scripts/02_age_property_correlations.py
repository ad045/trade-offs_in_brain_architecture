"""Which of the 29 properties change most with age in HCP-D?

Two levels, same properties:
  (a) individual networks (n=629) vs subject age
  (b) per-age consensus networks (n=17, ages 6-22)

Outputs a ranked CSV + one figure into OUTPUT_FOLDER / "05_age_correlations".
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from config import (DATA_PATH, AGE_CONSENSUS_PKL, AGES_PATH, OUTPUT_FOLDER,
                    CHOSEN_CLUSTERS, CATEGORY_COLOURS, CATEGORY_ORDER,
                    PROPERTY_NAMES)

OUT = OUTPUT_FOLDER / "05_age_correlations"
OUT.mkdir(parents=True, exist_ok=True)

PROPS = [p for cat in CATEGORY_ORDER for p in CHOSEN_CLUSTERS[cat]]
PROP_CAT = {p: cat for cat, ps in CHOSEN_CLUSTERS.items() for p in ps}

# ── data ─────────────────────────────────────────────────────────────────────
df_ind = pd.read_pickle(DATA_PATH)["lexis_data_developing"]
ages_all = np.load(AGES_PATH)
ages_ind = ages_all if len(ages_all) == len(df_ind) else ages_all[df_ind.index]
assert len(ages_ind) == len(df_ind)

df_con = pd.read_pickle(AGE_CONSENSUS_PKL)["lexis_data_developing_consensus_per_age_1_year"]
ages_con = np.sort(np.unique(ages_all))
assert len(ages_con) == len(df_con), (len(ages_con), len(df_con))  # index 0..16 == ages 6..22


def corrs(df, ages, prop):
    if prop not in df.columns:
        return dict(n=0)
    y = pd.to_numeric(df[prop], errors="coerce").to_numpy(float)
    ok = np.isfinite(y)
    if ok.sum() < 5 or np.nanstd(y[ok]) == 0:
        return dict(n=int(ok.sum()))
    x = np.asarray(ages, float)[ok]
    y = y[ok]
    r, pr = stats.pearsonr(x, y)
    rho, ps = stats.spearmanr(x, y)
    
    def stat_func(x_b, y_b):
        return stats.spearmanr(x_b, y_b)[0]
    ci_res = stats.bootstrap((x, y), stat_func, paired=True, n_resamples=1000, vectorized=False)
    
    return dict(n=int(ok.sum()), pearson_r=r, pearson_p=pr, spearman_rho=rho, spearman_p=ps,
                spearman_ci_low=ci_res.confidence_interval.low, spearman_ci_high=ci_res.confidence_interval.high)


rows = []
for p in PROPS:
    row = {"property": p, "label": PROPERTY_NAMES.get(p, p), "category": PROP_CAT[p]}
    for tag, (df, ages) in {"ind": (df_ind, ages_ind), "con": (df_con, ages_con)}.items():
        row.update({f"{tag}_{k}": v for k, v in corrs(df, ages, p).items()})
    rows.append(row)
res = pd.DataFrame(rows)

def bh_fdr(p):
    """Benjamini-Hochberg q-values, NaN-safe."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    q = np.full_like(p, np.nan)
    order = np.argsort(p[ok])
    m = ok.sum()
    q[np.where(ok)[0][order]] = np.minimum.accumulate(
        (p[ok][order] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


# BH-FDR within each level separately (29 tests each)
for tag in ("ind", "con"):
    res[f"{tag}_spearman_q"] = bh_fdr(res[f"{tag}_spearman_p"])

res = res.sort_values("ind_spearman_rho", key=lambda s: s.abs(), ascending=False)
res.to_csv(OUT / "age_property_correlations.csv", index=False)

pd.set_option("display.width", 200)
print(f"\nHCP-D: property ~ age.  individual n={len(df_ind)}, consensus n={len(df_con)}\n")
print(res[["label", "category", "ind_spearman_rho", "ind_spearman_q",
           "con_spearman_rho", "con_spearman_q"]].to_string(index=False,
      float_format=lambda v: f"{v:.3f}" if abs(v) >= 1e-3 else f"{v:.1e}"))

# ── figures: one per level, each sorted by its own effect size ───────────────
def bar_figure(tag, title, fname):
    rho_col = f"{tag}_spearman_rho"
    sig_col = f"{tag}_spearman_q"
    ci_low_col = f"{tag}_spearman_ci_low"
    ci_high_col = f"{tag}_spearman_ci_high"
    
    d = res.sort_values(rho_col, key=lambda s: s.abs(), ascending=True)
    y = np.arange(len(d))
    
    xerr = np.array([d[rho_col] - d[ci_low_col], d[ci_high_col] - d[rho_col]])
    
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(y, d[rho_col], color=[CATEGORY_COLOURS[c] for c in d["category"]], height=0.65,
            xerr=xerr, error_kw=dict(lw=0.8, capsize=2, capthick=0.8, ecolor='black'))
    for yi, sig in zip(y, d[sig_col] < 0.05):
        if sig:
            ax.text(-1.02, yi, "*", va="center", ha="right", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(d["label"], fontsize=7)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Spearman rho with age   (* BH-FDR q < 0.05)", fontsize=8)
    ax.set_title(title, fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLOURS[c]) for c in CATEGORY_ORDER]
    ax.legend(handles, CATEGORY_ORDER, fontsize=6, ncol=2, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)


bar_figure("ind",
           f"HCP-D individual networks (n={len(df_ind)}): property ~ age",
           "age_property_correlations_individuals.pdf")
bar_figure("con",
           f"HCP-D per-age consensus networks (n={len(df_con)}): property ~ age",
           "age_property_correlations_consensus.pdf")
print(f"\nwrote {OUT}")
