"""Is there an age trend in the GNM morphospace (eta, gamma) for HCP-D?

Two levels, mirroring 02_age_property_correlations.py:
  (a) individual networks (n=635) vs subject age
  (b) per-age aggregation (17 age years, 6-22)

Per-age note: DeltaCon was never run for the per-age *consensus* networks
(no GNM networks are kept on disk, so refitting would mean regenerating all
25,000 of them). Instead we aggregate the existing per-subject distance
surfaces two ways:
  con_meanfit : argmin of the per-age-averaged DeltaCon surface
                (i.e. the single (eta,gamma) that best fits that age group)
  con_meanhat : mean of the per-subject best-fit coordinates within an age year

Outputs a CSV + 3 figures into OUTPUT_FOLDER / "06_age_eta_gamma".
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from vizman import viz

from config import AGES_PATH, OUTPUT_FOLDER, COLOR_SCHEME

viz.set_visual_style()

OUT = OUTPUT_FOLDER / "06_age_eta_gamma"
OUT.mkdir(parents=True, exist_ok=True)

DELTACON_CSV = (
    "/Users/adrian/Documents/01_projects/14_4D_lab/14_4D_lab_code/output/gnm/"
    "lexis_data_developing/05_mst_animal_0_compared_with_lexis_data_developing/"
    "summary_indiv_delta_con_for_exp_05_mst_animal_0_compared_with_lexis_data_developing.csv"
)

# ---------------------------------------------------------------- load
ages = np.load(AGES_PATH)
df = pd.read_csv(DELTACON_CSV)
n_sub = len(ages)

# the merged csv carries two DeltaCon realisations per subject (_x, _y); _x is
# what the manuscript figure used, _y is kept as a robustness check.
D = {s: df[[f"DeltaCon_subject_{i}_{s}" for i in range(n_sub)]].to_numpy()
     for s in ("x", "y")}
assert D["x"].shape == (len(df), n_sub)

eta_grid = df["eta"].to_numpy()
gamma_grid = df["gamma"].to_numpy()


def best_fits(dist):
    """(eta_hat, gamma_hat, d_min) per subject: single closest GNM network."""
    j = np.argmin(dist, axis=0)
    return eta_grid[j], gamma_grid[j], dist[j, np.arange(dist.shape[1])]


def report(x, y, label):
    ok = np.isfinite(x) & np.isfinite(y)
    if np.ptp(y[ok]) == 0:  # constant fit across ages -> no trend by construction
        return dict(analysis=label, n=int(ok.sum()), pearson_r=np.nan,
                    pearson_p=np.nan, spearman_rho=np.nan, spearman_p=np.nan,
                    note="y constant")
    r, pr = stats.pearsonr(x[ok], y[ok])
    rho, prho = stats.spearmanr(x[ok], y[ok])
    return dict(analysis=label, n=int(ok.sum()), pearson_r=r, pearson_p=pr,
                spearman_rho=rho, spearman_p=prho, note="")


rows = []
eta_hat, gamma_hat, d_min = best_fits(D["x"])

# ------------------------------------------------- (a) individual networks
for name, v in (("eta", eta_hat), ("gamma", gamma_hat)):
    rows.append(report(ages, v, f"individual (n={n_sub}) age~{name}"))

# realisation robustness check on the same individual fits
eta_y, gamma_y, _ = best_fits(D["y"])
for name, v in (("eta", eta_y), ("gamma", gamma_y)):
    rows.append(report(ages, v, f"individual, realisation _y  age~{name}"))

# ------------------------------------------------- (b) per-age aggregation
age_years = np.sort(np.unique(ages))

# con_meanfit: average the DeltaCon surface over subjects of one age, then argmin
con_eta, con_gamma = [], []
for a in age_years:
    surf = D["x"][:, ages == a].mean(axis=1)
    j = int(np.argmin(surf))
    con_eta.append(eta_grid[j])
    con_gamma.append(gamma_grid[j])
con_eta, con_gamma = np.array(con_eta), np.array(con_gamma)

# con_meanhat: average the per-subject best-fit coordinates within an age year
hat_eta = np.array([eta_hat[ages == a].mean() for a in age_years])
hat_gamma = np.array([gamma_hat[ages == a].mean() for a in age_years])

for label, e, g in (("per-age, argmin of mean surface", con_eta, con_gamma),
                    ("per-age, mean of subject best fits", hat_eta, hat_gamma)):
    rows.append(report(age_years, e, f"{label} (n=17) age~eta"))
    rows.append(report(age_years, g, f"{label} (n=17) age~gamma"))

res = pd.DataFrame(rows)
res.to_csv(OUT / "age_vs_eta_gamma.csv", index=False)
print(res.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

# ------------------------------------------------- per-age table + robustness
tab = pd.DataFrame({
    "age": age_years,
    "n": [int((ages == a).sum()) for a in age_years],
    "eta_argmin_mean_surface": con_eta,
    "gamma_argmin_mean_surface": con_gamma,
    "eta_mean_of_fits": hat_eta,
    "gamma_mean_of_fits": hat_gamma,
    "eta_median_of_fits": [np.median(eta_hat[ages == a]) for a in age_years],
    "gamma_median_of_fits": [np.median(gamma_hat[ages == a]) for a in age_years],
})
tab.to_csv(OUT / "per_age_eta_gamma_table.csv", index=False)
print("\n" + tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    return cov / np.sqrt(np.average((x - mx) ** 2, weights=w)
                         * np.average((y - my) ** 2, weights=w))


big = tab.n >= 20  # ages 6 and 7 have only n=5 each
print("\nRobustness of the per-age mean-of-fits gamma trend:")
print("  n>=20 age bins only:      r = %.3f, p = %.3f"
      % stats.pearsonr(tab.age[big], tab.gamma_mean_of_fits[big]))
print("  n-weighted r:             %.3f"
      % wcorr(tab.age.to_numpy(), tab.gamma_mean_of_fits.to_numpy(), tab.n.to_numpy()))
print("  median instead of mean:   %s"
      % ("constant across all ages" if np.ptp(tab.gamma_median_of_fits) == 0
         else "r = %.3f, p = %.3f" % stats.pearsonr(tab.age, tab.gamma_median_of_fits)))

print("\nQuantisation of the individual best fits (why trends are hard to resolve):")
for name, v in (("eta_hat", eta_hat), ("gamma_hat", gamma_hat)):
    top = pd.Series(v).round(3).value_counts()
    print(f"  {name}: {len(np.unique(v))} distinct values; modal value "
          f"{top.index[0]} in {top.iloc[0]}/{n_sub} subjects")

# ---------------------------------------------------------------- figures
C = COLOR_SCHEME if isinstance(COLOR_SCHEME, dict) else {}
DOT = "#394D73"
LINE = "#B33F62"


def scatter_panel(ax, x, y, xlabel, ylabel, jitter=0.0, title=""):
    xj = x + (np.random.default_rng(0).normal(0, jitter, len(x)) if jitter else 0)
    ax.scatter(xj, y, s=6, alpha=0.35, color=DOT, linewidths=0)
    ok = np.isfinite(x) & np.isfinite(y)
    slope, icpt = np.polyfit(x[ok], y[ok], 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, slope * xs + icpt, color=LINE, lw=1.2)
    r, p = stats.pearsonr(x[ok], y[ok])
    ax.set_title(f"{title}\n$r$ = {r:.3f}, $p$ = {p:.3g}", fontsize=7)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)


# Fig 1: individuals
fig, axs = plt.subplots(1, 2, figsize=viz.cm_to_inch((16, 7)), dpi=150)
scatter_panel(axs[0], ages, eta_hat, "Age (years)", r"$\hat\eta$", jitter=0.12,
              title=f"HCP-D individuals (n={n_sub})")
scatter_panel(axs[1], ages, gamma_hat, "Age (years)", r"$\hat\gamma$", jitter=0.12,
              title=f"HCP-D individuals (n={n_sub})")
fig.tight_layout()
fig.savefig(OUT / "age_vs_eta_gamma_individuals.pdf")
fig.savefig(OUT / "age_vs_eta_gamma_individuals.png")

# Fig 2: per-age aggregates
fig, axs = plt.subplots(2, 2, figsize=viz.cm_to_inch((16, 12)), dpi=150)
for k, (lbl, e, g) in enumerate((("argmin of mean surface", con_eta, con_gamma),
                                 ("mean of subject fits", hat_eta, hat_gamma))):
    scatter_panel(axs[k, 0], age_years, e, "Age (years)", r"$\hat\eta$",
                  title=f"Per-age, {lbl} (n=17)")
    scatter_panel(axs[k, 1], age_years, g, "Age (years)", r"$\hat\gamma$",
                  title=f"Per-age, {lbl} (n=17)")
    for ax in axs[k]:
        ax.plot(age_years, e if ax is axs[k, 0] else g, color=DOT, lw=0.7, alpha=0.6)
fig.tight_layout()
fig.savefig(OUT / "age_vs_eta_gamma_per_age.pdf")
fig.savefig(OUT / "age_vs_eta_gamma_per_age.png")

# Fig 3: the morphospace itself, coloured by age
fig, axs = plt.subplots(1, 2, figsize=viz.cm_to_inch((16, 7)), dpi=150)
sc = axs[0].scatter(eta_hat + np.random.default_rng(1).normal(0, 0.05, n_sub),
                    gamma_hat + np.random.default_rng(2).normal(0, 0.004, n_sub),
                    c=ages, s=8, cmap="viridis", linewidths=0, alpha=0.8)
axs[0].set_title(f"Individual best fits, coloured by age (n={n_sub})", fontsize=7)
fig.colorbar(sc, ax=axs[0], label="Age (years)")

sc2 = axs[1].scatter(con_eta, con_gamma, c=age_years, s=45, cmap="viridis",
                     edgecolor="k", linewidths=0.4, zorder=3)
axs[1].plot(con_eta, con_gamma, color="0.4", lw=0.8, zorder=2)
for a, e, g in zip(age_years, con_eta, con_gamma):
    axs[1].annotate(f"{int(a)}", (e, g), fontsize=5, xytext=(2, 2),
                    textcoords="offset points")
coords = pd.Series(list(zip(con_eta, con_gamma)))
n_same = int(coords.value_counts().iloc[0])
axs[1].set_title(f"Per-age best fit (argmin of mean surface), n=17\n"
                 f"{n_same}/17 age years share the same coordinate", fontsize=7)
fig.colorbar(sc2, ax=axs[1], label="Age (years)")
for ax in axs:
    ax.set_xlabel(r"$\hat\eta$", fontsize=8)
    ax.set_ylabel(r"$\hat\gamma$", fontsize=8)
    # both panels on the full swept grid, so the degeneracy is visible
    ax.set_xlim(eta_grid.min() - 0.3, eta_grid.max() + 0.3)
    ax.set_ylim(gamma_grid.min() - 0.05, gamma_grid.max() + 0.05)
fig.tight_layout()
fig.savefig(OUT / "morphospace_coloured_by_age.pdf")
fig.savefig(OUT / "morphospace_coloured_by_age.png")

print(f"\nwrote CSV + 3 figures to {OUT}")
