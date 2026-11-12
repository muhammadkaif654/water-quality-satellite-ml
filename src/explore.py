"""Phase 1, step 1: data exploration and preprocessing checks.

Reproduces the data analysis in Chen et al. (2026), Section 3.1:
- Figure 2: (a) spatiotemporal pH heatmap, (b) train/test pH distributions with a
  Kolmogorov-Smirnov test, (c) representative station time series, (d) feature
  correlation matrix;
- Figure 3: (a) original feature distributions, (b) standardised features,
  (c) PCA of the standardised features, (d) pH distribution with a normal fit;
- VIF multicollinearity table;
plus a check of the feature labels stored in the dataset file.

Run from the repository root:
    python -m src.explore
Outputs go to results/figures and results/tables; a summary is printed and
saved to results/tables/explore_summary.txt.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

from src.data import Standardizer, load_dataset
from src.utils import load_config, project_path

# Values reported in the paper, for side-by-side comparison
PAPER = {
    "train_samples": 15651, "test_samples": 10434,
    "pH_min": 0.574, "pH_max": 0.963, "pH_mean": 0.664, "pH_std": 0.029,
    "ks_p": 1.0000, "pc1": 54.1, "pc2": 26.0,
    "corr_DO_max": 0.8772, "corr_pH_max": 0.7215,
}


def fig2_overview(ds, out):
    full = pd.concat([ds.train, ds.test])
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))

    # (a) stations x days heatmap
    grid = full.pivot(index="station", columns="day", values="pH")
    extent = [grid.columns.min() - 0.5, grid.columns.max() + 0.5, grid.index.max() + 0.5, grid.index.min() - 0.5]
    im = ax[0, 0].imshow(grid, aspect="auto", cmap="viridis", interpolation="nearest", extent=extent)
    ax[0, 0].grid(False)
    ax[0, 0].axvline(ds.train.day.max() + 0.5, color="red", lw=1.5, ls="--", label="train | test")
    ax[0, 0].set(title="(a) Spatiotemporal pH distribution", xlabel="Day (from 2016-01-28)", ylabel="Station")
    ax[0, 0].legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax[0, 0], label="pH (normalised)")

    # (b) train vs test distribution + KS test
    ks = stats.ks_2samp(ds.y_train, ds.y_test)
    bins = np.linspace(full.pH.min(), full.pH.max(), 40)
    ax[0, 1].hist(ds.y_train, bins=bins, alpha=0.6, density=True, label=f"Train (n={len(ds.y_train):,})")
    ax[0, 1].hist(ds.y_test, bins=bins, alpha=0.6, density=True, label=f"Test (n={len(ds.y_test):,})")
    ax[0, 1].set(title=f"(b) Train vs test pH  (KS D={ks.statistic:.3f}, p={ks.pvalue:.3g})",
                 xlabel="pH (normalised)", ylabel="Density")
    ax[0, 1].legend()

    # (c) representative stations: one per water-system group, plus the most variable station
    reps = [full[full.group == g].station.min() for g in sorted(full.group.unique())]
    reps.append(int(full.groupby("station").pH.std().idxmax()))
    for s in dict.fromkeys(reps):
        d = full[full.station == s]
        ax[1, 0].plot(d.date, d.pH, lw=0.8, label=f"Station {s} (group {d.group.iloc[0]})")
    ax[1, 0].axvline(ds.test.date.min(), color="red", lw=1.5, ls="--")
    ax[1, 0].set(title="(c) Representative station time series", xlabel="Date", ylabel="pH (normalised)")
    ax[1, 0].legend(fontsize=8)

    # (d) correlation matrix
    corr = ds.train[ds.feature_names + ["pH"]].corr()
    sns.heatmap(corr, ax=ax[1, 1], cmap="RdBu_r", vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 7}, cbar_kws={"label": "Pearson r"})
    ax[1, 1].set_title("(d) Feature correlation matrix (training set)")

    fig.tight_layout()
    fig.savefig(out / "fig2_data_overview.png", dpi=150)
    plt.close(fig)
    return ks, corr


def fig3_preprocessing(ds, Xs_tr, Xs_te, out):
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    names = ds.feature_names

    ax[0, 0].boxplot(ds.X_train, tick_labels=names, showfliers=False)
    ax[0, 0].set(title="(a) Original feature distributions (training set)", ylabel="Value (as stored)")
    ax[0, 0].tick_params(axis="x", rotation=45)

    ax[0, 1].boxplot(Xs_tr, tick_labels=names, showfliers=False)
    ax[0, 1].set(title="(b) Standardised features (z-score)", ylabel="z")
    ax[0, 1].tick_params(axis="x", rotation=45)

    pca = PCA(n_components=len(names)).fit(Xs_tr)
    p_tr, p_te = pca.transform(Xs_tr)[:, :2], pca.transform(Xs_te)[:, :2]
    rng = np.random.default_rng(0)
    i_tr = rng.choice(len(p_tr), 3000, replace=False)
    i_te = rng.choice(len(p_te), 3000, replace=False)
    ax[1, 0].scatter(*p_tr[i_tr].T, s=4, alpha=0.4, label="Train (3,000 sampled)")
    ax[1, 0].scatter(*p_te[i_te].T, s=4, alpha=0.4, label="Test (3,000 sampled)")
    ev = pca.explained_variance_ratio_ * 100
    ax[1, 0].set(title=f"(c) PCA: PC1 {ev[0]:.1f}%, PC2 {ev[1]:.1f}% (total {ev[:2].sum():.1f}%)",
                 xlabel="PC1", ylabel="PC2")
    ax[1, 0].legend(markerscale=3)

    bins = np.linspace(min(ds.y_train.min(), ds.y_test.min()), max(ds.y_train.max(), ds.y_test.max()), 40)
    xs = np.linspace(bins[0], bins[-1], 300)
    for y, name in [(ds.y_train, "Train"), (ds.y_test, "Test")]:
        mu, sd = y.mean(), y.std()
        ax[1, 1].hist(y, bins=bins, density=True, alpha=0.5, label=f"{name} (mean {mu:.3f}, SD {sd:.3f})")
        ax[1, 1].plot(xs, stats.norm.pdf(xs, mu, sd), lw=2)
    ax[1, 1].set(title="(d) pH distribution with normal fit", xlabel="pH (normalised)", ylabel="Density")
    ax[1, 1].legend()

    fig.tight_layout()
    fig.savefig(out / "fig3_preprocessing.png", dpi=150)
    plt.close(fig)
    return pca


def vif_table(Xs_tr, names):
    rows = []
    for j, name in enumerate(names):
        others = np.delete(Xs_tr, j, axis=1)
        r2 = LinearRegression().fit(others, Xs_tr[:, j]).score(others, Xs_tr[:, j])
        rows.append({"feature": name, "VIF": 1 / (1 - r2) if r2 < 1 else np.inf})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)


def label_check(ds):
    """Evidence on whether each column behaves like its label.

    Conductance stats should correlate strongly with each other; DO stats and
    temperature stats are strongly seasonal (DO falls when water warms); pH stats
    should track the pH target.
    """
    tr = ds.train
    summer = np.cos(2 * np.pi * (tr.date.dt.dayofyear - 200) / 365.25)
    corr = tr[ds.feature_names].corr()
    cond_like = ["cond_max", "cond_min"]
    out = pd.DataFrame({
        "label_in_file": ds.feature_labels,
        "median": tr[ds.feature_names].median().values,
        "corr_with_pH_target": tr[ds.feature_names].corrwith(tr.pH).values,
        "corr_with_summer": tr[ds.feature_names].corrwith(summer).values,
        "corr_with_temp_mean": corr["temp_mean"].values,
        "mean_corr_with_cond_max_min": corr[cond_like].mean(axis=1).values,
    }, index=ds.feature_names)
    return out.round(3)


def main():
    cfg = load_config()
    figs = project_path(cfg["paths"]["figures"])
    tabs = project_path(cfg["paths"]["tables"])
    sns.set_theme(style="whitegrid", font_scale=0.9)

    ds = load_dataset()
    scaler = Standardizer().fit(ds.X_train, ds.y_train)
    Xs_tr, Xs_te = scaler.transform(ds.X_train), scaler.transform(ds.X_test)

    ks, corr = fig2_overview(ds, figs)
    pca = fig3_preprocessing(ds, Xs_tr, Xs_te, figs)
    vif = vif_table(Xs_tr, ds.feature_names)
    labels = label_check(ds)

    summary = ds.train[ds.feature_names + ["pH"]].describe().T
    summary.to_csv(tabs / "data_summary_train.csv")
    vif.to_csv(tabs / "vif.csv", index=False)
    labels.to_csv(tabs / "feature_label_check.csv")
    pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(pca.explained_variance_ratio_))],
                  "explained_variance_pct": pca.explained_variance_ratio_ * 100}).round(2) \
        .to_csv(tabs / "pca_variance.csv", index=False)

    ev = pca.explained_variance_ratio_ * 100
    ours = {
        "train_samples": len(ds.train), "test_samples": len(ds.test),
        "pH_min": ds.y_train.min(), "pH_max": ds.y_train.max(),
        "pH_mean": ds.y_train.mean(), "pH_std": ds.y_train.std(),
        "ks_p": ks.pvalue, "pc1": ev[0], "pc2": ev[1],
        "corr_DO_max": corr.loc["DO_max", "pH"], "corr_pH_max": corr.loc["pH_max", "pH"],
    }
    cmp = pd.DataFrame({"paper": PAPER, "ours": ours})
    cmp.to_csv(tabs / "explore_vs_paper.csv")

    missing = int(ds.train.isna().sum().sum() + ds.test.isna().sum().sum())
    lines = [
        "Phase 1 step 1: data exploration",
        f"Rows: train {len(ds.train):,}, test {len(ds.test):,}; missing values: {missing}",
        f"Train dates {ds.train.date.min():%Y-%m-%d} to {ds.train.date.max():%Y-%m-%d}; "
        f"test {ds.test.date.min():%Y-%m-%d} to {ds.test.date.max():%Y-%m-%d}",
        "",
        "Comparison with the paper:",
        cmp.to_string(float_format=lambda v: f"{v:.4f}"),
        "",
        "VIF (training set, standardised):",
        vif.to_string(index=False, float_format=lambda v: f"{v:.1f}"),
        "",
        "Feature label check:",
        labels.drop(columns="label_in_file").to_string(),
    ]
    text = "\n".join(lines)
    (tabs / "explore_summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nFigures saved to {figs}, tables to {tabs}")


if __name__ == "__main__":
    main()
