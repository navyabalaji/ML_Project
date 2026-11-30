"""
pca_experiment.py - PCA on the current 55-feature table, compared with the
original features under the same CV/test protocol.

PCA input = the 48 numeric features (the 7 categorical columns have no metric
meaning, so they are never put through PCA). Preprocessing, all fitted on the
TRAINING part of each split only (each CV training fold, and all dev data for
the final test refit):
    median imputation -> standardisation (z-score) -> PCA

Classifier: XGBoost with the hyper-parameters chosen for the full model
(outputs/results/xgboost.json), held fixed.

Compared feature sets (3 folds x 3 seeds for CV, 3 seeds for test):
    original-55   : 48 numeric + 7 categorical (= the benchmark model)
    PCA95+cat     : k components (95 % variance) + the 7 categorical columns
    original-num  : 48 numeric only
    PCA95         : k components only
plus a seed-0 sweep over k for "PCA(k)+cat".

Outputs: outputs/tables/pca55_variance.csv, pca55_results.csv, pca55_sweep.csv,
         pca55_loadings_top5.csv
         outputs/figures/pca55_01_variance.png, pca55_02_performance.png

Run: python p5_analysis/pca_experiment.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (RESULT_DIR, TABLE_DIR, FIG_DIR, SEEDS, style_plots,
                    C_BLUE, C_ORANGE, C_AQUA, C_MUTED, C_TEXT)
from p4_boosting.common import load_data, time_folds, scores, FEATURES, CATEGORICAL, TARGET
from p4_boosting.xgboost_model import fit_predict

BEST = json.loads((RESULT_DIR / "xgboost.json").read_text())["best_params"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
VAR_TARGET = 0.95


def pca_pipe(n):
    return Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("std", StandardScaler()), ("pca", PCA(n_components=n, svd_solver="full"))])


def make_sets(train, other, mode, k):
    """Fit preprocessing on `train` only, transform both. mode in
    {'orig', 'orig_num', 'pca', 'pca_cat'}; k = n components or a variance fraction."""
    if mode == "orig":
        return train[FEATURES], other[FEATURES], None
    if mode == "orig_num":
        return train[NUMERIC], other[NUMERIC], None
    pipe = pca_pipe(k).fit(train[NUMERIC])
    n = pipe.named_steps["pca"].n_components_
    cols = [f"PC{i + 1}" for i in range(n)]
    Ztr = pd.DataFrame(pipe.transform(train[NUMERIC]), columns=cols, index=train.index)
    Zot = pd.DataFrame(pipe.transform(other[NUMERIC]), columns=cols, index=other.index)
    if mode == "pca_cat":
        Ztr = pd.concat([Ztr, train[CATEGORICAL]], axis=1)
        Zot = pd.concat([Zot, other[CATEGORICAL]], axis=1)
    return Ztr, Zot, n


def evaluate(dev, test, mode, k, seeds):
    yd, yt = dev[TARGET].to_numpy(), test[TARGET].to_numpy()
    cv, te, ks = [], [], []
    for _, tr, va in time_folds(dev):
        Xtr, Xva, n = make_sets(dev.iloc[tr], dev.iloc[va], mode, k)
        ks.append(n)
        cv += [scores(yd[va], fit_predict(BEST, Xtr, yd[tr], Xva, seed=s)[1]) for s in seeds]
    Xtr, Xte, n = make_sets(dev, test, mode, k)
    ks.append(n)
    te = [scores(yt, fit_predict(BEST, Xtr, yd, Xte, seed=s)[1]) for s in seeds]
    out = {"k_per_split": "/".join(str(x) for x in ks) if ks[0] else "-"}
    for tag, rows in (("cv", cv), ("test", te)):
        for m in ("pr_auc", "roc_auc"):
            v = np.array([r[m] for r in rows])
            out[f"{tag}_{m}_mean"], out[f"{tag}_{m}_std"] = v.mean(), v.std()
    return out


def main():
    dev, test = load_data()

    # ---- variance curve (fitted on all dev data = the final training set) ----
    full = pca_pipe(None).fit(dev[NUMERIC])
    pca = full.named_steps["pca"]
    evr = pca.explained_variance_ratio_
    var = pd.DataFrame({"component": np.arange(1, len(evr) + 1), "explained_variance_ratio": evr,
                        "cumulative": np.cumsum(evr)})
    var.to_csv(TABLE_DIR / "pca55_variance.csv", index=False)
    k_at = {t: int(np.searchsorted(var["cumulative"], t) + 1) for t in (0.80, 0.90, 0.95, 0.99)}
    print("components for 80/90/95/99 %:", k_at)

    load = pd.DataFrame(pca.components_[:5].T, index=NUMERIC, columns=[f"PC{i}" for i in range(1, 6)])
    top = []
    for pc in load.columns:
        s = load[pc].reindex(load[pc].abs().sort_values(ascending=False).index)[:6]
        top += [{"component": pc, "rank": r + 1, "feature": f, "loading": v,
                 "pc_explained_variance": evr[int(pc[2:]) - 1]} for r, (f, v) in enumerate(s.items())]
    pd.DataFrame(top).to_csv(TABLE_DIR / "pca55_loadings_top5.csv", index=False)

    # ---- main comparison: full protocol (3 folds x 3 seeds, test 3 seeds) ----
    settings = [("Original 55 features", "orig", None),
                (f"PCA {VAR_TARGET:.0%} + 7 categorical", "pca_cat", VAR_TARGET),
                ("Original 48 numeric only", "orig_num", None),
                (f"PCA {VAR_TARGET:.0%} only", "pca", VAR_TARGET)]
    rows = []
    for label, mode, k in settings:
        rows.append({"setting": label, **evaluate(dev, test, mode, k, SEEDS)})
        print(label, {c: round(v, 4) for c, v in rows[-1].items() if "pr_auc_mean" in c},
              rows[-1]["k_per_split"])
    pd.DataFrame(rows).to_csv(TABLE_DIR / "pca55_results.csv", index=False)

    # ---- sweep over k (seed 0 only, PCA(k) + categorical) ----------------------
    sweep = []
    for k in sorted({2, 5, 10, 15, 20, 25, 30, 40, len(NUMERIC), k_at[0.95]}):
        r = evaluate(dev, test, "pca_cat", k, [0])
        sweep.append({"k": k, "cum_var_dev": var["cumulative"].iloc[k - 1], **r})
        print("k", k, round(r["cv_pr_auc_mean"], 4), round(r["test_pr_auc_mean"], 4))
    pd.DataFrame(sweep).to_csv(TABLE_DIR / "pca55_sweep.csv", index=False)
    plot()


def plot():
    plt = style_plots()
    var = pd.read_csv(TABLE_DIR / "pca55_variance.csv")
    res = pd.read_csv(TABLE_DIR / "pca55_results.csv")
    sw = pd.read_csv(TABLE_DIR / "pca55_sweep.csv")
    prev = load_data()[1][TARGET].mean()

    # figure 1: explained variance
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = var["component"]
    ax.bar(x, var["explained_variance_ratio"], color=C_BLUE, width=0.75, label="Per component")
    ax.plot(x, var["cumulative"], color=C_ORANGE, marker="o", ms=3, label="Cumulative")
    for t, ls in ((0.90, ":"), (0.95, "--"), (0.99, ":")):
        k = int(np.searchsorted(var["cumulative"], t) + 1)
        ax.axhline(t, color=C_MUTED, lw=0.9, ls=ls)
        ax.annotate(f"{t:.0%}: k = {k}", (k, t), xytext=(4, -11), textcoords="offset points",
                    fontsize=8, color=C_TEXT)
        ax.plot([k], [t], marker="o", ms=6, color=C_TEXT, mec="white", mew=1.5)
    ax.set_xlabel("Principal component (48 standardised numeric features, fitted on Jan 1–23)")
    ax.set_ylabel("Explained variance ratio")
    ax.set_ylim(0, 1.04)
    ax.set_xlim(0, len(x) + 1)
    ax.set_title("PCA explained variance — current 55-feature table", loc="left")
    ax.legend(loc="center right")
    fig.savefig(FIG_DIR / "pca55_01_variance.png")

    # figure 2: performance
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.25, 1]})
    a1.plot(sw["k"], sw["test_pr_auc_mean"], color=C_BLUE, marker="o", ms=5, label="PCA(k) + categorical — test")
    a1.plot(sw["k"], sw["cv_pr_auc_mean"], color=C_ORANGE, marker="s", ms=5, ls="--",
            label="PCA(k) + categorical — CV mean")
    ref = res.iloc[0]
    a1.axhline(ref["test_pr_auc_mean"], color=C_BLUE, lw=1, ls=":")
    a1.axhline(ref["cv_pr_auc_mean"], color=C_ORANGE, lw=1, ls=":")
    a1.text(sw["k"].max(), ref["test_pr_auc_mean"] + 0.004, "original 55 features (test)",
            ha="right", fontsize=8, color=C_TEXT)
    a1.text(sw["k"].max(), ref["cv_pr_auc_mean"] + 0.004, "original 55 features (CV)",
            ha="right", fontsize=8, color=C_TEXT)
    a1.set_xlabel("Number of principal components k")
    a1.set_ylabel("PR-AUC")
    a1.set_title("(a) PR-AUC vs. number of components (seed 0)", loc="left")
    a1.legend(loc="lower right")

    y = np.arange(len(res))[::-1]
    a2.barh(y, res["test_pr_auc_mean"], height=0.5, color=C_BLUE, label="Test")
    a2.errorbar(res["cv_pr_auc_mean"], y, xerr=res["cv_pr_auc_std"], fmt="o", color=C_ORANGE,
                mec="white", ms=7, capsize=3, label="CV mean ± sd (folds × seeds)")
    a2.axvline(prev, color=C_MUTED, ls=":", lw=1.2)
    a2.text(prev, -0.55, " no-skill (test)", fontsize=8, color=C_MUTED, va="bottom")
    for yi, v in zip(y, res["test_pr_auc_mean"]):
        a2.text(0.01, yi, f"{v:.3f}", va="center", fontsize=8, color="white", fontweight="bold")
    a2.set_yticks(y, res["setting"])
    a2.set_xlim(0, 0.85)
    a2.set_xlabel("PR-AUC")
    a2.set_title("(b) XGBoost: PCA vs. original features", loc="left")
    a2.set_ylim(-0.6, y.max() + 0.4)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pca55_02_performance.png")


if __name__ == "__main__":
    plot() if "--plot" in sys.argv else main()
