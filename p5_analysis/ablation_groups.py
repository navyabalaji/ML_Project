"""
ablation_groups.py - retrained feature-group ablation (not post-hoc).

For each of the 7 feature groups in feature_groups.json, XGBoost is RETRAINED
  * drop-one-group : all features except that group
  * only-one-group : that group alone
with the hyper-parameters chosen for the full model (outputs/results/xgboost.json)
held fixed, and the same protocol as the benchmark:
  3 forward-chaining folds x 3 seeds -> CV mean +- std
  refit on all dev with 3 seeds      -> test mean +- std

Outputs: outputs/tables/ablation_groups.csv
         outputs/figures/ablation_01_groups.png

Run: python p5_analysis/ablation_groups.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (RESULT_DIR, TABLE_DIR, FIG_DIR, SEEDS, style_plots,
                    C_BLUE, C_ORANGE, C_MUTED, C_TEXT)
from p4_boosting.common import load_data, time_folds, scores, FEATURES, GROUPS, TARGET
from p4_boosting.xgboost_model import fit_predict

BEST = json.loads((RESULT_DIR / "xgboost.json").read_text())["best_params"]
GROUP_LABEL = {
    "calendar": "Calendar", "schedule_static": "Schedule (static)",
    "aircraft_schedule": "Aircraft schedule", "aircraft_observed": "Aircraft observed",
    "congestion_scheduled": "Congestion (scheduled)", "congestion_observed": "Congestion observed",
    "historical_rates": "Historical rates",
}


def evaluate(cols, dev, test):
    Xd, yd = dev[cols], dev[TARGET].to_numpy()
    Xt, yt = test[cols], test[TARGET].to_numpy()
    cv = [scores(yd[va], fit_predict(BEST, Xd.iloc[tr], yd[tr], Xd.iloc[va], seed=s)[1])
          for s in SEEDS for _, tr, va in time_folds(dev)]
    te = [scores(yt, fit_predict(BEST, Xd, yd, Xt, seed=s)[1]) for s in SEEDS]
    out = {}
    for tag, rows in (("cv", cv), ("test", te)):
        for m in ("pr_auc", "roc_auc"):
            v = np.array([r[m] for r in rows])
            out[f"{tag}_{m}_mean"], out[f"{tag}_{m}_std"] = v.mean(), v.std()
    return out


def main():
    dev, test = load_data()
    rows = [{"setting": "all features", "group": "-", "n_features": len(FEATURES),
             **evaluate(FEATURES, dev, test)}]
    print("all features", rows[-1]["test_pr_auc_mean"])
    for g, fs in GROUPS.items():
        drop = [f for f in FEATURES if f not in fs]
        rows.append({"setting": "drop-one-group", "group": g, "n_features": len(drop),
                     **evaluate(drop, dev, test)})
        print("drop", g, round(rows[-1]["test_pr_auc_mean"], 4))
        rows.append({"setting": "only-one-group", "group": g, "n_features": len(fs),
                     **evaluate(fs, dev, test)})
        print("only", g, round(rows[-1]["test_pr_auc_mean"], 4))
    df = pd.DataFrame(rows)
    full = df.iloc[0]
    for tag in ("cv", "test"):
        for m in ("pr_auc", "roc_auc"):
            df[f"delta_{tag}_{m}"] = df[f"{tag}_{m}_mean"] - full[f"{tag}_{m}_mean"]
    df.to_csv(TABLE_DIR / "ablation_groups.csv", index=False)
    plot(df)


def plot(df):
    plt = style_plots()
    full = df.iloc[0]
    drop = df[df.setting == "drop-one-group"].set_index("group")
    only = df[df.setting == "only-one-group"].set_index("group")
    order = drop["delta_test_pr_auc"].sort_values(ascending=False).index  # biggest loss at bottom
    y = np.arange(len(order))
    labels = [f"{GROUP_LABEL[g]} ({int(only.loc[g, 'n_features'])})" for g in order]
    prev = load_data()[1][TARGET].mean()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    # (a) drop-one-group: change in PR-AUC
    a1.barh(y, drop.loc[order, "delta_test_pr_auc"], height=0.55, color=C_BLUE, label="Test (Jan 25–31)")
    a1.scatter(drop.loc[order, "delta_cv_pr_auc"], y, s=36, color=C_ORANGE, zorder=3,
               edgecolor="white", linewidth=1.5, label="CV mean (3 folds × 3 seeds)")
    a1.axvline(0, color=C_MUTED, lw=1)
    for yi, g in zip(y, order):
        v = drop.loc[g, "delta_test_pr_auc"]
        left = min(v, drop.loc[g, "delta_cv_pr_auc"], 0)
        a1.text(left - 0.006, yi, f"{v:+.3f}", va="center", ha="right", fontsize=8, color=C_TEXT)
    a1.set_yticks(y, labels)
    a1.set_xlabel("Change in PR-AUC vs. all 55 features")
    a1.set_title("(a) Drop one group, retrain")
    a1.legend(loc="lower left")
    xmin = min(drop["delta_test_pr_auc"].min(), drop["delta_cv_pr_auc"].min())
    a1.set_xlim(xmin * 1.35, 0.01)

    # (b) only-one-group: PR-AUC of the group alone
    a2.barh(y, only.loc[order, "test_pr_auc_mean"], height=0.55, color=C_BLUE, label="Test")
    a2.axvline(full["test_pr_auc_mean"], color=C_TEXT, lw=1.2, ls="--")
    a2.text(full["test_pr_auc_mean"], len(order) - 0.45, " all features", fontsize=8, color=C_TEXT)
    a2.axvline(prev, color=C_MUTED, lw=1.2, ls=":")
    a2.text(prev, len(order) - 0.45, " no-skill", fontsize=8, color=C_MUTED)
    for yi, g in zip(y, order):
        v = only.loc[g, "test_pr_auc_mean"]
        a2.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=8, color=C_TEXT)
    a2.set_xlim(0, full["test_pr_auc_mean"] * 1.15)
    a2.set_xlabel("Test PR-AUC (group alone)")
    a2.set_title("(b) Only one group, retrain")
    fig.suptitle("Retrained feature-group ablation — XGBoost, fixed hyper-parameters",
                 fontweight="bold", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation_01_groups.png")


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot(pd.read_csv(TABLE_DIR / "ablation_groups.csv"))
    else:
        main()
