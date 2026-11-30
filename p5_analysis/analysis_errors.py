"""
analysis_errors.py - curves, thresholded metrics, error analysis, per-fold prevalence.

Needs the prediction files from refit_predictions.py (or the model scripts):
    outputs/predictions/<model>_test.csv    seed-averaged test probabilities
    outputs/predictions/<model>_cv_oof.csv  out-of-fold dev probabilities (seed 0)

Decision thresholds (never chosen on test):
    * 0.5 (default)
    * F1-optimal threshold on the pooled out-of-fold DEV predictions
      (= the point on the dev precision-recall curve with the highest F1)

Outputs (figures)
    eval_01_roc_pr_curves.png      ROC + PR curves, all models, test set
    eval_02_confusion.png          confusion matrices of the selected model
    eval_03_errors_by_group.png    FNR/FPR by hour, day, carrier, origin (selected model)
    eval_04_errors_by_delay.png    share flagged LATE by true delay (all models)
    eval_05_errors_across_models.png  FNR/FPR by hour per model + error-overlap matrix
    eval_06_fold_prevalence.png    LATE rate and PR-AUC per CV fold / test
Outputs (tables)
    eval_threshold_metrics.csv, eval_errors_by_{hour,day,carrier,origin}.csv,
    eval_error_overlap.csv, eval_fold_prevalence.csv

Run: python p5_analysis/analysis_errors.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (roc_curve, precision_recall_curve, roc_auc_score,
                             average_precision_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (PRED_DIR, RESULT_DIR, TABLE_DIR, FIG_DIR, FOLDS, style_plots,
                    C_BLUE, C_ORANGE, C_AQUA, C_YELLOW, C_TEXT, C_MUTED, C_GRID)
from p4_boosting.common import load_data, time_folds, best_model_name, TARGET

MODELS = ["XGBoost", "LightGBM", "CatBoost", "RandomForest", "GradientBoosting",
          "DecisionTree", "AdaBoost"]
# fixed categorical order (slots 1-7 of the validated palette) + line style as 2nd encoding
COLOR = {"XGBoost": C_BLUE, "LightGBM": C_ORANGE, "CatBoost": C_AQUA, "RandomForest": C_YELLOW,
         "GradientBoosting": "#ee7fac", "DecisionTree": "#008a17", "AdaBoost": "#6a4ce2"}
STYLE = {"XGBoost": "-", "LightGBM": "-", "CatBoost": "-", "RandomForest": "--",
         "GradientBoosting": "--", "DecisionTree": ":", "AdaBoost": ":"}
C_FN, C_FP = C_BLUE, C_ORANGE
MIN_N = 500   # hours with fewer test flights are omitted from hour plots (kept in CSVs)
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load_preds():
    test, oof = {}, {}
    for m in MODELS:
        f = PRED_DIR / f"{m.lower()}_test.csv"
        if f.exists():
            test[m] = pd.read_csv(f, parse_dates=["FL_DATE"])
            oof[m] = pd.read_csv(PRED_DIR / f"{m.lower()}_cv_oof.csv")
    return test, oof


def f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.nanargmax(f1)])


def confusion(y, yhat):
    tp = int(((y == 1) & (yhat == 1)).sum()); fp = int(((y == 0) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum()); tn = int(((y == 0) & (yhat == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-12), "FPR": fp / max(fp + tn, 1),
            "FNR": fn / max(fn + tp, 1), "accuracy": (tp + tn) / len(y),
            "flagged_share": float(yhat.mean())}


def group_errors(df, key):
    g = df.assign(fn=(df[TARGET] == 1) & (df.yhat == 0), fp=(df[TARGET] == 0) & (df.yhat == 1),
                  pos=df[TARGET] == 1, neg=df[TARGET] == 0, err=df[TARGET] != df.yhat)
    t = g.groupby(key).agg(flights=("pos", "size"), late=("pos", "sum"), FN=("fn", "sum"),
                           FP=("fp", "sum"), errors=("err", "sum"))
    t["late_rate"] = t["late"] / t["flights"]
    t["FNR"] = t["FN"] / t["late"].clip(lower=1)
    t["FPR"] = t["FP"] / (t["flights"] - t["late"]).clip(lower=1)
    t["error_rate"] = t["errors"] / t["flights"]
    return t


# --------------------------------------------------------------------------- figures
def fig_curves(plt, test):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    prev = next(iter(test.values()))[TARGET].mean()
    order = sorted(test, key=lambda m: -average_precision_score(test[m][TARGET], test[m].proba))
    for m in order:
        y, p = test[m][TARGET], test[m].proba
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, color=COLOR[m], ls=STYLE[m], lw=1.6,
                label=f"{m}  {roc_auc_score(y, p):.3f}")
        pr, rc, _ = precision_recall_curve(y, p)
        a2.plot(rc, pr, color=COLOR[m], ls=STYLE[m], lw=1.6,
                label=f"{m}  {average_precision_score(y, p):.3f}")
    a1.plot([0, 1], [0, 1], color=C_MUTED, lw=1, ls=":", label="No skill  0.500")
    a2.axhline(prev, color=C_MUTED, lw=1, ls=":", label=f"No skill  {prev:.3f}")
    a1.set(xlabel="False-positive rate", ylabel="True-positive rate (recall)", xlim=(0, 1), ylim=(0, 1.01))
    a2.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
    a1.set_title("(a) ROC curves (legend: ROC-AUC)", loc="left")
    a2.set_title("(b) Precision–recall curves (legend: PR-AUC)", loc="left")
    a1.legend(loc="lower right", fontsize=8); a2.legend(loc="upper right", fontsize=8)
    fig.suptitle("Test set (Jan 25–31, 128,773 flights), seed-averaged probabilities",
                 x=0.01, ha="left", fontsize=10, color=C_TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_01_roc_pr_curves.png")


def fig_confusion(plt, df, thr, name):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    for ax, (lab, t) in zip(axes, (("default 0.5", 0.5), (f"F1-optimal on dev = {thr:.2f}", thr))):
        c = confusion(df[TARGET].to_numpy(), (df.proba >= t).astype(int).to_numpy())
        mat = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
        rate = mat / mat.sum(1, keepdims=True)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{mat[i, j]:,}\n{rate[i, j]:.1%} of row", ha="center", va="center",
                        fontsize=9, color="white" if rate[i, j] > 0.55 else C_TEXT)
        ax.set_xticks([0, 1], ["Pred. on time", "Pred. LATE"])
        ax.set_yticks([0, 1], ["On time", "LATE"])
        ax.grid(False)
        ax.set_title(f"Threshold {lab}\nP {c['precision']:.2f} · R {c['recall']:.2f} · F1 {c['f1']:.2f}",
                     fontsize=9.5)
    fig.suptitle(f"Confusion matrices — {name}, test set", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_02_confusion.png")


def _pair(ax, t, x, labels=None, horizontal=False):
    """FNR and FPR side by side; late rate as a reference marker."""
    w = 0.38
    pos = np.arange(len(t))
    if horizontal:
        ax.barh(pos - w / 2, t["FNR"], height=w, color=C_FN, label="FNR (missed LATE)")
        ax.barh(pos + w / 2, t["FPR"], height=w, color=C_FP, label="FPR (false alarm)")
        ax.scatter(t["late_rate"], pos, marker="|", s=140, color=C_TEXT, lw=2, zorder=3,
                   label="Actual LATE rate")
        ax.set_yticks(pos, labels if labels is not None else t.index)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
    else:
        ax.bar(pos - w / 2, t["FNR"], width=w, color=C_FN, label="FNR (missed LATE)")
        ax.bar(pos + w / 2, t["FPR"], width=w, color=C_FP, label="FPR (false alarm)")
        ax.plot(pos, t["late_rate"], color=C_TEXT, marker="o", ms=4, lw=1.2, label="Actual LATE rate")
        ax.set_xticks(pos, labels if labels is not None else t.index)
        ax.set_ylim(0, 1)


def fig_groups(plt, df, name, thr):
    by_hour = group_errors(df, "dep_hour")
    by_day = group_errors(df, "FL_DATE")
    by_car = group_errors(df, "OP_UNIQUE_CARRIER").sort_values("flights", ascending=False)
    top = df.groupby("ORIGIN_CITY_NAME").size().nlargest(15).index
    by_org = group_errors(df[df.ORIGIN_CITY_NAME.isin(top)], "ORIGIN_CITY_NAME").sort_values(
        "flights", ascending=False)
    for k, t in (("hour", by_hour), ("day", by_day), ("carrier", by_car), ("origin", by_org)):
        t.to_csv(TABLE_DIR / f"eval_errors_by_{k}.csv")

    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.35])
    h = by_hour[by_hour.flights >= MIN_N]
    a = fig.add_subplot(gs[0, 0]); _pair(a, h, None, h.index)
    a.set_xlabel(f"Scheduled departure hour (local; hours with < {MIN_N} test flights omitted)"); a.set_title("(a) By departure hour", loc="left")
    a.legend(loc="upper left", fontsize=8, ncol=3)
    b = fig.add_subplot(gs[0, 1])
    _pair(b, by_day, None, [f"{d:%d %b}\n{DAYS[d.dayofweek]}" for d in by_day.index])
    b.set_title("(b) By day (test week)", loc="left")
    c = fig.add_subplot(gs[1, 0])
    _pair(c, by_car, None, [f"{i} ({n:,})" for i, n in by_car["flights"].items()], horizontal=True)
    c.set_title("(c) By operating carrier (test flights)", loc="left"); c.set_xlabel("Rate")
    d = fig.add_subplot(gs[1, 1])
    _pair(d, by_org, None, [f"{i} ({n:,})" for i, n in by_org["flights"].items()], horizontal=True)
    d.set_title("(d) By origin market — 15 busiest", loc="left"); d.set_xlabel("Rate")
    fig.suptitle(f"Error rates of {name} at the dev-chosen threshold {thr:.2f} — test set",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_03_errors_by_group.png")


def fig_delay(plt, test, thr):
    bins = [-np.inf, 0, 15, 30, 60, 120, np.inf]
    labels = ["< 0\n(early)", "0–14", "15–29", "30–59", "60–119", "≥ 120"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    rows = []
    for m, df in test.items():
        cut = pd.cut(df.DEP_DELAY, bins, right=False, labels=labels)
        r = (df.proba >= thr[m]).groupby(cut, observed=False).mean()
        rows.append(r.rename(m))
        ax.plot(range(len(labels)), r.values, color=COLOR[m], ls=STYLE[m], marker="o", ms=4,
                lw=1.6, label=m)
    ax.axvspan(1.5, 5.5, color=C_GRID, alpha=0.5, lw=0)
    ax.text(1.55, 0.97, "truly LATE (≥ 15 min): higher is better", fontsize=8, color=C_TEXT, va="top")
    ax.text(-0.45, 0.97, "on time: lower is better", fontsize=8, color=C_TEXT, va="top")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel("Actual departure delay (minutes)")
    ax.set_ylabel("Share of flights predicted LATE")
    ax.set_ylim(0, 1)
    ax.set_title("Which flights are missed or falsely flagged? (test, dev-chosen thresholds)", loc="left")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    pd.concat(rows, axis=1).to_csv(TABLE_DIR / "eval_flagged_by_true_delay.csv")
    fig.savefig(FIG_DIR / "eval_04_errors_by_delay.png")


def fig_models(plt, test, thr):
    fig = plt.figure(figsize=(12, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05])
    a1, a2, a3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    err = {}
    for m, df in test.items():
        d = df.assign(yhat=(df.proba >= thr[m]).astype(int))
        t = group_errors(d, "dep_hour")
        t = t[t.flights >= MIN_N]
        a1.plot(t.index, t.FNR, color=COLOR[m], ls=STYLE[m], lw=1.5, label=m)
        a2.plot(t.index, t.FPR, color=COLOR[m], ls=STYLE[m], lw=1.5, label=m)
        err[m] = (d[TARGET] != d.yhat).to_numpy()
    a1.set(title="(a) Missed LATE flights (FNR) by hour", xlabel="Departure hour (≥ 500 flights)", ylabel="FNR", ylim=(0, 1))
    a2.set(title="(b) False alarms (FPR) by hour", xlabel="Departure hour", ylabel="FPR", ylim=(0, 0.6))
    a1.legend(fontsize=7.5, loc="lower left")
    names = list(err)
    jac = np.array([[(err[i] & err[j]).sum() / max((err[i] | err[j]).sum(), 1) for j in names]
                    for i in names])
    pd.DataFrame(jac, index=names, columns=names).to_csv(TABLE_DIR / "eval_error_overlap.csv")
    a3.imshow(jac, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            a3.text(j, i, f"{jac[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if jac[i, j] > 0.6 else C_TEXT)
    short = [n.replace("GradientBoosting", "GradBoost").replace("RandomForest", "RandForest")
             .replace("DecisionTree", "DecTree") for n in names]
    a3.set_xticks(range(len(names)), short, rotation=45, ha="right")
    a3.set_yticks(range(len(names)), short)
    a3.grid(False)
    a3.set_title("(c) Overlap of misclassified flights\n(Jaccard: |A∩B| / |A∪B|)", loc="left")
    for a in (a1, a2):
        a.set_xticks(range(0, 24, 3))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_05_errors_across_models.png")


def fig_prevalence(plt):
    dev, test = load_data()
    y = dev[TARGET]
    rows = []
    for f, tr, va in time_folds(dev):
        tr_end, va_s, va_e = FOLDS[f]
        rows.append({"split": f"Fold {f + 1}", "train_period": f"Jan 1–{int(tr_end[-2:])}",
                     "eval_period": f"Jan {int(va_s[-2:])}–{int(va_e[-2:])}",
                     "n_train": len(tr), "n_eval": len(va),
                     "train_late_rate": y.iloc[tr].mean(), "eval_late_rate": y.iloc[va].mean()})
    rows.append({"split": "Test", "train_period": "Jan 1–23", "eval_period": "Jan 25–31",
                 "n_train": len(dev), "n_eval": len(test),
                 "train_late_rate": y.mean(), "eval_late_rate": test[TARGET].mean()})
    t = pd.DataFrame(rows)
    for m in ["XGBoost", "LightGBM", "CatBoost"]:
        r = json.loads((RESULT_DIR / f"{m.lower()}.json").read_text())
        cv = pd.DataFrame(r["cv_rows"]).groupby("fold")["pr_auc"].mean().tolist()
        t[f"{m}_pr_auc"] = cv + [r["test"]["pr_auc_mean"]]
    t.to_csv(TABLE_DIR / "eval_fold_prevalence.csv", index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9))
    x = np.arange(len(t)); w = 0.38
    a1.bar(x - w / 2, t.train_late_rate, w, color=C_MUTED, label="Training window")
    a1.bar(x + w / 2, t.eval_late_rate, w, color=C_BLUE, label="Evaluation window")
    for xi, v in zip(x, t.eval_late_rate):
        a1.text(xi + w / 2, v + 0.005, f"{v:.1%}", ha="center", fontsize=8, color=C_TEXT)
    for xi, v in zip(x, t.train_late_rate):
        a1.text(xi - w / 2, v + 0.005, f"{v:.1%}", ha="center", fontsize=8, color=C_TEXT)
    lab = [f"{s}\neval {p}" for s, p in zip(t.split, t.eval_period)]
    a1.set_xticks(x, lab); a1.set_ylabel("LATE rate (prevalence)")
    a1.set_title("(a) Prevalence per forward-chaining fold", loc="left")
    a1.legend(loc="upper right")
    a1.set_ylim(0, t[["train_late_rate", "eval_late_rate"]].max().max() * 1.25)
    for m, mk in zip(["XGBoost", "LightGBM", "CatBoost"], ["o", "s", "D"]):
        a2.plot(x, t[f"{m}_pr_auc"], color=COLOR[m], marker=mk, ms=6, label=m)
    a2.plot(x, t.eval_late_rate, color=C_MUTED, marker="_", ms=14, ls=":", label="No skill = prevalence")
    a2.set_xticks(x, lab); a2.set_ylabel("PR-AUC"); a2.set_ylim(0, 1)
    a2.set_title("(b) PR-AUC follows prevalence", loc="left")
    a2.legend(loc="center left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_06_fold_prevalence.png")
    return t


def main():
    plt = style_plots()
    test, oof = load_preds()
    print("models with predictions:", list(test))

    thr, rows = {}, []
    for m in test:
        thr[m] = f1_threshold(oof[m][TARGET], oof[m].proba)
        y, p = test[m][TARGET].to_numpy(), test[m].proba.to_numpy()
        for lab, t in (("0.5", 0.5), ("F1-opt (dev)", thr[m])):
            rows.append({"model": m, "threshold_rule": lab, "threshold": t,
                         "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
                         **confusion(y, (p >= t).astype(int))})
    met = pd.DataFrame(rows)
    met.to_csv(TABLE_DIR / "eval_threshold_metrics.csv", index=False)
    print(met[["model", "threshold_rule", "threshold", "precision", "recall", "f1", "FPR"]]
          .round(3).to_string(index=False))

    name = best_model_name()          # highest CV PR-AUC (chosen on dev, not test)
    if name not in test:
        name = next(iter(test))
    sel = test[name].assign(yhat=(test[name].proba >= thr[name]).astype(int))
    fig_curves(plt, test)
    fig_confusion(plt, test[name], thr[name], name)
    fig_groups(plt, sel, name, thr[name])
    fig_delay(plt, test, thr)
    fig_models(plt, test, thr)
    print(fig_prevalence(plt).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
