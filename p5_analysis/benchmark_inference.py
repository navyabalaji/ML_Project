"""
benchmark_inference.py - inference time and model size of the saved models.

Uses the seed-0 models refit on all dev data (outputs/models/<model>.joblib,
written by the model scripts or refit_predictions.py). Run it when nothing else
is using the CPU.

  * model size     : size of the joblib file on disk (MB)
  * batch inference: predict_proba on the full test set (128,773 flights),
                     best of 5 runs -> microseconds per flight
  * single flight  : predict_proba on one row, median of 200 calls (ms)
                     (includes per-call library overhead, which dominates)
  * training time  : refit time on all dev data, from outputs/results/<model>.json

Outputs: outputs/tables/inference_benchmark.csv
         outputs/figures/eval_07_inference_size.png

Run: python p5_analysis/benchmark_inference.py
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODEL_DIR, RESULT_DIR, TABLE_DIR, FIG_DIR, style_plots, C_BLUE, C_TEXT
from p4_boosting.common import load_data, to_cat, to_sklearn, FEATURES

MODELS = ["XGBoost", "LightGBM", "CatBoost", "RandomForest", "GradientBoosting",
          "DecisionTree", "AdaBoost"]
SKLEARN = {"RandomForest", "GradientBoosting", "DecisionTree", "AdaBoost"}


def prep(name, X):
    if name in SKLEARN:
        return to_sklearn(X)
    return to_cat(X) if name == "CatBoost" else X


def main():
    _, test = load_data()
    X0 = test[FEATURES]
    rows = []
    for m in MODELS:
        path = MODEL_DIR / f"{m.lower()}.joblib"
        if not path.exists():
            print("missing", path); continue
        model = joblib.load(path)
        X = prep(m, X0)
        model.predict_proba(X.iloc[:1000])                      # warm-up
        batch = []
        for _ in range(5):
            t0 = time.perf_counter(); model.predict_proba(X); batch.append(time.perf_counter() - t0)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(X), 200)
        single = []
        for i in idx:
            row = X.iloc[[i]]
            t0 = time.perf_counter(); model.predict_proba(row); single.append(time.perf_counter() - t0)
        r = json.loads((RESULT_DIR / f"{m.lower()}.json").read_text())
        rows.append({"model": m, "size_mb": path.stat().st_size / 1e6,
                     "batch_seconds_test": min(batch),
                     "us_per_flight_batch": min(batch) / len(X) * 1e6,
                     "single_flight_ms_median": float(np.median(single)) * 1e3,
                     "fit_seconds_full_dev": r["fit_seconds_full_dev"],
                     "test_pr_auc": r["test"]["pr_auc_mean"], "best_params": r["best_params"]})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()})
    df = pd.DataFrame(rows)
    df["machine"] = f"{platform.processor()} | {os.cpu_count()} logical CPUs | {platform.system()}"
    df.to_csv(TABLE_DIR / "inference_benchmark.csv", index=False)
    plot(df)


def plot(df):
    plt = style_plots()
    df = df.sort_values("test_pr_auc", ascending=True)
    y = np.arange(len(df))
    panels = [("size_mb", "Model size on disk (MB, log scale)", "{:.2f} MB"),
              ("us_per_flight_batch", "Batch inference (µs per flight, log scale)", "{:.1f} µs"),
              ("single_flight_ms_median", "Single-flight latency (ms, median, log scale)", "{:.1f} ms"),
              ("fit_seconds_full_dev", "Training time on all dev data (s, log scale)", "{:.0f} s")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, (col, title, fmt) in zip(axes, panels):
        ax.barh(y, df[col], height=0.55, color=C_BLUE)
        ax.set_xscale("log")
        for yi, v in zip(y, df[col]):
            ax.text(v * 1.08, yi, fmt.format(v), va="center", fontsize=7.5, color=C_TEXT)
        ax.set_xlim(df[col].min() / 2, df[col].max() * 8)
        ax.set_title(title, loc="left", fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [f"{m}\nPR-AUC {p:.3f}" for m, p in zip(df.model, df.test_pr_auc)])
    fig.suptitle("Deployment cost of each model (seed-0 model refit on Jan 1–23; test = 128,773 flights)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_07_inference_size.png")


if __name__ == "__main__":
    plot(pd.read_csv(TABLE_DIR / "inference_benchmark.csv")) if "--plot" in sys.argv else main()
