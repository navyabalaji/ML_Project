"""
compare_results.py - P5: Collects all outputs/results/*.json into one comparison table.

Handles both result schemas:
  - Simple (from P3 tree models): flat JSON with accuracy, roc_auc, etc.
  - CV (from P4 boosting models): nested JSON with cv / test dicts.

Output: outputs/results/summary.csv   (sorted by test PR-AUC descending)

Run: python p5_analysis/compare_results.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RESULT_DIR


def flatten(path: Path) -> dict:
    """Return a flat dict of key metrics from any result JSON."""
    d = json.loads(path.read_text())
    row = {"model": d.get("model", path.stem), "result_file": path.name}

    # --- CV-protocol schema (P4 boosting models) -------------------------
    if "cv" in d and "test" in d:
        cv   = d["cv"]
        test = d["test"]
        ens  = d.get("test_seed_avg_ensemble", {})
        row.update({
            "schema":           "cv",
            "cv_roc_auc_mean":  cv.get("roc_auc_mean"),
            "cv_roc_auc_std":   cv.get("roc_auc_std"),
            "cv_pr_auc_mean":   cv.get("pr_auc_mean"),
            "cv_pr_auc_std":    cv.get("pr_auc_std"),
            "cv_brier_mean":    cv.get("brier_mean"),
            "test_roc_auc_mean": test.get("roc_auc_mean"),
            "test_roc_auc_std":  test.get("roc_auc_std"),
            "test_pr_auc_mean":  test.get("pr_auc_mean"),
            "test_pr_auc_std":   test.get("pr_auc_std"),
            "test_pr_auc_ensemble": ens.get("pr_auc"),
            "baseline_pr_auc":  d.get("baseline_test", {}).get("pr_auc"),
            "fit_seconds":      d.get("fit_seconds_full_dev"),
            "n_test_flights":   d.get("n_test_flights"),
        })

    # --- simple schema (P3 tree models, legacy) --------------------------
    else:
        row.update({
            "schema":          "simple",
            "accuracy":        d.get("accuracy"),
            "precision":       d.get("precision"),
            "recall":          d.get("recall"),
            "f1":              d.get("f1"),
            "test_roc_auc_mean": d.get("roc_auc"),
            "test_pr_auc_mean":  d.get("pr_auc"),
            "fit_seconds":     d.get("train_time_s"),
            "n_test_flights":  d.get("n_test"),
            "feature_set":     d.get("feature_set"),
        })

    return row


jsons = sorted(RESULT_DIR.glob("*.json"))
if not jsons:
    print(f"No JSON files found in {RESULT_DIR}. Run the model scripts first.")
    sys.exit(0)

rows = [flatten(p) for p in jsons]
df = pd.DataFrame(rows)

# Sort: CV models first (by test PR-AUC), then simple
df["_sort_key"] = df["test_pr_auc_mean"].fillna(-1)
df = df.sort_values("_sort_key", ascending=False).drop(columns=["_sort_key"])

out = RESULT_DIR / "summary.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df)} rows → {out}")
print()
print(df.to_string(index=False))
