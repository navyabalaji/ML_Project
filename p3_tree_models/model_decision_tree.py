"""
model_decision_tree.py - P3: Decision Tree baseline.

A single tree of if/else splits: fast, interpretable, good for understanding
which features the model is acting on. Depth and leaf size are capped to
prevent memorising the training data.

Uses the shared p4_boosting/common.py harness with use_sklearn_cats=True
so pandas category columns are converted to integer codes before fitting.

Run: python p3_tree_models/model_decision_tree.py
"""
import sys
from pathlib import Path

import joblib
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4_boosting.common import run_benchmark

RANDOM_STATE = 42


def fit_predict(params, X_tr, y_tr, X_ev, seed):
    model = DecisionTreeClassifier(
        max_depth=params.get("max_depth", 10),
        min_samples_leaf=params.get("min_samples_leaf", 50),
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(X_tr, y_tr)
    return model, model.predict_proba(X_ev)[:, 1]


# Small grid: depth controls bias/variance, leaf size controls overfit
GRID = [
    {"max_depth": d, "min_samples_leaf": l}
    for d in [6, 10, 15]
    for l in [30, 50]
]

if __name__ == "__main__":
    run_benchmark(
        "DecisionTree", fit_predict, GRID,
        save_model=lambda m, stem: joblib.dump(m, f"{stem}.joblib"),
        use_sklearn_cats=True,
    )
