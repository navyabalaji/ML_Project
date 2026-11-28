"""
model_random_forest.py - P3: Random Forest.

Many decorrelated trees (bootstrap rows + random feature subsets) whose
probabilities are averaged. Usually outperforms a single tree and is a
strong baseline against which the boosting models are compared.

Uses the shared p4_boosting/common.py harness with use_sklearn_cats=True
so pandas category columns are converted to integer codes before fitting.

Run: python p3_tree_models/model_random_forest.py
"""
import sys
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4_boosting.common import run_benchmark

RANDOM_STATE = 42


def fit_predict(params, X_tr, y_tr, X_ev, seed):
    model = RandomForestClassifier(
        n_estimators=params.get("n_estimators", 100),
        max_depth=params.get("max_depth", 12),
        min_samples_leaf=50,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(X_tr, y_tr)
    return model, model.predict_proba(X_ev)[:, 1]


# Grid: more trees rarely hurts; depth controls model complexity
GRID = [
    {"n_estimators": n, "max_depth": d}
    for n in [100, 200]
    for d in [10, 15]
]

if __name__ == "__main__":
    run_benchmark(
        "RandomForest", fit_predict, GRID,
        save_model=lambda m, stem: joblib.dump(m, f"{stem}.joblib"),
        use_sklearn_cats=True,
    )
