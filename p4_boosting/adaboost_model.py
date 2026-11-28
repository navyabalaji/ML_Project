"""
adaboost_model.py - P4: AdaBoost.

AdaBoost sequentially re-weights misclassified flights so each new weak learner
(a shallow decision tree) focuses on the hard cases.

NOTE: sklearn's AdaBoostClassifier does not accept NaN values or native
      categoricals, so we convert categoricals via use_sklearn_cats=True and
      wrap the estimator with SimpleImputer(strategy="median") inside a Pipeline
      (fit strictly on each training fold to prevent leakage).

Run: python p4_boosting/adaboost_model.py
"""
import sys
from pathlib import Path

import joblib
from sklearn.ensemble import AdaBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4_boosting.common import run_benchmark


def fit_predict(params, X_tr, y_tr, X_ev, seed):
    base = DecisionTreeClassifier(
        max_depth=params.get("max_depth", 3),
        class_weight="balanced",
        random_state=seed,
    )
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("clf", AdaBoostClassifier(
            estimator=base,
            n_estimators=params.get("n_estimators", 100),
            learning_rate=params.get("learning_rate", 0.5),
            random_state=seed,
        )),
    ])
    model.fit(X_tr, y_tr)
    return model, model.predict_proba(X_ev)[:, 1]


# Single fast config for runtime sanity; expand to tune further
GRID = [
    {"max_depth": 3, "n_estimators": 100, "learning_rate": 0.5},
]

if __name__ == "__main__":
    run_benchmark(
        "AdaBoost", fit_predict, GRID,
        save_model=lambda m, stem: joblib.dump(m, f"{stem}.joblib"),
        use_sklearn_cats=True,
    )
