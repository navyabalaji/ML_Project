"""
gradient_boosting_model.py - P4: sklearn GradientBoosting.

Each new tree fits the residuals (gradients) of the current ensemble.
sklearn's GradientBoostingClassifier is level-wise and single-threaded, so row
subsampling (subsample=0.5) is used to keep runtime manageable.

NOTE: sklearn's GradientBoostingClassifier does not accept NaN values or native
      categoricals, so we convert categoricals via use_sklearn_cats=True, wrap
      with SimpleImputer(strategy="median") inside a Pipeline, and pass balanced
      sample weights during fit.

Run: python p4_boosting/gradient_boosting_model.py
"""
import sys
from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4_boosting.common import balanced_sample_weight, run_benchmark


def fit_predict(params, X_tr, y_tr, X_ev, seed):
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("clf", GradientBoostingClassifier(
            n_estimators=params.get("n_estimators", 100),
            learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", 3),
            subsample=0.5,
            random_state=seed,
        )),
    ])
    model.fit(X_tr, y_tr, clf__sample_weight=balanced_sample_weight(y_tr))
    return model, model.predict_proba(X_ev)[:, 1]


# Single fast config for runtime sanity; expand to tune further
GRID = [
    {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
]

if __name__ == "__main__":
    run_benchmark(
        "GradientBoosting", fit_predict, GRID,
        save_model=lambda m, stem: joblib.dump(m, f"{stem}.joblib"),
        use_sklearn_cats=True,
    )
