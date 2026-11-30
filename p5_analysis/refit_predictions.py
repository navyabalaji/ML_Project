"""
refit_predictions.py - regenerate the (git-ignored) prediction files without
re-running the grid search.

For every model it reads the best hyper-parameters already chosen by the
benchmark (outputs/results/<model>.json) and repeats only the parts of the
protocol whose outputs are needed for the later analyses:

  a) out-of-fold predictions on the 3 forward-chaining validation folds (seed 0)
     -> outputs/predictions/<model>_cv_oof.csv   (used to pick a decision threshold
        on DEVELOPMENT data only)
  b) refit on all dev data with seeds 0,1,2, average the 3 test probabilities
     -> outputs/predictions/<model>_test.csv     (same file the benchmark writes,
        plus a few columns for error analysis)
     -> outputs/models/<model>.joblib            (seed-0 model, as in the benchmark)

It prints the reproduced test PR-AUC next to the value stored in the JSON so the
refit can be checked against the original run.

Run: python p5_analysis/refit_predictions.py            (all 7 models)
     python p5_analysis/refit_predictions.py XGBoost     (a subset)
"""
import importlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RESULT_DIR, PRED_DIR, MODEL_DIR, SEEDS
from p4_boosting.common import (load_data, time_folds, scores, to_sklearn,
                                FEATURES, TARGET)

# name -> (module with fit_predict, needs integer-coded categoricals)
MODELS = {
    "XGBoost":          ("p4_boosting.xgboost_model", False),
    "LightGBM":         ("p4_boosting.lightgbm_model", False),
    "CatBoost":         ("p4_boosting.catboost_model", False),
    "RandomForest":     ("p3_tree_models.model_random_forest", True),
    "GradientBoosting": ("p4_boosting.gradient_boosting_model", True),
    "DecisionTree":     ("p3_tree_models.model_decision_tree", True),
    "AdaBoost":         ("p4_boosting.adaboost_model", True),
}
ID_COLS = ["FL_DATE", "TAIL_NUM", "OP_CARRIER_FL_NUM", "ORIGIN_CITY_NAME", "DEST_CITY_NAME",
           "CRS_DEP_TIME", "DEP_DELAY", TARGET]
EXTRA_COLS = ["OP_UNIQUE_CARRIER", "ORIGIN_CITY_MARKET_ID", "dep_hour", "day_of_week"]


def main(names):
    dev, test = load_data()
    for name in names:
        module, sk = MODELS[name]
        fit_predict = importlib.import_module(module).fit_predict
        res = json.loads((RESULT_DIR / f"{name.lower()}.json").read_text())
        best = res["best_params"]
        prep = (lambda X: to_sklearn(X[FEATURES])) if sk else (lambda X: X[FEATURES])
        Xd, yd = prep(dev), dev[TARGET].to_numpy()
        Xt, yt = prep(test), test[TARGET].to_numpy()
        print(f"\n[{name}] best params {best}")

        # a) out-of-fold validation predictions (seed 0)
        oof = []
        for f, tr, va in time_folds(dev):
            _, p = fit_predict(best, Xd.iloc[tr], yd[tr], Xd.iloc[va], seed=0)
            oof.append(pd.DataFrame({"fold": f + 1, "FL_DATE": dev["FL_DATE"].iloc[va].values,
                                     TARGET: yd[va], "proba": p}))
            print(f"  fold {f + 1}: PR-AUC {scores(yd[va], p)['pr_auc']:.4f}")
        pd.concat(oof).to_csv(PRED_DIR / f"{name.lower()}_cv_oof.csv", index=False)

        # b) refit on all dev data, 3 seeds, average test probabilities
        probs = []
        for seed in SEEDS:
            t0 = time.time()
            model, p = fit_predict(best, Xd, yd, Xt, seed=seed)
            probs.append(p)
            print(f"  seed {seed}: fit+predict {time.time() - t0:.1f}s  "
                  f"test PR-AUC {scores(yt, p)['pr_auc']:.4f}")
            if seed == SEEDS[0]:
                joblib.dump(model, MODEL_DIR / f"{name.lower()}.joblib")
        p_mean = np.mean(probs, axis=0)
        pred = test[ID_COLS + EXTRA_COLS].copy()
        pred["proba"] = p_mean
        pred.to_csv(PRED_DIR / f"{name.lower()}_test.csv", index=False)

        new = scores(yt, p_mean)["pr_auc"]
        old = res["test_seed_avg_ensemble"]["pr_auc"]
        print(f"[{name}] seed-avg test PR-AUC {new:.4f} (stored {old:.4f}, diff {new - old:+.4f})")


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODELS))
