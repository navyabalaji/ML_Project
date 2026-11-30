# Flight Departure Delay Prediction — ML Project

Predict whether a US domestic flight will depart late (≥ 15 min) using
BTS January 2024 data. The pipeline is split into five phases:

```
p1  → p2  → p3 (tree baselines)
              ↘
               p4 (boosting models) → p5 (analysis)
```

---

## Repository Structure

```
ML_Project/
├── config.py                       # shared paths, dates, constants, plot style
├── requirements.txt                # pip dependencies
│
├── data/                           # committed data files (run-ready)
│   ├── cleaned_flights.csv         # output of P1
│   ├── features_v1.csv             # output of P2  (created on first run)
│   ├── train.csv / test.csv        # simple split from P1
│   └── Bansard-airlines-codes-IATA-ICAO.xlsx
│
├── docs/                           # project documentation
│   ├── ML project (1).pdf
│   └── project_viva_guide.pdf
│
├── p1_data_cleaning/
│   └── cleanup.py                  # clean raw BTS CSV → data/cleaned_flights.csv
│
├── p2_eda_features/
│   ├── eda.py                      # exploratory data analysis → outputs/figures/
│   ├── features.py                 # feature engineering → data/features_v1.csv
│   ├── visualizations.py           # reusable plot helpers
│   ├── feature_groups.json         # machine-readable feature manifest
│   └── feature_audit.md            # human-readable feature audit
│
├── p3_tree_models/
│   ├── model_decision_tree.py      # Decision Tree  (uses shared CV harness)
│   └── model_random_forest.py      # Random Forest  (uses shared CV harness)
│
├── p4_boosting/
│   ├── common.py                   # shared CV harness + evaluation for all models
│   ├── xgboost_model.py            # XGBoost  (native cats + grid search)
│   ├── lightgbm_model.py           # LightGBM (native cats + grid search)
│   ├── catboost_model.py           # CatBoost (ordered target stats + grid search)
│   ├── adaboost_model.py           # AdaBoost (sklearn, int-coded cats)
│   └── gradient_boosting_model.py  # Gradient Boosting (sklearn, int-coded cats)
│
├── p5_analysis/
│   ├── compare_results.py          # collect all JSONs → outputs/results/summary.csv
│   ├── analysis_f_importance.py    # built-in + permutation + group importance + PDP
│   └── analysis_f_shap.py          # TreeSHAP: summary, dependence, local explanations
│
├── p6_app/                         # functional UI (AERIX style) + FastAPI serve
│   ├── index.html                  # single-file dashboard (zero build)
│   ├── serve.py                    # FastAPI: /api/results, /api/features, /api/predict
│   └── README.md                   # run steps + how to wire the trained model
│
└── outputs/
    ├── figures/                    # all matplotlib PNGs
    ├── tables/                     # CSV tables from EDA and analysis
    ├── results/                    # per-model JSON metrics + summary.csv
    ├── models/                     # .joblib files  (git-ignored; regenerate locally)
    └── predictions/                # test-set probability CSVs (git-ignored)
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-clean raw data — skip if using the committed cleaned_flights.csv
python p1_data_cleaning/cleanup.py

# 3. Run EDA
python p2_eda_features/eda.py

# 4. Build the feature table  — required before any model script
python p2_eda_features/features.py

# 5. Tree baselines
python p3_tree_models/model_decision_tree.py
python p3_tree_models/model_random_forest.py

# 6. Boosting models (run in any order; each is independent)
python p4_boosting/xgboost_model.py
python p4_boosting/lightgbm_model.py
python p4_boosting/catboost_model.py
python p4_boosting/adaboost_model.py           # optional — slow
python p4_boosting/gradient_boosting_model.py  # optional — slow

# 7. Analysis
python p5_analysis/compare_results.py          # summary table
python p2_eda_features/visualizations.py       # feature & comparison figures
python p5_analysis/analysis_f_shap.py          # SHAP explanations  (needs P4 models)
python p5_analysis/analysis_f_importance.py    # feature importance (needs P4 + SHAP)

# 8. Extra evaluation (report sections on curves, errors, ablation, PCA, cost)
python p5_analysis/refit_predictions.py        # refit with stored best params -> test + dev OOF predictions
python p5_analysis/analysis_errors.py          # ROC/PR curves, thresholds, error analysis, fold prevalence
python p5_analysis/ablation_groups.py          # retrained drop-one / only-one group ablation (XGBoost)
python p5_analysis/pca_experiment.py           # PCA (train-fold fit) vs original features (XGBoost)
python p5_analysis/benchmark_inference.py      # model size + inference time (run on an idle machine)
```

---

## Frontend / UI (p6_app)

A functional UI integrated with the pipeline. Zero build; shows the **real**
pipeline output and lets you score a flight at checkpoint T.

```bash
# Option A — standalone (no backend): just open the file
#   p6_app/index.html      (double-click)

# Option B — live API (serves the UI + real results + /predict)
pip install fastapi uvicorn joblib pandas
uvicorn p6_app.serve:app --reload --port 8000
#   then open http://localhost:8000/
```

- **Design**: AERIX "chart-paper" system — B612 + Newsreader fonts, vellum/ink
  palette, D3-style SVG charts with draw-in animation.
- **Sections**: Overview · Data & EDA · Benchmark · Analysis (A feature
  importance + group ablation, C efficiency, E error/reliability) · Predict.
- **Data source**: every number is read from `outputs/results/*.json` and
  `outputs/tables/*` — no hardcoded figures.
- **Live prediction**: `POST /api/predict` returns an illustrative score until
  the trained model is wired in (one-step guide in `p6_app/README.md`).

---

## Evaluation Protocol

All models (including P3 tree baselines) use the same forward-chaining
time-series cross-validation defined in `p4_boosting/common.py`:

| Split | Dates | Purpose |
|-------|-------|---------|
| Development | Jan 1 – Jan 23 | 3 forward-chaining CV folds |
| Gap | Jan 24 | Not used |
| Test | Jan 25 – Jan 31 | Evaluated **once** at the end |

Primary metric: **PR-AUC** (precision-recall AUC), because the dataset is
class-imbalanced (~15% delayed flights). ROC-AUC, Brier score and log-loss
are also reported.

---

## Key Design Decisions

- **Checkpoint T = −2 h**: every feature is either known from the schedule
  (calendar, route, aircraft plan) or was **observed before T** (congestion,
  previous leg status, historical rates). No future information leaks in.
- **Categorical handling**: XGBoost, LightGBM and CatBoost use their native
  categorical APIs. Sklearn models (Decision Tree, Random Forest, AdaBoost,
  GradientBoosting) receive integer-coded categories via `to_sklearn()`.
- **Class imbalance**: boosting models use `class_weight`/`scale_pos_weight`
  or balanced sample weights. All metrics are computed on the raw class
  distribution (no resampling at test time).

---

## Data

| File | Rows | Description |
|------|------|-------------|
| `data/cleaned_flights.csv` | ~559k | Cleaned BTS data, Jan 2024 |
| `data/features_v1.csv` | ~559k | 55-feature table (created by P2) |
| `data/train.csv` | ~430k | Simple date-split train set (from P1) |
| `data/test.csv` | ~129k | Simple date-split test set (from P1) |

> **Note:** `data/features_v1.csv` is generated by `python p2_eda_features/features.py`
> and is not committed (it is large). Run P2 first.

---

## Branches

| Branch | Contents |
|--------|----------|
| `main` | ✅ Merged, clean, run-ready |
| `navya` | Original navya development branch (archived) |
