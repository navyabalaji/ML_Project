# p6_app — AERO frontend

Functional UI for the Flight Departure Delay project (marking-scheme component 4).
AERIX "chart-paper" design system: B612 + Newsreader, vellum/ink palette, no cards,
D3-style SVG charts with draw-in animation. All numbers are the real pipeline output
from `outputs/results/*.json` and `outputs/tables/*`.

## Files
- `index.html` — the single-file UI (zero build; opens by double-click). Sections:
  Overview · Data & EDA · Benchmark · Analysis (A feature importance + group ablation,
  C efficiency, E error/reliability) · Predict.
- `serve.py` — thin FastAPI layer: serves the UI and exposes real results + a `/api/predict`.

## Run standalone (no backend)
Just open `index.html`. Numbers are inlined; the Predict panel uses a transparent
illustrative scorer over the top SHAP drivers.

## Run with the live API
```bash
pip install fastapi uvicorn joblib pandas
uvicorn p6_app.serve:app --reload --port 8000
# open http://localhost:8000/
```
`/api/results` and `/api/features` read the real JSON/tables. `/api/predict` returns
the illustrative score until a trained model is wired in.

## Wire the trained model into /api/predict
1. In a model script, after fitting the best estimator on all dev data, also dump a
   median feature row:
   ```python
   import joblib, json
   joblib.dump(best_model, MODEL_DIR / "catboost.joblib")
   (REPO_DIR/"p6_app"/"predict_template.json").write_text(
       json.dumps(dev[FEATURES].median(numeric_only=True).to_dict()))
   ```
2. `serve.py` then builds the 55-feature row from the template, overrides the
   UI-driven fields, and calls `predict_proba` — no other change needed.
3. In `index.html`, point the Predict button at `fetch('/api/predict', …)` instead of
   the client-side stub (one function to swap).

## Design tokens (match AERIX, from SIH2026-main/web/src/index.css)
vellum `#F0F2EE` · ink `#1A2B3C` · ink-2 `#4A5A68` · contour `#C9D0CB`
route-blue `#2A5FA5` · route-mag `#B0286A` · route-teal `#2F7D6D`
fonts: B612 (UI/mono) · Newsreader (headlines/prose).
