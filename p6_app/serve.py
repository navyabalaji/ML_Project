"""
p6_app/serve.py - thin FastAPI layer that serves the AERO frontend and exposes
the pipeline's real outputs. Keeps the ML code in p1..p5 untouched.

Run:
    pip install fastapi uvicorn joblib pandas
    uvicorn p6_app.serve:app --reload --port 8000
then open http://localhost:8000/

Endpoints:
    GET  /                      -> the AERO UI (p6_app/index.html)
    GET  /api/health            -> {"ok": true, ...}
    GET  /api/results           -> every outputs/results/*.json + summary
    GET  /api/results/{model}   -> one model's metrics JSON
    GET  /api/features          -> feature_groups.json (groups + column audit)
    POST /api/predict           -> late-probability for one flight at checkpoint T
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent
sys.path.insert(0, str(REPO_DIR))

from config import RESULT_DIR, TABLE_DIR, MODEL_DIR, REPO_DIR as RD  # noqa: E402

FEATURE_GROUPS = json.loads(
    (RD / "p2_eda_features" / "feature_groups.json").read_text()
)

app = FastAPI(title="AERO — Flight Delay API", version="0.1")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


# ── static UI ────────────────────────────────────────────────────────────
@app.get("/")
def index() -> FileResponse:
    return FileResponse(APP_DIR / "index.html")


# ── results ──────────────────────────────────────────────────────────────
@app.get("/api/health")
def health() -> dict:
    models = sorted(p.stem for p in RESULT_DIR.glob("*.json"))
    have_model = (MODEL_DIR / "catboost.joblib").exists()
    return {"ok": True, "models": models, "live_model": have_model}


@app.get("/api/results")
def results() -> dict:
    out = {}
    for p in sorted(RESULT_DIR.glob("*.json")):
        out[p.stem] = json.loads(p.read_text())
    summary = TABLE_DIR / "results_table.md"
    return {"models": out, "summary_md": summary.read_text() if summary.exists() else None}


@app.get("/api/results/{model}")
def result_one(model: str) -> dict:
    p = RESULT_DIR / f"{model}.json"
    if not p.exists():
        raise HTTPException(404, f"no results for '{model}'")
    return json.loads(p.read_text())


@app.get("/api/features")
def features() -> dict:
    return FEATURE_GROUPS


# ── predict ──────────────────────────────────────────────────────────────
class FlightInput(BaseModel):
    carrier_base_rate: float = 0.23   # carrier historical late rate
    dep_hour: int = 19                # scheduled departure hour (0-23)
    origin_backlog: int = 1           # 0 light / 1 moderate / 2 heavy
    first_wave: int = 0               # 1 if no prior leg to observe
    prior_leg_delay_min: float = 22.0 # observed delay of inbound aircraft (min)


# Empirical late-rate by scheduled hour (from cleaned_flights.csv, all 558,715 rows)
_HOUR_LATE = [0.2486, 0.253, 0.2984, 0.264, 0.1724, 0.1064, 0.0999, 0.1246,
              0.1518, 0.1771, 0.2107, 0.2254, 0.2438, 0.2566, 0.2693, 0.2879,
              0.2877, 0.2892, 0.3039, 0.3167, 0.3089, 0.2886, 0.2449, 0.232]


def _illustrative(f: FlightInput) -> dict:
    """Transparent logit over the top SHAP drivers. Matches the UI's client-side
    scorer so the two agree until the trained model is wired in below."""
    import math
    prior = f.prior_leg_delay_min
    hour_risk = _HOUR_LATE[max(0, min(23, f.dep_hour))] - 0.23
    terms = {
        "prior_leg_delay": -0.9 if prior <= 0 else (2.4 if prior >= 55 else 1.3 if prior >= 22 else 0.2),
        "evening_peak_hour": hour_risk * 6,
        "origin_backlog": f.origin_backlog * 0.7,
        "carrier_base_rate": (f.carrier_base_rate - 0.23) * 5,
        "first_wave_no_signal": f.first_wave * 0.5,
    }
    z = -0.85 + sum(terms.values())
    p = 1 / (1 + math.exp(-z))
    return {"late_probability": round(p, 4), "contributions": terms, "source": "illustrative"}


@app.post("/api/predict")
def predict(f: FlightInput) -> dict:
    """Returns P(LATE=1) at checkpoint T.

    If a trained model + a median feature template are present on disk, this is
    where you plug them in (build the 55-feature row, override the UI-driven
    fields, call model.predict_proba). Until then we return the illustrative
    scorer so the endpoint is always live for the UI.
    """
    model_path = MODEL_DIR / "catboost.joblib"
    template = APP_DIR / "predict_template.json"   # optional: {feature: median_value}
    if model_path.exists() and template.exists():
        try:
            import joblib
            import pandas as pd
            row = json.loads(template.read_text())
            row["dep_hour"] = f.dep_hour
            row["origin_backlog_at_T"] = f.origin_backlog
            row["prev_leg_delay_obs"] = f.prior_leg_delay_min
            row["propagated_delay_est"] = f.prior_leg_delay_min
            row["has_prev_leg"] = 0 if f.first_wave else 1
            row["carrier_recent_late_rate"] = f.carrier_base_rate
            X = pd.DataFrame([row])[FEATURE_GROUPS["features"]]
            p = float(joblib.load(model_path).predict_proba(X)[:, 1][0])
            return {"late_probability": round(p, 4), "source": "catboost.joblib"}
        except Exception as e:  # noqa: BLE001
            return {**_illustrative(f), "note": f"model load failed: {e}"}
    return _illustrative(f)
