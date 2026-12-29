from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

app = FastAPI(title="BugLens Inference API", version="0.1.0")
_MODEL = None
_MODEL_URI: str | None = None


def resolve_champion_uri(model_name: str = "buglens", alias: str = "champion") -> str:
    client = MlflowClient()
    mv = client.get_model_version_by_alias(model_name, alias)
    return f"models:/{model_name}/{mv.version}"


class PredictRequest(BaseModel):
    inputs: list[dict[str, Any]]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, Any]:
    return {"ready": _MODEL is not None, "model_uri": _MODEL_URI}


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    global _MODEL, _MODEL_URI
    if _MODEL is None:
        uri = os.getenv("BUGLENS_MODEL_URI")
        if not uri:
            raise HTTPException(status_code=503, detail="Model not loaded; set BUGLENS_MODEL_URI")
        _MODEL = mlflow.pyfunc.load_model(uri)
        _MODEL_URI = uri
    preds = _MODEL.predict(req.inputs)
    return {
        "model_uri": _MODEL_URI,
        "predictions": preds.tolist() if hasattr(preds, "tolist") else list(preds),
    }


# --- BugLens v2 Offline Symbolic + Bayesian Endpoints ---
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import sympy as sp_sym
import buglens.symbolic.parser as sp_parse
import buglens.symbolic.operators as op
from buglens.modeling.fusion import smoothed_symbolic_likelihood, selective_decision_policy

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SymbolicDiagnoseRequest(BaseModel):
    expression: str
    student_answer: str
    probes_used: int = 0


def _answers_equiv(pred_expr: str | None, student_ans: str) -> bool:
    if not pred_expr:
        return False
    sa = str(pred_expr).strip().replace("^", "**")
    sb = str(student_ans).strip().replace("^", "**")
    if sa == sb:
        return True
    try:
        return sp_sym.simplify(sp_sym.sympify(sa) - sp_sym.sympify(sb)) == 0
    except Exception:
        return False


@app.get("/api/v1/health")
def v1_health() -> dict[str, str]:
    return {"status": "ok", "engine": "symbolic-bayesian-v2"}


@app.post("/api/v1/diagnose")
def v1_diagnose(req: SymbolicDiagnoseRequest) -> dict[str, Any]:
    try:
        ast_node = sp_parse.parse(req.expression)
        raw_outputs = list(op.run_all_operators(ast_node))
    except Exception as exc:
        return {
            "action": "ABSTAIN",
            "target_bug": None,
            "confidence": 0.0,
            "reason": f"Out of supported AST scope ({type(exc).__name__})",
            "replays": [],
            "posterior": {},
        }

    matched = [
        ro.model_copy(
            update={"matches_student": _answers_equiv(ro.predicted_expression, req.student_answer)}
        )
        for ro in raw_outputs
    ]
    lik = smoothed_symbolic_likelihood(matched)
    prior = np.ones_like(lik, dtype=float) / len(lik)
    post = prior * lik
    post = post / post.sum() if post.sum() > 0 else prior

    dec = selective_decision_policy(post, matched, probes_used=req.probes_used)
    labels = [ro.bug_id for ro in matched] + ["unknown"]
    posterior_map = {lbl: round(float(prob), 4) for lbl, prob in zip(labels, post)}

    return {
        "action": str(dec.action).upper(),
        "target_bug": dec.target_bug,
        "confidence": round(float(dec.confidence), 4),
        "reason": getattr(dec, "reason", ""),
        "posterior": posterior_map,
        "replays": [
            {
                "family": ro.bug_id,
                "predicted_expression": ro.predicted_expression,
                "predicted_latex": ro.predicted_latex,
                "trace_steps": list(ro.trace_steps),
                "matches_student": bool(ro.matches_student),
            }
            for ro in matched
        ],
    }
