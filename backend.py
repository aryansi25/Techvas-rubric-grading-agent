"""FastAPI backend for IELTS Writing grading and feedback."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from checks import check_essay, load_offtopic_checker
from db import (
    compute_cache_key,
    get_cached_feedback,
    get_history,
    init_db,
    save_feedback_record,
    save_score_record,
)
from feedback import generate_feedback
from model import MODEL_PATH, WORD_RE, load as load_model, score as score_essay

STATE: dict[str, Any] = {
    "model": None,
    "checker": None,
}


class ScoreRequest(BaseModel):
    task: int = Field(..., ge=1, le=2)
    prompt: str = ""
    essay: str = ""


def _validate_text(prompt: str, essay: str) -> None:
    if not prompt or not prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
    if not essay or not essay.strip():
        raise HTTPException(status_code=400, detail="Essay cannot be empty.")
    words = WORD_RE.findall(essay)
    if len(words) < 30:
        raise HTTPException(
            status_code=400,
            detail=f"Essay is too short ({len(words)} words). Please enter at least 30 words.",
        )


def _get_loaded_model() -> dict[str, Any]:
    if STATE["model"] is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model artifact not found. Run `python model.py data.csv` first.",
            )
        STATE["model"] = load_model(MODEL_PATH)
    return STATE["model"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if MODEL_PATH.exists():
        STATE["model"] = load_model(MODEL_PATH)
    STATE["checker"] = load_offtopic_checker()
    yield


app = FastAPI(
    title="IELTS Writing Grader & Feedback API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    model_loaded = STATE["model"] is not None
    model_version = STATE["model"].get("model_version") if model_loaded else None
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "model_version": model_version,
        "offtopic_checker_loaded": STATE["checker"] is not None,
    }


@app.post("/score")
def score_endpoint(req: ScoreRequest) -> dict[str, Any]:
    _validate_text(req.prompt, req.essay)
    model = _get_loaded_model()
    model_version = str(model.get("model_version", "unknown"))

    overall = float(score_essay(model, req.essay, req.prompt, req.task))
    check_res = check_essay(
        req.essay, req.prompt, req.task, overall, checker=STATE.get("checker")
    )
    input_hash = compute_cache_key(req.essay, req.prompt, req.task, model_version)

    record_id = save_score_record(
        input_hash=input_hash,
        task=req.task,
        prompt=req.prompt,
        essay=req.essay,
        overall=overall,
        flags=check_res["flags"],
        model_version=model_version,
    )

    return {
        "id": record_id,
        "input_hash": input_hash,
        "task": req.task,
        "overall": overall,
        "confidence": check_res["confidence"],
        "flags": check_res["flags"],
        "checks": check_res,
        "model_version": model_version,
        "disclaimer": "Predicted overall band from local ML model; this is not an official IELTS score.",
    }


@app.post("/feedback")
def feedback_endpoint(req: ScoreRequest) -> dict[str, Any]:
    _validate_text(req.prompt, req.essay)
    model = _get_loaded_model()
    model_version = str(model.get("model_version", "unknown"))

    overall = float(score_essay(model, req.essay, req.prompt, req.task))
    check_res = check_essay(
        req.essay, req.prompt, req.task, overall, checker=STATE.get("checker")
    )
    input_hash = compute_cache_key(req.essay, req.prompt, req.task, model_version)

    cached = get_cached_feedback(input_hash, model_version)
    if cached is not None:
        return {
            "cached": True,
            "input_hash": input_hash,
            "overall": overall,
            "model_version": model_version,
            "feedback": cached,
        }

    fb = generate_feedback(
        essay=req.essay,
        prompt=req.prompt,
        task=req.task,
        overall_band=overall,
        checks=check_res,
    )
    save_feedback_record(
        input_hash=input_hash,
        task=req.task,
        prompt=req.prompt,
        essay=req.essay,
        overall=overall,
        feedback=fb,
        flags=check_res["flags"],
        model_version=model_version,
    )

    return {
        "cached": False,
        "input_hash": input_hash,
        "overall": overall,
        "model_version": model_version,
        "feedback": fb,
    }


@app.get("/history")
def history_endpoint(limit: int = 50) -> dict[str, Any]:
    init_db()
    rows = get_history(limit=limit)
    return {"count": len(rows), "items": rows}
