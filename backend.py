"""Hardened FastAPI backend: score/embedding caching, async /feedback jobs, circuit breaker, WAL SQLite, optional API key."""

from __future__ import annotations

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel

from checks import (
    apply_under_length_guard,
    check_essay,
    detect_prompt_injection,
    load_conformal_table,
    load_offtopic_checker,
    validate_essay_input,
)
from config import INVALID_ESSAY_MESSAGE, show_language_issues, show_next_steps
from db import (
    compute_cache_key,
    get_cached_embedding,
    get_cached_feedback,
    get_cached_issues,
    get_cached_score,
    get_feedback_job,
    get_history,
    init_db,
    save_cached_embedding,
    save_cached_issues,
    save_feedback_record,
    save_score_record,
    create_feedback_job,
    update_feedback_job,
)
from error_detector import GRAMMAR_UNAVAILABLE_NOTICE, detect_errors, get_language_tool
from feedback import CIRCUIT_BREAKER, generate_feedback, is_ollama_available
from model import (
    MODEL_PATH,
    WORD_RE,
    encode_essays_chunked,
    load as load_model,
    predict_frozen_batch,
    round_to_half_band,
)

_DOTENV_PATH = Path(__file__).parent / ".env"
if _DOTENV_PATH.exists():
    load_dotenv(dotenv_path=_DOTENV_PATH, override=False)

STATE: dict[str, Any] = {
    "model": None,
    "checker": None,
}
EXECUTOR = ThreadPoolExecutor(max_workers=4)


class ScoreRequest(BaseModel):
    task: int
    prompt: str = ""
    essay: str = ""


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce X-API-Key when API_AUTH_KEY is configured in environment; disabled in dev if unset."""
    expected = os.getenv("API_AUTH_KEY", "").strip()
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key.")


def _validate_text(task: int, prompt: str, essay: str) -> None:
    if task not in (1, 2):
        raise HTTPException(status_code=400, detail="Task must be 1 or 2.")
    if not prompt or not prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
    if not essay or not essay.strip():
        raise HTTPException(status_code=400, detail="Essay cannot be empty.")


def _get_loaded_checker():
    if STATE["checker"] is None:
        STATE["checker"] = load_offtopic_checker()
    return STATE["checker"]


def _ensure_valid_essay_or_400(req: ScoreRequest) -> None:
    _validate_text(req.task, req.prompt, req.essay)
    is_valid, err_msg, _ = validate_essay_input(req.essay, req.prompt, checker=_get_loaded_checker())
    if not is_valid:
        raise HTTPException(status_code=400, detail=err_msg or INVALID_ESSAY_MESSAGE)


def _get_loaded_model() -> dict[str, Any]:
    if STATE["model"] is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model artifact not found. Run `python model.py data.csv` first.",
            )
        STATE["model"] = load_model(MODEL_PATH)
    return STATE["model"]


def _get_or_detect_issues(essay: str, prompt: str) -> dict[str, Any] | None:
    if not show_language_issues():
        return None
    lt_disabled = os.getenv("DISABLE_LANGUAGETOOL", "").strip().lower() in ("1", "true", "yes")
    cached = get_cached_issues(essay)
    if cached is not None and not (lt_disabled and cached.get("grammar_available")):
        return cached
    report = detect_errors(essay, prompt, use_language_tool=not lt_disabled)
    save_cached_issues(essay, report)
    return report


def _grammar_notice_for(issues_report: dict[str, Any] | None) -> str | None:
    if not show_language_issues():
        return None
    if not issues_report or issues_report.get("grammar_available", True):
        return None
    return str(issues_report.get("grammar_notice") or GRAMMAR_UNAVAILABLE_NOTICE)


def _score_with_cache(req: ScoreRequest) -> dict[str, Any]:
    model = _get_loaded_model()
    model_version = str(model.get("model_version", "unknown"))
    input_hash = compute_cache_key(req.essay, req.prompt, req.task, model_version)

    cached_score = get_cached_score(input_hash, model_version)
    if cached_score is not None:
        c_checks = cached_score["checks"]
        ct = load_conformal_table()
        bk = c_checks.get("bucket")
        if ct and bk in ct.get("buckets", {}):
            c_checks["bucket_accuracy"] = ct["buckets"][bk]
        issues_report = _get_or_detect_issues(req.essay, req.prompt)
        return {
            "id": cached_score["id"],
            "cached": True,
            "input_hash": input_hash,
            "task": req.task,
            "overall": cached_score["overall"],
            "likely_range": c_checks.get("likely_range"),
            "likely_range_str": c_checks.get("likely_range_str"),
            "bucket": c_checks.get("bucket"),
            "bucket_accuracy": c_checks.get("bucket_accuracy"),
            "confidence": cached_score["confidence"],
            "flags": cached_score["flags"],
            "checks": c_checks,
            "issues_report": issues_report,
            "grammar_notice": _grammar_notice_for(issues_report),
            "model_version": model_version,
            "disclaimer": "Predicted overall band from local ML model; this is not an official IELTS score.",
        }

    has_inj, sanitized_essay = detect_prompt_injection(req.essay)
    scoring_essay = sanitized_essay if (has_inj and sanitized_essay.strip()) else req.essay

    # Check embedding cache for MPNet-enabled models
    emb_pre = None
    if str(model_version) != "baseline_tfidf_ridge_v1":
        cached_vec = get_cached_embedding(scoring_essay, req.task)
        if cached_vec is not None:
            emb_pre = cached_vec.reshape(1, -1)
        else:
            emb_pre = encode_essays_chunked([scoring_essay], [req.task], model.get("mpnet_model_name"))
            save_cached_embedding(scoring_essay, req.task, emb_pre[0])

    raw_pred = float(predict_frozen_batch(
        model, [scoring_essay], [req.prompt], [req.task], X_emb_precomputed=emb_pre, apply_calibration=True
    )[0])
    wc_essay = len(WORD_RE.findall(scoring_essay or ""))
    guarded_pred, raw_uncapped, cap_applied = apply_under_length_guard(raw_pred, wc_essay, req.task)
    overall = float(round_to_half_band(guarded_pred))
    issues_report = _get_or_detect_issues(req.essay, req.prompt)
    check_res = check_essay(
        req.essay,
        req.prompt,
        req.task,
        overall,
        checker=_get_loaded_checker(),
        raw_predicted_band=float(guarded_pred),
        raw_uncapped_band=raw_uncapped,
        under_min_cap_applied=cap_applied,
    )
    record_id = save_score_record(
        input_hash=input_hash,
        task=req.task,
        prompt=req.prompt,
        essay=req.essay,
        overall=overall,
        confidence=check_res["confidence"],
        checks=check_res,
        flags=check_res["flags"],
        model_version=model_version,
    )
    return {
        "id": record_id,
        "cached": False,
        "input_hash": input_hash,
        "task": req.task,
        "overall": overall,
        "likely_range": check_res.get("likely_range"),
        "likely_range_str": check_res.get("likely_range_str"),
        "bucket": check_res.get("bucket"),
        "bucket_accuracy": check_res.get("bucket_accuracy"),
        "confidence": check_res["confidence"],
        "flags": check_res["flags"],
        "checks": check_res,
        "issues_report": issues_report,
        "grammar_notice": _grammar_notice_for(issues_report),
        "model_version": model_version,
        "disclaimer": "Predicted overall band from local ML model; this is not an official IELTS score.",
    }


def _run_feedback_job(
    job_id: str,
    req: ScoreRequest,
    score_info: dict[str, Any],
) -> None:
    try:
        fb = generate_feedback(
            essay=req.essay,
            prompt=req.prompt,
            task=req.task,
            overall_band=score_info["overall"],
            checks=score_info["checks"],
            issues_report=score_info.get("issues_report"),
        )
        save_feedback_record(
            input_hash=score_info["input_hash"],
            task=req.task,
            prompt=req.prompt,
            essay=req.essay,
            overall=score_info["overall"],
            confidence=score_info["confidence"],
            checks=score_info["checks"],
            feedback=fb,
            flags=score_info["flags"],
            model_version=score_info["model_version"],
        )
        result_payload = {
            "cached": False,
            "input_hash": score_info["input_hash"],
            "overall": score_info["overall"],
            "model_version": score_info["model_version"],
            "feedback": fb,
        }
        update_feedback_job(job_id, status="completed", result=result_payload)
    except Exception as exc:
        update_feedback_job(job_id, status="failed", error=f"{type(exc).__name__}: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if MODEL_PATH.exists():
        STATE["model"] = load_model(MODEL_PATH)
        try:
            predict_frozen_batch(
                STATE["model"],
                ["Warmup sentence for local neural encoders and language model scoring."],
                ["Discuss urban transport."],
                [2],
                apply_calibration=True,
            )
        except Exception:
            pass
    STATE["checker"] = load_offtopic_checker()
    if show_language_issues() and os.getenv("DISABLE_LANGUAGETOOL", "").strip().lower() not in ("1", "true", "yes"):
        lt = get_language_tool()
        if lt is not None:
            try:
                detect_errors("Warmup sentence for grammar checker.", "Prompt", use_language_tool=True)
            except Exception:
                pass
    yield


app = FastAPI(
    title="IELTS Writing Grader & Feedback API (v2)",
    version="2.0.0",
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
        "circuit_breaker": CIRCUIT_BREAKER.status(),
        "auth_enabled": bool(os.getenv("API_AUTH_KEY", "").strip()),
    }


@app.post("/score", dependencies=[Depends(verify_api_key)])
def score_endpoint(req: ScoreRequest) -> dict[str, Any]:
    _ensure_valid_essay_or_400(req)
    init_db()
    return _score_with_cache(req)


def _format_feedback_for_flags(fb: dict[str, Any]) -> dict[str, Any]:
    if not show_next_steps() and isinstance(fb, dict) and "next_steps" in fb:
        cleaned = dict(fb)
        cleaned.pop("next_steps", None)
        return cleaned
    return fb


@app.post("/feedback", dependencies=[Depends(verify_api_key)])
def feedback_endpoint(
    req: ScoreRequest,
    async_mode: bool | None = Query(default=None),
) -> dict[str, Any]:
    _ensure_valid_essay_or_400(req)
    init_db()
    score_info = _score_with_cache(req)
    input_hash = score_info["input_hash"]
    model_version = score_info["model_version"]
    job_id = uuid.uuid4().hex

    want_next_steps = show_next_steps()
    cached = get_cached_feedback(input_hash, model_version)
    if cached is not None and (not want_next_steps or "next_steps" in cached):
        result_payload = {
            "job_id": job_id,
            "status": "completed",
            "cached": True,
            "input_hash": input_hash,
            "overall": score_info["overall"],
            "model_version": model_version,
            "feedback": _format_feedback_for_flags(cached),
        }
        create_feedback_job(job_id, input_hash, model_version, status="completed", result=result_payload)
        return result_payload

    # Use async job when explicitly requested OR when local Ollama is reachable
    run_async = async_mode if async_mode is not None else is_ollama_available()
    if run_async:
        create_feedback_job(job_id, input_hash, model_version, status="pending")
        EXECUTOR.submit(_run_feedback_job, job_id, req, score_info)
        return {
            "job_id": job_id,
            "status": "pending",
            "cached": False,
            "input_hash": input_hash,
            "overall": score_info["overall"],
            "model_version": model_version,
        }

    # Synchronous fallback path when Ollama is unavailable (keeps smoke tests & template fallback instant)
    fb = generate_feedback(
        essay=req.essay,
        prompt=req.prompt,
        task=req.task,
        overall_band=score_info["overall"],
        checks=score_info["checks"],
        issues_report=score_info.get("issues_report"),
    )
    save_feedback_record(
        input_hash=input_hash,
        task=req.task,
        prompt=req.prompt,
        essay=req.essay,
        overall=score_info["overall"],
        confidence=score_info["confidence"],
        checks=score_info["checks"],
        feedback=fb,
        flags=score_info["flags"],
        model_version=model_version,
    )
    result_payload = {
        "job_id": job_id,
        "status": "completed",
        "cached": False,
        "input_hash": input_hash,
        "overall": score_info["overall"],
        "model_version": model_version,
        "feedback": fb,
    }
    create_feedback_job(job_id, input_hash, model_version, status="completed", result=result_payload)
    return result_payload


@app.get("/feedback/{job_id}", dependencies=[Depends(verify_api_key)])
def feedback_status_endpoint(job_id: str) -> dict[str, Any]:
    init_db()
    job = get_feedback_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Feedback job '{job_id}' not found.")
    if job["status"] == "completed" and isinstance(job.get("result"), dict):
        return {
            "job_id": job_id,
            "status": "completed",
            **job["result"],
        }
    return {
        "job_id": job_id,
        "status": job["status"],
        "input_hash": job["input_hash"],
        "model_version": job["model_version"],
        "error": job["error"],
    }


@app.get("/history", dependencies=[Depends(verify_api_key)])
def history_endpoint(limit: int = 50) -> dict[str, Any]:
    init_db()
    rows = get_history(limit=limit)
    return {"count": len(rows), "items": rows}
