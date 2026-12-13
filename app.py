"""Streamlit frontend for IELTS Writing Grader & Feedback (v2)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

from checks import (
    UNDER_MIN_WARNING_NOTE,
    apply_under_length_guard,
    check_essay,
    detect_prompt_injection,
    load_conformal_table,
    load_offtopic_checker,
    validate_essay_input,
)
from config import INVALID_ESSAY_MESSAGE, show_language_issues, show_next_steps, show_quality_notices
from db import (
    compute_cache_key,
    get_cached_embedding,
    get_cached_feedback,
    get_cached_issues,
    get_cached_score,
    get_history as db_get_history,
    init_db,
    save_cached_embedding,
    save_cached_issues,
    save_feedback_record,
    save_score_record,
)
from error_detector import GRAMMAR_UNAVAILABLE_NOTICE, detect_errors, render_highlighted_essay_html
from feedback import generate_feedback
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
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_AUTH_KEY = os.getenv("API_AUTH_KEY", "").strip()

st.set_page_config(
    page_title="IELTS Writing Grader v2",
    page_icon="✍️",
    layout="wide",
)


def _api_headers() -> dict[str, str]:
    return {"X-API-Key": API_AUTH_KEY} if API_AUTH_KEY else {}


@st.cache_resource
def _get_local_resources():
    init_db()
    model = load_model(MODEL_PATH) if MODEL_PATH.exists() else None
    checker = load_offtopic_checker()
    return model, checker


def _api_available() -> bool:
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        return r.status_code == 200 and r.json().get("model_loaded", False)
    except Exception:
        return False


def _score_via_backend_or_local(task: int, prompt: str, essay: str, use_api: bool) -> dict[str, Any]:
    if use_api:
        resp = requests.post(
            f"{API_BASE_URL}/score",
            json={"task": int(task), "prompt": prompt, "essay": essay},
            headers=_api_headers(),
            timeout=30,
        )
        if resp.status_code != 200:
            detail = resp.json().get("detail", resp.text)
            raise ValueError(detail)
        return resp.json()

    model, checker = _get_local_resources()
    is_valid, err_msg, _ = validate_essay_input(essay, prompt, checker=checker)
    if not is_valid:
        raise ValueError(err_msg or INVALID_ESSAY_MESSAGE)

    if model is None:
        raise RuntimeError("Model artifact not found. Run `python model.py data.csv` first.")
    model_version = str(model.get("model_version", "unknown"))
    input_hash = compute_cache_key(essay, prompt, task, model_version)

    lang_enabled = show_language_issues()

    def _issues_for_essay() -> dict[str, Any] | None:
        if not lang_enabled:
            return None
        rep = get_cached_issues(essay)
        if rep is None:
            rep = detect_errors(essay, prompt)
            save_cached_issues(essay, rep)
        return rep

    cached_score = get_cached_score(input_hash, model_version)
    if cached_score is not None:
        c_checks = cached_score["checks"]
        ct = load_conformal_table()
        bk = c_checks.get("bucket")
        if ct and bk in ct.get("buckets", {}):
            c_checks["bucket_accuracy"] = ct["buckets"][bk]
        issues_report = _issues_for_essay()
        return {
            "id": cached_score["id"],
            "cached": True,
            "input_hash": input_hash,
            "task": int(task),
            "overall": cached_score["overall"],
            "likely_range": c_checks.get("likely_range"),
            "likely_range_str": c_checks.get("likely_range_str"),
            "bucket": c_checks.get("bucket"),
            "bucket_accuracy": c_checks.get("bucket_accuracy"),
            "confidence": cached_score["confidence"],
            "flags": cached_score["flags"],
            "checks": c_checks,
            "issues_report": issues_report,
            "grammar_notice": get_grammar_notice(issues_report),
            "model_version": model_version,
            "disclaimer": "Predicted overall band from local ML model; this is not an official IELTS score.",
        }

    has_inj, sanitized_essay = detect_prompt_injection(essay)
    scoring_essay = sanitized_essay if (has_inj and sanitized_essay.strip()) else essay

    emb_pre = None
    if model_version != "baseline_tfidf_ridge_v1":
        cached_vec = get_cached_embedding(scoring_essay, task)
        if cached_vec is not None:
            emb_pre = cached_vec.reshape(1, -1)
        else:
            emb_pre = encode_essays_chunked([scoring_essay], [int(task)], model.get("mpnet_model_name"))
            save_cached_embedding(scoring_essay, int(task), emb_pre[0])

    raw_pred = float(predict_frozen_batch(
        model, [scoring_essay], [prompt], [int(task)], X_emb_precomputed=emb_pre, apply_calibration=True
    )[0])
    wc_essay = len(WORD_RE.findall(scoring_essay or ""))
    guarded_pred, raw_uncapped, cap_applied = apply_under_length_guard(raw_pred, wc_essay, int(task))
    overall = float(round_to_half_band(guarded_pred))
    check_res = check_essay(
        essay,
        prompt,
        task,
        overall,
        checker=checker,
        raw_predicted_band=float(guarded_pred),
        raw_uncapped_band=raw_uncapped,
        under_min_cap_applied=cap_applied,
    )
    issues_report = _issues_for_essay()
    rec_id = save_score_record(
        input_hash=input_hash,
        task=task,
        prompt=prompt,
        essay=essay,
        overall=overall,
        confidence=check_res["confidence"],
        checks=check_res,
        flags=check_res["flags"],
        model_version=model_version,
    )
    return {
        "id": rec_id,
        "cached": False,
        "input_hash": input_hash,
        "task": int(task),
        "overall": overall,
        "likely_range": check_res.get("likely_range"),
        "likely_range_str": check_res.get("likely_range_str"),
        "bucket": check_res.get("bucket"),
        "bucket_accuracy": check_res.get("bucket_accuracy"),
        "confidence": check_res["confidence"],
        "flags": check_res["flags"],
        "checks": check_res,
        "issues_report": issues_report,
        "grammar_notice": get_grammar_notice(issues_report),
        "model_version": model_version,
        "disclaimer": "Predicted overall band from local ML model; this is not an official IELTS score.",
    }


def _feedback_via_backend_or_local(task: int, prompt: str, essay: str, score_data: dict[str, Any], use_api: bool) -> dict[str, Any]:
    if use_api:
        resp = requests.post(
            f"{API_BASE_URL}/feedback?async_mode=true",
            json={"task": int(task), "prompt": prompt, "essay": essay},
            headers=_api_headers(),
            timeout=60,
        )
        if resp.status_code != 200:
            detail = resp.json().get("detail", resp.text)
            raise ValueError(detail)
        data = resp.json()
        if data.get("status") == "pending" and data.get("job_id"):
            job_id = data["job_id"]
            deadline = time.time() + 180.0
            while time.time() < deadline:
                poll = requests.get(
                    f"{API_BASE_URL}/feedback/{job_id}",
                    headers=_api_headers(),
                    timeout=15,
                )
                if poll.status_code == 200:
                    pdata = poll.json()
                    if pdata.get("status") == "completed":
                        return pdata
                    if pdata.get("status") == "failed":
                        raise RuntimeError(pdata.get("error") or "Feedback job failed.")
                time.sleep(0.35)
            raise TimeoutError("Timed out polling feedback job.")
        return data

    model, checker = _get_local_resources()
    model_version = str(model.get("model_version", "unknown"))
    overall = float(score_data["overall"])
    check_res = score_data.get("checks") or check_essay(essay, prompt, task, overall, checker=checker)
    input_hash = score_data["input_hash"]

    want_next_steps = show_next_steps()
    cached = get_cached_feedback(input_hash, model_version)
    if cached is not None and (not want_next_steps or "next_steps" in cached):
        clean_cached = dict(cached)
        if not want_next_steps:
            clean_cached.pop("next_steps", None)
        return {
            "cached": True,
            "input_hash": input_hash,
            "overall": overall,
            "model_version": model_version,
            "feedback": clean_cached,
        }

    fb = generate_feedback(
        essay=essay,
        prompt=prompt,
        task=task,
        overall_band=overall,
        checks=check_res,
        issues_report=score_data.get("issues_report"),
    )
    save_feedback_record(
        input_hash=input_hash,
        task=task,
        prompt=prompt,
        essay=essay,
        overall=overall,
        confidence=check_res["confidence"],
        checks=check_res,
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


def _load_history(use_api: bool) -> list[dict[str, Any]]:
    if use_api:
        resp = requests.get(
            f"{API_BASE_URL}/history",
            params={"limit": 100},
            headers=_api_headers(),
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json().get("items", [])
    init_db()
    return db_get_history(limit=100)


def get_grammar_notice(score_or_issues: dict[str, Any] | None) -> str | None:
    """Return the exact UI notice when grammar checking is unavailable and language issues are enabled."""
    if not show_language_issues():
        return None
    if not score_or_issues:
        return None
    issues_rep = score_or_issues.get("issues_report") if "issues_report" in score_or_issues else score_or_issues
    if not issues_rep or issues_rep.get("grammar_available", True):
        return None
    return str(score_or_issues.get("grammar_notice") or issues_rep.get("grammar_notice") or GRAMMAR_UNAVAILABLE_NOTICE)


def format_bucket_stats_caption(bucket_name: str, b_acc: dict[str, Any], interval_w: float) -> str:
    """Format the bucket accuracy caption displayed in the UI directly from conformal_calibration.json fields."""
    return (
        f"**Bucket `{bucket_name}` accuracy (disjoint OOF, n={b_acc.get('n')}):** "
        f"**{b_acc.get('within_0_5_rate', 0.0)*100:.1f}%** within ±0.5 band | "
        f"MAE **{b_acc.get('mae', 0.0):.3f}** | Mean width **{b_acc.get('mean_width', interval_w):.2f}** bands | "
        f"Empirical 80% coverage **{b_acc.get('empirical_coverage', 0.0)*100:.1f}%**"
    )


def _render_feedback_section(fb_payload: dict[str, Any]) -> None:
    fb = fb_payload.get("feedback", {})
    st.info(
        fb.get(
            "disclaimer",
            "Criterion scores are estimates calibrated to the local overall band; criterion bands are unvalidated and this is not an official IELTS score.",
        )
    )
    src = fb.get("source", "local")
    cached_tag = " (cached)" if fb_payload.get("cached") else ""
    st.caption(f"Feedback source: `{src}`{cached_tag}")

    criteria = fb.get("criteria", {})
    cols = st.columns(2)
    keys = [
        "task_criterion",
        "coherence_and_cohesion",
        "lexical_resource",
        "grammatical_range_and_accuracy",
    ]
    for i, key in enumerate(keys):
        item = criteria.get(key, {})
        with cols[i % 2]:
            with st.container(border=True):
                band_val = item.get("band")
                if band_val is not None:
                    st.subheader(f"{item.get('label', key)}: {band_val}")
                else:
                    st.subheader(f"{item.get('label', key)}")
                if item.get("quoted_strength"):
                    st.markdown(f"**Strength (verified quote):** \"{item['quoted_strength']}\"")
                if item.get("quoted_gap"):
                    st.markdown(f"**Gap (verified quote):** \"{item['quoted_gap']}\"")
                st.markdown(f"**Fix:** {item.get('fix', '')}")

    if show_next_steps() and fb.get("next_steps"):
        st.subheader("Top 3 Next Steps")
        for idx, step in enumerate(fb.get("next_steps", []), start=1):
            st.markdown(f"{idx}. {step}")


def render_score_section(score_data: dict[str, Any], essay: str, word_count: int) -> None:
    """Render score metrics, optional quality notices, disclaimer, and optional language issues."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Predicted Overall Band", f"{score_data['overall']:.1f}")
    checks = score_data.get("checks", {})
    b_acc = score_data.get("bucket_accuracy") or checks.get("bucket_accuracy") or {}
    w05_pct = b_acc.get("within_0_5_rate")
    w05_label = f"{w05_pct*100:.0f}% (±0.5)" if w05_pct is not None else score_data["confidence"]
    c2.metric("Bucket Accuracy", w05_label)
    c3.metric("80% Likely Range", score_data.get("likely_range_str") or checks.get("likely_range_str") or "-")
    c4.metric("Word Count", f"{checks.get('word_count', word_count)} / {checks.get('min_words', '-')}")
    c5.metric("Prompt Similarity", f"{checks.get('prompt_similarity', 0.0):.3f}")

    if show_quality_notices():
        interval_w = float(checks.get("interval_width", 0.0) or 0.0)
        bucket_name = str(score_data.get("bucket") or checks.get("bucket") or "")
        is_tail_bucket = ("low_" in bucket_name) or ("high_" in bucket_name)
        if b_acc and b_acc.get("n"):
            bucket_msg = format_bucket_stats_caption(bucket_name, b_acc, interval_w)
            if interval_w >= 2.0 or b_acc.get("spans_2plus_bands") or is_tail_bucket:
                st.warning(
                    f"Tail/wide-band notice (interval {interval_w:.1f} bands): extreme essays (<=5.0 or >=8.5) have higher error and lower true-band coverage. "
                    + bucket_msg
                )
            else:
                st.info(bucket_msg)

        flags = score_data.get("flags", [])
        if flags:
            st.warning("Quality & Validity Flags: " + " | ".join(flags))
        else:
            st.success("No length, off-topic, or punctuation flags triggered.")

        if checks.get("under_min_words"):
            cap_note = ""
            if checks.get("under_min_cap_applied") and checks.get("raw_ml_band") is not None:
                raw_half = round(float(checks["raw_ml_band"]) * 2.0) / 2.0
                cap_note = f" (Capped from unguarded ML band {raw_half:.1f} to {score_data['overall']:.1f}.)"
            st.warning((checks.get("under_min_note") or UNDER_MIN_WARNING_NOTE) + cap_note)

        if checks.get("task1_language_only"):
            st.info(
                "Task 1 visual prompt detected (no chart/image attached): band reflects language and coherence cues only."
            )

    st.caption(score_data.get("disclaimer", ""))

    issues_rep = score_data.get("issues_report")
    if show_language_issues() and issues_rep:
        st.divider()
        st.subheader("Detected Language Issues (en-GB)")
        rates = issues_rep.get("rates_per_100_words", {})
        ic1, ic2, ic3, ic4, ic5 = st.columns(5)
        ic1.metric("Issues / 100w", f"{issues_rep.get('issues_per_100_words', 0.0):.2f}")
        ic2.metric("Grammar / 100w", f"{rates.get('grammar', 0.0):.2f}" if issues_rep.get("grammar_available") else "N/A")
        ic3.metric("Spelling / 100w", f"{rates.get('spelling', 0.0):.2f}")
        ic4.metric("Punctuation / 100w", f"{rates.get('punctuation', 0.0):.2f}")
        ic5.metric("Style / 100w", f"{rates.get('style', 0.0):.2f}")
        grammar_msg = get_grammar_notice(score_data)
        if grammar_msg:
            st.warning(grammar_msg)
        issues_list = issues_rep.get("issues", [])
        st.markdown(render_highlighted_essay_html(essay, issues_list), unsafe_allow_html=True)
        if issues_list:
            tbl = [
                {
                    "Sentence": int(it["sentence_index"]) + 1,
                    "Offsets": f"{it['char_start']}-{it['char_end']}",
                    "Error": it["error_text"],
                    "Category": it["category"],
                    "Suggested Fix": it.get("suggested_fix") or "-",
                    "Rule / Note": it.get("message") or it.get("rule_id", ""),
                }
                for it in issues_list
            ]
            st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)
        else:
            st.success("No grammar, spelling, punctuation, or style issues flagged by the detector.")


def main() -> None:
    st.title("IELTS Writing Grader & Feedback (v3)")
    st.caption(
        "Local LM + multi-encoder ML band predictor with criterion feedback. "
        "Note: Criterion bands are unvalidated estimates and this is not an official IELTS score."
    )

    api_up = _api_available()
    with st.sidebar:
        page = st.radio("Navigation", ["Score & Feedback", "History"])
        st.divider()
        st.markdown(
            f"**Backend mode:** {'FastAPI (`' + API_BASE_URL + '`)' if api_up else 'Direct local mode (SQLite + local model)'}"
        )

    if page == "Score & Feedback":
        task = st.radio(
            "Select IELTS Task",
            [2, 1],
            format_func=lambda x: f"Task {x} ({'min 150 words' if x == 1 else 'min 250 words'})",
            horizontal=True,
        )
        prompt = st.text_area(
            "Writing Prompt",
            height=110,
            placeholder="Paste the exact IELTS Writing Task 1 or Task 2 prompt here...",
        )
        essay = st.text_area(
            "Your Essay",
            height=260,
            placeholder="Paste your essay response here (minimum 40 words)...",
        )

        word_count = len(WORD_RE.findall(essay or ""))
        st.caption(f"Current word count: **{word_count}** words")

        if st.button("Grade Essay", type="primary"):
            if not (prompt or "").strip():
                st.error("Please enter the writing prompt before scoring.")
                return
            if not (essay or "").strip():
                st.error("Please enter your essay before scoring.")
                return
            if word_count < 40:
                st.warning(INVALID_ESSAY_MESSAGE)
                return

            try:
                score_data = _score_via_backend_or_local(task, prompt, essay, use_api=api_up)
            except Exception as exc:
                if str(exc) == INVALID_ESSAY_MESSAGE:
                    st.warning(INVALID_ESSAY_MESSAGE)
                else:
                    st.error(f"Scoring error: {exc}")
                return

            render_score_section(score_data, essay, word_count)

            st.divider()

            with st.spinner("Generating criterion-level feedback..."):
                try:
                    fb_payload = _feedback_via_backend_or_local(
                        task, prompt, essay, score_data, use_api=api_up
                    )
                    _render_feedback_section(fb_payload)
                except Exception as exc:
                    st.error(f"Feedback error: {exc}")

    else:
        st.header("Submission History")
        items = _load_history(use_api=api_up)
        if not items:
            st.info("No scored essays recorded yet.")
            return

        summary_rows = [
            {
                "ID": it["id"],
                "Time (UTC)": it["time"][:19].replace("T", " "),
                "Task": f"Task {it['task']}",
                "Overall": it["overall"],
                "Flags": ", ".join(it.get("flags") or []) or "None",
                "Model": it["model_version"],
            }
            for it in items
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        for it in items[:20]:
            label = f"#{it['id']} | Task {it['task']} | Band {it['overall']:.1f} | {it['time'][:19]}"
            with st.expander(label):
                st.markdown(f"**Prompt:** {it['prompt']}")
                st.markdown(f"**Essay:** {it['essay']}")
                if it.get("flags"):
                    st.warning("Flags: " + ", ".join(it["flags"]))
                if it.get("feedback"):
                    _render_feedback_section({"feedback": it["feedback"], "cached": True})


if __name__ == "__main__":
    main()
