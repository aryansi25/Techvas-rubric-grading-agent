"""Streamlit frontend for IELTS Writing Grader & Feedback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

from checks import check_essay, load_offtopic_checker
from db import (
    compute_cache_key,
    get_cached_feedback,
    get_history as db_get_history,
    init_db,
    save_feedback_record,
    save_score_record,
)
from feedback import generate_feedback
from model import MODEL_PATH, WORD_RE, load as load_model, score as score_essay

_DOTENV_PATH = Path(__file__).parent / ".env"
if _DOTENV_PATH.exists():
    load_dotenv(dotenv_path=_DOTENV_PATH, override=False)
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="IELTS Writing Grader",
    page_icon="✍️",
    layout="wide",
)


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
            timeout=15,
        )
        if resp.status_code != 200:
            detail = resp.json().get("detail", resp.text)
            raise ValueError(detail)
        return resp.json()

    model, checker = _get_local_resources()
    if model is None:
        raise RuntimeError("Model artifact not found. Run `python model.py data.csv` first.")
    model_version = str(model.get("model_version", "unknown"))
    overall = float(score_essay(model, essay, prompt, task))
    check_res = check_essay(essay, prompt, task, overall, checker=checker)
    input_hash = compute_cache_key(essay, prompt, task, model_version)
    rec_id = save_score_record(
        input_hash=input_hash,
        task=task,
        prompt=prompt,
        essay=essay,
        overall=overall,
        flags=check_res["flags"],
        model_version=model_version,
    )
    return {
        "id": rec_id,
        "input_hash": input_hash,
        "task": int(task),
        "overall": overall,
        "confidence": check_res["confidence"],
        "flags": check_res["flags"],
        "checks": check_res,
        "model_version": model_version,
        "disclaimer": "Predicted overall band from local ML model; this is not an official IELTS score.",
    }


def _feedback_via_backend_or_local(task: int, prompt: str, essay: str, score_data: dict[str, Any], use_api: bool) -> dict[str, Any]:
    if use_api:
        resp = requests.post(
            f"{API_BASE_URL}/feedback",
            json={"task": int(task), "prompt": prompt, "essay": essay},
            timeout=250,
        )
        if resp.status_code != 200:
            detail = resp.json().get("detail", resp.text)
            raise ValueError(detail)
        return resp.json()

    model, checker = _get_local_resources()
    model_version = str(model.get("model_version", "unknown"))
    overall = float(score_data["overall"])
    check_res = score_data.get("checks") or check_essay(essay, prompt, task, overall, checker=checker)
    input_hash = score_data["input_hash"]

    cached = get_cached_feedback(input_hash, model_version)
    if cached is not None:
        return {
            "cached": True,
            "input_hash": input_hash,
            "overall": overall,
            "model_version": model_version,
            "feedback": cached,
        }

    fb = generate_feedback(essay=essay, prompt=prompt, task=task, overall_band=overall, checks=check_res)
    save_feedback_record(
        input_hash=input_hash,
        task=task,
        prompt=prompt,
        essay=essay,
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


def _load_history(use_api: bool) -> list[dict[str, Any]]:
    if use_api:
        resp = requests.get(f"{API_BASE_URL}/history", params={"limit": 100}, timeout=10)
        if resp.status_code == 200:
            return resp.json().get("items", [])
    init_db()
    return db_get_history(limit=100)


def _render_feedback_section(fb_payload: dict[str, Any]) -> None:
    fb = fb_payload.get("feedback", {})
    st.info(
        fb.get(
            "disclaimer",
            "Criterion scores are estimates calibrated to the local overall band; this is not an official IELTS score.",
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

    st.subheader("Top 3 Next Steps")
    for idx, step in enumerate(fb.get("next_steps", []), start=1):
        st.markdown(f"{idx}. {step}")


def main() -> None:
    st.title("IELTS Writing Grader & Feedback")
    st.caption(
        "Local vector + ML band predictor with criterion feedback. "
        "Note: Criterion scores are estimates and this is not an official IELTS score."
    )

    api_up = _api_available()
    with st.sidebar:
        page = st.radio("Navigation", ["Score & Feedback", "History"])
        st.divider()
        st.markdown(
            f"**Backend mode:** {'FastAPI (`' + API_BASE_URL + '`)' if api_up else 'Direct local mode (SQLite + local model)'}"
        )

    if page == "Score & Feedback":
        task = st.radio("Select IELTS Task", [2, 1], format_func=lambda x: f"Task {x} ({'min 150 words' if x == 1 else 'min 250 words'})", horizontal=True)
        prompt = st.text_area(
            "Writing Prompt",
            height=110,
            placeholder="Paste the exact IELTS Writing Task 1 or Task 2 prompt here...",
        )
        essay = st.text_area(
            "Your Essay",
            height=260,
            placeholder="Paste your essay response here (minimum 30 words)...",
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
            if word_count < 30:
                st.error(
                    f"Essay must be at least 30 words to score reliably (currently {word_count} words)."
                )
                return

            try:
                score_data = _score_via_backend_or_local(task, prompt, essay, use_api=api_up)
            except Exception as exc:
                st.error(f"Scoring error: {exc}")
                return

            # Display local score immediately
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Predicted Overall Band", f"{score_data['overall']:.1f}")
            c2.metric("Confidence", score_data["confidence"])
            checks = score_data.get("checks", {})
            c3.metric("Word Count", f"{checks.get('word_count', word_count)} / {checks.get('min_words', '-')}")
            c4.metric("Prompt Similarity", f"{checks.get('prompt_similarity', 0.0):.3f}")

            flags = score_data.get("flags", [])
            if flags:
                st.warning("Quality & Validity Flags: " + " | ".join(flags))
            else:
                st.success("No length, off-topic, or punctuation flags triggered.")

            st.caption(score_data.get("disclaimer", ""))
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
