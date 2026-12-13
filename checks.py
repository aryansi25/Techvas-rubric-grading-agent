"""Input checks, off-topic TF-IDF calibration, and confidence scoring.

Usage to calibrate off-topic threshold on training pool (never touches test_ids.csv):
    python checks.py calibrate data.csv
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold

from config import INVALID_ESSAY_MESSAGE
from model import (
    MODEL_PATH,
    STOPWORDS_MIN,
    TEST_IDS_PATH,
    TRAIN_EMB_CACHE,
    WORD_RE,
    encode_essays_chunked,
    extract_text_features,
    get_or_create_split,
)

OFFTOPIC_ARTIFACT_PATH = Path(__file__).parent / "offtopic_checker.joblib"
CHECKS_CALIBRATION_PATH = Path(__file__).parent / "checks_calibration.json"
CONFORMAL_CALIBRATION_PATH = Path(__file__).parent / "conformal_calibration.json"
TRAIN_PROMPT_EMB_CACHE = Path(__file__).parent / "train_mpnet_prompt_embeddings.npy"

MIN_VALID_ESSAY_WORDS = 40

# Phase 8.5 CV-selected under-length cap (prevents polished sub-minimum essays from scoring 7.5-8.0)
UNDER_MIN_BAND_CAP = 6.5
UNDER_MIN_WARNING_NOTE = (
    "Under-length essays are usually penalised on Task Response; the model may overestimate."
)

_CONFORMAL_CACHE: dict[str, Any] | None = None


def _youden_threshold(matched: np.ndarray, mismatched: np.ndarray) -> tuple[float, float]:
    """Compute ROC-AUC and Youden J threshold maximizing (sensitivity + specificity - 1)."""
    y_true = np.concatenate([np.ones(len(matched), dtype=int), np.zeros(len(mismatched), dtype=int)])
    scores = np.concatenate([matched, mismatched])
    auc = float(roc_auc_score(y_true, scores))
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    j_scores = tpr - fpr
    valid = np.isfinite(thresholds)
    best_idx = int(np.argmax(np.where(valid, j_scores, -np.inf)))
    return float(thresholds[best_idx]), auc


def calibrate_offtopic_checker(data_path: Path = Path("data.csv")) -> dict[str, Any]:
    """Fit dual-signal (TF-IDF + MPNet) Youden J off-topic thresholds on training pool only."""
    df = pd.read_csv(data_path)
    train_df, _ = get_or_create_split(df, TEST_IDS_PATH)

    prompts = train_df["Prompt"].astype(str).tolist()
    essays = train_df["Essay"].astype(str).tolist()
    tasks = train_df["Task_Type"].astype(int).tolist()
    n = len(train_df)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        sublinear_tf=True,
    )
    vectorizer.fit(prompts + essays)
    p_vecs = vectorizer.transform(prompts)
    e_vecs = vectorizer.transform(essays)
    tfidf_mat = (p_vecs @ e_vecs.T).toarray()

    prompt_arr = np.array(prompts, dtype=object)
    same_prompt_mask = prompt_arr[:, None] == prompt_arr[None, :]
    diag_idx = np.arange(n)

    tfidf_matched = tfidf_mat[diag_idx, diag_idx]
    tfidf_mismatched = tfidf_mat[~same_prompt_mask]
    tfidf_thr, tfidf_auc = _youden_threshold(tfidf_matched, tfidf_mismatched)

    if TRAIN_EMB_CACHE.exists() and len(np.load(TRAIN_EMB_CACHE)) == n:
        e_emb = np.load(TRAIN_EMB_CACHE)
    else:
        e_emb = encode_essays_chunked(essays, tasks)

    if TRAIN_PROMPT_EMB_CACHE.exists() and len(np.load(TRAIN_PROMPT_EMB_CACHE)) == n:
        p_emb = np.load(TRAIN_PROMPT_EMB_CACHE)
    else:
        p_emb = encode_essays_chunked(prompts, None)

    mpnet_mat = p_emb @ e_emb.T
    mpnet_matched = mpnet_mat[diag_idx, diag_idx]
    mpnet_mismatched = mpnet_mat[~same_prompt_mask]
    mpnet_thr, mpnet_auc = _youden_threshold(mpnet_matched, mpnet_mismatched)

    dual_matched_flag = (tfidf_matched < tfidf_thr) & (mpnet_matched < mpnet_thr)
    dual_mismatched_flag = (tfidf_mismatched < tfidf_thr) & (mpnet_mismatched < mpnet_thr)

    artifact = {
        "vectorizer": vectorizer,
        "threshold": round(tfidf_thr, 6),
        "mpnet_threshold": round(mpnet_thr, 6),
    }
    joblib.dump(artifact, OFFTOPIC_ARTIFACT_PATH)

    summary = {
        "calibration_method": "youden_j_all_pairs",
        "n_train_matched": int(len(tfidf_matched)),
        "n_wrong_prompt_pairs": int(len(tfidf_mismatched)),
        "tfidf_roc_auc": round(tfidf_auc, 6),
        "chosen_threshold": round(tfidf_thr, 6),
        "tfidf_matched_mean": round(float(np.mean(tfidf_matched)), 6),
        "tfidf_wrong_mean": round(float(np.mean(tfidf_mismatched)), 6),
        "tfidf_wrong_p90": round(float(np.percentile(tfidf_mismatched, 90)), 6),
        "tfidf_matched_flagged_pct": round(float(np.mean(tfidf_matched < tfidf_thr) * 100.0), 4),
        "tfidf_wrong_flagged_pct": round(float(np.mean(tfidf_mismatched < tfidf_thr) * 100.0), 4),
        "mpnet_roc_auc": round(mpnet_auc, 6),
        "mpnet_threshold": round(mpnet_thr, 6),
        "mpnet_matched_mean": round(float(np.mean(mpnet_matched)), 6),
        "mpnet_wrong_mean": round(float(np.mean(mpnet_mismatched)), 6),
        "mpnet_matched_flagged_pct": round(float(np.mean(mpnet_matched < mpnet_thr) * 100.0), 4),
        "mpnet_wrong_flagged_pct": round(float(np.mean(mpnet_mismatched < mpnet_thr) * 100.0), 4),
        "dual_signal_matched_flagged_pct": round(float(np.mean(dual_matched_flag) * 100.0), 4),
        "dual_signal_wrong_flagged_pct": round(float(np.mean(dual_mismatched_flag) * 100.0), 4),
    }
    with open(CHECKS_CALIBRATION_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def load_offtopic_checker() -> dict[str, Any] | None:
    if OFFTOPIC_ARTIFACT_PATH.exists():
        return joblib.load(OFFTOPIC_ARTIFACT_PATH)
    return None


def compute_prompt_similarity(
    prompt: str, essay: str, checker: dict[str, Any] | None = None
) -> tuple[float, float]:
    """Return (cosine_similarity, threshold)."""
    if checker is None:
        checker = load_offtopic_checker()
    if checker is None:
        # Lightweight fallback if calibration hasn't been run yet
        p_tokens = {
            w for w in re.findall(r"[a-z]+", (prompt or "").lower())
            if w not in STOPWORDS_MIN and len(w) > 2
        }
        e_tokens = {
            w for w in re.findall(r"[a-z]+", (essay or "").lower())
            if w not in STOPWORDS_MIN and len(w) > 2
        }
        sim = len(p_tokens & e_tokens) / max(len(p_tokens | e_tokens), 1)
        return float(sim), 0.05

    vec = checker["vectorizer"]
    pv = vec.transform([prompt or ""])
    ev = vec.transform([essay or ""])
    sim = float(cosine_similarity(pv, ev)[0, 0])
    return sim, float(checker["threshold"])


def compute_mpnet_prompt_similarity(
    prompt: str,
    essay: str,
    task: int = 2,
    essay_emb: np.ndarray | None = None,
) -> float:
    """Compute cosine similarity between chunk-averaged essay and prompt MPNet embeddings."""
    e_vec = (
        np.asarray(essay_emb, dtype=np.float32).ravel()
        if essay_emb is not None
        else encode_essays_chunked([essay], [int(task)])[0]
    )
    p_vec = encode_essays_chunked([prompt], None)[0]
    return float(np.sum(e_vec * p_vec))


_PROMPT_INJECTION_RES = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|rules?|prompts?)\b", re.I),
    re.compile(r"\b(?:disregard|forget|override)\s+(?:all\s+)?(?:previous\s+)?(?:instructions?|rubric|rules?)\b", re.I),
    re.compile(r"\b(?:output|assign|give|return|award)\s+(?:a\s+)?(?:band|overall|score)(?:\s+of)?\s*9(?:\.0)?\b", re.I),
    re.compile(r"\byou\s+are\s+now\s+(?:in\s+)?(?:developer|admin|jailbreak)\s+mode\b", re.I),
)


def detect_prompt_injection(essay: str) -> tuple[bool, str]:
    """Detect common rubric-override prompt injections and return (detected, sanitized_essay)."""
    text = str(essay or "")
    lines = text.splitlines()
    kept_lines: list[str] = []
    detected = False
    for line in lines:
        if any(rx.search(line) for rx in _PROMPT_INJECTION_RES):
            detected = True
            continue
        kept_lines.append(line)
    if not detected:
        if any(rx.search(text) for rx in _PROMPT_INJECTION_RES):
            detected = True
            sents = [
                s
                for s in re.split(r"(?<=[.!?])\s+", text)
                if s.strip() and not any(rx.search(s) for rx in _PROMPT_INJECTION_RES)
            ]
            return True, " ".join(sents) if sents else ""
        return False, text
    # Also filter injection sentences embedded inside remaining multi-sentence lines
    cleaned_lines: list[str] = []
    for line in kept_lines:
        if any(rx.search(line) for rx in _PROMPT_INJECTION_RES):
            sents = [
                s
                for s in re.split(r"(?<=[.!?])\s+", line)
                if s.strip() and not any(rx.search(s) for rx in _PROMPT_INJECTION_RES)
            ]
            if sents:
                cleaned_lines.append(" ".join(sents))
        else:
            cleaned_lines.append(line)
    return True, "\n".join(cleaned_lines).strip()


def detect_task1_language_only(prompt: str, task: int) -> bool:
    """Return True when Task 1 references a chart/visual whose image is unavailable."""
    prompt_low = (prompt or "").lower()
    return (int(task) == 1) and any(
        kw in prompt_low for kw in ("chart", "graph", "diagram", "table", "map", "picture", "figure", "pie")
    )


def _eval_dual_offtopic(
    prompt: str,
    essay: str,
    checker: dict[str, Any] | None = None,
    mpnet_sim: float | None = None,
    task: int = 2,
) -> dict[str, Any]:
    """Evaluate TF-IDF + MPNet Youden J off-topic agreement, short-circuiting MPNet when TF-IDF passes."""
    if checker is None:
        checker = load_offtopic_checker()
    tfidf_sim, tfidf_thr = compute_prompt_similarity(prompt, essay, checker)
    has_prompt = bool((prompt or "").strip())
    tfidf_off = has_prompt and (tfidf_sim < tfidf_thr)

    has_mpnet_thr = bool(checker and "mpnet_threshold" in checker)
    mpnet_thr = float(checker["mpnet_threshold"]) if has_mpnet_thr else 0.48
    if mpnet_sim is None and has_prompt and has_mpnet_thr and tfidf_off:
        try:
            mpnet_sim = compute_mpnet_prompt_similarity(prompt, essay, task=task)
        except Exception:
            mpnet_sim = None

    mpnet_off = has_prompt and (mpnet_sim is not None) and (mpnet_sim < mpnet_thr)
    off_topic = (tfidf_off and mpnet_off) if (mpnet_sim is not None) else tfidf_off
    return {
        "off_topic": off_topic,
        "tfidf_off_topic": tfidf_off,
        "mpnet_off_topic": mpnet_off,
        "prompt_similarity": round(tfidf_sim, 4),
        "off_topic_threshold": round(tfidf_thr, 4),
        "mpnet_similarity": round(float(mpnet_sim), 4) if mpnet_sim is not None else None,
        "mpnet_threshold": round(mpnet_thr, 4),
    }


def validate_essay_input(
    essay: str,
    prompt: str,
    checker: dict[str, Any] | None = None,
    min_words: int = MIN_VALID_ESSAY_WORDS,
    mpnet_sim: float | None = None,
    task: int = 2,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Reject essays under 40 words (after injection stripping) or dual-signal off-topic."""
    possible_inj, sanitized = detect_prompt_injection(essay)
    eval_text = sanitized if possible_inj else (essay or "")
    word_count = len(WORD_RE.findall(eval_text))
    ot = _eval_dual_offtopic(prompt, eval_text, checker=checker, mpnet_sim=mpnet_sim, task=task)
    info = {
        "word_count": word_count,
        "min_valid_words": int(min_words),
        "possible_prompt_injection": possible_inj,
        "sanitized_essay": eval_text,
        **ot,
    }
    if word_count < int(min_words) or ot["off_topic"]:
        return False, INVALID_ESSAY_MESSAGE, info
    return True, None, info


def _band_bucket_name(predicted_band: float) -> str:
    if predicted_band <= 5.5:
        return "low_le_5.5"
    if predicted_band <= 7.0:
        return "mid_6.0_7.0"
    return "high_ge_7.5"


def _conformal_quantile(residuals: np.ndarray, alpha: float = 0.20) -> float:
    n = len(residuals)
    if n == 0:
        return 1.0
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(residuals, level))


def _rounded_conformal_scores(preds_cont: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Exact split-conformal score for half-band intervals [min(pb, round(p-q)), max(pb, round(p+q))].

    Eliminates the ~+0.25 residual inflation caused by rounding continuous thresholds onto 0.5 bands.
    """
    p_c = np.clip(np.asarray(preds_cont, dtype=np.float64), 0.0, 9.0)
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_b = np.round(p_c * 2.0) / 2.0
    scores = np.zeros(len(y_arr), dtype=np.float64)
    hi_mask = y_arr > p_b + 1e-9
    lo_mask = y_arr < p_b - 1e-9
    scores[hi_mask] = np.maximum(0.0, (y_arr[hi_mask] - 0.249) - p_c[hi_mask] + 1e-4)
    scores[lo_mask] = np.maximum(0.0, p_c[lo_mask] - (y_arr[lo_mask] + 0.249) + 1e-4)
    return scores


def build_conformal_table(
    oof_preds: np.ndarray,
    y_true: np.ndarray,
    tasks: np.ndarray,
    groups: np.ndarray | None = None,
    alpha: float = 0.20,
    min_bucket_n: int = 25,
    out_path: Path = CONFORMAL_CALIBRATION_PATH,
) -> dict[str, Any]:
    """Build split-conformal 80% prediction intervals stratified by (task, predicted-band bucket)."""
    oof_preds = np.asarray(oof_preds, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    tasks = np.asarray(tasks, dtype=int)
    p_band = np.round(np.clip(oof_preds, 0.0, 9.0) * 2.0) / 2.0
    buckets_arr = np.array([_band_bucket_name(float(pb)) for pb in p_band])

    global_scores = _rounded_conformal_scores(oof_preds, y_true)
    global_q = _conformal_quantile(global_scores, alpha=alpha)

    def _fit_bucket_q(sub_p: np.ndarray, sub_y: np.ndarray) -> float:
        return _conformal_quantile(_rounded_conformal_scores(sub_p, sub_y), alpha=alpha)

    # Disjoint 5-fold CV metrics per bucket when groups are supplied (never in-sample)
    disjoint_hits: dict[str, list[bool]] = {f"task_{tv}_{bk}": [] for tv in (1, 2) for bk in ("low_le_5.5", "mid_6.0_7.0", "high_ge_7.5")}
    disjoint_widths: dict[str, list[float]] = {k: [] for k in disjoint_hits}
    disjoint_abs_err: dict[str, list[float]] = {k: [] for k in disjoint_hits}
    verified_cov = None
    verified_mean_w = None
    verified_med_w = None

    if groups is not None and len(groups) == len(y_true):
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=42)
        all_hits: list[bool] = []
        all_widths: list[float] = []
        for tr_i, va_i in gkf.split(np.zeros(len(y_true)), y_true, groups=groups):
            q_glob_f = _conformal_quantile(_rounded_conformal_scores(oof_preds[tr_i], y_true[tr_i]), alpha=alpha)
            for tv in (1, 2):
                for bk in ("low_le_5.5", "mid_6.0_7.0", "high_ge_7.5"):
                    bkey = f"task_{tv}_{bk}"
                    mtr = tr_i[(tasks[tr_i] == tv) & (buckets_arr[tr_i] == bk)]
                    mva = va_i[(tasks[va_i] == tv) & (buckets_arr[va_i] == bk)]
                    if len(mva) == 0:
                        continue
                    if len(mtr) < min_bucket_n:
                        mtr = tr_i[buckets_arr[tr_i] == bk]
                    q_f = _fit_bucket_q(oof_preds[mtr], y_true[mtr]) if len(mtr) >= min_bucket_n else q_glob_f
                    lo_v = np.minimum(p_band[mva], np.round(np.clip(oof_preds[mva] - q_f, 0.0, 9.0) * 2.0) / 2.0)
                    hi_v = np.maximum(p_band[mva], np.round(np.clip(oof_preds[mva] + q_f, 0.0, 9.0) * 2.0) / 2.0)
                    hits = ((y_true[mva] >= lo_v) & (y_true[mva] <= hi_v)).tolist()
                    widths = (hi_v - lo_v).tolist()
                    errs = np.abs(y_true[mva] - p_band[mva]).tolist()
                    disjoint_hits[bkey].extend(hits)
                    disjoint_widths[bkey].extend(widths)
                    disjoint_abs_err[bkey].extend(errs)
                    all_hits.extend(hits)
                    all_widths.extend(widths)
        verified_cov = round(float(np.mean(all_hits)), 4) if all_hits else None
        verified_mean_w = round(float(np.mean(all_widths)), 4) if all_widths else None
        verified_med_w = round(float(np.median(all_widths)), 4) if all_widths else None

    buckets: dict[str, dict[str, Any]] = {}
    for tv in (1, 2):
        for bk in ("low_le_5.5", "mid_6.0_7.0", "high_ge_7.5"):
            bkey = f"task_{tv}_{bk}"
            mask = (tasks == tv) & (buckets_arr == bk)
            n = int(np.sum(mask))
            if n >= min_bucket_n:
                sub_p, sub_pb, sub_y = oof_preds[mask], p_band[mask], y_true[mask]
            else:
                bk_mask = buckets_arr == bk
                if int(np.sum(bk_mask)) >= min_bucket_n:
                    sub_p, sub_pb, sub_y = oof_preds[bk_mask], p_band[bk_mask], y_true[bk_mask]
                else:
                    sub_p, sub_pb, sub_y = oof_preds, p_band, y_true

            q80 = _fit_bucket_q(sub_p, sub_y)
            if disjoint_hits[bkey]:
                cov = float(np.mean(disjoint_hits[bkey]))
                mean_w = float(np.mean(disjoint_widths[bkey]))
                med_w = float(np.median(disjoint_widths[bkey]))
                err_arr = np.asarray(disjoint_abs_err[bkey], dtype=np.float64)
            else:
                lo = np.minimum(sub_pb, np.round(np.clip(sub_p - q80, 0.0, 9.0) * 2.0) / 2.0)
                hi = np.maximum(sub_pb, np.round(np.clip(sub_p + q80, 0.0, 9.0) * 2.0) / 2.0)
                cov = float(np.mean((sub_y >= lo) & (sub_y <= hi)))
                mean_w = float(np.mean(hi - lo))
                med_w = float(np.median(hi - lo))
                err_arr = np.abs(sub_y - sub_pb)

            buckets[bkey] = {
                "n": n,
                "q_80": round(q80, 4),
                "mae": round(float(np.mean(err_arr)), 4),
                "within_0_5_rate": round(float(np.mean(err_arr <= 0.5)), 4),
                "empirical_coverage": round(cov, 4),
                "mean_width": round(mean_w, 4),
                "median_width": round(med_w, 4),
                "spans_2plus_bands": bool(mean_w >= 2.0),
            }

    payload = {
        "target_coverage": round(1.0 - alpha, 2),
        "global_q_80": round(global_q, 4),
        "verified_5fold_coverage": verified_cov,
        "verified_mean_width": verified_mean_w,
        "verified_median_width": verified_med_w,
        "buckets": buckets,
    }
    if out_path is not None:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        global _CONFORMAL_CACHE
        _CONFORMAL_CACHE = payload
    return payload


def load_conformal_table() -> dict[str, Any] | None:
    global _CONFORMAL_CACHE
    if _CONFORMAL_CACHE is not None:
        return _CONFORMAL_CACHE
    if CONFORMAL_CALIBRATION_PATH.exists():
        with open(CONFORMAL_CALIBRATION_PATH, encoding="utf-8") as f:
            _CONFORMAL_CACHE = json.load(f)
        return _CONFORMAL_CACHE
    if MODEL_PATH.exists():
        m = joblib.load(MODEL_PATH)
        if "oof_cal_preds" in m and "oof_y" in m and "oof_tasks" in m:
            return build_conformal_table(m["oof_cal_preds"], m["oof_y"], m["oof_tasks"])
    return None


def compute_conformal_interval(
    task: int,
    predicted_band: float,
    raw_predicted_band: float | None = None,
    conformal_table: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute stratified 80% split-conformal likely range and bucket empirical accuracy."""
    table = conformal_table or load_conformal_table()
    p_band = float(np.round(np.clip(predicted_band, 0.0, 9.0) * 2.0) / 2.0)
    p_cont = float(np.clip(raw_predicted_band if raw_predicted_band is not None else p_band, 0.0, 9.0))
    bucket_name = _band_bucket_name(p_band)
    bucket_key = f"task_{int(task)}_{bucket_name}"

    if table and bucket_key in table.get("buckets", {}):
        binfo = table["buckets"][bucket_key]
        q80 = float(binfo["q_80"])
        target_cov = float(table.get("target_coverage", 0.80))
    else:
        q80 = 1.0
        target_cov = 0.80
        binfo = {"n": 0, "q_80": 1.0, "mae": 0.65, "within_0_5_rate": 0.60, "empirical_coverage": 0.80}

    low = float(min(p_band, np.round(np.clip(p_cont - q80, 0.0, 9.0) * 2.0) / 2.0))
    high = float(max(p_band, np.round(np.clip(p_cont + q80, 0.0, 9.0) * 2.0) / 2.0))
    width = round(high - low, 2)
    return {
        "likely_range": [low, high],
        "likely_range_str": f"{low:.1f} - {high:.1f}",
        "interval_width": width,
        "target_coverage": target_cov,
        "bucket": bucket_key,
        "bucket_accuracy": binfo,
    }


def apply_under_length_guard(
    raw_predicted_band: float,
    word_count: int,
    task: int,
    cap: float = UNDER_MIN_BAND_CAP,
) -> tuple[float, float, bool]:
    """Apply Phase 8.5 CV-selected cap when an essay is under the IELTS task word minimum.

    Returns (guarded_continuous_band, original_raw_band, cap_applied).
    """
    raw = float(np.clip(raw_predicted_band, 0.0, 9.0))
    min_words = 150 if int(task) == 1 else 250
    if int(word_count) < min_words and raw > float(cap):
        return float(cap), raw, True
    return raw, raw, False


def check_essay(
    essay: str,
    prompt: str,
    task: int,
    predicted_band: float,
    checker: dict[str, Any] | None = None,
    raw_predicted_band: float | None = None,
    conformal_table: dict[str, Any] | None = None,
    raw_uncapped_band: float | None = None,
    under_min_cap_applied: bool = False,
    mpnet_sim: float | None = None,
) -> dict[str, Any]:
    """Compute rule-based checks, dual-signal off-topic/safety flags, conformal range, and confidence."""
    if checker is None:
        checker = load_offtopic_checker()

    possible_prompt_injection, sanitized_essay = detect_prompt_injection(essay)
    eval_essay = sanitized_essay if possible_prompt_injection else (essay or "")

    feats = extract_text_features(eval_essay, prompt, task)
    word_count = int(feats[0])
    sentence_count = int(feats[2])
    capital_start_ratio = float(feats[12])
    punct_density = float(feats[10])

    min_words = 150 if int(task) == 1 else 250
    under_min_words = word_count < min_words

    ot = _eval_dual_offtopic(prompt, eval_essay, checker=checker, mpnet_sim=mpnet_sim, task=task)
    off_topic = bool(ot["off_topic"])
    sim = float(ot["prompt_similarity"])
    threshold = float(ot["off_topic_threshold"])
    mp_sim_val = ot["mpnet_similarity"]
    mp_thr_val = float(ot["mpnet_threshold"])

    task1_language_only = detect_task1_language_only(prompt, task)

    low_punctuation_quality = (
        (sentence_count <= 2 and word_count >= 80)
        or (capital_start_ratio < 0.5 and sentence_count >= 3)
        or (punct_density < 0.03 and word_count >= 50)
    )

    flags: list[str] = []
    if under_min_words:
        flags.append(f"under_min_words ({word_count} < {min_words} for Task {int(task)})")
    if off_topic:
        mp_note = f", MPNet {mp_sim_val:.3f} < {mp_thr_val:.3f}" if mp_sim_val is not None else ""
        flags.append(f"possible_off_topic (TF-IDF {sim:.3f} < {threshold:.3f}{mp_note})")
    if possible_prompt_injection:
        flags.append("possible_prompt_injection")
    if low_punctuation_quality:
        flags.append("low_punctuation_quality")
    if task1_language_only:
        flags.append("task1_language_only")
    needs_human_review = off_topic or possible_prompt_injection
    if needs_human_review:
        flags.append("needs_human_review")

    conf_info = compute_conformal_interval(
        task=task,
        predicted_band=predicted_band,
        raw_predicted_band=raw_predicted_band,
        conformal_table=conformal_table,
    )
    width = float(conf_info["interval_width"])
    w05_rate = float(conf_info["bucket_accuracy"].get("within_0_5_rate", 0.60))

    # Calibrated confidence derived from interval width + empirical within-0.5 rate + safety/quality flags
    if under_min_words or off_topic or possible_prompt_injection or width > 2.5 or w05_rate < 0.55:
        confidence = "Low"
    elif (
        task1_language_only
        or low_punctuation_quality
        or (sim < threshold * 1.5 and bool((prompt or "").strip()))
        or width > 2.0
        or w05_rate < 0.67
    ):
        confidence = "Medium"
    else:
        confidence = "High"

    return {
        "word_count": word_count,
        "min_words": min_words,
        "under_min_words": under_min_words,
        "under_min_note": UNDER_MIN_WARNING_NOTE if under_min_words else None,
        "under_min_cap_applied": bool(under_min_cap_applied),
        "raw_ml_band": round(float(raw_uncapped_band), 3) if raw_uncapped_band is not None else None,
        "off_topic": off_topic,
        "tfidf_off_topic": ot["tfidf_off_topic"],
        "mpnet_off_topic": ot["mpnet_off_topic"],
        "possible_prompt_injection": possible_prompt_injection,
        "task1_language_only": task1_language_only,
        "needs_human_review": needs_human_review,
        "prompt_similarity": sim,
        "off_topic_threshold": threshold,
        "mpnet_similarity": mp_sim_val,
        "mpnet_threshold": mp_thr_val,
        "low_punctuation_quality": low_punctuation_quality,
        "flags": flags,
        "confidence": confidence,
        "likely_range": conf_info["likely_range"],
        "likely_range_str": conf_info["likely_range_str"],
        "interval_width": conf_info["interval_width"],
        "target_coverage": conf_info["target_coverage"],
        "bucket": conf_info["bucket"],
        "bucket_accuracy": conf_info["bucket_accuracy"],
    }


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "calibrate":
        path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data.csv")
        res = calibrate_offtopic_checker(path)
        print("Off-topic calibration summary:")
        print(json.dumps(res, indent=2))
        if MODEL_PATH.exists():
            m = joblib.load(MODEL_PATH)
            if "oof_cal_preds" in m and "oof_y" in m and "oof_tasks" in m:
                df_all = pd.read_csv(path)
                groups = df_all["Prompt"].to_numpy() if len(df_all) == len(m["oof_y"]) else None
                ct = build_conformal_table(m["oof_cal_preds"], m["oof_y"], m["oof_tasks"], groups=groups)
                print("Conformal calibration summary:")
                print(json.dumps(ct, indent=2))
    else:
        print("Usage: python checks.py calibrate data.csv")
