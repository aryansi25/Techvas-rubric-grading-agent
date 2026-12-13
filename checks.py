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
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold

from config import INVALID_ESSAY_MESSAGE
from model import MODEL_PATH, TEST_IDS_PATH, WORD_RE, extract_text_features, get_or_create_split

OFFTOPIC_ARTIFACT_PATH = Path(__file__).parent / "offtopic_checker.joblib"
CHECKS_CALIBRATION_PATH = Path(__file__).parent / "checks_calibration.json"
CONFORMAL_CALIBRATION_PATH = Path(__file__).parent / "conformal_calibration.json"

MIN_VALID_ESSAY_WORDS = 40

# Phase 8.5 CV-selected under-length cap (prevents polished sub-minimum essays from scoring 7.5-8.0)
UNDER_MIN_BAND_CAP = 6.5
UNDER_MIN_WARNING_NOTE = (
    "Under-length essays are usually penalised on Task Response; the model may overestimate."
)

_CONFORMAL_CACHE: dict[str, Any] | None = None


def calibrate_offtopic_checker(data_path: Path = Path("data.csv")) -> dict[str, Any]:
    """Fit TF-IDF prompt-essay similarity checker and calibrate threshold on training rows only."""
    df = pd.read_csv(data_path)
    train_df, _ = get_or_create_split(df, TEST_IDS_PATH)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        sublinear_tf=True,
    )
    corpus = train_df["Prompt"].astype(str).tolist() + train_df["Essay"].astype(str).tolist()
    vectorizer.fit(corpus)

    p_vecs = vectorizer.transform(train_df["Prompt"].astype(str).tolist())
    e_vecs = vectorizer.transform(train_df["Essay"].astype(str).tolist())
    matched_sims = np.asarray(p_vecs.multiply(e_vecs).sum(axis=1)).ravel()

    # Sample 20 training essays paired with strictly different prompts
    rng = np.random.default_rng(42)
    prompts = train_df["Prompt"].astype(str).tolist()
    essays = train_df["Essay"].astype(str).tolist()
    n = len(train_df)
    candidate_indices = rng.permutation(n)

    mismatched_sims: list[float] = []
    for idx in candidate_indices:
        if len(mismatched_sims) >= 20:
            break
        wrong_choices = [j for j in range(n) if prompts[j] != prompts[idx]]
        if not wrong_choices:
            continue
        wrong_idx = int(rng.choice(wrong_choices))
        pv = vectorizer.transform([prompts[wrong_idx]])
        ev = vectorizer.transform([essays[idx]])
        sim = float(cosine_similarity(pv, ev)[0, 0])
        mismatched_sims.append(sim)

    wrong_arr = np.array(mismatched_sims, dtype=np.float64)
    wrong_p90 = float(np.percentile(wrong_arr, 90))
    wrong_p95 = float(np.percentile(wrong_arr, 95))
    wrong_max = float(np.max(wrong_arr))
    matched_p05 = float(np.percentile(matched_sims, 5))
    matched_p10 = float(np.percentile(matched_sims, 10))
    matched_median = float(np.median(matched_sims))

    # Threshold set slightly above 90th percentile of mismatched pairs (or midpoint with matched p10)
    threshold = float(round(max(wrong_p90, min(wrong_p95, (wrong_p90 + matched_p10) / 2.0)), 4))
    # Ensure a sensible floor if sparse
    threshold = max(threshold, 0.03)

    artifact = {
        "vectorizer": vectorizer,
        "threshold": threshold,
    }
    joblib.dump(artifact, OFFTOPIC_ARTIFACT_PATH)

    summary = {
        "n_train_matched": int(len(matched_sims)),
        "n_wrong_prompt_pairs": int(len(wrong_arr)),
        "wrong_prompt_mean": float(np.mean(wrong_arr)),
        "wrong_prompt_p90": wrong_p90,
        "wrong_prompt_p95": wrong_p95,
        "wrong_prompt_max": wrong_max,
        "matched_mean": float(np.mean(matched_sims)),
        "matched_median": matched_median,
        "matched_p05": matched_p05,
        "matched_p10": matched_p10,
        "chosen_threshold": threshold,
        "wrong_pairs_flagged_pct": float(np.mean(wrong_arr < threshold) * 100.0),
        "matched_pairs_flagged_pct": float(np.mean(matched_sims < threshold) * 100.0),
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
        p_tokens = set(re.findall(r"[a-z]+", (prompt or "").lower()))
        e_tokens = set(re.findall(r"[a-z]+", (essay or "").lower()))
        sim = len(p_tokens & e_tokens) / max(len(p_tokens | e_tokens), 1)
        return float(sim), 0.05

    vec = checker["vectorizer"]
    pv = vec.transform([prompt or ""])
    ev = vec.transform([essay or ""])
    sim = float(cosine_similarity(pv, ev)[0, 0])
    return sim, float(checker["threshold"])


def validate_essay_input(
    essay: str,
    prompt: str,
    checker: dict[str, Any] | None = None,
    min_words: int = MIN_VALID_ESSAY_WORDS,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Reject essays under 40 words or flagged off-topic before scoring or calling Ollama."""
    word_count = len(WORD_RE.findall(essay or ""))
    sim, threshold = compute_prompt_similarity(prompt, essay, checker)
    off_topic = bool((prompt or "").strip()) and (sim < threshold)
    info = {
        "word_count": word_count,
        "min_valid_words": int(min_words),
        "off_topic": off_topic,
        "prompt_similarity": round(sim, 4),
        "off_topic_threshold": round(threshold, 4),
    }
    if word_count < int(min_words) or off_topic:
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
) -> dict[str, Any]:
    """Compute rule-based checks, flags, split-conformal likely range, and calibrated confidence."""
    feats = extract_text_features(essay, prompt, task)
    word_count = int(feats[0])
    sentence_count = int(feats[2])
    capital_start_ratio = float(feats[12])
    punct_density = float(feats[10])

    min_words = 150 if int(task) == 1 else 250
    under_min_words = word_count < min_words

    sim, threshold = compute_prompt_similarity(prompt, essay, checker)
    off_topic = bool((prompt or "").strip()) and (sim < threshold)

    low_punctuation_quality = (
        (sentence_count <= 2 and word_count >= 80)
        or (capital_start_ratio < 0.5 and sentence_count >= 3)
        or (punct_density < 0.03 and word_count >= 50)
    )

    flags: list[str] = []
    if under_min_words:
        flags.append(f"under_min_words ({word_count} < {min_words} for Task {int(task)})")
    if off_topic:
        flags.append(f"possible_off_topic (prompt similarity {sim:.3f} < {threshold:.3f})")
    if low_punctuation_quality:
        flags.append("low_punctuation_quality")

    conf_info = compute_conformal_interval(
        task=task,
        predicted_band=predicted_band,
        raw_predicted_band=raw_predicted_band,
        conformal_table=conformal_table,
    )
    width = float(conf_info["interval_width"])
    w05_rate = float(conf_info["bucket_accuracy"].get("within_0_5_rate", 0.60))

    # Calibrated confidence derived from interval width + empirical within-0.5 rate + quality flags
    if under_min_words or off_topic or width > 2.5 or w05_rate < 0.55:
        confidence = "Low"
    elif low_punctuation_quality or (sim < threshold * 1.5 and bool((prompt or "").strip())) or width > 2.0 or w05_rate < 0.67:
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
        "prompt_similarity": round(sim, 4),
        "off_topic_threshold": round(threshold, 4),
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
