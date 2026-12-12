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

from model import TEST_IDS_PATH, WORD_RE, extract_text_features, get_or_create_split

OFFTOPIC_ARTIFACT_PATH = Path(__file__).parent / "offtopic_checker.joblib"
CHECKS_CALIBRATION_PATH = Path(__file__).parent / "checks_calibration.json"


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


def check_essay(
    essay: str,
    prompt: str,
    task: int,
    predicted_band: float,
    checker: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute rule-based checks, flags, and confidence label."""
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

    if under_min_words or off_topic or predicted_band <= 5.0 or predicted_band >= 8.0:
        confidence = "Low"
    elif low_punctuation_quality or (sim < threshold * 1.5 and bool((prompt or "").strip())):
        confidence = "Medium"
    else:
        confidence = "High"

    return {
        "word_count": word_count,
        "min_words": min_words,
        "under_min_words": under_min_words,
        "off_topic": off_topic,
        "prompt_similarity": round(sim, 4),
        "off_topic_threshold": round(threshold, 4),
        "low_punctuation_quality": low_punctuation_quality,
        "flags": flags,
        "confidence": confidence,
    }


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "calibrate":
        path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data.csv")
        res = calibrate_offtopic_checker(path)
        print("Off-topic calibration summary:")
        print(json.dumps(res, indent=2))
    else:
        print("Usage: python checks.py calibrate data.csv")
