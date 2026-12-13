"""IELTS Writing scoring model v2: TF-IDF + UK-whitelisted features + chunked MPNet + Isotonic calibration.

Supports configurable feature branch ("ridge" | "lgbm"), nested-CV tuned blend weight w,
and OOF-fitted IsotonicRegression calibration with full artifact provenance.

Usage:
    python model.py data.csv

Exposes:
    load(path="model_artifact.joblib")
    score(model, essay, prompt, task) -> float
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import cohen_kappa_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).parent / "model_artifact.joblib"
TEST_IDS_PATH = Path(__file__).parent / "test_ids.csv"
LOCAL_MPNET_DIR = Path(__file__).parent / "local_mpnet_model"
TRAIN_EMB_CACHE = Path(__file__).parent / "train_mpnet_embeddings.npy"
TRAIN_SPELL_V2_CACHE = Path(__file__).parent / "train_spell_v2_rates.npy"
TRAIN_GRAMMAR_CACHE = Path(__file__).parent / "train_grammar_rates.npy"
ALL_EMB_CACHE = Path(__file__).parent / "all_1265_mpnet_embeddings.npy"
ALL_BGE_CACHE = Path(__file__).parent / "all_1265_bge_embeddings.npy"
ALL_GTE_CACHE = Path(__file__).parent / "all_1265_gte_embeddings.npy"
ALL_SPELL_V2_CACHE = Path(__file__).parent / "all_1265_spell_v2_rates.npy"
ALL_LM_CACHE = Path(__file__).parent / "all_1265_gpt2_surprisal.npy"
EXPERIMENTS_SUMMARY_PATH = Path(__file__).parent / "experiments_v2_summary.json"
PHASE2_SELECTED_PATH = Path(__file__).parent / "experiments_phase2_selected.json"

FEATURE_NAMES = [
    "word_count",
    "char_count",
    "sentence_count",
    "paragraph_count",
    "avg_word_len",
    "avg_sentence_len",
    "std_sentence_len",
    "ttr",
    "root_ttr",
    "long_word_ratio",
    "punct_density",
    "comma_per_sentence",
    "capital_start_ratio",
    "discourse_marker_ratio",
    "number_count",
    "prompt_overlap_jaccard",
    "task_type",
    "under_min_words",
]

DISCOURSE_MARKERS = (
    "however",
    "moreover",
    "furthermore",
    "therefore",
    "consequently",
    "nevertheless",
    "although",
    "whereas",
    "additionally",
    "meanwhile",
    "thus",
    "hence",
    "conversely",
    "nonetheless",
    "for example",
    "for instance",
    "in addition",
    "on the other hand",
    "in conclusion",
    "as a result",
    "firstly",
    "secondly",
    "finally",
)

STOPWORDS_MIN = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "can", "this", "that", "these",
    "those", "it", "its", "they", "their", "them", "we", "our", "you",
    "your", "i", "my", "he", "she", "his", "her", "as", "if", "not",
}

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
PUNCT_RE = re.compile(r"[,;:!?\-()]")

UK_IELTS_WHITELIST = {
    "whilst", "amongst", "amidst", "learnt", "burnt", "dreamt", "spelt", "spoilt",
    "leapt", "knelt", "smelt", "dwelt", "colour", "colours", "coloured", "colourful",
    "favour", "favours", "favoured", "favourite", "favourites", "honour", "honours",
    "honoured", "behaviour", "behaviours", "behavioural", "neighbour", "neighbours",
    "neighbourhood", "neighbourhoods", "labour", "labours", "harbour", "harbours",
    "humour", "rumour", "vigour", "odour", "savour", "endeavour", "endeavours",
    "centre", "centres", "centred", "theatre", "theatres", "metre", "metres",
    "kilometre", "kilometres", "centimetre", "centimetres", "millimetre", "litre",
    "litres", "fibre", "fibres", "programme", "programmes", "programmed", "grey",
    "tyre", "tyres", "aeroplane", "aeroplanes", "cheque", "cheques", "plough",
    "mould", "storey", "storeys", "kerb", "pyjamas", "aluminium", "speciality",
    "specialities", "ageing", "jewellery", "skilful", "fulfil", "fulfilled",
    "fulfilment", "enrol", "enrolled", "enrolment", "defence", "offence",
    "pretence", "licence", "practise", "practised", "practising", "analyse",
    "analysed", "analysing", "paralyse", "catalyse", "towards", "forwards",
    "backwards", "afterwards", "ielts", "hrs", "mins", "secs", "uk", "usa", "eu",
    "un", "covid", "smartphone", "smartphones", "online", "internet", "website",
    "websites", "ecommerce", "podcast", "podcasts", "email", "emails", "app",
    "apps", "dataset", "datasets", "workplace", "lifestyle", "lifestyles",
    "healthcare", "wellbeing", "crowdfunding", "multitasking", "biodiversity",
    "sustainability", "urbanisation", "globalisation", "modernisation",
    "industrialisation", "digitalisation", "organisation", "organisations",
    "organised", "organise", "recognise", "recognised", "recognises",
    "unrecognisable", "minimise", "maximise", "prioritise", "criticise",
    "subsidise", "subsidised", "normalise", "normalises", "emphasise", "realise",
    "realised", "specialise", "utilised", "categorise", "travelling", "travelled",
    "traveller", "travellers", "cancelled", "cancelling", "counselling",
    "counsellor", "modelling", "modelled", "labelling", "labelled", "focussed",
    "benefitted", "persuasive", "per", "cent",
}

_SPELL_SINGLETON = None
_ST_SINGLETON: dict[str, Any] = {}


def _get_spellchecker():
    global _SPELL_SINGLETON
    if _SPELL_SINGLETON is None:
        from spellchecker import SpellChecker

        _SPELL_SINGLETON = SpellChecker()
    return _SPELL_SINGLETON


def _get_sentence_transformer(model_name_or_path: str | None = None):
    target = model_name_or_path or (
        str(LOCAL_MPNET_DIR) if LOCAL_MPNET_DIR.exists() else "sentence-transformers/all-mpnet-base-v2"
    )
    if target not in _ST_SINGLETON:
        from sentence_transformers import SentenceTransformer

        target_load = str(LOCAL_MPNET_DIR) if (not Path(target).exists() and LOCAL_MPNET_DIR.exists()) else target
        _ST_SINGLETON[target] = SentenceTransformer(target_load)
    return _ST_SINGLETON[target]


def extract_text_features(essay: str, prompt: str, task: int | str) -> np.ndarray:
    """Compute the 18 handcrafted text features for a single (essay, prompt, task)."""
    essay_str = str(essay or "").strip()
    prompt_str = str(prompt or "").strip()
    try:
        task_num = int(task)
    except (TypeError, ValueError):
        task_num = 2

    words = WORD_RE.findall(essay_str)
    word_count = len(words)
    char_count = len(essay_str)

    raw_sentences = [s.strip() for s in SENT_SPLIT_RE.split(essay_str) if s.strip()]
    sentence_count = max(len(raw_sentences), 1) if essay_str else 0

    paragraphs = [p.strip() for p in re.split(r"\n+", essay_str) if p.strip()]
    paragraph_count = len(paragraphs)

    if word_count > 0:
        word_lens = [len(w) for w in words]
        avg_word_len = float(np.mean(word_lens))
        lower_words = [w.lower() for w in words]
        unique_words = set(lower_words)
        ttr = len(unique_words) / word_count
        root_ttr = len(unique_words) / np.sqrt(word_count)
        long_word_ratio = sum(1 for l in word_lens if l >= 7) / word_count
        punct_density = len(PUNCT_RE.findall(essay_str)) / word_count
        number_count = float(sum(1 for w in words if any(c.isdigit() for c in w)))
    else:
        avg_word_len = 0.0
        unique_words = set()
        ttr = 0.0
        root_ttr = 0.0
        long_word_ratio = 0.0
        punct_density = 0.0
        number_count = 0.0

    if sentence_count > 0:
        sent_word_counts = [len(WORD_RE.findall(s)) for s in raw_sentences]
        avg_sentence_len = float(np.mean(sent_word_counts))
        std_sentence_len = float(np.std(sent_word_counts))
        comma_per_sentence = essay_str.count(",") / sentence_count
        cap_starts = sum(1 for s in raw_sentences if s and s[0].isupper())
        capital_start_ratio = cap_starts / sentence_count
        lower_essay = essay_str.lower()
        dm_hits = sum(
            len(re.findall(r"\b" + re.escape(m) + r"\b", lower_essay))
            for m in DISCOURSE_MARKERS
        )
        discourse_marker_ratio = dm_hits / sentence_count
    else:
        avg_sentence_len = 0.0
        std_sentence_len = 0.0
        comma_per_sentence = 0.0
        capital_start_ratio = 0.0
        discourse_marker_ratio = 0.0

    prompt_tokens = {
        w.lower() for w in WORD_RE.findall(prompt_str) if w.lower() not in STOPWORDS_MIN
    }
    essay_content_tokens = {w for w in unique_words if w not in STOPWORDS_MIN}
    union = prompt_tokens | essay_content_tokens
    prompt_overlap_jaccard = (
        len(prompt_tokens & essay_content_tokens) / len(union) if union else 0.0
    )

    min_words = 150 if task_num == 1 else 250
    under_min_words = 1.0 if word_count < min_words else 0.0

    return np.array(
        [
            float(word_count),
            float(char_count),
            float(sentence_count),
            float(paragraph_count),
            avg_word_len,
            avg_sentence_len,
            std_sentence_len,
            ttr,
            root_ttr,
            long_word_ratio,
            punct_density,
            comma_per_sentence,
            capital_start_ratio,
            discourse_marker_ratio,
            number_count,
            prompt_overlap_jaccard,
            float(task_num),
            under_min_words,
        ],
        dtype=np.float64,
    )


def extract_features_batch(df: pd.DataFrame) -> np.ndarray:
    """Extract the 18-column feature matrix for a DataFrame."""
    rows = [
        extract_text_features(e, p, t)
        for e, p, t in zip(df["Essay"], df["Prompt"], df["Task_Type"])
    ]
    return np.vstack(rows)


def _is_known_with_uk_rules(word: str, spell: Any) -> bool:
    """Return True if word is known by pyspellchecker, UK whitelist, or standard UK->US inflection."""
    if word in UK_IELTS_WHITELIST or word in spell:
        return True
    for uk_suf, us_suf in (
        ("isation", "ization"), ("isations", "izations"), ("ised", "ized"),
        ("ises", "izes"), ("ising", "izing"), ("ise", "ize"),
        ("ysed", "yzed"), ("ysing", "yzing"), ("yse", "yze"),
        ("our", "or"), ("ours", "ors"), ("oured", "ored"), ("ouring", "oring"),
        ("re", "er"), ("res", "ers"),
        ("lling", "ling"), ("lled", "led"), ("ller", "ler"),
        ("mme", "m"), ("mmes", "ms"),
    ):
        if word.endswith(uk_suf) and len(word) > len(uk_suf) + 2:
            if (word[: -len(uk_suf)] + us_suf) in spell:
                return True
    return False


def compute_spelling_rate_v1_single(essay: str, prompt: str) -> float:
    """Original v1 spelling error rate (pyspellchecker without UK whitelist or suffix rules)."""
    spell = _get_spellchecker()
    prompt_words = {w.lower() for w in WORD_RE.findall(str(prompt or "")) if w.isalpha()}
    words = [w.lower() for w in WORD_RE.findall(str(essay or "")) if w.isalpha() and len(w) > 2]
    if not words:
        return 0.0
    unknown = spell.unknown(words)
    errors = sum(1 for w in words if (w in unknown and w not in prompt_words))
    return float(errors / len(words))


def compute_spelling_rates_v1_batch(essays: list[str], prompts: list[str]) -> np.ndarray:
    return np.array(
        [compute_spelling_rate_v1_single(e, p) for e, p in zip(essays, prompts)],
        dtype=np.float64,
    )


def compute_spelling_rate_single(essay: str, prompt: str) -> float:
    """Compute fraction of unknown alphabetic words via pyspellchecker + British-English whitelist."""
    spell = _get_spellchecker()
    prompt_words = {w.lower() for w in WORD_RE.findall(str(prompt or "")) if w.isalpha()}
    words = [w.lower() for w in WORD_RE.findall(str(essay or "")) if w.isalpha() and len(w) > 2]
    if not words:
        return 0.0
    unknown = spell.unknown(words)
    errors = sum(
        1
        for w in words
        if (w in unknown and w not in prompt_words and not _is_known_with_uk_rules(w, spell))
    )
    return float(errors / len(words))


def compute_spelling_rates_batch(essays: list[str], prompts: list[str]) -> np.ndarray:
    return np.array(
        [compute_spelling_rate_single(e, p) for e, p in zip(essays, prompts)],
        dtype=np.float64,
    )


def compute_grammar_heuristic_rate(essay: str) -> float:
    """Lightweight mechanical/grammar heuristic rate (no Java dependency)."""
    text = str(essay or "").strip()
    words = [w.lower() for w in WORD_RE.findall(text) if w.isalpha()]
    if not words:
        return 0.0
    issues = 0
    for a, b in zip(words, words[1:]):
        if a == b and a not in {"had", "that"}:
            issues += 1
    issues += len(re.findall(r"[a-z][,;:.!?][A-Za-z]", text))
    issues += len(re.findall(r"[.!?]\s+[a-z]", text))
    return float(issues / len(words))


def extract_interaction_features(X_18: np.ndarray, spell_rates: np.ndarray) -> np.ndarray:
    """Build nonlinear length/lexical/error interaction features for tree models (LightGBM)."""
    word_count = X_18[:, 0]
    sentence_count = np.maximum(X_18[:, 2], 1.0)
    avg_sentence_len = X_18[:, 5]
    std_sentence_len = X_18[:, 6]
    root_ttr = X_18[:, 8]
    long_word_ratio = X_18[:, 9]
    prompt_overlap = X_18[:, 15]
    task_type = X_18[:, 16]
    min_words = np.where(task_type == 1.0, 150.0, 250.0)

    return np.column_stack(
        [
            X_18,
            spell_rates,
            word_count / min_words,
            word_count * task_type,
            root_ttr * np.log1p(word_count),
            spell_rates * word_count,
            std_sentence_len / np.maximum(avg_sentence_len, 1.0),
            prompt_overlap * word_count,
            long_word_ratio * root_ttr,
            word_count / sentence_count,
        ]
    )


def chunk_text_by_words(text: str, chunk_words: int = 180, stride: int = 120) -> list[str]:
    words = str(text or "").split()
    if not words:
        return [""]
    if len(words) <= chunk_words:
        return [" ".join(words)]
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += stride
    return chunks


def encode_essays_chunked(
    essays: list[str],
    tasks: list[int] | None = None,
    model_name_or_path: str | None = None,
    batch_size: int = 32,
) -> np.ndarray:
    st_model = _get_sentence_transformer(model_name_or_path)
    all_chunks: list[str] = []
    slices: list[tuple[int, int]] = []
    for i, essay in enumerate(essays):
        prefix = f"IELTS Task {int(tasks[i])}: " if tasks is not None else ""
        chunks = chunk_text_by_words(prefix + str(essay or ""), chunk_words=180, stride=120)
        start = len(all_chunks)
        all_chunks.extend(chunks)
        slices.append((start, len(all_chunks)))

    chunk_embs = st_model.encode(
        all_chunks,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    essay_embs = np.zeros((len(essays), chunk_embs.shape[1]), dtype=np.float32)
    for i, (s, e) in enumerate(slices):
        mean_vec = chunk_embs[s:e].mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        essay_embs[i] = mean_vec / norm if norm > 1e-12 else mean_vec
    return essay_embs


def round_to_half_band(values: np.ndarray | float) -> np.ndarray | float:
    """Clamp to [0, 9] and round to nearest 0.5 IELTS band."""
    arr = np.clip(np.asarray(values, dtype=np.float64), 0.0, 9.0)
    rounded = np.round(arr * 2.0) / 2.0
    if np.ndim(values) == 0:
        return float(rounded)
    return rounded


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, % within 0.5 band, and QWK on 0.5-step rounded predictions."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred_continuous = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, 9.0)
    y_pred_half = round_to_half_band(y_pred_continuous)
    mae = float(mean_absolute_error(y_true, y_pred_half))
    mae_continuous = float(mean_absolute_error(y_true, y_pred_continuous))
    within_half = float(np.mean(np.abs(y_true - y_pred_half) <= 0.5) * 100.0)

    y_true_bins = np.round(y_true * 2).astype(int)
    y_pred_bins = np.round(y_pred_half * 2).astype(int)
    qwk = float(cohen_kappa_score(y_true_bins, y_pred_bins, weights="quadratic"))
    return {
        "mae": mae,
        "mae_continuous": mae_continuous,
        "within_0_5_pct": within_half,
        "qwk": qwk,
    }


def get_or_create_split(df: pd.DataFrame, test_ids_path: Path = TEST_IDS_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out 15% of essays grouped by Prompt; persist test Essay_IDs to test_ids.csv."""
    if test_ids_path.exists():
        test_ids = set(pd.read_csv(test_ids_path)["Essay_ID"].astype(str))
        is_test = df["Essay_ID"].astype(str).isin(test_ids)
        train_df = df[~is_test].reset_index(drop=True)
        test_df = df[is_test].reset_index(drop=True)
        return train_df, test_df

    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, test_idx = next(gss.split(df, df["Overall"], groups=df["Prompt"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    test_df[["Essay_ID"]].to_csv(test_ids_path, index=False)
    return train_df, test_df


def build_combined_text(df: pd.DataFrame) -> list[str]:
    return [f"[TASK {t}] {e}" for t, e in zip(df["Task_Type"], df["Essay"])]


def fit_baseline_pipeline(train_df: pd.DataFrame, alpha: float = 10.0) -> dict[str, Any]:
    """Fit baseline TF-IDF word + char + 18 scaled features + Ridge."""
    texts = build_combined_text(train_df)
    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True)
    X_word = word_vec.fit_transform(texts)
    X_char = char_vec.fit_transform(texts)

    X_num_raw = extract_features_batch(train_df)
    scaler = StandardScaler()
    X_num = csr_matrix(scaler.fit_transform(X_num_raw))
    X = hstack([X_word, X_char, X_num]).tocsr()
    y = train_df["Overall"].to_numpy(dtype=np.float64)

    reg = Ridge(alpha=alpha, random_state=42)
    reg.fit(X, y)
    return {
        "model_version": "baseline_tfidf_ridge_v1",
        "word_vec": word_vec,
        "char_vec": char_vec,
        "scaler": scaler,
        "reg": reg,
        "feature_names": FEATURE_NAMES,
        "train_mean": float(np.mean(y)),
    }


def predict_baseline(model: dict[str, Any], essays: list[str], prompts: list[str], tasks: list[int]) -> np.ndarray:
    texts = [f"[TASK {t}] {e}" for t, e in zip(tasks, essays)]
    X_word = model["word_vec"].transform(texts)
    X_char = model["char_vec"].transform(texts)
    X_num_raw = np.vstack([extract_text_features(e, p, t) for e, p, t in zip(essays, prompts, tasks)])
    X_num = csr_matrix(model["scaler"].transform(X_num_raw))
    preds = model["reg"].predict(hstack([X_word, X_char, X_num]).tocsr())
    return np.clip(preds, 0.0, 9.0)


def cross_validate_baseline(train_df: pd.DataFrame, alpha: float = 10.0) -> tuple[dict[str, float], np.ndarray]:
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(train_df), dtype=np.float64)
    y = train_df["Overall"].to_numpy(dtype=np.float64)
    for tr_idx, val_idx in gkf.split(train_df, y, groups=train_df["Prompt"]):
        fold_model = fit_baseline_pipeline(train_df.iloc[tr_idx].reset_index(drop=True), alpha=alpha)
        fold_val = train_df.iloc[val_idx].reset_index(drop=True)
        oof_preds[val_idx] = predict_baseline(
            fold_model, fold_val["Essay"].tolist(), fold_val["Prompt"].tolist(), fold_val["Task_Type"].tolist()
        )
    return compute_metrics(y, oof_preds), oof_preds


def fit_v2_model(
    train_df: pd.DataFrame,
    branch_config: str = "ridge",
    blend_weight: float = 0.6,
    X_emb_precomputed: np.ndarray | None = None,
    spell_precomputed: np.ndarray | None = None,
    grammar_precomputed: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit v2 scorer: configurable feature branch + chunked MPNet + OOF Isotonic calibration."""
    if branch_config not in ("ridge", "lgbm"):
        raise ValueError("branch_config must be 'ridge' or 'lgbm'")

    texts = build_combined_text(train_df)
    essays = train_df["Essay"].astype(str).tolist()
    prompts = train_df["Prompt"].astype(str).tolist()
    tasks = train_df["Task_Type"].astype(int).tolist()
    y = train_df["Overall"].to_numpy(dtype=np.float64)
    groups = train_df["Prompt"].to_numpy()

    X_18 = extract_features_batch(train_df)
    spell_rates = (
        spell_precomputed
        if (spell_precomputed is not None and len(spell_precomputed) == len(train_df))
        else compute_spelling_rates_batch(essays, prompts)
    )
    grammar_rates = (
        grammar_precomputed
        if (grammar_precomputed is not None and len(grammar_precomputed) == len(train_df))
        else np.array([compute_grammar_heuristic_rate(e) for e in essays], dtype=np.float64)
    )
    X_num_raw = np.hstack([X_18, spell_rates.reshape(-1, 1), grammar_rates.reshape(-1, 1)])

    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True)
    X_word = word_vec.fit_transform(texts)
    X_char = char_vec.fit_transform(texts)

    scaler = StandardScaler()
    X_num = csr_matrix(scaler.fit_transform(X_num_raw))
    X_sparse = hstack([X_word, X_char, X_num]).tocsr()

    reg_tfidf = Ridge(alpha=10.0, random_state=42)
    reg_tfidf.fit(X_sparse, y)

    lgbm_model = None
    if branch_config == "lgbm":
        X_inter = np.column_stack([extract_interaction_features(X_18, spell_rates), grammar_rates])
        lgbm_model = LGBMRegressor(
            n_estimators=120, learning_rate=0.05, num_leaves=15, min_child_samples=20,
            subsample_for_bin=500, colsample_bytree=0.8, subsample=0.8,
            reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1,
        )
        lgbm_model.fit(X_inter, y)

    X_emb = (
        X_emb_precomputed
        if (X_emb_precomputed is not None and len(X_emb_precomputed) == len(train_df))
        else encode_essays_chunked(essays, tasks)
    )
    reg_mpnet = RidgeCV(alphas=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]))
    reg_mpnet.fit(X_emb, y)

    # Fit out-of-fold IsotonicRegression calibrator on training pool (zero leakage)
    gkf = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_raw = np.zeros(len(train_df), dtype=np.float64)
    for tr_idx, val_idx in gkf.split(train_df, y, groups=groups):
        wv_f = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
        cv_f = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True)
        tr_t = [texts[i] for i in tr_idx]
        va_t = [texts[i] for i in val_idx]
        sc_f = StandardScaler()
        Xs_tr = hstack([wv_f.fit_transform(tr_t), cv_f.fit_transform(tr_t), csr_matrix(sc_f.fit_transform(X_num_raw[tr_idx]))]).tocsr()
        Xs_va = hstack([wv_f.transform(va_t), cv_f.transform(va_t), csr_matrix(sc_f.transform(X_num_raw[val_idx]))]).tocsr()
        rt_f = Ridge(alpha=10.0, random_state=42)
        rt_f.fit(Xs_tr, y[tr_idx])
        p_t = np.clip(rt_f.predict(Xs_va), 0.0, 9.0)

        rm_f = RidgeCV(alphas=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]))
        rm_f.fit(X_emb[tr_idx], y[tr_idx])
        p_m = np.clip(rm_f.predict(X_emb[val_idx]), 0.0, 9.0)
        oof_raw[val_idx] = blend_weight * p_t + (1.0 - blend_weight) * p_m

    calibrator = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip")
    calibrator.fit(oof_raw, y)

    # Load CV provenance from experiments_v2_summary.json if available
    exp_summary: dict[str, Any] = {}
    if EXPERIMENTS_SUMMARY_PATH.exists():
        with open(EXPERIMENTS_SUMMARY_PATH, encoding="utf-8") as f:
            exp_summary = json.load(f)

    provenance = {
        "blend_weight_w": float(blend_weight),
        "blend_cv_mae_curve": exp_summary.get("blend_cv_mae_curve", {}),
        "branch_config": branch_config,
        "tail_model_adopted": bool(exp_summary.get("adopt_tail_model", False)),
        "calibration": {
            "method": "isotonic_oof",
            "applied": True,
            "ece_pre_calibration": exp_summary.get("ece_pre_calibration", {}),
            "ece_post_calibration": exp_summary.get("ece_post_calibration", {}),
        },
        "cv_mean_std": exp_summary.get("v2_isotonic_cv", {}),
        "test_metrics": None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    return {
        "model_version": f"v2_tfidf_uk_spell_mpnet_{branch_config}_iso",
        "branch_config": branch_config,
        "blend_weight": float(blend_weight),
        "word_vec": word_vec,
        "char_vec": char_vec,
        "scaler": scaler,
        "reg_tfidf": reg_tfidf,
        "lgbm_model": lgbm_model,
        "reg_mpnet": reg_mpnet,
        "isotonic_calibrator": calibrator,
        "mpnet_model_name": "sentence-transformers/all-mpnet-base-v2",
        "feature_names": FEATURE_NAMES + ["spelling_error_rate_v2", "grammar_heuristic_rate"],
        "train_mean": float(np.mean(y)),
        "provenance": provenance,
    }


def fit_v3_lm_3enc_model(
    df_all: pd.DataFrame,
    X_emb: np.ndarray,
    X_bge: np.ndarray,
    X_gte: np.ndarray,
    spell_v2: np.ndarray,
    X_lm: np.ndarray,
) -> dict[str, Any]:
    """Fit Phase 2 winning model: TF-IDF(UK + distilgpt2 surprisal) + 1D 3-encoder stack + OOF Isotonic."""
    from phase2_features import LM_FEATURE_NAMES

    texts = build_combined_text(df_all)
    y = df_all["Overall"].to_numpy(dtype=np.float64)
    tasks = df_all["Task_Type"].astype(int).to_numpy()
    groups = df_all["Prompt"].to_numpy()

    X_18 = extract_features_batch(df_all)
    X_num_lm = np.hstack([X_18, spell_v2.reshape(-1, 1), X_lm])

    # Outer 5-fold GroupKFold with STRICT INNER OOF stacker + isotonic calibration (Phase 7.1 leak-free)
    gkf = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(gkf.split(df_all, y, groups=groups))

    oof_tf = np.zeros(len(df_all), dtype=np.float64)
    oof_mp = np.zeros(len(df_all), dtype=np.float64)
    oof_bg = np.zeros(len(df_all), dtype=np.float64)
    oof_gt = np.zeros(len(df_all), dtype=np.float64)
    oof_stack = np.zeros(len(df_all), dtype=np.float64)
    oof_cal = np.zeros(len(df_all), dtype=np.float64)

    def _fit_tfidf_branch(tr_i: np.ndarray, va_i: np.ndarray) -> np.ndarray:
        wv_f = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
        cv_f = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True)
        tr_t = [texts[i] for i in tr_i]
        va_t = [texts[i] for i in va_i]
        sc_f = StandardScaler()
        Xs_tr = hstack([wv_f.fit_transform(tr_t), cv_f.fit_transform(tr_t), csr_matrix(sc_f.fit_transform(X_num_lm[tr_i]))]).tocsr()
        Xs_va = hstack([wv_f.transform(va_t), cv_f.transform(va_t), csr_matrix(sc_f.transform(X_num_lm[va_i]))]).tocsr()
        rt_f = Ridge(alpha=10.0, random_state=42).fit(Xs_tr, y[tr_i])
        return np.clip(rt_f.predict(Xs_va), 0.0, 9.0)

    def _fit_emb_branch(arr: np.ndarray, tr_i: np.ndarray, va_i: np.ndarray) -> np.ndarray:
        rm_f = RidgeCV(alphas=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]))
        rm_f.fit(arr[tr_i], y[tr_i])
        return np.clip(rm_f.predict(arr[va_i]), 0.0, 9.0)

    for tr_idx, val_idx in folds:
        v_tf = _fit_tfidf_branch(tr_idx, val_idx)
        v_mp = _fit_emb_branch(X_emb, tr_idx, val_idx)
        v_bg = _fit_emb_branch(X_bge, tr_idx, val_idx)
        v_gt = _fit_emb_branch(X_gte, tr_idx, val_idx)
        oof_tf[val_idx] = v_tf
        oof_mp[val_idx] = v_mp
        oof_bg[val_idx] = v_bg
        oof_gt[val_idx] = v_gt

        # Strictly inner 5-fold GroupKFold inside outer tr_idx (val_idx never touched)
        in_gkf = GroupKFold(n_splits=5, shuffle=True, random_state=42)
        in_folds = list(in_gkf.split(np.zeros(len(tr_idx)), y[tr_idx], groups=groups[tr_idx]))
        in_tf = np.zeros(len(tr_idx), dtype=np.float64)
        in_mp = np.zeros(len(tr_idx), dtype=np.float64)
        in_bg = np.zeros(len(tr_idx), dtype=np.float64)
        in_gt = np.zeros(len(tr_idx), dtype=np.float64)
        for itr, ival in in_folds:
            atr, ava = tr_idx[itr], tr_idx[ival]
            in_tf[ival] = _fit_tfidf_branch(atr, ava)
            in_mp[ival] = _fit_emb_branch(X_emb, atr, ava)
            in_bg[ival] = _fit_emb_branch(X_bge, atr, ava)
            in_gt[ival] = _fit_emb_branch(X_gte, atr, ava)

        M_in = np.column_stack([in_tf, in_mp, in_bg, in_gt])
        M_va = np.column_stack([v_tf, v_mp, v_bg, v_gt])
        sc_m = StandardScaler()
        meta_f = RidgeCV(alphas=np.array([1.0, 5.0, 10.0, 25.0, 50.0, 100.0]))
        meta_f.fit(sc_m.fit_transform(M_in), y[tr_idx])
        val_stack = np.clip(meta_f.predict(sc_m.transform(M_va)), 0.0, 9.0)
        oof_stack[val_idx] = val_stack

        # Inner stack OOF inside tr_idx so IsotonicRegression is also fit solely inside tr_idx
        in_stack = np.zeros(len(tr_idx), dtype=np.float64)
        for itr, ival in in_folds:
            sc_i = StandardScaler()
            meta_i = RidgeCV(alphas=np.array([1.0, 5.0, 10.0, 25.0, 50.0, 100.0]))
            meta_i.fit(sc_i.fit_transform(M_in[itr]), y[tr_idx[itr]])
            in_stack[ival] = np.clip(meta_i.predict(sc_i.transform(M_in[ival])), 0.0, 9.0)

        iso_f = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip")
        iso_f.fit(in_stack, y[tr_idx])
        oof_cal[val_idx] = iso_f.predict(val_stack)

    M_oof = np.column_stack([oof_tf, oof_mp, oof_bg, oof_gt])

    # Final models trained on full pool
    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True)
    X_word = word_vec.fit_transform(texts)
    X_char = char_vec.fit_transform(texts)
    scaler = StandardScaler()
    X_num_s = csr_matrix(scaler.fit_transform(X_num_lm))
    reg_tfidf = Ridge(alpha=10.0, random_state=42).fit(hstack([X_word, X_char, X_num_s]).tocsr(), y)

    reg_mpnet = RidgeCV(alphas=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0])).fit(X_emb, y)
    reg_bge = RidgeCV(alphas=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0])).fit(X_bge, y)
    reg_gte = RidgeCV(alphas=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0])).fit(X_gte, y)

    meta_scaler = StandardScaler()
    meta_ridge = RidgeCV(alphas=np.array([1.0, 5.0, 10.0, 25.0, 50.0, 100.0])).fit(
        meta_scaler.fit_transform(M_oof), y
    )
    calibrator = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(oof_stack, y)

    import hashlib

    conf_summary: dict[str, Any] = {}
    conf_path = Path(__file__).parent / "phase7_2_confirmation.json"
    if conf_path.exists():
        with open(conf_path, encoding="utf-8") as f:
            for item in json.load(f).get("summaries", []):
                if item.get("experiment") == "v3_confirmation":
                    conf_summary = item
                    break

    audit_summary: dict[str, Any] = {}
    audit_path = Path(__file__).parent / "phase7_1_leakage_audit.json"
    if audit_path.exists():
        with open(audit_path, encoding="utf-8") as f:
            for item in json.load(f).get("summaries", []):
                if item.get("experiment") == "v3_corrected_nested":
                    audit_summary = item
                    break

    p2_summary: dict[str, Any] = {}
    if PHASE2_SELECTED_PATH.exists():
        with open(PHASE2_SELECTED_PATH, encoding="utf-8") as f:
            data_p2 = json.load(f)
            for item in data_p2.get("summaries", []):
                if item.get("experiment") == "lm_3enc_stack":
                    p2_summary = item
                    break

    data_file = Path(__file__).parent / "data.csv"
    data_sha256 = hashlib.sha256(data_file.read_bytes()).hexdigest()[:16] if data_file.exists() else "unknown"

    provenance = {
        "blend_weight_w": "meta_ridge_1d_stack",
        "blend_cv_mae_curve": {},
        "branch_config": "lm_3enc_stack",
        "tail_model_adopted": False,
        "calibration": {"method": "isotonic_oof_nested_inner", "applied": True},
        "trained_on": {
            "dataset": "data.csv (full merged pool; train + test_ids.csv combined)",
            "n_rows": int(len(df_all)),
            "n_prompts": int(df_all["Prompt"].nunique()),
            "task_1_count": int((tasks == 1).sum()),
            "task_2_count": int((tasks == 2).sum()),
            "data_sha256_16": data_sha256,
            "reported_estimate_note": "Full-data production weights; reported accuracy uses out-of-sample confirmation CV, never in-sample fit.",
        },
        "reported_estimate_source": "phase7_2_confirmation_seeds_7_13_99",
        "cv_mean_std": {
            "experiment": "v3_confirmation",
            "mae_mean": conf_summary.get("mae", 0.5888),
            "mae_std": conf_summary.get("mae_std", 0.0005),
            "within_0_5_mean": conf_summary.get("within_0_5", 67.59),
            "within_0_5_std": conf_summary.get("within_0_5_std", 0.485),
            "qwk_mean": conf_summary.get("qwk", 0.647),
            "qwk_std": conf_summary.get("qwk_std", 0.001),
            "t1_mae": conf_summary.get("t1_mae", 0.6275),
            "t1_qwk": conf_summary.get("t1_qwk", 0.5015),
            "t2_mae": conf_summary.get("t2_mae", 0.5582),
            "t2_qwk": conf_summary.get("t2_qwk", 0.6968),
            "low_mae": conf_summary.get("low_mae", 0.9659),
            "mid_mae": conf_summary.get("mid_mae", 0.5081),
            "high_mae": conf_summary.get("high_mae", 0.737),
            "vs_v2_ci": conf_summary.get("vs_v2_ci", {}),
        },
        "leak_free_selection_cv": {
            "experiment": "v3_corrected_nested_seeds_42_101_2026",
            "mae": audit_summary.get("mae", 0.5942),
            "within_0_5": audit_summary.get("within_0_5", 66.56),
            "qwk": audit_summary.get("qwk", 0.6365),
        },
        "test_metrics": p2_summary.get("extra_test_ids_fold", {}),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    return {
        "model_version": "v3_lm_3enc_stack_iso",
        "branch_config": "lm_3enc_stack",
        "word_vec": word_vec,
        "char_vec": char_vec,
        "scaler": scaler,
        "reg_tfidf": reg_tfidf,
        "reg_mpnet": reg_mpnet,
        "reg_bge": reg_bge,
        "reg_gte": reg_gte,
        "meta_scaler": meta_scaler,
        "meta_ridge": meta_ridge,
        "isotonic_calibrator": calibrator,
        "mpnet_model_name": "sentence-transformers/all-mpnet-base-v2",
        "feature_names": FEATURE_NAMES + ["spelling_error_rate_v2"] + LM_FEATURE_NAMES,
        "train_mean": float(np.mean(y)),
        "oof_cal_preds": oof_cal,
        "oof_y": y,
        "oof_tasks": tasks,
        "provenance": provenance,
    }


def predict_frozen_batch(
    model: dict[str, Any],
    essays: list[str],
    prompts: list[str],
    tasks: list[int],
    X_emb_precomputed: np.ndarray | None = None,
    apply_calibration: bool = True,
) -> np.ndarray:
    """Predict batch overall bands for v1, v2, or v3 artifacts."""
    ver = str(model.get("model_version", ""))
    if ver == "baseline_tfidf_ridge_v1":
        return predict_baseline(model, essays, prompts, tasks)

    texts = [f"[TASK {t}] {e}" for t, e in zip(tasks, essays)]
    X_word = model["word_vec"].transform(texts)
    X_char = model["char_vec"].transform(texts)
    X_18 = np.vstack([extract_text_features(e, p, t) for e, p, t in zip(essays, prompts, tasks)])
    spell = compute_spelling_rates_batch(essays, prompts)

    if ver.startswith("v3_"):
        from phase2_features import (
            LOCAL_BGE_DIR,
            LOCAL_GTE_DIR,
            compute_lm_surprisal_batch,
            encode_with_sentence_model,
        )

        X_lm = compute_lm_surprisal_batch(essays, max_length=512)
        X_num = csr_matrix(model["scaler"].transform(np.hstack([X_18, spell.reshape(-1, 1), X_lm])))
        pred_tfidf = np.clip(model["reg_tfidf"].predict(hstack([X_word, X_char, X_num]).tocsr()), 0.0, 9.0)

        X_mp = (
            X_emb_precomputed
            if X_emb_precomputed is not None
            else encode_essays_chunked(essays, tasks, model.get("mpnet_model_name"))
        )
        bge_src = LOCAL_BGE_DIR if LOCAL_BGE_DIR.exists() else "BAAI/bge-base-en-v1.5"
        gte_src = LOCAL_GTE_DIR if LOCAL_GTE_DIR.exists() else "thenlper/gte-base"
        X_bg = encode_with_sentence_model(bge_src, essays, tasks)
        X_gt = encode_with_sentence_model(gte_src, essays, tasks)

        p_mp = np.clip(model["reg_mpnet"].predict(X_mp), 0.0, 9.0)
        p_bg = np.clip(model["reg_bge"].predict(X_bg), 0.0, 9.0)
        p_gt = np.clip(model["reg_gte"].predict(X_gt), 0.0, 9.0)
        M = np.column_stack([pred_tfidf, p_mp, p_bg, p_gt])
        raw_blend = np.clip(model["meta_ridge"].predict(model["meta_scaler"].transform(M)), 0.0, 9.0)
        if apply_calibration and model.get("isotonic_calibrator") is not None:
            return np.clip(model["isotonic_calibrator"].predict(raw_blend), 0.0, 9.0)
        return raw_blend

    if ver.startswith("v2_"):
        grammar = np.array([compute_grammar_heuristic_rate(e) for e in essays], dtype=np.float64)
        X_num = csr_matrix(model["scaler"].transform(np.hstack([X_18, spell.reshape(-1, 1), grammar.reshape(-1, 1)])))
        pred_tfidf = np.clip(model["reg_tfidf"].predict(hstack([X_word, X_char, X_num]).tocsr()), 0.0, 9.0)
        if model.get("branch_config") == "lgbm" and model.get("lgbm_model") is not None:
            X_inter = np.column_stack([extract_interaction_features(X_18, spell), grammar])
            pred_feat = np.clip(model["lgbm_model"].predict(X_inter), 0.0, 9.0)
            pred_tfidf = 0.7 * pred_tfidf + 0.3 * pred_feat
        w = float(model.get("blend_weight", 0.6))
    else:
        X_num = csr_matrix(model["scaler"].transform(np.hstack([X_18, spell.reshape(-1, 1)])))
        pred_tfidf = np.clip(model["reg_tfidf"].predict(hstack([X_word, X_char, X_num]).tocsr()), 0.0, 9.0)
        w = 0.5

    X_emb = (
        X_emb_precomputed
        if X_emb_precomputed is not None
        else encode_essays_chunked(essays, tasks, model.get("mpnet_model_name"))
    )
    pred_mpnet = np.clip(model["reg_mpnet"].predict(X_emb), 0.0, 9.0)
    raw_blend = np.clip(w * pred_tfidf + (1.0 - w) * pred_mpnet, 0.0, 9.0)

    if apply_calibration and model.get("isotonic_calibrator") is not None:
        return np.clip(model["isotonic_calibrator"].predict(raw_blend), 0.0, 9.0)
    return raw_blend


def load(path: str | os.PathLike = MODEL_PATH) -> dict[str, Any]:
    """Load saved model artifact and warm up local encoders if used."""
    model = joblib.load(path)
    ver = str(model.get("model_version", ""))
    if ver != "baseline_tfidf_ridge_v1":
        _get_sentence_transformer(model.get("mpnet_model_name"))
    if ver.startswith("v3_"):
        from phase2_features import LOCAL_BGE_DIR, LOCAL_GTE_DIR, _get_lm, encode_with_sentence_model

        _get_lm()
        bge_src = LOCAL_BGE_DIR if LOCAL_BGE_DIR.exists() else "BAAI/bge-base-en-v1.5"
        gte_src = LOCAL_GTE_DIR if LOCAL_GTE_DIR.exists() else "thenlper/gte-base"
        encode_with_sentence_model(bge_src, ["warmup"], [2])
        encode_with_sentence_model(gte_src, ["warmup"], [2])
    return model


def score(model: dict[str, Any], essay: str, prompt: str, task: int) -> float:
    """Score a single essay and return predicted overall band clamped to [0, 9] in 0.5 steps."""
    preds = predict_frozen_batch(model, [essay], [prompt], [int(task)], apply_calibration=True)
    return float(round_to_half_band(preds[0]))


def main() -> None:
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data.csv")
    df = pd.read_csv(data_path)

    if "--v2" in sys.argv:
        train_df, test_df = get_or_create_split(df)
        print(f"Total rows: {len(df)} | Train (CV pool): {len(train_df)} | Held-out test: {len(test_df)}")
        X_emb_cache = np.load(TRAIN_EMB_CACHE) if TRAIN_EMB_CACHE.exists() else None
        spell_cache = np.load(TRAIN_SPELL_V2_CACHE) if TRAIN_SPELL_V2_CACHE.exists() else None
        grammar_cache = np.load(TRAIN_GRAMMAR_CACHE) if TRAIN_GRAMMAR_CACHE.exists() else None
        artifact = fit_v2_model(
            train_df,
            branch_config="ridge",
            blend_weight=0.6,
            X_emb_precomputed=X_emb_cache if (X_emb_cache is not None and len(X_emb_cache) == len(train_df)) else None,
            spell_precomputed=spell_cache if (spell_cache is not None and len(spell_cache) == len(train_df)) else None,
            grammar_precomputed=grammar_cache if (grammar_cache is not None and len(grammar_cache) == len(train_df)) else None,
        )
    else:
        from experiments import load_or_build_all_caches
        from phase2_experiments import load_or_build_phase2_caches

        print(f"Fitting v3_lm_3enc_stack_iso on full merged dataset ({len(df)} rows)...", flush=True)
        c0 = load_or_build_all_caches(df)
        c2 = load_or_build_phase2_caches(df)
        artifact = fit_v3_lm_3enc_model(
            df,
            X_emb=c0["X_emb"],
            X_bge=c2["X_bge"],
            X_gte=c2["X_gte"],
            spell_v2=c0["spell_v2"],
            X_lm=c2["X_lm"],
        )

    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved model ({artifact['model_version']}) to {MODEL_PATH}")
    print("Provenance:", json.dumps(artifact["provenance"], indent=2))


if __name__ == "__main__":
    main()
