"""IELTS Writing scoring model: frozen CV-winning blend + baseline helpers.

Frozen architecture (selected via grouped 5-fold CV on training pool):
    50/50 blend of:
      1) TF-IDF (word 1-2 grams + char_wb 3-5 grams) + 18 text features + pyspellchecker error rate + Ridge(alpha=10.0)
      2) Chunk-averaged sentence embeddings (all-mpnet-base-v2) + RidgeCV

Usage:
    python model.py data.csv

Exposes:
    load(path="model_artifact.joblib")
    score(model, essay, prompt, task) -> float
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import cohen_kappa_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).parent / "model_artifact.joblib"
TEST_IDS_PATH = Path(__file__).parent / "test_ids.csv"
LOCAL_MPNET_DIR = Path(__file__).parent / "local_mpnet_model"
TRAIN_EMB_CACHE = Path(__file__).parent / "train_mpnet_embeddings.npy"
TRAIN_SPELL_CACHE = Path(__file__).parent / "train_spell_rates.npy"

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

        if not Path(target).exists() and LOCAL_MPNET_DIR.exists():
            target_load = str(LOCAL_MPNET_DIR)
        else:
            target_load = target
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
        lower_words = []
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


def compute_spelling_rate_single(essay: str, prompt: str) -> float:
    """Compute fraction of unknown alphabetic words via pyspellchecker (ignoring prompt tokens)."""
    spell = _get_spellchecker()
    prompt_words = {w.lower() for w in WORD_RE.findall(str(prompt or "")) if w.isalpha()}
    words = [w.lower() for w in WORD_RE.findall(str(essay or "")) if w.isalpha() and len(w) > 2]
    if not words:
        return 0.0
    unknown = spell.unknown(words)
    errors = sum(1 for w in words if (w in unknown and w not in prompt_words))
    return float(errors / len(words))


def compute_spelling_rates_batch(essays: list[str], prompts: list[str]) -> np.ndarray:
    return np.array(
        [compute_spelling_rate_single(e, p) for e, p in zip(essays, prompts)],
        dtype=np.float64,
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
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True
    )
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
    X = hstack([X_word, X_char, X_num]).tocsr()
    preds = model["reg"].predict(X)
    return np.clip(preds, 0.0, 9.0)


def cross_validate_baseline(train_df: pd.DataFrame, alpha: float = 10.0) -> tuple[dict[str, float], np.ndarray]:
    """Run deterministic 5-fold GroupKFold CV grouped by Prompt on train_df."""
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(train_df), dtype=np.float64)
    y = train_df["Overall"].to_numpy(dtype=np.float64)

    for tr_idx, val_idx in gkf.split(train_df, y, groups=train_df["Prompt"]):
        fold_train = train_df.iloc[tr_idx].reset_index(drop=True)
        fold_val = train_df.iloc[val_idx].reset_index(drop=True)
        fold_model = fit_baseline_pipeline(fold_train, alpha=alpha)
        oof_preds[val_idx] = predict_baseline(
            fold_model,
            fold_val["Essay"].tolist(),
            fold_val["Prompt"].tolist(),
            fold_val["Task_Type"].tolist(),
        )

    metrics = compute_metrics(y, oof_preds)
    return metrics, oof_preds


def fit_frozen_model(
    train_df: pd.DataFrame,
    X_emb_precomputed: np.ndarray | None = None,
    spell_precomputed: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit the CV-selected blend: (TF-IDF + 18 features + spelling rate + Ridge) + (chunked MPNet + RidgeCV)."""
    texts = build_combined_text(train_df)
    essays = train_df["Essay"].astype(str).tolist()
    prompts = train_df["Prompt"].astype(str).tolist()
    tasks = train_df["Task_Type"].astype(int).tolist()

    word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True)
    X_word = word_vec.fit_transform(texts)
    X_char = char_vec.fit_transform(texts)

    X_18 = extract_features_batch(train_df)
    if spell_precomputed is not None and len(spell_precomputed) == len(train_df):
        spell_rates = spell_precomputed
    else:
        spell_rates = compute_spelling_rates_batch(essays, prompts)

    X_num_raw = np.hstack([X_18, spell_rates.reshape(-1, 1)])
    scaler = StandardScaler()
    X_num = csr_matrix(scaler.fit_transform(X_num_raw))

    X_sparse = hstack([X_word, X_char, X_num]).tocsr()
    y = train_df["Overall"].to_numpy(dtype=np.float64)

    reg_tfidf = Ridge(alpha=10.0, random_state=42)
    reg_tfidf.fit(X_sparse, y)

    if X_emb_precomputed is not None and len(X_emb_precomputed) == len(train_df):
        X_emb = X_emb_precomputed
    else:
        X_emb = encode_essays_chunked(essays, tasks)

    reg_mpnet = RidgeCV(alphas=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]))
    reg_mpnet.fit(X_emb, y)

    return {
        "model_version": "tfidf_spell_mpnet_ridge_blend_v1",
        "word_vec": word_vec,
        "char_vec": char_vec,
        "scaler": scaler,
        "reg_tfidf": reg_tfidf,
        "reg_mpnet": reg_mpnet,
        "mpnet_model_name": "sentence-transformers/all-mpnet-base-v2",
        "feature_names": FEATURE_NAMES + ["spelling_error_rate"],
        "train_mean": float(np.mean(y)),
    }


def predict_frozen_batch(
    model: dict[str, Any],
    essays: list[str],
    prompts: list[str],
    tasks: list[int],
    X_emb_precomputed: np.ndarray | None = None,
) -> np.ndarray:
    if model.get("model_version") == "baseline_tfidf_ridge_v1":
        return predict_baseline(model, essays, prompts, tasks)

    texts = [f"[TASK {t}] {e}" for t, e in zip(tasks, essays)]
    X_word = model["word_vec"].transform(texts)
    X_char = model["char_vec"].transform(texts)
    X_18 = np.vstack([extract_text_features(e, p, t) for e, p, t in zip(essays, prompts, tasks)])
    spell = compute_spelling_rates_batch(essays, prompts).reshape(-1, 1)
    X_num = csr_matrix(model["scaler"].transform(np.hstack([X_18, spell])))
    pred_tfidf = model["reg_tfidf"].predict(hstack([X_word, X_char, X_num]).tocsr())

    X_emb = (
        X_emb_precomputed
        if X_emb_precomputed is not None
        else encode_essays_chunked(essays, tasks, model.get("mpnet_model_name"))
    )
    pred_mpnet = model["reg_mpnet"].predict(X_emb)
    preds = 0.5 * pred_tfidf + 0.5 * pred_mpnet
    return np.clip(preds, 0.0, 9.0)


def load(path: str | os.PathLike = MODEL_PATH) -> dict[str, Any]:
    """Load saved model artifact and warm up local sentence encoder if used."""
    model = joblib.load(path)
    if model.get("model_version") == "tfidf_spell_mpnet_ridge_blend_v1":
        _get_sentence_transformer(model.get("mpnet_model_name"))
    return model


def score(model: dict[str, Any], essay: str, prompt: str, task: int) -> float:
    """Score a single essay and return predicted overall band clamped to [0, 9] in 0.5 steps."""
    preds = predict_frozen_batch(model, [essay], [prompt], [int(task)])
    return float(round_to_half_band(preds[0]))


def main() -> None:
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data.csv")
    df = pd.read_csv(data_path)
    train_df, test_df = get_or_create_split(df)
    print(f"Total rows: {len(df)} | Train (CV pool): {len(train_df)} | Held-out test: {len(test_df)}")
    print(f"Holdout IDs verified at {TEST_IDS_PATH}")

    X_emb_cache = np.load(TRAIN_EMB_CACHE) if TRAIN_EMB_CACHE.exists() else None
    if X_emb_cache is not None and len(X_emb_cache) != len(train_df):
        X_emb_cache = None

    spell_cache = np.load(TRAIN_SPELL_CACHE) if TRAIN_SPELL_CACHE.exists() else None
    if spell_cache is not None and len(spell_cache) != len(train_df):
        spell_cache = None

    if "--cv" in sys.argv:
        base_m, _ = cross_validate_baseline(train_df, alpha=10.0)
        print(
            f"Baseline 5-fold CV: MAE={base_m['mae']:.4f}, "
            f"Within-0.5={base_m['within_0_5_pct']:.1f}%, QWK={base_m['qwk']:.4f}"
        )

    artifact = fit_frozen_model(train_df, X_emb_precomputed=X_emb_cache, spell_precomputed=spell_cache)
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved frozen model ({artifact['model_version']}) to {MODEL_PATH}")


if __name__ == "__main__":
    main()
