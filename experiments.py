"""Grouped 5-fold CV accuracy experiments (never touches held-out test_ids.csv).

Order of experiments:
1. Prediction stretching away from training mean (1.0-1.4, chosen inside CV)
2. Spelling-error rate (pyspellchecker) as extra feature
3. Sentence embeddings (all-mpnet-base-v2, chunked & averaged) + Ridge & SVR, alone and blended with baseline
4. Sample weights for rare low (<=5.0) and high (>=8.0) bands

Usage:
    python experiments.py data.csv
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from spellchecker import SpellChecker

from model import (
    TEST_IDS_PATH,
    WORD_RE,
    build_combined_text,
    compute_metrics,
    cross_validate_baseline,
    extract_features_batch,
    get_or_create_split,
)

EXPERIMENTS_CSV = Path(__file__).parent / "experiments.csv"
TRAIN_EMB_CACHE = Path(__file__).parent / "train_mpnet_embeddings.npy"
TRAIN_PROMPT_EMB_CACHE = Path(__file__).parent / "train_mpnet_prompt_embeddings.npy"
TRAIN_SPELL_CACHE = Path(__file__).parent / "train_spell_rates.npy"
EXPERIMENT_SUMMARY_JSON = Path(__file__).parent / "experiments_summary.json"
LOCAL_MPNET_DIR = Path(__file__).parent / "local_mpnet_model"
MPNET_MODEL_NAME = str(LOCAL_MPNET_DIR) if LOCAL_MPNET_DIR.exists() else "sentence-transformers/all-mpnet-base-v2"


def chunk_text_by_words(text: str, chunk_words: int = 180, stride: int = 120) -> list[str]:
    """Split long essays into overlapping word chunks within transformer token limit."""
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
    st_model: SentenceTransformer,
    essays: list[str],
    tasks: list[int] | None = None,
    batch_size: int = 32,
) -> np.ndarray:
    """Embed essays in overlapping chunks and L2-normalize the mean vector per essay."""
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


def compute_spelling_error_rates(essays: list[str], prompts: list[str]) -> np.ndarray:
    """Compute fraction of alphabetic essay tokens not recognized by pyspellchecker (excluding prompt tokens)."""
    spell = SpellChecker()
    rates = np.zeros(len(essays), dtype=np.float64)
    for i, (essay, prompt) in enumerate(zip(essays, prompts)):
        prompt_words = {w.lower() for w in WORD_RE.findall(str(prompt or "")) if w.isalpha()}
        words = [w.lower() for w in WORD_RE.findall(str(essay or "")) if w.isalpha() and len(w) > 2]
        if not words:
            rates[i] = 0.0
            continue
        unknown = spell.unknown(words)
        errors = sum(1 for w in words if (w in unknown and w not in prompt_words))
        rates[i] = errors / len(words)
    return rates


def band_group_mae(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE on rounded-0.5 predictions across low (<=5), mid (5.5-7.5), high (>=8) bands."""
    y_pred_h = np.round(np.clip(y_pred, 0.0, 9.0) * 2.0) / 2.0
    groups = {
        "low_le_5": y_true <= 5.0,
        "mid_5.5_7.5": (y_true >= 5.5) & (y_true <= 7.5),
        "high_ge_8": y_true >= 8.0,
    }
    out = {}
    for gname, mask in groups.items():
        out[gname] = float(np.mean(np.abs(y_true[mask] - y_pred_h[mask]))) if np.any(mask) else float("nan")
    return out


def compute_rare_band_weights(y: np.ndarray, rare_weight: float = 2.5) -> np.ndarray:
    """Upweight rare low (<=5.0) and high (>=8.0) bands during training."""
    weights = np.ones(len(y), dtype=np.float64)
    weights[(y <= 5.0) | (y >= 8.0)] = rare_weight
    return weights


def stretch_predictions_cv(
    y: np.ndarray,
    oof_preds: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, list[float]]:
    """Select stretch factor in [1.0, 1.4] inside each fold's training set and apply to val."""
    oof_stretched = np.zeros(len(y), dtype=np.float64)
    chosen_factors: list[float] = []
    factors = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4]
    for tr_idx, val_idx in folds:
        tr_mean = float(np.mean(y[tr_idx]))
        best_f, best_f_mae = 1.0, float("inf")
        for f in factors:
            cand_tr = np.clip(tr_mean + f * (oof_preds[tr_idx] - tr_mean), 0.0, 9.0)
            m_f = compute_metrics(y[tr_idx], cand_tr)["mae"]
            if m_f < best_f_mae:
                best_f_mae = m_f
                best_f = f
        chosen_factors.append(best_f)
        oof_stretched[val_idx] = np.clip(tr_mean + best_f * (oof_preds[val_idx] - tr_mean), 0.0, 9.0)
    return oof_stretched, chosen_factors


def run_cv_tfidf_ridge(
    train_df: pd.DataFrame,
    X_num_full: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    alpha: float = 10.0,
    sample_weights_full: np.ndarray | None = None,
) -> np.ndarray:
    y = train_df["Overall"].to_numpy(dtype=np.float64)
    oof = np.zeros(len(train_df), dtype=np.float64)
    for tr_idx, val_idx in folds:
        ftr = train_df.iloc[tr_idx].reset_index(drop=True)
        fval = train_df.iloc[val_idx].reset_index(drop=True)
        tr_texts = build_combined_text(ftr)
        val_texts = build_combined_text(fval)
        wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True)
        Xw_tr, Xw_val = wv.fit_transform(tr_texts), wv.transform(val_texts)
        Xc_tr, Xc_val = cv.fit_transform(tr_texts), cv.transform(val_texts)
        sc = StandardScaler()
        Xs_tr = csr_matrix(sc.fit_transform(X_num_full[tr_idx]))
        Xs_val = csr_matrix(sc.transform(X_num_full[val_idx]))
        reg = Ridge(alpha=alpha, random_state=42)
        sw = sample_weights_full[tr_idx] if sample_weights_full is not None else None
        reg.fit(hstack([Xw_tr, Xc_tr, Xs_tr]).tocsr(), y[tr_idx], sample_weight=sw)
        oof[val_idx] = np.clip(reg.predict(hstack([Xw_val, Xc_val, Xs_val]).tocsr()), 0.0, 9.0)
    return oof


def run_cv_embeddings(
    train_df: pd.DataFrame,
    X_emb: np.ndarray,
    X_extra: np.ndarray | None,
    model_kind: str,
    folds: list[tuple[np.ndarray, np.ndarray]],
    sample_weights_full: np.ndarray | None = None,
) -> np.ndarray:
    y = train_df["Overall"].to_numpy(dtype=np.float64)
    oof = np.zeros(len(train_df), dtype=np.float64)

    for tr_idx, val_idx in folds:
        X_tr = X_emb[tr_idx]
        X_val = X_emb[val_idx]
        if X_extra is not None:
            scaler = StandardScaler()
            ex_tr = scaler.fit_transform(X_extra[tr_idx])
            ex_val = scaler.transform(X_extra[val_idx])
            X_tr = np.hstack([X_tr, ex_tr])
            X_val = np.hstack([X_val, ex_val])

        y_tr = y[tr_idx]
        sw = sample_weights_full[tr_idx] if sample_weights_full is not None else None

        if model_kind == "ridge":
            reg = RidgeCV(alphas=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]))
            reg.fit(X_tr, y_tr, sample_weight=sw)
            oof[val_idx] = reg.predict(X_val)
        elif model_kind == "svr":
            svr_scaler = StandardScaler()
            X_tr_s = svr_scaler.fit_transform(X_tr)
            X_val_s = svr_scaler.transform(X_val)
            inner_gkf = GroupKFold(n_splits=3)
            inner_groups = train_df.iloc[tr_idx]["Prompt"].to_numpy()
            best_c, best_mae = 1.0, float("inf")
            for c_val in (0.5, 1.0, 2.5, 5.0):
                inner_oof = np.zeros(len(tr_idx))
                for itr, ival in inner_gkf.split(X_tr_s, y_tr, groups=inner_groups):
                    m = SVR(kernel="rbf", C=c_val, epsilon=0.1)
                    if sw is not None:
                        m.fit(X_tr_s[itr], y_tr[itr], sample_weight=sw[itr])
                    else:
                        m.fit(X_tr_s[itr], y_tr[itr])
                    inner_oof[ival] = m.predict(X_tr_s[ival])
                mae_c = float(np.mean(np.abs(y_tr - inner_oof)))
                if mae_c < best_mae:
                    best_mae = mae_c
                    best_c = c_val
            reg = SVR(kernel="rbf", C=best_c, epsilon=0.1)
            if sw is not None:
                reg.fit(X_tr_s, y_tr, sample_weight=sw)
            else:
                reg.fit(X_tr_s, y_tr)
            oof[val_idx] = reg.predict(X_val_s)
        else:
            raise ValueError(model_kind)

    return np.clip(oof, 0.0, 9.0)


def main() -> None:
    t0 = time.time()
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data.csv")
    df = pd.read_csv(data_path)
    train_df, _ = get_or_create_split(df, TEST_IDS_PATH)
    y = train_df["Overall"].to_numpy(dtype=np.float64)

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(train_df, y, groups=train_df["Prompt"]))

    rows_log: list[dict[str, Any]] = []

    def log_exp(name: str, preds: np.ndarray, kept: bool, notes: str = "") -> dict[str, Any]:
        m = compute_metrics(y, preds)
        g_mae = band_group_mae(y, preds)
        row = {
            "name": name,
            "mae": round(m["mae"], 4),
            "within_0_5": round(m["within_0_5_pct"], 2),
            "qwk": round(m["qwk"], 4),
            "mae_continuous": round(m["mae_continuous"], 4),
            "mae_low_le_5": round(g_mae["low_le_5"], 4),
            "mae_mid_5.5_7.5": round(g_mae["mid_5.5_7.5"], 4),
            "mae_high_ge_8": round(g_mae["high_ge_8"], 4),
            "kept": kept,
            "notes": notes,
        }
        rows_log.append(row)
        print(
            f"[{name}] MAE={row['mae']:.4f} | Within-0.5={row['within_0_5']:.2f}% | "
            f"QWK={row['qwk']:.4f} | low={row['mae_low_le_5']:.3f} mid={row['mae_mid_5.5_7.5']:.3f} "
            f"high={row['mae_high_ge_8']:.3f} | kept={kept}"
        )
        return row

    # 0. Baseline
    _, oof_baseline = cross_validate_baseline(train_df, alpha=10.0)
    base_row = log_exp("exp_00_baseline_tfidf_ridge", oof_baseline, kept=True, notes="TF-IDF word+char + 18 features + Ridge(10)")

    best_name = "exp_00_baseline_tfidf_ridge"
    best_oof = oof_baseline.copy()
    best_mae = base_row["mae"]
    best_w05 = base_row["within_0_5"]
    use_spell = False
    use_stretch = False
    chosen_stretch_factors = [1.0] * 5
    use_weights = False
    model_family = "baseline"

    def qualifies(preds: np.ndarray) -> bool:
        m = compute_metrics(y, preds)
        mae_r = round(m["mae"], 4)
        w05_r = round(m["within_0_5_pct"], 2)
        return (best_mae - mae_r >= 0.02) and (w05_r >= best_w05)

    # 1. Stretch predictions away from training mean (1.0-1.4, chosen inside CV)
    oof_stretch_1, factors_1 = stretch_predictions_cv(y, best_oof, folds)
    kept_stretch = qualifies(oof_stretch_1)
    log_exp(
        "exp_01_mean_stretch",
        oof_stretch_1,
        kept=kept_stretch,
        notes=f"Stretch away from fold train mean; factors={factors_1}",
    )
    if kept_stretch:
        use_stretch = True
        chosen_stretch_factors = factors_1
        best_name = "exp_01_mean_stretch"
        best_oof = oof_stretch_1
        m_b = compute_metrics(y, best_oof)
        best_mae, best_w05 = round(m_b["mae"], 4), round(m_b["within_0_5_pct"], 2)

    # 2. Spelling-error rate (pyspellchecker)
    X_18 = extract_features_batch(train_df)
    if TRAIN_SPELL_CACHE.exists():
        spell_rates = np.load(TRAIN_SPELL_CACHE)
        if len(spell_rates) != len(train_df):
            spell_rates = None
    else:
        spell_rates = None

    if spell_rates is None:
        spell_rates = compute_spelling_error_rates(
            train_df["Essay"].astype(str).tolist(),
            train_df["Prompt"].astype(str).tolist(),
        )
        np.save(TRAIN_SPELL_CACHE, spell_rates)

    X_18_spell = np.hstack([X_18, spell_rates.reshape(-1, 1)])
    oof_base_spell = run_cv_tfidf_ridge(train_df, X_18_spell, folds, alpha=10.0)
    cand_spell = stretch_predictions_cv(y, oof_base_spell, folds)[0] if use_stretch else oof_base_spell
    kept_spell = qualifies(cand_spell)
    log_exp(
        "exp_02_spelling_rate",
        cand_spell,
        kept=kept_spell,
        notes="Added pyspellchecker error rate to baseline",
    )
    if kept_spell:
        use_spell = True
        best_name = "exp_02_spelling_rate"
        best_oof = cand_spell
        m_b = compute_metrics(y, best_oof)
        best_mae, best_w05 = round(m_b["mae"], 4), round(m_b["within_0_5_pct"], 2)

    # 3. Sentence embeddings (all-mpnet-base-v2, chunked & averaged) + Ridge (& SVR), alone and blended with baseline
    print("\nLoading/computing all-mpnet-base-v2 chunked embeddings on training pool...")
    if TRAIN_EMB_CACHE.exists() and TRAIN_PROMPT_EMB_CACHE.exists():
        X_emb = np.load(TRAIN_EMB_CACHE)
        P_emb = np.load(TRAIN_PROMPT_EMB_CACHE)
        if len(X_emb) != len(train_df):
            X_emb = None
    else:
        X_emb = None
        P_emb = None

    if X_emb is None:
        st_model = SentenceTransformer(MPNET_MODEL_NAME)
        X_emb = encode_essays_chunked(
            st_model,
            train_df["Essay"].astype(str).tolist(),
            train_df["Task_Type"].astype(int).tolist(),
        )
        P_emb = st_model.encode(
            train_df["Prompt"].astype(str).tolist(),
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        np.save(TRAIN_EMB_CACHE, X_emb)
        np.save(TRAIN_PROMPT_EMB_CACHE, P_emb)

    sem_sim = np.sum(X_emb * P_emb, axis=1, keepdims=True)
    X_extra_vec = np.hstack([X_18_spell if use_spell else X_18, sem_sim])
    base_current_oof = oof_base_spell if use_spell else oof_baseline

    oof_mpnet_ridge = run_cv_embeddings(train_df, X_emb, None, "ridge", folds)
    log_exp("exp_03a_mpnet_ridge", oof_mpnet_ridge, kept=False, notes="Chunked all-mpnet-base-v2 + RidgeCV")

    oof_mpnet_ridge_feats = run_cv_embeddings(train_df, X_emb, X_extra_vec, "ridge", folds)
    log_exp("exp_03b_mpnet_ridge_plus_feats", oof_mpnet_ridge_feats, kept=False, notes="Chunked mpnet + text features + prompt cosine sim + RidgeCV")

    oof_mpnet_svr = run_cv_embeddings(train_df, X_emb, None, "svr", folds)
    log_exp("exp_03c_mpnet_svr", oof_mpnet_svr, kept=False, notes="Chunked all-mpnet-base-v2 + RBF SVR")

    oof_mpnet_svr_feats = run_cv_embeddings(train_df, X_emb, X_extra_vec, "svr", folds)
    log_exp("exp_03d_mpnet_svr_plus_feats", oof_mpnet_svr_feats, kept=False, notes="Chunked mpnet + text features + prompt cosine sim + RBF SVR")

    blend_candidates = [
        ("exp_03e_blend_base_mpnet_ridge", 0.5 * base_current_oof + 0.5 * oof_mpnet_ridge, "50/50 baseline + mpnet Ridge"),
        ("exp_03f_blend_base_mpnet_ridge_feats", 0.5 * base_current_oof + 0.5 * oof_mpnet_ridge_feats, "50/50 baseline + mpnet_feats Ridge"),
        ("exp_03g_blend_base_mpnet_svr", 0.5 * base_current_oof + 0.5 * oof_mpnet_svr, "50/50 baseline + mpnet SVR"),
        ("exp_03h_blend_base_mpnet_svr_feats", 0.5 * base_current_oof + 0.5 * oof_mpnet_svr_feats, "50/50 baseline + mpnet_feats SVR"),
        ("exp_03i_blend_3way_base_mpnet_ridge_svr", (base_current_oof + oof_mpnet_ridge_feats + oof_mpnet_svr_feats) / 3.0, "3-way blend: baseline + mpnet_feats Ridge + mpnet_feats SVR"),
    ]
    all_exp3 = [
        ("exp_03a_mpnet_ridge", oof_mpnet_ridge),
        ("exp_03b_mpnet_ridge_plus_feats", oof_mpnet_ridge_feats),
        ("exp_03c_mpnet_svr", oof_mpnet_svr),
        ("exp_03d_mpnet_svr_plus_feats", oof_mpnet_svr_feats),
    ] + [(n, p) for n, p, _ in blend_candidates]

    for cname, coof, cnote in blend_candidates:
        log_exp(cname, coof, kept=False, notes=cnote)

    # Pick lowest-MAE qualifying candidate from Exp 3
    best_e3_name, best_e3_oof, best_e3_mae = None, None, float("inf")
    for cname, coof in all_exp3:
        cand = stretch_predictions_cv(y, coof, folds)[0] if use_stretch else coof
        cm = compute_metrics(y, cand)
        if qualifies(cand) and cm["mae"] < best_e3_mae:
            best_e3_mae = cm["mae"]
            best_e3_name = cname
            best_e3_oof = cand

    if best_e3_oof is not None:
        best_name = str(best_e3_name)
        model_family = best_name
        best_oof = best_e3_oof
        m_b = compute_metrics(y, best_oof)
        best_mae, best_w05 = round(m_b["mae"], 4), round(m_b["within_0_5_pct"], 2)
        for r in rows_log:
            if r["name"] == best_name:
                r["kept"] = True
                r["notes"] += " [ACCEPTED]"
        print(f"--> KEPT Exp 3 winner: {best_name} (MAE={best_mae:.4f}, Within-0.5={best_w05:.2f}%)")

        # Also test stretch AFTER adding embeddings if stretch wasn't already kept
        if not use_stretch:
            oof_str_post, factors_post = stretch_predictions_cv(y, best_oof, folds)
            kept_str_post = qualifies(oof_str_post)
            log_exp(
                "exp_03_post_stretch",
                oof_str_post,
                kept=kept_str_post,
                notes=f"Stretch applied to Exp 3 winner; factors={factors_post}",
            )
            if kept_str_post:
                use_stretch = True
                chosen_stretch_factors = factors_post
                best_name = f"{best_name}+stretch"
                best_oof = oof_str_post
                m_b = compute_metrics(y, best_oof)
                best_mae, best_w05 = round(m_b["mae"], 4), round(m_b["within_0_5_pct"], 2)

    # 4. Sample weights for rare low (<=5) and high (>=8) bands
    sw_full = compute_rare_band_weights(y, rare_weight=2.5)
    X_num_curr = X_18_spell if use_spell else X_18
    oof_base_w = run_cv_tfidf_ridge(train_df, X_num_curr, folds, alpha=10.0, sample_weights_full=sw_full)
    oof_ridge_w = run_cv_embeddings(train_df, X_emb, X_extra_vec, "ridge", folds, sample_weights_full=sw_full)
    oof_svr_w = run_cv_embeddings(train_df, X_emb, X_extra_vec, "svr", folds, sample_weights_full=sw_full)

    if model_family == "baseline":
        cand4_raw = oof_base_w
    elif model_family == "exp_03a_mpnet_ridge":
        cand4_raw = run_cv_embeddings(train_df, X_emb, None, "ridge", folds, sample_weights_full=sw_full)
    elif model_family == "exp_03b_mpnet_ridge_plus_feats":
        cand4_raw = oof_ridge_w
    elif model_family == "exp_03c_mpnet_svr":
        cand4_raw = run_cv_embeddings(train_df, X_emb, None, "svr", folds, sample_weights_full=sw_full)
    elif model_family == "exp_03d_mpnet_svr_plus_feats":
        cand4_raw = oof_svr_w
    elif model_family == "exp_03e_blend_base_mpnet_ridge":
        cand4_raw = 0.5 * oof_base_w + 0.5 * run_cv_embeddings(train_df, X_emb, None, "ridge", folds, sample_weights_full=sw_full)
    elif model_family == "exp_03f_blend_base_mpnet_ridge_feats":
        cand4_raw = 0.5 * oof_base_w + 0.5 * oof_ridge_w
    elif model_family == "exp_03g_blend_base_mpnet_svr":
        cand4_raw = 0.5 * oof_base_w + 0.5 * run_cv_embeddings(train_df, X_emb, None, "svr", folds, sample_weights_full=sw_full)
    elif model_family == "exp_03h_blend_base_mpnet_svr_feats":
        cand4_raw = 0.5 * oof_base_w + 0.5 * oof_svr_w
    else:
        cand4_raw = (oof_base_w + oof_ridge_w + oof_svr_w) / 3.0

    cand4_oof = stretch_predictions_cv(y, cand4_raw, folds)[0] if use_stretch else cand4_raw
    kept_weights = qualifies(cand4_oof)
    log_exp(
        "exp_04_rare_band_weights",
        cand4_oof,
        kept=kept_weights,
        notes="2.5x sample weight on bands <=5.0 and >=8.0",
    )
    if kept_weights:
        use_weights = True
        best_name = f"{best_name}+rare_weights"
        best_oof = cand4_oof

    pd.DataFrame(rows_log).to_csv(EXPERIMENTS_CSV, index=False)

    summary = {
        "best_model_name": best_name,
        "model_family": model_family,
        "best_cv_metrics": compute_metrics(y, best_oof),
        "best_band_group_mae": band_group_mae(y, best_oof),
        "baseline_band_group_mae": band_group_mae(y, oof_baseline),
        "use_spell_feature": use_spell,
        "use_stretch": use_stretch,
        "stretch_factor_median": float(np.median(chosen_stretch_factors)) if use_stretch else 1.0,
        "use_rare_weights": use_weights,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(EXPERIMENT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved experiments to", EXPERIMENTS_CSV)
    print("Winner summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
