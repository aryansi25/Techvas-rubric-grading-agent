"""Phase 1 Experiments: Fix Tail Compression under strict Phase 0 protocol.

Tests one at a time on all 1,265 rows (3 seeds x 5 folds GroupKFold by Prompt):
  1.1a Inverse-frequency sample weights (sqrt-smoothed) in Ridge / RidgeCV / HGB
  1.1b Ordinal cumulative-logit & 13-class multinomial classifier (expected value over probs)
  1.1c Per-task Isotonic calibration (T1 & T2 separately, min_samples=150 guard)
  1.1d Stacking meta-learner (RidgeCV on inner-OOF branch preds + task_type + word_count)

Acceptance rules:
  - Paired prompt-clustered bootstrap 95% CI for MAE improvement vs active v2 must exclude 0.
  - Reject anything that hurts mid (5.5-7.5) MAE by > 0.02 vs active v2.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from experiments import (
    SEEDS,
    apply_oof_isotonic_fold,
    fit_predict_mpnet_fold,
    fit_predict_tfidf_fold,
    load_or_build_all_caches,
    summarize_candidate,
)
from model import TEST_IDS_PATH, build_combined_text

BAND_CLASSES = np.array([3.0 + 0.5 * i for i in range(13)], dtype=np.float64)
PHASE1_SUMMARY_JSON = Path(__file__).parent / "experiments_phase1_summary.json"
PHASE1_CSV = Path(__file__).parent / "experiments_phase1.csv"


def compute_sqrt_inv_freq_weights(y: np.ndarray) -> np.ndarray:
    """Sqrt-smoothed inverse-frequency sample weights normalized to mean 1.0."""
    bins = np.round(y * 2.0).astype(int)
    uniq, counts = np.unique(bins, return_counts=True)
    count_map = dict(zip(uniq.tolist(), counts.tolist()))
    n_total = len(y)
    k_bins = len(uniq)
    raw_w = np.array(
        [np.sqrt(n_total / (k_bins * count_map[int(b)])) for b in bins],
        dtype=np.float64,
    )
    return raw_w / np.mean(raw_w)


def fit_predict_tfidf_weighted(
    texts: list[str],
    X_num: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    sample_weight: np.ndarray | None = None,
    alpha: float = 10.0,
) -> np.ndarray:
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True)
    tr_t = [texts[i] for i in tr_idx]
    va_t = [texts[i] for i in val_idx]
    sc = StandardScaler()
    X_tr = hstack([wv.fit_transform(tr_t), cv.fit_transform(tr_t), csr_matrix(sc.fit_transform(X_num[tr_idx]))]).tocsr()
    X_va = hstack([wv.transform(va_t), cv.transform(va_t), csr_matrix(sc.transform(X_num[val_idx]))]).tocsr()
    reg = Ridge(alpha=alpha, random_state=42)
    reg.fit(X_tr, y[tr_idx], sample_weight=sample_weight)
    return np.clip(reg.predict(X_va), 0.0, 9.0)


def fit_predict_mpnet_weighted(
    X_emb: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    reg = RidgeCV(alphas=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]))
    reg.fit(X_emb[tr_idx], y[tr_idx], sample_weight=sample_weight)
    return np.clip(reg.predict(X_emb[val_idx]), 0.0, 9.0)


def fit_predict_hgb_fold(
    X_emb: np.ndarray,
    X_num: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
) -> np.ndarray:
    svd = TruncatedSVD(n_components=32, random_state=42)
    pca_tr = svd.fit_transform(X_emb[tr_idx])
    pca_va = svd.transform(X_emb[val_idx])
    hgb = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.03,
        max_depth=4,
        min_samples_leaf=20,
        l2_regularization=2.0,
        random_state=seed,
    )
    hgb.fit(np.hstack([X_num[tr_idx], pca_tr]), y[tr_idx], sample_weight=sample_weight)
    return np.clip(hgb.predict(np.hstack([X_num[val_idx], pca_va])), 0.0, 9.0)


def compute_inner_oof_and_models_for_fold(
    texts: list[str],
    X_emb: np.ndarray,
    X_num_uk: np.ndarray,
    y: np.ndarray,
    tasks: np.ndarray,
    word_counts: np.ndarray,
    groups: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    val_uk_tf: np.ndarray,
    val_mp: np.ndarray,
    seed: int,
) -> dict[str, np.ndarray]:
    """Compute inner-OOF once per outer fold and run ordinal, multiclass, and stackers."""
    inner_gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
    in_tf = np.zeros(len(tr_idx), dtype=np.float64)
    in_mp = np.zeros(len(tr_idx), dtype=np.float64)
    in_hg = np.zeros(len(tr_idx), dtype=np.float64)

    for itr, ival in inner_gkf.split(np.zeros(len(tr_idx)), y[tr_idx], groups=groups[tr_idx]):
        abs_tr, abs_val = tr_idx[itr], tr_idx[ival]
        in_tf[ival] = fit_predict_tfidf_fold(texts, X_num_uk, y, abs_tr, abs_val)
        in_mp[ival] = fit_predict_mpnet_fold(X_emb, y, abs_tr, abs_val)
        in_hg[ival] = fit_predict_hgb_fold(X_emb, X_num_uk, y, abs_tr, abs_val, seed=seed)

    val_hg = fit_predict_hgb_fold(X_emb, X_num_uk, y, tr_idx, val_idx, seed=seed)

    # 1) Ordinal cumulative-logit & 13-class multinomial classifiers
    sc = StandardScaler()
    Xn_tr = sc.fit_transform(X_num_uk[tr_idx])
    Xn_va = sc.transform(X_num_uk[val_idx])
    tf_sc = StandardScaler()
    tf_tr_s = tf_sc.fit_transform(in_tf.reshape(-1, 1))
    tf_va_s = tf_sc.transform(val_uk_tf.reshape(-1, 1))

    X_cls_tr = np.hstack([X_emb[tr_idx], Xn_tr, tf_tr_s])
    X_cls_va = np.hstack([X_emb[val_idx], Xn_va, tf_va_s])
    y_tr = y[tr_idx]

    thresholds = BAND_CLASSES[1:]
    n_val = len(val_idx)
    p_ge = np.zeros((n_val, len(thresholds)), dtype=np.float64)
    for k, thr in enumerate(thresholds):
        y_bin = (y_tr >= thr - 1e-6).astype(int)
        if np.all(y_bin == 1):
            p_ge[:, k] = 1.0
        elif np.all(y_bin == 0):
            p_ge[:, k] = 0.0
        else:
            clf = LogisticRegression(alpha=2.0, max_iter=1000, random_state=seed)
            clf.fit(X_cls_tr, y_bin)
            p_ge[:, k] = clf.predict_proba(X_cls_va)[:, 1]

    for k in range(1, len(thresholds)):
        p_ge[:, k] = np.minimum(p_ge[:, k - 1], p_ge[:, k])

    probs_ord = np.zeros((n_val, len(BAND_CLASSES)), dtype=np.float64)
    probs_ord[:, 0] = np.clip(1.0 - p_ge[:, 0], 0.0, 1.0)
    for k in range(1, len(BAND_CLASSES) - 1):
        probs_ord[:, k] = np.clip(p_ge[:, k - 1] - p_ge[:, k], 0.0, 1.0)
    probs_ord[:, -1] = np.clip(p_ge[:, -1], 0.0, 1.0)
    probs_ord /= np.maximum(probs_ord.sum(axis=1, keepdims=True), 1e-12)
    pred_ord = np.clip(probs_ord @ BAND_CLASSES, 0.0, 9.0)

    y_cls_idx = np.round((y_tr - 3.0) * 2.0).astype(int)
    clf_mc = LogisticRegression(alpha=2.0, max_iter=1000, random_state=seed)
    clf_mc.fit(X_cls_tr, y_cls_idx)
    probs_mc = clf_mc.predict_proba(X_cls_va)
    present_bands = np.array([BAND_CLASSES[int(c)] for c in clf_mc.classes_], dtype=np.float64)
    pred_mc = np.clip(probs_mc @ present_bands, 0.0, 9.0)

    # 2) Stacking meta-learners (2-branch and 3-branch)
    M2_tr = np.column_stack([in_tf, in_mp, tasks[tr_idx], np.log1p(word_counts[tr_idx])])
    M2_va = np.column_stack([val_uk_tf, val_mp, tasks[val_idx], np.log1p(word_counts[val_idx])])
    sc_m2 = StandardScaler()
    meta2 = RidgeCV(alphas=np.array([0.1, 0.5, 1.0, 5.0, 10.0, 25.0, 50.0]))
    meta2.fit(sc_m2.fit_transform(M2_tr), y_tr)
    pred_st2 = np.clip(meta2.predict(sc_m2.transform(M2_va)), 0.0, 9.0)

    M3_tr = np.column_stack([in_tf, in_mp, in_hg, tasks[tr_idx], np.log1p(word_counts[tr_idx])])
    M3_va = np.column_stack([val_uk_tf, val_mp, val_hg, tasks[val_idx], np.log1p(word_counts[val_idx])])
    sc_m3 = StandardScaler()
    meta3 = RidgeCV(alphas=np.array([0.1, 0.5, 1.0, 5.0, 10.0, 25.0, 50.0]))
    meta3.fit(sc_m3.fit_transform(M3_tr), y_tr)
    pred_st3 = np.clip(meta3.predict(sc_m3.transform(M3_va)), 0.0, 9.0)

    return {
        "ord": pred_ord,
        "mc": pred_mc,
        "st2": pred_st2,
        "st3": pred_st3,
    }


def apply_per_task_isotonic_fold(
    raw_preds: np.ndarray,
    y: np.ndarray,
    tasks: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    min_samples: int = 150,
) -> np.ndarray:
    cal = np.zeros(len(y), dtype=np.float64)
    for tr_idx, val_idx in folds:
        global_iso = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip")
        global_iso.fit(raw_preds[tr_idx], y[tr_idx])
        for t_val in (1, 2):
            tr_m = tr_idx[tasks[tr_idx] == t_val]
            va_m = val_idx[tasks[val_idx] == t_val]
            if len(va_m) == 0:
                continue
            if len(tr_m) >= min_samples:
                iso_t = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip")
                iso_t.fit(raw_preds[tr_m], y[tr_m])
                cal[va_m] = iso_t.predict(raw_preds[va_m])
            else:
                cal[va_m] = global_iso.predict(raw_preds[va_m])
    return cal


def main() -> None:
    t0 = time.time()
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data.csv")
    df = pd.read_csv(data_path)
    y = df["Overall"].to_numpy(dtype=np.float64)
    tasks = df["Task_Type"].astype(int).to_numpy()
    groups = df["Prompt"].to_numpy()
    texts = build_combined_text(df)

    caches = load_or_build_all_caches(df)
    X_emb = caches["X_emb"]
    X_18 = caches["X_18"]
    spell_v2 = caches["spell_v2"]
    grammar = caches["grammar"]
    word_counts = X_18[:, 0]

    X_num_v2 = np.hstack([X_18, spell_v2.reshape(-1, 1), grammar.reshape(-1, 1)])
    X_num_uk = np.hstack([X_18, spell_v2.reshape(-1, 1)])

    test_ids = set(pd.read_csv(TEST_IDS_PATH)["Essay_ID"].astype(str))
    is_test = df["Essay_ID"].astype(str).isin(test_ids).to_numpy()
    tr_hold_idx = np.where(~is_test)[0]
    te_hold_idx = np.where(is_test)[0]

    cand_keys = [
        "v2_active_baseline",
        "p1a_invfreq_blend_raw",
        "p1a_invfreq_blend_iso",
        "p1a_invfreq_hgb_iso",
        "p1b_ordinal_cumlogit",
        "p1b_multiclass_13",
        "p1b_blend_cumlogit_iso",
        "p1c_per_task_isotonic",
        "p1d_stack_2br_raw",
        "p1d_stack_2br_iso",
        "p1d_stack_3br_iso",
    ]
    preds: dict[str, dict[int, np.ndarray]] = {k: {} for k in cand_keys}

    for seed in SEEDS:
        print(f"Running Phase 1 Seed {seed}...", flush=True)
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(gkf.split(df, y, groups=groups))

        oof_v2_tf = np.zeros(len(df))
        oof_uk_tf = np.zeros(len(df))
        oof_mp = np.zeros(len(df))
        oof_w_tf = np.zeros(len(df))
        oof_w_mp = np.zeros(len(df))
        oof_w_hg = np.zeros(len(df))
        oof_ord = np.zeros(len(df))
        oof_mc = np.zeros(len(df))
        oof_st2 = np.zeros(len(df))
        oof_st3 = np.zeros(len(df))

        for tr_idx, val_idx in folds:
            oof_v2_tf[val_idx] = fit_predict_tfidf_fold(texts, X_num_v2, y, tr_idx, val_idx)
            val_uk_tf = fit_predict_tfidf_fold(texts, X_num_uk, y, tr_idx, val_idx)
            val_mp = fit_predict_mpnet_fold(X_emb, y, tr_idx, val_idx)
            oof_uk_tf[val_idx] = val_uk_tf
            oof_mp[val_idx] = val_mp

            sw_tr = compute_sqrt_inv_freq_weights(y[tr_idx])
            oof_w_tf[val_idx] = fit_predict_tfidf_weighted(texts, X_num_uk, y, tr_idx, val_idx, sample_weight=sw_tr)
            oof_w_mp[val_idx] = fit_predict_mpnet_weighted(X_emb, y, tr_idx, val_idx, sample_weight=sw_tr)
            oof_w_hg[val_idx] = fit_predict_hgb_fold(X_emb, X_num_uk, y, tr_idx, val_idx, sample_weight=sw_tr, seed=seed)

            inner_res = compute_inner_oof_and_models_for_fold(
                texts, X_emb, X_num_uk, y, tasks, word_counts, groups,
                tr_idx, val_idx, val_uk_tf, val_mp, seed=seed,
            )
            oof_ord[val_idx] = inner_res["ord"]
            oof_mc[val_idx] = inner_res["mc"]
            oof_st2[val_idx] = inner_res["st2"]
            oof_st3[val_idx] = inner_res["st3"]

        raw_v2 = 0.6 * oof_v2_tf + 0.4 * oof_mp
        raw_uk = 0.6 * oof_uk_tf + 0.4 * oof_mp
        raw_inv = 0.6 * oof_w_tf + 0.4 * oof_w_mp
        raw_inv_hgb = 0.50 * oof_w_tf + 0.35 * oof_w_mp + 0.15 * oof_w_hg
        raw_blend_ord = 0.50 * raw_uk + 0.50 * oof_ord

        preds["v2_active_baseline"][seed] = apply_oof_isotonic_fold(raw_v2, y, folds)
        preds["p1a_invfreq_blend_raw"][seed] = raw_inv
        preds["p1a_invfreq_blend_iso"][seed] = apply_oof_isotonic_fold(raw_inv, y, folds)
        preds["p1a_invfreq_hgb_iso"][seed] = apply_oof_isotonic_fold(raw_inv_hgb, y, folds)
        preds["p1b_ordinal_cumlogit"][seed] = oof_ord
        preds["p1b_multiclass_13"][seed] = oof_mc
        preds["p1b_blend_cumlogit_iso"][seed] = apply_oof_isotonic_fold(raw_blend_ord, y, folds)
        preds["p1c_per_task_isotonic"][seed] = apply_per_task_isotonic_fold(raw_v2, y, tasks, folds, min_samples=150)
        preds["p1d_stack_2br_raw"][seed] = oof_st2
        preds["p1d_stack_2br_iso"][seed] = apply_oof_isotonic_fold(oof_st2, y, folds)
        preds["p1d_stack_3br_iso"][seed] = apply_oof_isotonic_fold(oof_st3, y, folds)

    # Extra reported fold (1,066 -> 199)
    print("Computing extra reported holdout fold (n=199)...", flush=True)
    gkf_hold = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    hold_folds = list(gkf_hold.split(df.iloc[tr_hold_idx], y[tr_hold_idx], groups=groups[tr_hold_idx]))
    ex_v2_tf = fit_predict_tfidf_fold(texts, X_num_v2, y, tr_hold_idx, te_hold_idx)
    ex_uk_tf = fit_predict_tfidf_fold(texts, X_num_uk, y, tr_hold_idx, te_hold_idx)
    ex_mp = fit_predict_mpnet_fold(X_emb, y, tr_hold_idx, te_hold_idx)
    sw_hold = compute_sqrt_inv_freq_weights(y[tr_hold_idx])
    ex_w_tf = fit_predict_tfidf_weighted(texts, X_num_uk, y, tr_hold_idx, te_hold_idx, sample_weight=sw_hold)
    ex_w_mp = fit_predict_mpnet_weighted(X_emb, y, tr_hold_idx, te_hold_idx, sample_weight=sw_hold)
    ex_w_hg = fit_predict_hgb_fold(X_emb, X_num_uk, y, tr_hold_idx, te_hold_idx, sample_weight=sw_hold, seed=42)
    ex_inner = compute_inner_oof_and_models_for_fold(
        texts, X_emb, X_num_uk, y, tasks, word_counts, groups,
        tr_hold_idx, te_hold_idx, ex_uk_tf, ex_mp, seed=42,
    )

    hold_raw_v2 = np.zeros(len(tr_hold_idx))
    hold_raw_inv = np.zeros(len(tr_hold_idx))
    hold_raw_invh = np.zeros(len(tr_hold_idx))
    hold_raw_bord = np.zeros(len(tr_hold_idx))
    hold_raw_st2 = np.zeros(len(tr_hold_idx))
    hold_raw_st3 = np.zeros(len(tr_hold_idx))
    for itr, ival in hold_folds:
        atr, ava = tr_hold_idx[itr], tr_hold_idx[ival]
        hv2_tf = fit_predict_tfidf_fold(texts, X_num_v2, y, atr, ava)
        huk_tf = fit_predict_tfidf_fold(texts, X_num_uk, y, atr, ava)
        h_mp = fit_predict_mpnet_fold(X_emb, y, atr, ava)
        sw_i = compute_sqrt_inv_freq_weights(y[atr])
        hwt = fit_predict_tfidf_weighted(texts, X_num_uk, y, atr, ava, sample_weight=sw_i)
        hwm = fit_predict_mpnet_weighted(X_emb, y, atr, ava, sample_weight=sw_i)
        hwh = fit_predict_hgb_fold(X_emb, X_num_uk, y, atr, ava, sample_weight=sw_i, seed=42)
        h_inner = compute_inner_oof_and_models_for_fold(
            texts, X_emb, X_num_uk, y, tasks, word_counts, groups,
            atr, ava, huk_tf, h_mp, seed=42,
        )
        hold_raw_v2[ival] = 0.6 * hv2_tf + 0.4 * h_mp
        hold_raw_inv[ival] = 0.6 * hwt + 0.4 * hwm
        hold_raw_invh[ival] = 0.5 * hwt + 0.35 * hwm + 0.15 * hwh
        hold_raw_bord[ival] = 0.5 * (0.6 * huk_tf + 0.4 * h_mp) + 0.5 * h_inner["ord"]
        hold_raw_st2[ival] = h_inner["st2"]
        hold_raw_st3[ival] = h_inner["st3"]

    def _fit_iso_pred(tr_raw, te_raw):
        return IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(tr_raw, y[tr_hold_idx]).predict(te_raw)

    ex_raw_v2 = 0.6 * ex_v2_tf + 0.4 * ex_mp
    ex_raw_uk = 0.6 * ex_uk_tf + 0.4 * ex_mp
    ex_raw_inv = 0.6 * ex_w_tf + 0.4 * ex_w_mp
    ex_raw_invh = 0.5 * ex_w_tf + 0.35 * ex_w_mp + 0.15 * ex_w_hg
    ex_raw_bord = 0.5 * ex_raw_uk + 0.5 * ex_inner["ord"]

    ex_per_task_iso = np.zeros(len(te_hold_idx))
    for t_val in (1, 2):
        m_tr = tasks[tr_hold_idx] == t_val
        m_te = tasks[te_hold_idx] == t_val
        ex_per_task_iso[m_te] = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(
            hold_raw_v2[m_tr], y[tr_hold_idx][m_tr]
        ).predict(ex_raw_v2[m_te])

    extra_map = {
        "v2_active_baseline": _fit_iso_pred(hold_raw_v2, ex_raw_v2),
        "p1a_invfreq_blend_raw": ex_raw_inv,
        "p1a_invfreq_blend_iso": _fit_iso_pred(hold_raw_inv, ex_raw_inv),
        "p1a_invfreq_hgb_iso": _fit_iso_pred(hold_raw_invh, ex_raw_invh),
        "p1b_ordinal_cumlogit": ex_inner["ord"],
        "p1b_multiclass_13": ex_inner["mc"],
        "p1b_blend_cumlogit_iso": _fit_iso_pred(hold_raw_bord, ex_raw_bord),
        "p1c_per_task_isotonic": ex_per_task_iso,
        "p1d_stack_2br_raw": ex_inner["st2"],
        "p1d_stack_2br_iso": _fit_iso_pred(hold_raw_st2, ex_inner["st2"]),
        "p1d_stack_3br_iso": _fit_iso_pred(hold_raw_st3, ex_inner["st3"]),
    }

    notes_map = {
        "v2_active_baseline": "Active v2: 0.6 TFIDF(UK+gram) + 0.4 MPNet + global Isotonic",
        "p1a_invfreq_blend_raw": "Sqrt inv-freq sample weights in Ridge/RidgeCV (no isotonic)",
        "p1a_invfreq_blend_iso": "Sqrt inv-freq sample weights + OOF Isotonic",
        "p1a_invfreq_hgb_iso": "Sqrt inv-freq (0.50 TFIDF + 0.35 MPNet + 0.15 HGB) + OOF Isotonic",
        "p1b_ordinal_cumlogit": "12 cumulative-logit LogisticRegression classifiers (expected value)",
        "p1b_multiclass_13": "13-class multinomial LogisticRegression (expected value)",
        "p1b_blend_cumlogit_iso": "50/50 (0.6 TFIDF_uk + 0.4 MPNet) + cumulative-logit + OOF Isotonic",
        "p1c_per_task_isotonic": "Per-task (T1/T2 separate, min=150) OOF Isotonic on v2 raw blend",
        "p1d_stack_2br_raw": "RidgeCV stacker on inner-OOF (TFIDF_uk, MPNet, task, log_wc)",
        "p1d_stack_2br_iso": "RidgeCV 2-branch stacker + OOF Isotonic",
        "p1d_stack_3br_iso": "RidgeCV 3-branch (+HGB) stacker + OOF Isotonic",
    }

    ref_by_seed = preds["v2_active_baseline"]
    summaries = []
    for k in cand_keys:
        s_row = summarize_candidate(k, y, tasks, groups, preds[k], ref_by_seed, extra_map[k], is_test, notes=notes_map[k])
        summaries.append(s_row)

    v2_mid_mae = summaries[0]["mid_mae"]
    for s in summaries:
        ci = s["vs_v2_ci"]
        mid_ok = s["mid_mae"] <= v2_mid_mae + 0.02
        s["mid_mae_guard_ok"] = bool(mid_ok)
        s["accepted"] = bool(ci["mae_excludes_zero"] and mid_ok)

    out_rows = []
    for s in summaries:
        flat = {k: v for k, v in s.items() if k not in ("vs_v2_ci", "extra_test_ids_fold")}
        flat["mae_imp_vs_v2"] = s["vs_v2_ci"]["mae_imp_mean"]
        flat["mae_ci95_vs_v2"] = str(s["vs_v2_ci"]["mae_imp_ci95"])
        flat["qwk_imp_vs_v2"] = s["vs_v2_ci"]["qwk_imp_mean"]
        flat["qwk_ci95_vs_v2"] = str(s["vs_v2_ci"]["qwk_imp_ci95"])
        flat["excludes_zero"] = s["vs_v2_ci"]["mae_excludes_zero"]
        flat["extra_fold_mae"] = s["extra_test_ids_fold"]["mae"]
        flat["extra_fold_qwk"] = s["extra_test_ids_fold"]["qwk"]
        out_rows.append(flat)
    pd.DataFrame(out_rows).to_csv(PHASE1_CSV, index=False)

    with open(PHASE1_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "protocol": "Phase 1 | Merged 1,265 rows | 3x5 GroupKFold | mid_mae_guard <= v2_mid + 0.02",
                "v2_mid_mae": v2_mid_mae,
                "summaries": summaries,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            f,
            indent=2,
        )

    print(f"\n=== PHASE 1: TAIL COMPRESSION 3x5 GROUPKFOLD RESULTS (1,265 rows, {time.time()-t0:.1f}s) ===")
    for s in summaries:
        ci = s["vs_v2_ci"]
        print(
            f"{s['experiment']:24s} | MAE={s['mae']:.4f} | W0.5={s['within_0_5']:.2f}% | QWK={s['qwk']:.4f} | "
            f"low={s['low_mae']:.3f}/{s['low_qwk']:.3f} mid={s['mid_mae']:.3f}/{s['mid_qwk']:.3f} high={s['high_mae']:.3f}/{s['high_qwk']:.3f} | "
            f"dMAE={ci['mae_imp_mean']:+.4f} {ci['mae_imp_ci95']} | mid_ok={s['mid_mae_guard_ok']} | acc={s['accepted']}"
        )


if __name__ == "__main__":
    main()
