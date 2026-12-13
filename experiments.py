"""Phase 0+ Evaluation Hygiene & Ablation Harness.

Protocol:
- Merges train+test (1,265 rows) and uses repeated GroupKFold by Prompt (3 seeds x 5 folds)
  as the ONLY model/feature selection mechanism.
- Reports test_ids.csv (n=199) strictly as one extra reported holdout fold, NEVER as a selector.
- Reports MAE, within-0.5, QWK, per-task (T1/T2), per-band-group (<=5, 5.5-7.5, >=8) MAE & QWK,
  plus prompt-clustered paired bootstrap 95% CIs vs active v2.
- Fixes v1 vs v2 spelling ablation bug using real compute_spelling_rates_v1_batch.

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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from model import (
    TEST_IDS_PATH,
    build_combined_text,
    compute_grammar_heuristic_rate,
    compute_metrics,
    compute_spelling_rates_batch,
    compute_spelling_rates_v1_batch,
    encode_essays_chunked,
    extract_features_batch,
    round_to_half_band,
)

EXPERIMENTS_CSV = Path(__file__).parent / "experiments.csv"
EXPERIMENT_SUMMARY_JSON = Path(__file__).parent / "experiments_phase0_summary.json"
TRAIN_EMB_CACHE = Path(__file__).parent / "train_mpnet_embeddings.npy"
ALL_EMB_CACHE = Path(__file__).parent / "all_1265_mpnet_embeddings.npy"
ALL_SPELL_V1_CACHE = Path(__file__).parent / "all_1265_spell_v1_rates.npy"
ALL_SPELL_V2_CACHE = Path(__file__).parent / "all_1265_spell_v2_rates.npy"
ALL_GRAMMAR_CACHE = Path(__file__).parent / "all_1265_grammar_rates.npy"

SEEDS = [42, 101, 2026]


def eval_full_metrics(y_true: np.ndarray, y_pred: np.ndarray, tasks: np.ndarray) -> dict[str, float]:
    """Compute overall, per-task (T1/T2), and per-band-group (low/mid/high) metrics."""
    overall = compute_metrics(y_true, y_pred)
    t1_mask = tasks == 1
    t2_mask = tasks == 2
    t1 = compute_metrics(y_true[t1_mask], y_pred[t1_mask])
    t2 = compute_metrics(y_true[t2_mask], y_pred[t2_mask])

    low_m = y_true <= 5.0
    mid_m = (y_true >= 5.5) & (y_true <= 7.5)
    high_m = y_true >= 8.0
    low = compute_metrics(y_true[low_m], y_pred[low_m]) if np.any(low_m) else {"mae": float("nan"), "qwk": float("nan"), "within_0_5_pct": float("nan")}
    mid = compute_metrics(y_true[mid_m], y_pred[mid_m]) if np.any(mid_m) else {"mae": float("nan"), "qwk": float("nan"), "within_0_5_pct": float("nan")}
    high = compute_metrics(y_true[high_m], y_pred[high_m]) if np.any(high_m) else {"mae": float("nan"), "qwk": float("nan"), "within_0_5_pct": float("nan")}

    return {
        "mae": round(overall["mae"], 4),
        "within_0_5": round(overall["within_0_5_pct"], 2),
        "qwk": round(overall["qwk"], 4),
        "mae_continuous": round(overall["mae_continuous"], 4),
        "t1_mae": round(t1["mae"], 4),
        "t1_within_0_5": round(t1["within_0_5_pct"], 2),
        "t1_qwk": round(t1["qwk"], 4),
        "t2_mae": round(t2["mae"], 4),
        "t2_within_0_5": round(t2["within_0_5_pct"], 2),
        "t2_qwk": round(t2["qwk"], 4),
        "low_mae": round(low["mae"], 4),
        "low_qwk": round(low["qwk"], 4),
        "mid_mae": round(mid["mae"], 4),
        "mid_qwk": round(mid["qwk"], 4),
        "high_mae": round(high["mae"], 4),
        "high_qwk": round(high["qwk"], 4),
    }


def paired_cluster_bootstrap_ci(
    y_true: np.ndarray,
    preds_cand_by_seed: dict[int, np.ndarray],
    preds_ref_by_seed: dict[int, np.ndarray],
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Prompt-clustered paired bootstrap 95% CI for improvement over reference (MAE_ref - MAE_cand)."""
    seeds = sorted(preds_cand_by_seed.keys())
    err_cand = np.mean(
        [np.abs(y_true - round_to_half_band(preds_cand_by_seed[s])) for s in seeds],
        axis=0,
    )
    err_ref = np.mean(
        [np.abs(y_true - round_to_half_band(preds_ref_by_seed[s])) for s in seeds],
        axis=0,
    )
    diff_per_row = err_ref - err_cand  # positive = candidate has lower MAE

    unique_prompts, inv = np.unique(groups, return_inverse=True)
    cluster_indices = [np.where(inv == k)[0] for k in range(len(unique_prompts))]
    n_clusters = len(cluster_indices)

    # Precompute cluster sums & lengths for fast MAE bootstrap
    cl_diffs = np.array([float(np.sum(diff_per_row[idx])) for idx in cluster_indices], dtype=np.float64)
    cl_counts = np.array([len(idx) for idx in cluster_indices], dtype=np.float64)

    rng = np.random.default_rng(seed)
    boot_mae_imp = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        boot_mae_imp[b] = float(np.sum(cl_diffs[pick]) / np.sum(cl_counts[pick]))

    # Paired bootstrap for QWK improvement using first seed (or averaged per-seed QWK across smaller B=500)
    boot_qwk_imp = np.zeros(500, dtype=np.float64)
    for b in range(500):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        idx_all = np.concatenate([cluster_indices[k] for k in pick])
        q_diffs = []
        for s in seeds:
            qc = compute_metrics(y_true[idx_all], preds_cand_by_seed[s][idx_all])["qwk"]
            qr = compute_metrics(y_true[idx_all], preds_ref_by_seed[s][idx_all])["qwk"]
            q_diffs.append(qc - qr)
        boot_qwk_imp[b] = float(np.mean(q_diffs))

    mae_imp = float(np.mean(diff_per_row))
    mae_lo, mae_hi = float(np.percentile(boot_mae_imp, 2.5)), float(np.percentile(boot_mae_imp, 97.5))
    qwk_imp = float(
        np.mean([
            compute_metrics(y_true, preds_cand_by_seed[s])["qwk"]
            - compute_metrics(y_true, preds_ref_by_seed[s])["qwk"]
            for s in seeds
        ])
    )
    qwk_lo, qwk_hi = float(np.percentile(boot_qwk_imp, 2.5)), float(np.percentile(boot_qwk_imp, 97.5))

    return {
        "mae_imp_mean": round(mae_imp, 4),
        "mae_imp_ci95": [round(mae_lo, 4), round(mae_hi, 4)],
        "mae_excludes_zero": bool(mae_lo > 0.0),
        "qwk_imp_mean": round(qwk_imp, 4),
        "qwk_imp_ci95": [round(qwk_lo, 4), round(qwk_hi, 4)],
        "qwk_excludes_zero": bool(qwk_lo > 0.0),
    }


def load_or_build_all_caches(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Load or compute MPNet embeddings, v1/v2 spelling rates, grammar rates, and 18 features on all 1,265 rows."""
    essays = df["Essay"].astype(str).tolist()
    prompts = df["Prompt"].astype(str).tolist()
    tasks = df["Task_Type"].astype(int).tolist()

    if ALL_EMB_CACHE.exists() and len(np.load(ALL_EMB_CACHE)) == len(df):
        X_emb = np.load(ALL_EMB_CACHE)
    else:
        X_emb = np.zeros((len(df), 768), dtype=np.float32)
        if TRAIN_EMB_CACHE.exists() and TEST_IDS_PATH.exists():
            test_ids = set(pd.read_csv(TEST_IDS_PATH)["Essay_ID"].astype(str))
            is_test = df["Essay_ID"].astype(str).isin(test_ids).to_numpy()
            tr_emb = np.load(TRAIN_EMB_CACHE)
            if len(tr_emb) == int(np.sum(~is_test)):
                X_emb[~is_test] = tr_emb
                test_idx = np.where(is_test)[0]
                X_emb[test_idx] = encode_essays_chunked(
                    [essays[i] for i in test_idx],
                    [tasks[i] for i in test_idx],
                )
            else:
                X_emb = encode_essays_chunked(essays, tasks)
        else:
            X_emb = encode_essays_chunked(essays, tasks)
        np.save(ALL_EMB_CACHE, X_emb)

    if ALL_SPELL_V1_CACHE.exists() and len(np.load(ALL_SPELL_V1_CACHE)) == len(df):
        spell_v1 = np.load(ALL_SPELL_V1_CACHE)
    else:
        spell_v1 = compute_spelling_rates_v1_batch(essays, prompts)
        np.save(ALL_SPELL_V1_CACHE, spell_v1)

    if ALL_SPELL_V2_CACHE.exists() and len(np.load(ALL_SPELL_V2_CACHE)) == len(df):
        spell_v2 = np.load(ALL_SPELL_V2_CACHE)
    else:
        spell_v2 = compute_spelling_rates_batch(essays, prompts)
        np.save(ALL_SPELL_V2_CACHE, spell_v2)

    if ALL_GRAMMAR_CACHE.exists() and len(np.load(ALL_GRAMMAR_CACHE)) == len(df):
        grammar = np.load(ALL_GRAMMAR_CACHE)
    else:
        grammar = np.array([compute_grammar_heuristic_rate(e) for e in essays], dtype=np.float64)
        np.save(ALL_GRAMMAR_CACHE, grammar)

    X_18 = extract_features_batch(df)
    return {
        "X_emb": X_emb,
        "spell_v1": spell_v1,
        "spell_v2": spell_v2,
        "grammar": grammar,
        "X_18": X_18,
    }


def fit_predict_tfidf_fold(
    texts: list[str],
    X_num: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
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
    reg.fit(X_tr, y[tr_idx])
    return np.clip(reg.predict(X_va), 0.0, 9.0)


def fit_predict_mpnet_fold(
    X_emb: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
) -> np.ndarray:
    reg = RidgeCV(alphas=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]))
    reg.fit(X_emb[tr_idx], y[tr_idx])
    return np.clip(reg.predict(X_emb[val_idx]), 0.0, 9.0)


def apply_oof_isotonic_fold(
    raw_preds: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    cal = np.zeros(len(y), dtype=np.float64)
    for tr_idx, val_idx in folds:
        iso = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip")
        iso.fit(raw_preds[tr_idx], y[tr_idx])
        cal[val_idx] = iso.predict(raw_preds[val_idx])
    return cal


def summarize_candidate(
    name: str,
    y: np.ndarray,
    tasks: np.ndarray,
    groups: np.ndarray,
    preds_by_seed: dict[int, np.ndarray],
    ref_by_seed: dict[int, np.ndarray],
    extra_fold_preds: np.ndarray | None = None,
    extra_fold_mask: np.ndarray | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Aggregate 3-seed x 5-fold CV metrics, paired CIs vs v2, and optional extra reported fold."""
    seed_metrics = [eval_full_metrics(y, preds_by_seed[s], tasks) for s in SEEDS]
    agg: dict[str, Any] = {"experiment": name, "notes": notes}
    for k in seed_metrics[0].keys():
        vals = [m[k] for m in seed_metrics]
        agg[k] = round(float(np.mean(vals)), 4)
        if k in ("mae", "within_0_5", "qwk"):
            agg[f"{k}_std"] = round(float(np.std(vals)), 4)

    ci = paired_cluster_bootstrap_ci(y, preds_by_seed, ref_by_seed, groups)
    agg["vs_v2_ci"] = ci
    if extra_fold_preds is not None and extra_fold_mask is not None:
        agg["extra_test_ids_fold"] = eval_full_metrics(
            y[extra_fold_mask], extra_fold_preds, tasks[extra_fold_mask]
        )
    return agg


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
    spell_v1 = caches["spell_v1"]
    spell_v2 = caches["spell_v2"]
    grammar = caches["grammar"]

    X_num_v1 = np.hstack([X_18, spell_v1.reshape(-1, 1)])
    X_num_uk = np.hstack([X_18, spell_v2.reshape(-1, 1)])
    X_num_v2 = np.hstack([X_18, spell_v2.reshape(-1, 1), grammar.reshape(-1, 1)])

    test_ids = set(pd.read_csv(TEST_IDS_PATH)["Essay_ID"].astype(str))
    is_test = df["Essay_ID"].astype(str).isin(test_ids).to_numpy()
    tr_hold_idx = np.where(~is_test)[0]
    te_hold_idx = np.where(is_test)[0]

    branch_names = [
        "tfidf_v1_spell",
        "tfidf_uk_only",
        "tfidf_uk_gram",
        "mpnet",
    ]
    oof: dict[str, dict[int, np.ndarray]] = {b: {} for b in branch_names}
    iso_cands: dict[str, dict[int, np.ndarray]] = {
        "v2_active_baseline": {},
        "v2_no_grammar_isotonic": {},
    }

    for seed in SEEDS:
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(gkf.split(df, y, groups=groups))
        for b in branch_names:
            oof[b][seed] = np.zeros(len(df), dtype=np.float64)

        for tr_idx, val_idx in folds:
            oof["tfidf_v1_spell"][seed][val_idx] = fit_predict_tfidf_fold(texts, X_num_v1, y, tr_idx, val_idx)
            oof["tfidf_uk_only"][seed][val_idx] = fit_predict_tfidf_fold(texts, X_num_uk, y, tr_idx, val_idx)
            oof["tfidf_uk_gram"][seed][val_idx] = fit_predict_tfidf_fold(texts, X_num_v2, y, tr_idx, val_idx)
            oof["mpnet"][seed][val_idx] = fit_predict_mpnet_fold(X_emb, y, tr_idx, val_idx)

        raw_v2 = 0.6 * oof["tfidf_uk_gram"][seed] + 0.4 * oof["mpnet"][seed]
        raw_no_gram = 0.6 * oof["tfidf_uk_only"][seed] + 0.4 * oof["mpnet"][seed]
        iso_cands["v2_active_baseline"][seed] = apply_oof_isotonic_fold(raw_v2, y, folds)
        iso_cands["v2_no_grammar_isotonic"][seed] = apply_oof_isotonic_fold(raw_no_gram, y, folds)

    # Extra reported fold: train on ~is_test (1,066), report on test_ids.csv (199)
    extra_tf_v1 = fit_predict_tfidf_fold(texts, X_num_v1, y, tr_hold_idx, te_hold_idx)
    extra_tf_uk = fit_predict_tfidf_fold(texts, X_num_uk, y, tr_hold_idx, te_hold_idx)
    extra_tf_v2 = fit_predict_tfidf_fold(texts, X_num_v2, y, tr_hold_idx, te_hold_idx)
    extra_mp = fit_predict_mpnet_fold(X_emb, y, tr_hold_idx, te_hold_idx)

    # Fit isotonic on 5-fold OOF within tr_hold_idx (1,066) for extra reported fold
    gkf_hold = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    hold_raw_v2 = np.zeros(len(tr_hold_idx))
    hold_raw_ng = np.zeros(len(tr_hold_idx))
    for itr, ival in gkf_hold.split(df.iloc[tr_hold_idx], y[tr_hold_idx], groups=groups[tr_hold_idx]):
        abs_tr, abs_val = tr_hold_idx[itr], tr_hold_idx[ival]
        mp_h = fit_predict_mpnet_fold(X_emb, y, abs_tr, abs_val)
        hold_raw_v2[ival] = 0.6 * fit_predict_tfidf_fold(texts, X_num_v2, y, abs_tr, abs_val) + 0.4 * mp_h
        hold_raw_ng[ival] = 0.6 * fit_predict_tfidf_fold(texts, X_num_uk, y, abs_tr, abs_val) + 0.4 * mp_h
    iso_h_v2 = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(hold_raw_v2, y[tr_hold_idx])
    iso_h_ng = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(hold_raw_ng, y[tr_hold_idx])

    extra_v2_iso = iso_h_v2.predict(0.6 * extra_tf_v2 + 0.4 * extra_mp)
    extra_ng_iso = iso_h_ng.predict(0.6 * extra_tf_uk + 0.4 * extra_mp)

    cands = [
        ("v1_spell_no_whitelist_50_50", {s: 0.5 * oof["tfidf_v1_spell"][s] + 0.5 * oof["mpnet"][s] for s in SEEDS}, 0.5 * extra_tf_v1 + 0.5 * extra_mp, "Real v1 spelling (no UK whitelist) 50/50 blend"),
        ("v2_uk_whitelist_only_50_50", {s: 0.5 * oof["tfidf_uk_only"][s] + 0.5 * oof["mpnet"][s] for s in SEEDS}, 0.5 * extra_tf_uk + 0.5 * extra_mp, "UK-whitelisted spelling only (no grammar heuristic) 50/50 blend"),
        ("v2_uk_whitelist_plus_grammar_50_50", {s: 0.5 * oof["tfidf_uk_gram"][s] + 0.5 * oof["mpnet"][s] for s in SEEDS}, 0.5 * extra_tf_v2 + 0.5 * extra_mp, "UK-whitelisted spelling + grammar heuristic 50/50 blend"),
        ("v2_active_baseline", iso_cands["v2_active_baseline"], extra_v2_iso, "Active v2: 0.6 TF-IDF(UK+grammar) + 0.4 MPNet + OOF Isotonic"),
        ("v2_no_grammar_isotonic", iso_cands["v2_no_grammar_isotonic"], extra_ng_iso, "Active v2 WITHOUT grammar_heuristic_rate"),
    ]

    ref_by_seed = iso_cands["v2_active_baseline"]
    summaries = []
    for cname, preds_map, extra_p, notes in cands:
        s_row = summarize_candidate(cname, y, tasks, groups, preds_map, ref_by_seed, extra_p, is_test, notes=notes)
        summaries.append(s_row)

    # Specific paired feature ablations:
    # 1) UK whitelist vs real v1 spelling
    uk_vs_v1_ci = paired_cluster_bootstrap_ci(y, cands[1][1], cands[0][1], groups)
    # 2) grammar heuristic vs UK whitelist only (both in 50/50 and in active v2 isotonic)
    gram_50_ci = paired_cluster_bootstrap_ci(y, cands[2][1], cands[1][1], groups)
    gram_iso_ci = paired_cluster_bootstrap_ci(y, cands[3][1], cands[4][1], groups)

    out_rows = []
    for s in summaries:
        flat = {k: v for k, v in s.items() if k not in ("vs_v2_ci", "extra_test_ids_fold")}
        flat["mae_imp_vs_v2"] = s["vs_v2_ci"]["mae_imp_mean"]
        flat["mae_ci95_vs_v2"] = str(s["vs_v2_ci"]["mae_imp_ci95"])
        flat["excludes_zero"] = s["vs_v2_ci"]["mae_excludes_zero"]
        flat["extra_fold_mae"] = s["extra_test_ids_fold"]["mae"]
        flat["extra_fold_qwk"] = s["extra_test_ids_fold"]["qwk"]
        out_rows.append(flat)
    pd.DataFrame(out_rows).to_csv(EXPERIMENTS_CSV, index=False)

    payload = {
        "protocol": "Merged 1,265 rows | 3-seed x 5-fold GroupKFold by Prompt | test_ids.csv (n=199) as extra reported fold only",
        "n_rows": int(len(df)),
        "n_prompts": int(df["Prompt"].nunique()),
        "summaries": summaries,
        "paired_feature_ablations": {
            "uk_whitelist_vs_v1_spell_50_50": uk_vs_v1_ci,
            "grammar_heuristic_vs_uk_only_50_50": gram_50_ci,
            "grammar_heuristic_vs_no_grammar_isotonic": gram_iso_ci,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(EXPERIMENT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== PHASE 0: MERGED 1,265-ROW 3x5 GROUPKFOLD CV RESULTS ===")
    for s in summaries:
        ci = s["vs_v2_ci"]
        ex = s["extra_test_ids_fold"]
        print(
            f"{s['experiment']:36s} | MAE={s['mae']:.4f}+/-{s['mae_std']:.4f} | W0.5={s['within_0_5']:.2f}% | "
            f"QWK={s['qwk']:.4f} | T1={s['t1_mae']:.3f}/{s['t1_qwk']:.3f} T2={s['t2_mae']:.3f}/{s['t2_qwk']:.3f} | "
            f"low={s['low_mae']:.3f} mid={s['mid_mae']:.3f} high={s['high_mae']:.3f} | "
            f"dMAE_v2={ci['mae_imp_mean']:+.4f} {ci['mae_imp_ci95']} | extra199={ex['mae']:.4f}/{ex['qwk']:.4f}"
        )
    print("\nPaired Feature Ablations:")
    print("  UK whitelist vs real v1 spell (50/50):", uk_vs_v1_ci)
    print("  Grammar heuristic vs UK-only (50/50):", gram_50_ci)
    print("  Grammar heuristic vs no-grammar (v2 Isotonic):", gram_iso_ci)


if __name__ == "__main__":
    main()

