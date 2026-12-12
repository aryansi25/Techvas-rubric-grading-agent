"""Repeated GroupKFold (3 seeds x 5 folds) CV experiments on training pool ONLY (never touches test_ids.csv).

Implements Phase 1 & Phase 2:
- 1.1 Nested GroupKFold tuning of TF-IDF/MPNet blend weight w in {0.1..0.9}
- 1.2 Two-stage tail model (3-class region classifier -> region Ridge regressors)
- 1.3 LightGBM on 18 features + spelling rate + length interactions vs Ridge feature branch
- 1.4 British-English whitelisted spelling rate + lightweight grammar heuristic
- 1.5 Save oof_predictions.csv
- 2.1 Repeated GroupKFold (3 seeds x 5 folds), logging one row per (experiment, seed) to experiments.csv
- 2.2 Out-of-fold Isotonic calibration + ECE per band group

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
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from model import (
    TEST_IDS_PATH,
    build_combined_text,
    compute_grammar_heuristic_rate,
    compute_metrics,
    compute_spelling_rates_batch,
    encode_essays_chunked,
    extract_features_batch,
    extract_interaction_features,
    get_or_create_split,
    round_to_half_band,
)

EXPERIMENTS_CSV = Path(__file__).parent / "experiments.csv"
TRAIN_EMB_CACHE = Path(__file__).parent / "train_mpnet_embeddings.npy"
TRAIN_SPELL_V1_CACHE = Path(__file__).parent / "train_spell_rates.npy"
TRAIN_SPELL_V2_CACHE = Path(__file__).parent / "train_spell_v2_rates.npy"
TRAIN_GRAMMAR_CACHE = Path(__file__).parent / "train_grammar_rates.npy"
OOF_PREDS_CSV = Path(__file__).parent / "oof_predictions.csv"
EXPERIMENT_SUMMARY_JSON = Path(__file__).parent / "experiments_v2_summary.json"

SEEDS = [42, 101, 2026]
BLEND_GRID = [round(0.1 * i, 1) for i in range(1, 10)]


def band_to_region(y: np.ndarray) -> np.ndarray:
    """0: low (<=5.0), 1: mid (5.5-7.5), 2: high (>=8.0)."""
    reg = np.ones(len(y), dtype=int)
    reg[y <= 5.0] = 0
    reg[y >= 8.0] = 2
    return reg


def band_group_mae(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred_h = round_to_half_band(y_pred)
    groups = {
        "low_le_5": y_true <= 5.0,
        "mid_5.5_7.5": (y_true >= 5.5) & (y_true <= 7.5),
        "high_ge_8": y_true >= 8.0,
    }
    return {
        g: float(np.mean(np.abs(y_true[m] - y_pred_h[m]))) if np.any(m) else float("nan")
        for g, m in groups.items()
    }


def compute_ece_by_band_group(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Expected Calibration Error: |mean(pred) - mean(true)| per band group & weighted ECE."""
    y_pred_c = np.clip(y_pred, 0.0, 9.0)
    groups = {
        "low_le_5": y_true <= 5.0,
        "mid_5.5_7.5": (y_true >= 5.5) & (y_true <= 7.5),
        "high_ge_8": y_true >= 8.0,
    }
    ece: dict[str, float] = {}
    weighted = 0.0
    for g, m in groups.items():
        if np.any(m):
            err = float(abs(np.mean(y_pred_c[m]) - np.mean(y_true[m])))
            ece[g] = round(err, 4)
            weighted += (np.sum(m) / len(y_true)) * err
        else:
            ece[g] = 0.0
    ece["weighted_ece"] = round(float(weighted), 4)
    return ece


def fit_predict_tfidf_branch(
    train_df: pd.DataFrame,
    X_num_full: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    alpha: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit TF-IDF + numeric Ridge on tr_idx; return (in-fold or inner OOF?, val_preds)."""
    y = train_df["Overall"].to_numpy(dtype=np.float64)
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

    X_tr = hstack([Xw_tr, Xc_tr, Xs_tr]).tocsr()
    X_val = hstack([Xw_val, Xc_val, Xs_val]).tocsr()

    reg = Ridge(alpha=alpha, random_state=42)
    reg.fit(X_tr, y[tr_idx])
    return np.clip(reg.predict(X_tr), 0.0, 9.0), np.clip(reg.predict(X_val), 0.0, 9.0)


def fit_predict_lgbm_branch(
    X_inter_full: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Fit regularized LightGBM regressor on engineered + interaction features."""
    model = LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        subsample_for_bin=500,
        colsample_bytree=0.8,
        subsample=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        verbose=-1,
    )
    model.fit(X_inter_full[tr_idx], y[tr_idx])
    return np.clip(model.predict(X_inter_full[val_idx]), 0.0, 9.0)


def fit_predict_ridge_feat_only(
    X_num_full: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
) -> np.ndarray:
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_num_full[tr_idx])
    X_val = sc.transform(X_num_full[val_idx])
    reg = RidgeCV(alphas=np.array([0.5, 1.0, 5.0, 10.0, 25.0, 50.0]))
    reg.fit(X_tr, y[tr_idx])
    return np.clip(reg.predict(X_val), 0.0, 9.0)


def fit_predict_mpnet_branch(
    X_emb: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
) -> np.ndarray:
    reg = RidgeCV(alphas=np.array([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]))
    reg.fit(X_emb[tr_idx], y[tr_idx])
    return np.clip(reg.predict(X_emb[val_idx]), 0.0, 9.0)


def fit_predict_two_stage_tail(
    X_emb: np.ndarray,
    X_num_full: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-stage model: 3-class region classifier -> region-specific Ridge regressors."""
    sc = StandardScaler()
    X_feat_tr = np.hstack([X_emb[tr_idx], sc.fit_transform(X_num_full[tr_idx])])
    X_feat_val = np.hstack([X_emb[val_idx], sc.transform(X_num_full[val_idx])])

    y_tr = y[tr_idx]
    reg_tr = band_to_region(y_tr)

    clf = LogisticRegression(
        class_weight="balanced", C=1.0, max_iter=1000, random_state=seed
    )
    clf.fit(X_feat_tr, reg_tr)
    pred_region_val = clf.predict(X_feat_val)
    probs_val = clf.predict_proba(X_feat_val)

    global_reg = RidgeCV(alphas=np.array([1.0, 5.0, 10.0, 25.0]))
    global_reg.fit(X_emb[tr_idx], y_tr)

    region_regs: dict[int, Any] = {}
    for r in (0, 1, 2):
        mask = reg_tr == r
        if np.sum(mask) >= 10:
            rr = RidgeCV(alphas=np.array([1.0, 5.0, 10.0, 25.0, 50.0]))
            rr.fit(X_emb[tr_idx][mask], y_tr[mask])
            region_regs[r] = rr
        else:
            region_regs[r] = global_reg

    preds_hard = np.zeros(len(val_idx), dtype=np.float64)
    preds_soft = np.zeros(len(val_idx), dtype=np.float64)
    region_preds_matrix = np.column_stack(
        [region_regs[r].predict(X_emb[val_idx]) for r in (0, 1, 2)]
    )
    for i in range(len(val_idx)):
        preds_hard[i] = region_preds_matrix[i, int(pred_region_val[i])]
        preds_soft[i] = float(np.dot(probs_val[i], region_preds_matrix[i]))

    return np.clip(preds_hard, 0.0, 9.0), np.clip(preds_soft, 0.0, 9.0)


def run_seed_branches(
    seed: int,
    train_df: pd.DataFrame,
    X_emb: np.ndarray,
    X_num_v1: np.ndarray,
    X_num_v2: np.ndarray,
    X_inter: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute OOF predictions for every candidate branch under one GroupKFold seed."""
    y = train_df["Overall"].to_numpy(dtype=np.float64)
    groups = train_df["Prompt"].to_numpy()
    gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)

    oof_tfidf_v1 = np.zeros(len(train_df), dtype=np.float64)
    oof_tfidf_v2 = np.zeros(len(train_df), dtype=np.float64)
    oof_mpnet = np.zeros(len(train_df), dtype=np.float64)
    oof_feat_ridge = np.zeros(len(train_df), dtype=np.float64)
    oof_feat_lgbm = np.zeros(len(train_df), dtype=np.float64)
    oof_tail_hard = np.zeros(len(train_df), dtype=np.float64)
    oof_tail_soft = np.zeros(len(train_df), dtype=np.float64)

    # Nested CV blend weights selected inside each outer training fold
    oof_nested_blend_v2 = np.zeros(len(train_df), dtype=np.float64)
    chosen_ws: list[float] = []

    for tr_idx, val_idx in gkf.split(train_df, y, groups=groups):
        _, val_t1 = fit_predict_tfidf_branch(train_df, X_num_v1, tr_idx, val_idx, alpha=10.0)
        _, val_t2 = fit_predict_tfidf_branch(train_df, X_num_v2, tr_idx, val_idx, alpha=10.0)
        val_mp = fit_predict_mpnet_branch(X_emb, y, tr_idx, val_idx)
        val_fr = fit_predict_ridge_feat_only(X_num_v2, y, tr_idx, val_idx)
        val_lg = fit_predict_lgbm_branch(X_inter, y, tr_idx, val_idx, seed=seed)
        val_th, val_ts = fit_predict_two_stage_tail(X_emb, X_num_v2, y, tr_idx, val_idx, seed=seed)

        oof_tfidf_v1[val_idx] = val_t1
        oof_tfidf_v2[val_idx] = val_t2
        oof_mpnet[val_idx] = val_mp
        oof_feat_ridge[val_idx] = val_fr
        oof_feat_lgbm[val_idx] = val_lg
        oof_tail_hard[val_idx] = val_th
        oof_tail_soft[val_idx] = val_ts

        # Nested 3-fold GroupKFold inside tr_idx to tune w in {0.1..0.9} without touching val_idx
        inner_gkf = GroupKFold(n_splits=3, shuffle=True, random_state=seed)
        inner_t2 = np.zeros(len(tr_idx), dtype=np.float64)
        inner_mp = np.zeros(len(tr_idx), dtype=np.float64)
        for itr_rel, ival_rel in inner_gkf.split(train_df.iloc[tr_idx], y[tr_idx], groups=groups[tr_idx]):
            itr_abs = tr_idx[itr_rel]
            ival_abs = tr_idx[ival_rel]
            _, inner_t2[ival_rel] = fit_predict_tfidf_branch(train_df, X_num_v2, itr_abs, ival_abs, alpha=10.0)
            inner_mp[ival_rel] = fit_predict_mpnet_branch(X_emb, y, itr_abs, ival_abs)

        best_w, best_inner_mae = 0.5, float("inf")
        for w in BLEND_GRID:
            blend_in = w * inner_t2 + (1.0 - w) * inner_mp
            mae_in = compute_metrics(y[tr_idx], blend_in)["mae"]
            if mae_in < best_inner_mae:
                best_inner_mae = mae_in
                best_w = w
        chosen_ws.append(best_w)
        oof_nested_blend_v2[val_idx] = best_w * val_t2 + (1.0 - best_w) * val_mp

    return {
        "tfidf_v1": oof_tfidf_v1,
        "tfidf_v2": oof_tfidf_v2,
        "mpnet": oof_mpnet,
        "feat_ridge": oof_feat_ridge,
        "feat_lgbm": oof_feat_lgbm,
        "tail_hard": oof_tail_hard,
        "tail_soft": oof_tail_soft,
        "nested_blend_v2": oof_nested_blend_v2,
        "chosen_ws": np.array(chosen_ws, dtype=np.float64),
    }


def main() -> None:
    t0 = time.time()
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data.csv")
    df = pd.read_csv(data_path)
    train_df, _ = get_or_create_split(df, TEST_IDS_PATH)
    y = train_df["Overall"].to_numpy(dtype=np.float64)
    essays = train_df["Essay"].astype(str).tolist()
    prompts = train_df["Prompt"].astype(str).tolist()
    tasks = train_df["Task_Type"].astype(int).tolist()

    # Load or compute caches (training pool ONLY)
    if TRAIN_EMB_CACHE.exists():
        X_emb = np.load(TRAIN_EMB_CACHE)
        if len(X_emb) != len(train_df):
            X_emb = encode_essays_chunked(essays, tasks)
            np.save(TRAIN_EMB_CACHE, X_emb)
    else:
        X_emb = encode_essays_chunked(essays, tasks)
        np.save(TRAIN_EMB_CACHE, X_emb)

    if TRAIN_SPELL_V1_CACHE.exists() and len(np.load(TRAIN_SPELL_V1_CACHE)) == len(train_df):
        spell_v1 = np.load(TRAIN_SPELL_V1_CACHE)
    else:
        spell_v1 = compute_spelling_rates_batch(essays, prompts)
        np.save(TRAIN_SPELL_V1_CACHE, spell_v1)

    if TRAIN_SPELL_V2_CACHE.exists() and len(np.load(TRAIN_SPELL_V2_CACHE)) == len(train_df):
        spell_v2 = np.load(TRAIN_SPELL_V2_CACHE)
    else:
        spell_v2 = compute_spelling_rates_batch(essays, prompts)
        np.save(TRAIN_SPELL_V2_CACHE, spell_v2)

    if TRAIN_GRAMMAR_CACHE.exists() and len(np.load(TRAIN_GRAMMAR_CACHE)) == len(train_df):
        grammar_rates = np.load(TRAIN_GRAMMAR_CACHE)
    else:
        grammar_rates = np.array([compute_grammar_heuristic_rate(e) for e in essays], dtype=np.float64)
        np.save(TRAIN_GRAMMAR_CACHE, grammar_rates)

    X_18 = extract_features_batch(train_df)
    X_num_v1 = np.hstack([X_18, spell_v1.reshape(-1, 1)])
    X_num_v2 = np.hstack([X_18, spell_v2.reshape(-1, 1), grammar_rates.reshape(-1, 1)])
    X_inter = extract_interaction_features(X_18, spell_v2)
    X_inter = np.column_stack([X_inter, grammar_rates])

    seed_outputs: dict[int, dict[str, np.ndarray]] = {}
    for seed in SEEDS:
        print(f"\n--- Running 5-fold GroupKFold for seed {seed} ---")
        seed_outputs[seed] = run_seed_branches(seed, train_df, X_emb, X_num_v1, X_num_v2, X_inter)

    # Evaluate blend weight curve across all 3 seeds (mean CV MAE per w in 0.1..0.9)
    blend_curve: dict[str, float] = {}
    for w in BLEND_GRID:
        maes_w = [
            compute_metrics(y, w * seed_outputs[s]["tfidf_v2"] + (1.0 - w) * seed_outputs[s]["mpnet"])["mae"]
            for s in SEEDS
        ]
        blend_curve[str(w)] = round(float(np.mean(maes_w)), 4)

    nested_ws = np.concatenate([seed_outputs[s]["chosen_ws"] for s in SEEDS])
    tuned_w = float(round(float(np.median(nested_ws)), 1))

    # Build experiment candidate predictions per seed
    exp_defs = [
        ("v1_baseline_blend_50_50", lambda d: 0.5 * d["tfidf_v1"] + 0.5 * d["mpnet"], "v1 50/50 TF-IDF+v1_spell + MPNet"),
        ("v2_spell_uk_whitelist_50_50", lambda d: 0.5 * d["tfidf_v2"] + 0.5 * d["mpnet"], "v2 50/50 TF-IDF+UK_spell+grammar + MPNet"),
        ("feat_branch_ridge_only", lambda d: d["feat_ridge"], "18+UK_spell+grammar features + RidgeCV"),
        ("feat_branch_lgbm_only", lambda d: d["feat_lgbm"], "18+UK_spell+grammar+interactions + LightGBM"),
        ("blend_lgbm_feat_plus_mpnet", lambda d: 0.3 * d["feat_lgbm"] + 0.7 * d["mpnet"], "0.3 LightGBM_feats + 0.7 MPNet"),
        ("blend_tfidf_lgbm_mpnet", lambda d: 0.35 * d["tfidf_v2"] + 0.15 * d["feat_lgbm"] + 0.50 * d["mpnet"], "0.35 TF-IDF + 0.15 LightGBM_feats + 0.50 MPNet"),
        ("tail_two_stage_hard", lambda d: d["tail_hard"], "Two-stage region classifier -> region Ridge (hard)"),
        ("tail_two_stage_soft", lambda d: d["tail_soft"], "Two-stage region classifier -> region Ridge (soft)"),
        ("blend_tfidf_v2_tail_soft", lambda d: 0.5 * d["tfidf_v2"] + 0.5 * d["tail_soft"], "50/50 TF-IDF_v2 + two-stage soft tail MPNet"),
        ("tuned_blend_nested_cv", lambda d: d["nested_blend_v2"], f"Nested-CV tuned w (median w={tuned_w}) TF-IDF_v2 + MPNet"),
    ]

    # Add isotonic-calibrated candidate (fitted inside nested folds per seed for leak-free CV)
    iso_oof_by_seed: dict[int, np.ndarray] = {}
    for seed in SEEDS:
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        raw_oof = seed_outputs[seed]["nested_blend_v2"]
        cal_oof = np.zeros(len(train_df), dtype=np.float64)
        for tr_idx, val_idx in gkf.split(train_df, y, groups=train_df["Prompt"].to_numpy()):
            iso = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip")
            iso.fit(raw_oof[tr_idx], y[tr_idx])
            cal_oof[val_idx] = iso.predict(raw_oof[val_idx])
        iso_oof_by_seed[seed] = cal_oof

    exp_rows: list[dict[str, Any]] = []
    agg_summary: list[dict[str, Any]] = []

    for exp_name, fn, notes in exp_defs:
        maes, w05s, qwks, lows, mids, highs = [], [], [], [], [], []
        for seed in SEEDS:
            preds = fn(seed_outputs[seed])
            m = compute_metrics(y, preds)
            gm = band_group_mae(y, preds)
            maes.append(m["mae"])
            w05s.append(m["within_0_5_pct"])
            qwks.append(m["qwk"])
            lows.append(gm["low_le_5"])
            mids.append(gm["mid_5.5_7.5"])
            highs.append(gm["high_ge_8"])
            exp_rows.append(
                {
                    "experiment": exp_name,
                    "seed": seed,
                    "mae": round(m["mae"], 4),
                    "within_0_5": round(m["within_0_5_pct"], 2),
                    "qwk": round(m["qwk"], 4),
                    "mae_continuous": round(m["mae_continuous"], 4),
                    "mae_low_le_5": round(gm["low_le_5"], 4),
                    "mae_mid_5.5_7.5": round(gm["mid_5.5_7.5"], 4),
                    "mae_high_ge_8": round(gm["high_ge_8"], 4),
                    "notes": notes,
                }
            )
        agg = {
            "experiment": exp_name,
            "mae_mean": round(float(np.mean(maes)), 4),
            "mae_std": round(float(np.std(maes)), 4),
            "within_0_5_mean": round(float(np.mean(w05s)), 2),
            "within_0_5_std": round(float(np.std(w05s)), 2),
            "qwk_mean": round(float(np.mean(qwks)), 4),
            "qwk_std": round(float(np.std(qwks)), 4),
            "low_mae_mean": round(float(np.mean(lows)), 4),
            "mid_mae_mean": round(float(np.mean(mids)), 4),
            "high_mae_mean": round(float(np.mean(highs)), 4),
            "notes": notes,
        }
        agg_summary.append(agg)

    # Also log isotonic-calibrated nested blend per seed
    maes_iso, w05s_iso, qwks_iso, lows_iso, mids_iso, highs_iso = [], [], [], [], [], []
    for seed in SEEDS:
        preds = iso_oof_by_seed[seed]
        m = compute_metrics(y, preds)
        gm = band_group_mae(y, preds)
        maes_iso.append(m["mae"])
        w05s_iso.append(m["within_0_5_pct"])
        qwks_iso.append(m["qwk"])
        lows_iso.append(gm["low_le_5"])
        mids_iso.append(gm["mid_5.5_7.5"])
        highs_iso.append(gm["high_ge_8"])
        exp_rows.append(
            {
                "experiment": "tuned_blend_plus_isotonic",
                "seed": seed,
                "mae": round(m["mae"], 4),
                "within_0_5": round(m["within_0_5_pct"], 2),
                "qwk": round(m["qwk"], 4),
                "mae_continuous": round(m["mae_continuous"], 4),
                "mae_low_le_5": round(gm["low_le_5"], 4),
                "mae_mid_5.5_7.5": round(gm["mid_5.5_7.5"], 4),
                "mae_high_ge_8": round(gm["high_ge_8"], 4),
                "notes": "Nested-CV tuned blend + out-of-fold IsotonicRegression",
            }
        )
    agg_summary.append(
        {
            "experiment": "tuned_blend_plus_isotonic",
            "mae_mean": round(float(np.mean(maes_iso)), 4),
            "mae_std": round(float(np.std(maes_iso)), 4),
            "within_0_5_mean": round(float(np.mean(w05s_iso)), 2),
            "within_0_5_std": round(float(np.std(w05s_iso)), 2),
            "qwk_mean": round(float(np.mean(qwks_iso)), 4),
            "qwk_std": round(float(np.std(qwks_iso)), 4),
            "low_mae_mean": round(float(np.mean(lows_iso)), 4),
            "mid_mae_mean": round(float(np.mean(mids_iso)), 4),
            "high_mae_mean": round(float(np.mean(highs_iso)), 4),
            "notes": "Nested-CV tuned blend + out-of-fold IsotonicRegression",
        }
    )

    pd.DataFrame(exp_rows).to_csv(EXPERIMENTS_CSV, index=False)

    print("\n=== REPEATED GROUP-KFOLD (3 seeds x 5 folds) SUMMARY ===")
    for a in agg_summary:
        print(
            f"{a['experiment']:32s} | MAE={a['mae_mean']:.4f}+/-{a['mae_std']:.4f} | "
            f"W0.5={a['within_0_5_mean']:.2f}+/-{a['within_0_5_std']:.2f}% | "
            f"QWK={a['qwk_mean']:.4f}+/-{a['qwk_std']:.4f} | "
            f"low={a['low_mae_mean']:.3f} mid={a['mid_mae_mean']:.3f} high={a['high_mae_mean']:.3f}"
        )

    print("\nBlend weight w CV MAE curve (w * TF-IDF_v2 + (1-w) * MPNet):")
    print(json.dumps(blend_curve, indent=2))

    # Determine keep/reject decisions strictly vs v1 baseline on repeated CV
    v1_agg = next(a for a in agg_summary if a["experiment"] == "v1_baseline_blend_50_50")
    iso_agg = next(a for a in agg_summary if a["experiment"] == "tuned_blend_plus_isotonic")
    tuned_agg = next(a for a in agg_summary if a["experiment"] == "tuned_blend_nested_cv")
    lgbm_blend_agg = next(a for a in agg_summary if a["experiment"] == "blend_tfidf_lgbm_mpnet")
    feat_ridge_agg = next(a for a in agg_summary if a["experiment"] == "feat_branch_ridge_only")
    feat_lgbm_agg = next(a for a in agg_summary if a["experiment"] == "feat_branch_lgbm_only")
    tail_soft_agg = next(a for a in agg_summary if a["experiment"] == "tail_two_stage_soft")

    # Decide branch_config ("ridge" | "lgbm")
    # Compare standalone feature branch & blended contribution
    use_lgbm_in_blend = (lgbm_blend_agg["mae_mean"] < tuned_agg["mae_mean"]) and (
        lgbm_blend_agg["within_0_5_mean"] >= tuned_agg["within_0_5_mean"]
    )
    feature_branch_winner = "lgbm" if (feat_lgbm_agg["mae_mean"] < feat_ridge_agg["mae_mean"]) else "ridge"

    # Decide tail model adoption (must beat single MPNet on overall MAE AND low & high without tanking mid)
    mpnet_maes = [compute_metrics(y, seed_outputs[s]["mpnet"])["mae"] for s in SEEDS]
    mpnet_lows = [band_group_mae(y, seed_outputs[s]["mpnet"])["low_le_5"] for s in SEEDS]
    mpnet_mids = [band_group_mae(y, seed_outputs[s]["mpnet"])["mid_5.5_7.5"] for s in SEEDS]
    mpnet_highs = [band_group_mae(y, seed_outputs[s]["mpnet"])["high_ge_8"] for s in SEEDS]
    adopt_tail = (
        (tail_soft_agg["mae_mean"] < float(np.mean(mpnet_maes)))
        and (tail_soft_agg["low_mae_mean"] < float(np.mean(mpnet_lows)))
        and (tail_soft_agg["high_mae_mean"] < float(np.mean(mpnet_highs)))
        and (tail_soft_agg["mid_mae_mean"] <= float(np.mean(mpnet_mids)) + 0.03)
    )

    # Check calibration ECE pre vs post isotonic on mean OOF across seeds
    oof_v1_mean = np.mean([0.5 * seed_outputs[s]["tfidf_v1"] + 0.5 * seed_outputs[s]["mpnet"] for s in SEEDS], axis=0)
    oof_v2_raw_mean = np.mean(
        [
            (0.35 * seed_outputs[s]["tfidf_v2"] + 0.15 * seed_outputs[s]["feat_lgbm"] + 0.50 * seed_outputs[s]["mpnet"])
            if use_lgbm_in_blend
            else seed_outputs[s]["nested_blend_v2"]
            for s in SEEDS
        ],
        axis=0,
    )
    oof_v2_iso_mean = np.mean([iso_oof_by_seed[s] for s in SEEDS], axis=0)

    ece_pre = compute_ece_by_band_group(y, oof_v2_raw_mean)
    ece_post = compute_ece_by_band_group(y, oof_v2_iso_mean)
    adopt_isotonic = (iso_agg["mae_mean"] <= tuned_agg["mae_mean"]) or (
        ece_post["weighted_ece"] < ece_pre["weighted_ece"] and iso_agg["mae_mean"] <= v1_agg["mae_mean"]
    )

    # Save full OOF predictions CSV for error analysis
    oof_df = pd.DataFrame(
        {
            "Essay_ID": train_df["Essay_ID"],
            "Task_Type": train_df["Task_Type"],
            "Prompt": train_df["Prompt"],
            "Overall": y,
            "pred_v1": np.round(oof_v1_mean, 4),
            "pred_v2_raw": np.round(oof_v2_raw_mean, 4),
            "pred_v2_calibrated": np.round(oof_v2_iso_mean, 4),
            "abs_error_v2": np.round(np.abs(y - round_to_half_band(oof_v2_iso_mean if adopt_isotonic else oof_v2_raw_mean)), 4),
            "word_count": X_18[:, 0],
            "root_ttr": np.round(X_18[:, 8], 4),
            "spelling_rate_v2": np.round(spell_v2, 4),
            "grammar_rate": np.round(grammar_rates, 4),
            "under_min_words": X_18[:, 17],
        }
    )
    oof_df.to_csv(OOF_PREDS_CSV, index=False)

    summary = {
        "seeds": SEEDS,
        "v1_cv": v1_agg,
        "v2_tuned_blend_cv": tuned_agg,
        "v2_lgbm_blend_cv": lgbm_blend_agg,
        "v2_isotonic_cv": iso_agg,
        "blend_weight_w": tuned_w,
        "blend_cv_mae_curve": blend_curve,
        "feature_branch_winner": feature_branch_winner,
        "use_lgbm_in_blend": use_lgbm_in_blend,
        "adopt_tail_model": adopt_tail,
        "adopt_isotonic_calibration": adopt_isotonic,
        "ece_pre_calibration": ece_pre,
        "ece_post_calibration": ece_post,
        "agg_summary": agg_summary,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(EXPERIMENT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nCalibration ECE pre:", ece_pre)
    print("Calibration ECE post:", ece_post)
    print(f"Decisions: tuned_w={tuned_w}, feature_branch={feature_branch_winner}, use_lgbm_in_blend={use_lgbm_in_blend}, adopt_tail={adopt_tail}, adopt_isotonic={adopt_isotonic}")
    print(f"Saved OOF predictions to {OOF_PREDS_CSV} and repeated CV log to {EXPERIMENTS_CSV}")


if __name__ == "__main__":
    main()
