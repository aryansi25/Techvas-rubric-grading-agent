"""Phase 2 Experiments: Feature Engineering & Multi-Encoder Low-Dim Stacking under Phase 0 Protocol.

Tests feature groups one at a time on all 1,265 rows (3 seeds x 5 folds GroupKFold by Prompt):
  2.1 Lexical (wordfreq Zipf stats, AWL share, bigram TTR, hapax, -ly, long8+)
  2.2 Fluency/grammar proxy (distilgpt2 mean, p90, max token surprisal)
  2.3 language_tool_python skipped (Java unavailable)
  2.4 Task-specific features (T1 numbers/trends/comparatives/overview/keyterms, T2 position/examples/both-sides/conclusion, cohesive by type)
  2.5 2 extra frozen encoders (BAAI/bge-base-en-v1.5, thenlper/gte-base): per-model RidgeCV stacked in 1D (no high-dim concat)
  2.6 Keep only feature groups/encoders showing a paired-CI improvement.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from experiments import (
    SEEDS,
    apply_oof_isotonic_fold,
    fit_predict_mpnet_fold,
    fit_predict_tfidf_fold,
    load_or_build_all_caches,
    paired_cluster_bootstrap_ci,
    summarize_candidate,
)
from model import TEST_IDS_PATH, build_combined_text
from phase2_features import (
    LOCAL_BGE_DIR,
    LOCAL_GTE_DIR,
    compute_lm_surprisal_batch,
    encode_with_sentence_model,
    extract_lexical_wordfreq_features,
    extract_task_specific_features,
)

ALL_LEX_CACHE = Path(__file__).parent / "all_1265_lexical_wf.npy"
ALL_LM_CACHE = Path(__file__).parent / "all_1265_gpt2_surprisal.npy"
ALL_TASK_CACHE = Path(__file__).parent / "all_1265_task_feats.npy"
ALL_BGE_CACHE = Path(__file__).parent / "all_1265_bge_embeddings.npy"
ALL_GTE_CACHE = Path(__file__).parent / "all_1265_gte_embeddings.npy"

PHASE2_SUMMARY_JSON = Path(__file__).parent / "experiments_phase2_summary.json"
PHASE2_CSV = Path(__file__).parent / "experiments_phase2.csv"


def load_or_build_phase2_caches(df: pd.DataFrame) -> dict[str, np.ndarray]:
    essays = df["Essay"].astype(str).tolist()
    prompts = df["Prompt"].astype(str).tolist()
    tasks = df["Task_Type"].astype(int).tolist()

    if ALL_LEX_CACHE.exists() and len(np.load(ALL_LEX_CACHE)) == len(df):
        X_lex = np.load(ALL_LEX_CACHE)
    else:
        print("Computing wordfreq + AWL lexical features (1,265 rows)...", flush=True)
        X_lex = extract_lexical_wordfreq_features(essays)
        np.save(ALL_LEX_CACHE, X_lex)

    if ALL_LM_CACHE.exists() and len(np.load(ALL_LM_CACHE)) == len(df):
        X_lm = np.load(ALL_LM_CACHE)
    else:
        print("Computing distilgpt2 per-token surprisal features (1,265 rows)...", flush=True)
        X_lm = compute_lm_surprisal_batch(essays, max_length=512)
        np.save(ALL_LM_CACHE, X_lm)

    if ALL_TASK_CACHE.exists() and len(np.load(ALL_TASK_CACHE)) == len(df):
        X_task = np.load(ALL_TASK_CACHE)
    else:
        print("Computing task-specific & cohesive-by-type features (1,265 rows)...", flush=True)
        X_task = extract_task_specific_features(essays, prompts, tasks)
        np.save(ALL_TASK_CACHE, X_task)

    if ALL_BGE_CACHE.exists() and len(np.load(ALL_BGE_CACHE)) == len(df):
        X_bge = np.load(ALL_BGE_CACHE)
    else:
        print("Encoding all 1,265 essays with BAAI/bge-base-en-v1.5...", flush=True)
        bge_src = LOCAL_BGE_DIR if LOCAL_BGE_DIR.exists() else "BAAI/bge-base-en-v1.5"
        X_bge = encode_with_sentence_model(bge_src, essays, tasks)
        np.save(ALL_BGE_CACHE, X_bge)

    if ALL_GTE_CACHE.exists() and len(np.load(ALL_GTE_CACHE)) == len(df):
        X_gte = np.load(ALL_GTE_CACHE)
    else:
        print("Encoding all 1,265 essays with thenlper/gte-base...", flush=True)
        gte_src = LOCAL_GTE_DIR if LOCAL_GTE_DIR.exists() else "thenlper/gte-base"
        X_gte = encode_with_sentence_model(gte_src, essays, tasks)
        np.save(ALL_GTE_CACHE, X_gte)

    return {
        "X_lex": X_lex,
        "X_lm": X_lm,
        "X_task": X_task,
        "X_bge": X_bge,
        "X_gte": X_gte,
    }


def stack_1d_branches_fold(
    branch_train_cols: list[np.ndarray],
    branch_val_cols: list[np.ndarray],
    y_tr: np.ndarray,
) -> np.ndarray:
    """Stack low-dimensional 1D branch predictions via positive-friendly RidgeCV."""
    M_tr = np.column_stack(branch_train_cols)
    M_va = np.column_stack(branch_val_cols)
    sc = StandardScaler()
    meta = RidgeCV(alphas=np.array([1.0, 5.0, 10.0, 25.0, 50.0, 100.0]))
    meta.fit(sc.fit_transform(M_tr), y_tr)
    return np.clip(meta.predict(sc.transform(M_va)), 0.0, 9.0)


def main() -> None:
    t0 = time.time()
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data.csv")
    df = pd.read_csv(data_path)
    y = df["Overall"].to_numpy(dtype=np.float64)
    tasks = df["Task_Type"].astype(int).to_numpy()
    groups = df["Prompt"].to_numpy()
    texts = build_combined_text(df)

    c0 = load_or_build_all_caches(df)
    c2 = load_or_build_phase2_caches(df)

    X_emb = c0["X_emb"]
    X_18 = c0["X_18"]
    spell_v2 = c0["spell_v2"]
    grammar = c0["grammar"]

    X_lex = c2["X_lex"]
    X_lm = c2["X_lm"]
    X_task = c2["X_task"]
    X_bge = c2["X_bge"]
    X_gte = c2["X_gte"]

    # Base numeric matrices
    X_num_v2 = np.hstack([X_18, spell_v2.reshape(-1, 1), grammar.reshape(-1, 1)])
    X_num_uk = np.hstack([X_18, spell_v2.reshape(-1, 1)])
    X_num_lex = np.hstack([X_num_uk, X_lex])
    X_num_lm = np.hstack([X_num_uk, X_lm])
    X_num_task = np.hstack([X_num_uk, X_task])
    X_num_all_p2 = np.hstack([X_num_uk, X_lex, X_lm, X_task])

    test_ids = set(pd.read_csv(TEST_IDS_PATH)["Essay_ID"].astype(str))
    is_test = df["Essay_ID"].astype(str).isin(test_ids).to_numpy()
    tr_hold_idx = np.where(~is_test)[0]
    te_hold_idx = np.where(is_test)[0]

    cand_keys = [
        "v2_active_baseline",
        "v2_no_grammar_base",
        "p2_1_plus_lexical",
        "p2_2_plus_lm_surprisal",
        "p2_4_plus_task_feats",
        "p2_all_feats_mpnet",
        "p2_5_bge_only_iso",
        "p2_5_gte_only_iso",
        "p2_5_stack_3enc_uk",
        "p2_5_blend_3enc_uk",
        "p2_all_feats_3enc_stack",
        "p2_all_feats_3enc_blend",
    ]
    preds: dict[str, dict[int, np.ndarray]] = {k: {} for k in cand_keys}

    for seed in SEEDS:
        print(f"Running Phase 2 Seed {seed}...", flush=True)
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(gkf.split(df, y, groups=groups))

        oof = {
            name: np.zeros(len(df), dtype=np.float64)
            for name in [
                "tf_v2", "tf_uk", "tf_lex", "tf_lm", "tf_task", "tf_all",
                "mpnet", "bge", "gte", "stack_uk_3enc", "stack_all_3enc",
            ]
        }

        for tr_idx, val_idx in folds:
            val_tf_v2 = fit_predict_tfidf_fold(texts, X_num_v2, y, tr_idx, val_idx)
            val_tf_uk = fit_predict_tfidf_fold(texts, X_num_uk, y, tr_idx, val_idx)
            val_tf_lex = fit_predict_tfidf_fold(texts, X_num_lex, y, tr_idx, val_idx)
            val_tf_lm = fit_predict_tfidf_fold(texts, X_num_lm, y, tr_idx, val_idx)
            val_tf_task = fit_predict_tfidf_fold(texts, X_num_task, y, tr_idx, val_idx)
            val_tf_all = fit_predict_tfidf_fold(texts, X_num_all_p2, y, tr_idx, val_idx)

            val_mp = fit_predict_mpnet_fold(X_emb, y, tr_idx, val_idx)
            val_bg = fit_predict_mpnet_fold(X_bge, y, tr_idx, val_idx)
            val_gt = fit_predict_mpnet_fold(X_gte, y, tr_idx, val_idx)

            oof["tf_v2"][val_idx] = val_tf_v2
            oof["tf_uk"][val_idx] = val_tf_uk
            oof["tf_lex"][val_idx] = val_tf_lex
            oof["tf_lm"][val_idx] = val_tf_lm
            oof["tf_task"][val_idx] = val_tf_task
            oof["tf_all"][val_idx] = val_tf_all
            oof["mpnet"][val_idx] = val_mp
            oof["bge"][val_idx] = val_bg
            oof["gte"][val_idx] = val_gt

            # Inner 5-fold GroupKFold inside tr_idx to stack 1D per-encoder Ridge predictions cleanly
            in_gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
            in_tf_uk = np.zeros(len(tr_idx))
            in_tf_all = np.zeros(len(tr_idx))
            in_mp = np.zeros(len(tr_idx))
            in_bg = np.zeros(len(tr_idx))
            in_gt = np.zeros(len(tr_idx))
            for itr, ival in in_gkf.split(np.zeros(len(tr_idx)), y[tr_idx], groups=groups[tr_idx]):
                atr, ava = tr_idx[itr], tr_idx[ival]
                in_tf_uk[ival] = fit_predict_tfidf_fold(texts, X_num_uk, y, atr, ava)
                in_tf_all[ival] = fit_predict_tfidf_fold(texts, X_num_all_p2, y, atr, ava)
                in_mp[ival] = fit_predict_mpnet_fold(X_emb, y, atr, ava)
                in_bg[ival] = fit_predict_mpnet_fold(X_bge, y, atr, ava)
                in_gt[ival] = fit_predict_mpnet_fold(X_gte, y, atr, ava)

            oof["stack_uk_3enc"][val_idx] = stack_1d_branches_fold(
                [in_tf_uk, in_mp, in_bg, in_gt],
                [val_tf_uk, val_mp, val_bg, val_gt],
                y[tr_idx],
            )
            oof["stack_all_3enc"][val_idx] = stack_1d_branches_fold(
                [in_tf_all, in_mp, in_bg, in_gt],
                [val_tf_all, val_mp, val_bg, val_gt],
                y[tr_idx],
            )

        enc3_mean = (oof["mpnet"] + oof["bge"] + oof["gte"]) / 3.0
        raw_map = {
            "v2_active_baseline": 0.6 * oof["tf_v2"] + 0.4 * oof["mpnet"],
            "v2_no_grammar_base": 0.6 * oof["tf_uk"] + 0.4 * oof["mpnet"],
            "p2_1_plus_lexical": 0.6 * oof["tf_lex"] + 0.4 * oof["mpnet"],
            "p2_2_plus_lm_surprisal": 0.6 * oof["tf_lm"] + 0.4 * oof["mpnet"],
            "p2_4_plus_task_feats": 0.6 * oof["tf_task"] + 0.4 * oof["mpnet"],
            "p2_all_feats_mpnet": 0.6 * oof["tf_all"] + 0.4 * oof["mpnet"],
            "p2_5_bge_only_iso": 0.6 * oof["tf_uk"] + 0.4 * oof["bge"],
            "p2_5_gte_only_iso": 0.6 * oof["tf_uk"] + 0.4 * oof["gte"],
            "p2_5_stack_3enc_uk": oof["stack_uk_3enc"],
            "p2_5_blend_3enc_uk": 0.5 * oof["tf_uk"] + 0.5 * enc3_mean,
            "p2_all_feats_3enc_stack": oof["stack_all_3enc"],
            "p2_all_feats_3enc_blend": 0.5 * oof["tf_all"] + 0.5 * enc3_mean,
        }
        for k, raw in raw_map.items():
            preds[k][seed] = apply_oof_isotonic_fold(raw, y, folds)

    # Extra reported holdout fold (1,066 -> 199)
    print("Computing extra reported holdout fold (n=199)...", flush=True)
    gkf_hold = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    hold_folds = list(gkf_hold.split(df.iloc[tr_hold_idx], y[tr_hold_idx], groups=groups[tr_hold_idx]))

    ex_tf = {
        "v2": fit_predict_tfidf_fold(texts, X_num_v2, y, tr_hold_idx, te_hold_idx),
        "uk": fit_predict_tfidf_fold(texts, X_num_uk, y, tr_hold_idx, te_hold_idx),
        "lex": fit_predict_tfidf_fold(texts, X_num_lex, y, tr_hold_idx, te_hold_idx),
        "lm": fit_predict_tfidf_fold(texts, X_num_lm, y, tr_hold_idx, te_hold_idx),
        "task": fit_predict_tfidf_fold(texts, X_num_task, y, tr_hold_idx, te_hold_idx),
        "all": fit_predict_tfidf_fold(texts, X_num_all_p2, y, tr_hold_idx, te_hold_idx),
    }
    ex_mp = fit_predict_mpnet_fold(X_emb, y, tr_hold_idx, te_hold_idx)
    ex_bg = fit_predict_mpnet_fold(X_bge, y, tr_hold_idx, te_hold_idx)
    ex_gt = fit_predict_mpnet_fold(X_gte, y, tr_hold_idx, te_hold_idx)

    hold_oof = {
        k: np.zeros(len(tr_hold_idx))
        for k in ["tf_v2", "tf_uk", "tf_lex", "tf_lm", "tf_task", "tf_all", "mpnet", "bge", "gte"]
    }
    for itr, ival in hold_folds:
        atr, ava = tr_hold_idx[itr], tr_hold_idx[ival]
        hold_oof["tf_v2"][ival] = fit_predict_tfidf_fold(texts, X_num_v2, y, atr, ava)
        hold_oof["tf_uk"][ival] = fit_predict_tfidf_fold(texts, X_num_uk, y, atr, ava)
        hold_oof["tf_lex"][ival] = fit_predict_tfidf_fold(texts, X_num_lex, y, atr, ava)
        hold_oof["tf_lm"][ival] = fit_predict_tfidf_fold(texts, X_num_lm, y, atr, ava)
        hold_oof["tf_task"][ival] = fit_predict_tfidf_fold(texts, X_num_task, y, atr, ava)
        hold_oof["tf_all"][ival] = fit_predict_tfidf_fold(texts, X_num_all_p2, y, atr, ava)
        hold_oof["mpnet"][ival] = fit_predict_mpnet_fold(X_emb, y, atr, ava)
        hold_oof["bge"][ival] = fit_predict_mpnet_fold(X_bge, y, atr, ava)
        hold_oof["gte"][ival] = fit_predict_mpnet_fold(X_gte, y, atr, ava)

    ex_stack_uk = stack_1d_branches_fold(
        [hold_oof["tf_uk"], hold_oof["mpnet"], hold_oof["bge"], hold_oof["gte"]],
        [ex_tf["uk"], ex_mp, ex_bg, ex_gt],
        y[tr_hold_idx],
    )
    ex_stack_all = stack_1d_branches_fold(
        [hold_oof["tf_all"], hold_oof["mpnet"], hold_oof["bge"], hold_oof["gte"]],
        [ex_tf["all"], ex_mp, ex_bg, ex_gt],
        y[tr_hold_idx],
    )

    # For isotonic calibration of stacked models on holdout, use simple CV over holdout OOFs
    hold_stack_uk_oof = np.zeros(len(tr_hold_idx))
    hold_stack_all_oof = np.zeros(len(tr_hold_idx))
    for itr, ival in hold_folds:
        hold_stack_uk_oof[ival] = stack_1d_branches_fold(
            [hold_oof["tf_uk"][itr], hold_oof["mpnet"][itr], hold_oof["bge"][itr], hold_oof["gte"][itr]],
            [hold_oof["tf_uk"][ival], hold_oof["mpnet"][ival], hold_oof["bge"][ival], hold_oof["gte"][ival]],
            y[tr_hold_idx][itr],
        )
        hold_stack_all_oof[ival] = stack_1d_branches_fold(
            [hold_oof["tf_all"][itr], hold_oof["mpnet"][itr], hold_oof["bge"][itr], hold_oof["gte"][itr]],
            [hold_oof["tf_all"][ival], hold_oof["mpnet"][ival], hold_oof["bge"][ival], hold_oof["gte"][ival]],
            y[tr_hold_idx][itr],
        )

    def _iso(tr_raw, te_raw):
        return IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(tr_raw, y[tr_hold_idx]).predict(te_raw)

    hold_enc3 = (hold_oof["mpnet"] + hold_oof["bge"] + hold_oof["gte"]) / 3.0
    ex_enc3 = (ex_mp + ex_bg + ex_gt) / 3.0

    extra_map = {
        "v2_active_baseline": _iso(0.6 * hold_oof["tf_v2"] + 0.4 * hold_oof["mpnet"], 0.6 * ex_tf["v2"] + 0.4 * ex_mp),
        "v2_no_grammar_base": _iso(0.6 * hold_oof["tf_uk"] + 0.4 * hold_oof["mpnet"], 0.6 * ex_tf["uk"] + 0.4 * ex_mp),
        "p2_1_plus_lexical": _iso(0.6 * hold_oof["tf_lex"] + 0.4 * hold_oof["mpnet"], 0.6 * ex_tf["lex"] + 0.4 * ex_mp),
        "p2_2_plus_lm_surprisal": _iso(0.6 * hold_oof["tf_lm"] + 0.4 * hold_oof["mpnet"], 0.6 * ex_tf["lm"] + 0.4 * ex_mp),
        "p2_4_plus_task_feats": _iso(0.6 * hold_oof["tf_task"] + 0.4 * hold_oof["mpnet"], 0.6 * ex_tf["task"] + 0.4 * ex_mp),
        "p2_all_feats_mpnet": _iso(0.6 * hold_oof["tf_all"] + 0.4 * hold_oof["mpnet"], 0.6 * ex_tf["all"] + 0.4 * ex_mp),
        "p2_5_bge_only_iso": _iso(0.6 * hold_oof["tf_uk"] + 0.4 * hold_oof["bge"], 0.6 * ex_tf["uk"] + 0.4 * ex_bg),
        "p2_5_gte_only_iso": _iso(0.6 * hold_oof["tf_uk"] + 0.4 * hold_oof["gte"], 0.6 * ex_tf["uk"] + 0.4 * ex_gt),
        "p2_5_stack_3enc_uk": _iso(hold_stack_uk_oof, ex_stack_uk),
        "p2_5_blend_3enc_uk": _iso(0.5 * hold_oof["tf_uk"] + 0.5 * hold_enc3, 0.5 * ex_tf["uk"] + 0.5 * ex_enc3),
        "p2_all_feats_3enc_stack": _iso(hold_stack_all_oof, ex_stack_all),
        "p2_all_feats_3enc_blend": _iso(0.5 * hold_oof["tf_all"] + 0.5 * hold_enc3, 0.5 * ex_tf["all"] + 0.5 * ex_enc3),
    }

    notes_map = {
        "v2_active_baseline": "Active v2: 0.6 TFIDF(UK+gram) + 0.4 MPNet + Isotonic",
        "v2_no_grammar_base": "v2 without grammar_heuristic_rate (Phase 0.3 base)",
        "p2_1_plus_lexical": "+ wordfreq Zipf / AWL / bigram TTR / hapax / -ly / long8+ (8 feats)",
        "p2_2_plus_lm_surprisal": "+ distilgpt2 mean / p90 / max token surprisal (3 feats)",
        "p2_4_plus_task_feats": "+ T1/T2 task cues & cohesive devices by type (14 feats)",
        "p2_all_feats_mpnet": "+ all Phase 2 feature groups (25 feats) + MPNet",
        "p2_5_bge_only_iso": "0.6 TFIDF_uk + 0.4 BAAI/bge-base-en-v1.5 + Isotonic",
        "p2_5_gte_only_iso": "0.6 TFIDF_uk + 0.4 thenlper/gte-base + Isotonic",
        "p2_5_stack_3enc_uk": "RidgeCV stack of 1D preds (TFIDF_uk, MPNet, BGE, GTE) + Isotonic",
        "p2_5_blend_3enc_uk": "0.5 TFIDF_uk + 0.5 mean(MPNet, BGE, GTE) + Isotonic",
        "p2_all_feats_3enc_stack": "RidgeCV stack of 1D preds (TFIDF_all_p2, MPNet, BGE, GTE) + Isotonic",
        "p2_all_feats_3enc_blend": "0.5 TFIDF_all_p2 + 0.5 mean(MPNet, BGE, GTE) + Isotonic",
    }

    ref_v2 = preds["v2_active_baseline"]
    ref_uk = preds["v2_no_grammar_base"]
    summaries = []
    for k in cand_keys:
        s_row = summarize_candidate(k, y, tasks, groups, preds[k], ref_v2, extra_map[k], is_test, notes=notes_map[k])
        s_row["vs_uk_base_ci"] = paired_cluster_bootstrap_ci(y, preds[k], ref_uk, groups)
        summaries.append(s_row)

    out_rows = []
    for s in summaries:
        flat = {k: v for k, v in s.items() if k not in ("vs_v2_ci", "vs_uk_base_ci", "extra_test_ids_fold")}
        flat["mae_imp_vs_v2"] = s["vs_v2_ci"]["mae_imp_mean"]
        flat["mae_ci95_vs_v2"] = str(s["vs_v2_ci"]["mae_imp_ci95"])
        flat["excludes_zero_vs_v2"] = s["vs_v2_ci"]["mae_excludes_zero"]
        flat["qwk_imp_vs_v2"] = s["vs_v2_ci"]["qwk_imp_mean"]
        flat["qwk_ci95_vs_v2"] = str(s["vs_v2_ci"]["qwk_imp_ci95"])
        flat["mae_imp_vs_uk"] = s["vs_uk_base_ci"]["mae_imp_mean"]
        flat["mae_ci95_vs_uk"] = str(s["vs_uk_base_ci"]["mae_imp_ci95"])
        flat["excludes_zero_vs_uk"] = s["vs_uk_base_ci"]["mae_excludes_zero"]
        flat["extra_fold_mae"] = s["extra_test_ids_fold"]["mae"]
        flat["extra_fold_qwk"] = s["extra_test_ids_fold"]["qwk"]
        out_rows.append(flat)
    pd.DataFrame(out_rows).to_csv(PHASE2_CSV, index=False)

    with open(PHASE2_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "protocol": "Phase 2 | Merged 1,265 rows | 3x5 GroupKFold | paired CI vs active v2 and vs UK base",
                "summaries": summaries,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            f,
            indent=2,
        )

    print(f"\n=== PHASE 2: FEATURE & MULTI-ENCODER 3x5 GROUPKFOLD RESULTS (1,265 rows, {time.time()-t0:.1f}s) ===")
    for s in summaries:
        ci = s["vs_v2_ci"]
        ciu = s["vs_uk_base_ci"]
        print(
            f"{s['experiment']:24s} | MAE={s['mae']:.4f} | W0.5={s['within_0_5']:.2f}% | QWK={s['qwk']:.4f} | "
            f"T1={s['t1_mae']:.3f}/{s['t1_qwk']:.3f} T2={s['t2_mae']:.3f}/{s['t2_qwk']:.3f} | "
            f"low={s['low_mae']:.3f} mid={s['mid_mae']:.3f} high={s['high_mae']:.3f} | "
            f"dMAE_v2={ci['mae_imp_mean']:+.4f} {ci['mae_imp_ci95']} (ex0={ci['mae_excludes_zero']}) | "
            f"dMAE_uk={ciu['mae_imp_mean']:+.4f} {ciu['mae_imp_ci95']}"
        )


if __name__ == "__main__":
    main()
