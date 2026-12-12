"""Phase 2.6 rigorous check: does adding lex / task on top of LM+3enc give paired-CI gain over LM alone?"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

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
from phase2_experiments import load_or_build_phase2_caches, stack_1d_branches_fold


def main() -> None:
    t0 = time.time()
    df = pd.read_csv("data.csv")
    y = df["Overall"].to_numpy(dtype=np.float64)
    tasks = df["Task_Type"].astype(int).to_numpy()
    groups = df["Prompt"].to_numpy()
    texts = build_combined_text(df)

    c0 = load_or_build_all_caches(df)
    c2 = load_or_build_phase2_caches(df)

    X_emb, X_bge, X_gte = c0["X_emb"], c2["X_bge"], c2["X_gte"]
    X_uk = np.hstack([c0["X_18"], c0["spell_v2"].reshape(-1, 1)])
    X_v2 = np.hstack([X_uk, c0["grammar"].reshape(-1, 1)])
    X_lm = np.hstack([X_uk, c2["X_lm"]])
    X_lm_lex = np.hstack([X_lm, c2["X_lex"]])
    X_lm_task = np.hstack([X_lm, c2["X_task"]])
    X_all = np.hstack([X_lm, c2["X_lex"], c2["X_task"]])

    test_ids = set(pd.read_csv(TEST_IDS_PATH)["Essay_ID"].astype(str))
    is_test = df["Essay_ID"].astype(str).isin(test_ids).to_numpy()

    keys = ["v2_active", "lm_mpnet", "lm_3enc_stack", "lm_lex_3enc_stack", "lm_task_3enc_stack", "all_3enc_stack"]
    preds = {k: {} for k in keys}

    for seed in SEEDS:
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(gkf.split(df, y, groups=groups))
        oof = {k: np.zeros(len(df)) for k in ["tf_v2", "tf_lm", "mp", "st_lm", "st_lm_lex", "st_lm_task", "st_all"]}

        for tr_idx, val_idx in folds:
            oof["tf_v2"][val_idx] = fit_predict_tfidf_fold(texts, X_v2, y, tr_idx, val_idx)
            v_lm = fit_predict_tfidf_fold(texts, X_lm, y, tr_idx, val_idx)
            v_ll = fit_predict_tfidf_fold(texts, X_lm_lex, y, tr_idx, val_idx)
            v_lt = fit_predict_tfidf_fold(texts, X_lm_task, y, tr_idx, val_idx)
            v_al = fit_predict_tfidf_fold(texts, X_all, y, tr_idx, val_idx)
            v_mp = fit_predict_mpnet_fold(X_emb, y, tr_idx, val_idx)
            v_bg = fit_predict_mpnet_fold(X_bge, y, tr_idx, val_idx)
            v_gt = fit_predict_mpnet_fold(X_gte, y, tr_idx, val_idx)
            oof["tf_lm"][val_idx] = v_lm
            oof["mp"][val_idx] = v_mp

            in_gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
            in_m = {k: np.zeros(len(tr_idx)) for k in ["lm", "ll", "lt", "al", "mp", "bg", "gt"]}
            for itr, ival in in_gkf.split(np.zeros(len(tr_idx)), y[tr_idx], groups=groups[tr_idx]):
                atr, ava = tr_idx[itr], tr_idx[ival]
                in_m["lm"][ival] = fit_predict_tfidf_fold(texts, X_lm, y, atr, ava)
                in_m["ll"][ival] = fit_predict_tfidf_fold(texts, X_lm_lex, y, atr, ava)
                in_m["lt"][ival] = fit_predict_tfidf_fold(texts, X_lm_task, y, atr, ava)
                in_m["al"][ival] = fit_predict_tfidf_fold(texts, X_all, y, atr, ava)
                in_m["mp"][ival] = fit_predict_mpnet_fold(X_emb, y, atr, ava)
                in_m["bg"][ival] = fit_predict_mpnet_fold(X_bge, y, atr, ava)
                in_m["gt"][ival] = fit_predict_mpnet_fold(X_gte, y, atr, ava)

            oof["st_lm"][val_idx] = stack_1d_branches_fold([in_m["lm"], in_m["mp"], in_m["bg"], in_m["gt"]], [v_lm, v_mp, v_bg, v_gt], y[tr_idx])
            oof["st_lm_lex"][val_idx] = stack_1d_branches_fold([in_m["ll"], in_m["mp"], in_m["bg"], in_m["gt"]], [v_ll, v_mp, v_bg, v_gt], y[tr_idx])
            oof["st_lm_task"][val_idx] = stack_1d_branches_fold([in_m["lt"], in_m["mp"], in_m["bg"], in_m["gt"]], [v_lt, v_mp, v_bg, v_gt], y[tr_idx])
            oof["st_all"][val_idx] = stack_1d_branches_fold([in_m["al"], in_m["mp"], in_m["bg"], in_m["gt"]], [v_al, v_mp, v_bg, v_gt], y[tr_idx])

        preds["v2_active"][seed] = apply_oof_isotonic_fold(0.6 * oof["tf_v2"] + 0.4 * oof["mp"], y, folds)
        preds["lm_mpnet"][seed] = apply_oof_isotonic_fold(0.6 * oof["tf_lm"] + 0.4 * oof["mp"], y, folds)
        preds["lm_3enc_stack"][seed] = apply_oof_isotonic_fold(oof["st_lm"], y, folds)
        preds["lm_lex_3enc_stack"][seed] = apply_oof_isotonic_fold(oof["st_lm_lex"], y, folds)
        preds["lm_task_3enc_stack"][seed] = apply_oof_isotonic_fold(oof["st_lm_task"], y, folds)
        preds["all_3enc_stack"][seed] = apply_oof_isotonic_fold(oof["st_all"], y, folds)

    print(f"\n=== PHASE 2.6 STEPWISE ABLATION (elapsed {time.time()-t0:.1f}s) ===")
    for k in keys:
        s = summarize_candidate(k, y, tasks, groups, preds[k], preds["v2_active"], notes=k)
        ci_vs_lm = paired_cluster_bootstrap_ci(y, preds[k], preds["lm_mpnet"], groups)
        ci_vs_lm3 = paired_cluster_bootstrap_ci(y, preds[k], preds["lm_3enc_stack"], groups)
        print(
            f"{k:18s} | MAE={s['mae']:.4f} | W0.5={s['within_0_5']:.2f}% | QWK={s['qwk']:.4f} | "
            f"vs_v2={s['vs_v2_ci']['mae_imp_mean']:+.4f} {s['vs_v2_ci']['mae_imp_ci95']} | "
            f"vs_lm3={ci_vs_lm3['mae_imp_mean']:+.4f} {ci_vs_lm3['mae_imp_ci95']} (ex0={ci_vs_lm3['mae_excludes_zero']})"
        )


if __name__ == "__main__":
    main()
