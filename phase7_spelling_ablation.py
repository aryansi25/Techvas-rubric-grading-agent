"""Phase 7.5 Ablation Report: Real v1 spelling (no whitelist) vs UK-whitelist spelling with paired CIs.

Evaluates on confirmation seeds [7, 13, 99] (StratifiedGroupKFold by Prompt, strictly nested inner OOF)
both:
  (A) 50/50 TF-IDF + MPNet baseline (same setup as Phase 0 ablation)
  (B) Frozen v3_lm_3enc_stack_iso (with spell_v1 vs with spell_v2)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from experiments import (
    eval_full_metrics,
    fit_predict_mpnet_fold,
    load_or_build_all_caches,
    paired_cluster_bootstrap_ci,
)
from model import build_combined_text
from phase2_experiments import load_or_build_phase2_caches, stack_1d_branches_fold
from phase7_confirmation import CONF_SEEDS, _fit_predict_two_tfidf_fold

OUT_JSON = Path(__file__).parent / "phase7_5_spelling_ablation.json"
PHASE0_JSON = Path(__file__).parent / "experiments_phase0_summary.json"


def main() -> None:
    t0 = time.time()
    df = pd.read_csv("data.csv")
    y = df["Overall"].to_numpy(dtype=np.float64)
    y_strata = np.round(y * 2.0).astype(int)
    tasks = df["Task_Type"].astype(int).to_numpy()
    groups = df["Prompt"].to_numpy()
    texts = build_combined_text(df)

    c0 = load_or_build_all_caches(df)
    c2 = load_or_build_phase2_caches(df)

    X_emb, X_bge, X_gte = c0["X_emb"], c2["X_bge"], c2["X_gte"]
    X_18 = c0["X_18"]
    spell_v1 = c0["spell_v1"].reshape(-1, 1)
    spell_v2 = c0["spell_v2"].reshape(-1, 1)

    X_base_v1 = np.hstack([X_18, spell_v1])
    X_base_v2 = np.hstack([X_18, spell_v2])
    X_v3_v1 = np.hstack([X_18, spell_v1, c2["X_lm"]])
    X_v3_v2 = np.hstack([X_18, spell_v2, c2["X_lm"]])

    preds = {
        "blend50_v1_spell": {},
        "blend50_uk_spell": {},
        "v3_v1_spell": {},
        "v3_uk_spell": {},
    }

    for seed in CONF_SEEDS:
        print(f"Running spelling ablation seed {seed}...", flush=True)
        folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(df, y_strata, groups=groups))
        p_b50_v1 = np.zeros(len(df))
        p_b50_v2 = np.zeros(len(df))
        p_v3_v1 = np.zeros(len(df))
        p_v3_v2 = np.zeros(len(df))

        for tr_idx, val_idx in folds:
            tf_b1, tf_b2 = _fit_predict_two_tfidf_fold(texts, X_base_v1, X_base_v2, y, tr_idx, val_idx)
            tf_v1, tf_v2 = _fit_predict_two_tfidf_fold(texts, X_v3_v1, X_v3_v2, y, tr_idx, val_idx)
            v_mp = fit_predict_mpnet_fold(X_emb, y, tr_idx, val_idx)
            v_bg = fit_predict_mpnet_fold(X_bge, y, tr_idx, val_idx)
            v_gt = fit_predict_mpnet_fold(X_gte, y, tr_idx, val_idx)

            p_b50_v1[val_idx] = 0.5 * tf_b1 + 0.5 * v_mp
            p_b50_v2[val_idx] = 0.5 * tf_b2 + 0.5 * v_mp

            in_folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(tr_idx)), y[tr_idx], groups=groups[tr_idx]))
            in_t1 = np.zeros(len(tr_idx))
            in_t2 = np.zeros(len(tr_idx))
            in_mp = np.zeros(len(tr_idx))
            in_bg = np.zeros(len(tr_idx))
            in_gt = np.zeros(len(tr_idx))
            for itr, ival in in_folds:
                atr, ava = tr_idx[itr], tr_idx[ival]
                in_t1[ival], in_t2[ival] = _fit_predict_two_tfidf_fold(texts, X_v3_v1, X_v3_v2, y, atr, ava)
                in_mp[ival] = fit_predict_mpnet_fold(X_emb, y, atr, ava)
                in_bg[ival] = fit_predict_mpnet_fold(X_bge, y, atr, ava)
                in_gt[ival] = fit_predict_mpnet_fold(X_gte, y, atr, ava)

            for in_t, v_t, out_arr in ((in_t1, tf_v1, p_v3_v1), (in_t2, tf_v2, p_v3_v2)):
                val_st = stack_1d_branches_fold([in_t, in_mp, in_bg, in_gt], [v_t, v_mp, v_bg, v_gt], y[tr_idx])
                in_st = np.zeros(len(tr_idx))
                for itr, ival in in_folds:
                    in_st[ival] = stack_1d_branches_fold(
                        [in_t[itr], in_mp[itr], in_bg[itr], in_gt[itr]],
                        [in_t[ival], in_mp[ival], in_bg[ival], in_gt[ival]],
                        y[tr_idx[itr]],
                    )
                iso = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(in_st, y[tr_idx])
                out_arr[val_idx] = iso.predict(val_st)

        preds["blend50_v1_spell"][seed] = p_b50_v1
        preds["blend50_uk_spell"][seed] = p_b50_v2
        preds["v3_v1_spell"][seed] = p_v3_v1
        preds["v3_uk_spell"][seed] = p_v3_v2

    def _agg(k: str) -> dict:
        ms = [eval_full_metrics(y, preds[k][s], tasks) for s in CONF_SEEDS]
        out = {"experiment": k}
        for mk in ms[0]:
            out[mk] = round(float(np.mean([m[mk] for m in ms])), 4)
        return out

    ci_b50 = paired_cluster_bootstrap_ci(y, preds["blend50_uk_spell"], preds["blend50_v1_spell"], groups)
    ci_v3 = paired_cluster_bootstrap_ci(y, preds["v3_uk_spell"], preds["v3_v1_spell"], groups)

    phase0_ref = {}
    if PHASE0_JSON.exists():
        with open(PHASE0_JSON, encoding="utf-8") as f:
            p0 = json.load(f)
            phase0_ref = {
                "uk_vs_v1_50_50_seeds_42_101_2026": p0.get("paired_feature_ablations", {}).get("uk_whitelist_vs_v1_spell_50_50", {}),
            }

    payload = {
        "protocol": "Phase 7.5 Real v1 spelling (no UK whitelist) vs UK-whitelist spelling | Confirmation seeds [7, 13, 99]",
        "summaries": [_agg(k) for k in preds],
        "paired_cis_confirmation": {
            "uk_vs_v1_in_50_50_blend": ci_b50,
            "uk_vs_v1_in_v3_nested": ci_v3,
        },
        "earlier_phase0_reference": phase0_ref,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\n=== PHASE 7.5 SPELLING ABLATION RESULTS ({time.time()-t0:.1f}s) ===")
    for s in payload["summaries"]:
        print(
            f"{s['experiment']:18s} | MAE={s['mae']:.4f} | W0.5={s['within_0_5']:.2f}% | "
            f"QWK={s['qwk']:.4f} | T1={s['t1_mae']:.3f}/{s['t1_qwk']:.3f} T2={s['t2_mae']:.3f}/{s['t2_qwk']:.3f}"
        )
    print("UK vs v1 (50/50 blend) CI :", ci_b50)
    print("UK vs v1 (v3 nested)   CI :", ci_v3)
    if phase0_ref:
        print("Phase 0 [42,101,2026] 50/50 CI:", phase0_ref)


if __name__ == "__main__":
    main()
