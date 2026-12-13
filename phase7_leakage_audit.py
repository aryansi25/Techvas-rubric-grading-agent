"""Phase 7.1 Leakage Audit: Old (outer-OOF isotonic / leaky model.py stack+iso) vs Corrected Strictly Nested Inner-OOF CV.

Runs on the original selection seeds [42, 101, 2026] so differences reflect PURELY leakage removal.
Also measures old vs corrected leak-free conformal coverage inside each outer fold.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from checks import _band_bucket_name, _conformal_quantile
from experiments import (
    SEEDS,
    apply_oof_isotonic_fold,
    fit_predict_mpnet_fold,
    fit_predict_tfidf_fold,
    load_or_build_all_caches,
    paired_cluster_bootstrap_ci,
    summarize_candidate,
)
from model import build_combined_text
from phase2_experiments import load_or_build_phase2_caches, stack_1d_branches_fold

OUT_JSON = Path(__file__).parent / "phase7_1_leakage_audit.json"


def _conformal_hit_rate_nested(
    in_cal: np.ndarray,
    y_tr: np.ndarray,
    tasks_tr: np.ndarray,
    val_cal: np.ndarray,
    y_val: np.ndarray,
    tasks_val: np.ndarray,
    alpha: float = 0.20,
    min_bucket_n: int = 25,
) -> list[bool]:
    in_pb = np.round(np.clip(in_cal, 0.0, 9.0) * 2.0) / 2.0
    in_bks = np.array([_band_bucket_name(float(pb)) for pb in in_pb])
    val_pb = np.round(np.clip(val_cal, 0.0, 9.0) * 2.0) / 2.0
    val_bks = np.array([_band_bucket_name(float(pb)) for pb in val_pb])
    global_q = _conformal_quantile(np.abs(y_tr - in_cal), alpha=alpha)

    hits: list[bool] = []
    for i in range(len(val_cal)):
        tv = int(tasks_val[i])
        bk = str(val_bks[i])
        mask = (tasks_tr == tv) & (in_bks == bk)
        if int(np.sum(mask)) >= min_bucket_n:
            q = _conformal_quantile(np.abs(y_tr[mask] - in_cal[mask]), alpha=alpha)
        else:
            bk_mask = in_bks == bk
            q = _conformal_quantile(np.abs(y_tr[bk_mask] - in_cal[bk_mask]), alpha=alpha) if int(np.sum(bk_mask)) >= min_bucket_n else global_q
        lo = float(min(val_pb[i], np.round(np.clip(val_cal[i] - q, 0.0, 9.0) * 2.0) / 2.0))
        hi = float(max(val_pb[i], np.round(np.clip(val_cal[i] + q, 0.0, 9.0) * 2.0) / 2.0))
        hits.append(bool(lo <= y_val[i] <= hi))
    return hits


def run_cv_audit(
    df: pd.DataFrame,
    c0: dict[str, np.ndarray],
    c2: dict[str, np.ndarray],
    seeds: list[int],
    use_stratified: bool = False,
) -> dict[str, Any]:
    """Run old-leaky vs strictly-nested-leak-free CV on given seeds and return full predictions + summary."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = df["Overall"].to_numpy(dtype=np.float64)
    y_strata = np.round(y * 2.0).astype(int)
    tasks = df["Task_Type"].astype(int).to_numpy()
    groups = df["Prompt"].to_numpy()
    texts = build_combined_text(df)

    X_emb, X_bge, X_gte = c0["X_emb"], c2["X_bge"], c2["X_gte"]
    X_uk = np.hstack([c0["X_18"], c0["spell_v2"].reshape(-1, 1)])
    X_v2 = np.hstack([X_uk, c0["grammar"].reshape(-1, 1)])
    X_lm = np.hstack([X_uk, c2["X_lm"]])

    keys = [
        "v2_old_leaky_iso",
        "v2_corrected_nested",
        "v3_old_leaky_iso",
        "v3_old_modelpy_leaky_stack_iso",
        "v3_corrected_nested",
    ]
    preds: dict[str, dict[int, np.ndarray]] = {k: {} for k in keys}
    nested_cov_hits: dict[int, list[bool]] = {}
    nested_raw_stack: dict[int, np.ndarray] = {}

    for seed in seeds:
        print(f"  Seed {seed} (stratified={use_stratified})...", flush=True)
        if use_stratified:
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            folds = list(splitter.split(df, y_strata, groups=groups))
        else:
            splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
            folds = list(splitter.split(df, y, groups=groups))

        oof_tf_v2 = np.zeros(len(df))
        oof_tf_lm = np.zeros(len(df))
        oof_mp = np.zeros(len(df))
        oof_bg = np.zeros(len(df))
        oof_gt = np.zeros(len(df))

        v2_corr = np.zeros(len(df))
        v3_stack_inner_oof = np.zeros(len(df))
        v3_corr = np.zeros(len(df))
        cov_hits_seed: list[bool] = []

        for tr_idx, val_idx in folds:
            v_tf_v2 = fit_predict_tfidf_fold(texts, X_v2, y, tr_idx, val_idx)
            v_tf_lm = fit_predict_tfidf_fold(texts, X_lm, y, tr_idx, val_idx)
            v_mp = fit_predict_mpnet_fold(X_emb, y, tr_idx, val_idx)
            v_bg = fit_predict_mpnet_fold(X_bge, y, tr_idx, val_idx)
            v_gt = fit_predict_mpnet_fold(X_gte, y, tr_idx, val_idx)

            oof_tf_v2[val_idx] = v_tf_v2
            oof_tf_lm[val_idx] = v_tf_lm
            oof_mp[val_idx] = v_mp
            oof_bg[val_idx] = v_bg
            oof_gt[val_idx] = v_gt

            # Strictly inner 5-fold GroupKFold inside tr_idx (zero val_idx visibility)
            in_gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
            in_folds = list(in_gkf.split(np.zeros(len(tr_idx)), y[tr_idx], groups=groups[tr_idx]))
            in_v2 = np.zeros(len(tr_idx))
            in_lm = np.zeros(len(tr_idx))
            in_mp = np.zeros(len(tr_idx))
            in_bg = np.zeros(len(tr_idx))
            in_gt = np.zeros(len(tr_idx))
            for itr, ival in in_folds:
                atr, ava = tr_idx[itr], tr_idx[ival]
                in_v2[ival] = fit_predict_tfidf_fold(texts, X_v2, y, atr, ava)
                in_lm[ival] = fit_predict_tfidf_fold(texts, X_lm, y, atr, ava)
                in_mp[ival] = fit_predict_mpnet_fold(X_emb, y, atr, ava)
                in_bg[ival] = fit_predict_mpnet_fold(X_bge, y, atr, ava)
                in_gt[ival] = fit_predict_mpnet_fold(X_gte, y, atr, ava)

            # v2 strictly nested isotonic
            raw_v2_in = 0.6 * in_v2 + 0.4 * in_mp
            raw_v2_va = 0.6 * v_tf_v2 + 0.4 * v_mp
            iso_v2 = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(raw_v2_in, y[tr_idx])
            v2_corr[val_idx] = iso_v2.predict(raw_v2_va)

            # v3 strictly nested stacker
            val_stack = stack_1d_branches_fold([in_lm, in_mp, in_bg, in_gt], [v_tf_lm, v_mp, v_bg, v_gt], y[tr_idx])
            v3_stack_inner_oof[val_idx] = val_stack

            # Inner stack OOF inside tr_idx -> fits outer Isotonic strictly inside tr_idx
            in_stack = np.zeros(len(tr_idx))
            for itr, ival in in_folds:
                in_stack[ival] = stack_1d_branches_fold(
                    [in_lm[itr], in_mp[itr], in_bg[itr], in_gt[itr]],
                    [in_lm[ival], in_mp[ival], in_bg[ival], in_gt[ival]],
                    y[tr_idx[itr]],
                )
            iso_v3 = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(in_stack, y[tr_idx])
            val_cal = iso_v3.predict(val_stack)
            v3_corr[val_idx] = val_cal

            # Strictly inner calibrated residuals inside tr_idx for disjoint conformal calibration
            in_cal = np.zeros(len(tr_idx))
            for itr, ival in in_folds:
                iso_in = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(in_stack[itr], y[tr_idx[itr]])
                in_cal[ival] = iso_in.predict(in_stack[ival])

            cov_hits_seed.extend(
                _conformal_hit_rate_nested(
                    in_cal, y[tr_idx], tasks[tr_idx], val_cal, y[val_idx], tasks[val_idx]
                )
            )

        # Old leaky paths (reconstructed for exact measurement)
        preds["v2_old_leaky_iso"][seed] = apply_oof_isotonic_fold(0.6 * oof_tf_v2 + 0.4 * oof_mp, y, folds)
        preds["v2_corrected_nested"][seed] = v2_corr
        preds["v3_old_leaky_iso"][seed] = apply_oof_isotonic_fold(v3_stack_inner_oof, y, folds)

        M_outer = np.column_stack([oof_tf_lm, oof_mp, oof_bg, oof_gt])
        old_modelpy_stack = np.zeros(len(df))
        for tr_idx, val_idx in folds:
            sc_m = StandardScaler()
            meta_f = RidgeCV(alphas=np.array([1.0, 5.0, 10.0, 25.0, 50.0, 100.0]))
            meta_f.fit(sc_m.fit_transform(M_outer[tr_idx]), y[tr_idx])
            old_modelpy_stack[val_idx] = np.clip(meta_f.predict(sc_m.transform(M_outer[val_idx])), 0.0, 9.0)
        preds["v3_old_modelpy_leaky_stack_iso"][seed] = apply_oof_isotonic_fold(old_modelpy_stack, y, folds)

        preds["v3_corrected_nested"][seed] = v3_corr
        nested_cov_hits[seed] = cov_hits_seed
        nested_raw_stack[seed] = v3_stack_inner_oof

    return {
        "y": y,
        "tasks": tasks,
        "groups": groups,
        "preds": preds,
        "nested_cov_hits": nested_cov_hits,
    }


def main() -> None:
    t0 = time.time()
    df = pd.read_csv("data.csv")
    c0 = load_or_build_all_caches(df)
    c2 = load_or_build_phase2_caches(df)

    print("Running Phase 7.1 leakage audit on original selection seeds [42, 101, 2026]...", flush=True)
    res = run_cv_audit(df, c0, c2, seeds=SEEDS, use_stratified=False)
    y, tasks, groups, preds = res["y"], res["tasks"], res["groups"], res["preds"]

    # Summarize all variants vs v2_corrected_nested and vs old baselines
    summaries = []
    for k in [
        "v2_old_leaky_iso",
        "v2_corrected_nested",
        "v3_old_leaky_iso",
        "v3_old_modelpy_leaky_stack_iso",
        "v3_corrected_nested",
    ]:
        s = summarize_candidate(k, y, tasks, groups, preds[k], preds["v2_corrected_nested"], notes=k)
        summaries.append(s)

    ci_v3_corr_vs_v2_corr = paired_cluster_bootstrap_ci(y, preds["v3_corrected_nested"], preds["v2_corrected_nested"], groups)
    ci_v3_corr_vs_v3_old_iso = paired_cluster_bootstrap_ci(y, preds["v3_corrected_nested"], preds["v3_old_leaky_iso"], groups)
    ci_v3_corr_vs_old_modelpy = paired_cluster_bootstrap_ci(y, preds["v3_corrected_nested"], preds["v3_old_modelpy_leaky_stack_iso"], groups)
    ci_v2_corr_vs_v2_old = paired_cluster_bootstrap_ci(y, preds["v2_corrected_nested"], preds["v2_old_leaky_iso"], groups)
    nested_cov = float(np.mean([h for s in SEEDS for h in res["nested_cov_hits"][s]]))

    payload = {
        "protocol": "Phase 7.1 Leakage Audit | SEEDS=[42, 101, 2026] | Strictly nested inner-OOF stacker + inner-OOF isotonic + inner conformal",
        "findings": [
            "model.py:692-704 (pre-7.1) had stacker AND isotonic outer-fold leakage (fitted on M_oof[tr_idx] and oof_stack[tr_idx] from outer folds that included val_idx).",
            "experiments.py:243-253 (apply_oof_isotonic_fold, used in Phase 0/1/2 CV) had isotonic outer-fold leakage (fitted IsotonicRegression on raw_preds[tr_idx] from outer-fold models that saw val_idx).",
            "phase2_experiments.py:207-231 and phase2_ablation_check.py:67-82 stackers were CLEAN (inner 5-fold GroupKFold inside tr_idx), only isotonic had outer-OOF leakage.",
            "checks.py:150-219 evaluated conformal coverage using model.py oof_cal_preds (leaky) with mismatched random_state=123 folds.",
        ],
        "summaries": summaries,
        "comparisons": {
            "v3_corrected_vs_v2_corrected": ci_v3_corr_vs_v2_corr,
            "v3_corrected_vs_v3_old_leaky_iso": ci_v3_corr_vs_v3_old_iso,
            "v3_corrected_vs_v3_old_modelpy_stack_iso": ci_v3_corr_vs_old_modelpy,
            "v2_corrected_vs_v2_old_leaky_iso": ci_v2_corr_vs_v2_old,
        },
        "nested_conformal_empirical_coverage_80pct_target": round(nested_cov, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\n=== PHASE 7.1 LEAKAGE AUDIT RESULTS ({time.time()-t0:.1f}s) ===")
    for s in summaries:
        print(
            f"{s['experiment']:32s} | MAE={s['mae']:.4f}+/-{s['mae_std']:.4f} | W0.5={s['within_0_5']:.2f}% | "
            f"QWK={s['qwk']:.4f}+/-{s['qwk_std']:.4f} | T1={s['t1_mae']:.3f}/{s['t1_qwk']:.3f} T2={s['t2_mae']:.3f}/{s['t2_qwk']:.3f}"
        )
    print("v3_corrected vs v2_corrected CI:", ci_v3_corr_vs_v2_corr)
    print("v3_corrected vs v3_old_leaky_iso delta:", ci_v3_corr_vs_v3_old_iso)
    print("v3_corrected vs v3_old_modelpy_leaky delta:", ci_v3_corr_vs_old_modelpy)
    print("Nested conformal empirical coverage (80% target, pre-7.3 fix):", round(nested_cov, 4))


if __name__ == "__main__":
    main()
