"""Phase 7.2 Fresh Confirmation: Frozen v3_lm_3enc_stack_iso vs v2 on 3 NEW seeds [7, 13, 99].

Uses StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed) grouped by Prompt
(a genuinely different grouped partition from selection GroupKFold seeds [42, 101, 2026]),
strictly nested inner-OOF stacker and isotonic calibration (Phase 7.1),
and saves full OOF + disjoint fold calibration arrays to phase7_2_confirmation_oof.npz
for Phase 7.3 (conformal diagnostics) and Phase 7.4 (tail diagnostics).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from experiments import (
    fit_predict_mpnet_fold,
    load_or_build_all_caches,
    paired_cluster_bootstrap_ci,
    summarize_candidate,
)
from model import build_combined_text
from phase2_experiments import load_or_build_phase2_caches, stack_1d_branches_fold

CONF_SEEDS = [7, 13, 99]
OUT_JSON = Path(__file__).parent / "phase7_2_confirmation.json"
OUT_NPZ = Path(__file__).parent / "phase7_2_confirmation_oof.npz"


def _fit_predict_two_tfidf_fold(
    texts: list[str],
    X_a: np.ndarray,
    X_b: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    alpha: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit shared TF-IDF on tr_idx once and predict Ridge(alpha=10) for numeric matrices X_a and X_b."""
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True)
    tr_t = [texts[i] for i in tr_idx]
    va_t = [texts[i] for i in val_idx]
    Xw_tr, Xw_va = wv.fit_transform(tr_t), wv.transform(va_t)
    Xc_tr, Xc_va = cv.fit_transform(tr_t), cv.transform(va_t)

    preds_out: list[np.ndarray] = []
    for X_num in (X_a, X_b):
        sc = StandardScaler()
        Xs_tr = hstack([Xw_tr, Xc_tr, csr_matrix(sc.fit_transform(X_num[tr_idx]))]).tocsr()
        Xs_va = hstack([Xw_va, Xc_va, csr_matrix(sc.transform(X_num[val_idx]))]).tocsr()
        reg = Ridge(alpha=alpha, random_state=42).fit(Xs_tr, y[tr_idx])
        preds_out.append(np.clip(reg.predict(Xs_va), 0.0, 9.0))
    return preds_out[0], preds_out[1]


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
    X_uk = np.hstack([c0["X_18"], c0["spell_v2"].reshape(-1, 1)])
    X_v2 = np.hstack([X_uk, c0["grammar"].reshape(-1, 1)])
    X_lm = np.hstack([X_uk, c2["X_lm"]])

    preds_v2: dict[int, np.ndarray] = {}
    preds_v3: dict[int, np.ndarray] = {}
    npz_payload: dict[str, np.ndarray] = {
        "y": y,
        "tasks": tasks,
        "groups": groups,
        "seeds": np.array(CONF_SEEDS, dtype=int),
    }

    for seed in CONF_SEEDS:
        print(f"Running confirmation seed {seed} (StratifiedGroupKFold by Prompt)...", flush=True)
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(splitter.split(df, y_strata, groups=groups))

        v2_oof = np.zeros(len(df), dtype=np.float64)
        v3_oof = np.zeros(len(df), dtype=np.float64)
        fold_ids = np.zeros(len(df), dtype=int)

        for f_idx, (tr_idx, val_idx) in enumerate(folds):
            assert len(set(groups[tr_idx]) & set(groups[val_idx])) == 0, "Prompt leakage across fold!"
            fold_ids[val_idx] = f_idx

            v_tf_v2, v_tf_lm = _fit_predict_two_tfidf_fold(texts, X_v2, X_lm, y, tr_idx, val_idx)
            v_mp = fit_predict_mpnet_fold(X_emb, y, tr_idx, val_idx)
            v_bg = fit_predict_mpnet_fold(X_bge, y, tr_idx, val_idx)
            v_gt = fit_predict_mpnet_fold(X_gte, y, tr_idx, val_idx)

            in_gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
            in_folds = list(in_gkf.split(np.zeros(len(tr_idx)), y[tr_idx], groups=groups[tr_idx]))
            in_v2 = np.zeros(len(tr_idx), dtype=np.float64)
            in_lm = np.zeros(len(tr_idx), dtype=np.float64)
            in_mp = np.zeros(len(tr_idx), dtype=np.float64)
            in_bg = np.zeros(len(tr_idx), dtype=np.float64)
            in_gt = np.zeros(len(tr_idx), dtype=np.float64)
            for itr, ival in in_folds:
                atr, ava = tr_idx[itr], tr_idx[ival]
                in_v2[ival], in_lm[ival] = _fit_predict_two_tfidf_fold(texts, X_v2, X_lm, y, atr, ava)
                in_mp[ival] = fit_predict_mpnet_fold(X_emb, y, atr, ava)
                in_bg[ival] = fit_predict_mpnet_fold(X_bge, y, atr, ava)
                in_gt[ival] = fit_predict_mpnet_fold(X_gte, y, atr, ava)

            # v2 nested isotonic
            raw_v2_in = 0.6 * in_v2 + 0.4 * in_mp
            raw_v2_va = 0.6 * v_tf_v2 + 0.4 * v_mp
            iso_v2 = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(raw_v2_in, y[tr_idx])
            v2_oof[val_idx] = iso_v2.predict(raw_v2_va)

            # v3 nested stacker + nested isotonic
            val_stack = stack_1d_branches_fold([in_lm, in_mp, in_bg, in_gt], [v_tf_lm, v_mp, v_bg, v_gt], y[tr_idx])
            in_stack = np.zeros(len(tr_idx), dtype=np.float64)
            for itr, ival in in_folds:
                in_stack[ival] = stack_1d_branches_fold(
                    [in_lm[itr], in_mp[itr], in_bg[itr], in_gt[itr]],
                    [in_lm[ival], in_mp[ival], in_bg[ival], in_gt[ival]],
                    y[tr_idx[itr]],
                )
            iso_v3 = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(in_stack, y[tr_idx])
            v3_oof[val_idx] = iso_v3.predict(val_stack)

            # Inner calibrated OOF inside tr_idx ONLY (disjoint from val_idx for Phase 7.3 conformal calibration)
            in_cal = np.zeros(len(tr_idx), dtype=np.float64)
            for itr, ival in in_folds:
                iso_in = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip").fit(in_stack[itr], y[tr_idx[itr]])
                in_cal[ival] = iso_in.predict(in_stack[ival])

            npz_payload[f"s{seed}_f{f_idx}_tr_idx"] = tr_idx
            npz_payload[f"s{seed}_f{f_idx}_val_idx"] = val_idx
            npz_payload[f"s{seed}_f{f_idx}_in_cal"] = in_cal

        preds_v2[seed] = v2_oof
        preds_v3[seed] = v3_oof
        npz_payload[f"s{seed}_v2_oof"] = v2_oof
        npz_payload[f"s{seed}_v3_oof"] = v3_oof
        npz_payload[f"s{seed}_fold_ids"] = fold_ids

    np.savez_compressed(OUT_NPZ, **npz_payload)

    # Compute summary using exact confirmation seed keys
    from experiments import eval_full_metrics

    def _agg_conf(name: str, p_map: dict[int, np.ndarray], ref_map: dict[int, np.ndarray]) -> dict:
        sm = [eval_full_metrics(y, p_map[s], tasks) for s in CONF_SEEDS]
        agg = {"experiment": name}
        for k in sm[0]:
            vals = [m[k] for m in sm]
            agg[k] = round(float(np.mean(vals)), 4)
            if k in ("mae", "within_0_5", "qwk"):
                agg[f"{k}_std"] = round(float(np.std(vals)), 4)
        agg["vs_v2_ci"] = paired_cluster_bootstrap_ci(y, p_map, ref_map, groups)
        return agg

    s_v2 = _agg_conf("v2_confirmation", preds_v2, preds_v2)
    s_v3 = _agg_conf("v3_confirmation", preds_v3, preds_v2)

    payload = {
        "protocol": "Phase 7.2 Fresh Confirmation | SEEDS=[7, 13, 99] | StratifiedGroupKFold(5) by Prompt | Strict nested inner-OOF",
        "note": "Original selection CV on seeds [42, 101, 2026] is optimistic from model selection; these confirmation metrics are the headline estimate.",
        "summaries": [s_v2, s_v3],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\n=== PHASE 7.2 FRESH CONFIRMATION SEEDS [7, 13, 99] ({time.time()-t0:.1f}s) ===")
    for s in (s_v2, s_v3):
        ci = s["vs_v2_ci"]
        print(
            f"{s['experiment']:16s} | MAE={s['mae']:.4f}+/-{s['mae_std']:.4f} | W0.5={s['within_0_5']:.2f}%+/-{s['within_0_5_std']:.2f}% | "
            f"QWK={s['qwk']:.4f}+/-{s['qwk_std']:.4f} | T1={s['t1_mae']:.3f}/{s['t1_qwk']:.3f} T2={s['t2_mae']:.3f}/{s['t2_qwk']:.3f} | "
            f"dMAE={ci['mae_imp_mean']:+.4f} {ci['mae_imp_ci95']} (ex0={ci['mae_excludes_zero']}) | "
            f"dQWK={ci['qwk_imp_mean']:+.4f} {ci['qwk_imp_ci95']}"
        )


if __name__ == "__main__":
    main()
