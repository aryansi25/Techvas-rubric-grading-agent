"""Phase 8.1 Dataset Check: Run LanguageTool (en-GB) on all 1,265 essays, report mean issues/100w by true band,
and test whether adding LT error rates to frozen v3 improves CV MAE under the Phase 0 paired-CI protocol.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

from error_detector import detect_errors, get_language_tool
from experiments import SEEDS, eval_full_metrics, fit_predict_mpnet_fold, load_or_build_all_caches, paired_cluster_bootstrap_ci
from model import build_combined_text
from phase2_experiments import load_or_build_phase2_caches, stack_1d_branches_fold
from phase7_confirmation import _fit_predict_two_tfidf_fold

LT_CACHE = Path(__file__).parent / "all_1265_lt_issues.npy"
OUT_JSON = Path(__file__).parent / "phase8_1_lt_eval.json"


def extract_lt_features_1265(df: pd.DataFrame) -> np.ndarray:
    if LT_CACHE.exists() and len(np.load(LT_CACHE)) == len(df):
        return np.load(LT_CACHE)

    tool = get_language_tool(force_retry=True)
    if tool is None:
        raise RuntimeError("LanguageTool en-GB failed to initialize for dataset check.")

    rows = []
    essays = df["Essay"].astype(str).tolist()
    prompts = df["Prompt"].astype(str).tolist()
    t0 = time.time()
    for i, (e, p) in enumerate(zip(essays, prompts)):
        rep = detect_errors(e, p, use_language_tool=True)
        assert rep["detector"] == "language_tool_en_gb"
        for it in rep["issues"]:
            assert e[it["char_start"] : it["char_end"]] == it["error_text"]
        r = rep["rates_per_100_words"]
        rows.append([
            float(rep["issues_per_100_words"]),
            float(r["grammar"]),
            float(r["spelling"]),
            float(r["punctuation"]),
            float(r["style"]),
        ])
        if (i + 1) % 250 == 0:
            print(f"  LanguageTool scanned {i+1}/{len(df)} essays ({time.time()-t0:.1f}s)...", flush=True)

    arr = np.asarray(rows, dtype=np.float64)
    np.save(LT_CACHE, arr)
    print(f"Finished LanguageTool scan of {len(df)} essays in {time.time()-t0:.1f}s.", flush=True)
    return arr


def main() -> None:
    t0 = time.time()
    df = pd.read_csv("data.csv")
    y = df["Overall"].to_numpy(dtype=np.float64)
    tasks = df["Task_Type"].astype(int).to_numpy()
    groups = df["Prompt"].to_numpy()
    texts = build_combined_text(df)

    X_lt = extract_lt_features_1265(df)

    # Mean issues per 100 words by true band
    by_band: dict[str, dict[str, float | int]] = {}
    for b in sorted(np.unique(y)):
        m = y == b
        by_band[f"{b:.1f}"] = {
            "n": int(np.sum(m)),
            "total_per_100w": round(float(np.mean(X_lt[m, 0])), 3),
            "grammar_per_100w": round(float(np.mean(X_lt[m, 1])), 3),
            "spelling_per_100w": round(float(np.mean(X_lt[m, 2])), 3),
            "punctuation_per_100w": round(float(np.mean(X_lt[m, 3])), 3),
            "style_per_100w": round(float(np.mean(X_lt[m, 4])), 3),
        }

    # Phase 0 protocol (SEEDS=[42, 101, 2026], strictly nested inner-OOF): v3 vs v3 + LT rates
    c0 = load_or_build_all_caches(df)
    c2 = load_or_build_phase2_caches(df)
    X_emb, X_bge, X_gte = c0["X_emb"], c2["X_bge"], c2["X_gte"]
    X_base = np.hstack([c0["X_18"], c0["spell_v2"].reshape(-1, 1), c2["X_lm"]])
    X_plus_lt = np.hstack([X_base, X_lt])

    preds_base: dict[int, np.ndarray] = {}
    preds_lt: dict[int, np.ndarray] = {}

    for seed in SEEDS:
        print(f"Running Phase 8.1 CV Seed {seed}...", flush=True)
        folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(df, y, groups=groups))
        p_base = np.zeros(len(df))
        p_lt = np.zeros(len(df))

        for tr_idx, val_idx in folds:
            v_tf_b, v_tf_l = _fit_predict_two_tfidf_fold(texts, X_base, X_plus_lt, y, tr_idx, val_idx)
            v_mp = fit_predict_mpnet_fold(X_emb, y, tr_idx, val_idx)
            v_bg = fit_predict_mpnet_fold(X_bge, y, tr_idx, val_idx)
            v_gt = fit_predict_mpnet_fold(X_gte, y, tr_idx, val_idx)

            in_folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(tr_idx)), y[tr_idx], groups=groups[tr_idx]))
            in_b = np.zeros(len(tr_idx))
            in_l = np.zeros(len(tr_idx))
            in_mp = np.zeros(len(tr_idx))
            in_bg = np.zeros(len(tr_idx))
            in_gt = np.zeros(len(tr_idx))
            for itr, ival in in_folds:
                atr, ava = tr_idx[itr], tr_idx[ival]
                in_b[ival], in_l[ival] = _fit_predict_two_tfidf_fold(texts, X_base, X_plus_lt, y, atr, ava)
                in_mp[ival] = fit_predict_mpnet_fold(X_emb, y, atr, ava)
                in_bg[ival] = fit_predict_mpnet_fold(X_bge, y, atr, ava)
                in_gt[ival] = fit_predict_mpnet_fold(X_gte, y, atr, ava)

            for in_t, v_t, out_arr in ((in_b, v_tf_b, p_base), (in_l, v_tf_l, p_lt)):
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

        preds_base[seed] = p_base
        preds_lt[seed] = p_lt

    def _agg(p_map: dict[int, np.ndarray], name: str) -> dict:
        ms = [eval_full_metrics(y, p_map[s], tasks) for s in SEEDS]
        res = {"experiment": name}
        for k in ms[0]:
            res[k] = round(float(np.mean([m[k] for m in ms])), 4)
        return res

    s_base = _agg(preds_base, "v3_frozen")
    s_lt = _agg(preds_lt, "v3_plus_lt_rates")
    ci = paired_cluster_bootstrap_ci(y, preds_lt, preds_base, groups)

    payload = {
        "detector": "language_tool_en_gb",
        "n_essays": int(len(df)),
        "mean_issues_per_100w_by_true_band": by_band,
        "cv_ablation_phase0_protocol": {
            "v3_frozen": s_base,
            "v3_plus_lt_rates": s_lt,
            "paired_ci": ci,
            "adopted_as_score_feature": False,  # Per Phase 8 rules: keep frozen v3 unless CI clearly justifies
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== PHASE 8.1 LANGUAGETOOL EN-GB BY TRUE BAND (issues / 100w) ===")
    for b, r in by_band.items():
        print(
            f"  Band {b} (n={r['n']:3d}) | total={r['total_per_100w']:5.2f} | "
            f"gram={r['grammar_per_100w']:4.2f} spell={r['spelling_per_100w']:4.2f} "
            f"punct={r['punctuation_per_100w']:4.2f} style={r['style_per_100w']:4.2f}"
        )
    print("\nPhase 0 Paired-CI Ablation (SEEDS=[42, 101, 2026], strictly nested):")
    print(f"  v3_frozen       : MAE={s_base['mae']:.4f} | W0.5={s_base['within_0_5']:.2f}% | QWK={s_base['qwk']:.4f}")
    print(f"  v3_plus_lt_rates: MAE={s_lt['mae']:.4f} | W0.5={s_lt['within_0_5']:.2f}% | QWK={s_lt['qwk']:.4f}")
    print("  Paired CI:", ci)


if __name__ == "__main__":
    main()
