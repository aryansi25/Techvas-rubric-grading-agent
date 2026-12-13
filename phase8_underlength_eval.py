"""Phase 8.5 Under-Length OOF Evaluation: mean signed error by task and CV comparison of cap/shift rules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from model import WORD_RE, round_to_half_band

IN_NPZ = Path(__file__).parent / "phase7_2_confirmation_oof.npz"
OUT_JSON = Path(__file__).parent / "phase8_5_underlength.json"


def main() -> None:
    df = pd.read_csv("data.csv")
    wcs = np.array([len(WORD_RE.findall(str(e))) for e in df["Essay"]], dtype=int)
    tasks = df["Task_Type"].astype(int).to_numpy()
    mins = np.where(tasks == 1, 150, 250)
    under_mask = wcs < mins
    under_very_short = wcs < (mins - 30)  # e.g. <120 T1 or <220 T2

    d = np.load(IN_NPZ, allow_pickle=True)
    y = d["y"]
    seeds = [int(s) for s in d["seeds"]]

    def _slice_stats(mask: np.ndarray, label: str) -> dict:
        if not np.any(mask):
            return {"label": label, "n_essays": 0}
        signed_list, mae_list, over_pct_list = [], [], []
        true_vals = y[mask]
        pred_stack = np.vstack([round_to_half_band(d[f"s{s}_v3_oof"][mask]) for s in seeds])
        for p_s in pred_stack:
            err = p_s - true_vals
            signed_list.append(float(np.mean(err)))
            mae_list.append(float(np.mean(np.abs(err))))
            over_pct_list.append(float(np.mean(err > 0) * 100.0))
        return {
            "label": label,
            "n_essays": int(np.sum(mask)),
            "true_mean": round(float(np.mean(true_vals)), 3),
            "true_max": round(float(np.max(true_vals)), 1),
            "pred_mean": round(float(np.mean(pred_stack)), 3),
            "mean_signed_error": round(float(np.mean(signed_list)), 4),
            "mae": round(float(np.mean(mae_list)), 4),
            "overpredicted_pct": round(float(np.mean(over_pct_list)), 1),
        }

    overall_u = _slice_stats(under_mask, "all_under_min")
    t1_u = _slice_stats(under_mask & (tasks == 1), "task1_under_150")
    t2_u = _slice_stats(under_mask & (tasks == 2), "task2_under_250")
    very_short_u = _slice_stats(under_very_short, "very_short_under_min_minus_30")

    # Evaluate documented rules on CV (only apply per-fold CV check; report baseline vs shifts vs caps)
    # Test rules applied ONLY when under_min_words == True
    y_all = np.concatenate([y for _ in seeds])
    p_all = np.concatenate([d[f"s{s}_v3_oof"] for s in seeds])
    m_all = np.concatenate([under_mask for _ in seeds])
    t_all = np.concatenate([tasks for _ in seeds])

    candidates: list[dict] = []
    # 0. No rule (baseline)
    base_b = round_to_half_band(p_all)
    candidates.append({
        "rule": "none_baseline",
        "overall_mae": round(float(np.mean(np.abs(base_b - y_all))), 4),
        "under_min_mae": round(float(np.mean(np.abs(base_b[m_all] - y_all[m_all]))), 4),
        "under_min_signed_err": round(float(np.mean(base_b[m_all] - y_all[m_all])), 4),
        "t1_under_mae": round(float(np.mean(np.abs(base_b[m_all & (t_all == 1)] - y_all[m_all & (t_all == 1)]))), 4),
        "t2_under_mae": round(float(np.mean(np.abs(base_b[m_all & (t_all == 2)] - y_all[m_all & (t_all == 2)]))), 4),
    })

    # Shift rules: pred - delta
    for delta in (0.25, 0.5, 0.75, 1.0):
        p_adj = p_all.copy()
        p_adj[m_all] = np.clip(p_adj[m_all] - delta, 0.0, 9.0)
        b_adj = round_to_half_band(p_adj)
        candidates.append({
            "rule": f"shift_minus_{delta}",
            "overall_mae": round(float(np.mean(np.abs(b_adj - y_all))), 4),
            "under_min_mae": round(float(np.mean(np.abs(b_adj[m_all] - y_all[m_all]))), 4),
            "under_min_signed_err": round(float(np.mean(b_adj[m_all] - y_all[m_all])), 4),
            "t1_under_mae": round(float(np.mean(np.abs(b_adj[m_all & (t_all == 1)] - y_all[m_all & (t_all == 1)]))), 4),
            "t2_under_mae": round(float(np.mean(np.abs(b_adj[m_all & (t_all == 2)] - y_all[m_all & (t_all == 2)]))), 4),
        })

    # Cap rules: min(pred, cap)
    for cap in (5.5, 6.0, 6.5, 7.0, 7.5):
        p_adj = p_all.copy()
        p_adj[m_all] = np.minimum(p_adj[m_all], cap)
        b_adj = round_to_half_band(p_adj)
        candidates.append({
            "rule": f"cap_at_{cap}",
            "overall_mae": round(float(np.mean(np.abs(b_adj - y_all))), 4),
            "under_min_mae": round(float(np.mean(np.abs(b_adj[m_all] - y_all[m_all]))), 4),
            "under_min_signed_err": round(float(np.mean(b_adj[m_all] - y_all[m_all])), 4),
            "t1_under_mae": round(float(np.mean(np.abs(b_adj[m_all & (t_all == 1)] - y_all[m_all & (t_all == 1)]))), 4),
            "t2_under_mae": round(float(np.mean(np.abs(b_adj[m_all & (t_all == 2)] - y_all[m_all & (t_all == 2)]))), 4),
        })

    # Task-specific best CV (5-fold grouped cross-validation selection inside each seed)
    # Test shift/cap CV per fold cleanly
    groups = d["groups"]
    from sklearn.model_selection import StratifiedGroupKFold
    y_strata = np.round(y * 2.0).astype(int)
    cv_chosen = []
    grid_ops = [("none", 0.0)] + [("shift", d_) for d_ in (0.25, 0.5, 0.75)] + [("cap", c_) for c_ in (6.0, 6.5, 7.0, 7.5)]
    cv_errs_t1, cv_errs_t2, base_errs = [], [], []
    for seed in seeds:
        preds_s = d[f"s{seed}_v3_oof"]
        for tr_i, va_i in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(y, y_strata, groups=groups):
            best_op = ("none", 0.0)
            best_m = 99.0
            mtr = tr_i[under_mask[tr_i]]
            mva = va_i[under_mask[va_i]]
            for kind, val in grid_ops:
                p_t = preds_s[mtr].copy()
                if kind == "shift":
                    p_t = np.clip(p_t - val, 0.0, 9.0)
                elif kind == "cap":
                    p_t = np.minimum(p_t, val)
                mae_t = float(np.mean(np.abs(round_to_half_band(p_t) - y[mtr])))
                if mae_t < best_m:
                    best_m = mae_t
                    best_op = (kind, val)
            cv_chosen.append(best_op)
            p_v = preds_s[mva].copy()
            base_errs.extend(np.abs(round_to_half_band(p_v) - y[mva]).tolist())
            if best_op[0] == "shift":
                p_v = np.clip(p_v - best_op[1], 0.0, 9.0)
            elif best_op[0] == "cap":
                p_v = np.minimum(p_v, best_op[1])
            adj_e = np.abs(round_to_half_band(p_v) - y[mva])
            for e_val, tv in zip(adj_e, tasks[mva]):
                (cv_errs_t1 if tv == 1 else cv_errs_t2).append(float(e_val))

    payload = {
        "protocol": "Phase 8.5 Under-Length OOF Evaluation | Confirmation Seeds [7, 13, 99]",
        "counts": {
            "total_essays": int(len(df)),
            "under_min_total": int(np.sum(under_mask)),
            "task1_under_150": int(np.sum(under_mask & (tasks == 1))),
            "task2_under_250": int(np.sum(under_mask & (tasks == 2))),
        },
        "oof_slice_stats": {
            "overall_under_min": overall_u,
            "task1_under_150": t1_u,
            "task2_under_250": t2_u,
            "very_short_under_min_minus_30": very_short_u,
        },
        "rule_grid_evaluation": candidates,
        "cv_fold_selected_ops": [f"{k}:{v}" for k, v in cv_chosen],
        "cv_under_min_mae_baseline": round(float(np.mean(base_errs)), 4),
        "cv_under_min_mae_selected": round(float(np.mean(cv_errs_t1 + cv_errs_t2)), 4),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== PHASE 8.5 UNDER-LENGTH OOF ANALYSIS (SEEDS [7, 13, 99]) ===")
    for k, s in payload["oof_slice_stats"].items():
        print(
            f"  {k:30s} | n={s['n_essays']:3d} | true_mean={s['true_mean']:.2f} (max={s['true_max']:.1f}) | "
            f"pred_mean={s['pred_mean']:.2f} | signed_err={s['mean_signed_error']:+.4f} | MAE={s['mae']:.4f} | overpred={s['overpredicted_pct']:.1f}%"
        )
    print("\nCandidate Cap/Shift Rules on Under-Min Slice:")
    for c in candidates:
        print(
            f"  {c['rule']:18s} | overall_MAE={c['overall_mae']:.4f} | under_MAE={c['under_min_mae']:.4f} | "
            f"under_signed={c['under_min_signed_err']:+.4f} | T1={c['t1_under_mae']:.4f} T2={c['t2_under_mae']:.4f}"
        )
    print("CV fold-selected ops:", payload["cv_fold_selected_ops"])
    print(f"Nested CV under-min MAE: baseline={payload['cv_under_min_mae_baseline']:.4f} -> selected={payload['cv_under_min_mae_selected']:.4f}")


if __name__ == "__main__":
    main()
