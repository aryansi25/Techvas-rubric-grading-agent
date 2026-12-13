"""Phase 7.3 Conformal Diagnostics on Strictly Disjoint Folds (Confirmation Seeds [7, 13, 99]).

Compares:
  - old_unadjusted: q_80 = quantile(|y - p_cont|), then rounded to 0.5 bands (yields ~88.8% over-coverage)
  - fixed_halfband: q_80 = quantile(_rounded_conformal_scores(p_cont, y)), targeting ~80% coverage tightly

For every outer fold (tr_idx, val_idx), q_80 is calibrated ONLY on inner-OOF in_cal inside tr_idx
and evaluated ONLY on disjoint val_idx. Reports mean/median width and empirical coverage
by (task x predicted-band bucket) AND by true 0.5 band.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from checks import _band_bucket_name, _conformal_quantile, _rounded_conformal_scores, build_conformal_table

IN_NPZ = Path(__file__).parent / "phase7_2_confirmation_oof.npz"
OUT_JSON = Path(__file__).parent / "phase7_3_conformal_diagnostics.json"


def evaluate_disjoint_conformal(npz_data: Any, use_rounded_scores: bool, alpha: float = 0.20, min_bucket_n: int = 25) -> dict[str, Any]:
    y = npz_data["y"]
    tasks = npz_data["tasks"]
    seeds = [int(s) for s in npz_data["seeds"]]

    all_y: list[float] = []
    all_pb: list[float] = []
    all_t: list[int] = []
    all_bk: list[str] = []
    all_w: list[float] = []
    all_hit: list[bool] = []
    all_abs_err: list[float] = []

    for seed in seeds:
        v3_oof = npz_data[f"s{seed}_v3_oof"]
        for f_idx in range(5):
            tr_idx = npz_data[f"s{seed}_f{f_idx}_tr_idx"]
            val_idx = npz_data[f"s{seed}_f{f_idx}_val_idx"]
            in_cal = npz_data[f"s{seed}_f{f_idx}_in_cal"]

            in_pb = np.round(np.clip(in_cal, 0.0, 9.0) * 2.0) / 2.0
            in_bk = np.array([_band_bucket_name(float(x)) for x in in_pb])
            y_tr, t_tr = y[tr_idx], tasks[tr_idx]

            scores_tr = _rounded_conformal_scores(in_cal, y_tr) if use_rounded_scores else np.abs(y_tr - in_cal)
            q_glob = _conformal_quantile(scores_tr, alpha=alpha)

            q_map: dict[tuple[int, str], float] = {}
            for tv in (1, 2):
                for bk in ("low_le_5.5", "mid_6.0_7.0", "high_ge_7.5"):
                    mtr = (t_tr == tv) & (in_bk == bk)
                    if int(np.sum(mtr)) >= min_bucket_n:
                        q_map[(tv, bk)] = _conformal_quantile(scores_tr[mtr], alpha=alpha)
                    else:
                        mbk = in_bk == bk
                        q_map[(tv, bk)] = _conformal_quantile(scores_tr[mbk], alpha=alpha) if int(np.sum(mbk)) >= min_bucket_n else q_glob

            p_val = v3_oof[val_idx]
            pb_val = np.round(np.clip(p_val, 0.0, 9.0) * 2.0) / 2.0
            y_val, t_val = y[val_idx], tasks[val_idx]
            for i in range(len(val_idx)):
                bk = _band_bucket_name(float(pb_val[i]))
                q = q_map[(int(t_val[i]), bk)]
                lo = float(min(pb_val[i], np.round(np.clip(p_val[i] - q, 0.0, 9.0) * 2.0) / 2.0))
                hi = float(max(pb_val[i], np.round(np.clip(p_val[i] + q, 0.0, 9.0) * 2.0) / 2.0))
                all_y.append(float(y_val[i]))
                all_pb.append(float(pb_val[i]))
                all_t.append(int(t_val[i]))
                all_bk.append(bk)
                all_w.append(round(hi - lo, 4))
                all_hit.append(bool(lo <= y_val[i] <= hi))
                all_abs_err.append(float(abs(y_val[i] - pb_val[i])))

    arr_y = np.array(all_y)
    arr_t = np.array(all_t)
    arr_bk = np.array(all_bk)
    arr_w = np.array(all_w)
    arr_hit = np.array(all_hit)
    arr_err = np.array(all_abs_err)

    by_bucket: dict[str, dict[str, Any]] = {}
    for tv in (1, 2):
        for bk in ("low_le_5.5", "mid_6.0_7.0", "high_ge_7.5"):
            m = (arr_t == tv) & (arr_bk == bk)
            key = f"task_{tv}_{bk}"
            if not np.any(m):
                continue
            mw = float(np.mean(arr_w[m]))
            by_bucket[key] = {
                "n_eval": int(np.sum(m)),
                "n_per_seed_avg": round(int(np.sum(m)) / len(seeds), 1),
                "empirical_coverage": round(float(np.mean(arr_hit[m])), 4),
                "mean_width": round(mw, 4),
                "median_width": round(float(np.median(arr_w[m])), 4),
                "mae": round(float(np.mean(arr_err[m])), 4),
                "within_0_5_rate": round(float(np.mean(arr_err[m] <= 0.5)), 4),
                "spans_2plus_bands": bool(mw >= 2.0),
            }

    by_true_band: dict[str, dict[str, Any]] = {}
    for b in sorted(np.unique(arr_y)):
        m = arr_y == b
        mw = float(np.mean(arr_w[m]))
        by_true_band[f"{b:.1f}"] = {
            "n_eval": int(np.sum(m)),
            "n_essays": int(np.sum(m)) // len(seeds),
            "empirical_coverage": round(float(np.mean(arr_hit[m])), 4),
            "mean_width": round(mw, 4),
            "median_width": round(float(np.median(arr_w[m])), 4),
            "mae": round(float(np.mean(arr_err[m])), 4),
            "spans_2plus_bands": bool(mw >= 2.0),
        }

    return {
        "n_eval_total": int(len(arr_y)),
        "empirical_coverage": round(float(np.mean(arr_hit)), 4),
        "mean_width": round(float(np.mean(arr_w)), 4),
        "median_width": round(float(np.median(arr_w)), 4),
        "by_task_x_pred_bucket": by_bucket,
        "by_true_band": by_true_band,
    }


def main() -> None:
    npz_data = np.load(IN_NPZ, allow_pickle=True)
    old_res = evaluate_disjoint_conformal(npz_data, use_rounded_scores=False)
    new_res = evaluate_disjoint_conformal(npz_data, use_rounded_scores=True)

    payload = {
        "protocol": "Phase 7.3 Disjoint Split-Conformal Diagnostics | 3 confirmation seeds [7, 13, 99] x 5 folds",
        "target_coverage": 0.80,
        "old_unadjusted_abs_residual": old_res,
        "fixed_halfband_conformal": new_res,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== PHASE 7.3 CONFORMAL DIAGNOSTICS (DISJOINT CONFIRMATION FOLDS, target=80%) ===")
    print(f"Old |y - p_cont| : coverage={old_res['empirical_coverage']*100:.2f}% | mean_width={old_res['mean_width']:.3f} | median_width={old_res['median_width']:.2f}")
    print(f"New half-band    : coverage={new_res['empirical_coverage']*100:.2f}% | mean_width={new_res['mean_width']:.3f} | median_width={new_res['median_width']:.2f}")
    print("\nBy (Task x Predicted Bucket) [Fixed]:")
    for k, v in new_res["by_task_x_pred_bucket"].items():
        print(
            f"  {k:20s} | n/seed={v['n_per_seed_avg']:5.1f} | cov={v['empirical_coverage']*100:5.1f}% | "
            f"mean_w={v['mean_width']:.2f} med_w={v['median_width']:.1f} | >=2_bands={v['spans_2plus_bands']} | "
            f"MAE={v['mae']:.3f} W0.5={v['within_0_5_rate']*100:.1f}%"
        )
    print("\nBy True Band [Fixed]:")
    for k, v in new_res["by_true_band"].items():
        print(
            f"  Band {k} (n={v['n_essays']:3d}) | cov={v['empirical_coverage']*100:5.1f}% | "
            f"mean_w={v['mean_width']:.2f} med_w={v['median_width']:.1f} | MAE={v['mae']:.3f}"
        )


if __name__ == "__main__":
    main()
