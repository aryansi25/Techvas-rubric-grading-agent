"""Phase 7.4 Tail Diagnostics on Confirmation Seeds [7, 13, 99] (replaces within-group QWK).

Computes:
  1) Mean signed error (pred - true) and MAE by true band (0.5 steps, 3.0..9.0)
  2) ROC-AUC and Precision/Recall/F1 for '>= 8 vs < 8' and '<= 5 vs > 5' (overall & per task)
  3) Confusion matrix by band bucket (<=5.0, 5.5-7.5, >=8.0), overall and per task
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from model import round_to_half_band

IN_NPZ = Path(__file__).parent / "phase7_2_confirmation_oof.npz"
OUT_JSON = Path(__file__).parent / "phase7_4_tail_diagnostics.json"


def _bucket_label(arr: np.ndarray) -> np.ndarray:
    pb = round_to_half_band(arr)
    out = np.full(len(pb), "mid_5.5_7.5", dtype=object)
    out[pb <= 5.0] = "low_le_5.0"
    out[pb >= 8.0] = "high_ge_8.0"
    return out


def _binary_metrics(y_true_bin: np.ndarray, score_pos: np.ndarray, pred_pos: np.ndarray) -> dict[str, Any]:
    auc = float(roc_auc_score(y_true_bin, score_pos)) if len(np.unique(y_true_bin)) == 2 else float("nan")
    prec, rec, f1, _ = precision_recall_fscore_support(y_true_bin, pred_pos, average="binary", zero_division=0)
    return {
        "n_pos_true": int(np.sum(y_true_bin)),
        "n_pos_pred": int(np.sum(pred_pos)),
        "roc_auc": round(auc, 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
    }


def _confusion_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    labels = ["low_le_5.0", "mid_5.5_7.5", "high_ge_8.0"]
    yt_b = _bucket_label(y_true)
    yp_b = _bucket_label(y_pred)
    cm = confusion_matrix(yt_b, yp_b, labels=labels)
    row_pct = (cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0).round(1)
    return {
        "labels": labels,
        "counts_total_3seeds": cm.tolist(),
        "counts_avg_per_seed": (cm / 3.0).round(1).tolist(),
        "row_recall_pct": row_pct.tolist(),
    }


def main() -> None:
    d = np.load(IN_NPZ, allow_pickle=True)
    y_single = d["y"]
    t_single = d["tasks"]
    seeds = [int(s) for s in d["seeds"]]

    y_all = np.concatenate([y_single for _ in seeds])
    t_all = np.concatenate([t_single for _ in seeds])
    p_cont_all = np.concatenate([d[f"s{s}_v3_oof"] for s in seeds])
    p_band_all = round_to_half_band(p_cont_all)

    # 1. Mean signed error & MAE by true band (0.5 steps)
    by_true_band: dict[str, dict[str, Any]] = {}
    for b in sorted(np.unique(y_single)):
        m = y_all == b
        by_true_band[f"{b:.1f}"] = {
            "n_essays": int(np.sum(y_single == b)),
            "signed_err_cont": round(float(np.mean(p_cont_all[m] - y_all[m])), 4),
            "signed_err_halfband": round(float(np.mean(p_band_all[m] - y_all[m])), 4),
            "mae_halfband": round(float(np.mean(np.abs(p_band_all[m] - y_all[m]))), 4),
            "mean_pred": round(float(np.mean(p_band_all[m])), 3),
        }

    # 2. Binary tail AUC, Precision, Recall overall & per task
    tail_clf: dict[str, Any] = {}
    for scope_name, mask in (("overall", np.ones(len(y_all), dtype=bool)), ("task_1", t_all == 1), ("task_2", t_all == 2)):
        ys = y_all[mask]
        pc = p_cont_all[mask]
        pb = p_band_all[mask]
        tail_clf[scope_name] = {
            "ge_8_at_pred_ge_8.0": _binary_metrics(ys >= 8.0, pc, pb >= 8.0),
            "ge_8_at_pred_ge_7.5": _binary_metrics(ys >= 8.0, pc, pb >= 7.5),
            "le_5_at_pred_le_5.0": _binary_metrics(ys <= 5.0, -pc, pb <= 5.0),
            "le_5_at_pred_le_5.5": _binary_metrics(ys <= 5.0, -pc, pb <= 5.5),
        }

    # 3. Confusion matrix by bucket, overall & per task
    cms = {
        "overall": _confusion_dict(y_all, p_band_all),
        "task_1": _confusion_dict(y_all[t_all == 1], p_band_all[t_all == 1]),
        "task_2": _confusion_dict(y_all[t_all == 2], p_band_all[t_all == 2]),
    }

    payload = {
        "protocol": "Phase 7.4 Tail Diagnostics | Confirmation Seeds [7, 13, 99] (n=1,265 x 3 = 3,795 OOF evals)",
        "signed_error_by_true_band": by_true_band,
        "tail_classification": tail_clf,
        "confusion_matrices": cms,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== PHASE 7.4 TAIL DIAGNOSTICS (SEEDS [7, 13, 99]) ===")
    print("Mean Signed Error (pred - true) by True Band:")
    for b, row in by_true_band.items():
        print(
            f"  Band {b} (n={row['n_essays']:3d}) | mean_pred={row['mean_pred']:.2f} | "
            f"signed_err(half)={row['signed_err_halfband']:+.3f} (cont={row['signed_err_cont']:+.3f}) | MAE={row['mae_halfband']:.3f}"
        )
    print("\nTail Detection AUC & Precision / Recall:")
    for scope, d_s in tail_clf.items():
        print(f"  [{scope}]")
        for mname, mv in d_s.items():
            print(
                f"    {mname:22s}: AUC={mv['roc_auc']:.3f} | P={mv['precision']:.3f} | R={mv['recall']:.3f} | "
                f"F1={mv['f1']:.3f} (true={mv['n_pos_true']//3}, pred={mv['n_pos_pred']//3}/seed)"
            )
    print("\nConfusion Matrices (avg per seed; rows=true [<=5.0, 5.5-7.5, >=8.0], cols=pred):")
    for scope, cm in cms.items():
        print(f"  {scope}: avg_counts={cm['counts_avg_per_seed']} | row_recall%={cm['row_recall_pct']}")


if __name__ == "__main__":
    main()
