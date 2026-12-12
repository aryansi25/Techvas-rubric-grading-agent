"""Phase 2.3 Final single-run evaluation for v2 on held-out test_ids.csv.

Writes metrics_v2.json (preserving v1 metrics.json) and test_predictions.csv.
Also updates model_artifact.joblib provenance['test_metrics'] if v2 beats v1.

Usage:
    python evaluate_v2.py data.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from evaluate import save_top_features_chart, subgroup_metrics
from model import (
    MODEL_PATH,
    TEST_IDS_PATH,
    compute_metrics,
    get_or_create_split,
    load as load_model,
    predict_frozen_batch,
    round_to_half_band,
)

METRICS_V1_JSON = Path(__file__).parent / "metrics.json"
METRICS_V2_JSON = Path(__file__).parent / "metrics_v2.json"
TEST_PREDS_CSV = Path(__file__).parent / "test_predictions.csv"
FIGURES_DIR = Path(__file__).parent / "figures"


def main() -> None:
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data.csv")
    df = pd.read_csv(data_path)
    train_df, test_df = get_or_create_split(df, TEST_IDS_PATH)

    model = load_model(MODEL_PATH)
    y_test = test_df["Overall"].to_numpy(dtype=np.float64)
    train_mean = float(train_df["Overall"].mean())

    mean_preds = np.full(len(y_test), train_mean, dtype=np.float64)
    mean_only_metrics = compute_metrics(y_test, mean_preds)

    raw_preds = predict_frozen_batch(
        model,
        test_df["Essay"].astype(str).tolist(),
        test_df["Prompt"].astype(str).tolist(),
        test_df["Task_Type"].astype(int).tolist(),
        apply_calibration=False,
    )
    cal_preds = predict_frozen_batch(
        model,
        test_df["Essay"].astype(str).tolist(),
        test_df["Prompt"].astype(str).tolist(),
        test_df["Task_Type"].astype(int).tolist(),
        apply_calibration=True,
    )

    raw_metrics = compute_metrics(y_test, raw_preds)
    cal_metrics = compute_metrics(y_test, cal_preds)

    by_band_group = {
        "low_le_5": subgroup_metrics(y_test, cal_preds, y_test <= 5.0),
        "mid_5.5_7.5": subgroup_metrics(y_test, cal_preds, (y_test >= 5.5) & (y_test <= 7.5)),
        "high_ge_8": subgroup_metrics(y_test, cal_preds, y_test >= 8.0),
    }

    tasks = test_df["Task_Type"].to_numpy(dtype=int)
    by_task = {
        "task_1": subgroup_metrics(y_test, cal_preds, tasks == 1),
        "task_2": subgroup_metrics(y_test, cal_preds, tasks == 2),
    }

    # Save test_predictions.csv (per-row test predictions after model freeze)
    pd.DataFrame(
        {
            "Essay_ID": test_df["Essay_ID"],
            "Task_Type": test_df["Task_Type"],
            "Overall": y_test,
            "pred_raw": np.round(raw_preds, 4),
            "pred_calibrated": np.round(cal_preds, 4),
            "pred_band": round_to_half_band(cal_preds),
            "abs_error": np.round(np.abs(y_test - round_to_half_band(cal_preds)), 4),
        }
    ).to_csv(TEST_PREDS_CSV, index=False)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    top_features = save_top_features_chart(model, FIGURES_DIR / "06_top_features_v2.png")

    v1_ref = {}
    if METRICS_V1_JSON.exists():
        with open(METRICS_V1_JSON, encoding="utf-8") as f:
            v1_ref = json.load(f)

    v1_mae = v1_ref.get("test_metrics", {}).get("mae", 0.6960)
    v1_qwk = v1_ref.get("test_metrics", {}).get("qwk", 0.4325)
    beats_v1 = (cal_metrics["mae"] <= v1_mae) or (cal_metrics["qwk"] > v1_qwk)

    # Record test metrics into artifact provenance
    if "provenance" in model:
        model["provenance"]["test_metrics"] = {k: round(v, 4) for k, v in cal_metrics.items()}
        joblib.dump(model, MODEL_PATH)

    payload = {
        "model_version": model["model_version"],
        "n_train_cv": int(len(train_df)),
        "n_test_heldout": int(len(test_df)),
        "train_mean_overall": round(train_mean, 4),
        "provenance": model.get("provenance", {}),
        "test_metrics": {k: round(v, 4) for k, v in cal_metrics.items()},
        "test_metrics_uncalibrated": {k: round(v, 4) for k, v in raw_metrics.items()},
        "mean_only_baseline_test": {k: round(v, 4) for k, v in mean_only_metrics.items()},
        "test_error_by_band_group": by_band_group,
        "test_error_by_task": by_task,
        "beats_v1_test": beats_v1,
        "v1_test_reference": v1_ref.get("test_metrics", {}),
        "top_engineered_features": top_features,
    }
    with open(METRICS_V2_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("V2 FINAL HELD-OUT TEST EVALUATION:")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
