"""Error analysis on out-of-fold training predictions (never touches test_ids.csv).

Usage:
    python error_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OOF_PREDS_CSV = Path(__file__).parent / "oof_predictions.csv"


def main() -> None:
    if not OOF_PREDS_CSV.exists():
        raise FileNotFoundError("oof_predictions.csv not found. Run `python experiments.py data.csv` first.")

    df = pd.read_csv(OOF_PREDS_CSV)
    df["signed_error"] = df["pred_v2_calibrated"] - df["Overall"]
    df["abs_err_cont"] = np.abs(df["signed_error"])

    worst = df.sort_values("abs_err_cont", ascending=False).head(50).copy()
    print("=== TOP 50 WORST-PREDICTED TRAINING ESSAYS (OOF) ===")
    cols = [
        "Essay_ID",
        "Task_Type",
        "Overall",
        "pred_v1",
        "pred_v2_raw",
        "pred_v2_calibrated",
        "abs_err_cont",
        "word_count",
        "root_ttr",
        "spelling_rate_v2",
        "under_min_words",
    ]
    print(worst[cols].to_string(index=False))

    print("\n=== FAILURE MODE SUMMARY (TOP 50 WORST OOF) ===")
    over_pred = int((worst["signed_error"] > 0).sum())
    under_pred = int((worst["signed_error"] < 0).sum())
    low_band = int((worst["Overall"] <= 5.0).sum())
    high_band = int((worst["Overall"] >= 8.0).sum())
    under_len = int((worst["under_min_words"] == 1.0).sum())
    high_spell = int((worst["spelling_rate_v2"] > 0.03).sum())
    print(f"Total worst inspected: {len(worst)} | Over-predicted (low actual bands): {over_pred} | Under-predicted (high actual bands): {under_pred}")
    print(f"Band <= 5.0: {low_band} | Band >= 8.0: {high_band} | Under min words: {under_len} | High spelling rate (>3%): {high_spell}")


if __name__ == "__main__":
    main()
