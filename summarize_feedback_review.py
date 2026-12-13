"""Summarize human annotations in feedback_review.csv (Phase 7.8).

Usage:
    python summarize_feedback_review.py [feedback_review.csv]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

LABEL_COLS = ["fix_is_correct", "fix_is_generic", "wrong_criterion", "contradicts_essay"]
DEFAULT_CSV = Path(__file__).parent / "feedback_review.csv"


def summarize_review_df(df: pd.DataFrame) -> dict[str, Any]:
    """Validate and summarize human 0/1 labels overall and by criterion."""
    total_rows = int(len(df))
    parsed: dict[str, pd.Series] = {}
    for col in LABEL_COLS:
        if col not in df.columns:
            raise ValueError(f"Missing required label column: {col}")
        s_raw = df[col].replace("", pd.NA)
        s_num = pd.to_numeric(s_raw, errors="coerce")
        invalid_mask = s_raw.notna() & (~s_num.isin([0, 1]))
        if invalid_mask.any():
            bad_vals = s_raw[invalid_mask].tolist()
            raise ValueError(f"Column '{col}' contains non-0/1 values: {bad_vals[:5]}")
        parsed[col] = s_num

    labeled_all_mask = pd.Series(True, index=df.index)
    for col in LABEL_COLS:
        labeled_all_mask &= parsed[col].notna()
    n_labeled_rows = int(labeled_all_mask.sum())

    overall_stats: dict[str, Any] = {}
    for col in LABEL_COLS:
        valid = parsed[col].dropna()
        n_v = int(len(valid))
        cnt_1 = int((valid == 1).sum())
        overall_stats[col] = {
            "n_labeled": n_v,
            "count_1": cnt_1,
            "count_0": n_v - cnt_1,
            "rate_pct": round(float(cnt_1 / n_v * 100.0), 2) if n_v > 0 else None,
        }

    by_criterion: dict[str, Any] = {}
    if "criterion" in df.columns:
        for crit, grp in df.groupby("criterion", sort=False):
            c_dict: dict[str, Any] = {"n_rows": int(len(grp))}
            for col in LABEL_COLS:
                valid = parsed[col].loc[grp.index].dropna()
                n_v = int(len(valid))
                cnt_1 = int((valid == 1).sum())
                c_dict[col] = {
                    "n_labeled": n_v,
                    "count_1": cnt_1,
                    "rate_pct": round(float(cnt_1 / n_v * 100.0), 2) if n_v > 0 else None,
                }
            by_criterion[str(crit)] = c_dict

    return {
        "total_rows": total_rows,
        "fully_labeled_rows": n_labeled_rows,
        "blank_or_partial_rows": total_rows - n_labeled_rows,
        "overall": overall_stats,
        "by_criterion": by_criterion,
    }


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    summary = summarize_review_df(df)
    print(json.dumps(summary, indent=2))
    if summary["fully_labeled_rows"] == 0:
        print("\nNote: No rows are labeled yet. Fill 0 or 1 in [fix_is_correct, fix_is_generic, wrong_criterion, contradicts_essay] and re-run.")


if __name__ == "__main__":
    main()
