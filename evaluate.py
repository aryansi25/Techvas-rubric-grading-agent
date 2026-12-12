"""Final single-run evaluation on the held-out 15% test set (test_ids.csv).

Run ONLY ONCE after freezing the model in model.py!

Outputs:
    metrics.json
    ablation_table.csv
    figures/06_top_features.png

Usage:
    python evaluate.py data.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from model import (
    MODEL_PATH,
    TEST_IDS_PATH,
    compute_metrics,
    get_or_create_split,
    load as load_model,
    predict_frozen_batch,
)

EXPERIMENTS_CSV = Path(__file__).parent / "experiments.csv"
EXPERIMENT_SUMMARY_JSON = Path(__file__).parent / "experiments_summary.json"
METRICS_JSON = Path(__file__).parent / "metrics.json"
ABLATION_CSV = Path(__file__).parent / "ablation_table.csv"
FIGURES_DIR = Path(__file__).parent / "figures"


def subgroup_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> dict[str, float | int]:
    if not np.any(mask):
        return {"count": 0, "mae": None, "within_0_5_pct": None, "qwk": None}
    m = compute_metrics(y_true[mask], y_pred[mask])
    return {
        "count": int(np.sum(mask)),
        "mae": round(m["mae"], 4),
        "within_0_5_pct": round(m["within_0_5_pct"], 2),
        "qwk": round(m["qwk"], 4),
    }


def save_top_features_chart(model: dict, out_path: Path) -> list[dict[str, float | str]]:
    """Plot standardized linear coefficients for engineered text features + top TF-IDF n-grams."""
    sns.set_theme(style="whitegrid", context="notebook")
    reg = model["reg_tfidf"]
    coefs = reg.coef_
    w_names = list(model["word_vec"].get_feature_names_out())
    c_names = [f"char:{t}" for t in model["char_vec"].get_feature_names_out()]
    n_word = len(w_names)
    n_char = len(c_names)
    num_names = list(model["feature_names"])

    num_coefs = coefs[n_word + n_char :]
    word_coefs = coefs[:n_word]

    feat_items = [
        {"feature": name, "coef": float(val), "group": "Engineered"}
        for name, val in zip(num_names, num_coefs)
    ]
    feat_df = pd.DataFrame(feat_items).sort_values("coef", key=np.abs, ascending=False)

    top_pos_idx = np.argsort(word_coefs)[-8:][::-1]
    top_neg_idx = np.argsort(word_coefs)[:8]
    ngram_items = [
        {"feature": f"ngram: {w_names[i]}", "coef": float(word_coefs[i]), "group": "Positive n-gram"}
        for i in top_pos_idx
    ] + [
        {"feature": f"ngram: {w_names[i]}", "coef": float(word_coefs[i]), "group": "Negative n-gram"}
        for i in top_neg_idx
    ]
    ngram_df = pd.DataFrame(ngram_items).sort_values("coef", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    # Left: engineered text features
    feat_plot = feat_df.sort_values("coef", ascending=True)
    colors_left = ["#c0392b" if v < 0 else "#2980b9" for v in feat_plot["coef"]]
    axes[0].barh(feat_plot["feature"], feat_plot["coef"], color=colors_left)
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_title("Standardized Weights: 19 Engineered Text Features")
    axes[0].set_xlabel("Ridge Coefficient")

    # Right: top TF-IDF word n-grams
    colors_right = ["#c0392b" if v < 0 else "#27ae60" for v in ngram_df["coef"]]
    axes[1].barh(ngram_df["feature"], ngram_df["coef"], color=colors_right)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Top Word/Bigram TF-IDF Coefficients")
    axes[1].set_xlabel("Ridge Coefficient")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return feat_df.to_dict(orient="records")


def main() -> None:
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data.csv")
    df = pd.read_csv(data_path)
    train_df, test_df = get_or_create_split(df, TEST_IDS_PATH)

    model = load_model(MODEL_PATH)
    y_test = test_df["Overall"].to_numpy(dtype=np.float64)
    train_mean = float(train_df["Overall"].mean())

    # Mean-only baseline
    mean_preds = np.full(len(y_test), train_mean, dtype=np.float64)
    mean_only_metrics = compute_metrics(y_test, mean_preds)

    # Frozen model predictions (single pass on held-out test rows)
    test_preds = predict_frozen_batch(
        model,
        test_df["Essay"].astype(str).tolist(),
        test_df["Prompt"].astype(str).tolist(),
        test_df["Task_Type"].astype(int).tolist(),
    )
    test_metrics = compute_metrics(y_test, test_preds)

    # Error by band group
    by_band_group = {
        "low_le_5": subgroup_metrics(y_test, test_preds, y_test <= 5.0),
        "mid_5.5_7.5": subgroup_metrics(y_test, test_preds, (y_test >= 5.5) & (y_test <= 7.5)),
        "high_ge_8": subgroup_metrics(y_test, test_preds, y_test >= 8.0),
    }

    # Error by task
    tasks = test_df["Task_Type"].to_numpy(dtype=int)
    by_task = {
        "task_1": subgroup_metrics(y_test, test_preds, tasks == 1),
        "task_2": subgroup_metrics(y_test, test_preds, tasks == 2),
    }

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    top_features = save_top_features_chart(model, FIGURES_DIR / "06_top_features.png")

    cv_summary = {}
    if EXPERIMENT_SUMMARY_JSON.exists():
        with open(EXPERIMENT_SUMMARY_JSON, encoding="utf-8") as f:
            cv_summary = json.load(f)

    # Build ablation table from experiments.csv + test evaluation
    if EXPERIMENTS_CSV.exists():
        exp_df = pd.read_csv(EXPERIMENTS_CSV)
        ablation_rows = exp_df[["name", "mae", "within_0_5", "qwk", "kept", "notes"]].copy()
        ablation_rows["split"] = "5-fold grouped CV (n=1066)"
        test_row = pd.DataFrame(
            [
                {
                    "name": "frozen_final_test_eval",
                    "mae": round(test_metrics["mae"], 4),
                    "within_0_5": round(test_metrics["within_0_5_pct"], 2),
                    "qwk": round(test_metrics["qwk"], 4),
                    "kept": True,
                    "notes": f"Frozen {model['model_version']} scored once on held-out test_ids.csv (n={len(test_df)})",
                    "split": f"Held-out test (n={len(test_df)})",
                },
                {
                    "name": "mean_only_test_baseline",
                    "mae": round(mean_only_metrics["mae"], 4),
                    "within_0_5": round(mean_only_metrics["within_0_5_pct"], 2),
                    "qwk": round(mean_only_metrics["qwk"], 4),
                    "kept": False,
                    "notes": f"Constant prediction = train mean ({train_mean:.3f})",
                    "split": f"Held-out test (n={len(test_df)})",
                },
            ]
        )
        ablation_df = pd.concat([ablation_rows, test_row], ignore_index=True)
        ablation_df.to_csv(ABLATION_CSV, index=False)

    metrics_payload = {
        "model_version": model["model_version"],
        "n_train_cv": int(len(train_df)),
        "n_test_heldout": int(len(test_df)),
        "train_mean_overall": round(train_mean, 4),
        "cv_winner_summary": cv_summary,
        "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
        "mean_only_baseline_test": {k: round(v, 4) for k, v in mean_only_metrics.items()},
        "test_error_by_band_group": by_band_group,
        "test_error_by_task": by_task,
        "top_engineered_features": top_features,
    }
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("FINAL HELD-OUT TEST EVALUATION:")
    print(json.dumps(metrics_payload, indent=2))


if __name__ == "__main__":
    main()
