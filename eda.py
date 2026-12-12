"""Exploratory Data Analysis for IELTS Writing dataset (training split only for distributional charts).

Usage:
    python eda.py data.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from model import FEATURE_NAMES, TEST_IDS_PATH, extract_features_batch, get_or_create_split

FIGURES_DIR = Path(__file__).parent / "figures"


def main() -> None:
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data.csv")
    df_all = pd.read_csv(data_path)
    train_df, test_df = get_or_create_split(df_all, TEST_IDS_PATH)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # Data quality summary (aggregate dataset audit without inspecting held-out errors)
    summary = {
        "total_rows": int(len(df_all)),
        "train_cv_rows": int(len(train_df)),
        "held_out_test_rows": int(len(test_df)),
        "unique_prompts_all": int(df_all["Prompt"].nunique()),
        "unique_prompts_train": int(train_df["Prompt"].nunique()),
        "task_counts_all": {str(k): int(v) for k, v in df_all["Task_Type"].value_counts().items()},
        "missing_values_all": {col: int(cnt) for col, cnt in df_all.isna().sum().items() if cnt > 0},
        "duplicate_essay_texts_all": int(df_all["Essay"].duplicated().sum()),
        "under_min_words_count_train": int(train_df["Under_Min_Words"].sum()),
        "low_punct_quality_count_train": int(train_df["Low_Punctuation_Quality"].sum()),
        "overall_mean_train": float(train_df["Overall"].mean()),
        "overall_std_train": float(train_df["Overall"].std()),
        "overall_median_train": float(train_df["Overall"].median()),
    }

    # Extract the 18 text features on training rows only
    feat_mat = extract_features_batch(train_df)
    feat_df = pd.DataFrame(feat_mat, columns=FEATURE_NAMES)
    eda_df = pd.concat([train_df.reset_index(drop=True), feat_df], axis=1)

    insights: dict[str, str] = {}

    # 1. Band distribution by Task
    fig, ax = plt.subplots(figsize=(9, 5))
    task_bands = (
        eda_df.groupby(["Overall", "Task_Type"]).size().reset_index(name="Count")
    )
    sns.barplot(data=task_bands, x="Overall", y="Count", hue="Task_Type", palette="Set2", ax=ax)
    ax.set_title("Overall Band Distribution by Task Type (Training Pool)")
    ax.set_xlabel("Overall Band")
    ax.set_ylabel("Number of Essays")
    ax.legend(title="Task Type", labels=["Task 1", "Task 2"])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_band_distribution_by_task.png", dpi=150)
    plt.close(fig)

    t1_mean = float(eda_df.loc[eda_df["Task_Type"] == 1, "Overall"].mean())
    t2_mean = float(eda_df.loc[eda_df["Task_Type"] == 2, "Overall"].mean())
    mid_share = float(((eda_df["Overall"] >= 5.5) & (eda_df["Overall"] <= 7.5)).mean() * 100)
    insights["01_band_distribution_by_task"] = (
        f"Most essays cluster between bands 5.5 and 7.5 ({mid_share:.1f}% of the training pool), "
        f"with Task 2 averaging {t2_mean:.2f} vs {t1_mean:.2f} for Task 1."
    )

    # 2. Length vs Band
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=eda_df, x="Overall", y="word_count", hue="Task_Type", palette="Set2", ax=ax)
    ax.set_title("Essay Word Count vs Overall Band by Task (Training Pool)")
    ax.set_xlabel("Overall Band")
    ax.set_ylabel("Word Count")
    ax.legend(title="Task Type", labels=["Task 1", "Task 2"])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_length_vs_band.png", dpi=150)
    plt.close(fig)

    len_corr = float(eda_df["word_count"].corr(eda_df["Overall"]))
    med_low = float(eda_df.loc[eda_df["Overall"] <= 5.0, "word_count"].median())
    med_high = float(eda_df.loc[eda_df["Overall"] >= 7.5, "word_count"].median())
    insights["02_length_vs_band"] = (
        f"Word count correlates positively with Overall band (r = {len_corr:.3f}): "
        f"median length rises from {med_low:.0f} words at band <=5.0 to {med_high:.0f} words at band >=7.5."
    )

    # 3. Under-length effect
    eda_df["Length_Status"] = np.where(
        eda_df["under_min_words"] == 1.0, "Under Min (<150 T1 / <250 T2)", "Meets Min Words"
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=eda_df, x="Task_Type", y="Overall", hue="Length_Status", palette="coolwarm", ax=ax)
    ax.set_title("Effect of Being Under Minimum Word Count on Band Score")
    ax.set_xlabel("Task Type")
    ax.set_ylabel("Overall Band")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Task 1 (min 150)", "Task 2 (min 250)"])
    ax.legend(title="Word Count Status")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_under_length_effect.png", dpi=150)
    plt.close(fig)

    under_mean = float(eda_df.loc[eda_df["under_min_words"] == 1.0, "Overall"].mean())
    ok_mean = float(eda_df.loc[eda_df["under_min_words"] == 0.0, "Overall"].mean())
    under_n = int((eda_df["under_min_words"] == 1.0).sum())
    insights["03_under_length_effect"] = (
        f"Essays below the minimum word threshold (n = {under_n}) average {under_mean:.2f} overall, "
        f"compared with {ok_mean:.2f} for essays meeting the word minimum."
    )

    # 4. Vocabulary diversity vs Band
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.regplot(
        data=eda_df, x="root_ttr", y="Overall",
        scatter_kws={"alpha": 0.25, "s": 20}, line_kws={"color": "crimson"}, ax=axes[0],
    )
    axes[0].set_title("Root TTR (Guiraud Index) vs Overall Band")
    axes[0].set_xlabel("Root TTR (unique words / sqrt(words))")
    axes[0].set_ylabel("Overall Band")

    sns.regplot(
        data=eda_df, x="long_word_ratio", y="Overall",
        scatter_kws={"alpha": 0.25, "s": 20}, line_kws={"color": "teal"}, ax=axes[1],
    )
    axes[1].set_title("Long Word Ratio (>=7 chars) vs Overall Band")
    axes[1].set_xlabel("Long Word Ratio")
    axes[1].set_ylabel("Overall Band")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_vocab_diversity_vs_band.png", dpi=150)
    plt.close(fig)

    rttr_corr = float(eda_df["root_ttr"].corr(eda_df["Overall"]))
    lwr_corr = float(eda_df["long_word_ratio"].corr(eda_df["Overall"]))
    insights["04_vocab_diversity_vs_band"] = (
        f"Length-adjusted lexical richness (Root TTR, r = {rttr_corr:.3f}) and long-word usage "
        f"(r = {lwr_corr:.3f}) both trend upward with higher Overall bands."
    )

    # 5. Correlation heatmap (include only features with non-zero variance)
    candidate_cols = [
        "Overall",
        "word_count",
        "sentence_count",
        "paragraph_count",
        "avg_word_len",
        "avg_sentence_len",
        "std_sentence_len",
        "ttr",
        "root_ttr",
        "long_word_ratio",
        "punct_density",
        "capital_start_ratio",
        "discourse_marker_ratio",
        "prompt_overlap_jaccard",
        "under_min_words",
    ]
    corr_cols = [c for c in candidate_cols if eda_df[c].nunique(dropna=True) > 1]
    corr_mat = eda_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        square=True, linewidths=0.4, cbar_kws={"shrink": 0.8}, ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (Training Pool)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    overall_corrs = corr_mat["Overall"].drop("Overall").dropna().sort_values(ascending=False)
    top_pos_feat, top_pos_val = overall_corrs.index[0], float(overall_corrs.iloc[0])
    top_neg_feat, top_neg_val = overall_corrs.index[-1], float(overall_corrs.iloc[-1])
    insights["05_correlation_heatmap"] = (
        f"Across engineered text features, {top_pos_feat} has the strongest positive linear correlation "
        f"with Overall band (r = {top_pos_val:.3f}) while {top_neg_feat} has the strongest negative correlation (r = {top_neg_val:.3f})."
    )

    summary["insights"] = insights
    summary["overall_feature_correlations"] = {
        k: round(float(v), 4) for k, v in overall_corrs.items()
    }
    with open(FIGURES_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("EDA Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
