"""Phase 7.8: Generate blind human-review CSV (`feedback_review.csv`) for 20 essays.

Uses production v3_lm_3enc_stack_iso and live Ollama feedback (qwen2.5:7b).
Leaves human label columns strictly blank (`""`):
  fix_is_correct, fix_is_generic, wrong_criterion, contradicts_essay
Also writes `feedback_review_essays.md` with the prompt and numbered sentences for each essay_id
so the human reviewer can read the full source essay while grading the CSV.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from checks import check_essay, load_offtopic_checker
from feedback import CRITERION_KEYS, CIRCUIT_BREAKER, _split_sentences, generate_feedback, is_ollama_available
from model import MODEL_PATH, load as load_model, predict_frozen_batch, round_to_half_band

OUT_CSV = Path(__file__).parent / "feedback_review.csv"
OUT_MD = Path(__file__).parent / "feedback_review_essays.md"

CSV_COLUMNS = [
    "essay_id",
    "criterion",
    "quoted_strength",
    "quoted_gap",
    "fix",
    "fix_is_correct",
    "fix_is_generic",
    "wrong_criterion",
    "contradicts_essay",
]


def _pick_20_essays(df: pd.DataFrame) -> pd.DataFrame:
    # Deterministic stratified selection: 10 Task 1 + 10 Task 2 spanning bands
    t1 = df[df["Task_Type"] == 1].sort_values(["Overall", "Essay_ID"]).reset_index(drop=True)
    t2 = df[df["Task_Type"] == 2].sort_values(["Overall", "Essay_ID"]).reset_index(drop=True)
    idx1 = np.linspace(0, len(t1) - 1, 10, dtype=int)
    idx2 = np.linspace(0, len(t2) - 1, 10, dtype=int)
    return pd.concat([t1.iloc[idx1], t2.iloc[idx2]]).reset_index(drop=True)


def main() -> None:
    if not is_ollama_available():
        raise RuntimeError("Ollama is not reachable at OLLAMA_BASE_URL; live Ollama is required to generate feedback_review.csv.")

    model = load_model(MODEL_PATH)
    checker = load_offtopic_checker()
    df = pd.read_csv("data.csv")
    sample = _pick_20_essays(df)

    essays = sample["Essay"].astype(str).tolist()
    prompts = sample["Prompt"].astype(str).tolist()
    tasks = sample["Task_Type"].astype(int).tolist()
    raw_preds = predict_frozen_batch(model, essays, prompts, tasks, apply_calibration=True)

    rows: list[dict[str, str]] = []
    md_lines: list[str] = [
        "# Reference Essays for `feedback_review.csv` (20 Essays)",
        "",
        "Use this file to read each source essay while filling in `0` or `1` in `feedback_review.csv`.",
        "",
    ]

    for i, r in sample.iterrows():
        eid = str(r["Essay_ID"])
        task = int(r["Task_Type"])
        prompt = str(r["Prompt"])
        essay = str(r["Essay"])
        pred_raw = float(raw_preds[i])
        pred_band = float(round_to_half_band(pred_raw))

        checks = check_essay(
            essay=essay,
            prompt=prompt,
            task=task,
            predicted_band=pred_band,
            checker=checker,
            raw_predicted_band=pred_raw,
        )
        CIRCUIT_BREAKER.reset()
        fb = generate_feedback(
            essay=essay,
            prompt=prompt,
            task=task,
            overall_band=pred_band,
            checks=checks,
        )
        src = str(fb.get("source", ""))
        print(f"[{i+1:2d}/20] {eid} | Task {task} | true={r['Overall']} pred={pred_band} | src={src}", flush=True)

        criteria = fb.get("criteria", {})
        for c_key in CRITERION_KEYS:
            c = criteria.get(c_key, {})
            rows.append(
                {
                    "essay_id": eid,
                    "criterion": str(c.get("label") or c_key),
                    "quoted_strength": str(c.get("quoted_strength") or ""),
                    "quoted_gap": str(c.get("quoted_gap") or ""),
                    "fix": str(c.get("fix") or ""),
                    "fix_is_correct": "",
                    "fix_is_generic": "",
                    "wrong_criterion": "",
                    "contradicts_essay": "",
                }
            )

        sents = _split_sentences(essay)
        md_lines.append(f"## Essay `{eid}` (Task {task} | Pred Band: {pred_band:.1f} | Source: `{src}`)")
        md_lines.append(f"**Prompt:** {prompt}")
        md_lines.append("")
        for s_i, s_txt in enumerate(sents, start=1):
            md_lines.append(f"- **S{s_i}:** {s_txt}")
        md_lines.append("")

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\nWrote {len(rows)} rows (20 essays x 4 criteria) to {OUT_CSV} with blank label columns.")
    print(f"Wrote source essay reference text to {OUT_MD}.")


if __name__ == "__main__":
    main()
