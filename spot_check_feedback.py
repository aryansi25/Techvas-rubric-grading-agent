"""Phase 5.7: Spot-check LLM feedback quality across 20 diverse essays (Task 1/2, low/mid/high, short)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from checks import check_essay, load_conformal_table, load_offtopic_checker
from feedback import (
    CIRCUIT_BREAKER,
    build_essay_facts,
    filter_contradicting_fix,
    generate_feedback,
    is_concrete_next_step,
    verify_quote_in_essay,
)
from model import load as load_model, score as score_essay

OUT_JSON = Path(__file__).parent / "feedback_spot_check.json"


def select_20_diverse_essays(df: pd.DataFrame) -> pd.DataFrame:
    picks = [
        df[df["Overall"] <= 5.0].head(4),
        df[(df["Overall"] >= 5.5) & (df["Overall"] <= 7.5) & (df["Task_Type"] == 1)].head(5),
        df[(df["Overall"] >= 5.5) & (df["Overall"] <= 7.5) & (df["Task_Type"] == 2)].head(5),
        df[df["Overall"] >= 8.0].head(4),
        df[df["Under_Min_Words"] == True].head(6),
    ]
    out = pd.concat(picks, ignore_index=True).drop_duplicates(subset=["Essay_ID"]).head(20)
    return out


def main() -> None:
    t0 = time.time()
    df = pd.read_csv("data.csv")
    sample = select_20_diverse_essays(df)
    model = load_model()
    checker = load_offtopic_checker()
    ctable = load_conformal_table()

    records = []
    total_criteria = 0
    valid_half_bands = 0
    verbatim_quotes = 0
    total_quotes = 0
    contradictions_caught = 0
    post_filter_contradictions = 0
    concrete_steps = 0
    total_steps = 0
    ollama_used = 0

    CIRCUIT_BREAKER.reset()
    for idx, row in sample.iterrows():
        essay = str(row["Essay"])
        prompt = str(row["Prompt"])
        task = int(row["Task_Type"])
        pred_band = score_essay(model, essay, prompt, task)
        chk = check_essay(essay, prompt, task, pred_band, checker=checker, conformal_table=ctable)
        facts = build_essay_facts(essay, prompt, task, pred_band, chk)
        fb = generate_feedback(essay, prompt, task, pred_band, chk)

        if str(fb.get("source", "")).startswith("ollama:"):
            ollama_used += 1
        vstats = fb.get("validation_stats", {})
        contradictions_caught += int(vstats.get("contradictions_filtered", 0))

        crit_summary = {}
        for ck, cv in fb["criteria"].items():
            total_criteria += 1
            b = cv.get("band")
            if b is not None and abs(b * 2 - round(b * 2)) < 1e-6:
                valid_half_bands += 1
            for qk in ("quoted_strength", "quoted_gap"):
                qv = cv.get(qk)
                if qv:
                    total_quotes += 1
                    if verify_quote_in_essay(qv, essay) is not None:
                        verbatim_quotes += 1
            _, still_bad = filter_contradicting_fix(cv["fix"], ck, facts, cv["fix"])
            if still_bad:
                post_filter_contradictions += 1
            crit_summary[ck] = {"band": b, "fix": cv["fix"]}

        for st in fb["next_steps"]:
            total_steps += 1
            if is_concrete_next_step(st, facts["sentences"], facts):
                concrete_steps += 1

        records.append(
            {
                "Essay_ID": row["Essay_ID"],
                "task": task,
                "true_overall": float(row["Overall"]),
                "pred_band": pred_band,
                "source": fb["source"],
                "contradictions_filtered": int(vstats.get("contradictions_filtered", 0)),
                "criteria": crit_summary,
                "next_steps": fb["next_steps"],
            }
        )
        print(f"[{len(records):2d}/20] {row['Essay_ID']} | src={fb['source']} | caught={vstats.get('contradictions_filtered', 0)}", flush=True)

    summary = {
        "n_essays": len(records),
        "ollama_responses": ollama_used,
        "valid_half_band_pct": round(100.0 * valid_half_bands / max(total_criteria, 1), 2),
        "verbatim_quote_pct": round(100.0 * verbatim_quotes / max(total_quotes, 1), 2),
        "raw_llm_contradictions_caught": contradictions_caught,
        "raw_llm_contradiction_rate_pct": round(100.0 * contradictions_caught / max(total_criteria, 1), 2),
        "post_filter_contradictions": post_filter_contradictions,
        "concrete_next_steps_pct": round(100.0 * concrete_steps / max(total_steps, 1), 2),
        "elapsed_sec": round(time.time() - t0, 1),
        "samples": records,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSPOT CHECK SUMMARY:")
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
