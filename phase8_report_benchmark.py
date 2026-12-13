"""Phase 8.8 Verification & Audit Report:
- Before/after outputs for 5 essays (4 from Phase 7 feedback_review.csv + a 230-word Task 2 under-min essay)
- % of feedback items (criteria & next_steps) backed by a detected issue or verified quote
- Post-Phase-8 cold /feedback latency (p50/p95 over 10 essays with LanguageTool en-GB + Ollama qwen2.5:7b)
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import backend
import db
from checks import load_offtopic_checker
from error_detector import get_language_tool
from feedback import CIRCUIT_BREAKER, CRITERION_KEYS, build_essay_facts, step_has_quote_or_issue, verify_quote_in_essay
from model import MODEL_PATH, WORD_RE, load as load_model

OUT_JSON = Path(__file__).parent / "phase8_8_report.json"

ESSAY_230W = (
    "Modern cities face serious transport congestion as populations grow rapidly in major commercial regions. While expanding road networks "
    "can provide temporary relief for private motorists, investing in public transportation delivers far greater "
    "long-term benefits for urban residents, regional economies, and the natural environment.\n\n"
    "On the one hand, building new highways improves freight logistics and serves commuters in outer districts "
    "where rail connections remain unavailable. Wide ring roads also allow commercial delivery vehicles to bypass "
    "residential neighbourhoods safely. However, new lanes quickly induce additional private car trips, which "
    "restores peak-hour bottlenecks and raises exhaust emissions within a few years.\n\n"
    "On the other hand, reliable underground trains, trams, and express buses move far more passengers per corridor "
    "while occupying much less urban land. Furthermore, affordable fares strengthen social mobility for university "
    "students, shift workers, and elderly citizens who cannot drive private vehicles daily. Cities that prioritised metro expansion over "
    "urban motorways consistently report cleaner air, lower household travel spending, and steadier journey times "
    "across busy metropolitan districts worldwide.\n\n"
    "In my opinion, governments should direct the majority of capital infrastructure budgets toward modern public "
    "transport networks while limiting new road construction to essential safety maintenance and rural connectors. "
    "Although strategic road upgrades remain necessary outside dense urban centres, sustainable mass transit provides "
    "the clearest long-term solution for growing metropolitan cities and supports healthier daily life for ordinary urban commuters today."
)


def main() -> None:
    t0 = time.time()
    model = load_model(MODEL_PATH)
    checker = load_offtopic_checker()
    # Pre-warm LanguageTool en-GB once so steady-state request latency isn't skewed by JVM boot
    t_lt0 = time.perf_counter()
    lt = get_language_tool(force_retry=True)
    lt_boot_sec = round(time.perf_counter() - t_lt0, 3)

    df = pd.read_csv("data.csv")
    rev_df = pd.read_csv("feedback_review.csv", dtype=str, keep_default_na=False)

    target_eids = ["IELTS_0125", "IELTS_1245", "IELTS_0347", "IELTS_1359"]
    cases: list[dict[str, Any]] = []
    for eid in target_eids:
        row = df[df["Essay_ID"] == eid].iloc[0]
        before_rows = rev_df[rev_df["essay_id"] == eid].to_dict(orient="records")
        cases.append({
            "essay_id": eid,
            "task": int(row["Task_Type"]),
            "true_band": float(row["Overall"]),
            "prompt": str(row["Prompt"]),
            "essay": str(row["Essay"]),
            "before_feedback_csv": before_rows,
        })

    wc_230 = len(WORD_RE.findall(ESSAY_230W))
    cases.append({
        "essay_id": "SYNTH_230W_T2",
        "task": 2,
        "true_band": None,
        "prompt": "Some people think governments should invest more in public transport rather than building new roads. Discuss both views and give your opinion.",
        "essay": ESSAY_230W,
        "word_count_actual": wc_230,
        "before_note": "Prior uncapped/v2 baseline behavior on 230-word Task 2 (Prompt #13 reference): Predicted Overall 8.0, criterion [8.12, 8.12, 7.62, 8.12], generic next_steps.",
    })

    # Extra 5 essays for n=10 latency sample
    extra_df = df[~df["Essay_ID"].isin(target_eids)].iloc[:5]
    extra_payloads = [
        {"task": int(r["Task_Type"]), "prompt": str(r["Prompt"]), "essay": str(r["Essay"])}
        for _, r in extra_df.iterrows()
    ]

    comparisons: list[dict[str, Any]] = []
    fb_latencies: list[float] = []
    crit_items_total = 0
    crit_items_backed = 0
    steps_total = 0
    steps_backed = 0
    reused_gap_count = 0
    s_id_leaks = 0
    unitless_leaks = 0

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        orig_db, orig_key = db.DB_PATH, db.LOCAL_KEY_PATH
        db.DB_PATH = Path(tmpdir) / "phase88_audit.db"
        db.LOCAL_KEY_PATH = Path(tmpdir) / ".phase88_fernet.key"
        db._FERNET_SINGLETON = None
        CIRCUIT_BREAKER.reset()

        try:
            with TestClient(backend.app) as client:
                backend.STATE["model"] = model
                backend.STATE["checker"] = checker

                for idx, c in enumerate(cases):
                    req = {"task": c["task"], "prompt": c["prompt"], "essay": c["essay"]}
                    rs = client.post("/score", json=req)
                    assert rs.status_code == 200
                    sd = rs.json()

                    tf0 = time.perf_counter()
                    rf = client.post("/feedback?async_mode=false", json=req)
                    dt_fb = time.perf_counter() - tf0
                    assert rf.status_code == 200
                    fd = rf.json()["feedback"]
                    fb_latencies.append(dt_fb)

                    facts = build_essay_facts(
                        c["essay"], c["prompt"], c["task"], sd["overall"], sd["checks"], issues_report=sd.get("issues_report")
                    )
                    sents = facts["sentences"]

                    # Verify backing & hygiene metrics on all 4 criteria + 3 next_steps
                    crit_out = fd.get("criteria", {})
                    gaps_seen = []
                    for ck in CRITERION_KEYS:
                        item = crit_out[ck]
                        crit_items_total += 1
                        qs = item.get("quoted_strength")
                        qg = item.get("quoted_gap")
                        fx = str(item.get("fix") or "")
                        has_s = bool(qs and verify_quote_in_essay(qs, c["essay"]))
                        has_g = bool(qg and (qg == "no specific gap found" or verify_quote_in_essay(qg, c["essay"])))
                        has_tok = step_has_quote_or_issue(fx, sents, facts)
                        if (has_s and has_g) or has_tok:
                            crit_items_backed += 1
                        if qg and qg != "no specific gap found":
                            gaps_seen.append(qg.lower())
                        if re.search(r"\bS\d+\b|\bsentence\s*\[?\d+\]?", fx, re.I):
                            s_id_leaks += 1
                        if "root_ttr" in fx or re.search(r"currently at \d+\.\d+", fx, re.I):
                            unitless_leaks += 1

                    if len(gaps_seen) != len(set(gaps_seen)):
                        reused_gap_count += 1

                    for ns in fd.get("next_steps", []):
                        steps_total += 1
                        if step_has_quote_or_issue(ns, sents, facts):
                            steps_backed += 1
                        if re.search(r"\bS\d+\b|\bsentence\s*\[?\d+\]?", ns, re.I):
                            s_id_leaks += 1
                        if "root_ttr" in ns or re.search(r"currently at \d+\.\d+", ns, re.I):
                            unitless_leaks += 1

                    comparisons.append({
                        "essay_id": c["essay_id"],
                        "task": c["task"],
                        "true_band": c["true_band"],
                        "word_count": sd["checks"]["word_count"],
                        "after_overall": sd["overall"],
                        "raw_ml_band": sd["checks"].get("raw_ml_band"),
                        "under_min_cap_applied": sd["checks"].get("under_min_cap_applied"),
                        "under_min_note": sd["checks"].get("under_min_note"),
                        "likely_range_str": sd.get("likely_range_str"),
                        "issues_per_100_words": sd["issues_report"]["issues_per_100_words"],
                        "detector": sd["issues_report"]["detector"],
                        "sample_issues": sd["issues_report"]["issues"][:5],
                        "feedback_latency_sec": round(dt_fb, 2),
                        "before": c.get("before_feedback_csv") or c.get("before_note"),
                        "after_feedback": fd,
                    })
                    print(
                        f"  Audited [{idx+1}/5] {c['essay_id']} (wc={sd['checks']['word_count']}): "
                        f"overall={sd['overall']} (raw={sd['checks'].get('raw_ml_band')}, cap={sd['checks'].get('under_min_cap_applied')}) | "
                        f"issues/100w={sd['issues_report']['issues_per_100_words']} | fb={dt_fb:.2f}s ({fd['source']})",
                        flush=True,
                    )

                # Additional 5 essays for n=10 latency stats
                for j, req in enumerate(extra_payloads):
                    tf0 = time.perf_counter()
                    rf = client.post("/feedback?async_mode=false", json=req)
                    dt_fb = time.perf_counter() - tf0
                    assert rf.status_code == 200
                    fb_latencies.append(dt_fb)
                    print(f"  Latency extra [{j+1}/5]: fb={dt_fb:.2f}s", flush=True)
        finally:
            db.DB_PATH = orig_db
            db.LOCAL_KEY_PATH = orig_key
            db._FERNET_SINGLETON = None

    total_items = crit_items_total + steps_total
    total_backed = crit_items_backed + steps_backed
    arr_lat = np.asarray(fb_latencies, dtype=np.float64)

    payload = {
        "lt_initialized": lt is not None,
        "lt_boot_sec": lt_boot_sec,
        "five_essay_audit": comparisons,
        "grounding_summary": {
            "criterion_items_backed": f"{crit_items_backed}/{crit_items_total}",
            "criterion_items_backed_pct": round(crit_items_backed / max(crit_items_total, 1) * 100.0, 2),
            "next_steps_backed": f"{steps_backed}/{steps_total}",
            "next_steps_backed_pct": round(steps_backed / max(steps_total, 1) * 100.0, 2),
            "all_feedback_items_backed": f"{total_backed}/{total_items}",
            "all_feedback_items_backed_pct": round(total_backed / max(total_items, 1) * 100.0, 2),
            "reused_gap_quotes_essays": reused_gap_count,
            "s_id_leaks": s_id_leaks,
            "unitless_metric_leaks": unitless_leaks,
        },
        "feedback_latency_post_phase8_sec": {
            "n": int(len(arr_lat)),
            "p50": round(float(np.percentile(arr_lat, 50)), 2),
            "p95": round(float(np.percentile(arr_lat, 95)), 2),
            "mean": round(float(np.mean(arr_lat)), 2),
            "min": round(float(np.min(arr_lat)), 2),
            "max": round(float(np.max(arr_lat)), 2),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== PHASE 8.8 AUDIT SUMMARY ===")
    print("Grounding:", json.dumps(payload["grounding_summary"], indent=2))
    print("Post-Phase-8 /feedback latency (n=10):", json.dumps(payload["feedback_latency_post_phase8_sec"], indent=2))


if __name__ == "__main__":
    main()
