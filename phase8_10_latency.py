"""Phase 8.10 Latency Benchmark:
- Time-to-first-result (POST /score: band + flags + detected issues via pre-warmed LanguageTool)
- Time-to-full-feedback (POST /score + POST /feedback?async_mode=true + poll GET /feedback/{job_id})
  with 4 concurrent per-criterion Ollama calls.
- Also benchmarks OLLAMA_NUM_PARALLEL=4 vs default on 3 essays to check CPU/GPU behavior.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import backend
import db
from checks import load_offtopic_checker
from error_detector import get_language_tool
from feedback import CIRCUIT_BREAKER
from model import MODEL_PATH, load as load_model

OUT_JSON = Path(__file__).parent / "phase8_10_latency.json"


def _stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _poll_feedback(client: TestClient, payload: dict[str, Any]) -> tuple[float, str]:
    t0 = time.perf_counter()
    r = client.post("/feedback?async_mode=true", json=payload)
    assert r.status_code == 200
    d = r.json()
    if d.get("status") == "completed":
        return time.perf_counter() - t0, str(d["feedback"].get("source", ""))
    job_id = d["job_id"]
    deadline = time.time() + 180.0
    while time.time() < deadline:
        p = client.get(f"/feedback/{job_id}")
        assert p.status_code == 200
        pd_json = p.json()
        if pd_json.get("status") == "completed":
            return time.perf_counter() - t0, str(pd_json["feedback"].get("source", ""))
        if pd_json.get("status") == "failed":
            raise RuntimeError(pd_json.get("error") or "Async job failed")
        time.sleep(0.15)
    raise TimeoutError("Async job timed out")


def main() -> None:
    df = pd.read_csv("data.csv")
    sample_df = pd.concat([
        df[df["Task_Type"] == 1].iloc[:5],
        df[df["Task_Type"] == 2].iloc[:5],
    ]).reset_index(drop=True)
    payloads = [
        {"task": int(r["Task_Type"]), "prompt": str(r["Prompt"]), "essay": str(r["Essay"])}
        for _, r in sample_df.iterrows()
    ]

    model = load_model(MODEL_PATH)
    checker = load_offtopic_checker()
    get_language_tool(force_retry=True)

    first_result_cold_s: list[float] = []
    first_result_warm_s: list[float] = []
    fb_only_async_s: list[float] = []
    full_e2e_s: list[float] = []
    sources: list[str] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        orig_db, orig_key = db.DB_PATH, db.LOCAL_KEY_PATH
        db.DB_PATH = Path(tmpdir) / "lat810.db"
        db.LOCAL_KEY_PATH = Path(tmpdir) / ".lat810.key"
        db._FERNET_SINGLETON = None
        CIRCUIT_BREAKER.reset()

        try:
            with TestClient(backend.app) as client:
                backend.STATE["model"] = model
                backend.STATE["checker"] = checker

                # Warm-up 1 call so torch/LT JIT isn't counted as steady-state cold inference,
                # though TestClient lifespan already pre-warmed both!
                for idx, p in enumerate(payloads):
                    t0 = time.perf_counter()
                    rs = client.post("/score", json=p)
                    dt_first = time.perf_counter() - t0
                    assert rs.status_code == 200 and not rs.json()["cached"]
                    assert "issues_report" in rs.json()

                    dt_fb, src = _poll_feedback(client, p)
                    dt_total = dt_first + dt_fb
                    first_result_cold_s.append(dt_first)
                    fb_only_async_s.append(dt_fb)
                    full_e2e_s.append(dt_total)
                    sources.append(src)
                    print(
                        f"  [{idx+1:2d}/10] first={dt_first:.3f}s | async_fb={dt_fb:.2f}s | total={dt_total:.2f}s ({src})",
                        flush=True,
                    )

                # Warm cache first-result check
                for p in payloads:
                    t0 = time.perf_counter()
                    rs = client.post("/score", json=p)
                    dt_w = time.perf_counter() - t0
                    assert rs.status_code == 200 and rs.json()["cached"]
                    first_result_warm_s.append(dt_w)

                # Compare OLLAMA_NUM_PARALLEL=4 on port 11435 across first 3 essays
                ab_default_3 = full_e2e_s[:3]
                ab_parallel4_3: list[float] = []
                parallel_test_status = "not_run"
                env_p4 = os.environ.copy()
                env_p4["OLLAMA_HOST"] = "127.0.0.1:11435"
                env_p4["OLLAMA_NUM_PARALLEL"] = "4"
                proc = None
                try:
                    proc = subprocess.Popen(
                        ["ollama", "serve"],
                        env=env_p4,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    ready = False
                    for _ in range(20):
                        try:
                            if httpx.get("http://127.0.0.1:11435/api/tags", timeout=1.0).status_code == 200:
                                ready = True
                                break
                        except Exception:
                            time.sleep(0.5)
                    if ready:
                        os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:11435"
                        # Fresh DB so /feedback isn't cached
                        db.DB_PATH = Path(tmpdir) / "lat810_p4.db"
                        db.init_db()
                        for j in range(3):
                            p_j = payloads[j]
                            t0 = time.perf_counter()
                            client.post("/score", json=p_j)
                            t_f = time.perf_counter() - t0
                            dt_fb4, _ = _poll_feedback(client, p_j)
                            ab_parallel4_3.append(round(t_f + dt_fb4, 3))
                            print(f"  [OLLAMA_NUM_PARALLEL=4 {j+1}/3] total={t_f + dt_fb4:.2f}s", flush=True)
                        parallel_test_status = "completed"
                    else:
                        parallel_test_status = "server_failed_to_bind_11435"
                except Exception as exc:
                    parallel_test_status = f"error: {type(exc).__name__}: {exc}"
                finally:
                    os.environ.pop("OLLAMA_BASE_URL", None)
                    if proc is not None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except Exception:
                            proc.kill()
        finally:
            db.DB_PATH = orig_db
            db.LOCAL_KEY_PATH = orig_key
            db._FERNET_SINGLETON = None

    payload = {
        "protocol": "Phase 8.10 Concurrent 4-Call Async Benchmark (n=10 essays)",
        "target_first_result_sec": 2.0,
        "time_to_first_result_cold_sec": _stats(first_result_cold_s),
        "time_to_first_result_warm_ms": _stats([x * 1000.0 for x in first_result_warm_s]),
        "async_feedback_only_sec": _stats(fb_only_async_s),
        "time_to_full_feedback_sec": _stats(full_e2e_s),
        "ollama_num_parallel_4_ab": {
            "status": parallel_test_status,
            "default_3_essays_sec": [round(x, 3) for x in ab_default_3],
            "parallel_4_3_essays_sec": ab_parallel4_3,
            "default_mean_sec": round(float(np.mean(ab_default_3)), 3),
            "parallel_4_mean_sec": round(float(np.mean(ab_parallel4_3)), 3) if ab_parallel4_3 else None,
        },
        "sources": list(set(sources)),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== PHASE 8.10 LATENCY REPORT ===")
    print("First result (cold):", payload["time_to_first_result_cold_sec"])
    print("First result (warm ms):", payload["time_to_first_result_warm_ms"])
    print("Full feedback (e2e):", payload["time_to_full_feedback_sec"])
    print("OLLAMA_NUM_PARALLEL=4 A/B:", payload["ollama_num_parallel_4_ab"])


if __name__ == "__main__":
    main()
