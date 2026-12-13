"""Phase 7.7 Latency & RAM Benchmark for /score (cold & warm cache) and /feedback (4 Ollama calls)."""

from __future__ import annotations

import ctypes
import json
import os
import tempfile
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import backend
import db
from checks import load_offtopic_checker
from feedback import CIRCUIT_BREAKER, is_ollama_available
from model import MODEL_PATH, load as load_model

OUT_JSON = Path(__file__).parent / "phase7_7_latency.json"


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_rss_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) on Windows via psapi.GetProcessMemoryInfo."""
    psapi = ctypes.WinDLL("psapi")
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel32.GetCurrentProcess()
    pmc = _PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
    ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
    if not ok:
        return -1.0, -1.0
    return round(pmc.WorkingSetSize / (1024 * 1024), 1), round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)


def _stats(vals: list[float], unit: str = "s") -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "unit": unit,
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def main() -> None:
    rss_before_mb, _ = get_rss_mb()
    t_load0 = time.perf_counter()
    model = load_model(MODEL_PATH)
    checker = load_offtopic_checker()
    model_load_sec = round(time.perf_counter() - t_load0, 3)
    rss_after_load_mb, peak_after_load_mb = get_rss_mb()

    df = pd.read_csv("data.csv")
    # Pick 15 diverse essays (Task 1 & 2, spanning length & band)
    sample_df = pd.concat([
        df[df["Task_Type"] == 1].sort_values("Overall").iloc[[0, 50, 150, 280, 400, 500, 550]],
        df[df["Task_Type"] == 2].sort_values("Overall").iloc[[0, 60, 180, 320, 450, 580, 660, 700]],
    ]).reset_index(drop=True)

    ollama_live = is_ollama_available()
    print(f"Loaded {model['model_version']} in {model_load_sec}s | RSS={rss_after_load_mb} MB | Ollama live={ollama_live}", flush=True)

    score_cold_s: list[float] = []
    score_warm_s: list[float] = []
    fb_cold_s: list[float] = []
    fb_warm_s: list[float] = []
    fb_sources: list[str] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        orig_db, orig_key = db.DB_PATH, db.LOCAL_KEY_PATH
        db.DB_PATH = Path(tmpdir) / "bench_history.db"
        db.LOCAL_KEY_PATH = Path(tmpdir) / ".bench_fernet.key"
        db._FERNET_SINGLETON = None
        CIRCUIT_BREAKER.reset()

        backend.STATE["model"] = model
        backend.STATE["checker"] = checker
        try:
            with TestClient(backend.app) as client:
                backend.STATE["model"] = model
                backend.STATE["checker"] = checker

                # Benchmark /score (cold cache) on 15 essays
                payloads = [
                    {
                        "task": int(row["Task_Type"]),
                        "prompt": str(row["Prompt"]),
                        "essay": str(row["Essay"]),
                    }
                    for _, row in sample_df.iterrows()
                ]

                for i, p in enumerate(payloads):
                    t0 = time.perf_counter()
                    r = client.post("/score", json=p)
                    dt = time.perf_counter() - t0
                    assert r.status_code == 200 and not r.json()["cached"]
                    score_cold_s.append(dt)

                # Benchmark /score (warm cache) on same 15 essays
                for p in payloads:
                    t0 = time.perf_counter()
                    r = client.post("/score", json=p)
                    dt = time.perf_counter() - t0
                    assert r.status_code == 200 and r.json()["cached"]
                    score_warm_s.append(dt)

                # Benchmark /feedback (4 Ollama calls) on first 10 essays (5 T1 + 5 T2)
                fb_payloads = payloads[:5] + payloads[7:12]
                for idx, p in enumerate(fb_payloads):
                    t0 = time.perf_counter()
                    r = client.post("/feedback?async_mode=false", json=p)
                    dt = time.perf_counter() - t0
                    assert r.status_code == 200
                    d = r.json()
                    assert not d.get("cached", False)
                    src = str(d["feedback"].get("source", ""))
                    fb_sources.append(src)
                    fb_cold_s.append(dt)
                    print(f"  /feedback cold [{idx+1}/10]: {dt:.2f}s ({src})", flush=True)

                # Benchmark /feedback (warm cache) on same 10 essays
                for p in fb_payloads:
                    t0 = time.perf_counter()
                    r = client.post("/feedback?async_mode=false", json=p)
                    dt = time.perf_counter() - t0
                    assert r.status_code == 200 and r.json()["cached"]
                    fb_warm_s.append(dt)
        finally:
            db.DB_PATH = orig_db
            db.LOCAL_KEY_PATH = orig_key
            db._FERNET_SINGLETON = None

    rss_end_mb, peak_end_mb = get_rss_mb()

    payload = {
        "model_version": str(model["model_version"]),
        "ollama_live": bool(ollama_live),
        "ram_mb": {
            "before_model_load_rss": rss_before_mb,
            "after_model_load_rss": rss_after_load_mb,
            "after_benchmark_rss": rss_end_mb,
            "peak_rss": peak_end_mb,
        },
        "model_startup_load_sec": model_load_sec,
        "score_cold_cache_sec": _stats(score_cold_s, "sec"),
        "score_warm_cache_ms": _stats([x * 1000.0 for x in score_warm_s], "ms"),
        "feedback_cold_cache_sec": _stats(fb_cold_s, "sec"),
        "feedback_warm_cache_ms": _stats([x * 1000.0 for x in fb_warm_s], "ms"),
        "feedback_sources": fb_sources,
        "parallelized_feedback_calls": False,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== PHASE 7.7 LATENCY & RAM BENCHMARK ===")
    print(f"Startup load : {model_load_sec:.2f}s | RSS after load={rss_after_load_mb} MB | Peak RSS={peak_end_mb} MB")
    print(f"/score cold  : p50={payload['score_cold_cache_sec']['p50']:.3f}s | p95={payload['score_cold_cache_sec']['p95']:.3f}s")
    print(f"/score warm  : p50={payload['score_warm_cache_ms']['p50']:.2f}ms | p95={payload['score_warm_cache_ms']['p95']:.2f}ms")
    print(f"/feedback cold: p50={payload['feedback_cold_cache_sec']['p50']:.2f}s | p95={payload['feedback_cold_cache_sec']['p95']:.2f}s | sources={set(fb_sources)}")
    print(f"/feedback warm: p50={payload['feedback_warm_cache_ms']['p50']:.2f}ms | p95={payload['feedback_warm_cache_ms']['p95']:.2f}ms")


if __name__ == "__main__":
    main()
