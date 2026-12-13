"""Comprehensive smoke & v2 hardening tests (runs locally and in CI without external APIs)."""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import backend
import db
import feedback
import model as model_mod
from checks import (
    build_conformal_table,
    check_essay,
    compute_conformal_interval,
    load_conformal_table,
    load_offtopic_checker,
)
from feedback import (
    CIRCUIT_BREAKER,
    OllamaCircuitBreaker,
    align_criterion_bands,
    build_essay_facts,
    build_template_feedback,
    filter_contradicting_fix,
    generate_feedback,
    is_concrete_next_step,
    resolve_sentence_quote,
    verify_quote_in_essay,
)
from model import MODEL_PATH, fit_baseline_pipeline, load as load_model, score as score_essay


def _build_ci_fallback_model() -> dict:
    """Fast deterministic fallback artifact for CI environments without model_artifact.joblib."""
    df = pd.read_csv(ROOT / "data.csv").head(40)
    base = fit_baseline_pipeline(df, alpha=10.0)
    iso = IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip")
    iso.fit(np.linspace(3.0, 9.0, 20), np.linspace(3.0, 9.0, 20))
    base["isotonic_calibrator"] = iso
    base["provenance"] = {
        "blend_weight_w": 0.6,
        "blend_cv_mae_curve": {"0.5": 0.6595, "0.6": 0.6614},
        "branch_config": "ridge",
        "calibration": {"method": "isotonic_oof", "applied": True},
        "cv_mean_std": {"mae_mean": 0.6451},
        "timestamp": "ci-fixture",
    }
    return base


class TestIeltsAppV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if MODEL_PATH.exists():
            cls.model = load_model(MODEL_PATH)
            cls.has_real_v2_artifact = True
        else:
            cls.model = _build_ci_fallback_model()
            cls.has_real_v2_artifact = False
        cls.checker = load_offtopic_checker()

    def setUp(self) -> None:
        CIRCUIT_BREAKER.reset()

    def test_v2_artifact_provenance_and_calibration(self) -> None:
        prov = self.model.get("provenance", {})
        self.assertIn("blend_weight_w", prov)
        self.assertIn("blend_cv_mae_curve", prov)
        self.assertIn("branch_config", prov)
        self.assertIn("calibration", prov)
        self.assertIsNotNone(self.model.get("isotonic_calibrator"))

        if self.has_real_v2_artifact:
            self.assertTrue(str(self.model["model_version"]).startswith(("v2_", "v3_")))
            self.assertIn("test_metrics", prov)
            self.assertIsNotNone(prov["test_metrics"])

        # Verify calibration is actually applied in the score path
        prompt = "Some people think governments should invest more in public transport than building new roads."
        essay = (
            "Public transportation moves commuters efficiently while reducing urban congestion and carbon emissions. "
            "Expanding highways in crowded cities often induces more car travel rather than solving traffic permanently. "
            "Therefore, prioritizing buses and metro rail delivers better long-term value for society."
        )
        with patch.object(
            self.model["isotonic_calibrator"],
            "predict",
            wraps=self.model["isotonic_calibrator"].predict,
        ) as spy_cal:
            band = score_essay(self.model, essay, prompt, 2)
            self.assertGreaterEqual(spy_cal.call_count, 1)
            self.assertGreaterEqual(band, 0.0)
            self.assertLessEqual(band, 9.0)
            self.assertEqual(round(band * 2) / 2, band)

    def test_checks_flags_and_confidence(self) -> None:
        res = check_essay(
            essay="Cats and dogs are nice pets for families and children around the world every day. " * 3,
            prompt="The line graph compares annual electricity generation from solar and wind sources.",
            task=1,
            predicted_band=6.0,
            checker=self.checker,
        )
        self.assertTrue(res["under_min_words"])
        self.assertTrue(res["off_topic"])
        self.assertEqual(res["confidence"], "Low")

    def test_quote_verification_and_band_alignment(self) -> None:
        essay = "It’s clear that  “public transport”  reduces urban pollution."
        verified = verify_quote_in_essay('It\'s clear that "public transport" reduces', essay)
        self.assertIsNotNone(verified)
        self.assertIsNone(verify_quote_in_essay("completely fabricated quote not in text", essay))

        aligned = align_criterion_bands([5.0, 6.0, 6.0, 7.0], 6.5)
        self.assertAlmostEqual(sum(aligned) / 4.0, 6.5, places=2)

    def test_template_feedback_hides_criterion_bands(self) -> None:
        essay = "Public transit lowers emissions and helps commuters save money every single day. " * 8
        prompt = "Discuss the benefits of public transport."
        checks = check_essay(essay, prompt, 2, 6.0, checker=self.checker)
        fb = build_template_feedback(essay, prompt, 2, 6.0, checks)
        self.assertEqual(fb["source"], "template_fallback")
        self.assertEqual(len(fb["next_steps"]), 3)
        for crit in fb["criteria"].values():
            self.assertIsNone(crit["band"])

    def test_circuit_breaker_trips_and_recovers(self) -> None:
        cb = OllamaCircuitBreaker(failure_threshold=3, base_cooldown_sec=60.0)
        self.assertEqual(cb.state, "CLOSED")
        self.assertTrue(cb.allow_request(now=0.0))

        cb.record_failure("timeout", now=1.0)
        cb.record_failure("timeout", now=2.0)
        self.assertEqual(cb.state, "CLOSED")
        cb.record_failure("timeout", now=3.0)
        self.assertEqual(cb.state, "OPEN")
        self.assertFalse(cb.allow_request(now=30.0))

        # Half-open after 60s cooldown, then success closes circuit
        self.assertTrue(cb.allow_request(now=65.0))
        self.assertEqual(cb.state, "HALF_OPEN")
        cb.record_success(now=66.0)
        self.assertEqual(cb.state, "CLOSED")

        # Also test generate_feedback trips global CIRCUIT_BREAKER on repeated errors
        with patch("feedback._call_ollama_once", side_effect=RuntimeError("conn refused")):
            checks = {"under_min_words": False, "off_topic": False}
            fb1 = generate_feedback("word " * 50, "Prompt", 2, 6.5, checks)
            fb2 = generate_feedback("word " * 50, "Prompt", 2, 6.5, checks)
            self.assertEqual(fb1["source"], "template_fallback")
            self.assertEqual(fb2["source"], "template_fallback")
            self.assertEqual(CIRCUIT_BREAKER.state, "OPEN")

    def test_fastapi_score_cache_no_plaintext_db_async_job_and_auth(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            orig_db = db.DB_PATH
            orig_key_path = db.LOCAL_KEY_PATH
            db.DB_PATH = Path(tmpdir) / "test_history.db"
            db.LOCAL_KEY_PATH = Path(tmpdir) / ".db_fernet.key"
            db._FERNET_SINGLETON = None
            backend.STATE["model"] = self.model
            backend.STATE["checker"] = self.checker

            unique_secret_phrase = "UNIQUE_PLAINTEXT_SENTINEL_XYZ123"
            payload = {
                "task": 2,
                "prompt": "Governments should invest more in public transport than new roads.",
                "essay": (
                    f"{unique_secret_phrase} in rapidly growing cities, traffic congestion harms productivity. "
                    "Investing in reliable buses and metro rail moves far more commuters than widening roads. "
                    "Furthermore, cleaner public transit lowers emissions and makes travel affordable for citizens. "
                    "In conclusion, funding public transportation provides greater long-term benefits than building highways."
                ),
            }

            try:
                with TestClient(backend.app) as client:
                    backend.STATE["model"] = self.model
                    r_health = client.get("/health")
                    self.assertEqual(r_health.status_code, 200)

                    # Validation errors
                    self.assertEqual(
                        client.post("/score", json={"task": 2, "prompt": "", "essay": "word " * 40}).status_code,
                        400,
                    )
                    self.assertEqual(
                        client.post("/score", json={"task": 2, "prompt": "Topic.", "essay": "Too short."}).status_code,
                        400,
                    )

                    # First /score: miss -> computes & caches
                    r1 = client.post("/score", json=payload)
                    self.assertEqual(r1.status_code, 200)
                    d1 = r1.json()
                    self.assertFalse(d1["cached"])

                    # Second /score: O(DB read) cache hit without calling predict_frozen_batch
                    with patch.object(backend, "predict_frozen_batch", side_effect=AssertionError("Should hit DB score cache!")):
                        r2 = client.post("/score", json=payload)
                        self.assertEqual(r2.status_code, 200)
                        d2 = r2.json()
                        self.assertTrue(d2["cached"])
                        self.assertEqual(d1["overall"], d2["overall"])

                    # Async /feedback job + polling
                    r_async = client.post("/feedback?async_mode=true", json=payload)
                    self.assertEqual(r_async.status_code, 200)
                    job_id = r_async.json()["job_id"]
                    final_job = None
                    for _ in range(600):
                        poll = client.get(f"/feedback/{job_id}")
                        self.assertEqual(poll.status_code, 200)
                        if poll.json()["status"] == "completed":
                            final_job = poll.json()
                            break
                        time.sleep(0.1)
                    self.assertIsNotNone(final_job)
                    self.assertEqual(final_job["status"], "completed")
                    self.assertIn("feedback", final_job)
                    self.assertIn("likely_range", d1)
                    self.assertIn("bucket_accuracy", d1)

                    # Cached feedback on repeat
                    r_fb_cached = client.post("/feedback", json=payload)
                    self.assertTrue(r_fb_cached.json()["cached"])

                    # History returns decrypted essay for API caller
                    hist = client.get("/history").json()
                    self.assertGreaterEqual(hist["count"], 1)
                    self.assertIn(unique_secret_phrase, hist["items"][0]["essay"])

                    # API key header check when configured
                    with patch.dict(os.environ, {"API_AUTH_KEY": "secret-hackathon-key"}):
                        self.assertEqual(client.get("/history").status_code, 401)
                        self.assertEqual(
                            client.get("/history", headers={"X-API-Key": "secret-hackathon-key"}).status_code,
                            200,
                        )

                # Confirm WAL mode and ZERO plaintext essay strings inside SQLite file
                with closing(sqlite3.connect(db.DB_PATH)) as conn:
                    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                    self.assertEqual(mode.lower(), "wal")
                raw_db_bytes = db.DB_PATH.read_bytes()
                self.assertNotIn(unique_secret_phrase.encode("utf-8"), raw_db_bytes)
            finally:
                db.DB_PATH = orig_db
                db.LOCAL_KEY_PATH = orig_key_path
                db._FERNET_SINGLETON = None

    def test_valid_half_band_output(self) -> None:
        cases = [
            ([5.0, 6.0, 6.0, 7.0], 6.5),
            ([7.5, 8.1, 8.2, 7.7], 8.0),
            ([8.0, 8.5, 9.0, 9.0], 8.5),
            ([0.0, 0.5, 1.0, 1.0], 0.5),
        ]
        for raw, target in cases:
            aligned = align_criterion_bands(raw, target)
            self.assertEqual(len(aligned), 4)
            for b in aligned:
                self.assertGreaterEqual(b, 0.0)
                self.assertLessEqual(b, 9.0)
                self.assertEqual(round(b * 2.0) / 2.0, b)
            mean_rounded = round((sum(aligned) / 4.0) * 2.0) / 2.0
            self.assertEqual(mean_rounded, round(target * 2.0) / 2.0)

    def test_sentence_id_quote_resolution(self) -> None:
        essay = "Public transit lowers urban emissions. Furthermore, buses move commuters efficiently."
        sentences = [
            "Public transit lowers urban emissions.",
            "Furthermore, buses move commuters efficiently.",
        ]
        self.assertEqual(resolve_sentence_quote(1, None, sentences, essay), sentences[0])
        self.assertEqual(resolve_sentence_quote("S2", None, sentences, essay), sentences[1])
        self.assertIsNone(resolve_sentence_quote(99, "not in essay", sentences, essay))

    def test_conformal_coverage_on_heldout_fold(self) -> None:
        if "oof_cal_preds" in self.model and "oof_y" in self.model and "oof_tasks" in self.model:
            p = np.asarray(self.model["oof_cal_preds"], dtype=np.float64)
            y = np.asarray(self.model["oof_y"], dtype=np.float64)
            t = np.asarray(self.model["oof_tasks"], dtype=int)
            df_all = pd.read_csv(ROOT / "data.csv")
            groups = df_all["Prompt"].to_numpy()
        else:
            rng = np.random.default_rng(7)
            p = rng.uniform(4.5, 8.5, size=200)
            y = np.clip(np.round((p + rng.normal(0.0, 0.6, size=200)) * 2.0) / 2.0, 3.0, 9.0)
            t = rng.choice([1, 2], size=200)
            groups = np.arange(200) // 2

        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        cal_idx, hold_idx = next(gss.split(p, y, groups=groups))
        ctable = build_conformal_table(p[cal_idx], y[cal_idx], t[cal_idx], out_path=None)

        hits = []
        for i in hold_idx:
            pb = round(float(np.clip(p[i], 0.0, 9.0)) * 2.0) / 2.0
            ci = compute_conformal_interval(int(t[i]), pb, raw_predicted_band=float(p[i]), conformal_table=ctable)
            lo, hi = ci["likely_range"]
            hits.append(lo <= y[i] <= hi)
        coverage = float(np.mean(hits))
        self.assertGreaterEqual(coverage, 0.75)

    def test_facts_contradiction_filter(self) -> None:
        prompt = "Governments should invest more in public transport."
        essay = (
            "Public transport reduces traffic congestion in major cities. "
            "Furthermore, buses and trains lower carbon emissions for daily commuters. "
            "For example, electric rail networks move thousands of passengers rapidly."
        )
        checks = check_essay(essay, prompt, 2, 6.5, checker=self.checker)
        facts = build_essay_facts(essay, prompt, 2, 6.5, checks)
        self.assertIn("furthermore", facts["discourse_markers_present"])

        fallback = "Vary transitions across paragraphs."
        cleaned, dropped = filter_contradicting_fix(
            "Consider adding 'Furthermore' to connect your ideas better.",
            "coherence_and_cohesion",
            facts,
            fallback,
        )
        self.assertTrue(dropped)
        self.assertEqual(cleaned, fallback)

        valid_fix, dropped_ok = filter_contradicting_fix(
            "Add specific city case studies to support paragraph 2.",
            "task_criterion",
            facts,
            fallback,
        )
        self.assertFalse(dropped_ok)
        self.assertIn("case studies", valid_fix)

        self.assertFalse(is_concrete_next_step("Read more IELTS model essays to improve.", facts["sentences"], facts))
        # Phase 8.3 rejects bare word-count-only or sentence-length-only next steps
        self.assertFalse(
            is_concrete_next_step(
                f"Expand your response from {facts['word_count']} words toward 250 words.",
                facts["sentences"],
                facts,
            )
        )
        self.assertTrue(
            is_concrete_next_step(
                f'Support your view with specific examples in "{facts["sentences"][0]}".',
                facts["sentences"],
                facts,
            )
        )

    def test_ui_bucket_stats_match_conformal_json(self) -> None:
        import json as _json
        import app as app_mod

        conf_path = ROOT / "conformal_calibration.json"
        self.assertTrue(conf_path.exists())
        cal = _json.loads(conf_path.read_text(encoding="utf-8"))
        # Confirm post-7.3 target coverage (~80%, not pre-7.3 ~88.8%) and median_width field
        self.assertLessEqual(float(cal["verified_5fold_coverage"]), 0.85)
        res = check_essay(
            essay="Public transit lowers urban emissions and moves commuters fast. " * 10,
            prompt="Discuss the benefits of public transport.",
            task=2,
            predicted_band=6.5,
            checker=self.checker,
        )
        bk = res["bucket"]
        expected = cal["buckets"][bk]
        self.assertEqual(res["bucket_accuracy"]["n"], expected["n"])
        self.assertEqual(res["bucket_accuracy"]["empirical_coverage"], expected["empirical_coverage"])
        self.assertEqual(res["bucket_accuracy"]["mean_width"], expected["mean_width"])

        rendered = app_mod.format_bucket_stats_caption(bk, res["bucket_accuracy"], res["interval_width"])
        self.assertIn(f"n={expected['n']}", rendered)
        self.assertIn(f"{expected['empirical_coverage']*100:.1f}%", rendered)
        self.assertIn(f"{expected['mean_width']:.2f}", rendered)


if __name__ == "__main__":
    unittest.main()
