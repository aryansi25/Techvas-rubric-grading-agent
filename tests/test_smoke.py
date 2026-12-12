"""End-to-end smoke tests for scoring, checks, feedback alignment/quotes, and FastAPI endpoints."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

import db
from backend import app
from checks import check_essay, load_offtopic_checker
from feedback import align_criterion_bands, build_template_feedback, verify_quote_in_essay
from model import MODEL_PATH, load as load_model, score as score_essay


class TestIeltsApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not MODEL_PATH.exists():
            raise RuntimeError("model_artifact.joblib missing. Run `python model.py data.csv` first.")
        cls.model = load_model(MODEL_PATH)
        cls.checker = load_offtopic_checker()

    def test_score_range_and_half_step(self) -> None:
        prompt = "Some people think governments should invest more in public transport than building new roads."
        essay = (
            "Public transportation is essential in modern cities because it moves large numbers of commuters "
            "efficiently while reducing air pollution and traffic congestion. Although expanding highways can "
            "offer temporary relief in rural areas, urban road widening often encourages additional private car use. "
            "Therefore, prioritizing buses, trains, and metro networks is more sustainable over the long term."
        )
        band = score_essay(self.model, essay, prompt, 2)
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
        for b in aligned:
            self.assertGreaterEqual(b, 0.0)
            self.assertLessEqual(b, 9.0)

    def test_template_feedback_hides_criterion_bands(self) -> None:
        essay = "Public transit lowers emissions and helps commuters save money every single day. " * 8
        prompt = "Discuss the benefits of public transport."
        checks = check_essay(essay, prompt, 2, 6.0, checker=self.checker)
        fb = build_template_feedback(essay, prompt, 2, 6.0, checks)
        self.assertEqual(fb["source"], "template_fallback")
        self.assertEqual(len(fb["next_steps"]), 3)
        for crit in fb["criteria"].values():
            self.assertIsNone(crit["band"])

    def test_fastapi_endpoints_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_db = db.DB_PATH
            db.DB_PATH = Path(tmpdir) / "test_history.db"
            try:
                with TestClient(app) as client:
                    r_health = client.get("/health")
                    self.assertEqual(r_health.status_code, 200)
                    self.assertTrue(r_health.json()["model_loaded"])

                    r_empty = client.post("/score", json={"task": 2, "prompt": "", "essay": "word " * 40})
                    self.assertEqual(r_empty.status_code, 400)

                    r_short = client.post("/score", json={"task": 2, "prompt": "Topic.", "essay": "Too short."})
                    self.assertEqual(r_short.status_code, 400)

                    payload = {
                        "task": 2,
                        "prompt": "Governments should invest more in public transport than new roads.",
                        "essay": (
                            "In rapidly growing cities, traffic congestion harms productivity and air quality. "
                            "Investing in reliable buses and metro rail moves far more commuters than widening roads. "
                            "Furthermore, cleaner public transit lowers emissions and makes travel affordable for all citizens. "
                            "In conclusion, funding public transportation provides greater long-term benefits than building highways."
                        ),
                    }
                    r_score = client.post("/score", json=payload)
                    self.assertEqual(r_score.status_code, 200)
                    r_fb1 = client.post("/feedback", json=payload)
                    self.assertEqual(r_fb1.status_code, 200)
                    self.assertFalse(r_fb1.json()["cached"])

                    r_fb2 = client.post("/feedback", json=payload)
                    self.assertEqual(r_fb2.status_code, 200)
                    self.assertTrue(r_fb2.json()["cached"])

                    r_hist = client.get("/history")
                    self.assertEqual(r_hist.status_code, 200)
                    self.assertEqual(r_hist.json()["count"], 1)
            finally:
                db.DB_PATH = orig_db


if __name__ == "__main__":
    unittest.main()
