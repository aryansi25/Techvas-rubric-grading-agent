# IELTS Writing Grader & Feedback — 7-Slide Presentation Outline

> **Disclaimer:** Criterion scores returned when Ollama is enabled are **estimates** shifted to match the local ML model's overall band; **this is not an official IELTS score**.

---

## Slide 1 — Problem & Motivation
- **Challenge:** IELTS Writing candidates need fast, actionable band estimates and rubric-aligned feedback, but official grading is costly and slow, and generic LLM prompts suffer from score drift, prompt injection, and unverified quotes.
- **Constraints:** Everything runs **100% locally** (no hosted LLM API calls). The dataset (`data.csv`, 1,265 essays) has **Overall bands only** (no ground-truth criterion scores) and 62 examiner comments.
- **Goal:** Build a leak-free, vector-augmented local band scorer paired with fast validity checks, SQLite history/caching, and strict-JSON Ollama feedback (with deterministic template fallback).

## Slide 2 — Data & Exploratory Analysis (EDA)
- **Dataset split:** 1,265 essays across 397 unique prompts (707 Task 2, 558 Task 1); **15% (199 essays) held out grouped by prompt** (`test_ids.csv`), leaving **1,066 essays (337 prompts)** for 5-fold grouped CV.
- **Key findings (`eda.py` + `figures/`):**
  - **Band clustering:** 74.9% of training essays fall between bands 5.5 and 7.5 (mean 6.54, Task 2 avg 6.70 vs Task 1 avg 6.33).
  - **Length & penalty:** Word count correlates positively with band (`r = 0.293`); under-minimum-word essays (`n = 55` in train) average `5.62` vs `6.59`.
  - **Lexical richness:** Root TTR (`r = 0.298`) and long-word ratio (`r = 0.299`) rise steadily with band; `under_min_words` correlates negatively (`r = -0.204`).

## Slide 3 — Modeling Approach & Vector Architecture
- **Leak-free protocol:** All feature selection and model choices use deterministic **5-fold `GroupKFold` grouped by `Prompt`** on the 1,066 training essays; kept changes only if MAE improved by `>= 0.02` without lowering `% within 0.5`.
- **Frozen Model (`tfidf_spell_mpnet_ridge_blend_v1`):**
  - **Branch 1 (Lexical/Structural):** TF-IDF word (1–2) + char_wb (3–5) n-grams + 18 engineered text features + `pyspellchecker` spelling-error rate + `Ridge(alpha=10.0)`.
  - **Branch 2 (Semantic Vector):** Long essays split into overlapping 180-word chunks, encoded with `all-mpnet-base-v2`, mean-pooled & L2-normalized, then scored with `RidgeCV`.
  - **Final prediction:** 50/50 blend of Branch 1 and Branch 2, clamped to `[0, 9]` and rounded to 0.5 bands.

## Slide 4 — Ablation & Accuracy Experiments (5-Fold Grouped CV)
- **Baseline** (TF-IDF + 18 features + Ridge): `MAE = 0.7270` | `Within-0.5 = 59.57%` | `QWK = 0.3886`
- **+ Mean Stretch (1.0–1.4):** `MAE = 0.7303` | `Within-0.5 = 59.47%` (rejected)
- **+ Spelling-error rate (`pyspellchecker`):** `MAE = 0.6979` | `Within-0.5 = 61.63%` | `QWK = 0.4502` (**kept**)
- **+ Chunked `all-mpnet-base-v2` + RidgeCV (50/50 blend):** `MAE = 0.6604` | `Within-0.5 = 63.41%` | `QWK = 0.4768` (**kept**)
- **+ Rare-band sample weights (2.5x on `<=5.0` & `>=8.0`):** Improved tail MAE (`1.221 -> 1.180` low, `1.156 -> 1.013` high), overall `MAE = 0.6609` (not kept under `>= 0.02` rule).

## Slide 5 — Final Held-Out Test Results (`n = 199` Unseen Prompts)
- **Frozen Model vs Mean-Only Baseline (`metrics.json`):**
  - **Frozen model:** `MAE = 0.6960` | `Within-0.5 = 61.31%` | `QWK = 0.4325`
  - **Mean-only baseline (6.537):** `MAE = 0.8719` | `Within-0.5 = 49.25%` | `QWK = 0.0000`
- **By Task:** Task 1 (`n = 91`): `MAE = 0.6923`, `62.64%` within 0.5; Task 2 (`n = 108`): `MAE = 0.6991`, `60.19%` within 0.5.
- **By Band Group:** Mid (`5.5–7.5`, `n = 148`): `MAE = 0.4966` (`74.32%` within 0.5); Low (`<=5.0`, `n = 16`): `MAE = 1.3750`; High (`>=8.0`, `n = 35`): `MAE = 1.2286`.
- **Top Signals (`06_top_features.png`):** `root_ttr` (`+0.334`), `spelling_error_rate` (`-0.271`), `sentence_count` (`-0.154`), `avg_word_len` (`+0.144`).

## Slide 6 — System & Live Demo Walkthrough
- **FastAPI Backend (`backend.py`) + SQLite (`db.py`):**
  - Model & calibrated off-topic TF-IDF checker loaded once at startup (`off-topic threshold = 0.030` flags 100% of 20 wrong-prompt pairs vs 0.47% of matched pairs).
  - `POST /score` returns overall band, flags (`under_min_words`, `possible_off_topic`, `low_punctuation_quality`), and confidence (`Low` when flagged or `<=5` or `>=8`).
  - `POST /feedback` calls local Ollama (`format="json"`, `temperature=0`, prompt-injection delimiters, quote verification against normalized essay, criterion bands shifted to local overall) with 1 retry and template fallback (criterion bands hidden in template mode), cached by hash of `(essay, prompt, task, model_version)`.
- **Streamlit UI (`app.py`):** Immediate band/flags display, progressive feedback cards, empty/`<30`-word validation, and History page (`GET /history`).

## Slide 7 — Limitations & Next Steps
- **Limitations:**
  - Criterion bands are **estimates** (dataset lacks ground-truth TA/CC/LR/GRA labels).
  - Tail-band compression remains (`MAE = 1.375` for `<=5.0`, `1.229` for `>=8.0`) due to sparse extreme bands in training (`n = 16` low, `n = 35` high in test).
  - Cleaned dataset essays had newline breaks normalized (`paragraph_count` constant in CSV), though live UI inputs with newlines are parsed.
  - Local Ollama `qwen2.5:7b` requires Ollama installed and ~4.7 GB model weights (template mode operates instantaneously without it).
- **Next Steps:** Collect criterion-labeled essays, calibrate band-tail ordinal models, and benchmark `qwen2.5:7b` vs `qwen2.5:3b` ensemble scoring on the 100-essay training slice once Ollama is installed.
