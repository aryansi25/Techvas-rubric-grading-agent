# IELTS Writing Grader & Vector Feedback App (v2)

A 100% local IELTS Writing Task 1 & Task 2 grading and feedback application built with **TF-IDF + UK-whitelisted linguistic features + chunked `all-mpnet-base-v2` sentence vectors + out-of-fold Isotonic calibration**, served through a **hardened FastAPI + encrypted WAL SQLite** backend and a **Streamlit** UI, with **local Ollama (`qwen2.5:7b`)** structured feedback (circuit-breaker protected) and deterministic **template fallback**.

> **Requirements:** **Python `>= 3.11`** (tested on Python 3.12).
>
> **Important Disclaimer:** Criterion scores (when generated via local Ollama) are **estimates** calibrated to match the local ML model's overall band. **This is not an official IELTS score.**

---

## Key Features (v2)

- **Vector + Feature Ensemble Scorer (`model.py`):**
  - **Lexical/Structural Branch (`branch_config="ridge" | "lgbm"`):** Word (1–2) & char_wb (3–5) TF-IDF n-grams + 18 linguistic/cohesion features + British-English whitelisted `pyspellchecker` spelling-error rate + lightweight grammar heuristic + `Ridge(alpha=10.0)` (or optional LightGBM interaction blend).
  - **Semantic Vector Branch:** Splits essays into overlapping 180-word chunks, embeds with `sentence-transformers/all-mpnet-base-v2`, mean-pools & L2-normalizes per essay, and scores with `RidgeCV`.
  - **Nested-CV Tuned Blend + Isotonic Calibration:** `0.6 * TF-IDF + 0.4 * MPNet` passed through an OOF-fitted `IsotonicRegression` calibrator, clamped to `[0, 9]` and rounded to `0.5` band steps, with full artifact provenance.
- **Rule & Validity Checks (`checks.py`):**
  - Flags **under-length** essays (`< 150` words for Task 1, `< 250` words for Task 2), **low punctuation quality**, and **off-topic** responses using a TF-IDF cosine similarity threshold (`0.030`, calibrated on 20 mismatched training prompt–essay pairs).
  - Marks confidence as `Low` when any length/off-topic flag triggers or predicted band is `<= 5.0` or `>= 8.0`.
- **Hardened Feedback & Circuit Breaker (`feedback.py`):**
  - **Ollama JSON Mode (`qwen2.5:7b`):** Treats prompt & essay as untrusted `<PROMPT_DATA>` / `<ESSAY_DATA>`, enforces strict JSON with 4 criteria + 3 next steps, verifies every quote against normalized essay text, and shifts criterion bands so their mean matches the local overall band.
  - **Circuit Breaker:** Opens for 60s (exponential backoff up to 300s) after 3 consecutive Ollama failures/timeouts, logging state transitions and routing directly to **template fallback mode** (criterion bands hidden in template mode).
- **Hardened FastAPI Backend & Encrypted SQLite (`backend.py`, `db.py`):**
  - **WAL SQLite + Zero Plaintext Essays:** Stores SHA-256 hashes + Fernet-encrypted prompt/essay ciphertext (`DB_ENCRYPTION_KEY` or auto-generated `.db_fernet.key`), with 30-day automatic retention cleanup.
  - **Full Caching:** Caches chunked MPNet embeddings (`embedding_cache`), `POST /score` results (`O(DB read)` on repeats), and feedback by `(essay, prompt, task, model_version)`.
  - **Async Jobs & Auth:** `POST /feedback` returns a `job_id` for `GET /feedback/{job_id}` polling when Ollama runs (or `async_mode=true`), while falling back synchronously when Ollama is unavailable. Optional `X-API-Key` enforcement via `API_AUTH_KEY`.
- **CI & Docker:** `.github/workflows/ci.yml` runs `pytest tests/ -v` on push; multi-stage `Dockerfile` builds `encoder` + `api` stages.

---

## Verified Results (From Scripts Run in This Repo)

All model decisions used deterministic **5-fold `GroupKFold` grouped by `Prompt`** on the 85% training pool (`n = 1,066` essays, `337` unique prompts). The 15% holdout (`test_ids.csv`, `n = 199` essays) was scored **once** after freezing the model.

### 1. Repeated `GroupKFold` CV (`3 seeds × 5 folds`, `n = 1,066`) — [`experiments.csv`](experiments.csv)
| Experiment | MAE (mean ± std) | Within-0.5 (mean ± std) | QWK (mean ± std) | Kept? |
|---|---:|---:|---:|---|
| v1 Baseline Blend (`50/50` TF-IDF+v1_spell + MPNet) | `0.6637 ± 0.0028` | `63.26 ± 0.16%` | `0.4766 ± 0.0011` | Baseline |
| v2 UK-Whitelisted Spell + Grammar (`50/50`) | `0.6595 ± 0.0041` | `63.35 ± 0.58%` | `0.4858 ± 0.0015` | **Yes** |
| LightGBM Feature Blend (`0.35 TF-IDF + 0.15 LGBM + 0.50 MPNet`) | `0.6610 ± 0.0040` | `63.29 ± 0.44%` | `0.4790 ± 0.0051` | No (`ridge` default) |
| Two-stage Tail Model (soft region routing) | `0.6854 ± 0.0073` | `61.10 ± 0.85%` | `0.5619 ± 0.0067` | No (mid-band degraded) |
| Nested-CV Tuned Blend (`w = 0.6`) | `0.6598 ± 0.0071` | `63.23 ± 0.75%` | `0.4844 ± 0.0035` | **Yes** |
| **v2 Final (`w = 0.6` + OOF Isotonic Calibration)** | **`0.6451 ± 0.0072`** | **`63.76 ± 0.84%`** | **`0.5373 ± 0.0076`** | **Yes (Frozen v2)** |

### 2. Final Held-Out Test Set (`test_ids.csv`, `n = 199`) — [`metrics_v2.json`](metrics_v2.json) vs [`metrics.json`](metrics.json)
- **Mean-Only Baseline (`6.5366`):** `MAE = 0.8719` | `Within-0.5 = 49.25%` | `QWK = 0.0000`
- **v1 Frozen Model:** `MAE = 0.6960` | `Within-0.5 = 61.31%` | `QWK = 0.4325`
- **v2 Frozen Model (`v2_tfidf_uk_spell_mpnet_ridge_iso`):** **`MAE = 0.6457`** | **`Within-0.5 = 64.32%`** | **`QWK = 0.5566`**
- **v2 By Task:** Task 1 (`n = 91`): `MAE = 0.6593`, `65.93%` within 0.5 | Task 2 (`n = 108`): `MAE = 0.6343`, `62.96%` within 0.5
- **v2 By Band Group:**
  - Low (`<= 5.0`, `n = 16`): `MAE = 1.2188` (`25.00%` within 0.5; vs v1 `1.3750`)
  - Mid (`5.5–7.5`, `n = 148`): `MAE = 0.5101` (`73.65%` within 0.5; vs v1 `0.4966`)
  - High (`>= 8.0`, `n = 35`): `MAE = 0.9571` (`42.86%` within 0.5; vs v1 `1.2286`)

See [UPGRADE_NOTES.md](UPGRADE_NOTES.md) for full v1→v2 deltas, rejected experiments, and error analysis.

### 3. EDA Highlights (`eda.py`, `figures/`)
- `01_band_distribution_by_task.png`: 74.9% of training essays lie between bands 5.5 and 7.5 (Task 2 mean `6.70` vs Task 1 mean `6.33`).
- `02_length_vs_band.png`: Word count correlates positively (`r = 0.293`); median length rises from `217` words (`<=5.0`) to `294` words (`>=7.5`).
- `03_under_length_effect.png`: Essays under minimum word count (`n = 55`) average `5.62` vs `6.59` for full-length essays.
- `04_vocab_diversity_vs_band.png`: Length-adjusted Root TTR (`r = 0.298`) and long-word ratio (`r = 0.299`) trend upward with band.
- `05_correlation_heatmap.png`: `long_word_ratio` (`r = 0.299`) is the strongest positive engineered correlate; `under_min_words` (`r = -0.204`) is the strongest negative correlate.
- `06_top_features.png`: Standardized coefficients show `root_ttr` (`+0.334`) and `spelling_error_rate` (`-0.271`) carry the largest engineered weights.

---

## Setup & Training on Any Device

### 1. Clone and create virtual environment
```bash
git clone https://github.com/aryansi25/Techvas-rubric-grading-agent.git
cd Techvas-rubric-grading-agent

# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 2. Install pinned dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure `.env`
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Default `.env` values:
```ini
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_TIMEOUT=120
OLLAMA_KEEP_ALIVE=30m
API_BASE_URL=http://127.0.0.1:8000
```

### 4. (Optional) Enable Local Ollama Criterion Feedback
If Ollama is not installed or running, the app automatically uses **template fallback mode** (fast, deterministic, criterion bands hidden).
To enable local LLM criterion estimates with `qwen2.5:7b`:
1. Install Ollama from https://ollama.com (or `winget install Ollama.Ollama` on Windows).
2. Pull the model and ensure the Ollama server is running:
   ```bash
   ollama pull qwen2.5:7b
   ollama serve
   ```

### 5. Train the Model & Calibrate Off-Topic Checker
On a fresh machine, run these commands to build `model_artifact.joblib` and `offtopic_checker.joblib` (first run downloads `sentence-transformers/all-mpnet-base-v2` from HuggingFace):
```bash
python model.py data.csv
python checks.py calibrate data.csv
```
Optional scripts to reproduce EDA, CV ablation, and final test evaluation:
```bash
python eda.py data.csv
python experiments.py data.csv
python evaluate.py data.csv
```

### 6. Run the Application
Open two terminals (with `venv` activated):

**Terminal 1 — FastAPI Backend:**
```bash
uvicorn backend:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Streamlit Frontend:**
```bash
streamlit run app.py
```
*(You can also run `streamlit run app.py` standalone; if FastAPI is not running on port 8000, the UI falls back cleanly to direct local model + SQLite mode.)*

### 7. Run Automated Tests
```bash
python -m pytest tests/ -v
```

### 8. Run with Docker
```bash
docker build -t ielts-grader-api .
docker run -p 8000:8000 ielts-grader-api
```

---

## Project Structure
```text
├── app.py                     # Streamlit frontend (Score & Feedback + History)
├── backend.py                 # FastAPI service (/health, /score, /feedback, /history)
├── model.py                   # Frozen blend trainer, loader (load), and scorer (score)
├── checks.py                  # Length, punctuation, off-topic TF-IDF calibration & confidence
├── feedback.py                # Local Ollama JSON feedback + quote verification + template fallback
├── db.py                      # SQLite storage & hash-based feedback cache
├── eda.py                     # Exploratory data analysis & chart generation
├── experiments.py             # Grouped 5-fold CV ablation experiments
├── evaluate.py                # Single-pass evaluation on held-out test_ids.csv
├── tests/test_smoke.py        # End-to-end automated verification tests
├── data.csv                   # 1,265 IELTS Writing essays dataset
├── test_ids.csv               # Frozen 15% prompt-grouped held-out test Essay_IDs
├── experiments.csv            # Logged CV ablation metrics
├── ablation_table.csv         # Combined CV ablation + test results table
├── metrics.json               # Final evaluation metrics JSON
├── checks_calibration.json    # Off-topic similarity calibration report
├── figures/                   # EDA charts + top features plot + eda_summary.json
├── SLIDES_OUTLINE.md          # 7-slide hackathon presentation outline
├── requirements.txt           # Pinned Python dependencies
└── .env.example               # Environment configuration template
```
