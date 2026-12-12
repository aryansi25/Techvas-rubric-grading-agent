# IELTS Writing Grader & Vector Feedback App

A 100% local IELTS Writing Task 1 & Task 2 grading and feedback application built with **TF-IDF + engineered linguistic features + chunked `all-mpnet-base-v2` sentence vectors**, served through **FastAPI + SQLite** and a **Streamlit** UI, with **local Ollama (`qwen2.5:7b`)** structured feedback and deterministic **template fallback**.

> **Important Disclaimer:** Criterion scores (when generated via local Ollama) are **estimates** calibrated to match the local ML model's overall band. **This is not an official IELTS score.**

---

## Key Features

- **Vector + Feature Ensemble Scorer (`model.py`):**
  - **Lexical/Structural Branch:** Word (1–2) & char_wb (3–5) TF-IDF n-grams + 18 linguistic/cohesion features + `pyspellchecker` spelling-error rate + `Ridge(alpha=10.0)`.
  - **Semantic Vector Branch:** Splits essays into overlapping 180-word chunks, embeds with `sentence-transformers/all-mpnet-base-v2`, mean-pools & L2-normalizes per essay, and scores with `RidgeCV`.
  - **50/50 Blend:** Clamped to `[0, 9]` and rounded to `0.5` band steps.
- **Rule & Validity Checks (`checks.py`):**
  - Flags **under-length** essays (`< 150` words for Task 1, `< 250` words for Task 2), **low punctuation quality**, and **off-topic** responses using a TF-IDF cosine similarity threshold (`0.030`, calibrated on 20 mismatched training prompt–essay pairs).
  - Marks confidence as `Low` when any length/off-topic flag triggers or predicted band is `<= 5.0` or `>= 8.0`.
- **Local Feedback Engine (`feedback.py`):**
  - **Ollama JSON Mode (`qwen2.5:7b`):** Treats prompt & essay as untrusted `<PROMPT_DATA>` / `<ESSAY_DATA>`, enforces strict JSON with 4 criteria + 3 next steps, verifies every quote against normalized essay text, and shifts criterion bands so their mean matches the local overall band.
  - **Template Fallback Mode:** Works with zero external/LLM dependencies by generating criterion diagnostics and verified essay quotes from the extracted features (criterion bands are hidden in template mode).
- **FastAPI Backend & SQLite Caching (`backend.py`, `db.py`):**
  - Loads the ML model and off-topic checker once at startup.
  - Endpoints: `GET /health`, `POST /score`, `POST /feedback`, `GET /history`.
  - Caches feedback in SQLite (`ielts_history.db`) by SHA-256 hash of `(essay, prompt, task, model_version)`.
- **Streamlit Frontend (`app.py`):**
  - Immediate overall band, confidence, and validity flags followed by criterion feedback.
  - Clear validation errors for empty inputs or essays under 30 words.
  - History tab reading past graded submissions. Works with FastAPI or seamlessly in direct local mode.

---

## Verified Results (From Scripts Run in This Repo)

All model decisions used deterministic **5-fold `GroupKFold` grouped by `Prompt`** on the 85% training pool (`n = 1,066` essays, `337` unique prompts). The 15% holdout (`test_ids.csv`, `n = 199` essays) was scored **once** after freezing the model.

### 1. Grouped 5-Fold CV Ablation (`experiments.csv`)
| Experiment | MAE | Within 0.5 Band | QWK | Kept? |
|---|---:|---:|---:|---|
| Baseline (TF-IDF + 18 features + Ridge) | 0.7270 | 59.57% | 0.3886 | Baseline |
| + Mean Stretch (1.0–1.4, nested CV) | 0.7303 | 59.47% | 0.3945 | No |
| + Spelling-error rate (`pyspellchecker`) | 0.6979 | 61.63% | 0.4502 | **Yes** |
| Chunked `all-mpnet-base-v2` + RidgeCV alone | 0.7228 | 57.69% | 0.4398 | No |
| **50/50 Blend: (TF-IDF + Spell) + (MPNet + RidgeCV)** | **0.6604** | **63.41%** | **0.4768** | **Yes (Frozen)** |
| + Rare-band sample weights (2.5x on `<=5`, `>=8`) | 0.6609 | 63.23% | 0.5204 | No |

### 2. Final Held-Out Test Set (`metrics.json`, `n = 199`)
- **Frozen Model (`tfidf_spell_mpnet_ridge_blend_v1`):** `MAE = 0.6960` | `Within-0.5 = 61.31%` | `QWK = 0.4325`
- **Mean-Only Baseline (6.537):** `MAE = 0.8719` | `Within-0.5 = 49.25%` | `QWK = 0.0000`
- **By Task:** Task 1 (`n = 91`): `MAE = 0.6923`, `62.64%` within 0.5 | Task 2 (`n = 108`): `MAE = 0.6991`, `60.19%` within 0.5
- **By Band Group:**
  - Low (`<= 5.0`, `n = 16`): `MAE = 1.3750` (`12.50%` within 0.5)
  - Mid (`5.5–7.5`, `n = 148`): `MAE = 0.4966` (`74.32%` within 0.5)
  - High (`>= 8.0`, `n = 35`): `MAE = 1.2286` (`28.57%` within 0.5)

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
python -m unittest discover -s tests -v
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
