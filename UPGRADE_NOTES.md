# Upgrade Notes: IELTS Writing Scorer v1 → v2

> **Disclaimer:** Predicted criterion bands (when Ollama is enabled) are **estimates** calibrated to the local ML model's overall band; **this is not an official IELTS score**.

---

## 1. What Changed in v2 (`v2_tfidf_uk_spell_mpnet_ridge_iso`)

1. **Nested-CV Tuned Blend Weight (`w = 0.6`):**
   - Replaced the hardcoded `0.5 / 0.5` blend with nested 3-fold `GroupKFold` tuning over `w ∈ {0.1, 0.2, ..., 0.9}` (`w * TF-IDF_v2 + (1 - w) * MPNet`), storing both `blend_weight_w` (`0.6`) and the full CV MAE curve in the model artifact provenance.
2. **British-English Whitelisted Spelling + Grammar Heuristic (`1.4`):**
   - Added `UK_IELTS_WHITELIST` and systematic UK→US stem rules (`-ise/-ize`, `-our/-or`, `-re/-er`, `-lling/-ling`, `-mme/-m`) to `pyspellchecker`, plus a zero-Java `grammar_heuristic_rate` (duplicate tokens, missing post-punctuation spaces, lowercase sentence starts).
   - Validated on 20 high-band (`>= 7.5`) training essays: mean flagged rate dropped from **`0.897%`** to **`0.523%`** (median **`0.000%`**).
   - *Why `language-tool-python` was not adopted:* Java (JRE) is not installed in the target environment and LanguageTool downloads ~200+ MB of JVM runtime assets, violating the lightweight-dependency rule.
3. **Out-of-Fold Isotonic Calibration (`2.2`):**
   - Fitted `IsotonicRegression(y_min=0.0, y_max=9.0, out_of_bounds="clip")` on out-of-fold predictions of the training pool (`n = 1,066`), reducing weighted Expected Calibration Error (ECE) from **`0.3414` → `0.2731`** (mid band `0.0670 → 0.0290`, high band `1.1388 → 0.9339`, low band `1.1857 → 1.0931`) and lifting QWK substantially.
4. **Error Analysis (`oof_predictions.csv`, `error_analysis.py`):**
   - Audited the 50 worst OOF predictions on the training pool (`n = 1,066`): 29 under-predicted high-band essays (`28` with `Overall >= 8.0`), 21 over-predicted low-band essays (`17` with `Overall <= 5.0`), and 10 with spelling rate `> 3%`.
5. **Backend & Operational Hardening (`Phase 3`):**
   - **SHA-256 Caching:** Extended from feedback-only to both chunked MPNet embeddings (`embedding_cache`) and `POST /score` results (`O(DB read)` on repeated requests).
   - **Ollama Circuit Breaker:** Trips to `OPEN` (template mode) after 3 consecutive failures/timeouts for 60s with exponential backoff (`60s → 120s → 240s → 300s`) and transition logging.
   - **Async Feedback Jobs:** `POST /feedback` returns `job_id` (`status: "pending"`) when Ollama is active or `async_mode=true` with `GET /feedback/{job_id}` polling, preserving synchronous template fallback when Ollama is unavailable.
   - **SQLite Security & Retention:** Enabled `WAL` mode, automatic 30-day retention cleanup, Fernet ciphertext + SHA-256 hashes (zero plaintext essays stored in `ielts_history.db`), and optional `X-API-Key` header verification (`API_AUTH_KEY`).
   - **Packaging & CI:** Trimmed `requirements.txt` to 21 pinned direct dependencies, added `.github/workflows/ci.yml` (`pytest tests/ -v`), and added a multi-stage `Dockerfile` (`encoder` + `api`).

---

## 2. Measured Deltas: v1 vs v2

### Repeated `GroupKFold` CV (`3 seeds × 5 folds`, `n = 1,066`, grouped by `Prompt`)
| Model | MAE (mean ± std) | Within-0.5 (mean ± std) | QWK (mean ± std) | Low `<=5` MAE | Mid `5.5–7.5` MAE | High `>=8` MAE |
|---|---:|---:|---:|---:|---:|---:|
| **v1 (`50/50` blend)** | `0.6637 ± 0.0028` | `63.26 ± 0.16%` | `0.4766 ± 0.0011` | `1.2297` | `0.4904` | `1.1444` |
| **v2 (`w=0.6` + UK spell + Isotonic)** | **`0.6451 ± 0.0072`** | **`63.76 ± 0.84%`** | **`0.5373 ± 0.0076`** | **`1.1231`** | `0.5215` | **`0.9352`** |
| **Delta (v2 − v1)** | **`-0.0186`** | **`+0.50%`** | **`+0.0607`** | **`-0.1066`** | `+0.0311` | **`-0.2092`** |

### Single-Pass Held-Out Test Set (`test_ids.csv`, `n = 199` unseen prompts)
| Model | MAE | Within-0.5 | QWK | Low `<=5` MAE | Mid `5.5–7.5` MAE | High `>=8` MAE | Task 1 MAE | Task 2 MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mean-only baseline (`6.5366`)** | `0.8719` | `49.25%` | `0.0000` | — | — | — | — | — |
| **v1 (`metrics.json`)** | `0.6960` | `61.31%` | `0.4325` | `1.3750` | **`0.4966`** | `1.2286` | `0.6923` | `0.6991` |
| **v2 (`metrics_v2.json`)** | **`0.6457`** | **`64.32%`** | **`0.5566`** | **`1.2188`** | `0.5101` | **`0.9571`** | **`0.6593`** | **`0.6343`** |
| **Delta (v2 − v1)** | **`-0.0503`** | **`+3.01%`** | **`+0.1241`** | **`-0.1562`** | `+0.0135` | **`-0.2715`** | **`-0.0330`** | **`-0.0648`** |

---

## 3. Tried and Rejected (Repeated 3×5 CV)

- **Two-stage tail model (`1.2`) — REJECTED:**
  - *Hard routing (`tail_two_stage_hard`):* Reduced tail error (`1.0511` low, `0.7304` high), but degraded mid-band MAE severely (`0.4904 → 0.8622`), raising overall MAE to **`0.8624 ± 0.0106`** (`53.38%` within-0.5).
  - *Soft routing (`tail_two_stage_soft`):* Achieved strong QWK (`0.5619`) and tail MAE (`0.9670` low, `0.8015` high), but mid-band MAE worsened (`0.4904 → 0.6234`), giving overall MAE **`0.6854 ± 0.0073`** (`61.10%` within-0.5), worse than single MPNet (`~0.72`)? No, worse than our v1 blend (`0.6637`) and mid-band degraded even when blended 50/50 with TF-IDF (`0.6626` overall, `0.5501` mid).
- **LightGBM feature branch (`1.3`) — NOT DEFAULT (`"ridge"` kept default, `"lgbm"` available as config choice):**
  - Standalone feature branch (`18 + UK_spell + grammar + 8 interactions`): LightGBM got `MAE = 0.6987 ± 0.0101` (`62.13%` within-0.5) vs RidgeCV `MAE = 0.6975 ± 0.0035` (`61.48%` within-0.5).
  - Blended (`0.35 TF-IDF + 0.15 LightGBM + 0.50 MPNet`): `MAE = 0.6610 ± 0.0040` (`63.29%` within-0.5) vs Ridge-only blend `0.6595 ± 0.0041` (`63.35%` within-0.5). Kept `"ridge"` as default while retaining `branch_config="lgbm"` support in `model.py`.

---

## 4. Known Remaining Weaknesses

1. **No ground-truth criterion labels:** `data.csv` only contains `Overall` bands (and 62 examiner comments), so Task Achievement/Response, Coherence & Cohesion, Lexical Resource, and Grammatical Range & Accuracy scores remain LLM estimates calibrated to the local overall band (and hidden in template fallback mode).
2. **Residual extreme-band error (`<= 5.0` and `>= 8.0`):** Despite improving substantially with isotonic calibration (`low MAE 1.375 → 1.219`, `high MAE 1.229 → 0.957` on test), sparse tail sample sizes (`n = 16` low, `n = 35` high in test) keep tail errors higher than mid-band (`0.510`).
3. **Dataset paragraph formatting & local LLM dependency:** `data.csv` has `\n` paragraph breaks stripped in the essay strings (`paragraph_count` has zero variance in CSV), and full criterion feedback requires local Ollama (`qwen2.5:7b`) running on `localhost:11434`.
