# Upgrade Notes: IELTS Writing Scorer v2 → v3 (`v3_lm_3enc_stack_iso`)

> **Disclaimer:** Predicted criterion bands (when Ollama is enabled) remain **estimates** aligned to the local ML model's overall band; **this is not an official IELTS score**.

---

## 1. Evaluation Protocol (Phase 0)

- **Merged 1,265-Row Repeated CV:** Because `test_ids.csv` (`n = 199`) was used in prior model selection, all `1,265` rows (`397` unique prompts) were merged and evaluated via **3-seed × 5-fold `GroupKFold` grouped by `Prompt`** (`seeds = [42, 101, 2026]`) as the sole selection mechanism. `test_ids.csv` is reported strictly as one extra fold, never as a selector.
- **Paired Cluster Bootstrap 95% CIs:** Every candidate is compared against active `v2` (`0.6 TF-IDF + 0.4 MPNet + OOF Isotonic`) using 2,000 prompt-clustered paired bootstrap resamples. Candidates are only adopted if the 95% CI for MAE improvement excludes `0` and mid-band (`5.5–7.5`) MAE does not degrade by more than `0.02`.
- **Fixed v1/v2 Spelling Ablation Bug:** `compute_spelling_rates_v1_batch` (no UK whitelist or suffix rules) was separated from `compute_spelling_rates_batch` (UK whitelist + suffix rules).
  - **UK spelling whitelist vs real v1 spelling (50/50):** `dMAE = +0.0066` (`[+0.0025, +0.0108]`, **excludes 0**), `dQWK = +0.0096` (`[+0.0044, +0.0145]`, **excludes 0**) → **KEPT**.
  - **`grammar_heuristic_rate` vs UK-only (50/50):** `dMAE = -0.0005` (`[-0.0022, +0.0009]`, crosses 0) and vs no-grammar Isotonic `dMAE = +0.0030` (`[-0.0007, +0.0067]`, crosses 0) → **DROPPED** from active `v3` features.

---

## 2. Repeated 3×5 `GroupKFold` CV Results (`n = 1,265`)

| Phase / Candidate | MAE | Within ±0.5 | QWK | T1 MAE / QWK | T2 MAE / QWK | Low `<=5` MAE | Mid `5.5–7.5` MAE | High `>=8` MAE | ΔMAE vs v2 (95% CI) | Kept? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **v2 Active Baseline (`0.6 TFIDF + 0.4 MPNet + Iso`)** | `0.6412` | `64.69%` | `0.5641` | `0.661 / 0.398` | `0.626 / 0.607` | `1.110` | `0.528` | `0.889` | `0.0000` (ref) | Ref |
| **P0:** v1 spell (no UK whitelist, 50/50) | `0.6671` | `63.08%` | `0.4856` | `0.666 / 0.367` | `0.668 / 0.511` | `1.222` | `0.498` | `1.133` | `-0.0258 [-0.0403, -0.0125]` | No |
| **P0:** v2 without `grammar_heuristic_rate` | `0.6443` | `64.30%` | `0.5619` | `0.666 / 0.390` | `0.627 / 0.607` | `1.119` | `0.532` | `0.882` | `-0.0030 [-0.0067, +0.0007]` | Base |
| **P1a:** Sqrt inv-freq weights + Isotonic | `0.6464` | `63.90%` | `0.5601` | — | — | `1.139` | `0.530` | `0.893` | `-0.0051 [-0.0119, +0.0022]` | **Failed** |
| **P1a:** Sqrt inv-freq + HGB + Isotonic | `0.6449` | `64.14%` | `0.5604` | — | — | `1.143` | `0.526` | `0.904` | `-0.0037 [-0.0110, +0.0037]` | **Failed** |
| **P1b:** Ordinal cumulative-logit (12 bin) | `0.6531` | `64.48%` | `0.5270` | — | — | `1.176` | `0.512` | `1.000` | `-0.0119 [-0.0279, +0.0041]` | **Failed** |
| **P1b:** 13-class multinomial LogisticReg | `0.6572` | `63.45%` | `0.5128` | — | — | `1.206` | `0.514` | `1.001` | `-0.0159 [-0.0327, +0.0009]` | **Failed** |
| **P1b:** 50/50 blend + cum-logit + Isotonic | `0.6399` | `64.69%` | `0.5647` | — | — | `1.113` | `0.533` | `0.855` | `+0.0013 [-0.0080, +0.0114]` | **Failed** (CI crosses 0) |
| **P1c:** Per-task Isotonic (T1/T2 separate) | `0.6562` | `63.37%` | `0.5513` | — | — | `1.159` | `0.544` | `0.878` | `-0.0150 [-0.0226, -0.0078]` | **Failed** |
| **P1d:** RidgeCV 2-br stacker + Isotonic | `0.6481` | `63.71%` | `0.5577` | — | — | `1.147` | `0.533` | `0.887` | `-0.0069 [-0.0131, -0.0008]` | **Failed** |
| **P1d:** RidgeCV 3-br (+HGB) stacker + Iso | `0.6439` | `64.87%` | `0.5683` | — | — | `1.119` | `0.534` | `0.868` | `-0.0026 [-0.0121, +0.0071]` | **Failed** |
| **P2.1:** + `wordfreq`/AWL lexical (8 feats) | `0.6394` | `64.66%` | `0.5615` | `0.659 / 0.394` | `0.624 / 0.605` | `1.129` | `0.523` | `0.889` | `+0.0018 [-0.0055, +0.0090]` | **Failed** (CI crosses 0) |
| **P2.2:** + `distilgpt2` surprisal (3 feats) | `0.6111` | `65.80%` | `0.6297` | `0.646 / 0.473` | `0.584 / 0.679` | `0.957` | `0.527` | `0.797` | **`+0.0302 [+0.0149, +0.0441]`** | **KEPT** |
| **P2.4:** + Task-specific & coh-by-type (14) | `0.6402` | `64.35%` | `0.5682` | `0.651 / 0.418` | `0.632 / 0.605` | `1.134` | `0.526` | `0.875` | `+0.0011 [-0.0072, +0.0095]` | **Failed** (CI crosses 0) |
| **P2.5:** `BAAI/bge-base-en-v1.5` only + Iso | `0.6814` | `62.69%` | `0.4958` | `0.682 / 0.352` | `0.681 / 0.523` | `1.227` | `0.545` | `0.991` | `-0.0402 [-0.0536, -0.0259]` | Standalone weak |
| **P2.5:** `thenlper/gte-base` only + Iso | `0.6706` | `62.48%` | `0.5092` | `0.680 / 0.349` | `0.663 / 0.541` | `1.206` | `0.540` | `0.959` | `-0.0294 [-0.0423, -0.0152]` | Standalone weak |
| **P2 Final (`v3_lm_3enc_stack_iso`):** LM + 1D 3-enc stack (MPNet, BGE, GTE) + Iso | **`0.6002`** | **`66.51%`** | **`0.6384`** | **`0.640 / 0.490`** | **`0.569 / 0.688`** | **`0.965`** | **`0.521`** | **`0.751`** | **`+0.0410 [+0.0244, +0.0582]`** | **ADOPTED** |
| **P2.6:** + Lexical on top of `lm_3enc_stack` | `0.5920` | `67.56%` | `0.6439` | — | — | — | — | — | `+0.0083 [-0.0026, +0.0192]` vs lm3 | Not adopted (CI crosses 0 vs lm3) |
| **P2.6:** + Task feats on top of `lm_3enc_stack` | `0.5939` | `66.96%` | `0.6477` | — | — | — | — | — | `+0.0063 [-0.0016, +0.0147]` vs lm3 | Not adopted (CI crosses 0 vs lm3) |

- **Extra Reported Fold (`test_ids.csv`, `n = 199`) for `v3_lm_3enc_stack_iso`:**
  `MAE = 0.6131` | `Within-0.5 = 64.32%` | `QWK = 0.6076` | `T1 = 0.6374 / 0.3922` | `T2 = 0.5926 / 0.6686` | `Low = 1.0312` | `Mid = 0.5203` | `High = 0.8143`.
- **v3 vs LM+MPNet Paired CI:** `dMAE = +0.0108` (`95% CI [+0.0011, +0.0206]`, excludes 0).
- **v3 vs v2 QWK Paired CI:** `dQWK = +0.0743` (`95% CI [+0.0556, +0.0924]`, excludes 0).

---

## 3. Ideas That Failed / Were Skipped (Plain Statement)

1. **`grammar_heuristic_rate` (Phase 0.3):** Paired CI included zero (`dMAE = -0.0005 [-0.0022, +0.0009]` in 50/50, `+0.0030 [-0.0007, +0.0067]` in isotonic) -> dropped.
2. **All Phase 1 Tail-Compression Methods:** Sqrt inverse-frequency weights (`dMAE = -0.0051`), cumulative-logit ordinal regression (`-0.0119`), 13-class multinomial (`-0.0159`), per-task isotonic (`-0.0150`, hurt due to halving calibration sample size), and RidgeCV stacking on existing features (`-0.0069` / `-0.0026`) all failed to beat global OOF Isotonic on v2 features with a CI excluding 0.
3. **Phase 2.3 (`language_tool_python`):** Skipped because Java JRE is not installed in the target Windows environment.
4. **Phase 2.1 (`wordfreq`/AWL) & 2.4 (Task-specific heuristics) alone:** Neither group's paired CI excluded zero individually (`[-0.0055, +0.0090]`, `[-0.0072, +0.0095]`) or on top of `lm_3enc_stack` (`[-0.0026, +0.0192]`, `[-0.0016, +0.0147]`), so they were excluded from the ML scorer per Phase 2.6.
5. **Phase 3 (CPU fine-tuning `deberta-v3-small` / `MiniLM`):** Skipped because Phase 2 achieved a major improvement (`-0.0410` MAE, `+0.0743` QWK) rather than plateauing, and on CPU-only hardware even a single forward pass of `distilgpt2` across `1,265` essays took ~4 minutes—5-fold full backpropagation fine-tuning at `max_len=512` would take hours.

---

## 4. Phase 4 & Phase 5 Summary

- **Phase 4 — Stratified Split-Conformal Intervals (`conformal_calibration.json`, `checks.py`, `backend.py`, `app.py`):**
  - Target coverage `80%`, stratified across 6 `(task, predicted-band bucket)` cells (`n = 30..454`).
  - **Verified 5-fold GroupKFold empirical coverage:** **`88.77%`** (`n = 1,265`).
  - Replaced `"pred >= 8 => Low"` with confidence derived from conformal interval width, empirical bucket `within_0_5_rate`, and rule flags (`under_min_words`, `off_topic`, `low_punctuation_quality`). API `/score` and Streamlit UI now display `likely_range`, `likely_range_str`, and measured `bucket_accuracy`.
- **Phase 5 — Deterministic `FACTS` & 4-Call LLM Feedback (`feedback.py`, `spot_check_feedback.py`):**
  - Computes `FACTS` before calling Ollama (marker counts + sentence IDs, repeated words, UK-whitelisted spelling flags, sentence stats, prompt coverage, ML drivers).
  - Runs 4 isolated criterion calls using numbered sentences (`S1..Sn`), returning sentence IDs resolved verbatim, largest-remainder exact `0.5` half-band allocation, concrete `next_steps` validation + 1 regeneration retry, and `FACTS`-contradiction filtering.
  - **20-Essay Live Ollama (`qwen2.5:7b`) Spot-Check (`feedback_spot_check.json`):** `20/20` Ollama responses, **`100.0%`** valid half-bands, **`100.0%`** verbatim quotes, **`3 / 80` (`3.75%`)** raw LLM contradictions caught & replaced (`0` post-filter contradictions), **`100.0%`** concrete next steps.

---

## 5. Changelog Across Phases

- **Phase 0 (`2a8868f`):** Merged 1,265-row 3×5 `GroupKFold` CV protocol, prompt-clustered paired bootstrap CIs, real v1/v2 spelling separation.
- **Phase 1 (`c76622b`):** Evaluated sqrt inverse-frequency weights, ordinal/multiclass classifiers, per-task isotonic, and RidgeCV meta-stackers in `phase1_experiments.py`.
- **Phase 2 (`27df37f`):** Implemented `phase2_features.py` & `phase2_experiments.py`, dropped `grammar_heuristic_rate`, added `distilgpt2` surprisal + 1D `RidgeCV` stack of `MPNet + BGE-base + GTE-base` + OOF Isotonic in `model.py` (`v3_lm_3enc_stack_iso`).
- **Phase 3 (Skipped):** Documented time/benefit decision on CPU-only hardware.
- **Phase 4 (`605ebac`):** Implemented stratified split-conformal 80% intervals and bucket-accuracy confidence in `checks.py`, `backend.py`, and `app.py`.
- **Phase 5 (`90b6c30`):** Refactored `feedback.py` for deterministic `FACTS`, 4 criterion calls, sentence-ID quotes, largest-remainder half-bands, contradiction filter, and 20-essay `spot_check_feedback.py` audit.
- **Phase 6:** Added 4 new tests in `tests/test_smoke.py` (`10/10` passing), consolidated `metrics_v3.json`, `UPGRADE_NOTES_V3.md`, and updated the technical dossier.

---

## 6. Phase 7 Verification Audit (Confirmation Seeds `[7, 13, 99]`)

- **7.1 Leakage Audit (`30eb9ef`):** Fixed `model.py:692-704` (`oof_stack` & `oof_cal` outer-fold leakage), noted outer-fold isotonic leakage in `experiments.py:apply_oof_isotonic_fold`, and fixed disjoint conformal evaluation in `checks.py`. On `[42, 101, 2026]`: `v2` moved `0.6412/0.5641` -> `0.6425/0.5611`, `v3` moved `0.6002/0.6384` (and leaky `model.py` `0.6075/0.6292`) -> `0.5942/0.6365`.
- **7.2 Fresh Confirmation (`21ab5fe`, headline estimate):** Original `[42, 101, 2026]` CV is optimistic from selection. On 3 new `StratifiedGroupKFold(5)` seeds `[7, 13, 99]` (`n = 1,265`, strictly nested inner-OOF):
  - **`v3_lm_3enc_stack_iso`:** `MAE = 0.5888 ± 0.0005`, `Within ±0.5 = 67.59% ± 0.48%`, `QWK = 0.6470 ± 0.0010` (`T1 = 0.6275 / 0.5015`, `T2 = 0.5582 / 0.6968`, `Low <=5 = 0.9659`, `Mid = 0.5081`, `High >=8 = 0.7370`).
  - **Paired vs `v2` (`0.6377 / 64.48% / 0.5698`):** `dMAE = +0.0489` (**95% CI `[0.0317, 0.0672]`**), `dQWK = +0.0772` (**95% CI `[0.0593, 0.0946]`**).
- **7.3 Disjoint Conformal Calibration (`f169451`):** Exact half-band conformal score moved disjoint confirmation coverage from `89.59%` (`mean_width = 1.98`, `median = 2.00`) down to **`81.61%`** (`mean_width = 1.528`, `median = 1.50`), and production 5-fold `verified_5fold_coverage = 80.08%` (`mean_width = 1.519`). **Caveat:** conditional coverage by *true* band drops to `33.3%–53.3%` in extreme tails (`<=5.0` and `>=8.5`).
- **7.4 Tail Diagnostics (`aa12931`):** Signed error `pred - true` is `+0.81` to `+1.58` at `<=5.0` and `-0.47` to `-1.34` at `>=8.5`. Binary `>=8` AUC = `0.902` (`P=0.778`, `R=0.524`; Task 1 only `R=0.114`); `<=5` AUC = `0.843` (`P=0.673`, `R=0.281`).
- **7.5 Real v1 vs UK-Whitelist Spelling (`a1e369e`):** Significant in 50/50 baseline (`dMAE = +0.0050 [0.0009, 0.0089]` on `[7,13,99]`; `+0.0066 [0.0025, 0.0108]` on `[42,101,2026]`), but in `v3` (`+0.0036 [-0.0011, 0.0083]`) the CI crosses 0.
- **7.6 Production Artifact (`b2942c4`):** Retrained on all `1,265` essays (`397` prompts) with confirmation CV recorded in provenance.
- **7.7 Latency & RAM (`d7863e1`):** Startup load `5.58s` (`2,097.0 MB` RSS, peak `2,373.4 MB`); `/score` cold `p50=0.721s / p95=1.059s`, warm `p50=8.77ms / p95=9.70ms`; `/feedback` cold (4 `qwen2.5:7b` calls) `p50=10.28s / p95=12.70s` (`<= 60s`), warm `p50=11.51ms / p95=13.90ms`.
- **7.8 Blind Human Review (`90b0666`):** Generated `feedback_review.csv` (`80` rows across 20 essays, blank 0/1 label columns), `feedback_review_essays.md`, and `summarize_feedback_review.py`.

---

## 7. Phase 8 Error Detection & Feedback Quality (Frozen `v3_lm_3enc_stack_iso`)

- **8.1 LanguageTool `en-GB` (`e63c957`):** Portable Eclipse Temurin 21 JRE + `language_tool_python==3.4.0` (`en-GB`) with UK-whitelisted `pyspellchecker` fallback (reporting `grammar_available=False` when offline), UI highlighting + table + per-100-word rates, Fernet-encrypted SQLite `issues_cache` by `essay_hash`. On `1,265` essays, mean issues/100w drop monotonically from `4.49–4.89` (bands `3.0–3.5`) -> `2.54` (`5.0`) -> `1.64` (`6.0`) -> `1.23` (`7.0`) -> `0.64` (`8.0`) -> `0.30` (`9.0`). Adding LT rates to `v3` hurt CV (`0.5942 -> 0.5992`, `dMAE = -0.0050 [-0.0105, +0.0001]`), so LT is **feedback-only**.
- **8.2–8.4 Evidence, UI Hygiene & Criterion Profiles (`cf412af`, `f9f6225`, `83e153a`):** Isolated criterion `FACTS` & candidates across TR/TA, CC, LR, GRA; enforced disjoint gap quotes (`"no specific gap found"` when zero gap); replaced `S-IDs` and unitless metrics (`root_ttr=12.66`) with quotes & plain `%`; rejected bare word-count/sentence-length `next_steps`; enabled non-uniform `±1.0` half-band profiles averaging to ML overall with `"criterion bands are unvalidated"`.
- **8.5 Under-Length Guard (`b97a266`):** On confirmation OOF (`n=64`), mean signed error is `+0.2867` for Task 1 `<150w` (`n=25`) and `-0.0043` for Task 2 `<250w` (`n=39`). CV-selected `cap_at_6.5` (improving under-min MAE `0.5469 -> 0.5443`, capping `230`-word polished essays from `8.0 -> 6.5`) plus explicit UI note: `"Under-length essays are usually penalised on Task Response; the model may overestimate."`
- **8.6–8.8 Conformal Consistency, Tests & Audit (`a449bf9`, `08a445a`, `f501cb3`):** Live bucket stats read directly from `conformal_calibration.json` (fixed ephemeral cache overwrite in `checks.py`); **`15 / 15` pytest tests passing** (`44.42s`); across 5 before/after audit essays (`35/35` items = **`100.0%`** backed by verified quote or detected issue, `0` gap reuse, `0` `S-IDs`), post-Phase-8 cold `/feedback` latency (`n=10`) is **`p50 = 33.55s`**, **`p95 = 37.84s`**.
- **8.9 Grammar-Unavailable Banner (`58be009`):** Added `DISABLE_LANGUAGETOOL` toggle and `"Grammar checking unavailable (spelling only)"` banner in API (`grammar_notice` / `issues_report.grammar_notice`) and Streamlit UI when `grammar_available=False`.
- **8.10 Concurrent Feedback & Async Streaming (`409fd73`):** Parallelized the 4 per-criterion Ollama calls (`ThreadPoolExecutor(4)` + pre-disjoint gap assignment) and added `/score` startup warmup + `0.35s` UI async polling. Over `n=10` essays: time-to-first-result cold `p50 = 0.942s`, `p95 = 2.493s` (`9/10 < 2.0s`; first long Task 2 hit `3.014s` so cold `p95` exceeded the `2.0s` target), warm `p50 = 7.671ms`, `p95 = 10.789ms`; time-to-full-feedback `p50 = 14.183s`, `p95 = 19.923s` (down from sequential `33.55s` / `37.84s`). On a 3-essay A/B probe, `OLLAMA_NUM_PARALLEL=4` improved mean from `13.744s` to `12.397s`.
- **8.11 Task-Only Under-Length Penalty (`db7e6cf`):** Kept `6.5` overall cap while penalizing only `task_criterion`; CC/LR/GRA retain independent estimates within `±1.0` of the capped overall whose mean rounds to `6.5`. On the 230-word Task 2 essay (`raw_ml_band = 8.056` -> `6.5`): `Task Response = 5.5`, `CC = 7.0`, `LR = 7.0`, `GRA = 7.0` (`mean = 6.625 -> 6.5`).
- **8.12 Tests (`67e464b`):** Added `test_grammar_unavailable_notice_when_lt_off` and `test_under_length_penalizes_only_task_criterion` in `tests/test_smoke.py`; **`17 passed in 24.51s`**.
