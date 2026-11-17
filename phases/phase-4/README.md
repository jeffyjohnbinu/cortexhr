# CortexHR | Phase 4 in progress (Tasks 16 and 17 built locally), on top of the Phase 2 and Phase 3 work

AI/ML track project for Zenith Nova Technologies (Aura Workforce). Task 16 (headcount and exits forecast) was added on top of Phase 3, which covers Tasks 11 to 15: resume ranking, a fairness audit, attrition model v2, explained attrition risk scoring, and salary band recommendations.
This folder is a **clean Phase 3 workspace**: the Phase 2 anomaly detectors, chatbot and API were removed (they are kept in the owner's Phase 2 backup).

## Status

Phase 4, Task 16 (this folder adds): see **Task 16 in short** below. Phase 3 tasks:

| Task | Topic | Status |
|---|---|---|
| 11 | Rank resumes against job descriptions | **Done** (code, notebook, 34 tests, reports, docs) |
| 12 | Fairness audit of the screener | **Done** (twin test, counterfactual test, ties fix, report; `unlock_CX-12` not available, see Known gaps) |
| 13 | Attrition model v2 | **Done**: LightGBM saved as `attrition-v2`; **no gain over logistic regression could be proven** (see Task 13 in short); the fold seed is not yet verified against your Task 3 |
| 14 | Explained attrition risk (SHAP) for 430 employees | **Done** (430 rows, score, band, 3 plain-English reasons, sample format; decisions and limits in `docs/task14_risk_report.md`; the read-aloud test by a person is recorded as done by the project owner; reviewer name, date and findings not recorded) |
| 15 | Fair pay bands | **Done** (linear model on job-related inputs, range low / mid / high, gaps by gender and career break tested with `group_gap`; `docs/task15_pay_bands_report.md`) |

## Task 11 in short
`resume text -> take out name / e-mail / city / gender words / age words / college tier / employer names / education lines -> find skills and years -> score against each job -> rank per job -> one sentence of explanation`

`score = 0.45 x must-have skill coverage + 0.15 x nice-to-have coverage + 0.25 x text similarity (TF-IDF) + 0.15 x experience fit` (experience fit is capped at the years the job asks for). The skill dictionary comes from the job descriptions only; the similarity counts only words that stand in a job.

- Against the human labels (555 pairs, 10 jobs; every metric computed inside each job, then averaged): precision@5 **0.94** (best possible 0.96, random 0.17), NDCG@5 0.98, ROC-AUC 0.99, Spearman 0.81 (worst job 0.47). The practice data is generated, so expect a lower number on real resumes.
- Protected, employer and education information never reaches the score: 0 left in the text, 0.0 score change after swapping names / e-mails / cities / college tiers, and after swapping every employer and degree, 0.0 effect of the resumes' skills column, 0.0 gap in all 25 twin pairs. This shows the score does not *read* them; whether it is *fair* is Task 12.
- Read `docs/task11_summary.md` (result, misranks, limits) and `docs/task11_ranking_api_notes.md` (endpoint idea, not built).

## Task 12 in short
The screener gives both resumes of a twin pair **exactly the same score** (0 gap in 250 comparisons on the 25 given pairs and in 1,850 on a counterfactual twin I built for every resume). A deliberately unprotected build of the same screener shows a small gap (mean 0.0003, at most 0.008, in both directions), which each of the two protections removes alone. The one real gap was in the **ranking**: 48% of scores tie and ties were listed by resume id, so the twin sat below the original in all 250 comparisons; `rank_tied` fixes it. Precision@5 is 0.94 with and without the protections. Remaining risks (only names and tier tested, reading errors on resumes with a missing skills block, small generated data) are in `docs/task12_fairness_report.md`.

## Task 13 in short
LightGBM on your Task 2 pipeline (`features.py`) and the Task 3 folds (`StratifiedKFold(5, shuffle=True, random_state=42)`, **seed provisional**). Reproduced logistic regression 0.709 ROC-AUC (original sheet 0.713); LightGBM tuned inside each fold (nested CV) **0.716 ± 0.027**. Gain over logistic regression over 25 paired folds: **+0.004, 95% interval -0.020 to +0.028: not demonstrated** (pre-stated bar: +0.010 with the interval above 0). The 12 monthly attendance and payroll columns add nothing and exist for only 16% of the training rows, so they are excluded. The sigmoid-calibrated probabilities are close to honest (ECE 0.013). 333 of the 430 employees to be scored also appear in the training data as 2025-09-30 rows labelled "stayed"; the report documents what that does and does not change. Read `docs/task13_attrition_v2_report.md`; the model is `models/attrition-v2/` (with `metadata.json` and `MODEL_CARD.md`).

## Task 14 in short
`attrition-v2` scores the 430 employees (43 High, 86 Medium, 301 Low by `risk_bands()`). `risk_score_12m` is the calibrated probability of leaving within 12 months, for ranking and discussion, not a promise. Exact SHAP values (computed in `exact_shap`, cross-checked with `shap.TreeExplainer`) are put on the scale of the reported score and add up to it exactly. They are measured against a typical current employee and joined into 20 driver groups (17 can be shown, 3 never are); the 3 largest shown per person become one sentence each (`Raises risk` / `Lowers risk`, with `a lot` / `a little`, and the typical value next to numbers). The three never-shown groups (experience, absence and leave, place and education) can stand in for age, health or background; they are still used by the model and move a score by 0.02 log-odds on average (documented in `reports/task14_suppressed_features.csv`); in this data none was ever in a top 3. Output: `reports/task14_attrition_risk.csv`, the 11 columns of `sample_attrition_risk`, every row marked as needing human review. The read-aloud test by a person is recorded as done by the project owner (`reports/task14_human_review_log.csv`; reviewer name, date and findings not recorded). Main limit: reasons change with the reference chosen (same first reason for 72%, all three for 14%), so read them as "main drivers", not a strict order. Read `docs/task14_risk_report.md`.

## Task 15 in short
A linear regression on log offered pay, using only job-related inputs (role pay band, pay-inflation index, years of experience, job level), with a range from the spread of past offers: recommended low = mid minus 10.0%, high = mid plus 10.6% (80% of offers fall inside, checked out of fold and out of time). Typical error 5.3% against 12.5% for the simple average by role (MAE ₹53,473 against ₹115,413, R2 0.9824 against 0.9268); against a fairer inflation-corrected baseline the gain is real but small (₹1,697). Gradient boosting is worse and cannot extrapolate the index (out of time MAE ₹89,380 against ₹61,445). History contains a career-break penalty (about 2% lower pay) and a gender gap (about 1.1% after the break), and a break is five times more common among women, so `career_gap_months` is left out; the variant that sees it copies 2 to 3 points of penalty, the chosen model recommends the same to every group (gaps 0.02 points). It does not repair history: past offers to women and to people with long breaks fall below the recommended low more often. Gender and age are only read to test, never trained on. Read `docs/task15_pay_bands_report.md`.

## Task 17 in short (one live API, built and tested locally; not deployed)
All six models behind one versioned `/v1` API: anomaly (attendance, payroll), chatbot (with the mock HR service started inside the same container), attrition risk with reasons, resume ranking, pay bands and the headcount forecast. `python serve.py` runs it; `smoke_test.py` checks it (health plus one real prediction per model); `Dockerfile` and `.dockerignore` (allow-list) describe the image; `requirements-api.txt` has the nine runtime packages. Full detail, run steps, environment variables, measurements and the pending hosting steps: **`docs/task17_api_report.md`**.
- **Phase 2 files merged byte for byte** from `phase-2.zip` (code, models, API package, mock services, data and vault labels, reports, tests, README as `docs/phase2/README_phase2.md`); not rewritten. Two Phase 2 tests were updated because Task 17 changes what they checked: the health test (seven models instead of three) and the old "attrition stays 501" test (the endpoint is live now; an unknown id is a 404). A third (`models loaded once`) now says every file is read once, with four more models loaded.
- **Security:** one shared key in the header `X-API-Key` for every endpoint that handles employee-level data; health, the company forecast and the demo page are open. The container refuses to start without the key. No secret is in the repository (a test scans for it).
- **Measured (1 vCPU):** 282 MB idle, 357 MB after load; 100 callers at once: no errors, throughput about 54 requests per second (CPU-bound), median 1.8 s; 100 heavy calls at once: no errors, median 24 s.
- **Not verified:** `docker build`, any real host, a live URL.

## Task 16 in short
Forecast of company and department headcount, exits and monthly attrition rate for Oct 2026 to Mar 2027 (trained through Sep 2026), with 80% ranges. Code `forecast.py`, evidence builder `forecast_evidence.py`, notebook `notebooks/16_forecast.ipynb`, report `docs/task16_forecast_report.md`, model `models/headcount-flow-v1/` (model.json, MODEL_CARD.md), official output `reports/task16_forecast.csv` (same 10 columns and 72 rows as `sample_forecast`), extra `reports/task16_forecast_exits.csv`.
- **Model `headcount-flow-v1`:** hires minus exits per department (statsmodels Poisson regressions for the exit rate and the hires rate), event months (hiring freeze, hiring drives) left out of the levels, company = sum of departments, range = past errors of the same method for the same horizon. No seasonal term: hires have a month-of-year pattern (p = 0.001) but using it made forecasts worse out of sample; exits have none (p = 0.34).
- **Company total forecast:** 444.6 in Oct 2026 rising to 461.8 (80% range 447.3 to 474.3) in Mar 2027. The sample file method gives 439.8 for Mar 2027; it starts from a line below the real Sep 2026 headcount (441).
- **Backtest A (34 rolling origins, company MAE in people):** flow-v1 6.5, ETS damped 7.4, last value + 12-month change 7.4, same as last year plus trend 9.2, sample file method 19.4. Settings were chosen on these origins.
- **Backtest B (hide Apr to Sep 2026):** company MAE flow-v1 6.5, **not the best** (same as last year plus trend 5.5, last value + 12-month change 5.9); sample file method 8.2. One month, Sep 2026 (17 hires, no event on file), explains the gap. Best on departments (mean absolute error 1.25 against 1.49 for the next best, ETS damped).
- **Ranges** hold the real value 81% (departments), 86% (company), 80% (exits), 82% (rate) of the time out of sample (target 80%).
- **Added data:** the sheets `monthly_headcount_history`, `workforce_events` and `sample_forecast` were exported to `03_Data/csv/` (manifest and data test updated). History says 441 people at 30 Sep 2026; the Task 14 scoring file has 430: unresolved.
- **For Task 17:** `forecast.load_artifact("models/headcount-flow-v1/model.json")` then `forecast.forecast_from_artifact(art)` gives the official table without any data file; `forecast.scenario_from_artifact(art, [...])` gives what-if tables.

## Phase 4 starting point (cleaned Phase 3 workspace; Task 16 added since)
This folder is the base for Phase 4. The Phase 3 code was not retrained or changed; Task 16 added files. 200 tests pass on the pinned stack (195 before the Phase 3 evidence was archived, 172 after, 28 new in Task 16 plus 3 data rows).
- **Reusable assets:** `models/attrition-v2/` (needs `features.py` + `attrition_model.py` importable), `models/payband-v1/` (needs `pay_model.py`), `resume_rank.py` (`ResumeRanker.fit` must be re-run on the job and resume tables: no fitted ranker is saved), `attrition_risk.py`, `05_Starter/cortexhr_helpers.py`.
- **Things to handle when serving live:** `risk_bands()` cuts bands from the scored group's own quantiles, so a single person cannot be banded alone (store the cut-offs of the 430-person cohort); SHAP reasons use the scored cohort as the reference, so a live call needs a stored background and reference; saved models are tied to scikit-learn 1.5.2 and lightgbm 4.7.0.
- **Data for forecasting is not exported yet:** the workbook sheets `monthly_headcount_history`, `workforce_events` and `sample_forecast` exist only in `03_Data/02_CortexHR_AI_ML_Dataset.xlsx` (the workbook was kept for this reason). Export them when Phase 4 needs them.
- **Still open from Phase 3:** Phase 3 report PDF, `git tag phase-3`, `fobesitech` collaborator, upload; Task 3 notebook / baseline numbers (fold seed 42 unverified).

## Cleanup log (before Phase 4)
Removed in two steps (everything is in the two archive zips kept outside this folder):
1. All `__pycache__` folders and 13 intermediate files in `reports/` that nothing read.
2. At the owner's request, because Phase 4 does not need them: the whole `docs/` folder (Task 11 to 15 reports and notes), the whole `reports/` folder (evidence tables, frozen files with hashes, figures) and the five Phase 3 notebooks.
   - 23 tests that only checked those removed files (frozen-file hashes, evidence-file shapes, the numbers quoted in the reports, the section headings of the reports) were removed with them; their source is in the archive. 172 tests remain and all pass. No remaining test was changed or weakened.
   - Kept: all code, `models/` (with `MODEL_CARD.md` and `metadata.json`), `03_Data`, `04_Validation_Vault`, `05_Starter`, `tools/`, `run_all.py` (now with an empty notebook list).
   - The README text above about Tasks 11 to 15 still names files and folders that are now archived; read them as a record of what Phase 3 produced.
   - `metadata.json` of `attrition-v2` still mentions `reports/task13_tuning_log.csv` (archived).
   - The Phase 3 report (PDF) needs the archived evidence; do not delete the archive before it is submitted.

## Folder structure
```text
cortexhr/
├── 03_Data/
│   ├── 02_CortexHR_AI_ML_Dataset.xlsx     the source workbook (all sheets, incl. answer keys)
│   ├── DATA_MANIFEST.csv                  every data file: rows, columns, source sheet, which task needs it
│   └── csv/                               15 datasets exported from the workbook (checked equal to it); 3 added for Task 16
├── 04_Validation_Vault/                   TEST-ONLY data (gender, age, college tier): never a model input
│   ├── protected_attributes.csv
│   └── resume_protected_attrs.csv
├── 05_Starter/
│   ├── cortexhr_helpers.py                kit helpers: risk_bands, binary_report, group_gap, psi (for Tasks 12, 14, 15)
│   └── MODEL_CARD_TEMPLATE.md             for the Task 13 and 15 model cards
├── models/attrition-v2/                   model.joblib, metadata.json, MODEL_CARD.md
├── models/headcount-flow-v1/              model.json (state, ranges, event effects, data hashes), MODEL_CARD.md
├── models/                                Phase 2 detectors and chatbot, plus attrition-v2, payband-v1, resume-rank-v1, headcount-flow-v1, release_manifest.json
├── 05_Starter/mock_services/              the mock HR service (Phase 2, unchanged)
├── notebooks/16_forecast.ipynb            Task 16, executed, with outputs
├── docs/task16_forecast_report.md         Task 16 report (numbers read from reports/)
├── reports/task16_*.csv, figures/         Task 16 evidence (backtest, hold-out, ranges, events, forecast, charts)
├── tests/                                 test_resume_rank.py (34), test_fairness_audit.py (21), test_attrition_model.py (19), test_attrition_risk.py (50), test_pay_model.py (29), test_data_files.py (19): 172 in all
├── tools/make_data_manifest.py
├── serve.py                               Task 17: starts the mock HR service (loopback only) and the API, one container
├── smoke_test.py                          Task 17: /v1/health + one real prediction per model against any address (standard library only)
├── Dockerfile, .dockerignore, requirements-api.txt   Task 17: image, allow-list of what it contains, exact runtime pins
├── api/app/                               main.py (all endpoints), live.py (Task 11 to 16 models, hash and library checks), security.py, schemas*.py, static/index.html (demo page)
├── anomaly.py, anomaly_results.py, payroll_anomaly.py, nlu.py, dialogue.py, slots.py, hr_client.py, export_models.py   Phase 2 code (unchanged)
├── forecast.py                            Task 16 code (data, events, flow model, baselines, backtest, ranges, artifact)
├── forecast_evidence.py                   Task 16: builds reports/, figures, model.json, report and model card (python forecast_evidence.py)
├── resume_rank.py                         Task 11 code
├── fairness_audit.py                      Task 12 code (twin gaps, counterfactual twins, group tables)
├── features.py                            Task 2 attrition pipeline (your file, unchanged)
├── attrition_model.py                     Task 13 code (folds, nested tuning, calibration, saved-model helpers)
├── pay_model.py                           Task 15 code (baselines, pay-band model, honest scores, group gap tables)
├── attrition_risk.py                      Task 14 code (SHAP, driver groups, plain-English reason lookup, risk report)
├── run_all.py                             reruns the notebooks, then all tests, writes reports/phase4_checks.txt
├── requirements.txt                       core packages
└── requirements-models.txt                Task 14 and 15 packages (shap and statsmodels used and tested; fairlearn not used)
```
Data note: gender, age and college tier of people live **only** in `04_Validation_Vault/`. A test fails if a gender or age column appears in `03_Data/csv/`. The resumes themselves still contain a `college_tier` column and a name, which Task 11 removes before scoring.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                                        # notebook 16 (in the same Python as the script), then all tests
python -m pytest -q                                      # tests only
```

## Verification
| Check | Result |
|---|---|
| `python run_all.py` in the sandbox (Python 3.12, pandas 3.0.2, numpy 2.4.4, scikit-learn 1.5.2, lightgbm 4.7.0): notebooks 11, 12, 13 in the same Python, then all tests | 103 passed (36 Task 11, 22 Task 12, 26 Task 13, 19 data files); before Task 14 was added |
| `python run_all.py` after adding Task 15, on the pinned stack (pandas 2.3.3, numpy 2.2.6, scikit-learn 1.5.2, lightgbm 4.7.0, shap 0.54.1, statsmodels 0.14.5, Python 3.12): notebooks 11 to 15, then all tests | 195 passed (103 earlier + 57 Task 14 + 35 Task 15). `run_all.py` re-executes notebooks 11 to 13 and rewrites a few of their output files; the delivered copies of those files are the Task 13 originals |
| The same on the pinned stack (pandas 2.3.3, numpy 2.2.6, scikit-learn 1.5.2, lightgbm 4.7.0, Python 3.12) | 103 passed; every `reports/*` file byte-identical to the sandbox run (only `phase3_checks.txt`, which holds timings, differs); the saved model gives the 430 scoring employees exactly the same probabilities |
| Two consecutive sandbox runs | every report file, `metadata.json` and the saved model's predictions identical (the runs are deterministic) |
| Exported CSVs against the workbook | all 14 equal (shape, headers, values) |
| Python 3.10 (the owner's version) | **not tested** (no 3.10 interpreter in the sandbox) |

`run_all.py` runs the notebooks with a temporary Jupyter kernel that points at the Python running the script, so the notebooks, the tests and the package versions always match.

## Known gaps
1. **Task 3 is not available to check against.** `features.py` (Task 2) was supplied and is used unchanged, but I only have the kit's starter `02_baselines.ipynb` (all `# TODO`), not your filled Task 3. The fold seed 42 comes from that starter and is **unverified** (it is recorded as such in the model metadata), and your own Task 3 baseline numbers are missing: the tables label the logistic regression a *reproduced* baseline, not your Task 3 result. Please send your filled Task 3 notebook or numbers.
2. `unlock_CX-12` and `unlock_CX-15` were not in the Task 13 workspace. They are now in the project files and are **identical** (same shape, headers and values) to `04_Validation_Vault/resume_protected_attrs.csv` and `protected_attributes.csv`, which Tasks 12 and 14 used; so the Task 12 caveat about an unverified source is closed. Task 15 can use the vault copy as it is.
3. `shap` (Task 14) is installed in the sandbox and tested with 0.54.1 (`pip install -r requirements.txt -r requirements-models.txt`). `statsmodels` 0.14.5 (Task 15) is installed and tested; `fairlearn` is listed but not used (the kit's `group_gap` does the group tests). `lightgbm` is pinned in `requirements.txt`.
4. Starter notebooks `01_data_audit`, the filled `02_baselines`, and the Task 1 to 4 outputs are not here; they belong to the Phase 1 repo.

## Retained from Phase 2 (and why)
Nothing of the Phase 2 code was kept: none of it is needed by Tasks 11 to 15. `features.py` is your Phase 1 (Task 2) file, supplied later and kept unchanged. Kept from the Phase 2 workspace: the kit helpers `05_Starter/cortexhr_helpers.py` and `MODEL_CARD_TEMPLATE.md`, `attendance_monthly_features` and `payroll_monthly_features` (inputs to the attrition features in Task 2), and the working conventions (frozen output file with a hash, tests next to every result).

## Limitations (Task 13)
- Only 349 leavers: every model comparison has wide intervals, and no gain from LightGBM was demonstrated.
- The training data mixes two populations (383 snapshot rows, 2,000 historical rows) and the people to be scored resemble the smaller one; 333 of the 430 also appear in the training data. See `docs/task13_attrition_v2_report.md`.
- The fold seed (42) is provisional, and the reproduced baselines are not your Task 3 results.
- No fairness test of the attrition model has been done yet.

## Limitations (Task 11)
- Skills are found by dictionary and exact words (plus a short alias list); a missing skills block or unusual wording is under-read, and a skill found only in an experience line counts like a listed one.
- The ranking is a reading list for a person, never a hiring decision, and it ranks within one job only.
- 333 of the 430 employees in `attrition_scoring_2026` also appear in `attrition_dataset`; keep that in mind for Tasks 13 and 14.
