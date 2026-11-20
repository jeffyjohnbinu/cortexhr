# CortexHR v1.0.0 release notes (2026-11-20)

Responsible AI service for HR: from an unopened dataset to a live, monitored, explained API and console. Practice data is synthetic.

## Included
- **API** (`/v1`, one container, Render): attendance and payroll anomalies (single and batch), chatbot (intents, slots, memory, role checks, mock HR service inside), attrition risk with three reasons, resume ranking, pay-band recommendation (single and batch), headcount and exits forecast with what-if, monitoring status, health. Personal-data calls need `X-API-Key`.
- **Insights Console** (Streamlit, Render): Risk, Anomalies, Assistant, Resumes, Forecast; label "AI-generated, for human review" on every AI output; friendly errors; optional access code.
- **Models:** `iforest-rules-attendance-1.0`, `iforest-rules-payroll-1.0`, `tfidf-lr-intent-1.0`, `resume-rank-v1`, `attrition-v2`, `payband-v1`, `headcount-flow-v1`; every file hashed in `models/release_manifest.json` and `models/manifest.json`.
- **Monitoring:** drift (PSI, 8 features), twin-resume gap, pay gap; weekly GitHub Action; `GET /v1/monitoring`.
- **Documents:** 7 model cards (`docs/model_cards/`), architecture picture and diagram (`docs/architecture.png`, `docs/ARCHITECTURE.md`), final evaluation (`reports/task20_final_evaluation.json`), one report per task in `docs/`.
- **Tests:** 881 before Task 20, plus the Task 20 tests; all pass (run `python -m pytest -q`).

## Final numbers (re-run 2026-11-20 from the saved models)
| Model | Result |
|---|---|
| Attendance detector | precision 0.378, recall 0.600 (benchmark about 0.40 / 0.59) |
| Payroll detector | model + rules 0.352 / 0.810; rules only 1.000 / 0.780 |
| Chatbot | 94.8% of the 77 answers given right; 4 confident wrong; 33 right answers declined |
| Resume ranker | precision@5 0.94 (random 0.17); twin gap 0.0 in 250 comparisons |
| Attrition v2 | ROC-AUC 0.716 ± 0.027 (nested CV); 43 High, 86 Medium, 301 Low of 430 |
| Pay bands | typical error 5.3%; group gaps 0.02 and 0.04 points |
| Forecast | company MAE 6.5 people (rolling), 6.5 (hold-out; best baseline 5.5) |
| Monitor | **ALERT** (see limits) |

## Not included
Real sign-in (the assistant's role is a demo selector), batch upload in the console, a fitted pay-band explanation beyond four inputs, a database, retraining jobs, the Task 3 baseline notebook, any real employee data.

## Known limits
1. **Monitor is at ALERT.** `months_since_last_raise` PSI 3.83: the training file mixes 2,000 historical rows with 389 snapshot rows; against the snapshot rows alone PSI is 0.01. Three more features at WATCH. This is a baseline problem, not a sign that the 430 people changed.
2. **Attrition v2 is not shown to beat logistic regression** (+0.004 ROC-AUC, 95% interval -0.020 to +0.028). It is shipped because it gives calibrated probabilities and explanations; a simpler model would do about as well.
3. **Gender score gap in attrition-v2 not explained:** mean score 0.099 for women, 0.112 for men, although women left slightly more often in the training data (15.5% vs 13.9%). Age bands also differ (4 people are 45+). Scores must not be used to treat groups differently.
4. Fold seed 42 for attrition is unverified against the Task 3 notebook.
5. History says 441 people at 30 Sep 2026, the scoring file has 430.
6. Everything is synthetic; real HR data will score lower. Free hosting sleeps: the first request after a pause can take about a minute.
7. A person decides everything: every score, flag, rank, range and forecast is advice.

## Upgrade notes
Saved models need the library versions in `requirements-api.txt` (pandas 2.3.3, numpy 2.2.6, scikit-learn 1.5.2, lightgbm 4.7.0); the service refuses to start on a changed model file or other versions.
