# cortexhr: Phase 2 working project (Tasks 5 to 10)

The attrition track from Phase 1 (Tasks 1 to 4: audit, pipeline, baselines, risk bands) is not used by Tasks 5 to 10
and is removed from this working folder. It stays in your GitHub history under the Git tag `phase-1`.

## Done
- **Task 5, attendance detector:** `anomaly.py`, `notebooks/04_attendance_anomaly.ipynb`, `docs/task5_summary.md`, `reports/task5_*`, `reports/figures/task5_*`, `tests/test_anomaly.py`
- **Task 6, payroll detector:** `payroll_anomaly.py`, `notebooks/06_payroll_anomaly.ipynb`, `docs/task6_summary.md`, `reports/task6_*` (including `task6_posthoc.csv` and the frozen-flags hash), `tests/test_payroll_anomaly.py`
- **Task 7, explain every flag:** `anomaly_results.py`, `notebooks/07_explain_flags.ipynb`, `docs/task7_summary.md`, `reports/task7_*` (results table, reason catalogue, blank 20-row template, friend feedback as supplied by the developer, AI reader feedback v2 and v3, freeze hash and history up to v3), `tests/test_anomaly_results.py`
- **Task 8, anomaly API:** `api/app/` (`main.py`, `schemas.py`, `service.py`), `export_models.py`, `models/` (saved detectors, reason catalogue, manifest, model card), `api/examples/` (request files for curl), `docs/task8_summary.md`, `docs/task8_curl_examples.md`, `tests/test_api.py`
- **Task 9, HR intent classifier and `/v1/chat`:** `nlu.py`, `notebooks/09_intent_classifier.ipynb`, `docs/task9_summary.md` (results, confusion matrix, classification report, most-confused intents, training-data recommendations), `docs/task9_conversations.md` (three conversations from the running service), `reports/task9_*`, `models/intent_classifier.joblib`, `api/examples/make_chat_report.py`, `tests/test_nlu.py` and the chat tests in `tests/test_api.py`
- **Task 10, slots, memory, permissions, mock HR service:** `slots.py`, `hr_client.py`, `dialogue.py`, `docs/task10_summary.md`, `docs/task10_conversations.md`, `api/examples/make_task10_report.py`, `tests/test_dialogue.py`, `tests/hr_fakes.py`, and the Task 10 chat tests at the end of `tests/test_api.py`. Written, **awaiting your review and a full test run on your machine** (see the limits in `docs/task10_summary.md`)
- **Still to do:** nothing in Phase 2 after your review

## Folders
- `03_Data/csv/`: `attendance_monthly_features`, `payroll_monthly_features`, `anomaly_baselines` (Tasks 5, 6); `sample_anomaly_results` (Task 7); `chatbot_nlu_training`, `chatbot_test_set`, `hr_faq` (Task 9); `chatbot_dialogues`, `chatbot_responses` (Task 10)
- `04_Validation_Vault/`: the official label files `unlock_CX-05_attendance_anomaly_labels.csv` and `unlock_CX-06_payroll_anomaly_labels.csv`. For measuring only, never for training. They are identical to the workbook sheets used in the first runs (`reports/label_source_check.txt`)
- `models/`: saved detectors (`.joblib`), `reason_catalogue.json`, `manifest.json` (sha256, checked when the API starts), `MODEL_CARD.md`. Only load joblib files you made yourself
- `api/`: the service (`api/app/`) and ready-made request files (`api/examples/`)
- `05_Starter/`: the starter kit exactly as delivered: `api_skeleton` (Task 8), `mock_services` (Task 10), `cortexhr_helpers.py`, `MODEL_CARD_TEMPLATE.md`, starter notebooks

## Notes
- `catch_rate()` in `anomaly.py` and `payroll_anomaly.py` is our own; `tests/test_official_files.py` checks it gives the same numbers as the official `05_Starter/cortexhr_helpers.py`.
- Not in this folder and not needed for Phase 2: the Phase 1 audit answer keys (`unlock_CX-01`) and the later-phase protected-attribute files (`unlock_CX-12`, `unlock_CX-15`).

## Run the API (Task 8)
```
python export_models.py                        # run ONCE on each machine (and after changing pandas / numpy / scikit-learn): saves the detectors into models/
uvicorn api.app.main:app --port 8000           # run from this folder; interactive docs at http://localhost:8000/docs
curl -s http://localhost:8000/v1/health
curl -s -X POST http://localhost:8000/v1/anomaly/payroll -H "Content-Type: application/json" -d @api/examples/payroll_negative_net.json
curl -s -X POST http://localhost:8000/v1/anomaly/attendance -H "Content-Type: application/json" -d @api/examples/attendance_flagged.json
curl -s -X POST http://localhost:8000/v1/anomaly/payroll/batch -H "Content-Type: application/json" -d @api/examples/payroll_batch.json
```
All six curl commands with their real responses: `docs/task8_curl_examples.md` (regenerate with `python api/examples/make_curl_report.py` while the service runs). On Windows PowerShell use `curl.exe` instead of `curl`.

**Why `export_models.py` first:** the files in `models/` are Python pickles and only load with the pandas, numpy and scikit-learn versions that saved them (listed in `models/manifest.json`). On a machine with other versions the service refuses to start and tells you to run `python export_models.py`. The tests do not depend on `models/`: they save their own copy with your installed versions. Tested combinations (Python 3.12): pandas 3.0.2 / numpy 2.4.4 / scikit-learn 1.8.0 and pandas 2.3.3 / numpy 2.2.6 / scikit-learn 1.5.2. On Windows with Python 3.10 the Task 5 to 7 tests passed for you; the API part is fixed as described in `docs/task8_summary.md` (not run by me on Python 3.10 or Windows).

## Chatbot (Task 9): train, evaluate, start, test
```
python export_models.py                        # TRAIN: fits the intent classifier on 03_Data/csv/chatbot_nlu_training.csv (and the two detectors) and saves them into models/
jupyter nbconvert --to notebook --execute --inplace notebooks/09_intent_classifier.ipynb     # EVALUATE: cross-validation, held-out test, confusion matrix, reports/task9_*
uvicorn api.app.main:app --port 8000           # START the API (run from this folder)
curl -s -X POST http://localhost:8000/v1/chat -H "Content-Type: application/json" -d "{\"message\": \"how many casual leaves are allowed\", \"session_id\": \"s1\"}"
python api/examples/make_chat_report.py        # with the API running: regenerates docs/task9_conversations.md from real responses
python -m pytest -q tests/test_nlu.py          # language tests only (about 5 s)
python -m pytest -q                            # ALL tests (about 1 minute; they save their own models, they do not use models/)
```
On Windows PowerShell write the JSON for `curl.exe` to a file and use `-d @file.json` (quotes inside `-d` are awkward), or use the interactive page at http://localhost:8000/docs. `python run_all.py` runs everything: the four notebooks, `export_models.py`, and all tests, and writes `reports/phase2_checks.txt`.

## Chatbot (Task 10): start both services, chat as an employee
```
cd 05_Starter/mock_services && uvicorn mock_server:app --port 9000      # terminal 1: the mock HR service
uvicorn api.app.main:app --port 8000                                    # terminal 2: from this folder
# body: {"message": "show my payslip", "session_id": "s1", "employee_id": "EMP-0002"}   (user_role defaults to EMPLOYEE; ids and roles: 05_Starter/mock_services/mock_data/demo_users.csv)
python -m pytest -q tests/test_dialogue.py                              # the 12 dialogues, refusals, permissions, memory (no port needed)
python api/examples/make_task10_report.py                               # with both services up: regenerates docs/task10_conversations.md
```

## Run everything
```
python -m venv .venv
.venv\Scripts\activate          # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py               # Task 5, 6, 7 notebooks, re-saves models, runs all tests, writes reports/phase2_checks.txt
```
