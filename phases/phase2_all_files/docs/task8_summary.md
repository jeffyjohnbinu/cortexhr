# Task 8 summary: the anomaly API

Code: `api/app/main.py` (endpoints), `api/app/schemas.py` (validated input and output), `api/app/service.py` (loads the models, turns rows into official results), `export_models.py` (saves the detectors). 24 tests in `tests/test_api.py`. Real curl calls: `docs/task8_curl_examples.md`.

## What it does
| Endpoint | What it does |
|---|---|
| `POST /v1/anomaly/attendance` | one employee-month, returns one result in the official 12 columns |
| `POST /v1/anomaly/payroll` | one payslip, same |
| `POST /v1/anomaly/attendance/batch`, `/payroll/batch` | up to 1,000 rows, returns the flagged ones ranked like the Task 7 table, plus rows received and rows flagged |
| `GET /v1/health` | status and the two model versions |
| `GET /v1/attrition/risk/{id}`, `POST /v1/chat` | still 501, as in the starter skeleton (later tasks) |

The result has exactly the 12 columns of `sample_anomaly_results`, same order (tested). A row nothing flags still gets an answer: `flagged: "N"`, `reason_code: "NONE"`, a score, money 0 (payroll) or null (attendance). Reason code, sentence and money at risk come from the Task 7 code, and a test checks the API gives the same code, sentence, score and money as `reports/task7_anomaly_results.csv` for one flag of every payroll reason code and for the attendance flags.

## Saved models (`models/`)
`attendance_detector.joblib`, `payroll_detector.joblib` (fitted detector + score range + version), `reason_catalogue.json` (every code, how money is worked out, thresholds), `manifest.json`, `MODEL_CARD.md` (filled from the starter template). The manifest holds the sha256 of every file: at start-up the API checks them and **refuses to start** if one changed. Models are loaded **once** at start-up, not per request (a test counts the loads: exactly two across 10 requests). Versions: `iforest-rules-attendance-1.0`, `iforest-rules-payroll-1.0`. Only load joblib files you made yourself: joblib is pickle underneath.

## Input checking
Schemas reject what cannot be real: a missing required field, text in a number, negative days or money, more than 24 hours in a day, a bad month, a misspelt extra field (`extra="forbid"`, so a typo is never silently ignored), overtime flag other than Y/N. They **accept** what is merely suspicious (60 overtime hours, net pay below zero, days that do not add up), because finding those is the point. Errors return **422** with `field`, `problem`, `type` for each problem and never echo the submitted values back (payslips are salary data; FastAPI's default handler repeats them in the response and the logs). Tested with 12 bad inputs. Attendance needs 5 fields (employee, month, scheduled days, present days, average hours), the rest default to 0 and the rate defaults to present / scheduled; payroll needs 7 (employee, month, fixed gross, payable days, gross, total deductions, net).

## Think for yourself: batch limits
Built (`/batch`): max **1,000 rows per call**, at least 1, and explicit `payroll_item_id` / `attendance_feature_id` must be unique inside a call (all tested). Measured on this machine: one payslip about 130 ms, 100 rows 0.13 s, 500 rows 0.37 s, 1,000 rows 0.69 s (attendance 0.60 s). 1,000 keeps a call under a second and a request body small enough to read and retry; a bigger payroll run is sent as several calls. Duplicate payments are only found **inside one batch** (a single payslip cannot see the one it repeats), so a client should send a whole run, or at least the same employee-month together. Not built, to add before real use: authentication, TLS, rate limiting and request timeouts (put them at the gateway), and an audit log of who asked about whom.

## Portability: what went wrong on Windows, and the fix
Symptom (pandas 2.3.3, numpy 2.2.6, scikit-learn 1.5.2): `NotImplementedError: (<StringDtype(storage='python', na_value=nan)>, array(['attendance_rate', ...` when the API started: 22 errors and 1 failure, all in `tests/test_api.py`, 51 other tests passing.
Cause: the model files shipped in `models/` were saved here with pandas 3.0.2 / scikit-learn 1.8.0. pandas 3 stores column names in a new string type, and that type is pickled inside the detectors (`fill_`, `mad_`). pandas 2.3.3 cannot rebuild it. Reproduced in a venv with your exact versions: same error, same 51 / 1 / 22; after re-saving the models in that venv, 74 of 74 passed. So it was a mismatch between saved files and installed libraries, not a logic bug (analysis code and non-API tests were fine on your versions).
Fix: (1) `load_models` compares the manifest with the installed libraries (pandas and numpy: same major version; scikit-learn: same major.minor) and refuses with one readable sentence naming the mismatch and the command `python export_models.py`; an unreadable file gets the same hint instead of a pandas traceback. (2) `export_models.py` takes `--out DIR` and records numpy too. (3) the API tests save a fresh set of models into a temp folder with the installed versions (`tests/conftest.py`), so they pass on any machine. (4) 5 new tests (version mismatch for each library, unreadable pickle, manifest versions, shipped folder). Result in your versions with the incompatible `models/` still present: 79 passed. The `models/` in this zip was re-saved with pandas 2.3.3 / numpy 2.2.6 / scikit-learn 1.5.2 (the versions you reported), so the service starts at once on your machine; run `python export_models.py` if you change versions.

## Honest limits
- No login on any endpoint: fine for this exercise, not for salary data.
- Single payslip: duplicate rule cannot fire (see above). A new employee unknown to the model has no "usual pay" to compare with and falls back to the typical value.
- I changed the skeleton's attendance input (it had 7 fields, the detector needs 5 more) and its output (6 fields to the official 12) on purpose, because the task says to return the sample output format. The skeleton has no payroll endpoint; added.
- `result_id` of a single call is random (`AN-` + 8 hex) and `scored_at` is the call time, so two identical requests differ only in those two fields.
- Model card: owner field left as `<your name>`. Fairness section reports flag rates by job level and department and says plainly that nothing was corrected. The gaps are large (payroll flags 1.3% to 11.4% by department, 2.1% to 7.1% by job level), partly expected from different pay structures, but not investigated; look at this before real use.
- Models were fitted on the same two tables they were measured on (unsupervised, no labels), so the Task 5 and 6 numbers describe this synthetic data, not future payroll.

## Completion checklist
- [x] Both endpoints return the official format (tested against the sample sheet columns and the Task 7 table)
- [x] Bad input returns a clear 422 (12 cases tested, values not echoed)
- [x] Models load once (tested; a changed file is refused, tested)
- [x] 6 tests pass: 24 written, all pass
