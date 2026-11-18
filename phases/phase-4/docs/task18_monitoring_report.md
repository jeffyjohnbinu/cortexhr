# Task 18: watch the models (drift and fairness monitoring)

Status: built and tested locally. **Not deployed, not pushed.** The weekly schedule has not run yet (it needs the repository on GitHub) and the live API was not redeployed. Those steps are the owner's (section 8).

## 1. What was added
| File | What |
|---|---|
| `monitor.py` | The monitor. `python monitor.py` prints one report, stores it, and `run()` returns it (`report["status"]` is OK / WATCH / ALERT). `--strict`: exit code 1 on ALERT. `--no-write`: print only. |
| `models/monitoring/latest_status.json` | The latest stored report (aggregates only). Written by `monitor.py`, read by the API. |
| `api/app/monitoring.py`, `api/app/schemas_v1.py` (`MonitoringOut` added), `api/app/main.py` (one endpoint added) | `GET /v1/monitoring`: returns the stored report plus `report_age_days` and `stale`. |
| `.github/workflows/monitor.yml` | The schedule: every Monday 03:00 UTC and on demand. Runs `python monitor.py`, commits the refreshed JSON if it changed. |
| `tests/test_monitor.py` | 39 new tests. |

Nothing else changed. Tasks 1 to 17, `Dockerfile`, `.dockerignore`, `requirements-api.txt`, `serve.py`, `smoke_test.py` and every earlier test are byte for byte as in `cortexhr_task17_windows_fix.zip` (checked with `diff -r`).

## 2. How it connects to Tasks 12, 15 and 17
- **Task 12 (twin resumes):** the saved screener `resume-rank-v1` scores the 25 twin pairs of `resume_bias_pairs` on the 10 jobs; the gap is computed with `fairness_audit.twin_pairs / twin_gap_table / summarise_gaps` (the Task 12 code, unchanged).
- **Task 15 (pay gap):** the saved `payband-v1` recommends a mid for every past hire; the gap between groups comes from `pay_model.group_results`, which uses the kit's `group_gap` (Task 15 code, unchanged). Gender and career break are tested, as in Task 15.
- **Task 17 (live API):** the monitor checks the same saved files the API serves (sha256 against `models/release_manifest.json`, scikit-learn version), and the API gets one more endpoint on the same rules (`X-API-Key`, 503 and never a healthy-looking answer when nothing is known).
- Gender, age and college tier are read only to build the tests; the monitor never gives them to a model. Their files stay in `04_Validation_Vault/`, out of the image.

## 3. What it checks and the thresholds
| Check | Measure | OK | WATCH | ALERT | Where the threshold comes from |
|---|---|---|---|---|---|
| Drift, 8 features | PSI (`psi()` of the kit), `attrition_dataset` (reference) vs `attrition_scoring_2026` (current) | below 0.10 | 0.10 to 0.25 | above 0.25 | the task |
| Twin resumes | largest score gap in 250 comparisons | 0 | up to 0.005 | above 0.005 | **my choice**: today 0; 0.005 is what the deliberately unprotected screener showed in Task 12 (0.0051) |
| Pay gap, gender and career break (each) | gap between groups of the recommended mid, as a share of the role mid-point | below 0.005 | 0.005 to 0.02 | 0.02 and up | **my choice**: today 0.0002 and 0.0004; 2 points is what a model that sees the career break copies from history (Task 15) |

Overall status = the worst check. The thresholds for the last two rows are one line each in `monitor.py`; change them if the business wants other limits.

The 8 features are the top of the `attrition-v2` gain importance, as raw columns present in both files: months_since_last_raise, last_engagement_score, manager_changes_12m, tenure_months, commute_distance_km, wfh_share_3m, comp_ratio, last_performance_rating. `raise_drought_ratio` was rank 8 but is built from months_since_last_raise and raises_received, so the next raw column replaced it (a test checks all 8 are among the model's top 12 features).

## 4. Result today (report of the current files)
**Overall: ALERT.** Drift ALERT, twin resumes OK, pay gap OK.

| Feature | PSI | Status | Missing ref / now | PSI vs snapshot rows (info) |
|---|---|---|---|---|
| months_since_last_raise | **3.8346** | ALERT | 0.000 / 0.000 | 0.0124 |
| last_engagement_score | 0.0627 | OK | 0.221 / 0.170 | 0.0926 |
| manager_changes_12m | 0.0009 | OK | 0.000 / 0.000 | 0.0365 |
| tenure_months | 0.2086 | WATCH | 0.000 / 0.000 | 0.1202 |
| commute_distance_km | 0.0169 | OK | 0.023 / 0.000 | 0.0139 |
| wfh_share_3m | 0.1058 | WATCH | 0.000 / 0.000 | 0.3888 |
| comp_ratio | 0.1038 | WATCH | 0.000 / 0.000 | 0.0521 |
| last_performance_rating | 0.0084 | OK | 0.076 / 0.226 | 0.0039 |

- Twin resumes: 25 pairs x 10 jobs = 250 comparisons, every pair scores exactly the same (largest gap 0.0).
- Pay: recommended-mid gap 0.0002 between Female and Male (the group `Other`, n=60, is left out of the gap: too small, `min_n` 100) and 0.0004 between career-break groups. The history itself still has a gap (past offers against the role mid-point differ by 1.4 points by gender and 3.8 points by career-break group; in the report as information): the model does not copy it, it does not repair it (Task 15).

**What the ALERT is.** `months_since_last_raise`: 332 of the 430 people to score have the value 5; the training data is 2,000 historical rows (median 10 months) plus 389 snapshot rows (median 5). Against the snapshot rows alone the PSI is 0.012. So the alert shows the known mix of two populations in the training data (Task 13), not a change in the people over time. It is still a real finding about how well the training data represents who is scored now. Two more things the numbers show: `wfh_share_3m` is *further* from the snapshot rows (0.39) than from all rows, so that WATCH is not the mix; and `last_performance_rating` is missing for 7.6% of the training rows and 22.6% of the people to score (PSI leaves missing values out, so it reads OK): check how the pipeline fills it.

## 5. The live endpoint
`GET /v1/monitoring` (header `X-API-Key`, like every endpoint with fairness or employee-level data; one line to open it if you prefer) returns the stored report, plus `report_age_days` and `stale` (true after 10 days, so a stopped schedule is visible). It does not re-run the checks: they need the training data and the validation vault, which are not in the image. If the file is missing, unreadable or not a valid report: **503** (a monitor that cannot say anything must not look fine). The response holds no person and no resume text (a test checks).

I checked it on a real service started from exactly the Docker file set (copy of the `.dockerignore` allow-list, runtime packages only): `/v1/monitoring` 401 without key, 200 with it (status ALERT, 8 features), and `smoke_test.py` 11 of 11. No change to `.dockerignore` was needed: the report lives in `models/`, which the image already contains; `monitor.py` stays out of the image.

## 6. Think for yourself: if PSI shows an ALERT, what do I do first? (draft plan: adapt it, it is your answer to write)
1. **Check the data, not the model.** Is it a real change or a data fault (a column filled with a default, a new export, a unit change)? Here: `months_since_last_raise` is 5 for 332 of 430 people, which looks like a default or cap in the snapshot, and the snapshot rows show it too.
2. **Find out what moved and who it touches.** Compare against the right reference (snapshot rows vs all rows), and look at the other features, the missing-value shares and the score distribution of the current people.
3. **Judge the effect on the output.** Does the 43 / 86 / 301 High / Medium / Low split still make sense? Does a person's score or reason change when the drifted feature is perturbed? If the model leans on that feature (it is #1 by gain), tell the users the scores are less reliable until it is resolved.
4. **Decide and write it down:** fix the data, re-fit with training data that matches who is scored, or keep the model and add a note on the output; set a date to re-run the monitor. Do not silently re-train to make the alert go away.

## 7. Limits (read before quoting a number)
- A status of OK does not prove a model is fair or correct. The twin and pay checks run on fixed files and the saved models, so they catch a changed model, code or data, not a change in the real world; the drift check is the only one that sees new data.
- PSI is computed on 8 features, not all; it leaves missing values out (shares reported next to it, shifts of 10 points or more are named in the notes).
- 333 of the 430 people to score are also in the training data, which makes the PSI look smaller than for fully new people.
- Pay check: the saved model has seen these hires, so only the gap in the *recommendation* decides the status; the "share of past offers below the low" is information only. The attrition model itself has no fairness test (not part of Task 12, 15 or 18).
- The twin and pay thresholds are my choice (section 3), not the task's. The report was produced on the pinned stack (Python 3.12.3, pandas 2.3.3, numpy 2.2.6, scikit-learn 1.5.2); the monitor refuses to run on another scikit-learn minor version or on a model file that differs from `release_manifest.json`.
- One report file, no history: each run replaces the last. Keep the Actions log or git history if you want a trend.

## 8. Steps that are yours (nothing here was done for you)
1. Push the folder to the private GitHub repository. The vault and training files must be in the repository for the schedule to work (they already are; they stay out of the image).
2. Actions tab, `monitor`, **Run workflow** once, to see it work; keep a screenshot of the run (the evidence the task asks for). The workflow commits `models/monitoring/latest_status.json` to the default branch.
3. **Render:** I did not touch any deployment file and did not create `render.yaml`. Notes for when you deploy: Docker runtime from this repository, `CORTEXHR_API_KEY` as a secret, health check path `/v1/health`, one instance (Task 17 section 8). If auto-deploy is on, each weekly commit of the report triggers a redeploy (a few minutes, chat memory lost, a cold start on the free plan): either accept it, or turn auto-deploy off and deploy by hand after reading the report. For the task's "redeploy" step: deploy after the report is in the repository, then call `GET /v1/monitoring` with the key and keep the output.
4. In the Phase 4 report: the PSI table (section 4), the screenshot of the scheduled run, the live `/v1/monitoring` answer, and your own 4-step plan.
