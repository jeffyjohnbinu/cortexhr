# Task 20 handover: what is done, what only you can do

## Done in this folder
- 7 model cards, `docs/model_cards/` (index in its README). Numbers re-run on 2026-11-20 by `python final_audit.py` and checked by `tests/test_final_audit.py`.
- Architecture picture `docs/architecture.png` + Mermaid text `docs/ARCHITECTURE.md`.
- `RELEASE_NOTES.md`: included, not included, known limits.
- Final audit: `reports/task20_final_evaluation.json` / `.csv`.
- README updated. Tests: run `python -m pytest -q`.

## What the final audit found (read before the demo)
1. Every number matches the earlier reports. Nothing got better or worse.
2. **New:** first fairness test of `attrition-v2` on the 430 scored people. Women score lower (0.099) than men (0.112), although women left slightly more in the training data (15.5% vs 13.9%). Not fixed, not explained; written in the card. Say so in the report: honest limit.
3. Monitor still **ALERT** (`months_since_last_raise`, mixed training populations). Honest, left visible.
4. Your live links could not be opened from here (the host blocks automated access). Check them yourself.

## Your steps, in order
1. Fill the owner name: `grep -l "<your name>" docs/model_cards/*.md`, replace in all 7.
2. Run: `python final_audit.py` then `python -m pytest -q` on your machine (Python 3.10 is untested here).
3. Git:
   ```bash
   git add -A && git commit -m "Task 20: model cards, final audit, release notes"
   git tag -a v1.0.0 -m "CortexHR v1.0.0" && git tag phase-4
   git push && git push --tags
   ```
4. Check `fobesitech` is a collaborator (Settings, Collaborators). Phase 3 items still open from earlier: Phase 3 PDF, tag `phase-3`.
5. Live check, in a private window: API `/v1/health` and `/v1/monitoring` (key needed), console https://cortexhr-console-u3i7.onrender.com (needs the access code). Run `python smoke_test.py <API URL>` against the live API. Free hosts sleep: open both a minute before the demo. Write the API address into the report.
6. Phone test + stranger test of the console (Task 19). Note where they got stuck.
7. Final Challenge, own branch, no guide (`git switch -c final-challenge`). Pick one; my pick is A:
   - **A. Fix the monitor baseline.** Use the 389 snapshot rows as the PSI reference (they match the people to score), keep the full file as information. Expected: `months_since_last_raise` goes OK, overall status honest again. Add tests, update `docs/task18_monitoring_report.md`, note the decision and the risk (a reference that hides real drift).
   - B. Look into the gender score gap: check which inputs drive it, retrain without the strongest stand-in, measure AUC and gap before and after.
   - C. Add a fairness check of attrition scores (gender, age band) to `monitor.py`.
   Write what you decided and why (5 to 10 lines) for the report. Think for yourself: which model would you not release? My answer: none must go, but I would not let `attrition-v2` be used to rank people for any action until the gender gap is understood.
8. Phase 4 report (2 to 3 pages, one PDF `AIML_YourName_Phase4_Report.pdf`): table of Tasks 16 to 20 with one proof each (Task 16 backtest table, 17 smoke test output, 18 PSI table + scheduled run screenshot, 19 console link + 3 tab screenshots, 20 link to the v1.0.0 tag). Upload on the site form.
9. Consolidated report (one PDF, 8 to 12 pages) to the **Google Form only**, with live links and the video link. Outline with content to reuse:
   - Cover: name, track, repository, API URL, console URL, video URL.
   - Project on one page: HR teams lack early, explained, fair signals; users are HR, payroll, recruiters, employees, finance; built 7 models behind one API and console.
   - Architecture: `docs/architecture.png`.
   - 5 modules, each: what it does, one proof, one lesson.
     1. Data foundations (Tasks 1 to 4): leakage columns removed, honest baseline 0.709 ROC-AUC. Lesson: a score above 0.9 means leakage.
     2. Attendance and payroll intelligence (5 to 8): payroll rules alone precision 1.00, recall 0.78; model added 3 finds and 149 false alarms. Lesson: readable rules first.
     3. Language intelligence and fairness (9 to 12): chatbot 94.8% of answers right, refuses to say others' salaries; resume twin gap 0.0 in 250 comparisons. Lesson: the tie-breaking by id hid a real unfairness.
     4. Predictive models and explainability (13 to 16): attrition-v2 0.716 with no proven gain over logistic regression; pay bands 5.3% error with group gaps 0.02 points; forecast MAE 6.5. Lesson: a small honest gain beats a big fake one.
     5. Go-live (17 to 20): one API, monitor, console, cards. Lesson: monitoring found a baseline problem on day one.
   - How modules connect: follow EMP-0403 (see `docs/ARCHITECTURE.md`).
   - Live links and how to test them (3 steps).
   - Fairness and drift results: twin 0.0, pay gap 0.02 points, attrition gender gap 2.3 points (open), PSI ALERT explained.
   - Challenges, mistakes, learning (your words).
   - Honest limits (release notes) and the Final Challenge.
10. Demo video, 5 minutes, own words. 0:00 to 1:00 face on camera. 1:00 to 5:00 screen, live URL in the address bar: console Anomalies tab, the odd payslip and its reason; Assistant as Employee ("how many casual leaves do I have left", then ask for someone else's salary and show the refusal); Risk tab, High example with three reasons; sidebar monitoring ALERT and why. Upload unlisted, test in a private window.
