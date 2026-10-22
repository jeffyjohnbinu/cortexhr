# Phase 1 self-check

## Can I explain data leakage to a friend?
Imagine you want to predict who will fail an exam, and your spreadsheet has a column called "got the failing grade letter".
Your prediction would be perfect and useless, because that column only exists after the exam. Leakage is a column that quietly
contains the answer, or is only known after the thing you are predicting.
In our data, `exit_date`, `exit_reason`, `exit_interview_done`, `fnf_settlement_amount` and `resignation_date` only exist for people who left.
Used alone they scored ROC-AUC 0.96 to 1.00, while the best honest column scored 0.61. A second trap: the monthly payroll tables run a year past the observation
date, so counting "months of data after that date" also gave 0.98. Rule of thumb: ask "on the day of the prediction, could we already know this?"
If a model scores above 0.9 on a problem like this, suspect leakage before celebrating.

## Can I explain class imbalance to a friend?
Only about 15 in 100 people leave. A model that says "everyone stays" is right 85 times out of 100 and finds nobody who is leaving, so it looks good and is useless.
Accuracy hides this. Use scores that look at the rare group: ROC-AUC, PR-AUC, and how many real leavers sit in the top 10% of the list.
Also give the rare group more weight while training (`class_weight="balanced"`), and keep the same share of leavers in every fold (stratified folds).
Side effect we found: the extra weight inflates the scores, so a "30%" was really about 7%. Calibrate before showing a score as a percentage.

## Can I run my pipeline from scratch?
Yes, and it was checked: in a clean copy with all outputs deleted, `python run_all.py` reran the 6 notebooks and the 20 tests,
everything passed and the numbers were identical (about 2 minutes). Steps: install Python 3.11 or newer, `python -m venv .venv`, activate it,
`pip install -r requirements.txt`, `python run_all.py`. Results land in `reports/phase1_checks.txt`.

## Mini challenge
Notebook `notebooks/05_mini_challenge_baseline.ipynb` goes from raw data to a metrics table with no helper files: logistic regression ROC-AUC 0.704 (the full pipeline: 0.707),
Dummy 0.50. The computer needs about 4 seconds. The real challenge, redoing it from memory without notes and timing yourself, is still yours to do: write your time in the report.
